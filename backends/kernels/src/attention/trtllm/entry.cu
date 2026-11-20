// SPDX-License-Identifier: Apache-2.0

// The entry of `paged_attention`'s trtllm-gen kernel: the operator's call turned into a
// trtllm-gen FMHA launch.
//
// The kernels are TensorRT-LLM's: `TllmGenFmhaRunner` selects one from the
// library's generated kernel table for the call's configuration, and
// `fmhaKernels.cuh` loads the chosen cubin through `getCubin`, which the kernel
// library's shared cubin loader defines over the directory `ops` hands the
// module's load entry (`uniserve_trtllm/cubins.h`, `uniserve_load`).
//
// What this unit owns is the operator's side of the trade: the tier's
// configuration (paged KV, causal or dense mask, persistent scheduler for the
// prefill and static multi-CTA for the decode), the workspace carve-out between
// the multi-CTA counter and the split-KV scratch, and the refusal of a call the
// module does not serve.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "flashinfer/trtllm/fmha/fmhaRunner.cuh"

#include <uniserve_trtllm/cubins.h>

#include <uniserve_paged_attention.h>

namespace {

constexpr int32_t kCascadeMinBatch = 8;
constexpr int32_t kCascadeMaxBatch = 256;
constexpr int32_t kCascadeMinActive = 4;
constexpr int32_t kCascadeMinCommonPages = 4;
constexpr int32_t kCascadeMaxContextSplits = 32;

// Step 1 of GPU-side cascade detection: computes `active_count`, `first_active`, and `min_pages`
// across `batch <= 256` rows in ~1 us and seeds `meta[1]` with the common-page upper bound.
__global__ void cascade_meta_init_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ meta,
    int32_t batch,
    int32_t q_len,
    int32_t page_size,
    int32_t max_pages) {
  __shared__ int32_t s_active_count;
  __shared__ int32_t s_first_active;
  __shared__ int32_t s_min_pages;

  const int tid = threadIdx.x;
  if (tid == 0) {
    s_active_count = 0;
    s_first_active = batch;
    s_min_pages = max_pages;
  }
  __syncthreads();

  if (tid < batch) {
    const int32_t sl = seq_lens[tid];
    if (sl > 0) {
      atomicAdd(&s_active_count, 1);
      atomicMin(&s_first_active, tid);
      const int32_t avail = (sl > q_len) ? ((sl - q_len) / page_size) : 0;
      atomicMin(&s_min_pages, avail);
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t eligible =
        (s_active_count >= kCascadeMinActive && s_min_pages >= kCascadeMinCommonPages) ? 1 : 0;
    meta[0] = eligible;
    meta[1] = eligible ? s_min_pages : 0;
    meta[2] = s_first_active;
    meta[3] = eligible ? s_min_pages : 0;
    meta[4] = 0;
  }
}

// Step 2 of GPU-side cascade detection: launches 1 CTA per row (`<<<batch, 256>>>`) and compares
// `page_table[row]` against `page_table[first_active]` with coalesced 16-byte `uint4` loads across
// all 256 threads (1,024 pages per iteration -> ~1.5 us for 128 rows x 8,192 pages instead of
// ~200 us for a single-CTA serial loop).
__global__ void cascade_find_common_kernel(
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ meta,
    int32_t max_pages) {
  if (meta[0] == 0) {
    return;
  }
  const int32_t row = blockIdx.x;
  const int32_t first_active = meta[2];
  if (row == first_active || seq_lens[row] <= 0) {
    return;
  }
  const int32_t min_pages = meta[3];
  const int32_t* ref_row = page_table + static_cast<int64_t>(first_active) * max_pages;
  const int32_t* my_row = page_table + static_cast<int64_t>(row) * max_pages;

  int32_t local_diff = min_pages;
  const int tid = threadIdx.x;
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(ref_row) | reinterpret_cast<std::uintptr_t>(my_row)) &
       15u) == 0;
  if (aligned16) {
    const int32_t vec_pages = min_pages >> 2;
    const uint4* ref_v = reinterpret_cast<const uint4*>(ref_row);
    const uint4* my_v = reinterpret_cast<const uint4*>(my_row);
    for (int32_t v = tid; v < vec_pages; v += blockDim.x) {
      const uint4 a = ref_v[v];
      const uint4 b = my_v[v];
      if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {
        int32_t p = v << 2;
        if (a.x == b.x) {
          ++p;
          if (a.y == b.y) {
            ++p;
            if (a.z == b.z) {
              ++p;
            }
          }
        }
        local_diff = p;
        break;
      }
    }
    const int32_t tail_start = vec_pages << 2;
    if (local_diff == min_pages && tail_start + tid < min_pages) {
      const int32_t p = tail_start + tid;
      if (ref_row[p] != my_row[p]) {
        local_diff = p;
      }
    }
  } else {
    for (int32_t p = tid; p < min_pages; p += blockDim.x) {
      if (ref_row[p] != my_row[p]) {
        local_diff = p;
        break;
      }
    }
  }

  // Warp + block min reduction (256 threads = 8 warps).
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_diff = min(local_diff, __shfl_xor_sync(0xffffffffu, local_diff, offset));
  }
  __shared__ int32_t s_warp_min[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_warp_min[warp] = local_diff;
  }
  __syncthreads();
  if (warp == 0) {
    int32_t v = (lane < 8) ? s_warp_min[lane] : min_pages;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      v = min(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    if (lane == 0 && v < min_pages) {
      atomicMin(&meta[1], v);
    }
  }
}

// Step 3A: finalizes grouped-Generation prefix/suffix sequence lengths from `meta[1]`.
__global__ void cascade_finalize_grouped_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ meta,
    int32_t* __restrict__ prefix_seq_lens,
    int32_t* __restrict__ suffix_seq_lens,
    int32_t batch,
    int32_t num_groups,
    int32_t page_size) {
  const int tid = threadIdx.x;
  const int32_t common = (meta[0] != 0) ? meta[1] : 0;
  const int32_t use_cascade = (meta[0] != 0 && common >= kCascadeMinCommonPages) ? 1 : 0;
  if (tid == 0) {
    meta[0] = use_cascade;
    meta[1] = use_cascade ? common : 0;
  }
  if (tid < num_groups) {
    prefix_seq_lens[tid] = use_cascade ? (common * page_size) : 0;
  }
  if (tid < batch) {
    const int32_t sl = seq_lens[tid];
    suffix_seq_lens[tid] = (use_cascade && sl > 0) ? (sl - common * page_size) : sl;
  }
}

// Step 3B: finalizes Context Split-KV prefix/suffix offsets and sequence lengths from `meta[1]`.
__global__ void cascade_finalize_context_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ meta,
    int32_t* __restrict__ prefix_cum_q,
    int32_t* __restrict__ prefix_seq_lens,
    int32_t* __restrict__ suffix_seq_lens,
    int32_t batch,
    int32_t tokens,
    int32_t page_size,
    int32_t max_splits) {
  const int tid = threadIdx.x;
  const int32_t common = (meta[0] != 0) ? meta[1] : 0;
  const int32_t use_cascade = (meta[0] != 0 && common >= kCascadeMinCommonPages) ? 1 : 0;
  const int32_t pages_per_split =
      use_cascade ? ((common + max_splits - 1) / max_splits) : 0;
  const int32_t actual_splits =
      (use_cascade && pages_per_split > 0)
          ? ((common + pages_per_split - 1) / pages_per_split)
          : 0;

  if (tid == 0) {
    meta[0] = use_cascade;
    meta[1] = use_cascade ? common : 0;
    meta[3] = actual_splits;
    meta[4] = pages_per_split;
  }

  if (tid <= max_splits) {
    if (!use_cascade) {
      prefix_cum_q[tid] = 0;
      if (tid < max_splits) {
        prefix_seq_lens[tid] = 0;
      }
    } else {
      const int32_t active_s = (tid < actual_splits) ? tid : actual_splits;
      prefix_cum_q[tid] = active_s * tokens;
      if (tid < max_splits) {
        const int32_t p0 = tid * pages_per_split;
        const int32_t p1 = (p0 + pages_per_split < common) ? (p0 + pages_per_split) : common;
        prefix_seq_lens[tid] = (p1 > p0) ? ((p1 - p0) * page_size) : 0;
      }
    }
  }

  if (tid < batch) {
    const int32_t sl = seq_lens[tid];
    suffix_seq_lens[tid] = (use_cascade && sl > 0) ? (sl - common * page_size) : sl;
  }
}

// Copies shifted suffix page tables (all rows), the `num_groups` identical prefix page table rows,
// and (when `pack_blocks > 0`) permutes Q from `[tokens, kv_heads, gqa, head_dim]` (arbitrary
// token stride) into contiguous `[num_groups, kv_heads, group_tokens, gqa, head_dim]` using
// 16-byte `uint4` transfers.
__global__ void cascade_copy_tables_and_pack_q_kernel(
    const uint16_t* __restrict__ query,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ suffix_seq_lens,
    const int32_t* __restrict__ meta,
    int32_t* __restrict__ suffix_page_table,
    int32_t* __restrict__ prefix_page_table,
    uint16_t* __restrict__ q_grouped,
    int32_t batch,
    int32_t num_groups,
    int32_t group_tokens,
    int32_t tokens,
    int32_t q_heads,
    int32_t gqa,
    int32_t head_dim,
    int64_t q_stride_tokens,
    int64_t q_stride_heads,
    int32_t page_size,
    int32_t max_pages,
    int32_t pack_blocks) {
  const int32_t bid = blockIdx.x;
  const int32_t use_cascade = meta[0];
  const int32_t common = meta[1];

  if (bid < batch) {
    const int32_t sl = suffix_seq_lens[bid];
    const int32_t n_pages = (sl + page_size - 1) / page_size;
    const int32_t shift = use_cascade ? common : 0;
    const int32_t* src = page_table + static_cast<int64_t>(bid) * max_pages + shift;
    int32_t* dst = suffix_page_table + static_cast<int64_t>(bid) * max_pages;
    for (int32_t k = threadIdx.x; k < n_pages; k += blockDim.x) {
      dst[k] = src[k];
    }
    return;
  }

  if (!use_cascade) {
    return;
  }

  if (bid < batch + num_groups) {
    const int32_t grp = bid - batch;
    const int32_t first_active = meta[2];
    const int32_t* src_pt = page_table + static_cast<int64_t>(first_active) * max_pages;
    int32_t* dst_pt = prefix_page_table + static_cast<int64_t>(grp) * max_pages;
    for (int32_t k = threadIdx.x; k < common; k += blockDim.x) {
      dst_pt[k] = src_pt[k];
    }
    return;
  }

  const int32_t pack_bid = bid - batch - num_groups;
  const int64_t head_vecs = head_dim >> 3;
  const int64_t total_vecs = static_cast<int64_t>(tokens) * q_heads * head_vecs;
  const int64_t stride = static_cast<int64_t>(pack_blocks) * blockDim.x;
  const int64_t heads_per_group = static_cast<int64_t>(group_tokens) * q_heads;
  uint4* dst_q = reinterpret_cast<uint4*>(q_grouped);
  for (int64_t i = static_cast<int64_t>(pack_bid) * blockDim.x + threadIdx.x; i < total_vecs;
       i += stride) {
    const int64_t d_vec = i % head_vecs;
    const int64_t th = i / head_vecs;
    const int64_t head = th % q_heads;
    const int64_t tok = th / q_heads;
    const int64_t grp = tok / group_tokens;
    const int64_t t_in_grp = tok - grp * group_tokens;
    const int64_t kv_h = head / gqa;
    const int64_t g = head - kv_h * gqa;
    const int64_t h_in_grp = (kv_h * group_tokens + t_in_grp) * gqa + g;
    const int64_t dst_row = grp * heads_per_group + h_in_grp;
    const uint4* src_q = reinterpret_cast<const uint4*>(
        query + tok * q_stride_tokens + head * q_stride_heads);
    dst_q[dst_row * head_vecs + d_vec] = src_q[d_vec];
  }
}

// Copies shifted suffix page tables, split prefix page tables, and tiles Q into `q_tiled`
// across `q_copy_blocks` CTAs (saturating all SMs) using 16-byte `uint4` transfers.
__global__ void cascade_copy_tables_and_q_kernel(
    const uint16_t* __restrict__ query,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ suffix_seq_lens,
    const int32_t* __restrict__ meta,
    int32_t* __restrict__ suffix_page_table,
    int32_t* __restrict__ prefix_page_table,
    uint16_t* __restrict__ q_tiled,
    int32_t batch,
    int32_t max_splits,
    int32_t tokens,
    int32_t q_heads,
    int32_t head_dim,
    int64_t q_stride_tokens,
    int64_t q_stride_heads,
    int32_t page_size,
    int32_t max_pages,
    int32_t prefix_max_pages,
    int32_t q_copy_blocks) {
  const int32_t bid = blockIdx.x;
  const int32_t use_cascade = meta[0];
  const int32_t common = meta[1];

  if (bid < batch) {
    const int32_t sl = suffix_seq_lens[bid];
    const int32_t n_pages = (sl + page_size - 1) / page_size;
    const int32_t shift = use_cascade ? common : 0;
    const int32_t* src = page_table + static_cast<int64_t>(bid) * max_pages + shift;
    int32_t* dst = suffix_page_table + static_cast<int64_t>(bid) * max_pages;
    for (int32_t k = threadIdx.x; k < n_pages; k += blockDim.x) {
      dst[k] = src[k];
    }
    return;
  }

  if (!use_cascade) {
    return;
  }
  const int32_t actual_splits = meta[3];
  if (bid < batch + max_splits) {
    const int32_t split = bid - batch;
    if (split >= actual_splits) {
      return;
    }
    const int32_t first_active = meta[2];
    const int32_t pps = meta[4];
    const int32_t p0 = split * pps;
    const int32_t n_p = (p0 + pps < common) ? pps : (common - p0);
    const int32_t* src_pt = page_table + static_cast<int64_t>(first_active) * max_pages + p0;
    int32_t* dst_pt = prefix_page_table + static_cast<int64_t>(split) * prefix_max_pages;
    for (int32_t k = threadIdx.x; k < n_p; k += blockDim.x) {
      dst_pt[k] = src_pt[k];
    }
    return;
  }

  const int32_t q_bid = bid - batch - max_splits;
  const int64_t head_vecs = head_dim >> 3;
  const int64_t per_split_vecs = static_cast<int64_t>(tokens) * q_heads * head_vecs;
  const int64_t total_vecs = static_cast<int64_t>(actual_splits) * per_split_vecs;
  const int64_t stride = static_cast<int64_t>(q_copy_blocks) * blockDim.x;
  uint4* dst_q = reinterpret_cast<uint4*>(q_tiled);
  const bool q_contig =
      (q_stride_heads == head_dim) &&
      (q_stride_tokens == static_cast<int64_t>(q_heads) * head_dim);
  if (q_contig) {
    const uint4* src_q = reinterpret_cast<const uint4*>(query);
    for (int64_t idx = static_cast<int64_t>(q_bid) * blockDim.x + threadIdx.x; idx < total_vecs;
         idx += stride) {
      dst_q[idx] = src_q[idx % per_split_vecs];
    }
  } else {
    for (int64_t idx = static_cast<int64_t>(q_bid) * blockDim.x + threadIdx.x; idx < total_vecs;
         idx += stride) {
      const int64_t i = idx % per_split_vecs;
      const int64_t d_vec = i % head_vecs;
      const int64_t th = i / head_vecs;
      const int64_t head = th % q_heads;
      const int64_t tok = th / q_heads;
      const uint4* src_q = reinterpret_cast<const uint4*>(
          query + tok * q_stride_tokens + head * q_stride_heads);
      dst_q[idx] = src_q[d_vec];
    }
  }
}

template <bool IsBf16>
__device__ __forceinline__ void scale_vec8(const uint4& raw, float w, float acc[8]) {
  if constexpr (IsBf16) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      acc[2 * i] = w * f.x;
      acc[2 * i + 1] = w * f.y;
    }
  } else {
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(p[i]);
      acc[2 * i] = w * f.x;
      acc[2 * i + 1] = w * f.y;
    }
  }
}

template <bool IsBf16>
__device__ __forceinline__ void fma_vec8(const uint4& raw, float w, float acc[8]) {
  if constexpr (IsBf16) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      acc[2 * i] = fmaf(w, f.x, acc[2 * i]);
      acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
    }
  } else {
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(p[i]);
      acc[2 * i] = fmaf(w, f.x, acc[2 * i]);
      acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
    }
  }
}

template <bool IsBf16>
__device__ __forceinline__ uint4 pack_vec8(const float acc[8]) {
  uint4 out_vec;
  if constexpr (IsBf16) {
    __nv_bfloat162* d = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      d[i] = __float22bfloat162_rn(make_float2(acc[2 * i], acc[2 * i + 1]));
    }
  } else {
    __half2* d = reinterpret_cast<__half2*>(&out_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      d[i] = __float22half2_rn(make_float2(acc[2 * i], acc[2 * i + 1]));
    }
  }
  return out_vec;
}

// Vectorized 2-way log2-LSE merge for the grouped-Generation cascade path.
// One warp (32 lanes) per `(tok, head)` row, 4 warps (128 threads) per CTA. For `head_dim = 256`,
// each lane processes exactly one 16-byte `uint4` (8 bf16/fp16 elements).
template <bool IsBf16>
__global__ void cascade_merge_grouped_kernel(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ o_prefix,
    const float* __restrict__ lse_suffix,
    const float* __restrict__ lse_prefix,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ meta,
    int32_t group_tokens,
    int32_t tokens,
    int32_t q_len,
    int32_t q_heads,
    int32_t gqa,
    int32_t head_dim,
    int64_t o_stride_tokens,
    int64_t o_stride_heads) {
  if (meta[0] == 0) {
    return;
  }
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
  const int32_t total_th = tokens * q_heads;
  if (idx >= total_th) {
    return;
  }
  const int32_t tok = idx / q_heads;
  const int32_t head = idx - tok * q_heads;
  const int32_t row = tok / q_len;
  if (seq_lens[row] <= 0) {
    return;
  }

  const int32_t grp = tok / group_tokens;
  const int32_t t_in_grp = tok - grp * group_tokens;
  const int32_t kv_h = head / gqa;
  const int32_t g = head - kv_h * gqa;
  const int64_t h_in_grp = (static_cast<int64_t>(kv_h) * group_tokens + t_in_grp) * gqa + g;
  const int64_t idx_prefix = static_cast<int64_t>(grp) * group_tokens * q_heads + h_in_grp;

  const float lse_suf = lse_suffix[idx];
  const float lse_pre = lse_prefix[idx_prefix];
  const float m = fmaxf(lse_suf, lse_pre);
  const float w_suf = exp2f(lse_suf - m);
  const float w_pre = exp2f(lse_pre - m);
  const float inv = 1.0f / (w_suf + w_pre);
  const float alpha_suf = w_suf * inv;
  const float alpha_pre = w_pre * inv;

  const int32_t head_vecs = head_dim >> 3;
  uint4* out_row = reinterpret_cast<uint4*>(
      out + static_cast<int64_t>(tok) * o_stride_tokens +
      static_cast<int64_t>(head) * o_stride_heads);
  const uint4* pre_row = reinterpret_cast<const uint4*>(o_prefix + idx_prefix * head_dim);
  for (int32_t v = lane; v < head_vecs; v += 32) {
    float acc[8];
    scale_vec8<IsBf16>(out_row[v], alpha_suf, acc);
    fma_vec8<IsBf16>(pre_row[v], alpha_pre, acc);
    out_row[v] = pack_vec8<IsBf16>(acc);
  }
}

// Vectorized exact log2-LSE merge of `actual_splits` Context prefix outputs into the suffix output
// in place. Precomputes per-split weights once in shared memory and uses 16-byte `uint4` transfers.
// Grid: (tokens * q_heads), Block: 64 threads.
template <bool IsBf16>
__global__ void cascade_merge_o_lse_kernel(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ o_prefix,
    const float* __restrict__ lse_suffix,
    const float* __restrict__ lse_prefix,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ meta,
    int32_t tokens,
    int32_t q_len,
    int32_t q_heads,
    int32_t head_dim,
    int64_t o_stride_tokens,
    int64_t o_stride_heads) {
  if (meta[0] == 0) {
    return;
  }
  const int32_t idx = blockIdx.x;
  const int32_t total_th = tokens * q_heads;
  if (idx >= total_th) {
    return;
  }
  const int32_t tok = idx / q_heads;
  const int32_t head = idx - tok * q_heads;
  const int32_t row = tok / q_len;
  if (seq_lens[row] <= 0) {
    return;
  }

  __shared__ float s_alpha_suf;
  __shared__ float s_w[kCascadeMaxContextSplits];
  const int32_t actual_splits = meta[3];
  if (threadIdx.x == 0) {
    const float lse_suf = lse_suffix[idx];
    float m = lse_suf;
    for (int32_t s = 0; s < actual_splits; ++s) {
      const float lp = lse_prefix[static_cast<int64_t>(s) * total_th + idx];
      m = fmaxf(m, lp);
    }
    const float w_suf = exp2f(lse_suf - m);
    float denom = w_suf;
    for (int32_t s = 0; s < actual_splits; ++s) {
      const float ws = exp2f(lse_prefix[static_cast<int64_t>(s) * total_th + idx] - m);
      s_w[s] = ws;
      denom += ws;
    }
    const float inv = 1.0f / denom;
    s_alpha_suf = w_suf * inv;
    for (int32_t s = 0; s < actual_splits; ++s) {
      s_w[s] *= inv;
    }
  }
  __syncthreads();

  const int32_t head_vecs = head_dim >> 3;
  uint4* out_row = reinterpret_cast<uint4*>(
      out + static_cast<int64_t>(tok) * o_stride_tokens +
      static_cast<int64_t>(head) * o_stride_heads);
  const float alpha_suf = s_alpha_suf;
  for (int32_t v = threadIdx.x; v < head_vecs; v += blockDim.x) {
    float acc[8];
    scale_vec8<IsBf16>(out_row[v], alpha_suf, acc);
    for (int32_t s = 0; s < actual_splits; ++s) {
      const int64_t th_idx = static_cast<int64_t>(s) * total_th + idx;
      const uint4* pre_row = reinterpret_cast<const uint4*>(o_prefix + th_idx * head_dim);
      fma_vec8<IsBf16>(pre_row[v], s_w[s], acc);
    }
    out_row[v] = pack_vec8<IsBf16>(acc);
  }
}

// The message an entry writes before it returns a nonzero status.
int32_t refuse(uniserve_paged_attention_call* call, const std::string& message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message.c_str());
  return 1;
}

// The operator's element type as trtllm-gen names it.
bool dtype_of(int64_t code, Data_type& dtype) {
  switch (code) {
    case UNISERVE_DTYPE_F16:
      dtype = DATA_TYPE_FP16;
      return true;
    case UNISERVE_DTYPE_BF16:
      dtype = DATA_TYPE_BF16;
      return true;
    case UNISERVE_DTYPE_F8E4M3:
      dtype = DATA_TYPE_E4M3;
      return true;
    default:
      return false;
  }
}

// The runners are one per device and element-type combination and load the
// artifact's kernel table; the process keeps them for its life, as captured graphs
// do. A runner holds kernels loaded into one device's context, and the ranks of a
// host are threads of one process, so a device never borrows another's runner.
std::mutex& runner_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<uint32_t, TllmGenFmhaRunner>& runners() {
  static std::unordered_map<uint32_t, TllmGenFmhaRunner> table;
  return table;
}

uint32_t runner_key(Data_type query, Data_type key_value, Data_type out) {
  int device = 0;
  cudaGetDevice(&device);
  return static_cast<uint32_t>(device) << 24 | static_cast<uint32_t>(query) << 16 |
         static_cast<uint32_t>(key_value) << 8 | static_cast<uint32_t>(out);
}

// Whether this process already built the runner these dtypes need.
//
// The construction reads the artifact's cubins and initialises the kernel: host work a stream
// capture does not record. A graph captured before this operator ran these dtypes would replay
// a launch whose runner was built inside the capture, which is a graph that writes nothing.
bool runner_is_built(Data_type query, Data_type key_value, Data_type out) {
  std::lock_guard<std::mutex> held(runner_mutex());
  return runners().find(runner_key(query, key_value, out)) != runners().end();
}

TllmGenFmhaRunner& runner_of(Data_type query, Data_type key_value, Data_type out) {
  const auto key = runner_key(query, key_value, out);
  std::lock_guard<std::mutex> held(runner_mutex());
  auto found = runners().find(key);
  if (found == runners().end()) {
    found = runners()
                .emplace(key, TllmGenFmhaRunner(query, key_value, key_value, out))
                .first;
  }
  return found->second;
}

// The multi-processor count the kernel's scheduler is sized by.
int32_t multiprocessor_count() {
  static std::mutex mutex;
  static std::unordered_map<int, int32_t> counts;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return 0;
  }
  std::lock_guard<std::mutex> held(mutex);
  auto found = counts.find(device);
  if (found == counts.end()) {
    int32_t value = 0;
    cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device);
    found = counts.emplace(device, value).first;
  }
  return found->second;
}

// The bytes the decode path's multi-CTA KV counter needs, rounded to whole
// eight-slot groups as the kernel's semaphores expect.
int64_t counter_bytes(int64_t batch, int64_t q_heads, int64_t sm_count) {
  const int64_t slots = std::max(batch * q_heads, sm_count);
  return ((slots + 7) / 8) * 8 * static_cast<int64_t>(sizeof(uint32_t));
}

}  // namespace

extern "C" int32_t uniserve_launch(const uniserve_paged_attention_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  auto refuse_call = [&](const std::string& message) {
    return refuse(const_cast<uniserve_paged_attention_call*>(call), message);
  };

  Data_type query_type{};
  Data_type key_value_type{};
  Data_type output_type{};
  if (!dtype_of(call->dtype_query, query_type) || !dtype_of(call->dtype_key_value, key_value_type) ||
      !dtype_of(call->dtype_output, output_type)) {
    return refuse_call("the trtllm module serves bf16, fp16 and fp8 e4m3");
  }
  // An FP8 cache is a separate trade: the launch code reads one E4M3 block scale
  // per sixteen elements of the head dimension per key, per head and per page,
  // while the call carries one FP32 scale per page, so a call here cannot hand
  // the kernel the scales it reads.
  if (key_value_type == DATA_TYPE_E4M3) {
    return refuse_call(
        "the trtllm module serves an unquantized cache: trtllm-gen reads E4M3 block scales "
        "per sixteen head elements and the call carries one scale per page");
  }
  if (call->key_scale != nullptr || call->value_scale != nullptr) {
    return refuse_call("an unquantized cache takes no scales");
  }
  if (call->out == nullptr || call->query == nullptr || call->key == nullptr ||
      call->value == nullptr || call->page_table == nullptr || call->seq_lens == nullptr ||
      call->workspace == nullptr) {
    return refuse_call("paged_attention needs out, query, key, value, page_table, seq_lens and workspace");
  }
  if (call->window_left >= 0) {
    return refuse_call("the trtllm module is compiled without an attention window");
  }
  if (call->q_heads % call->kv_heads != 0) {
    return refuse_call("paged_attention needs q_heads to be a multiple of kv_heads");
  }
  if (call->head_dim % 8 != 0 || call->head_dim > 256) {
    return refuse_call("paged_attention serves head widths in whole 8-element groups up to 256");
  }
  if (call->page_size <= 0 || (call->page_size & (call->page_size - 1)) != 0) {
    return refuse_call("paged_attention needs a power-of-two page");
  }
  if (!(call->scale > 0.0)) {
    return refuse_call("paged_attention needs a positive softmax scale");
  }
  if (call->phase != UNISERVE_PHASE_PREFILL && call->phase != UNISERVE_PHASE_DECODE) {
    return refuse_call("paged_attention takes the prefill or the decode phase");
  }

  const int32_t sm_count = multiprocessor_count();
  if (sm_count <= 0) {
    return refuse_call("paged_attention could not read the device's multiprocessor count");
  }

  // The workspace is the program's arena: the decode's multi-CTA counter first,
  // then the split-KV scratch. The prefill needs the scratch alone.
  auto* arena = static_cast<char*>(call->workspace);
  const bool decode = call->phase == UNISERVE_PHASE_DECODE;
  int64_t counter = 0;
  if (decode) {
    // Size the multi-CTA arrival counter for `tokens * q_heads` (always >= `batch * q_heads`),
    // covering both normal multi-token verification and the grouped-Generation cascade prefix pass.
    counter = counter_bytes(call->tokens, call->q_heads, sm_count);
    if (reinterpret_cast<std::uintptr_t>(arena) % 16 != 0) {
      return refuse_call("the workspace must be 16-byte aligned");
    }
  }
  if (call->workspace_bytes <= counter) {
    return refuse_call("the workspace is too small for the call's counter and scratch");
  }

  // A capture records launches, not host work. The trtllm-gen runner is built on first use and
  // its construction reads the artifact's cubins and initialises the kernel, so a graph captured
  // before this operator ran these dtypes would replay a launch whose runner does not exist in
  // the replay -- a graph that writes nothing. Refuse it by name: the caller's warmup runs this
  // operator once, outside a capture, on the dtypes the graph will use.
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  if (stream != nullptr &&
      cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture_status) ==
          cudaSuccess &&
      capture_status == cudaStreamCaptureStatusActive &&
      !runner_is_built(query_type, key_value_type, output_type)) {
    return refuse_call(
        "this graph was captured before paged_attention ran these dtypes: the trtllm-gen runner "
        "is built on first use and its construction is host work a capture cannot record; run "
        "the operator once outside a capture first");
  }

  TllmGenFmhaRunnerParams params{};
  params.mBf16QFp8KvTransformMode = Bf16QFp8KvTransformMode::Full;
  params.qPtr = const_cast<void*>(call->query);
  params.kPtr = const_cast<void*>(call->key);
  params.vPtr = const_cast<void*>(call->value);
  params.kSfBasePtr = nullptr;
  params.vSfBasePtr = nullptr;
  params.kvPageIdxPtr = const_cast<int32_t*>(call->page_table);
  params.seqLensKvPtr = const_cast<int32_t*>(call->seq_lens);
  params.oPtr = call->out;
  params.mHeadDimQk = call->head_dim;
  params.mHeadDimV = call->head_dim;
  params.mNumHeadsQ = call->q_heads;
  params.mNumHeadsKv = call->kv_heads;
  params.mNumHeadsQPerKv = call->q_heads / call->kv_heads;
  params.mBatchSize = call->batch;
  params.mMaxSeqLenKv = call->max_kv_len;
  params.mMaxNumPagesPerSeqKv =
      call->page_size > 0 ? (call->max_kv_len + call->page_size - 1) / call->page_size : 0;
  params.mNumTokensPerPage = call->page_size;
  params.mQkvLayout = QkvLayout::PagedKv;
  params.mMultiProcessorCount = sm_count;
  params.qStrideTokens = call->q_stride_tokens;
  params.qStrideHeads = call->q_stride_heads;
  params.kStrideKeysValues = call->kv_stride_tokens;
  params.kStrideHeads = call->kv_stride_heads;
  params.kStrideBatch = call->kv_stride_page;
  params.vStrideKeysValues = call->kv_stride_tokens;
  params.vStrideHeads = call->kv_stride_heads;
  params.vStrideBatch = call->kv_stride_page;
  params.mNumPagesInMemPool = call->num_pages;
  params.stream = reinterpret_cast<cudaStream_t>(stream);
  params.outputScale = 1.0;
  params.outputScalePtr = nullptr;
  // The cache's per-page scales are applied by the kernel itself, so the softmax
  // scale is the operator's and nothing else is fused into it.
  params.mScaleSfKv = 1.0f;
  params.kvSfScalePtr = nullptr;
  params.scaleSoftmaxLog2 = call->scale * M_LOG2E;
  params.scaleSoftmaxLog2Ptr = nullptr;
  params.oSfPtr = nullptr;
  params.mChunkedAttentionSize = INT_MAX;
  params.mAttentionWindowSize =
      call->window_left < 0 ? INT_MAX : static_cast<int>(call->window_left + 1);
  params.mMaxSeqLenQ = call->max_q_len;
  params.mSumOfSeqLensQ = call->tokens;
  params.mUsesSharedPagedKvIdx = true;
  params.enable_pdl = true;
  params.mUseBlockSparseAttention = false;
  params.mSparseMlaType = TrtllmGenSparseMlaType::None;
  params.mSparseMlaTopK = 0;
  params.mSkipsSoftmaxWhenPossible = false;
  params.mSkipSoftmaxThresholdScaleFactor = 0.0f;
  params.mUseFp16Softmax = false;
  params.mUsesSpcompress = false;
  params.ptrAttentionSinks = nullptr;

  if (decode) {
    // One or more uniform query tokens per request (single-token decode or speculative
    // verification with `mMaxSeqLenQ = drafts + 1`): generation kernels group tokensQ and headsQ
    // in a single KV pass with static multi-CTA KV splitting.
    params.mMaskType = TrtllmGenAttentionMaskType::Causal;
    params.mKernelType = FmhaKernelType::Generation;
    params.mTileScheduler = TileScheduler::Static;
    params.mMultiCtasKvMode = true;
    params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(arena);
    params.multiCtasKvScratchPtr = arena + counter;
    params.cumSeqLensQPtr = nullptr;
    params.cumSeqLensKvPtr = nullptr;
  } else {
    params.mMaskType =
        call->causal != 0 ? TrtllmGenAttentionMaskType::Causal : TrtllmGenAttentionMaskType::Dense;
    params.mKernelType = FmhaKernelType::Context;
    params.mTileScheduler = TileScheduler::Persistent;
    params.mMultiCtasKvMode = false;
    params.multiCtasKvScratchPtr = arena;
    params.cumSeqLensQPtr = const_cast<int32_t*>(call->cum_seq_lens_q);
    params.cumSeqLensKvPtr = nullptr;
  }

  try {
    TllmGenFmhaRunner& runner = runner_of(query_type, key_value_type, output_type);

    // Dynamic GPU-side Blackwell tcgen05 Cascade Prefix-Sharing Attention:
    // For decode/verify batches with `batch >= 8`, carve transient Cascade buffers from the top
    // of `call->workspace` (leaving >= 64 MiB for `trtllm-gen`'s counter + split-KV scratch at
    // offset 0).
    //
    // Fast Path A (Grouped-Generation): treats all `tokens * q_heads` queries as a single batch
    // item with `mMaxSeqLenQ = 1, mNumHeadsQ = tokens * q_heads, mNumHeadsKv = kv_heads`, using
    // `trtllm-gen`'s GQA-grouped `Generation` (`MultiCtasKvMode = true`) kernel. Every CTA packs
    // up to 128 query vectors across BOTH tokens and GQA heads sharing one KV-head read (4x–8x
    // lower HBM bandwidth than `Context`), saturates all SMs via native multi-CTA KV splitting,
    // and requires only a single 2-way vectorized `uint4` LSE merge against the suffix pass.
    //
    // Fast Path B (Context Split-KV fallback): handles shapes where `tokens * gqa` is not
    // divisible by `tileSizeQ = 128`, using `sm_count`-scaled splits and a vectorized shared-mem
    // LSE merge.
    const int64_t max_pages = params.mMaxNumPagesPerSeqKv;
    const bool cascade_shape_ok = decode && call->batch >= kCascadeMinBatch &&
                                  call->batch <= kCascadeMaxBatch &&
                                  max_pages >= kCascadeMinCommonPages &&
                                  (query_type == DATA_TYPE_BF16 || query_type == DATA_TYPE_FP16) &&
                                  (call->head_dim % 8 == 0);
    if (cascade_shape_ok) {
      auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t{255}; };
      constexpr int64_t kTrtllmHeadroom = 64LL << 20;
      const int64_t gqa = call->q_heads / call->kv_heads;
      const int64_t total_th = call->tokens * call->q_heads;
      // Pack up to `128 / gqa` tokens per grouped-Generation batch item so `mNumHeadsQPerKv =
      // group_tokens * gqa` is a power of two in `[8, 128]` (matching `tileSizeQ` exactly, with
      // `mMaxSeqLenQ = 1` so Causal == Dense over all shared prefix keys).
      int64_t group_tokens = 0;
      if (gqa <= 128 && (gqa & (gqa - 1)) == 0) {
        for (int64_t gt = 128 / gqa; gt >= 1; gt >>= 1) {
          if (call->tokens % gt == 0 && gt * gqa >= 8) {
            group_tokens = gt;
            break;
          }
        }
      }
      // Prefer Fast Path A (Grouped-Generation) when at most 2 groups cover all tokens
      // (`tokens * gqa <= 256`, reading the shared prefix 1x–2x with native multi-CTA KV split
      // and a single 2-way merge). Above 2 groups, Fast Path B (`Context` Split-KV) reads the
      // shared KV prefix only ONCE across all tokens on Blackwell tcgen05 Tensor Cores.
      if (group_tokens > 0 && call->tokens / group_tokens <= 2) {
        const int64_t num_groups = call->tokens / group_tokens;
        const int64_t heads_per_group = group_tokens * call->q_heads;
        const int64_t group_q_per_kv = group_tokens * gqa;
        const bool q_direct =
            (call->kv_heads == 1) && (call->q_stride_heads == call->head_dim) &&
            (call->q_stride_tokens == call->q_heads * call->head_dim);
        const int64_t off_meta = 0;
        const int64_t off_prefix_sl = align256(off_meta + 8 * sizeof(int32_t));
        const int64_t off_suffix_sl = align256(off_prefix_sl + num_groups * sizeof(int32_t));
        const int64_t off_prefix_pt = align256(off_suffix_sl + call->batch * sizeof(int32_t));
        const int64_t off_suffix_pt =
            align256(off_prefix_pt + num_groups * max_pages * sizeof(int32_t));
        const int64_t off_q_grouped =
            align256(off_suffix_pt + call->batch * max_pages * sizeof(int32_t));
        const int64_t q_bytes = q_direct ? 0 : (total_th * call->head_dim * 2);
        const int64_t off_o_prefix = align256(off_q_grouped + q_bytes);
        const int64_t o_bytes = total_th * call->head_dim * 2;
        const int64_t off_md_prefix = align256(off_o_prefix + o_bytes);
        const int64_t md_bytes = total_th * sizeof(float2);
        const int64_t off_lse_prefix = align256(off_md_prefix + md_bytes);
        const int64_t lse_bytes = total_th * sizeof(float);
        const int64_t off_md_suffix = align256(off_lse_prefix + lse_bytes);
        const int64_t off_lse_suffix = align256(off_md_suffix + md_bytes);
        const int64_t cascade_bytes = align256(off_lse_suffix + lse_bytes);

        if (call->workspace_bytes >= cascade_bytes + kTrtllmHeadroom) {
          const int64_t cascade_base_off = (call->workspace_bytes - cascade_bytes) & ~int64_t{255};
          char* cbase = arena + cascade_base_off;
          auto* meta = reinterpret_cast<int32_t*>(cbase + off_meta);
          auto* prefix_sl = reinterpret_cast<int32_t*>(cbase + off_prefix_sl);
          auto* suffix_sl = reinterpret_cast<int32_t*>(cbase + off_suffix_sl);
          auto* prefix_pt = reinterpret_cast<int32_t*>(cbase + off_prefix_pt);
          auto* suffix_pt = reinterpret_cast<int32_t*>(cbase + off_suffix_pt);
          auto* q_grouped = reinterpret_cast<uint16_t*>(cbase + off_q_grouped);
          auto* o_prefix = reinterpret_cast<uint16_t*>(cbase + off_o_prefix);
          auto* md_prefix = reinterpret_cast<float2*>(cbase + off_md_prefix);
          auto* lse_prefix = reinterpret_cast<float*>(cbase + off_lse_prefix);
          auto* md_suffix = reinterpret_cast<float2*>(cbase + off_md_suffix);
          auto* lse_suffix = reinterpret_cast<float*>(cbase + off_lse_suffix);

          TllmGenFmhaRunnerParams prefix_params = params;
          prefix_params.qPtr = q_direct ? const_cast<void*>(call->query) : static_cast<void*>(q_grouped);
          prefix_params.oPtr = o_prefix;
          prefix_params.kvPageIdxPtr = prefix_pt;
          prefix_params.seqLensKvPtr = prefix_sl;
          prefix_params.cumSeqLensQPtr = nullptr;
          prefix_params.cumSeqLensKvPtr = nullptr;
          prefix_params.mBatchSize = static_cast<int>(num_groups);
          prefix_params.mMaxSeqLenQ = 1;
          prefix_params.mSumOfSeqLensQ = static_cast<int>(num_groups);
          prefix_params.mNumHeadsQ = static_cast<int>(heads_per_group);
          prefix_params.mNumHeadsKv = static_cast<int>(call->kv_heads);
          prefix_params.mNumHeadsQPerKv = static_cast<int>(group_q_per_kv);
          prefix_params.mMaxSeqLenKv = static_cast<int>(max_pages * call->page_size);
          prefix_params.mMaxNumPagesPerSeqKv = static_cast<int>(max_pages);
          prefix_params.qStrideTokens = static_cast<int>(heads_per_group * call->head_dim);
          prefix_params.qStrideHeads = static_cast<int>(call->head_dim);
          prefix_params.mMaskType = TrtllmGenAttentionMaskType::Causal;
          prefix_params.mKernelType = FmhaKernelType::Generation;
          prefix_params.mTileScheduler = TileScheduler::Static;
          prefix_params.mMultiCtasKvMode = true;
          prefix_params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(arena);
          prefix_params.multiCtasKvScratchPtr = arena + counter;
          prefix_params.softmaxStatsPtr = md_prefix;
          prefix_params.lsePtr = lse_prefix;
          prefix_params.lseStrideTokens = static_cast<int>(heads_per_group);
          prefix_params.lseStrideHeads = 1;

          TllmGenFmhaRunnerParams suffix_params = params;
          suffix_params.kvPageIdxPtr = suffix_pt;
          suffix_params.seqLensKvPtr = suffix_sl;
          suffix_params.softmaxStatsPtr = md_suffix;
          suffix_params.lsePtr = lse_suffix;
          suffix_params.lseStrideTokens = static_cast<int>(call->q_heads);
          suffix_params.lseStrideHeads = 1;

          const auto [p_ok, p_reason] = runner.isSupportedWithInfo(prefix_params);
          const auto [s_ok, s_reason] = runner.isSupportedWithInfo(suffix_params);
          if (p_ok && s_ok) {
            cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
            cascade_meta_init_kernel<<<1, 256, 0, cu_stream>>>(
                call->seq_lens, meta, static_cast<int32_t>(call->batch),
                static_cast<int32_t>(call->max_q_len), static_cast<int32_t>(call->page_size),
                static_cast<int32_t>(max_pages));
            cascade_find_common_kernel<<<static_cast<int32_t>(call->batch), 256, 0, cu_stream>>>(
                call->page_table, call->seq_lens, meta, static_cast<int32_t>(max_pages));
            cascade_finalize_grouped_kernel<<<1, 256, 0, cu_stream>>>(
                call->seq_lens, meta, prefix_sl, suffix_sl, static_cast<int32_t>(call->batch),
                static_cast<int32_t>(num_groups), static_cast<int32_t>(call->page_size));
            const int32_t head_vecs = static_cast<int32_t>(call->head_dim >> 3);
            const int32_t pack_blocks =
                q_direct
                    ? 0
                    : std::min<int32_t>(
                          sm_count,
                          static_cast<int32_t>((total_th * head_vecs + 255) / 256));
            cascade_copy_tables_and_pack_q_kernel<<<
                static_cast<int32_t>(call->batch + num_groups) + pack_blocks, 256, 0, cu_stream>>>(
                reinterpret_cast<const uint16_t*>(call->query), call->page_table, suffix_sl, meta,
                suffix_pt, prefix_pt, q_grouped, static_cast<int32_t>(call->batch),
                static_cast<int32_t>(num_groups), static_cast<int32_t>(group_tokens),
                static_cast<int32_t>(call->tokens), static_cast<int32_t>(call->q_heads),
                static_cast<int32_t>(gqa), static_cast<int32_t>(call->head_dim),
                call->q_stride_tokens, call->q_stride_heads,
                static_cast<int32_t>(call->page_size), static_cast<int32_t>(max_pages),
                pack_blocks);
            runner.run(prefix_params);
            runner.run(suffix_params);
            const int32_t merge_blocks = static_cast<int32_t>((total_th + 3) / 4);
            if (query_type == DATA_TYPE_BF16) {
              cascade_merge_grouped_kernel<true><<<merge_blocks, 128, 0, cu_stream>>>(
                  reinterpret_cast<uint16_t*>(call->out), o_prefix, lse_suffix, lse_prefix,
                  call->seq_lens, meta, static_cast<int32_t>(group_tokens),
                  static_cast<int32_t>(call->tokens), static_cast<int32_t>(call->max_q_len),
                  static_cast<int32_t>(call->q_heads), static_cast<int32_t>(gqa),
                  static_cast<int32_t>(call->head_dim), call->o_stride_tokens,
                  call->o_stride_heads);
            } else {
              cascade_merge_grouped_kernel<false><<<merge_blocks, 128, 0, cu_stream>>>(
                  reinterpret_cast<uint16_t*>(call->out), o_prefix, lse_suffix, lse_prefix,
                  call->seq_lens, meta, static_cast<int32_t>(group_tokens),
                  static_cast<int32_t>(call->tokens), static_cast<int32_t>(call->max_q_len),
                  static_cast<int32_t>(call->q_heads), static_cast<int32_t>(gqa),
                  static_cast<int32_t>(call->head_dim), call->o_stride_tokens,
                  call->o_stride_heads);
            }
            return 0;
          }
        }
      }

      const int32_t q_tiles = static_cast<int32_t>((call->tokens + 127) / 128);
      const int32_t ctas_per_split =
          std::max<int32_t>(1, q_tiles * static_cast<int32_t>(call->q_heads));
      const int32_t max_splits =
          std::clamp<int32_t>(sm_count / ctas_per_split, 1, kCascadeMaxContextSplits);
      const int64_t prefix_max_pages = (max_pages + max_splits - 1) / max_splits;

      const int64_t off_meta = 0;
      const int64_t off_prefix_cum_q = align256(off_meta + 8 * sizeof(int32_t));
      const int64_t off_prefix_sl = align256(off_prefix_cum_q + (max_splits + 1) * sizeof(int32_t));
      const int64_t off_suffix_sl = align256(off_prefix_sl + max_splits * sizeof(int32_t));
      const int64_t off_prefix_pt = align256(off_suffix_sl + call->batch * sizeof(int32_t));
      const int64_t off_suffix_pt =
          align256(off_prefix_pt + max_splits * prefix_max_pages * sizeof(int32_t));
      const int64_t off_q_tiled = align256(off_suffix_pt + call->batch * max_pages * sizeof(int32_t));
      const int64_t q_bytes =
          static_cast<int64_t>(max_splits) * call->tokens * call->q_heads * call->head_dim * 2;
      const int64_t off_o_prefix = align256(off_q_tiled + q_bytes);
      const int64_t off_md_prefix = align256(off_o_prefix + q_bytes);
      const int64_t md_prefix_bytes =
          static_cast<int64_t>(max_splits) * call->tokens * call->q_heads * sizeof(float2);
      const int64_t off_lse_prefix = align256(off_md_prefix + md_prefix_bytes);
      const int64_t lse_prefix_bytes =
          static_cast<int64_t>(max_splits) * call->tokens * call->q_heads * sizeof(float);
      const int64_t off_md_suffix = align256(off_lse_prefix + lse_prefix_bytes);
      const int64_t md_suffix_bytes = call->tokens * call->q_heads * sizeof(float2);
      const int64_t off_lse_suffix = align256(off_md_suffix + md_suffix_bytes);
      const int64_t lse_suffix_bytes = call->tokens * call->q_heads * sizeof(float);
      const int64_t cascade_bytes = align256(off_lse_suffix + lse_suffix_bytes);

      if (call->workspace_bytes >= cascade_bytes + kTrtllmHeadroom) {
        const int64_t cascade_base_off = (call->workspace_bytes - cascade_bytes) & ~int64_t{255};
        char* cbase = arena + cascade_base_off;
        auto* meta = reinterpret_cast<int32_t*>(cbase + off_meta);
        auto* prefix_cum_q = reinterpret_cast<int32_t*>(cbase + off_prefix_cum_q);
        auto* prefix_sl = reinterpret_cast<int32_t*>(cbase + off_prefix_sl);
        auto* suffix_sl = reinterpret_cast<int32_t*>(cbase + off_suffix_sl);
        auto* prefix_pt = reinterpret_cast<int32_t*>(cbase + off_prefix_pt);
        auto* suffix_pt = reinterpret_cast<int32_t*>(cbase + off_suffix_pt);
        auto* q_tiled = reinterpret_cast<uint16_t*>(cbase + off_q_tiled);
        auto* o_prefix = reinterpret_cast<uint16_t*>(cbase + off_o_prefix);
        auto* md_prefix = reinterpret_cast<float2*>(cbase + off_md_prefix);
        auto* lse_prefix = reinterpret_cast<float*>(cbase + off_lse_prefix);
        auto* md_suffix = reinterpret_cast<float2*>(cbase + off_md_suffix);
        auto* lse_suffix = reinterpret_cast<float*>(cbase + off_lse_suffix);

        TllmGenFmhaRunnerParams prefix_params = params;
        prefix_params.qPtr = q_tiled;
        prefix_params.oPtr = o_prefix;
        prefix_params.kvPageIdxPtr = prefix_pt;
        prefix_params.seqLensKvPtr = prefix_sl;
        prefix_params.cumSeqLensQPtr = prefix_cum_q;
        prefix_params.cumSeqLensKvPtr = nullptr;
        prefix_params.mBatchSize = max_splits;
        prefix_params.mMaxSeqLenQ = call->tokens;
        prefix_params.mSumOfSeqLensQ = static_cast<int64_t>(max_splits) * call->tokens;
        prefix_params.mMaxSeqLenKv = static_cast<int>(prefix_max_pages * call->page_size);
        prefix_params.mMaxNumPagesPerSeqKv = static_cast<int>(prefix_max_pages);
        prefix_params.qStrideTokens = call->q_heads * call->head_dim;
        prefix_params.qStrideHeads = call->head_dim;
        prefix_params.mMaskType = TrtllmGenAttentionMaskType::Dense;
        prefix_params.mKernelType = FmhaKernelType::Context;
        prefix_params.mTileScheduler = TileScheduler::Persistent;
        prefix_params.mMultiCtasKvMode = false;
        prefix_params.multiCtasKvCounterPtr = nullptr;
        prefix_params.multiCtasKvScratchPtr = arena + counter;
        prefix_params.softmaxStatsPtr = md_prefix;
        prefix_params.lsePtr = lse_prefix;
        prefix_params.lseStrideTokens = call->q_heads;
        prefix_params.lseStrideHeads = 1;

        TllmGenFmhaRunnerParams suffix_params = params;
        suffix_params.kvPageIdxPtr = suffix_pt;
        suffix_params.seqLensKvPtr = suffix_sl;
        suffix_params.softmaxStatsPtr = md_suffix;
        suffix_params.lsePtr = lse_suffix;
        suffix_params.lseStrideTokens = call->q_heads;
        suffix_params.lseStrideHeads = 1;

        const auto [p_ok, p_reason] = runner.isSupportedWithInfo(prefix_params);
        const auto [s_ok, s_reason] = runner.isSupportedWithInfo(suffix_params);
        if (p_ok && s_ok) {
          cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
          cascade_meta_init_kernel<<<1, 256, 0, cu_stream>>>(
              call->seq_lens, meta, static_cast<int32_t>(call->batch),
              static_cast<int32_t>(call->max_q_len), static_cast<int32_t>(call->page_size),
              static_cast<int32_t>(max_pages));
          cascade_find_common_kernel<<<static_cast<int32_t>(call->batch), 256, 0, cu_stream>>>(
              call->page_table, call->seq_lens, meta, static_cast<int32_t>(max_pages));
          cascade_finalize_context_kernel<<<1, 256, 0, cu_stream>>>(
              call->seq_lens, meta, prefix_cum_q, prefix_sl, suffix_sl,
              static_cast<int32_t>(call->batch), static_cast<int32_t>(call->tokens),
              static_cast<int32_t>(call->page_size), max_splits);
          const int64_t head_vecs = call->head_dim >> 3;
          const int32_t q_copy_blocks = std::min<int32_t>(
              sm_count,
              static_cast<int32_t>(
                  (static_cast<int64_t>(max_splits) * total_th * head_vecs + 255) / 256));
          cascade_copy_tables_and_q_kernel<<<
              static_cast<int32_t>(call->batch) + max_splits + q_copy_blocks, 256, 0, cu_stream>>>(
              reinterpret_cast<const uint16_t*>(call->query), call->page_table, suffix_sl, meta,
              suffix_pt, prefix_pt, q_tiled, static_cast<int32_t>(call->batch), max_splits,
              static_cast<int32_t>(call->tokens), static_cast<int32_t>(call->q_heads),
              static_cast<int32_t>(call->head_dim), call->q_stride_tokens, call->q_stride_heads,
              static_cast<int32_t>(call->page_size), static_cast<int32_t>(max_pages),
              static_cast<int32_t>(prefix_max_pages), q_copy_blocks);
          runner.run(prefix_params);
          runner.run(suffix_params);
          const int32_t total_th_i32 = static_cast<int32_t>(total_th);
          if (query_type == DATA_TYPE_BF16) {
            cascade_merge_o_lse_kernel<true><<<total_th_i32, 64, 0, cu_stream>>>(
                reinterpret_cast<uint16_t*>(call->out), o_prefix, lse_suffix, lse_prefix,
                call->seq_lens, meta, static_cast<int32_t>(call->tokens),
                static_cast<int32_t>(call->max_q_len), static_cast<int32_t>(call->q_heads),
                static_cast<int32_t>(call->head_dim), call->o_stride_tokens, call->o_stride_heads);
          } else {
            cascade_merge_o_lse_kernel<false><<<total_th_i32, 64, 0, cu_stream>>>(
                reinterpret_cast<uint16_t*>(call->out), o_prefix, lse_suffix, lse_prefix,
                call->seq_lens, meta, static_cast<int32_t>(call->tokens),
                static_cast<int32_t>(call->max_q_len), static_cast<int32_t>(call->q_heads),
                static_cast<int32_t>(call->head_dim), call->o_stride_tokens, call->o_stride_heads);
          }
          return 0;
        }
      }
    }

    const auto [supported, reason] = runner.isSupportedWithInfo(params);
    if (!supported) {
      return refuse_call(std::string("no trtllm-gen kernel for this call: ") + reason);
    }
    runner.run(params);
  } catch (const std::exception& failure) {
    return refuse_call(failure.what());
  }
  return 0;
}
