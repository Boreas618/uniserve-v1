// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a DeepGEMM SM100 Paged MQA Logits + Candidate MQA Logits + DeepSelect BF16 TopK
// wrapper for DeepSeek-V4.1-Flash.
//
// 1:1 port of `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh` adapted directly to HLSE's
// 16-plane compact KV context (`src_plane` packed MXFP4 index keys + 4B UE8M0 scales) with:
//   - Native `tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32` (`M=128, N=128, K=64`,
//     2 MMAs per K=128, 2x tensor-core throughput & half SMEM vs `kind::mxf8f6f4`),
//   - Host-built `CUtensorMap` descriptors (`tma_q`, `tma_sf_q`, `tma_weights`, 3D `tma_kv` with
//     `SWIZZLE_64B`) passed as `__grid_constant__` (zero device tensormap fences),
//   - `SPLIT_KV = 256` (2 math warpgroups = 256 math threads + 128 specialized threads = 384 thr),
//     `kNumQStages = 3`, `kNumKVStages = 10`, `kNumTmemStages = 3`, `warpgroup_reg_dealloc<56>` /
//     `warpgroup_reg_alloc<224>`,
//   - Hardware `cvt.rn.relu.bf16x2.f32` + `__hfma2` BF16 reduction & L2-resident BF16 logits,
//   - Balanced persistent `kNumSMs`-CTA schedule (`op=0`, 1 launch per ratio per step),
//   - Direct `#include` of DeepSelect `TopkSelectKernelBF16Normal` (`op=2`, in companion unit
//     `deepselect_topk_sm100.cu`).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

#ifndef DG_HOST_ASSERT
#define DG_HOST_ASSERT(cond) assert(cond)
#endif

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM100_ALL)
#pragma push_macro("__CUDA_ARCH__")
#undef __CUDA_ARCH__
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#pragma pop_macro("__CUDA_ARCH__")
#else
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#endif

#include "hlse_device.h"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#ifndef DG_INDEXER_SMS
#define DG_INDEXER_SMS 148
#endif

extern "C" int32_t hlse_plan_deepselect_topk_bf16(int device, char* err_buf, size_t err_cap);
extern "C" int32_t hlse_launch_deepselect_topk_bf16(
    int device,
    const void* scores_ptr,
    const int32_t* vis_lens_ptr,
    const int32_t* candidates_ptr,
    void* out_ptr,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint64_t score_stride,
    uint32_t topk,
    uint64_t cand_stride,
    bool page_transform,
    cudaStream_t stream,
    char* err_buf,
    size_t err_cap);

typedef struct hlse_deepgemm_indexer_call {
  const void* q_codes_ptr;     // *u8   [q_count, 32, 64] packed FP4 (op=1,3)
  const void* q_scales_ptr;    // *u8   [q_count, 32, 4]  packed UE8M0 (op=1,3)
  const void* weights_ptr;     // *bf16 [q_count, 32] (op=1,3)
  const void* src_plane_ptr;   // *bf16 [total_pages, 64, width] (op=1,3)
  const void* tables_ptr;      // *i32  [requests, pitch] (op=1,3)
  const void* slots_ptr;       // *i64  [tokens] (op=0)
  const void* positions_ptr;   // *i32  [tokens] (op=0)
  const void* offsets_ptr;     // *i32  [requests + 1] (op=0)
  const void* candidates_ptr;  // *i32  [q_count, max_blocks] (op=2 page_transform, op=3)
  void* meta_ptr;              // *u8   schedule metadata buffer (op=0 write, op=1,3 read)
  void* vis_lens_ptr;          // *i32  [2 * q_count] ([0..q_count): vis, [q_count..): cand_vis)
  void* scores_ptr;            // *bf16 [q_count, score_stride] (op=1,3 write, op=2 read)
  void* blk_max_ptr;           // *u32  [q_count, max_blocks] (op=1 emit_blkmax write)
  void* out_ptr;               // *i32  [q_count, topk] (op=2 write)
  int64_t total_pages;
  int64_t q_offset;
  int64_t q_count;
  int64_t requests;
  int64_t tokens;
  int64_t width;
  int64_t pitch;
  int64_t page_stride;
  int64_t key_off;
  int64_t capacity;
  int64_t score_stride;
  int64_t max_blocks;
  int64_t ratio;
  int64_t topk;
  int64_t op;
  int64_t flags;
  float scale;
  float _pad;
  char error[512];
} hlse_deepgemm_indexer_call;

static_assert(
    offsetof(hlse_deepgemm_indexer_call, error) == 248,
    "hlse_deepgemm_indexer_call::error offset must match deepgemm_indexer_sm100_build.py");
static_assert(
    sizeof(hlse_deepgemm_indexer_call) == 760,
    "hlse_deepgemm_indexer_call size must match deepgemm_indexer_sm100_build.py");

namespace {

using namespace deep_gemm;

static constexpr uint32_t kNumSMs = static_cast<uint32_t>(DG_INDEXER_SMS);
static constexpr uint32_t kNumHeads = 32u;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kBlockQ = 6u;
static constexpr uint32_t kSplitKV = 256u;
static constexpr uint32_t kNumQStages = 2u;
static constexpr uint32_t kNumKVStages = 10u;
static constexpr uint32_t kNumTmemStages = 2u;
static constexpr uint32_t kNumMathWarpGroups = 2u;
static constexpr uint32_t kNumMathThreads = kNumMathWarpGroups * 128u;
static constexpr uint32_t kNumSpecThreads = 128u;
static constexpr uint32_t kNumTotalThreads = kNumMathThreads + kNumSpecThreads;
static constexpr uint32_t kMaxReqChunkQ = kBlockQ;
static constexpr uint32_t kMetaThreads = 1024u;
static constexpr uint32_t kCandCapShort = 16384u;

// Metadata buffer layout (all 16-byte aligned):
//   [0 .. 16)                                       : MetaHeader (max_vis, num_chunks, is_short, pad)
//   [16 .. 16 + (kNumSMs + 1) * 8)                  : uint2 schedule[kNumSMs + 1] = {chunk_idx, kv_split_idx}
//   aligned16(above) .. + max_chunks * sizeof(ReqChunk) : ReqChunk chunks[]
struct alignas(16) MetaHeader {
  uint32_t max_vis;
  uint32_t num_chunks;
  uint32_t is_short;
  uint32_t _pad;
};

struct alignas(16) ReqChunk {
  uint32_t q_start;        // local query token start in [0 .. q_count)
  uint32_t q_len;          // valid query tokens in [1 .. kMaxReqChunkQ]
  uint32_t req_id;         // index into tables[req_id, :]
  uint32_t num_kv_splits;  // ceil(req_max_vis / kSplitKV)
  uint32_t num_kv_pages;   // ceil(req_max_vis / PAGE_KV)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

static constexpr size_t kScheduleOffset = sizeof(MetaHeader);
static constexpr size_t kChunksOffset =
    ((kScheduleOffset + static_cast<size_t>(kNumSMs + 1u) * sizeof(uint2)) + 15u) & ~size_t{15u};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  uint32_t bits = __float_as_uint(v);
  return (bits >> 31) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int32_t ld_g_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int64_t ld_g_i64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ld_g_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ld_g_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_g_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_g_bf16(const __nv_bfloat16* p) {
  uint16_t raw;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(p));
  return __ushort_as_bfloat16(raw);
}

__device__ __forceinline__ ReqChunk ld_g_chunk(const ReqChunk* p) {
  const uint4 a = ld_g_u4(p);
  const uint4 b = ld_g_u4(reinterpret_cast<const uint8_t*>(p) + 16u);
  ReqChunk rc{};
  rc.q_start = a.x;
  rc.q_len = a.y;
  rc.req_id = a.z;
  rc.num_kv_splits = a.w;
  rc.num_kv_pages = b.x;
  rc._pad0 = b.y;
  rc._pad1 = b.z;
  rc._pad2 = b.w;
  return rc;
}

// ---------------------------------------------------------------------------
// Op 0: Balanced persistent SM100 schedule metadata kernel (1 CTA, 1024 thr)
// ---------------------------------------------------------------------------
template <uint32_t kRatio>
__global__ void __launch_bounds__(kMetaThreads, 1) hlse_paged_mqa_metadata_kernel(
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint8_t* __restrict__ meta_ptr,
    int32_t* __restrict__ vis_lens_ptr,
    uint32_t q_offset,
    uint32_t q_count,
    uint32_t requests,
    uint32_t tokens,
    uint32_t capacity,
    uint32_t topk,
    uint32_t cand_cap) {
  static constexpr uint32_t kPageKV = 64u / kRatio;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  __shared__ uint32_t s_warp[32];
  __shared__ uint32_t s_max_vis;
  __shared__ uint32_t s_num_chunks;
  __shared__ uint32_t s_req_lo[kMetaThreads];
  __shared__ uint32_t s_req_hi[kMetaThreads];
  __shared__ uint32_t s_req_max_vis[kMetaThreads];

  asm volatile("griddepcontrol.wait;" : : : "memory");

  // Phase 1: compute per-token `vis_lens` and `cand_vis_lens` (stored at `vis_lens + q_count`)
  // plus batch `max_vis`.
  uint32_t local_max = 0u;
  for (uint32_t q = tid; q < q_count; q += kMetaThreads) {
    const uint32_t tok = q_offset + q;
    uint32_t vis = 0u;
    if (tok < tokens) {
      const int64_t sl = ld_g_i64(slots_ptr + tok);
      const int32_t ps = ld_g_i32(positions_ptr + tok);
      if (sl >= 0 && ps >= 0) {
        const uint32_t raw = static_cast<uint32_t>(ps + 1) / kRatio;
        vis = (raw < capacity) ? raw : capacity;
      }
    }
    vis_lens_ptr[q] = static_cast<int32_t>(vis);
    const uint32_t cvis = (vis <= cand_cap) ? vis : cand_cap;
    vis_lens_ptr[q_count + q] = static_cast<int32_t>(cvis);
    if (vis > local_max) local_max = vis;
  }
  // Warp & CTA max reduction for `max_vis`.
  #pragma unroll
  for (uint32_t d = 16u; d >= 1u; d >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, local_max, d);
    if (other > local_max) local_max = other;
  }
  if (lane == 0u) s_warp[warp] = local_max;
  __syncthreads();
  if (warp == 0u) {
    uint32_t v = s_warp[lane];
    #pragma unroll
    for (uint32_t d = 16u; d >= 1u; d >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (other > v) v = other;
    }
    if (lane == 0u) s_max_vis = v;
  }

  // Parallel prefetch of per-request `[lo, hi)` and short-request `r_max_vis` into SMEM so Phase 2
  // avoids serialized global loads on decode/verify batches (`requests <= kMetaThreads`).
  const uint32_t q_hi = (q_offset + q_count < tokens) ? (q_offset + q_count) : tokens;
  if (requests <= kMetaThreads && tid < requests) {
    const uint32_t r_lo = static_cast<uint32_t>(ld_g_i32(offsets_ptr + tid));
    const uint32_t r_hi =
        (tid + 1u < requests) ? static_cast<uint32_t>(ld_g_i32(offsets_ptr + tid + 1u)) : tokens;
    const uint32_t lo = (r_lo > q_offset) ? r_lo : q_offset;
    const uint32_t hi = (r_hi < q_hi) ? r_hi : q_hi;
    s_req_lo[tid] = lo;
    s_req_hi[tid] = hi;
    uint32_t rm = 0u;
    if (lo < hi && (hi - lo) <= kMaxReqChunkQ) {
      for (uint32_t t = lo; t < hi; ++t) {
        const uint32_t v = static_cast<uint32_t>(ld_g_i32(vis_lens_ptr + (t - q_offset)));
        if (v > rm) rm = v;
      }
    }
    s_req_max_vis[tid] = rm;
  }
  __syncthreads();

  auto* header = reinterpret_cast<MetaHeader*>(meta_ptr);
  auto* schedule = reinterpret_cast<uint2*>(meta_ptr + kScheduleOffset);
  auto* chunks = reinterpret_cast<ReqChunk*>(meta_ptr + kChunksOffset);

  // Phase 2: build compact `ReqChunk` list (`q_len <= kMaxReqChunkQ == kBlockQ`, so every chunk is
  // exactly 1 Q-block and visits each KV page once) and exact split-count prefix sums.
  if (tid == 0u) {
    uint32_t n_chunks = 0u;
    uint32_t total_splits = 0u;
    for (uint32_t r = 0u; r < requests; ++r) {
      uint32_t lo, hi;
      if (requests <= kMetaThreads) {
        lo = s_req_lo[r];
        hi = s_req_hi[r];
      } else {
        const uint32_t r_lo = static_cast<uint32_t>(ld_g_i32(offsets_ptr + r));
        const uint32_t r_hi =
            (r + 1u < requests) ? static_cast<uint32_t>(ld_g_i32(offsets_ptr + r + 1u)) : tokens;
        lo = (r_lo > q_offset) ? r_lo : q_offset;
        hi = (r_hi < q_hi) ? r_hi : q_hi;
      }
      if (lo >= hi) continue;

      if (requests <= kMetaThreads && (hi - lo) <= kMaxReqChunkQ) {
        const uint32_t r_max_vis = s_req_max_vis[r];
        if (r_max_vis <= topk) continue;
        const uint32_t n_splits = (r_max_vis + kSplitKV - 1u) / kSplitKV;
        const uint32_t n_pages = (r_max_vis + kPageKV - 1u) / kPageKV;
        total_splits += n_splits;
        ReqChunk rc{};
        rc.q_start = lo - q_offset;
        rc.q_len = hi - lo;
        rc.req_id = r;
        rc.num_kv_splits = n_splits;
        rc.num_kv_pages = n_pages;
        rc._pad0 = total_splits;
        chunks[n_chunks++] = rc;
        continue;
      }

      for (uint32_t c_lo = lo; c_lo < hi; c_lo += kMaxReqChunkQ) {
        const uint32_t c_hi = (c_lo + kMaxReqChunkQ < hi) ? (c_lo + kMaxReqChunkQ) : hi;
        const uint32_t q_start = c_lo - q_offset;
        const uint32_t q_len = c_hi - c_lo;
        uint32_t r_max_vis = 0u;
        for (uint32_t i = 0u; i < q_len; ++i) {
          const uint32_t v = static_cast<uint32_t>(ld_g_i32(vis_lens_ptr + q_start + i));
          if (v > r_max_vis) r_max_vis = v;
        }
        if (r_max_vis <= topk) continue;
        const uint32_t n_splits = (r_max_vis + kSplitKV - 1u) / kSplitKV;
        const uint32_t n_pages = (r_max_vis + kPageKV - 1u) / kPageKV;
        total_splits += n_splits;
        ReqChunk rc{};
        rc.q_start = q_start;
        rc.q_len = q_len;
        rc.req_id = r;
        rc.num_kv_splits = n_splits;
        rc.num_kv_pages = n_pages;
        rc._pad0 = total_splits;
        chunks[n_chunks++] = rc;
      }
    }
    s_num_chunks = n_chunks;
    header->max_vis = s_max_vis;
    header->num_chunks = n_chunks;
    header->is_short = (s_max_vis <= cand_cap) ? 1u : 0u;
    header->_pad = total_splits;
  }
  __syncthreads();

  // Phase 3: binary-search partition exact `total_splits` evenly across `kNumSMs` SMs in parallel.
  const uint32_t n_chunks = s_num_chunks;
  const uint32_t total_splits = (n_chunks > 0u) ? chunks[n_chunks - 1u]._pad0 : 0u;
  const uint32_t q_div = total_splits / kNumSMs;
  const uint32_t rem = total_splits % kNumSMs;
  for (uint32_t sm_idx = tid; sm_idx <= kNumSMs; sm_idx += kMetaThreads) {
    const uint32_t w = sm_idx * q_div + (sm_idx < rem ? sm_idx : rem);
    uint32_t lo = 0u, hi = n_chunks;
    while (lo < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      if (chunks[mid]._pad0 <= w) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    uint2 entry;
    if (lo < n_chunks) {
      const uint32_t prev = (lo == 0u) ? 0u : chunks[lo - 1u]._pad0;
      entry.x = lo;
      entry.y = w - prev;
    } else {
      entry.x = n_chunks;
      entry.y = 0u;
    }
    schedule[sm_idx] = entry;
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// Device persistent scheduler (every ReqChunk fits in 1 Q-block of <= kBlockQ tokens)
// ---------------------------------------------------------------------------
struct HLSEPagedScheduler {
  const ReqChunk* chunks;
  const int32_t* tables;
  uint32_t pitch;
  uint32_t num_chunks;
  uint32_t total_pages;

  uint32_t cur_chunk_idx;
  ReqChunk cur;
  uint32_t cur_kv_split_base;
  uint32_t end_chunk_idx;
  uint32_t end_kv_split_idx;
  bool done;

  uint32_t cur_q_token_base;
  uint32_t cur_num_block_tokens;
  uint32_t cur_req_id;
  uint32_t cur_num_kv_pages;

  CUTLASS_DEVICE HLSEPagedScheduler(
      uint32_t sm_idx,
      const uint8_t* meta_ptr,
      const int32_t* tables_ptr,
      uint32_t pitch_,
      uint32_t total_pages_)
      : chunks(reinterpret_cast<const ReqChunk*>(meta_ptr + kChunksOffset)),
        tables(tables_ptr),
        pitch(pitch_),
        num_chunks(ld_g_u32(&reinterpret_cast<const MetaHeader*>(meta_ptr)->num_chunks)),
        total_pages(total_pages_) {
    const auto* sched = reinterpret_cast<const uint2*>(meta_ptr + kScheduleOffset);
    const uint2 start = ld_g_u2(sched + sm_idx);
    const uint2 end = ld_g_u2(sched + sm_idx + 1u);
    cur_chunk_idx = start.x;
    cur_kv_split_base = start.y;
    end_chunk_idx = end.x;
    end_kv_split_idx = end.y;
    done = (cur_chunk_idx >= num_chunks) ||
           (cur_chunk_idx == end_chunk_idx && cur_kv_split_base >= end_kv_split_idx);
    if (!done) {
      cur = ld_g_chunk(chunks + cur_chunk_idx);
    }
    cur_q_token_base = 0u;
    cur_num_block_tokens = 1u;
    cur_req_id = 0u;
    cur_num_kv_pages = 0u;
  }

  CUTLASS_DEVICE bool next_q_block(uint32_t& kv_split_base, uint32_t& num_kv_splits) {
    if (done) return false;
    const uint32_t upper =
        (cur_chunk_idx == end_chunk_idx) ? end_kv_split_idx : cur.num_kv_splits;
    cur_q_token_base = cur.q_start;
    cur_num_block_tokens = cur.q_len;
    cur_req_id = cur.req_id;
    cur_num_kv_pages = cur.num_kv_pages;
    kv_split_base = cur_kv_split_base;
    num_kv_splits = upper - cur_kv_split_base;

    if (cur_chunk_idx == end_chunk_idx) {
      done = true;
    } else {
      ++cur_chunk_idx;
      cur_kv_split_base = 0u;
      if (cur_chunk_idx >= num_chunks ||
          (cur_chunk_idx == end_chunk_idx && end_kv_split_idx == 0u)) {
        done = true;
      } else {
        cur = ld_g_chunk(chunks + cur_chunk_idx);
      }
    }
    return true;
  }

  CUTLASS_DEVICE int32_t get_page_coord(uint32_t page_offset) const {
    if (page_offset >= cur_num_kv_pages || page_offset >= pitch) {
      return static_cast<int32_t>(total_pages);
    }
    const int32_t pg = ld_g_i32(tables + static_cast<size_t>(cur_req_id) * pitch + page_offset);
    return (pg >= 0 && static_cast<uint32_t>(pg) < total_pages) ? pg
                                                                : static_cast<int32_t>(total_pages);
  }
};

template <uint32_t kCandidate, typename Fn>
CUTLASS_DEVICE void dispatch_block_tokens(uint32_t num_block_tokens, Fn&& fn) {
  if constexpr (kCandidate <= 1u) {
    fn(cute::Int<1>{});
  } else if (num_block_tokens >= kCandidate) {
    fn(cute::Int<kCandidate>{});
  } else {
    dispatch_block_tokens<kCandidate - 1u>(num_block_tokens, static_cast<Fn&&>(fn));
  }
}

// ---------------------------------------------------------------------------
// Op 1: 1:1 SM100 DeepGEMM Paged MQA Logits (`kind::mxf4`, `SPLIT_KV=256`,
//       `kNumKVStages=10`, `kNumTmemStages=3`, BF16 reduction & BF16 output)
// ---------------------------------------------------------------------------
template <uint32_t kRatio, bool kEmitBlkMax, bool kCheckShort>
__global__ __launch_bounds__(kNumTotalThreads, 1) void hlse_sm100_paged_mqa_logits_kernel(
    const uint8_t* __restrict__ meta_ptr,
    const int32_t* __restrict__ vis_lens_ptr,
    const int32_t* __restrict__ tables_ptr,
    const uint8_t* __restrict__ sf_kv_base,
    nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ blk_max_ptr,
    uint32_t logits_stride,
    uint32_t blk_stride,
    uint32_t pitch,
    uint32_t total_pages,
    uint64_t kv_row_bytes,
    uint64_t kv_page_bytes,
    float scale,
    const __grid_constant__ cute::TmaDescriptor tensor_map_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  using qk_dtype_t = cutlass::float_e2m1_t;
  using reduce_dtype_t = __nv_bfloat16;
  static constexpr uint32_t kPageKV = 64u / kRatio;
  static constexpr uint32_t kNumPagesPerSplit = kSplitKV / kPageKV;
  static constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4u;
  static constexpr uint32_t UMMA_M = 128u;
  static constexpr uint32_t BLOCK_QH = kBlockQ * kNumHeads;
  static constexpr uint32_t UMMA_N = BLOCK_QH;
  static constexpr uint32_t UMMA_K = 64u;
  static constexpr uint32_t kPackFactor = 2u;
  static constexpr uint32_t kQKSwizzleMode = kHeadDim / kPackFactor;  // 64
  static constexpr uint32_t kNumQKBytesPerToken = kHeadDim / 2u;      // 64
  static constexpr uint32_t kNumUTCCPAlignedElems = 128u;
  static constexpr uint32_t kNumSFQ = math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems);  // 256
  static constexpr uint32_t kNumSFKV = kSplitKV;  // 256
  static constexpr uint32_t SMEM_Q_SIZE = BLOCK_QH * kNumQKBytesPerToken;
  static constexpr uint32_t SMEM_SF_Q_SIZE = BLOCK_QH * sizeof(uint32_t);
  static constexpr uint32_t SMEM_W_SIZE = kBlockQ * kNumHeads * sizeof(reduce_dtype_t);
  static constexpr uint32_t SMEM_KV_SIZE = kSplitKV * kNumQKBytesPerToken;

  using SharedStorage = layout::MQALogitsSharedStorage<
      kNumHeads,
      kHeadDim,
      true,
      kBlockQ,
      kSplitKV,
      kNumQStages,
      kNumKVStages,
      kNumTmemStages,
      qk_dtype_t,
      reduce_dtype_t>;
  extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
  auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

  constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;               // 384
  constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;                    // 384
  constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumSFQ / 32u;   // 392
  constexpr uint32_t kNumTmemCols =
      utils::get_num_aligned_tmem_cols<kTmemStartColOfSFKV + kNumSFKV / 32u>();  // 512
  static_assert(kNumTmemCols <= 512u, "TMEM overflow");

  const uint32_t sm_idx = blockIdx.x;
  const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
  const uint32_t lane_idx = ptx::get_lane_idx();

  if (warp_idx == kSpecWarpStart) {
    cute::prefetch_tma_descriptor(&tensor_map_q);
    cute::prefetch_tma_descriptor(&tensor_map_sf_q);
    cute::prefetch_tma_descriptor(&tensor_map_weights);
    cute::prefetch_tma_descriptor(&tensor_map_kv);
  }

  asm volatile("griddepcontrol.wait;" : : : "memory");

  const auto* hdr = reinterpret_cast<const MetaHeader*>(meta_ptr);
  const uint32_t hdr_is_short = ld_g_u32(&hdr->is_short);
  if constexpr (kCheckShort) {
    if (hdr_is_short == 0u) {
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
      return;
    }
  }
  if (ld_g_u32(&hdr->num_chunks) == 0u) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  if (warp_idx == kSpecWarpStart + 1u && cute::elect_one_sync()) {
    #pragma unroll
    for (uint32_t i = 0u; i < kNumQStages; ++i) {
      smem.full_q_barriers[i].init(1u);
      smem.empty_q_barriers[i].init(kNumMathThreads + 32u);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < kNumKVStages; ++i) {
      // All 32 lanes of warp 9 arrive on `full_kv_barriers` (lane 0 also sets TMA tx bytes);
      // UMMA arrives on `empty_kv_barriers` once done reading both `smem_kv` and `smem_sf_kv`.
      smem.full_kv_barriers[i].init(32u);
      smem.empty_kv_barriers[i].init(1u);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < kNumTmemStages; ++i) {
      smem.full_tmem_barriers[i].init(1u);
      smem.empty_tmem_barriers[i].init(128u);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncwarp();

  if (warp_idx == kSpecWarpStart + 2u) {
    cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
  }
  __syncthreads();

  RingPipeline<kNumQStages> q_pipeline;
  RingPipeline<kNumKVStages> kv_pipeline;
  RingPipeline<kNumTmemStages> tmem_pipeline;

  constexpr uint32_t kNumSpecRegs = 56u;
  constexpr uint32_t kNumMathRegs = 224u;
  static_assert(kNumMathRegs * kNumMathWarpGroups + kNumSpecRegs <= 512u, "reg pool");

  if (warp_idx == kSpecWarpStart) {
    // Warp 8: Q, SF_Q, Weights 2D TMA producer
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecRegs>();
    if (cute::elect_one_sync()) {
      HLSEPagedScheduler scheduler(sm_idx, meta_ptr, tables_ptr, pitch, total_pages);
      uint32_t kv_base, num_kv_splits;
      while (scheduler.next_q_block(kv_base, num_kv_splits)) {
        CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
        smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1u);

        const uint32_t q_token_base = scheduler.cur_q_token_base;
        cute::SM90_TMA_LOAD_2D::copy(
            &tensor_map_q,
            reinterpret_cast<uint64_t*>(&smem.full_q_barriers[q_stage_idx]),
            static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
            smem.smem_q[q_stage_idx],
            0,
            q_token_base * kNumHeads);
        cute::SM90_TMA_LOAD_2D::copy(
            &tensor_map_sf_q,
            reinterpret_cast<uint64_t*>(&smem.full_q_barriers[q_stage_idx]),
            static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
            smem.smem_sf_q[q_stage_idx],
            0,
            q_token_base);
        cute::SM90_TMA_LOAD_2D::copy(
            &tensor_map_weights,
            reinterpret_cast<uint64_t*>(&smem.full_q_barriers[q_stage_idx]),
            static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
            smem.smem_weights[q_stage_idx],
            0,
            q_token_base);
        smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(
            SMEM_Q_SIZE + SMEM_SF_Q_SIZE + SMEM_W_SIZE);
      }
    }
    __syncwarp();
  } else if (warp_idx == kSpecWarpStart + 1u) {
    // Warp 9: KV 3D TMA producer (lane 0) + 32-lane direct UTCCP-transposed `sf_kv` loader
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecRegs>();
    HLSEPagedScheduler scheduler(sm_idx, meta_ptr, tables_ptr, pitch, total_pages);
    uint32_t kv_base, num_kv_splits;
    while (scheduler.next_q_block(kv_base, num_kv_splits)) {
      uint32_t cached_page_base = 0xFFFFFFFFu;
      int32_t cached_page_coord = static_cast<int32_t>(total_pages);
      #pragma unroll 1
      for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
        const uint32_t kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
        if (kv_page_base < cached_page_base ||
            kv_page_base + kNumPagesPerSplit > cached_page_base + 32u) {
          cached_page_base = (kv_page_base / 32u) * 32u;
          cached_page_coord = scheduler.get_page_coord(cached_page_base + lane_idx);
        }

        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
        if (cute::elect_one_sync()) {
          smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1u);
        }
        __syncwarp();

        int32_t page_coords[kNumPagesPerSplit];
        #pragma unroll
        for (uint32_t p = 0u; p < kNumPagesPerSplit; ++p) {
          const int src_lane = static_cast<int>(kv_page_base - cached_page_base + p);
          page_coords[p] = __shfl_sync(0xFFFFFFFFu, cached_page_coord, src_lane);
        }

        if (lane_idx == 0u) {
          #pragma unroll
          for (uint32_t p = 0u; p < kNumPagesPerSplit; ++p) {
            cute::SM90_TMA_LOAD_3D::copy(
                &tensor_map_kv,
                reinterpret_cast<uint64_t*>(&smem.full_kv_barriers[kv_stage_idx]),
                static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST),
                reinterpret_cast<uint8_t*>(smem.smem_kv[kv_stage_idx]) +
                    p * kPageKV * kNumQKBytesPerToken,
                0,
                0,
                page_coords[p]);
          }
        }

        // Issue all 8 UE8M0 scale loads before storing to SMEM (2x MLP) directly into
        // UTCCP-transposed `smem_sf_kv` layout.
        uint32_t vals[2][4];
        #pragma unroll
        for (uint32_t b = 0u; b < 2u; ++b) {
          #pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t sub_base = b * 128u + i * 32u;
            const uint32_t pg_local = sub_base / kPageKV;
            const uint32_t row_in_pg = (sub_base % kPageKV) + lane_idx;
            const int32_t phys_pg = page_coords[pg_local];
            if (static_cast<uint32_t>(phys_pg) < total_pages) {
              const uint8_t* p_sf = sf_kv_base +
                                    static_cast<uint64_t>(phys_pg) * kv_page_bytes +
                                    static_cast<uint64_t>(row_in_pg) * kv_row_bytes;
              vals[b][i] = ld_g_u32(reinterpret_cast<const uint32_t*>(p_sf));
            } else {
              vals[b][i] = 0x7F7F7F7Fu;
            }
          }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 2u; ++b) {
          ptx::st_shared(
              smem.smem_sf_kv[kv_stage_idx] + b * 128u + lane_idx * 4u,
              vals[b][0],
              vals[b][1],
              vals[b][2],
              vals[b][3]);
        }
        cutlass::arch::fence_view_async_shared();

        if (lane_idx == 0u) {
          smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE);
        } else {
          smem.full_kv_barriers[kv_stage_idx].arrive();
        }
        __syncwarp();
      }
    }
  } else if (warp_idx == kSpecWarpStart + 2u) {
    // Warp 10: UTCCP scale copy + `SM100_MMA_MXF4_SS` (`M=128, N=128, K=64`)
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecRegs>();
    auto utccp_transpose_128 = [&](uint32_t* smem_ptr) {
      uint32_t vals[4];
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        vals[i] = ptx::ld_shared(smem_ptr + i * 32u + lane_idx);
      }
      __syncwarp();
      ptx::st_shared(smem_ptr + lane_idx * 4u, vals[0], vals[1], vals[2], vals[3]);
    };

    auto sf_desc = mma::sm100::make_sf_desc(nullptr);
    HLSEPagedScheduler scheduler(sm_idx, meta_ptr, tables_ptr, pitch, total_pages);
    uint32_t kv_base, num_kv_splits;
    while (scheduler.next_q_block(kv_base, num_kv_splits)) {
      CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
      smem.full_q_barriers[q_stage_idx].wait(q_phase);

      #pragma unroll
      for (uint32_t i = 0u; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
        auto* smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
        if (i * kNumUTCCPAlignedElems + 64u >= UMMA_N) {
          uint32_t vals[4];
          vals[0] = ptx::ld_shared(smem_ptr + lane_idx);
          vals[1] = ptx::ld_shared(smem_ptr + 32u + lane_idx);
          vals[2] = 0x7F7F7F7Fu;
          vals[3] = 0x7F7F7F7Fu;
          __syncwarp();
          ptx::st_shared(smem_ptr + lane_idx * 4u, vals[0], vals[1], vals[2], vals[3]);
        } else {
          utccp_transpose_128(smem_ptr);
        }
      }
      cutlass::arch::fence_view_async_shared();
      if (cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0u; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
          mma::sm100::replace_smem_desc_addr(
              sf_desc, smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems);
          cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFQ + i * 4u);
        }
      }
      __syncwarp();

      for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

        if (cute::elect_one_sync()) {
          #pragma unroll
          for (uint32_t i = 0u; i < kNumSFKV / kNumUTCCPAlignedElems; ++i) {
            auto* smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
            mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
            cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFKV + i * 4u);
          }

          const auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
              qk_dtype_t,
              qk_dtype_t,
              float,
              cutlass::float_ue8m0_t,
              UMMA_M,
              UMMA_N,
              cute::UMMA::Major::K,
              cute::UMMA::Major::K>();

          #pragma unroll
          for (uint32_t i = 0u; i < kNumMathWarpGroups; ++i) {
            CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
            const uint32_t tmem_addr = tmem_stage_idx * UMMA_N;
            smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1u);
            ptx::tcgen05_after_thread_sync();

            #pragma unroll
            for (uint32_t k = 0u; k < kHeadDim / UMMA_K; ++k) {
              const auto runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(
                  instr_desc, k * kPackFactor, k * kPackFactor);
              const auto a_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                      smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
              const auto b_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kQKSwizzleMode>(
                      smem.smem_q[q_stage_idx], 0, k * UMMA_K);
              ptx::SM100_MMA_MXF4_SS::fma(
                  a_desc,
                  b_desc,
                  tmem_addr,
                  k,
                  runtime_instr_desc,
                  kTmemStartColOfSFKV + i * 4u,
                  kTmemStartColOfSFQ);
            }
            ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
          }
        }
        __syncwarp();
        cutlass::arch::umma_arrive(
            reinterpret_cast<uint64_t*>(&smem.empty_kv_barriers[kv_stage_idx]));
      }
      smem.empty_q_barriers[q_stage_idx].arrive();
    }
  } else if (warp_idx == kSpecWarpStart + 3u) {
    cutlass::arch::warpgroup_reg_dealloc<kNumSpecRegs>();
  } else {
    // Warps 0..7: 2 Math WarpGroups (256 threads), BF16 ReLU + weighted head reduction -> BF16 logits
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegs>();
    const uint32_t math_wg_idx = warp_idx / 4u;
    const uint32_t math_thread_idx = warp_idx * 32u + lane_idx;
    tmem_pipeline.advance(math_wg_idx);

    const nv_bfloat162 scale2 = __float2bfloat162_rn(scale);
    const bool emit_blk_active = kEmitBlkMax && (hdr_is_short == 0u);

    nv_bfloat162 weights[kBlockQ][kNumHeads / 2u];
    uint32_t q_vis[kBlockQ];
    float accum[kNumHeads];

    HLSEPagedScheduler scheduler(sm_idx, meta_ptr, tables_ptr, pitch, total_pages);
    uint32_t kv_base, num_kv_splits;
    while (scheduler.next_q_block(kv_base, num_kv_splits)) {
      CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
      smem.full_q_barriers[q_stage_idx].wait(q_phase);

      const uint32_t q_base = scheduler.cur_q_token_base;
      const auto process_q_block = [&](auto num_valid_tokens_t) {
        constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;
        #pragma unroll
        for (uint32_t i = 0u; i < kNumValidTokens; ++i) {
          if constexpr (kEmitBlkMax) {
            q_vis[i] = static_cast<uint32_t>(ld_g_i32(vis_lens_ptr + q_base + i));
          }
          const auto* packed_row = reinterpret_cast<const uint32_t*>(
              smem.smem_weights[q_stage_idx] + i * kNumHeads);
          #pragma unroll
          for (uint32_t j = 0u; j < kNumHeads / 2u; ++j) {
            const uint32_t packed = ptx::ld_shared(packed_row + j);
            const nv_bfloat162 w =
                ptx::exchange(*reinterpret_cast<const nv_bfloat162*>(&packed), 0);
            weights[i][j] = __hmul2(w, scale2);
          }
        }

        for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
          const uint32_t kv_offset = (kv_base + kv_split_idx) * kSplitKV + math_thread_idx;

          CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
          smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
          ptx::tcgen05_after_thread_sync();

          #pragma unroll
          for (uint32_t i = 0u; i < kNumValidTokens; ++i) {
            const uint32_t tmem_addr = tmem_stage_idx * UMMA_N + i * kNumHeads;
            ptx::tmem_load_32dp32b<32>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
            cutlass::arch::fence_view_async_tmem_load();

            if (i == kNumValidTokens - 1u) {
              ptx::tcgen05_before_thread_sync();
              smem.empty_tmem_barriers[tmem_stage_idx].arrive();
            }

            nv_bfloat162 sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
            nv_bfloat162 sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t j = 0u; j < kNumHeads; j += 4u) {
              const auto a0 = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1u]));
              const auto a1 = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j + 2u], accum[j + 3u]));
              sum_0 = __hfma2(a0, weights[i][j >> 1], sum_0);
              sum_1 = __hfma2(a1, weights[i][(j + 2u) >> 1], sum_1);
            }
            const nv_bfloat162 sum = __hadd2_rn(sum_0, sum_1);
            const nv_bfloat16 reduced = __hadd_rn(sum.x, sum.y);

            const uint64_t row_off = static_cast<uint64_t>(q_base + i) * logits_stride;
            if constexpr (kEmitBlkMax) {
              const bool valid = (kv_offset < q_vis[i]);
              if (valid) {
                logits[row_off + kv_offset] = reduced;
              }
              if (emit_blk_active) {
                float v = valid ? __bfloat162float(reduced) : -INFINITY;
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8));
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8));
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8));
                if ((lane_idx & 7u) == 0u && valid) {
                  blk_max_ptr[static_cast<uint64_t>(q_base + i) * blk_stride + (kv_offset >> 3)] =
                      float_to_ordered_u32(v);
                }
              }
            } else {
              // `logits_stride` is 512-aligned (>= ceil(max_vis / 256) * 256) and DeepSelect
              // bounds every row by `vis_lens_ptr`, matching upstream `sm100_mqa_logits.cuh:587`.
              logits[row_off + kv_offset] = reduced;
            }
          }
        }
      };

      dispatch_block_tokens<kBlockQ>(scheduler.cur_num_block_tokens, process_q_block);
      cutlass::arch::fence_view_async_shared();
      smem.empty_q_barriers[q_stage_idx].arrive();
    }

    cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
    if (warp_idx == 0u) {
      cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)meta_ptr;
  (void)vis_lens_ptr;
  (void)tables_ptr;
  (void)sf_kv_base;
  (void)logits;
  (void)blk_max_ptr;
  (void)logits_stride;
  (void)blk_stride;
  (void)pitch;
  (void)total_pages;
  (void)kv_row_bytes;
  (void)kv_page_bytes;
  (void)scale;
  (void)tensor_map_q;
  (void)tensor_map_sf_q;
  (void)tensor_map_kv;
  (void)tensor_map_weights;
#endif
}

// ---------------------------------------------------------------------------
// Op 3: Long-context (`max_vis > 16384`) Candidate-Block MQA Logits (`kind::mxf4`)
//       Scores ONLY the <= 2048 candidate blocks (`16384` entries) selected by layer 20,
//       emitting BF16 scores for DeepSelect `page_transform = true`. Early-exits when
//       `meta->is_short != 0`.
// ---------------------------------------------------------------------------
static constexpr uint32_t kCandKVStages = 6u;
static constexpr uint32_t kCandTmemStages = 2u;
static constexpr uint32_t kCandSplitKV = 128u;  // 16 candidate blocks of 8 rows
static constexpr uint32_t kCandBlocksPerSplit = 16u;

struct alignas(512) CandSharedStorage {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  alignas(512) cutlass::float_e2m1_t smem_q[32u * 64u];
  alignas(512) cutlass::float_e2m1_t smem_kv[kCandKVStages][kCandSplitKV * 64u];
  alignas(128) uint32_t smem_sf_q[128u];
  alignas(128) uint32_t smem_sf_kv[kCandKVStages][kCandSplitKV];
  alignas(128) __nv_bfloat16 smem_weights[32u];
  alignas(16) int32_t smem_blk_ids[kCandKVStages][kCandBlocksPerSplit];
  Barrier full_kv_bar[kCandKVStages];
  Barrier empty_kv_bar[kCandKVStages];
  Barrier full_tmem_bar[kCandTmemStages];
  Barrier empty_tmem_bar[kCandTmemStages];
  uint32_t tmem_ptr;
};

__global__ __launch_bounds__(256, 2) void hlse_sm100_cand_mqa_logits_kernel(
    const uint8_t* __restrict__ meta_ptr,
    const int32_t* __restrict__ vis_lens_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const int32_t* __restrict__ candidates_ptr,
    const uint8_t* __restrict__ q_codes_ptr,
    const uint32_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ weights_ptr,
    const uint8_t* __restrict__ sf_kv_base,
    nv_bfloat16* __restrict__ logits,
    uint32_t q_offset,
    uint32_t q_count,
    uint32_t requests,
    uint32_t logits_stride,
    uint32_t topk_blocks,
    uint32_t pitch,
    uint32_t total_pages,
    uint64_t kv_row_bytes,
    uint64_t kv_page_bytes,
    float scale,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv_cblock) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const auto* hdr = reinterpret_cast<const MetaHeader*>(meta_ptr);
  if (ld_g_u32(&hdr->is_short) != 0u) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  extern __shared__ __align__(512) uint8_t raw_smem[];
  auto& smem = *reinterpret_cast<CandSharedStorage*>(raw_smem);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_idx = tid >> 5;
  const uint32_t lane_idx = tid & 31u;

  constexpr uint32_t UMMA_M = 128u;
  constexpr uint32_t UMMA_N = 32u;
  constexpr uint32_t UMMA_K = 64u;
  constexpr uint32_t kTmemSFQ = UMMA_N * kCandTmemStages;  // 64
  constexpr uint32_t kTmemSFKV = kTmemSFQ + 4u;            // 68
  constexpr uint32_t kNumTmemCols = 128u;

  if (warp_idx == 4u && cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_kv_cblock);
    #pragma unroll
    for (uint32_t s = 0u; s < kCandKVStages; ++s) {
      smem.full_kv_bar[s].init(32u);
      smem.empty_kv_bar[s].init(129u);
    }
    #pragma unroll
    for (uint32_t s = 0u; s < kCandTmemStages; ++s) {
      smem.full_tmem_bar[s].init(1u);
      smem.empty_tmem_bar[s].init(128u);
    }
    cutlass::arch::fence_barrier_init();
  }
  if (warp_idx == 5u) {
    cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr);
  }
  __syncthreads();

  const uint32_t q = blockIdx.x;
  if (q < q_count) {
    const uint32_t vis = static_cast<uint32_t>(ld_g_i32(vis_lens_ptr + q));
    if (vis > 512u) {
      // Binary search request owning `q_offset + q`.
      const int32_t tok = static_cast<int32_t>(q_offset + q);
      uint32_t lo = 0u, hi = requests - 1u;
      while (lo < hi) {
        const uint32_t mid = (lo + hi + 1u) >> 1;
        if (ld_g_i32(offsets_ptr + mid) <= tok) lo = mid;
        else hi = mid - 1u;
      }
      const int32_t* req_table = tables_ptr + static_cast<size_t>(lo) * pitch;
      const int32_t* cand_row = candidates_ptr + static_cast<size_t>(q) * topk_blocks;
      const uint32_t n_blks = ((vis + 7u) >> 3) < topk_blocks ? ((vis + 7u) >> 3) : topk_blocks;
      const uint32_t n_splits = (n_blks + kCandBlocksPerSplit - 1u) / kCandBlocksPerSplit;

      // Cooperative load of Q (`32 x 64 B` in `SWIZZLE_64B`), `sf_q`, and `weights`.
      if (tid < 128u) {
        const uint32_t row = tid >> 2;
        const uint32_t c16 = tid & 3u;
        const uint32_t sw_c16 = c16 ^ ((row >> 1) & 3u);
        const uint4 v =
            ld_g_u4(q_codes_ptr + (static_cast<size_t>(q) * 32u + row) * 64u + c16 * 16u);
        *reinterpret_cast<uint4*>(
            reinterpret_cast<uint8_t*>(smem.smem_q) + row * 64u + sw_c16 * 16u) = v;
      }
      if (tid < 128u) {
        smem.smem_sf_q[tid] = (tid < 32u) ? ld_g_u32(q_scales_ptr + static_cast<size_t>(q) * 32u + tid)
                                          : 0x7F7F7F7Fu;
      }
      if (tid < 32u) {
        smem.smem_weights[tid] = ld_g_bf16(weights_ptr + static_cast<size_t>(q) * 32u + tid);
      }
      __syncthreads();

      // Transpose `sf_q` for UTCCP.
      if (warp_idx == 5u) {
        uint32_t v[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          v[i] = ptx::ld_shared(smem.smem_sf_q + i * 32u + lane_idx);
        }
        __syncwarp();
        ptx::st_shared(smem.smem_sf_q + lane_idx * 4u, v[0], v[1], v[2], v[3]);
        cutlass::arch::fence_view_async_shared();
        if (cute::elect_one_sync()) {
          auto sf_desc = mma::sm100::make_sf_desc(smem.smem_sf_q);
          cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemSFQ);
        }
      }
      __syncthreads();

      RingPipeline<kCandKVStages> kv_pipe;
      RingPipeline<kCandTmemStages> tmem_pipe;

      if (warp_idx == 4u) {
        // KV + SF_KV producer for candidate blocks (16 blocks of 8 rows = 128 keys per stage)
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
          CUTE_TIE_DECL(kv_pipe.advance(), stage, phase);
          if (cute::elect_one_sync()) smem.empty_kv_bar[stage].wait(phase ^ 1u);
          __syncwarp();

          int32_t blk_id = -1;
          int32_t phys_pg = static_cast<int32_t>(total_pages);
          int32_t row_off = 0;
          if (lane_idx < kCandBlocksPerSplit) {
            const uint32_t bi = sp * kCandBlocksPerSplit + lane_idx;
            if (bi < n_blks) {
              blk_id = ld_g_i32(cand_row + bi);
              if (blk_id >= 0) {
                const uint32_t pgi = static_cast<uint32_t>(blk_id) >> 3;
                if (pgi < pitch) {
                  const int32_t pg = ld_g_i32(req_table + pgi);
                  if (pg >= 0 && static_cast<uint32_t>(pg) < total_pages) {
                    phys_pg = pg;
                    row_off = (blk_id & 7) << 3;
                  }
                }
              }
            }
            smem.smem_blk_ids[stage][lane_idx] = blk_id;
          }
          __syncwarp();

          int32_t pgs[kCandBlocksPerSplit];
          int32_t roffs[kCandBlocksPerSplit];
          #pragma unroll
          for (uint32_t b = 0u; b < kCandBlocksPerSplit; ++b) {
            pgs[b] = __shfl_sync(0xFFFFFFFFu, phys_pg, static_cast<int>(b));
            roffs[b] = __shfl_sync(0xFFFFFFFFu, row_off, static_cast<int>(b));
          }
          if (lane_idx == 0u) {
            #pragma unroll
            for (uint32_t b = 0u; b < kCandBlocksPerSplit; ++b) {
              cute::SM90_TMA_LOAD_3D::copy(
                  &tensor_map_kv_cblock,
                  reinterpret_cast<uint64_t*>(&smem.full_kv_bar[stage]),
                  static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                  reinterpret_cast<uint8_t*>(smem.smem_kv[stage]) + b * 8u * 64u,
                  0,
                  roffs[b],
                  pgs[b]);
            }
          }

          uint32_t vals[4];
          #pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t tok = i * 32u + lane_idx;
            const uint32_t b = tok >> 3;
            const uint32_t r = tok & 7u;
            if (static_cast<uint32_t>(pgs[b]) < total_pages) {
              const uint8_t* p_sf = sf_kv_base +
                                    static_cast<uint64_t>(pgs[b]) * kv_page_bytes +
                                    static_cast<uint64_t>(roffs[b] + r) * kv_row_bytes;
              vals[i] = ld_g_u32(reinterpret_cast<const uint32_t*>(p_sf));
            } else {
              vals[i] = 0x7F7F7F7Fu;
            }
          }
          ptx::st_shared(smem.smem_sf_kv[stage] + lane_idx * 4u, vals[0], vals[1], vals[2], vals[3]);
          cutlass::arch::fence_view_async_shared();

          if (lane_idx == 0u) {
            smem.full_kv_bar[stage].arrive_and_expect_tx(kCandSplitKV * 64u);
          } else {
            smem.full_kv_bar[stage].arrive();
          }
          __syncwarp();
        }
      } else if (warp_idx == 5u) {
        if (cute::elect_one_sync()) {
          auto sf_desc = mma::sm100::make_sf_desc(nullptr);
          const auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<
              cutlass::float_e2m1_t,
              cutlass::float_e2m1_t,
              float,
              cutlass::float_ue8m0_t,
              UMMA_M,
              UMMA_N,
              cute::UMMA::Major::K,
              cute::UMMA::Major::K>();
          for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
            CUTE_TIE_DECL(tmem_pipe.advance(), tm_stage, tm_phase);
            smem.full_kv_bar[kv_stage].wait(kv_phase);
            mma::sm100::replace_smem_desc_addr(sf_desc, smem.smem_sf_kv[kv_stage]);
            cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemSFKV);

            smem.empty_tmem_bar[tm_stage].wait(tm_phase ^ 1u);
            ptx::tcgen05_after_thread_sync();
            const uint32_t tmem_addr = tm_stage * UMMA_N;
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
              const auto rdesc = mma::sm100::make_runtime_instr_desc_with_sf_id(
                  instr_desc, k * 2u, k * 2u);
              const auto a_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, 64u>(
                      smem.smem_kv[kv_stage], 0, k * UMMA_K);
              const auto b_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, 64u>(
                      smem.smem_q, 0, k * UMMA_K);
              ptx::SM100_MMA_MXF4_SS::fma(a_desc, b_desc, tmem_addr, k, rdesc, kTmemSFKV, kTmemSFQ);
            }
            ptx::umma_arrive_no_elect(smem.full_tmem_bar[tm_stage]);
            ptx::umma_arrive_no_elect(smem.empty_kv_bar[kv_stage]);
          }
        }
      } else if (warp_idx < 4u) {
        const nv_bfloat162 scale2 = __float2bfloat162_rn(scale);
        nv_bfloat162 w_reg[16];
        const auto* w_u32 = reinterpret_cast<const uint32_t*>(smem.smem_weights);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
          const uint32_t pk = ptx::ld_shared(w_u32 + j);
          w_reg[j] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&pk), scale2);
        }
        float accum[32];
        const uint32_t m_tid = warp_idx * 32u + lane_idx;
        const uint64_t row_off = static_cast<uint64_t>(q) * logits_stride;
        const nv_bfloat16 neg_inf = __ushort_as_bfloat16(0xFF80u);

        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
          CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
          CUTE_TIE_DECL(tmem_pipe.advance(), tm_stage, tm_phase);
          smem.full_tmem_bar[tm_stage].wait(tm_phase);
          ptx::tcgen05_after_thread_sync();
          const int32_t blk_id = smem.smem_blk_ids[kv_stage][m_tid >> 3];
          smem.empty_kv_bar[kv_stage].arrive();
          const uint32_t tmem_addr = tm_stage * UMMA_N;
          ptx::tmem_load_32dp32b<16>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
          cutlass::arch::fence_view_async_tmem_load();
          ptx::tmem_load_32dp32b<16>(tmem_addr + 16u, reinterpret_cast<uint32_t*>(accum + 16u));
          cutlass::arch::fence_view_async_tmem_load();
          ptx::tcgen05_before_thread_sync();
          smem.empty_tmem_bar[tm_stage].arrive();

          nv_bfloat162 s0 = __floats2bfloat162_rn(0.0f, 0.0f);
          nv_bfloat162 s1 = __floats2bfloat162_rn(0.0f, 0.0f);
          #pragma unroll
          for (uint32_t j = 0u; j < 32u; j += 4u) {
            s0 = __hfma2(ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1u])), w_reg[j >> 1], s0);
            s1 = __hfma2(ptx::cvt_relu_bf16x2_f32(make_float2(accum[j + 2u], accum[j + 3u])), w_reg[(j + 2u) >> 1], s1);
          }
          const nv_bfloat162 sm = __hadd2_rn(s0, s1);
          const nv_bfloat16 val = __hadd_rn(sm.x, sm.y);

          const uint32_t col = sp * kCandSplitKV + m_tid;
          if (col < n_blks * 8u) {
            const uint32_t entry_id = static_cast<uint32_t>(blk_id) * 8u + (m_tid & 7u);
            const bool valid = (blk_id >= 0) && (entry_id < vis);
            logits[row_off + col] = valid ? val : neg_inf;
          }
        }
      }
    }
  }

  __syncthreads();
  if (warp_idx == 0u) {
    cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)meta_ptr;
  (void)vis_lens_ptr;
  (void)tables_ptr;
  (void)offsets_ptr;
  (void)candidates_ptr;
  (void)q_codes_ptr;
  (void)q_scales_ptr;
  (void)weights_ptr;
  (void)sf_kv_base;
  (void)logits;
  (void)q_offset;
  (void)q_count;
  (void)requests;
  (void)logits_stride;
  (void)topk_blocks;
  (void)pitch;
  (void)total_pages;
  (void)kv_row_bytes;
  (void)kv_page_bytes;
  (void)scale;
  (void)tensor_map_kv_cblock;
#endif
}

// ---------------------------------------------------------------------------
// Host helpers & launchers
// ---------------------------------------------------------------------------
static constexpr int kNumKernelSlots = 5;

struct IndexerDeviceState {
  std::mutex init_mu;
  std::atomic<bool> ready[kNumKernelSlots];

  IndexerDeviceState() {
    for (int i = 0; i < kNumKernelSlots; ++i) {
      ready[i].store(false, std::memory_order_relaxed);
    }
  }
};

IndexerDeviceState* indexer_device_state(int device) {
  static hlse::PerDevice<IndexerDeviceState> states;
  return states.of(device);
}

int32_t fail(hlse_deepgemm_indexer_call* call, const char* msg) {
  if (call != nullptr) {
    snprintf(call->error, sizeof(call->error), "%s", msg ? msg : "unknown error");
  }
  return -1;
}

template <typename Fn>
cudaError_t ensure_smem(IndexerDeviceState& state, int slot, Fn fn, size_t smem_bytes) {
  if (state.ready[slot].load(std::memory_order_acquire)) return cudaSuccess;
  std::lock_guard<std::mutex> lock(state.init_mu);
  if (state.ready[slot].load(std::memory_order_relaxed)) return cudaSuccess;
  cudaError_t err = cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err != cudaSuccess) return err;
  state.ready[slot].store(true, std::memory_order_release);
  return cudaSuccess;
}

bool encode_tma_2d(
    CUtensorMap* desc,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride0_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle) {
  const uint64_t dims[2] = {dim0, dim1};
  const uint64_t strides[1] = {stride0_bytes};
  const uint32_t box[2] = {box0, box1};
  const uint32_t elem_strides[2] = {1u, 1u};
  return cuTensorMapEncodeTiled(
             desc,
             dtype,
             2u,
             const_cast<void*>(base),
             dims,
             strides,
             box,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool encode_tma_3d(
    CUtensorMap* desc,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t dim2,
    uint64_t stride0_bytes,
    uint64_t stride1_bytes,
    uint32_t box0,
    uint32_t box1,
    uint32_t box2,
    CUtensorMapSwizzle swizzle) {
  const uint64_t dims[3] = {dim0, dim1, dim2};
  const uint64_t strides[2] = {stride0_bytes, stride1_bytes};
  const uint32_t box[3] = {box0, box1, box2};
  const uint32_t elem_strides[3] = {1u, 1u, 1u};
  return cuTensorMapEncodeTiled(
             desc,
             dtype,
             3u,
             const_cast<void*>(base),
             dims,
             strides,
             box,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

constexpr size_t paged_mqa_smem_bytes() {
  using S = layout::MQALogitsSharedStorage<
      kNumHeads,
      kHeadDim,
      true,
      kBlockQ,
      kSplitKV,
      kNumQStages,
      kNumKVStages,
      kNumTmemStages,
      cutlass::float_e2m1_t,
      __nv_bfloat16>;
  return (sizeof(S) + 1023u) & ~size_t{1023u};
}

constexpr size_t cand_mqa_smem_bytes() {
  return (sizeof(CandSharedStorage) + 1023u) & ~size_t{1023u};
}

template <uint32_t kRatio, bool kEmitBlkMax, bool kCheckShort>
int32_t launch_paged_mqa(
    IndexerDeviceState& state,
    int slot,
    hlse_deepgemm_indexer_call* call,
    cudaStream_t stream) {
  constexpr size_t kSmem = paged_mqa_smem_bytes();
  static_assert(kSmem <= 228u * 1024u, "paged MQA SMEM exceeds sm_100a limit");
  auto* fn = &hlse_sm100_paged_mqa_logits_kernel<kRatio, kEmitBlkMax, kCheckShort>;
  cudaError_t err = ensure_smem(state, slot, fn, kSmem);
  if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));

  const uint32_t q_count = static_cast<uint32_t>(call->q_count);
  const uint32_t total_pages = static_cast<uint32_t>(call->total_pages);
  const uint64_t kv_row_bytes = static_cast<uint64_t>(call->width) * 2u * kRatio;
  const uint64_t kv_page_bytes = static_cast<uint64_t>(call->page_stride) * 2u;
  const uint8_t* kv_base = reinterpret_cast<const uint8_t*>(
      static_cast<const __nv_bfloat16*>(call->src_plane_ptr) +
      static_cast<int64_t>(kRatio - 1u) * call->width + call->key_off);
  const uint8_t* sf_kv_base = kv_base + 64u;

  cute::TmaDescriptor tma_q{}, tma_sf_q{}, tma_kv{}, tma_weights{};
  const bool ok =
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_q),
          call->q_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          64u,
          static_cast<uint64_t>(q_count) * kNumHeads,
          64u,
          64u,
          kBlockQ * kNumHeads,
          CU_TENSOR_MAP_SWIZZLE_64B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sf_q),
          call->q_scales_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          kNumHeads,
          q_count,
          static_cast<uint64_t>(kNumHeads) * 4u,
          kNumHeads,
          kBlockQ,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_3d(
          reinterpret_cast<CUtensorMap*>(&tma_kv),
          kv_base,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          64u,
          64u / kRatio,
          total_pages,
          kv_row_bytes,
          kv_page_bytes,
          64u,
          64u / kRatio,
          1u,
          CU_TENSOR_MAP_SWIZZLE_64B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_weights),
          call->weights_ptr,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          kNumHeads,
          q_count,
          static_cast<uint64_t>(kNumHeads) * 2u,
          kNumHeads,
          kBlockQ,
          CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!ok) return fail(call, "deepgemm_indexer_sm100: cuTensorMapEncodeTiled failed");

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kNumSMs, 1u, 1u);
  config.blockDim = dim3(kNumTotalThreads, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  err = cudaLaunchKernelEx(
      &config,
      fn,
      static_cast<const uint8_t*>(call->meta_ptr),
      static_cast<const int32_t*>(call->vis_lens_ptr),
      static_cast<const int32_t*>(call->tables_ptr),
      sf_kv_base,
      static_cast<nv_bfloat16*>(call->scores_ptr),
      static_cast<uint32_t*>(call->blk_max_ptr),
      static_cast<uint32_t>(call->score_stride),
      static_cast<uint32_t>(call->max_blocks),
      static_cast<uint32_t>(call->pitch),
      total_pages,
      kv_row_bytes,
      kv_page_bytes,
      call->scale,
      tma_q,
      tma_sf_q,
      tma_kv,
      tma_weights);
  if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));
  return 0;
}

int32_t launch_cand_mqa(
    IndexerDeviceState& state,
    hlse_deepgemm_indexer_call* call,
    cudaStream_t stream) {
  constexpr size_t kSmem = cand_mqa_smem_bytes();
  auto* fn = &hlse_sm100_cand_mqa_logits_kernel;
  cudaError_t err = ensure_smem(state, 4, fn, kSmem);
  if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));

  const uint32_t q_count = static_cast<uint32_t>(call->q_count);
  const uint32_t total_pages = static_cast<uint32_t>(call->total_pages);
  const uint64_t kv_row_bytes = static_cast<uint64_t>(call->width) * 2u;
  const uint64_t kv_page_bytes = static_cast<uint64_t>(call->page_stride) * 2u;
  const uint8_t* kv_base = reinterpret_cast<const uint8_t*>(
      static_cast<const __nv_bfloat16*>(call->src_plane_ptr) + call->key_off);
  const uint8_t* sf_kv_base = kv_base + 64u;

  cute::TmaDescriptor tma_kv_cblock{};
  if (!encode_tma_3d(
          reinterpret_cast<CUtensorMap*>(&tma_kv_cblock),
          kv_base,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          64u,
          64u,
          total_pages,
          kv_row_bytes,
          kv_page_bytes,
          64u,
          8u,
          1u,
          CU_TENSOR_MAP_SWIZZLE_64B)) {
    return fail(call, "deepgemm_indexer_sm100: cand cuTensorMapEncodeTiled failed");
  }

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(q_count, 1u, 1u);
  config.blockDim = dim3(256u, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  err = cudaLaunchKernelEx(
      &config,
      fn,
      static_cast<const uint8_t*>(call->meta_ptr),
      static_cast<const int32_t*>(call->vis_lens_ptr),
      static_cast<const int32_t*>(call->tables_ptr),
      static_cast<const int32_t*>(call->offsets_ptr),
      static_cast<const int32_t*>(call->candidates_ptr),
      static_cast<const uint8_t*>(call->q_codes_ptr),
      static_cast<const uint32_t*>(call->q_scales_ptr),
      static_cast<const __nv_bfloat16*>(call->weights_ptr),
      sf_kv_base,
      static_cast<nv_bfloat16*>(call->scores_ptr),
      static_cast<uint32_t>(call->q_offset),
      q_count,
      static_cast<uint32_t>(call->requests),
      static_cast<uint32_t>(call->score_stride),
      static_cast<uint32_t>(call->max_blocks),
      static_cast<uint32_t>(call->pitch),
      total_pages,
      kv_row_bytes,
      kv_page_bytes,
      call->scale,
      tma_kv_cblock);
  if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));
  return 0;
}

enum class Use { kLaunch, kPlan };

template <Use U>
int32_t use_deepgemm_indexer(hlse_deepgemm_indexer_call* call, void* raw_stream) {
  if (call == nullptr) return -1;
  call->error[0] = '\0';

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return fail(call, "deepgemm_indexer_sm100: invalid CUDA device");
  }
  IndexerDeviceState* state_ptr = indexer_device_state(device);
  if (state_ptr == nullptr) {
    return fail(call, "deepgemm_indexer_sm100: invalid CUDA device");
  }

  if constexpr (U == Use::kPlan) {
    constexpr size_t kSmem = paged_mqa_smem_bytes();
    cudaError_t err = ensure_smem(
        *state_ptr, 0, &hlse_sm100_paged_mqa_logits_kernel<1u, false, false>, kSmem);
    if (err == cudaSuccess) {
      err = ensure_smem(
          *state_ptr, 1, &hlse_sm100_paged_mqa_logits_kernel<1u, true, false>, kSmem);
    }
    if (err == cudaSuccess) {
      err = ensure_smem(
          *state_ptr, 2, &hlse_sm100_paged_mqa_logits_kernel<1u, false, true>, kSmem);
    }
    if (err == cudaSuccess) {
      err = ensure_smem(
          *state_ptr, 3, &hlse_sm100_paged_mqa_logits_kernel<2u, false, false>, kSmem);
    }
    if (err == cudaSuccess) {
      err = ensure_smem(*state_ptr, 4, &hlse_sm100_cand_mqa_logits_kernel, cand_mqa_smem_bytes());
    }
    if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));
    return hlse_plan_deepselect_topk_bf16(device, call->error, sizeof(call->error));
  }

  auto stream = static_cast<cudaStream_t>(raw_stream);
  if (call->q_count <= 0) return 0;

  if (call->op == 0) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(1u, 1u, 1u);
    config.blockDim = dim3(kMetaThreads, 1u, 1u);
    config.dynamicSmemBytes = 0;
    config.stream = stream;

    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;

    const uint32_t cand_cap =
        (call->max_blocks > 0) ? static_cast<uint32_t>(call->max_blocks * 8) : kCandCapShort;
    cudaError_t err =
        (call->ratio == 2)
            ? cudaLaunchKernelEx(
                  &config,
                  &hlse_paged_mqa_metadata_kernel<2u>,
                  static_cast<const int64_t*>(call->slots_ptr),
                  static_cast<const int32_t*>(call->positions_ptr),
                  static_cast<const int32_t*>(call->offsets_ptr),
                  static_cast<uint8_t*>(call->meta_ptr),
                  static_cast<int32_t*>(call->vis_lens_ptr),
                  static_cast<uint32_t>(call->q_offset),
                  static_cast<uint32_t>(call->q_count),
                  static_cast<uint32_t>(call->requests),
                  static_cast<uint32_t>(call->tokens),
                  static_cast<uint32_t>(call->capacity),
                  static_cast<uint32_t>(call->topk),
                  cand_cap)
            : cudaLaunchKernelEx(
                  &config,
                  &hlse_paged_mqa_metadata_kernel<1u>,
                  static_cast<const int64_t*>(call->slots_ptr),
                  static_cast<const int32_t*>(call->positions_ptr),
                  static_cast<const int32_t*>(call->offsets_ptr),
                  static_cast<uint8_t*>(call->meta_ptr),
                  static_cast<int32_t*>(call->vis_lens_ptr),
                  static_cast<uint32_t>(call->q_offset),
                  static_cast<uint32_t>(call->q_count),
                  static_cast<uint32_t>(call->requests),
                  static_cast<uint32_t>(call->tokens),
                  static_cast<uint32_t>(call->capacity),
                  static_cast<uint32_t>(call->topk),
                  cand_cap);
    if (err != cudaSuccess) return fail(call, cudaGetErrorString(err));
    return 0;
  }

  if (call->op == 1) {
    const bool emit_blkmax = (call->flags & 1) != 0;
    const bool check_short = (call->flags & 2) != 0;
    if (call->ratio == 2) {
      return launch_paged_mqa<2u, false, false>(*state_ptr, 3, call, stream);
    }
    if (emit_blkmax) {
      return launch_paged_mqa<1u, true, false>(*state_ptr, 1, call, stream);
    }
    if (check_short) {
      return launch_paged_mqa<1u, false, true>(*state_ptr, 2, call, stream);
    }
    return launch_paged_mqa<1u, false, false>(*state_ptr, 0, call, stream);
  }

  if (call->op == 2) {
    const bool page_transform = (call->flags & 4) != 0;
    const int32_t* vis_ptr = static_cast<const int32_t*>(call->vis_lens_ptr) +
                             (page_transform ? call->q_count : 0);
    return hlse_launch_deepselect_topk_bf16(
        device,
        call->scores_ptr,
        vis_ptr,
        static_cast<const int32_t*>(call->candidates_ptr),
        call->out_ptr,
        static_cast<uint32_t>(call->q_count),
        static_cast<uint32_t>(call->capacity),
        static_cast<uint64_t>(call->score_stride),
        static_cast<uint32_t>(call->topk),
        static_cast<uint64_t>(call->max_blocks),
        page_transform,
        stream,
        call->error,
        sizeof(call->error));
  }

  if (call->op == 3) {
    return launch_cand_mqa(*state_ptr, call, stream);
  }

  return fail(call, "deepgemm_indexer_sm100: unknown op");
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_deepgemm_indexer_call* call, void* raw_stream) {
  return use_deepgemm_indexer<Use::kLaunch>(call, raw_stream);
}

extern "C" int32_t hlse_plan(
    const hlse_deepgemm_indexer_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  auto* reported = const_cast<hlse_deepgemm_indexer_call*>(call);
  return use_deepgemm_indexer<Use::kPlan>(reported, raw_stream);
}
