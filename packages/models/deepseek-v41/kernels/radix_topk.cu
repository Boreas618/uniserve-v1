// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ 128K radix top-k kernels for
// DeepSeek-V4.1-Flash (`Source::Cuda` via `radix_topk_build.py`).
//
// Kernels:
//   1. `dsv41_select_topk_full`: 1024-thread, 4096-sample coalesced burst threshold estimator,
//      streaming `ld.global.cs.v4.u32` scan, 3-barrier `bitmap_sort_emit_asc` (for `n <= 131072`).
//   2. `dsv41_select_candidate_blocks`: 1024-thread, 1-pass fused block-max + streaming scan +
//      3-barrier `bitmap_sort_emit_asc`.
//   3. `dsv41_select_topk_and_blocks` (fused L20): computes BOTH `topk_full` and
//      `candidate_blocks` in ONE single HBM pass over `scores[q, visible]` (dynamic SMEM 77,824 B,
//      2 CTAs/SM), rejecting ~96% of blocks via a single block-max compare.
//   4. `dsv41_select_topk_candidates`: 1024-thread, 0-skipping threshold filter + candidate index
//      restoration + 3-barrier `bitmap_sort_emit_asc`.
//
// All four kernels preserve exact tie-breaking (smallest index first) and ascending output order,
// producing bit-identical results across all score distributions.

#include <cuda_runtime.h>
#include <cstdint>

#ifndef DSV41_RATIO
#define DSV41_RATIO 1
#endif
#ifndef DSV41_TOPK
#define DSV41_TOPK 2048
#endif
#ifndef DSV41_CBLOCK
#define DSV41_CBLOCK 8
#endif
#ifndef DSV41_TOPK_BLOCKS
#define DSV41_TOPK_BLOCKS 2048
#endif

namespace {

constexpr int kWarps = 32;
constexpr int kThreads = kWarps * 32;  // 1024
constexpr int kBins11 = 2048;
constexpr int kBins10 = 1024;
constexpr int kCandCapSmem = 3840;
constexpr int kTieSortMax = 4096;

struct CandBuf {
  uint32_t val[kCandCapSmem];
  int32_t idx[kCandCapSmem];
};

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_coh(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_global_coh(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t ld_global_coh(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int64_t ld_global_coh(const int64_t* ptr) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void hist_add_warp(uint32_t* s_hist, uint32_t bin, bool valid) {
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid);
  if (!valid) return;
  uint32_t same = __match_any_sync(mask, bin);
  int leader = __ffs(same) - 1;
  if ((threadIdx.x & 31) == leader) {
    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(same)));
  }
}

__device__ __forceinline__ uint32_t warp_alloc(uint32_t* s_counter, bool pred) {
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
  int lane = threadIdx.x & 31;
  uint32_t base = 0u;
  if (mask != 0u) {
    int leader = __ffs(mask) - 1;
    if (lane == leader) base = atomicAdd(s_counter, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
  }
  return base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
}

struct SplitResult {
  uint32_t bin;
  uint32_t gt;
  uint32_t cnt;
};

template <int kNumBins>
__device__ __forceinline__ SplitResult find_pivot_bin_desc(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t need) {
  constexpr int kPerThread = kNumBins / kThreads;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int hi_base = kNumBins - 1 - tid * kPerThread;
  uint32_t local_sum = 0u;
  uint32_t vals[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    uint32_t v = s_hist[hi_base - i];
    // Clear each histogram bin as it is read so the next radix pass starts with an all-zero
    // histogram without a separate zeroing loop and barrier.
    s_hist[hi_base - i] = 0u;
    vals[i] = v;
    local_sum += v;
  }
  uint32_t w_inc = local_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = s_warp_tot[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, d);
      if (lane >= d) wt += up;
    }
    s_warp_tot[lane] = wt;
  }
  __syncthreads();
  uint32_t before_warp = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
  uint32_t excl_thread = before_warp + (w_inc - local_sum);
  uint32_t incl_thread = before_warp + w_inc;
  volatile uint32_t* vres = s_res;
  if (excl_thread < need && incl_thread >= need) {
    uint32_t acc = excl_thread;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      uint32_t next = acc + vals[i];
      if (next >= need) {
        vres[0] = static_cast<uint32_t>(hi_base - i);
        vres[1] = acc;
        vres[2] = vals[i];
        break;
      }
      acc = next;
    }
  }
  __syncthreads();
  return SplitResult{vres[0], vres[1], vres[2]};
}

template <int kNumBins>
__device__ __forceinline__ SplitResult find_pivot_bin_asc(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t need) {
  constexpr int kPerThread = kNumBins / kThreads;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int lo_base = tid * kPerThread;
  uint32_t local_sum = 0u;
  uint32_t vals[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    uint32_t v = s_hist[lo_base + i];
    s_hist[lo_base + i] = 0u;
    vals[i] = v;
    local_sum += v;
  }
  uint32_t w_inc = local_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = s_warp_tot[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, d);
      if (lane >= d) wt += up;
    }
    s_warp_tot[lane] = wt;
  }
  __syncthreads();
  uint32_t before_warp = (warp > 0) ? s_warp_tot[warp - 1] : 0u;
  uint32_t excl_thread = before_warp + (w_inc - local_sum);
  uint32_t incl_thread = before_warp + w_inc;
  volatile uint32_t* vres = s_res;
  if (excl_thread < need && incl_thread >= need) {
    uint32_t acc = excl_thread;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      uint32_t next = acc + vals[i];
      if (next >= need) {
        vres[0] = static_cast<uint32_t>(lo_base + i);
        vres[1] = acc;
        vres[2] = vals[i];
        break;
      }
      acc = next;
    }
  }
  __syncthreads();
  return SplitResult{vres[0], vres[1], vres[2]};
}

template <int kN>
__device__ __forceinline__ void bitonic_sort_asc(int32_t* __restrict__ data) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j >= 1; j >>= 1) {
      for (int p = tid; p < (kN >> 1); p += kThreads) {
        int lo = ((p & ~(j - 1)) << 1) | (p & (j - 1));
        int hi = lo + j;
        int32_t a = data[lo];
        int32_t b = data[hi];
        if ((a > b) == ((lo & k) == 0)) {
          data[lo] = b;
          data[hi] = a;
        }
      }
      if (j >= 64 || (j == 1 && k >= 64)) __syncthreads();
      else __syncwarp();
    }
  }
}

// 3-barrier bitmap sort + coalesced int4 store for `kTopK` distinct indices in `[0, max_val_excl)`
// with `max_val_excl <= 131072`. Overlays its 16 KB bitmap + sorted array directly onto `s_buf`.
template <int kTopK>
__device__ __forceinline__ void bitmap_sort_emit_asc(
    const int32_t* __restrict__ s_out,
    uint32_t* __restrict__ s_bitmap,
    uint32_t* __restrict__ s_warp_tot,
    int32_t* __restrict__ out_row,
    int32_t max_val_excl) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_words = (max_val_excl + 31) >> 5;

  for (int i = tid; i < n_words; i += kThreads) s_bitmap[i] = 0u;
  __syncthreads();

  for (int i = tid; i < kTopK; i += kThreads) {
    int32_t v = s_out[i];
    atomicOr(&s_bitmap[v >> 5], 1u << (v & 31));
  }
  __syncthreads();

  const int wpt = (n_words + kThreads - 1) / kThreads;
  const int w0 = tid * wpt;
  uint32_t my_cnt = 0u;
  uint32_t wv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < wpt && (w0 + j) < n_words) {
      wv[j] = s_bitmap[w0 + j];
      my_cnt += __popc(wv[j]);
    } else {
      wv[j] = 0u;
    }
  }

  uint32_t w_inc = my_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = s_warp_tot[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt, d);
      if (lane >= d) wt += up;
    }
    s_warp_tot[lane] = wt;
  }
  __syncthreads();

  uint32_t pos = ((warp > 0) ? s_warp_tot[warp - 1] : 0u) + (w_inc - my_cnt);
  int32_t* s_sorted = reinterpret_cast<int32_t*>(s_bitmap + 4096);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t m = wv[j];
    int32_t base = (w0 + j) << 5;
    while (m) {
      int b = __ffs(m) - 1;
      s_sorted[pos++] = base + b;
      m &= (m - 1u);
    }
  }
  __syncthreads();

  int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
  const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
  for (int i = tid; i < kTopK / 4; i += kThreads) out4[i] = src4[i];
}

// 1024-thread, 1024-uint4 (=4096 samples) coalesced burst threshold estimator.
// Precondition: `s_hist[0..2047]` is zeroed; postcondition: `s_hist[0..2047]` is zeroed.
__device__ __forceinline__ uint32_t estimate_threshold_4096(
    const uint32_t* __restrict__ row,
    int32_t n,
    int kTopK,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  const int tid = threadIdx.x;
  const int32_t vec_n = n >> 2;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t stride = max(1, vec_n >> 10);
  const bool ok = (tid * stride) < vec_n;
  const uint4 v4 = ok ? ld_global_coh(row4 + tid * stride) : make_uint4(0u, 0u, 0u, 0u);

  hist_add_warp(s_hist, v4.x >> 21, ok);
  hist_add_warp(s_hist, v4.y >> 21, ok);
  hist_add_warp(s_hist, v4.z >> 21, ok);
  hist_add_warp(s_hist, v4.w >> 21, ok);
  __syncthreads();

  uint32_t target_surv = (kTopK <= 512) ? 1400u : 2880u;
  uint32_t exp_r = static_cast<uint32_t>((static_cast<int64_t>(kTopK) * 4096) / n);
  uint32_t q_rank = static_cast<uint32_t>((static_cast<int64_t>(target_surv) * 4096) / n);
  q_rank = min(4095u, max(q_rank, exp_r + 16u));

  SplitResult r1 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, q_rank);
  uint32_t b1 = r1.bin;
  uint32_t rem1 = q_rank - r1.gt;

  auto m1 = [&](uint32_t v) { return ok && ((v >> 21) == b1); };
  hist_add_warp(s_hist, (v4.x >> 10) & 0x7FFu, m1(v4.x));
  hist_add_warp(s_hist, (v4.y >> 10) & 0x7FFu, m1(v4.y));
  hist_add_warp(s_hist, (v4.z >> 10) & 0x7FFu, m1(v4.z));
  hist_add_warp(s_hist, (v4.w >> 10) & 0x7FFu, m1(v4.w));
  __syncthreads();
  SplitResult r2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  return (b1 << 21) | (r2.bin << 10);
}

// Conservative threshold estimator for rows that skip zero padding (`kSkipZero = true`).
// Precondition: `s_hist[0..2047]` is zeroed; postcondition: `s_hist[0..2047]` is zeroed.
template <bool kSkipZero>
__device__ __forceinline__ uint32_t estimate_threshold_row(
    const uint32_t* __restrict__ row,
    int32_t n,
    int kTopK,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  if constexpr (!kSkipZero) {
    if (n >= 4096) {
      return estimate_threshold_4096(row, n, kTopK, s_hist, s_warp_tot, s_res);
    }
  }
  const int tid = threadIdx.x;
  int32_t stride = max(1, n >> 10);
  int32_t idx = tid * stride;
  bool ok = (idx < n);
  uint32_t v = ok ? ld_global_coh(row + idx) : 0u;
  if constexpr (kSkipZero) ok = ok && (v != 0u);

  hist_add_warp(s_hist, v >> 21, ok);
  __syncthreads();

  uint32_t exp_r = static_cast<uint32_t>((static_cast<int64_t>(kTopK) * 1024) / n);
  uint32_t q_rank = (kTopK <= 512)
                        ? min(1023u, max(exp_r + 24u, exp_r * 2u + 16u))
                        : min(1023u, exp_r + max(exp_r / 3u, 36u));

  SplitResult r1 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, q_rank);
  uint32_t total_nz = s_warp_tot[kWarps - 1];
  if (total_nz < q_rank) return kSkipZero ? 1u : 0u;
  uint32_t b1 = r1.bin;
  if (r1.gt + r1.cnt <= 180u) return b1 << 21;

  uint32_t rem1 = q_rank - r1.gt;
  bool m = ok && ((v >> 21) == b1);
  hist_add_warp(s_hist, m ? ((v >> 10) & 0x7FFu) : 0u, m);
  __syncthreads();
  SplitResult r2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  return (b1 << 21) | (r2.bin << 10);
}

template <bool kRestoreCand>
__device__ __forceinline__ int32_t map_idx(const int32_t* __restrict__ cand_row, int32_t raw_idx) {
  if constexpr (kRestoreCand) {
    int32_t blk = ld_global_coh(cand_row + (raw_idx / DSV41_CBLOCK));
    return blk * DSV41_CBLOCK + (raw_idx % DSV41_CBLOCK);
  } else {
    return raw_idx;
  }
}

// Precondition: `s_hist[0..2047]` is zeroed; postcondition: `s_hist[0..2047]` is zeroed.
template <int kTopK, bool kRestoreCand>
__device__ __forceinline__ void resolve_smem_exact(
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res,
    CandBuf* s_buf,
    int32_t* s_out,
    uint32_t* s_out_cnt,
    uint32_t* s_tie_cnt,
    const int32_t* __restrict__ cand_row,
    uint32_t cnt) {
  uint32_t* s_val = s_buf->val;
  int32_t* s_idx = s_buf->idx;
  const int tid = threadIdx.x;
  if (tid == 0) {
    *s_out_cnt = 0u;
    *s_tie_cnt = 0u;
  }
  uint32_t full_cnt = (cnt + kThreads - 1u) & ~(kThreads - 1u);

  if (cnt == static_cast<uint32_t>(kTopK)) {
    for (uint32_t i = tid; i < full_cnt; i += kThreads) {
      if (i < cnt) s_out[i] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
    }
    __syncthreads();
    return;
  }

  for (uint32_t i = tid; i < full_cnt; i += kThreads) {
    bool v = i < cnt;
    hist_add_warp(s_hist, v ? (s_val[i] >> 21) : 0u, v);
  }
  __syncthreads();
  SplitResult r1 =
      find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, static_cast<uint32_t>(kTopK));
  uint32_t b1 = r1.bin;
  uint32_t rem1 = static_cast<uint32_t>(kTopK) - r1.gt;
  if (r1.cnt == rem1) {
    for (uint32_t i = tid; i < full_cnt; i += kThreads) {
      bool ge = (i < cnt) && ((s_val[i] >> 21) >= b1);
      uint32_t p = warp_alloc(s_out_cnt, ge);
      if (ge) s_out[p] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
    }
    __syncthreads();
    return;
  }
  for (uint32_t i = tid; i < full_cnt; i += kThreads) {
    bool gt = (i < cnt) && ((s_val[i] >> 21) > b1);
    uint32_t p = warp_alloc(s_out_cnt, gt);
    if (gt) s_out[p] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
  }

  for (uint32_t i = tid; i < full_cnt; i += kThreads) {
    bool m = (i < cnt) && ((s_val[i] >> 21) == b1);
    hist_add_warp(s_hist, m ? ((s_val[i] >> 10) & 0x7FFu) : 0u, m);
  }
  __syncthreads();
  SplitResult r2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  uint32_t top22 = (b1 << 11) | r2.bin;
  uint32_t rem2 = rem1 - r2.gt;
  if (r2.cnt == rem2) {
    for (uint32_t i = tid; i < full_cnt; i += kThreads) {
      bool ge = (i < cnt) && ((s_val[i] >> 21) == b1) && (((s_val[i] >> 10) & 0x7FFu) >= r2.bin);
      uint32_t p = warp_alloc(s_out_cnt, ge);
      if (ge) s_out[p] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
    }
    __syncthreads();
    return;
  }
  for (uint32_t i = tid; i < full_cnt; i += kThreads) {
    bool gt = (i < cnt) && ((s_val[i] >> 21) == b1) && (((s_val[i] >> 10) & 0x7FFu) > r2.bin);
    uint32_t p = warp_alloc(s_out_cnt, gt);
    if (gt) s_out[p] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
  }

  for (uint32_t i = tid; i < full_cnt; i += kThreads) {
    bool m = (i < cnt) && ((s_val[i] >> 10) == top22);
    hist_add_warp(s_hist, m ? (s_val[i] & 0x3FFu) : 0u, m);
  }
  __syncthreads();
  SplitResult r3 = find_pivot_bin_desc<kBins10>(s_hist, s_warp_tot, s_res, rem2);
  uint32_t thr = (top22 << 10) | r3.bin;
  uint32_t ties = rem2 - r3.gt;
  if (r3.cnt == ties) {
    for (uint32_t i = tid; i < full_cnt; i += kThreads) {
      bool take = (i < cnt) && ((s_val[i] >> 10) == top22) && ((s_val[i] & 0x3FFu) >= r3.bin);
      uint32_t p = warp_alloc(s_out_cnt, take);
      if (take) s_out[p] = map_idx<kRestoreCand>(cand_row, s_idx[i]);
    }
    __syncthreads();
    return;
  }

  constexpr int kMaxPerThr = (kCandCapSmem + kThreads - 1) / kThreads;
  uint32_t lv[kMaxPerThr];
  int32_t li[kMaxPerThr];
#pragma unroll
  for (int j = 0; j < kMaxPerThr; ++j) {
    uint32_t i = static_cast<uint32_t>(j * kThreads + tid);
    lv[j] = (i < cnt) ? s_val[i] : 0u;
    li[j] = (i < cnt) ? s_idx[i] : 0;
  }
  __syncthreads();
  int32_t* tbuf = reinterpret_cast<int32_t*>(s_buf);
#pragma unroll
  for (int j = 0; j < kMaxPerThr; ++j) {
    uint32_t i = static_cast<uint32_t>(j * kThreads + tid);
    bool m = (i < cnt) && ((lv[j] >> 10) == top22);
    bool gt = m && ((lv[j] & 0x3FFu) > r3.bin);
    bool eq = m && (lv[j] == thr);
    uint32_t p = warp_alloc(s_out_cnt, gt);
    if (gt) s_out[p] = map_idx<kRestoreCand>(cand_row, li[j]);
    uint32_t tp = warp_alloc(s_tie_cnt, eq);
    if (eq) tbuf[tp] = li[j];
  }
  __syncthreads();
  uint32_t tn = *s_tie_cnt;
  int p2 = (tn > 1024u) ? kTieSortMax : ((tn > 256u) ? 1024 : ((tn > 64u) ? 256 : 64));
  for (int i = static_cast<int>(tn) + tid; i < p2; i += kThreads) tbuf[i] = 0x7FFFFFFF;
  __syncthreads();
  if (p2 <= 64) bitonic_sort_asc<64>(tbuf);
  else if (p2 <= 256) bitonic_sort_asc<256>(tbuf);
  else if (p2 <= 1024) bitonic_sort_asc<1024>(tbuf);
  else bitonic_sort_asc<kTieSortMax>(tbuf);
  uint32_t full_t = (ties + kThreads - 1u) & ~(kThreads - 1u);
  for (uint32_t i = tid; i < full_t; i += kThreads) {
    bool take = i < ties;
    uint32_t p = warp_alloc(s_out_cnt, take);
    if (take) s_out[p] = map_idx<kRestoreCand>(cand_row, tbuf[i]);
  }
  __syncthreads();
}

// Precondition: `s_hist[0..2047]` is zeroed; postcondition: `s_hist[0..2047]` is zeroed.
template <int kTopK, bool kSkipZero, bool kRestoreCand>
__device__ __forceinline__ void fallback_global_exact(
    const uint32_t* __restrict__ row,
    const int32_t* __restrict__ cand_row,
    int32_t n,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res,
    int32_t* s_out,
    uint32_t* s_out_cnt) {
  const int tid = threadIdx.x;
  const int32_t vec_n = n >> 2;
  const int32_t tail_start = vec_n << 2;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t full_vec = (vec_n + kThreads - 1) & ~(kThreads - 1);

  for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
    bool iv = vi < vec_n;
    uint4 v4 = iv ? ld_global_coh(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    hist_add_warp(s_hist, v4.x >> 21, iv && (!kSkipZero || v4.x != 0u));
    hist_add_warp(s_hist, v4.y >> 21, iv && (!kSkipZero || v4.y != 0u));
    hist_add_warp(s_hist, v4.z >> 21, iv && (!kSkipZero || v4.z != 0u));
    hist_add_warp(s_hist, v4.w >> 21, iv && (!kSkipZero || v4.w != 0u));
  }
  if (tid < (n - tail_start)) {
    uint32_t v = ld_global_coh(row + tail_start + tid);
    if (!kSkipZero || v != 0u) atomicAdd(&s_hist[v >> 21], 1u);
  }
  __syncthreads();
  SplitResult r1 =
      find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, static_cast<uint32_t>(kTopK));
  uint32_t b1 = r1.bin;
  uint32_t rem1 = static_cast<uint32_t>(kTopK) - r1.gt;

  for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
    bool iv = vi < vec_n;
    uint4 v4 = iv ? ld_global_coh(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    auto m = [&](uint32_t v) { return iv && (!kSkipZero || v != 0u) && ((v >> 21) == b1); };
    hist_add_warp(s_hist, (v4.x >> 10) & 0x7FFu, m(v4.x));
    hist_add_warp(s_hist, (v4.y >> 10) & 0x7FFu, m(v4.y));
    hist_add_warp(s_hist, (v4.z >> 10) & 0x7FFu, m(v4.z));
    hist_add_warp(s_hist, (v4.w >> 10) & 0x7FFu, m(v4.w));
  }
  if (tid < (n - tail_start)) {
    uint32_t v = ld_global_coh(row + tail_start + tid);
    if ((!kSkipZero || v != 0u) && ((v >> 21) == b1)) atomicAdd(&s_hist[(v >> 10) & 0x7FFu], 1u);
  }
  __syncthreads();
  SplitResult r2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  uint32_t top22 = (b1 << 11) | r2.bin;
  uint32_t rem2 = rem1 - r2.gt;

  if (tid == 0) *s_out_cnt = 0u;
  for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
    bool iv = vi < vec_n;
    uint4 v4 = iv ? ld_global_coh(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    auto m = [&](uint32_t v) { return iv && (!kSkipZero || v != 0u) && ((v >> 10) == top22); };
    hist_add_warp(s_hist, v4.x & 0x3FFu, m(v4.x));
    hist_add_warp(s_hist, v4.y & 0x3FFu, m(v4.y));
    hist_add_warp(s_hist, v4.z & 0x3FFu, m(v4.z));
    hist_add_warp(s_hist, v4.w & 0x3FFu, m(v4.w));
  }
  if (tid < (n - tail_start)) {
    uint32_t v = ld_global_coh(row + tail_start + tid);
    if ((!kSkipZero || v != 0u) && ((v >> 10) == top22)) atomicAdd(&s_hist[v & 0x3FFu], 1u);
  }
  __syncthreads();
  SplitResult r3 = find_pivot_bin_desc<kBins10>(s_hist, s_warp_tot, s_res, rem2);
  uint32_t thr = (top22 << 10) | r3.bin;
  uint32_t ties = rem2 - r3.gt;

  int32_t cutoff = n;
  if (r3.cnt > ties && ties > 0u) {
    for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
      bool iv = vi < vec_n;
      uint4 v4 = iv ? ld_global_coh(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      int32_t base = vi << 2;
      hist_add_warp(s_hist, static_cast<uint32_t>(base) >> 10, iv && v4.x == thr);
      hist_add_warp(s_hist, static_cast<uint32_t>(base + 1) >> 10, iv && v4.y == thr);
      hist_add_warp(s_hist, static_cast<uint32_t>(base + 2) >> 10, iv && v4.z == thr);
      hist_add_warp(s_hist, static_cast<uint32_t>(base + 3) >> 10, iv && v4.w == thr);
    }
    if (tid < (n - tail_start)) {
      int32_t i = tail_start + tid;
      if (ld_global_coh(row + i) == thr) atomicAdd(&s_hist[static_cast<uint32_t>(i) >> 10], 1u);
    }
    __syncthreads();
    SplitResult th = find_pivot_bin_asc<kBins10>(s_hist, s_warp_tot, s_res, ties);
    uint32_t hb = th.bin;
    uint32_t ln = ties - th.gt;
    int32_t idx = static_cast<int32_t>((hb << 10) | static_cast<uint32_t>(tid));
    s_hist[tid] =
        ((idx < n) && (ld_global_coh(row + idx) == thr) && (!kSkipZero || thr != 0u)) ? 1u : 0u;
    __syncthreads();
    SplitResult tl = find_pivot_bin_asc<kBins10>(s_hist, s_warp_tot, s_res, ln);
    cutoff = static_cast<int32_t>((hb << 10) | tl.bin);
  } else if (ties == 0u) {
    cutoff = -1;
  }

  auto emit = [&](uint32_t v, int32_t idx, bool ok) {
    bool tk = ok && (!kSkipZero || v != 0u) && ((v > thr) || (v == thr && idx <= cutoff));
    uint32_t p = warp_alloc(s_out_cnt, tk);
    if (tk) s_out[p] = map_idx<kRestoreCand>(cand_row, idx);
  };
  for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
    bool iv = vi < vec_n;
    uint4 v4 = iv ? ld_global_coh(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    int32_t base = vi << 2;
    emit(v4.x, base, iv);
    emit(v4.y, base + 1, iv);
    emit(v4.z, base + 2, iv);
    emit(v4.w, base + 3, iv);
  }
  if (tid < 32) {
    bool ok = tid < (n - tail_start);
    int32_t i = tail_start + tid;
    emit(ok ? ld_global_coh(row + i) : 0u, i, ok);
  }
  __syncthreads();
}

template <int kTopK, bool kSkipZero, bool kRestoreCand, bool kWaitPdl = true>
__device__ __forceinline__ void radix_topk_row(
    const uint32_t* __restrict__ row,
    int32_t* __restrict__ out_row,
    const int32_t* __restrict__ cand_row,
    int32_t n,
    int32_t max_out_excl) {
  __shared__ CandBuf s_buf;
  __shared__ uint32_t s_hist[kBins11];
  __shared__ int32_t s_out[kTopK];
  __shared__ uint32_t s_warp_tot[kWarps];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_out_cnt;
  __shared__ uint32_t s_tie_cnt;

  const int tid = threadIdx.x;
  s_hist[tid] = 0u;
  s_hist[tid + 1024] = 0u;
  if (tid == 0) s_cnt = 0u;
  if constexpr (kWaitPdl) {
    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    asm volatile("griddepcontrol.wait;" : : : "memory");
  }
  __syncthreads();

  if constexpr (kTopK <= kCandCapSmem) {
    // When the active row already fits in SMEM (`n <= 3840`, e.g., 2K context), bypass
    // threshold estimation and stream directly into `s_buf` for exact SMEM resolution.
    uint32_t tlo = (n <= kCandCapSmem)
                       ? (kSkipZero ? 1u : 0u)
                       : estimate_threshold_row<kSkipZero>(row, n, kTopK, s_hist, s_warp_tot, s_res);

    const int32_t vec_n = n >> 2;
    const int32_t tail_start = vec_n << 2;
    const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
    const int32_t full_vec = (vec_n + kThreads - 1) & ~(kThreads - 1);

    for (int32_t vi = tid; vi < full_vec; vi += kThreads) {
      bool iv = vi < vec_n;
      uint4 v4 = iv ? ld_global_cs_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      bool p0 = iv && (!kSkipZero || v4.x != 0u) && (v4.x >= tlo);
      bool p1 = iv && (!kSkipZero || v4.y != 0u) && (v4.y >= tlo);
      bool p2 = iv && (!kSkipZero || v4.z != 0u) && (v4.z >= tlo);
      bool p3 = iv && (!kSkipZero || v4.w != 0u) && (v4.w >= tlo);
      if (__any_sync(0xFFFFFFFFu, p0 | p1 | p2 | p3)) {
        int32_t base = vi << 2;
        if (__any_sync(0xFFFFFFFFu, p0)) {
          uint32_t c = warp_alloc(&s_cnt, p0);
          if (p0 && c < kCandCapSmem) {
            s_buf.val[c] = v4.x;
            s_buf.idx[c] = base;
          }
        }
        if (__any_sync(0xFFFFFFFFu, p1)) {
          uint32_t c = warp_alloc(&s_cnt, p1);
          if (p1 && c < kCandCapSmem) {
            s_buf.val[c] = v4.y;
            s_buf.idx[c] = base + 1;
          }
        }
        if (__any_sync(0xFFFFFFFFu, p2)) {
          uint32_t c = warp_alloc(&s_cnt, p2);
          if (p2 && c < kCandCapSmem) {
            s_buf.val[c] = v4.z;
            s_buf.idx[c] = base + 2;
          }
        }
        if (__any_sync(0xFFFFFFFFu, p3)) {
          uint32_t c = warp_alloc(&s_cnt, p3);
          if (p3 && c < kCandCapSmem) {
            s_buf.val[c] = v4.w;
            s_buf.idx[c] = base + 3;
          }
        }
      }
    }
    if (tid < 32) {
      bool ok = tid < (n - tail_start);
      int32_t idx = tail_start + tid;
      uint32_t v = ok ? ld_global_coh(row + idx) : 0u;
      bool p = ok && (!kSkipZero || v != 0u) && (v >= tlo);
      uint32_t c = warp_alloc(&s_cnt, p);
      if (p && c < kCandCapSmem) {
        s_buf.val[c] = v;
        s_buf.idx[c] = idx;
      }
    }
    __syncthreads();

    uint32_t cnt = s_cnt;
    if (cnt >= static_cast<uint32_t>(kTopK) && cnt <= static_cast<uint32_t>(kCandCapSmem)) {
      resolve_smem_exact<kTopK, kRestoreCand>(
          s_hist, s_warp_tot, s_res, &s_buf, s_out, &s_out_cnt, &s_tie_cnt, cand_row, cnt);
    } else {
      fallback_global_exact<kTopK, kSkipZero, kRestoreCand>(
          row, cand_row, n, s_hist, s_warp_tot, s_res, s_out, &s_out_cnt);
    }
  } else {
    fallback_global_exact<kTopK, kSkipZero, kRestoreCand>(
        row, cand_row, n, s_hist, s_warp_tot, s_res, s_out, &s_out_cnt);
  }

  if (max_out_excl <= 131072) {
    bitmap_sort_emit_asc<kTopK>(
        s_out, reinterpret_cast<uint32_t*>(&s_buf), s_warp_tot, out_row, max_out_excl);
  } else {
    bitonic_sort_asc<kTopK>(s_out);
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    const int4* __restrict__ sout4 = reinterpret_cast<const int4*>(s_out);
    for (int i = tid; i < kTopK / 4; i += kThreads) out4[i] = sout4[i];
  }
}

}  // namespace

// 1 CTA/SM gives 64 regs/thread (0 spills vs 7 spills at 2 CTAs/SM / 32-reg cap) while still
// fitting up to 148 queries in a single GB200 wave.
extern "C" __global__ void __launch_bounds__(1024, 1) dsv41_select_topk_full(
    const uint32_t* __restrict__ scores,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t requests,
    int64_t tokens,
    int64_t capacity) {
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  int32_t pos = max(ld_global_coh(positions + token), 0);
  int32_t visible = (ld_global_coh(slots + token) >= 0)
                        ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity))
                        : 0;
  int32_t* __restrict__ out_row = out + token * DSV41_TOPK;

  if (visible <= DSV41_TOPK) {
    for (int i = tid; i < DSV41_TOPK; i += kThreads) out_row[i] = (i < visible) ? i : -1;
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const uint32_t* __restrict__ row = scores + local_q * capacity;
  radix_topk_row<DSV41_TOPK, false, false, false>(row, out_row, nullptr, visible, visible);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// 1 CTA/SM gives 64 regs/thread (0 spills vs 4 spills at 2 CTAs/SM / 32-reg cap) while still
// fitting up to 148 queries in a single GB200 wave.
extern "C" __global__ void __launch_bounds__(1024, 1) dsv41_select_candidate_blocks(
    const uint32_t* __restrict__ scores,
    uint32_t* __restrict__ block_scores,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t requests,
    int64_t tokens,
    int64_t capacity,
    int64_t max_blocks) {
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  int32_t pos = max(ld_global_coh(positions + token), 0);
  int32_t visible = (ld_global_coh(slots + token) >= 0)
                        ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity))
                        : 0;
  int32_t num_blocks = (visible + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
  int32_t* __restrict__ out_row = out + token * DSV41_TOPK_BLOCKS;

  if (num_blocks <= DSV41_TOPK_BLOCKS) {
    for (int i = tid; i < DSV41_TOPK_BLOCKS; i += kThreads) {
      out_row[i] = (i < num_blocks) ? i : -1;
    }
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const uint32_t* __restrict__ row = scores + local_q * capacity;
  const int32_t last_blk = num_blocks - 1;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);

  if constexpr (DSV41_CBLOCK == 8 && DSV41_TOPK_BLOCKS <= kCandCapSmem) {
    __shared__ CandBuf s_buf;
    __shared__ uint32_t s_hist[kBins11];
    __shared__ int32_t s_out[DSV41_TOPK_BLOCKS];
    __shared__ uint32_t s_warp_tot[kWarps];
    __shared__ uint32_t s_res[4];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_tie_cnt;

    s_hist[tid] = 0u;
    s_hist[tid + 1024] = 0u;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    int32_t bstride = max(1, num_blocks >> 10);
    int32_t sb = tid * bstride;
    uint32_t sv = 0u;
    if (sb == last_blk) {
      sv = 0xFFFFFFFFu;
    } else if (sb < last_blk) {
      uint4 a = ld_global_coh(row4 + sb * 2);
      uint4 c = ld_global_coh(row4 + sb * 2 + 1);
      sv = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(c.x, c.y), max(c.z, c.w)));
    }
    hist_add_warp(s_hist, sv >> 21, sb < num_blocks);
    __syncthreads();
    uint32_t q_rank = min(
        1023u,
        max(static_cast<uint32_t>((2880LL * 1024) / num_blocks),
            static_cast<uint32_t>((static_cast<int64_t>(DSV41_TOPK_BLOCKS) * 1024) / num_blocks) +
                24u));
    SplitResult r1 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, q_rank);
    uint32_t b1 = r1.bin;
    uint32_t rem1 = q_rank - r1.gt;
    bool ms = (sb < num_blocks) && ((sv >> 21) == b1);
    hist_add_warp(s_hist, ms ? ((sv >> 10) & 0x7FFu) : 0u, ms);
    __syncthreads();
    SplitResult r2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, rem1);
    uint32_t tlo = (b1 << 21) | (r2.bin << 10);

    const int32_t full_b = (num_blocks + kThreads - 1) & ~(kThreads - 1);
    for (int32_t b = tid; b < full_b; b += kThreads) {
      bool in_b = b < num_blocks;
      uint32_t bm = 0u;
      if (in_b) {
        if (b == last_blk) {
          bm = 0xFFFFFFFFu;
        } else {
          uint4 a = ld_global_cs_u4(row4 + b * 2);
          uint4 c = ld_global_cs_u4(row4 + b * 2 + 1);
          bm = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(c.x, c.y), max(c.z, c.w)));
        }
      }
      bool p = in_b && (bm >= tlo);
      if (__any_sync(0xFFFFFFFFu, p)) {
        uint32_t pos_s = warp_alloc(&s_cnt, p);
        if (p && pos_s < kCandCapSmem) {
          s_buf.val[pos_s] = bm;
          s_buf.idx[pos_s] = b;
        }
      }
    }
    __syncthreads();

    uint32_t cnt = s_cnt;
    if (cnt >= static_cast<uint32_t>(DSV41_TOPK_BLOCKS) &&
        cnt <= static_cast<uint32_t>(kCandCapSmem)) {
      resolve_smem_exact<DSV41_TOPK_BLOCKS, false>(
          s_hist, s_warp_tot, s_res, &s_buf, s_out, &s_out_cnt, &s_tie_cnt, nullptr, cnt);
    } else {
      uint32_t* __restrict__ brow = block_scores + local_q * max_blocks;
      for (int32_t b = tid; b < num_blocks; b += kThreads) {
        uint32_t bm = 0xFFFFFFFFu;
        if (b < last_blk) {
          uint4 a = ld_global_coh(row4 + b * 2);
          uint4 c = ld_global_coh(row4 + b * 2 + 1);
          bm = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(c.x, c.y), max(c.z, c.w)));
        }
        brow[b] = bm;
      }
      __syncthreads();
      fallback_global_exact<DSV41_TOPK_BLOCKS, false, false>(
          brow, nullptr, num_blocks, s_hist, s_warp_tot, s_res, s_out, &s_out_cnt);
    }

    if (num_blocks <= 131072) {
      bitmap_sort_emit_asc<DSV41_TOPK_BLOCKS>(
          s_out, reinterpret_cast<uint32_t*>(&s_buf), s_warp_tot, out_row, num_blocks);
    } else {
      bitonic_sort_asc<DSV41_TOPK_BLOCKS>(s_out);
      int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
      const int4* __restrict__ sout4 = reinterpret_cast<const int4*>(s_out);
      for (int i = tid; i < DSV41_TOPK_BLOCKS / 4; i += kThreads) out4[i] = sout4[i];
    }
  } else {
    uint32_t* __restrict__ brow = block_scores + local_q * max_blocks;
    for (int32_t b = tid; b < num_blocks; b += kThreads) {
      uint32_t bmax = 0u;
      if (b == last_blk) {
        bmax = 0xFFFFFFFFu;
      } else {
        int32_t e0 = b * DSV41_CBLOCK;
        int32_t e1 = min(e0 + DSV41_CBLOCK, visible);
        for (int32_t e = e0; e < e1; ++e) bmax = max(bmax, ld_global_coh(row + e));
      }
      brow[b] = bmax;
    }
    __syncthreads();
    radix_topk_row<DSV41_TOPK_BLOCKS, false, false, false>(
        brow, out_row, nullptr, num_blocks, num_blocks);
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// Fused L20 kernel: computes BOTH `topk_full` and `candidate_blocks` in one single HBM pass over
// `scores[q, visible]` (dynamic SMEM = 77,824 B -> 2 CTAs/SM).
extern "C" __global__ void __launch_bounds__(1024, 2) dsv41_select_topk_and_blocks(
    const uint32_t* __restrict__ scores,
    uint32_t* __restrict__ block_scores,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_cands,
    int64_t q_offset,
    int64_t requests,
    int64_t tokens,
    int64_t capacity,
    int64_t max_blocks) {
  static_assert(DSV41_CBLOCK == 8 && DSV41_TOPK <= kCandCapSmem &&
                    DSV41_TOPK_BLOCKS <= kCandCapSmem,
                "select_topk_and_blocks requires cblock=8 and topk/topk_blocks <= 3840");
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  extern __shared__ __align__(128) uint8_t dyn_smem[];
  CandBuf* s_buf_tok = reinterpret_cast<CandBuf*>(dyn_smem);
  CandBuf* s_buf_blk = reinterpret_cast<CandBuf*>(dyn_smem + sizeof(CandBuf));
  uint32_t* s_hist = reinterpret_cast<uint32_t*>(dyn_smem + 2 * sizeof(CandBuf));
  int32_t* s_out = reinterpret_cast<int32_t*>(s_hist + kBins11);
  __shared__ uint32_t s_warp_tot[kWarps];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_cnt_tok;
  __shared__ uint32_t s_cnt_blk;
  __shared__ uint32_t s_out_cnt;
  __shared__ uint32_t s_tie_cnt;

  // PDL prologue: pre-zero SMEM histogram and counters behind predecessor's tail (zero global reads).
  s_hist[tid] = 0u;
  s_hist[tid + 1024] = 0u;
  if (tid < 4) s_res[tid] = 0u;
  if (tid == 0) {
    s_cnt_tok = 0u;
    s_cnt_blk = 0u;
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  __syncthreads();

  int32_t pos = max(ld_global_coh(positions + token), 0);
  int32_t visible = (ld_global_coh(slots + token) >= 0)
                        ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity))
                        : 0;
  int32_t num_blocks = (visible + 7) >> 3;
  int32_t* __restrict__ topk_row = out_topk + token * DSV41_TOPK;
  int32_t* __restrict__ cand_row = out_cands + token * DSV41_TOPK_BLOCKS;

  if (visible <= DSV41_TOPK) {
    for (int i = tid; i < DSV41_TOPK; i += kThreads) topk_row[i] = (i < visible) ? i : -1;
    for (int i = tid; i < DSV41_TOPK_BLOCKS; i += kThreads) {
      cand_row[i] = (i < num_blocks) ? i : -1;
    }
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const uint32_t* __restrict__ row = scores + local_q * capacity;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t last_blk = num_blocks - 1;
  const bool need_cand_sel = (num_blocks > DSV41_TOPK_BLOCKS);

  // 1) Estimate thresholds when `visible > kCandCapSmem`; for shorter contexts (`<= 3840`),
  //    every visible element fits directly in SMEM (`tlo_tok = 0u`) without sampling.
  uint32_t tlo_tok = 0u;
  uint32_t tlo_blk = 0u;
  if (visible > kCandCapSmem || need_cand_sel) {
    int32_t bstride = max(1, num_blocks >> 10);
    int32_t sb = tid * bstride;
    bool sb_ok = (sb < num_blocks);
    uint4 sa = make_uint4(0u, 0u, 0u, 0u);
    uint4 sc = sa;
    uint32_t sbm = 0u;
    if (sb_ok) {
      if (sb == last_blk) {
        int32_t e0 = sb * 8;
        sa.x = (e0 + 0 < visible) ? ld_global_coh(row + e0 + 0) : 0u;
        sa.y = (e0 + 1 < visible) ? ld_global_coh(row + e0 + 1) : 0u;
        sa.z = (e0 + 2 < visible) ? ld_global_coh(row + e0 + 2) : 0u;
        sa.w = (e0 + 3 < visible) ? ld_global_coh(row + e0 + 3) : 0u;
        sc.x = (e0 + 4 < visible) ? ld_global_coh(row + e0 + 4) : 0u;
        sc.y = (e0 + 5 < visible) ? ld_global_coh(row + e0 + 5) : 0u;
        sc.z = (e0 + 6 < visible) ? ld_global_coh(row + e0 + 6) : 0u;
        sc.w = (e0 + 7 < visible) ? ld_global_coh(row + e0 + 7) : 0u;
        sbm = 0xFFFFFFFFu;
      } else {
        sa = ld_global_coh(row4 + sb * 2);
        sc = ld_global_coh(row4 + sb * 2 + 1);
        sbm = max(max(max(sa.x, sa.y), max(sa.z, sa.w)), max(max(sc.x, sc.y), max(sc.z, sc.w)));
      }
    }

    if (visible > kCandCapSmem) {
      hist_add_warp(s_hist, sa.x >> 21, sb_ok && (sb < last_blk));
      hist_add_warp(s_hist, sa.y >> 21, sb_ok && (sb < last_blk));
      hist_add_warp(s_hist, sa.z >> 21, sb_ok && (sb < last_blk));
      hist_add_warp(s_hist, sa.w >> 21, sb_ok && (sb < last_blk));
      __syncthreads();
      uint32_t target_tok = (DSV41_TOPK <= 512) ? 1400u : 2880u;
      uint32_t exp_rt = static_cast<uint32_t>((static_cast<int64_t>(DSV41_TOPK) * 4096) / visible);
      uint32_t q_rt = min(
          4095u,
          max(static_cast<uint32_t>((static_cast<int64_t>(target_tok) * 4096) / visible),
              exp_rt + 16u));
      SplitResult rt1 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, q_rt);
      uint32_t total_samp = s_warp_tot[kWarps - 1];
      if (total_samp >= q_rt) {
        uint32_t bt1 = rt1.bin;
        uint32_t remt1 = q_rt - rt1.gt;
        auto mt = [&](uint32_t v) { return sb_ok && (sb < last_blk) && ((v >> 21) == bt1); };
        hist_add_warp(s_hist, (sa.x >> 10) & 0x7FFu, mt(sa.x));
        hist_add_warp(s_hist, (sa.y >> 10) & 0x7FFu, mt(sa.y));
        hist_add_warp(s_hist, (sa.z >> 10) & 0x7FFu, mt(sa.z));
        hist_add_warp(s_hist, (sa.w >> 10) & 0x7FFu, mt(sa.w));
        __syncthreads();
        SplitResult rt2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, remt1);
        tlo_tok = (bt1 << 21) | (rt2.bin << 10);
      }
    }

    if (need_cand_sel) {
      hist_add_warp(s_hist, sbm >> 21, sb_ok);
      __syncthreads();
      uint32_t q_rb = min(
          1023u,
          max(static_cast<uint32_t>((2880LL * 1024) / num_blocks),
              static_cast<uint32_t>((static_cast<int64_t>(DSV41_TOPK_BLOCKS) * 1024) / num_blocks) +
                  24u));
      SplitResult rb1 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, q_rb);
      uint32_t bb1 = rb1.bin;
      uint32_t remb1 = q_rb - rb1.gt;
      bool mb = sb_ok && ((sbm >> 21) == bb1);
      hist_add_warp(s_hist, mb ? ((sbm >> 10) & 0x7FFu) : 0u, mb);
      __syncthreads();
      SplitResult rb2 = find_pivot_bin_desc<kBins11>(s_hist, s_warp_tot, s_res, remb1);
      tlo_blk = (bb1 << 21) | (rb2.bin << 10);
    }
  }

  // 2) Single coalesced streaming scan collecting both token and block-max survivors.
  const int32_t full_b = (num_blocks + kThreads - 1) & ~(kThreads - 1);
  for (int32_t b = tid; b < full_b; b += kThreads) {
    bool in_b = b < num_blocks;
    uint4 a = make_uint4(0u, 0u, 0u, 0u);
    uint4 c = a;
    uint32_t bm = 0u;
    int32_t base = b << 3;
    if (in_b) {
      if (b < last_blk) {
        a = ld_global_cs_u4(row4 + b * 2);
        c = ld_global_cs_u4(row4 + b * 2 + 1);
        bm = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(c.x, c.y), max(c.z, c.w)));
      } else {
        a.x = (base + 0 < visible) ? ld_global_coh(row + base + 0) : 0u;
        a.y = (base + 1 < visible) ? ld_global_coh(row + base + 1) : 0u;
        a.z = (base + 2 < visible) ? ld_global_coh(row + base + 2) : 0u;
        a.w = (base + 3 < visible) ? ld_global_coh(row + base + 3) : 0u;
        c.x = (base + 4 < visible) ? ld_global_coh(row + base + 4) : 0u;
        c.y = (base + 5 < visible) ? ld_global_coh(row + base + 5) : 0u;
        c.z = (base + 6 < visible) ? ld_global_coh(row + base + 6) : 0u;
        c.w = (base + 7 < visible) ? ld_global_coh(row + base + 7) : 0u;
        bm = 0xFFFFFFFFu;
      }
    }
    if (need_cand_sel) {
      bool pb = in_b && (bm >= tlo_blk);
      if (__any_sync(0xFFFFFFFFu, pb)) {
        uint32_t p = warp_alloc(&s_cnt_blk, pb);
        if (pb && p < kCandCapSmem) {
          s_buf_blk->val[p] = bm;
          s_buf_blk->idx[p] = b;
        }
      }
    }
    bool any_tok = in_b && (bm >= tlo_tok);
    if (__any_sync(0xFFFFFFFFu, any_tok)) {
      auto push = [&](uint32_t v, int32_t off) {
        bool pt = any_tok && ((base + off) < visible) && (v >= tlo_tok);
        if (__any_sync(0xFFFFFFFFu, pt)) {
          uint32_t p = warp_alloc(&s_cnt_tok, pt);
          if (pt && p < kCandCapSmem) {
            s_buf_tok->val[p] = v;
            s_buf_tok->idx[p] = base + off;
          }
        }
      };
      push(a.x, 0);
      push(a.y, 1);
      push(a.z, 2);
      push(a.w, 3);
      push(c.x, 4);
      push(c.y, 5);
      push(c.z, 6);
      push(c.w, 7);
    }
  }
  __syncthreads();

  // 3) Resolve & emit `topk_row`.
  uint32_t cnt_t = s_cnt_tok;
  if (cnt_t >= static_cast<uint32_t>(DSV41_TOPK) && cnt_t <= static_cast<uint32_t>(kCandCapSmem)) {
    resolve_smem_exact<DSV41_TOPK, false>(
        s_hist, s_warp_tot, s_res, s_buf_tok, s_out, &s_out_cnt, &s_tie_cnt, nullptr, cnt_t);
  } else {
    fallback_global_exact<DSV41_TOPK, false, false>(
        row, nullptr, visible, s_hist, s_warp_tot, s_res, s_out, &s_out_cnt);
  }
  if (visible <= 131072) {
    bitmap_sort_emit_asc<DSV41_TOPK>(
        s_out, reinterpret_cast<uint32_t*>(s_buf_tok), s_warp_tot, topk_row, visible);
  } else {
    bitonic_sort_asc<DSV41_TOPK>(s_out);
    for (int i = tid; i < DSV41_TOPK / 4; i += kThreads) {
      reinterpret_cast<int4*>(topk_row)[i] = reinterpret_cast<const int4*>(s_out)[i];
    }
  }
  __syncthreads();

  // 4) Resolve & emit `cand_row`.
  if (!need_cand_sel) {
    for (int i = tid; i < DSV41_TOPK_BLOCKS; i += kThreads) {
      cand_row[i] = (i < num_blocks) ? i : -1;
    }
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }
  uint32_t cnt_b = s_cnt_blk;
  if (cnt_b >= static_cast<uint32_t>(DSV41_TOPK_BLOCKS) &&
      cnt_b <= static_cast<uint32_t>(kCandCapSmem)) {
    resolve_smem_exact<DSV41_TOPK_BLOCKS, false>(
        s_hist, s_warp_tot, s_res, s_buf_blk, s_out, &s_out_cnt, &s_tie_cnt, nullptr, cnt_b);
  } else {
    uint32_t* brow = block_scores + local_q * max_blocks;
    for (int32_t b = tid; b < num_blocks; b += kThreads) {
      uint32_t bm = 0xFFFFFFFFu;
      if (b < last_blk) {
        uint4 a = ld_global_coh(row4 + b * 2);
        uint4 c = ld_global_coh(row4 + b * 2 + 1);
        bm = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(c.x, c.y), max(c.z, c.w)));
      }
      brow[b] = bm;
    }
    __syncthreads();
    fallback_global_exact<DSV41_TOPK_BLOCKS, false, false>(
        brow, nullptr, num_blocks, s_hist, s_warp_tot, s_res, s_out, &s_out_cnt);
  }
  if (num_blocks <= 131072) {
    bitmap_sort_emit_asc<DSV41_TOPK_BLOCKS>(
        s_out, reinterpret_cast<uint32_t*>(s_buf_blk), s_warp_tot, cand_row, num_blocks);
  } else {
    bitonic_sort_asc<DSV41_TOPK_BLOCKS>(s_out);
    for (int i = tid; i < DSV41_TOPK_BLOCKS / 4; i += kThreads) {
      reinterpret_cast<int4*>(cand_row)[i] = reinterpret_cast<const int4*>(s_out)[i];
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

#ifndef HLSE_KERNEL_SELECT_TOPK_CANDIDATES_REG512
extern "C" __global__ void __launch_bounds__(1024, 2) dsv41_select_topk_candidates(
    const uint32_t* __restrict__ scores,
    const int32_t* __restrict__ candidates,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t requests,
    int64_t tokens,
    int64_t capacity) {
  (void)offsets;
  (void)requests;
  (void)tokens;
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  int32_t pos = max(ld_global_coh(positions + token), 0);
  int32_t visible = (ld_global_coh(slots + token) >= 0)
                        ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity))
                        : 0;
  int32_t* __restrict__ out_row = out + local_q * DSV41_TOPK;

  if (visible <= DSV41_TOPK) {
    for (int i = tid; i < DSV41_TOPK; i += kThreads) out_row[i] = (i < visible) ? i : -1;
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  constexpr int32_t kCandCap = DSV41_TOPK_BLOCKS * DSV41_CBLOCK;
  // When `num_blks < TOPK_BLOCKS`, `SelectCandidateBlocks` populates `[0, num_blks)` with
  // valid blocks and fills `[num_blks, TOPK_BLOCKS)` with `-1` (score 0), so scanning only
  // `eff_cap = num_blks * CBLOCK` is bit-exact and bypasses threshold sampling for <= 3840 keys.
  int32_t num_blks = (visible + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
  int32_t eff_cap = (num_blks < DSV41_TOPK_BLOCKS) ? (num_blks * DSV41_CBLOCK) : kCandCap;
  const uint32_t* __restrict__ row = scores + local_q * kCandCap;
  const int32_t* __restrict__ cand_row = candidates + local_q * DSV41_TOPK_BLOCKS;
  radix_topk_row<DSV41_TOPK, true, true, false>(row, out_row, cand_row, eff_cap, visible);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // !HLSE_KERNEL_SELECT_TOPK_CANDIDATES_REG512

#ifdef HLSE_KERNEL_BLKMAX
// ============================================================================
// Mathematically Exact Block-Max Superset Top-K — 512 threads/CTA:
//   - `dsv41_select_topk_full_blkmax`: 1-pass sample+filter over pre-emitted
//     8-key `blk_max` (8x less HBM, L2-resident at q_chunk=512!), resolves exact
//     top-K blocks in SMEM (with exact 3-pass `blk_max` fallback for heavy ties),
//     loads only the `<= K + 1` winning blocks from `scores`, and resolves exact
//     top-K elements in SMEM. 100.000% bit-exact (`0` diffs) on all distributions.
//   - `dsv41_select_candidate_blocks_blkmax`: reads ONLY `blk_max` (4 CTAs/SM,
//     zero spills, zero reads of `scores`) to pick exact top-2048 blocks.
// ============================================================================
namespace blkmax {

constexpr int kThr512 = 512;
constexpr int kWarps16 = 16;

template <int kBins>
__device__ __forceinline__ SplitResult find_pivot_desc_512(
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res,
    uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  static constexpr int PER = kBins / kThr512;
  uint32_t sum_loc = 0u;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    sum_loc += s_hist[(kBins - 1) - (tid * PER + i)];
  }
  uint32_t inc = sum_loc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wv = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += v;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wv;
  }
  __syncthreads();
  uint32_t base = s_warp_tot[warp] + (inc - sum_loc);
  if (base < target && base + sum_loc >= target) {
    uint32_t acc = base;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      int idx = (kBins - 1) - (tid * PER + i);
      uint32_t ci = s_hist[idx];
      if (acc + ci >= target) {
        s_res[0] = static_cast<uint32_t>(idx);
        s_res[1] = acc;
        s_res[2] = ci;
        break;
      }
      acc += ci;
    }
  }
  // Each thread zeroes its own disjoint `s_hist` bins after the single pivot thread reads them;
  // the trailing barrier makes both `s_res` and the zeroed histogram visible to the next pass.
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    s_hist[(kBins - 1) - (tid * PER + i)] = 0u;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

template <int kBins>
__device__ __forceinline__ SplitResult find_pivot_asc_512(
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res,
    uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  static constexpr int PER = kBins / kThr512;
  uint32_t sum_loc = 0u;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    sum_loc += s_hist[tid * PER + i];
  }
  uint32_t inc = sum_loc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wv = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += v;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wv;
  }
  __syncthreads();
  uint32_t base = s_warp_tot[warp] + (inc - sum_loc);
  if (base < target && base + sum_loc >= target) {
    uint32_t acc = base;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      int idx = tid * PER + i;
      uint32_t ci = s_hist[idx];
      if (acc + ci >= target) {
        s_res[0] = static_cast<uint32_t>(idx);
        s_res[1] = acc;
        s_res[2] = ci;
        break;
      }
      acc += ci;
    }
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    s_hist[tid * PER + i] = 0u;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

template <int kN>
__device__ __forceinline__ void bitonic_sort_asc_512(int32_t* arr) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kN; i += kThr512) {
        int ixj = i ^ j;
        if (ixj > i) {
          int32_t a = arr[i];
          int32_t b = arr[ixj];
          bool asc = (i & k) == 0;
          if ((asc && a > b) || (!asc && a < b)) {
            arr[i] = b;
            arr[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

// Pre-zeroed 3-barrier bitmap prefix-sum + coalesced int4 emit for 512-thread kernels.
// Precondition: `s_bitmap[0..n_words-1]` already contains the exact `kTopK` set bits.
template <int kTopK, int kMaxWpt = 8>
__device__ __forceinline__ void bitmap_scan_emit_512(
    const uint32_t* __restrict__ s_bitmap,
    int32_t* __restrict__ s_sorted,
    uint32_t* __restrict__ s_warp_tot,
    int32_t* __restrict__ out_row,
    int32_t max_val_excl) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_words = (max_val_excl + 31) >> 5;
  const int wpt = (kMaxWpt == 1) ? 1 : ((n_words + kThr512 - 1) / kThr512);
  const int w0 = tid * wpt;
  uint32_t my_cnt = 0u;
  uint32_t wv[kMaxWpt];
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    if (j < wpt && (w0 + j) < n_words) {
      wv[j] = s_bitmap[w0 + j];
      my_cnt += __popc(wv[j]);
    } else {
      wv[j] = 0u;
    }
  }

  uint32_t w_inc = my_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += up;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wt;
  }
  __syncthreads();

  uint32_t pos = s_warp_tot[warp] + (w_inc - my_cnt);
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    uint32_t m = wv[j];
    int32_t base = (w0 + j) << 5;
    while (m) {
      int b = __ffs(m) - 1;
      s_sorted[pos++] = base + b;
      m &= (m - 1u);
    }
  }
  __syncthreads();

  int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
  const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
  for (int i = tid; i < kTopK / 4; i += kThr512) out4[i] = src4[i];
}

struct ThrCut {
  uint32_t thr;
  int32_t cutoff;
};

// 1-pass register-resident 11+11+10-bit exact radix select over `rv[0..kMaxVec-1]` (`uint4`,
// `4 * kMaxVec <= 32` elements/thread, `vmask` bit `j*4+k` = valid). Eliminates threshold
// sampling, second HBM scans, and SMEM candidate compaction while preserving exact smallest-index
// tie-breaking. Precondition & postcondition: `s_hist[0..2047]` is zeroed.
template <int kMaxVec, int kTopK>
__device__ __forceinline__ ThrCut reg_radix_select_512(
    const uint4 rv[kMaxVec],
    uint32_t vmask,
    int active_vecs,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      hist_add_warp(s_hist, rv[j].x >> 21, (vmask & (1u << (b + 0u))) != 0u);
      hist_add_warp(s_hist, rv[j].y >> 21, (vmask & (1u << (b + 1u))) != 0u);
      hist_add_warp(s_hist, rv[j].z >> 21, (vmask & (1u << (b + 2u))) != 0u);
      hist_add_warp(s_hist, rv[j].w >> 21, (vmask & (1u << (b + 3u))) != 0u);
    }
  }
  __syncthreads();
  SplitResult r1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, kTopK);
  uint32_t b1 = r1.bin;
  uint32_t rem1 = kTopK - r1.gt;
  if (r1.cnt == rem1) {
    return ThrCut{b1 << 21, 0x7FFFFFFF};
  }

  uint32_t m1 = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if ((vmask & (1u << (b + 0u))) && ((rv[j].x >> 21) == b1)) m1 |= (1u << (b + 0u));
      if ((vmask & (1u << (b + 1u))) && ((rv[j].y >> 21) == b1)) m1 |= (1u << (b + 1u));
      if ((vmask & (1u << (b + 2u))) && ((rv[j].z >> 21) == b1)) m1 |= (1u << (b + 2u));
      if ((vmask & (1u << (b + 3u))) && ((rv[j].w >> 21) == b1)) m1 |= (1u << (b + 3u));
    }
  }
  if (__any_sync(0xFFFFFFFFu, m1 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m1 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, (rv[j].x >> 10) & 0x7FFu, (m1 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, (rv[j].y >> 10) & 0x7FFu, (m1 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, (rv[j].z >> 10) & 0x7FFu, (m1 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, (rv[j].w >> 10) & 0x7FFu, (m1 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  SplitResult r2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  uint32_t top22 = (b1 << 11) | r2.bin;
  uint32_t rem2 = rem1 - r2.gt;
  if (r2.cnt == rem2) {
    return ThrCut{top22 << 10, 0x7FFFFFFF};
  }

  uint32_t m2 = 0u;
  if (m1 != 0u) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if ((m1 & (1u << (b + 0u))) && ((rv[j].x >> 10) == top22)) m2 |= (1u << (b + 0u));
        if ((m1 & (1u << (b + 1u))) && ((rv[j].y >> 10) == top22)) m2 |= (1u << (b + 1u));
        if ((m1 & (1u << (b + 2u))) && ((rv[j].z >> 10) == top22)) m2 |= (1u << (b + 2u));
        if ((m1 & (1u << (b + 3u))) && ((rv[j].w >> 10) == top22)) m2 |= (1u << (b + 3u));
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, m2 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m2 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, rv[j].x & 0x3FFu, (m2 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, rv[j].y & 0x3FFu, (m2 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, rv[j].z & 0x3FFu, (m2 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, rv[j].w & 0x3FFu, (m2 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  SplitResult r3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, rem2);
  uint32_t thr = (top22 << 10) | r3.bin;
  uint32_t ties = rem2 - r3.gt;
  int32_t cutoff = 0x7FFFFFFF;
  if (r3.cnt > ties && ties > 0u) {
    uint32_t m3 = 0u;
    if (m2 != 0u) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if ((m2 & (1u << (b + 0u))) && (rv[j].x == thr)) m3 |= (1u << (b + 0u));
          if ((m2 & (1u << (b + 1u))) && (rv[j].y == thr)) m3 |= (1u << (b + 1u));
          if ((m2 & (1u << (b + 2u))) && (rv[j].z == thr)) m3 |= (1u << (b + 2u));
          if ((m2 & (1u << (b + 3u))) && (rv[j].w == thr)) m3 |= (1u << (b + 3u));
        }
      }
    }
    if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m3 & (0xFu << b)) != 0u)) {
            uint32_t base = static_cast<uint32_t>((j * kThr512 + tid) << 2);
            hist_add_warp(s_hist, (base + 0u) >> 10, (m3 & (1u << (b + 0u))) != 0u);
            hist_add_warp(s_hist, (base + 1u) >> 10, (m3 & (1u << (b + 1u))) != 0u);
            hist_add_warp(s_hist, (base + 2u) >> 10, (m3 & (1u << (b + 2u))) != 0u);
            hist_add_warp(s_hist, (base + 3u) >> 10, (m3 & (1u << (b + 3u))) != 0u);
          }
        }
      }
    }
    __syncthreads();
    SplitResult th = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ties);
    uint32_t hb = th.bin;
    uint32_t ln = ties - th.gt;
    if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m3 & (0xFu << b)) != 0u)) {
            uint32_t base = static_cast<uint32_t>((j * kThr512 + tid) << 2);
            hist_add_warp(
                s_hist, (base + 0u) & 0x3FFu,
                ((m3 & (1u << (b + 0u))) != 0u) && (((base + 0u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 1u) & 0x3FFu,
                ((m3 & (1u << (b + 1u))) != 0u) && (((base + 1u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 2u) & 0x3FFu,
                ((m3 & (1u << (b + 2u))) != 0u) && (((base + 2u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 3u) & 0x3FFu,
                ((m3 & (1u << (b + 3u))) != 0u) && (((base + 3u) >> 10) == hb));
          }
        }
      }
    }
    __syncthreads();
    SplitResult tl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ln);
    cutoff = static_cast<int32_t>((hb << 10) | tl.bin);
  } else if (ties == 0u) {
    cutoff = -1;
  }
  return ThrCut{thr, cutoff};
}

// Load up to `kMaxVec` `uint4`s (= `4 * kMaxVec` elements/thread) from `row` into `rv` and build
// `vmask`, cleanly handling arbitrary non-multiple-of-4 `n` and optional `force_max_idx` (`-1` off).
template <int kMaxVec, bool kSkipZero>
__device__ __forceinline__ uint32_t load_vec_row_512(
    const uint32_t* __restrict__ row,
    int32_t n,
    int32_t force_max_idx,
    int active_vecs,
    uint4 rv[kMaxVec]) {
  const int tid = threadIdx.x;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t vec_n = n >> 2;
  uint32_t vmask = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    rv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (j < active_vecs) {
      int32_t vi = j * kThr512 + tid;
      int32_t base = vi << 2;
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if (vi < vec_n) {
        uint4 v = ld_global_cs_u4(row4 + vi);
        if (force_max_idx >= base && force_max_idx < base + 4) {
          int lane4 = force_max_idx - base;
          if (lane4 == 0) v.x = 0xFFFFFFFFu;
          else if (lane4 == 1) v.y = 0xFFFFFFFFu;
          else if (lane4 == 2) v.z = 0xFFFFFFFFu;
          else v.w = 0xFFFFFFFFu;
        }
        rv[j] = v;
        if (!kSkipZero || v.x != 0u) vmask |= (1u << (b + 0u));
        if (!kSkipZero || v.y != 0u) vmask |= (1u << (b + 1u));
        if (!kSkipZero || v.z != 0u) vmask |= (1u << (b + 2u));
        if (!kSkipZero || v.w != 0u) vmask |= (1u << (b + 3u));
      } else if (base < n) {
        auto ld_one = [&](int k) -> uint32_t {
          int32_t idx = base + k;
          if (idx >= n) return 0u;
          uint32_t val = (idx == force_max_idx) ? 0xFFFFFFFFu : ld_global_coh(row + idx);
          if (!kSkipZero || val != 0u) vmask |= (1u << (b + static_cast<uint32_t>(k)));
          return val;
        };
        rv[j].x = ld_one(0);
        rv[j].y = ld_one(1);
        rv[j].z = ld_one(2);
        rv[j].w = ld_one(3);
      }
    }
  }
  return vmask;
}

}  // namespace blkmax

#if defined(HLSE_KERNEL_SELECT_TOPK_CANDIDATES_REG512)
// 1-pass register-resident 512-thread candidate top-k (`eff_cap <= 16384`, `TOPK <= 512`,
// `CBLOCK == 8`): eliminates threshold sampling (1,024 stride-16 scalar LDGs), second HBM scan,
// SMEM candidate buffer, and `warp_alloc` in emit via pre-zeroed `s_bitmap` behind PDL wait.
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_select_topk_candidates(
    const uint32_t* __restrict__ scores,
    const int32_t* __restrict__ candidates,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t requests,
    int64_t tokens,
    int64_t capacity) {
  (void)offsets;
  (void)requests;
  (void)tokens;
  static_assert(
      DSV41_TOPK <= 512 && DSV41_CBLOCK == 8 && DSV41_TOPK_BLOCKS * DSV41_CBLOCK <= 16384,
      "REG512 requires TOPK<=512, CBLOCK==8, TOPK_BLOCKS*CBLOCK<=16384");
  using namespace blkmax;
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  __shared__ __align__(16) uint32_t s_bitmap[4096];
  __shared__ __align__(16) int32_t s_sorted[DSV41_TOPK];
  __shared__ uint32_t s_hist[kBins11];
  __shared__ uint32_t s_warp_tot[kWarps16];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  // Hide both `s_hist` and `s_bitmap` zeroing + sync behind `index_score_candidates`'s tail.
  for (int i = tid; i < kBins11; i += kThr512) s_hist[i] = 0u;
  for (int i = tid; i < 4096; i += kThr512) s_bitmap[i] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  int32_t pos = max(ld_global_coh(positions + token), 0);
  int32_t visible = (ld_global_coh(slots + token) >= 0)
                        ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity))
                        : 0;
  int32_t* __restrict__ out_row = out + local_q * DSV41_TOPK;

  if (visible <= DSV41_TOPK) {
    for (int i = tid; i < DSV41_TOPK; i += kThr512) out_row[i] = (i < visible) ? i : -1;
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  constexpr int32_t kCandCap = DSV41_TOPK_BLOCKS * DSV41_CBLOCK;
  int32_t num_blks = (visible + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
  int32_t eff_cap = (num_blks < DSV41_TOPK_BLOCKS) ? (num_blks * DSV41_CBLOCK) : kCandCap;
  const int active_vecs = ((eff_cap >> 2) + kThr512 - 1) >> 9;

  uint4 rv[8];
  uint32_t vmask =
      load_vec_row_512<8, true>(scores + local_q * kCandCap, eff_cap, -1, active_vecs, rv);
  ThrCut tc = reg_radix_select_512<8, DSV41_TOPK>(rv, vmask, active_vecs, s_hist, s_warp_tot, s_res);

  const int32_t* __restrict__ cand_row = candidates + local_q * DSV41_TOPK_BLOCKS;
  if (visible <= 131072) {
    // Each 4-aligned `uint4` lies inside a single 8-key candidate block (`base >> 3`),
    // so load `blk` at most once per `uint4` and bit-OR up to 4 bits into `s_bitmap`.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr512 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (b + 0u))) &&
            ((rv[j].x > tc.thr) || (rv[j].x == tc.thr && (base + 0) <= tc.cutoff)))
          take |= 1u;
        if ((vmask & (1u << (b + 1u))) &&
            ((rv[j].y > tc.thr) || (rv[j].y == tc.thr && (base + 1) <= tc.cutoff)))
          take |= 2u;
        if ((vmask & (1u << (b + 2u))) &&
            ((rv[j].z > tc.thr) || (rv[j].z == tc.thr && (base + 2) <= tc.cutoff)))
          take |= 4u;
        if ((vmask & (1u << (b + 3u))) &&
            ((rv[j].w > tc.thr) || (rv[j].w == tc.thr && (base + 3) <= tc.cutoff)))
          take |= 8u;
        if (take != 0u) {
          int32_t blk = ld_global_coh(cand_row + (base >> 3));
          int32_t m0 = (blk << 3) | (base & 7);
          atomicOr(&s_bitmap[m0 >> 5], take << (m0 & 31));
        }
      }
    }
    __syncthreads();
    bitmap_scan_emit_512<DSV41_TOPK, 8>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
  } else {
    auto emit_arr = [&](uint32_t v, int32_t raw_idx, bool valid) {
      bool tk = valid && ((v > tc.thr) || (v == tc.thr && raw_idx <= tc.cutoff));
      if (__any_sync(0xFFFFFFFFu, tk)) {
        uint32_t p = warp_alloc(&s_out_cnt, tk);
        if (tk) {
          int32_t blk = ld_global_coh(cand_row + (raw_idx >> 3));
          s_sorted[p] = (blk << 3) | (raw_idx & 7);
        }
      }
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr512 + tid) << 2;
        emit_arr(rv[j].x, base + 0, (vmask & (1u << (b + 0u))) != 0u);
        emit_arr(rv[j].y, base + 1, (vmask & (1u << (b + 1u))) != 0u);
        emit_arr(rv[j].z, base + 2, (vmask & (1u << (b + 2u))) != 0u);
        emit_arr(rv[j].w, base + 3, (vmask & (1u << (b + 3u))) != 0u);
      }
    }
    __syncthreads();
    bitonic_sort_asc_512<DSV41_TOPK>(s_sorted);
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
    for (int i = tid; i < DSV41_TOPK / 4; i += kThr512) out4[i] = src4[i];
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

#if defined(HLSE_KERNEL_SELECT_TOPK_FULL_BLKMAX)
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_select_topk_full_blkmax(
    const uint32_t* __restrict__ scores,
    const uint32_t* __restrict__ blk_max,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t out_offset,
    int64_t capacity,
    int64_t max_blocks) {
  static_assert(DSV41_TOPK <= 512, "blkmax requires TOPK <= 512");
  using namespace blkmax;
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  // Stage-1 register cap covers full 128K context (`ratio=2`: 8192 blks; `ratio=1`: 16384 blks).
  static constexpr int kMaxVec = (DSV41_RATIO == 2) ? 4 : 8;
  static constexpr int32_t kRegBlkCap = kMaxVec * kThr512 * 4;

  __shared__ __align__(16) uint32_t s_bitmap[4096];
  __shared__ __align__(16) int32_t s_sorted[DSV41_TOPK];
  __shared__ uint32_t s_hist[kBins11];
  __shared__ int32_t s_blks[DSV41_TOPK];
  __shared__ uint32_t s_warp_tot[kWarps16];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  // PDL prologue: hide `s_hist` + `s_bitmap` zeroing & sync behind `index_score_full_blkmax` tail.
  for (int i = tid; i < kBins11; i += kThr512) s_hist[i] = 0u;
  for (int i = tid; i < 4096; i += kThr512) s_bitmap[i] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  int32_t pos = ld_global_coh(positions + token);
  if (pos < 0) pos = 0;
  bool writes = ld_global_coh(slots + token) >= 0;
  int32_t visible = writes ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity)) : 0;
  int32_t* __restrict__ out_row = out + (out_offset + local_q) * DSV41_TOPK;
  if (visible <= DSV41_TOPK) {
    for (int i = tid; i < DSV41_TOPK; i += kThr512) out_row[i] = (i < visible) ? i : -1;
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const uint32_t* __restrict__ row = scores + local_q * capacity;
  const uint32_t* __restrict__ bm = blk_max + local_q * max_blocks;
  const int32_t full_blks = visible >> 3;
  int32_t my_blk = tid;
  int32_t nb_full = full_blks;

  // Stage 1: Exact top-K full blocks -> `my_blk` per thread (`tid < nb_full`).
  if (full_blks > DSV41_TOPK) {
    if (full_blks <= kRegBlkCap) {
      const int active_vecs = (((full_blks + 3) >> 2) + kThr512 - 1) >> 9;
      uint4 bv[kMaxVec];
      uint32_t vmask = load_vec_row_512<kMaxVec, false>(bm, full_blks, -1, active_vecs, bv);
      ThrCut tc = reg_radix_select_512<kMaxVec, DSV41_TOPK>(
          bv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
      auto emit_blk = [&](uint32_t val, int32_t b, bool valid) {
        bool tk = valid && ((val > tc.thr) || (val == tc.thr && b <= tc.cutoff));
        if (__any_sync(0xFFFFFFFFu, tk)) {
          uint32_t p = warp_alloc(&s_out_cnt, tk);
          if (tk) s_blks[p] = b;
        }
      };
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t bm_b = static_cast<uint32_t>(j << 2);
          const int32_t base = (j * kThr512 + tid) << 2;
          emit_blk(bv[j].x, base + 0, (vmask & (1u << (bm_b + 0u))) != 0u);
          emit_blk(bv[j].y, base + 1, (vmask & (1u << (bm_b + 1u))) != 0u);
          emit_blk(bv[j].z, base + 2, (vmask & (1u << (bm_b + 2u))) != 0u);
          emit_blk(bv[j].w, base + 3, (vmask & (1u << (bm_b + 3u))) != 0u);
        }
      }
      __syncthreads();
    } else {
      // Exact global 3-pass fallback for >128K/256K contexts (`full_blks > kRegBlkCap`).
      const uint4* bm4 = reinterpret_cast<const uint4*>(bm);
      const int32_t vec_b = full_blks >> 2;
      const int32_t tail_b0 = vec_b << 2;
      const int32_t full_vb = (vec_b + kThr512 - 1) & ~(kThr512 - 1);

      for (int32_t vi = tid; vi < full_vb; vi += kThr512) {
        bool iv = vi < vec_b;
        uint4 v = iv ? ld_global_coh(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
        hist_add_warp(s_hist, v.x >> 21, iv);
        hist_add_warp(s_hist, v.y >> 21, iv);
        hist_add_warp(s_hist, v.z >> 21, iv);
        hist_add_warp(s_hist, v.w >> 21, iv);
      }
      if (tid < (full_blks - tail_b0)) {
        atomicAdd(&s_hist[ld_global_coh(bm + tail_b0 + tid) >> 21], 1u);
      }
      __syncthreads();
      SplitResult r1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, DSV41_TOPK);
      uint32_t b1 = r1.bin;
      uint32_t rem1 = DSV41_TOPK - r1.gt;

      for (int32_t vi = tid; vi < full_vb; vi += kThr512) {
        bool iv = vi < vec_b;
        uint4 v = iv ? ld_global_coh(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
        hist_add_warp(s_hist, (v.x >> 10) & 0x7FFu, iv && ((v.x >> 21) == b1));
        hist_add_warp(s_hist, (v.y >> 10) & 0x7FFu, iv && ((v.y >> 21) == b1));
        hist_add_warp(s_hist, (v.z >> 10) & 0x7FFu, iv && ((v.z >> 21) == b1));
        hist_add_warp(s_hist, (v.w >> 10) & 0x7FFu, iv && ((v.w >> 21) == b1));
      }
      if (tid < (full_blks - tail_b0)) {
        uint32_t v = ld_global_coh(bm + tail_b0 + tid);
        if ((v >> 21) == b1) atomicAdd(&s_hist[(v >> 10) & 0x7FFu], 1u);
      }
      __syncthreads();
      SplitResult r2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, rem1);
      uint32_t top22 = (b1 << 11) | r2.bin;
      uint32_t rem2 = rem1 - r2.gt;

      for (int32_t vi = tid; vi < full_vb; vi += kThr512) {
        bool iv = vi < vec_b;
        uint4 v = iv ? ld_global_coh(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
        hist_add_warp(s_hist, v.x & 0x3FFu, iv && ((v.x >> 10) == top22));
        hist_add_warp(s_hist, v.y & 0x3FFu, iv && ((v.y >> 10) == top22));
        hist_add_warp(s_hist, v.z & 0x3FFu, iv && ((v.z >> 10) == top22));
        hist_add_warp(s_hist, v.w & 0x3FFu, iv && ((v.w >> 10) == top22));
      }
      if (tid < (full_blks - tail_b0)) {
        uint32_t v = ld_global_coh(bm + tail_b0 + tid);
        if ((v >> 10) == top22) atomicAdd(&s_hist[v & 0x3FFu], 1u);
      }
      __syncthreads();
      SplitResult r3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, rem2);
      uint32_t T_blk = (top22 << 10) | r3.bin;
      uint32_t eq_need = rem2 - r3.gt;

      int32_t eq_cut = full_blks;
      if (r3.cnt > eq_need && eq_need > 0u) {
        for (int32_t vi = tid; vi < full_vb; vi += kThr512) {
          bool iv = vi < vec_b;
          uint4 v = iv ? ld_global_coh(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
          int32_t b0 = vi << 2;
          hist_add_warp(s_hist, static_cast<uint32_t>(b0) >> 10, iv && v.x == T_blk);
          hist_add_warp(s_hist, static_cast<uint32_t>(b0 + 1) >> 10, iv && v.y == T_blk);
          hist_add_warp(s_hist, static_cast<uint32_t>(b0 + 2) >> 10, iv && v.z == T_blk);
          hist_add_warp(s_hist, static_cast<uint32_t>(b0 + 3) >> 10, iv && v.w == T_blk);
        }
        if (tid < (full_blks - tail_b0)) {
          int32_t b = tail_b0 + tid;
          if (ld_global_coh(bm + b) == T_blk) atomicAdd(&s_hist[static_cast<uint32_t>(b) >> 10], 1u);
        }
        __syncthreads();
        SplitResult bh = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, eq_need);
        uint32_t hb = bh.bin;
        uint32_t rem_b = eq_need - bh.gt;
        for (int i = tid; i < kBins10; i += kThr512) {
          int32_t b = static_cast<int32_t>((hb << 10) | static_cast<uint32_t>(i));
          s_hist[i] = (b < full_blks && ld_global_coh(bm + b) == T_blk) ? 1u : 0u;
        }
        __syncthreads();
        SplitResult bl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, rem_b);
        eq_cut = static_cast<int32_t>((hb << 10) | bl.bin);
      } else if (eq_need == 0u) {
        eq_cut = -1;
      }

      for (int32_t vi = tid; vi < full_vb; vi += kThr512) {
        bool iv = vi < vec_b;
        uint4 v = iv ? ld_global_coh(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
        int32_t b0 = vi << 2;
        auto pb = [&](uint32_t val, int32_t b) {
          bool tk = iv && ((val > T_blk) || (val == T_blk && b <= eq_cut));
          if (__any_sync(0xFFFFFFFFu, tk)) {
            uint32_t p = warp_alloc(&s_out_cnt, tk);
            if (tk) s_blks[p] = b;
          }
        };
        pb(v.x, b0);
        pb(v.y, b0 + 1);
        pb(v.z, b0 + 2);
        pb(v.w, b0 + 3);
      }
      if (tid < 32) {
        int32_t b = tail_b0 + tid;
        bool ok = b < full_blks;
        uint32_t v = ok ? ld_global_coh(bm + b) : 0u;
        bool tk = ok && ((v > T_blk) || (v == T_blk && b <= eq_cut));
        uint32_t p = warp_alloc(&s_out_cnt, tk);
        if (tk) s_blks[p] = b;
      }
      __syncthreads();
    }
    my_blk = s_blks[tid];
    nb_full = DSV41_TOPK;
  }

  // Stage 2: Each thread loads its 1 winning full block (8 scores = `a, c`) directly into
  // registers (+ up to 1 partial-block tail score on lanes 0..6) — zero `s_val`/`s_idx` SMEM,
  // zero 8-way SMEM bank conflicts, zero post-gather barrier.
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const bool has_blk = (tid < nb_full);
  const int32_t e0 = has_blk ? (my_blk << 3) : 0;
  const uint4 a = has_blk ? ld_global_coh(row4 + my_blk * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 c = has_blk ? ld_global_coh(row4 + my_blk * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
  const int32_t rem = visible & 7;
  const bool has_tail = (tid < rem);
  const int32_t ti = (full_blks << 3) + tid;
  const uint32_t tv = has_tail ? ld_global_coh(row + ti) : 0u;

  hist_add_warp(s_hist, a.x >> 21, has_blk);
  hist_add_warp(s_hist, a.y >> 21, has_blk);
  hist_add_warp(s_hist, a.z >> 21, has_blk);
  hist_add_warp(s_hist, a.w >> 21, has_blk);
  hist_add_warp(s_hist, c.x >> 21, has_blk);
  hist_add_warp(s_hist, c.y >> 21, has_blk);
  hist_add_warp(s_hist, c.z >> 21, has_blk);
  hist_add_warp(s_hist, c.w >> 21, has_blk);
  if (__any_sync(0xFFFFFFFFu, has_tail)) {
    hist_add_warp(s_hist, tv >> 21, has_tail);
  }
  __syncthreads();
  SplitResult er1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, DSV41_TOPK);
  uint32_t eb1 = er1.bin;
  uint32_t erem1 = DSV41_TOPK - er1.gt;

  uint32_t ethr;
  int32_t ecut = 0x7FFFFFFF;
  if (er1.cnt == erem1) {
    ethr = eb1 << 21;
  } else {
    uint32_t m1 = 0u;
    if (has_blk) {
      if ((a.x >> 21) == eb1) m1 |= 1u << 0;
      if ((a.y >> 21) == eb1) m1 |= 1u << 1;
      if ((a.z >> 21) == eb1) m1 |= 1u << 2;
      if ((a.w >> 21) == eb1) m1 |= 1u << 3;
      if ((c.x >> 21) == eb1) m1 |= 1u << 4;
      if ((c.y >> 21) == eb1) m1 |= 1u << 5;
      if ((c.z >> 21) == eb1) m1 |= 1u << 6;
      if ((c.w >> 21) == eb1) m1 |= 1u << 7;
    }
    if (has_tail && ((tv >> 21) == eb1)) m1 |= 1u << 8;
    if (__any_sync(0xFFFFFFFFu, m1 != 0u)) {
      hist_add_warp(s_hist, (a.x >> 10) & 0x7FFu, (m1 & (1u << 0)) != 0u);
      hist_add_warp(s_hist, (a.y >> 10) & 0x7FFu, (m1 & (1u << 1)) != 0u);
      hist_add_warp(s_hist, (a.z >> 10) & 0x7FFu, (m1 & (1u << 2)) != 0u);
      hist_add_warp(s_hist, (a.w >> 10) & 0x7FFu, (m1 & (1u << 3)) != 0u);
      hist_add_warp(s_hist, (c.x >> 10) & 0x7FFu, (m1 & (1u << 4)) != 0u);
      hist_add_warp(s_hist, (c.y >> 10) & 0x7FFu, (m1 & (1u << 5)) != 0u);
      hist_add_warp(s_hist, (c.z >> 10) & 0x7FFu, (m1 & (1u << 6)) != 0u);
      hist_add_warp(s_hist, (c.w >> 10) & 0x7FFu, (m1 & (1u << 7)) != 0u);
      if (__any_sync(0xFFFFFFFFu, (m1 & (1u << 8)) != 0u)) {
        hist_add_warp(s_hist, (tv >> 10) & 0x7FFu, (m1 & (1u << 8)) != 0u);
      }
    }
    __syncthreads();
    SplitResult er2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, erem1);
    uint32_t etop22 = (eb1 << 11) | er2.bin;
    uint32_t erem2 = erem1 - er2.gt;
    if (er2.cnt == erem2) {
      ethr = etop22 << 10;
    } else {
      uint32_t m2 = 0u;
      if (m1 != 0u) {
        if ((m1 & (1u << 0)) && ((a.x >> 10) == etop22)) m2 |= 1u << 0;
        if ((m1 & (1u << 1)) && ((a.y >> 10) == etop22)) m2 |= 1u << 1;
        if ((m1 & (1u << 2)) && ((a.z >> 10) == etop22)) m2 |= 1u << 2;
        if ((m1 & (1u << 3)) && ((a.w >> 10) == etop22)) m2 |= 1u << 3;
        if ((m1 & (1u << 4)) && ((c.x >> 10) == etop22)) m2 |= 1u << 4;
        if ((m1 & (1u << 5)) && ((c.y >> 10) == etop22)) m2 |= 1u << 5;
        if ((m1 & (1u << 6)) && ((c.z >> 10) == etop22)) m2 |= 1u << 6;
        if ((m1 & (1u << 7)) && ((c.w >> 10) == etop22)) m2 |= 1u << 7;
        if ((m1 & (1u << 8)) && ((tv >> 10) == etop22)) m2 |= 1u << 8;
      }
      if (__any_sync(0xFFFFFFFFu, m2 != 0u)) {
        hist_add_warp(s_hist, a.x & 0x3FFu, (m2 & (1u << 0)) != 0u);
        hist_add_warp(s_hist, a.y & 0x3FFu, (m2 & (1u << 1)) != 0u);
        hist_add_warp(s_hist, a.z & 0x3FFu, (m2 & (1u << 2)) != 0u);
        hist_add_warp(s_hist, a.w & 0x3FFu, (m2 & (1u << 3)) != 0u);
        hist_add_warp(s_hist, c.x & 0x3FFu, (m2 & (1u << 4)) != 0u);
        hist_add_warp(s_hist, c.y & 0x3FFu, (m2 & (1u << 5)) != 0u);
        hist_add_warp(s_hist, c.z & 0x3FFu, (m2 & (1u << 6)) != 0u);
        hist_add_warp(s_hist, c.w & 0x3FFu, (m2 & (1u << 7)) != 0u);
        if (__any_sync(0xFFFFFFFFu, (m2 & (1u << 8)) != 0u)) {
          hist_add_warp(s_hist, tv & 0x3FFu, (m2 & (1u << 8)) != 0u);
        }
      }
      __syncthreads();
      SplitResult er3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, erem2);
      ethr = (etop22 << 10) | er3.bin;
      uint32_t eties = erem2 - er3.gt;
      if (er3.cnt > eties && eties > 0u) {
        uint32_t m3 = 0u;
        if (m2 != 0u) {
          if ((m2 & (1u << 0)) && (a.x == ethr)) m3 |= 1u << 0;
          if ((m2 & (1u << 1)) && (a.y == ethr)) m3 |= 1u << 1;
          if ((m2 & (1u << 2)) && (a.z == ethr)) m3 |= 1u << 2;
          if ((m2 & (1u << 3)) && (a.w == ethr)) m3 |= 1u << 3;
          if ((m2 & (1u << 4)) && (c.x == ethr)) m3 |= 1u << 4;
          if ((m2 & (1u << 5)) && (c.y == ethr)) m3 |= 1u << 5;
          if ((m2 & (1u << 6)) && (c.z == ethr)) m3 |= 1u << 6;
          if ((m2 & (1u << 7)) && (c.w == ethr)) m3 |= 1u << 7;
          if ((m2 & (1u << 8)) && (tv == ethr)) m3 |= 1u << 8;
        }
        if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
          const uint32_t hi_e = static_cast<uint32_t>(e0) >> 10;
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 0)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 1)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 2)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 3)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 4)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 5)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 6)) != 0u);
          hist_add_warp(s_hist, hi_e, (m3 & (1u << 7)) != 0u);
          if (__any_sync(0xFFFFFFFFu, (m3 & (1u << 8)) != 0u)) {
            hist_add_warp(s_hist, static_cast<uint32_t>(ti) >> 10, (m3 & (1u << 8)) != 0u);
          }
        }
        __syncthreads();
        SplitResult th = find_pivot_asc_512<kBins11>(s_hist, s_warp_tot, s_res, eties);
        uint32_t hb = th.bin;
        uint32_t ln = eties - th.gt;
        if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
          const bool blk_hb = (static_cast<uint32_t>(e0) >> 10) == hb;
          const uint32_t lo_e = static_cast<uint32_t>(e0) & 0x3FFu;
          hist_add_warp(s_hist, lo_e + 0u, blk_hb && ((m3 & (1u << 0)) != 0u));
          hist_add_warp(s_hist, lo_e + 1u, blk_hb && ((m3 & (1u << 1)) != 0u));
          hist_add_warp(s_hist, lo_e + 2u, blk_hb && ((m3 & (1u << 2)) != 0u));
          hist_add_warp(s_hist, lo_e + 3u, blk_hb && ((m3 & (1u << 3)) != 0u));
          hist_add_warp(s_hist, lo_e + 4u, blk_hb && ((m3 & (1u << 4)) != 0u));
          hist_add_warp(s_hist, lo_e + 5u, blk_hb && ((m3 & (1u << 5)) != 0u));
          hist_add_warp(s_hist, lo_e + 6u, blk_hb && ((m3 & (1u << 6)) != 0u));
          hist_add_warp(s_hist, lo_e + 7u, blk_hb && ((m3 & (1u << 7)) != 0u));
          if (__any_sync(0xFFFFFFFFu, (m3 & (1u << 8)) != 0u)) {
            hist_add_warp(
                s_hist, static_cast<uint32_t>(ti) & 0x3FFu,
                ((m3 & (1u << 8)) != 0u) && ((static_cast<uint32_t>(ti) >> 10) == hb));
          }
        }
        __syncthreads();
        SplitResult tl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ln);
        ecut = static_cast<int32_t>((hb << 10) | tl.bin);
      } else if (eties == 0u) {
        ecut = -1;
      }
    }
  }

  if (visible <= 131072) {
    // `e0 = my_blk << 3` is 8-aligned, so all 8 keys in the block fit in one 32-bit bitmap word.
    if (has_blk) {
      uint32_t m8 = 0u;
      if ((a.x > ethr) || (a.x == ethr && (e0 + 0) <= ecut)) m8 |= 1u << 0;
      if ((a.y > ethr) || (a.y == ethr && (e0 + 1) <= ecut)) m8 |= 1u << 1;
      if ((a.z > ethr) || (a.z == ethr && (e0 + 2) <= ecut)) m8 |= 1u << 2;
      if ((a.w > ethr) || (a.w == ethr && (e0 + 3) <= ecut)) m8 |= 1u << 3;
      if ((c.x > ethr) || (c.x == ethr && (e0 + 4) <= ecut)) m8 |= 1u << 4;
      if ((c.y > ethr) || (c.y == ethr && (e0 + 5) <= ecut)) m8 |= 1u << 5;
      if ((c.z > ethr) || (c.z == ethr && (e0 + 6) <= ecut)) m8 |= 1u << 6;
      if ((c.w > ethr) || (c.w == ethr && (e0 + 7) <= ecut)) m8 |= 1u << 7;
      if (m8 != 0u) atomicOr(&s_bitmap[e0 >> 5], m8 << (e0 & 31));
    }
    if (has_tail && ((tv > ethr) || (tv == ethr && ti <= ecut))) {
      atomicOr(&s_bitmap[ti >> 5], 1u << (ti & 31));
    }
    __syncthreads();
    bitmap_scan_emit_512<DSV41_TOPK, 8>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
  } else {
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();
    auto emit_arr = [&](uint32_t v, int32_t idx, bool valid) {
      bool tk = valid && ((v > ethr) || (v == ethr && idx <= ecut));
      if (__any_sync(0xFFFFFFFFu, tk)) {
        uint32_t p = warp_alloc(&s_out_cnt, tk);
        if (tk) s_sorted[p] = idx;
      }
    };
    emit_arr(a.x, e0 + 0, has_blk);
    emit_arr(a.y, e0 + 1, has_blk);
    emit_arr(a.z, e0 + 2, has_blk);
    emit_arr(a.w, e0 + 3, has_blk);
    emit_arr(c.x, e0 + 4, has_blk);
    emit_arr(c.y, e0 + 5, has_blk);
    emit_arr(c.z, e0 + 6, has_blk);
    emit_arr(c.w, e0 + 7, has_blk);
    emit_arr(tv, ti, has_tail);
    __syncthreads();
    bitonic_sort_asc_512<DSV41_TOPK>(s_sorted);
    int4* out4 = reinterpret_cast<int4*>(out_row);
    const int4* sout4 = reinterpret_cast<const int4*>(s_sorted);
    for (int i = tid; i < DSV41_TOPK / 4; i += kThr512) out4[i] = sout4[i];
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

#if defined(HLSE_KERNEL_SELECT_CANDIDATE_BLOCKS_BLKMAX)
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_select_candidate_blocks_blkmax(
    const uint32_t* __restrict__ blk_max,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t out_offset,
    int64_t capacity,
    int64_t max_blocks) {
  static_assert(DSV41_CBLOCK == 8 && DSV41_TOPK_BLOCKS <= 3840, "requires CBLOCK=8, TOPK_BLOCKS<=3840");
  using namespace blkmax;
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  __shared__ __align__(16) uint32_t s_bitmap[512];  // 16,384 blocks (full 128K context!)
  __shared__ __align__(16) int32_t s_sorted[DSV41_TOPK_BLOCKS];
  __shared__ uint32_t s_hist[kBins11];
  __shared__ uint32_t s_warp_tot[kWarps16];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  // PDL prologue: pre-zero `s_hist` + `s_bitmap` & sync behind predecessor tail.
  for (int i = tid; i < kBins11; i += kThr512) s_hist[i] = 0u;
  s_bitmap[tid] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  int32_t pos = ld_global_coh(positions + token);
  if (pos < 0) pos = 0;
  bool writes = ld_global_coh(slots + token) >= 0;
  int32_t visible = writes ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity)) : 0;
  int32_t num_blks = (visible + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
  if (num_blks <= DSV41_TOPK_BLOCKS) {
    int32_t* __restrict__ out_row = out + (out_offset + local_q) * DSV41_TOPK_BLOCKS;
    for (int i = tid; i < DSV41_TOPK_BLOCKS; i += kThr512) out_row[i] = (i < num_blks) ? i : -1;
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  if (num_blks <= 16384) {
    const int active_vecs = (((num_blks + 3) >> 2) + kThr512 - 1) >> 9;
    uint4 bv[8];
    uint32_t vmask = load_vec_row_512<8, false>(
        blk_max + local_q * max_blocks, num_blks, num_blks - 1, active_vecs, bv);
    ThrCut tc = reg_radix_select_512<8, DSV41_TOPK_BLOCKS>(
        bv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
    // Each 4-aligned `uint4` lies inside a single 32-bit `s_bitmap` word (`base >> 5`),
    // so combine all 4 bits into one `atomicOr`.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t bm_b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr512 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (bm_b + 0u))) &&
            ((bv[j].x > tc.thr) || (bv[j].x == tc.thr && (base + 0) <= tc.cutoff)))
          take |= 1u;
        if ((vmask & (1u << (bm_b + 1u))) &&
            ((bv[j].y > tc.thr) || (bv[j].y == tc.thr && (base + 1) <= tc.cutoff)))
          take |= 2u;
        if ((vmask & (1u << (bm_b + 2u))) &&
            ((bv[j].z > tc.thr) || (bv[j].z == tc.thr && (base + 2) <= tc.cutoff)))
          take |= 4u;
        if ((vmask & (1u << (bm_b + 3u))) &&
            ((bv[j].w > tc.thr) || (bv[j].w == tc.thr && (base + 3) <= tc.cutoff)))
          take |= 8u;
        if (take != 0u) {
          atomicOr(&s_bitmap[base >> 5], take << (base & 31));
        }
      }
    }
    __syncthreads();
    bitmap_scan_emit_512<DSV41_TOPK_BLOCKS, 1>(
        s_bitmap, s_sorted, s_warp_tot, out + (out_offset + local_q) * DSV41_TOPK_BLOCKS, num_blks);
  } else {
    // Exact global 3-pass fallback for >128K contexts (`num_blks > 16384`).
    const uint32_t* __restrict__ bm = blk_max + local_q * max_blocks;
    const int32_t last_blk = num_blks - 1;
    auto load_b = [&](int32_t b) -> uint32_t {
      return (b == last_blk) ? 0xFFFFFFFFu : ld_global_coh(bm + b);
    };
    const int32_t full_b = (num_blks + kThr512 - 1) & ~(kThr512 - 1);
    for (int32_t b = tid; b < full_b; b += kThr512) {
      bool ok = b < num_blks;
      hist_add_warp(s_hist, ok ? (load_b(b) >> 21) : 0u, ok);
    }
    __syncthreads();
    SplitResult r1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, DSV41_TOPK_BLOCKS);
    uint32_t b1 = r1.bin;
    uint32_t rem1 = DSV41_TOPK_BLOCKS - r1.gt;

    for (int32_t b = tid; b < full_b; b += kThr512) {
      bool ok = b < num_blks;
      uint32_t v = ok ? load_b(b) : 0u;
      hist_add_warp(s_hist, (v >> 10) & 0x7FFu, ok && ((v >> 21) == b1));
    }
    __syncthreads();
    SplitResult r2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, rem1);
    uint32_t top22 = (b1 << 11) | r2.bin;
    uint32_t rem2 = rem1 - r2.gt;

    for (int32_t b = tid; b < full_b; b += kThr512) {
      bool ok = b < num_blks;
      uint32_t v = ok ? load_b(b) : 0u;
      hist_add_warp(s_hist, v & 0x3FFu, ok && ((v >> 10) == top22));
    }
    __syncthreads();
    SplitResult r3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, rem2);
    uint32_t thr = (top22 << 10) | r3.bin;
    uint32_t ties = rem2 - r3.gt;

    int32_t cutoff = num_blks;
    if (r3.cnt > ties && ties > 0u) {
      for (int32_t b = tid; b < full_b; b += kThr512) {
        bool ok = (b < num_blks) && (load_b(b) == thr);
        hist_add_warp(s_hist, static_cast<uint32_t>(b) >> 10, ok);
      }
      __syncthreads();
      SplitResult bh = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ties);
      uint32_t hb = bh.bin;
      uint32_t rem_b = ties - bh.gt;
      for (int i = tid; i < kBins10; i += kThr512) {
        int32_t b = static_cast<int32_t>((hb << 10) | static_cast<uint32_t>(i));
        s_hist[i] = (b < num_blks && load_b(b) == thr) ? 1u : 0u;
      }
      __syncthreads();
      SplitResult bl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, rem_b);
      cutoff = static_cast<int32_t>((hb << 10) | bl.bin);
    } else if (ties == 0u) {
      cutoff = -1;
    }

    for (int32_t b = tid; b < full_b; b += kThr512) {
      bool ok = b < num_blks;
      uint32_t v = ok ? load_b(b) : 0u;
      bool tk = ok && ((v > thr) || (v == thr && b <= cutoff));
      uint32_t p = warp_alloc(&s_out_cnt, tk);
      if (tk) s_sorted[p] = b;
    }
    __syncthreads();
    bitonic_sort_asc_512<DSV41_TOPK_BLOCKS>(s_sorted);
    int4* out4 = reinterpret_cast<int4*>(out + (out_offset + local_q) * DSV41_TOPK_BLOCKS);
    const int4* sout4 = reinterpret_cast<const int4*>(s_sorted);
    for (int i = tid; i < DSV41_TOPK_BLOCKS / 4; i += kThr512) out4[i] = sout4[i];
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif
#endif
