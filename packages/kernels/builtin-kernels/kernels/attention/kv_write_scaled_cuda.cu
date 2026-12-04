// SPDX-License-Identifier: Apache-2.0
//
// Fused Blackwell PDL CUDA kernel for quantizing E4M3 KV-cache writes (`kv_write_scaled`).
//
// Writes both key (`blockIdx.y == 0`) and value (`blockIdx.y == 1`) planes in one launch, with
// one 256-thread CTA per `(token, plane)`. Exactly one owner CTA per unique target page (the
// first token of the launch targeting that page) decides the page's E4M3 scale, re-encodes the
// rows the page already holds in parallel across all 256 threads when the scale grows, writes all
// incoming rows in launch order, and stores the scale and raises the page's written flag last.
//
// Drafts. A token of a speculative verification past the first of its row's span, and every
// token a drafter's chained pass writes ahead of the commit, is a draft: it may be rejected. The
// page's scale is decided by the certain rows alone, so the committed entries never depend on a
// draft: a draft is encoded at the page's scale after the certain rows, saturating at +-448, and
// neither raises the scale nor re-encodes the page. A page that receives only drafts and holds
// nothing before them takes its scale from its first draft, so each draft's encoding depends only
// on the rows at or before its own position and a verification's attention stays causal. A
// verification's drafts also keep their unquantized rows in the step's entries, from which the
// commit (`hlse_kv_commit_scaled`) writes the standing ones with the scale growth of certain
// rows.
//
// Whether a page holds entries before the launch is positional: an appended context's positions
// are written in order from zero, so the page holds earlier entries exactly when the first row the
// launch writes into it is not at the page's first position. The written flag, which the key and
// value planes share, is only raised, never read, so the two planes' CTAs never race on it.
//
// PDL contract: every input may be step-produced, so the kernel reads and writes nothing before
// `griddepcontrol.wait`, uses ordinary coherent loads (no `const __restrict__`), and signals
// `griddepcontrol.launch_dependents` directly after that wait: a dependent's own wait still returns
// only once this grid has completed and its cache writes are visible.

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

// Re-encodes the `page * row_width` bytes of one E4M3 page from scale `stored` to `scale`, every
// byte by an exact 256-entry lookup `encode((decode(b) * stored) / scale)` the CTA's 256 threads
// build in `s_lut`: each entry keeps its decoded value as closely as the larger scale allows.
// Called by every thread of the CTA, which it leaves synchronized.
__device__ __forceinline__ void reencode_page(
    uint8_t* page_ptr,
    int64_t total_elems,
    float stored,
    float scale,
    uint8_t* s_lut,
    int32_t tid) {
  s_lut[tid] = encode_e4m3((decode_e4m3(static_cast<uint8_t>(tid)) * stored) / scale);
  __syncthreads();

  const bool zero_identity = (s_lut[0] == 0u);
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

template <typename T>
__device__ __forceinline__ void kv_write_scaled_impl(
    const T* key_src,
    const T* value_src,
    float* key_entries,
    float* value_entries,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_written,
    uint8_t* value_written,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width,
    int32_t span,
    int32_t ahead) {
  // Wait for any predecessor on the stream before reading step-produced slots or KV projections.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // Release the dependents as soon as this grid's own wait returns: they become resident and load
  // their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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
  uint8_t* written = is_value ? value_written : key_written;
  // `[tokens, row_width]` F32: a verification's unquantized draft rows, by step token.
  float* entries = is_value ? value_entries : key_entries;
  const int64_t pages = is_value ? value_pages : key_pages;
  const int64_t page_stride = is_value ? value_page_stride : key_page_stride;
  const int64_t max_slot = pages * static_cast<int64_t>(page);
  const bool pow2_page = (page > 0) && ((page & (page - 1)) == 0);
  const int page_shift = pow2_page ? (__ffs(page) - 1) : 0;
  auto slot_to_page = [&](int64_t s) __attribute__((always_inline)) -> int64_t {
    return pow2_page ? (s >> page_shift) : (s / page);
  };
  // A draft: every token of a chained pass (`ahead`), and in a verification (`span > 1`) every
  // token past the first of its row's span, the row's committed anchor.
  auto is_draft = [&](int64_t t) __attribute__((always_inline)) -> bool {
    return ahead != 0 || (span > 1 && (t % span) != 0);
  };
  // Only a verification's own drafts are kept for the commit; a chained pass's lie past the
  // step's tokens and the next step writes them again.
  const bool journal = (ahead == 0) && (span > 1) && (entries != nullptr);

  __shared__ int64_t s_last[8];
  __shared__ float s_max[8];
  __shared__ float s_draft_max[8];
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
    bool cached_draft[4];
    // The maximum |value| of the page's certain rows, and of its first draft row: every thread
    // sees the same rows, so `certain` and `seen_draft` agree across the CTA.
    float local_max = 0.0f;
    float local_draft_max = 0.0f;
    bool certain = false;
    bool seen_draft = false;

    // 1. Proposed page scales: maximum |value| over the certain rows, and over the first draft.
    if (use_fast) {
      uint32_t rem = hit_mask;
      for (int32_t m = 0; m < fast_count; ++m) {
        const int32_t delta = __ffs(rem) - 1;
        rem &= (rem - 1u);
        const int64_t pos = token + delta;
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        const bool draft = is_draft(pos);
        const bool first_draft = draft && !seen_draft;
        cached_off[m] = static_cast<int32_t>(oi - page_of * page);
        cached_draft[m] = draft;
        certain = certain || !draft;
        seen_draft = seen_draft || draft;
        if (tid < row_width) {
          const float v = to_f32(source[pos * source_row_stride + tid]);
          cached_vals[m] = v;
          if (!draft) {
            local_max = fmaxf(local_max, fabsf(v));
          } else if (first_draft) {
            local_draft_max = fabsf(v);
          }
        }
      }
    } else {
      for (int64_t pos = token; pos <= last; ++pos) {
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        if (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of) {
          const bool draft = is_draft(pos);
          if (draft && seen_draft) {
            continue;
          }
          const T* row_ptr = source + pos * source_row_stride;
          for (int32_t col = tid; col < row_width; col += 256) {
            const float v = fabsf(to_f32(row_ptr[col]));
            if (draft) {
              local_draft_max = fmaxf(local_draft_max, v);
            } else {
              local_max = fmaxf(local_max, v);
            }
          }
          certain = certain || !draft;
          seen_draft = seen_draft || draft;
        }
      }
    }

    const float wmax = warp_max_f32(local_max);
    const float wdraft = warp_max_f32(local_draft_max);
    if (lane == 0) {
      s_max[warp] = wmax;
      s_draft_max[warp] = wdraft;
    }
    __syncthreads();

    float proposal = s_max[0];
    float draft_proposal = s_draft_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      proposal = fmaxf(proposal, s_max[w]);
      draft_proposal = fmaxf(draft_proposal, s_draft_max[w]);
    }

    // 2. The page's scale. The page holds entries before the launch exactly when the launch's
    //    first row into it (this owner's token) is past the page's first position; their scale
    //    is the stored one, which never shrinks. Certain rows grow it; drafts only read it, or
    //    on a page that holds nothing before them set it from the first draft.
    const bool held = (static_cast<int64_t>(slots[token]) - page_of * page) > 0;
    const float stored = scales[page_of];
    float scale;
    if (certain) {
      const float proposed = fmaxf(proposal, kScaleFloor) / kE4m3Max;
      scale = held ? fmaxf(stored, proposed) : proposed;
    } else {
      scale = held ? stored : fmaxf(draft_proposal, kScaleFloor) / kE4m3Max;
    }

    const int64_t base = page_of * page_stride;

    // 3. Re-encode existing rows of the page in parallel when the scale grew. Because E4M3 has
    //    only 256 distinct byte encodings and the CTA has 256 threads, each thread evaluates one
    //    exact `(decode_e4m3(b) * stored) / scale` lookup entry in SMEM, eliminating all per-byte
    //    FP32 divisions in the page sweep while remaining bit-exact over all 256 byte values.
    //    Only certain rows grow the scale.
    if (held && scale > stored) {
      reencode_page(
          cache + base, static_cast<int64_t>(page) * row_width, stored, scale, s_lut, tid);
    }

    // 4. Write incoming rows in launch order so duplicate slots retain the later token; a draft
    //    saturates at the page's scale, and a verification's draft also keeps its row in F32.
    if (use_fast) {
      if (tid < row_width) {
        uint32_t rem = hit_mask;
        for (int32_t m = 0; m < fast_count; ++m) {
          const int64_t pos = token + (__ffs(rem) - 1);
          rem &= (rem - 1u);
          const int64_t dst = base + static_cast<int64_t>(cached_off[m]) * row_width + tid;
          cache[dst] = encode_e4m3(cached_vals[m] / scale);
          if (journal && cached_draft[m]) {
            entries[pos * row_width + tid] = cached_vals[m];
          }
        }
      }
    } else {
      for (int64_t pos = token; pos <= last; ++pos) {
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        if (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of) {
          const int64_t offset = oi - page_of * page;
          const T* row_ptr = source + pos * source_row_stride;
          uint8_t* dst_ptr = cache + base + offset * row_width;
          float* kept = (journal && is_draft(pos)) ? entries + pos * row_width : nullptr;
          for (int32_t col = tid; col < row_width; col += 256) {
            const float v = to_f32(row_ptr[col]);
            dst_ptr[col] = encode_e4m3(v / scale);
            if (kept != nullptr) {
              kept[col] = v;
            }
          }
        }
      }
    }

    // 5. Store the scale and raise the written flag after all row stores are visible.
    __syncthreads();
    if (tid == 0) {
      scales[page_of] = scale;
      written[page_of] = 1u;
    }
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) hlse_kv_write_scaled_bf16(
    const __nv_bfloat16* key_src,
    const __nv_bfloat16* value_src,
    float* key_entries,
    float* value_entries,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_written,
    uint8_t* value_written,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width,
    int32_t span,
    int32_t ahead) {
  kv_write_scaled_impl<__nv_bfloat16>(
      key_src,
      value_src,
      key_entries,
      value_entries,
      slots,
      key_scales,
      value_scales,
      key_cache,
      value_cache,
      key_written,
      value_written,
      tokens,
      key_row_stride,
      value_row_stride,
      page,
      key_pages,
      value_pages,
      key_page_stride,
      value_page_stride,
      row_width,
      span,
      ahead);
}

extern "C" __global__ void __launch_bounds__(256) hlse_kv_write_scaled_f32(
    const float* key_src,
    const float* value_src,
    float* key_entries,
    float* value_entries,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_written,
    uint8_t* value_written,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width,
    int32_t span,
    int32_t ahead) {
  kv_write_scaled_impl<float>(
      key_src,
      value_src,
      key_entries,
      value_entries,
      slots,
      key_scales,
      value_scales,
      key_cache,
      value_cache,
      key_written,
      value_written,
      tokens,
      key_row_stride,
      value_row_stride,
      page,
      key_pages,
      value_pages,
      key_page_stride,
      value_page_stride,
      row_width,
      span,
      ahead);
}

// ---------------------------------------------------------------------------------------------
// `hlse_kv_commit_scaled`: the commit of a verification's standing drafts into E4M3 pages.
//
// One 256-thread CTA per `(row, view)`, a view being one E4M3 field of one layer: up to
// `kCommitViews` views a launch, each with its pages (`[units, page, row_width]` bytes at
// `page_stride`), its per-page scales, the step's F32 entries the forward kept of its drafts
// (`[tokens, row_width]`) and its layer, which selects the layer's cache slots.
//
// Row `r` (`rows[r] = (slot, first, count, ..)`) standing `a = committed[r]` tokens stands its
// anchor, which the forward wrote as a certain row, and drafts `1 .. a`, each written at its own
// position's slot from the entries of step token `cache_from[first + k]` (a compacted tree path),
// or of its own token. The drafts' pages are visited in position order: a page holds entries
// before its first draft exactly when that draft is not at the page's first position, and then
// the standing drafts on it grow its scale as certain rows do (re-encoding what it holds);
// otherwise the page's scale is the standing drafts' alone. A page none of whose drafts stand is
// left as it is, and the next write into it treats it by position as holding nothing past the
// committed ones. What a page commits thus depends on no rejected draft.
// ---------------------------------------------------------------------------------------------

namespace {

constexpr uint32_t kNone = 0xffffffffu;
constexpr int64_t kRowFields = 6;

#define HLSE_COMMIT_VIEWS(X)                                                                   \
  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)           \
  X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

// The views one launch commits: the kernel's per-view parameters.
constexpr int32_t kCommitViews = 32;

__device__ __forceinline__ void kv_commit_scaled_impl(
    uint8_t* codes,
    float* scales,
    const float* entries,
    int64_t layer,
    uint8_t* written,
    const uint32_t* rows,
    const uint32_t* slots,
    const uint32_t* committed,
    const int32_t* cache_from,
    int64_t tokens,
    int32_t page,
    int64_t units,
    int64_t page_stride,
    int32_t row_width) {
  __shared__ float s_max[8];
  __shared__ uint8_t s_lut[256];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x);

  const uint32_t* fields = rows + row * kRowFields;
  if (codes == nullptr || fields[0] == kNone) {
    return;
  }
  const int64_t first = static_cast<int64_t>(fields[1]);
  const int64_t count = first < tokens ? min(static_cast<int64_t>(fields[2]), tokens - first) : 0;
  // A row error (`u32::MAX`) stands nothing.
  const uint32_t standing = committed[row];
  const int64_t stands = standing == kNone ? 0 : min(static_cast<int64_t>(standing), count);
  const uint32_t* layer_slots = slots + layer * tokens;
  auto page_of = [&](int64_t k) -> int64_t {
    const uint32_t slot = layer_slots[first + k];
    return slot == kNone ? -1 : static_cast<int64_t>(slot) / page;
  };

  // The drafts are tokens `1 .. count` of the row, at consecutive positions.
  int64_t k = 1;
  while (k < stands) {
    const int64_t unit = page_of(k);
    if (unit < 0 || unit >= units) {
      ++k;
      continue;
    }
    // The run of standing drafts on this page.
    int64_t end = k + 1;
    while (end < stands && page_of(end) == unit) {
      ++end;
    }
    const bool held = (layer_slots[first + k] % static_cast<uint32_t>(page)) != 0u;
    auto source = [&](int64_t j) -> const float* {
      const int32_t from = cache_from[first + j];
      const int64_t token = from >= 0 ? static_cast<int64_t>(from) : first + j;
      return entries + token * row_width;
    };

    float local_max = 0.0f;
    for (int64_t j = k; j < end; ++j) {
      const float* row_ptr = source(j);
      for (int32_t col = tid; col < row_width; col += 256) {
        local_max = fmaxf(local_max, fabsf(row_ptr[col]));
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
    const float stored = scales[unit];
    const float scale = held ? fmaxf(stored, proposed) : proposed;

    uint8_t* page_ptr = codes + unit * page_stride;
    if (held && scale > stored) {
      reencode_page(
          page_ptr, static_cast<int64_t>(page) * row_width, stored, scale, s_lut, tid);
    }
    for (int64_t j = k; j < end; ++j) {
      const float* row_ptr = source(j);
      uint8_t* dst = page_ptr + (layer_slots[first + j] % static_cast<uint32_t>(page)) * row_width;
      for (int32_t col = tid; col < row_width; col += 256) {
        dst[col] = encode_e4m3(row_ptr[col] / scale);
      }
    }
    // Every thread has read `s_max`, `stored` and the page before the next run reuses them.
    __syncthreads();
    if (tid == 0) {
      scales[unit] = scale;
      written[unit] = 1u;
    }
    k = end;
  }
}

}  // namespace

#define HLSE_COMMIT_PARAM(i) uint8_t* c##i, float* s##i, const float* e##i, int64_t l##i,
#define HLSE_COMMIT_CASE(i) \
  case i:                       \
    view = {c##i, s##i, e##i, l##i}; \
    break;

struct CommitView {
  uint8_t* codes;
  float* scales;
  const float* entries;
  int64_t layer;
};

extern "C" __global__ void __launch_bounds__(256) hlse_kv_commit_scaled(
    HLSE_COMMIT_VIEWS(HLSE_COMMIT_PARAM)
    uint8_t* written,
    const uint32_t* rows,
    const uint32_t* slots,
    const uint32_t* committed,
    const int32_t* cache_from,
    int64_t tokens,
    int32_t page,
    int64_t units,
    int64_t page_stride,
    int32_t row_width) {
  // Every operand is the step's: the forward's pages and entries, the commit's outputs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  CommitView view = {nullptr, nullptr, nullptr, 0};
  switch (static_cast<int32_t>(blockIdx.y) % kCommitViews) {
    HLSE_COMMIT_VIEWS(HLSE_COMMIT_CASE)
    default:
      break;
  }
  kv_commit_scaled_impl(
      view.codes,
      view.scales,
      view.entries,
      view.layer,
      written,
      rows,
      slots,
      committed,
      cache_from,
      tokens,
      page,
      units,
      page_stride,
      row_width);

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
