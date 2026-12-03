// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell sm_100a CUDA kernels for causal depthwise 1D convolution with recurrent state.
//
// Replaces the multi-pass Triton implementation (which re-read `x` and `state` up to 10x per
// speculative verify step) with a register-resident single-pass kernel:
// - `causal_conv1d_short`: 1 thread per channel, register ring buffer of `H = (WIDTH - 1) * DILATION`
//   history elements, zero shared memory, zero barriers, coalesced loads/stores across channels.
//   Supports arbitrary WIDTH, DILATION, ACTIVATION (SiLU), checkpoints, and per-token states.
// - `causal_conv1d_prefill_out` + `causal_conv1d_prefill_state`: token-tiled parallel prefill for
//   long sequences (`per_token == 0 && tokens > rows * 64`), saturating all SMs across both channels
//   and token tiles.
//
// `state_ptr` is the field's view of the whole device arena; a request's window is the page at
// byte offset `pages_ptr[row]` (`checkpoint_pages_ptr[row]` for its checkpoint, and
// `token_pages_ptr[token]` for the window after a token of a verification), as
// `causal_conv1d.py` states the contract.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "evoserve_pdl.h"

#ifndef EVOSERVE_DTYPE
#define EVOSERVE_DTYPE 1  // 0 = fp32, 1 = bf16, 2 = fp16
#endif
#ifndef EVOSERVE_WIDTH
#define EVOSERVE_WIDTH 4
#endif
#ifndef EVOSERVE_DILATION
#define EVOSERVE_DILATION 1
#endif
#ifndef EVOSERVE_ACTIVATION
#define EVOSERVE_ACTIVATION 1
#endif

namespace {

#if EVOSERVE_DTYPE == 0
using elem_t = float;
__device__ __forceinline__ float to_f32(elem_t v) { return v; }
__device__ __forceinline__ elem_t from_f32(float v) { return v; }
#elif EVOSERVE_DTYPE == 1
using elem_t = __nv_bfloat16;
__device__ __forceinline__ float to_f32(elem_t v) { return __bfloat162float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2bfloat16(v); }
#elif EVOSERVE_DTYPE == 2
using elem_t = __half;
__device__ __forceinline__ float to_f32(elem_t v) { return __half2float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2half(v); }
#endif

constexpr int kWidth = EVOSERVE_WIDTH;
constexpr int kDilation = EVOSERVE_DILATION;
constexpr int kHistory = (kWidth - 1) * kDilation;
constexpr bool kActivation = (EVOSERVE_ACTIVATION != 0);

__device__ __forceinline__ float maybe_silu(float x) {
  if constexpr (kActivation) {
    return x / (1.0f + __expf(-x));
  } else {
    return x;
  }
}

// The element of `state_ptr`, the field's view of the device arena, at which the page at byte
// offset `page` starts. The page columns hold u64 byte offsets read as `int64_t`: a caller tests
// `page < 0` (`u64::MAX`, no page) first. Every page is 256-byte aligned, so the division is
// exact.
__device__ __forceinline__ int64_t page_elements(int64_t page) {
  return page / static_cast<int64_t>(sizeof(elem_t));
}

__device__ __forceinline__ void store_ring_state(
    elem_t* __restrict__ dst_base,
    const float (&hist)[kHistory],
    int head,
    int64_t channels,
    int64_t ch) {
#pragma unroll
  for (int j = 0; j < kHistory; ++j) {
    int idx = head + j;
    if (idx >= kHistory) idx -= kHistory;
    dst_base[static_cast<int64_t>(j) * channels + ch] = from_f32(hist[idx]);
  }
}

}  // namespace

// Grid: (ceil(channels / 128), rows, 1), Block: (128, 1, 1).
//
// `x` and the row metadata are read after `griddepcontrol.wait` with ordinary coherent loads, so
// they are not `__restrict__`: the compiler would otherwise turn their reads into read-only-path
// (`ld.global.nc`) loads, which may be served from a non-coherent line fetched before the
// predecessor's writes and which `ptxas` may move above the wait.
extern "C" __global__ void __launch_bounds__(128) causal_conv1d_short(
    const elem_t* x_ptr,
    const elem_t* __restrict__ weight_ptr,
    elem_t* __restrict__ out_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    elem_t* __restrict__ state_ptr,
    int32_t channels_i32,
    int32_t x_row_stride_i32,
    int32_t per_token) {
  const int64_t ch = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  const int64_t channels = static_cast<int64_t>(channels_i32);
  const bool in_bounds = (ch < channels);
  const int row = static_cast<int>(blockIdx.y);

  // The conv taps are model parameters: fetch them while the upstream grid drains.
  float w[kWidth];
  if (in_bounds) {
#if EVOSERVE_DTYPE == 1
    if constexpr (kWidth == 4) {
      const uint2 raw = *reinterpret_cast<const uint2*>(weight_ptr + ch * 4);
      const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      w[0] = w01.x;
      w[1] = w01.y;
      w[2] = w23.x;
      w[3] = w23.y;
    } else {
#pragma unroll
      for (int t = 0; t < kWidth; ++t) {
        w[t] = to_f32(weight_ptr[ch * kWidth + t]);
      }
    }
#else
#pragma unroll
    for (int t = 0; t < kWidth; ++t) {
      w[t] = to_f32(weight_ptr[ch * kWidth + t]);
    }
#endif
  }

  // Before `griddepcontrol.wait` this grid reads only model parameters and writes nothing: the
  // row metadata (offsets, queries, lengths, page columns), `x` and the `WINDOW` state pages are
  // produced or updated within the step and become visible only after the wait, and `out` and
  // the state pages may still be in use by a predecessor until then.
  EVOSERVE_PDL_CONSTANT(weight_ptr);
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int32_t first = offsets_ptr[row];
  const int32_t count = queries_ptr[row];

  // A step of one stride lays each request's span out whole; the span's tokens past the
  // request's queries are no request's, and their outputs are finite zeros.
  if (in_bounds) {
    for (int32_t i = count; i < offsets_ptr[row + 1] - first; ++i) {
      out_ptr[static_cast<int64_t>(first + i) * channels + ch] = from_f32(0.0f);
    }
  }
  if (count <= 0) return;

  const int64_t page = pages_ptr[row];
  if (page < 0) {
    if (in_bounds) {
      const elem_t zero = from_f32(0.0f);
      for (int32_t i = 0; i < count; ++i) {
        out_ptr[static_cast<int64_t>(first + i) * channels + ch] = zero;
      }
    }
    return;
  }

  const int32_t end = seq_lens_ptr[row];
  const int32_t start = end - count;
  const int32_t checkpoint = checkpoints_ptr[row];
  const int64_t x_row_stride = static_cast<int64_t>(x_row_stride_i32);
  const int64_t held_at = page_elements(page);


  // Fast register-specialized path for Qwen3.6's WIDTH=4, DILATION=1 (H=3).
  if constexpr (kWidth == 4 && kDilation == 1) {
    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    if (in_bounds && start > 0) {
      const elem_t* st = state_ptr + held_at;
      h0 = to_f32(st[0 * channels + ch]);
      h1 = to_f32(st[1 * channels + ch]);
      h2 = to_f32(st[2 * channels + ch]);
    }

    if (count <= 4) {
      // Decode / speculative verify fast path (`count in 1..4`): compute and store every
      // `out_ptr` output FIRST, release downstream `gdn_recurrent_norm_kernel` via Blackwell PDL,
      // and overlap all `WINDOW` state writebacks (`per_token` / `checkpoint` / `live`) with GDN.
      float xs[4];
      if (in_bounds) {
        float hs0 = h0;
        float hs1 = h1;
        float hs2 = h2;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          if (i < count) {
            const int64_t tok = static_cast<int64_t>(first + i);
            const float x_cur = to_f32(x_ptr[tok * x_row_stride + ch]);
            xs[i] = x_cur;
            const float acc = fmaf(w[3], x_cur, fmaf(w[2], hs2, fmaf(w[1], hs1, w[0] * hs0)));
            out_ptr[tok * channels + ch] = from_f32(maybe_silu(acc));
            hs0 = hs1;
            hs1 = hs2;
            hs2 = x_cur;
          }
        }
      }
      __syncthreads();
#if __CUDA_ARCH__ >= 900
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
      if (!in_bounds) return;
      for (int32_t i = 0; i < count; ++i) {
        const int64_t tok = static_cast<int64_t>(first + i);
        h0 = h1;
        h1 = h2;
        h2 = xs[i];
        if (per_token != 0) {
          const int64_t token_page = token_pages_ptr[tok];
          if (token_page >= 0) {
            elem_t* dst = state_ptr + page_elements(token_page);
            dst[0 * channels + ch] = from_f32(h0);
            dst[1 * channels + ch] = from_f32(h1);
            dst[2 * channels + ch] = from_f32(h2);
          }
        }
        if (checkpoint == start + i + 1) {
          const int64_t kept_page = checkpoint_pages_ptr[row];
          elem_t* dst = state_ptr + page_elements(kept_page);
          dst[0 * channels + ch] = from_f32(h0);
          dst[1 * channels + ch] = from_f32(h1);
          dst[2 * channels + ch] = from_f32(h2);
        }
      }
      const bool already_live =
          (per_token != 0) && (token_pages_ptr[static_cast<int64_t>(first + count - 1)] == page);
      if (!already_live) {
        elem_t* st = state_ptr + held_at;
        st[0 * channels + ch] = from_f32(h0);
        st[1 * channels + ch] = from_f32(h1);
        st[2 * channels + ch] = from_f32(h2);
      }
      return;
    }

    if (in_bounds) {
      for (int32_t i = 0; i < count; ++i) {
        const int64_t tok = static_cast<int64_t>(first + i);
        const float x_cur = to_f32(x_ptr[tok * x_row_stride + ch]);
        const float acc = fmaf(w[3], x_cur, fmaf(w[2], h2, fmaf(w[1], h1, w[0] * h0)));
        out_ptr[tok * channels + ch] = from_f32(maybe_silu(acc));

        h0 = h1;
        h1 = h2;
        h2 = x_cur;

        if (per_token != 0) {
          const int64_t token_page = token_pages_ptr[tok];
          if (token_page >= 0) {
            elem_t* dst = state_ptr + page_elements(token_page);
            dst[0 * channels + ch] = from_f32(h0);
            dst[1 * channels + ch] = from_f32(h1);
            dst[2 * channels + ch] = from_f32(h2);
          }
        }
        if (checkpoint == start + i + 1) {
          const int64_t kept_page = checkpoint_pages_ptr[row];
          elem_t* dst = state_ptr + page_elements(kept_page);
          dst[0 * channels + ch] = from_f32(h0);
          dst[1 * channels + ch] = from_f32(h1);
          dst[2 * channels + ch] = from_f32(h2);
        }
      }

      const bool already_live =
          (per_token != 0) && (token_pages_ptr[static_cast<int64_t>(first + count - 1)] == page);
      if (!already_live) {
        elem_t* st = state_ptr + held_at;
        st[0 * channels + ch] = from_f32(h0);
        st[1 * channels + ch] = from_f32(h1);
        st[2 * channels + ch] = from_f32(h2);
      }
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    return;
  }

  if (!in_bounds) return;

  // General WIDTH / DILATION ring buffer path.
  float hist[kHistory];
#pragma unroll
  for (int j = 0; j < kHistory; ++j) {
    hist[j] = (start > 0) ? to_f32(state_ptr[held_at + static_cast<int64_t>(j) * channels + ch])
                          : 0.0f;
  }
  int head = 0;

  for (int32_t i = 0; i < count; ++i) {
    const int64_t tok = static_cast<int64_t>(first + i);
    const float x_cur = to_f32(x_ptr[tok * x_row_stride + ch]);
    // Taps sum from the oldest input to the current one, as every program of this operator does.
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < kWidth - 1; ++t) {
      int idx = head + t * kDilation;
      if (idx >= kHistory) idx -= kHistory;
      acc = fmaf(w[t], hist[idx], acc);
    }
    acc = fmaf(w[kWidth - 1], x_cur, acc);
    out_ptr[tok * channels + ch] = from_f32(maybe_silu(acc));

    hist[head] = x_cur;
    head += 1;
    if (head == kHistory) head = 0;

    if (per_token != 0) {
      const int64_t token_page = token_pages_ptr[tok];
      if (token_page >= 0) {
        store_ring_state(
            state_ptr + page_elements(token_page), hist, head, channels, ch);
      }
    }
    if (checkpoint == start + i + 1) {
      const int64_t kept_page = checkpoint_pages_ptr[row];
      store_ring_state(
          state_ptr + page_elements(kept_page), hist, head, channels, ch);
    }
  }

  const bool already_live =
      (per_token != 0) && (token_pages_ptr[static_cast<int64_t>(first + count - 1)] == page);
  if (!already_live) {
    store_ring_state(state_ptr + held_at, hist, head, channels, ch);
  }
}

// Long-prefill token-parallel output pass (read-only on `state_ptr`).
// Grid: (ceil(channels / 128), ceil(tokens / 64), 1), Block: (128, 1, 1).
extern "C" __global__ void causal_conv1d_prefill_out(
    const elem_t* __restrict__ x_ptr,
    const elem_t* __restrict__ weight_ptr,
    elem_t* __restrict__ out_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const int32_t* __restrict__ queries_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    const int64_t* __restrict__ pages_ptr,
    const elem_t* __restrict__ state_ptr,
    int32_t channels_i32,
    int32_t x_row_stride_i32,
    int32_t rows_i32,
    int32_t tokens_i32) {
  const int64_t ch = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  const int64_t channels = static_cast<int64_t>(channels_i32);
  if (ch >= channels) return;

  const int32_t t_start = static_cast<int32_t>(blockIdx.y) * 64;
  if (t_start >= tokens_i32) return;
  const int32_t t_end = (t_start + 64 < tokens_i32) ? (t_start + 64) : tokens_i32;

  // Binary search the row owning `t_start`.
  int lo = 0;
  int hi = rows_i32;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (offsets_ptr[mid + 1] <= t_start) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  int row = lo;
  if (row >= rows_i32) return;

  const int64_t x_row_stride = static_cast<int64_t>(x_row_stride_i32);
  float w[kWidth];
#if EVOSERVE_DTYPE == 1
  if constexpr (kWidth == 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(weight_ptr + ch * 4);
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    w[0] = w01.x;
    w[1] = w01.y;
    w[2] = w23.x;
    w[3] = w23.y;
  } else {
#pragma unroll
    for (int t = 0; t < kWidth; ++t) {
      w[t] = to_f32(weight_ptr[ch * kWidth + t]);
    }
  }
#else
#pragma unroll
  for (int t = 0; t < kWidth; ++t) {
    w[t] = to_f32(weight_ptr[ch * kWidth + t]);
  }
#endif

  int32_t t = t_start;
  while (t < t_end && row < rows_i32) {
    const int32_t first = offsets_ptr[row];
    const int32_t next_first = offsets_ptr[row + 1];
    if (t >= next_first) {
      row += 1;
      continue;
    }
    const int32_t count = queries_ptr[row];
    const int32_t seg_end = (next_first < t_end) ? next_first : t_end;
    const int64_t page = pages_ptr[row];
    if (page < 0 || t >= first + count) {
      // A padding request, or tokens of a span past its request's queries: finite zeros.
      const elem_t zero = from_f32(0.0f);
      for (; t < seg_end; ++t) {
        out_ptr[static_cast<int64_t>(t) * channels + ch] = zero;
      }
      continue;
    }

    const int32_t end = seq_lens_ptr[row];
    const int32_t start = end - count;
    const int64_t held_at = page_elements(page);

    // Seed rolling history ending right before token `t`.
    float hist[kHistory];
    const int32_t rel0 = t - first;
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
      const int32_t src_rel = rel0 - kHistory + j;
      if (src_rel >= 0) {
        hist[j] = to_f32(x_ptr[static_cast<int64_t>(first + src_rel) * x_row_stride + ch]);
      } else if (start > 0) {
        const int32_t entry = src_rel + kHistory;
        hist[j] = to_f32(state_ptr[held_at + static_cast<int64_t>(entry) * channels + ch]);
      } else {
        hist[j] = 0.0f;
      }
    }
    int head = 0;

    for (; t < seg_end; ++t) {
      const float x_cur = to_f32(x_ptr[static_cast<int64_t>(t) * x_row_stride + ch]);
      // Taps sum from the oldest input to the current one, as every program of this operator
      // does.
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < kWidth - 1; ++tap) {
        int idx = head + tap * kDilation;
        if (idx >= kHistory) idx -= kHistory;
        acc = fmaf(w[tap], hist[idx], acc);
      }
      acc = fmaf(w[kWidth - 1], x_cur, acc);
      out_ptr[static_cast<int64_t>(t) * channels + ch] = from_f32(maybe_silu(acc));
      hist[head] = x_cur;
      head += 1;
      if (head == kHistory) head = 0;
    }
  }
}

// Long-prefill state + checkpoint update pass (runs after `causal_conv1d_prefill_out`).
// Grid: (ceil(channels / 256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void causal_conv1d_prefill_state(
    const elem_t* __restrict__ x_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const int32_t* __restrict__ queries_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    const int64_t* __restrict__ pages_ptr,
    const int32_t* __restrict__ checkpoints_ptr,
    const int64_t* __restrict__ checkpoint_pages_ptr,
    elem_t* __restrict__ state_ptr,
    int32_t channels_i32,
    int32_t x_row_stride_i32) {
  const int64_t ch = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t channels = static_cast<int64_t>(channels_i32);
  if (ch >= channels) return;

  const int row = static_cast<int>(blockIdx.y);
  const int64_t page = pages_ptr[row];
  if (page < 0) return;

  const int32_t first = offsets_ptr[row];
  const int32_t count = queries_ptr[row];
  const int32_t end = seq_lens_ptr[row];
  const int32_t start = end - count;
  const int32_t checkpoint = checkpoints_ptr[row];
  const int64_t x_row_stride = static_cast<int64_t>(x_row_stride_i32);
  const int64_t held_at = page_elements(page);

  // Read both final and checkpoint histories BEFORE writing to `state_ptr + held_at`.
  elem_t final_hist[kHistory];
#pragma unroll
  for (int j = 0; j < kHistory; ++j) {
    const int32_t pos = end - kHistory + j;
    if (pos >= start) {
      final_hist[j] = x_ptr[static_cast<int64_t>(first + pos - start) * x_row_stride + ch];
    } else if (start > 0) {
      const int32_t entry = pos - start + kHistory;
      final_hist[j] = state_ptr[held_at + static_cast<int64_t>(entry) * channels + ch];
    } else {
      final_hist[j] = from_f32(0.0f);
    }
  }

  const bool keeps = (checkpoint > start) && (checkpoint <= end);
  elem_t kept_hist[kHistory];
  if (keeps) {
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
      const int32_t pos = checkpoint - kHistory + j;
      if (pos >= start) {
        kept_hist[j] = x_ptr[static_cast<int64_t>(first + pos - start) * x_row_stride + ch];
      } else if (start > 0) {
        const int32_t entry = pos - start + kHistory;
        kept_hist[j] = state_ptr[held_at + static_cast<int64_t>(entry) * channels + ch];
      } else {
        kept_hist[j] = from_f32(0.0f);
      }
    }
  }

  if (keeps) {
    const int64_t kb = page_elements(checkpoint_pages_ptr[row]);
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
      state_ptr[kb + static_cast<int64_t>(j) * channels + ch] = kept_hist[j];
    }
  }
#pragma unroll
  for (int j = 0; j < kHistory; ++j) {
    state_ptr[held_at + static_cast<int64_t>(j) * channels + ch] = final_hist[j];
  }
}
