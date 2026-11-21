// SPDX-License-Identifier: Apache-2.0
//
// Fused verification epilogue (`verify_commit`): computes per-row accepted draft counts and last
// standing token positions, prepares recurrent-state frame copy indices, commits verified and
// accepted-draft rows into request-slot state (`future`, `predicates`, `logical`, `sampling`,
// `verified`, `penalties`), installs the next step's speculative proposal columns (`1..drafts+1`),
// and gathers updated per-row `logical` / `sampling` positions — all in a single 1-block launch.

#include <cstdint>

namespace {

constexpr int32_t kColSlot = 0;
constexpr int32_t kColMode = 1;
constexpr int32_t kColTask = 2;
constexpr int32_t kColCacheLength = 3;
constexpr int32_t kColLogical = 4;
constexpr int32_t kColSampling = 5;
constexpr int32_t kColPenalties = 7;

constexpr int32_t kModeDecode = 0;
constexpr int32_t kModeVerify = 2;
constexpr int32_t kModeCount = 4;

constexpr uint32_t kTokenValueMask = 0x7FFFFFFFu;

}  // namespace

extern "C" __global__ void __launch_bounds__(256) uniserve_verify_commit(
    const int32_t* __restrict__ columns,
    const uint32_t* __restrict__ commit_mask,
    const uint32_t* __restrict__ firsts,
    const uint32_t* __restrict__ committed,
    const uint32_t* __restrict__ ids,
    const int32_t* __restrict__ valid,
    const int32_t* __restrict__ active_col,
    const uint8_t* __restrict__ continuation,
    const int32_t* __restrict__ points_col,
    const uint32_t* __restrict__ call_slots,
    const uint32_t* __restrict__ prop_tokens,
    const int32_t* __restrict__ prop_parents,
    const uint32_t* __restrict__ token_frames,
    const uint32_t* __restrict__ state_frames,
    uint32_t* __restrict__ future,
    int32_t* __restrict__ future_parents,
    uint8_t* __restrict__ predicates,
    int32_t* __restrict__ logical,
    int32_t* __restrict__ sampling,
    int32_t* __restrict__ verified,
    int32_t* __restrict__ penalties,
    uint32_t* __restrict__ agreed_out,
    uint32_t* __restrict__ last_out,
    int32_t* __restrict__ logical_out,
    int32_t* __restrict__ sampling_out,
    int32_t* __restrict__ from_frames,
    int32_t* __restrict__ from_first,
    int32_t* __restrict__ into_first,
    int32_t rows,
    int32_t drafts,
    int32_t frames,
    int32_t num_slots,
    int64_t table_stride,
    int64_t future_stride,
    int64_t parents_stride,
    int64_t vocab,
    int32_t write_proposal) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nthreads = static_cast<int32_t>(blockDim.x);
  const int32_t width = drafts + 1;
  const int32_t tokens = rows * width;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  // Phase 1: Per-row accepted draft counts, last standing index, recurrent-state copy indices,
  // and proposal columns (`1..drafts+1`, disjoint from column 0 written in Phase 2).
  for (int32_t r = tid; r < rows; r += nthreads) {
    const int64_t row_base = static_cast<int64_t>(r) * width;
    // The drafts that stand are the leading drafts whose flag is set: a chain's acceptance ends
    // at its first rejected draft, so a flag past it accepts nothing, and the agreed length is
    // at most the row's `drafts` whatever values the flags hold. It bounds every index below
    // (`last`, the frames of `last`) to the row's own tokens.
    uint32_t agreed = 0u;
    while (agreed < static_cast<uint32_t>(drafts) && commit_mask[row_base + 1 + agreed] != 0u) {
      ++agreed;
    }
    const uint32_t last = firsts[r] + agreed;
    agreed_out[r] = agreed;
    last_out[r] = last;

    if (frames > 0) {
      const int64_t tok_fbase = static_cast<int64_t>(last) * frames;
      const int64_t row_fbase = static_cast<int64_t>(r) * frames;
      from_first[r] = static_cast<int32_t>(token_frames[tok_fbase]);
      into_first[r] = static_cast<int32_t>(state_frames[row_fbase]);
      for (int32_t f = 0; f < frames; ++f) {
        from_frames[row_fbase + f] = static_cast<int32_t>(token_frames[tok_fbase + f]);
      }
    }

    if (write_proposal != 0) {
      const uint32_t cslot = call_slots[r];
      if (cslot < static_cast<uint32_t>(num_slots)) {
        const int64_t pbase = static_cast<int64_t>(r) * drafts;
        const int64_t fbase = static_cast<int64_t>(cslot) * future_stride;
        const int64_t rbase = static_cast<int64_t>(cslot) * parents_stride;
        for (int32_t d = 0; d < drafts; ++d) {
          future[fbase + 1 + d] = prop_tokens[pbase + d];
          future_parents[rbase + 1 + d] = prop_parents[pbase + d] + 1;
        }
      }
    }
  }

  __syncthreads();

  // Phase 2: Commit all `tokens` rows (`VERIFY` emitted tokens and `COUNT` accepted drafts)
  // into per-slot device state, matching `slot_commit` semantics exactly.
  for (int32_t lane = tid; lane < tokens; lane += nthreads) {
    const int32_t slot = columns[kColSlot * table_stride + lane];
    if (slot < 0) {
      continue;
    }
    const int32_t mode = columns[kColMode * table_stride + lane];
    const int32_t task = columns[kColTask * table_stride + lane];
    const int32_t host_cache = columns[kColCacheLength * table_stride + lane];
    const int32_t host_logical = columns[kColLogical * table_stride + lane];
    const int32_t host_sampling = columns[kColSampling * table_stride + lane];
    const int32_t counts_penalty = columns[kColPenalties * table_stride + lane];

    const bool sampled = (task >= 0);
    uint32_t token = 0u;
    uint8_t carries = 0u;
    int32_t accepted = 0;
    int32_t weight = 0;

    if (sampled) {
      carries = continuation[task];
      if (task < rows) {
        const uint32_t last_idx = last_out[task];
        token = committed[last_idx] & kTokenValueMask;
        accepted = static_cast<int32_t>(agreed_out[task]) + 1;
        const bool sel_valid = (valid == nullptr) || (valid[last_idx] != 0);
        const bool sel_active = (active_col[task] != 0);
        weight = (sel_valid && sel_active) ? 1 : 0;
      } else {
        const int32_t draft_flat = task - rows;
        const int32_t r = draft_flat / drafts;
        const int32_t d = draft_flat - r * drafts;
        const int64_t pos = static_cast<int64_t>(r) * width + 1 + d;
        token = ids[pos] & kTokenValueMask;
        accepted = points_col[draft_flat];
        // A draft counts once it stands: it lies within its row's agreed prefix.
        const bool sel_active = (static_cast<uint32_t>(d) < agreed_out[r]);
        weight = sel_active ? 1 : 0;
      }
    }

    const bool decode = (mode == kModeDecode);
    const bool verify = (mode == kModeVerify);
    const bool states = (mode != kModeCount);

    if (states) {
      const int32_t advance = decode ? 1 : accepted;
      const bool relative = decode || verify;
      const int32_t cache = relative ? (verified[slot] + advance) : host_cache;
      verified[slot] = cache;
      if (sampled) {
        const int32_t position = relative ? (logical[slot] + advance) : host_logical;
        const int32_t sampling_pos = relative ? (sampling[slot] + advance) : host_sampling;
        logical[slot] = position;
        sampling[slot] = sampling_pos;
        if (static_cast<int64_t>(token) < vocab) {
          future[static_cast<int64_t>(slot) * future_stride] = token;
          predicates[slot] = carries;
        }
      }
    }

    if (sampled && (counts_penalty != 0) && (weight != 0) &&
        static_cast<int64_t>(token) < vocab) {
      atomicAdd(&penalties[static_cast<int64_t>(slot) * vocab + token], weight);
    }
  }

  __syncthreads();

  // Phase 3: Gather updated per-call `logical` and `sampling` positions for host readback.
  for (int32_t r = tid; r < rows; r += nthreads) {
    const uint32_t cslot = call_slots[r];
    logical_out[r] = logical[cslot];
    sampling_out[r] = sampling[cslot];
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
