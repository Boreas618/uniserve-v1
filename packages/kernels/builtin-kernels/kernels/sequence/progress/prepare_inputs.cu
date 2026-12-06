// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell-PDL CUDA kernel for preparing a step's inputs from request progress
// (`hlse::progress::PrepareInputs`):
//
// One 128-thread CTA per row (`Grid::linear(rows)`):
// - Parallelizes recurrent-state checkpoint discovery and live/checkpoint page bounds checks
//   across all `fields` simultaneously (`fields <= 128` finishes in a single pass with hardware
//   `__syncthreads_and` reduction, scanning checkpoint columns top-down to stop at the highest
//   complete boundary).
// - Resolves each row's recurrent-state pages through its slot's ring: page 0 the live block the
//   state table names, pages `1 .. ring` the slot's spare pages, and `rotation[slot]` the ring
//   page that holds the state now. The state is read from that page; at a stride above one each
//   token but the last keeps the state after it in the ring page `(rotation + 1 + t) % ring`,
//   and the last token in the page it was read from, so the commit makes the accepted token's
//   page the live one by advancing the rotation, with no copy.
// - On decode/verification steps (`extent <= 16`), parallelizes KV `slots` across all
//   `layers * extent` pairs and recurrent `step_pages` across all `fields * extent` pairs
//   instead of iterating serially over layers and fields.
// - On prefill chunks (`extent > 16`), parallelizes coalesced token processing across all 128
//   threads.
// - Computes Philox4x32-10 uniform draws (sampling, acceptance, and `draft_draws` drafter draws)
//   matching the base's `philox.rs` addressing bit-for-bit, and records each proposed token's row
//   in the slots' draft distributions table (`draft_rows`).
//
// Every input pointer may be written by preceding kernels within the same step or graph replay,
// so no input pointer is `__restrict__` and all global reads/writes follow `griddepcontrol.wait`.

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 128;
constexpr int kFastMaxExtent = 16;
constexpr uint32_t kNone = 0xffffffffu;
constexpr int64_t kNoPage = -1;
constexpr int64_t kRowFields = 6;
constexpr uint32_t kDenied = 1u;
constexpr uint32_t kBeyond = 2u;
// The Philox stage of a drafter's draws (`ACCEPTANCE_STAGE + 1` of the base's `philox`
// addressing): apart from the target's choice (0) and the acceptance draw (1) at the same position.
constexpr uint32_t kDraftStage = 2u;

// Philox4x32-10 uniform draw at counter `[pos_lo, pos_hi, stage, 0]` under key `(key0, key1)`,
// returning `(w0 >> 8) * 2^-24` in `[0, 1)` (exact 24-bit dyadic FP32).
__device__ __forceinline__ float philox_uniform(
    uint32_t key0, uint32_t key1, int64_t position, uint32_t stage) {
  const uint64_t upos = static_cast<uint64_t>(position);
  uint32_t c0 = static_cast<uint32_t>(upos & 0xffffffffULL);
  uint32_t c1 = static_cast<uint32_t>(upos >> 32);
  uint32_t c2 = stage;
  uint32_t c3 = 0u;
  uint32_t k0 = key0;
  uint32_t k1 = key1;

#pragma unroll
  for (int r = 0; r < 10; ++r) {
    if (r > 0) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint32_t lo0 = 0xD2511F53u * c0;
    const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
    const uint32_t lo1 = 0xCD9E8D57u * c2;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
  }

  return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool compute_token_outputs(
    int64_t t,
    int64_t slot,
    int64_t first,
    int32_t count,
    int64_t tokens,
    int64_t width,
    int64_t draft_draws,
    int64_t future_row,
    int32_t rotary_base,
    int64_t draw_base,
    int64_t staged_draw,
    uint32_t chunk_following,
    uint32_t key0,
    uint32_t key1,
    const uint32_t* future,
    const int32_t* future_parents,
    const uint32_t* staged,
    const int32_t* staged_positions,
    uint32_t* ids,
    int32_t* parents,
    int32_t* positions,
    float* draws,
    uint32_t* following,
    int32_t* drawn,
    int32_t* draft_rows) {
  const int64_t at = first + t;
  const bool real = (t < static_cast<int64_t>(count));
  if (!real) {
    ids[at] = 0u;
    parents[at] = -1;
    positions[at] = 0;
    draws[at] = 0.0f;
    draws[tokens + at] = 0.0f;
    for (int64_t d = 0; d < draft_draws; ++d) {
      draws[(2 + d) * tokens + at] = 0.0f;
    }
    following[at] = kNone;
    drawn[at] = 0;
    draft_rows[at] = -1;
    return false;
  }

  const uint32_t held = staged[at];
  const bool is_staged = (held != kNone);

  uint32_t token = held;
  int32_t parent = (t > 0) ? static_cast<int32_t>(t - 1) : -1;
  int32_t rotary = 0;
  int64_t drawn_at = 0;
  uint32_t after = kNone;
  int32_t draft_row = -1;

  if (is_staged) {
    rotary = staged_positions[at];
    drawn_at = staged_draw + t;
    after = (t + 1 < static_cast<int64_t>(count)) ? staged[at + 1] : chunk_following;
  } else {
    const bool in_width = (t < width);
    const uint32_t raw_id = in_width ? future[future_row + t] : kNone;
    token = (raw_id == kNone) ? 0u : raw_id;

    int32_t dev_parent = (in_width && t > 0) ? future_parents[future_row + t] : -1;
    if (in_width) {
      if (t > 0 && raw_id == kNone) {
        dev_parent = -1;
      }
    } else {
      dev_parent = static_cast<int32_t>(t - 1);
    }
    parent = dev_parent;

    if (t > 0 && in_width && raw_id != kNone) {
      draft_row = static_cast<int32_t>(slot * (width - 1) + t - 1);
    }

    int32_t depth = 0;
    if (in_width) {
      int32_t walk = dev_parent;
      for (int64_t step = 0; step < width && walk >= 0; ++step) {
        ++depth;
        walk = (walk > 0) ? future_parents[future_row + walk] : -1;
      }
    } else {
      depth = static_cast<int32_t>(t);
    }

    rotary = rotary_base + depth;
    drawn_at = draw_base + static_cast<int64_t>(depth);
  }

  ids[at] = token;
  parents[at] = parent;
  positions[at] = rotary;
  draws[at] = philox_uniform(key0, key1, drawn_at, 0u);
  draws[tokens + at] = philox_uniform(key0, key1, drawn_at, 1u);
  for (int64_t d = 0; d < draft_draws; ++d) {
    draws[(2 + d) * tokens + at] = philox_uniform(key0, key1, drawn_at + 1 + d, kDraftStage);
  }
  following[at] = after;
  drawn[at] = static_cast<int32_t>(drawn_at);
  draft_rows[at] = draft_row;
  return is_staged;
}

// The byte offset of ring page `index` of layer field `f` of the row on slot `slot`: page 0 the
// live block (`live`, a page index at the field's alignment, checked against the arena's held
// bytes), page `i >= 1` the slot's spare `i - 1` (`spares[f, slot, i - 1]`, checked against the
// mapped step pages). `kNoPage` for a row of no live block, a slot of no spares or a page outside
// its bound, the last two also setting `kBeyond` in `refusal`.
__device__ __forceinline__ int64_t ring_page(
    int64_t f,
    int64_t index,
    uint32_t live,
    int64_t align_f,
    int64_t span_f,
    const int64_t* spares,
    int64_t slot,
    int64_t spare_slots,
    int64_t ring,
    int64_t held_bytes,
    int64_t step_first,
    int64_t step_end,
    uint32_t& refusal) {
  if (live == kNone) {
    return kNoPage;
  }
  if (index == 0) {
    const int64_t at = static_cast<int64_t>(live) * align_f;
    if (at + span_f > held_bytes) {
      refusal |= kBeyond;
      return kNoPage;
    }
    return at;
  }
  if (slot >= spare_slots || index >= ring) {
    refusal |= kBeyond;
    return kNoPage;
  }
  const int64_t at = spares[(f * spare_slots + slot) * (ring - 1) + index - 1];
  if (at < step_first || at + span_f > step_end) {
    refusal |= kBeyond;
    return kNoPage;
  }
  return at;
}

// The page that keeps layer field `f`'s state after token `t` of a row of `count` tokens whose
// state is in ring page `current`: the last token's in `current` itself (read and written in
// place, as a step of one token keeps its state), every earlier token's in the ring page
// `(current + 1 + t) % ring`, none of which is the one read. `kNoPage` for a token past the
// row's count and for a row of no live block.
__device__ __forceinline__ int64_t token_page(
    int64_t f,
    int64_t t,
    int32_t count,
    int64_t current,
    uint32_t live,
    int64_t align_f,
    int64_t span_f,
    const int64_t* spares,
    int64_t slot,
    int64_t spare_slots,
    int64_t ring,
    int64_t held_bytes,
    int64_t step_first,
    int64_t step_end,
    uint32_t& refusal) {
  if (t >= static_cast<int64_t>(count) || static_cast<int64_t>(count) > ring) {
    return kNoPage;
  }
  const int64_t index =
      (t + 1 == static_cast<int64_t>(count)) ? current : (current + 1 + t) % ring;
  return ring_page(
      f, index, live, align_f, span_f, spares, slot, spare_slots, ring, held_bytes, step_first,
      step_end, refusal);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads) prepare_inputs(
    const int32_t* lengths,
    const uint32_t* future,
    const int32_t* future_parents,
    const int32_t* logical,
    const int32_t* sampling,
    const uint32_t* rows,
    const uint32_t* staged,
    const int32_t* staged_positions,
    const uint32_t* tables,
    const uint32_t* writable,
    const uint32_t* seeds,
    const uint32_t* state_tables,
    const uint32_t* state_aligns,
    const uint32_t* staged_following,
    uint32_t* ids,
    int32_t* parents,
    int32_t* positions,
    uint32_t* slots,
    float* draws,
    uint32_t* seq_lens,
    uint32_t* checkpoints,
    int64_t* state_pages,
    int64_t* checkpoint_pages,
    uint32_t* refused,
    uint32_t* following,
    int32_t* drawn,
    int32_t* draft_rows,
    const int64_t* bound,
    const int64_t* state_bytes,
    const int64_t* spares,
    const uint32_t* rotation,
    int64_t* step_pages,
    int64_t token_columns,
    int64_t spare_slots,
    int64_t ring,
    int64_t align,
    int64_t page_bytes,
    int64_t tokens,
    int64_t layers,
    int64_t pages,
    int64_t fields,
    int64_t columns,
    int64_t width,
    int64_t page_tokens,
    int64_t draft_draws) {
  __shared__ uint32_t s_refused;
  __shared__ uint8_t s_is_staged[kFastMaxExtent];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s_refused = 0u;
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t rows_count = static_cast<int64_t>(gridDim.x);

  const uint32_t* row_meta = rows + row * kRowFields;
  const int64_t slot = static_cast<int64_t>(row_meta[0]);
  const int64_t first = static_cast<int64_t>(row_meta[1]);
  const int32_t count = static_cast<int32_t>(row_meta[2]);
  const int32_t extent = static_cast<int32_t>(row_meta[3]);
  const int64_t staged_draw = static_cast<int64_t>(row_meta[4]);
  const uint32_t staged_start = row_meta[5];

  const uint32_t key0 = seeds[row * 2];
  const uint32_t key1 = seeds[row * 2 + 1];
  const int32_t length =
      (staged_start == kNone) ? lengths[slot] : static_cast<int32_t>(staged_start);
  const int32_t rotary_base = logical[slot];
  const int64_t draw_base = static_cast<int64_t>(sampling[slot]);
  const int64_t future_row = slot * width;
  const uint32_t chunk_following = staged_following[row];

  const int64_t held_bytes = bound[0];
  const int64_t step_first = bound[1];
  const int64_t step_end = bound[2];

  const int64_t end_pos = static_cast<int64_t>(length) + static_cast<int64_t>(count);
  if (tid == 0) {
    seq_lens[row] = static_cast<uint32_t>(end_pos);
  }

  uint32_t local_refused = 0u;

  // The ring page that holds the slot's state now (0 the live block): read only for a row on a
  // request slot of a model that keeps a recurrent state. A row of more tokens than its ring
  // holds pages for keeps no state after its tokens and is refused.
  const int64_t current =
      (fields > 0 && slot < spare_slots) ? static_cast<int64_t>(rotation[slot]) : 0;
  const bool ring_short = (token_columns > 0) && (fields > 0) &&
                          (static_cast<int64_t>(count) > ring) && (slot < spare_slots);
  if (ring_short) {
    local_refused |= kBeyond;
  }

  // Stage 1: recurrent state live pages and highest complete checkpoint column across `fields`.
  const uint32_t* st_row = state_tables + row * fields * columns;
  {
    const int64_t first_col = static_cast<int64_t>(length) / page_tokens + 1;
    const int64_t end_col = end_pos / page_tokens;
    const int64_t last_col = (end_col < columns - 1) ? end_col : (columns - 1);

    int64_t kept = 0;
    for (int64_t col = last_col; col >= first_col; --col) {
      bool ok = (col >= 0);
      if (ok) {
        const uint32_t* col_ptr = st_row + col * fields;
        for (int64_t f = tid; f < fields; f += kThreads) {
          if (col_ptr[f] == kNone) {
            ok = false;
          }
        }
      }
      if (__syncthreads_and(ok)) {
        kept = col;
        break;
      }
    }

    bool field_held_beyond = false;
    if (kept > 0) {
      for (int64_t f = tid; f < fields; f += kThreads) {
        const int64_t align_f = static_cast<int64_t>(state_aligns[f]);
        const int64_t span_f = state_bytes[f];
        const uint32_t held = st_row[kept * fields + f];
        if (held != kNone && static_cast<int64_t>(held) * align_f + span_f > held_bytes) {
          field_held_beyond = true;
        }
      }
    }
    if (__syncthreads_or(field_held_beyond)) {
      local_refused |= kBeyond;
      kept = 0;
    }

    if (tid == 0) {
      checkpoints[row] = static_cast<uint32_t>(kept * page_tokens);
    }

    for (int64_t f = tid; f < fields; f += kThreads) {
      const int64_t align_f = static_cast<int64_t>(state_aligns[f]);
      const int64_t span_f = state_bytes[f];
      const uint32_t live = st_row[f];
      const uint32_t held = (kept > 0) ? st_row[kept * fields + f] : kNone;

      // The state is read from (and its last token's written into) the ring page the slot's
      // rotation names: the live block, or a spare a verification's commit made current.
      const int64_t out_at = f * rows_count + row;
      state_pages[out_at] = ring_page(
          f, current, live, align_f, span_f, spares, slot, spare_slots, ring, held_bytes,
          step_first, step_end, local_refused);
      checkpoint_pages[out_at] =
          (held == kNone) ? kNoPage : (static_cast<int64_t>(held) * align_f);
    }
  }

  const int64_t layer_stride = rows_count * pages;
  const uint32_t* table = tables + row * pages;
  const uint32_t* allowed_row = writable + row * pages;

  // Stage 2: token metadata, Philox4x32-10 draws, KV cache slots, and recurrent step pages.
  if (extent <= kFastMaxExtent) {
    if (tid < extent) {
      const bool is_staged = compute_token_outputs(
          static_cast<int64_t>(tid),
          slot,
          first,
          count,
          tokens,
          width,
          draft_draws,
          future_row,
          rotary_base,
          draw_base,
          staged_draw,
          chunk_following,
          key0,
          key1,
          future,
          future_parents,
          staged,
          staged_positions,
          ids,
          parents,
          positions,
          draws,
          following,
          drawn,
          draft_rows);
      s_is_staged[tid] = is_staged ? 1u : 0u;
    }

    // Parallelize `(field, token)` step-page checks across all 128 threads (`fields * extent`).
    if (token_columns > 0 && fields > 0 && extent > 0) {
      const int64_t ext = static_cast<int64_t>(extent);
      const int64_t total_sp = fields * ext;
      for (int64_t idx = tid; idx < total_sp; idx += kThreads) {
        const int64_t f = idx / ext;
        const int64_t t = idx - f * ext;
        const int64_t at = first + t;
        if (at < token_columns) {
          step_pages[f * token_columns + at] = token_page(
              f, t, count, current, st_row[f], static_cast<int64_t>(state_aligns[f]),
              state_bytes[f], spares, slot, spare_slots, ring, held_bytes, step_first, step_end,
              local_refused);
        }
      }
    }

    if (extent > 0 && layers > 0) {
      __syncthreads();
      const int64_t ext = static_cast<int64_t>(extent);
      const int64_t total_kv = layers * ext;
      for (int64_t idx = tid; idx < total_kv; idx += kThreads) {
        const int64_t layer = idx / ext;
        const int64_t t = idx - layer * ext;
        const int64_t at = first + t;
        const bool real = (t < static_cast<int64_t>(count));
        const int64_t cache = static_cast<int64_t>(length) + t;
        const int64_t page = cache / page_tokens;
        const int64_t within = cache - page * page_tokens;
        const bool in_table = real && (page < pages);
        const uint32_t allowed = in_table ? allowed_row[page] : 0u;
        const uint32_t index_u32 = in_table ? table[layer * layer_stride + page] : kNone;
        const int64_t index = static_cast<int64_t>(index_u32);
        const int64_t entry = index * page_tokens + within;
        const bool beyond =
            real && (index_u32 != kNone) && (index * align + page_bytes > held_bytes);
        const bool writes = (index_u32 != kNone) && !beyond && (allowed != 0u) &&
                            (entry < static_cast<int64_t>(kNone));
        slots[layer * tokens + at] = writes ? static_cast<uint32_t>(entry) : kNone;
        if (real && (s_is_staged[t] == 0u) && !writes) {
          local_refused |= kDenied;
        }
        if (beyond) {
          local_refused |= kBeyond;
        }
      }
    }
  } else {
    // Prefill / wide chunk path: parallelize coalesced tokens across all 128 threads.
    for (int64_t t = tid; t < static_cast<int64_t>(extent); t += kThreads) {
      const bool is_staged = compute_token_outputs(
          t,
          slot,
          first,
          count,
          tokens,
          width,
          draft_draws,
          future_row,
          rotary_base,
          draw_base,
          staged_draw,
          chunk_following,
          key0,
          key1,
          future,
          future_parents,
          staged,
          staged_positions,
          ids,
          parents,
          positions,
          draws,
          following,
          drawn,
          draft_rows);

      const int64_t at = first + t;
      const bool real = (t < static_cast<int64_t>(count));
      const int64_t cache = static_cast<int64_t>(length) + t;
      const int64_t page = cache / page_tokens;
      const int64_t within = cache - page * page_tokens;
      const bool in_table = real && (page < pages);
      const uint32_t allowed = in_table ? allowed_row[page] : 0u;

      for (int64_t layer = 0; layer < layers; ++layer) {
        const uint32_t index_u32 = in_table ? table[layer * layer_stride + page] : kNone;
        const int64_t index = static_cast<int64_t>(index_u32);
        const int64_t entry = index * page_tokens + within;
        const bool beyond =
            real && (index_u32 != kNone) && (index * align + page_bytes > held_bytes);
        const bool writes = (index_u32 != kNone) && !beyond && (allowed != 0u) &&
                            (entry < static_cast<int64_t>(kNone));
        slots[layer * tokens + at] = writes ? static_cast<uint32_t>(entry) : kNone;
        if (real && !is_staged && !writes) {
          local_refused |= kDenied;
        }
        if (beyond) {
          local_refused |= kBeyond;
        }
      }

      if (at < token_columns) {
        for (int64_t f = 0; f < fields; ++f) {
          step_pages[f * token_columns + at] = token_page(
              f, t, count, current, st_row[f], static_cast<int64_t>(state_aligns[f]),
              state_bytes[f], spares, slot, spare_slots, ring, held_bytes, step_first, step_end,
              local_refused);
        }
      }
    }
  }

  if (local_refused != 0u) {
    atomicOr(&s_refused, local_refused);
  }
  __syncthreads();
  if (tid == 0) {
    refused[row] = s_refused;
  }
}
