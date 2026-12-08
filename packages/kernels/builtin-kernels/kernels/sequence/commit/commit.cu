// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell/Hopper PDL CUDA kernels for `commit` (`hlse::progress`):
//
// - `hlse_commit`: one warp (32 threads) per request row, committing either a staged prompt
//   chunk or a device verification row's standing root-to-node path (compacting tree branches into
//   `cache_from`/`cache_into`, updating slot length/future/positions/history/penalties, and
//   advancing the slot's recurrent-state ring `rotation` to the page that keeps the state after
//   the last standing token, which makes it the live one without moving a byte).
// - `hlse_commit_distributions`: eight warps (256 threads) per `(row, column, vocab_tile)`
//   launched behind `hlse_commit` on the same stream to copy each installed proposal's draft
//   distributions into its request slot.
//
// Every input and output is produced or mutated within the step, so all reads and writes follow
// `griddepcontrol.wait` with ordinary coherent loads (no `__restrict__` on inputs).

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr uint32_t kNone = 0xffffffffu;
constexpr int32_t kFields = 6;
constexpr int32_t kSampled = 3;
constexpr int kDistThreads = 256;

__device__ __forceinline__ void clear_moves(
    int32_t* cache_from,
    int32_t* cache_into,
    int64_t first,
    int32_t count,
    int64_t token_count,
    int32_t lane) {
  for (int32_t t = lane; t < count; t += 32) {
    const int64_t at = first + t;
    if (at < token_count) {
      cache_from[at] = -1;
      cache_into[at] = -1;
    }
  }
}

__device__ __forceinline__ void propose_row(
    const uint32_t* proposal,
    const int32_t* proposal_parents,
    uint32_t* future,
    int32_t* future_parents,
    int64_t row,
    int64_t slot,
    int64_t vocabulary,
    int32_t width,
    int32_t proposal_cols,
    int32_t lane) {
  const int32_t cols = width - 1;
  if (cols <= 0) {
    return;
  }
  const int64_t dst_base = slot * width + 1;
  if (proposal_cols <= 0) {
    for (int32_t j = lane; j < cols; j += 32) {
      future[dst_base + j] = kNone;
      future_parents[dst_base + j] = -1;
    }
    return;
  }
  const int32_t active_cols = (proposal_cols < cols) ? proposal_cols : cols;

  // Install up to `active_cols` proposed tokens up to the first token at or past `vocabulary`,
  // clearing any trailing `active_cols..cols` slot columns to `kNone`/`-1`.
  const int64_t src_base = row * static_cast<int64_t>(proposal_cols);
  bool cut = false;
  for (int32_t begin = 0; begin < cols; begin += 32) {
    const int32_t j = begin + lane;
    const bool in_dst = j < cols;
    const bool in_src = j < active_cols;
    const uint32_t offered = in_src ? proposal[src_base + j] : kNone;
    const int32_t parent = in_src ? proposal_parents[src_base + j] : -1;
    const bool past = in_src && (static_cast<int64_t>(offered) >= vocabulary);
    const uint32_t bad_mask = __ballot_sync(0xffffffffu, past);
    const int32_t first_bad = bad_mask ? (__ffs(bad_mask) - 1) : 32;
    const bool keep = in_src && !cut && (lane < first_bad);
    if (in_dst) {
      future[dst_base + j] = keep ? offered : kNone;
      future_parents[dst_base + j] = keep ? (parent + 1) : -1;
    }
    if (bad_mask != 0u) {
      cut = true;
    }
  }
}

// Shift `history[slot, 0..history_len)` left by `shift` elements in-place without a temporary
// buffer. Processing in chunks of `step = min(32, shift)` guarantees each chunk's reads
// `[base + shift, base + shift + step)` are disjoint from its writes `[base, base + step)`.
__device__ __forceinline__ void shift_history_left(
    uint32_t* hrow, int32_t history_len, int32_t shift, int32_t lane) {
  if (shift <= 0 || shift >= history_len) {
    return;
  }
  const int32_t keep = history_len - shift;
  const int32_t step = (shift < 32) ? shift : 32;
  for (int32_t base = 0; base < keep; base += step) {
    const bool active = (lane < step) && (base + lane < keep);
    uint32_t val = 0u;
    if (active) {
      val = hrow[base + lane + shift];
    }
    __syncwarp();
    if (active) {
      hrow[base + lane] = val;
    }
    __syncwarp();
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(32) hlse_commit(
    const uint32_t* rows,
    const uint32_t* sampled,
    const uint32_t* tokens,
    const uint32_t* commit_flags,
    const uint32_t* proposal,
    const int32_t* proposal_parents,
    const int32_t* positions,
    const int32_t* drawn,
    const int32_t* parents,
    const uint32_t* ids,
    int32_t* lengths,
    uint32_t* future,
    int32_t* future_parents,
    int32_t* logical,
    int32_t* sampling,
    int32_t* penalties,
    uint32_t* history,
    uint32_t* committed,
    uint32_t* rotation,
    int32_t* cache_from,
    int32_t* cache_into,
    int64_t slots,
    int64_t token_count,
    int64_t logit_count,
    int64_t vocabulary,
    int32_t width,
    int32_t stands_all,
    int32_t proposal_cols,
    int32_t history_len,
    int32_t ring) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint32_t* fields = rows + row * kFields;
  const int64_t slot = static_cast<int64_t>(fields[0]);
  const int64_t first = static_cast<int64_t>(fields[1]);
  const int32_t count = static_cast<int32_t>(fields[2]);
  const uint32_t start = fields[5];

  const uint32_t* samp = sampled + row * kSampled;
  const int64_t logits = static_cast<int64_t>(samp[0]);
  const int32_t logits_rows = static_cast<int32_t>(samp[1]);
  const bool counts_penalties = (samp[2] & 1u) != 0u;

  if (slot >= slots) {
    if (lane == 0) {
      committed[row] = 0u;
    }
    clear_moves(cache_from, cache_into, first, count, token_count, lane);
  } else if (start != kNone) {
    // Staged prompt chunk: all `count` positions stand from `start`.
    const bool samples = (logits_rows > 0) && (count > 0);
    const bool inside =
        (first + count <= token_count) && (!samples || (logits + logits_rows <= logit_count));
    const uint32_t chosen = (samples && inside) ? tokens[logits + logits_rows - 1] : 0u;
    const bool refused = !inside || (samples && (static_cast<int64_t>(chosen) >= vocabulary));

    clear_moves(cache_from, cache_into, first, count, token_count, lane);

    if (refused) {
      if (lane == 0) {
        committed[row] = kNone;
      }
    } else {
      if (lane == 0) {
        committed[row] = static_cast<uint32_t>(count);
        lengths[slot] = static_cast<int32_t>(start + static_cast<uint32_t>(count));
      }
      if (history_len > 0 && count > 0) {
        uint32_t* hrow = history + slot * history_len;
        shift_history_left(hrow, history_len, count, lane);
        const int32_t tail_start = (history_len > count) ? (history_len - count) : 0;
        for (int32_t j = tail_start + lane; j < history_len; j += 32) {
          hrow[j] = ids[first + count - history_len + j];
        }
      }
      if (samples) {
        if (lane == 0) {
          const int64_t last_at = first + count - 1;
          future[slot * width] = chosen;
          future_parents[slot * width] = -1;
          logical[slot] = positions[last_at] + 1;
          sampling[slot] = drawn[last_at] + 1;
          if (counts_penalties) {
            atomicAdd(&penalties[slot * vocabulary + static_cast<int64_t>(chosen)], 1);
          }
        }
        propose_row(
            proposal, proposal_parents, future, future_parents, row, slot, vocabulary, width,
            proposal_cols, lane);
      }
    }
  } else {
    // Device verification row: validate standing root-to-node path in 32-token warp chunks.
    int32_t standing_rows = (count < logits_rows) ? count : logits_rows;
    const bool inside =
        (first + count <= token_count) && (logits + standing_rows <= logit_count);
    if (!inside) {
      standing_rows = 0;
    }

    int32_t last = -1;
    int32_t total = 0;
    int32_t lead = count;
    bool path_ok = true;

    for (int32_t begin = 0; begin < count; begin += 32) {
      const int32_t t = begin + lane;
      const bool within = t < count;
      const bool held = t < standing_rows;
      const bool stands = held && (stands_all != 0 || commit_flags[logits + t] != 0u);
      const uint32_t stand_mask = __ballot_sync(0xffffffffu, stands);

      const uint32_t below = stand_mask & ((1u << lane) - 1u);
      const int32_t prev_t = (below != 0u) ? (begin + (31 - __clz(below))) : last;

      bool good = true;
      if (stands) {
        const int32_t parent = parents[first + t];
        const uint32_t picked = tokens[logits + t];
        const bool continues = (parent == prev_t) && ((prev_t >= 0) || (t == 0));
        const bool valid = static_cast<int64_t>(picked) < vocabulary;
        good = continues && valid;
      }
      if (!__all_sync(0xffffffffu, good)) {
        path_ok = false;
      }
      if (stand_mask != 0u) {
        last = begin + (31 - __clz(stand_mask));
      }
      total += __popc(stand_mask);

      const uint32_t non_stand_mask = __ballot_sync(0xffffffffu, within && !stands);
      if (lead == count && non_stand_mask != 0u) {
        lead = begin + (__ffs(non_stand_mask) - 1);
      }
    }

    if (!path_ok || total == 0) {
      if (lane == 0) {
        committed[row] = kNone;
      }
      clear_moves(cache_from, cache_into, first, count, token_count, lane);
    } else {
      const int64_t at = first + last;
      const uint32_t chosen = tokens[logits + last];
      if (lane == 0) {
        committed[row] = static_cast<uint32_t>(total);
        lengths[slot] = lengths[slot] + total;
        future[slot * width] = chosen;
        future_parents[slot * width] = -1;
        logical[slot] = positions[at] + 1;
        sampling[slot] = drawn[at] + 1;
        if (count > 1 && ring > 1 && last + 1 < count) {
          // `prepare_inputs` kept the state after token `t < count - 1` in ring page
          // `(rotation + 1 + t) % ring` and after the last token in the page it read: the
          // state after the last standing token is the slot's live state from now on. A row
          // all of whose tokens stand keeps its rotation.
          const uint32_t turned = rotation[slot] + 1u + static_cast<uint32_t>(last);
          rotation[slot] = turned % static_cast<uint32_t>(ring);
        }
      }
      propose_row(
          proposal, proposal_parents, future, future_parents, row, slot, vocabulary, width,
          proposal_cols, lane);

      if (history_len > 0) {
        shift_history_left(history + slot * history_len, history_len, total, lane);
      }

      int32_t rank = 0;
      uint32_t* hrow = history + slot * history_len;
      const int32_t hist_base_rank = total - history_len;

      for (int32_t begin = 0; begin < count; begin += 32) {
        const int32_t t = begin + lane;
        const bool within = t < count;
        const bool held = t < standing_rows;
        const bool stands = held && (stands_all != 0 || commit_flags[logits + t] != 0u);
        const uint32_t stand_mask = __ballot_sync(0xffffffffu, stands);
        const int32_t r = rank + __popc(stand_mask & ((1u << lane) - 1u));

        if (stands && counts_penalties) {
          const uint32_t picked = tokens[logits + t];
          atomicAdd(&penalties[slot * vocabulary + static_cast<int64_t>(picked)], 1);
        }

        if (within) {
          const bool moved = (t >= lead) && (t < total);
          cache_into[first + t] = moved ? static_cast<int32_t>(first + t) : -1;
          if (!moved) {
            cache_from[first + t] = -1;
          }
        }
        if (stands && t > lead) {
          cache_from[first + r] = static_cast<int32_t>(first + t);
        }
        if (history_len > 0 && stands && r >= hist_base_rank) {
          hrow[r - hist_base_rank] = ids[first + t];
        }
        rank += __popc(stand_mask);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(kDistThreads, 4) hlse_commit_distributions(
    const uint32_t* rows,
    const uint32_t* sampled,
    const uint32_t* committed,
    const float* proposal_distributions,
    float* distributions,
    int64_t slots,
    int64_t vocabulary,
    int64_t width,
    int64_t proposal_cols,
    int64_t block_elems) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t column = static_cast<int64_t>(blockIdx.y);
  const int64_t tile = static_cast<int64_t>(blockIdx.z);
  const int64_t tid = static_cast<int64_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint32_t* fields = rows + row * kFields;
  const int64_t slot = static_cast<int64_t>(fields[0]);
  const uint32_t count = fields[2];
  const uint32_t start = fields[5];
  const uint32_t logits_rows = sampled[row * kSampled + 1];
  const uint32_t stated = committed[row];

  const int64_t dst_cols = width - 1;
  // `hlse_commit` installs a proposal for a row on a request slot that commits (no row error):
  // a row on the device, or a staged row that samples.
  const bool installs =
      (slot < slots) && (stated != kNone) && (column < proposal_cols) && (column < dst_cols) &&
      ((start == kNone) || ((logits_rows > 0u) && (count > 0u)));

  if (installs) {
    const int64_t base = tile * block_elems;
    const int64_t rem = vocabulary - base;
    const int64_t limit = (rem < block_elems) ? rem : block_elems;
    if (limit > 0) {
      const float* src =
          proposal_distributions + (row * proposal_cols + column) * vocabulary + base;
      float* dst = distributions + (slot * dst_cols + column) * vocabulary + base;
      const uintptr_t align_mask =
          reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
      if (((align_mask & 15u) == 0u) && ((limit & 3) == 0)) {
        const int64_t vec_limit = limit >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < vec_limit; i += kDistThreads) {
          dst4[i] = src4[i];
        }
      } else {
        for (int64_t i = tid; i < limit; i += kDistThreads) {
          dst[i] = src[i];
        }
      }
    }
  }
}
