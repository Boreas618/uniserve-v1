// SPDX-License-Identifier: Apache-2.0
//
// PDL-enabled CUDA kernels of the MTP drafting chain (`layers::nn::MtpChain`): step preparation
// and proposal packing.
//
// - `hlse_mtp_prepare`: builds entry-pass `next_ids`, `entry_slots`, `last_idx`,
//   `chain_offsets`, `chain_queries`, AND precomputes all `drafts - 1` chained steps'
//   rotary positions, visible KV lengths, and MTP KV write slots in one launch. The entry at a
//   position embeds the token after it: the step's `following` token where the base states one
//   (the next staged token of a prompt chunk, or the prompt token after a chunk that does not
//   end the prompt), else the token the step chose after that position (a row continued from
//   the device, a prompt's last token). The chain writes the `drafts - 1` positions after the
//   row's last standing position, which the drafter's context declares ahead of the commit.
// - `hlse_mtp_pack_proposal`: packs up to 4 draft token vectors (`[rows] u32`) into
//   `Proposal { tokens: [rows, drafts] u32, parents: [rows, drafts] i32 }` in one launch.
//
// Every input is produced within the step and read only after `griddepcontrol.wait`, with ordinary
// coherent loads, so no input is `__restrict__`: the compiler would otherwise turn their reads into
// read-only-path (`ld.global.nc`) loads, which may be served from a non-coherent line fetched
// before the predecessor's writes and which `ptxas` may move above the wait.

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr int64_t kNoSlot = -1;
// Sampling parameter column indices (`hlse::sampling::parameters`) and temperature floor matching
// `dspark.py::draft_block`.
constexpr int32_t kTemperatureCol = 0;
constexpr int32_t kTopKCol = 1;
constexpr float kLeastTemperature = 1e-5f;

// Compiler barrier on step-produced pointers after `griddepcontrol.wait` so no coherent load can
// hoist above `ACQBULK`.
template <typename U>
__device__ __forceinline__ const U* launder_ptr(const U* p) {
  asm volatile("" : "+l"(p));
  return p;
}

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int32_t other = __shfl_xor_sync(0xffffffffu, v, d);
    if (other > v) {
      v = other;
    }
  }
  return v;
}

// The draft group's cache slot of position `kv_pos` of a row whose table is `table`, or `kNoSlot`:
// a position past the table, an entry naming no page (`kNone`; an entry is a page's index in
// the device arena at its alignment, and index 0 is a page like any other), and an entry whose
// writable bit is clear (`writable`, the base's bits of the same row: a shared block, or one
// committed or replicated) write nothing, so a draft never writes a block the step may only read.
__device__ __forceinline__ int64_t resolve_slot(
    const uint32_t* table,
    const uint32_t* writable,
    int32_t kv_pos,
    int32_t page,
    bool pow2_page,
    uint32_t page_shift,
    int32_t page_mask,
    int32_t max_pages,
    bool write_this) {
  if (!write_this || kv_pos < 0) {
    return kNoSlot;
  }
  const int32_t pg = pow2_page ? (kv_pos >> page_shift) : (kv_pos / page);
  const int32_t off = pow2_page ? (kv_pos & page_mask) : (kv_pos - pg * page);
  if (pg < 0 || pg >= max_pages) {
    return kNoSlot;
  }
  const uint32_t index = table[pg];
  if (index == kNone || writable[pg] == 0u) {
    return kNoSlot;
  }
  return pow2_page
      ? ((static_cast<int64_t>(index) << page_shift) | static_cast<int64_t>(off))
      : (static_cast<int64_t>(index) * page + off);
}

// The logits row of token `token` among the step's `count` logits rows, or -1 when the step
// chooses no token after it. `logits` holds the sampling rows' token indices in increasing order,
// then the shape's padding rows, which repeat an index no greater than the last real one (0 by
// default): the real rows are the longest strictly increasing prefix, found by bisection.
__device__ __forceinline__ int32_t logits_row(
    const uint32_t* logits,
    int32_t count,
    uint32_t token) {
  int32_t real = (count > 0) ? 1 : 0;
  int32_t past = count;
  while (real < past) {
    const int32_t middle = (real + past) >> 1;
    if (logits[middle] > logits[middle - 1]) {
      real = middle + 1;
    } else {
      past = middle;
    }
  }

  int32_t low = 0;
  int32_t high = real;
  while (low < high) {
    const int32_t middle = (low + high) >> 1;
    if (logits[middle] < token) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return (low < real && logits[low] == token) ? low : -1;
}

}  // namespace

// Grid: `(rows, 1, 1)`, Block: `(128, 1, 1)` (4 warps).
//
// `following[t]` is the token after token `t` where the base states it, `kNone` where the step
// chooses it. The step's choice after token `t` is `chosen[t]` in a verification (`is_verify`:
// the committed token after each position, every token a logits row), and otherwise `chosen[l]`
// for the logits row `l` of token `t` (`logits`, `logits_count` rows). A row's tokens past its
// queries (`queries[row]`, the tokens it writes) are padding of a strided layout: they write no
// entry and never stand.
extern "C" __global__ void __launch_bounds__(128) hlse_mtp_prepare(
    const int32_t* positions,
    const uint32_t* offsets,
    const uint32_t* lengths,
    const uint32_t* queries,
    const uint32_t* tables,
    const uint32_t* writable,
    const uint32_t* chosen,
    const uint32_t* logits,
    const uint32_t* commit,
    const uint32_t* following,
    const float* parameters,
    const float* draws,
    uint32_t* __restrict__ next_ids,
    int64_t* __restrict__ entry_slots,
    uint32_t* __restrict__ last_idx,
    uint32_t* __restrict__ chain_offsets,
    uint32_t* __restrict__ chain_queries,
    int32_t* __restrict__ chain_pos,
    uint32_t* __restrict__ chain_lens,
    int64_t* __restrict__ chain_slots,
    float* __restrict__ temperatures,
    float* __restrict__ uniforms,
    int32_t rows,
    int32_t tokens,
    int32_t max_pages,
    int32_t vocab_cap_i32,
    int32_t page,
    int32_t pos_axes,
    int32_t drafts,
    int32_t is_verify,
    int32_t logits_count,
    int32_t param_cols,
    int32_t sampled) {
  const uint32_t vocab_cap = static_cast<uint32_t>(vocab_cap_i32);
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Before `griddepcontrol.wait` this grid reads and writes nothing: every input is produced
  // within the step, and every output may be a step temporary a predecessor still reads or writes
  // until the wait returns.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  positions = launder_ptr(positions);
  offsets = launder_ptr(offsets);
  lengths = launder_ptr(lengths);
  queries = launder_ptr(queries);
  tables = launder_ptr(tables);
  writable = launder_ptr(writable);
  chosen = launder_ptr(chosen);
  logits = launder_ptr(logits);
  commit = launder_ptr(commit);
  following = launder_ptr(following);
  parameters = launder_ptr(parameters);
  draws = launder_ptr(draws);

  // The chained steps carry one query per row, so their offsets are the identity prefix sum.
  if (tid == 0) {
    chain_offsets[row] = static_cast<uint32_t>(row);
    if (row == rows - 1) {
      chain_offsets[rows] = static_cast<uint32_t>(rows);
    }
  }

  const bool pow2_page = (page > 0) && ((page & (page - 1)) == 0);
  const uint32_t page_shift = pow2_page ? static_cast<uint32_t>(__ffs(page) - 1) : 0u;
  const int32_t page_mask = page - 1;

  const int32_t start = static_cast<int32_t>(offsets[row]);
  const int32_t end = static_cast<int32_t>(offsets[row + 1]);
  const int32_t count = end - start;
  const int32_t q = static_cast<int32_t>(queries[row]);
  const int32_t seq_len = static_cast<int32_t>(lengths[row]);
  const bool is_real = (q > 0) && (seq_len >= q) && (count > 0);
  const int32_t kv_start = is_real ? (seq_len - q) : 0;
  const uint32_t* table = tables + static_cast<int64_t>(row) * max_pages;
  const uint32_t* row_writable = writable + static_cast<int64_t>(row) * max_pages;

  __shared__ int32_t s_max[4];

  // The token after token `pos`, clamped into the vocabulary: the stated following token, else
  // the step's choice after it, else id 0 (a token the step chooses nothing after: padding).
  const auto after = [&](int32_t pos) -> uint32_t {
    uint32_t token = following[pos];
    if (token == kNone) {
      const int32_t chosen_row =
          (is_verify != 0) ? pos : logits_row(logits, logits_count, static_cast<uint32_t>(pos));
      token = (chosen_row >= 0) ? chosen[chosen_row] : 0u;
    }
    return (token > vocab_cap) ? vocab_cap : token;
  };

  int32_t last_tok = 0;
  int32_t last_kv = 0;

  if (is_verify != 0) {
    int32_t local_max = 0;
    for (int32_t j = tid; j < count; j += 128) {
      const int32_t pos = start + j;
      const bool stands = (commit[pos] != 0u) && (j < q);
      const int64_t slot = resolve_slot(
          table, row_writable, kv_start + j, page, pow2_page, page_shift, page_mask, max_pages,
          is_real && stands);
      next_ids[pos] = is_real ? after(pos) : 0u;
      entry_slots[pos] = slot;
      if (stands && j > local_max) {
        local_max = j;
      }
    }
    // Common decode/verify case (`count <= 32`, e.g. 4 draft+verify tokens): all active tokens
    // reside in warp 0, so avoid the shared-memory reduction and mid-kernel `__syncthreads()`.
    if (count <= 32) {
      if (warp == 0) {
        const int32_t best = warp_max_i32(local_max);
        if (lane == 0) {
          last_tok = is_real ? (start + best) : 0;
          last_kv = is_real ? (kv_start + best) : 0;
        }
      }
    } else {
      const int32_t wmax = warp_max_i32(local_max);
      if (lane == 0) {
        s_max[warp] = wmax;
      }
      __syncthreads();

      if (tid == 0) {
        int32_t best = s_max[0];
        if (s_max[1] > best) best = s_max[1];
        if (s_max[2] > best) best = s_max[2];
        if (s_max[3] > best) best = s_max[3];
        last_tok = is_real ? (start + best) : 0;
        last_kv = is_real ? (kv_start + best) : 0;
      }
    }
  } else {
    // Every position the row writes stands, so its last written token is its last standing one.
    const int32_t written = (count < q) ? count : q;
    for (int32_t j = tid; j < count; j += 128) {
      const int32_t pos = start + j;
      const int64_t slot = resolve_slot(
          table, row_writable, kv_start + j, page, pow2_page, page_shift, page_mask, max_pages,
          is_real && j < q);
      next_ids[pos] = is_real ? after(pos) : 0u;
      entry_slots[pos] = slot;
    }
    if (tid == 0) {
      last_tok = is_real ? (start + written - 1) : 0;
      last_kv = is_real ? (kv_start + written - 1) : 0;
    }
  }

  // Emit per-row standing metadata and precompute all `drafts - 1` chained step coordinates.
  if (tid == 0) {
    last_idx[row] = static_cast<uint32_t>(last_tok);
    chain_queries[row] = is_real ? 1u : 0u;

    const int32_t chain_steps = drafts - 1;
    for (int32_t s = 0; s < chain_steps; ++s) {
      const int32_t step = s + 1;
      const int32_t kv_pos = last_kv + step;
      const int64_t step_row = static_cast<int64_t>(s) * rows + row;
      chain_lens[step_row] = is_real ? static_cast<uint32_t>(kv_pos + 1) : 0u;
      chain_slots[step_row] = resolve_slot(
          table, row_writable, kv_pos, page, pow2_page, page_shift, page_mask, max_pages, is_real);

      for (int32_t axis = 0; axis < pos_axes; ++axis) {
        const int32_t base = is_real ? positions[static_cast<int64_t>(axis) * tokens + last_tok] : 0;
        const int64_t dst = (static_cast<int64_t>(axis) * chain_steps + s) * rows + row;
        chain_pos[dst] = is_real ? (base + step) : 0;
      }
    }

    if (sampled != 0 && drafts > 0) {
      const int32_t found =
          is_real ? logits_row(logits, logits_count, static_cast<uint32_t>(last_tok)) : -1;
      float temperature = 0.0f;
      if (found >= 0 && param_cols > kTemperatureCol) {
        const int64_t param_base = static_cast<int64_t>(found) * param_cols;
        const float stated = parameters[param_base + kTemperatureCol];
        const float top_k =
            (param_cols > kTopKCol) ? parameters[param_base + kTopKCol] : 0.0f;
        if (stated > 0.0f && top_k != 1.0f) {
          temperature = (stated < kLeastTemperature) ? kLeastTemperature : stated;
        }
      }
      temperatures[row] = temperature;
      for (int32_t d = 0; d < drafts; ++d) {
        const float drawn = is_real
            ? draws[static_cast<int64_t>(2 + d) * tokens + last_tok]
            : 0.0f;
        uniforms[static_cast<int64_t>(d) * rows + row] = drawn;
      }
    }
  }

  // Zero trailing padding tokens past `offsets[rows]`.
  if (row == rows - 1) {
    for (int32_t idx = end + tid; idx < tokens; idx += 128) {
      next_ids[idx] = 0u;
      entry_slots[idx] = kNoSlot;
    }
  }
}

// Grid: `(ceil(rows / 64), 1, 1)`, Block: `(64, 1, 1)` (2 warps).
// Packs `batch_count` (1..4) draft columns starting at `step_base` into `tokens_out` and
// `parents_out` (`[rows, drafts]`).
extern "C" __global__ void __launch_bounds__(64) hlse_mtp_pack_proposal(
    const uint32_t* d0,
    const uint32_t* d1,
    const uint32_t* d2,
    const uint32_t* d3,
    const uint32_t* chain_queries,
    uint32_t* __restrict__ tokens_out,
    int32_t* __restrict__ parents_out,
    int32_t rows,
    int32_t drafts,
    int32_t step_base,
    int32_t batch_count,
    int32_t vocab_cap_i32) {
  const uint32_t vocab_cap = static_cast<uint32_t>(vocab_cap_i32);
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (r >= rows) {
    return;
  }

  // Before `griddepcontrol.wait` this grid reads and writes nothing: the draft columns and
  // `chain_queries` are produced within the step and the proposal may still be in use by a
  // predecessor until the wait returns.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  d0 = launder_ptr(d0);
  d1 = launder_ptr(d1);
  d2 = launder_ptr(d2);
  d3 = launder_ptr(d3);
  chain_queries = launder_ptr(chain_queries);

  const bool active = (chain_queries[r] > 0u);
  const int64_t row_base = static_cast<int64_t>(r) * drafts + step_base;

  for (int32_t i = 0; i < batch_count; ++i) {
    const uint32_t* src = (i == 0) ? d0 : (i == 1) ? d1 : (i == 2) ? d2 : d3;
    uint32_t tok = kNone;
    int32_t parent = -1;
    if (active) {
      const uint32_t raw = src[r];
      tok = (raw < vocab_cap) ? raw : vocab_cap;
      parent = step_base + i - 1;
    }
    tokens_out[row_base + i] = tok;
    parents_out[row_base + i] = parent;
  }
}
