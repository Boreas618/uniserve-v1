// SPDX-License-Identifier: Apache-2.0
//
// PDL-enabled CUDA kernels for Qwen3.6 MTP step preparation and proposal packing.
//
// - `evoserve_mtp_prepare`: builds entry-pass `next_ids`, `entry_slots`, `last_idx`,
//   `chain_offsets`, `chain_queries`, AND precomputes all `drafts - 1` chained steps'
//   rotary positions, visible KV lengths, and MTP KV write slots in one launch. The entry at a
//   position embeds the token after it: the row's next input id inside its span, at its last
//   position the token the base states after it (`following`, the prompt's next token after a
//   chunk that does not end the prompt) or else the token the step chose.
// - `evoserve_mtp_pack_proposal`: packs up to 4 draft token vectors (`[rows] u32`) into
//   `Proposal { tokens: [rows, drafts] u32, parents: [rows, drafts] i32 }` in one launch.

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr uint32_t kNoSlot = 0xFFFFFFFFu;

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

// The draft group's cache slot of position `kv_pos` of a row whose table is `table`, or no slot:
// a position past the table, an entry naming no unit, and an entry whose writable bit is clear
// (`writable`, the base's bits of the same row: a shared block, or one committed or replicated)
// write nothing, so a draft never writes a block the step may only read.
__device__ __forceinline__ uint32_t resolve_slot(
    const uint32_t* __restrict__ table,
    const uint32_t* __restrict__ writable,
    int32_t kv_pos,
    int32_t page,
    int32_t max_pages,
    bool write_this) {
  if (!write_this || kv_pos < 0) {
    return kNoSlot;
  }
  const int32_t pg = kv_pos / page;
  const int32_t off = kv_pos - pg * page;
  if (pg < 0 || pg >= max_pages) {
    return kNoSlot;
  }
  const uint32_t unit = table[pg];
  if (unit == 0u || writable[pg] == 0u) {
    return kNoSlot;
  }
  return static_cast<uint32_t>(static_cast<int64_t>(unit) * page + off);
}

}  // namespace

// Grid: `(rows, 1, 1)`, Block: `(128, 1, 1)` (4 warps).
extern "C" __global__ void __launch_bounds__(128) evoserve_mtp_prepare(
    const uint32_t* __restrict__ ids,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ lengths,
    const uint32_t* __restrict__ queries,
    const uint32_t* __restrict__ tables,
    const uint32_t* __restrict__ writable,
    const uint32_t* __restrict__ chosen,
    const uint32_t* __restrict__ commit,
    const uint32_t* __restrict__ following,
    uint32_t* __restrict__ next_ids,
    uint32_t* __restrict__ entry_slots,
    uint32_t* __restrict__ last_idx,
    uint32_t* __restrict__ chain_offsets,
    uint32_t* __restrict__ chain_queries,
    int32_t* __restrict__ chain_pos,
    uint32_t* __restrict__ chain_lens,
    uint32_t* __restrict__ chain_slots,
    int32_t rows,
    int32_t tokens,
    int32_t max_pages,
    int32_t vocab_cap_i32,
    int32_t page,
    int32_t pos_axes,
    int32_t drafts,
    int32_t is_verify) {
  const uint32_t vocab_cap = static_cast<uint32_t>(vocab_cap_i32);
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Initialize `chain_offsets` before waiting on upstream `Accept` / `all_reduce_argmax`.
  if (tid == 0) {
    chain_offsets[row] = static_cast<uint32_t>(row);
    if (row == rows - 1) {
      chain_offsets[rows] = static_cast<uint32_t>(rows);
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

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

  int32_t last_tok = 0;
  int32_t last_kv = 0;

  if (is_verify != 0) {
    int32_t local_max = 0;
    for (int32_t j = tid; j < count; j += 128) {
      const int32_t pos = start + j;
      const uint32_t c = commit[pos];
      uint32_t comm = chosen[pos];
      if (comm > vocab_cap) {
        comm = vocab_cap;
      }
      const bool stands = (c != 0u);
      const bool write_this = is_real && stands && (j < q);
      const uint32_t slot = resolve_slot(table, row_writable, kv_start + j, page, max_pages, write_this);
      next_ids[pos] = is_real ? comm : 0u;
      entry_slots[pos] = slot;
      if (stands && j > local_max) {
        local_max = j;
      }
    }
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
  } else {
    // The token after the row's span: the one the base states after its last token (a
    // prompt's next token after a chunk that does not end the prompt), else the one the step
    // chose for the row.
    const uint32_t row_next = (count > 0) ? following[start + count - 1] : kNoSlot;
    uint32_t row_after = (row_next != kNoSlot) ? row_next : chosen[row];
    if (row_after > vocab_cap) {
      row_after = vocab_cap;
    }
    for (int32_t j = tid; j < count; j += 128) {
      const int32_t pos = start + j;
      const bool is_last = (j == count - 1);
      uint32_t nxt = is_last ? row_after : ids[pos + 1];
      if (nxt > vocab_cap) {
        nxt = vocab_cap;
      }
      const uint32_t slot = resolve_slot(table, row_writable, kv_start + j, page, max_pages, is_real);
      next_ids[pos] = is_real ? nxt : 0u;
      entry_slots[pos] = slot;
    }
    if (tid == 0) {
      last_tok = is_real ? (end - 1) : 0;
      last_kv = is_real ? (seq_len - 1) : 0;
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
      chain_slots[step_row] = resolve_slot(table, row_writable, kv_pos, page, max_pages, is_real);

      for (int32_t axis = 0; axis < pos_axes; ++axis) {
        const int32_t base = is_real ? positions[static_cast<int64_t>(axis) * tokens + last_tok] : 0;
        const int64_t dst = (static_cast<int64_t>(s) * pos_axes + axis) * rows + row;
        chain_pos[dst] = is_real ? (base + step) : 0;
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

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Grid: `(ceil(rows / 64), 1, 1)`, Block: `(64, 1, 1)` (2 warps).
// Packs `batch_count` (1..4) draft columns starting at `step_base` into `tokens_out` and
// `parents_out` (`[rows, drafts]`).
extern "C" __global__ void __launch_bounds__(64) evoserve_mtp_pack_proposal(
    const uint32_t* __restrict__ d0,
    const uint32_t* __restrict__ d1,
    const uint32_t* __restrict__ d2,
    const uint32_t* __restrict__ d3,
    const uint32_t* __restrict__ chain_queries,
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  const bool active = (chain_queries[r] > 0u);
  const int64_t row_base = static_cast<int64_t>(r) * drafts + step_base;

  for (int32_t i = 0; i < batch_count; ++i) {
    const uint32_t* src = (i == 0) ? d0 : (i == 1) ? d1 : (i == 2) ? d2 : d3;
    uint32_t tok = kNoSlot;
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
