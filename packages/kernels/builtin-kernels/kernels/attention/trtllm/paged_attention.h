// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `paged_attention`'s trtllm-gen module, and the phases it numbers.
//
// The package launches the module positionally (`attention.rs`, `launch_trtllm`): the compile
// base packs the launch's arguments into this structure by the `signature` the module's
// `metadata.json` states (`build.py`), field after field in declaration order with C alignment,
// and appends the `HLSE_MESSAGE`-byte error buffer. The assertions at the end hold this
// declaration to that packing, so a field added on one side and not the other fails the
// module's compilation instead of shifting every field after it.

#pragma once

#include <cstddef>
#include <cstdint>

#include "hlse_abi.h"

/// The phase of a call, as `hlse_paged_attention_call::phase` numbers it.
enum hlse_phase : int32_t {
  /// Packed query rows with `cum_seq_lens_q` offsets: trtllm-gen's context kernels.
  HLSE_PHASE_PREFILL = 0,
  /// `max_q_len` query rows per sequence, aligned to the end of its keys: the generation
  /// kernels.
  HLSE_PHASE_DECODE = 1,
};

/// One call of the module's entry, `hlse_launch`.
///
/// The entry caches what it derives from these fields per (device, element types) — the SM
/// count, the loaded cubins, the runner — so nothing here is a device property.
struct hlse_paged_attention_call {
  /// `[tokens, q_heads, head_dim]`.
  void *out;
  /// `[tokens, q_heads, head_dim]`.
  const void *query;
  /// `[pages, page_size, kv_heads, head_dim]`.
  const void *key;
  /// `[pages, page_size, kv_heads, head_dim]`.
  const void *value;
  /// Per-page f32 key scales; null for an unquantized cache.
  const void *key_scale;
  /// Per-page f32 value scales; null for an unquantized cache.
  const void *value_scale;
  /// The kernel's transient workspace: the split-KV scratch, a forward's temporary.
  void *workspace;
  /// The multi-CTA KV counters, which every launch finds zero and leaves zero: device state the
  /// runner computing the call holds zeroed for as long as it lives (`compute::state`).
  void *state;
  /// `[batch, max_pages]` i32.
  const int32_t *page_table;
  /// `[batch]` i32.
  const int32_t *seq_lens;
  /// `[batch + 1]` i32; null at decode.
  const int32_t *cum_seq_lens_q;
  /// Rows of the page table.
  int64_t batch;
  /// Query rows.
  int64_t tokens;
  /// Longest row's query count in this call; the uniform count of a decode.
  int64_t max_q_len;
  /// Page table width times page size: the longest possible key count.
  int64_t max_kv_len;
  /// Pages the pool holds.
  int64_t num_pages;
  /// Tokens per page.
  int64_t page_size;
  /// Query heads.
  int64_t q_heads;
  /// Key/value heads.
  int64_t kv_heads;
  /// Elements per head.
  int64_t head_dim;
  /// Elements between consecutive query rows.
  int64_t q_stride_tokens;
  /// Elements between consecutive query heads.
  int64_t q_stride_heads;
  /// Elements between consecutive pages.
  int64_t kv_stride_page;
  /// Elements between consecutive tokens inside a page.
  int64_t kv_stride_tokens;
  /// Elements between consecutive key/value heads.
  int64_t kv_stride_heads;
  /// Elements between consecutive output rows.
  int64_t o_stride_tokens;
  /// Elements between consecutive output heads.
  int64_t o_stride_heads;
  /// The softmax scale.
  double scale;
  /// A sliding window's left reach, the keys before a query's own it sees (`window - 1`); -1
  /// for none.
  int64_t window_left;
  /// 1 when the causal mask applies.
  int64_t causal;
  /// Bytes of the workspace.
  int64_t workspace_bytes;
  /// Bytes of the state.
  int64_t state_bytes;
  /// `hlse_dtype` of the queries.
  int64_t dtype_query;
  /// `hlse_dtype` of the cached keys and values.
  int64_t dtype_key_value;
  /// `hlse_dtype` of the output.
  int64_t dtype_output;
  /// The call's `hlse_phase`.
  int64_t phase;
  /// The entry's message on a nonzero return.
  char error[HLSE_MESSAGE];
};

static_assert(sizeof(hlse_paged_attention_call) == 800, "the packed layout of hlse_paged_attention_call");
static_assert(offsetof(hlse_paged_attention_call, batch) == 88, "the packed layout of hlse_paged_attention_call");
static_assert(offsetof(hlse_paged_attention_call, scale) == 216, "the packed layout of hlse_paged_attention_call");
static_assert(offsetof(hlse_paged_attention_call, state_bytes) == 248, "the packed layout of hlse_paged_attention_call");
static_assert(offsetof(hlse_paged_attention_call, phase) == 280, "the packed layout of hlse_paged_attention_call");
static_assert(offsetof(hlse_paged_attention_call, error) == 288, "the packed layout of hlse_paged_attention_call");
