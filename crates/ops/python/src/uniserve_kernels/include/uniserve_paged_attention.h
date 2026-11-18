// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `paged_attention`'s trtllm-gen kernel, and the phases it numbers, generated
// by cbindgen from `crates/kernels/src/attention/paged.rs`: do not edit.
//
// The assertions at the end state the size and every field offset of each structure as Rust lays it
// out.
//
// `cargo test -p kernels` compares this file with the generator's output, and this command writes
// it:
//
//   UPDATE_EXPECT=1 cargo test -p kernels headers

#pragma once

#include <cstddef>
#include <cstdint>
#include "uniserve_abi.h"

/// The phase of a call, as [`Call`] numbers it (`uniserve_phase` in
/// `uniserve_paged_attention.h`).
enum uniserve_phase : int32_t {
  /// Packed query rows with `cum_seq_lens_q` offsets.
  UNISERVE_PHASE_PREFILL = 0,
  /// One query row per sequence, aligned to the end of its keys.
  UNISERVE_PHASE_DECODE = 1,
};

/// The call structure trtllm-gen's entry receives, declared to it as
/// `uniserve_paged_attention_call` (`uniserve_paged_attention.h`, generated with its layout
/// asserted: `crate::headers`).
///
/// The entry caches what it derives from these fields per (device, element types) — the SM count,
/// the loaded cubins, the runner — so nothing here is a device property.
struct uniserve_paged_attention_call {
  /// `[tokens, q_heads, head_dim]`.
  void *out;
  /// `[tokens, q_heads, head_dim]`.
  const void *query;
  /// `[pages, page_size, kv_heads, head_dim]`.
  const void *key;
  /// `[pages, page_size, kv_heads, head_dim]`.
  const void *value;
  /// `[pages, 1, 1, 1]` f32 key scales; null for an unquantized cache.
  const void *key_scale;
  /// `[pages, 1, 1, 1]` f32 value scales; null for an unquantized cache.
  const void *value_scale;
  /// The kernel's transient workspace.
  void *workspace;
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
  /// Longest row's query count in this call; 1 at decode.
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
  /// Inclusive history window; -1 for none.
  int64_t window_left;
  /// 1 when the causal mask applies.
  int64_t causal;
  /// Bytes of the workspace.
  int64_t workspace_bytes;
  /// `DType`'s ABI number of the queries.
  int64_t dtype_query;
  /// `DType`'s ABI number of the cached keys and values.
  int64_t dtype_key_value;
  /// `DType`'s ABI number of the output.
  int64_t dtype_output;
  /// The call's [`Phase`], by its number.
  int64_t phase;
  /// The entry's message on a nonzero return.
  char error[UNISERVE_MESSAGE];
};

static_assert(sizeof(uniserve_paged_attention_call) == 784, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, out) == 0, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, query) == 8, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, key) == 16, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, value) == 24, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, key_scale) == 32, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, value_scale) == 40, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, workspace) == 48, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, page_table) == 56, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, seq_lens) == 64, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, cum_seq_lens_q) == 72, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, batch) == 80, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, tokens) == 88, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, max_q_len) == 96, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, max_kv_len) == 104, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, num_pages) == 112, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, page_size) == 120, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, q_heads) == 128, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, kv_heads) == 136, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, head_dim) == 144, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, q_stride_tokens) == 152, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, q_stride_heads) == 160, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, kv_stride_page) == 168, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, kv_stride_tokens) == 176, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, kv_stride_heads) == 184, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, o_stride_tokens) == 192, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, o_stride_heads) == 200, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, scale) == 208, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, window_left) == 216, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, causal) == 224, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, workspace_bytes) == 232, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, dtype_query) == 240, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, dtype_key_value) == 248, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, dtype_output) == 256, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, phase) == 264, "the operator crate's layout of uniserve_paged_attention_call");
static_assert(offsetof(uniserve_paged_attention_call, error) == 272, "the operator crate's layout of uniserve_paged_attention_call");
