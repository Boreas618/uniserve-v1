// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `dense_attention`'s FP32 module entry (`hlse_launch`, `dense.cu`).
//
// The package launches the module positionally (`functional/attention.rs`,
// `launch_dense_attention`): the compile base packs the launch's arguments into this structure by
// the signature the module's `metadata.json` states (`build.py`), field after field in declaration
// order with C alignment. The assertions at the end hold this declaration to that packing.
//
// The attention fields are those of `hlse_dense_attention_call` (`dense_attention.h`), which the
// FlashAttention-4 module takes; this module also takes the device memory its products work in,
// which the caller allocates at the size the plan entry states, because an entry never allocates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "dense_attention.h"
#include "hlse_abi.h"

/// The call structure the FP32 module's entry receives.
///
/// Every pointer is a device address. `cu_seq_lens_q` and `cu_seq_lens_k` are read on the device
/// only, so the entry never synchronizes the caller's stream.
struct hlse_dense_attention_f32_call {
  /// `[q_tokens, q_heads, head_dim]` output.
  void *out;
  /// `[q_tokens, q_heads, head_dim]` queries.
  const void *query;
  /// `[kv_tokens, kv_heads, head_dim]` keys.
  const void *key;
  /// `[kv_tokens, kv_heads, head_dim]` values.
  const void *value;
  /// `[batch + 1]` i32 query offsets; null for one sequence.
  const int32_t *cu_seq_lens_q;
  /// `[batch + 1]` i32 key offsets; null for one sequence.
  const int32_t *cu_seq_lens_k;
  /// Sequences in the call.
  int64_t batch;
  /// Packed query rows.
  int64_t q_tokens;
  /// Packed key rows.
  int64_t kv_tokens;
  /// Rows of the longest query sequence.
  int64_t max_q_len;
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
  /// Elements between consecutive key rows.
  int64_t kv_stride_tokens;
  /// Elements between consecutive key heads.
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
  /// `DType`'s ABI number of the queries.
  int64_t dtype_query;
  /// `DType`'s ABI number of the keys and values.
  int64_t dtype_key_value;
  /// `DType`'s ABI number of the output.
  int64_t dtype_output;
  /// `[workspace_bytes]` bytes of device scratch the call's products work in, the caller's, 256-byte
  /// aligned, and no part of the result: one query tile's FP32 scores and weights
  /// `[heads, tile_rows, kv_tokens]` from its start, then cuBLASLt's workspace from the next
  /// 256-byte boundary. The module chooses the tile and the products' algorithms, and its plan
  /// entry (`hlse_plan`) states the bytes they take in the plan's `workspace_bytes`.
  void *workspace;
  /// The bytes of `workspace`: at least what the plan entry states for the call, or the launch
  /// entry refuses, naming the bytes it needs.
  int64_t workspace_bytes;
  /// The entry's message on a nonzero return.
  char error[HLSE_MESSAGE];
};

static_assert(sizeof(hlse_dense_attention_f32_call) == 728, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, out) == 0, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, cu_seq_lens_k) == 40, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, batch) == 48, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, scale) == 152, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, window_left) == 160, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, dtype_output) == 192, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, workspace) == 200, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, workspace_bytes) == 208, "the launch's packing of hlse_dense_attention_f32_call");
static_assert(offsetof(hlse_dense_attention_f32_call, error) == 216, "the launch's packing of hlse_dense_attention_f32_call");
