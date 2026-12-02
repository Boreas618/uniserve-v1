// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `lm_head_argmax`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`lm_head_argmax_build.py`), field after field in declaration order with C alignment, and
// appends the error buffer.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_lm_head_argmax_call {
  /// Input hidden states `[rows, hidden]` BF16 (contiguous rows).
  const void* hidden;
  /// Local vocabulary-shard projection weight `[shard_rows, hidden]` BF16.
  const void* weight;
  /// Per-CTA scratch buffer `[256 * rows]` U64 for local GPU reduction.
  void* cta_keys;
  /// Global greedy argmax token IDs `[rows]` U32.
  void* out_tok;
  /// The rank's unicast and multicast addresses of `builtin-kernels/all_reduce_argmax` (unused
  /// when `ranks == 1`).
  void* unicast;
  void* multicast;
  /// The rank's own zero-initialized state memory of `builtin-kernels/all_reduce_argmax`.
  void* local;
  /// The bytes of the buffer's region and of the rank's own memory.
  int64_t region_bytes;
  int64_t local_bytes;
  /// This rank's place among the axis's ranks (`0` when `ranks == 1`).
  int64_t rank;
  int64_t ranks;
  /// Number of input rows (`1..=16`).
  int64_t rows;
  /// Contraction dimension (`hidden`, multiple of 64).
  int64_t hidden_size;
  /// Valid vocabulary rows owned by this rank in `[0, shard_rows]`.
  int64_t valid_cols;
  /// Starting global vocabulary index of this rank's shard.
  int64_t rank_base;
  /// Total vocabulary size (global clamp upper bound).
  int64_t vocab;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_lm_head_argmax_call, hidden) == 0,
              "the package's packing of evoserve_lm_head_argmax_call");
static_assert(offsetof(evoserve_lm_head_argmax_call, local) == 48,
              "the package's packing of evoserve_lm_head_argmax_call");
static_assert(offsetof(evoserve_lm_head_argmax_call, rows) == 88,
              "the package's packing of evoserve_lm_head_argmax_call");
static_assert(offsetof(evoserve_lm_head_argmax_call, vocab) == 120,
              "the package's packing of evoserve_lm_head_argmax_call");
static_assert(offsetof(evoserve_lm_head_argmax_call, error) == 128,
              "the package's packing of evoserve_lm_head_argmax_call");
static_assert(sizeof(evoserve_lm_head_argmax_call) == 640,
              "the package's packing of evoserve_lm_head_argmax_call");
