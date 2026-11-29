// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `all_reduce_argmax`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`all_reduce_argmax_build.py`), field after field in declaration order with C alignment, and
// appends the error buffer.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_all_reduce_argmax_call {
  /// Local logit shard `[rows, shard_stride]` of `dtype` (`BF16`, `F16`, or `F32`).
  const void* local_logits;
  /// Global greedy argmax token IDs `[rows]` U32.
  void* out_tok;
  /// The rank's unicast and multicast addresses of the module's symmetric buffer.
  void* unicast;
  void* multicast;
  /// The rank's own memory of the buffer, zeroed when it was reserved.
  void* local;
  /// The bytes of the buffer's region and of the rank's own memory.
  int64_t region_bytes;
  int64_t local_bytes;
  /// This rank's place among the axis's ranks.
  int64_t rank;
  int64_t ranks;
  /// Number of rows to reduce.
  int64_t rows;
  /// Leading stride (elements) between rows of `local_logits`.
  int64_t shard_stride;
  /// Valid columns owned by this rank in `[0, shard_stride]`.
  int64_t valid_cols;
  /// Starting global vocabulary index of this rank's shard.
  int64_t rank_base;
  /// Total vocabulary size (global clamp upper bound).
  int64_t vocab;
  /// Element type code (`EVOSERVE_DTYPE_BF16`, `EVOSERVE_DTYPE_F16`, or `EVOSERVE_DTYPE_F32`).
  int64_t dtype;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_all_reduce_argmax_call, local_logits) == 0,
              "the package's packing of evoserve_all_reduce_argmax_call");
static_assert(offsetof(evoserve_all_reduce_argmax_call, local) == 32,
              "the package's packing of evoserve_all_reduce_argmax_call");
static_assert(offsetof(evoserve_all_reduce_argmax_call, rows) == 72,
              "the package's packing of evoserve_all_reduce_argmax_call");
static_assert(offsetof(evoserve_all_reduce_argmax_call, dtype) == 112,
              "the package's packing of evoserve_all_reduce_argmax_call");
static_assert(offsetof(evoserve_all_reduce_argmax_call, error) == 120,
              "the package's packing of evoserve_all_reduce_argmax_call");
static_assert(sizeof(evoserve_all_reduce_argmax_call) == 632,
              "the package's packing of evoserve_all_reduce_argmax_call");
