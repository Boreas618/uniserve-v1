// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `markov_chain`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`speculative.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (`markov_chain_build.py`), field after field in declaration order with C alignment, and
// appends the error buffer.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_markov_chain_call {
  /// The Markov head's embedding `[vocab, 256]` BF16, whole on every rank.
  const void* embed;
  /// The `[rows]` U32 tokens each row's chain follows (the anchors).
  const void* anchors;
  /// This rank's rows of the Markov head, `[>= columns, 256]` BF16.
  const void* head;
  /// This rank's base logits `[rows · depths, stride]` F32, row `r`'s depth `d` at `r · depths + d`.
  const void* base;
  /// The chain's drafts `[rows, depths]` U32.
  void* drafts;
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
  /// Rows (requests), at most 64.
  int64_t rows;
  /// Elements between rows of `base`.
  int64_t stride;
  /// The columns of this rank's shard, which `base` and `head` hold.
  int64_t columns;
  /// The global token of the shard's first column.
  int64_t first;
  /// The chain's depths.
  int64_t depths;
  /// The vocabulary (the embedding's rows).
  int64_t vocab;
  /// Nonzero when each depth's values round to BF16 (`markov_argmax`'s `rounded`).
  int64_t rounded;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_markov_chain_call, local) == 56,
              "the package's packing of evoserve_markov_chain_call");
static_assert(offsetof(evoserve_markov_chain_call, rounded) == 144,
              "the package's packing of evoserve_markov_chain_call");
static_assert(offsetof(evoserve_markov_chain_call, error) == 152,
              "the package's packing of evoserve_markov_chain_call");
