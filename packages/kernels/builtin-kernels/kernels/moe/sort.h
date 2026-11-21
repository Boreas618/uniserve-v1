// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `moe_sort`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`moe.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states (its build
// module), field after field in declaration order with C alignment. The assertions at the end
// hold this declaration to that packing, so a field added on one side and not the other fails
// the module's compilation instead of shifting every field after it.

#pragma once

#include <cstddef>
#include <cstdint>
#include "evoserve_abi.h"

/// The call structure the module's entry receives, declared to it as `evoserve_moe_sort_call`
/// (`sort.h`).
///
/// The tile and permutation semantics follow TensorRT-LLM's routing pipeline: the outputs are the
/// tile metadata the grouped GEMMs read and the three permutation maps.
struct evoserve_moe_sort_call {
  /// `[tokens, top]` i32 route ids: the router's experts, in the whole vocabulary.
  const int32_t *ids;
  /// `[tokens, top]` route weights in `scales_dtype`, accepted and not read: the sort writes
  /// indices alone.
  const void *scales;
  /// `[max_tiles]`: the expert of a tile.
  int32_t *tile_to_expert;
  /// `[max_tiles]`: the permuted row a tile's live rows end at, counted from the routing's first
  /// permuted row (TensorRT-LLM's `mPtrCtaIdxXyToMnLimit`).
  int32_t *tile_to_limit;
  /// `[tokens, top]`: each route's permuted row, -1 for a route this rank does not hold.
  int32_t *expanded_to_permuted;
  /// `[max_permuted_rows]`: each permuted row's route.
  int32_t *permuted_to_expanded;
  /// `[1]`: the padded permuted rows.
  int32_t *total_padded_tokens;
  /// `[1]`: the tiles that hold live rows.
  int32_t *num_non_exiting_tiles;
  int64_t tokens;
  int64_t top;
  int64_t experts;
  int64_t local_experts;
  int64_t local_offset;
  int64_t tile_tokens;
  int64_t scales_dtype;
  /// The entry's message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
  /// `[1]` the device count of live tokens, or null for all `tokens`.
  const int32_t *live_tokens;
  /// `[max_permuted_rows]`: the token row a permuted row gathers, -1 on a tile's padding
  /// (TensorRT-LLM's `mPtrPermutedIdxToTokenIdx`).
  int32_t *permuted_to_token;
};

static_assert(sizeof(evoserve_moe_sort_call) == 648, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, ids) == 0, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, scales) == 8, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, tile_to_expert) == 16, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, tile_to_limit) == 24, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, expanded_to_permuted) == 32, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, permuted_to_expanded) == 40, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, total_padded_tokens) == 48, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, num_non_exiting_tiles) == 56, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, tokens) == 64, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, top) == 72, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, experts) == 80, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, local_experts) == 88, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, local_offset) == 96, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, tile_tokens) == 104, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, scales_dtype) == 112, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, error) == 120, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, live_tokens) == 632, "the package's packing of evoserve_moe_sort_call");
static_assert(offsetof(evoserve_moe_sort_call, permuted_to_token) == 640, "the package's packing of evoserve_moe_sort_call");
