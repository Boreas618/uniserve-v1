// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the routed MXFP4 first product's module entry (`evoserve_launch`).
//
// The package launches the module positionally (`quantized_moe.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (its build module), field after field in declaration order with C alignment. The assertions at
// the end hold this declaration to that packing, so a field added on one side and not the other
// fails the module's compilation instead of shifting every field after it.

#pragma once

#include <cstddef>
#include <cstdint>
#include "evoserve_abi.h"

/// One MXFP4 first-product launch, as the trtllm-gen batched-GEMM entry reads it: MXFP8 activations, MXFP4 weights, MXFP8 output.
struct evoserve_gather_gemm_mxfp4_call {
  /// `[tokens, hidden]` U8: the tokens' E4M3 codes (the product gathers each permuted row's token itself).
  const void * hidden;
  /// `[tokens, hidden / 32]` U8: the tokens' UE8M0 block scales, row-major.
  const void * hidden_scale;
  /// `[experts, rows, hidden / 2]` U8: the stack's E2M1 codes, rows shuffled.
  const void * weights;
  /// The stack's UE8M0 block scales, rows shuffled and in 128x4 tiles.
  const void * weight_scales;
  /// `[tiles]` i32: the expert a tile's rows belong to.
  const int32_t * tile_to_expert;
  /// `[tiles]` i32: the permuted row a tile's live rows end at.
  const int32_t * tile_to_limit;
  /// `[routes]` i32: the token row each permuted row gathers.
  const int32_t * permuted_to_token;
  /// `[1]` i32: the tiles that hold routes.
  const int32_t * num_non_exiting_tiles;
  /// `[1]` i32: the permuted rows of the tiles that hold routes.
  const int32_t * total_padded_tokens;
  /// `[routes, intermediate]` U8: the activated rows' E4M3 codes.
  void * out;
  /// The activated rows' UE8M0 block scales, in the layout the tile's second product reads.
  void * out_scale;
  /// Scratch workspace buffer.
  void * workspace;
  /// Bytes of `workspace`.
  int64_t workspace_bytes;
  /// Rows of the activations: token count.
  int64_t tokens;
  /// Rows of the product: padded permuted route count.
  int64_t routes;
  /// The model's hidden width.
  int64_t hidden_size;
  /// The expert width: the first product's output rows of a non-gated activation, one half of them of a gated one.
  int64_t intermediate;
  /// Experts the weight stack holds.
  int64_t experts;
  /// Routes per token.
  int64_t top;
  /// Compiled MMA token tile.
  int64_t tile_m;
  /// Compiled MMA column tile (`128`).
  int64_t tile_n;
  /// Compiled cluster rows.
  int64_t cluster_m;
  /// Compiled cluster columns.
  int64_t cluster_n;
  /// The element type of `out` (`abi::code`): the bytes of the codes, `u8`.
  int64_t dtype;
  /// NUL-terminated refusal message on nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(evoserve_gather_gemm_mxfp4_call) == 704, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, hidden) == 0, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, hidden_scale) == 8, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, weights) == 16, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, weight_scales) == 24, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, tile_to_expert) == 32, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, tile_to_limit) == 40, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, permuted_to_token) == 48, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, num_non_exiting_tiles) == 56, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, total_padded_tokens) == 64, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, out) == 72, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, out_scale) == 80, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, workspace) == 88, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, workspace_bytes) == 96, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, tokens) == 104, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, routes) == 112, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, hidden_size) == 120, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, intermediate) == 128, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, experts) == 136, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, top) == 144, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, tile_m) == 152, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, tile_n) == 160, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, cluster_m) == 168, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, cluster_n) == 176, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, dtype) == 184, "the package's packing of evoserve_gather_gemm_mxfp4_call");
static_assert(offsetof(evoserve_gather_gemm_mxfp4_call, error) == 192, "the package's packing of evoserve_gather_gemm_mxfp4_call");
