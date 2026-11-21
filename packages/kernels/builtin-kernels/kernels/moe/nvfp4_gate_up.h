// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the routed NVFP4 first product's module entry (`evoserve_launch`).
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

/// One NVFP4 first-product launch, as the trtllm-gen batched-GEMM entry reads it, declared to it
/// as `evoserve_gather_gemm_nvfp4_call` (`nvfp4_gate_up.h`).
///
/// Every operand is an NVFP4 encoding of unit tensor scale: the product's alphas carry the
/// tensor scales, and the gated rows are written encoded for the second product.
struct evoserve_gather_gemm_nvfp4_call {
  /// `[tokens, hidden / 2]` U8: the tokens' E2M1 codes, two a byte, token-major (the product
  /// gathers each permuted row's token itself).
  const void *hidden;
  /// `[tokens, hidden / 16]` U8: the tokens' E4M3 block scales, row-major.
  const void *hidden_scale;
  /// `[experts, 2 · intermediate, hidden / 2]` U8: the stack's codes, rows shuffled (gated).
  const void *weights;
  /// The stack's E4M3 block scales, rows shuffled (gated) and in 128x4 tiles.
  const void *weight_scales;
  /// `[experts]` F32: each expert's up rows' alpha, `hidden_scale · up scale / gated_scale`.
  const float *up_alpha;
  /// `[experts]` F32: each expert's gate rows' alpha, `hidden_scale · gate scale`.
  const float *gate_alpha;
  /// `[tiles]` u32: the expert a tile's rows belong to.
  const int32_t *tile_to_expert;
  /// `[tiles]` u32: the permuted row a tile's live rows end at.
  const int32_t *tile_to_limit;
  /// `[routes]` u32: the token row each permuted row gathers.
  const int32_t *permuted_to_token;
  /// `[1]` u32: the tiles that hold routes.
  const int32_t *num_non_exiting_tiles;
  /// `[1]` u32: the permuted rows of the tiles that hold routes.
  const int32_t *total_padded_tokens;
  /// `[routes, intermediate / 2]` U8: the gated rows' E2M1 codes.
  void *out;
  /// The gated rows' E4M3 block scales, in the layout the tile's second product reads.
  void *out_scale;
  /// Scratch workspace buffer.
  void *workspace;
  /// Bytes of `workspace`.
  int64_t workspace_bytes;
  /// Rows of the activations: token count.
  int64_t tokens;
  /// Rows of the gated product: padded permuted route count.
  int64_t routes;
  /// Contraction length.
  int64_t hidden_size;
  /// One half of the gated expert width.
  int64_t intermediate;
  /// Experts the weight stack holds.
  int64_t experts;
  /// Routes per token.
  int64_t top;
  /// Compiled MMA token tile and column tile (`128`).
  int64_t tile_m;
  int64_t tile_n;
  /// Compiled cluster extents.
  int64_t cluster_m;
  int64_t cluster_n;
  /// The element type of `out` (`abi::code`): the bytes of the codes, `u8`.
  int64_t dtype;
  /// NUL-terminated refusal message on nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(evoserve_gather_gemm_nvfp4_call) == 720, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, hidden) == 0, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, hidden_scale) == 8, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, weights) == 16, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, weight_scales) == 24, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, up_alpha) == 32, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, gate_alpha) == 40, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, tile_to_expert) == 48, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, tile_to_limit) == 56, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, permuted_to_token) == 64, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, num_non_exiting_tiles) == 72, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, total_padded_tokens) == 80, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, out) == 88, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, out_scale) == 96, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, workspace) == 104, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, workspace_bytes) == 112, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, tokens) == 120, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, routes) == 128, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, hidden_size) == 136, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, intermediate) == 144, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, experts) == 152, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, top) == 160, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, tile_m) == 168, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, tile_n) == 176, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, cluster_m) == 184, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, cluster_n) == 192, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, dtype) == 200, "the package's packing of evoserve_gather_gemm_nvfp4_call");
static_assert(offsetof(evoserve_gather_gemm_nvfp4_call, error) == 208, "the package's packing of evoserve_gather_gemm_nvfp4_call");
