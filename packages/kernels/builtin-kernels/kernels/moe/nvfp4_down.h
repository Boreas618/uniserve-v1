// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the routed NVFP4 second product's module entry (`evoserve_launch`).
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

/// One NVFP4 second-product launch, as the trtllm-gen batched-GEMM entry reads it, declared to it
/// as `evoserve_route_gemm_nvfp4_call` (`nvfp4_down.h`).
struct evoserve_route_gemm_nvfp4_call {
  /// `[routes, intermediate / 2]` U8: the gated rows' E2M1 codes the first product wrote.
  const void *hidden;
  /// Their E4M3 block scales, in the layout of the module's token tile.
  const void *hidden_scale;
  /// `[experts, hidden, intermediate / 2]` U8: the stack's codes, rows shuffled.
  const void *weights;
  /// The stack's E4M3 block scales, rows shuffled and in 128x4 tiles.
  const void *weight_scales;
  /// `[experts]` F32: each expert's alpha, `gated_scale · down scale`.
  const float *alpha;
  /// `[tiles]` u32: the expert a tile's rows belong to.
  const int32_t *tile_to_expert;
  /// `[tiles]` u32: the permuted row a tile's live rows end at.
  const int32_t *tile_to_limit;
  /// `[1]` u32: the tiles that hold routes.
  const int32_t *num_non_exiting_tiles;
  /// `[1]` u32: the permuted rows of the tiles that hold routes.
  const int32_t *total_padded_tokens;
  /// `[routes, hidden]` BF16: each route's product, unweighted.
  void *out;
  /// Scratch workspace buffer.
  void *workspace;
  /// Bytes of `workspace`.
  int64_t workspace_bytes;
  /// Token rows whose routes were sorted.
  int64_t tokens;
  /// Padded permuted route count.
  int64_t routes;
  /// Output width.
  int64_t hidden_size;
  /// Contraction length.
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
  /// The element type of `out` (`abi::code`): `bf16`.
  int64_t dtype;
  /// NUL-terminated refusal message on nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(evoserve_route_gemm_nvfp4_call) == 696, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, hidden) == 0, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, hidden_scale) == 8, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, weights) == 16, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, weight_scales) == 24, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, alpha) == 32, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, tile_to_expert) == 40, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, tile_to_limit) == 48, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, num_non_exiting_tiles) == 56, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, total_padded_tokens) == 64, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, out) == 72, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, workspace) == 80, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, workspace_bytes) == 88, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, tokens) == 96, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, routes) == 104, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, hidden_size) == 112, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, intermediate) == 120, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, experts) == 128, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, top) == 136, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, tile_m) == 144, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, tile_n) == 152, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, cluster_m) == 160, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, cluster_n) == 168, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, dtype) == 176, "the package's packing of evoserve_route_gemm_nvfp4_call");
static_assert(offsetof(evoserve_route_gemm_nvfp4_call, error) == 184, "the package's packing of evoserve_route_gemm_nvfp4_call");
