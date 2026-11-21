// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the routed BF16 first product's module entry (`uniserve_launch`).
//
// The package launches the module positionally (`moe.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states (its build
// module), field after field in declaration order with C alignment. The assertions at the end
// hold this declaration to that packing, so a field added on one side and not the other fails
// the module's compilation instead of shifting every field after it.

#pragma once

#include <cstddef>
#include <cstdint>
#include "uniserve_abi.h"

/// One BF16 FC1 launch, as the trtllm-gen batched-GEMM entry reads it, declared to it as
/// `uniserve_gather_gemm_bf16_call` (`gate_up.h`).
struct uniserve_gather_gemm_bf16_call {
  /// `[tokens, hidden]` BF16 activations, token-major.
  const void *hidden;
  /// `[experts, 2·intermediate, hidden]` BF16 weights (`BlockMajorK(64)` + `InterleavedShuffled`).
  const void *weights;
  /// `[tiles]` u32: the expert a tile's rows belong to.
  const int32_t *tile_to_expert;
  /// `[tiles]` u32: the local row limit of that tile.
  const int32_t *tile_to_limit;
  /// `[routes]` u32: the gathered token row of each permuted row.
  const int32_t *permuted_to_token;
  /// `[1]` u32: the number of tiles that have work.
  const int32_t *num_non_exiting_tiles;
  /// `[1]` u32: the permuted rows of the tiles that have work.
  const int32_t *total_padded_tokens;
  /// `[routes, intermediate]` BF16 gated output.
  void *out;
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
  /// Compiled MMA token tile (`tile_tokens`) and column tile (`128`).
  int64_t tile_m;
  int64_t tile_n;
  /// Compiled cluster extents.
  int64_t cluster_m;
  int64_t cluster_n;
  /// Output element type code (`abi::code`).
  int64_t dtype;
  /// NUL-terminated refusal message on nonzero return.
  char error[UNISERVE_MESSAGE];
};

static_assert(sizeof(uniserve_gather_gemm_bf16_call) == 680, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, hidden) == 0, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, weights) == 8, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, tile_to_expert) == 16, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, tile_to_limit) == 24, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, permuted_to_token) == 32, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, num_non_exiting_tiles) == 40, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, total_padded_tokens) == 48, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, out) == 56, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, workspace) == 64, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, workspace_bytes) == 72, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, tokens) == 80, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, routes) == 88, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, hidden_size) == 96, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, intermediate) == 104, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, experts) == 112, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, top) == 120, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, tile_m) == 128, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, tile_n) == 136, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, cluster_m) == 144, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, cluster_n) == 152, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, dtype) == 160, "the package's packing of uniserve_gather_gemm_bf16_call");
static_assert(offsetof(uniserve_gather_gemm_bf16_call, error) == 168, "the package's packing of uniserve_gather_gemm_bf16_call");
