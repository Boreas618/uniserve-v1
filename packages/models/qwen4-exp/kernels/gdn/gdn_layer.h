// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the gated delta + routed experts layer module's entry (`hlse_launch`
// of `chain.cu`).
//
// The package launches the module positionally (`src/gdn.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (`chain_build.py`), field after field in declaration order with C alignment, and appends the
// error buffer. Unused pointer slots for partial launches (`part` 1, 2 or 3) are passed as null
// (`0`).
//
// A step is `requests` requests of `span` consecutive tokens each (`tokens = requests * span`,
// `span` 1 for a decode, 1 + drafts for a verification). A request's recurrent state is two fields
// of the layer's overwritten context, each lent as a view of the device arena and byte offsets of
// the request's pages in it (`hlse::context::Field`): the convolution window (the last 3
// inputs of the rank's CONV_DIM channels, bf16) and the rule's matrices (the rank's VH heads of
// [value 128][key 128], f32; `weights.cuh`). A request reads its live page (`*_pages`, or a zero state when it starts at position 0 or
// names no page), writes the state after each token to its token page when the step keeps one
// (`per_token`, a verification), the state at position `checkpoints[r]` to its checkpoint page,
// and the state after its last token to its live page.

#pragma once

#include <cstddef>
#include <cstdint>

#include "hlse_abi.h"

struct hlse_gdn_layer_call {
  /// The residual streams `[tokens][4 * 2560]` bf16, and the pending block's output
  /// `[tokens][2560]` and combine logits `[tokens][4]`, both bf16.
  const void *streams;
  const void *output;
  const void *logits;
  /// The layer's packed weights (`weights.cuh`), `weight_bytes` bytes.
  const void *weights;
  /// Routed experts share the same packed value and block-scale tiles with prefill.
  const void *up_gate;
  const void *up_gate_scales;
  const void *down;
  const void *down_scales;
  /// The snapshot handoff scratch (`common.cuh`'s `kS`), `snap_scratch_bytes` bytes: written by
  /// `part == 1` (`inproj`, `k_gdn`), read and claimed by `part == 2` (`k_snap`), untouched by
  /// `part == 3` (`tail`) so parts 2 and 3 run concurrently with disjoint tensor borrows.
  void *snap_scratch;
  /// The window and matrices fields' views of the arena.
  void *window;
  void *matrices;
  /// `[requests]` int64 byte offsets of each request's live, checkpoint pages of each field, and
  /// `[tokens]` of the page after each token (read when `per_token`); negative names no page.
  const void *window_pages;
  const void *window_checkpoint_pages;
  const void *window_token_pages;
  const void *matrix_pages;
  const void *matrix_checkpoint_pages;
  const void *matrix_token_pages;
  /// `[requests]` u32: the tokens each request has seen with this step's, the tokens it advances
  /// by, and the position it keeps a checkpoint at (0 for none).
  const void *lengths;
  const void *queries;
  const void *checkpoints;
  /// The layer's symmetric buffer on the tensor axis of `ranks` ranks (the module's RANKS): this
  /// rank's memory, the multicast range, every rank's memory (rank r's at r * region_bytes), and
  /// this rank's own memory.
  void *unicast;
  void *multicast;
  void *peers;
  void *local;
  /// The call's scratch, `scratch_bytes` bytes.
  void *scratch;
  /// The streams with the pending output folded in, the block's output and its combine logits.
  void *streams_out;
  void *output_out;
  void *logits_out;
  int64_t weight_bytes;
  int64_t snap_scratch_bytes;
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t scratch_bytes;
  int64_t rank;
  int64_t ranks;
  int64_t tokens;
  int64_t requests;
  int64_t span;
  int64_t per_token;
  /// The device's multiprocessors, which the kernels' grids cover.
  int64_t multiprocessors;
  /// Which of the chain's launches to issue (`chain.cu`): 0 the whole layer, 1 the stages up to the
  /// routed block's combine, 2 the state writes (beside part 3), 3 the routed block.
  int64_t part;
  /// NUL-terminated refusal message on a nonzero return.
  char error[HLSE_MESSAGE];
};

static_assert(offsetof(hlse_gdn_layer_call, streams) == 0, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, snap_scratch) == 64, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, lengths) == 136, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, unicast) == 160, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, scratch) == 192, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, weight_bytes) == 224, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, part) == 320, "the package's packing of hlse_gdn_layer_call");
static_assert(offsetof(hlse_gdn_layer_call, error) == 328, "the package's packing of hlse_gdn_layer_call");
static_assert(sizeof(hlse_gdn_layer_call) == 840, "the package's packing of hlse_gdn_layer_call");
