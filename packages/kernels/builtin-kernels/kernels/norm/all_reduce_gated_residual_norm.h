// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `all_reduce_gated_residual_norm`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`all_reduce_gated_residual_norm_build.py`), field after field in declaration order with C
// alignment, and appends the error buffer. The assertions at the end hold this declaration to
// that packing.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_all_reduce_gated_residual_norm_call {
  /// `[rows, hidden]` BF16 (`has_shared == 0`) or `[2 * rows, hidden]` BF16 (`[branch; shared]`,
  /// `has_shared != 0`): this rank's partial sum to reduce before the gated residual boundary.
  const void *partial;
  /// `[hidden]` F32: shared expert output norm gain, or `nullptr` when `has_shared == 0`.
  const void *shared_weight;
  /// `[hidden]` F32: post-sublayer norm gain.
  const void *post_weight;
  /// `[hidden]` F32: residual gate logits.
  const void *gate;
  /// `[rows, hidden]` F32: residual stream updated in place.
  void *residual;
  /// `[hidden]` F32: next sublayer input norm gain.
  const void *next_weight;
  /// `[rows, hidden]` BF16: normalized input for the next sublayer.
  void *next;
  /// The rank's unicast and multicast addresses of the module's symmetric buffer.
  void *unicast;
  void *multicast;
  /// The rank's own memory of the buffer, zeroed when it was reserved.
  void *local;
  /// The bytes of the buffer's region and of the rank's own memory.
  int64_t region_bytes;
  int64_t local_bytes;
  /// This rank's place among the axis's ranks.
  int64_t rank;
  int64_t ranks;
  int64_t rows;
  int64_t hidden;
  float eps;
  int64_t has_shared;
  /// Optional `[rows, hidden]` BF16 view (row stride `captured_row_stride` BF16 elements,
  /// `nullptr` when unused): receives `bf16_rn(residual)` after the gated residual update.
  void *captured;
  int64_t captured_row_stride;
  /// Optional 3-ring zero-barrier peer-unicast two-shot buffer (`Fill::Bits16(0x8000)`,
  /// `kBtRegionBytes` = 108 MiB, `kBtLocalBytes` = 256 B); all null/zero when unavailable.
  void *bt_unicast;
  void *bt_multicast;
  void *bt_peers;
  void *bt_local;
  int64_t bt_region_bytes;
  int64_t bt_local_bytes;
  /// Pre-publish mode from an immediately preceding producer kernel:
  ///   0 = none (this kernel publishes `partial` itself),
  ///   1 = Path 1 (Lamport 1-shot) already published into `mc_lamport` when `init_done != 0`,
  ///   2 = Path 2 (BT 2-shot) Stage-1 peer rows already pushed into `bt_peers` (`tok % ranks != rank`).
  int64_t skip_publish;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, partial) == 0,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, local) == 72,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, hidden) == 120,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, eps) == 128,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, has_shared) == 136,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, captured) == 144,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, captured_row_stride) == 152,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, bt_unicast) == 160,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, bt_peers) == 176,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, bt_local_bytes) == 200,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, skip_publish) == 208,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    offsetof(evoserve_all_reduce_gated_residual_norm_call, error) == 216,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
static_assert(
    sizeof(evoserve_all_reduce_gated_residual_norm_call) == 728,
    "the package's packing of evoserve_all_reduce_gated_residual_norm_call");
