// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `all_reduce_add_rms_norm`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`all_reduce_add_rms_norm_build.py`), field after field in declaration order with C
// alignment, and appends the error buffer. The assertions at the end hold this declaration to
// that packing.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_all_reduce_add_rms_norm_call {
  /// `[rows, hidden]` BF16: this rank's addend of the sum.
  const void *x;
  /// `[rows, hidden]` BF16: the residual stream, which gains the sum.
  void *residual;
  /// `[hidden]` BF16: the norm's gain.
  const void *weight;
  /// `[rows, hidden]` BF16: the normalized stream.
  void *out;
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
  int64_t centred;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, x) == 0, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, local) == 48, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, hidden) == 96, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, eps) == 104, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, centred) == 112, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(offsetof(evoserve_all_reduce_add_rms_norm_call, error) == 120, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
static_assert(sizeof(evoserve_all_reduce_add_rms_norm_call) == 632, "the package's packing of evoserve_all_reduce_add_rms_norm_call");
