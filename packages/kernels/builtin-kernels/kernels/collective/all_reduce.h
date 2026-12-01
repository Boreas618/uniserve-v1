// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `all_reduce`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`): the compile base packs the launch's
// arguments into this structure by the signature the module's `metadata.json` states
// (`all_reduce_build.py`), field after field in declaration order with C alignment, and appends
// the error buffer.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_all_reduce_call {
  /// In-place buffer `[count]` of `dtype` (`EVOSERVE_DTYPE_BF16` or `EVOSERVE_DTYPE_F32`).
  void *x;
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
  /// Total number of elements in `x`.
  int64_t count;
  /// Element type code (`EVOSERVE_DTYPE_BF16` or `EVOSERVE_DTYPE_F32`).
  int64_t dtype;
  /// Dedicated zero-barrier 3-ring Lamport + peer-unicast BT two-shot buffer
  /// (`Fill::Bits16(0x8000)`, optional: null falls back to barrier paths).
  void *bt_unicast;
  void *bt_multicast;
  void *bt_peers;
  void *bt_local;
  int64_t bt_region_bytes;
  int64_t bt_local_bytes;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(offsetof(evoserve_all_reduce_call, x) == 0, "the package's packing of evoserve_all_reduce_call");
static_assert(offsetof(evoserve_all_reduce_call, local) == 24, "the package's packing of evoserve_all_reduce_call");
static_assert(offsetof(evoserve_all_reduce_call, count) == 64, "the package's packing of evoserve_all_reduce_call");
static_assert(offsetof(evoserve_all_reduce_call, dtype) == 72, "the package's packing of evoserve_all_reduce_call");
static_assert(offsetof(evoserve_all_reduce_call, bt_unicast) == 80, "the package's packing of evoserve_all_reduce_call");
static_assert(offsetof(evoserve_all_reduce_call, error) == 128, "the package's packing of evoserve_all_reduce_call");
static_assert(sizeof(evoserve_all_reduce_call) == 640, "the package's packing of evoserve_all_reduce_call");
