// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `all_gather_rms_norm`'s module entry (`evoserve_launch`).
//
// Gathers each rank's `[rows, block]` BF16 column shard over NVSwitch multicast directly into
// transposed `[rows, ranks * block]` row-major layout and applies RMSNorm in one PDL kernel,
// sharing `all_reduce_add_rms_norm`'s 24 MiB two-shot symmetric window and barrier state.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_all_gather_rms_norm_call {
  /// `[rows, block]` BF16: this rank's column shard.
  const void* local_in;
  /// `[ranks * block]` BF16: RMSNorm gain weight.
  const void* weight;
  /// `[rows, ranks * block]` BF16: gathered and normalized output.
  void* out;
  /// Unicast and multicast mappings of `builtin-kernels/all_reduce_add_rms_norm`.
  void* unicast;
  void* multicast;
  /// This rank's local sequence/barrier state of `builtin-kernels/all_reduce_add_rms_norm`.
  void* local;
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t rank;
  int64_t ranks;
  int64_t rows;
  int64_t block;
  float eps;
  int64_t centred;
  /// Optional shared 3-ring zero-barrier Lamport buffer (`Fill::Bits16(0x8000)`,
  /// `30 MiB` region = 3 x 10 MiB slots, `256 B` local state); null/zero when unavailable.
  void* lamport_unicast;
  void* lamport_multicast;
  void* lamport_local;
  int64_t lamport_region_bytes;
  int64_t lamport_local_bytes;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, local_in) == 0,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, local) == 40,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, rows) == 80,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, eps) == 96,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, centred) == 104,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, lamport_unicast) == 112,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, lamport_local_bytes) == 144,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    offsetof(evoserve_all_gather_rms_norm_call, error) == 152,
    "the package's packing of evoserve_all_gather_rms_norm_call");
static_assert(
    sizeof(evoserve_all_gather_rms_norm_call) == 664,
    "the package's packing of evoserve_all_gather_rms_norm_call");
