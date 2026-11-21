// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `mxfp8_gemm`'s module entry (`uniserve_launch`).
//
// The package launches the module positionally (`core.rs`, `triton.rs`): the compile base packs
// the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`mxfp8/build.py`), field after field in declaration order with C alignment. The assertions
// at the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "uniserve_abi.h"

/// The call structure passed to `mxfp8_gemm.cu`'s `uniserve_launch` entry (`uniserve_mxfp8_gemm.h`).
struct UniserveMxfp8GemmCall {
  /// `[m, groups * n]` row-major output (BF16 or F32).
  void *out;
  /// `[m, groups * k]` row-major E4M3 activation codes.
  const void *codes;
  /// `[m, groups * k / 32]` row-major U8 UE8M0 activation scales.
  const void *a_scale;
  /// `[groups * n, k]` row-major E4M3 weights.
  const void *weight;
  /// `[groups * (n / w_scale_block_n), k / 32]` row-major U8 UE8M0 weight scales.
  const void *w_scale;
  /// Rows of activations and output.
  int64_t m;
  /// Output columns per group.
  int64_t n;
  /// Contraction width per group (multiple of 32).
  int64_t k;
  /// Independent channel groups (`>= 1`).
  int64_t groups;
  /// Elements between consecutive activation rows.
  int64_t a_row_stride;
  /// Elements between consecutive activation scale rows.
  int64_t a_scale_stride;
  /// Weight rows sharing each weight scale row (`1` for per-row or `32` for 32x32 blocks).
  int64_t w_scale_block_n;
  /// Elements between consecutive output rows.
  int64_t out_row_stride;
  /// Failure message on non-zero return.
  char error[UNISERVE_MESSAGE];
};

static_assert(sizeof(UniserveMxfp8GemmCall) == 616, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, out) == 0, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, codes) == 8, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, a_scale) == 16, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, weight) == 24, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, w_scale) == 32, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, m) == 40, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, n) == 48, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, k) == 56, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, groups) == 64, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, a_row_stride) == 72, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, a_scale_stride) == 80, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, w_scale_block_n) == 88, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, out_row_stride) == 96, "the package\'s packing of UniserveMxfp8GemmCall");
static_assert(offsetof(UniserveMxfp8GemmCall, error) == 104, "the package\'s packing of UniserveMxfp8GemmCall");
