// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `nvfp4_gemm`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`quantized.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (`nvfp4/build.py`), field after field in declaration order with C alignment. The assertions at
// the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

/// The call structure passed to `entry.cpp`'s `evoserve_launch`.
struct EvoserveNvfp4GemmCall {
  /// `[rows, k / 2]` packed E2M1 codes of the activation, two a byte, the even element low.
  const void *x_values;
  /// The activation's E4M3 block scales in the 128x4 swizzle, `[rows, k / 16]` padded.
  const void *x_scales;
  /// `[1]` F32: the activation's tensor scale.
  const float *x_scale;
  /// `[n, k / 2]` packed E2M1 codes of the weight.
  const void *values;
  /// The weight's E4M3 block scales in the 128x4 swizzle, `[n, k / 16]` padded.
  const void *scales;
  /// `[1]` F32: the weight's tensor scale.
  const float *scale;
  /// `[n]` in the output's type when the module adds a bias, null otherwise.
  const void *bias;
  /// `[rows, n]` row-major: the product.
  void *out;
  /// Rows of the activation and of the product: any positive count.
  int64_t rows;
  /// Output columns: the module's compiled `n`.
  int64_t n;
  /// The contraction: the module's compiled `k`.
  int64_t k;
  /// The entry's message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(EvoserveNvfp4GemmCall) == 600, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, x_values) == 0, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, x_scales) == 8, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, x_scale) == 16, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, values) == 24, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, scales) == 32, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, scale) == 40, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, bias) == 48, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, out) == 56, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, rows) == 64, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, n) == 72, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, k) == 80, "the package's packing of EvoserveNvfp4GemmCall");
static_assert(offsetof(EvoserveNvfp4GemmCall, error) == 88, "the package's packing of EvoserveNvfp4GemmCall");
