// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `gemm`'s module entry (`uniserve_launch`).
//
// The package launches the module positionally (`core.rs`, `triton.rs`): the compile base packs
// the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`gemm/build.py`), field after field in declaration order with C alignment. The assertions
// at the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "uniserve_abi.h"

/// The call structure passed to `gemm.cpp`'s `uniserve_launch` entry.
struct UniserveGemmCall {
  /// `[m, n]` row-major, the product.
  void *out;
  /// `[m, k]` row-major, the activations.
  const void *input;
  /// The weight in the call's order: `[k, n]` (kxn) or `[n, k]` (nxk).
  const void *weight;
  /// `[n]` when the epilogue adds a bias, null otherwise.
  const void *bias;
  /// `[1]` F32 on the device: the factor that decodes the weight's FP8 codes, null for a 16-bit
  /// or 32-bit weight.
  const float *weight_scale;
  /// `[1]` F32 on the device: the factor that decodes the input's FP8 codes, null for a 16-bit
  /// or 32-bit input.
  const float *input_scale;
  /// Rows of the input and of the product.
  int64_t m;
  /// Columns of the product.
  int64_t n;
  /// The contraction length.
  int64_t k;
  /// Elements between consecutive input rows.
  int64_t input_row_stride;
  /// Elements between consecutive weight rows of the stored order.
  int64_t weight_row_stride;
  /// Elements between consecutive output rows.
  int64_t out_row_stride;
  /// A scalar applied to the product before the epilogue; 1.0 for a plain product.
  float alpha;
  /// The entry's message on a nonzero return.
  char error[UNISERVE_MESSAGE];
};

static_assert(sizeof(UniserveGemmCall) == 616, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, out) == 0, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, input) == 8, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, weight) == 16, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, bias) == 24, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, weight_scale) == 32, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, input_scale) == 40, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, m) == 48, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, n) == 56, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, k) == 64, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, input_row_stride) == 72, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, weight_row_stride) == 80, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, out_row_stride) == 88, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, alpha) == 96, "the package\'s packing of UniserveGemmCall");
static_assert(offsetof(UniserveGemmCall, error) == 100, "the package\'s packing of UniserveGemmCall");
