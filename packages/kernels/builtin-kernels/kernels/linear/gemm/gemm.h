// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `gemm`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`, `triton.rs`): the compile base packs
// the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`gemm/build.py`), field after field in declaration order with C alignment. The assertions
// at the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "evoserve_abi.h"

/// The call structure passed to `gemm.cpp`'s `evoserve_launch` entry.
struct EvoserveGemmCall {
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
  /// `[workspace_bytes]` bytes of device scratch the product may use, the caller's (a temporary of
  /// the launching forward), null when it offers none.
  void *workspace;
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
  /// The bytes of `workspace`: the most the algorithm cuBLASLt chooses may use.
  int64_t workspace_bytes;
  /// A scalar applied to the product before the epilogue; 1.0 for a plain product.
  float alpha;
  /// The entry's message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(EvoserveGemmCall) == 632, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, out) == 0, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, input) == 8, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, weight) == 16, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, bias) == 24, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, weight_scale) == 32, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, input_scale) == 40, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, workspace) == 48, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, m) == 56, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, n) == 64, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, k) == 72, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, input_row_stride) == 80, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, weight_row_stride) == 88, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, out_row_stride) == 96, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, workspace_bytes) == 104, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, alpha) == 112, "the package\'s packing of EvoserveGemmCall");
static_assert(offsetof(EvoserveGemmCall, error) == 116, "the package\'s packing of EvoserveGemmCall");
