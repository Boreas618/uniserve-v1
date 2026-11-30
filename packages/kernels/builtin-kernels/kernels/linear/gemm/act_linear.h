// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `act_linear`'s native CUDA + cuBLASLt module (`evoserve_launch`).
//
// Packed positionally by the compile base according to `act_linear_build.py`'s `metadata.json`.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

/// Call structure passed to `act_linear.cu`'s `evoserve_launch` entry: applies `relu(input)^2`
/// into `activated` (`[m, k]` contiguous BF16) and runs the cuBLASLt projection into `out` on the
/// same stream, enabling both direct launch (`ActLinear`) and branch-stream launch
/// (`compute::start`).
struct EvoserveActLinearCall {
  /// `[m, n]` row-major BF16 output.
  void* out;
  /// `[m, k]` row-major pre-activation input (BF16 or F32, strided by `input_row_stride`).
  const void* input;
  /// `[k, n]` (kxn) or `[n, k]` (nxk) BF16 weight.
  const void* weight;
  /// `[m, k]` contiguous BF16 scratch written by the activation kernel and read by cuBLASLt.
  void* activated;
  /// `[workspace_bytes]` bytes of cuBLASLt scratch owned by the launching forward.
  void* workspace;
  /// Rows of `input` and `out`.
  int64_t m;
  /// Columns of `out`.
  int64_t n;
  /// Contraction width (`input` columns).
  int64_t k;
  /// Elements between consecutive rows of `input`.
  int64_t input_row_stride;
  /// Elements between consecutive rows of `weight` in the stored order.
  int64_t weight_row_stride;
  /// Elements between consecutive rows of `out`.
  int64_t out_row_stride;
  /// Byte capacity of `workspace`.
  int64_t workspace_bytes;
  /// Scalar applied to the product; 1.0 for a plain projection.
  float alpha;
  /// Entry error message on nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(EvoserveActLinearCall) == 616,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, out) == 0,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, input) == 8,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, weight) == 16,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, activated) == 24,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, workspace) == 32,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, m) == 40,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, n) == 48,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, k) == 56,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, input_row_stride) == 64,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, weight_row_stride) == 72,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, out_row_stride) == 80,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, workspace_bytes) == 88,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, alpha) == 96,
              "the package's packing of EvoserveActLinearCall");
static_assert(offsetof(EvoserveActLinearCall, error) == 100,
              "the package's packing of EvoserveActLinearCall");
