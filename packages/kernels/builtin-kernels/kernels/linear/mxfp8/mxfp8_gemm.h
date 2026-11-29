// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `mxfp8_gemm`'s module entry (`evoserve_launch`).
//
// The package launches the module positionally (`core.rs`, `triton.rs`): the compile base packs
// the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`mxfp8/build.py`), field after field in declaration order with C alignment. The assertions
// at the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "evoserve_abi.h"

/// The call structure passed to `mxfp8_gemm.cu`'s `evoserve_launch` entry (`evoserve_mxfp8_gemm.h`).
struct EvoserveMxfp8GemmCall {
  /// `[m, groups * n]` row-major output (BF16 or F32).
  void *out;
  /// `[m, groups * k]` row-major E4M3 activation codes.
  const void *codes;
  /// Either `[m, groups * k / 32]` row-major U8 UE8M0 activation scales (`a_scale_stride > 0`)
  /// or pre-swizzled 1D `[groups * ceil128(m) * ceil4(k / 32)]` 128x4 scales (`a_scale_stride == 0`).
  const void *a_scale;
  /// `[groups * n, k]` row-major E4M3 weights.
  const void *weight;
  /// Either `[groups * (n / w_scale_block_n), k / 32]` row-major U8 UE8M0 weight scales
  /// (`w_scale_block_n > 0`) or 1D `[groups * ceil128(n) * ceil4(k / 32)]` scales already one row
  /// per weight row in the 128x4 layout, as the load arranged them (`w_scale_block_n == 0`).
  const void *w_scale;
  /// `groups * m_pad * k_sf_pad` bytes of scratch (`m_pad` = `m` rounded up to 128, `k_sf_pad` =
  /// `k / 32` rounded up to 4), the caller's: the activation scales in cuBLASLt's 128x4
  /// `VEC32_UE8M0` layout, which every call writes before its products read them; unused when
  /// `a_scale` arrives pre-swizzled (`a_scale_stride == 0`).
  void *swizzled_a_scale;
  /// `groups * n_pad * k_sf_pad` bytes of scratch (`n_pad` = `n` rounded up to 128), the
  /// caller's: the weight scales, one row per weight row, in the same layout; unused when
  /// `w_scale` arrives in it (`w_scale_block_n == 0`).
  void *swizzled_w_scale;
  /// `[workspace_bytes]` bytes of scratch the products may use, the caller's; null when it offers
  /// none.
  void *workspace;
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
  /// Weight rows sharing each weight scale row (`1` for per-row or `32` for 32x32 blocks), or
  /// `0` for weight scales already in cuBLASLt's layout.
  int64_t w_scale_block_n;
  /// Elements between consecutive output rows.
  int64_t out_row_stride;
  /// The bytes of `workspace`: the most the algorithm cuBLASLt chooses may use.
  int64_t workspace_bytes;
  /// Failure message on non-zero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(sizeof(EvoserveMxfp8GemmCall) == 648, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, out) == 0, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, codes) == 8, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, a_scale) == 16, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, weight) == 24, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, w_scale) == 32, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, swizzled_a_scale) == 40, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, swizzled_w_scale) == 48, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, workspace) == 56, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, m) == 64, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, n) == 72, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, k) == 80, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, groups) == 88, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, a_row_stride) == 96, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, a_scale_stride) == 104, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, w_scale_block_n) == 112, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, out_row_stride) == 120, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, workspace_bytes) == 128, "the package\'s packing of EvoserveMxfp8GemmCall");
static_assert(offsetof(EvoserveMxfp8GemmCall, error) == 136, "the package\'s packing of EvoserveMxfp8GemmCall");
