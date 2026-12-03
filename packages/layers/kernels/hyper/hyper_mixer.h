// SPDX-License-Identifier: Apache-2.0
//
// Call structure of the fused 1-kernel cooperative PDL `hyper_connection_mixer` module
// (`evoserve_launch`).
//
// `packages/layers/src/nn/hyper.rs` launches the module positionally; the compile base packs
// arguments in declaration order with C alignment per `hyper_mixer_build.py` and appends the
// NUL-terminated error buffer.

#pragma once

#include <cstddef>
#include <cstdint>

#include "evoserve_abi.h"

struct evoserve_hyper_mixer_call {
  /// `[tokens, 4 * 2560]` BF16: step-produced input residual streams.
  const void* streams;
  /// `[4 * 2560]` BF16: zero-centred per-stream RMSNorm gain (`1 + norm_w`).
  const void* norm_w;
  /// `[320, 4 * 2560]` BF16: raw `input_mix_weight_down` matrix (no repacking).
  const void* down_w;
  /// `[4 * 2560, 320]` BF16: raw `input_mix_weight_up` matrix (no repacking).
  const void* up_w;
  /// `[tokens, 4 * 2560]` BF16: scratch buffer for per-stream normalized streams.
  void* norm_buf;
  /// `[tokens, 8, 320]` FP32: split-K scratch buffer (required when `tokens > 4`, may be null for
  /// `tokens <= 4`).
  void* partial_buf;
  /// `[tokens, 320]` BF16: scratch buffer for activated low-rank features.
  void* low_buf;
  /// `[tokens, 2560]` BF16: mixed output `[tokens, H]`.
  void* out;
  /// RMSNorm variance floor (`eps`).
  float eps;
  /// Batch token count (`1 <= tokens <= 128`).
  int64_t tokens;
  /// NUL-terminated refusal message on a nonzero return.
  char error[EVOSERVE_MESSAGE];
};

static_assert(
    offsetof(evoserve_hyper_mixer_call, streams) == 0,
    "the package's packing of evoserve_hyper_mixer_call");
static_assert(
    offsetof(evoserve_hyper_mixer_call, out) == 56,
    "the package's packing of evoserve_hyper_mixer_call");
static_assert(
    offsetof(evoserve_hyper_mixer_call, eps) == 64,
    "the package's packing of evoserve_hyper_mixer_call");
static_assert(
    offsetof(evoserve_hyper_mixer_call, tokens) == 72,
    "the package's packing of evoserve_hyper_mixer_call");
static_assert(
    offsetof(evoserve_hyper_mixer_call, error) == 80,
    "the package's packing of evoserve_hyper_mixer_call");
static_assert(
    sizeof(evoserve_hyper_mixer_call) == 592,
    "the package's packing of evoserve_hyper_mixer_call");
