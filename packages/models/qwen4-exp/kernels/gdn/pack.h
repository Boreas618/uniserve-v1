// SPDX-License-Identifier: Apache-2.0
//
// The call structure of the gated delta + routed experts layer's pack module entry
// (`hlse_launch` of `pack.cu`), which writes one layer's packed weights (`weights.cuh`) from
// the rank's checkpoint shards once, at the model's open.
//
// The package launches the module positionally (`src/gdn.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (`pack_build.py`), field after field in declaration order with C alignment, and appends the
// error buffer. Every input is row-major in the shape `layers::ops::GatedDeltaMoePack` states.

#pragma once

#include <cstddef>
#include <cstdint>

#include "hlse_abi.h"

struct hlse_gdn_pack_call {
  /// Each hyper-connection's down projection with its combine-logit rows under it
  /// `[324][10240]` bf16, its up projection `[10240][320]` bf16 and its norm gain `[10240]` f32.
  const void *attn_down;
  const void *attn_up;
  const void *attn_norm;
  const void *mlp_down;
  const void *mlp_up;
  const void *mlp_norm;
  /// The rank's in-projection rows (q, k, v ‖ z ‖ b ‖ a) `[INPROJ_ROWS][2560]` bf16, convolution
  /// taps `[CONV_DIM][4]` f32, A_log, dt_bias `[VH]` f32, the gated norm's gain `[128]` f32 and the
  /// out projection's columns `[2560][Z_DIM]` bf16 (the module's rank shape, `weights.cuh`).
  const void *in_proj;
  const void *conv;
  const void *a_log;
  const void *dt_bias;
  const void *norm;
  const void *out_proj;
  /// Router, shared expert's gate rows, up rows and the shared expert's gate `[ROUTER_ROWS][2560]`
  /// bf16, and the shared expert's down projection columns `[2560][ED]` bf16.
  const void *router;
  const void *shared_down;
  /// Tensor and activation scales determine the output multipliers at load time.
  const void *up_gate_scale;
  const void *down_scale;
  const void *hidden_scale;
  const void *gated_scale;
  /// The packed weights, `packed_bytes` bytes.
  void *packed;
  int64_t packed_bytes;
  /// NUL-terminated refusal message on a nonzero return.
  char error[HLSE_MESSAGE];
};

static_assert(offsetof(hlse_gdn_pack_call, attn_down) == 0, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, in_proj) == 48, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, router) == 96, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, up_gate_scale) == 112, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, packed) == 144, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, packed_bytes) == 152, "the package's packing of hlse_gdn_pack_call");
static_assert(offsetof(hlse_gdn_pack_call, error) == 160, "the package's packing of hlse_gdn_pack_call");
static_assert(sizeof(hlse_gdn_pack_call) == 672, "the package's packing of hlse_gdn_pack_call");
