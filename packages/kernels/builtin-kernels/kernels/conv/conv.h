// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `conv`'s cuDNN module entry (`hlse_launch`, `conv.cu`).
//
// The package launches the module positionally (`functional/media.rs`, `launch_conv`): the compile base
// packs the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`build.py`), field after field in declaration order with C alignment. The assertions at
// the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "hlse_abi.h"

/// The call structure the module's entry receives.
///
/// The spatial extents are passed as three axes, so one structure serves a 1-d and a 3-d
/// convolution and the unused axes are 1, and `transposed` says which pass the library runs.
struct hlse_conv_call {
  void *out;
  const void *input;
  const void *weight;
  /// Null when the operation has no bias.
  const void *bias;
  /// `[n, c, d, h, w]` of the input; `c` is the input's channel count.
  int64_t input_shape[5];
  /// `[k, c/groups, t, h, w]` of the filter.
  int64_t weight_shape[5];
  /// `[n, k, d, h, w]` of the output.
  int64_t out_shape[5];
  int32_t kernel[3];
  int32_t stride[3];
  int32_t padding[3];
  int32_t dilation[3];
  int32_t groups;
  /// 0 for a plain convolution, 1 for a transposed one.
  int32_t transposed;
  /// 1 when the library may use TF32 for an FP32 convolution. With 0 the module uses only an
  /// engine that does not narrow its inputs; a convolution whose inputs are not FP32 may not
  /// set it, and is refused if it does.
  int32_t tf32;
  /// 0 for channels-first activations (NCDHW), 1 for channels-last (NDHWC). The shapes stay
  /// logical `[n, c, d, h, w]` either way: only the strides the entry derives for the input and
  /// the output change, and the filter stays packed.
  int32_t channels_last;
  /// `[workspace_bytes]` bytes of device scratch the cuDNN engine works in, the caller's: a
  /// temporary of the forward that launches the call, 16-byte aligned; null when the engine needs
  /// none. The plan entry (`hlse_plan`) states the bytes the shape's engine needs in the plan's
  /// `workspace_bytes`, and reads neither field.
  void *workspace;
  /// The bytes of `workspace`. The launch entry refuses a call whose engine needs more, naming the
  /// bytes it needs; the engine is chosen by its numerics alone, never by this size.
  int64_t workspace_bytes;
  /// A staged call's FP32 copy of the input, `input_shape`'s elements in the input's order: the
  /// caller's scratch when the call is staged (a bias and an output narrower than FP32) and the
  /// input is narrower than FP32, null otherwise.
  float *wide_input;
  /// A staged call's FP32 copy of the filter, `weight_shape`'s elements: the caller's scratch when
  /// the call is staged and the filter is narrower than FP32, null otherwise.
  float *wide_weight;
  /// A staged call's FP32 sum, `out_shape`'s elements in the output's order, which the bias
  /// kernel rounds into the output: the caller's scratch when the call is staged, null otherwise.
  float *sum;
  /// The entry's message on a nonzero return.
  char error[HLSE_MESSAGE];
};

static_assert(sizeof(hlse_conv_call) == 768, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, out) == 0, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, input) == 8, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, weight) == 16, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, bias) == 24, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, input_shape) == 32, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, weight_shape) == 72, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, out_shape) == 112, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, kernel) == 152, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, stride) == 164, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, padding) == 176, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, dilation) == 188, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, groups) == 200, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, transposed) == 204, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, tf32) == 208, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, channels_last) == 212, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, workspace) == 216, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, workspace_bytes) == 224, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, wide_input) == 232, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, wide_weight) == 240, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, sum) == 248, "the launch's packing of hlse_conv_call");
static_assert(offsetof(hlse_conv_call, error) == 256, "the launch's packing of hlse_conv_call");
