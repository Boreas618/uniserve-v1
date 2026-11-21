// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `conv`'s cuDNN module entry (`uniserve_launch`, `conv.cu`).
//
// The package launches the module positionally (`functional.rs`, `launch_conv`): the compile base
// packs the launch's arguments into this structure by the signature the module's `metadata.json`
// states (`build.py`), field after field in declaration order with C alignment. The assertions at
// the end hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "uniserve_abi.h"

/// The call structure the module's entry receives.
///
/// The spatial extents are passed as three axes, so one structure serves a 1-d and a 3-d
/// convolution and the unused axes are 1, and `transposed` says which pass the library runs.
struct uniserve_conv_call {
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
  /// The entry's message on a nonzero return.
  char error[UNISERVE_MESSAGE];
};

static_assert(sizeof(uniserve_conv_call) == 728, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, out) == 0, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, input) == 8, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, weight) == 16, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, bias) == 24, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, input_shape) == 32, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, weight_shape) == 72, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, out_shape) == 112, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, kernel) == 152, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, stride) == 164, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, padding) == 176, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, dilation) == 188, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, groups) == 200, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, transposed) == 204, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, tf32) == 208, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, channels_last) == 212, "the launch's packing of uniserve_conv_call");
static_assert(offsetof(uniserve_conv_call, error) == 216, "the launch's packing of uniserve_conv_call");
