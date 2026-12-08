// SPDX-License-Identifier: Apache-2.0
//
// The call structure of `frame_moments`'s module entry (`hlse_launch`, `moments.cu`).
//
// The package launches the module positionally (`functional.rs`): the compile base packs the
// launch's arguments into this structure by the signature the module's `metadata.json` states
// (`build.py`), field after field in declaration order with C alignment. The assertions at the end
// hold this declaration to that packing.

#pragma once

#include <cstddef>
#include <cstdint>
#include "hlse_abi.h"

/// The call structure of `frame_moments`' module entry.
struct hlse_frame_moments_call {
  /// The values' address.
  uint64_t values;
  /// Elements between batches.
  int64_t values_batch;
  /// Elements between channels.
  int64_t values_channel;
  /// Elements between frames.
  int64_t values_frame;
  /// Elements between neighbouring pixels of one frame: `1` channel-first, the channel count
  /// channels-last. A frame's reduction is `[channels, pixels]` in PyTorch's folded order in
  /// either layout; only the address of the next pixel changes.
  int64_t values_pixel;
  /// Frames per batch.
  int64_t frames;
  /// Pixels per frame and channel, `height · width`.
  int64_t pixels;
  /// Channels in one group.
  int64_t channels_per_group;
  /// Groups per frame.
  int64_t groups;
  /// The epsilon added to the variance before its reciprocal square root.
  float epsilon;
  /// The mean buffer's address, `[frames, groups]` FP32 of one sample.
  uint64_t mean;
  /// The reciprocal standard deviation buffer's address, the same shape.
  uint64_t rstd;
  /// Samples in the batch.
  int64_t batch;
  /// The entry's NUL-terminated error message.
  char error[HLSE_MESSAGE];
};

static_assert(sizeof(hlse_frame_moments_call) == 616, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, values) == 0, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, values_batch) == 8, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, values_channel) == 16, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, values_frame) == 24, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, values_pixel) == 32, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, frames) == 40, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, pixels) == 48, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, channels_per_group) == 56, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, groups) == 64, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, epsilon) == 72, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, mean) == 80, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, rstd) == 88, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, batch) == 96, "the launch's packing of hlse_frame_moments_call");
static_assert(offsetof(hlse_frame_moments_call, error) == 104, "the launch's packing of hlse_frame_moments_call");
