// SPDX-License-Identifier: Apache-2.0
//
// The routed experts' NVFP4 products (`fp4_smalln.cu`, `fp4_fused.cu`): native SM100
// block-scaled MMA kernels over weights packed at the model's open, launched on the stream of the
// call that runs them. Each returns the launch's error, `cudaSuccess` when it was enqueued.
//
// An expert's first product is `[2 · ED, 2560]` (its `ED` gate rows, then its `ED` up rows; `ED`
// is the rank's expert columns, `shape.h`), its rows padded to `EXPERT_ROWS`, its second `[2560,
// ED]` padded to `DOWN_K` columns; activations are NVFP4 with one E4M3 scale a 16
// elements and a global scale. `first_scales` is the experts' dequantization of the first
// product, `[513]` F32: entry `e < 512` is expert `e`'s weight scale times the input's global
// scale, entry 512 the global scale of the activation between the two products. A route's rows
// are the step's tokens (`route_rows[e · rows + i]`, the `i`-th token expert `e` serves) and its
// slots their `token · 10 + k` places (`route_slots`); `counts[e]` is expert `e`'s tokens and
// `counts[512]` the experts the step touches, listed in `active`.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "shape.h"

/// Experts of the layer, and the entry of `first_scales` that holds the intermediate's global
/// scale.
constexpr int EXPERT_COUNT = 512;

/// Packs every expert's second product (`w` `[512, 2560, DOWN_K / 2]` FP4 pairs, `ws` its swizzled
/// scales `[512, 2560, DOWN_K / 16]`) into the down kernels' tiles, `[512, 20, DOWN_TILE_BYTES]`
/// bytes.
cudaError_t qsa_pack_down_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* tiled,
    cudaStream_t stream);

/// Packs every expert's first product (`w` `[512, 2 · ED, 1280]`, `ws` its swizzled scales
/// `[512, EXPERT_ROWS, 160]`) into the first kernels' tiles, `[512, EXPERT_SEGMENTS, 10, 18432]`
/// bytes.
cudaError_t qsa_pack_first_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* packed,
    cudaStream_t stream);

/// Sets the function attributes the first split product and the fused products launch with, where
/// the device does not already hold them. Setting one waits for the device to drain, so the
/// sparse layer calls these before it launches any kernel of a call (`set_attributes` in
/// `sparse_layer.cu`), and the launches below only rely on them.
cudaError_t qsa_first_split_attributes();
cudaError_t qsa_expert_fused_attributes();

/// The first product of a step of four tokens, split over K into two FP32 partial sums,
/// `partial` `[groups, 2, rows, EXPERT_ROWS]`, from the streaming tiles `full13` `[512,
/// EXPERT_SEGMENTS, 184320]`.
cudaError_t qsa_first_split_partials(const uint8_t* a, const uint8_t* sfa, const uint8_t* full13,
    const int* counts, const int* active, const float* first_scales, int groups,
    const int* route_rows, const int* route_slots, int rows, float* partial, cudaStream_t stream);

/// The second product of a step of four tokens from the first product's partial sums: the
/// activation `silu(gate) · up` quantized in the kernel, `out` `[rows · 10, 2560]` FP32 by slot.
cudaError_t qsa_down_from_partials(const float* partials, const uint8_t* tiled, const int* counts,
    const int* active, const float* first_scales, int groups, const int* route_slots, int rows,
    float* out, cudaStream_t stream);

/// Both products of any step with more than four tokens in one kernel, `out` `[rows · 10, 2560]`
/// FP32 by slot.
cudaError_t qsa_expert_fused(const uint8_t* a, const uint8_t* sfa, const uint8_t* first_tiled,
    const uint8_t* down_tiled, const int* counts, const int* active, const float* first_scales,
    int groups, const int* route_rows, const int* route_slots, int rows, float* out,
    cudaStream_t stream);
