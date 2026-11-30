// SPDX-License-Identifier: Apache-2.0
//
// The routed experts' NVFP4 products (`fp4_smalln.cu`, `fp4_first.cu`, `fp4_fused.cu`): native SM100
// block-scaled MMA kernels over weights packed at the model's open, launched on the stream of the
// call that runs them. Each returns the launch's error, `cudaSuccess` when it was enqueued.
//
// An expert's first product is `[2 · 160, 2560]` (its 160 gate rows, then its 160 up rows), its
// second `[2560, 160]` padded to 192 columns; activations are NVFP4 with one E4M3 scale a 16
// elements and a global scale. `first_scales` is the experts' dequantization of the first
// product, `[513]` F32: entry `e < 512` is expert `e`'s weight scale times the input's global
// scale, entry 512 the global scale of the activation between the two products. A route's rows
// are the step's tokens (`route_rows[e · rows + i]`, the `i`-th token expert `e` serves) and its
// slots their `token · 10 + k` places (`route_slots`); `counts[e]` is expert `e`'s tokens and
// `counts[512]` the experts the step touches, listed in `active`.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

/// Experts of the layer, and the entry of `first_scales` that holds the intermediate's global
/// scale.
constexpr int EXPERT_COUNT = 512;

/// Packs every expert's second product (`w` `[512, 2560, 96]` FP4 pairs, `ws` its swizzled
/// scales `[512, 2560, 12]`) into the down kernels' tiles, `[512, 20, 13824]` bytes.
cudaError_t qsa_pack_down_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* tiled,
    cudaStream_t stream);

/// Packs every expert's first product (`w` `[512, 320, 1280]`, `ws` its swizzled scales
/// `[512, 384, 160]`) into the first kernels' tiles, `[512, 3, 10, 18432]` bytes.
cudaError_t qsa_pack_first_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* packed,
    cudaStream_t stream);

/// The first product of a step of four tokens, split over K into two FP32 partial sums,
/// `partial` `[groups, 2, rows, 384]`, from the streaming tiles `full13` `[512, 3, 184320]`.
cudaError_t qsa_first_split_partials(const uint8_t* a, const uint8_t* sfa, const uint8_t* full13,
    const int* counts, const int* active, const float* first_scales, int groups,
    const int* route_rows, const int* route_slots, int rows, float* partial, cudaStream_t stream);

/// The second product of a step of four tokens from the first product's partial sums: the
/// activation `silu(gate) · up` quantized in the kernel, `out` `[rows · 10, 2560]` FP32 by slot.
cudaError_t qsa_down_from_partials(const float* partials, const uint8_t* tiled, const int* counts,
    const int* active, const float* first_scales, int groups, const int* route_slots, int rows,
    float* out, cudaStream_t stream);

/// The first product of any step and its activation, NVFP4 `[rows · 10, 96]` with scales
/// `[rows · 10, 12]` by slot.
cudaError_t qsa_first_bulk(const uint8_t* a, const uint8_t* sfa, const uint8_t* tiled,
    const int* counts, const int* active, const float* first_scales, int groups,
    const int* route_rows, const int* route_slots, int rows, uint8_t* activation,
    uint8_t* activation_sf, cudaStream_t stream);

/// The second product of any step from the activation `qsa_first_bulk` wrote.
cudaError_t qsa_down_bulk(const uint8_t* a, const uint8_t* sfa, const uint8_t* tiled,
    const int* counts, const int* active, int groups, const int* route_slots, int rows, float* out,
    cudaStream_t stream);

/// Both products of a step of 256 tokens in one kernel, `out` `[rows · 10, 2560]` FP32 by slot.
cudaError_t qsa_expert_fused(const uint8_t* a, const uint8_t* sfa, const uint8_t* first_tiled,
    const uint8_t* down_tiled, const int* counts, const int* active, const float* first_scales,
    int groups, const int* route_rows, const int* route_slots, int rows, float* out,
    cudaStream_t stream);
