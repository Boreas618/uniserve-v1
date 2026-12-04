// SPDX-License-Identifier: Apache-2.0
//
// The open-time repacks of the layer's weights into the layouts its kernels read. Each runs once
// at the model's open, from the rank's shards as the checkpoint stores them.
//
// An NVFP4 matrix `[n, k]` of one expert is FP4 pairs `[n, k / 2]` with one E4M3 scale per 16
// values `[n, k / 16]`, row-major. `repack_weights_kernel` pads `k` to `kp`, permutes the first
// product's rows so each 128-row tile holds 64 gate rows then the matching 64 up rows
// (`EXPERT_LAST` and `EXPERT_LAST` in the last tile), and swizzles the scales into the 128-row
// atoms the block-scaled MMA reads.
//
// The padding is zero by construction: the FP4 values of columns `k .. kp - 1` are zero codes and
// their scales zero, as are the scales of the rows `n .. np - 1` that pad the rows to whole 128-row
// atoms. A product over a padded K column multiplies a zero weight by whatever the activation
// holds there (itself a zero code with a zero scale, `fp4_fused.cu`), so it adds exactly zero.

#pragma once

namespace qsa {

__device__ __forceinline__ int swizzled_scale(int row, int k, int columns) {
    return (row / 128) * (columns / 16 * 128) + (k / 64) * 512
           + (row % 32) * 16 + (row % 128 / 32) * 4 + (k / 16) % 4;
}

__device__ __forceinline__ int shuffled_row(int interleaved) {
    return (interleaved / 32) * 32 + (interleaved & 3) * 8 + ((interleaved & 31) >> 2);
}

// Held row in Nvfp4FusedMoe::{UP_GATE, DOWN} corresponding to repacked row `r`.
// For `n == 2 * ED` (first product), repacked tiles hold 64 gate + 64 up rows, the last tile
// `EXPERT_LAST` gate + `EXPERT_LAST` up rows (a power of two, so a mask indexes them), while
// Nvfp4FusedMoe::UP_GATE interleaves up at 2*idx and gate at 2*idx + 1 before shuffling 32-row
// blocks.
__device__ __forceinline__ int held_row_for(int r, int n) {
    if (n == 2 * ED) {
        bool is_up = r < EXPERT_LAST_ROW ? ((r & 127) >= 64) : (r >= EXPERT_LAST_ROW + EXPERT_LAST);
        int idx = r < EXPERT_LAST_ROW
            ? ((r >> 7) * 64 + (r & 63))
            : (64 * (EXPERT_SEGMENTS - 1) + ((r - EXPERT_LAST_ROW) & (EXPERT_LAST - 1)));
        return shuffled_row(2 * idx + (is_up ? 0 : 1));
    }
    return shuffled_row(r);
}

__global__ void repack_weights_kernel(const uint8_t* in, const uint8_t* sf,
    uint8_t* out, uint8_t* osf, int n, int k, int kp) {
    int e = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int np = (n + 127) / 128 * 128;
    if (i < n * kp / 2) {
        int r = i / (kp / 2), d = i % (kp / 2);
        int hrow = held_row_for(r, n);
        out[int64_t(e) * n * kp / 2 + i] =
            d < k / 2 ? in[(int64_t(e) * np + hrow) * (kp / 2) + d] : 0;
    }
    if (i < np * kp / 16) {
        int r = i / (kp / 16), d = i % (kp / 16);
        uint8_t val = 0;
        if (r < n && d < k / 16) {
            int hrow = held_row_for(r, n);
            val = sf[int64_t(e) * np * (kp / 16) + swizzled_scale(hrow, d * 16, kp)];
        }
        osf[int64_t(e) * np * kp / 16 + swizzled_scale(r, d * 16, kp)] = val;
    }
}

/// The streaming layout of the first products: of each expert's `EXPERT_SEGMENTS` 128-row tiles,
/// the ten K tiles' FP4 parts (16384 bytes each) back to back, then their ten scale parts (2048
/// each). The grid is `(EXPERTS, EXPERT_SEGMENTS)`.
__global__ void stream_first_tiles_kernel(const uint4* tiles, uint4* stream) {
    constexpr int Tile = 18432 / 16, Values = 16384 / 16, Scales = 2048 / 16;
    int e = blockIdx.x, segment = blockIdx.y;
    const uint4* source = tiles + (int64_t(e) * EXPERT_SEGMENTS + segment) * 10 * Tile;
    uint4* destination = stream + (int64_t(e) * EXPERT_SEGMENTS + segment) * 10 * Tile;
    for (int i = threadIdx.x; i < 10 * Tile; i += blockDim.x) {
        int tile, within;
        if (i < 10 * Values) { tile = i / Values; within = i % Values; }
        else { tile = (i - 10 * Values) / Scales; within = Values + (i - 10 * Values) % Scales; }
        destination[i] = source[tile * Tile + within];
    }
}

/// The experts' dequantization scales: `first[e] = first_global[e] · input`, `first[512] =
/// intermediate`, `first[513] = input`; `second[e] = second_global[e] · intermediate`.
__global__ void expert_scales_kernel(const float* first_global, const float* second_global,
    const float* input, const float* intermediate, float* first, float* second) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    float a = *input, b = *intermediate;
    if (e < EXPERTS) {
        // first_global follows Nvfp4FusedMoe's [up_proj, gate_proj] order: row 1 is gate_proj.
        first[e] = first_global[EXPERTS + e] * a;
        second[e] = second_global[e] * b;
    }
    if (e == 0) {
        first[INTERMEDIATE_GLOBAL] = b;
        first[INPUT_GLOBAL] = a;
    }
}

}  // namespace qsa
