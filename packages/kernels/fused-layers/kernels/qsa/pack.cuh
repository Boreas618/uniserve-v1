// SPDX-License-Identifier: Apache-2.0
//
// The open-time repacks of the layer's weights into the layouts its kernels read. Each runs once
// at the model's open, from the rank's shards as the checkpoint stores them.
//
// An NVFP4 matrix `[n, k]` of one expert is FP4 pairs `[n, k / 2]` with one E4M3 scale per 16
// values `[n, k / 16]`, row-major. `repack_weights_kernel` pads `k` to `kp`, permutes the first
// product's rows so each 128-row tile holds 64 gate rows then the matching 64 up rows (32 and 32
// in the last tile), and swizzles the scales into the 128-row atoms the block-scaled MMA reads.

#pragma once

namespace qsa {

__device__ __forceinline__ int swizzled_scale(int row, int k, int columns) {
    return (row / 128) * (columns / 16 * 128) + (k / 64) * 512
           + (row % 32) * 16 + (row % 128 / 32) * 4 + (k / 16) % 4;
}

__global__ void repack_weights_kernel(const uint8_t* in, const uint8_t* sf,
    uint8_t* out, uint8_t* osf, int n, int k, int kp) {
    int e = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * kp / 2) {
        int r = i / (kp / 2), d = i % (kp / 2);
        int source_row = r;
        if (n == 320)
            source_row = r < 256 ? (r / 128) * 64 + r % 64 + ((r % 128) >= 64 ? 160 : 0)
                                 : 128 + (r - 256) % 32 + (r >= 288 ? 160 : 0);
        out[int64_t(e) * n * kp / 2 + i] = d < k / 2 ? in[(int64_t(e) * n + source_row) * k / 2 + d] : 0;
    }
    int np = (n + 127) / 128 * 128;
    if (i < np * kp / 16) {
        int r = i / (kp / 16), d = i % (kp / 16);
        int source_row = r;
        if (n == 320)
            source_row = r < 256 ? (r / 128) * 64 + r % 64 + ((r % 128) >= 64 ? 160 : 0)
                                 : 128 + (r - 256) % 32 + (r >= 288 ? 160 : 0);
        osf[int64_t(e) * np * kp / 16 + swizzled_scale(r, d * 16, kp)] =
            r < n && d < k / 16 ? sf[(int64_t(e) * n + source_row) * k / 16 + d] : 0;
    }
}

/// The streaming layout of the first products: of each expert's three 128-row tiles, the ten
/// K tiles' FP4 parts (16384 bytes each) back to back, then their ten scale parts (2048 each).
__global__ void stream_first_tiles_kernel(const uint4* tiles, uint4* stream) {
    constexpr int Tile = 18432 / 16, Values = 16384 / 16, Scales = 2048 / 16;
    int e = blockIdx.x, segment = blockIdx.y;
    const uint4* source = tiles + (int64_t(e) * 3 + segment) * 10 * Tile;
    uint4* destination = stream + (int64_t(e) * 3 + segment) * 10 * Tile;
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
        first[e] = first_global[e] * a;
        second[e] = second_global[e] * b;
    }
    if (e == 0) {
        first[INTERMEDIATE_GLOBAL] = b;
        first[INPUT_GLOBAL] = a;
    }
}

}  // namespace qsa
