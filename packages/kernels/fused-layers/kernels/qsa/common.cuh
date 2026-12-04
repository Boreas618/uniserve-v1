// SPDX-License-Identifier: Apache-2.0
//
// What every stage of the sparse layer's module shares: the layer's dimensions, element types and
// the warp and block reductions its kernels are written with.
//
// The dimensions are the layer's: 2560 hidden features carried in four hyper-connected streams, a
// 320-wide stream gate, one key/value head a rank, four index heads of 128, 512 routed experts of
// which a token takes ten; and the rank's shape the module is compiled for (`shape.h`): its query
// heads of 256 and its intermediate columns of each expert. A launch's call structure states the
// token count; everything else is fixed by these constants, and the operator refuses another shape
// before it launches.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

#include "shape.h"

namespace qsa {

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

/// Hidden features, hyper-connected streams, the stream gate's rank, head width, index head width.
constexpr int H = 2560, HC = 4, HR = 320, HD = 256, ID = 128;
/// Columns of the dense projection a token's row holds: the rank's heads of [query | gate] (512
/// each), the key (256), the value (256), four index queries (512) and the raw index key (128):
/// 4224 at six heads, 2688 at three.
constexpr int QKV = HEADS * 2 * HD + 2 * HD + 4 * ID + ID;
/// Routed experts, experts a token takes (a rank's intermediate columns of one expert, `ED`, are
/// the shape's).
constexpr int EXPERTS = 512, TOP = 10;
/// Rows of the router's product: 512 router logits, the shared expert's gate then up columns of
/// the rank (`ED` each), its sigmoid gate, zero rows padding to a multiple of eight: 840 at 160
/// columns, 680 at 80.
constexpr int GATE_ROWS = (EXPERTS + 2 * ED + 1 + 7) / 8 * 8;
/// Rows of a hyper-connection's down projection: 320 gate rows, 4 injection rows, 12 zero rows.
constexpr int HC_DOWN_ROWS = 336;
/// Positions a compressed index key stands for, groups a token selects, the selection's width:
/// 512 groups of four positions, three tail positions, the count last.
constexpr int COMPRESS = 4, BLOCK_TOPK = 512, SELECTION = 2052;
/// A block table's entry that names no block (`u32::MAX`): a table entry past the pages a row
/// holds. No row is read or written through it; a step's padding tokens select such entries.
constexpr uint32_t NO_BLOCK = 0xffffffffu;

__device__ __forceinline__ float sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

__device__ __forceinline__ float warp_sum(float x) {
    for (int delta = 16; delta; delta >>= 1) x += __shfl_xor_sync(0xffffffff, x, delta);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
    for (int delta = 16; delta; delta >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
    return x;
}

/// The sum of `x` over the block, through `scratch` (one float a warp).
__device__ __forceinline__ float block_sum(float x, float* scratch) {
    x = warp_sum(x);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? scratch[lane] : 0.f;
    x = warp_sum(x);
    __syncthreads();
    return x;
}

/// Two BF16 values of a 32-bit word, low half first.
__device__ __forceinline__ float2 unpack_bf16_pair(uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
}

__device__ __forceinline__ unsigned pack_bf16_pair(float a, float b) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a)))
        | (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

}  // namespace qsa
