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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#include <hlse_device_ops.cuh>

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

__device__ __forceinline__ float sigmoid(float x) { return hlse::sigmoid_f32(x); }
__device__ __forceinline__ float silu(float x) { return hlse::silu_f32(x); }
__device__ __forceinline__ float warp_sum(float x) { return hlse::warp_reduce_sum(x); }

__device__ __forceinline__ float warp_max(float x) {
    for (int delta = 16; delta; delta >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta));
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

/// 2D BF16 TMA descriptor (128-byte swizzle, L2 256B promotion) shared by the `tcgen05` output
/// projection (`dense.cuh`) and hyper-connection down projection (`hyper.cuh`).
inline CUresult encode_bf16_2d(CUtensorMap* map, const void* ptr, int rows, int cols,
    int box_rows, int box_cols) {
    uint64_t extent[2] = {uint64_t(cols), uint64_t(rows)};
    uint64_t strides[1] = {uint64_t(cols) * 2};
    uint32_t box[2] = {uint32_t(box_cols), uint32_t(box_rows)};
    uint32_t elem[2] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<void*>(ptr), extent, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t& bar,
    int col, int row) {
    uint32_t sa = uint32_t(__cvta_generic_to_shared(dst));
    uint32_t ba = uint32_t(__cvta_generic_to_shared(&bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(sa), "l"(map), "r"(col), "r"(row), "r"(ba) : "memory");
}

/// Shared memory pipeline layout for `tcgen05` BF16 2D-TMA GEMM stages (`dense.cuh`, `hyper.cuh`).
template<int BM, int BN, int Stages>
struct Bf16TmaShared {
    using B16 = cutlass::bfloat16_t;
    using Mma = decltype(cute::make_tiled_mma(cute::SM100_MMA_F16BF16_SS<
        B16, B16, float, BM, BN, cute::UMMA::Major::K, cute::UMMA::Major::K>{}));
    using LA = decltype(cute::UMMA::tile_to_mma_shape(cute::UMMA::Layout_K_SW128_Atom<B16>{},
        cute::partition_shape_A(Mma{}, cute::Shape<cute::Int<BM>, cute::_64>{})));
    using LB = decltype(cute::UMMA::tile_to_mma_shape(cute::UMMA::Layout_K_SW128_Atom<B16>{},
        cute::partition_shape_B(Mma{}, cute::Shape<cute::Int<BN>, cute::_64>{})));
    alignas(1024) cute::ArrayEngine<B16, cute::cosize_v<LA>> a[Stages];
    alignas(1024) cute::ArrayEngine<B16, cute::cosize_v<LB>> b[Stages];
    alignas(16) uint64_t a_ready[Stages];
    alignas(16) uint64_t b_ready[Stages];
    alignas(16) uint64_t mma_done;
    alignas(16) uint64_t empty[Stages];
    alignas(16) uint32_t tmem;
};

}  // namespace qsa
