// SPDX-License-Identifier: Apache-2.0
//
// Four-token BF16 dense products: a weight `[columns, inner]` packed into the operand fragments of
// `mma.m16n8k16` (one 16-column tile a block, eight warps splitting the inner dimension), so a
// step of four tokens reads every weight byte once, in 16-byte vector loads issued before the
// step's input is ready.
//
// `pack_dense_four_kernel` packs a weight at the model's open; the products read the packed tiles
// `[ceil(columns / 16), 8, steps, 32, 16 bytes]`, `steps = ceil(inner / 128)`.

#pragma once

namespace qsa {

__global__ void pack_dense_four_kernel(const unsigned* weight, uint4* packed,
    int columns, int inner, int steps) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = lane / 4, column = lane % 4;
    for (int tile = 0; tile < steps; ++tile) {
        int k = (warp * steps + tile) * 8 + column;
        int row0 = blockIdx.x * 16 + m, row1 = row0 + 8;
        uint4 value = {0, 0, 0, 0};
        if (row0 < columns && k < inner / 2) value.x = weight[row0 * (inner / 2) + k];
        if (row1 < columns && k < inner / 2) value.y = weight[row1 * (inner / 2) + k];
        if (row0 < columns && k + 4 < inner / 2) value.z = weight[row0 * (inner / 2) + k + 4];
        if (row1 < columns && k + 4 < inner / 2) value.w = weight[row1 * (inner / 2) + k + 4];
        packed[((blockIdx.x * 8 + warp) * steps + tile) * 32 + lane] = value;
    }
}

/// The bytes of a weight `[columns, inner]` packed by `pack_dense_four_kernel`.
inline int64_t dense_four_bytes(int64_t columns, int64_t inner) {
    return (columns + 15) / 16 * 8 * ((inner + 127) / 128) * 32 * 16;
}

/// The `ready` of a `dense_four_body` caller that reads nothing of the step besides `x`.
struct Unready {
    __device__ __forceinline__ void operator()() const {}
};

/// The product of `x` (`TokenRows` token rows) by a packed weight. With `WaitDependency` the
/// weight's loads are issued before `griddepcontrol.wait` and every read of the step after it:
/// what `ready` reads (the caller's own step data, issued before the product's arithmetic), then
/// `x`.
template<int Inner, bool FP32 = false, bool WaitDependency = false, int TokenRows = 4,
    bool TileOutput = false, typename Ready = Unready>
__device__ __forceinline__ void dense_four_body(const bf16* x,
    const uint4* weight, void* out, int columns, Ready ready = {}) {
    constexpr int Steps = (Inner + 127) / 128;
    // The epilogue that follows reads this kernel's output only at its last step; let it start here.
    cudaTriggerProgrammaticLaunchCompletion();
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, m = lane / 4;
    uint4 a[Steps];
    unsigned b0[Steps], b1[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        const uint4* ptr = weight + ((blockIdx.x * 8 + warp) * Steps + tile) * 32 + lane;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[tile].x), "=r"(a[tile].y), "=r"(a[tile].z), "=r"(a[tile].w)
            : "l"(ptr));
        if constexpr (!WaitDependency) {
            int k = (warp * Steps + tile) * 8 + lane % 4;
            const unsigned* input = reinterpret_cast<const unsigned*>(x) + m * (Inner / 2) + k;
            b0[tile] = m < TokenRows && k < Inner / 2 ? input[0] : 0;
            b1[tile] = m < TokenRows && k + 4 < Inner / 2 ? input[4] : 0;
        }
    }
    if constexpr (WaitDependency) {
        cudaGridDependencySynchronize();
        ready();
        #pragma unroll
        for (int tile = 0; tile < Steps; ++tile) {
            int k = (warp * Steps + tile) * 8 + lane % 4;
            const unsigned* input = reinterpret_cast<const unsigned*>(x) + m * (Inner / 2) + k;
            b0[tile] = m < TokenRows && k < Inner / 2 ? input[0] : 0;
            b1[tile] = m < TokenRows && k + 4 < Inner / 2 ? input[4] : 0;
        }
    }
    float c[4] = {};
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[tile].x), "r"(a[tile].y), "r"(a[tile].z), "r"(a[tile].w),
              "r"(b0[tile]), "r"(b1[tile]));
    }
    __shared__ float partial[8][4][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][j][lane] = c[j];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.f;
        #pragma unroll
        for (int part = 0; part < 8; ++part) sum += partial[part][j][lane];
        int token = (lane % 4) * 2 + j % 2;
        int column = blockIdx.x * 16 + m + (j / 2) * 8;
        if (token < TokenRows && column < columns) {
            int index = TileOutput ? token * 16 + m + (j / 2) * 8 : token * columns + column;
            if constexpr (FP32) reinterpret_cast<float*>(out)[index] = sum;
            else reinterpret_cast<bf16*>(out)[index] = __float2bfloat16_rn(sum);
        }
    }
}

/// The output projection of a four-token step and its all-reduce: each block's 16 columns of the
/// four rows, exchanged by the block's first warp.
__global__ __launch_bounds__(256, 2) void dense_four_collective_kernel(const bf16* x,
    const uint4* weight, bf16* out, uint8_t* multicast, uint8_t* unicast,
    uint32_t* state, uint64_t stride, int rank, int rows) {
    LamportFour collective;
    __shared__ __align__(16) bf16 tile[4 * 16];
    // The Lamport state is read after the dependency wait: the previous exchange's last block
    // rewrites it, and a rank that read it before that write would send into the wrong buffer
    // while its peers wait in the right one.
    dense_four_body<1536, false, true, 4, true>(x, weight, tile, H,
        [&] { collective.initialize(multicast, unicast, state, stride, rank); });
    __syncthreads();
    if (threadIdx.x >= 32) return;
    int lane = threadIdx.x;
    uint2 payload = {0, 0};
    if (lane < 16) payload = reinterpret_cast<const uint2*>(tile)[lane];
    collective.exchange_packed(payload, lane / 4, blockIdx.x * 16 + lane % 4 * 4,
                               lane < 16, out, rows);
}

// The dense projection of a four-token step by the 4224 attention and indexer rows.
//
// One block per 16 weight rows (264 blocks), eight warps splitting K, so the whole 21.6 MB of BF16
// weights is in flight from the first microsecond: every warp issues its 20 vector loads before
// it waits on the hyper-connection's output, then does its 20 MMAs and the eight K partitions are
// summed in shared memory. The launch-completion trigger is set first, so the epilogue kernel
// that follows (`prepare_kernel`, programmatic dependent) starts immediately.
//
// The weight loads are evict-first (`ld.global.cs`): a weight byte is read once a step, and an
// ordinary load would keep it in L2 at the expense of the step's activations.
namespace projection {
constexpr int Inner = 2560, Columns = QKV, Steps = 20;   // Steps * 128 = Inner

__device__ __forceinline__ uint4 load_weight(const uint4* ptr) {
    uint4 value;
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(ptr) : "memory");
    return value;
}

__global__ __launch_bounds__(256, 2) void projection_four_kernel(const bf16* x, const uint4* weight,
    bf16* out) {
    constexpr int TokenRows = 4;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, m = lane / 4;
    cudaTriggerProgrammaticLaunchCompletion();
    uint4 a[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile)
        a[tile] = load_weight(weight + ((blockIdx.x * 8 + warp) * Steps + tile) * 32 + lane);
    cudaGridDependencySynchronize();
    __shared__ float partial[8][4][32];
    const unsigned* input = reinterpret_cast<const unsigned*>(x);
    int token = m;
    unsigned b0[Steps], b1[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        int k = (warp * Steps + tile) * 8 + (lane % 4);
        const unsigned* row = input + (token < TokenRows ? token : 0) * (Inner / 2) + k;
        b0[tile] = token < TokenRows ? row[0] : 0u;
        b1[tile] = token < TokenRows ? row[4] : 0u;
    }
    float c[4] = {};
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[tile].x), "r"(a[tile].y), "r"(a[tile].z), "r"(a[tile].w),
              "r"(b0[tile]), "r"(b1[tile]));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][j][lane] = c[j];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = 0.f;
            #pragma unroll
            for (int part = 0; part < 8; ++part) sum += partial[part][j][lane];
            int token_out = (lane % 4) * 2 + j % 2;
            int column = blockIdx.x * 16 + (lane / 4) + (j / 2) * 8;
            if (token_out < TokenRows) out[token_out * Columns + column] = __float2bfloat16_rn(sum);
        }
    }
}
}  // namespace projection

}  // namespace qsa
