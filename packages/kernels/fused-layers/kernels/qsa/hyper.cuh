// SPDX-License-Identifier: Apache-2.0
//
// The hyper-connection around a block: the deferred combine of the previous block's output into
// the four streams and each stream's centred RMSNorm, then the low-rank stream gate that mixes the
// normalized streams into the block's input and yields the next combine's injection logits.
//
//   h      = bf16(hidden + block · 2 sigmoid(logits / 4))              per stream
//   normed = bf16(h · rsqrt(mean(h²) + 1e-6) · (1 + norm))             per stream
//   [d | i] = normed · downᵀ                                           320 + 4 columns
//   low    = bf16(silu(d / 4)),  injection = bf16(i)
//   gate   = bf16(low · upᵀ)                                           4 × 2560 columns
//   x      = bf16(mean over streams of sigmoid(gate) · normed)
//
// A four-token step runs both products in one cooperative kernel (`hc_down_up_four_kernel`); any
// larger step runs the down product through cuBLASLt + `hc_low_kernel`, followed by the fused
// persistent-weight `hc_up_mix_packed_multi_kernel` (no materialized `gates` buffer).

#pragma once

namespace qsa {

/// The combine and norm of `tokens` rows of a step padded to `gridDim.x / 4` rows: a padding row
/// is zeros in both outputs, so the products after it read finite values.
__global__ void combine_norm_vector_kernel(const bf16* hidden, const bf16* block,
    const bf16* inj, const bf16* weight, bf16* next, bf16* norm, int inj_stride, int tokens) {
    constexpr int Threads = 128, Tiles = H / (Threads * 4);
    int row = blockIdx.x / HC, part = blockIdx.x % HC;
    // Preload immutable `weight` (`hc_norm`) while the predecessor finishes on the stream.
    uint2 w[Tiles];
    if (row < tokens) {
        #pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            int d = (tile * Threads + threadIdx.x) * 4;
            w[tile] = *reinterpret_cast<const uint2*>(weight + part * H + d);
        }
    }
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if (row >= tokens) {
        #pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            int d = (tile * Threads + threadIdx.x) * 4;
            *reinterpret_cast<uint2*>(next + (row * HC + part) * H + d) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(norm + (row * HC + part) * H + d) = make_uint2(0, 0);
        }
        return;
    }
    const bool has_block = (block != nullptr && inj != nullptr);
    float gain = has_block ? 2.f * sigmoid(float(inj[row * inj_stride + part]) * .25f) : 0.f;
    uint2 h[Tiles], b[Tiles];
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        int d = (tile * Threads + threadIdx.x) * 4;
        h[tile] = *reinterpret_cast<const uint2*>(hidden + (row * HC + part) * H + d);
        b[tile] = has_block ? *reinterpret_cast<const uint2*>(block + row * H + d) : make_uint2(0, 0);
    }
    float values[Tiles][4], sum = 0.f;
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        uint2 rounded = h[tile];
        if (has_block) {
            float2 h0 = unpack_bf16_pair(h[tile].x), h1 = unpack_bf16_pair(h[tile].y);
            float2 b0 = unpack_bf16_pair(b[tile].x), b1 = unpack_bf16_pair(b[tile].y);
            rounded = make_uint2(pack_bf16_pair(h0.x + b0.x * gain, h0.y + b0.y * gain),
                                 pack_bf16_pair(h1.x + b1.x * gain, h1.y + b1.y * gain));
        }
        float2 v0 = unpack_bf16_pair(rounded.x), v1 = unpack_bf16_pair(rounded.y);
        values[tile][0] = v0.x; values[tile][1] = v0.y;
        values[tile][2] = v1.x; values[tile][3] = v1.y;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum = fmaf(values[tile][j], values[tile][j], sum);
        int d = (tile * Threads + threadIdx.x) * 4;
        *reinterpret_cast<uint2*>(next + (row * HC + part) * H + d) = rounded;
    }
    __shared__ float sums[Threads / 32];
    float inv = rsqrtf(block_sum(sum, sums) / H + 1.e-6f);
    #pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        float2 w0 = unpack_bf16_pair(w[tile].x), w1 = unpack_bf16_pair(w[tile].y);
        uint2 result = make_uint2(
            pack_bf16_pair(values[tile][0] * inv * (1.f + w0.x), values[tile][1] * inv * (1.f + w0.y)),
            pack_bf16_pair(values[tile][2] * inv * (1.f + w1.x), values[tile][3] * inv * (1.f + w1.y)));
        int d = (tile * Threads + threadIdx.x) * 4;
        *reinterpret_cast<uint2*>(norm + (row * HC + part) * H + d) = result;
    }
}

/// The gate's activation and the injection logits from the down projection's FP32 product
/// (`[rows, stride]`, the first 324 columns).
__global__ void hc_low_kernel(const float* down, bf16* low, bf16* injection, int stride) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int row = blockIdx.x;
    for (int d = threadIdx.x; d < HR; d += blockDim.x)
        low[row * HR + d] = __float2bfloat16_rn(silu(down[row * stride + d] * .25f));
    if (threadIdx.x < 4) injection[row * 4 + threadIdx.x] = __float2bfloat16_rn(down[row * stride + HR + threadIdx.x]);
}

/// The down projection of four rows: one block per output column (324), its weight row in
/// registers before the normalization it reads has finished.
template<bool WaitNormalization = false>
__device__ __forceinline__ void hc_down_four(const bf16* x, const bf16* weight,
    bf16* low, bf16* injection) {
    int n = blockIdx.x;
    float even[4] = {}, odd[4] = {};
    uint4 weights[10];
    #pragma unroll
    for (int tile = 0; tile < 10; ++tile) {
        int k = (tile * 128 + threadIdx.x) * 8;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(weights[tile].x), "=r"(weights[tile].y),
              "=r"(weights[tile].z), "=r"(weights[tile].w)
            : "l"(weight + n * 10240 + k));
    }
    // Immutable weights can arrive while the preceding normalization runs.
    if constexpr (WaitNormalization) cudaGridDependencySynchronize();
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        uint4 inputs[10];
        #pragma unroll
        for (int tile = 0; tile < 10; ++tile) {
            int k = (tile * 128 + threadIdx.x) * 8;
            asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(inputs[tile].x), "=r"(inputs[tile].y),
                  "=r"(inputs[tile].z), "=r"(inputs[tile].w)
                : "l"(x + row * 10240 + k));
        }
        #pragma unroll
        for (int tile = 0; tile < 10; ++tile) {
            uint4 loaded = weights[tile], v = inputs[tile];
            uint32_t word[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = unpack_bf16_pair(words[j]);
                float2 w = unpack_bf16_pair(word[j]);
                even[row] = fmaf(a.x, w.x, even[row]);
                odd[row] = fmaf(a.y, w.y, odd[row]);
            }
        }
    }
    __shared__ float sums[4][4];
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        float sum = warp_sum(even[row] + odd[row]);
        if ((threadIdx.x % 32) == 0) sums[row][threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        int row = threadIdx.x;
        float value = (sums[row][0] + sums[row][1]) + (sums[row][2] + sums[row][3]);
        if (n < 320) low[row * 320 + n] = __float2bfloat16_rn(silu(value * .25f));
        else injection[row * 4 + n - 320] = __float2bfloat16_rn(value);
    }
}

/// Multi-token fused up projection and stream mixture (`rows > 4`, any `rows >= 1`).
///
/// One 128-thread CTA per 4 output channels (`grid = H / 4 = 640`, fitting in one wave on B200)
/// preloads its immutable `up_tiles` (`uint4 a[5]`) once before `cudaGridDependencySynchronize()`
/// and reuses them across all `ceil(rows / 8)` 8-token `mma.m16n8k16` groups without ever
/// materializing `[rows, 4 * H]` gates in HBM.
__global__ __launch_bounds__(128, 6) void hc_up_mix_packed_multi_kernel(
    const bf16* low, const uint4* weight, const bf16* norm, bf16* out, int rows) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = lane / 4;
    uint4 a[5];
    #pragma unroll
    for (int tile = 0; tile < 5; ++tile) {
        const uint4* ptr = weight + ((blockIdx.x * 4 + warp) * 5 + tile) * 32 + lane;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[tile].x), "=r"(a[tile].y), "=r"(a[tile].z), "=r"(a[tile].w)
            : "l"(ptr));
    }
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float partial[4][4][32];
    const unsigned* low_u32 = reinterpret_cast<const unsigned*>(low);
    for (int n0 = 0; n0 < rows; n0 += 8) {
        unsigned b0[5], b1[5];
        const bool active_row = (n0 + m) < rows;
        #pragma unroll
        for (int tile = 0; tile < 5; ++tile) {
            int k = (warp * 5 + tile) * 8 + lane % 4;
            const unsigned* inputs = low_u32 + int64_t(n0 + m) * (HR / 2) + k;
            b0[tile] = active_row ? inputs[0] : 0u;
            b1[tile] = active_row ? inputs[4] : 0u;
        }
        float c[4] = {};
        #pragma unroll
        for (int tile = 0; tile < 5; ++tile) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a[tile].x), "r"(a[tile].y), "r"(a[tile].z), "r"(a[tile].w),
                  "r"(b0[tile]), "r"(b1[tile]));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) partial[warp][j][lane] = c[j];
        __syncthreads();
        // All 4 warps reduce the 4 MMA outputs in parallel (`j = warp`).
        {
            int j = warp;
            float sum = (partial[0][j][lane] + partial[1][j][lane])
                      + (partial[2][j][lane] + partial[3][j][lane]);
            int token = n0 + (lane % 4) * 2 + (j % 2);
            int channel = blockIdx.x * 4 + (lane / 16) + (j / 2) * 2;
            int part = m % 4;
            float value = 0.f;
            if (token < rows) {
                value = sigmoid(float(__float2bfloat16_rn(sum)))
                    * float(norm[(int64_t(token) * 4 + part) * H + channel]);
            }
            float h1 = __shfl_down_sync(0xffffffff, value, 4, 16);
            float h2 = __shfl_down_sync(0xffffffff, value, 8, 16);
            float h3 = __shfl_down_sync(0xffffffff, value, 12, 16);
            if ((lane % 16) < 4 && token < rows) {
                out[int64_t(token) * H + channel] =
                    __float2bfloat16_rn((((value + h1) + h2) + h3) * .25f);
            }
        }
        __syncthreads();
    }
}

// The four-token up projection. A matrix tile interleaves the four streams' rows for four
// channels, so warp shuffles finish the stream mixture. The up weight `[4 · 2560, 320]` packs
// into tiles of the same bytes at the model's open.
__global__ void pack_hc_up_kernel(const unsigned* weight, uint4* packed) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = lane / 4, column = lane % 4;
    #pragma unroll
    for (int tile = 0; tile < 5; ++tile) {
        int k = (warp * 5 + tile) * 8 + column;
        int channel0 = blockIdx.x * 4 + m / 4;
        int channel1 = channel0 + 2, part = m % 4;
        int a0 = (part * H + channel0) * (HR / 2) + k;
        int a1 = (part * H + channel1) * (HR / 2) + k;
        packed[((blockIdx.x * 4 + warp) * 5 + tile) * 32 + lane] =
            make_uint4(weight[a0], weight[a1], weight[a0 + 4], weight[a1 + 4]);
    }
}

template<int Tiles = 1>
__device__ __forceinline__ void hc_up_mix_packed_four(const bf16* low, const uint4* weight,
    const bf16* norm, bf16* out) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = lane / 4;
    uint4 a[Tiles][5];
    unsigned b0[5], b1[5];
    #pragma unroll
    for (int tile = 0; tile < 5; ++tile) {
        #pragma unroll
        for (int output_tile = 0; output_tile < Tiles; ++output_tile) {
            const uint4* ptr = weight + (((blockIdx.x * Tiles + output_tile) * 4 + warp) * 5 + tile) * 32 + lane;
            asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[output_tile][tile].x), "=r"(a[output_tile][tile].y),
                  "=r"(a[output_tile][tile].z), "=r"(a[output_tile][tile].w)
                : "l"(ptr));
        }
        int k = (warp * 5 + tile) * 8 + lane % 4;
        const unsigned* inputs = reinterpret_cast<const unsigned*>(low) + m * (HR / 2) + k;
        b0[tile] = m < 4 ? inputs[0] : 0;
        b1[tile] = m < 4 ? inputs[4] : 0;
    }
    float c[Tiles][4] = {};
    #pragma unroll
    for (int tile = 0; tile < 5; ++tile) {
        #pragma unroll
        for (int output_tile = 0; output_tile < Tiles; ++output_tile) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[output_tile][0]), "+f"(c[output_tile][1]),
                  "+f"(c[output_tile][2]), "+f"(c[output_tile][3])
                : "r"(a[output_tile][tile].x), "r"(a[output_tile][tile].y),
                  "r"(a[output_tile][tile].z), "r"(a[output_tile][tile].w),
                  "r"(b0[tile]), "r"(b1[tile]));
        }
    }
    __shared__ float partial[Tiles][4][4][32];
    #pragma unroll
    for (int output_tile = 0; output_tile < Tiles; ++output_tile)
        #pragma unroll
        for (int j = 0; j < 4; ++j) partial[output_tile][warp][j][lane] = c[output_tile][j];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int output_tile = 0; output_tile < Tiles; ++output_tile) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = (partial[output_tile][0][j][lane] + partial[output_tile][1][j][lane])
                      + (partial[output_tile][2][j][lane] + partial[output_tile][3][j][lane]);
            int token = (lane % 4) * 2 + j % 2;
            int channel = (blockIdx.x * Tiles + output_tile) * 4 + lane / 16 + (j / 2) * 2;
            int part = m % 4;
            float value = 0.f;
            if (token < 4)
                value = sigmoid(float(__float2bfloat16_rn(sum)))
                    * float(norm[(token * 4 + part) * H + channel]);
            float h1 = __shfl_down_sync(0xffffffff, value, 4, 16);
            float h2 = __shfl_down_sync(0xffffffff, value, 8, 16);
            float h3 = __shfl_down_sync(0xffffffff, value, 12, 16);
            if (lane % 16 < 2)
                out[token * H + channel] = __float2bfloat16_rn((((value + h1) + h2) + h3) * .25f);
        }
    }
}

/// Both products of a four-token step in one cooperative launch: 324 blocks of the down
/// projection, a grid barrier, then 320 blocks of the up projection and mixture.
__global__ __launch_bounds__(128, 6) void hc_down_up_four_kernel(const bf16* norm,
    const bf16* down, const uint4* up, bf16* low, bf16* injection, bf16* out) {
    cudaTriggerProgrammaticLaunchCompletion();
    auto grid = cooperative_groups::this_grid();
    if (blockIdx.x < 324) hc_down_four<true>(norm, down, low, injection);
    else cudaGridDependencySynchronize();
    grid.sync();
    if (blockIdx.x < H / 8) hc_up_mix_packed_four<2>(low, up, norm, out);
}

}  // namespace qsa
