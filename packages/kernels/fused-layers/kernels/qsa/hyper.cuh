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
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(weight);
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

/// Dynamic shared memory for `hc_up_mix_wsmem_kernel`: 40 KB of preloaded `up_tiles` for 16
/// channels (4 warps × 20 K-tiles × 32 lanes × 16 B) plus a 32-token × 320-BF16 staging tile
/// (16B-aligned padded stride `HR/2 + 4 = 164` u32s, reused for coalesced `norm`/`out` staging).
constexpr int HC_UP_WSMEM_BYTES = 40960 + 32 * (HR / 2 + 4) * int(sizeof(unsigned));

/// Multi-token fused up projection and stream mixture (`rows > 4`, any `rows >= 1`).
///
/// One 128-thread CTA per 16 output channels (`grid.x = H / 16 = 160`, `grid.y = y_splits <= 8`)
/// preloads its 40 KB of immutable `up_tiles` into shared memory before
/// `cudaGridDependencySynchronize()`, eliminating K-split warp synchronization and reducing each
/// warp's full `K = 320` dot product in registers over 32-token tiles (`4 × m16n8k16`) with
/// 16-byte coalesced `low`, `norm`, and `out` global transfers.
__global__ __launch_bounds__(128) void hc_up_mix_wsmem_kernel(
    const bf16* low, const uint4* up_weight, const bf16* norm, bf16* out, int rows) {
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(up_weight);
    constexpr int BN_GROUPS = 4;
    constexpr int BN = BN_GROUPS * 8;
    constexpr int LOW_STRIDE = HR / 2 + 4;  // 164 u32s = 656 B (16B aligned + avoids bank conflicts)
    extern __shared__ __align__(128) uint8_t hc_up_smem[];
    uint4* w_smem = reinterpret_cast<uint4*>(hc_up_smem);
    unsigned* low_smem = reinterpret_cast<unsigned*>(hc_up_smem + 40960);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = lane >> 2;
    const int ch_block = int(blockIdx.x);
    const int cg = ch_block * 4 + warp;

    // Preload all 20 K-tiles of this warp's 4-channel group before waiting on step-produced `low`.
    #pragma unroll
    for (int kt = 0; kt < 20; ++kt) {
        const uint4* ptr = up_weight + (cg * 20 + kt) * 32 + lane;
        uint4 v;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        w_smem[(warp * 20 + kt) * 32 + lane] = v;
    }

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    const int num_y = int(gridDim.y);
    const int total_chunks = (rows + BN - 1) / BN;
    const int ch_base = ch_block * 16;
    const int part = m & 3;
    const uint4* low_u4 = reinterpret_cast<const uint4*>(low);

    for (int chunk = int(blockIdx.y); chunk < total_chunks; chunk += num_y) {
        const int n_base = chunk * BN;
        const int active_rows = min(BN, rows - n_base);

        // Coalesced 16-byte copy of `low[n_base..n_base+active_rows, 0..319]` (`40` uint4s/row).
        for (int idx = tid; idx < active_rows * 40; idx += 128) {
            int r = idx / 40;
            int u = idx % 40;
            reinterpret_cast<uint4*>(low_smem + r * LOW_STRIDE + u * 4)[0] =
                low_u4[int64_t(n_base + r) * 40 + u];
        }
        if (active_rows < BN) {
            for (int idx = tid + active_rows * 40; idx < BN * 40; idx += 128) {
                int r = idx / 40;
                int u = idx % 40;
                reinterpret_cast<uint4*>(low_smem + r * LOW_STRIDE + u * 4)[0] = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        // Preserve the exact 4-quarter K-reduction tree `((p0 + p1) + (p2 + p3))` of the
        // 4-warp reference so `hc_up_mix_wsmem_kernel` is 0-ULP bit-exact across all rows.
        float sum01[BN_GROUPS][4];
        float sum23[BN_GROUPS][4];
        #pragma unroll
        for (int kw = 0; kw < 4; ++kw) {
            float p[BN_GROUPS][4] = {};
            #pragma unroll
            for (int tile = 0; tile < 5; ++tile) {
                int kt = kw * 5 + tile;
                uint4 a = w_smem[(warp * 20 + kt) * 32 + lane];
                int k = kt * 8 + (lane & 3);
                #pragma unroll
                for (int g = 0; g < BN_GROUPS; ++g) {
                    const unsigned* rp = low_smem + (g * 8 + m) * LOW_STRIDE + k;
                    unsigned b0 = rp[0];
                    unsigned b1 = rp[4];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(p[g][0]), "+f"(p[g][1]), "+f"(p[g][2]), "+f"(p[g][3])
                        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
                }
            }
            if (kw == 0) {
                #pragma unroll
                for (int g = 0; g < BN_GROUPS; ++g)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sum01[g][j] = p[g][j];
            } else if (kw == 1) {
                #pragma unroll
                for (int g = 0; g < BN_GROUPS; ++g)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sum01[g][j] += p[g][j];
            } else if (kw == 2) {
                #pragma unroll
                for (int g = 0; g < BN_GROUPS; ++g)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sum23[g][j] = p[g][j];
            } else {
                #pragma unroll
                for (int g = 0; g < BN_GROUPS; ++g)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sum23[g][j] += p[g][j];
            }
        }
        __syncthreads();

        // Reuse `low_smem` for coalesced `norm` (`32*4*16` BF16 = 4 KB) and `out` (`32*16` BF16 = 1 KB).
        bf16* norm_smem = reinterpret_cast<bf16*>(low_smem);
        bf16* out_smem = norm_smem + BN * 4 * 16;
        for (int idx = tid; idx < active_rows * 4 * 2; idx += 128) {
            int rp = idx >> 1;
            int half = idx & 1;
            int r = rp >> 2;
            int p = rp & 3;
            reinterpret_cast<uint4*>(norm_smem)[idx] = *reinterpret_cast<const uint4*>(
                norm + (int64_t(n_base + r) * 4 + p) * H + ch_base + half * 8);
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < BN_GROUPS; ++g) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int r = g * 8 + (lane & 3) * 2 + (j & 1);
                int local_ch = warp * 4 + (lane >> 4) + (j >> 1) * 2;
                float val = 0.f;
                if (r < active_rows) {
                    float sum = sum01[g][j] + sum23[g][j];
                    val = sigmoid(float(__float2bfloat16_rn(sum)))
                        * float(norm_smem[(r * 4 + part) * 16 + local_ch]);
                }
                float h1 = __shfl_down_sync(0xffffffffu, val, 4, 16);
                float h2 = __shfl_down_sync(0xffffffffu, val, 8, 16);
                float h3 = __shfl_down_sync(0xffffffffu, val, 12, 16);
                if ((lane & 15) < 4 && r < active_rows) {
                    out_smem[r * 16 + local_ch] =
                        __float2bfloat16_rn((((val + h1) + h2) + h3) * 0.25f);
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < active_rows * 2; idx += 128) {
            int r = idx >> 1;
            int half = idx & 1;
            *reinterpret_cast<uint4*>(out + int64_t(n_base + r) * H + ch_base + half * 8) =
                reinterpret_cast<const uint4*>(out_smem)[idx];
        }
        if (chunk + num_y < total_chunks) __syncthreads();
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
            asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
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

/// Split-K Blackwell `tcgen05` 2D-TMA PDL down projection (`[rows, 10240] @ [324, 10240]^T ->
/// partial [rows, KSplits, 336]` F32) for all multi-row steps (`4 < rows <= 256`).
///
/// Preloads all `Stages` immutable weight tiles via 2D TMA before `cudaGridDependencySynchronize()`
/// so HBM weight fetch overlaps `combine_norm_vector_kernel`, eliminates all non-PDL cuBLASLt
/// barriers across `hc_down`, and defers `cudaTriggerProgrammaticLaunchCompletion()` until TMEM
/// accumulation completes so `hc_low_reduce_kernel` does not steal SM residency.
template<int BN, int Stages, int KSplits>
__global__ __launch_bounds__(128) void hc_down_tcgen05_splitk_kernel(
    const __grid_constant__ CUtensorMap w_map,
    const __grid_constant__ CUtensorMap x_map,
    float* partial, int rows) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    using namespace cute;
    constexpr int BM = 64;
    constexpr int K_TOTAL = HC * H;                 // 10240
    constexpr int K_TILES = (K_TOTAL / KSplits) / 64;
    constexpr int A_BYTES = BM * 64 * 2;
    constexpr int B_BYTES = BN * 64 * 2;
    constexpr int TMEM_COLS = BN < 32 ? 32 : BN;

    using S = o_proj_fused::Shared<BM, BN, Stages>;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<S*>(smem_raw);
    using Mma = typename S::Mma;
    using LA = typename S::LA;
    using LB = typename S::LB;

    const int tid = int(threadIdx.x);
    const int m0 = int(blockIdx.x) * BM;
    const int ks = int(blockIdx.y);
    const int n0 = int(blockIdx.z) * BN;
    const int k0 = ks * (K_TOTAL / KSplits);

    TMEM::Allocator1Sm allocator;
    if (tid < 32) {
        allocator.allocate(TMEM_COLS, &sm.tmem);
        allocator.release_allocation_lock();
    }
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            initialize_barrier(sm.a_ready[s], 1);
            initialize_barrier(sm.b_ready[s], 1);
            initialize_barrier(sm.empty[s], 1);
        }
        initialize_barrier(sm.mma_done, 1);
    }
    __syncthreads();

    // Preload immutable `hc_down` weight tiles before waiting on `combine_norm_vector_kernel`.
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            set_barrier_transaction_bytes(sm.a_ready[s], A_BYTES);
            o_proj_fused::tma_load_2d(sm.a[s].begin(), &w_map, sm.a_ready[s], k0 + s * 64, m0);
        }
    }

    cudaGridDependencySynchronize();

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            set_barrier_transaction_bytes(sm.b_ready[s], B_BYTES);
            o_proj_fused::tma_load_2d(sm.b[s].begin(), &x_map, sm.b_ready[s], k0 + s * 64, n0);
        }
    }

    Mma mma;
    auto cta = mma.get_slice(0);
    auto partition = cta.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    auto acc = cta.make_fragment_C(partition);
    acc.data() = sm.tmem;

    if (tid < 32) {
        mma.accumulate_ = UMMA::ScaleOut::Zero;
        #pragma unroll 1
        for (int kt = 0; kt < K_TILES; ++kt) {
            const int slot = kt % Stages;
            const int ph = (kt / Stages) & 1;
            wait_barrier(sm.a_ready[slot], ph);
            wait_barrier(sm.b_ready[slot], ph);
            auto sa = make_tensor(make_smem_ptr(sm.a[slot].begin()), LA{});
            auto sb = make_tensor(make_smem_ptr(sm.b[slot].begin()), LB{});
            auto ra = cta.make_fragment_A(sa);
            auto rb = cta.make_fragment_B(sb);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                gemm(mma, ra(_, _, kk), rb(_, _, kk), acc);
                mma.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sm.empty[slot]);
        }
        cutlass::arch::umma_arrive(&sm.mma_done);
    } else if (tid == 32) {
        #pragma unroll 1
        for (int kt = Stages; kt < K_TILES; ++kt) {
            const int slot = kt % Stages;
            const int eph = ((kt - Stages) / Stages) & 1;
            wait_barrier(sm.empty[slot], eph);
            set_barrier_transaction_bytes(sm.a_ready[slot], A_BYTES);
            o_proj_fused::tma_load_2d(sm.a[slot].begin(), &w_map, sm.a_ready[slot], k0 + kt * 64, m0);
            set_barrier_transaction_bytes(sm.b_ready[slot], B_BYTES);
            o_proj_fused::tma_load_2d(sm.b[slot].begin(), &x_map, sm.b_ready[slot], k0 + kt * 64, n0);
        }
    }

    wait_barrier(sm.mma_done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    auto write_vals = [&](auto t2r) {
        auto sl = t2r.get_slice(tid);
        auto coords = sl.partition_D(partition);
        auto vals = make_tensor<float>(shape(coords));
        copy(t2r, sl.partition_S(acc), vals);
        cutlass::arch::fence_view_async_tmem_load();
        #pragma unroll
        for (int i = 0; i < size(vals); ++i) {
            const int m = m0 + get<0>(coords(i));
            const int n = n0 + get<1>(coords(i));
            if (n < rows && m < HC_DOWN_ROWS) {
                partial[(int64_t(n) * KSplits + ks) * 336 + m] = vals(i);
            }
        }
    };
    if constexpr (BN == 32) write_vals(make_tmem_copy(SM100_TMEM_LOAD_16dp256b4x{}, acc));
    else write_vals(make_tmem_copy(SM100_TMEM_LOAD_16dp256b8x{}, acc));

    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (tid < 32) allocator.free(sm.tmem, TMEM_COLS);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#endif
}

/// Split-K PDL down projection (`[rows, 10240] @ [324, 10240]^T -> partial [rows, K_SPLITS, 336]`)
/// for medium batch sizes (`4 < rows <= 64`): each CTA preloads 32 KB of immutable `weight` into
/// shared memory before `cudaGridDependencySynchronize()`, hiding HBM weight fetch behind
/// `combine_norm_vector_kernel` and eliminating the non-PDL cuBLASLt GEMM.
template<int K_SPLITS, int RowsPerZ>
__global__ __launch_bounds__(256, 2) void hc_down_splitk_kernel(
    const bf16* x, const bf16* weight, float* partial, int rows) {
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(weight);
    constexpr int HC_K = HC * H;                 // 10240
    constexpr int K_PER_CTA = HC_K / K_SPLITS;   // 1024
    constexpr int K_PER_WARP = K_PER_CTA / 8;    // 128 BF16 = 8 k-tiles of 16
    constexpr int W_STRIDE_U32 = 68;             // 64 + 4 pad (16B aligned, bank-conflict free)
    constexpr int GROUPS = RowsPerZ / 8;

    __shared__ __align__(128) uint32_t w_smem[8][16][W_STRIDE_U32];

    const int m_tile = int(blockIdx.x);   // 0..20
    const int k_split = int(blockIdx.y);  // 0..K_SPLITS-1
    const int row0 = int(blockIdx.z) * RowsPerZ;
    if (row0 >= rows) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = m_tile * 16;
    const int k_warp = k_split * K_PER_CTA + warp * K_PER_WARP;

    // Preload all 32 KB of immutable `weight` before waiting on `combine_norm_vector_kernel`.
    #pragma unroll
    for (int r = 0; r < 16; r += 2) {
        const int rr = r + (lane >> 4);
        const int u = lane & 15;
        const int nn = n0 + rr;
        const bool v = nn < HC_DOWN_ROWS;
        const bf16* src = weight + int64_t(v ? nn : 0) * HC_K + k_warp + u * 8;
        const uint32_t dst_addr = uint32_t(__cvta_generic_to_shared(&w_smem[warp][rr][u * 4]));
        const int bytes = v ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(dst_addr), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int m = lane >> 2;
    const int k_col = lane & 3;
    float c[GROUPS][4];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g)
        #pragma unroll
        for (int j = 0; j < 4; ++j) c[g][j] = 0.f;

    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int ko = kt * 8 + k_col;
        const uint32_t a0 = w_smem[warp][m][ko];
        const uint32_t a1 = w_smem[warp][m + 8][ko];
        const uint32_t a2 = w_smem[warp][m][ko + 4];
        const uint32_t a3 = w_smem[warp][m + 8][ko + 4];
        const int gk = (k_warp >> 1) + ko;
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const int r_in = row0 + g * 8 + m;
            const uint32_t* xp = x_u32 + int64_t(r_in < rows ? r_in : 0) * (HC_K / 2) + gk;
            const uint32_t b0 = (r_in < rows) ? xp[0] : 0u;
            const uint32_t b1 = (r_in < rows) ? xp[4] : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[g][0]), "+f"(c[g][1]), "+f"(c[g][2]), "+f"(c[g][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(w_smem);
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) red[(warp * 4 + j) * 32 + lane] = c[g][j];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s0 = red[(0 * 4 + j) * 32 + lane] + red[(1 * 4 + j) * 32 + lane];
                float s1 = red[(2 * 4 + j) * 32 + lane] + red[(3 * 4 + j) * 32 + lane];
                float s2 = red[(4 * 4 + j) * 32 + lane] + red[(5 * 4 + j) * 32 + lane];
                float s3 = red[(6 * 4 + j) * 32 + lane] + red[(7 * 4 + j) * 32 + lane];
                float sum = (s0 + s1) + (s2 + s3);
                const int r_out = row0 + g * 8 + (lane & 3) * 2 + (j & 1);
                const int col = n0 + m + (j >> 1) * 8;
                if (r_out < rows && col < HC_DOWN_ROWS) {
                    partial[(int64_t(r_out) * K_SPLITS + k_split) * 336 + col] = sum;
                }
            }
        }
        __syncthreads();
    }
}

/// Reduces the `K_SPLITS` partials from `hc_down_splitk_kernel` into `low` (`silu(x * 0.25)`) and
/// `injection` (`x`) in one PDL launch, allowing `hc_up_mix_wsmem_kernel` to start preloading its
/// 40 KB of up-projection tiles immediately.
template<int K_SPLITS>
__global__ __launch_bounds__(160, 6) void hc_low_reduce_kernel(
    const float* partial, bf16* low, bf16* injection, int rows) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const float* base = partial + int64_t(row) * K_SPLITS * 336;
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int ks = 0; ks < K_SPLITS; ++ks) {
        const float2 v = *reinterpret_cast<const float2*>(base + ks * 336 + tid * 2);
        a += v.x;
        b += v.y;
    }
    reinterpret_cast<uint32_t*>(low + int64_t(row) * HR)[tid] =
        pack_bf16_pair(silu(a * .25f), silu(b * .25f));
    if (tid < 2) {
        float c0 = 0.f, c1 = 0.f;
        #pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) {
            const float2 v = *reinterpret_cast<const float2*>(base + ks * 336 + HR + tid * 2);
            c0 += v.x;
            c1 += v.y;
        }
        reinterpret_cast<uint32_t*>(injection + int64_t(row) * HC)[tid] = pack_bf16_pair(c0, c1);
    }
}

/// Fused four-token hyper-connection (`combine_norm_vector` + `hc_down` + `hc_up_mix`) in one
/// cooperative PDL launch (`dim3(324), dim3(128)`): preloads 256-bit streaming `hc_down` weights
/// on all 324 CTAs and `hc_norm` on CTAs `0..15` before `griddepcontrol.wait`, runs the residual
/// fold + RMSNorm on CTAs `0..15`, then `hc_down` (256-bit loads) and `hc_up_mix_packed_four<2>`.
__global__ __launch_bounds__(128, 4) void hc_fused_four_kernel(
    const bf16* hidden, const bf16* block, const bf16* inj, const bf16* norm_w,
    bf16* next, bf16* norm_out, int inj_stride, int tokens,
    const bf16* down_w, const uint4* up_w, bf16* low, bf16* injection, bf16* mixed) {
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(norm_w);
    EVOSERVE_PDL_CONSTANT(down_w);
    struct alignas(32) u64x4 { uint64_t a, b, c, d; };
    cudaTriggerProgrammaticLaunchCompletion();
    auto grid = cooperative_groups::this_grid();
    const int bid = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Preload immutable `norm_w` (CTAs 0..15) and all 5 x 256-bit chunks of `down_w` (all 324 CTAs)
    // before waiting on the preceding layer/block output.
    constexpr int NormTiles = H / (128 * 4);
    uint2 nw[NormTiles];
    if (bid < 16) {
        const int row = bid / HC, part = bid % HC;
        if (row < tokens) {
            #pragma unroll
            for (int t = 0; t < NormTiles; ++t) {
                int d = (t * 128 + tid) * 4;
                nw[t] = *reinterpret_cast<const uint2*>(norm_w + part * H + d);
            }
        }
    }
    u64x4 dw[5];
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int k = (t * 128 + tid) * 16;
        asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
            : "=l"(dw[t].a), "=l"(dw[t].b), "=l"(dw[t].c), "=l"(dw[t].d)
            : "l"(down_w + int64_t(bid) * 10240 + k));
    }

    cudaGridDependencySynchronize();

    // Stage 0: residual fold + centred RMSNorm on CTAs 0..15 (exact match to `combine_norm_vector_kernel`).
    if (bid < 16) {
        const int row = bid / HC, part = bid % HC;
        if (row >= tokens) {
            #pragma unroll
            for (int t = 0; t < NormTiles; ++t) {
                int d = (t * 128 + tid) * 4;
                *reinterpret_cast<uint2*>(next + (row * HC + part) * H + d) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(norm_out + (row * HC + part) * H + d) = make_uint2(0, 0);
            }
        } else {
            const bool has_block = (block != nullptr && inj != nullptr);
            float gain = has_block ? 2.f * sigmoid(float(inj[row * inj_stride + part]) * .25f) : 0.f;
            uint2 h[NormTiles], b[NormTiles];
            #pragma unroll
            for (int t = 0; t < NormTiles; ++t) {
                int d = (t * 128 + tid) * 4;
                h[t] = *reinterpret_cast<const uint2*>(hidden + (row * HC + part) * H + d);
                b[t] = has_block ? *reinterpret_cast<const uint2*>(block + row * H + d) : make_uint2(0, 0);
            }
            float values[NormTiles][4], sum = 0.f;
            #pragma unroll
            for (int t = 0; t < NormTiles; ++t) {
                uint2 rounded = h[t];
                if (has_block) {
                    float2 h0 = unpack_bf16_pair(h[t].x), h1 = unpack_bf16_pair(h[t].y);
                    float2 b0 = unpack_bf16_pair(b[t].x), b1 = unpack_bf16_pair(b[t].y);
                    rounded = make_uint2(pack_bf16_pair(h0.x + b0.x * gain, h0.y + b0.y * gain),
                                         pack_bf16_pair(h1.x + b1.x * gain, h1.y + b1.y * gain));
                }
                float2 v0 = unpack_bf16_pair(rounded.x), v1 = unpack_bf16_pair(rounded.y);
                values[t][0] = v0.x; values[t][1] = v0.y;
                values[t][2] = v1.x; values[t][3] = v1.y;
                #pragma unroll
                for (int j = 0; j < 4; ++j) sum = fmaf(values[t][j], values[t][j], sum);
                int d = (t * 128 + tid) * 4;
                *reinterpret_cast<uint2*>(next + (row * HC + part) * H + d) = rounded;
            }
            __shared__ float nsums[4];
            float inv = rsqrtf(block_sum(sum, nsums) / H + 1.e-6f);
            #pragma unroll
            for (int t = 0; t < NormTiles; ++t) {
                float2 w0 = unpack_bf16_pair(nw[t].x), w1 = unpack_bf16_pair(nw[t].y);
                uint2 result = make_uint2(
                    pack_bf16_pair(values[t][0] * inv * (1.f + w0.x), values[t][1] * inv * (1.f + w0.y)),
                    pack_bf16_pair(values[t][2] * inv * (1.f + w1.x), values[t][3] * inv * (1.f + w1.y)));
                int d = (t * 128 + tid) * 4;
                *reinterpret_cast<uint2*>(norm_out + (row * HC + part) * H + d) = result;
            }
        }
    }
    grid.sync();

    // Stage 1: down projection over four rows using preloaded 256-bit weights and 256-bit input loads.
    float even[4] = {}, odd[4] = {};
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int k = (t * 128 + tid) * 16;
        uint32_t w8[8] = {
            uint32_t(dw[t].a), uint32_t(dw[t].a >> 32),
            uint32_t(dw[t].b), uint32_t(dw[t].b >> 32),
            uint32_t(dw[t].c), uint32_t(dw[t].c >> 32),
            uint32_t(dw[t].d), uint32_t(dw[t].d >> 32),
        };
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = unpack_bf16_pair(w8[j]);

        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            u64x4 xv;
            asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                : "=l"(xv.a), "=l"(xv.b), "=l"(xv.c), "=l"(xv.d)
                : "l"(norm_out + row * 10240 + k));
            uint32_t x8[8] = {
                uint32_t(xv.a), uint32_t(xv.a >> 32),
                uint32_t(xv.b), uint32_t(xv.b >> 32),
                uint32_t(xv.c), uint32_t(xv.c >> 32),
                uint32_t(xv.d), uint32_t(xv.d >> 32),
            };
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 af = unpack_bf16_pair(x8[j]);
                even[row] = fmaf(af.x, wf[j].x, even[row]);
                odd[row] = fmaf(af.y, wf[j].y, odd[row]);
            }
        }
    }
    __shared__ float dsums[4][4];
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        float s = warp_sum(even[row] + odd[row]);
        if ((tid & 31) == 0) dsums[row][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 4) {
        int row = tid;
        float val = (dsums[row][0] + dsums[row][1]) + (dsums[row][2] + dsums[row][3]);
        if (bid < 320) low[row * 320 + bid] = __float2bfloat16_rn(silu(val * .25f));
        else injection[row * 4 + bid - 320] = __float2bfloat16_rn(val);
    }

    grid.sync();
    // Stage 2: up projection and stream mixture on CTAs 0..319.
    if (bid < H / 8) hc_up_mix_packed_four<2>(low, up_w, norm_out, mixed);
}

}  // namespace qsa
