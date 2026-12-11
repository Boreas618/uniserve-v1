// SPDX-License-Identifier: Apache-2.0
//
// The MoE block's routing and its combine: the router's logits and the shared expert's gate/up
// products (one product by the `[GATE_ROWS, 2560]` gate matrix), the exact top ten experts a token
// takes with the softmax over their logits, the NVFP4 quantization of the block's input, and the
// sum of the ten routed products, the shared expert's product gated by its sigmoid, and the
// all-reduce over the ranks.
//
//   logits = x · gateᵀ                    [512 router | ED gate | ED up | 1 shared gate | pad]
//   routes = top 10 of logits[:512],  weights = softmax over those ten
//   shared = (silu(g) · u) · shared_downᵀ · sigmoid(logits[512 + 2 ED])
//   out    = all_reduce(Σ_k weight_k · second_scale_e · routed_k + shared)
//
// The quantization of `x` uses the experts' input global scale (`first_scales[513]`): a block of
// 16 values takes the E4M3 scale `max|x| / 6 / global`, its values the nearest E2M1 code of
// `x / (scale · global)`. A routed product is FP32 before its scale; `second_scales[e]` is
// expert `e`'s weight scale times the intermediate's global scale.

#pragma once

namespace qsa {

/// The entries of the experts' first scales past the 512 experts' (`fp4.h`): the global scale
/// of the activation between the two products, then of the block's input.
constexpr int INTERMEDIATE_GLOBAL = 512, INPUT_GLOBAL = 513, FIRST_SCALES = 514;

__device__ __forceinline__ float max16(float x) {
    #pragma unroll
    for (int delta = 8; delta; delta >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, delta, 16));
    return x;
}

__device__ __forceinline__ unsigned fp4_code(float v, float scale) {
    float a = fminf(fabsf(v) / fmaxf(scale, 1.e-20f), 6.f);
    unsigned c = (a > .25f) + (a > .75f) + (a > 1.25f) + (a > 1.75f)
                 + (a > 2.5f) + (a > 3.5f) + (a > 5.f);
    return c | (v < 0.f ? 8 : 0);
}

/// One 256-value tile of row `row` of `x` into NVFP4 codes and E4M3 block scales.
__device__ __forceinline__ void route_quantize(const bf16* x, const float* first_scales,
    uint8_t* packed, fp8* sf, int row, int tile) {
    int d = tile * 256 + threadIdx.x;
    const float global = first_scales[INPUT_GLOBAL];
    float value = float(x[row * H + d]);
    fp8 block_scale(fminf(max16(fabsf(value)) / 6.f / global, 448.f));
    unsigned code = fp4_code(value, float(block_scale) * global);
    unsigned next = __shfl_down_sync(0xffffffff, code, 1);
    if ((d & 1) == 0) packed[row * (H / 2) + d / 2] = code | (next << 4);
    if ((d & 15) == 0) sf[row * (H / 16) + d / 16] = block_scale;
}

__global__ void route_quantize_kernel(const bf16* x, const float* first_scales, uint8_t* packed,
    fp8* sf, int* counts) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    route_quantize(x, first_scales, packed, sf, blockIdx.x, blockIdx.y);
    // Zero `counts[0..EXPERTS]` inside the quantize pass so `route_cutoff_kernel` follows directly
    // via PDL without a separate `cudaMemsetAsync` barrier. Grid y-dim is `H / 256 == 10 >= 3`.
    if (blockIdx.x == 0) {
        if (blockIdx.y < 2) counts[blockIdx.y * 256 + threadIdx.x] = 0;
        else if (blockIdx.y == 2 && threadIdx.x == 0) counts[EXPERTS] = 0;
    }
}

}  // namespace qsa

namespace qsa_routing {
using qsa::bf16;

// Find the exact top-ten set, then normalize only those ten logits. Their internal order is free;
// each route carries its own expert and weight.
__device__ __forceinline__ void route_cutoff(const float* logits, int* counts,
    int* route_rows, int* route_slots, float* route_weights, int* active,
    int* slot_experts, int* slot_indices, bf16* shared_mid,
    int rows, int stride, const float* second_scales = nullptr, float* route_scales = nullptr) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int histogram[256], selected_rank, selected_count;
    __shared__ unsigned selected_prefix;
    __shared__ float top_values[10];
    __shared__ int top_experts[10];
    int row = blockIdx.x, lane = threadIdx.x % 32;
    float keys[2]; unsigned ordered[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        keys[j] = logits[row * stride + threadIdx.x + j * 256];
        unsigned bits = __float_as_uint(keys[j]);
        ordered[j] = keys[j] == keys[j]
            ? bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u) : 0xffffffffu;
    }
    unsigned prefix = 0, mask = 0;
    int rank = 9;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            bool matches = (ordered[j] & mask) == prefix;
            unsigned participants = __ballot_sync(0xffffffff, matches);
            if (matches) {
                int digit = (ordered[j] >> shift) & 255;
                unsigned peers = __match_any_sync(participants, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(histogram + digit, __popc(peers));
            }
        }
        __syncthreads();
        int digit = 255 - threadIdx.x, count = histogram[digit], preceding;
        Scan(scan).ExclusiveSum(count, preceding);
        if (rank >= preceding && rank < preceding + count) {
            selected_prefix = prefix | (unsigned(digit) << shift);
            selected_rank = rank - preceding;
            selected_count = count;
        }
        __syncthreads();
        prefix = selected_prefix;
        rank = selected_rank;
        mask |= 255u << shift;
        if (selected_count == 1) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                if ((ordered[j] & mask) == prefix) atomicExch(&selected_prefix, ordered[j]);
            __syncthreads();
            prefix = selected_prefix;
            break;
        }
    }
    int greater = 0, equal = 0;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        greater += ordered[j] > prefix;
        equal += ordered[j] == prefix;
    }
    int greater_offset, greater_total, equal_offset;
    Scan(scan).ExclusiveSum(greater, greater_offset, greater_total);
    __syncthreads();
    Scan(scan).ExclusiveSum(equal, equal_offset);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int destination = -1;
        if (ordered[j] > prefix) destination = greater_offset++;
        else if (ordered[j] == prefix) {
            int tie = equal_offset++;
            if (tie < 10 - greater_total) destination = greater_total + tie;
        }
        if (destination >= 0) {
            top_values[destination] = keys[j];
            top_experts[destination] = threadIdx.x + j * 256;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float value = lane < 10 ? top_values[lane] : -CUDART_INF_F;
        float maximum = value;
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
        float numerator = lane < 10 ? __expf(value - maximum) : 0.f;
        float denominator = numerator;
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            denominator += __shfl_xor_sync(0xffffffff, denominator, delta);
        if (lane < 10) {
            int expert = top_experts[lane], index = atomicAdd(counts + expert, 1);
            if (index == 0) active[atomicAdd(counts + 512, 1)] = expert;
            int slot = row * 10 + lane;
            route_rows[expert * rows + index] = row;
            route_slots[expert * rows + index] = slot;
            slot_experts[slot] = expert;
            slot_indices[slot] = index;
            route_weights[slot] = numerator / denominator;
            if (route_scales) route_scales[slot] = second_scales[expert];
        }
    }
    // The shared expert's activation: its gate logits follow the router's, its up logits the gate's.
    static_assert(qsa::ED <= 256, "a thread a shared column");
    if (threadIdx.x < qsa::ED) {
        float a = logits[row * stride + qsa::EXPERTS + threadIdx.x];
        float b = logits[row * stride + qsa::EXPERTS + qsa::ED + threadIdx.x];
        shared_mid[row * qsa::ED + threadIdx.x] = __float2bfloat16_rn(
            (a * (1.f / (1.f + __expf(-a)))) * b);
    }
}

__global__ void route_cutoff_kernel(const float* logits, int* counts,
    int* route_rows, int* route_slots, float* route_weights, int* active,
    int* slot_experts, int* slot_indices, bf16* shared_mid,
    int rows, int stride, const float* second_scales, float* route_scales) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    route_cutoff(logits, counts, route_rows, route_slots, route_weights, active,
        slot_experts, slot_indices, shared_mid, rows, stride, second_scales, route_scales);
}
}  // namespace qsa_routing

namespace qsa {

/// The 16-column tiles of the router's product, and the blocks of the four-token step's launch:
/// every tile's block (53 at 840 rows, 43 at 680), and at least the four routing blocks and the
/// 40 quantization blocks after them.
constexpr int GATE_TILES = (GATE_ROWS + 15) / 16;
constexpr int GATE_FOUR_QUANTIZED = 4 + 4 * (H / 256);
constexpr int GATE_FOUR_BLOCKS = GATE_TILES > GATE_FOUR_QUANTIZED ? GATE_TILES : GATE_FOUR_QUANTIZED;

/// The router's product, the routes and the quantized input of a four-token step, one
/// cooperative launch: `GATE_TILES` blocks of the dense product, a grid barrier, then four blocks
/// of routing beside 40 blocks of quantization.
__global__ __launch_bounds__(256, 2) void gate_route_quantize_four_kernel(
    const bf16* x, const uint4* weight, float* logits, int* counts,
    int* route_rows, int* route_slots, float* route_weights, int* active,
    int* slot_experts, int* slot_indices, bf16* shared_mid,
    uint8_t* packed, fp8* sf, const float* first_scales) {
    // Model parameters read before the dependency wait.
    HLSE_PDL_CONSTANT(weight);
    auto grid = cooperative_groups::this_grid();
    int index = blockIdx.x * 256 + threadIdx.x;
    if constexpr (GATE_TILES >= GATE_FOUR_BLOCKS) {
        dense_four_body<2560, true, true>(x, weight, logits, GATE_ROWS);
    } else if (blockIdx.x < GATE_TILES) {
        dense_four_body<2560, true, true>(x, weight, logits, GATE_ROWS);
    } else {
        // A quantization block past the product's tiles: the same trigger and dependency wait,
        // before it reads the step's input.
        cudaTriggerProgrammaticLaunchCompletion();
        cudaGridDependencySynchronize();
    }
    // The step's earlier kernels may still read this storage until the programmatic dependency
    // completes; the counts are zeroed after it.
    if (index <= EXPERTS) counts[index] = 0;
    grid.sync();
    if (blockIdx.x < 4)
        qsa_routing::route_cutoff(logits, counts, route_rows, route_slots, route_weights,
            active, slot_experts, slot_indices, shared_mid, 4, GATE_ROWS);
    if (blockIdx.x >= 4 && blockIdx.x < GATE_FOUR_QUANTIZED) {
        int tile = blockIdx.x - 4;
        route_quantize(x, first_scales, packed, sf, tile / 10, tile % 10);
    }
}

/// The same for a step of 32 tokens: four row groups of eight tokens (`GATE_TILES` blocks each),
/// then the 32 tokens' routes and each route's down scale.
__global__ __launch_bounds__(256, 2) void gate_route_quantize_thirtytwo_kernel(
    const bf16* x, const uint4* weight, float* logits, int* counts,
    int* route_rows, int* route_slots, float* route_weights, int* active,
    int* slot_experts, int* slot_indices, bf16* shared_mid,
    uint8_t* packed, fp8* sf, const float* first_scales, const float* second_scales,
    float* route_scales) {
    // Model parameters read before the dependency wait.
    HLSE_PDL_CONSTANT(weight);
    auto grid = cooperative_groups::this_grid();
    int linear = blockIdx.y * gridDim.x + blockIdx.x;
    int index = linear * 256 + threadIdx.x;
    dense_four_body<2560, true, true, 8>(x + blockIdx.y * 8 * H, weight,
        logits + blockIdx.y * 8 * GATE_ROWS, GATE_ROWS);
    // Zero counts only after the programmatic dependency wait inside `dense_four_body`.
    if (index <= EXPERTS) counts[index] = 0;
    grid.sync();
    static_assert(GATE_TILES >= 32, "a routing block a token");
    if (blockIdx.y == 0 && blockIdx.x < 32)
        qsa_routing::route_cutoff(logits, counts, route_rows, route_slots, route_weights,
            active, slot_experts, slot_indices, shared_mid, 32, GATE_ROWS, second_scales,
            route_scales);
    for (int tile = linear; tile < 320; tile += gridDim.x * gridDim.y) {
        route_quantize(x, first_scales, packed, sf, tile / 10, tile % 10);
        __syncthreads();
    }
}

/// The combine of a step of any token count (`rows > 4`) with fused shared-expert down projection
/// and Lamport all-reduce: preloads immutable `shared_weight[c0..c0+15, 0..ED-1]` before PDL wait,
/// computes `shared_mid @ shared_weight^T` via `m16n8k16` MMAs, combines with the 10 routed
/// experts across all 32 warp lanes, immediately broadcasts each row-group over NVSwitch so
/// transit overlaps subsequent row-groups and previous-buffer clearing, then sums all `RANKS`
/// ranks in canonical `(0, 1, ..., RANKS - 1)` order.
__global__ __launch_bounds__(128, 6) void expert_reduce_shared_packed_collective_kernel(
    const bf16* shared_mid, const bf16* shared_weight,
    const float* routed, const float* weights, const float* gate,
    const float* route_scales, uint4* output, int rows, int gate_stride,
    uint8_t* multicast, uint8_t* unicast, uint32_t* state, uint64_t stride, int rank) {
    // Model parameters read before the dependency wait.
    HLSE_PDL_CONSTANT(shared_weight);
    // A weight row's `ED / 2` words and four of padding, so the rows of a fragment fall in
    // distinct banks.
    constexpr int W_STRIDE_U32 = ED / 2 + 4;
    constexpr int W_ROW_PACKS = ED / 8;
    static_assert(ED % 16 == 0, "whole 16-deep MMA steps");
    __shared__ __align__(128) uint32_t w_smem[16][W_STRIDE_U32];
    __shared__ __align__(128) float sh_tile[4][8][17];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = int(blockIdx.x) * 16;

    // Preload the block's 16 rows of immutable `shared_weight` (5 KB at 160 columns) while the
    // routed experts finish.
    for (int idx = tid; idx < 16 * W_ROW_PACKS; idx += 128) {
        const int c = idx / W_ROW_PACKS;
        const int u = idx % W_ROW_PACKS;
        uint4 v = reinterpret_cast<const uint4*>(shared_weight + int64_t(c0 + c) * ED)[u];
        reinterpret_cast<uint4*>(&w_smem[c][u * 4])[0] = v;
    }
    __syncthreads();

    // Wait for routed experts and router logits before reading Lamport state and step outputs.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    Lamport collective;
    collective.initialize(multicast, unicast, state, stride, rank);
    auto* sending = reinterpret_cast<uint4*>(collective.send());
    const auto* receiving = reinterpret_cast<const uint4*>(collective.receive());

    const int m = lane >> 2;        // 0..7
    const int k_col = lane & 3;     // 0..3
    const int rl = lane >> 2;       // 0..7
    const int q = lane & 3;         // 0..3 (4 output channels per lane)
    const int total_rg = (rows + 7) >> 3;
    const int stride_rg = int(gridDim.y) * 4;
    const uint32_t* sm_u32 = reinterpret_cast<const uint32_t*>(shared_mid);

    // The lane's own shares of its first two row groups, kept for the sum: two named registers,
    // since an array indexed by the loop's count would live in local memory.
    uint4 saved0{}, saved1{};
    int iter = 0;
    for (int rg = int(blockIdx.y) * 4 + warp; rg < total_rg; rg += stride_rg, ++iter) {
        const int row_base = rg * 8;
        float acc[4] = {};
        const int r_in = row_base + m;
        const uint32_t* sm_row = sm_u32 + int64_t(r_in < rows ? r_in : 0) * (ED / 2);
        #pragma unroll
        for (int kt = 0; kt < ED / 16; ++kt) {
            const int ko = kt * 8 + k_col;
            const uint32_t a0 = w_smem[m][ko];
            const uint32_t a1 = w_smem[m + 8][ko];
            const uint32_t a2 = w_smem[m][ko + 4];
            const uint32_t a3 = w_smem[m + 8][ko + 4];
            const uint32_t b0 = (r_in < rows) ? sm_row[ko] : 0u;
            const uint32_t b1 = (r_in < rows) ? sm_row[ko + 4] : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sr = (lane & 3) * 2 + (j & 1);
            const int sc = m + (j >> 1) * 8;
            sh_tile[warp][sr][sc] = acc[j];
        }
        __syncwarp();

        const int row = row_base + rl;
        uint32_t p0 = 0u, p1 = 0u;
        if (row < rows) {
            const int d = c0 + q * 4;
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
            #pragma unroll
            for (int k = 0; k < TOP; ++k) {
                const int slot = row * TOP + k;
                const float scale = route_scales[slot];
                const float weight = weights[slot];
                const float4 r4 = *reinterpret_cast<const float4*>(routed + int64_t(slot) * H + d);
                v0 += r4.x * scale * weight;
                v1 += r4.y * scale * weight;
                v2 += r4.z * scale * weight;
                v3 += r4.w * scale * weight;
            }
            const float gain = sigmoid(gate[row * gate_stride + EXPERTS + 2 * ED]);
            p0 = pack_bf16_pair(v0 + sh_tile[warp][rl][q * 4 + 0] * gain,
                                v1 + sh_tile[warp][rl][q * 4 + 1] * gain);
            p1 = pack_bf16_pair(v2 + sh_tile[warp][rl][q * 4 + 2] * gain,
                                v3 + sh_tile[warp][rl][q * 4 + 3] * gain);
        }
        const uint32_t p2 = __shfl_down_sync(0xffffffffu, p0, 1);
        const uint32_t p3 = __shfl_down_sync(0xffffffffu, p1, 1);
        if ((q & 1) == 0 && row < rows) {
            uint4 payload{
                lamport_clean_word(p0), lamport_clean_word(p1),
                lamport_clean_word(p2), lamport_clean_word(p3),
            };
            const unsigned ch_pack = unsigned(blockIdx.x) * 2u + unsigned(q >> 1);
            const unsigned offset = unsigned(row) * (H / 8) * RANKS + unsigned(rank) * (H / 8) + ch_pack;
            asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(sending + offset), "r"(payload.x), "r"(payload.y),
                   "r"(payload.z), "r"(payload.w) : "memory");
            if (iter == 0) saved0 = payload;
            else if (iter == 1) saved1 = payload;
        }
        __syncwarp();
    }

    const unsigned linear_block = unsigned(blockIdx.y) * unsigned(gridDim.x) + unsigned(blockIdx.x);
    const unsigned total_blocks = unsigned(gridDim.x) * unsigned(gridDim.y);
    collective.clear_dirty(linear_block * 128u + unsigned(tid), total_blocks * 128u);
    __syncthreads();
    if (tid == 0) {
        collective.arrive_and_rotate(total_blocks, unsigned(rows * (H / 8)) * 16u * RANKS);
    }

    iter = 0;
    for (int rg = int(blockIdx.y) * 4 + warp; rg < total_rg; rg += stride_rg, ++iter) {
        const int row = rg * 8 + rl;
        if ((q & 1) == 0 && row < rows) {
            const unsigned ch_pack = unsigned(blockIdx.x) * 2u + unsigned(q >> 1);
            const unsigned row_off = unsigned(row) * (H / 8) * RANKS + ch_pack;
            const uint4* slots[RANKS - 1];
            #pragma unroll
            for (int p = 0; p < RANKS - 1; ++p)
                slots[p] = receiving + row_off + unsigned(lamport_peer(rank, p + 1)) * (H / 8);
            uint4 got[RANKS - 1];
            lamport_poll(got, [&](int p) { return lamport_load(slots[p]); },
                [](uint4 v) { return lamport_empty(v); });
            uint4 self;
            if (iter < 2) {
                self = iter == 0 ? saved0 : saved1;
            } else {
                const uint4* ptr_self = receiving + row_off + unsigned(rank) * (H / 8);
                do {
                    self = lamport_load(ptr_self);
                } while (lamport_empty(self));
            }
            float sum[8] = {};
            #pragma unroll
            for (int peer = 0; peer < RANKS; ++peer) {
                const uint4 share = lamport_ordered(self, got, rank, peer);
                const uint32_t words[4] = {share.x, share.y, share.z, share.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pair = unpack_bf16_pair(words[j]);
                    sum[j * 2] += pair.x;
                    sum[j * 2 + 1] += pair.y;
                }
            }
            uint4 result{
                pack_bf16_pair(sum[0], sum[1]),
                pack_bf16_pair(sum[2], sum[3]),
                pack_bf16_pair(sum[4], sum[5]),
                pack_bf16_pair(sum[6], sum[7]),
            };
            output[unsigned(row) * (H / 8) + ch_pack] = result;
        }
    }
}

/// The combine of a four-token step and its all-reduce: four channels a warp share the shared
/// expert's BF16 input over the four tokens, and the same warp adds the ten routed products.
__global__ __launch_bounds__(32, 8) void expert_reduce_shared_four_kernel(const bf16* shared_mid,
    const bf16* shared_weight, const float* routed, const float* route_weights,
    const float* gate, const int* slot_experts, const float* second_scales, bf16* output,
    int gate_stride, uint8_t* multicast, uint8_t* unicast, uint32_t* state, uint64_t stride,
    int rank, int rows) {
    // Model parameters read before the dependency wait.
    HLSE_PDL_CONSTANT(shared_weight);
    int lane = threadIdx.x, channel = blockIdx.x * 4 + lane / 8;
    // Preload immutable `shared_weight` while routed experts finish: a lane's eight columns of
    // each 64-column tile, zero past the rank's `ED`.
    constexpr int TILES = (ED + 63) / 64;
    uint4 w_loaded[TILES];
    #pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
        int k = tile * 64 + (lane % 8) * 8;
        w_loaded[tile] = {0, 0, 0, 0};
        if (k < ED) w_loaded[tile] = *reinterpret_cast<const uint4*>(shared_weight + channel * ED + k);
    }
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    LamportFour collective;
    collective.initialize(multicast, unicast, state, stride, rank);
    float even[4] = {}, odd[4] = {};
    #pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
        int k = tile * 64 + (lane % 8) * 8;
        unsigned words[4] = {w_loaded[tile].x, w_loaded[tile].y, w_loaded[tile].z, w_loaded[tile].w};
        float2 w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = unpack_bf16_pair(words[j]);
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            uint4 value = {0, 0, 0, 0};
            if (k < ED) value = *reinterpret_cast<const uint4*>(shared_mid + row * ED + k);
            unsigned a[4] = {value.x, value.y, value.z, value.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 pair = unpack_bf16_pair(a[j]);
                even[row] = fmaf(pair.x, w[j].x, even[row]);
                odd[row] = fmaf(pair.y, w[j].y, odd[row]);
            }
        }
    }
    float sums[4];
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        float value = even[row] + odd[row];
        #pragma unroll
        for (int delta = 4; delta; delta >>= 1)
            value += __shfl_xor_sync(0xffffffff, value, delta, 8);
        sums[row] = __shfl_sync(0xffffffff, value, (lane % 4) * 8);
    }
    float final_value = 0.f;
    if (lane < 16) {
        int row = lane / 4, d = blockIdx.x * 4 + lane % 4;
        float value = 0.f;
        #pragma unroll
        for (int k = 0; k < TOP; ++k) {
            int slot = row * TOP + k, e = slot_experts[slot];
            value += routed[int64_t(slot) * H + d] * second_scales[e] * route_weights[slot];
        }
        value += sums[row] * sigmoid(gate[row * gate_stride + EXPERTS + 2 * ED]);
        final_value = value;
    }
    collective.exchange(final_value, output, rows);
}

}  // namespace qsa
