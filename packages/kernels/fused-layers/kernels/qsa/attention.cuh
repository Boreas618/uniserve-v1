// SPDX-License-Identifier: Apache-2.0
//
// Attention of each token's query heads (the rank's `HEADS`) over the positions it selects, read
// from the layer's keys and values, then the merge of the splits and the gate:
//
//   s[h, n]  = q[h] · k[n] / 16                         over the token's selected positions n
//   o[h]     = Σ_n softmax_n(s[h, n]) · v[n]
//   out[h]   = bf16(bf16(o[h]) · sigmoid(gate[h]))
//
// The keys and values are fields of the layer's appended context: position `n` of the token's
// request is row `n mod page` of block `tables[entry, n / page]`, one head of 256 channels a row,
// the blocks `stride` elements apart. Each block of a launch takes one token and every
// `splits`-th tile of 64 of its positions: the scores, the running softmax and the sums are FP32,
// and each split leaves its partial output and its log-sum-exp for the merge. A BF16 cache's
// products are BF16 MMAs (the probabilities rounded to BF16); an E4M3 cache's are E4M3 products
// over its rows as stored, with its block scales: warp MMAs over tiles of 64 positions
// (`sparse_attention_fp8_kernel`), and at 256 rows tensor-memory MMAs over tiles of 128 positions
// the tensor memory accelerator gathers (`sparse_attention_tcgen05_kernel`).

#pragma once

#include <cuda.h>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

namespace qsa {

/// What the attention reads.
struct Attend {
    const bf16* query;            // [rows, HEADS, 256], E4M3 bytes for an E4M3 cache
    const void* keys;             // the cache's key field, BF16 or E4M3
    const void* values;           // the cache's value field
    const float* key_scales;      // [blocks] for an E4M3 cache, else null
    const float* value_scales;
    int64_t stride;               // elements (an E4M3 cache: bytes) between two blocks
    int page;                     // positions a block holds
    const uint32_t* tables;       // [table rows, width]
    int width;
    const uint32_t* entry;        // [tokens] each token's table row
    int tokens;
    const int* chosen;            // [rows, SELECTION]
    float* partial;               // [rows, HEADS, splits, 256]
    float* lse;                   // [rows, HEADS, splits]
    int splits;
    int cache_rows;               // E4M3 at 256 rows: the 256-byte rows the tensor maps span
};

/// A tile's rows in shared memory, in BF16 elements: 256 channels and 8 of padding.
constexpr int KV_STRIDE = 264;

/// The bytes of the attention kernel's dynamic shared memory.
struct AttentionShared {
    bf16 keys[64 * KV_STRIDE];
    bf16 values[64 * KV_STRIDE];
    float scores[8 * 64];
    bf16 probabilities[8 * 72];
    float maximum[8], denominator[8], rescale[8];
    int64_t addresses[64];
};

/// Each selected position of the tile from `first` on: its row's element offset in the fields
/// (−1 for none).
__device__ __forceinline__ void tile_addresses(const Attend& a, AttentionShared& sm, int row,
    int first, int end) {
    if (threadIdx.x < 64) {
        int index = first + threadIdx.x;
        int64_t address = -1;
        if (index < end) {
            int position = a.chosen[int64_t(row) * SELECTION + index];
            uint32_t block = position >= 0
                ? a.tables[int64_t(a.entry[row]) * a.width + position / a.page] : NO_BLOCK;
            if (block != NO_BLOCK) address = int64_t(block) * a.stride + int64_t(position % a.page) * HD;
        }
        sm.addresses[threadIdx.x] = address;
    }
}

/// Loads one field's BF16 rows of the tile into `tile` by asynchronous copies (committed as one
/// group). A position of no row is zeros.
__device__ __forceinline__ void load_tile(const bf16* field, const int64_t* addresses, bf16* tile) {
    for (int i = threadIdx.x; i < 64 * 32; i += blockDim.x) {
        int token = i / 32, chunk = i % 32;
        int64_t address = addresses[token];
        copy_async16(tile + token * KV_STRIDE + chunk * 8,
            field + (address >= 0 ? address + chunk * 8 : 0), address >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ __launch_bounds__(128) void sparse_attention_kernel(const Attend a) {
    extern __shared__ __align__(128) uint8_t storage[];
    auto& sm = *reinterpret_cast<AttentionShared*>(storage);
    int row = blockIdx.x, split = blockIdx.y;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    cudaGridDependencySynchronize();
    int count = row < a.tokens ? a.chosen[int64_t(row) * SELECTION + SELECTION - 1] : 0;
    int begin = split * 64, end = count, step = a.splits * 64;

    // The rank's heads' queries as the B operand of the score products (eight columns, the
    // columns past `HEADS` zero).
    uint32_t query_fragment[16][2];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int head = lane / 4, d = k * 16 + (lane % 4) * 2 + j * 8;
            query_fragment[k][j] = head < HEADS
                ? *reinterpret_cast<const uint32_t*>(a.query + (int64_t(row) * HEADS + head) * HD + d) : 0;
        }
    }
    for (int i = threadIdx.x; i < 8 * 72; i += 128) sm.probabilities[i] = __float2bfloat16_rn(0.f);
    if (threadIdx.x < 8) {
        sm.maximum[threadIdx.x] = -CUDART_INF_F;
        sm.denominator[threadIdx.x] = 0.f;
        sm.rescale[threadIdx.x] = 0.f;
    }
    float running[4][4] = {};
    tile_addresses(a, sm, row, begin, end);
    __syncthreads();
    if (begin < end) load_tile(reinterpret_cast<const bf16*>(a.keys), sm.addresses, sm.keys);
    for (int first = begin; first < end; first += step) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tile(reinterpret_cast<const bf16*>(a.values), sm.addresses, sm.values);
        // Scores: a warp's 16 positions by the eight head columns.
        float score[4] = {};
        #pragma unroll
        for (int d = 0; d < HD; d += 16) {
            uint32_t fragment[4];
            int j = lane / 8, i = lane % 8;
            const bf16* address = sm.keys + (warp * 16 + i + (j & 1) * 8) * KV_STRIDE + d + (j & 2) * 4;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                : "r"(uint32_t(__cvta_generic_to_shared(address))));
            mma_bf16(score, fragment, query_fragment[d / 16]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int token = warp * 16 + lane / 4 + (j / 2) * 8;
            int head = (lane % 4) * 2 + j % 2;
            sm.scores[head * 64 + token] = score[j];
        }
        __syncthreads();
        for (int head = warp; head < HEADS; head += 4) {
            float x = first + lane < end ? sm.scores[head * 64 + lane] * .0625f : -CUDART_INF_F;
            float y = first + lane + 32 < end ? sm.scores[head * 64 + lane + 32] * .0625f : -CUDART_INF_F;
            float current = fmaxf(sm.maximum[head], warp_max(fmaxf(x, y)));
            float alpha = __expf(sm.maximum[head] - current);
            float px = __expf(x - current), py = __expf(y - current);
            float total = warp_sum(px + py);
            sm.probabilities[head * 72 + lane] = __float2bfloat16_rn(px);
            sm.probabilities[head * 72 + lane + 32] = __float2bfloat16_rn(py);
            if (lane == 0) {
                sm.maximum[head] = current;
                sm.denominator[head] = sm.denominator[head] * alpha + total;
                sm.rescale[head] = alpha;
            }
        }
        // Every warp has read this tile's addresses; the next tile's replace them.
        __syncthreads();
        tile_addresses(a, sm, row, first + step, end);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                running[m][j] *= sm.rescale[(lane % 4) * 2 + j % 2];
        // Values: a warp's 64 channels (four 16-channel A tiles, transposed from the token-major
        // rows) by the probabilities' eight head columns.
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t b[2];
            const bf16* probability = sm.probabilities + (lane % 8) * 72 + k + (lane / 8 % 2) * 8;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b[0]), "=r"(b[1]) : "r"(uint32_t(__cvta_generic_to_shared(probability))));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t fragment[4];
                int j = lane / 8, i = lane % 8;
                const bf16* address = sm.values + (k + i + (j & 2) * 4) * KV_STRIDE
                    + warp * 64 + m * 16 + (j & 1) * 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                    : "r"(uint32_t(__cvta_generic_to_shared(address))));
                mma_bf16(running[m], fragment, b);
            }
        }
        __syncthreads();
        if (first + step < end) load_tile(reinterpret_cast<const bf16*>(a.keys), sm.addresses, sm.keys);
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int head = (lane % 4) * 2 + j % 2;
            int d = warp * 64 + m * 16 + lane / 4 + (j / 2) * 8;
            if (head < HEADS)
                a.partial[((int64_t(row) * HEADS + head) * a.splits + split) * HD + d] =
                    sm.denominator[head] > 0.f ? running[m][j] / sm.denominator[head] : 0.f;
        }
    }
    if (threadIdx.x < HEADS) {
        int head = threadIdx.x;
        a.lse[(int64_t(row) * HEADS + head) * a.splits + split] = sm.denominator[head] > 0.f
            ? sm.maximum[head] + __logf(sm.denominator[head]) : -CUDART_INF_F;
    }
}

// The attention over an E4M3 cache: the uploaded reference's FP8 kernel, its products native
// E4M3 MMAs (`m16n8k32`) over tiles of 64 selected positions read as they are stored, the queries
// E4M3 as the prepare stage rounds them. A position's block scales enter as the reference has
// none: its key scale multiplies its score before the softmax, and its value scale its
// probability, the tile's largest value scale `m` factored out so the probabilities keep the E4M3
// range (`p · s / m`, times 448), the tile's product multiplied back by `m`.

/// Groups of four selected positions a split's tiles hold at most: one tile a split at 33 splits,
/// five at 8 (2052 positions over 8 splits of 64).
template<int Tiles>
struct Fp8Shared {
    uint32_t packed_k[64 * 68];
    uint32_t packed_v[64 * 68];
    float scores[8 * 64];
    uint32_t probabilities[8 * 20];
    float maximum[8], denominator[8], rescale[8], value_scale_max;
    int64_t addresses[Tiles * 16];
    float key_scale[Tiles * 16], value_scale[Tiles * 16];
};

__device__ __forceinline__ void attention_fp8_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void attention_fp8_values(uint32_t* a,
    const uint32_t* packed, int warp, int lane, int m, int k) {
    const uint32_t* ptr = packed + (k + lane) * 68 + (warp * 64 + m * 16) / 4;
    uint32_t address = uint32_t(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}

/// One field's 64 rows of a tile into `packed` by asynchronous copies (one group): row `token`
/// is member `token mod 4` of group `token / 4`, whose first row lies at `addresses[group]` bytes
/// into the field (−1 for none, read as zeros).
__device__ __forceinline__ void prefetch_fp8_tile(const uint8_t* field, const int64_t* addresses,
    uint32_t* packed, int valid_tokens) {
    #pragma unroll 1
    for (int i = threadIdx.x; i < 64 * 16; i += 256) {
        int token = i / 16, chunk = i % 16;
        int64_t address0 = addresses[token / 4], address1 = addresses[(token + 8) / 4];
        bool valid0 = address0 >= 0 && token < valid_tokens;
        bool valid1 = address1 >= 0 && token + 8 < valid_tokens;
        const uint8_t* source0 = field + (valid0 ? address0 + (token % 4) * HD + chunk * 16 : 0);
        const uint8_t* source1 = field + (valid1 ? address1 + (token % 4) * HD + chunk * 16 : 0);
        uint32_t destination0 = uint32_t(__cvta_generic_to_shared(packed + token * 68 + chunk * 4));
        uint32_t destination1 = destination0 + 8 * 68 * 4;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(destination0), "l"(source0), "r"(valid0 ? 16 : 0) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(destination1), "l"(source1), "r"(valid1 ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int MinCTAs, int Tiles>
__global__ __launch_bounds__(128, MinCTAs) void sparse_attention_fp8_kernel(const Attend a) {
    // The transposing 8-bit matrix load is the architecture-specific instruction set's.
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    __shared__ __align__(16) Fp8Shared<Tiles> sm;
    int row = blockIdx.x, split = blockIdx.y;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    cudaGridDependencySynchronize();
    int count = row < a.tokens ? a.chosen[int64_t(row) * SELECTION + SELECTION - 1] : 0;
    int begin = split * 64, end = count, step = a.splits * 64;
    const uint8_t* keys = reinterpret_cast<const uint8_t*>(a.keys);
    const uint8_t* values = reinterpret_cast<const uint8_t*>(a.values);
    const uint8_t* query = reinterpret_cast<const uint8_t*>(a.query);
    for (int i = threadIdx.x; i < 8 * 20; i += 128) sm.probabilities[i] = 0;
    if (threadIdx.x < 8) {
        sm.maximum[threadIdx.x] = -CUDART_INF_F;
        sm.denominator[threadIdx.x] = 0.f;
        sm.rescale[threadIdx.x] = 0.f;
    }
    // Every group of four positions of the split's tiles (at most one a thread): its first row's
    // offset (bytes, the same in both fields) and its block's scales. A group's positions share a
    // block. The first keys' copies start before the scales are read: the scales are first used
    // after the copies land, so their loads leave the transfer's critical path.
    static_assert(Tiles * 16 <= 128, "a group a thread");
    int group = threadIdx.x;
    int64_t block = -1;
    if (group < Tiles * 16) {
        int index = begin + (group / 16) * step + (group % 16) * 4;
        int64_t address = -1;
        if (index < end) {
            int position = a.chosen[int64_t(row) * SELECTION + index];
            int first = position - position % COMPRESS;
            uint32_t named = position >= 0
                ? a.tables[int64_t(a.entry[row]) * a.width + first / a.page] : NO_BLOCK;
            if (named != NO_BLOCK) {
                block = named;
                address = block * a.stride + int64_t(first % a.page) * HD;
            }
        }
        sm.addresses[group] = address;
    }
    __syncthreads();
    if (begin < end) prefetch_fp8_tile(keys, sm.addresses, sm.packed_k, end - begin);
    if (group < Tiles * 16) {
        sm.key_scale[group] = block >= 0 ? a.key_scales[block] : 0.f;
        sm.value_scale[group] = block >= 0 ? a.value_scales[block] : 0.f;
    }
    uint32_t query_fragment[8][2];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int head = lane / 4, d = k * 32 + (lane % 4) * 4 + j * 16;
            query_fragment[k][j] = head < HEADS
                ? *reinterpret_cast<const uint32_t*>(query + (int64_t(row) * HEADS + head) * HD + d) : 0;
        }
    }
    float running[4][4] = {};
    for (int first = begin, tile = 0; first < end; first += step, ++tile) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        prefetch_fp8_tile(values, sm.addresses + tile * 16, sm.packed_v, end - first);
        float score[4] = {};
        #pragma unroll
        for (int d = 0; d < 256; d += 32) {
            int r = warp * 16 + lane % 16, col = d / 4 + (lane / 16) * 4;
            uint32_t frag[4];
            uint32_t address = uint32_t(__cvta_generic_to_shared(sm.packed_k + r * 68 + col));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(address));
            attention_fp8_mma(score, frag, query_fragment[d / 32]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int token = warp * 16 + lane / 4 + (j / 2) * 8;
            int head = (lane % 4) * 2 + j % 2;
            sm.scores[head * 64 + token] = score[j];
        }
        if (threadIdx.x < 32) {
            // The tile's largest value scale, factored out of its probabilities.
            float scale = fmaxf(sm.value_scale[tile * 16 + lane % 16], 0.f);
            scale = warp_max(scale);
            if (lane == 0) sm.value_scale_max = scale > 0.f ? scale : 1.f;
        }
        __syncthreads();
        bool next_tile = first + step < end;
        if (next_tile) prefetch_fp8_tile(keys, sm.addresses + (tile + 1) * 16, sm.packed_k, end - first - step);
        int softmax_head = threadIdx.x / 16, softmax_lane = threadIdx.x % 16;
        float tile_scale = sm.value_scale_max;
        if (softmax_head < HEADS) {
            // A head's softmax is one half-warp, so its shuffles name only that half's lanes: with
            // an odd head count the other half of the last warp skips this branch, and a shuffle
            // naming it would wait for lanes that never arrive while they wait at the block's
            // barrier.
            const unsigned half = 0xffffu << (threadIdx.x & 16);
            int head = softmax_head, token = softmax_lane * 4;
            float key_scale = sm.key_scale[tile * 16 + softmax_lane];
            float value_scale = sm.value_scale[tile * 16 + softmax_lane] / tile_scale;
            float values4[4];
            float current = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                values4[j] = first + token + j < end
                    ? sm.scores[head * 64 + token + j] * key_scale * .0625f : -CUDART_INF_F;
                current = fmaxf(current, values4[j]);
            }
            #pragma unroll
            for (int delta = 8; delta; delta >>= 1)
                current = fmaxf(current, __shfl_xor_sync(half, current, delta, 16));
            current = fmaxf(sm.maximum[head], current);
            float alpha = __expf(sm.maximum[head] - current);
            #pragma unroll
            for (int j = 0; j < 4; ++j) values4[j] = __expf(values4[j] - current);
            float total = (values4[0] + values4[1]) + (values4[2] + values4[3]);
            #pragma unroll
            for (int delta = 8; delta; delta >>= 1)
                total += __shfl_xor_sync(half, total, delta, 16);
            __nv_fp8x4_e4m3 packed(make_float4(values4[0] * value_scale * 448.f,
                values4[1] * value_scale * 448.f, values4[2] * value_scale * 448.f,
                values4[3] * value_scale * 448.f));
            sm.probabilities[head * 20 + softmax_lane] = packed.__x;
            if (softmax_lane == 0) {
                sm.maximum[head] = current;
                sm.denominator[head] = sm.denominator[head] * alpha + total;
                sm.rescale[head] = alpha;
            }
        }
        if (next_tile) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        // running = (running · alpha / m + P'V) · m, the tile's value scale m factored out of P'.
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                running[m][j] *= sm.rescale[(lane % 4) * 2 + j % 2] / tile_scale;
        #pragma unroll
        for (int k = 0; k < 64; k += 32) {
            int head = lane / 4, col = k / 4 + lane % 4;
            uint32_t b[2] = {sm.probabilities[head * 20 + col], sm.probabilities[head * 20 + col + 4]};
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t frag[4];
                attention_fp8_values(frag, sm.packed_v, warp, lane, m, k);
                attention_fp8_mma(running[m], frag, b);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                running[m][j] *= tile_scale;
    }
    float inverse[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float total = sm.denominator[(lane % 4) * 2 + h];
        inverse[h] = total > 0.f ? 1.f / (448.f * total) : 0.f;
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int head = (lane % 4) * 2 + j % 2;
            int d = warp * 64 + m * 16 + lane / 4 + (j / 2) * 8;
            if (head < HEADS)
                a.partial[((int64_t(row) * HEADS + head) * a.splits + split) * HD + d] =
                    running[m][j] * inverse[j % 2];
        }
    }
    if (threadIdx.x < HEADS) {
        int head = threadIdx.x;
        a.lse[(int64_t(row) * HEADS + head) * a.splits + split] = sm.denominator[head] > 0.f
            ? sm.maximum[head] + __logf(sm.denominator[head]) : -CUDART_INF_F;
    }
#endif  // __CUDA_ARCH_FEAT_SM100_ALL
}

// The attention over an E4M3 cache at 256 rows: the uploaded reference's tensor-memory kernel, 4
// splits of tiles of 128 selected positions. Each tile's rows arrive by the tensor memory
// accelerator's four-row gathers from one 2D map a field (rows of 256 bytes, two 128-byte halves,
// 128-byte swizzle), keys and then values through one shared operand buffer. The score product
// (128 positions by eight head columns, `HEADS` live) and the value product (256 channels by eight)
// are single-thread-issued `tcgen05.mma` E4M3 products into tensor memory; the softmax and the
// running sums are FP32 in registers and shared memory. The block scales enter as in
// `sparse_attention_fp8_kernel`: a group's key scale multiplies its scores as they leave tensor
// memory, its value scale its probabilities relative to the tile's largest `m`, and the tile's
// value product is multiplied back by `m` as it is accumulated.
namespace tcgen05 {

using namespace cute;
using E = cutlass::float_e4m3_t;
template<int M, UMMA::Major MajorA>
using Mma = decltype(make_tiled_mma(MMA_Traits<SM100_MMA_F8F6F4_SS, E, E, float,
    C<M>, C<8>, integral_constant<UMMA::Major, MajorA>,
    integral_constant<UMMA::Major, UMMA::Major::K>,
    integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>,
    integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>>{}));
/// Scores: the tile's keys (128 positions, K-major) by the queries (eight heads, K-major).
using QK = Mma<128, UMMA::Major::K>;
/// Values: the tile's values (256 channels, MN-major as the rows are stored) by the probabilities.
using PV = Mma<128, UMMA::Major::MN>;
using LK = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<E>{},
    partition_shape_A(QK{}, Shape<_128, _256>{})));
using LQ = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<E>{},
    partition_shape_B(QK{}, Shape<_8, _256>{})));
using LV = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_MN_SW128_Atom<E>{},
    partition_shape_A(PV{}, Shape<_256, _128>{}), GenRowMajor{}));
using LP = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW64_Atom<E>{},
    partition_shape_B(PV{}, Shape<_8, _128>{})));
static_assert(cosize_v<LK> == cosize_v<LV>, "keys and values share the operand buffer");

/// Positions a tile holds. `Tiles` is `ceil(SELECTION / (splits * TILE))`: 3 for 8 splits
/// (rows 5..64) and 5 for 4 splits (rows 65..256).
constexpr int TILE = 128;

/// The kernel's dynamic shared memory. The operand buffer leads, at the storage's 1024-byte
/// alignment, which the 128-byte swizzle's atoms require.
template<int Tiles>
struct Shared {
    alignas(128) ArrayEngine<E, cosize_v<LK>> operand;
    alignas(128) ArrayEngine<E, cosize_v<LQ>> queries;
    alignas(128) ArrayEngine<E, cosize_v<LP>> probabilities;
    alignas(16) float scores[8 * TILE];
    float maximum[8], denominator[8], rescale[8];
    /// Each tile's largest value scale (1 where it has none).
    float tile_scale[Tiles];
    /// Each group of four positions of the split's tiles: its first row in the fields' maps (−1
    /// for none) and its block's scales.
    int rows[Tiles * 32];
    float key_scale[Tiles * 32], value_scale[Tiles * 32];
    alignas(16) uint64_t done;
    alignas(16) uint64_t key_ready, value_ready;
    alignas(16) uint32_t tmem;
};

__device__ __forceinline__ int score_offset(int head, int token) {
    // The tensor-memory readers vary token bits 0:4; the softmax readers token bits 3:6 and head
    // bit 0. Folding bits 5:7 into the bank's low three bits spreads both over the banks.
    int index = head * TILE + token;
    return index ^ ((index >> 5) & 7);
}

__device__ __forceinline__ void copy16(void* destination, const uint8_t* source, bool valid) {
    uint32_t address = uint32_t(__cvta_generic_to_shared(destination));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(address), "l"(source), "r"(bytes) : "memory");
}

/// One field's 128 rows of a tile into the operand buffer: each warp's elected thread gathers
/// every fourth group (two 128-byte halves of four rows a gather) and arms `ready` with its 8192
/// bytes. A row past the tile's `valid` positions, or of no group, is read at `cache_rows`, past
/// the map's extent, as zeros.
template<int Tiles>
__device__ __forceinline__ void gather_rows(Shared<Tiles>& sm, const CUtensorMap* map, uint64_t& ready,
    const int* rows, int valid, int cache_rows) {
    int producer = int(threadIdx.x) / 32;
    if (elect_one_sync()) {
        set_barrier_transaction_bytes(ready, 8192);
        uint32_t barrier = uint32_t(__cvta_generic_to_shared(&ready));
        auto* buffer = sm.operand.begin();
        #pragma unroll
        for (int group = producer; group < 32; group += 4) {
            int first = rows[group];
            int row0 = first >= 0 && group * 4 < valid ? first : cache_rows;
            int row1 = first >= 0 && group * 4 + 1 < valid ? first + 1 : cache_rows;
            int row2 = first >= 0 && group * 4 + 2 < valid ? first + 2 : cache_rows;
            int row3 = first >= 0 && group * 4 + 3 < valid ? first + 3 : cache_rows;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t destination =
                    uint32_t(__cvta_generic_to_shared(buffer + half * 16384 + group * 512));
                int column = half * 128;
                asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                    :: "r"(destination), "l"(map), "r"(column), "r"(row0), "r"(row1), "r"(row2),
                       "r"(row3), "r"(barrier)
                    : "memory");
            }
        }
    }
}

}  // namespace tcgen05

// Four blocks a multiprocessor: the register bound that keeps the kernel unspilled at four
// resident blocks (five, which the shared memory would also admit, measured slower).
template<int Tiles>
__global__ __launch_bounds__(128, 4) void sparse_attention_tcgen05_kernel(const Attend a,
    const __grid_constant__ CUtensorMap key_map, const __grid_constant__ CUtensorMap value_map) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    using namespace tcgen05;
    // Its own name: the 128-byte swizzle needs a 1024-byte alignment the other kernels' dynamic
    // shared memory does not declare.
    extern __shared__ __align__(1024) uint8_t tcgen05_storage[];
    auto& sm = *reinterpret_cast<Shared<Tiles>*>(tcgen05_storage);
    // Tensor memory and the barriers are the block's own: set up while the selection finishes.
    TMEM::Allocator1Sm allocator;
    if (threadIdx.x < 32) {
        allocator.allocate(32, &sm.tmem);
        allocator.release_allocation_lock();
    }
    if (threadIdx.x == 0) {
        initialize_barrier(sm.done, 1);
        initialize_barrier(sm.key_ready, 4);
        initialize_barrier(sm.value_ready, 4);
    }
    if (threadIdx.x < 8) {
        sm.maximum[threadIdx.x] = -CUDART_INF_F;
        sm.denominator[threadIdx.x] = 0.f;
        sm.rescale[threadIdx.x] = 0.f;
    }
    int row = blockIdx.x, split = blockIdx.y;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int end = row < a.tokens ? a.chosen[int64_t(row) * SELECTION + SELECTION - 1] : 0;
    int begin = split * TILE, step = a.splits * TILE;
    // Each thread's groups of the split's tiles: their first rows now, their blocks' scales once
    // the first keys' gathers are issued (the scales are first read after those land, so their
    // loads leave the transfer's critical path).
    int rows_per_block = int(a.stride / HD);
    constexpr int GroupIters = (Tiles * 32 + 127) / 128;
    int blocks[GroupIters];
    #pragma unroll
    for (int k = 0; k < GroupIters; ++k) blocks[k] = -1;
    #pragma unroll
    for (int k = 0; k < GroupIters; ++k) {
        int i = threadIdx.x + k * 128;
        if (i >= Tiles * 32) break;
        int index = begin + i / 32 * step + i % 32 * 4;
        int first_row = -1;
        if (index < end) {
            int position = a.chosen[int64_t(row) * SELECTION + index];
            // A group's four positions share a block: the page is a multiple of four.
            int first = position - position % COMPRESS;
            uint32_t named = position >= 0
                ? a.tables[int64_t(a.entry[row]) * a.width + first / a.page] : NO_BLOCK;
            if (named != NO_BLOCK) {
                blocks[k] = int(named);
                first_row = blocks[k] * rows_per_block + first % a.page;
            }
        }
        sm.rows[i] = first_row;
    }
    // The queries (eight heads, the last two zero) into their swizzled operand, and the
    // probabilities' zero heads.
    auto queries = make_tensor(make_smem_ptr(sm.queries.begin()), LQ{});
    auto query16 = recast<uint128_t>(queries);
    int qhead = threadIdx.x / 16, qfeature = threadIdx.x % 16 * 16;
    const uint8_t* query = reinterpret_cast<const uint8_t*>(a.query);
    copy16(&query16(make_coord(qhead, (qfeature % 32) / 16), 0, qfeature / 32),
        query + (qhead < HEADS ? (int64_t(row) * HEADS + qhead) * HD + qfeature : 0), qhead < HEADS);
    auto probabilities = make_tensor(make_smem_ptr(sm.probabilities.begin()), LP{});
    auto probability32 = recast<uint32_t>(probabilities);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int token = threadIdx.x % 16 * 8 + j * 4;
        probability32(make_coord(threadIdx.x / 16, (token % 32) / 4), 0, token / 32) = 0;
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (begin < end) gather_rows(sm, &key_map, sm.key_ready, sm.rows, end - begin, a.cache_rows);
    #pragma unroll
    for (int k = 0; k < GroupIters; ++k) {
        int i = threadIdx.x + k * 128;
        if (i >= Tiles * 32) break;
        sm.key_scale[i] = blocks[k] >= 0 ? a.key_scales[blocks[k]] : 0.f;
        sm.value_scale[i] = blocks[k] >= 0 ? a.value_scales[blocks[k]] : 0.f;
    }
    __syncthreads();
    // Each tile's largest value scale; the first tile's barrier wait and block barrier publish
    // them before its softmax.
    for (int t = warp; t < Tiles; t += 4) {
        float scale = warp_max(fmaxf(sm.value_scale[t * 32 + lane], 0.f));
        if (lane == 0) sm.tile_scale[t] = scale > 0.f ? scale : 1.f;
    }

    float running[16] = {};
    QK qk;
    PV pv;
    auto qk_slice = qk.get_slice(0);
    auto pv_slice = pv.get_slice(0);
    auto scores = qk_slice.make_fragment_C(qk_slice.partition_C(make_identity_tensor(Shape<_128, _8>{})));
    auto output = pv_slice.make_fragment_C(pv_slice.partition_C(make_identity_tensor(Shape<_256, _8>{})));
    scores.data() = sm.tmem;
    output.data() = sm.tmem + 16;
    // A warp reads its 32 lanes (positions, or channels) of the accumulators.
    uint32_t qk_address = sm.tmem + ((warp * 32) << 16);
    uint32_t pv_address = qk_address + 16;
    for (int first = begin, tile = 0; first < end; first += step, ++tile) {
        wait_barrier(sm.key_ready, tile & 1);
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (threadIdx.x < 32) {
            auto ka = qk_slice.make_fragment_A(make_tensor(make_smem_ptr(sm.operand.begin()), LK{}));
            auto qb = qk_slice.make_fragment_B(queries);
            qk.accumulate_ = UMMA::ScaleOut::Zero;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                gemm(qk, ka(_, _, k), qb(_, _, k), scores);
                qk.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sm.done);
            wait_barrier(sm.done, 0);
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // The score product's completion releases the keys: the values' transfer overlaps the
        // tensor-memory read of the scores and the softmax.
        gather_rows(sm, &value_map, sm.value_ready, sm.rows + tile * 32, end - first, a.cache_rows);
        uint32_t words[8];
        SM100_TMEM_LOAD_32dp32b8x::copy(qk_address, words[0], words[1], words[2], words[3],
            words[4], words[5], words[6], words[7]);
        cutlass::arch::fence_view_async_tmem_load();
        float key_scale = sm.key_scale[tile * 32 + threadIdx.x / 4];
        #pragma unroll
        for (int head = 0; head < 8; ++head)
            sm.scores[score_offset(head, threadIdx.x)] = __uint_as_float(words[head]) * key_scale;
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        bool next_tile = first + step < end;
        float tile_scale = sm.tile_scale[tile];
        int head = threadIdx.x / 16, softmax_lane = threadIdx.x % 16;
        if (head < HEADS) {
            // A head is one half-warp; its shuffles name only that half's lanes (see
            // `sparse_attention_fp8_kernel`).
            const unsigned half = 0xffffu << (threadIdx.x & 16);
            // Eight positions a thread (two groups), a head's 128 over 16 lanes.
            int token = softmax_lane * 8;
            float values[8], current = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                values[j] = first + token + j < end
                    ? sm.scores[score_offset(head, token + j)] * .0625f : -CUDART_INF_F;
                current = fmaxf(current, values[j]);
            }
            #pragma unroll
            for (int delta = 8; delta; delta >>= 1)
                current = fmaxf(current, __shfl_xor_sync(half, current, delta, 16));
            current = fmaxf(sm.maximum[head], current);
            float alpha = __expf(sm.maximum[head] - current);
            #pragma unroll
            for (int j = 0; j < 8; ++j) values[j] = __expf(values[j] - current);
            float total = ((values[0] + values[1]) + (values[2] + values[3]))
                        + ((values[4] + values[5]) + (values[6] + values[7]));
            #pragma unroll
            for (int delta = 8; delta; delta >>= 1)
                total += __shfl_xor_sync(half, total, delta, 16);
            // The probabilities times each group's value scale over the tile's largest, in the
            // E4M3 range.
            float low = sm.value_scale[tile * 32 + token / 4] / tile_scale * 448.f;
            float high = sm.value_scale[tile * 32 + token / 4 + 1] / tile_scale * 448.f;
            __nv_fp8x4_e4m3 packed_low(make_float4(values[0] * low, values[1] * low,
                values[2] * low, values[3] * low));
            __nv_fp8x4_e4m3 packed_high(make_float4(values[4] * high, values[5] * high,
                values[6] * high, values[7] * high));
            probability32(make_coord(head, (token % 32) / 4), 0, token / 32) = packed_low.__x;
            probability32(make_coord(head, ((token + 4) % 32) / 4), 0, (token + 4) / 32) =
                packed_high.__x;
            if (softmax_lane == 0) {
                sm.maximum[head] = current;
                sm.denominator[head] = sm.denominator[head] * alpha + total;
                sm.rescale[head] = alpha;
            }
        }
        wait_barrier(sm.value_ready, tile & 1);
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (threadIdx.x < 32) {
            auto va = pv_slice.make_fragment_A(make_tensor(make_smem_ptr(sm.operand.begin()), LV{}));
            auto pb = pv_slice.make_fragment_B(probabilities);
            pv.accumulate_ = UMMA::ScaleOut::Zero;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                gemm(pv, va(_, _, k), pb(_, _, k), output);
                pv.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sm.done);
            wait_barrier(sm.done, 1);
        } else if (!next_tile && threadIdx.x < 32 + HEADS) {
            // The last softmax has consumed the scores: `HEADS` of their words take the heads'
            // inverses while warp zero completes the value product.
            int h = threadIdx.x - 32;
            float total = sm.denominator[h];
            sm.scores[h] = total > 0.f ? 1.f / (448.f * total) : 0.f;
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // The value product's completion releases the operand buffer: the next keys' transfer
        // overlaps the tensor-memory read and the running sums.
        if (next_tile)
            gather_rows(sm, &key_map, sm.key_ready, sm.rows + (tile + 1) * 32, end - first - step,
                a.cache_rows);
        uint32_t result[16];
        SM100_TMEM_LOAD_32dp32b16x::copy(pv_address,
            result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
            result[8], result[9], result[10], result[11], result[12], result[13], result[14],
            result[15]);
        cutlass::arch::fence_view_async_tmem_load();
        // Lane i of word i: channel thread + (i / 8) · 128 of head i mod 8.
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            running[i] = running[i] * sm.rescale[i % 8] + __uint_as_float(result[i]) * tile_scale;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int head = i % 8, feature = threadIdx.x + i / 8 * 128;
        if (head < HEADS) {
            float inverse = begin < end ? sm.scores[head] : 0.f;
            a.partial[((int64_t(row) * HEADS + head) * a.splits + split) * HD + feature] =
                running[i] * inverse;
        }
    }
    if (threadIdx.x < HEADS) {
        int head = threadIdx.x;
        a.lse[(int64_t(row) * HEADS + head) * a.splits + split] = sm.denominator[head] > 0.f
            ? sm.maximum[head] + __logf(sm.denominator[head]) : -CUDART_INF_F;
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32) allocator.free(sm.tmem, 32);
#endif  // __CUDA_ARCH_FEAT_SM100_ALL
}

/// The merge of 33 splits (a step of at most four tokens): 32 channels a block.
__global__ void attention_merge_tiled_kernel(const float* partial, const float* lse,
    const bf16* projected, bf16* out) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    constexpr int Splits = 33;
    int row = blockIdx.x / HEADS, head = blockIdx.x % HEADS;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int d = blockIdx.y * 32 + lane, base = (row * HEADS + head) * Splits;
    __shared__ float weights[Splits], denominator, sums[128];
    __shared__ bool empty;
    if (warp == 0) {
        float x = lse[base + lane];
        float y = lane == 0 ? lse[base + 32] : -CUDART_INF_F;
        float maximum = warp_max(fmaxf(x, y));
        bool none = maximum == -CUDART_INF_F;
        float wx = none ? 0.f : __expf(x - maximum), wy = none ? 0.f : __expf(y - maximum);
        float total = warp_sum(wx + wy);
        weights[lane] = wx;
        if (lane == 0) { weights[32] = wy; denominator = total; empty = none; }
    }
    float parts[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int s = i * 4 + warp;
        parts[i] = s < Splits ? partial[(base + s) * 256 + d] : 0.f;
    }
    __syncthreads();
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int s = i * 4 + warp;
        if (s < Splits) sum = fmaf(parts[i], weights[s], sum);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    if (warp == 0) {
        // A token that selects nothing (no request) attends to nothing: zeros.
        float value = empty ? 0.f
            : ((sums[lane] + sums[32 + lane]) + (sums[64 + lane] + sums[96 + lane])) / denominator;
        value = float(__float2bfloat16_rn(value));
        float gate = float(projected[row * QKV + head * 512 + 256 + d]);
        out[(row * HEADS + head) * 256 + d] = __float2bfloat16_rn(value * sigmoid(gate));
    }
}

/// The merge of 4 or 8 splits: two channels a thread.
template<int Splits>
__global__ void attention_merge_pairs_kernel(const float* partial, const float* lse,
    const bf16* projected, bf16* out) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int row = blockIdx.x / HEADS, head = blockIdx.x % HEADS, pair = threadIdx.x;
    int base = (row * HEADS + head) * Splits;
    unsigned int gate_bits;
    asm volatile("ld.global.b32 %0, [%1];" : "=r"(gate_bits)
        : "l"(projected + row * QKV + head * 512 + 256 + pair * 2) : "memory");
    float2 parts[Splits];
    #pragma unroll
    for (int s = 0; s < Splits; ++s)
        parts[s] = reinterpret_cast<const float2*>(partial + (base + s) * 256)[pair];
    int part = threadIdx.x % Splits;
    float x = lse[base + part], maximum = x;
    #pragma unroll
    for (int delta = Splits / 2; delta; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, Splits));
    bool none = maximum == -CUDART_INF_F;
    float weight = none ? 0.f : __expf(x - maximum), sum = weight;
    #pragma unroll
    for (int delta = Splits / 2; delta; delta >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, delta, Splits);
    float denominator = __shfl_sync(0xffffffff, sum, 0, Splits);
    float vx = 0.f, vy = 0.f;
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        float w = __shfl_sync(0xffffffff, weight, s, Splits);
        vx = fmaf(w, parts[s].x, vx);
        vy = fmaf(w, parts[s].y, vy);
    }
    vx = none ? 0.f : float(__float2bfloat16_rn(vx / denominator));
    vy = none ? 0.f : float(__float2bfloat16_rn(vy / denominator));
    float gx = __bfloat162float(__ushort_as_bfloat16(gate_bits & 0xffff));
    float gy = __bfloat162float(__ushort_as_bfloat16(gate_bits >> 16));
    reinterpret_cast<__nv_bfloat162*>(out + (row * HEADS + head) * 256)[pair] =
        __floats2bfloat162_rn(vx * sigmoid(gx), vy * sigmoid(gy));
}

}  // namespace qsa
