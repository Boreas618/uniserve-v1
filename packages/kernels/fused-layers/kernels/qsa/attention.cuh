// SPDX-License-Identifier: Apache-2.0
//
// Attention of each token's six query heads over the positions it selects, read from the layer's
// keys and values, then the merge of the splits and the gate:
//
//   s[h, n]  = q[h] · k[n] / 16                         over the token's selected positions n
//   o[h]     = Σ_n softmax_n(s[h, n]) · v[n]
//   out[h]   = bf16(bf16(o[h]) · sigmoid(gate[h]))
//
// The keys and values are fields of the layer's appended context: position `n` of the token's
// request is row `n mod page` of block `tables[entry, n / page]`, one head of 256 channels a row,
// the blocks `stride` elements apart. A BF16 cache is read as it is; an E4M3 cache is read times
// its block's scale and rounded to BF16. Each block of a launch takes one token and every
// `splits`-th tile of 64 of its positions: the scores, the running softmax and the sums are FP32,
// the products BF16 MMAs (the probabilities rounded to BF16), and each split leaves its partial
// output and its log-sum-exp for the merge.

#pragma once

namespace qsa {

/// What the attention reads.
struct Attend {
    const bf16* query;            // [rows, 6, 256]
    const void* keys;             // the cache's key field, BF16 or E4M3
    const void* values;           // the cache's value field
    const float* key_scales;      // [blocks] for an E4M3 cache, else null
    const float* value_scales;
    int64_t stride;               // elements between two blocks of a field
    int page;                     // positions a block holds
    const uint32_t* tables;       // [table rows, width]
    int width;
    const uint32_t* entry;        // [tokens] each token's table row
    int tokens;
    const int* chosen;            // [rows, SELECTION]
    float* partial;               // [rows, 6, splits, 256]
    float* lse;                   // [rows, 6, splits]
    int splits;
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
    float key_scale[64], value_scale[64];
};

/// Each selected position of the tile from `first` on: its row's element offset in the fields
/// (−1 for none) and, for an E4M3 cache, its block's scales.
__device__ __forceinline__ void tile_addresses(const Attend& a, AttentionShared& sm, int row,
    int first, int end) {
    if (threadIdx.x < 64) {
        int index = first + threadIdx.x;
        int64_t address = -1;
        float key_scale = 0.f, value_scale = 0.f;
        if (index < end) {
            int position = a.chosen[int64_t(row) * SELECTION + index];
            if (position >= 0) {
                uint32_t block = a.tables[int64_t(a.entry[row]) * a.width + position / a.page];
                address = int64_t(block) * a.stride + int64_t(position % a.page) * HD;
                if (a.key_scales) {
                    key_scale = a.key_scales[block];
                    value_scale = a.value_scales[block];
                }
            }
        }
        sm.addresses[threadIdx.x] = address;
        sm.key_scale[threadIdx.x] = key_scale;
        sm.value_scale[threadIdx.x] = value_scale;
    }
}

/// Loads one field's rows of the tile into `tile`: BF16 rows by asynchronous copies (committed as
/// one group), E4M3 rows decoded through registers. A position of no row is zeros.
template<bool Encoded>
__device__ __forceinline__ void load_tile(const void* field, const int64_t* addresses,
    const float* scales, bf16* tile) {
    if constexpr (!Encoded) {
        const bf16* source = reinterpret_cast<const bf16*>(field);
        for (int i = threadIdx.x; i < 64 * 32; i += blockDim.x) {
            int token = i / 32, chunk = i % 32;
            int64_t address = addresses[token];
            copy_async16(tile + token * KV_STRIDE + chunk * 8,
                source + (address >= 0 ? address + chunk * 8 : 0), address >= 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        const uint8_t* source = reinterpret_cast<const uint8_t*>(field);
        for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x) {
            int token = i / 16, chunk = i % 16;
            int64_t address = addresses[token];
            uint4 codes = {0, 0, 0, 0};
            if (address >= 0) codes = *reinterpret_cast<const uint4*>(source + address + chunk * 16);
            float scale = scales[token];
            uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
            uint32_t out[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2_raw low = __nv_cvt_fp8x2_to_halfraw2(uint16_t(words[j]), __NV_E4M3);
                __half2_raw high = __nv_cvt_fp8x2_to_halfraw2(uint16_t(words[j] >> 16), __NV_E4M3);
                float2 a = __half22float2(__half2(low)), b = __half22float2(__half2(high));
                out[2 * j] = pack_bf16_pair(a.x * scale, a.y * scale);
                out[2 * j + 1] = pack_bf16_pair(b.x * scale, b.y * scale);
            }
            uint4* destination = reinterpret_cast<uint4*>(tile + token * KV_STRIDE + chunk * 16);
            destination[0] = make_uint4(out[0], out[1], out[2], out[3]);
            destination[1] = make_uint4(out[4], out[5], out[6], out[7]);
        }
    }
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template<bool Encoded>
__global__ __launch_bounds__(128) void sparse_attention_kernel(const Attend a) {
    extern __shared__ __align__(128) uint8_t storage[];
    auto& sm = *reinterpret_cast<AttentionShared*>(storage);
    int row = blockIdx.x, split = blockIdx.y;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    cudaGridDependencySynchronize();
    int count = row < a.tokens ? a.chosen[int64_t(row) * SELECTION + SELECTION - 1] : 0;
    int begin = split * 64, end = count, step = a.splits * 64;

    // The six heads' queries as the B operand of the score products (eight columns, two zero).
    uint32_t query_fragment[16][2];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int head = lane / 4, d = k * 16 + (lane % 4) * 2 + j * 8;
            query_fragment[k][j] = head < 6
                ? *reinterpret_cast<const uint32_t*>(a.query + (int64_t(row) * 6 + head) * HD + d) : 0;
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
    if (begin < end) load_tile<Encoded>(a.keys, sm.addresses, sm.key_scale, sm.keys);
    for (int first = begin; first < end; first += step) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tile<Encoded>(a.values, sm.addresses, sm.value_scale, sm.values);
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
        for (int head = warp; head < 6; head += 4) {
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
        if (first + step < end) load_tile<Encoded>(a.keys, sm.addresses, sm.key_scale, sm.keys);
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int head = (lane % 4) * 2 + j % 2;
            int d = warp * 64 + m * 16 + lane / 4 + (j / 2) * 8;
            if (head < 6)
                a.partial[((int64_t(row) * 6 + head) * a.splits + split) * HD + d] =
                    sm.denominator[head] > 0.f ? running[m][j] / sm.denominator[head] : 0.f;
        }
    }
    if (threadIdx.x < 6) {
        int head = threadIdx.x;
        a.lse[(int64_t(row) * 6 + head) * a.splits + split] = sm.denominator[head] > 0.f
            ? sm.maximum[head] + __logf(sm.denominator[head]) : -CUDART_INF_F;
    }
}

/// The merge of 33 splits (a step of at most four tokens): 32 channels a block.
__global__ void attention_merge_tiled_kernel(const float* partial, const float* lse,
    const bf16* projected, bf16* out) {
    cudaTriggerProgrammaticLaunchCompletion();
    constexpr int Splits = 33;
    int row = blockIdx.x / 6, head = blockIdx.x % 6;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int d = blockIdx.y * 32 + lane, base = (row * 6 + head) * Splits;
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
        out[(row * 6 + head) * 256 + d] = __float2bfloat16_rn(value * sigmoid(gate));
    }
}

/// The merge of 4 or 8 splits: two channels a thread.
template<int Splits>
__global__ void attention_merge_pairs_kernel(const float* partial, const float* lse,
    const bf16* projected, bf16* out) {
    int row = blockIdx.x / 6, head = blockIdx.x % 6, pair = threadIdx.x;
    int base = (row * 6 + head) * Splits;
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
    reinterpret_cast<__nv_bfloat162*>(out + (row * 6 + head) * 256)[pair] =
        __floats2bfloat162_rn(vx * sigmoid(gx), vy * sigmoid(gy));
}

}  // namespace qsa
