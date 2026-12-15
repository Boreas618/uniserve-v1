// SPDX-License-Identifier: Apache-2.0
//
// Fused sparse-indexer preparation, TP row-sharded MMA scoring + exact top-512 selection, and
// selection expansion for Qwen3.8 Flash Next's unfused/prefill attention path (`Attention::select`).
//
// Numerics and tie-breaking match the reference path bit-for-bit:
// - `index_prepare_kernel`: zero-centred RMSNorm (`1 + gain`, BF16 rounded) + FP32 split-half RoPE
//   (first 64 of 128 channels) for all 4 index query heads; left-to-right FP32 4-token raw-key
//   averaging (rounded to BF16) + zero-centred RMSNorm + group-first-token RoPE (direct `cos/sin`
//   when the group's first token is in the step, exact FP32 libdevice `sincosf` over M-RoPE ring
//   coordinates at chunk boundaries) written to `INDEX_KEYS` only for group-completing tokens.
// - `ring_update_kernel`: runs after `index_prepare_kernel` on the same stream so every token reads
//   the pre-step ring before trailing tokens overwrite it.
// - `prefill_scores_kernel`: 16 tokens (64 query rows, 4 warps x 16) x 64 index groups per CTA
//   using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, double-buffered `cp.async.cg`,
//   skipping tiles whose `max_visible <= 512` and skipping columns past `visible[t]`.
// - Exact ascending top-512 selectors (single-CTA vLLM 4096-bin histogram + bitmap sort, cluster
//   3-pass radix, and hierarchical 4096->512 partition) writing `[local_rows, 512]` I32 group IDs.
// - `expand_selection_kernel`: single-pass expansion of `[tokens, 512]` group IDs to `[tokens, 2051]`
//   token positions with unfinished group tail and `-1` padding.

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <hlse_device.h>

#include "hlse_plan.h"
#include "prefill_select.h"
#include "vendor/vllm/topk_histogram_4096.cuh"
#include "vendor/vllm/topk_histogram_4096_overflow.cuh"

namespace {

using bf16 = __nv_bfloat16;
using Call = hlse_prefill_select_call;

constexpr int INDEX_HEADS = 4;
constexpr int ID = 128;
constexpr int PROJ_COLS = (INDEX_HEADS + 1) * ID;  // 640
constexpr int PAIRS = 32;
constexpr int COMPRESS = 4;
constexpr int BLOCK_TOPK = 512;
constexpr int SELECTION = 2051;  // 512 * 4 + 4 - 1
constexpr uint32_t NO_BLOCK = 0xffffffffu;
constexpr int SCORE_STRIDE = 136;  // 128 + 8 bank-conflict padding
constexpr int64_t HISTOGRAM_COLUMNS = 20480;

// Dynamic shared memory for `prefill_scores_kernel`:
// 64 query rows (16 tokens * 4 heads) + 2 key stages of 64 rows, plus small per-tile metadata.
constexpr int PREFILL_SCORES_SMEM = 3 * 64 * SCORE_STRIDE * int(sizeof(bf16));

int refuse(Call* call, const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::vsnprintf(call->error, sizeof(call->error), format, args);
    va_end(args);
    return 1;
}

template <typename T>
T* as(void* p) {
    return static_cast<T*>(p);
}

#define CHECKED(expr)                                                                         \
    do {                                                                                      \
        cudaError_t status_ = (expr);                                                         \
        if (status_ != cudaSuccess)                                                           \
            return refuse(call, "%s: %s", #expr, cudaGetErrorString(status_));                \
    } while (0)

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void copy_async16(void* dst, const void* src, bool valid) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(dst));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

// Zero-centred RMSNorm over 128 channels (32 lanes x 4 elements) rounded to BF16, then FP32
// split-half RoPE over channels 0..64 (`lane` with `lane + 32`), storing BF16.
__device__ __forceinline__ void norm_and_turn_128(
    const float raw[4],
    const float gain[4],
    float eps,
    float co,
    float si,
    bf16* dst,
    int lane) {
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) ss = fmaf(raw[j], raw[j], ss);
    float inv = rsqrtf(warp_sum(ss) * (1.f / float(ID)) + eps);
    bf16 n0 = __float2bfloat16_rn(raw[0] * inv * (1.f + gain[0]));
    bf16 n1 = __float2bfloat16_rn(raw[1] * inv * (1.f + gain[1]));
    bf16 n2 = __float2bfloat16_rn(raw[2] * inv * (1.f + gain[2]));
    bf16 n3 = __float2bfloat16_rn(raw[3] * inv * (1.f + gain[3]));
    float a = float(n0);
    float b = float(n1);
    dst[lane] = __float2bfloat16_rn(a * co - b * si);
    dst[lane + 32] = __float2bfloat16_rn(b * co + a * si);
    dst[lane + 64] = n2;
    dst[lane + 96] = n3;
}

struct PrepareArgs {
    const bf16* projected;
    const bf16* q_layernorm;
    const bf16* k_layernorm;
    const float* cos;
    const float* sin;
    const float* inv_freq;
    const int* coordinates;
    const int* position;
    const uint32_t* entry;
    const uint32_t* state_entry;
    const uint8_t* live;
    const int* leading;
    const int* trailing;
    const int64_t* slots;
    const uint32_t* ring_override;
    const uint32_t* queries;
    bf16* index_query;
    bf16* index_keys;
    int64_t index_stride;
    int groups_per_block;
    const uint32_t* index_tables;
    int table_entries;
    int index_width;
    uint8_t* index_written;
    bf16* ring_keys;
    int* ring_positions;
    const int64_t* ring_key_pages;
    const int64_t* ring_pos_pages;
    const int64_t* token_key_pages;
    const int64_t* token_pos_pages;
    int tokens;
    int capacity;
    int lanes;
    int axes;
    float eps;
    int mrope_interleaved;
    int mrope_halves[4];
};

// Resolve the first ring row index (in rows of `row_bytes`) for token `t`, or `-1` if none.
__device__ __forceinline__ int64_t resolve_ring_first(
    const PrepareArgs& p,
    int t,
    const int64_t* pages,
    const int64_t* token_pages,
    int64_t row_bytes) {
    bool is_live = p.live[t] != 0;
    int64_t page = -1;
    if (p.ring_override != nullptr) {
        uint32_t se = p.state_entry[t];
        bool has_q = (p.queries != nullptr) ? (p.queries[se] > 0u) : true;
        if (is_live && has_q) {
            page = token_pages[p.ring_override[t]];
        }
    } else if (is_live) {
        page = pages[p.state_entry[t]];
    }
    return page >= 0 ? (page / row_bytes) : -1LL;
}

// Stage 1a: one block per token, 5 warps (160 threads):
// - warps 0..3: index_query heads 0..3 (centred RMSNorm + split-half RoPE)
// - warp 4: for group-completing tokens (`(pos + 1) % 4 == 0 && slots[t] >= 0`), pool 4 raw keys
//   in FP32, round to BF16, apply k_layernorm + group-first-token RoPE, store to `index_keys`.
__global__ __launch_bounds__(160) void index_prepare_kernel(const PrepareArgs p) {
    const int t = int(blockIdx.x);
    if (t >= p.tokens) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;

    if (warp < INDEX_HEADS) {
        const bf16* src = p.projected + int64_t(t) * PROJ_COLS + warp * ID;
        float raw[4], gain[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[j] = float(src[lane + 32 * j]);
            gain[j] = float(p.q_layernorm[lane + 32 * j]);
        }
        float co = p.cos[int64_t(t) * PAIRS + lane];
        float si = p.sin[int64_t(t) * PAIRS + lane];
        bf16* dst = p.index_query + (int64_t(t) * INDEX_HEADS + warp) * ID;
        norm_and_turn_128(raw, gain, p.eps, co, si, dst, lane);
        return;
    }

    // Warp 4: compressed index key for tokens that complete a 4-token group.
    const int pos = p.position[t];
    if (((pos + 1) % COMPRESS) != 0) return;
    if (p.slots[t] < 0) return;

    const int lead = p.leading[t];
    int64_t key_first = 0;
    if (lead < COMPRESS - 1) {
        int64_t resolved = resolve_ring_first(
            p, t, p.ring_key_pages, p.token_key_pages, int64_t(ID) * int64_t(sizeof(bf16)));
        key_first = resolved > 0 ? resolved : 0;
    }

    // Match reference left-to-right FP32 summation order (`back = 0, 1, 2, 3`).
    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int back = 0; back < COMPRESS; ++back) {
        const bf16* src;
        if (lead >= back) {
            int in_step = t >= back ? (t - back) : 0;
            src = p.projected + int64_t(in_step) * PROJ_COLS + INDEX_HEADS * ID;
        } else {
            int earlier = pos > back ? (pos - back) : 0;
            int64_t row_idx = key_first + int64_t(earlier % p.capacity);
            src = p.ring_keys + row_idx * ID;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum[j] += float(src[lane + 32 * j]);
        }
    }
    float pooled[4], gain[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pooled[j] = float(__float2bfloat16_rn(sum[j] * (1.f / float(COMPRESS))));
        gain[j] = float(p.k_layernorm[lane + 32 * j]);
    }

    // Rotary factors of the group's first token (`back = 3`).
    float co, si;
    if (lead >= COMPRESS - 1) {
        int first_t = t >= (COMPRESS - 1) ? (t - (COMPRESS - 1)) : 0;
        co = p.cos[int64_t(first_t) * PAIRS + lane];
        si = p.sin[int64_t(first_t) * PAIRS + lane];
    } else {
        int64_t resolved = resolve_ring_first(
            p, t, p.ring_pos_pages, p.token_pos_pages, int64_t(p.lanes) * int64_t(sizeof(int)));
        int64_t coord_first = resolved > 0 ? resolved : 0;
        int earlier = pos > (COMPRESS - 1) ? (pos - (COMPRESS - 1)) : 0;
        int64_t coord_row = coord_first + int64_t(earlier % p.capacity);
        int axis = 0;
        if (p.axes > 1) {
            if (p.mrope_interleaved != 0) {
                int cycled = lane % p.axes;
                int half = p.mrope_halves[cycled];
                axis = (lane < half * p.axes) ? cycled : 0;
            } else {
                int cut = 0;
                for (int a = 0; a < p.axes; ++a) {
                    if (lane >= cut) axis = a;
                    cut += p.mrope_halves[a];
                }
            }
        }
        int first_pos = p.ring_positions[coord_row * p.lanes + axis];
        sincosf(float(first_pos) * p.inv_freq[lane], &si, &co);
    }

    int64_t group = int64_t(pos) / COMPRESS;
    int64_t page_col = group / p.groups_per_block;
    if (page_col >= p.index_width) page_col = p.index_width - 1;
    int64_t table_idx = int64_t(p.entry[t]) * p.index_width + page_col;
    int64_t max_idx = int64_t(p.table_entries) * p.index_width - 1;
    if (table_idx > max_idx) table_idx = max_idx;
    uint32_t block = p.index_tables[table_idx];
    if (block == NO_BLOCK) return;

    bf16* dst = p.index_keys + int64_t(block) * p.index_stride + (group % p.groups_per_block) * ID;
    norm_and_turn_128(pooled, gain, p.eps, co, si, dst, lane);
    if (p.index_written != nullptr && lane == 0) {
        p.index_written[block] = 1;
    }
}

// Stage 1b: runs strictly after `index_prepare_kernel` on the same stream to update each request's
// ring with the step's trailing raw keys and coordinates (`trailing[t] < capacity`).
__global__ __launch_bounds__(128) void ring_update_kernel(const PrepareArgs p) {
    const int t = int(blockIdx.x);
    if (t >= p.tokens) return;
    if (p.trailing[t] >= p.capacity) return;

    const int tid = int(threadIdx.x);
    const int pos = p.position[t] >= 0 ? p.position[t] : 0;
    const int slot = pos % p.capacity;

    const int64_t key_first = resolve_ring_first(
        p, t, p.ring_key_pages, p.token_key_pages, int64_t(ID) * int64_t(sizeof(bf16)));
    if (key_first >= 0) {
        const bf16* src = p.projected + int64_t(t) * PROJ_COLS + INDEX_HEADS * ID;
        p.ring_keys[(key_first + slot) * ID + tid] = src[tid];
    }

    if (tid < p.lanes) {
        const int64_t pos_first = resolve_ring_first(
            p, t, p.ring_pos_pages, p.token_pos_pages, int64_t(p.lanes) * int64_t(sizeof(int)));
        if (pos_first >= 0) {
            int coord = (tid < p.axes) ? p.coordinates[int64_t(tid) * p.tokens + t] : 0;
            p.ring_positions[(pos_first + slot) * p.lanes + tid] = coord;
        }
    }
}

// Stage 2a: 16-token x 64-group MMA index scorer for `[sub_start, sub_end)`.
struct PrefillScoresArgs {
    const bf16* index_query;
    const bf16* index_keys;
    int64_t index_stride;
    int groups_per_block;
    const uint32_t* index_tables;
    int index_width;
    const int* position;
    const uint32_t* entry;
    const uint8_t* live;
    int tokens;
    int sub_start;
    int sub_end;
    float* scores;
    int64_t columns;
};

__global__ __launch_bounds__(128, 4) void prefill_scores_kernel(const PrefillScoresArgs s) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    bf16* queries = reinterpret_cast<bf16*>(smem_raw);
    bf16* keys_buf[2] = {
        queries + 64 * SCORE_STRIDE,
        queries + 128 * SCORE_STRIDE,
    };

    __shared__ uint8_t s_live[16];
    __shared__ uint32_t s_entry[16];
    __shared__ int s_vis[16];
    __shared__ int s_max_vis;
    __shared__ int s_shared;
    __shared__ uint32_t s_first_entry;

    const int t_base = s.sub_start + int(blockIdx.x) * 16;
    const int tile_n = (s.sub_end - t_base) < 16 ? (s.sub_end - t_base) : 16;
    if (tile_n <= 0) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 16) {
        bool lv = (tid < tile_n) && (s.live[t_base + tid] != 0);
        s_live[tid] = lv ? 1 : 0;
        s_entry[tid] = lv ? s.entry[t_base + tid] : 0u;
        int pos = lv ? s.position[t_base + tid] : -1;
        s_vis[tid] = (lv && pos >= 0) ? int((int64_t(pos) + 1) / COMPRESS) : 0;
    }
    __syncthreads();

    if (tid == 0) {
        int mv = 0;
        bool has_first = false;
        uint32_t fe = 0;
        bool same = true;
        for (int m = 0; m < tile_n; ++m) {
            if (!s_live[m]) continue;
            if (s_vis[m] > mv) mv = s_vis[m];
            if (!has_first) {
                fe = s_entry[m];
                has_first = true;
            } else if (s_entry[m] != fe) {
                same = false;
            }
        }
        s_max_vis = mv;
        s_shared = same ? 1 : 0;
        s_first_entry = fe;
    }
    __syncthreads();

    const int max_vis = s_max_vis;
    // Every token in the tile sees <= BLOCK_TOPK groups: top-512 keeps all visible groups without
    // reading scores.
    if (max_vis <= BLOCK_TOPK) return;
    const int64_t base0 = int64_t(blockIdx.y) * 64;
    if (base0 >= max_vis) return;

    // Load all 64 query rows (16 tokens x 4 index heads) into shared memory.
    for (int i = tid; i < 64 * 16; i += 128) {
        int qrow = i >> 4;
        int chunk = i & 15;
        int m = qrow >> 2;
        bool valid = (m < tile_n) && (s_live[m] != 0);
        copy_async16(
            queries + qrow * SCORE_STRIDE + chunk * 8,
            s.index_query + (int64_t(t_base + (valid ? m : 0)) * INDEX_HEADS + (qrow & 3)) * ID
                + chunk * 8,
            valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int64_t stride = int64_t(gridDim.y) * 64;
    const int chunk = tid & 15;
    const int r0 = tid >> 4;

    if (s_shared) {
        // Fast path: all live tokens in the 16-token tile share one request's index table.
        // Each warp holds 4 tokens (16 query rows) in registers and multiplies all 64 key columns.
        unsigned qa[8][4];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k = ks * 16;
            uint32_t addr = uint32_t(__cvta_generic_to_shared(
                queries + (warp * 16 + (lane & 15)) * SCORE_STRIDE + k + (lane >> 4) * 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(qa[ks][0]), "=r"(qa[ks][1]), "=r"(qa[ks][2]), "=r"(qa[ks][3])
                : "r"(addr));
        }

        const uint32_t* table = s.index_tables + int64_t(s_first_entry) * s.index_width;
        const bool gpb16 = (s.groups_per_block == 16);

        auto issue_keys = [&](bf16* dst, int64_t base) {
            if (gpb16) {
                const int64_t b0 = base >> 4;
                uint32_t blk[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int64_t col = b0 + q;
                    blk[q] = (base + q * 16 < max_vis && col < s.index_width) ? table[col] : NO_BLOCK;
                }
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int row = r0 + it * 8;
                    const int64_t group = base + row;
                    const uint32_t block = (group < max_vis) ? blk[row >> 4] : NO_BLOCK;
                    const bool valid = block != NO_BLOCK;
                    const bf16* src = s.index_keys;
                    if (valid)
                        src += int64_t(block) * s.index_stride + (row & 15) * ID + chunk * 8;
                    copy_async16(dst + row * SCORE_STRIDE + chunk * 8, src, valid);
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int row = r0 + it * 8;
                    const int64_t group = base + row;
                    int64_t col = group / s.groups_per_block;
                    const uint32_t block =
                        (group < max_vis && col < s.index_width) ? table[col] : NO_BLOCK;
                    const bool valid = block != NO_BLOCK;
                    const bf16* src = s.index_keys;
                    if (valid)
                        src += int64_t(block) * s.index_stride
                            + (group % s.groups_per_block) * ID + chunk * 8;
                    copy_async16(dst + row * SCORE_STRIDE + chunk * 8, src, valid);
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        issue_keys(keys_buf[0], base0);
        int stage = 0;
        for (int64_t base = base0; base < max_vis; base += stride) {
            const int64_t next_base = base + stride;
            const bool has_next = next_base < max_vis;
            if (has_next) {
                issue_keys(keys_buf[1 - stage], next_base);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            const bf16* cur_keys = keys_buf[stage];
            float accum[8][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k = ks * 16;
                #pragma unroll
                for (int strip = 0; strip < 8; ++strip) {
                    int key_row = strip * 8 + (lane & 7);
                    unsigned b0, b1;
                    uint32_t key_addr = uint32_t(__cvta_generic_to_shared(
                        cur_keys + key_row * SCORE_STRIDE + k + ((lane >> 3) & 1) * 8));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0), "=r"(b1) : "r"(key_addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(accum[strip][0]), "+f"(accum[strip][1]),
                          "+f"(accum[strip][2]), "+f"(accum[strip][3])
                        : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]),
                          "r"(b0), "r"(b1));
                }
            }

            #pragma unroll
            for (int strip = 0; strip < 8; ++strip) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float pair[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float v = fmaxf(accum[strip][half * 2 + j], 0.f);
                        float h1 = __shfl_down_sync(0xffffffffu, v, 4, 16);
                        float h2 = __shfl_down_sync(0xffffffffu, v, 8, 16);
                        float h3 = __shfl_down_sync(0xffffffffu, v, 12, 16);
                        pair[j] = ((v + h1) + h2) + h3;
                    }
                    int u = (lane >> 4) + half * 2;
                    int m = warp * 4 + u;
                    int64_t group = base + strip * 8 + (lane & 3) * 2;
                    if ((lane & 15) < 4 && m < tile_n && s_live[m]) {
                        int vis = s_vis[m];
                        if (vis > BLOCK_TOPK && group < vis) {
                            int local_row = (t_base - s.sub_start) + m;
                            float* row_out = s.scores + int64_t(local_row) * s.columns;
                            if (group + 1 < vis) {
                                if ((reinterpret_cast<uintptr_t>(row_out + group) & 7u) == 0u) {
                                    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};"
                                        :: "l"(row_out + group), "f"(pair[0]), "f"(pair[1])
                                        : "memory");
                                } else {
                                    row_out[group] = pair[0];
                                    row_out[group + 1] = pair[1];
                                }
                            } else {
                                row_out[group] = pair[0];
                            }
                        }
                    }
                }
            }
            if (has_next) {
                __syncthreads();
                stage ^= 1;
            }
        }
        return;
    }

    // Boundary path: the 16-token tile spans a request boundary. Score each live token with
    // `vis > BLOCK_TOPK` cooperatively across all 4 warps (each warp handles 16 columns = 2 strips).
    for (int m = 0; m < tile_n; ++m) {
        if (!s_live[m] || s_vis[m] <= BLOCK_TOPK) continue;
        const int vis = s_vis[m];
        if (base0 >= vis) continue;
        const uint32_t* table = s.index_tables + int64_t(s_entry[m]) * s.index_width;

        // Rows 0..3 hold token `m`'s 4 index heads; rows 4..15 read harmlessly from row 0..3
        // (ignored when storing since only `u == 0` writes).
        unsigned qa[8][4];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k = ks * 16;
            int qrow = m * 4 + (lane & 3);
            uint32_t addr = uint32_t(__cvta_generic_to_shared(
                queries + qrow * SCORE_STRIDE + k + (lane >> 4) * 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(qa[ks][0]), "=r"(qa[ks][1]), "=r"(qa[ks][2]), "=r"(qa[ks][3])
                : "r"(addr));
        }

        for (int64_t base = base0; base < vis; base += stride) {
            bf16* cur_keys = keys_buf[0];
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int row = r0 + it * 8;
                const int64_t group = base + row;
                int64_t col = group / s.groups_per_block;
                const uint32_t block =
                    (group < vis && col < s.index_width) ? table[col] : NO_BLOCK;
                const bool valid = block != NO_BLOCK;
                const bf16* src = s.index_keys;
                if (valid)
                    src += int64_t(block) * s.index_stride
                        + (group % s.groups_per_block) * ID + chunk * 8;
                copy_async16(cur_keys + row * SCORE_STRIDE + chunk * 8, src, valid);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            float accum[2][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k = ks * 16;
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    int key_row = warp * 16 + part * 8 + (lane & 7);
                    unsigned b0, b1;
                    uint32_t key_addr = uint32_t(__cvta_generic_to_shared(
                        cur_keys + key_row * SCORE_STRIDE + k + ((lane >> 3) & 1) * 8));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b0), "=r"(b1) : "r"(key_addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(accum[part][0]), "+f"(accum[part][1]),
                          "+f"(accum[part][2]), "+f"(accum[part][3])
                        : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]),
                          "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                float pair[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(accum[part][j], 0.f);
                    float h1 = __shfl_down_sync(0xffffffffu, v, 4, 16);
                    float h2 = __shfl_down_sync(0xffffffffu, v, 8, 16);
                    float h3 = __shfl_down_sync(0xffffffffu, v, 12, 16);
                    pair[j] = ((v + h1) + h2) + h3;
                }
                int64_t group = base + warp * 16 + part * 8 + (lane & 3) * 2;
                if (lane < 4 && group < vis) {
                    int local_row = (t_base - s.sub_start) + m;
                    float* row_out = s.scores + int64_t(local_row) * s.columns;
                    row_out[group] = pair[0];
                    if (group + 1 < vis) row_out[group + 1] = pair[1];
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Stage 2b: Exact ascending top-512 selectors writing `[local_rows, 512]` I32
// ============================================================================

struct Selected {
    bool live;
    int visible;
    int kept;
};

__device__ __forceinline__ Selected selected_of(
    const int* position, const uint8_t* live, int tokens, int row) {
    Selected s{};
    s.live = row < tokens && live[row] != 0;
    if (!s.live) return s;
    int64_t p = position[row];
    s.visible = p >= 0 ? int((p + 1) / COMPRESS) : 0;
    s.kept = s.visible < BLOCK_TOPK ? s.visible : BLOCK_TOPK;
    return s;
}

template <int Threads>
__device__ __forceinline__ void ascend(int* selected, int kept, int visible, uint32_t* bitmap) {
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage temporary;
    const int words = (visible + 31) / 32;
    for (int w = int(threadIdx.x); w < words; w += Threads) bitmap[w] = 0;
    __syncthreads();
    for (int i = int(threadIdx.x); i < kept; i += Threads)
        atomicOr(&bitmap[selected[i] >> 5], 1u << (selected[i] & 31));
    __syncthreads();

    const int per = (words + Threads - 1) / Threads;
    const int first = int(threadIdx.x) * per;
    const int last = (first + per) < words ? (first + per) : words;
    int count = 0;
    for (int w = first; w < last; ++w) count += __popc(bitmap[w]);
    int slot;
    Scan(temporary).ExclusiveSum(count, slot);
    for (int w = first; w < last; ++w) {
        for (uint32_t bits = bitmap[w]; bits != 0; bits &= bits - 1)
            selected[slot++] = w * 32 + __ffs(bits) - 1;
    }
    __syncthreads();
}

// Selector 1: single-CTA vLLM 4096-bin histogram + bitmap ascending sort (`columns <= 20480`).
template <int Vectors>
__global__ __launch_bounds__(1024, 1) void histogram_groups_kernel(
    const float* scores,
    const int* position,
    const uint8_t* live,
    int tokens,
    int sub_start,
    int out_row_offset,
    int64_t columns,
    int* best_out) {
    namespace hist = vllm::topk_histogram_4096;
    __shared__ __align__(128) unsigned char scratch[sizeof(hist::Histogram4096Smem<512, 12>)];
    __shared__ int selected[BLOCK_TOPK];
    static_assert(
        sizeof(scratch) >= Vectors * 4 * 1024 / 32 * sizeof(uint32_t),
        "bitmap fits in spent histogram scratch");

    const int local_r = int(blockIdx.x);
    const int row = sub_start + local_r;
    const int tid = int(threadIdx.x);
    int* out = best_out + int64_t(out_row_offset + local_r) * BLOCK_TOPK;

    Selected s = selected_of(position, live, tokens, row);
    if (!s.live) {
        if (tid < BLOCK_TOPK) out[tid] = -1;
        return;
    }
    if (s.visible <= BLOCK_TOPK) {
        if (tid < BLOCK_TOPK) out[tid] = tid < s.kept ? tid : -1;
        return;
    }
    hist::histogram_4096_topk<512, 12, Vectors, true, hist::OverflowRecovery::kFp32Rescan>(
        scores + int64_t(local_r) * columns, selected, s.visible, scratch);
    __syncthreads();
    ascend<1024>(selected, s.kept, s.visible, reinterpret_cast<uint32_t*>(scratch));
    if (tid < BLOCK_TOPK) out[tid] = selected[tid];
}

// Selector 2: cluster-distributed 3-pass radix top-512 (`columns <= 65536`).
namespace radix {

constexpr int kBins = 4096;
constexpr int kTop = 512;
constexpr int kBlock = 1024;
constexpr int kMaxParts = 16;

__device__ __forceinline__ uint32_t key_of(float x) {
    uint32_t b;
    asm("mov.b32 %0, %1;" : "=r"(b) : "f"(x));
    if (b == 0x80000000u) b = 0;
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ void load4(const float* p, int n, uint32_t* key) {
    if (n >= 4) {
        float4 v = *reinterpret_cast<const float4*>(p);
        key[0] = key_of(v.x);
        key[1] = key_of(v.y);
        key[2] = key_of(v.z);
        key[3] = key_of(v.w);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) key[j] = j < n ? key_of(p[j]) : 0u;
    }
}

__device__ __forceinline__ void cluster_barrier() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <typename T>
__device__ __forceinline__ T block_scan(
    T value, T* warptot, T* warpbase, T* total, int lane, int warp) {
    T incl = value;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        T v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) warptot[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        T t = warptot[lane], u = t;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            T v = __shfl_up_sync(0xffffffffu, u, o);
            if (lane >= o) u += v;
        }
        warpbase[lane] = u - t;
        if (lane == 31) *total = u;
    }
    __syncthreads();
    return warpbase[warp] + (incl - value);
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t value) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) value += __shfl_xor_sync(0xffffffffu, value, o);
    return value;
}

__device__ __forceinline__ uint32_t warp_inclusive_u32(uint32_t value, int lane) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, value, o);
        if (lane >= o) value += v;
    }
    return value;
}

__device__ __forceinline__ uint32_t field(uint64_t packed, int i) {
    return uint32_t(packed >> (16 * i)) & 0xffffu;
}

template <int NV>
__global__ void __launch_bounds__(kBlock) select_groups_kernel(
    const float* scores,
    const int* position,
    const uint8_t* live,
    int tokens,
    int sub_start,
    int out_row_offset,
    int64_t columns,
    int parts,
    int* best_out) {
    static_assert(NV <= 4, "vector index count fits 16-bit packed scan field");
    __shared__ __align__(16) uint32_t hist[kBins];
    __shared__ __align__(16) uint32_t slice[kBins / 2];
    __shared__ uint32_t slice_total, own_counts[2];
    __shared__ uint32_t warptot[32], warpbase[32], s_total, s_digit, s_above, s_count;
    __shared__ uint64_t warptot64[32], warpbase64[32], s_total64;
    __shared__ uint32_t s_counts[2 * kMaxParts];
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    const int local_r = int(blockIdx.y);
    const int row = sub_start + local_r;
    const int rank = int(blockIdx.x);
    const int P = parts;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    Selected s = selected_of(position, live, tokens, row);
    const int V = s.visible;
    int* out = best_out + int64_t(out_row_offset + local_r) * kTop;

    if (!s.live || V <= kTop) {
        if (rank == 0 && tid < kTop) {
            out[tid] = (s.live && tid < s.kept) ? tid : -1;
        }
        return;
    }

    const int nvec = V >> 2;
    const int vlo = int((long long)nvec * rank / P);
    const int vhi = rank == P - 1 ? V : 4 * int((long long)nvec * (rank + 1) / P);
    uint32_t key[NV][4];
    uint32_t valid = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int vg = vlo + tid + i * kBlock;
        const int n = vhi - 4 * vg;
        load4(scores + int64_t(local_r) * columns + 4 * vg, n, key[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (j < n) valid |= 1u << (4 * i + j);
    }

    const int width = kBins / P;
    uint32_t prefix = 0, mask = 0, need = kTop, count = 0;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 20 : (pass == 1 ? 8 : 0);
        const uint32_t digits = pass == 2 ? 0xffu : 0xfffu;
        *reinterpret_cast<uint4*>(hist + 4 * tid) = make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < NV; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (((valid >> (4 * i + j)) & 1u) && (key[i][j] & mask) == prefix)
                    atomicAdd(&hist[(key[i][j] >> shift) & digits], 1u);
        cluster_barrier();
        if (tid < width / 4) *reinterpret_cast<uint4*>(slice + 4 * tid) = make_uint4(0, 0, 0, 0);
        if (tid == 0) slice_total = 0;
        __syncthreads();

        {
            const int source = tid / (width / 4), at = 4 * (tid % (width / 4));
            const uint32_t* remote = cluster.map_shared_rank(hist, source);
            const uint4 v = *reinterpret_cast<const uint4*>(remote + rank * width + at);
            atomicAdd(&slice[at], v.x);
            atomicAdd(&slice[at + 1], v.y);
            atomicAdd(&slice[at + 2], v.z);
            atomicAdd(&slice[at + 3], v.w);
        }
        __syncthreads();
        {
            uint32_t part = 0;
            for (int b = tid; b < width; b += kBlock) part += slice[b];
            part = warp_sum_u32(part);
            if (lane == 0 && part != 0) atomicAdd(&slice_total, part);
        }
        cluster_barrier();

        if (warp == 0) {
            const uint32_t own = lane < P ? *cluster.map_shared_rank(&slice_total, lane) : 0u;
            const uint32_t through = warp_inclusive_u32(own, lane);
            const uint32_t total = __shfl_sync(0xffffffffu, through, 31);
            const uint32_t skip = total - need;
            const int holder = __ffs(__ballot_sync(0xffffffffu, lane < P && through > skip)) - 1;
            const uint32_t holder_below = __shfl_sync(0xffffffffu, through - own, holder);
            const int run = width / 32;
            const uint32_t* bins = cluster.map_shared_rank(slice, holder) + lane * run;
            uint32_t sum = 0;
            for (int v = 0; v < run; v += 4) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(bins + v);
                sum += (h4.x + h4.y) + (h4.z + h4.w);
            }
            const uint32_t below = holder_below + warp_inclusive_u32(sum, lane) - sum;
            if (below <= skip && skip < below + sum) {
                uint32_t acc = below;
                for (int v = 0; v < run; ++v) {
                    const uint32_t c = bins[v];
                    if (skip < acc + c) {
                        s_digit = uint32_t(holder * width + lane * run + v);
                        s_count = c;
                        s_above = total - (acc + c);
                        break;
                    }
                    acc += c;
                }
            }
        }
        __syncthreads();
        need -= s_above;
        prefix |= s_digit << shift;
        mask |= digits << shift;
        count = s_count;
        if (count == need) break;
    }

    const bool ties = count > need;
    uint32_t above = 0, boundary = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bit = 1u << (4 * i + j);
            if (!(valid & bit)) continue;
            const uint32_t k = key[i][j] & mask;
            if (k > prefix) above |= bit;
            else if (k == prefix) boundary |= bit;
        }

    const uint32_t packed = __popc(above) | (__popc(boundary) << 16);
    block_scan<uint32_t>(packed, warptot, warpbase, &s_total, lane, warp);
    if (tid == 0) {
        own_counts[0] = s_total & 0xffffu;
        own_counts[1] = s_total >> 16;
    }
    cluster_barrier();
    if (tid < 2 * P) s_counts[tid] = cluster.map_shared_rank(own_counts, tid >> 1)[tid & 1];
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    __syncthreads();

    uint32_t base = 0, tie_base = 0;
    for (int q = 0; q < rank; ++q) {
        const uint32_t equal = s_counts[2 * q + 1];
        const uint32_t left = need > tie_base ? need - tie_base : 0;
        base += s_counts[2 * q] + (ties ? min(equal, left) : equal);
        tie_base += equal;
    }

    if (ties) {
        uint64_t mine = 0;
        #pragma unroll
        for (int i = 0; i < NV; ++i)
            mine |= uint64_t(__popc((boundary >> (4 * i)) & 0xfu)) << (16 * i);
        const uint64_t before = block_scan<uint64_t>(mine, warptot64, warpbase64, &s_total64, lane, warp);
        const uint64_t totals = s_total64;
        uint32_t run = tie_base;
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            uint32_t place = run + field(before, i);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bit = 1u << (4 * i + j);
                if (!(boundary & bit)) continue;
                if (place >= need) boundary &= ~bit;
                ++place;
            }
            run += field(totals, i);
        }
    }

    const uint32_t picked = above | boundary;
    uint64_t mine = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i)
        mine |= uint64_t(__popc((picked >> (4 * i)) & 0xfu)) << (16 * i);
    const uint64_t before = block_scan<uint64_t>(mine, warptot64, warpbase64, &s_total64, lane, warp);
    const uint64_t totals = s_total64;
    uint32_t run = base;
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        uint32_t slot = run + field(before, i);
        const int g0 = 4 * (vlo + tid + i * kBlock);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (picked & (1u << (4 * i + j))) out[slot++] = g0 + j;
        run += field(totals, i);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int NV>
inline cudaError_t launch_groups(
    cudaStream_t stream,
    const float* scores,
    const int* position,
    const uint8_t* live,
    int tokens,
    int sub_start,
    int out_row_offset,
    int64_t columns,
    int chunk,
    int parts,
    int* best_out) {
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kBlock);
    config.gridDim = dim3(unsigned(parts), unsigned(chunk));
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {unsigned(parts), 1u, 1u};
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(
        &config,
        select_groups_kernel<NV>,
        scores,
        position,
        live,
        tokens,
        sub_start,
        out_row_offset,
        columns,
        parts,
        best_out);
}

inline cudaError_t launch_select_groups(
    cudaStream_t stream,
    const float* scores,
    const int* position,
    const uint8_t* live,
    int tokens,
    int sub_start,
    int out_row_offset,
    int64_t columns,
    int chunk,
    int parts,
    int* best_out) {
    if (parts != 2 && parts != 4 && parts != 8 && parts != 16) return cudaErrorInvalidValue;
    if (columns <= int64_t(1) * kBins * parts)
        return launch_groups<1>(
            stream, scores, position, live, tokens, sub_start, out_row_offset, columns, chunk,
            parts, best_out);
    if (columns <= int64_t(2) * kBins * parts)
        return launch_groups<2>(
            stream, scores, position, live, tokens, sub_start, out_row_offset, columns, chunk,
            parts, best_out);
    if (columns <= int64_t(4) * kBins * parts)
        return launch_groups<4>(
            stream, scores, position, live, tokens, sub_start, out_row_offset, columns, chunk,
            parts, best_out);
    return cudaErrorInvalidValue;
}

}  // namespace radix

// Selector 3: hierarchical 4096->512 exact partition reduction (`columns > 65536`).
template <bool Final>
__global__ void partition_top512_groups_kernel(
    const float* scores,
    const int* indices,
    float* top_scores,
    int* top_indices,
    int64_t width,
    int output_width,
    const int* position,
    const uint8_t* live,
    int tokens,
    int sub_start,
    int out_row_offset) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temporary;
    __shared__ int histogram[256], selected_rank, selected_count;
    __shared__ uint32_t selected_prefix;
    const int local_r = int(blockIdx.x);
    const int partition = int(blockIdx.y);
    const int row = sub_start + local_r;
    Selected s = selected_of(position, live, tokens, row);

    if constexpr (Final) {
        int* out = top_indices + int64_t(out_row_offset + local_r) * BLOCK_TOPK;
        if (!s.live) {
            for (int i = int(threadIdx.x); i < BLOCK_TOPK; i += 256) out[i] = -1;
            return;
        }
        if (s.visible <= BLOCK_TOPK) {
            for (int i = int(threadIdx.x); i < BLOCK_TOPK; i += 256)
                out[i] = i < s.kept ? i : -1;
            return;
        }
    } else {
        if (!s.live || s.visible <= BLOCK_TOPK) return;
    }

    int64_t bound = width;
    if (indices == nullptr) bound = s.visible < width ? s.visible : width;
    float keys[16];
    int ids[16];
    uint32_t ordered[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int64_t index = int64_t(partition) * 4096 + int(threadIdx.x) * 16 + i;
        bool valid = index < bound;
        keys[i] = valid ? scores[int64_t(local_r) * width + index] : -CUDART_INF_F;
        ids[i] = valid ? (indices ? indices[int64_t(local_r) * width + index] : int(index)) : -1;
        uint32_t bits = __float_as_uint(keys[i]) == 0x80000000u ? 0u : __float_as_uint(keys[i]);
        ordered[i] = keys[i] == keys[i]
            ? bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u)
            : 0xffffffffu;
    }

    uint32_t prefix = 0, mask = 0;
    int rank = 511, lane = int(threadIdx.x) % 32;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            bool active = (ordered[i] & mask) == prefix;
            unsigned participants = __ballot_sync(0xffffffffu, active);
            if (active) {
                int digit = (ordered[i] >> shift) & 255;
                unsigned peers = __match_any_sync(participants, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(histogram + digit, __popc(peers));
            }
        }
        __syncthreads();
        int digit = 255 - int(threadIdx.x);
        int count = histogram[digit], preceding;
        Scan(temporary).ExclusiveSum(count, preceding);
        if (rank >= preceding && rank < preceding + count) {
            selected_rank = rank - preceding;
            selected_count = count;
            selected_prefix = prefix | (uint32_t(digit) << shift);
        }
        __syncthreads();
        prefix = selected_prefix;
        rank = selected_rank;
        mask |= 255u << shift;
        if (selected_count == 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                if ((ordered[i] & mask) == prefix) atomicExch(&selected_prefix, ordered[i]);
            __syncthreads();
            prefix = selected_prefix;
            break;
        }
    }

    int greater = 0, equal = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        greater += ordered[i] > prefix;
        equal += ordered[i] == prefix;
    }
    int greater_offset, greater_total, equal_offset;
    Scan(temporary).ExclusiveSum(greater, greater_offset, greater_total);
    __syncthreads();
    Scan(temporary).ExclusiveSum(equal, equal_offset);
    __syncthreads();

    bool chosen[16];
    int count = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        chosen[i] = ordered[i] > prefix || (ordered[i] == prefix && equal_offset++ < 512 - greater_total);
        count += chosen[i];
    }
    int destination;
    Scan(temporary).ExclusiveSum(count, destination);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (!chosen[i]) continue;
        if constexpr (Final) {
            if (destination < BLOCK_TOPK) {
                top_indices[int64_t(out_row_offset + local_r) * BLOCK_TOPK + destination] = ids[i];
            }
        } else {
            int64_t at = int64_t(local_r) * output_width + partition * 512 + destination;
            top_scores[at] = keys[i];
            top_indices[at] = ids[i];
        }
        ++destination;
    }
}

// Fill trailing shard padding rows `[fill_start, local_rows)` of `best_out` with `-1`.
__global__ __launch_bounds__(256) void fill_neg_one_kernel(
    int* best_out, int fill_start, int local_rows) {
    const int r = fill_start + int(blockIdx.x);
    if (r >= local_rows) return;
    int* dst = best_out + int64_t(r) * BLOCK_TOPK;
    for (int c = int(threadIdx.x); c < BLOCK_TOPK; c += 256) dst[c] = -1;
}

// Stage 3: expand `[tokens, 512]` ascending group IDs into `[tokens, 2051]` token positions.
__global__ __launch_bounds__(256) void expand_selection_kernel(
    const int* best,
    const int* position,
    const uint8_t* live,
    int tokens,
    int* selection) {
    const int row = int(blockIdx.x);
    if (row >= tokens) return;
    const int tid = int(threadIdx.x);
    const bool is_live = live[row] != 0;
    const int pos = (is_live && position[row] >= 0) ? position[row] : 0;
    const int visible = is_live ? ((pos + 1) / COMPRESS) : 0;
    const int partial = is_live ? ((pos + 1) % COMPRESS) : 0;
    const int kept = visible < BLOCK_TOPK ? visible : BLOCK_TOPK;
    const int expanded = kept * COMPRESS;
    const int count = expanded + partial;

    const int* my_best = best + int64_t(row) * BLOCK_TOPK;
    int* out = selection + int64_t(row) * SELECTION;
    for (int c = tid; c < SELECTION; c += 256) {
        int value = -1;
        if (c < expanded) {
            value = my_best[c >> 2] * COMPRESS + (c & 3);
        } else if (c < count) {
            value = visible * COMPRESS + (c - expanded);
        }
        out[c] = value;
    }
}

struct KernelAttr {
    const void* kernel;
    int shared;
    bool cluster;
};

cudaError_t set_attributes() {
    const KernelAttr attrs[] = {
        {(const void*)prefill_scores_kernel, PREFILL_SCORES_SMEM, false},
        {(const void*)radix::select_groups_kernel<1>, 0, true},
        {(const void*)radix::select_groups_kernel<2>, 0, true},
        {(const void*)radix::select_groups_kernel<4>, 0, true},
    };
    for (const KernelAttr& a : attrs) {
        cudaFuncAttributes now{};
        if (cudaError_t st = cudaFuncGetAttributes(&now, a.kernel)) return st;
        if (now.maxDynamicSharedSizeBytes < a.shared) {
            if (cudaError_t st = cudaFuncSetAttribute(
                    a.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, a.shared))
                return st;
        }
        if (a.shared > 48 * 1024
            && now.preferredShmemCarveout != cudaSharedmemCarveoutMaxShared) {
            if (cudaError_t st = cudaFuncSetAttribute(
                    a.kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared))
                return st;
        }
        if (a.cluster && now.nonPortableClusterSizeAllowed == 0) {
            if (cudaError_t st = cudaFuncSetAttribute(
                    a.kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1))
                return st;
        }
    }
    return cudaSuccess;
}

cudaError_t attributes_on_device() {
    static hlse::OncePerDevice done;
    int device = 0;
    if (cudaError_t st = cudaGetDevice(&device)) return st;
    if (done.is_set(device)) return cudaSuccess;
    if (cudaError_t st = set_attributes()) return st;
    done.mark_set(device);
    return cudaSuccess;
}

int run_prepare(Call* call, cudaStream_t stream) {
    const int tokens = int(call->tokens);
    if (tokens <= 0) return 0;
    PrepareArgs p{};
    p.projected = as<bf16>(call->projected);
    p.q_layernorm = as<bf16>(call->q_layernorm);
    p.k_layernorm = as<bf16>(call->k_layernorm);
    p.cos = as<float>(call->cos);
    p.sin = as<float>(call->sin);
    p.inv_freq = as<float>(call->inv_freq);
    p.coordinates = as<int>(call->coordinates);
    p.position = as<int>(call->position);
    p.entry = as<uint32_t>(call->entry);
    p.state_entry = as<uint32_t>(call->state_entry);
    p.live = as<uint8_t>(call->live);
    p.leading = as<int>(call->leading);
    p.trailing = as<int>(call->trailing);
    p.slots = as<int64_t>(call->slots);
    p.ring_override = as<uint32_t>(call->ring_override);
    p.queries = as<uint32_t>(call->queries);
    p.index_query = as<bf16>(call->index_query);
    p.index_keys = as<bf16>(call->index_keys);
    p.index_stride = call->index_stride;
    p.groups_per_block = int(call->groups_per_block);
    p.index_tables = as<uint32_t>(call->index_tables);
    p.table_entries = int(call->table_entries);
    p.index_width = int(call->index_width);
    p.index_written = as<uint8_t>(call->index_written);
    p.ring_keys = as<bf16>(call->ring_keys);
    p.ring_positions = as<int>(call->ring_positions);
    p.ring_key_pages = as<int64_t>(call->ring_key_pages);
    p.ring_pos_pages = as<int64_t>(call->ring_pos_pages);
    p.token_key_pages = as<int64_t>(call->token_key_pages);
    p.token_pos_pages = as<int64_t>(call->token_pos_pages);
    p.tokens = tokens;
    p.capacity = int(call->capacity);
    p.lanes = int(call->lanes);
    p.axes = int(call->axes);
    uint32_t eps_u32 = uint32_t(call->eps_bits);
    std::memcpy(&p.eps, &eps_u32, sizeof(float));
    p.mrope_interleaved = int(call->mrope_interleaved);
    p.mrope_halves[0] = int(call->mrope_half_0);
    p.mrope_halves[1] = int(call->mrope_half_1);
    p.mrope_halves[2] = int(call->mrope_half_2);
    p.mrope_halves[3] = int(call->mrope_half_3);

    index_prepare_kernel<<<dim3(unsigned(tokens)), dim3(160), 0, stream>>>(p);
    CHECKED(cudaGetLastError());
    ring_update_kernel<<<dim3(unsigned(tokens)), dim3(128), 0, stream>>>(p);
    CHECKED(cudaGetLastError());
    return 0;
}

int run_topk(Call* call, cudaStream_t stream) {
    CHECKED(attributes_on_device());
    const int tokens = int(call->tokens);
    const int row_start = int(call->row_start);
    const int local_rows = int(call->local_rows);
    const int sub_start = int(call->sub_start);
    const int sub_end = int(call->sub_end);
    const int sub_len = sub_end - sub_start;
    const int64_t columns = call->columns;
    int* best_out = as<int>(call->best_out);

    if (sub_len > 0) {
        const int out_row_offset = sub_start - row_start;
        const int token_tiles = (sub_len + 15) / 16;
        const int64_t col_tiles = (columns + 63) / 64;
        // Spread column tiles across SMs so small token counts still saturate the device.
        int64_t target_ctas = call->multiprocessors * 4;
        int64_t across = (target_ctas + token_tiles - 1) / token_tiles;
        if (across < 1) across = 1;
        if (across > col_tiles) across = col_tiles;
        if (across > 512) across = 512;

        PrefillScoresArgs s{};
        s.index_query = as<bf16>(call->index_query);
        s.index_keys = as<bf16>(call->index_keys);
        s.index_stride = call->index_stride;
        s.groups_per_block = int(call->groups_per_block);
        s.index_tables = as<uint32_t>(call->index_tables);
        s.index_width = int(call->index_width);
        s.position = as<int>(call->position);
        s.entry = as<uint32_t>(call->entry);
        s.live = as<uint8_t>(call->live);
        s.tokens = tokens;
        s.sub_start = sub_start;
        s.sub_end = sub_end;
        s.scores = as<float>(call->scores);
        s.columns = columns;

        prefill_scores_kernel<<<
            dim3(unsigned(token_tiles), unsigned(across > 0 ? across : 1)),
            dim3(128),
            PREFILL_SCORES_SMEM,
            stream>>>(s);
        CHECKED(cudaGetLastError());

        const float* scores = as<float>(call->scores);
        const int* position = as<int>(call->position);
        const uint8_t* live = as<uint8_t>(call->live);

        switch (call->select_mode) {
        case HLSE_PREFILL_MODE_HISTOGRAM:
            if (columns > HISTOGRAM_COLUMNS)
                return refuse(call, "prefill_select: histogram requires columns <= %lld, got %lld",
                    static_cast<long long>(HISTOGRAM_COLUMNS), static_cast<long long>(columns));
            if (columns <= 4096) {
                histogram_groups_kernel<1><<<dim3(unsigned(sub_len)), dim3(1024), 0, stream>>>(
                    scores, position, live, tokens, sub_start, out_row_offset, columns, best_out);
            } else {
                histogram_groups_kernel<5><<<dim3(unsigned(sub_len)), dim3(1024), 0, stream>>>(
                    scores, position, live, tokens, sub_start, out_row_offset, columns, best_out);
            }
            CHECKED(cudaGetLastError());
            break;
        case HLSE_PREFILL_MODE_RADIX: {
            const int parts = int(call->radix_parts);
            CHECKED(radix::launch_select_groups(
                stream, scores, position, live, tokens, sub_start, out_row_offset, columns,
                sub_len, parts, best_out));
            break;
        }
        case HLSE_PREFILL_MODE_PARTITION: {
            int64_t width = columns;
            int64_t top_width = call->top_width;
            const float* level_scores = scores;
            const int* level_indices = nullptr;
            int level = 0;
            while (width > 4096) {
                int64_t partitions = (width + 4095) / 4096;
                int64_t next = partitions * 512;
                float* out_scores =
                    as<float>(call->top_scores) + (level % 2) * int64_t(sub_len) * top_width;
                int* out_indices =
                    as<int>(call->top_indices) + (level % 2) * int64_t(sub_len) * top_width;
                partition_top512_groups_kernel<false>
                    <<<dim3(unsigned(sub_len), unsigned(partitions)), dim3(256), 0, stream>>>(
                        level_scores, level_indices, out_scores, out_indices, width, int(next),
                        position, live, tokens, sub_start, out_row_offset);
                CHECKED(cudaGetLastError());
                level_scores = out_scores;
                level_indices = out_indices;
                width = next;
                ++level;
            }
            partition_top512_groups_kernel<true>
                <<<dim3(unsigned(sub_len)), dim3(256), 0, stream>>>(
                    level_scores, level_indices, nullptr, best_out, width, BLOCK_TOPK,
                    position, live, tokens, sub_start, out_row_offset);
            CHECKED(cudaGetLastError());
            break;
        }
        default:
            return refuse(call, "prefill_select: unsupported select_mode %lld",
                static_cast<long long>(call->select_mode));
        }
    }

    const int fill_start = int(call->fill_tail_start);
    if (fill_start < local_rows) {
        fill_neg_one_kernel<<<dim3(unsigned(local_rows - fill_start)), dim3(256), 0, stream>>>(
            best_out, fill_start, local_rows);
        CHECKED(cudaGetLastError());
    }
    return 0;
}

int run_expand(Call* call, cudaStream_t stream) {
    const int tokens = int(call->tokens);
    if (tokens <= 0) return 0;
    expand_selection_kernel<<<dim3(unsigned(tokens)), dim3(256), 0, stream>>>(
        as<int>(call->best_out),
        as<int>(call->position),
        as<uint8_t>(call->live),
        tokens,
        as<int>(call->selection));
    CHECKED(cudaGetLastError());
    return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_prefill_select_call* call, void* stream) {
    if (call == nullptr) return 1;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    switch (call->stage) {
    case HLSE_PREFILL_SELECT_PREPARE:
        return run_prepare(call, cu_stream);
    case HLSE_PREFILL_SELECT_TOPK:
        return run_topk(call, cu_stream);
    case HLSE_PREFILL_SELECT_EXPAND:
        return run_expand(call, cu_stream);
    default:
        return refuse(call, "prefill_select: unknown stage %lld",
            static_cast<long long>(call->stage));
    }
}

extern "C" int32_t hlse_plan(
    const hlse_prefill_select_call* call, struct hlse_plan* plan, void* stream) {
    (void)plan;
    (void)stream;
    if (call == nullptr) return 1;
    auto* reported = const_cast<Call*>(call);
    if (cudaError_t st = attributes_on_device())
        return refuse(reported, "prefill_select: setting attributes: %s", cudaGetErrorString(st));
    return 0;
}
