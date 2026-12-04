// SPDX-License-Identifier: Apache-2.0
//
// The positions each token attends: the four positions of each of its 512 best groups (all of
// them when it sees 512 or fewer), then the positions of its own unfinished group up to itself.
//
//   visible = (position + 1) / 4,   kept = min(512, visible),   tail = (position + 1) mod 4
//   chosen[t] = 4 g + 0..3 for the kept groups g, then 4 visible + 0 .. tail − 1, count last
//
// `chosen` holds `SELECTION` (2052) ints a token row: the positions, then the count at entry
// 2051. A token of no request selects nothing (count 0). The order of the selected groups is
// free. Three selectors serve the step's score width (`columns`, the block tables' groups):
//
// - up to 20480 groups (or up to 36864 groups when rows > 4): vLLM's histogram top-k
//   (`vendor/vllm`), one block a token with exact FP32 tie breaking and PDL;
// - a step of at most four tokens over more than 20480 groups: a 12-bit radix pass on the
//   score's order-preserving key, one cluster of blocks a token (`select_kernel`);
// - any other step over more than 36864 groups: an exact hierarchical top-512 over partitions of
//   4096 groups (`partition_top512_kernel`), reduced until one partition remains.

#pragma once

namespace qsa {

/// A token's selection facts: whether it selects at all, its visible groups, and its tail.
struct Selected {
    bool live;
    int visible, kept, tail, count;
};

__device__ __forceinline__ Selected selected_of(const int* position, const uint8_t* live,
    int tokens, int row) {
    Selected s{};
    s.live = row < tokens && live[row];
    if (!s.live) return s;
    int64_t p = position[row];
    s.visible = int((p + 1) / COMPRESS);
    s.kept = min(BLOCK_TOPK, s.visible);
    s.tail = int((p + 1) % COMPRESS);
    s.count = s.kept * COMPRESS + s.tail;
    return s;
}

/// The positions of a token's tail and its count, and −1 past them, from entry `from` on.
__device__ __forceinline__ void finish_selection(int* chosen, const Selected& s, int from, int step) {
    for (int i = from; i < SELECTION; i += step) {
        int value = -1;
        if (i >= s.kept * COMPRESS && i < s.count) value = s.visible * COMPRESS + i - s.kept * COMPRESS;
        if (i == SELECTION - 1) value = s.count;
        if (i >= s.kept * COMPRESS) chosen[i] = value;
    }
}

template<int Vectors>
__global__ __launch_bounds__(1024, 1) void histogram_select_kernel(const float* scores,
    const int* position, const uint8_t* live, int tokens, int* chosen, int64_t width) {
    namespace hist = vllm::topk_histogram_4096;
    __shared__ __align__(128) unsigned char scratch[sizeof(hist::Histogram4096Smem<512, 12>)];
    __shared__ int selected[512];
    int row = blockIdx.x;
    // Wait for `index_scores_kernel` before reading step-produced `position`, `live`, `scores`,
    // and let the attention kernel's TMEM/barrier prologue overlap this block's selection work.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    Selected s = selected_of(position, live, tokens, row);
    int* out = chosen + int64_t(row) * SELECTION;
    if (!s.live) {
        for (int i = threadIdx.x; i < SELECTION; i += blockDim.x) out[i] = i == SELECTION - 1 ? 0 : -1;
        return;
    }
    if (s.visible > BLOCK_TOPK)
        hist::histogram_4096_topk<512, 12, Vectors, true, hist::OverflowRecovery::kFp32Rescan>(
            scores + int64_t(row) * width, selected, s.visible, scratch);
    else if (threadIdx.x < s.kept) selected[threadIdx.x] = threadIdx.x;
    __syncthreads();
    for (int i = threadIdx.x; i < s.kept * COMPRESS; i += blockDim.x) out[i] = selected[i / 4] * 4 + i % 4;
    finish_selection(out, s, threadIdx.x, blockDim.x);
}

/// Row-sharded exact top-512 histogram selection fused with a `RANKS`-rank Lamport multicast
/// gather: each rank selects its `chunk = rows / RANKS` rows (`grid = dim3(chunk), block =
/// dim3(1024)`), multicasts the 512 int32 group indices (`2 KiB/row`, never equal to
/// `LAMPORT_EMPTY = INT_MIN`) over NVSwitch while expanding its own `chosen` rows and clearing the
/// prior Lamport ring slot, then receives all `RANKS - 1` peers' rows in parallel and expands them
/// bit-identically into `chosen`. Every row's selection is the unsharded one's.
template<int Vectors>
__global__ __launch_bounds__(1024, 1) void histogram_select_sharded_kernel(const float* scores,
    const int* position, const uint8_t* live, int tokens, int* chosen, int64_t width,
    uint8_t* multicast, uint8_t* unicast, uint32_t* state, uint64_t stride,
    int rank, int rows, int chunk) {
    namespace hist = vllm::topk_histogram_4096;
    __shared__ __align__(128) unsigned char scratch[sizeof(hist::Histogram4096Smem<512, 12>)];
    static_assert(sizeof(scratch) >= (RANKS - 1) * BLOCK_TOPK * sizeof(int),
        "peer group-index staging fits inside spent histogram scratch");
    static_assert((RANKS - 1) * 128 <= 1024, "a thread a peer's 16-byte pack");
    __shared__ __align__(16) int selected[BLOCK_TOPK];

    const int tid = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int my_row = rank * chunk + b;

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    Lamport col;
    col.initialize(multicast, unicast, state, stride, rank);

    Selected s = selected_of(position, live, tokens, my_row);
    if (!s.live) {
        if (tid < BLOCK_TOPK) selected[tid] = -1;
    } else if (s.visible > BLOCK_TOPK) {
        hist::histogram_4096_topk<512, 12, Vectors, true, hist::OverflowRecovery::kFp32Rescan>(
            scores + int64_t(my_row) * width, selected, s.visible, scratch);
    } else {
        if (tid < s.kept) selected[tid] = tid;
        else if (tid < BLOCK_TOPK) selected[tid] = -1;
    }
    __syncthreads();

    // Multicast this rank's 512 group indices (`128` uint4s = 2 KiB) first so NVSwitch flight
    // overlaps own-row expansion and previous Lamport buffer clearing.
    auto* sending = reinterpret_cast<uint4*>(col.send());
    auto* receiving = reinterpret_cast<const uint4*>(col.receive());
    if (tid < 128) {
        const uint4 v = reinterpret_cast<const uint4*>(selected)[tid];
        asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
            :: "l"(sending + int64_t(my_row) * 128 + tid),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    int* out = chosen + int64_t(my_row) * SELECTION;
    if (!s.live) {
        for (int i = tid; i < SELECTION; i += 1024) out[i] = (i == SELECTION - 1) ? 0 : -1;
    } else {
        for (int i = tid; i < s.kept * COMPRESS; i += 1024) out[i] = selected[i / 4] * 4 + i % 4;
        finish_selection(out, s, tid, 1024);
    }

    col.clear_dirty(unsigned(b) * 1024u + unsigned(tid), unsigned(chunk) * 1024u);
    __syncthreads();
    if (tid == 0) col.arrive_and_rotate(unsigned(chunk), uint32_t(rows) * BLOCK_TOPK * sizeof(int));

    // Receive all `RANKS - 1` peer ranks' group-index rows concurrently (128 threads a peer, a
    // 16-byte pack each) directly into the spent histogram scratch buffer.
    int* peer_sel = reinterpret_cast<int*>(scratch);
    if (tid < (RANKS - 1) * 128) {
        const int pi = tid >> 7;
        const int u = tid & 127;
        const int p_row = lamport_peer(rank, pi + 1) * chunk + b;
        const uint4* ptr = receiving + int64_t(p_row) * 128 + u;
        uint4 rv;
        do {
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(rv.x), "=r"(rv.y), "=r"(rv.z), "=r"(rv.w) : "l"(ptr));
        } while (rv.x == LAMPORT_EMPTY || rv.y == LAMPORT_EMPTY ||
                 rv.z == LAMPORT_EMPTY || rv.w == LAMPORT_EMPTY);
        reinterpret_cast<uint4*>(peer_sel + pi * BLOCK_TOPK)[u] = rv;
    }
    __syncthreads();

    #pragma unroll
    for (int pi = 0; pi < RANKS - 1; ++pi) {
        const int p_row = lamport_peer(rank, pi + 1) * chunk + b;
        Selected ps = selected_of(position, live, tokens, p_row);
        int* pout = chosen + int64_t(p_row) * SELECTION;
        if (!ps.live) {
            for (int i = tid; i < SELECTION; i += 1024) pout[i] = (i == SELECTION - 1) ? 0 : -1;
        } else {
            const int* psel = peer_sel + pi * BLOCK_TOPK;
            for (int i = tid; i < ps.kept * COMPRESS; i += 1024) pout[i] = psel[i / 4] * 4 + i % 4;
            finish_selection(pout, ps, tid, 1024);
        }
    }
}

/// Cooperative `RANKS`-rank Lamport all-gather + expansion for row-sharded radix selection: each
/// rank holds its `chunk = rows / RANKS` rows' 512 group indices at the start of `chosen[my_row *
/// SELECTION]`, multicasts them (`2 KiB/row`, never `LAMPORT_EMPTY`), expands its own rows while
/// clearing the prior Lamport slot, receives the `RANKS - 1` peers' rows, and expands them
/// bit-identically into `chosen`.
__global__ __launch_bounds__(256, 2) void allgather_chosen_lamport_kernel(
    const int* position, const uint8_t* live, int tokens, int* chosen,
    uint8_t* multicast, uint8_t* unicast, uint32_t* state, uint64_t stride,
    int rank, int rows, int chunk) {
    __shared__ __align__(16) int my_sel[BLOCK_TOPK];
    __shared__ __align__(16) int peer_sel[RANKS - 1][BLOCK_TOPK];

    const int tid = int(threadIdx.x);
    const int b = int(blockIdx.x);
    const int my_row = rank * chunk + b;

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    Lamport col;
    col.initialize(multicast, unicast, state, stride, rank);

    int* out = chosen + int64_t(my_row) * SELECTION;
    if (tid < 128) {
        reinterpret_cast<uint4*>(my_sel)[tid] = reinterpret_cast<const uint4*>(out)[tid];
    }
    __syncthreads();

    auto* sending = reinterpret_cast<uint4*>(col.send());
    auto* receiving = reinterpret_cast<const uint4*>(col.receive());
    if (tid < 128) {
        const uint4 v = reinterpret_cast<const uint4*>(my_sel)[tid];
        asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
            :: "l"(sending + int64_t(my_row) * 128 + tid),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }

    Selected s = selected_of(position, live, tokens, my_row);
    if (!s.live) {
        for (int i = tid; i < SELECTION; i += 256) out[i] = (i == SELECTION - 1) ? 0 : -1;
    } else {
        for (int i = tid; i < s.kept * COMPRESS; i += 256) out[i] = my_sel[i / 4] * 4 + i % 4;
        finish_selection(out, s, tid, 256);
    }

    col.clear_dirty(unsigned(b) * 256u + unsigned(tid), unsigned(chunk) * 256u);
    __syncthreads();
    if (tid == 0) col.arrive_and_rotate(unsigned(chunk), uint32_t(rows) * BLOCK_TOPK * sizeof(int));

    for (int idx = tid; idx < (RANKS - 1) * 128; idx += 256) {
        const int pi = idx >> 7;
        const int u = idx & 127;
        const int p_row = lamport_peer(rank, pi + 1) * chunk + b;
        const uint4* ptr = receiving + int64_t(p_row) * 128 + u;
        uint4 rv;
        do {
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(rv.x), "=r"(rv.y), "=r"(rv.z), "=r"(rv.w) : "l"(ptr));
        } while (rv.x == LAMPORT_EMPTY || rv.y == LAMPORT_EMPTY ||
                 rv.z == LAMPORT_EMPTY || rv.w == LAMPORT_EMPTY);
        reinterpret_cast<uint4*>(peer_sel[pi])[u] = rv;
    }
    __syncthreads();

    #pragma unroll
    for (int pi = 0; pi < RANKS - 1; ++pi) {
        const int p_row = lamport_peer(rank, pi + 1) * chunk + b;
        Selected ps = selected_of(position, live, tokens, p_row);
        int* pout = chosen + int64_t(p_row) * SELECTION;
        if (!ps.live) {
            for (int i = tid; i < SELECTION; i += 256) pout[i] = (i == SELECTION - 1) ? 0 : -1;
        } else {
            const int* psel = peer_sel[pi];
            for (int i = tid; i < ps.kept * COMPRESS; i += 256) pout[i] = psel[i / 4] * 4 + i % 4;
            finish_selection(pout, ps, tid, 256);
        }
    }
}

// Hierarchical exact top-512. A global top-512 item belongs to the top-512 of its partition, so
// each reduction keeps every candidate. `indices` null reads a score's own column as its group;
// a column at or past its row's bound (`bounds`, the token's visible groups, or `width`) is −inf.
template<bool Expand>
__global__ void partition_top512_kernel(const float* scores, const int* indices,
    float* top_scores, int* top_indices, int64_t width, int output_width,
    const int* position, const uint8_t* live, int tokens) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temporary;
    __shared__ int histogram[256], selected_rank, selected_count;
    __shared__ uint32_t selected_prefix;
    int row = blockIdx.x, partition = blockIdx.y;
    Selected s = selected_of(position, live, tokens, row);
    if constexpr (Expand) {
        int* out = top_indices + int64_t(row) * SELECTION;
        finish_selection(out, s, threadIdx.x, 256);
        if (!s.live) return;
    }
    int64_t bound = width;
    if (!Expand && !indices) bound = s.live ? s.visible : 0;
    float keys[16]; int ids[16];
    uint32_t ordered[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int64_t index = int64_t(partition) * 4096 + threadIdx.x + i * 256;
        bool valid = index < bound;
        keys[i] = valid ? scores[int64_t(row) * width + index] : -CUDART_INF_F;
        ids[i] = valid ? (indices ? indices[int64_t(row) * width + index] : int(index)) : -1;
        uint32_t bits = __float_as_uint(keys[i]);
        ordered[i] = keys[i] == keys[i] ? bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u) : 0xffffffffu;
    }
    // MSB-first radix selection over the order-preserving float transform of ATen's
    // SortingRadixSelect.cuh. A unique surviving key finishes the selection early.
    uint32_t prefix = 0, mask = 0;
    int rank = 511, lane = threadIdx.x % 32;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            bool active = (ordered[i] & mask) == prefix;
            unsigned participants = __ballot_sync(0xffffffff, active);
            if (active) {
                int digit = (ordered[i] >> shift) & 255;
                unsigned peers = __match_any_sync(participants, digit);
                if (lane == __ffs(peers) - 1) atomicAdd(histogram + digit, __popc(peers));
            }
        }
        __syncthreads();
        int digit = 255 - threadIdx.x;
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
    int greater_offset, equal_offset, greater_total;
    Scan(temporary).ExclusiveSum(greater, greater_offset, greater_total);
    __syncthreads();
    Scan(temporary).ExclusiveSum(equal, equal_offset);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int destination = -1;
        if (ordered[i] > prefix) destination = greater_offset++;
        else if (ordered[i] == prefix) {
            int tie = equal_offset++;
            if (tie < 512 - greater_total) destination = greater_total + tie;
        }
        if (destination >= 0) {
            if constexpr (Expand) {
                if (destination < s.kept) {
                    int token = ids[i] * 4;
                    reinterpret_cast<int4*>(top_indices + int64_t(row) * SELECTION)[destination] =
                        make_int4(token, token + 1, token + 2, token + 3);
                }
            } else {
                int64_t at = int64_t(row) * output_width + partition * 512 + destination;
                top_scores[at] = keys[i];
                top_indices[at] = ids[i];
            }
        }
    }
}

// The radix selector of a step of at most four tokens over many groups: one 12-bit pass on the
// float key finds the bin holding the 512th best score; every value above that bin is selected.
// Below 100 000 groups the bin itself is filled with whichever of its members are seen first,
// which is the exact answer there (the bin holds a handful of groups). Over more groups (TIE) the
// bin holds on the order of a thousand members for some 300 slots, so its members are ranked
// exactly: each block publishes its members with their full keys, and the last block of the row
// to arrive ranks them by the next twelve key bits and fills the slots with the best of them.
//
// A row's scores are read once and kept as bins in registers (1024 threads, NV vectors each). A
// row too wide for one block is split over P blocks of one cluster, exchanging 4096-bin
// histograms and two-count summaries through global memory (`scratch`), and with TIE the bin's
// members (`kCap` a row at most) and an arrival count after them.
namespace radix {

constexpr int kBins = 4096;   // 12-bit bins on the float key
constexpr int kShift = 20;    // key >> 20
constexpr int kTop = 512;
constexpr int kBlock = 1024;  // threads per block
constexpr uint32_t kNone = 0xffffffffu;
constexpr int kCap = 2048;    // boundary-bin members one row may publish (the tie pass)
// A row's words of the tie pass: its member count, a word of padding that keeps the members
// 8-byte aligned, then `kCap` members of two words (full key, group). The count has a word of its
// own: a member stored over it would corrupt the reservations of the blocks that follow, and the
// last block would read members never written.
constexpr int kRow = 2 + 2 * kCap;

__device__ __forceinline__ uint32_t key_of(float x) {
    uint32_t b;
    asm("mov.b32 %0, %1;" : "=r"(b) : "f"(x));
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// The four 12-bit bins of a vector of scores. Lanes past `n` (the end of the visible groups) are
// kNone and never selected.
__device__ __forceinline__ void load4(const float* p, int n, uint32_t* bin) {
    if (n >= 4) {
        float4 v = *reinterpret_cast<const float4*>(p);
        bin[0] = key_of(v.x) >> kShift;
        bin[1] = key_of(v.y) >> kShift;
        bin[2] = key_of(v.z) >> kShift;
        bin[3] = key_of(v.w) >> kShift;
    } else if (n > 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) bin[j] = j < n ? (key_of(p[j]) >> kShift) : kNone;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) bin[j] = kNone;
    }
}

__device__ __forceinline__ void cluster_barrier() {
    __threadfence();
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    __threadfence();
}

// One value per thread over the block: the exclusive prefix of each thread, and the block total.
__device__ __forceinline__ uint32_t block_scan(uint32_t value, uint32_t* warptot, uint32_t* warpbase,
    uint32_t* total, int lane, int warp) {
    uint32_t incl = value;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) warptot[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t t = warptot[lane], u = t;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            uint32_t v = __shfl_up_sync(0xffffffffu, u, o);
            if (lane >= o) u += v;
        }
        warpbase[lane] = u - t;
        if (lane == 31) *total = u;
    }
    __syncthreads();
    return warpbase[warp] + (incl - value);
}

template<bool GroupOnly>
__device__ __forceinline__ void write_group(int* out, uint32_t slot, int g) {
    if (slot < uint32_t(kTop)) {
        if constexpr (GroupOnly) out[slot] = g;
        else *reinterpret_cast<int4*>(out + 4 * slot) = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
    }
}

// NV vectors of four scores per thread; MULTI: P blocks per row in one cluster exchanging through
// `scratch` (chunk · P · kBins histogram words, then chunk · 2 counters). When `GROUP_ONLY` is
// true, writes only the 512 raw group indices at the head of `chosen[row * SELECTION]` for the
// subsequent row-sharded Lamport gather/expand kernel.
template<int NV, bool MULTI, bool TIE, bool GROUP_ONLY = false>
__global__ void __launch_bounds__(kBlock) select_kernel(const float* scores,
    const int* position, const uint8_t* live, int tokens,
    int* chosen, uint32_t* scratch, int64_t stride, int parts, int row_offset) {
    __shared__ __align__(16) uint32_t hist[kBins + 1];   // one extra bin for the padding values
    __shared__ uint32_t warptot[32], warpbase[32], s_total, s_bin, s_above, s_counter[2], s_block[2];

    const int local_row = MULTI ? blockIdx.y : blockIdx.x;
    const int row = row_offset + local_row;
    const int rank = MULTI ? blockIdx.x : 0;
    const int P = MULTI ? parts : 1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Zero shared histogram before PDL wait so SMEM initialization overlaps `index_scores`.
    for (int i = tid; i <= kBins; i += kBlock) hist[i] = 0;
    if (tid == 0) { s_block[0] = 0; s_block[1] = 0; }
    __syncthreads();

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    Selected s = selected_of(position, live, tokens, row);
    const int V = s.visible;
    int* out = chosen + int64_t(row) * SELECTION;

    if (!s.live || V <= kTop) {             // everything visible is selected
        if (rank == 0) {
            if constexpr (GROUP_ONLY) {
                for (int g = tid; g < kTop; g += kBlock) out[g] = (s.live && g < s.kept) ? g : -1;
            } else {
                for (int g = tid; g < s.kept; g += kBlock) write_group<false>(out, g, g);
                finish_selection(out, s, tid, kBlock);
            }
        }
        return;
    }

    // This block's share of the row: vectors [vlo, vhi/4), vhi counted in elements.
    const int nvec = V >> 2;
    const int vlo = int((long long)nvec * rank / P);
    const int vhi = rank == P - 1 ? V : 4 * int((long long)nvec * (rank + 1) / P);
    uint32_t bin[NV][4];
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        int vg = vlo + tid + i * kBlock;
        load4(scores + (long long)row * stride + 4 * vg, vhi - 4 * vg, bin[i]);
    }

    #pragma unroll
    for (int i = 0; i < NV; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t k = bin[i][j];                 // no branch, no aggregation: one atomic a value
            atomicAdd(&hist[k == kNone ? kBins : k], 1u);
        }
    __syncthreads();

    if constexpr (MULTI) {                  // the row's histogram, through global memory
        uint32_t* mine = scratch + ((long long)local_row * P + rank) * kBins;
        *reinterpret_cast<uint4*>(mine + 4 * tid) = *reinterpret_cast<const uint4*>(hist + 4 * tid);
        if (rank == 0 && tid == 0) {   // the row's counters, before the same barrier
            uint32_t* ctr = scratch + (long long)gridDim.y * P * kBins + (long long)local_row * 2;
            ctr[0] = 0;
            ctr[1] = 0;
            if constexpr (TIE) {
                uint32_t* cbase = scratch + (long long)gridDim.y * P * kBins + (long long)gridDim.y * 2;
                cbase[(long long)local_row * kRow] = 0;                   // the member count
                cbase[(long long)gridDim.y * kRow + local_row] = 0;       // the arrival count
            }
        }
        cluster_barrier();
        uint4 sum = *reinterpret_cast<const uint4*>(hist + 4 * tid);
        for (int q = 0; q < P; ++q) {
            if (q == rank) continue;
            uint4 v = *reinterpret_cast<const uint4*>(scratch + ((long long)local_row * P + q) * kBins + 4 * tid);
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        *reinterpret_cast<uint4*>(hist + 4 * tid) = sum;
    }

    // The bin holding rank 512, ascending: bin b keeps the 512th best when the count of values in
    // bins above it is below 512 and the count at or above it reaches 512.
    uint4 h4 = *reinterpret_cast<const uint4*>(hist + 4 * tid);
    uint32_t sum = (h4.x + h4.y) + (h4.z + h4.w);
    uint32_t below = block_scan(sum, warptot, warpbase, &s_total, lane, warp);
    uint32_t skip = s_total - kTop;         // values at or below the 512th best
    if (below <= skip && skip < below + sum) {
        uint32_t acc = below + h4.x;
        if (skip < acc) { s_bin = 4 * tid; s_above = s_total - acc; }
        else if (skip < (acc += h4.y)) { s_bin = 4 * tid + 1; s_above = s_total - acc; }
        else if (skip < (acc += h4.z)) { s_bin = 4 * tid + 2; s_above = s_total - acc; }
        else { acc += h4.w; s_bin = 4 * tid + 3; s_above = s_total - acc; }
        s_counter[0] = 0;
        s_counter[1] = s_above;
    }
    __syncthreads();
    const uint32_t thr = s_bin;

    // My count of values above the bin and in it; a prefix inside the block, after the blocks
    // before it.
    uint32_t cnt_a = 0, cnt_t = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            cnt_a += bin[i][j] != kNone && bin[i][j] > thr;
            cnt_t += bin[i][j] == thr;
        }
    uint32_t packed = block_scan(cnt_a | (cnt_t << 16), warptot, warpbase, &s_total, lane, warp);
    uint32_t slot_a = packed & 0xffffu, slot_t = s_above + (packed >> 16);
    if constexpr (MULTI) {          // the row's slot counters: one reservation per block
        if (tid == 0) {
            uint32_t* ctr = scratch + (long long)gridDim.y * P * kBins + (long long)local_row * 2;
            s_counter[0] = atomicAdd(ctr, s_total & 0xffffu);
            s_counter[1] = atomicAdd(ctr + 1, s_total >> 16);
        }
        __syncthreads();
        slot_a += s_counter[0];
        slot_t += s_counter[1];
    }

    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        int g0 = 4 * (vlo + tid + i * kBlock);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t k = bin[i][j];
            if (k == kNone) continue;
            if (k > thr) { write_group<GROUP_ONLY>(out, slot_a++, g0 + j); bin[i][j] = kNone; }
            else if (k == thr && (!MULTI || !TIE)) { write_group<GROUP_ONLY>(out, slot_t++, g0 + j); bin[i][j] = kNone; }
        }
    }
    if constexpr (MULTI && TIE) {
        // The bin's members, published with their full keys; the last block of the row to arrive
        // ranks them. No second cluster barrier is needed.
        uint32_t* cbase = scratch + (long long)gridDim.y * P * kBins + (long long)gridDim.y * 2;
        uint32_t* ctr_c = cbase + (long long)local_row * kRow;
        uint32_t* members = ctr_c + 2;
        uint32_t* arrive = cbase + (long long)gridDim.y * kRow + local_row;
        if (tid == 0) s_block[0] = atomicAdd(ctr_c, s_total >> 16);
        __syncthreads();
        uint32_t w = s_block[0] + (packed >> 16);
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            int g0 = 4 * (vlo + tid + i * kBlock);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (bin[i][j] != thr) continue;
                if (w < uint32_t(kCap)) {
                    uint2 e;
                    e.x = key_of(scores[(long long)row * stride + g0 + j]);
                    e.y = uint32_t(g0 + j);
                    *reinterpret_cast<uint2*>(members + 2 * w) = e;
                }
                ++w;
            }
        }
        __threadfence();                        // the members are published before the arrival
        __syncthreads();
        if (tid == 0) s_bin = (atomicAdd(arrive, 1u) == uint32_t(P) - 1u);
        __syncthreads();
        if (s_bin) {                            // the last block of the row has them all
            __threadfence();
            uint32_t n = *reinterpret_cast<volatile uint32_t*>(ctr_c);
            if (n > uint32_t(kCap)) n = uint32_t(kCap);
            const uint32_t left = kTop - s_above;   // slots the boundary bin still supplies
            if (left > 0) {
                // The next twelve key bits of the bin's members order all but exact ties, so the
                // slots go to the best of them.
                for (int o = 0; o < kBins; o += 4 * kBlock)
                    *reinterpret_cast<uint4*>(hist + o + 4 * tid) = make_uint4(0, 0, 0, 0);
                __syncthreads();
                for (uint32_t i = tid; i < n; i += kBlock)
                    atomicAdd(&hist[(*reinterpret_cast<const uint2*>(members + 2 * i)).x >> 8 & (kBins - 1)], 1u);
                __syncthreads();
                uint4 h4 = *reinterpret_cast<const uint4*>(hist + 4 * tid);
                uint32_t sum = (h4.x + h4.y) + (h4.z + h4.w);
                uint32_t below = block_scan(sum, warptot, warpbase, &s_total, lane, warp);
                uint32_t skip = s_total - left;         // sub-bin members kept
                if (below <= skip && skip < below + sum) {
                    uint32_t acc = below + h4.x;
                    if (skip < acc) { s_bin = 4 * tid; s_counter[0] = s_total - acc; }
                    else if (skip < (acc += h4.y)) { s_bin = 4 * tid + 1; s_counter[0] = s_total - acc; }
                    else if (skip < (acc += h4.z)) { s_bin = 4 * tid + 2; s_counter[0] = s_total - acc; }
                    else { acc += h4.w; s_bin = 4 * tid + 3; s_counter[0] = s_total - acc; }
                }
                __syncthreads();
                const uint32_t thr2 = s_bin, above2 = s_counter[0];
                uint32_t ca = 0, ct = 0;
                for (uint32_t i = tid; i < n; i += kBlock) {
                    const uint32_t b = (*reinterpret_cast<const uint2*>(members + 2 * i)).x >> 8 & (kBins - 1);
                    if (b > thr2) ++ca;
                    else if (b == thr2) ++ct;
                }
                uint32_t packed2 = block_scan(ca | (ct << 16), warptot, warpbase, &s_total, lane, warp);
                uint32_t sa2 = s_above + (packed2 & 0xffffu);
                uint32_t st2 = s_above + above2 + (packed2 >> 16);
                for (uint32_t i = tid; i < n; i += kBlock) {
                    uint2 e = *reinterpret_cast<const uint2*>(members + 2 * i);
                    const uint32_t b = e.x >> 8 & (kBins - 1);
                    if (b > thr2) write_group<GROUP_ONLY>(out, sa2++, int(e.y));
                    else if (b == thr2) write_group<GROUP_ONLY>(out, st2++, int(e.y));
                }
                __syncthreads();
            }
        }
    }
    if constexpr (!GROUP_ONLY) {
        if (rank == 0) finish_selection(out, s, tid, kBlock);
    }
}

// Blocks per row from the row width and active row chunk: keeps cluster count <= 128 on GB200
// while ensuring `nv · 4096 · parts >= stride`.
inline int plan_parts_for(int64_t stride, int chunk) {
    if (stride <= 4096) return 1;
    if (stride <= 20480) return 4;
    if (stride <= 32768) return chunk <= 8 ? 8 : (chunk <= 32 ? 4 : 2);
    if (stride <= 65536) return chunk <= 8 ? 16 : (chunk <= 16 ? 8 : 4);
    return 16;
}

/// Rows wider than this rank their boundary bin exactly (the tie pass).
constexpr int64_t kTieColumns = 100000;

template<int NV, bool MULTI, bool TIE, bool GROUP_ONLY>
inline cudaError_t launch(cudaStream_t stream, const float* scores, const int* position,
    const uint8_t* live, int tokens, int* chosen, uint32_t* scratch, int64_t stride,
    int row_offset, int chunk, int parts) {
    auto kernel = select_kernel<NV, MULTI, TIE, GROUP_ONLY>;
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kBlock);
    config.stream = stream;
    cudaLaunchAttribute attributes[2]{};
    int nattrs = 0;
    if constexpr (MULTI) {
        // Clusters of 16 blocks exceed the portable size: the enclosing module allows it on every
        // instantiation before its first launch (`set_attributes` in `sparse_layer.cu`).
        config.gridDim = dim3(unsigned(parts), unsigned(chunk));
        attributes[nattrs].id = cudaLaunchAttributeClusterDimension;
        attributes[nattrs].val.clusterDim = {unsigned(parts), 1u, 1u};
        ++nattrs;
    } else {
        config.gridDim = dim3(unsigned(chunk));
    }
    attributes[nattrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[nattrs].val.programmaticStreamSerializationAllowed = 1;
    ++nattrs;
    config.attrs = attributes;
    config.numAttrs = nattrs;
    return cudaLaunchKernelEx(&config, kernel, scores, position, live, tokens, chosen, scratch,
        stride, parts, row_offset);
}

template<bool GROUP_ONLY>
inline cudaError_t launch_select_range(cudaStream_t stream, const float* scores,
    const int* position, const uint8_t* live, int tokens, int* chosen, uint32_t* scratch,
    int64_t stride, int row_offset, int chunk) {
    const int parts = plan_parts_for(stride, chunk);
    if (stride <= 32768) {
        if (parts == 8)
            return launch<1, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 8);
        if (parts == 4)
            return launch<2, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 4);
        return launch<4, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 2);
    }
    if (stride <= 65536) {
        if (parts == 16)
            return launch<1, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 16);
        if (parts == 8)
            return launch<2, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 8);
        return launch<4, true, false, GROUP_ONLY>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, 4);
    }
    if constexpr (!GROUP_ONLY) {
        if (stride <= kTieColumns)
            return launch<4, true, false, false>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, parts);
        return launch<4, true, true, false>(stream, scores, position, live, tokens, chosen, scratch, stride, row_offset, chunk, parts);
    }
    return cudaErrorInvalidValue;
}

}  // namespace radix

}  // namespace qsa
