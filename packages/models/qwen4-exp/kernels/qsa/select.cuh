// SPDX-License-Identifier: Apache-2.0
//
// The positions each token attends: the four positions of each of its 512 best groups (all of
// them when it sees 512 or fewer), then the positions of its own unfinished group up to itself.
//
//   visible = (position + 1) / 4,   kept = min(512, visible),   tail = (position + 1) mod 4
//   chosen[t] = 4 g + 0..3 for the kept groups g, then 4 visible + 0 .. tail − 1, count last
//
// `chosen` holds `SELECTION` (2052) ints a token row: the positions, then the count at entry
// 2051. A token of no request selects nothing (count 0).
//
// Every selector chooses the same groups in the same order: the 512 best scores, a tie of equal
// scores going to the lower group, written in ascending group order. The attention reads the
// positions in blocks of 64 with a running maximum and rounds each block's probabilities, so the
// order of the positions is part of the value it computes: a selector whose order followed its
// threads' timing would make a token's attention, and every logit after it, differ from run to
// run, and differ between the selectors a step's shape picks (`attend` in `sparse_layer.cu`):
//
// - up to 20480 groups: vLLM's histogram top-k (`vendor/vllm`), one block a token with PDL, its
//   selection then rewritten in ascending order (`ascend`);
// - up to 65536 groups for at most 64 rows (or row-sharded), and up to 262144 groups for at most
//   four rows: an exact radix selection on the score's order-preserving key, one cluster of
//   blocks a token (`radix::select_kernel`);
// - any other step: an exact hierarchical top-512 over partitions of 4096 groups
//   (`partition_top512_kernel`), reduced until one partition remains.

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

/// Rewrites the `kept` distinct groups of `selected` (shared memory, each below `visible`) in
/// ascending order: each group sets its bit in `bitmap` (shared memory of `ceil(visible / 32)`
/// words), and each thread then writes the groups of its own run of words from the count of the
/// bits before it. The whole block of `Threads` threads calls it; it ends synchronized.
template<int Threads>
__device__ __forceinline__ void ascend(int* selected, int kept, int visible, uint32_t* bitmap) {
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage temporary;
    const int words = (visible + 31) / 32;
    for (int w = threadIdx.x; w < words; w += Threads) bitmap[w] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < kept; i += Threads)
        atomicOr(&bitmap[selected[i] >> 5], 1u << (selected[i] & 31));
    __syncthreads();

    // A thread's words are contiguous, so the threads' runs in thread order are the groups'.
    const int per = (words + Threads - 1) / Threads;
    const int first = int(threadIdx.x) * per, last = min(first + per, words);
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

template<int Vectors>
__global__ __launch_bounds__(1024, 1) void histogram_select_kernel(const float* scores,
    const int* position, const uint8_t* live, int tokens, int* chosen, int64_t width) {
    namespace hist = vllm::topk_histogram_4096;
    __shared__ __align__(128) unsigned char scratch[sizeof(hist::Histogram4096Smem<512, 12>)];
    __shared__ int selected[512];
    static_assert(sizeof(scratch) >= Vectors * 4 * 1024 / 32 * sizeof(uint32_t),
        "the bitmap of the visible groups fits in the spent histogram scratch");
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
    if (s.visible > BLOCK_TOPK) {
        hist::histogram_4096_topk<512, 12, Vectors, true, hist::OverflowRecovery::kFp32Rescan>(
            scores + int64_t(row) * width, selected, s.visible, scratch);
        // The top-k writes its groups as its threads reach them; the histogram scratch is spent.
        __syncthreads();
        ascend<1024>(selected, s.kept, s.visible, reinterpret_cast<uint32_t*>(scratch));
    } else if (threadIdx.x < s.kept) {
        selected[threadIdx.x] = threadIdx.x;
    }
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
    static_assert(sizeof(scratch) >= Vectors * 4 * 1024 / 32 * sizeof(uint32_t),
        "the bitmap of the visible groups fits in the spent histogram scratch");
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
        // In ascending order before the peers receive it; the histogram scratch is spent.
        __syncthreads();
        ascend<1024>(selected, s.kept, s.visible, reinterpret_cast<uint32_t*>(scratch));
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
//
// A thread holds 16 consecutive columns, so the threads' prefix scans run in column order: a tie
// of equal keys at the 512th place goes to the lower columns, and the selected are written in
// column order. The first level's columns are the groups, ascending, and each level's partitions
// are written in order, so every level's columns stay in ascending group order: the ties go to
// the lower groups and the last level writes the groups ascending.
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
        int64_t index = int64_t(partition) * 4096 + threadIdx.x * 16 + i;
        bool valid = index < bound;
        keys[i] = valid ? scores[int64_t(row) * width + index] : -CUDART_INF_F;
        ids[i] = valid ? (indices ? indices[int64_t(row) * width + index] : int(index)) : -1;
        // −0 orders as +0, as the scores compare.
        uint32_t bits = __float_as_uint(keys[i]) == 0x80000000u ? 0u : __float_as_uint(keys[i]);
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
    // The keys above the 512th, then the keys equal to it in column order up to 512.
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
        ++destination;
    }
}

// The radix selector of a token over many groups: one cluster of P blocks a row, each block a
// contiguous range of the row's groups held as full 32-bit order-preserving keys in registers
// (1024 threads, NV vectors of four each). It finds the key of the 512th best exactly, by passes
// on the key's bits 31..20, 19..8 and 7..0 over the keys still tied with the best 512, and stops
// early once the keys of its bin all fit. A pass is a 4096-bin histogram of the cluster's blocks,
// summed through distributed shared memory: each block counts its keys into its own histogram, then
// sums one 4096 / P bin slice of every block's histogram (a reduce-scatter, one 16-byte read a
// thread), and every block finds the digit from the P slice totals and the slice that holds it. Keys above it are selected; keys equal to it
// fill the remaining places from the lowest group up. Every block then writes its selected
// groups in ascending order from its place in the row: the counts of the blocks before it (each
// block's range lies above theirs), then its own vectors in group order (vector index, then
// thread, then lane).
namespace radix {

constexpr int kBins = 4096;   // the histogram of a 12-bit pass (the 8-bit pass uses 256 of them)
constexpr int kTop = 512;
constexpr int kBlock = 1024;  // threads per block
constexpr int kMaxParts = 16;

__device__ __forceinline__ uint32_t key_of(float x) {
    uint32_t b;
    asm("mov.b32 %0, %1;" : "=r"(b) : "f"(x));
    if (b == 0x80000000u) b = 0;   // −0 orders as +0, as the scores compare
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// The keys of a vector of scores; `n` of them are the row's (the rest are not read).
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

// Every thread of the cluster: the shared-memory writes before it are visible to every block's
// reads after it (release on arrival, acquire on wait).
__device__ __forceinline__ void cluster_barrier() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// One value per thread over the block: the exclusive prefix of each thread, and the block total.
template<typename T>
__device__ __forceinline__ T block_scan(T value, T* warptot, T* warpbase, T* total, int lane, int warp) {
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

// The sum of `value` over the warp, in every lane.
__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t value) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) value += __shfl_xor_sync(0xffffffffu, value, o);
    return value;
}

// The inclusive prefix sum of `value` over the warp's lanes up to `lane`.
__device__ __forceinline__ uint32_t warp_inclusive_u32(uint32_t value, int lane) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, value, o);
        if (lane >= o) value += v;
    }
    return value;
}

template<bool GroupOnly>
__device__ __forceinline__ void write_group(int* out, uint32_t slot, int g) {
    if constexpr (GroupOnly) out[slot] = g;
    else *reinterpret_cast<int4*>(out + 4 * slot) = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
}

// A 16-bit field of a 64-bit packed count: vector index `i`'s count (at most 4 · 1024 a block).
__device__ __forceinline__ uint32_t field(uint64_t packed, int i) {
    return uint32_t(packed >> (16 * i)) & 0xffffu;
}

// Grid (parts, rows of this launch), clusters of `parts` blocks along x. When `GROUP_ONLY` is
// true, writes only the 512 groups at the head of `chosen[row * SELECTION]`, for the row-sharded
// Lamport gather that expands them (`allgather_chosen_lamport_kernel`).
template<int NV, bool GROUP_ONLY>
__global__ void __launch_bounds__(kBlock) select_kernel(const float* scores,
    const int* position, const uint8_t* live, int tokens,
    int* chosen, int64_t stride, int parts, int row_offset) {
    static_assert(NV <= 4, "a vector index's count is a 16-bit field of a 64-bit scan");
    // `hist`: this block's histogram of a pass; `slice`: the cluster's sums of this block's bin
    // slice of it, and `slice_total` their sum; `own_counts`: this block's keys above the 512th
    // and equal to it. Other blocks of the cluster read all four.
    __shared__ __align__(16) uint32_t hist[kBins];
    __shared__ __align__(16) uint32_t slice[kBins / 2];
    __shared__ uint32_t slice_total, own_counts[2];
    __shared__ uint32_t warptot[32], warpbase[32], s_total, s_digit, s_above, s_count;
    __shared__ uint64_t warptot64[32], warpbase64[32], s_total64;
    __shared__ uint32_t s_counts[2 * kMaxParts];
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    const int local_row = blockIdx.y;
    const int row = row_offset + local_row;
    const int rank = blockIdx.x;
    const int P = parts;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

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

    // This block's share of the row: vectors [vlo, vhi/4), vhi counted in groups.
    const int nvec = V >> 2;
    const int vlo = int((long long)nvec * rank / P);
    const int vhi = rank == P - 1 ? V : 4 * int((long long)nvec * (rank + 1) / P);
    uint32_t key[NV][4];
    uint32_t valid = 0;                     // bit 4 i + j: key[i][j] is one of the row's
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int vg = vlo + tid + i * kBlock;
        const int n = vhi - 4 * vg;
        load4(scores + (long long)row * stride + 4 * vg, n, key[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (j < n) valid |= 1u << (4 * i + j);
    }

    // The 512th best key: `prefix` under `mask` is the range holding it, `need` the places its
    // keys still fill, `count` the row's keys in it.
    const int width = kBins / P;            // the bins of a block's slice
    uint32_t prefix = 0, mask = 0, need = kTop, count = 0;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 20 : (pass == 1 ? 8 : 0);
        const uint32_t digits = pass == 2 ? 0xffu : 0xfffu;
        // `hist` is free: every block read it before the last pass's second barrier.
        *reinterpret_cast<uint4*>(hist + 4 * tid) = make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < NV; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (((valid >> (4 * i + j)) & 1u) && (key[i][j] & mask) == prefix)
                    atomicAdd(&hist[(key[i][j] >> shift) & digits], 1u);
        cluster_barrier();
        // `slice` and `slice_total` are free: every block read them before arriving at the barrier
        // above.
        if (tid < width / 4) *reinterpret_cast<uint4*>(slice + 4 * tid) = make_uint4(0, 0, 0, 0);
        if (tid == 0) slice_total = 0;
        __syncthreads();

        // This block's slice of the row's histogram: thread `tid` reads four bins of block
        // `tid / (width / 4)` (the P blocks' slices make 1024 vectors of four for every P).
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

        // One warp finds the digit: the slice totals in bin order, the slice holding the need-th
        // best of the keys in range, and within it the digit whose count above is below `need` and
        // whose count at or above reaches it. Lane `l` holds the run of `width / 32` bins from
        // `l * width / 32` of that slice.
        if (warp == 0) {
            const uint32_t own = lane < P ? *cluster.map_shared_rank(&slice_total, lane) : 0u;
            const uint32_t through = warp_inclusive_u32(own, lane);
            const uint32_t total = __shfl_sync(0xffffffffu, through, 31);
            const uint32_t skip = total - need;     // keys in range below the need-th best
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
        if (count == need) break;           // every key of the range is selected
    }
    // More keys equal to the 512th than places left: the lower groups take them.
    const bool ties = count > need;

    uint32_t above = 0, boundary = 0;       // bit 4 i + j, as `valid`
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

    // The blocks' counts, through shared memory: a block's first place in the
    // row, and its first boundary key's place among the row's boundary keys.
    const uint32_t packed = __popc(above) | (__popc(boundary) << 16);
    block_scan<uint32_t>(packed, warptot, warpbase, &s_total, lane, warp);
    if (tid == 0) {
        own_counts[0] = s_total & 0xffffu;
        own_counts[1] = s_total >> 16;
    }
    cluster_barrier();
    if (tid < 2 * P) s_counts[tid] = cluster.map_shared_rank(own_counts, tid >> 1)[tid & 1];
    // No block may leave while another still reads its shared memory: every block arrives once
    // its reads are done and waits for the others before it returns.
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    __syncthreads();
    uint32_t base = 0, tie_base = 0;
    for (int q = 0; q < rank; ++q) {
        const uint32_t equal = s_counts[2 * q + 1];
        const uint32_t left = need > tie_base ? need - tie_base : 0;
        base += s_counts[2 * q] + (ties ? min(equal, left) : equal);
        tie_base += equal;
    }

    // The boundary keys past the `need`-th of the row, in group order, are not selected.
    if (ties) {
        uint64_t mine = 0;
        #pragma unroll
        for (int i = 0; i < NV; ++i) mine |= uint64_t(__popc((boundary >> (4 * i)) & 0xfu)) << (16 * i);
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

    // The selected groups in ascending order from the block's first place.
    const uint32_t picked = above | boundary;
    uint64_t mine = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i) mine |= uint64_t(__popc((picked >> (4 * i)) & 0xfu)) << (16 * i);
    const uint64_t before = block_scan<uint64_t>(mine, warptot64, warpbase64, &s_total64, lane, warp);
    const uint64_t totals = s_total64;
    uint32_t run = base;
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        uint32_t slot = run + field(before, i);
        const int g0 = 4 * (vlo + tid + i * kBlock);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (picked & (1u << (4 * i + j))) write_group<GROUP_ONLY>(out, slot++, g0 + j);
        run += field(totals, i);
    }
    if constexpr (!GROUP_ONLY) {
        if (rank == 0) finish_selection(out, s, tid, kBlock);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template<int NV, bool GROUP_ONLY>
inline cudaError_t launch(cudaStream_t stream, const float* scores, const int* position,
    const uint8_t* live, int tokens, int* chosen, int64_t stride,
    int row_offset, int chunk, int parts) {
    auto kernel = select_kernel<NV, GROUP_ONLY>;
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kBlock);
    config.stream = stream;
    // Clusters of 16 blocks exceed the portable size: the enclosing module allows it on every
    // instantiation before its first launch (`set_attributes` in `sparse_layer.cu`).
    config.gridDim = dim3(unsigned(parts), unsigned(chunk));
    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeClusterDimension;
    attributes[0].val.clusterDim = {unsigned(parts), 1u, 1u};
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = 2;
    return cudaLaunchKernelEx(&config, kernel, scores, position, live, tokens, chosen,
        stride, parts, row_offset);
}

/// The radix selection of rows `row_offset ..< row_offset + chunk` of a step `stride` groups
/// wide using the caller-planned cluster block count `parts` (2, 4, 8 or 16), picking the smallest
/// `NV` in `{1, 2, 4}` vectors of four groups per thread so that `NV · 4096 · parts >= stride`.
/// Invalid `parts` or widths are refused.
template<bool GROUP_ONLY>
inline cudaError_t launch_select_range(cudaStream_t stream, const float* scores,
    const int* position, const uint8_t* live, int tokens, int* chosen,
    int64_t stride, int row_offset, int chunk, int parts) {
    if (parts != 2 && parts != 4 && parts != 8 && parts != 16) return cudaErrorInvalidValue;
    const int64_t capacity_1 = int64_t(1) * kBins * parts;
    const int64_t capacity_2 = int64_t(2) * kBins * parts;
    const int64_t capacity_4 = int64_t(4) * kBins * parts;
    if (stride <= capacity_1)
        return launch<1, GROUP_ONLY>(stream, scores, position, live, tokens, chosen,
            stride, row_offset, chunk, parts);
    if (stride <= capacity_2)
        return launch<2, GROUP_ONLY>(stream, scores, position, live, tokens, chosen,
            stride, row_offset, chunk, parts);
    if (stride <= capacity_4)
        return launch<4, GROUP_ONLY>(stream, scores, position, live, tokens, chosen,
            stride, row_offset, chunk, parts);
    return cudaErrorInvalidValue;
}

}  // namespace radix

}  // namespace qsa
