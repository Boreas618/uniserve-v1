// SPDX-License-Identifier: Apache-2.0
//
// The layer's two all-reduces: a BF16 sum over the axis's `RANKS` ranks through the operator's own
// symmetric buffer, FlashInfer's one-shot Lamport protocol over three rotating buffers.
//
// Every rank stores its share of a row through the multicast address, so it lands in the same
// buffer slot of every rank, then spins on its own memory until every peer's share has arrived:
// a slot holds 0x80000000 per 32-bit word ("not arrived yet", BF16 -0.0 in both halves) until a
// peer's store replaces it. A payload half that is -0.0 is stored as +0.0, so no data word ever
// equals the sentinel. A call uses buffer `index`, and clears the buffer the previous call used
// back to the sentinel (its dirty extent), so the buffer a call uses was cleared two calls before
// it, after every rank had read it: three buffers keep a slow rank's reads apart from a fast
// rank's next stores.
//
// A row's slots hold every rank's share, `[row][rank][H]`. Each rank polls its peers in the order
// `rank + 1, rank + 2, ...` (mod `RANKS`) and sums the shares in the canonical rank order `0, 1,
// ..., RANKS - 1` on every rank, so every rank computes the same bits. The sum over eight ranks
// adds eight shares of three heads (or 80 expert columns) each where four ranks add four shares
// of six (or 160): the partition, and with it the rounding of each share and the order of the
// shares' sum, is the shape's.
//
// The protocol's state is this rank's own: 16 32-bit words of the buffer's `local` memory, zeroed
// when the buffer was reserved (`collective::symmetric`).
//
//   word 0   index of the buffer the next call uses (0, 1, 2)
//   word 1   index of the buffer the previous call used, which the next call clears
//   word 3   stages the previous call stored (0: none, 1: one stage)
//   word 4   bytes the previous call stored into its buffer (its dirty extent)
//   word 8   blocks of the running call that have published their stores
//
// All zeros is the protocol's initial state: buffer 0 next, nothing to clear. The buffers' slots
// start as the sentinel because the reservation fills the whole region with 0x80000000. A buffer's
// stride is the call's `stride` (bytes, a third of the region rounded down to 16), never stored
// in the state, so the zero state needs no initialization step.

#pragma once

namespace qsa {

/// The protocol's state words (`local`), as above.
constexpr int LAMPORT_INDEX = 0, LAMPORT_DIRTY = 1, LAMPORT_STAGES = 3, LAMPORT_EXTENT = 4,
              LAMPORT_ARRIVED = 8, LAMPORT_WORDS = 16;

/// The sentinel of an empty 32-bit slot.
constexpr uint32_t LAMPORT_EMPTY = 0x80000000u;

/// The peer a rank polls at `offset` (1 .. RANKS - 1) of its polling order.
__device__ __forceinline__ int lamport_peer(int rank, int offset) {
    return (rank + offset) & (RANKS - 1);
}

/// The share of rank `i` in the canonical sum order: this rank's own share `own` at `i == rank`,
/// else the polled share of the peer that is rank `i` (`got[p]` is peer `lamport_peer(rank, p +
/// 1)`'s). A chain of selects over the peers, so the shares stay in registers.
template<typename T>
__device__ __forceinline__ T lamport_ordered(const T& own, const T (&got)[RANKS - 1], int rank,
    int i) {
    T value = got[RANKS - 2];
    #pragma unroll
    for (int p = RANKS - 3; p >= 0; --p) value = lamport_peer(rank, p + 1) == i ? got[p] : value;
    return rank == i ? own : value;
}

/// Polls every peer's share into `got` until none holds the sentinel: `load(p)` reads peer
/// `lamport_peer(rank, p + 1)`'s slot, `empty(v)` whether a share has not arrived. Every peer's
/// load is issued back to back, then only the pending peers' again.
template<typename T, typename Load, typename Empty>
__device__ __forceinline__ void lamport_poll(T (&got)[RANKS - 1], Load load, Empty empty) {
    #pragma unroll
    for (int p = 0; p < RANKS - 1; ++p) got[p] = load(p);
    uint32_t pending = 0u;
    #pragma unroll
    for (int p = 0; p < RANKS - 1; ++p) pending |= empty(got[p]) ? (1u << p) : 0u;
    while (pending != 0u) {
        #pragma unroll
        for (int p = 0; p < RANKS - 1; ++p)
            if (pending & (1u << p)) got[p] = load(p);
        #pragma unroll
        for (int p = 0; p < RANKS - 1; ++p)
            if ((pending & (1u << p)) && !empty(got[p])) pending &= ~(1u << p);
    }
}

/// A relaxed system-scope load of a peer's 8-byte or 16-byte share.
__device__ __forceinline__ uint2 lamport_load(const uint2* pointer) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "l"(pointer));
    return v;
}

__device__ __forceinline__ uint4 lamport_load(const uint4* pointer) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(pointer));
    return v;
}

__device__ __forceinline__ bool lamport_empty(uint2 v) {
    return v.x == LAMPORT_EMPTY || v.y == LAMPORT_EMPTY;
}

__device__ __forceinline__ bool lamport_empty(uint4 v) {
    return v.x == LAMPORT_EMPTY || v.y == LAMPORT_EMPTY ||
           v.z == LAMPORT_EMPTY || v.w == LAMPORT_EMPTY;
}

/// A Lamport exchange's view of the symmetric buffer and its state.
struct Lamport {
    uint8_t* multicast;
    uint8_t* unicast;
    uint32_t* state;
    uint64_t stride;
    uint4 layout;       // state words 0..3
    uint4 dirty_bytes;  // state words 4..7
    int rank;

    /// Issues the state's loads before the producer's arithmetic; their values are consumed by
    /// the exchange once the payload is ready. The state is the step's (the previous exchange's
    /// final arriving block writes it), so a programmatic dependent calls this after its
    /// dependency wait.
    __device__ __forceinline__ void initialize(uint8_t* mc, uint8_t* uc, uint32_t* words,
        uint64_t buffer_stride, int rk) {
        multicast = mc;
        unicast = uc;
        state = words;
        stride = buffer_stride;
        rank = rk;
        asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(layout.x), "=r"(layout.y), "=r"(layout.z), "=r"(layout.w)
            : "l"(state));
        asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(dirty_bytes.x), "=r"(dirty_bytes.y), "=r"(dirty_bytes.z), "=r"(dirty_bytes.w)
            : "l"(state + 4));
    }

    /// Clears this rank's copy of the previous call's buffer back to the sentinel during the
    /// NVSwitch flight window using local GPU-scope L2 stores (`st.relaxed.gpu` avoids `.sys`
    /// fabric flushes; the intervening call establishes cross-GPU happens-before).
    __device__ __forceinline__ void clear_dirty(unsigned first, unsigned step) const {
        if (layout.w == 0) return;
        auto* dirty = reinterpret_cast<uint4*>(unicast + uint64_t(layout.y) * stride);
        const unsigned count = (dirty_bytes.x + 15u) / 16u;
        for (unsigned i = first; i < count; i += step) {
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(dirty + i), "r"(LAMPORT_EMPTY), "r"(LAMPORT_EMPTY),
                   "r"(LAMPORT_EMPTY), "r"(LAMPORT_EMPTY) : "memory");
        }
    }

    __device__ __forceinline__ uint8_t* send() const { return multicast + uint64_t(layout.x) * stride; }
    __device__ __forceinline__ const uint8_t* receive() const { return unicast + uint64_t(layout.x) * stride; }

    /// Records this block's completion of reading `state[0..7]` and clearing the previous buffer;
    /// the single final arriving block rotates the ring state and resets `LAMPORT_ARRIVED` using
    /// GPU-scope L2 stores overlapped with NVSwitch polling, eliminating both per-CTA release
    /// fences and block-0 spinning.
    __device__ __forceinline__ void arrive_and_rotate(unsigned blocks, uint32_t extent) const {
        uint32_t prev;
        asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;"
            : "=r"(prev) : "l"(state + LAMPORT_ARRIVED) : "memory");
        if (prev + 1u == blocks) {
            const uint32_t next_idx = (layout.x + 1u == 3u) ? 0u : (layout.x + 1u);
            const uint32_t prev_idx = layout.x;
            const uint32_t zero = 0u, one = 1u;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(state), "r"(next_idx), "r"(prev_idx), "r"(zero), "r"(one) : "memory");
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(state + 4), "r"(extent), "r"(zero), "r"(zero), "r"(zero) : "memory");
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                :: "l"(state + LAMPORT_ARRIVED), "r"(zero) : "memory");
        }
    }
};

__device__ __forceinline__ uint32_t lamport_clean_word(uint32_t word) {
    if ((word & 0xffffu) == 0x8000u) word &= 0xffff0000u;
    if ((word >> 16) == 0x8000u) word &= 0x0000ffffu;
    return word;
}

/// The exchange of four-row steps: each warp holds four BF16 values of one row (`payload`), the
/// buffer's slots are `[row][rank][H]` over `RANKS` ranks. A leader lane stores, every lane of the
/// warp then waits with its leader; the result is `rows` rows of the sum.
struct LamportFour : Lamport {
    /// A warp's exchange of the single values `value` (lane `4 r + c` holds row `r`, channel
    /// `blockIdx.x * 4 + c`), written to `output`'s first `rows` rows.
    __device__ __forceinline__ void exchange(float value, bf16* output, int rows) {
        int lane = threadIdx.x;
        unsigned bits = __bfloat16_as_ushort(__float2bfloat16_rn(value));
        if (bits == 0x8000u) bits = 0;
        unsigned pair = bits | (__shfl_down_sync(0xffffffff, bits, 1) << 16);
        uint2 payload = {pair, __shfl_down_sync(0xffffffff, pair, 2)};
        int row = lane / 4;
        int channel = blockIdx.x * 4;
        exchange_packed(payload, row, channel, lane < 16 && lane % 4 == 0, output, rows);
    }

    __device__ __forceinline__ void exchange_packed(uint2 payload, int row, int channel,
        bool leader, bf16* output, int rows) {
        int lane = threadIdx.x;
        payload.x = lamport_clean_word(payload.x);
        payload.y = lamport_clean_word(payload.y);
        auto* sending = reinterpret_cast<bf16*>(send());
        auto* receiving = reinterpret_cast<const bf16*>(receive());
        // Broadcast first so NVSwitch transit overlaps the previous buffer's local clear.
        if (leader) {
            auto* dst = reinterpret_cast<uint2*>(sending + row * H * RANKS + rank * H + channel);
            asm volatile("st.relaxed.sys.global.v2.b32 [%0], {%1,%2};"
                :: "l"(dst), "r"(payload.x), "r"(payload.y) : "memory");
        }
        clear_dirty(blockIdx.x * 32 + threadIdx.x, gridDim.x * 32);
        __syncwarp();
        if (lane == 0) arrive_and_rotate(gridDim.x, 4 * H * RANKS * sizeof(bf16));
        if (leader) {
            const uint2* slots[RANKS - 1];
            #pragma unroll
            for (int p = 0; p < RANKS - 1; ++p)
                slots[p] = reinterpret_cast<const uint2*>(
                    receiving + row * H * RANKS + lamport_peer(rank, p + 1) * H + channel);
            // Issue every peer's load back to back in flight, then retry only pending peers.
            uint2 got[RANKS - 1];
            lamport_poll(got, [&](int p) { return lamport_load(slots[p]); },
                [](uint2 v) { return lamport_empty(v); });
            // Sum the ranks in canonical (0, 1, ..., RANKS - 1) order, in registers, for 0-ULP
            // agreement across ranks.
            float sum[4] = {};
            #pragma unroll
            for (int peer = 0; peer < RANKS; ++peer) {
                const uint2 share = lamport_ordered(payload, got, rank, peer);
                const float2 lo = unpack_bf16_pair(share.x);
                const float2 hi = unpack_bf16_pair(share.y);
                sum[0] += lo.x;
                sum[1] += lo.y;
                sum[2] += hi.x;
                sum[3] += hi.y;
            }
            uint2 result = {pack_bf16_pair(sum[0], sum[1]), pack_bf16_pair(sum[2], sum[3])};
            if (row < rows) *reinterpret_cast<uint2*>(output + row * H + channel) = result;
        }
    }
};

/// The exchange of larger steps: each thread holds eight BF16 values (`payload`, one 16-byte
/// pack) of the step's `packs` packs, the buffer's slots are `[row][rank][H / 8]` packs. The
/// launch is cooperative, so every block is resident while peers' payloads arrive.
struct LamportPacked : Lamport {
    __device__ __forceinline__ void exchange(uint4 payload, uint4* output, int packs) {
        const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned row = index / (H / 8);
        const unsigned channel = index % (H / 8);
        const unsigned offset = row * (H / 8) * RANKS + rank * (H / 8) + channel;
        auto* sending = reinterpret_cast<uint4*>(send());
        auto* receiving = reinterpret_cast<const uint4*>(receive());
        // Broadcast first so NVSwitch transit overlaps the previous buffer's local clear.
        if (index < unsigned(packs)) {
            payload.x = lamport_clean_word(payload.x);
            payload.y = lamport_clean_word(payload.y);
            payload.z = lamport_clean_word(payload.z);
            payload.w = lamport_clean_word(payload.w);
            asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(sending + offset), "r"(payload.x), "r"(payload.y),
                   "r"(payload.z), "r"(payload.w) : "memory");
        }
        clear_dirty(index, gridDim.x * blockDim.x);
        // Every thread has consumed `state[0..7]` and finished clearing before rotating state.
        __syncthreads();
        if (threadIdx.x == 0) arrive_and_rotate(gridDim.x, unsigned(packs) * 16u * RANKS);
        if (index < unsigned(packs)) {
            const uint4* slots[RANKS - 1];
            #pragma unroll
            for (int p = 0; p < RANKS - 1; ++p)
                slots[p] = receiving + row * (H / 8) * RANKS + lamport_peer(rank, p + 1) * (H / 8)
                    + channel;
            uint4 got[RANKS - 1];
            lamport_poll(got, [&](int p) { return lamport_load(slots[p]); },
                [](uint4 v) { return lamport_empty(v); });
            // Each BF16 pair summed in canonical rank order: ((s0 + s1) + s2) + ...
            auto sum_word = [&](int word) __attribute__((always_inline)) -> uint32_t {
                float lo = 0.f, hi = 0.f;
                #pragma unroll
                for (int peer = 0; peer < RANKS; ++peer) {
                    const uint4 share = lamport_ordered(payload, got, rank, peer);
                    const uint32_t bits = word == 0 ? share.x : word == 1 ? share.y
                        : word == 2 ? share.z : share.w;
                    const float2 f = unpack_bf16_pair(bits);
                    lo = peer == 0 ? f.x : lo + f.x;
                    hi = peer == 0 ? f.y : hi + f.y;
                }
                return pack_bf16_pair(lo, hi);
            };
            uint4 result;
            result.x = sum_word(0);
            result.y = sum_word(1);
            result.z = sum_word(2);
            result.w = sum_word(3);
            output[index] = result;
        }
    }
};

/// The all-reduce of `packs` 16-byte packs of BF16 rows, as its own kernel.
__global__ __launch_bounds__(128, 8) void allreduce_packed_kernel(const uint4* input,
    uint4* output, uint8_t* multicast, uint8_t* unicast, uint32_t* state, uint64_t stride,
    int rank, int packs) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    LamportPacked collective;
    collective.initialize(multicast, unicast, state, stride, rank);
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 payload{};
    if (index < unsigned(packs)) payload = input[index];
    collective.exchange(payload, output, packs);
}

}  // namespace qsa
