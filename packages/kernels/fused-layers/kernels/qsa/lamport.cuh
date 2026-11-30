// SPDX-License-Identifier: Apache-2.0
//
// The layer's two all-reduces: a four-rank BF16 sum through the operator's own symmetric buffer,
// FlashInfer's one-shot Lamport protocol over three rotating buffers.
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
    /// `finish` writes it), so a programmatic dependent calls this after its dependency wait.
    __device__ __forceinline__ void initialize(uint8_t* mc, uint8_t* uc, uint32_t* words,
        uint64_t buffer_stride, int rk) {
        multicast = mc;
        unicast = uc;
        state = words;
        stride = buffer_stride;
        rank = rk;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(layout.x), "=r"(layout.y), "=r"(layout.z), "=r"(layout.w)
            : "l"(state) : "memory");
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(dirty_bytes.x), "=r"(dirty_bytes.y), "=r"(dirty_bytes.z), "=r"(dirty_bytes.w)
            : "l"(state + 4) : "memory");
    }

    /// Clears this rank's copy of the previous call's buffer back to the sentinel, the threads of
    /// the grid striding over its dirty extent.
    __device__ __forceinline__ void clear_dirty(unsigned first, unsigned step) const {
        if (layout.w == 0) return;
        auto* dirty = reinterpret_cast<uint4*>(unicast + uint64_t(layout.y) * stride);
        for (unsigned i = first; i < (dirty_bytes.x + 15) / 16; i += step)
            dirty[i] = {LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY};
    }

    __device__ __forceinline__ uint8_t* send() const { return multicast + uint64_t(layout.x) * stride; }
    __device__ __forceinline__ const uint8_t* receive() const { return unicast + uint64_t(layout.x) * stride; }

    /// Publishes the block's stores: one arrival per block, released after the block's stores.
    __device__ __forceinline__ void arrive() const {
        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;"
            :: "l"(state + LAMPORT_ARRIVED), "r"(1) : "memory");
    }

    /// The last step of a call, by one thread of the grid: once every block has published, rotates
    /// the buffers and records the extent this call stored, then resets the arrival count.
    __device__ __forceinline__ void finish(unsigned blocks, uint32_t extent) const {
        while (*reinterpret_cast<volatile uint32_t*>(state + LAMPORT_ARRIVED) < blocks) {}
        reinterpret_cast<uint4*>(state)[0] = {(layout.x + 1) % 3, layout.x, 0, 1};
        reinterpret_cast<uint4*>(state)[1] = {extent, 0, 0, 0};
        state[LAMPORT_ARRIVED] = 0;
    }
};

__device__ __forceinline__ uint32_t lamport_clean_word(uint32_t word) {
    if ((word & 0xffffu) == 0x8000u) word &= 0xffff0000u;
    if ((word >> 16) == 0x8000u) word &= 0x0000ffffu;
    return word;
}

/// The exchange of four-row steps: each warp holds four BF16 values of one row (`payload`), the
/// buffer's slots are `[row][rank][H]`. A leader lane stores, every lane of the warp then waits
/// with its leader; the result is `rows` rows of the sum.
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
        clear_dirty(blockIdx.x * 32 + threadIdx.x, gridDim.x * 32);
        payload.x = lamport_clean_word(payload.x);
        payload.y = lamport_clean_word(payload.y);
        auto* sending = reinterpret_cast<bf16*>(send());
        auto* receiving = reinterpret_cast<const bf16*>(receive());
        if (leader)
            *reinterpret_cast<uint2*>(sending + row * H * 4 + rank * H + channel) = payload;
        __syncwarp();
        if (lane == 0) arrive();
        if (leader) {
            uint2 received[4];
            bool ready;
            do {
                #pragma unroll
                for (int peer = 0; peer < 4; ++peer) {
                    received[peer] = payload;
                    if (peer != rank) {
                        const bf16* ptr = receiving + row * H * 4 + peer * H + channel;
                        asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                            : "=r"(received[peer].x), "=r"(received[peer].y)
                            : "l"(ptr) : "memory");
                    }
                }
                ready = true;
                #pragma unroll
                for (int peer = 0; peer < 4; ++peer)
                    ready &= received[peer].x != LAMPORT_EMPTY && received[peer].y != LAMPORT_EMPTY;
            } while (!ready);
            float sum[4] = {};
            #pragma unroll
            for (int peer = 0; peer < 4; ++peer) {
                uint2 other = received[peer];
                sum[0] += float(__ushort_as_bfloat16(other.x & 0xffffu));
                sum[1] += float(__ushort_as_bfloat16(other.x >> 16));
                sum[2] += float(__ushort_as_bfloat16(other.y & 0xffffu));
                sum[3] += float(__ushort_as_bfloat16(other.y >> 16));
            }
            uint2 result = {pack_bf16_pair(sum[0], sum[1]), pack_bf16_pair(sum[2], sum[3])};
            if (row < rows) *reinterpret_cast<uint2*>(output + row * H + channel) = result;
        }
        if (blockIdx.x == 0 && lane == 0) finish(gridDim.x, 4 * H * 4 * sizeof(bf16));
    }
};

/// The exchange of larger steps: each thread holds eight BF16 values (`payload`, one 16-byte
/// pack) of the step's `packs` packs, the buffer's slots are `[row][rank][H / 8]` packs. The
/// launch is cooperative, so every block is resident while peers' payloads arrive.
struct LamportPacked : Lamport {
    __device__ __forceinline__ void exchange(uint4 payload, uint4* output, int packs) {
        const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
        clear_dirty(index, gridDim.x * blockDim.x);
        const unsigned row = index / (H / 8);
        const unsigned channel = index % (H / 8);
        const unsigned offset = row * (H / 8) * 4 + rank * (H / 8) + channel;
        auto* sending = reinterpret_cast<uint4*>(send());
        auto* receiving = reinterpret_cast<const uint4*>(receive());
        if (index < unsigned(packs)) {
            payload.x = lamport_clean_word(payload.x);
            payload.y = lamport_clean_word(payload.y);
            payload.z = lamport_clean_word(payload.z);
            payload.w = lamport_clean_word(payload.w);
            sending[offset] = payload;
        }
        // Every store of the block precedes its release arrival.
        __syncthreads();
        if (threadIdx.x == 0) arrive();
        if (index < unsigned(packs)) {
            uint4 received[4];
            bool ready;
            do {
                #pragma unroll
                for (int peer = 0; peer < 4; ++peer) {
                    received[peer] = payload;
                    if (peer != rank) {
                        const uint4* address = receiving + row * (H / 8) * 4 + peer * (H / 8) + channel;
                        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(received[peer].x), "=r"(received[peer].y),
                              "=r"(received[peer].z), "=r"(received[peer].w)
                            : "l"(address) : "memory");
                    }
                }
                ready = true;
                #pragma unroll
                for (int peer = 0; peer < 4; ++peer)
                    ready &= received[peer].x != LAMPORT_EMPTY && received[peer].y != LAMPORT_EMPTY &&
                             received[peer].z != LAMPORT_EMPTY && received[peer].w != LAMPORT_EMPTY;
            } while (!ready);
            uint4 result;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                float low = 0.f, high = 0.f;
                #pragma unroll
                for (int peer = 0; peer < 4; ++peer) {
                    const uint32_t bits = reinterpret_cast<const uint32_t*>(&received[peer])[word];
                    low += float(__ushort_as_bfloat16(bits & 0xffffu));
                    high += float(__ushort_as_bfloat16(bits >> 16));
                }
                reinterpret_cast<uint32_t*>(&result)[word] = pack_bf16_pair(low, high);
            }
            output[index] = result;
        }
        if (index == 0) finish(gridDim.x, unsigned(packs) * 16 * 4);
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
