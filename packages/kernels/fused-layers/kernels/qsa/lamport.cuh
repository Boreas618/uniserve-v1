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
        payload.x = lamport_clean_word(payload.x);
        payload.y = lamport_clean_word(payload.y);
        auto* sending = reinterpret_cast<bf16*>(send());
        auto* receiving = reinterpret_cast<const bf16*>(receive());
        // Broadcast first so NVSwitch transit overlaps the previous buffer's local clear.
        if (leader) {
            auto* dst = reinterpret_cast<uint2*>(sending + row * H * 4 + rank * H + channel);
            asm volatile("st.relaxed.sys.global.v2.b32 [%0], {%1,%2};"
                :: "l"(dst), "r"(payload.x), "r"(payload.y) : "memory");
        }
        clear_dirty(blockIdx.x * 32 + threadIdx.x, gridDim.x * 32);
        __syncwarp();
        if (lane == 0) arrive_and_rotate(gridDim.x, 4 * H * 4 * sizeof(bf16));
        if (leader) {
            const int p0 = (rank + 1) & 3;
            const int p1 = (rank + 2) & 3;
            const int p2 = (rank + 3) & 3;
            const bf16* ptr0 = receiving + row * H * 4 + p0 * H + channel;
            const bf16* ptr1 = receiving + row * H * 4 + p1 * H + channel;
            const bf16* ptr2 = receiving + row * H * 4 + p2 * H + channel;
            uint2 r0, r1, r2;
            // Issue all 3 remote peer loads back-to-back in flight, then retry only pending peers.
            asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                : "=r"(r0.x), "=r"(r0.y) : "l"(ptr0));
            asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                : "=r"(r1.x), "=r"(r1.y) : "l"(ptr1));
            asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                : "=r"(r2.x), "=r"(r2.y) : "l"(ptr2));
            uint32_t pending =
                ((r0.x == LAMPORT_EMPTY || r0.y == LAMPORT_EMPTY) ? 1u : 0u) |
                ((r1.x == LAMPORT_EMPTY || r1.y == LAMPORT_EMPTY) ? 2u : 0u) |
                ((r2.x == LAMPORT_EMPTY || r2.y == LAMPORT_EMPTY) ? 4u : 0u);
            while (pending != 0u) {
                if (pending & 1u) {
                    asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                        : "=r"(r0.x), "=r"(r0.y) : "l"(ptr0));
                }
                if (pending & 2u) {
                    asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                        : "=r"(r1.x), "=r"(r1.y) : "l"(ptr1));
                }
                if (pending & 4u) {
                    asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];"
                        : "=r"(r2.x), "=r"(r2.y) : "l"(ptr2));
                }
                if ((pending & 1u) && r0.x != LAMPORT_EMPTY && r0.y != LAMPORT_EMPTY) pending &= ~1u;
                if ((pending & 2u) && r1.x != LAMPORT_EMPTY && r1.y != LAMPORT_EMPTY) pending &= ~2u;
                if ((pending & 4u) && r2.x != LAMPORT_EMPTY && r2.y != LAMPORT_EMPTY) pending &= ~4u;
            }
            // Place ranks in canonical (0, 1, 2, 3) order purely in registers for 0-ULP sum order.
            const uint2 v0 = (rank == 0) ? payload : (p0 == 0 ? r0 : (p1 == 0 ? r1 : r2));
            const uint2 v1 = (rank == 1) ? payload : (p0 == 1 ? r0 : (p1 == 1 ? r1 : r2));
            const uint2 v2 = (rank == 2) ? payload : (p0 == 2 ? r0 : (p1 == 2 ? r1 : r2));
            const uint2 v3 = (rank == 3) ? payload : (p0 == 3 ? r0 : (p1 == 3 ? r1 : r2));
            const uint2 ordered[4] = {v0, v1, v2, v3};
            float sum[4] = {};
            #pragma unroll
            for (int peer = 0; peer < 4; ++peer) {
                const float2 lo = unpack_bf16_pair(ordered[peer].x);
                const float2 hi = unpack_bf16_pair(ordered[peer].y);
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
        const unsigned offset = row * (H / 8) * 4 + rank * (H / 8) + channel;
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
        if (threadIdx.x == 0) arrive_and_rotate(gridDim.x, unsigned(packs) * 16u * 4u);
        if (index < unsigned(packs)) {
            const int p0 = (rank + 1) & 3;
            const int p1 = (rank + 2) & 3;
            const int p2 = (rank + 3) & 3;
            const uint4* ptr0 = receiving + row * (H / 8) * 4 + p0 * (H / 8) + channel;
            const uint4* ptr1 = receiving + row * (H / 8) * 4 + p1 * (H / 8) + channel;
            const uint4* ptr2 = receiving + row * (H / 8) * 4 + p2 * (H / 8) + channel;
            uint4 r0, r1, r2;
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r0.x), "=r"(r0.y), "=r"(r0.z), "=r"(r0.w) : "l"(ptr0));
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w) : "l"(ptr1));
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r2.x), "=r"(r2.y), "=r"(r2.z), "=r"(r2.w) : "l"(ptr2));
            auto empty_u4 = [](uint4 v) __attribute__((always_inline)) -> bool {
                return v.x == LAMPORT_EMPTY || v.y == LAMPORT_EMPTY ||
                       v.z == LAMPORT_EMPTY || v.w == LAMPORT_EMPTY;
            };
            uint32_t pending =
                (empty_u4(r0) ? 1u : 0u) | (empty_u4(r1) ? 2u : 0u) | (empty_u4(r2) ? 4u : 0u);
            while (pending != 0u) {
                if (pending & 1u) {
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0.x), "=r"(r0.y), "=r"(r0.z), "=r"(r0.w) : "l"(ptr0));
                }
                if (pending & 2u) {
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w) : "l"(ptr1));
                }
                if (pending & 4u) {
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r2.x), "=r"(r2.y), "=r"(r2.z), "=r"(r2.w) : "l"(ptr2));
                }
                if ((pending & 1u) && !empty_u4(r0)) pending &= ~1u;
                if ((pending & 2u) && !empty_u4(r1)) pending &= ~2u;
                if ((pending & 4u) && !empty_u4(r2)) pending &= ~4u;
            }
            const uint4 v0 = (rank == 0) ? payload : (p0 == 0 ? r0 : (p1 == 0 ? r1 : r2));
            const uint4 v1 = (rank == 1) ? payload : (p0 == 1 ? r0 : (p1 == 1 ? r1 : r2));
            const uint4 v2 = (rank == 2) ? payload : (p0 == 2 ? r0 : (p1 == 2 ? r1 : r2));
            const uint4 v3 = (rank == 3) ? payload : (p0 == 3 ? r0 : (p1 == 3 ? r1 : r2));
            auto sum_word = [](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
                __attribute__((always_inline)) -> uint32_t {
                const float2 f0 = unpack_bf16_pair(w0);
                const float2 f1 = unpack_bf16_pair(w1);
                const float2 f2 = unpack_bf16_pair(w2);
                const float2 f3 = unpack_bf16_pair(w3);
                const float lo = ((f0.x + f1.x) + f2.x) + f3.x;
                const float hi = ((f0.y + f1.y) + f2.y) + f3.y;
                return pack_bf16_pair(lo, hi);
            };
            uint4 result;
            result.x = sum_word(v0.x, v1.x, v2.x, v3.x);
            result.y = sum_word(v0.y, v1.y, v2.y, v3.y);
            result.z = sum_word(v0.z, v1.z, v2.z, v3.z);
            result.w = sum_word(v0.w, v1.w, v2.w, v3.w);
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
