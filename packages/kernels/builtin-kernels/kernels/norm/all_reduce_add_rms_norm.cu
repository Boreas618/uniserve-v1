// SPDX-License-Identifier: Apache-2.0
//
// `all_reduce_add_rms_norm`'s module: the sum over the ranks of an axis of each rank's addend,
// added into the residual stream and normalized, in one kernel that meets the other ranks
// through the axis's multicast memory (NVSwitch `multimem`), and the C entry that launches it.
//
//   x        = Σ_ranks partial
//   c        = float(x) + float(residual)
//   residual = bf16_rn(c)
//   out      = bf16_rn(c · rsqrt(mean(c²) + eps) · (centred ? 1 + weight : weight))
//
// The module meets the other ranks through a symmetric buffer of its own
// (`builtin-kernels/all_reduce_add_rms_norm`, which `core.rs` reserves through
// `collective::symmetric`, zero-filled, with `kRegionBytes` of every rank's memory and
// `kLocalBytes` of the rank's own) and is launched as a collective of the axis
// (`collective::launch`); it owns the buffer's layout and the protocol of its barriers:
//
//   region  [0, 2 MiB)        one-shot slot 0       ping-pong by the call's sequence number
//           [2 MiB, 4 MiB)    one-shot slot 1
//           [4 MiB, 28 MiB)   two-shot window       whole rows of a chunk (exit-barrier synced)
//           [28 MiB, 52 MiB)  3-ring zero-barrier Lamport one-shot slots (3 x 8 MiB, fixed rank lanes)
//           [52 MiB, +384)    flags (+0 one-shot, +128 two-shot, +256 Lamport init)
//   local   [0, 256)          one-shot state        [0] seq, [8] gpu_done, [16] CTA arrivals
//           [256, 512)        two-shot state        [0] seq, [8] gpu_done, [16] CTA arrivals
//           [512, 768)        Lamport state         [0] init, [8] seq, [16] arrivals, [24..32] init barrier, [40..56] slot_n_u4[3]
//
// The Lamport slots start zeroed; the first Lamport launch fills them with BF16 `-0.0` on every
// rank behind a one-time barrier (`init`), the empty value of the protocol.
//
// Barriers are single-packet and GPU-aggregated: every CTA of a launch arrives on the rank's
// local counter, the last one adds one to the flag through the multicast address, and every
// rank waits for the flag to reach the sequence number times the ranks. The kernels are
// launched with programmatic dependent launch (`griddepcontrol.wait` / `launch_dependents`), so
// a kernel overlaps the end of the product before it, with at most one CTA a multiprocessor so
// the arrival barrier's CTAs are co-resident. `src` is written within the step and read after the
// wait with ordinary coherent loads, so it is not `__restrict__`: the compiler would otherwise
// turn its reads into read-only-path (`ld.global.nc`) loads, which may be served from a
// non-coherent line fetched before the predecessor's writes and which `ptxas` may move above the
// wait.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce_add_rms_norm.h"
#include "hlse_device.h"
#include "hlse_device_ops.cuh"
#include "hlse_plan.h"
#include "hlse_pdl.h"

// GPU-wide + NVSwitch single-packet barrier.
// Every CTA calls once its prior writes are complete; the final arriving CTA on
// each GPU observes every local CTA's writes (`atom.acq_rel.gpu`), optionally
// publishes `new_seq` once all local CTAs have finished reading the old seq,
// and emits ONE `multimem.red.release.sys` packet across NVSwitch.
//
// `arrive_inc` allows variable-grid launches to keep a fixed per-call arrival
// stride (`sum_cta arrive_inc == arrival_stride`), preserving the exact
// `state_ptr[16] == seq * arrival_stride` invariant across mixed grid sizes.
__device__ __forceinline__ void gpu_mc_barrier(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
                     : "=l"(prev)
                     : "l"(local_arrive), "l"(arrive_inc)
                     : "memory");
        if (prev + arrive_inc == target_arrive) {
            if (seq_update_ptr != nullptr) {
                *seq_update_ptr = new_seq;
            }
            asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                         :
                         : "l"(mc_flag)
                         : "memory");
            // Only the final arriving CTA spins on the system-scope flag, then notifies sibling
            // CTAs through GPU-local L2 so up to 127 waiting CTAs never saturate `.sys` traffic.
            uint64_t v = 0;
            do {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(v)
                             : "l"(local_flag)
                             : "memory");
            } while (v < target_flag);
            asm volatile("st.release.gpu.global.u64 [%0], %1;"
                         :
                         : "l"(gpu_done), "l"(target_flag)
                         : "memory");
        } else {
            uint64_t d = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                             : "=l"(d)
                             : "l"(gpu_done)
                             : "memory");
            } while (d < target_flag);
            // Single post-wakeup `.sys` acquire establishes formal PTX system-scope ordering with
            // peer ranks' multicast writes before `multimem.ld_reduce`.
            uint64_t v = 0;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(v)
                         : "l"(local_flag)
                         : "memory");
            if (v == 0xffffffffffffffffULL) {
                *gpu_done = v;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t add_bf16x2_to_f32_and_pack(
    uint32_t x_raw,
    uint32_t r_raw,
    float& c0,
    float& c1,
    float& ss) {
    float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_raw));
    float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_raw));
    c0 = xf.x + rf.x;
    c1 = xf.y + rf.y;
    ss = fmaf(c0, c0, ss);
    ss = fmaf(c1, c1, ss);
    __nv_bfloat162 packed = __floats2bfloat162_rn(c0, c1);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t norm_scale_bf16x2(
    float c0,
    float c1,
    uint32_t w_raw,
    float inv_rms,
    int32_t centred) {
    float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw));
    if (centred != 0) {
        wf.x += 1.0f;
        wf.y += 1.0f;
    }
    __nv_bfloat162 packed = __floats2bfloat162_rn(c0 * inv_rms * wf.x, c1 * inv_rms * wf.y);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t neg_zero_mask_u32(uint32_t v) {
    // Bit 15 (resp. 31) is set iff the corresponding 16-bit lane equals 0x8000 (-0.0bf16),
    // with no cross-lane borrow because bit 15 of (x | 0x80008000u) is always 1.
    const uint32_t x = v ^ 0x80008000u;
    return (~((x | 0x80008000u) - 0x00010001u)) & (~x) & 0x80008000u;
}

__device__ __forceinline__ uint32_t scrub_neg_zero_bf16x2(uint32_t v) {
    return v ^ neg_zero_mask_u32(v);
}

__device__ __forceinline__ uint4 scrub_neg_zero_u4(uint4 v) {
    return make_uint4(
        scrub_neg_zero_bf16x2(v.x),
        scrub_neg_zero_bf16x2(v.y),
        scrub_neg_zero_bf16x2(v.z),
        scrub_neg_zero_bf16x2(v.w));
}

__device__ __forceinline__ bool has_neg_zero_u32(uint32_t v) {
    return neg_zero_mask_u32(v) != 0u;
}

__device__ __forceinline__ bool has_neg_zero_u4(uint4 v) {
    return (neg_zero_mask_u32(v.x) | neg_zero_mask_u32(v.y) |
            neg_zero_mask_u32(v.z) | neg_zero_mask_u32(v.w)) != 0u;
}

// Volatile read-only-cache load for immutable model weights paired with `pdl_wait_pin_u4` so
// `ptxas` emits `LDG.E.CONSTANT.128` strictly BEFORE `ACQBULK` (`griddepcontrol.wait`).
__device__ __forceinline__ uint4 ld_const_u4_volatile(const uint4* p) {
    uint32_t a, b, c, d;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    return make_uint4(a, b, c, d);
}

// Pins a pre-wait immutable-weight `uint4` load strictly above `griddepcontrol.wait` (`ACQBULK`)
// using a never-taken side-effecting dependency on `never_zero` (`weight_ptr != nullptr`), so
// `ptxas` cannot sink the weight `LDG.128` below the PDL dependency wait.
__device__ __forceinline__ void pdl_wait_pin_u4(const uint4& v, const void* never_zero) {
    asm volatile(
        "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
        "and.pred a, a, b; @a trap; }"
        :: "r"(v.x), "l"(reinterpret_cast<uint64_t>(never_zero))
        : "memory");
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Clear `[0, clear_n_u4)` of each remote peer lane to `-0.0bf16` via GPU-scope stores during
// NVSwitch flight. Uses 256-bit `v4.u64` stores on sm_100+ when `clear_n_u4` is even (always
// true for `hidden % 16 == 0`, halving clear store instructions on 3 MiB at BS=64).
// Polls own rank's Lamport lane via system-scope load when `skip_publish != 0` and no local
// `src_ptr` copy was written by the producer (guards against async NVSwitch loopback latency).
__device__ __forceinline__ uint4 poll_self_lamport_u4(const uint4* self_uc) {
    uint32_t a, b, cc, d;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                 : "l"(self_uc));
    uint4 v = make_uint4(a, b, cc, d);
    while (has_neg_zero_u4(v)) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                     : "l"(self_uc));
        v = make_uint4(a, b, cc, d);
    }
    return v;
}

// Clears all `NRanks` local receive lanes (remote peers plus own rank's loopback lane) of
// `(seq + 2) % 3` back to `-0.0bf16` using 256-bit GPU-scope L2 stores
// (`st.relaxed.gpu.global.v4.u64` on sm_100+) during the NVSwitch flight window.
//
// Always clearing own rank's lane preserves the 3-ring Lamport invariant across mixed
// `has_src = true` and `skip_publish = 1` (`src_ptr == nullptr`) sequences: every `multimem.st`
// broadcast writes own rank's local lane too, so skipping own-lane clearing on a `has_src = true`
// call would leave stale non-`-0.0bf16` values when that slot wraps back to a `src_ptr == nullptr`
// call that polls `poll_self_lamport_u4(uc_slot + rank * kLaneU4)`.
template <int NRanks>
__device__ __forceinline__ void clear_lamport_lanes(
    uint4* uc_clear,
    int64_t kLaneU4,
    int64_t clear_n_u4,
    int bid,
    int tid,
    int grid_x) {
    const int64_t cstride = static_cast<int64_t>(grid_x) * 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t nz64 = 0x8000800080008000ULL;
    const int64_t clear_n_u8 = clear_n_u4 >> 1;
    for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < clear_n_u8; v += cstride) {
        if constexpr (NRanks <= 4) {
            #pragma unroll
            for (int r = 0; r < NRanks; ++r) {
                uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + (v << 1);
                asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                             :: "l"(p), "l"(nz64)
                             : "memory");
            }
        } else {
            for (int r = 0; r < NRanks; ++r) {
                uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + (v << 1);
                asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                             :: "l"(p), "l"(nz64)
                             : "memory");
            }
        }
    }

    if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
        const uint32_t nz = 0x80008000u;
        const int64_t last = clear_n_u4 - 1;
        #pragma unroll
        for (int r = 0; r < NRanks; ++r) {
            uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + last;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                         :: "l"(p), "r"(nz)
                         : "memory");
        }
    }
#else
    const uint32_t nz = 0x80008000u;
    for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < clear_n_u4; v += cstride) {
        #pragma unroll
        for (int r = 0; r < NRanks; ++r) {
            uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                         :: "l"(p), "r"(nz)
                         : "memory");
        }
    }
#endif
}

// Zero-barrier 3-ring Multimem Lamport BF16 All-Reduce + AddRmsNorm (`hidden <= 2048`,
// `rows <= gridDim.x`, `NRanks * bytes <= 8 MiB`):
//
// Each rank broadcasts its scrubbed partial row once via `multimem.st.relaxed.sys` into its own
// permanently disjoint rank lane of `slot = seq % 3`, clears the `(seq + 2) % 3` remote lanes to
// `-0.0bf16` (`0x8000`) while peers' NVSwitch packets are in flight, polls only the `NRanks - 1`
// remote lanes locally until every 16-bit halfword differs from `0x8000`, sums `x_self + peers +
// residual` in FP32, and finishes with a 1-barrier RMSNorm. Eliminates the local staging copy,
// GPU-wide arrival barrier, NVSwitch flag round-trip, and second `multimem.ld_reduce` round-trip.
template <int NRanks>
__global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_lamport_narrow_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride,
    int32_t skip_publish) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    constexpr int64_t kSlotBytes = 8LL * 1024LL * 1024LL;
    constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool active = (bid < rows) && (tid < row_u4);
    const int64_t idx = static_cast<int64_t>(bid) * row_u4 + tid;

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    // Prefetch the norm weight while the upstream GEMM drains and pin above `ACQBULK`.
    uint4 wv = active ? ld_const_u4_volatile(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);

    // Before `griddepcontrol.wait` this grid reads only the norm weight (a model parameter) and
    // writes nothing: `src`, the residual stream and the module's sequence and Lamport state are
    // written within the step and become visible only after the wait, and every output may still
    // be in use by a predecessor until then.
    pdl_wait_pin_u4(wv, weight_ptr);

    // When this grid leaves >50% of SMs idle (`gridDim.x <= 64`, e.g. BS=1/8/16), release the
    // dependents as soon as this grid's own wait returns, so they launch onto idle SMs and load
    // their weights during the NVSwitch flight and RMSNorm; their wait still orders every read of
    // what this grid writes. Larger grids release at exit to avoid SM contention during polling.
    if (gridDim.x <= 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;

    // Issue the source row load alongside `lstate[0..1]` right after `griddepcontrol.wait` so
    // `multimem.st` fires at the earliest possible cycle. `lstate[5 + clear_slot]` is deferred
    // until after `multimem.st` so its dependent load hides behind NVSwitch transit.
    const bool has_src = (src_ptr != nullptr);
    uint4 x_self_raw = (active && has_src)
                           ? reinterpret_cast<const uint4*>(src_ptr)[idx]
                           : make_uint4(0u, 0u, 0u, 0u);
    uint64_t init_done, seq;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
                 : "=l"(init_done), "=l"(seq)
                 : "l"(lstate + 0));
    const bool pre_published = (skip_publish != 0) && (init_done != 0ULL || !has_src);
    if (init_done == 0ULL) {
        const int64_t total_u4 = (3LL * kSlotBytes) >> 4;
        const int64_t fstride = static_cast<int64_t>(gridDim.x) * 256;
        const uint32_t nz = 0x80008000u;
        uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
        for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < total_u4; v += fstride) {
            uint4* p = base4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "r"(nz), "r"(nz), "r"(nz), "r"(nz)
                         : "memory");
        }
        gpu_mc_barrier(
            lstate + 3,
            lstate + 4,
            mc_init_flag,
            uc_init_flag,
            lstate + 0,
            1ULL,
            arrive_inc,
            static_cast<uint64_t>(arrival_stride),
            static_cast<uint64_t>(NRanks));
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
    }

    const int slot = static_cast<int>(seq % 3ULL);
    const int clear_slot = (slot == 0) ? 2 : (slot - 1);

    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_clear = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

    // Emit the one-way NVSwitch multicast broadcast before loading `clear_n_u4` (when a fused
    // producer already published `multimem.st`, read L2-hot `src_ptr` or poll `uc_slot[rank]`).
    uint4 x_self = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        if (!pre_published) {
            x_self = scrub_neg_zero_u4(x_self_raw);
            uint4* dst_mc = mc_slot + rank * kLaneU4 + idx;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_mc), "r"(x_self.x), "r"(x_self.y), "r"(x_self.z), "r"(x_self.w)
                         : "memory");
        } else if (has_src) {
            x_self = scrub_neg_zero_u4(x_self_raw);
        } else {
            x_self = poll_self_lamport_u4(uc_slot + rank * kLaneU4 + idx);
        }
    }
    const uint4 rv = (active && (!has_src || src_ptr != residual_ptr))
                         ? res_u4[idx]
                         : make_uint4(0u, 0u, 0u, 0u);

    // Precompute remote peer lane indices branchlessly (`NRanks` is 2, 4, or 8).
    int peer_ranks[NRanks - 1];
    #pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
        peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
    }

    // Reset `(seq + 2) % 3` local receive lanes back to `-0.0bf16` during the NVSwitch flight
    // window using local GPU-scope L2 stores (`st.relaxed.gpu` avoids `.sys` fabric flushes;
    // the intervening `seq + 1` collective establishes cross-GPU happens-before before peers
    // ever write `clear_slot` at `seq + 2`).
    uint64_t clear_n_u4_raw;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
        clear_lamport_lanes<NRanks>(
            uc_clear, kLaneU4, clear_n_u4, bid, tid, static_cast<int>(gridDim.x));
    }

    float c[8];
    float ss = 0.0f;
    if (active) {
        uint4* poll_p[NRanks - 1];
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + idx;
        }
        uint4 peers[NRanks - 1];
        // Issue all `NRanks - 1` remote-lane loads back-to-back so they pipeline in parallel
        // instead of serializing sentinel checks across peers.
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            uint32_t a, b, cc, d;
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                         : "l"(poll_p[i]));
            peers[i] = make_uint4(a, b, cc, d);
        }
        uint32_t pending = 0u;
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            if (has_neg_zero_u4(peers[i])) {
                pending |= (1u << i);
            }
        }
        while (pending != 0u) {
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if (pending & (1u << i)) {
                    uint32_t a, b, cc, d;
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                                 : "l"(poll_p[i]));
                    peers[i] = make_uint4(a, b, cc, d);
                }
            }
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
                    pending &= ~(1u << i);
                }
            }
        }

        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&x_self);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __bfloat1622float2(s2[i]);
            c[2 * i + 0] = v.x;
            c[2 * i + 1] = v.y;
        }
        #pragma unroll
        for (int p = 0; p < NRanks - 1; ++p) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&peers[p]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v = __bfloat1622float2(p2[i]);
                c[2 * i + 0] += v.x;
                c[2 * i + 1] += v.y;
            }
        }

        const uint4 rv_use = (has_src && src_ptr == residual_ptr) ? x_self_raw : rv;
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv_use);
        uint4 new_r;
        __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            c[2 * i + 0] += rf.x;
            c[2 * i + 1] += rf.y;
            ss = fmaf(c[2 * i + 0], c[2 * i + 0], ss);
            ss = fmaf(c[2 * i + 1], c[2 * i + 1], ss);
            nr2[i] = __floats2bfloat162_rn(c[2 * i + 0], c[2 * i + 1]);
        }
        res_u4[idx] = new_r;
    }

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    ss = hlse::warp_reduce_sum(ss);
    if (lane == 0) {
        smem[warp] = ss;
    }
    __syncthreads();

    // Every thread has finished consuming `lstate[0..1]` and `lstate[5 + clear_slot]` before the
    // barrier above; issue the relaxed L2 arrival atomic now so its round-trip overlaps `rsqrtf`,
    // `norm_scale`, and `out_u4` writes, avoiding post-store `MEMBAR.ALL.GPU`/`CCTL.IVALL` stalls.
    uint64_t arrive_prev = 0ULL;
    if (tid == 0) {
        asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                     : "=l"(arrive_prev)
                     : "l"(lstate + 2), "l"(arrive_inc)
                     : "memory");
    }

    float block_ss = smem[lane & 7];
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
    }
    const float inv_rms = rsqrtf(block_ss * inv_hidden + eps);

    if (active) {
        uint4 ov;
        ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
        ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
        ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
        ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
        out_u4[idx] = ov;
    }

    if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
    }

    // Larger grids release the dependents only at exit, so they do not contend for SMs with this
    // grid's polling (small grids `gridDim.x <= 64` released them right after the wait).
    if (gridDim.x > 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
}

// 2-row pipelined, register-resident zero-barrier 3-ring Multimem Lamport BF16 All-Reduce +
// AddRmsNorm (`hidden <= 2048`, `gridDim.x < rows <= 2 * gridDim.x`, `NRanks * bytes <= 4 MiB`,
// e.g. BS=64 / 256 tokens at TP4):
//
// Shares the exact same 3-ring `[32 MiB, 56 MiB)` (3 x 8 MiB) Lamport buffers and `lstate` layout
// as `hlse_ar_add_rms_norm_lamport_narrow_bf16`. Prefetches the norm weight before
// `griddepcontrol.wait`, keeps both `x_self` rows in registers (eliminating the second
// `src_u4` read), advances `lstate` inside the NVSwitch flight window, and fuses both rows'
// RMSNorm reductions into a single `__syncthreads()` (`smem[2][8]`).
template <int NRanks>
__global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_lamport_multirow2_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride,
    int32_t skip_publish) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    constexpr int64_t kSlotBytes = 8LL * 1024LL * 1024LL;
    constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool col_active = (tid < row_u4);
    const int64_t r0 = static_cast<int64_t>(bid);
    const int64_t r1 = r0 + static_cast<int64_t>(gridDim.x);
    const bool active0 = col_active && (r0 < rows);
    const bool active1 = col_active && (r1 < rows);
    const int64_t idx0 = r0 * row_u4 + tid;
    const int64_t idx1 = r1 * row_u4 + tid;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    // Prefetch the norm weight while the upstream GEMM drains and pin above `ACQBULK`.
    uint4 wv = col_active ? ld_const_u4_volatile(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);

    // Before `griddepcontrol.wait` this grid reads only the norm weight (a model parameter) and
    // writes nothing: `src`, the residual stream and the module's sequence and Lamport state are
    // written within the step and become visible only after the wait, and every output may still
    // be in use by a predecessor until then.
    pdl_wait_pin_u4(wv, weight_ptr);
#if __CUDA_ARCH__ >= 900
    // A grid that leaves most SMs idle (`gridDim.x <= 64`) releases the dependents as soon as
    // its own wait returns, so they land on idle SMs and load their weights while it runs; their
    // wait still orders every read of what it writes. Larger grids release at exit so the
    // dependents do not contend for SMs with this grid's polling.
    if (gridDim.x <= 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif

    const bool has_src = (src_ptr != nullptr);
    const bool distinct_res = (!has_src) || (src_ptr != residual_ptr);

    // Issue both source row loads alongside `lstate[0..1]` right after `griddepcontrol.wait` so
    // `multimem.st` fires at the earliest possible cycle.
    const uint4 x_self0_raw =
        (active0 && has_src) ? src_u4[idx0] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 x_self1_raw =
        (active1 && has_src) ? src_u4[idx1] : make_uint4(0u, 0u, 0u, 0u);

    uint64_t init_done, seq;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
                 : "=l"(init_done), "=l"(seq)
                 : "l"(lstate + 0));
    const bool pre_published = (skip_publish != 0) && (init_done != 0ULL || !has_src);
    if (init_done == 0ULL) {
        const uint64_t arrive_inc =
            (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                       : 1ULL;
        const int64_t total_u4 = (3LL * kSlotBytes) >> 4;
        const int64_t fstride = static_cast<int64_t>(gridDim.x) * 256;
        const uint32_t nz = 0x80008000u;
        uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
        for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < total_u4; v += fstride) {
            uint4* p = base4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "r"(nz), "r"(nz), "r"(nz), "r"(nz)
                         : "memory");
        }
        gpu_mc_barrier(
            lstate + 3,
            lstate + 4,
            mc_init_flag,
            uc_init_flag,
            lstate + 0,
            1ULL,
            arrive_inc,
            static_cast<uint64_t>(arrival_stride),
            static_cast<uint64_t>(NRanks));
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
    }

    const int slot = static_cast<int>(seq % 3ULL);
    const int clear_slot = (slot == 0) ? 2 : (slot - 1);

    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_clear = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

    // Phase 1: emit both NVSwitch multicast broadcasts before loading `clear_n_u4` (when a fused
    // producer already published `multimem.st`, read L2-hot `src_ptr` or poll `uc_slot[rank]`).
    uint4 x_self0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x_self1 = make_uint4(0u, 0u, 0u, 0u);
    if (active0) {
        if (!pre_published) {
            x_self0 = scrub_neg_zero_u4(x_self0_raw);
            uint4* dst_mc0 = mc_slot + rank * kLaneU4 + idx0;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_mc0), "r"(x_self0.x), "r"(x_self0.y), "r"(x_self0.z), "r"(x_self0.w)
                         : "memory");
        } else if (has_src) {
            x_self0 = scrub_neg_zero_u4(x_self0_raw);
        } else {
            x_self0 = poll_self_lamport_u4(uc_slot + rank * kLaneU4 + idx0);
        }
    }
    if (active1) {
        if (!pre_published) {
            x_self1 = scrub_neg_zero_u4(x_self1_raw);
            uint4* dst_mc1 = mc_slot + rank * kLaneU4 + idx1;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_mc1), "r"(x_self1.x), "r"(x_self1.y), "r"(x_self1.z), "r"(x_self1.w)
                         : "memory");
        } else if (has_src) {
            x_self1 = scrub_neg_zero_u4(x_self1_raw);
        } else {
            x_self1 = poll_self_lamport_u4(uc_slot + rank * kLaneU4 + idx1);
        }
    }
    const uint4 rv0 = (active0 && distinct_res) ? res_u4[idx0] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rv1 = (active1 && distinct_res) ? res_u4[idx1] : make_uint4(0u, 0u, 0u, 0u);

    int peer_ranks[NRanks - 1];
    #pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
        peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
    }

    // Phase 2: clear `(seq + 2) % 3` local receive lanes via GPU-scope L2 stores during the
    // NVSwitch flight window (zero `.sys` fabric flush, zero runtime rank branches).
    uint64_t clear_n_u4_raw;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
        clear_lamport_lanes<NRanks>(
            uc_clear, kLaneU4, clear_n_u4, bid, tid, static_cast<int>(gridDim.x));
    }

    // Phase 3: poll peers in parallel across both rows simultaneously (for NRanks <= 4,
    // issuing all 2 * (NRanks - 1) remote-lane loads back-to-back so row 1's NVSwitch/L2
    // latency overlaps row 0 instead of serializing behind row 0's FP32 reduction).
    auto reduce_row = [&](int64_t row_idx, uint4 x_self, uint4 x_self_raw_v, uint4 rv_pre,
                          const uint4 (&peers)[NRanks - 1], float (&c_out)[8], float& ss_out) {
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&x_self);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __bfloat1622float2(s2[i]);
            c_out[2 * i + 0] = v.x;
            c_out[2 * i + 1] = v.y;
        }
        #pragma unroll
        for (int p = 0; p < NRanks - 1; ++p) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&peers[p]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v = __bfloat1622float2(p2[i]);
                c_out[2 * i + 0] += v.x;
                c_out[2 * i + 1] += v.y;
            }
        }

        const uint4 rv_use = distinct_res ? rv_pre : x_self_raw_v;
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv_use);
        uint4 new_r;
        __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            c_out[2 * i + 0] += rf.x;
            c_out[2 * i + 1] += rf.y;
            ss_out = fmaf(c_out[2 * i + 0], c_out[2 * i + 0], ss_out);
            ss_out = fmaf(c_out[2 * i + 1], c_out[2 * i + 1], ss_out);
            nr2[i] = __floats2bfloat162_rn(c_out[2 * i + 0], c_out[2 * i + 1]);
        }
        res_u4[row_idx] = new_r;
    };

    auto poll_and_reduce_row = [&](int64_t row_idx, uint4 x_self, uint4 x_self_raw_v, uint4 rv_pre,
                                   float (&c_out)[8], float& ss_out) {
        uint4* poll_p[NRanks - 1];
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + row_idx;
        }
        uint4 peers[NRanks - 1];
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            uint32_t a, b, cc, d;
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                         : "l"(poll_p[i]));
            peers[i] = make_uint4(a, b, cc, d);
        }
        uint32_t pending = 0u;
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            if (has_neg_zero_u4(peers[i])) {
                pending |= (1u << i);
            }
        }
        while (pending != 0u) {
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if (pending & (1u << i)) {
                    uint32_t a, b, cc, d;
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                                 : "l"(poll_p[i]));
                    peers[i] = make_uint4(a, b, cc, d);
                }
            }
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
                    pending &= ~(1u << i);
                }
            }
        }
        reduce_row(row_idx, x_self, x_self_raw_v, rv_pre, peers, c_out, ss_out);
    };

    float c0[8];
    float c1[8];
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    if constexpr (NRanks <= 4) {
        if (active0 && active1) {
            uint4* poll_p0[NRanks - 1];
            uint4* poll_p1[NRanks - 1];
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                uint4* lane_base = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4;
                poll_p0[i] = lane_base + idx0;
                poll_p1[i] = lane_base + idx1;
            }
            uint4 peers0[NRanks - 1];
            uint4 peers1[NRanks - 1];
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                uint32_t a, b, cc, d;
                asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                             : "l"(poll_p0[i]));
                peers0[i] = make_uint4(a, b, cc, d);
            }
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                uint32_t a, b, cc, d;
                asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                             : "l"(poll_p1[i]));
                peers1[i] = make_uint4(a, b, cc, d);
            }
            uint32_t pending = 0u;
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if (has_neg_zero_u4(peers0[i])) {
                    pending |= (1u << i);
                }
                if (has_neg_zero_u4(peers1[i])) {
                    pending |= (1u << (i + 4));
                }
            }
            while (pending != 0u) {
                #pragma unroll
                for (int i = 0; i < NRanks - 1; ++i) {
                    if (pending & (1u << i)) {
                        uint32_t a, b, cc, d;
                        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                                     : "l"(poll_p0[i]));
                        peers0[i] = make_uint4(a, b, cc, d);
                    }
                    if (pending & (1u << (i + 4))) {
                        uint32_t a, b, cc, d;
                        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                                     : "l"(poll_p1[i]));
                        peers1[i] = make_uint4(a, b, cc, d);
                    }
                }
                #pragma unroll
                for (int i = 0; i < NRanks - 1; ++i) {
                    if ((pending & (1u << i)) && !has_neg_zero_u4(peers0[i])) {
                        pending &= ~(1u << i);
                    }
                    if ((pending & (1u << (i + 4))) && !has_neg_zero_u4(peers1[i])) {
                        pending &= ~(1u << (i + 4));
                    }
                }
            }
            reduce_row(idx0, x_self0, x_self0_raw, rv0, peers0, c0, ss0);
            reduce_row(idx1, x_self1, x_self1_raw, rv1, peers1, c1, ss1);
        } else {
            if (active0) {
                poll_and_reduce_row(idx0, x_self0, x_self0_raw, rv0, c0, ss0);
            }
            if (active1) {
                poll_and_reduce_row(idx1, x_self1, x_self1_raw, rv1, c1, ss1);
            }
        }
    } else {
        if (active0) {
            poll_and_reduce_row(idx0, x_self0, x_self0_raw, rv0, c0, ss0);
        }
        if (active1) {
            poll_and_reduce_row(idx1, x_self1, x_self1_raw, rv1, c1, ss1);
        }
    }

    __shared__ float smem[2][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    ss0 = hlse::warp_reduce_sum(ss0);
    ss1 = hlse::warp_reduce_sum(ss1);
    if (lane == 0) {
        smem[0][warp] = ss0;
        smem[1][warp] = ss1;
    }
    __syncthreads();

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;
    uint64_t arrive_prev = 0ULL;
    if (tid == 0) {
        asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                     : "=l"(arrive_prev)
                     : "l"(lstate + 2), "l"(arrive_inc)
                     : "memory");
    }

    float block_ss0 = smem[0][lane & 7];
    float block_ss1 = smem[1][lane & 7];
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        block_ss0 += __shfl_xor_sync(0xffffffffu, block_ss0, offset);
        block_ss1 += __shfl_xor_sync(0xffffffffu, block_ss1, offset);
    }
    const float inv_rms0 = rsqrtf(block_ss0 * inv_hidden + eps);
    const float inv_rms1 = rsqrtf(block_ss1 * inv_hidden + eps);

    if (active0) {
        uint4 ov0;
        ov0.x = norm_scale_bf16x2(c0[0], c0[1], wv.x, inv_rms0, centred);
        ov0.y = norm_scale_bf16x2(c0[2], c0[3], wv.y, inv_rms0, centred);
        ov0.z = norm_scale_bf16x2(c0[4], c0[5], wv.z, inv_rms0, centred);
        ov0.w = norm_scale_bf16x2(c0[6], c0[7], wv.w, inv_rms0, centred);
        out_u4[idx0] = ov0;
    }
    if (active1) {
        uint4 ov1;
        ov1.x = norm_scale_bf16x2(c1[0], c1[1], wv.x, inv_rms1, centred);
        ov1.y = norm_scale_bf16x2(c1[2], c1[3], wv.y, inv_rms1, centred);
        ov1.z = norm_scale_bf16x2(c1[4], c1[5], wv.z, inv_rms1, centred);
        ov1.w = norm_scale_bf16x2(c1[6], c1[7], wv.w, inv_rms1, centred);
        out_u4[idx1] = ov1;
    }

    if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
    }

#if __CUDA_ARCH__ >= 900
    // Larger grids release the dependents only at exit (see the release after the wait).
    if (gridDim.x > 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

// 2-row-pipelined multi-row zero-barrier 3-ring Multimem Lamport BF16 All-Reduce + AddRmsNorm
// (`hidden <= 2048`, `rows > 2 * gridDim.x`, `NRanks * bytes <= 8 MiB`, e.g. BS=128 / 512 tokens
// at TP4):
//
// Broadcasts all rows owned by this CTA upfront over NVSwitch, advances `lstate` inside the
// NVSwitch flight window (eliminating post-`out_u4` atomic tail contention), clears `(seq+2)%3`,
// and polls/normalizes 2 rows per iteration with double-buffered `smem[2][2][8]` (1 barrier per
// 2 rows, zero inter-iteration barrier for 4-row BS=128).
template <int NRanks>
__global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_lamport_multirow_pipe2_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride,
    int32_t skip_publish) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    constexpr int64_t kSlotBytes = 8LL * 1024LL * 1024LL;
    constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool col_active = (tid < row_u4);

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    // Prefetch the norm weight while the upstream GEMM drains and pin above `ACQBULK`.
    uint4 wv = col_active ? ld_const_u4_volatile(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);

    // Before `griddepcontrol.wait` this grid reads only the norm weight (a model parameter) and
    // writes nothing: `src`, the residual stream and the module's sequence and Lamport state are
    // written within the step and become visible only after the wait, and every output may still
    // be in use by a predecessor until then.
    pdl_wait_pin_u4(wv, weight_ptr);
#if __CUDA_ARCH__ >= 900
    // A grid that leaves most SMs idle (`gridDim.x <= 64`) releases the dependents as soon as
    // its own wait returns, so they land on idle SMs and load their weights while it runs; their
    // wait still orders every read of what it writes. Larger grids release at exit so the
    // dependents do not contend for SMs with this grid's polling.
    if (gridDim.x <= 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif

    // Load the first two residual rows ahead of the Lamport exchange.
    const bool has_src = (src_ptr != nullptr);
    const bool distinct_res = (!has_src) || (src_ptr != residual_ptr);
    const uint4 rv0_pre =
        (col_active && distinct_res && bid < rows)
            ? res_u4[static_cast<int64_t>(bid) * row_u4 + tid]
            : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rv1_pre =
        (col_active && distinct_res && (bid + gridDim.x) < rows)
            ? res_u4[static_cast<int64_t>(bid + gridDim.x) * row_u4 + tid]
            : make_uint4(0u, 0u, 0u, 0u);

    uint64_t init_done, seq;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
                 : "=l"(init_done), "=l"(seq)
                 : "l"(lstate + 0));
    const bool pre_published = (skip_publish != 0) && (init_done != 0ULL || !has_src);
    if (init_done == 0ULL) {
        const uint64_t arrive_inc =
            (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                       : 1ULL;
        const int64_t total_u4 = (3LL * kSlotBytes) >> 4;
        const int64_t fstride = static_cast<int64_t>(gridDim.x) * 256;
        const uint32_t nz = 0x80008000u;
        uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
        for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < total_u4; v += fstride) {
            uint4* p = base4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "r"(nz), "r"(nz), "r"(nz), "r"(nz)
                         : "memory");
        }
        gpu_mc_barrier(
            lstate + 3,
            lstate + 4,
            mc_init_flag,
            uc_init_flag,
            lstate + 0,
            1ULL,
            arrive_inc,
            static_cast<uint64_t>(arrival_stride),
            static_cast<uint64_t>(NRanks));
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
    }

    const int slot = static_cast<int>(seq % 3ULL);
    const int clear_slot = (slot == 0) ? 2 : (slot - 1);

    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_clear = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

    // Phase 1: broadcast all rows owned by this CTA upfront so NVSwitch pipelines every row
    // (skipped when a fused producer already published `multimem.st` and `init_done != 0`).
    if (col_active && !pre_published) {
        for (int64_t r = bid; r < rows; r += gridDim.x) {
            const int64_t idx = r * row_u4 + tid;
            const uint4 x_self = scrub_neg_zero_u4(src_u4[idx]);
            uint4* dst_mc = mc_slot + rank * kLaneU4 + idx;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_mc), "r"(x_self.x), "r"(x_self.y), "r"(x_self.z), "r"(x_self.w)
                         : "memory");
        }
    }

    int peer_ranks[NRanks - 1];
    #pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
        peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
    }

    // Phase 2: clear `(seq + 2) % 3` local receive lanes via GPU-scope L2 stores during the
    // NVSwitch flight window (zero `.sys` fabric flush, zero runtime rank branches).
    uint64_t clear_n_u4_raw;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
        clear_lamport_lanes<NRanks>(
            uc_clear, kLaneU4, clear_n_u4, bid, tid, static_cast<int>(gridDim.x));
    }

    auto poll_and_reduce = [&](int64_t row_idx, uint4 rv_use, float (&c_out)[8], float& ss_out) {
        uint4* poll_p[NRanks - 1];
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + row_idx;
        }
        uint4 peers[NRanks - 1];
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            uint32_t a, b, cc, d;
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                         : "l"(poll_p[i]));
            peers[i] = make_uint4(a, b, cc, d);
        }
        uint32_t pending = 0u;
        #pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            if (has_neg_zero_u4(peers[i])) {
                pending |= (1u << i);
            }
        }
        while (pending != 0u) {
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if (pending & (1u << i)) {
                    uint32_t a, b, cc, d;
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a), "=r"(b), "=r"(cc), "=r"(d)
                                 : "l"(poll_p[i]));
                    peers[i] = make_uint4(a, b, cc, d);
                }
            }
            #pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
                    pending &= ~(1u << i);
                }
            }
        }

        uint4 x_self_raw;
        if (has_src) {
            x_self_raw = src_u4[row_idx];
        } else {
            x_self_raw = poll_self_lamport_u4(uc_slot + rank * kLaneU4 + row_idx);
        }
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&x_self_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __bfloat1622float2(s2[i]);
            c_out[2 * i + 0] = v.x;
            c_out[2 * i + 1] = v.y;
        }
        #pragma unroll
        for (int p = 0; p < NRanks - 1; ++p) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&peers[p]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v = __bfloat1622float2(p2[i]);
                c_out[2 * i + 0] += v.x;
                c_out[2 * i + 1] += v.y;
            }
        }

        const uint4 r_final = distinct_res ? rv_use : x_self_raw;
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_final);
        uint4 new_r;
        __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            c_out[2 * i + 0] += rf.x;
            c_out[2 * i + 1] += rf.y;
            ss_out = fmaf(c_out[2 * i + 0], c_out[2 * i + 0], ss_out);
            ss_out = fmaf(c_out[2 * i + 1], c_out[2 * i + 1], ss_out);
            nr2[i] = __floats2bfloat162_rn(c_out[2 * i + 0], c_out[2 * i + 1]);
        }
        res_u4[row_idx] = new_r;
    };

    // Double-buffered `smem[2][2][8]` lets a 4-row CTA (BS=128) run 2 iterations with only 2
    // barriers total and zero inter-iteration barrier.
    __shared__ float smem[2][2][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;
    uint64_t arrive_prev = 0ULL;

    int iter = 0;
    for (int64_t r = bid; r < rows; r += 2 * static_cast<int64_t>(gridDim.x), ++iter) {
        const int64_t r0 = r;
        const int64_t r1 = r + static_cast<int64_t>(gridDim.x);
        const bool active0 = col_active && (r0 < rows);
        const bool active1 = col_active && (r1 < rows);
        const int64_t idx0 = r0 * row_u4 + tid;
        const int64_t idx1 = r1 * row_u4 + tid;

        float c0[8];
        float c1[8];
        float ss0 = 0.0f;
        float ss1 = 0.0f;
        if (active0) {
            const uint4 rv0 = (iter == 0) ? rv0_pre : (distinct_res ? res_u4[idx0] : make_uint4(0u, 0u, 0u, 0u));
            poll_and_reduce(idx0, rv0, c0, ss0);
        }
        if (active1) {
            const uint4 rv1 = (iter == 0) ? rv1_pre : (distinct_res ? res_u4[idx1] : make_uint4(0u, 0u, 0u, 0u));
            poll_and_reduce(idx1, rv1, c1, ss1);
        }

        const int buf = iter & 1;
        ss0 = hlse::warp_reduce_sum(ss0);
        ss1 = hlse::warp_reduce_sum(ss1);
        if (lane == 0) {
            smem[buf][0][warp] = ss0;
            smem[buf][1][warp] = ss1;
        }
        __syncthreads();

        if (iter == 0 && tid == 0) {
            asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                         : "=l"(arrive_prev)
                         : "l"(lstate + 2), "l"(arrive_inc)
                         : "memory");
        }

        float block_ss0 = smem[buf][0][lane & 7];
        float block_ss1 = smem[buf][1][lane & 7];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_ss0 += __shfl_xor_sync(0xffffffffu, block_ss0, offset);
            block_ss1 += __shfl_xor_sync(0xffffffffu, block_ss1, offset);
        }
        const float inv_rms0 = rsqrtf(block_ss0 * inv_hidden + eps);
        const float inv_rms1 = rsqrtf(block_ss1 * inv_hidden + eps);

        if (active0) {
            uint4 ov0;
            ov0.x = norm_scale_bf16x2(c0[0], c0[1], wv.x, inv_rms0, centred);
            ov0.y = norm_scale_bf16x2(c0[2], c0[3], wv.y, inv_rms0, centred);
            ov0.z = norm_scale_bf16x2(c0[4], c0[5], wv.z, inv_rms0, centred);
            ov0.w = norm_scale_bf16x2(c0[6], c0[7], wv.w, inv_rms0, centred);
            out_u4[idx0] = ov0;
        }
        if (active1) {
            uint4 ov1;
            ov1.x = norm_scale_bf16x2(c1[0], c1[1], wv.x, inv_rms1, centred);
            ov1.y = norm_scale_bf16x2(c1[2], c1[3], wv.y, inv_rms1, centred);
            ov1.z = norm_scale_bf16x2(c1[4], c1[5], wv.z, inv_rms1, centred);
            ov1.w = norm_scale_bf16x2(c1[6], c1[7], wv.w, inv_rms1, centred);
            out_u4[idx1] = ov1;
        }

        if ((iter & 1) == 1 && (r + 2 * static_cast<int64_t>(gridDim.x)) < rows) {
            __syncthreads();
        }
    }

    if (iter == 0) {
        __syncthreads();
        if (tid == 0) {
            asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                         : "=l"(arrive_prev)
                         : "l"(lstate + 2), "l"(arrive_inc)
                         : "memory");
        }
    }
    if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
    }

#if __CUDA_ARCH__ >= 900
    // Larger grids release the dependents only at exit (see the release after the wait).
    if (gridDim.x > 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

// Fused 1-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`bytes <= 2 MiB`,
// `hidden <= 2048`, `hidden % 8 == 0`):
//   x        = AllReduce_Sum(src_ptr)
//   c        = float(x) + float(residual)
//   residual = bf16_rn(c)
//   out      = bf16_rn(c * rsqrt(mean(c^2) + eps) * (centred ? 1 + weight : weight))
//
// Dedicated low-register narrow kernel (`float c[8]` only, 256 threads/CTA) so each CTA uses
// ~10K registers/SM (~15% of the SM register file), preserving full Blackwell PDL overlap with
// adjacent `o_proj`/`down_proj` and `qkv_proj`/`gate_up_proj` GEMMs across BS=1..128.
// Launched with `gridDim.x` the entry's CTA count, as every kernel of the module.
extern "C" __global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_oneshot_narrow_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool active = tid < row_u4;

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    // Prefetch the norm weight while the upstream GEMM drains.
    const uint4 wv = active ? w_u4[tid] : make_uint4(0, 0, 0, 0);

    // Before `griddepcontrol.wait` this grid reads only the norm weight (a model parameter) and
    // writes nothing: `src`, the residual stream and the module's sequence state are written
    // within the step and become visible only after the wait, and every output may still
    // be in use by a predecessor until then.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Load the local sequence counter and this CTA's first residual vector together.
    const uint64_t seq = state_ptr[0] + 1ULL;
    const bool prefetch_res0 = active && (src_ptr != residual_ptr) && (bid < rows);
    const uint4 rv0 = prefetch_res0
                          ? res_u4[static_cast<int64_t>(bid) * row_u4 + tid]
                          : make_uint4(0, 0, 0, 0);

    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    // Stage local partial buffer into this call's ping-pong unicast window.
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;
    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        arrive_inc,
        seq * static_cast<uint64_t>(arrival_stride),
        seq * static_cast<uint64_t>(nranks));

    uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);

    __shared__ float smem[2][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    // Pipeline 2 rows per iteration when a CTA owns multiple rows (e.g. BS=64/128): both
    // `multimem.ld_reduce` requests fly over NVSwitch simultaneously and share one barrier,
    // halving serial NVSwitch round-trips and `__syncthreads()` count.
    int64_t r = bid;
    for (; r + gridDim.x < rows; r += 2 * gridDim.x) {
        const int64_t r0 = r;
        const int64_t r1 = r + gridDim.x;
        const int64_t base0 = r0 * row_u4;
        const int64_t base1 = r1 * row_u4;
        float c0_arr[8];
        float c1_arr[8];
        float ss0 = 0.0f;
        float ss1 = 0.0f;

        if (active) {
            const int64_t idx0 = base0 + tid;
            const int64_t idx1 = base1 + tid;
            uint32_t a0, b0, c0, d0;
            uint32_t a1, b1, c1, d1;
            asm volatile(
                "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                : "l"(mc_u32 + idx0 * 4));
            asm volatile(
                "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                : "l"(mc_u32 + idx1 * 4));
            const uint4 rv_0 = (r0 == bid && prefetch_res0) ? rv0 : res_u4[idx0];
            const uint4 rv_1 = res_u4[idx1];

            uint4 new_r0;
            new_r0.x = add_bf16x2_to_f32_and_pack(a0, rv_0.x, c0_arr[0], c0_arr[1], ss0);
            new_r0.y = add_bf16x2_to_f32_and_pack(b0, rv_0.y, c0_arr[2], c0_arr[3], ss0);
            new_r0.z = add_bf16x2_to_f32_and_pack(c0, rv_0.z, c0_arr[4], c0_arr[5], ss0);
            new_r0.w = add_bf16x2_to_f32_and_pack(d0, rv_0.w, c0_arr[6], c0_arr[7], ss0);
            res_u4[idx0] = new_r0;

            uint4 new_r1;
            new_r1.x = add_bf16x2_to_f32_and_pack(a1, rv_1.x, c1_arr[0], c1_arr[1], ss1);
            new_r1.y = add_bf16x2_to_f32_and_pack(b1, rv_1.y, c1_arr[2], c1_arr[3], ss1);
            new_r1.z = add_bf16x2_to_f32_and_pack(c1, rv_1.z, c1_arr[4], c1_arr[5], ss1);
            new_r1.w = add_bf16x2_to_f32_and_pack(d1, rv_1.w, c1_arr[6], c1_arr[7], ss1);
            res_u4[idx1] = new_r1;
        }

        ss0 = hlse::warp_reduce_sum(ss0);
        ss1 = hlse::warp_reduce_sum(ss1);
        if (lane == 0) {
            smem[0][warp] = ss0;
            smem[1][warp] = ss1;
        }
        __syncthreads();

        // Every warp reduces the 8 warp sums locally via 3 shuffles, eliminating a 2nd CTA barrier.
        float block_ss0 = smem[0][lane & 7];
        float block_ss1 = smem[1][lane & 7];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_ss0 += __shfl_xor_sync(0xffffffffu, block_ss0, offset);
            block_ss1 += __shfl_xor_sync(0xffffffffu, block_ss1, offset);
        }
        const float inv_rms0 = rsqrtf(block_ss0 * inv_hidden + eps);
        const float inv_rms1 = rsqrtf(block_ss1 * inv_hidden + eps);

        if (active) {
            uint4 ov0;
            ov0.x = norm_scale_bf16x2(c0_arr[0], c0_arr[1], wv.x, inv_rms0, centred);
            ov0.y = norm_scale_bf16x2(c0_arr[2], c0_arr[3], wv.y, inv_rms0, centred);
            ov0.z = norm_scale_bf16x2(c0_arr[4], c0_arr[5], wv.z, inv_rms0, centred);
            ov0.w = norm_scale_bf16x2(c0_arr[6], c0_arr[7], wv.w, inv_rms0, centred);
            out_u4[base0 + tid] = ov0;

            uint4 ov1;
            ov1.x = norm_scale_bf16x2(c1_arr[0], c1_arr[1], wv.x, inv_rms1, centred);
            ov1.y = norm_scale_bf16x2(c1_arr[2], c1_arr[3], wv.y, inv_rms1, centred);
            ov1.z = norm_scale_bf16x2(c1_arr[4], c1_arr[5], wv.z, inv_rms1, centred);
            ov1.w = norm_scale_bf16x2(c1_arr[6], c1_arr[7], wv.w, inv_rms1, centred);
            out_u4[base1 + tid] = ov1;
        }
        if (r + 2 * gridDim.x < rows) {
            __syncthreads();
        }
    }

    if (r < rows) {
        float c[8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        if (active) {
            const int64_t idx = row_base + tid;
            uint32_t a0, b0, c0, d0;
            asm volatile(
                "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                : "l"(mc_u32 + idx * 4));
            const uint4 rv = (r == bid && prefetch_res0) ? rv0 : res_u4[idx];
            uint4 new_r;
            new_r.x = add_bf16x2_to_f32_and_pack(a0, rv.x, c[0], c[1], ss);
            new_r.y = add_bf16x2_to_f32_and_pack(b0, rv.y, c[2], c[3], ss);
            new_r.z = add_bf16x2_to_f32_and_pack(c0, rv.z, c[4], c[5], ss);
            new_r.w = add_bf16x2_to_f32_and_pack(d0, rv.w, c[6], c[7], ss);
            res_u4[idx] = new_r;
        }

        ss = hlse::warp_reduce_sum(ss);
        if (lane == 0) {
            smem[0][warp] = ss;
        }
        __syncthreads();

        float block_ss = smem[0][lane & 7];
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
        }
        const float inv_rms = rsqrtf(block_ss * inv_hidden + eps);

        if (active) {
            uint4 ov;
            ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
            ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
            ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
            ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
            out_u4[row_base + tid] = ov;
        }
    }
}

// General wide 1-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`bytes <= 2 MiB`,
// `2048 < hidden <= 8192`, `hidden % 8 == 0`).
extern "C" __global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_oneshot_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    // Before `griddepcontrol.wait` this grid reads and writes nothing: `src`, the residual stream
    // and the module's sequence state are written within the step and become visible only after
    // the wait, and every output may still be in use by a predecessor until then.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;
    void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
    void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;
    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        arrive_inc,
        seq * static_cast<uint64_t>(arrival_stride),
        seq * static_cast<uint64_t>(nranks));

    uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    for (int64_t r = bid; r < rows; r += gridDim.x) {
        float c[4][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                uint32_t a0, b0, c0, d0;
                asm volatile(
                    "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                    : "l"(mc_u32 + idx * 4));
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(a0, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(b0, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(c0, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(d0, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = hlse::warp_reduce_sum(ss);
        if (lane == 0) {
            smem[warp] = ss;
        }
        __syncthreads();

        if (warp == 0) {
            float block_ss = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(block_ss * inv_hidden + eps);
            }
        }
        __syncthreads();
        const float inv_rms = smem[0];
        if (r + gridDim.x < rows) {
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }
}

// Fused 2-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`2 MiB < bytes <= 24 MiB`,
// `hidden <= 2048`, `hidden % 8 == 0`): dedicated warp-per-row prefill kernel (8 warps/CTA =
// 1,024 independent warps, zero CTA barriers during normalization, ~22K regs/SM).
extern "C" __global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_twoshot_warp_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    // Before `griddepcontrol.wait` this grid reads and writes nothing: `src`, the residual stream
    // and the module's sequence state are written within the step and become visible only after
    // the wait, and every output may still be in use by a predecessor until then.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        1ULL,
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int64_t r_base = (rank * n_u4) / nranks;
    const int64_t r_end = ((rank + 1) * n_u4) / nranks;
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    v = r_base + static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < r_end; v += 2 * stride) {
        uint32_t* p0 = m + v * 4;
        uint32_t* p1 = m + (v + stride) * 4;
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(p1));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
    }
    if (v < r_end) {
        uint32_t* p0 = m + v * 4;
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    }

    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        nullptr,
        0,
        1ULL,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const int num_warps = gridDim.x * 8;
    const int warp_id = bid * 8 + warp;

    for (int64_t r = warp_id; r < rows; r += num_warps) {
        float c[8][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int col = lane + k * 32;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                const uint4 xv = u4[idx];
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = hlse::warp_reduce_sum(ss);
        const float inv_rms = rsqrtf(ss * inv_hidden + eps);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int col = lane + k * 32;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }
}

// General wide 2-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm (`2 MiB < bytes <= 24 MiB`,
// `2048 < hidden <= 8192`, chunked by whole rows by the caller when payloads exceed 24 MiB).
extern "C" __global__ void __launch_bounds__(256) hlse_ar_add_rms_norm_twoshot_bf16(
    const void* src_ptr,
    void* __restrict__ residual_ptr,
    const void* __restrict__ weight_ptr,
    void* __restrict__ out_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int row_u4 = static_cast<int>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);

    // Before `griddepcontrol.wait` this grid reads and writes nothing: `src`, the residual stream
    // and the module's sequence state are written within the step and become visible only after
    // the wait, and every output may still be in use by a predecessor until then.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    const uint64_t seq = state_ptr[0] + 1ULL;

    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    int64_t v = static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < n_u4; v += 2 * stride) {
        uint4 x0 = s4[v];
        uint4 x1 = s4[v + stride];
        u4[v] = x0;
        u4[v + stride] = x1;
    }
    if (v < n_u4) {
        u4[v] = s4[v];
    }

    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        1ULL,
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

    const int64_t r_base = (rank * n_u4) / nranks;
    const int64_t r_end = ((rank + 1) * n_u4) / nranks;
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    v = r_base + static_cast<int64_t>(bid) * 256 + tid;
    for (; v + stride < r_end; v += 2 * stride) {
        uint32_t* p0 = m + v * 4;
        uint32_t* p1 = m + (v + stride) * 4;
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(p1));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
    }
    if (v < r_end) {
        uint32_t* p0 = m + v * 4;
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    }

    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        nullptr,
        0,
        1ULL,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    for (int64_t r = bid; r < rows; r += gridDim.x) {
        float c[4][8];
        float ss = 0.0f;
        const int64_t row_base = r * row_u4;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const int64_t idx = row_base + col;
                const uint4 xv = u4[idx];
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[k][0], c[k][1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[k][2], c[k][3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[k][4], c[k][5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[k][6], c[k][7], ss);
                res_u4[idx] = new_r;
            }
        }

        ss = hlse::warp_reduce_sum(ss);
        if (lane == 0) {
            smem[warp] = ss;
        }
        __syncthreads();

        if (warp == 0) {
            float block_ss = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                block_ss += __shfl_xor_sync(0xffffffffu, block_ss, offset);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(block_ss * inv_hidden + eps);
            }
        }
        __syncthreads();
        const float inv_rms = smem[0];
        if (r + gridDim.x < rows) {
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = tid + k * 256;
            if (col < row_u4) {
                const uint4 wv = w_u4[col];
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[k][0], c[k][1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[k][2], c[k][3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[k][4], c[k][5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[k][6], c[k][7], wv.w, inv_rms, centred);
                out_u4[row_base + col] = ov;
            }
        }
    }
}

// Wide (`2048 < hidden <= 8192`) 1024-thread helpers for Ergo-DSpark and other wide-hidden models.
// All narrow (`hidden <= 2048`) kernels above remain unchanged.
namespace {

constexpr int kWideThreads = 1024;
constexpr int kWideWarps = kWideThreads / 32;  // 32 warps (1 CTA/SM)

__device__ __forceinline__ float block_reduce_sum_w32(float val, float* slot, int warp, int lane) {
    const float w = hlse::warp_reduce_sum(val);
    if (lane == 0) {
        slot[warp] = w;
    }
    __syncthreads();
    float total = slot[lane];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    return total;
}

// Clears all `NRanks` local receive lanes (remote peers plus own rank's loopback lane) of
// `(seq + 2) % 3` back to `-0.0bf16` for the wide 1024-thread Lamport kernel.
template <int NRanks>
__device__ __forceinline__ void clear_lamport_lanes_w32(
    uint4* uc_clear,
    int64_t kLaneU4,
    int64_t clear_n_u4,
    int32_t bid,
    int32_t tid,
    int32_t grid_x) {
    const int64_t cstride = static_cast<int64_t>(grid_x) * kWideThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t nz64 = 0x8000800080008000ULL;
    const int64_t clear_n_u8 = clear_n_u4 >> 1;
    for (int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid; v < clear_n_u8; v += cstride) {
        #pragma unroll 1
        for (int r = 0; r < NRanks; ++r) {
            uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + (v << 1);
            asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                         :: "l"(p), "l"(nz64)
                         : "memory");
        }
    }
    if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
        const uint32_t nz = 0x80008000u;
        const int64_t last = clear_n_u4 - 1;
        #pragma unroll 1
        for (int r = 0; r < NRanks; ++r) {
            uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + last;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                         :: "l"(p), "r"(nz)
                         : "memory");
        }
    }
#else
    const uint32_t nz = 0x80008000u;
    for (int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid; v < clear_n_u4; v += cstride) {
        #pragma unroll
        for (int r = 0; r < NRanks; ++r) {
            uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                         :: "l"(p), "r"(nz)
                         : "memory");
        }
    }
#endif
}

// Zero-barrier 3-ring Multimem Lamport BF16 All-Reduce + AddRmsNorm for wide hidden
// (`2048 < hidden <= 8192`, `rows <= grid`, `NRanks * bytes <= 8 MiB`).
// 1024 threads/CTA (1 uint4/thread, 0 dynamic SMEM -> full PDL co-residency, 0 spills).
template <int NRanks>
__global__ void __launch_bounds__(kWideThreads, 1) hlse_ar_add_rms_norm_lamport_wide_bf16(
    const void* src_ptr,
    void* residual_ptr,
    const void* __restrict__ weight_ptr,
    void* out_ptr,
    void* uc_lamport_base,
    void* mc_lamport_base,
    uint64_t* mc_init_flag,
    uint64_t* uc_init_flag,
    uint64_t* lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t arrival_stride,
    int32_t skip_publish) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    constexpr int64_t kSlotBytes = 8LL * 1024LL * 1024LL;
    constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool active = (bid < rows) && (tid < row_u4);
    const int64_t idx = static_cast<int64_t>(bid) * row_u4 + tid;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4 wv = active ? ld_const_u4_volatile(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);

    pdl_wait_pin_u4(wv, weight_ptr);
#if __CUDA_ARCH__ >= 900
    // A grid that leaves most SMs idle (`gridDim.x <= 64`) releases the dependents as soon as
    // its own wait returns, so they land on idle SMs and load their weights while it runs; their
    // wait still orders every read of what it writes. Larger grids release at exit so the
    // dependents do not contend for SMs with this grid's polling.
    if (gridDim.x <= 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                   : 1ULL;

    uint64_t init_done, seq;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
                 : "=l"(init_done), "=l"(seq)
                 : "l"(lstate + 0));
    const bool has_src = (src_ptr != nullptr);
    const bool pre_published = (skip_publish != 0) && (init_done != 0ULL || !has_src);
    if (init_done == 0ULL) {
        const int64_t fill_u4 = (3LL * kSlotBytes) >> 4;
        const int64_t fstride = static_cast<int64_t>(gridDim.x) * kWideThreads;
        const uint32_t nz = 0x80008000u;
        uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
        for (int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid; v < fill_u4; v += fstride) {
            uint4* p = base4 + v;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "r"(nz), "r"(nz), "r"(nz), "r"(nz)
                         : "memory");
        }
        gpu_mc_barrier(
            lstate + 3,
            lstate + 4,
            mc_init_flag,
            uc_init_flag,
            lstate + 0,
            1ULL,
            arrive_inc,
            static_cast<uint64_t>(arrival_stride),
            static_cast<uint64_t>(NRanks));
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
    }

    const int slot = static_cast<int>(seq % 3ULL);
    const int clear_slot = (slot == 0) ? 2 : (slot - 1);
    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
    uint4* uc_clear = reinterpret_cast<uint4*>(
        static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);

    uint4 x_self_raw = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        if (!pre_published) {
            x_self_raw = src_u4[idx];
            const uint4 x_send = scrub_neg_zero_u4(x_self_raw);
            uint4* dst_mc = mc_slot + rank * kLaneU4 + idx;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst_mc), "r"(x_send.x), "r"(x_send.y), "r"(x_send.z), "r"(x_send.w)
                         : "memory");
        } else if (has_src) {
            x_self_raw = src_u4[idx];
        } else {
            x_self_raw = poll_self_lamport_u4(uc_slot + rank * kLaneU4 + idx);
        }
    }

    // Overlap residual read and prior-ring 256-bit clears with NVSwitch flight.
    const bool distinct_res = (!has_src) || (src_ptr != residual_ptr);
    const uint4 rv = (active && distinct_res) ? res_u4[idx] : x_self_raw;

    uint64_t clear_n_u4_raw;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    const int32_t rank32 = static_cast<int32_t>(rank);
    if (clear_n_u4 > 0) {
        clear_lamport_lanes_w32<NRanks>(
            uc_clear, kLaneU4, clear_n_u4, bid, tid, static_cast<int32_t>(gridDim.x));
    }

    float c[8];
    float ss = 0.0f;
    if (active) {
        // Canonical `0..NRanks-1` FP32 reduction order: eliminates NVSwitch packet arrival-order
        // non-determinism across runs and across ranks while preserving concurrent peer-lane MLP
        // and keeping live peer registers <= 16 (0 spills at 1024 threads/CTA, NRanks <= 8).
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i] = 0.0f;
        }
        constexpr int kWave = (NRanks <= 4) ? NRanks : 4;
        #pragma unroll 1
        for (int base = 0; base < NRanks; base += kWave) {
            uint4 grp[kWave];
            uint32_t pending = 0u;
            #pragma unroll
            for (int j = 0; j < kWave; ++j) {
                const int r = base + j;
                if (r == rank32) {
                    grp[j] = x_self_raw;
                } else {
                    const uint4* p = uc_slot + static_cast<int64_t>(r) * kLaneU4 + idx;
                    uint32_t a, b, c0, d;
                    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a), "=r"(b), "=r"(c0), "=r"(d)
                                 : "l"(p));
                    grp[j] = make_uint4(a, b, c0, d);
                    if (has_neg_zero_u4(grp[j])) {
                        pending |= (1u << j);
                    }
                }
            }
            while (pending != 0u) {
                #pragma unroll
                for (int j = 0; j < kWave; ++j) {
                    if ((pending & (1u << j)) != 0u) {
                        const int r = base + j;
                        const uint4* p = uc_slot + static_cast<int64_t>(r) * kLaneU4 + idx;
                        uint32_t a, b, c0, d;
                        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a), "=r"(b), "=r"(c0), "=r"(d)
                                     : "l"(p));
                        grp[j] = make_uint4(a, b, c0, d);
                    }
                }
                #pragma unroll
                for (int j = 0; j < kWave; ++j) {
                    if (((pending & (1u << j)) != 0u) && !has_neg_zero_u4(grp[j])) {
                        pending &= ~(1u << j);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < kWave; ++j) {
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&grp[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 pf = __bfloat1622float2(p2[i]);
                    c[2 * i + 0] += pf.x;
                    c[2 * i + 1] += pf.y;
                }
            }
        }
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
        uint4 new_r;
        __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(r2[i]);
            c[2 * i + 0] += rf.x;
            c[2 * i + 1] += rf.y;
            ss = fmaf(c[2 * i + 0], c[2 * i + 0], ss);
            ss = fmaf(c[2 * i + 1], c[2 * i + 1], ss);
            nr2[i] = __floats2bfloat162_rn(c[2 * i + 0], c[2 * i + 1]);
        }
        res_u4[idx] = new_r;
    }

    __shared__ float s_warp[kWideWarps];
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const float inv_rms = rsqrtf(
        block_reduce_sum_w32(ss, s_warp, tid >> 5, tid & 31) * inv_hidden + eps);

    uint64_t arrive_prev = 0ULL;
    if (tid == 0) {
        asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                     : "=l"(arrive_prev)
                     : "l"(lstate + 2), "l"(arrive_inc)
                     : "memory");
    }
    if (active) {
        uint4 ov;
        ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
        ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
        ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
        ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
        out_u4[idx] = ov;
    }
    if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :: "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
    }

#if __CUDA_ARCH__ >= 900
    // Larger grids release the dependents only at exit (see the release after the wait).
    if (gridDim.x > 64u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void gpu_mc_barrier_subset_w32(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    int32_t act,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
    if (static_cast<int32_t>(blockIdx.x) < act) {
        gpu_mc_barrier(
            local_arrive, gpu_done, mc_flag, local_flag, nullptr, 0ULL,
            arrive_inc, target_arrive, target_flag);
    } else {
        if (threadIdx.x == 0) {
            uint64_t d = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                             : "=l"(d)
                             : "l"(gpu_done)
                             : "memory");
            } while (d < target_flag);
            uint64_t v = 0;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(v)
                         : "l"(local_flag)
                         : "memory");
            if (v == 0xffffffffffffffffULL) {
                *gpu_done = v;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void twoshot_reduce_broadcast_w32(
    uint32_t* m,
    int64_t r_base,
    int64_t r_end,
    int32_t bid,
    int32_t tid,
    int32_t act) {
    if (bid >= act) {
        return;
    }
    const int64_t stride = static_cast<int64_t>(act) * kWideThreads;
    for (int64_t v = r_base + static_cast<int64_t>(bid) * kWideThreads + tid; v < r_end; v += stride) {
        uint32_t* p0 = m + v * 4;
        uint32_t a0, b0, c0, d0;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(p0));
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :: "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    }
}

// Wide (`2048 < hidden <= 8192`) 2-shot NVSwitch `multimem` BF16 All-Reduce + AddRmsNorm.
// Uses 1024 threads/CTA (1 uint4/thread, 0 dynamic SMEM -> full PDL co-residency, 0 spills),
// Step 1 staging of `src_ptr` into `uc_buf` + Barrier 1, wave-balanced coalesced Step 2 over
// `act <= 48` active CTAs, `act`-subset Barrier 2, and single-barrier 32-warp shuffle RMSNorm.
// Preserves `gridDim.x = ctas()` (`arrival_stride = 128`) compatibility with persisted `state2`
// across zero-restart `effect generation` hot-updates.
__global__ void __launch_bounds__(kWideThreads, 1) hlse_ar_add_rms_norm_twoshot_wide_bf16(
    const void* src_ptr,
    void* residual_ptr,
    const void* __restrict__ weight_ptr,
    void* out_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t r_base,
    int64_t r_end,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t act) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
    const int64_t n_u4 = rows * static_cast<int64_t>(row_u4);
    const bool valid_col = tid < row_u4;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    if (bid < 8 && valid_col && (tid & 7) == 0) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w_u4 + tid));
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const uint64_t seq = state_ptr[0] + 1ULL;

    // Step 1 + Barrier 1: stage `src_ptr` into this rank's unicast window `uc_buf`.
    const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
    uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
    const uint64_t target_arr1 = (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x);
    const uint64_t target_flag1 = (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kWideThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if ((((reinterpret_cast<uintptr_t>(s4) | reinterpret_cast<uintptr_t>(u4)) & 31u) == 0u) &&
        ((n_u4 & 1LL) == 0LL)) {
        const int64_t n_u8 = n_u4 >> 1;
        int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid;
        for (; v + stride < n_u8; v += 2 * stride) {
            uint64_t a0, b0, c0, d0, a1, b1, c1, d1;
            asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                         : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                         : "l"(s4 + (v << 1)));
            asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                         : "=l"(a1), "=l"(b1), "=l"(c1), "=l"(d1)
                         : "l"(s4 + ((v + stride) << 1)));
            asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                         :: "l"(u4 + (v << 1)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                         : "memory");
            asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                         :: "l"(u4 + ((v + stride) << 1)), "l"(a1), "l"(b1), "l"(c1), "l"(d1)
                         : "memory");
        }
        for (; v < n_u8; v += stride) {
            uint64_t a0, b0, c0, d0;
            asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                         : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                         : "l"(s4 + (v << 1)));
            asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                         :: "l"(u4 + (v << 1)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                         : "memory");
        }
    } else
#endif
    {
        int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid;
        for (; v + stride < n_u4; v += 2 * stride) {
            uint4 x0 = s4[v];
            uint4 x1 = s4[v + stride];
            u4[v] = x0;
            u4[v + stride] = x1;
        }
        for (; v < n_u4; v += stride) {
            u4[v] = s4[v];
        }
    }
    gpu_mc_barrier(
        state_ptr + 16, state_ptr + 8, mc_flag, local_flag, nullptr, 0ULL,
        1ULL, target_arr1, target_flag1);

    // Step 2: Wave-balanced coalesced NVSwitch scatter-reduce + broadcast over `[r_base, r_end)`.
    twoshot_reduce_broadcast_w32(reinterpret_cast<uint32_t*>(mc_buf), r_base, r_end, bid, tid, act);

    // Barrier 2: Only CTAs `0..act-1` arrive; all CTAs release on `gpu_done`.
    const uint64_t arrive_inc2 =
        (bid == 0) ? (static_cast<uint64_t>(static_cast<int32_t>(gridDim.x) - act) + 1ULL) : 1ULL;
    gpu_mc_barrier_subset_w32(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        act,
        arrive_inc2,
        (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
        (seq * 2ULL) * static_cast<uint64_t>(nranks));

    // Step 3: 1 uint4/thread Add + RMSNorm with register-resident `wv` and 1-barrier shuffle sum.
    if (bid < rows) {
        const uint4 wv = valid_col ? __ldg(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);
        uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
        uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);
        __shared__ float s_warp[kWideWarps];
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        const float inv_hidden = 1.0f / static_cast<float>(hidden);

        for (int64_t r = bid; r < rows; r += gridDim.x) {
            const int64_t idx = r * row_u4 + tid;
            float c[8];
            float ss = 0.0f;
            if (valid_col) {
                const uint4 xv = u4[idx];
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[0], c[1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[2], c[3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[4], c[5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[6], c[7], ss);
                res_u4[idx] = new_r;
            }
            const float inv_rms =
                rsqrtf(block_reduce_sum_w32(ss, s_warp, warp, lane) * inv_hidden + eps);
            if (valid_col) {
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
                out_u4[idx] = ov;
            }
            if (r + gridDim.x < rows) {
                __syncthreads();
            }
        }
    }

    // Advance `state_ptr[0] = seq` only after ALL `gridDim.x` CTAs have read `state_ptr[0]`
    // and passed Barrier 2. `state_ptr[24]` resets to 0 cleanly for hot-update compatibility.
    if (tid == 0) {
        uint64_t exit_prev;
        asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                     : "=l"(exit_prev)
                     : "l"(state_ptr + 24)
                     : "memory");
        if (exit_prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
            asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" :: "l"(state_ptr + 24) : "memory");
            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(state_ptr + 0), "l"(seq)
                         : "memory");
        }
    }
}

// 3-ring zero-barrier Peer-Unicast BT Two-Shot (`Fill::Bits16(0x8000)`, 3 x 20 MiB = 60 MiB):
// eliminates both global NVSwitch barriers of two-shot for all power-of-2 rank counts (2, 4, 8)
// up to 10 MiB/call (covering Ergo DSpark BS=16/32/64 wide H=8192, Flash-Next H=4096, and large
// narrow H<=2048 payloads).
constexpr int64_t kArnBtMiB = 1024LL * 1024LL;
constexpr int64_t kArnBtInBytes = 10LL * kArnBtMiB;
constexpr int64_t kArnBtOutBytes = 10LL * kArnBtMiB;
constexpr int64_t kArnBtSlotBytes = kArnBtInBytes + kArnBtOutBytes;  // 20 MiB
constexpr int64_t kArnBtAckBytes = 1024LL;
constexpr int64_t kArnBtPayloadBytes = kArnBtSlotBytes - kArnBtAckBytes;
constexpr int64_t kArnBtOutOffsetU4 = kArnBtInBytes >> 4;
constexpr int64_t kArnBtRegionBytes = 3LL * kArnBtSlotBytes;          // 60 MiB
constexpr int64_t kArnBtLocalBytes = 256;
constexpr uint32_t kArnNegZero2 = 0x80008000u;

__device__ __forceinline__ uint4 arn_ld_global_cs_u4(const uint4* p) {
    uint32_t a, b, c, d;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    return make_uint4(a, b, c, d);
}

__device__ __forceinline__ uint4 arn_ld_relaxed_sys_u4(const uint4* p) {
    uint32_t a, b, c, d;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    return make_uint4(a, b, c, d);
}

__device__ __forceinline__ void arn_st_relaxed_sys_u4(uint4* p, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void arn_st_relaxed_gpu_nz_u4(uint4* p) {
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                 :: "l"(p), "r"(kArnNegZero2)
                 : "memory");
}

__device__ __forceinline__ void arn_multimem_st_u4(uint4* p, uint4 v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint64_t arn_scrub_neg_zero_u64(uint64_t q) {
    const uint32_t lo = scrub_neg_zero_bf16x2(static_cast<uint32_t>(q));
    const uint32_t hi = scrub_neg_zero_bf16x2(static_cast<uint32_t>(q >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ void arn_push_256b_scrubbed(const uint4* src, uint4* dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t q0, q1, q2, q3;
    asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
                 : "l"(src));
    q0 = arn_scrub_neg_zero_u64(q0);
    q1 = arn_scrub_neg_zero_u64(q1);
    q2 = arn_scrub_neg_zero_u64(q2);
    q3 = arn_scrub_neg_zero_u64(q3);
    asm volatile("st.relaxed.sys.global.v4.u64 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
                 : "memory");
#else
    arn_st_relaxed_sys_u4(dst, scrub_neg_zero_u4(arn_ld_global_cs_u4(src)));
    arn_st_relaxed_sys_u4(dst + 1, scrub_neg_zero_u4(arn_ld_global_cs_u4(src + 1)));
#endif
}

__device__ __forceinline__ void arn_add_bf16x8_to_f32(uint4 packed, float acc[8]) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p2[i]);
        acc[2 * i + 0] += f.x;
        acc[2 * i + 1] += f.y;
    }
}

__device__ __forceinline__ uint4 arn_pack_bf16x8(const float in[8]) {
    uint4 packed;
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return packed;
}

template <int NRanks>
__device__ __forceinline__ uint4 arn_bt_poll_reduce_canonical(
    uint4 x_self,
    const uint4* uc_slot,
    int32_t rank,
    int64_t lane_u4,
    int64_t row_col_off) {
    if constexpr (NRanks <= 4) {
        uint4 peers[NRanks - 1];
        uint32_t pending = 0u;
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
            const int pr = (rank + 1 + i) & (NRanks - 1);
            peers[i] = arn_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + row_col_off);
            if (has_neg_zero_u4(peers[i])) {
                pending |= (1u << i);
            }
        }
        while (pending != 0u) {
#pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if (pending & (1u << i)) {
                    const int pr = (rank + 1 + i) & (NRanks - 1);
                    peers[i] = arn_ld_relaxed_sys_u4(
                        uc_slot + static_cast<int64_t>(pr) * lane_u4 + row_col_off);
                }
            }
#pragma unroll
            for (int i = 0; i < NRanks - 1; ++i) {
                if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
                    pending &= ~(1u << i);
                }
            }
        }
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < NRanks; ++r) {
            uint4 v = x_self;
            if (r != rank) {
                const int idx = (r - rank - 1) & (NRanks - 1);
#pragma unroll
                for (int i = 0; i < NRanks - 1; ++i) {
                    if (i == idx) {
                        v = peers[i];
                    }
                }
            }
            arn_add_bf16x8_to_f32(v, acc);
        }
        return scrub_neg_zero_u4(arn_pack_bf16x8(acc));
    } else {
        uint32_t pending = (1u << (NRanks - 1)) - 1u;
        while (pending != 0u) {
#pragma unroll 1
            for (int i = 0; i < NRanks - 1; ++i) {
                if (pending & (1u << i)) {
                    const int pr = (rank + 1 + i) & (NRanks - 1);
                    const uint4 v = arn_ld_relaxed_sys_u4(
                        uc_slot + static_cast<int64_t>(pr) * lane_u4 + row_col_off);
                    if (!has_neg_zero_u4(v)) {
                        pending &= ~(1u << i);
                    }
                }
            }
        }
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int r = 0; r < NRanks; ++r) {
            const uint4 v = (r == rank)
                                ? x_self
                                : arn_ld_relaxed_sys_u4(
                                      uc_slot + static_cast<int64_t>(r) * lane_u4 + row_col_off);
            arn_add_bf16x8_to_f32(v, acc);
        }
        return scrub_neg_zero_u4(arn_pack_bf16x8(acc));
    }
}

template <int kWarps>
__device__ __forceinline__ float arn_block_reduce_sum(float val, float* slot, int warp, int lane) {
    const float w = hlse::warp_reduce_sum(val);
    if (lane == 0) {
        slot[warp] = w;
    }
    __syncthreads();
    float total = slot[lane & (kWarps - 1)];
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    return total;
}

template <int NRanks, int kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads, 1) hlse_ar_add_rms_norm_bt_twoshot_bf16(
    const void* src_ptr,
    void* residual_ptr,
    const void* __restrict__ weight_ptr,
    void* out_ptr,
    void* bt_unicast,
    void* bt_multicast,
    void* bt_peers,
    uint64_t* bt_lstate,
    int64_t bt_region_bytes,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t centred,
    int32_t split_shift,
    int32_t chunk_shift) {
    // The norm weight, a model parameter: read before the dependency wait.
    HLSE_PDL_CONSTANT(weight_ptr);
    constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
    constexpr int64_t kBtInLaneU4 = (kArnBtInBytes / NRanks) >> 4;
    constexpr int kWarps = kBlockThreads / 32;
    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
    const int64_t owned_rows = (rows + NRanks - 1) >> kRankShift;
    const int32_t split_x = 1 << split_shift;
    const int32_t chunk_u4 = 1 << chunk_shift;
    const int32_t rank32 = static_cast<int32_t>(rank);
    const bool valid_col = tid < row_u4;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr);
    if (valid_col && (tid & 7) == 0) {
        if (bid < 8) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(w_u4 + tid));
        }
        if (bid < rows) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_u4 + static_cast<int64_t>(bid) * row_u4 + tid));
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    uint64_t seq;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(bt_lstate + 0));
    const int slot = static_cast<int>(seq % 3ULL);
    const int clear_slot = (slot == 0) ? 2 : (slot - 1);
    const int64_t slot_off = static_cast<int64_t>(slot) * kArnBtSlotBytes;
    uint4* uc_slot = reinterpret_cast<uint4*>(static_cast<char*>(bt_unicast) + slot_off);
    uint4* mc_stage2 =
        reinterpret_cast<uint4*>(static_cast<char*>(bt_multicast) + slot_off) + kArnBtOutOffsetU4;
    uint4* uc_stage2 = uc_slot + kArnBtOutOffsetU4;
    char* peers_slot = static_cast<char*>(bt_peers) + slot_off;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_ptr);

    // Clear any deferred-clear slot left by a preceding `vocab_embedding` / `all_gather_rms_norm`
    // call on the shared ring (zero work when the prior call cleared inline).
    uint64_t clear_n_u4_raw;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(bt_lstate + 2 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
        char* uc_clear_bytes =
            static_cast<char*>(bt_unicast) + static_cast<int64_t>(clear_slot) * kArnBtSlotBytes;
        uint4* uc_clear = reinterpret_cast<uint4*>(uc_clear_bytes);
        const int64_t clear_stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
        const int64_t clear_v0 = static_cast<int64_t>(bid) * kBlockThreads + tid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        const uint64_t nz64 = 0x8000800080008000ULL;
        const int64_t clear_n_u8 = clear_n_u4 >> 1;
        for (int64_t v = clear_v0; v < clear_n_u8; v += clear_stride) {
            asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                         :: "l"(uc_clear + (v << 1)), "l"(nz64)
                         : "memory");
        }
        if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
            arn_st_relaxed_gpu_nz_u4(uc_clear + (clear_n_u4 - 1));
        }
#else
        for (int64_t v = clear_v0; v < clear_n_u4; v += clear_stride) {
            arn_st_relaxed_gpu_nz_u4(uc_clear + v);
        }
#endif
        if (bid == 0 && tid < NRanks) {
            uint4* clear_ack = reinterpret_cast<uint4*>(uc_clear_bytes + kArnBtPayloadBytes);
            arn_st_relaxed_gpu_nz_u4(clear_ack + tid);
        }
    }

    // Stage 1 + Stage 2: push-all-first 256-bit peer-unicast -> owner canonical reduce + multimem.st.
    {
        const int64_t bt_ctas = owned_rows << split_shift;
        const int32_t sx = bid & (split_x - 1);
        const int32_t col_base = sx << chunk_shift;
        const int64_t lr_step = static_cast<int64_t>(gridDim.x) >> split_shift;
        const int64_t lr_start = static_cast<int64_t>(bid) >> split_shift;
        const bool aligned_32 =
            ((reinterpret_cast<uintptr_t>(src_u4) & 31u) == 0u) && ((row_u4 & 1) == 0);
        if (bid < bt_ctas) {
            if (aligned_32 && chunk_shift >= 1) {
                const int32_t chunk_u8_shift = chunk_shift - 1;
                const int32_t chunk_u8 = 1 << chunk_u8_shift;
                const int32_t total_pushes_u8 = (NRanks - 1) << chunk_u8_shift;
                for (int64_t lr = lr_start; lr < owned_rows; lr += lr_step) {
                    for (int idx = tid; idx < total_pushes_u8; idx += kBlockThreads) {
                        const int p_i = idx >> chunk_u8_shift;
                        const int col_u4 = col_base + ((idx & (chunk_u8 - 1)) << 1);
                        if (col_u4 + 1 < row_u4) {
                            const int pr = (rank32 + 1 + p_i) & (NRanks - 1);
                            const int64_t tok_p = (lr << kRankShift) | static_cast<int64_t>(pr);
                            if (tok_p < rows) {
                                const uint4* sp = src_u4 + tok_p * row_u4 + col_u4;
                                uint4* dst = reinterpret_cast<uint4*>(
                                                 peers_slot + static_cast<int64_t>(pr) * bt_region_bytes)
                                             + rank * kBtInLaneU4 + lr * row_u4 + col_u4;
                                arn_push_256b_scrubbed(sp, dst);
                            }
                        }
                    }
                }
            } else {
                const int32_t total_pushes = (NRanks - 1) << chunk_shift;
                for (int64_t lr = lr_start; lr < owned_rows; lr += lr_step) {
                    for (int idx = tid; idx < total_pushes; idx += kBlockThreads) {
                        const int p_i = idx >> chunk_shift;
                        const int col_u4 = col_base + (idx & (chunk_u4 - 1));
                        if (col_u4 < row_u4) {
                            const int pr = (rank32 + 1 + p_i) & (NRanks - 1);
                            const int64_t tok_p = (lr << kRankShift) | static_cast<int64_t>(pr);
                            if (tok_p < rows) {
                                const uint4 vp =
                                    scrub_neg_zero_u4(arn_ld_global_cs_u4(src_u4 + tok_p * row_u4 + col_u4));
                                uint4* dst = reinterpret_cast<uint4*>(
                                                 peers_slot + static_cast<int64_t>(pr) * bt_region_bytes)
                                             + rank * kBtInLaneU4 + lr * row_u4 + col_u4;
                                arn_st_relaxed_sys_u4(dst, vp);
                            }
                        }
                    }
                }
            }

            const int32_t col_u4 = col_base + tid;
            if (tid < chunk_u4 && col_u4 < row_u4) {
                for (int64_t lr = lr_start; lr < owned_rows; lr += lr_step) {
                    const int64_t tok_self = (lr << kRankShift) | rank;
                    if (tok_self < rows) {
                        const uint4 x_self =
                            scrub_neg_zero_u4(arn_ld_global_cs_u4(src_u4 + tok_self * row_u4 + col_u4));
                        const uint4 rf = arn_bt_poll_reduce_canonical<NRanks>(
                            x_self, uc_slot, rank32, kBtInLaneU4, lr * row_u4 + col_u4);
                        arn_multimem_st_u4(mc_stage2 + tok_self * row_u4 + col_u4, rf);
#pragma unroll
                        for (int i = 0; i < NRanks - 1; ++i) {
                            const int pr = (rank32 + 1 + i) & (NRanks - 1);
                            arn_st_relaxed_gpu_nz_u4(
                                uc_slot + static_cast<int64_t>(pr) * kBtInLaneU4 + lr * row_u4 + col_u4);
                        }
                    }
                }
            }
        }
    }

    // Stage 3: Zero-barrier Add + RMSNorm consuming Stage-2 rows as they arrive (with inline clears).
    if (bid < rows) {
        const uint4 wv = valid_col ? __ldg(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);
        uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);
        __shared__ float s_warp[kWarps];
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        const float inv_hidden = 1.0f / static_cast<float>(hidden);

        for (int64_t r = bid; r < rows; r += gridDim.x) {
            const int64_t idx = r * row_u4 + tid;
            float c[8];
            float ss = 0.0f;
            if (valid_col) {
                uint4* p2 = uc_stage2 + idx;
                uint4 xv = arn_ld_relaxed_sys_u4(p2);
                while (has_neg_zero_u4(xv)) {
                    xv = arn_ld_relaxed_sys_u4(p2);
                }
                arn_st_relaxed_gpu_nz_u4(p2);
                const uint4 rv = res_u4[idx];
                uint4 new_r;
                new_r.x = add_bf16x2_to_f32_and_pack(xv.x, rv.x, c[0], c[1], ss);
                new_r.y = add_bf16x2_to_f32_and_pack(xv.y, rv.y, c[2], c[3], ss);
                new_r.z = add_bf16x2_to_f32_and_pack(xv.z, rv.z, c[4], c[5], ss);
                new_r.w = add_bf16x2_to_f32_and_pack(xv.w, rv.w, c[6], c[7], ss);
                res_u4[idx] = new_r;
            }
            const float inv_rms =
                rsqrtf(arn_block_reduce_sum<kWarps>(ss, s_warp, warp, lane) * inv_hidden + eps);
            if (valid_col) {
                uint4 ov;
                ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
                ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
                ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
                ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
                out_u4[idx] = ov;
            }
            if (r + gridDim.x < rows) {
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        uint64_t prev;
        asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                     : "=l"(prev)
                     : "l"(bt_lstate + 1)
                     : "memory");
        if (prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
            asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" :: "l"(bt_lstate + 1) : "memory");
            asm volatile("st.relaxed.gpu.global.u64 [%0], 0;"
                         :: "l"(bt_lstate + 2 + clear_slot) : "memory");
            asm volatile("st.relaxed.gpu.global.u64 [%0], 0;"
                         :: "l"(bt_lstate + 2 + slot) : "memory");
            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                         :: "l"(bt_lstate + 0), "l"(seq + 1ULL)
                         : "memory");
        }
    }
}

}  // namespace

namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kSlotBytes = 2 * kMiB;
constexpr int64_t kTwoShotOffset = 2 * kSlotBytes;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr int64_t kLamportOffset = kTwoShotOffset + kTwoShotBytes;
constexpr int64_t kLamportSlotBytes = 8 * kMiB;
constexpr int64_t kFlagOffset = kLamportOffset + 3 * kLamportSlotBytes;
constexpr int64_t kTwoShotFlagOffset = 128;
constexpr int64_t kLamportInitFlagOffset = 256;
// The bytes of every rank's memory the layout takes (`ALL_REDUCE_ADD_RMS_NORM_BUFFER` in
// `core.rs`).
constexpr int64_t kRegionBytes = kFlagOffset + 384;
constexpr int64_t kStateBytes = 256;
constexpr int64_t kLamportLocalOffset = 2 * kStateBytes;
constexpr int64_t kLocalBytes = kLamportLocalOffset + kStateBytes;
constexpr unsigned kThreads = 256;
// The widest hidden width a CTA's 256 threads hold whole: 4 vectors of 8 BF16 elements each.
constexpr int64_t kMaxHidden = 8192;
// The width up to which the low-register kernels apply: one vector of 8 elements a thread.
constexpr int64_t kNarrowHidden = 2048;
// The most CTAs a launch takes, at most one a multiprocessor.
constexpr int kMaxCtas = 128;

int32_t refuse(hlse_all_reduce_add_rms_norm_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

hlse::SmCountCache& sm_cache() {
  static hlse::SmCountCache cache;
  return cache;
}

// The CTAs of a launch on the current device: its multiprocessors, at most `kMaxCtas`, so every
// CTA of the arrival barrier is resident at once. Read once per device.
int ctas() {
  const int multiprocessors = sm_cache().current();
  if (multiprocessors <= 0) {
    return 0;
  }
  return multiprocessors < kMaxCtas ? multiprocessors : kMaxCtas;
}

// Full device multiprocessor count (up to 256) for zero-barrier BT launches whose own `bt_local`
// state has no `kMaxCtas = 128` arrival-stride coupling.
int sms_count() {
  const int multiprocessors = sm_cache().current();
  if (multiprocessors <= 0) {
    return 0;
  }
  return multiprocessors < 256 ? multiprocessors : 256;
}

template <typename... Args>
cudaError_t launch_pdl_block(
    void (*kernel)(Args...), int grid, unsigned block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(block, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), int grid, cudaStream_t stream, Args... args) {
  return launch_pdl_block(kernel, grid, kThreads, stream, args...);
}

int32_t launch(hlse_all_reduce_add_rms_norm_call* call, cudaStream_t stream) {
  if (call->rows <= 0) {
    return 0;
  }
  if (call->hidden <= 0 || call->hidden > kMaxHidden || call->hidden % 8 != 0) {
    return refuse(call, "all_reduce_add_rms_norm reduces rows of a multiple of 8 BF16 features, up to 8192");
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(call, "all_reduce_add_rms_norm lays out 52 MiB + 384 bytes of its symmetric buffer and 768 bytes of the rank's own");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce_add_rms_norm meets two or more ranks");
  }
  const int32_t skip_publish = call->skip_publish != 0 ? 1 : 0;
  if ((skip_publish == 0 && (call->x == nullptr || !aligned(call->x))) ||
      (call->x != nullptr && !aligned(call->x)) || !aligned(call->residual) ||
      !aligned(call->weight) || !aligned(call->out)) {
    return refuse(call, "all_reduce_add_rms_norm reads and writes 16-byte vectors of its operands");
  }
  const int grid = ctas();
  const int sms = sms_count();
  if (grid <= 0 || sms <= 0) {
    return refuse(call, "all_reduce_add_rms_norm cannot read the device's multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset);
  auto* state1 = reinterpret_cast<uint64_t*>(local);
  auto* state2 = reinterpret_cast<uint64_t*>(local + kStateBytes);

  const int64_t row_bytes = call->hidden * 2;
  const int64_t bytes = call->rows * row_bytes;
  const float eps = call->eps;
  const int32_t centred = static_cast<int32_t>(call->centred);

  // Latency-bound decode/verify steps (`NRanks * bytes <= 8 MiB`, `hidden <= 2048`):
  // zero-barrier 3-ring Multimem Lamport covers BS=1..128 (up to 512 tokens at TP4):
  // - `rows <= grid`: single-row `lamport_narrow_bf16` (BS=1..32)
  // - `grid < rows <= 2 * grid`: register-resident 2-row `lamport_multirow2_bf16` (BS=64)
  // - `rows > 2 * grid`: 2-row-pipelined `lamport_multirow_pipe2_bf16` (BS=128)
  if (call->hidden <= kNarrowHidden &&
      (call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      bytes * call->ranks <= kLamportSlotBytes) {
    const bool multirow = call->rows > grid;
    const bool pipe2_loop = call->rows > 2 * grid;
    const int lamport_grid = multirow ? grid : static_cast<int>(call->rows);
    void* uc_lamport = static_cast<void*>(uc + kLamportOffset);
    void* mc_lamport = static_cast<void*>(mc + kLamportOffset);
    auto* mc_init_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset + kLamportInitFlagOffset);
    auto* uc_init_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset + kLamportInitFlagOffset);
    auto* lstate = reinterpret_cast<uint64_t*>(local + kLamportLocalOffset);
    auto kernel = pipe2_loop
                      ? (call->ranks == 2
                             ? hlse_ar_add_rms_norm_lamport_multirow_pipe2_bf16<2>
                             : (call->ranks == 4
                                    ? hlse_ar_add_rms_norm_lamport_multirow_pipe2_bf16<4>
                                    : hlse_ar_add_rms_norm_lamport_multirow_pipe2_bf16<8>))
                      : (multirow
                             ? (call->ranks == 2
                                    ? hlse_ar_add_rms_norm_lamport_multirow2_bf16<2>
                                    : (call->ranks == 4
                                           ? hlse_ar_add_rms_norm_lamport_multirow2_bf16<4>
                                           : hlse_ar_add_rms_norm_lamport_multirow2_bf16<8>))
                             : (call->ranks == 2
                                    ? hlse_ar_add_rms_norm_lamport_narrow_bf16<2>
                                    : (call->ranks == 4
                                           ? hlse_ar_add_rms_norm_lamport_narrow_bf16<4>
                                           : hlse_ar_add_rms_norm_lamport_narrow_bf16<8>)));
    cudaError_t status = launch_pdl(
        kernel, lamport_grid, stream, static_cast<const void*>(call->x), call->residual,
        static_cast<const void*>(call->weight), call->out, uc_lamport, mc_lamport, mc_init_flag,
        uc_init_flag, lstate, call->rank, call->rows, call->hidden, eps, centred,
        static_cast<int32_t>(grid), skip_publish);
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Wide-hidden (`2048 < hidden <= 8192`) latency-bound decode/verify steps
  // (`rows <= grid`, `NRanks * bytes <= 8 MiB`, e.g. Ergo-DSpark BS=1 & BS=8):
  // zero-barrier 3-ring Multimem Lamport at 1024 threads/CTA (1 uint4/thread).
  if (call->hidden > kNarrowHidden &&
      (call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      call->rows <= grid &&
      bytes * call->ranks <= kLamportSlotBytes) {
    const int lamport_grid = static_cast<int>(call->rows);
    void* uc_lamport = static_cast<void*>(uc + kLamportOffset);
    void* mc_lamport = static_cast<void*>(mc + kLamportOffset);
    auto* mc_init_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset + kLamportInitFlagOffset);
    auto* uc_init_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset + kLamportInitFlagOffset);
    auto* lstate = reinterpret_cast<uint64_t*>(local + kLamportLocalOffset);
    auto kernel = call->ranks == 2
                      ? hlse_ar_add_rms_norm_lamport_wide_bf16<2>
                      : (call->ranks == 4 ? hlse_ar_add_rms_norm_lamport_wide_bf16<4>
                                          : hlse_ar_add_rms_norm_lamport_wide_bf16<8>);
    cudaError_t status = launch_pdl_block(
        kernel, lamport_grid, kWideThreads, stream, static_cast<const void*>(call->x),
        call->residual, static_cast<const void*>(call->weight), call->out, uc_lamport, mc_lamport,
        mc_init_flag, uc_init_flag, lstate, call->rank, call->rows, call->hidden, eps, centred,
        static_cast<int32_t>(grid), skip_publish);
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  if (skip_publish != 0) {
    return refuse(call, "all_reduce_add_rms_norm: skip_publish requires the 1-shot Lamport path");
  }

  // Zero-barrier 3-ring Peer-Unicast BT Two-Shot (`NRanks in {2, 4, 8}`, `bytes <= 10 MiB`,
  // distinct `x != residual`): eliminates both global NVSwitch barriers on wide BS=16/32/64
  // (Ergo DSpark 10x/step, Flash-Next) and large narrow payloads.
  if ((call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      call->x != call->residual &&
      call->bt_unicast != nullptr &&
      call->bt_multicast != nullptr &&
      call->bt_peers != nullptr &&
      call->bt_local != nullptr &&
      call->bt_region_bytes >= kArnBtRegionBytes &&
      call->bt_local_bytes >= kArnBtLocalBytes &&
      bytes <= kArnBtOutBytes) {
    const int64_t owned_rows = (call->rows + call->ranks - 1) / call->ranks;
    if (owned_rows * row_bytes <= (kArnBtInBytes / call->ranks)) {
      const int32_t row_u4 = static_cast<int32_t>(call->hidden >> 3);
      const bool narrow = call->hidden <= kNarrowHidden;
      const int32_t min_slice = narrow ? 32 : 64;
      int32_t split_shift = 0;
      while (split_shift < 3 && (owned_rows << (split_shift + 1)) <= sms &&
             (row_u4 >> (split_shift + 1)) >= min_slice) {
        ++split_shift;
      }
      const int32_t split_x = 1 << split_shift;
      const int32_t min_chunk = (row_u4 + split_x - 1) / split_x;
      int32_t chunk_shift = 0;
      while ((1 << chunk_shift) < min_chunk) {
        ++chunk_shift;
      }
      int64_t grid_need = owned_rows << split_shift;
      if (call->rows > grid_need) {
        grid_need = call->rows;
      }
      const int bt_grid = grid_need < sms ? static_cast<int>(grid_need) : sms;
      cudaError_t status;
      if (narrow) {
        auto kernel = call->ranks == 2
                          ? hlse_ar_add_rms_norm_bt_twoshot_bf16<2, 256>
                          : (call->ranks == 4 ? hlse_ar_add_rms_norm_bt_twoshot_bf16<4, 256>
                                              : hlse_ar_add_rms_norm_bt_twoshot_bf16<8, 256>);
        status = launch_pdl_block(
            kernel, bt_grid, 256u, stream, static_cast<const void*>(call->x), call->residual,
            static_cast<const void*>(call->weight), call->out, call->bt_unicast, call->bt_multicast,
            call->bt_peers, static_cast<uint64_t*>(call->bt_local), call->bt_region_bytes,
            call->rank, call->rows, call->hidden, eps, centred, split_shift, chunk_shift);
      } else {
        auto kernel = call->ranks == 2
                          ? hlse_ar_add_rms_norm_bt_twoshot_bf16<2, kWideThreads>
                          : (call->ranks == 4
                                 ? hlse_ar_add_rms_norm_bt_twoshot_bf16<4, kWideThreads>
                                 : hlse_ar_add_rms_norm_bt_twoshot_bf16<8, kWideThreads>);
        status = launch_pdl_block(
            kernel, bt_grid, kWideThreads, stream, static_cast<const void*>(call->x),
            call->residual, static_cast<const void*>(call->weight), call->out, call->bt_unicast,
            call->bt_multicast, call->bt_peers, static_cast<uint64_t*>(call->bt_local),
            call->bt_region_bytes, call->rank, call->rows, call->hidden, eps, centred, split_shift,
            chunk_shift);
      }
      return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
    }
  }

  // Decode/verify one-shot steps: cap wide 8-rank payloads at 1 MiB so 2 MiB (e.g. DSpark BS=16)
  // routes to 2-shot instead of suffering 8x NVSwitch egress amplification.
  const int64_t oneshot_max =
      (call->hidden > kNarrowHidden && call->ranks >= 8) ? kMiB : kSlotBytes;
  if (bytes <= oneshot_max) {
    // Launch only as many CTAs as rows exist (up to `grid`), avoiding idle CTA
    // scheduling and atomic contention on small decode/verify batches while
    // keeping `state_ptr[16]` aligned to `seq * grid`.
    const int oneshot_grid = call->rows < grid ? static_cast<int>(call->rows) : grid;
    auto kernel = call->hidden <= kNarrowHidden ? hlse_ar_add_rms_norm_oneshot_narrow_bf16
                                                : hlse_ar_add_rms_norm_oneshot_bf16;
    cudaError_t status = launch_pdl(
        kernel, oneshot_grid, stream, static_cast<const void*>(call->x), call->residual,
        static_cast<const void*>(call->weight), call->out, static_cast<void*>(uc),
        static_cast<void*>(uc + kSlotBytes), static_cast<void*>(mc),
        static_cast<void*>(mc + kSlotBytes), mc_flag, uc_flag, state1, call->ranks, call->rows,
        call->hidden, eps, centred, static_cast<int32_t>(grid));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Larger steps go in chunks of whole rows through the two-shot window, so each row's norm stays
  // inside one launch. Wide-hidden calls (`hidden > 2048`) use the 1024-thread SM100a kernel.
  const int64_t chunk_rows = kTwoShotBytes / row_bytes > 0 ? kTwoShotBytes / row_bytes : 1;
  for (int64_t first = 0; first < call->rows; first += chunk_rows) {
    const int64_t rows = call->rows - first < chunk_rows ? call->rows - first : chunk_rows;
    const int64_t offset = first * row_bytes;
    cudaError_t status;
    if (call->hidden > kNarrowHidden) {
      const int64_t chunk_u4 = rows * (call->hidden >> 3);
      const int64_t r_base = (call->rank * chunk_u4) / call->ranks;
      const int64_t r_end = ((call->rank + 1) * chunk_u4) / call->ranks;
      const int64_t max_len = (chunk_u4 + call->ranks - 1) / call->ranks;
      const int64_t waves = (max_len + kWideThreads - 1) / kWideThreads;
      const int32_t max_act = 48 < grid ? 48 : grid;
      int32_t act = 1;
      if (waves > 0) {
        const int64_t passes = (waves + max_act - 1) / max_act;
        act = static_cast<int32_t>((waves + passes - 1) / passes);
        if (act < 1) {
          act = 1;
        }
        if (act > max_act) {
          act = max_act;
        }
      }
      status = launch_pdl_block(
          hlse_ar_add_rms_norm_twoshot_wide_bf16, grid, kWideThreads, stream,
          static_cast<const void*>(static_cast<const char*>(call->x) + offset),
          static_cast<void*>(static_cast<char*>(call->residual) + offset),
          static_cast<const void*>(call->weight),
          static_cast<void*>(static_cast<char*>(call->out) + offset),
          static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
          reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(mc_flag) + kTwoShotFlagOffset),
          reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(uc_flag) + kTwoShotFlagOffset),
          state2, r_base, r_end, call->ranks, rows, call->hidden, eps, centred, act);
    } else {
      auto kernel = rows >= 2 * grid ? hlse_ar_add_rms_norm_twoshot_warp_bf16
                                     : hlse_ar_add_rms_norm_twoshot_bf16;
      status = launch_pdl(
          kernel, grid, stream, static_cast<const void*>(static_cast<const char*>(call->x) + offset),
          static_cast<void*>(static_cast<char*>(call->residual) + offset),
          static_cast<const void*>(call->weight),
          static_cast<void*>(static_cast<char*>(call->out) + offset),
          static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
          reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(mc_flag) + kTwoShotFlagOffset),
          reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(uc_flag) + kTwoShotFlagOffset),
          state2, call->rank, call->ranks, rows, call->hidden, eps, centred);
    }
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

/// The module's entry: the launch, and an exception turned into a message.
extern "C" int32_t hlse_launch(hlse_all_reduce_add_rms_norm_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_reduce_add_rms_norm's launch failed without stating why");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. The module is issued as a collective, so the
/// entry runs nothing on the device (`plan->runs` stays 0); it reads the multiprocessor counts the launch sizes its grids by into their per-device
/// caches, whatever the call's shape.
extern "C" int32_t hlse_plan(
    const hlse_all_reduce_add_rms_norm_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_all_reduce_add_rms_norm_call*>(call);
  if (ctas() <= 0 || sms_count() <= 0) {
    return refuse(reported, "all_reduce_add_rms_norm cannot read the device's multiprocessors");
  }
  return 0;
}
