// One block streams both expert projections through one tensor-memory allocation.
//
// An expert's first product runs in `qsa::EXPERT_SEGMENTS` 128-row segments of ten 256-value K
// tiles each. A segment's rows are 64 gate rows then the matching 64 up rows, the last segment's
// `qsa::EXPERT_LAST` gate then `qsa::EXPERT_LAST` up rows; within a segment the packed tiles
// interleave gate and up in groups of 16 (`m -> (m / 32) * 16 + m % 16 + (m & 16 ? split : 0)`), so
// each accumulator lane pair holds a gate value and its up value. Segment `s` produces the
// activation's columns `64 s .. 64 s + 63`, of which `split` are the expert's; the epilogue writes
// the others as zero FP4 codes with zero scales. The second product's K is the activation's
// `qsa::DOWN_K` columns, padded past the expert's `qsa::ED`: the packed down weights hold zero codes
// and zero scales there (`pack.cuh`), so a padded column adds `0 · 0 = 0` to every output.
#include "fp4.h"
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cuda_fp8.h>

namespace fused_fp4 {
using namespace cute;
using E = cutlass::float_e2m1_t;
using SF = cutlass::float_ue4m3_t;
using Mma = decltype(make_tiled_mma(SM100_MMA_MXF4_SS<E,E,float,SF,128,16,16,
    UMMA::Major::K,UMMA::Major::K>{}));
using Tile = Shape<_128,_16,_256>;
using ShapeA = decltype(partition_shape_A(Mma{}, Shape<_128,_256>{}));
using ShapeB = decltype(partition_shape_B(Mma{}, Shape<_16,_256>{}));
using LA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{}, ShapeA{}));
using LB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{}, ShapeB{}));
using SC = cutlass::detail::Sm1xxBlockScaledConfig<16>;
using LSA = decltype(SC::deduce_smem_layoutSFA(Mma{}, Tile{}));
using LSB = decltype(SC::deduce_smem_layoutSFB(Mma{}, Tile{}));
struct Stage {
    alignas(128) ArrayEngine<E,cosize_v<LA>> a;
    alignas(128) ArrayEngine<SF,cosize_v<LSA>> sfa;
    alignas(128) ArrayEngine<E,cosize_v<LB>> b;
    alignas(128) ArrayEngine<SF,cosize_v<LSB>> sfb;
};
constexpr int WeightBytes = 16384 + 2048;
static_assert(offsetof(Stage,b) == WeightBytes);

using DownMma = Mma;
using DownK = Int<qsa::DOWN_K>;
using DownTile = Shape<_128,_16,DownK>;
using DownShapeA = decltype(partition_shape_A(DownMma{},Shape<_128,DownK>{}));
using DownShapeB = decltype(partition_shape_B(DownMma{},Shape<_16,DownK>{}));
using DownLA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{},DownShapeA{}));
using DownLB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{},DownShapeB{}));
using DownLSA = decltype(SC::deduce_smem_layoutSFA(DownMma{},DownTile{}));
using DownLSB = decltype(SC::deduce_smem_layoutSFB(DownMma{},DownTile{}));
struct alignas(256) DownWeight {
    alignas(128) ArrayEngine<E,cosize_v<DownLA>> a;
    alignas(128) ArrayEngine<SF,cosize_v<DownLSA>> sfa;
};
static_assert(offsetof(DownWeight,sfa) == qsa::DOWN_VALUE_BYTES);
static_assert(sizeof(DownWeight) == qsa::DOWN_TILE_BYTES);

/// Whether segment 0 primes segment 1's first tiles across its epilogue: only when segment 1 is a
/// whole segment, because the last segment's stages are zero-filled before its loads are issued.
constexpr bool PRIME = qsa::EXPERT_SEGMENTS > 2
    || (qsa::EXPERT_SEGMENTS == 2 && qsa::EXPERT_LAST == 64);

/// The bytes of a K tile of the last segment: each of its four 64-value slabs (`128 rows · 32 B`)
/// holds its `2 · EXPERT_LAST` rows first, then the tile's 2048 scale bytes whole (the scales of
/// the padding rows are zero from the repack).
constexpr int LAST_SLAB_BYTES = 2 * qsa::EXPERT_LAST * 32;
constexpr int LAST_TILE_BYTES = 4 * LAST_SLAB_BYTES + 2048;

constexpr int FirstStages = 3;
constexpr int DownStages = 3;

struct Storage {
    union {
        struct {
            Stage stages[FirstStages];
        } f;
        struct {
            DownWeight weights[DownStages];
            alignas(128) ArrayEngine<E,cosize_v<DownLB>> b;
            alignas(128) ArrayEngine<SF,cosize_v<DownLSB>> sfb;
        } d;
    };
    alignas(16) uint64_t full[FirstStages];
    alignas(16) uint64_t empty[FirstStages];
    alignas(16) uint64_t w_ready[DownStages];
    alignas(16) uint64_t w_empty[DownStages];
    alignas(16) uint64_t m_done[2];
    alignas(16) uint32_t tmem;
    // A segment's activation for the second product: 16 tokens' 64 FP4 values (32 bytes each),
    // then their four E4M3 scales.
    alignas(16) uint8_t activation[qsa::EXPERT_SEGMENTS * 16 * 36];
};
constexpr int SharedBytes = int(sizeof(Storage));

__device__ __forceinline__ int sf_offset(int row, int k, int K) {
    return (row / 128) * (K * 8) + (k / 64) * 512 + (row % 32) * 16
        + (row % 128 / 32) * 4 + (k / 16) % 4;
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid = true) {
    uint32_t address = uint32_t(__cvta_generic_to_shared(dst));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(address), "l"(src), "r"(bytes) : "memory");
}
__global__ void pack_first_tiles_kernel(const uint8_t* w, const uint8_t* ws, uint8_t* packed) {
    int e = blockIdx.x, tile = blockIdx.y, m0 = tile / 10 * 128, k0 = tile % 10 * 256;
    __shared__ Stage stage;
    auto sa = make_tensor(make_smem_ptr(stage.a.begin()),LA{});
    auto sa16 = recast<uint128_t>(sa);
    for (int i = threadIdx.x; i < 128 * 8; i += 128) {
        int r = i / 8, k = i % 8 * 32;
        bool valid = m0 + r < 2 * qsa::ED;
        int split = qsa::expert_split(m0);
        int source_row = valid ? (r / 32) * 16 + r % 16 + ((r & 16) ? split : 0) : r;
        copy16(&sa16(make_coord(r,(k % 64) / 32),0,k / 64),
            w + (int64_t(e) * (2 * qsa::ED) + (valid ? m0 + source_row : 0)) * 1280 + (k0 + k) / 2,
            valid);
    }
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        int r = threadIdx.x;
        bool valid = m0 + r < 2 * qsa::ED;
        int split = qsa::expert_split(m0);
        int source_row = valid ? (r / 32) * 16 + r % 16 + ((r & 16) ? split : 0) : r;
        uint32_t destination = uint32_t(__cvta_generic_to_shared(
            reinterpret_cast<uint8_t*>(stage.sfa.begin()) + sf_offset(r,kb * 64,256)));
        const uint8_t* source = ws + int64_t(e) * qsa::EXPERT_ROWS * 160
            + sf_offset(m0 + source_row,k0 + kb * 64,2560);
        int bytes = valid ? 4 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
            :: "r"(destination), "l"(source), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    auto* source = reinterpret_cast<const uint4*>(&stage);
    auto* destination = reinterpret_cast<uint4*>(
        packed + (int64_t(e) * (qsa::EXPERT_SEGMENTS * 10) + tile) * WeightBytes);
    for (int i = threadIdx.x; i < WeightBytes / 16; i += 128) destination[i] = source[i];
}
__device__ __forceinline__ void prefetch(Stage& stage, uint64_t& full,
    const uint8_t* x, const uint8_t* xs, const uint8_t* tiled,
    int e, int m0, int chunk_len, int k0, const int* chunk_rows) {
    int producer = threadIdx.x - 64;
    auto sb = make_tensor(make_smem_ptr(stage.b.begin()), LB{});
    auto sb16 = recast<uint128_t>(sb);
    if (producer == 0) {
        const uint8_t* source = tiled
            + (int64_t(e) * (qsa::EXPERT_SEGMENTS * 10) + (m0 / 128) * 10 + k0 / 256) * WeightBytes;
        if (qsa::EXPERT_LAST < 64 && m0 == qsa::EXPERT_LAST_ROW) {
            set_barrier_transaction_bytes(full,LAST_TILE_BYTES);
            auto* destination = reinterpret_cast<uint8_t*>(&stage);
            // Each K=64 slab stores `2 · EXPERT_LAST` valid rows followed by zero rows, which the
            // stage holds from the segment's zero fill.
            #pragma unroll
            for (int slab = 0; slab < 4; ++slab)
                SM90_BULK_COPY_G2S::copy(source + slab * 4096,&full,destination + slab * 4096,
                    LAST_SLAB_BYTES);
            SM90_BULK_COPY_G2S::copy(source + 16384,&full,destination + 16384,2048);
        } else {
            set_barrier_transaction_bytes(full,WeightBytes);
            SM90_BULK_COPY_G2S::copy(source,&full,&stage,WeightBytes);
        }
    }
    #pragma unroll
    for (int i = producer; i < 128; i += 64) {
        // Adjacent lanes copy one 32-byte row segment into distinct banks.
        int r = (i % 32) / 2, k = (i / 32) * 64 + (i % 2) * 32;
        bool valid = r < chunk_len;
        int source_row = valid ? chunk_rows[r] : 0;
        copy16(&sb16(make_coord(r, (k % 64) / 32), 0, k / 64),
            x + int64_t(source_row) * 1280 + (k0 + k) / 2, valid);
    }
    if (producer < 16) {
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int row = producer;
            bool active_row = row < chunk_len;
            uint32_t destination = uint32_t(__cvta_generic_to_shared(
                reinterpret_cast<uint8_t*>(stage.sfb.begin()) + sf_offset(row, kb * 64, 256)));
            int source_row = active_row ? chunk_rows[row] : 0;
            const uint8_t* source = xs + int64_t(source_row) * 160
                + k0 / 16 + kb * 4;
            int bytes = active_row ? 4 : 0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                :: "r"(destination), "l"(source), "r"(bytes) : "memory");
        }
    }
    // The 64 producer arrivals are included in full's initial count of 65.
    // Each arrival follows this thread's copies and permits the next stage
    // to be issued while the current input copy remains in flight.
    cutlass::arch::cpasync_barrier_arrive_noinc(&full);
}

__device__ __forceinline__ void load_down_weight(DownWeight& stage, uint64_t& ready,
    const uint8_t* tiled, int e, int tile) {
    if (threadIdx.x == 0) {
        set_barrier_transaction_bytes(ready, sizeof(DownWeight));
        SM90_BULK_COPY_G2S::copy(tiled + (int64_t(e) * 20 + tile) * qsa::DOWN_TILE_BYTES,
            &ready, &stage, sizeof(DownWeight));
    }
}

__global__ void expert_fused_kernel(const uint8_t* x, const uint8_t* xs,
    const uint8_t* first_weights, const uint8_t* down_weights, const int* counts,
    const int* active, const float* gs, const int* route_rows, const int* route_slots,
    int rows, float* out) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    // Wait for routing and input quantization before reading `counts`, `active`, `route_*`, `x`.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    extern __shared__ __align__(256) uint8_t storage[];
    const int tid = int(threadIdx.x);
    const int chunk_id = int(blockIdx.y);
    const int num_active = counts[EXPERT_COUNT];
    if (num_active <= 0) return;

    // Parallel inclusive prefix sum over active experts' 16-token chunk counts (`num_active <= 512`)
    // stored temporarily in `storage` before `Storage` uses it, splitting skewed hot experts
    // across independent 128-col TMEM CTAs instead of serializing `n0 = 0, 16, 32, ...` on one SM.
    int* pref = reinterpret_cast<int*>(storage);
    const int base = tid * 4;
    const int v0 = (base + 0 < num_active) ? ((counts[active[base + 0]] + 15) >> 4) : 0;
    const int v1 = (base + 1 < num_active) ? ((counts[active[base + 1]] + 15) >> 4) : 0;
    const int v2 = (base + 2 < num_active) ? ((counts[active[base + 2]] + 15) >> 4) : 0;
    const int v3 = (base + 3 < num_active) ? ((counts[active[base + 3]] + 15) >> 4) : 0;
    const int s0 = v0, s1 = s0 + v1, s2 = s1 + v2, s3 = s2 + v3;
    const int lane = tid & 31, warp = tid >> 5;
    int wsum = s3;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, wsum, d);
        if (lane >= d) wsum += n;
    }
    __shared__ int warp_totals[4];
    if (lane == 31) warp_totals[warp] = wsum;
    __syncthreads();
    const int w_off = (warp == 0) ? 0
        : (warp == 1) ? warp_totals[0]
        : (warp == 2) ? (warp_totals[0] + warp_totals[1])
        : (warp_totals[0] + warp_totals[1] + warp_totals[2]);
    const int total_chunks = warp_totals[0] + warp_totals[1] + warp_totals[2] + warp_totals[3];
    if (chunk_id >= total_chunks) return;

    const int excl = w_off + (wsum - s3);
    pref[base + 0] = excl + s0;
    pref[base + 1] = excl + s1;
    pref[base + 2] = excl + s2;
    pref[base + 3] = excl + s3;
    __syncthreads();

    int lo = 0, hi = num_active - 1;
    #pragma unroll
    for (int step = 0; step < 9; ++step) {
        int mid = (lo + hi) >> 1;
        if (pref[mid] <= chunk_id) lo = mid + 1;
        else hi = mid;
    }
    const int prev_chunks = (lo > 0) ? pref[lo - 1] : 0;
    const int e = active[lo];
    const int count = counts[e];
    const int n0 = (chunk_id - prev_chunks) * 16;
    const int chunk_len = min(16, count - n0);

    __shared__ int chunk_rows[16], chunk_slots[16];
    if (tid < 16) {
        int idx = n0 + tid;
        chunk_rows[tid] = (idx < count) ? route_rows[e * rows + idx] : 0;
        chunk_slots[tid] = (idx < count) ? route_slots[e * rows + idx] : 0;
    }
    __syncthreads();

    auto& st = *reinterpret_cast<Storage*>(storage);
    TMEM::Allocator1Sm allocator;
    if (tid < 32) {
        allocator.allocate(128, &st.tmem);
        allocator.release_allocation_lock();
    }
    if (tid == 0) {
        for (int s = 0; s < FirstStages; ++s) {
            initialize_barrier(st.full[s], 65);
            initialize_barrier(st.empty[s], 1);
        }
        for (int s = 0; s < DownStages; ++s) {
            initialize_barrier(st.w_ready[s], 1);
            initialize_barrier(st.w_empty[s], 1);
        }
        initialize_barrier(st.m_done[0], 1);
        initialize_barrier(st.m_done[1], 1);
    }
    #pragma unroll
    for (int s = 0; s < FirstStages; ++s) {
        reinterpret_cast<uint4*>(st.f.stages[s].sfb.begin())[tid] = make_uint4(0, 0, 0, 0);
    }
    if (tid < qsa::EXPERT_SEGMENTS * 36) {
        reinterpret_cast<uint4*>(st.activation)[tid] = make_uint4(0, 0, 0, 0);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    // First projection: 3-stage ring with per-stage TMEM scale factors (`16 + 3 * 32 = 112 <= 128`
    // cols, 3 CTAs/SM) so consecutive K-tiles pipeline continuously without waiting for the prior
    // tile's UMMA to finish, and segment 0 primes segment 1's first 3 tiles across its epilogue
    // (`PRIME`).
    Mma mma;
    auto cta = mma.get_slice(0);
    auto identity = make_identity_tensor(Shape<_128,_16>{});
    auto partition = cta.partition_C(identity);
    auto acc = cta.make_fragment_C(partition);
    auto tsa = make_tensor<typename Mma::FrgTypeSFA>(shape(LSA{}));
    auto tsb = make_tensor<typename Mma::FrgTypeSFB>(shape(LSB{}));
    constexpr int acols = cutlass::detail::find_tmem_tensor_col_offset(decltype(acc){});
    constexpr int scols = cutlass::detail::find_tmem_tensor_col_offset(decltype(tsa){});
    static_assert(acols + FirstStages * 2 * scols <= 128);
    acc.data() = st.tmem;
    using U = SM100_UTCCP_4x32dp128bit_1cta;
    auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, acc);
    auto thread_copy = t2r.get_slice(tid);
    auto coordinates = thread_copy.partition_D(partition);
    auto source = thread_copy.partition_S(acc);
    auto values = make_tensor<float>(shape(coordinates));

    const float input_scale = gs[e];
    const float global = gs[EXPERT_COUNT];
    const float inv_6g = __frcp_rn(6.f * global);

    #pragma unroll 1
    for (int segment = 0; segment < qsa::EXPERT_SEGMENTS; ++segment) {
        const int m0 = segment * 128;
        const int gbase = segment * 10;
        uint8_t* activation = st.activation + segment * 16 * 36;
        uint8_t* activation_sf = activation + 16 * 32;
        if (qsa::EXPERT_LAST < 64 && m0 == qsa::EXPERT_LAST_ROW) {
            // The last segment's loads fill only the first `LAST_SLAB_BYTES` of each slab: zero
            // the rest (16-byte words `LAST_SLAB_BYTES / 16 .. 255` of a slab's 256) once.
            #pragma unroll
            for (int s = 0; s < FirstStages; ++s) {
                auto* words = reinterpret_cast<uint4*>(&st.f.stages[s]);
                #pragma unroll
                for (int slab = 0; slab < 4; ++slab) {
                    #pragma unroll
                    for (int w = LAST_SLAB_BYTES / 16; w < 256; w += 128)
                        if (w + 128 <= 256 || w + tid < 256)
                            words[slab * 256 + w + tid] = make_uint4(0, 0, 0, 0);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }

        if (tid >= 64) {
            // With `PRIME`, segment 0 issues tiles 0..12 (all 10 of seg 0 + primes seg 1 tiles
            // 0..2) and segment 1 the remaining tiles 13..19; every other segment issues its own ten
            // (the last one partial slabs).
            const int g_start = (segment == 1 && PRIME) ? 13 : gbase;
            const int g_end = (segment == 0 && PRIME) ? 13 : (gbase + 10);
            #pragma unroll 1
            for (int g = g_start; g < g_end; ++g) {
                const int slot = g % FirstStages;
                const int cyc = g / FirstStages;
                if (g >= FirstStages) wait_barrier(st.empty[slot], (cyc - 1) & 1);
                prefetch(st.f.stages[slot], st.full[slot], x, xs, first_weights,
                    e, (g / 10) * 128, chunk_len, (g % 10) * 256, chunk_rows);
            }
        } else if (tid < 32) {
            #pragma unroll 1
            for (int tile = 0; tile < 10; ++tile) {
                const int g = gbase + tile;
                const int slot = g % FirstStages;
                const int cyc = g / FirstStages;
                wait_barrier(st.full[slot], cyc & 1);
                auto& stage = st.f.stages[slot];
                auto sa = make_tensor(make_smem_ptr(stage.a.begin()), LA{});
                auto sb = make_tensor(make_smem_ptr(stage.b.begin()), LB{});
                auto sfa = make_tensor(make_smem_ptr(stage.sfa.begin()), LSA{});
                auto sfb = make_tensor(make_smem_ptr(stage.sfb.begin()), LSB{});
                auto ra = cta.make_fragment_A(sa);
                auto rb = cta.make_fragment_B(sb);
                tsa.data() = st.tmem + acols + slot * 2 * scols;
                tsb.data() = tsa.data().get() + scols;
                auto tca = make_tensor(tsa.data(), filter_zeros(tsa.layout()));
                auto tcb = make_tensor(tsb.data(), filter_zeros(tsb.layout()));
                auto ca = make_utccp_copy(U{}, tca);
                auto cb = make_utccp_copy(U{}, tcb);
                auto cad = ca.get_slice(0).partition_D(tca);
                auto cbd = cb.get_slice(0).partition_D(tcb);
                auto sca = make_tensor(sfa.data(), filter_zeros(sfa.layout()));
                auto scb = make_tensor(sfb.data(), filter_zeros(sfb.layout()));
                auto cas = get_utccp_smem_desc_tensor<U>(ca.get_slice(0).partition_S(sca));
                auto cbs = get_utccp_smem_desc_tensor<U>(cb.get_slice(0).partition_S(scb));
                if (elect_one_sync()) {
                    copy(ca, cas, cad);
                    copy(cb, cbs, cbd);
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        auto sfa_k = tsa(_,_,kb), sfb_k = tsb(_,_,kb);
                        uint32_t a_sf = raw_pointer_cast(sfa_k.data());
                        uint32_t b_sf = raw_pointer_cast(sfb_k.data());
                        auto base_desc = UMMA::make_instr_desc_block_scaled<E,E,float,SF,
                            128,16,UMMA::Major::K,UMMA::Major::K>();
                        uint64_t idesc = UMMA::make_runtime_instr_desc_block_scaled<>(
                            base_desc, a_sf, b_sf);
                        uint64_t a_desc = ra(_,_,kb)[0], b_desc = rb(_,_,kb)[0];
                        uint32_t accumulate = (tile != 0 || kb != 0);
                        asm volatile(
                            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                            "[%0], %1, %2, %3, [%5], [%6], p;\n\t}"
                            :: "r"(raw_pointer_cast(acc.data())), "l"(a_desc), "l"(b_desc),
                               "r"(uint32_t(idesc >> 32)), "r"(accumulate), "r"(a_sf), "r"(b_sf));
                    }
                }
                cutlass::arch::umma_arrive(&st.empty[slot]);
            }
            const int last_g = gbase + 9;
            wait_barrier(st.empty[last_g % FirstStages], (last_g / FirstStages) & 1);
        }
        __syncthreads();
        copy(t2r, source, values);
        cutlass::arch::fence_view_async_tmem_load();
        // Columns `d >= split` of the segment are padding: `value` stays 0, so they are written as
        // zero codes under a zero scale.
        int split = qsa::expert_split(m0);
        #pragma unroll
        for (int i = 0; i < size(values); i += 2) {
            int m = get<0>(coordinates(i)), first_n = get<1>(coordinates(i));
            if (first_n < chunk_len) {
                bool first_half = (m & 16) == 0;
                int n = first_half ? first_n : get<1>(coordinates(i + 1));
                int d = (m / 32) * 16 + m % 16;
                float local = first_half ? values(i) : values(i + 1);
                float exchanged = first_half ? values(i + 1) : values(i);
                float paired = __shfl_xor_sync(0xffffffff, exchanged, 16);
                float value = 0.f;
                if (n < chunk_len && d < split) {
                    float a = (first_half ? local : paired) * input_scale;
                    float b = first_half ? paired : local;
                    value = (a * __fdividef(1.f, 1.f + __expf(-a))) * b * input_scale;
                }
                float maximum = fabsf(value);
                #pragma unroll
                for (int delta = 8; delta; delta >>= 1)
                    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta, 16));
                __nv_fp8_e4m3 scale(fminf(maximum * inv_6g, 448.f));
                float inv_denom = __frcp_rn(fmaxf(float(scale) * global, 1.e-20f));
                float magnitude = fminf(fabsf(value) * inv_denom, 6.f);
                unsigned code = (magnitude > .25f) + (magnitude > .75f) + (magnitude > 1.25f)
                    + (magnitude > 1.75f) + (magnitude > 2.5f) + (magnitude > 3.5f) + (magnitude > 5.f);
                code |= value < 0.f ? 8 : 0;
                unsigned next = __shfl_down_sync(0xffffffff, code, 1, 16);
                if ((d & 1) == 0)
                    activation[n * 32 + d / 2] = code | (next << 4);
                if ((d & 15) == 0)
                    reinterpret_cast<__nv_fp8_e4m3*>(activation_sf)[n * 4 + d / 16] = scale;
            }
        }
        __syncthreads();
    }

    // Down projection: 3-stage `DownWeight` ring + double-buffered TMEM accumulators and SFA
    // slots + streaming `st.global.cs.f32` writes to avoid L2 pollution.
    auto acc0 = cta.make_fragment_C(partition);
    auto acc1 = cta.make_fragment_C(partition);
    auto dtsa = make_tensor<typename DownMma::FrgTypeSFA>(shape(DownLSA{}));
    auto dtsb = make_tensor<typename DownMma::FrgTypeSFB>(shape(DownLSB{}));
    constexpr int dscols = cutlass::detail::find_tmem_tensor_col_offset(decltype(dtsa){});
    static_assert(2 * acols + 3 * dscols <= 128);
    acc0.data() = st.tmem;
    acc1.data() = st.tmem + acols;
    dtsb.data() = st.tmem + 2 * acols;

    auto sb = make_tensor(make_smem_ptr(st.d.b.begin()), DownLB{});
    auto sb16 = recast<uint128_t>(sb);
    auto rb = cta.make_fragment_B(sb);
    auto scb = make_tensor(make_smem_ptr(st.d.sfb.begin()), filter_zeros(DownLSB{}));
    auto tcb = make_tensor(dtsb.data(), filter_zeros(dtsb.layout()));
    auto cb = make_utccp_copy(U{}, tcb);
    auto cbs = get_utccp_smem_desc_tensor<U>(cb.get_slice(0).partition_S(scb));
    auto cbd = cb.get_slice(0).partition_D(tcb);

    #pragma unroll
    for (int s = 0; s < DownStages; ++s) {
        load_down_weight(st.d.weights[s], st.w_ready[s], down_weights, e, s);
    }
    for (int i = tid; i < sizeof(st.d.sfb) / sizeof(uint4); i += 128)
        reinterpret_cast<uint4*>(st.d.sfb.begin())[i] = make_uint4(0, 0, 0, 0);
    // 16 tokens' `DOWN_K` FP4 values, 32 a thread, and their scales, one 64-value step a thread.
    if (tid < 16 * (qsa::DOWN_K / 32)) {
        int n = tid / (qsa::DOWN_K / 32), k = tid % (qsa::DOWN_K / 32) * 32;
        auto* segment = st.activation + (k / 64) * 16 * 36;
        uint4 packed = *reinterpret_cast<const uint4*>(segment + n * 32 + (k % 64) / 2);
        *reinterpret_cast<uint4*>(&sb16(make_coord(n, (k % 64) / 32), 0, k / 64)) = packed;
    }
    __syncthreads();
    if (tid < 16 * qsa::EXPERT_SEGMENTS) {
        int n = tid / qsa::EXPERT_SEGMENTS, kb = tid % qsa::EXPERT_SEGMENTS;
        auto* segment = st.activation + 16 * 32 + kb * 16 * 36;
        uint32_t scale = *reinterpret_cast<const uint32_t*>(segment + n * 4);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(st.d.sfb.begin())
            + sf_offset(n, kb * 64, qsa::DOWN_K)) = scale;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid < 32 && elect_one_sync()) copy(cb, cbs, cbd);

    auto t2r0 = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, acc0);
    auto t2r1 = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, acc1);
    auto slice0 = t2r0.get_slice(tid);
    auto slice1 = t2r1.get_slice(tid);
    auto src0 = slice0.partition_S(acc0);
    auto src1 = slice1.partition_S(acc1);

    auto issue_down = [&](int slot, int buf) {
        auto sa = make_tensor(make_smem_ptr(st.d.weights[slot].a.begin()), DownLA{});
        auto ra = cta.make_fragment_A(sa);
        auto sca = make_tensor(make_smem_ptr(st.d.weights[slot].sfa.begin()), filter_zeros(DownLSA{}));
        dtsa.data() = st.tmem + 2 * acols + dscols + buf * dscols;
        auto tca = make_tensor(dtsa.data(), filter_zeros(dtsa.layout()));
        auto ca = make_utccp_copy(U{}, tca);
        auto cas = get_utccp_smem_desc_tensor<U>(ca.get_slice(0).partition_S(sca));
        auto cad = ca.get_slice(0).partition_D(tca);
        if (elect_one_sync()) copy(ca, cas, cad);
        auto& dacc = (buf == 0) ? acc0 : acc1;
        mma.accumulate_ = UMMA::ScaleOut::Zero;
        #pragma unroll
        for (int kb = 0; kb < qsa::DOWN_K / 64; ++kb) {
            gemm(mma.with(mma.accumulate_, dtsa(_,_,kb), dtsb(_,_,kb)),
                ra(_,_,kb), rb(_,_,kb), dacc);
            mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&st.m_done[buf]);
        cutlass::arch::umma_arrive(&st.w_empty[slot]);
    };

    auto store_tile = [&](int tile_idx, int buf) {
        auto dvalues = make_tensor<float>(shape(coordinates));
        if (buf == 0) copy(t2r0, src0, dvalues);
        else copy(t2r1, src1, dvalues);
        cutlass::arch::fence_view_async_tmem_load();
        #pragma unroll
        for (int i = 0; i < size(dvalues); ++i) {
            int m = get<0>(coordinates(i)), n = get<1>(coordinates(i));
            if (n < chunk_len) {
                float* dst = out + int64_t(chunk_slots[n]) * 2560 + tile_idx * 128 + m;
                float val = dvalues(i);
                asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(dst), "f"(val) : "memory");
            }
        }
    };

    if (tid < 32) {
        wait_barrier(st.w_ready[0], 0);
        issue_down(0, 0);
    }

    #pragma unroll 1
    for (int tile = 1; tile < 20; ++tile) {
        const int prev = tile - 1;
        const int prev_buf = prev & 1;
        const int prev_phase = (prev >> 1) & 1;
        const int slot = tile % DownStages;
        const int w_phase = (tile / DownStages) & 1;

        wait_barrier(st.m_done[prev_buf], prev_phase);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (tile + DownStages - 1 < 20) {
            const int ltile = tile + DownStages - 1;
            const int lslot = ltile % DownStages;
            const int e_phase = ((ltile - DownStages) / DownStages) & 1;
            wait_barrier(st.w_empty[lslot], e_phase);
            load_down_weight(st.d.weights[lslot], st.w_ready[lslot], down_weights, e, ltile);
        }
        if (tid < 32) {
            wait_barrier(st.w_ready[slot], w_phase);
            issue_down(slot, tile & 1);
        }

        store_tile(prev, prev_buf);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
    }

    wait_barrier(st.m_done[1], (19 >> 1) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    store_tile(19, 1);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (tid < 32) allocator.free(st.tmem, 128);
#endif  // __CUDA_ARCH_FEAT_SM100_ALL
}
} // namespace fused_fp4

cudaError_t qsa_pack_first_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* packed,
    cudaStream_t stream) {
    fused_fp4::pack_first_tiles_kernel<<<dim3(512, qsa::EXPERT_SEGMENTS * 10), 128, 0, stream>>>(
        w, ws, packed);
    return cudaGetLastError();
}

cudaError_t qsa_expert_fused_attributes() {
    cudaFuncAttributes now{};
    cudaError_t status = cudaFuncGetAttributes(&now, fused_fp4::expert_fused_kernel);
    if (status != cudaSuccess) return status;

    if (now.maxDynamicSharedSizeBytes < fused_fp4::SharedBytes) {
        status = cudaFuncSetAttribute(fused_fp4::expert_fused_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, fused_fp4::SharedBytes);
        if (status != cudaSuccess) return status;
    }
    if (now.preferredShmemCarveout != cudaSharedmemCarveoutMaxShared) {
        status = cudaFuncSetAttribute(fused_fp4::expert_fused_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    return status;
}

cudaError_t qsa_expert_fused(const uint8_t* a, const uint8_t* sfa, const uint8_t* first_tiled,
    const uint8_t* down_tiled, const int* counts, const int* active, const float* first_scales,
    int groups, const int* route_rows, const int* route_slots, int rows, float* out,
    cudaStream_t stream) {
    // Tight upper bound on total 16-token chunks across all active experts:
    // sum_i ceil(c_i / 16) <= m + floor((rows * 10 - m) / 16), maximized at m = min(512, rows * 10).
    const int total_routes = rows * 10;
    const int max_active = groups < total_routes ? groups : total_routes;
    const int max_chunks = max_active + (total_routes - max_active) / 16;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1, max_chunks);
    config.blockDim = dim3(128);
    config.dynamicSmemBytes = fused_fp4::SharedBytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, fused_fp4::expert_fused_kernel,
        a, sfa, first_tiled, down_tiled, counts, active, first_scales, route_rows, route_slots,
        rows, out);
}
