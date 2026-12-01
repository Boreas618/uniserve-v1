// One block streams both expert projections through one tensor-memory allocation.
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
struct Shared {
    Stage stages[2];
    alignas(16) uint64_t full[2];
    alignas(16) uint64_t empty[2];
    alignas(16) uint32_t tmem;
};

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
        bool valid = m0 + r < 320;
        int split = m0 < 256 ? 64 : 32;
        int source_row = valid ? (r / 32) * 16 + r % 16 + ((r & 16) ? split : 0) : r;
        copy16(&sa16(make_coord(r,(k % 64) / 32),0,k / 64),
            w + (int64_t(e) * 320 + (valid ? m0 + source_row : 0)) * 1280 + (k0 + k) / 2,valid);
    }
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        int r = threadIdx.x;
        bool valid = m0 + r < 320;
        int split = m0 < 256 ? 64 : 32;
        int source_row = valid ? (r / 32) * 16 + r % 16 + ((r & 16) ? split : 0) : r;
        uint32_t destination = uint32_t(__cvta_generic_to_shared(
            reinterpret_cast<uint8_t*>(stage.sfa.begin()) + sf_offset(r,kb * 64,256)));
        const uint8_t* source = ws + int64_t(e) * 384 * 160
            + sf_offset(m0 + source_row,k0 + kb * 64,2560);
        int bytes = valid ? 4 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
            :: "r"(destination), "l"(source), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    auto* source = reinterpret_cast<const uint4*>(&stage);
    auto* destination = reinterpret_cast<uint4*>(packed + (int64_t(e) * 30 + tile) * WeightBytes);
    for (int i = threadIdx.x; i < WeightBytes / 16; i += 128) destination[i] = source[i];
}
__device__ __forceinline__ void prefetch(Stage& stage, uint64_t& full,
    const uint8_t* x, const uint8_t* xs, const uint8_t* tiled,
    int e, int m0, int chunk_len, int k0, const int* chunk_rows) {
    int producer = threadIdx.x - 64;
    auto sb = make_tensor(make_smem_ptr(stage.b.begin()), LB{});
    auto sb16 = recast<uint128_t>(sb);
    if (producer == 0) {
        const uint8_t* source = tiled + (int64_t(e) * 30 + (m0 / 128) * 10 + k0 / 256) * WeightBytes;
        if (m0 == 256) {
            set_barrier_transaction_bytes(full,10240);
            auto* destination = reinterpret_cast<uint8_t*>(&stage);
            // Each K=64 slab stores 64 valid rows followed by 64 zero rows.
            #pragma unroll
            for (int slab = 0; slab < 4; ++slab)
                SM90_BULK_COPY_G2S::copy(source + slab * 4096,&full,destination + slab * 4096,2048);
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

__device__ __forceinline__ void first_tile(Shared& sm, const uint8_t* x, const uint8_t* xs,
    const uint8_t* tiled, const float* gs, uint8_t* activation, uint8_t* activation_sf,
    const int* chunk_rows, int e, int chunk_len, int segment) {
    int m0 = segment * 128;
    Mma mma;
    auto cta = mma.get_slice(0);
    auto identity = make_identity_tensor(Shape<_128,_16>{});
    auto partition = cta.partition_C(identity);
    auto acc = cta.make_fragment_C(partition);
    auto tsa = make_tensor<typename Mma::FrgTypeSFA>(shape(LSA{}));
    auto tsb = make_tensor<typename Mma::FrgTypeSFB>(shape(LSB{}));
    if (threadIdx.x < 36)
        reinterpret_cast<uint4*>(activation)[threadIdx.x] = make_uint4(0,0,0,0);
    if (segment == 0) {
        #pragma unroll
        for (int slot = 0; slot < 2; ++slot)
            reinterpret_cast<uint4*>(sm.stages[slot].sfb.begin())[threadIdx.x] = make_uint4(0,0,0,0);
    }
    if (m0 == 256) {
        #pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            auto* words = reinterpret_cast<uint4*>(&sm.stages[slot]);
            #pragma unroll
            for (int slab = 0; slab < 4; ++slab)
                words[slab * 256 + 128 + threadIdx.x] = make_uint4(0,0,0,0);
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    acc.data() = sm.tmem;
    constexpr int acols = cutlass::detail::find_tmem_tensor_col_offset(decltype(acc){});
    constexpr int scols = cutlass::detail::find_tmem_tensor_col_offset(decltype(tsa){});
    static_assert(acols + 2 * scols <= 64);
    using U = SM100_UTCCP_4x32dp128bit_1cta;
    auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, acc);
    auto thread_copy = t2r.get_slice(threadIdx.x);
    auto coordinates = thread_copy.partition_D(partition);
    auto source = thread_copy.partition_S(acc);
    auto values = make_tensor<float>(shape(coordinates));
    {
        int iteration = segment;
        if (threadIdx.x >= 64) {
            #pragma unroll 1
            for (int tile = 0; tile < 10; ++tile) {
                int slot = tile % 2, cycle = iteration * 5 + tile / 2;
                if (tile >= 2) wait_barrier(sm.empty[slot], (cycle - 1) & 1);
                prefetch(sm.stages[slot],sm.full[slot],x,xs,tiled,e,m0,chunk_len,tile * 256,chunk_rows);
            }
        } else if (threadIdx.x < 32) {
            #pragma unroll 1
            for (int tile = 0; tile < 10; ++tile) {
                int slot = tile % 2, cycle = iteration * 5 + tile / 2;
                wait_barrier(sm.full[slot], cycle & 1);
                if (tile > 0) {
                    int previous = tile - 1;
                    wait_barrier(sm.empty[previous % 2],(iteration * 5 + previous / 2) & 1);
                }
                auto& stage = sm.stages[slot];
                auto sa = make_tensor(make_smem_ptr(stage.a.begin()), LA{});
                auto sb = make_tensor(make_smem_ptr(stage.b.begin()), LB{});
                auto sfa = make_tensor(make_smem_ptr(stage.sfa.begin()), LSA{});
                auto sfb = make_tensor(make_smem_ptr(stage.sfb.begin()), LSB{});
                auto ra = cta.make_fragment_A(sa);
                auto rb = cta.make_fragment_B(sb);
                tsa.data() = sm.tmem + acols;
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
                    // One elected lane issues the unchanged four K=64 products.
                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        auto sfa_k = tsa(_,_,kb), sfb_k = tsb(_,_,kb);
                        uint32_t a_sf = raw_pointer_cast(sfa_k.data());
                        uint32_t b_sf = raw_pointer_cast(sfb_k.data());
                        auto base_desc = UMMA::make_instr_desc_block_scaled<E,E,float,SF,
                            128,16,UMMA::Major::K,UMMA::Major::K>();
                        uint64_t idesc = UMMA::make_runtime_instr_desc_block_scaled<>(
                            base_desc,a_sf,b_sf);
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
                cutlass::arch::umma_arrive(&sm.empty[slot]);
            }
            wait_barrier(sm.empty[1], (iteration * 5 + 4) & 1);
        }
        __syncthreads();
        // The matrix instructions have finished with both stage buffers.
        copy(t2r, source, values);
        cutlass::arch::fence_view_async_tmem_load();
        float input_scale = gs[e];
        const float global = gs[EXPERT_COUNT];
        const float inv_6g = __frcp_rn(6.f * global);
        int split = m0 < 256 ? 64 : 32;
        #pragma unroll
        for (int i = 0; i < size(values); i += 2) {
            int m = get<0>(coordinates(i)), first_n = get<1>(coordinates(i));
            if (first_n < chunk_len) {
                bool first_half = (m & 16) == 0;
                int n = first_half ? first_n : get<1>(coordinates(i + 1));
                int d = (m / 32) * 16 + m % 16;
                float local = first_half ? values(i) : values(i + 1);
                float exchanged = first_half ? values(i + 1) : values(i);
                float paired = __shfl_xor_sync(0xffffffff,exchanged,16);
                float value = 0.f;
                if (n < chunk_len && d < split) {
                    float a = (first_half ? local : paired) * input_scale;
                    float b = first_half ? paired : local;
                    value = (a * __fdividef(1.f,1.f + __expf(-a))) * b * input_scale;
                }
                float maximum = fabsf(value);
                #pragma unroll
                for (int delta = 8; delta; delta >>= 1)
                    maximum = fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,delta,16));
                __nv_fp8_e4m3 scale(fminf(maximum * inv_6g,448.f));
                float inv_denom = __frcp_rn(fmaxf(float(scale) * global,1.e-20f));
                float magnitude = fminf(fabsf(value) * inv_denom,6.f);
                unsigned code = (magnitude > .25f) + (magnitude > .75f) + (magnitude > 1.25f)
                    + (magnitude > 1.75f) + (magnitude > 2.5f) + (magnitude > 3.5f) + (magnitude > 5.f);
                code |= value < 0.f ? 8 : 0;
                unsigned next = __shfl_down_sync(0xffffffff,code,1,16);
                if ((d & 1) == 0)
                    activation[n * 32 + d / 2] = code | (next << 4);
                if ((d & 15) == 0)
                    reinterpret_cast<__nv_fp8_e4m3*>(activation_sf)[n * 4 + d / 16] = scale;
            }
        }
        __syncthreads();
    }
}

using DownMma = Mma;
using DownTile = Shape<_128,_16,_192>;
using DownShapeA = decltype(partition_shape_A(DownMma{},Shape<_128,_192>{}));
using DownShapeB = decltype(partition_shape_B(DownMma{},Shape<_16,_192>{}));
using DownLA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{},DownShapeA{}));
using DownLB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{},DownShapeB{}));
using DownLSA = decltype(SC::deduce_smem_layoutSFA(DownMma{},DownTile{}));
using DownLSB = decltype(SC::deduce_smem_layoutSFB(DownMma{},DownTile{}));
struct alignas(256) DownWeight {
    alignas(128) ArrayEngine<E,cosize_v<DownLA>> a;
    alignas(128) ArrayEngine<SF,cosize_v<DownLSA>> sfa;
};
static_assert(offsetof(DownWeight,sfa) == 12288);
static_assert(sizeof(DownWeight) == 13824);
struct DownStorage {
    DownWeight weights[2];
    alignas(128) ArrayEngine<E,cosize_v<DownLB>> b;
    alignas(128) ArrayEngine<SF,cosize_v<DownLSB>> sfb;
};
constexpr int ActivationOffset = sizeof(Shared);
constexpr int SharedBytes = ActivationOffset + 3 * 16 * 36;
static_assert(sizeof(DownStorage) <= ActivationOffset);

__device__ __forceinline__ void load_down_weight(DownWeight& stage, uint64_t& ready,
    const uint8_t* tiled, int e, int tile) {
    if (threadIdx.x == 0) {
        set_barrier_transaction_bytes(ready,sizeof(DownWeight));
        SM90_BULK_COPY_G2S::copy(tiled + (int64_t(e) * 20 + tile) * 13824,
            &ready,&stage,sizeof(DownWeight));
    }
}

__device__ __forceinline__ void down_all(DownStorage& sm, uint32_t tmem,
    uint64_t* weights_ready, uint64_t* matrix_done,
    uint8_t* activation, uint8_t* activation_sf, const uint8_t* tiled,
    const int* chunk_slots, int e, int chunk_len, float* out) {
    DownMma mma;
    auto cta = mma.get_slice(0);
    auto partition = cta.partition_C(make_identity_tensor(Shape<_128,_16>{}));
    auto acc0 = cta.make_fragment_C(partition);
    auto acc1 = cta.make_fragment_C(partition);
    auto tsa = make_tensor<typename DownMma::FrgTypeSFA>(shape(DownLSA{}));
    auto tsb = make_tensor<typename DownMma::FrgTypeSFB>(shape(DownLSB{}));
    constexpr int acols = cutlass::detail::find_tmem_tensor_col_offset(decltype(acc0){});
    constexpr int scols = cutlass::detail::find_tmem_tensor_col_offset(decltype(tsa){});
    // Double-buffer the 16-column accumulator in the spare TMEM tail (`16 + 16 + 16 + 16 = 64`),
    // keeping 5 CTAs/SM occupancy while overlapping tile `t` UMMA with tile `t - 1` `t2r` stores.
    static_assert(acols * 2 + scols * 2 <= 64);
    acc0.data() = tmem;
    tsa.data() = tmem + acols;
    tsb.data() = tmem + acols + scols;
    acc1.data() = tmem + acols + 2 * scols;

    auto sb = make_tensor(make_smem_ptr(sm.b.begin()),DownLB{});
    auto sb16 = recast<uint128_t>(sb);
    auto rb = cta.make_fragment_B(sb);
    auto scb = make_tensor(make_smem_ptr(sm.sfb.begin()),filter_zeros(DownLSB{}));
    auto tcb = make_tensor(tsb.data(),filter_zeros(tsb.layout()));
    auto tca = make_tensor(tsa.data(),filter_zeros(tsa.layout()));
    using U = SM100_UTCCP_4x32dp128bit_1cta;
    auto cb = make_utccp_copy(U{},tcb);
    auto cbs = get_utccp_smem_desc_tensor<U>(cb.get_slice(0).partition_S(scb));
    auto cbd = cb.get_slice(0).partition_D(tcb);
    auto ca = make_utccp_copy(U{},tca);
    auto cad = ca.get_slice(0).partition_D(tca);

    // Prime both down-weight stages immediately while staging activation B and SFB.
    load_down_weight(sm.weights[0],weights_ready[0],tiled,e,0);
    load_down_weight(sm.weights[1],weights_ready[1],tiled,e,1);
    for (int i = threadIdx.x; i < sizeof(sm.sfb) / sizeof(uint4); i += 128)
        reinterpret_cast<uint4*>(sm.sfb.begin())[i] = make_uint4(0,0,0,0);
    if (threadIdx.x < 96) {
        int n = threadIdx.x / 6, k = threadIdx.x % 6 * 32;
        auto* segment = activation + (k / 64) * 16 * 36;
        uint4 packed = *reinterpret_cast<const uint4*>(segment + n * 32 + (k % 64) / 2);
        *reinterpret_cast<uint4*>(&sb16(make_coord(n,(k % 64) / 32),0,k / 64)) = packed;
    }
    __syncthreads();
    if (threadIdx.x < 48) {
        int n = threadIdx.x / 3, kb = threadIdx.x % 3;
        auto* segment = activation_sf + kb * 16 * 36;
        uint32_t scale = *reinterpret_cast<const uint32_t*>(segment + n * 4);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sm.sfb.begin())
            + sf_offset(n,kb * 64,192)) = scale;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32 && elect_one_sync()) copy(cb,cbs,cbd);

    auto t2r0 = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{},acc0);
    auto t2r1 = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{},acc1);
    auto slice0 = t2r0.get_slice(threadIdx.x);
    auto slice1 = t2r1.get_slice(threadIdx.x);
    auto coordinates = slice0.partition_D(partition);
    auto src0 = slice0.partition_S(acc0);
    auto src1 = slice1.partition_S(acc1);

    auto issue_down = [&](int slot, int buf) {
        auto sa = make_tensor(make_smem_ptr(sm.weights[slot].a.begin()),DownLA{});
        auto ra = cta.make_fragment_A(sa);
        auto sca = make_tensor(make_smem_ptr(sm.weights[slot].sfa.begin()),filter_zeros(DownLSA{}));
        auto cas = get_utccp_smem_desc_tensor<U>(ca.get_slice(0).partition_S(sca));
        if (elect_one_sync()) copy(ca,cas,cad);
        auto& acc = (buf == 0) ? acc0 : acc1;
        mma.accumulate_ = UMMA::ScaleOut::Zero;
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            gemm(mma.with(mma.accumulate_,tsa(_,_,kb),tsb(_,_,kb)),
                ra(_,_,kb),rb(_,_,kb),acc);
            mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&matrix_done[buf]);
    };

    auto store_tile = [&](int tile_idx, int buf) {
        auto values = make_tensor<float>(shape(coordinates));
        if (buf == 0) copy(t2r0,src0,values);
        else copy(t2r1,src1,values);
        cutlass::arch::fence_view_async_tmem_load();
        #pragma unroll
        for (int i = 0; i < size(values); ++i) {
            int m = get<0>(coordinates(i)), n = get<1>(coordinates(i));
            if (n < chunk_len) {
                int output_slot = chunk_slots[n];
                out[int64_t(output_slot) * 2560 + tile_idx * 128 + m] = values(i);
            }
        }
    };

    if (threadIdx.x < 32) {
        wait_barrier(weights_ready[0],0);
        issue_down(0,0);
    }

    // Overlapped loop: tile `t` UMMA into `acc[t & 1]` and tile `t + 1` TMA load into the freed
    // weight stage run concurrently with `t2r` + HBM stores of tile `t - 1` from `acc[(t - 1) & 1]`.
    #pragma unroll 1
    for (int tile = 1; tile < 20; ++tile) {
        const int prev = tile - 1;
        const int prev_buf = prev & 1;
        const int prev_phase = (prev >> 1) & 1;
        const int slot = tile & 1;
        const int w_phase = (tile >> 1) & 1;

        wait_barrier(matrix_done[prev_buf], prev_phase);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        if (tile + 1 < 20)
            load_down_weight(sm.weights[1 - slot], weights_ready[1 - slot], tiled, e, tile + 1);
        if (threadIdx.x < 32) {
            wait_barrier(weights_ready[slot], w_phase);
            issue_down(slot, slot);
        }

        store_tile(prev, prev_buf);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
    }

    wait_barrier(matrix_done[1], (19 >> 1) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    store_tile(19, 1);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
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
    // stored temporarily in `storage` before `first_tile` uses it, splitting skewed hot experts
    // across independent 64-col TMEM CTAs instead of serializing `n0 = 0, 16, 32, ...` on one SM.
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

    auto& sm = *reinterpret_cast<Shared*>(storage);
    auto& down = *reinterpret_cast<DownStorage*>(storage);
    auto* activation = storage + ActivationOffset;
    auto* scales = activation + 16 * 32;
    __shared__ uint64_t weights_ready[2], matrix_done[2];
    TMEM::Allocator1Sm allocator;
    if (tid < 32) {
        allocator.allocate(64,&sm.tmem);
        allocator.release_allocation_lock();
    }
    if (tid == 0) {
        for (int slot = 0; slot < 2; ++slot) {
            initialize_barrier(sm.full[slot],65);
            initialize_barrier(sm.empty[slot],1);
        }
        initialize_barrier(weights_ready[0],1);
        initialize_barrier(weights_ready[1],1);
        initialize_barrier(matrix_done[0],1);
        initialize_barrier(matrix_done[1],1);
    }
    __syncthreads();
    #pragma unroll 1
    for (int segment = 0; segment < 3; ++segment)
        first_tile(sm,x,xs,first_weights,gs,activation + segment * 16 * 36,
            scales + segment * 16 * 36,chunk_rows,e,chunk_len,segment);
    down_all(down,sm.tmem,weights_ready,matrix_done,
        activation,scales,down_weights,chunk_slots,e,chunk_len,out);
    if (tid < 32) allocator.free(sm.tmem,64);
#endif  // __CUDA_ARCH_FEAT_SM100_ALL
}
} // namespace fused_fp4

cudaError_t qsa_pack_first_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* packed,
    cudaStream_t stream) {
    fused_fp4::pack_first_tiles_kernel<<<dim3(512, 30), 128, 0, stream>>>(w, ws, packed);
    return cudaGetLastError();
}

cudaError_t qsa_expert_fused(const uint8_t* a, const uint8_t* sfa, const uint8_t* first_tiled,
    const uint8_t* down_tiled, const int* counts, const int* active, const float* first_scales,
    int groups, const int* route_rows, const int* route_slots, int rows, float* out,
    cudaStream_t stream) {
    cudaFuncAttributes func_attr{};
    cudaError_t status = cudaFuncGetAttributes(&func_attr, fused_fp4::expert_fused_kernel);
    if (status != cudaSuccess) return status;
    if (func_attr.maxDynamicSharedSizeBytes < fused_fp4::SharedBytes) {
        status = cudaFuncSetAttribute(fused_fp4::expert_fused_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, fused_fp4::SharedBytes);
        if (status != cudaSuccess) return status;
    }
    status = cudaFuncSetAttribute(fused_fp4::expert_fused_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (status != cudaSuccess) return status;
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
