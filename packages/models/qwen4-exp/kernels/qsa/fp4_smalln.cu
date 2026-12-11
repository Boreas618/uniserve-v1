// Small-token expert down projection using native SM100 NVFP4 instructions.
// The CuTe fragment/allocator sequence follows NVIDIA's Blackwell C++ tutorial.
//
// The first product's partial sums hold an expert's rows per segment gate first, then up
// (`[.., EXPERT_ROWS]`, the last segment's `EXPERT_LAST` gate and `EXPERT_LAST` up rows, then
// rows no kernel reads). The second product's K is `qsa::DOWN_K`, the expert's `qsa::ED` columns
// padded to whole 64-value steps: the activation's padded columns are quantized from 0 (zero codes
// under a zero scale) and the packed weights hold zero codes and zero scales there (`pack.cuh`), so
// a padded column adds exactly zero.
#include "fp4.h"
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cuda_fp8.h>
#include <cooperative_groups.h>

namespace smalln {
using namespace cute;
using E = cutlass::float_e2m1_t;
using SF = cutlass::float_ue4m3_t;
using Mma = decltype(make_tiled_mma(SM100_MMA_MXF4_SS<E,E,float,SF,128,8,16,
    UMMA::Major::K,UMMA::Major::K>{}));
template<int K>
struct Configuration {
using Tile = Shape<_128,_8,Int<K>>;
using ShapeA = decltype(partition_shape_A(Mma{}, Shape<_128,Int<K>>{}));
using ShapeB = decltype(partition_shape_B(Mma{}, Shape<_8,Int<K>>{}));
using LA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{}, ShapeA{}));
using LB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW32_Atom<E>{}, ShapeB{}));
using SC = cutlass::detail::Sm1xxBlockScaledConfig<16>;
using LSA = decltype(SC::deduce_smem_layoutSFA(Mma{}, Tile{}));
using LSB = decltype(SC::deduce_smem_layoutSFB(Mma{}, Tile{}));
struct Shared {
    alignas(128) ArrayEngine<E,cosize_v<LA>> a;
    alignas(128) ArrayEngine<E,cosize_v<LB>> b;
    alignas(128) ArrayEngine<SF,cosize_v<LSA>> sfa;
    alignas(128) ArrayEngine<SF,cosize_v<LSB>> sfb;
    alignas(16) uint64_t barrier;
    alignas(16) uint32_t tmem;
};
};

// Raw bulk tiles use a fixed SW32 phase. Both the packing buffer and every
// destination tile start on a 256-byte boundary.
struct alignas(256) DownShared : Configuration<qsa::DOWN_K>::Shared {};
static_assert(sizeof(DownShared) % 256 == 0);

template<int K>
__device__ __forceinline__ int sf_offset(int row, int k) {
    return (row / 128) * (K * 8) + (k / 64) * 512 + (row % 32) * 16
        + (row % 128 / 32) * 4 + (k / 16) % 4;
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid = true) {
    uint32_t address = uint32_t(__cvta_generic_to_shared(dst));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(address), "l"(src), "r"(bytes) : "memory");
}

template<int K, bool Activate = false, bool BulkFull = false, bool SplitK = false>
__device__ __forceinline__ void projection_body(const uint8_t* x, const uint8_t* xs, const uint8_t* w,
    const uint8_t* ws, const int* counts, const int* active, float* out,
    int rp, int width, const float* gs, uint8_t* activation, uint8_t* activation_sf,
    const uint8_t* tiled = nullptr, const int* route_rows = nullptr, int rows = 0,
    const int* route_slots = nullptr) {
    if constexpr (BulkFull && !SplitK) cudaTriggerProgrammaticLaunchCompletion();
    int group = blockIdx.y;
    if (group >= counts[512]) return;
    int e = active[group], count = counts[e];
    int split_k = SplitK ? blockIdx.x % 2 : 0;
    int m0 = (SplitK ? blockIdx.x / 2 : blockIdx.x) * 128;
    constexpr int GlobalK = BulkFull ? 2560 : K;
    using Config = Configuration<K>;
    using LA = typename Config::LA;
    using LB = typename Config::LB;
    using LSA = typename Config::LSA;
    using LSB = typename Config::LSB;
    extern __shared__ __align__(128) uint8_t storage[];
    auto& sm = *reinterpret_cast<typename Config::Shared*>(storage);
    float* tile_output = reinterpret_cast<float*>(storage + sizeof(typename Config::Shared));
    Mma mma;
    auto cta = mma.get_slice(0);
    auto sa = make_tensor(make_smem_ptr(sm.a.begin()), LA{});
    auto sb = make_tensor(make_smem_ptr(sm.b.begin()), LB{});
    auto sa16 = recast<uint128_t>(sa);
    auto sb16 = recast<uint128_t>(sb);
    auto sfa = make_tensor(make_smem_ptr(sm.sfa.begin()), LSA{});
    auto sfb = make_tensor(make_smem_ptr(sm.sfb.begin()), LSB{});
    auto ra = cta.make_fragment_A(sa);
    auto rb = cta.make_fragment_B(sb);
    auto identity = make_identity_tensor(Shape<_128,_8>{});
    auto partition = cta.partition_C(identity);
    auto acc = cta.make_fragment_C(partition);
    auto tsa = make_tensor<typename Mma::FrgTypeSFA>(shape(LSA{}));
    auto tsb = make_tensor<typename Mma::FrgTypeSFB>(shape(LSB{}));
    constexpr int columns = K == qsa::DOWN_K ? 64 : (SplitK ? 256 : 512);
    TMEM::Allocator1Sm allocator;
    if (threadIdx.x < 32) allocator.allocate(columns, &sm.tmem);
    if (threadIdx.x == 0) initialize_barrier(sm.barrier, 1);
    __syncthreads();
    acc.data() = sm.tmem;
    tsa.data() = acc.data().get() + cutlass::detail::find_tmem_tensor_col_offset(acc);
    tsb.data() = tsa.data().get() + cutlass::detail::find_tmem_tensor_col_offset(tsa);
    if (threadIdx.x < 32) allocator.release_allocation_lock();

    auto sca = make_tensor(sfa.data(), filter_zeros(sfa.layout()));
    auto scb = make_tensor(sfb.data(), filter_zeros(sfb.layout()));
    auto tca = make_tensor(tsa.data(), filter_zeros(tsa.layout()));
    auto tcb = make_tensor(tsb.data(), filter_zeros(tsb.layout()));
    using U = SM100_UTCCP_4x32dp128bit_1cta;
    auto ca = make_utccp_copy(U{}, tca);
    auto cb = make_utccp_copy(U{}, tcb);
    auto cas = get_utccp_smem_desc_tensor<U>(ca.get_slice(0).partition_S(sca));
    auto cbs = get_utccp_smem_desc_tensor<U>(cb.get_slice(0).partition_S(scb));
    auto cad = ca.get_slice(0).partition_D(tca);
    auto cbd = cb.get_slice(0).partition_D(tcb);
    auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b8x{}, acc);
    auto thread_copy = t2r.get_slice(threadIdx.x);
    auto coordinates = thread_copy.partition_D(partition);
    auto source = thread_copy.partition_S(acc);
    auto values = make_tensor<float>(shape(coordinates));

    if constexpr (BulkFull) {
        static_assert(K == 2560 || (SplitK && K == 1280));
        if (threadIdx.x == 0) {
            const uint8_t* source = tiled + (int64_t(e) * qsa::EXPERT_SEGMENTS + m0 / 128) * 184320;
            constexpr int ABytes = 128 * K / 2, SFBytes = 128 * K / 16;
            set_barrier_transaction_bytes(sm.barrier,ABytes + SFBytes);
            SM90_BULK_COPY_G2S::copy(source + split_k * ABytes,&sm.barrier,&sm,ABytes);
            SM90_BULK_COPY_G2S::copy(source + 163840 + split_k * SFBytes,&sm.barrier,sm.sfa.begin(),SFBytes);
        }
    } else {
        // Both operands retain the packed FP4 representation.
        for (int i = threadIdx.x; i < 128 * (K / 32); i += 128) {
            int r = i / (K / 32), k = (i % (K / 32)) * 32;
            bool valid = m0 + r < width;
            copy16(&sa16(make_coord(r, (k % 64) / 32), 0, k / 64),
                w + (int64_t(e) * width + (valid ? m0 + r : 0)) * (K / 2) + k / 2, valid);
        }
        int padded_width = (width + 127) / 128 * 128;
        for (int i = threadIdx.x; i < K / 2; i += 128)
            copy16(reinterpret_cast<uint8_t*>(sm.sfa.begin()) + i * 16,
                ws + int64_t(e) * padded_width * (K / 16) + (m0 / 128) * (K * 8) + i * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    int phase = BulkFull ? 1 : 0;
    for (int n0 = 0; n0 < count; n0 += 8) {
        for (int i = threadIdx.x; i < 8 * (K / 32); i += 128) {
            int r = i / (K / 32), k = (i % (K / 32)) * 32;
            bool valid = n0 + r < count;
            int64_t source_row = int64_t(e) * rp + (valid ? n0 + r : 0);
            if constexpr (BulkFull) source_row = valid ? route_rows[e * rows + n0 + r] : 0;
            auto* src = x + source_row * (GlobalK / 2) + (split_k * K + k) / 2;
            copy16(&sb16(make_coord(r, (k % 64) / 32), 0, k / 64), src, valid);
        }
        if constexpr (SplitK) {
            // Each aligned group holds the same K scales for rows r, r+32,
            // r+64, and r+96. Only the first eight rows carry input values.
            // A wide store writes the live word and all three padding words.
            int r = threadIdx.x % 32;
            bool valid = r < 8 && n0 + r < count;
            int64_t source_row = valid ? route_rows[e * rows + n0 + r] : 0;
            #pragma unroll
            for (int j = 0; j < K / 256; ++j) {
                int kb = (threadIdx.x / 32) * (K / 256) + j;
                uint32_t scales = 0;
                if (valid)
                    scales = *reinterpret_cast<const uint32_t*>(xs + source_row * (GlobalK / 16)
                        + split_k * (K / 16) + kb * 4);
                *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.sfb.begin())
                    + sf_offset<K>(r,kb * 64)) = make_uint4(scales,0,0,0);
            }
        } else {
        #pragma unroll
        for (int kb = 0; kb < K / 64; ++kb) {
            int r = threadIdx.x;
            uint32_t scales = 0;
            if (r < 8 && n0 + r < count) {
                int64_t source_row = int64_t(e) * rp + n0 + r;
                if constexpr (BulkFull) source_row = route_rows[e * rows + n0 + r];
                scales = *reinterpret_cast<const uint32_t*>(xs + source_row * (GlobalK / 16)
                    + split_k * (K / 16) + kb * 4);
            }
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sm.sfb.begin()) + sf_offset<K>(r, kb * 64)) = scales;
        }
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if constexpr (BulkFull) {
            if (n0 == 0) wait_barrier(sm.barrier,0);
        }
        if (threadIdx.x < 32) {
            if (elect_one_sync()) {
                copy(ca, cas, cad);
                copy(cb, cbs, cbd);
            }
            mma.accumulate_ = UMMA::ScaleOut::Zero;
            #pragma unroll
            for (int kb = 0; kb < K / 64; ++kb) {
                gemm(mma.with(mma.accumulate_, tsa(_,_,kb), tsb(_,_,kb)),
                    ra(_,_,kb), rb(_,_,kb), acc);
                mma.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sm.barrier);
        }
        wait_barrier(sm.barrier, phase);
        phase ^= 1;
        copy(t2r, source, values);
        #pragma unroll
        for (int i = 0; i < size(values); ++i) {
            int m = get<0>(coordinates(i)), n = get<1>(coordinates(i));
            if constexpr (BulkFull) {
                int split = qsa::expert_split(m0);
                if (m < 2 * split) m = (m / 32) * 16 + m % 16 + ((m & 16) ? split : 0);
            }
            if constexpr (Activate) tile_output[n * 128 + m] = values(i);
            else if constexpr (SplitK) {
                if (n0 + n < count && m0 + m < width)
                    out[((int64_t(group) * 2 + split_k) * rows + n0 + n) * qsa::EXPERT_ROWS + m0 + m]
                        = values(i);
            } else if (n0 + n < count && m0 + m < width)
                    out[(int64_t(e) * rp + n0 + n) * width + m0 + m] = values(i);
        }
        __syncthreads();
        if constexpr (Activate) {
            float input_scale = gs[e];
            const float global = gs[EXPERT_COUNT];
            int d = threadIdx.x % 64, d0 = (m0 / 128) * 64;
            int split = qsa::expert_split(m0);
            #pragma unroll 1
            for (int n = threadIdx.x / 64; n < 8 && n0 + n < count; n += 2) {
                float value = 0.f;
                if (n0 + n < count && d < split) {
                    float a = tile_output[n * 128 + d] * input_scale;
                    value = (a * __fdividef(1.f,1.f + __expf(-a)))
                        * tile_output[n * 128 + d + split] * input_scale;
                }
                float maximum = fabsf(value);
                #pragma unroll
                for (int delta = 8; delta; delta >>= 1)
                    maximum = fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,delta,16));
                __nv_fp8_e4m3 scale(fminf(maximum / 6.f / global,448.f));
                float magnitude = fminf(fabsf(value) / fmaxf(float(scale) * global,1.e-20f),6.f);
                unsigned code = (magnitude > .25f) + (magnitude > .75f) + (magnitude > 1.25f)
                    + (magnitude > 1.75f) + (magnitude > 2.5f) + (magnitude > 3.5f) + (magnitude > 5.f);
                code |= value < 0.f ? 8 : 0;
                unsigned next = __shfl_down_sync(0xffffffff,code,1);
                if (n0 + n < count) {
                    int64_t output_row = int64_t(e) * rp + n0 + n;
                    if constexpr (BulkFull) output_row = route_slots[e * rows + n0 + n];
                    if ((d & 1) == 0)
                        activation[output_row * (qsa::DOWN_K / 2) + (d0 + d) / 2] = code | (next << 4);
                    if ((d & 15) == 0)
                        reinterpret_cast<__nv_fp8_e4m3*>(activation_sf)[output_row * (qsa::DOWN_K / 16)
                            + (d0 + d) / 16] = scale;
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < 32) allocator.free(sm.tmem, columns);
}
template<int K, bool Activate = false, bool BulkFull = false>
__global__ void projection_kernel(const uint8_t* x, const uint8_t* xs, const uint8_t* w,
    const uint8_t* ws, const int* counts, const int* active, float* out,
    int rp, int width, const float* gs, uint8_t* activation, uint8_t* activation_sf,
    const uint8_t* tiled = nullptr, const int* route_rows = nullptr, int rows = 0,
    const int* route_slots = nullptr) {
    projection_body<K,Activate,BulkFull>(x,xs,w,ws,counts,active,out,rp,width,gs,
        activation,activation_sf,tiled,route_rows,rows,route_slots);
}

__global__ __launch_bounds__(128,2) void first_split_kernel(
    const uint8_t* x, const uint8_t* xs, const uint8_t* tiled,
    const int* counts, const int* active, const float* gs,
    const int* route_rows, const int* route_slots, int rows,
    float* partial, uint8_t* activation, uint8_t* activation_sf) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    projection_body<1280,false,true,true>(x,xs,nullptr,nullptr,counts,active,partial,
        128,2 * qsa::ED,gs,nullptr,nullptr,tiled,route_rows,rows,route_slots);
}

// Adjacent output tiles share routing metadata and the packed activation tile.
template<int Parts, bool Bulk = false, bool PrefetchScales = false, bool FromPartials = false>
__global__ void down_wide_kernel(const uint8_t* x, const uint8_t* xs, const uint8_t* w,
    const uint8_t* ws, const int* counts, const int* active, float* out, int rp, int width,
    const uint8_t* tiled = nullptr, const int* route_slots = nullptr, int rows = 0,
    const float* first_scales = nullptr, const float* first_partials = nullptr) {
    // A bulk launch is a programmatic dependent of the first projection. The routing metadata
    // (`counts`, `active`, `route_slots`) is the step's, read only after the dependency wait like
    // the routed activations, and the expert's weights, which it names, are copied after it.
    if constexpr (Bulk) {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
    }
    int group = blockIdx.y;
    if (group >= counts[512]) return;
    int e = active[group], count = counts[e], m0 = blockIdx.x * (128 * Parts);
    using C = Configuration<qsa::DOWN_K>;
    using LA = C::LA; using LB = C::LB; using LSA = C::LSA; using LSB = C::LSB;
    __shared__ std::conditional_t<Bulk,DownShared,typename C::Shared> sm[Parts];
    __shared__ uint64_t weights_ready;
    Mma mma;
    auto cta = mma.get_slice(0);
    auto identity = make_identity_tensor(Shape<_128,_8>{});
    auto partition = cta.partition_C(identity);
    auto acc = cta.make_fragment_C(partition);
    auto tsa = make_tensor<typename Mma::FrgTypeSFA>(shape(LSA{}));
    auto tsb = make_tensor<typename Mma::FrgTypeSFB>(shape(LSB{}));
    constexpr int acols = cutlass::detail::find_tmem_tensor_col_offset(decltype(acc){});
    constexpr int scols = cutlass::detail::find_tmem_tensor_col_offset(decltype(tsa){});
    constexpr int columns = Parts == 2 ? 64 : 128;
    static_assert(Parts * acols + (Parts + 1) * scols <= columns);
    TMEM::Allocator1Sm allocator;
    if (threadIdx.x < 32) allocator.allocate(columns,&sm[0].tmem);
    if (threadIdx.x == 0) {
        initialize_barrier(sm[0].barrier,1);
        if constexpr (Bulk) initialize_barrier(weights_ready,1);
    }
    if constexpr (PrefetchScales) {
        // The B scales' 128 atom rows of `DOWN_K / 16` bytes, `DOWN_K / 2` 16-byte words.
        if (threadIdx.x < qsa::DOWN_K / 2)
            reinterpret_cast<uint4*>(sm[0].sfb.begin())[threadIdx.x] = make_uint4(0,0,0,0);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if constexpr (FromPartials) {
        for (int i = threadIdx.x; i < sizeof(sm[0].b) / sizeof(uint4); i += 128)
            reinterpret_cast<uint4*>(&sm[0].b)[i] = make_uint4(0,0,0,0);
    }
    __syncthreads();
    if (threadIdx.x < 32) allocator.release_allocation_lock();
    tsb.data() = sm[0].tmem + Parts * acols + Parts * scols;
    auto sb = make_tensor(make_smem_ptr(sm[0].b.begin()),LB{});
    auto sb16 = recast<uint128_t>(sb);
    auto rb = cta.make_fragment_B(sb);
    auto sfb = make_tensor(make_smem_ptr(sm[0].sfb.begin()),LSB{});
    auto scb = make_tensor(sfb.data(),filter_zeros(sfb.layout()));
    auto tcb = make_tensor(tsb.data(),filter_zeros(tsb.layout()));
    using U = SM100_UTCCP_4x32dp128bit_1cta;
    auto cb = make_utccp_copy(U{},tcb);
    auto cbs = get_utccp_smem_desc_tensor<U>(cb.get_slice(0).partition_S(scb));
    auto cbd = cb.get_slice(0).partition_D(tcb);
    if constexpr (Bulk) {
        if (threadIdx.x == 0) {
            set_barrier_transaction_bytes(weights_ready,Parts * qsa::DOWN_TILE_BYTES);
            #pragma unroll
            for (int part = 0; part < Parts; ++part) {
                const uint8_t* source = tiled
                    + (int64_t(e) * 20 + m0 / 128 + part) * qsa::DOWN_TILE_BYTES;
                SM90_BULK_COPY_G2S::copy(source,&weights_ready,&sm[part],qsa::DOWN_VALUE_BYTES);
                SM90_BULK_COPY_G2S::copy(source + qsa::DOWN_VALUE_BYTES,&weights_ready,
                    sm[part].sfa.begin(),qsa::DOWN_SCALE_BYTES);
            }
        }
    } else {
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            auto sa = make_tensor(make_smem_ptr(sm[part].a.begin()),LA{});
            auto sa16 = recast<uint128_t>(sa);
            #pragma unroll
            for (int i = threadIdx.x; i < 128 * (qsa::DOWN_K / 32); i += 128) {
                int r = i / (qsa::DOWN_K / 32), k = i % (qsa::DOWN_K / 32) * 32;
                copy16(&sa16(make_coord(r,(k % 64) / 32),0,k / 64),
                    w + (int64_t(e) * width + m0 + part * 128 + r) * (qsa::DOWN_K / 2) + k / 2);
            }
            if (threadIdx.x < qsa::DOWN_K / 2)
                copy16(reinterpret_cast<uint8_t*>(sm[part].sfa.begin()) + threadIdx.x * 16,
                    ws + int64_t(e) * width * (qsa::DOWN_K / 16)
                        + (m0 / 128 + part) * qsa::DOWN_SCALE_BYTES + threadIdx.x * 16);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    int lane = threadIdx.x % 32, route_slot = 0;
    if constexpr (Bulk && PrefetchScales) {
        if (lane < 8 && lane < count) {
            const int* address = route_slots + e * rows + lane;
            asm volatile("ld.global.b32 %0, [%1];" : "=r"(route_slot) : "l"(address) : "memory");
        }
    }
    float first_input_scale = 0.f;
    if constexpr (FromPartials) first_input_scale = first_scales[e];
    int phase = 0;
    for (int n0 = 0; n0 < count; n0 += 8) {
        if constexpr (Bulk && PrefetchScales) {
            if (n0 > 0 && lane < 8 && n0 + lane < count)
                route_slot = route_slots[e * rows + n0 + lane];
        }
        if constexpr (FromPartials) {
            auto sb8 = recast<uint8_t>(sb);
            const float global = first_scales[EXPERT_COUNT];
            for (int n = n0; n < count && n < n0 + 8; ++n) {
                // Columns `ED .. DOWN_K - 1` are padding: quantized from 0, each 16-column group
                // of them a zero scale over zero codes (`ED` is a multiple of 16).
                int d = threadIdx.x * 2;
                if (d < qsa::DOWN_K) {
                    float value[2] = {};
                    if (d < qsa::ED) {
                        int tile = d / 64, within = d % 64;
                        int split = tile < qsa::EXPERT_SEGMENTS - 1 ? 64 : qsa::EXPERT_LAST;
                        const float* p0 = first_partials
                            + (int64_t(group) * 2 * rows + n) * qsa::EXPERT_ROWS + tile * 128;
                        const float* p1 = p0 + rows * qsa::EXPERT_ROWS;
                        float2 a0 = *reinterpret_cast<const float2*>(p0 + within);
                        float2 a1 = *reinterpret_cast<const float2*>(p1 + within);
                        float2 b0 = *reinterpret_cast<const float2*>(p0 + within + split);
                        float2 b1 = *reinterpret_cast<const float2*>(p1 + within + split);
                        float ax = (a0.x + a1.x) * first_input_scale;
                        float ay = (a0.y + a1.y) * first_input_scale;
                        value[0] = (ax * __fdividef(1.f,1.f + __expf(-ax))) * (b0.x + b1.x) * first_input_scale;
                        value[1] = (ay * __fdividef(1.f,1.f + __expf(-ay))) * (b0.y + b1.y) * first_input_scale;
                    }
                    float maximum = fmaxf(fabsf(value[0]),fabsf(value[1]));
                    #pragma unroll
                    for (int delta = 4; delta; delta >>= 1)
                        maximum = fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,delta,8));
                    __nv_fp8_e4m3 scale(fminf(maximum / 6.f / global,448.f));
                    unsigned code[2];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float magnitude = fminf(fabsf(value[j]) / fmaxf(float(scale) * global,1.e-20f),6.f);
                        code[j] = (magnitude > .25f) + (magnitude > .75f) + (magnitude > 1.25f)
                            + (magnitude > 1.75f) + (magnitude > 2.5f) + (magnitude > 3.5f) + (magnitude > 5.f);
                        code[j] |= value[j] < 0.f ? 8 : 0;
                    }
                    sb8(make_coord(n - n0,(d % 64) / 2),0,d / 64) = code[0] | (code[1] << 4);
                    if ((d & 15) == 0)
                        reinterpret_cast<__nv_fp8_e4m3*>(sm[0].sfb.begin())[sf_offset<qsa::DOWN_K>(n - n0,d)]
                            = scale;
                }
            }
        } else {
        int activation_slot = 0;
        if constexpr (PrefetchScales)
            activation_slot = __shfl_sync(0xffffffff,route_slot,(threadIdx.x / (qsa::DOWN_K / 32)) % 8);
        if (threadIdx.x < 8 * (qsa::DOWN_K / 32)) {
            int r = threadIdx.x / (qsa::DOWN_K / 32), k = threadIdx.x % (qsa::DOWN_K / 32) * 32;
            bool valid = n0 + r < count;
            int64_t source_row = int64_t(e) * rp + (valid ? n0 + r : 0);
            if constexpr (Bulk) {
                if constexpr (PrefetchScales) source_row = valid ? activation_slot : 0;
                else source_row = valid ? route_slots[e * rows + n0 + r] : 0;
            }
            copy16(&sb16(make_coord(r,(k % 64) / 32),0,k / 64),
                x + source_row * (qsa::DOWN_K / 2) + k / 2,valid);
        }
        if constexpr (PrefetchScales) {
            int scale_slot = __shfl_sync(0xffffffff,route_slot,(threadIdx.x / qsa::EXPERT_SEGMENTS) % 8);
            if (threadIdx.x < 8 * qsa::EXPERT_SEGMENTS) {
                int r = threadIdx.x / qsa::EXPERT_SEGMENTS, kb = threadIdx.x % qsa::EXPERT_SEGMENTS;
                bool valid = n0 + r < count;
                int64_t source_row = int64_t(e) * rp + (valid ? n0 + r : 0);
                if constexpr (Bulk) source_row = valid ? scale_slot : 0;
                uint32_t destination = uint32_t(__cvta_generic_to_shared(
                    reinterpret_cast<uint8_t*>(sm[0].sfb.begin()) + sf_offset<qsa::DOWN_K>(r,kb * 64)));
                const uint8_t* source = xs + source_row * (qsa::DOWN_K / 16) + kb * 4;
                int bytes = valid ? 4 : 0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                    :: "r"(destination),"l"(source),"r"(bytes) : "memory");
            }
        } else {
            #pragma unroll
            for (int kb = 0; kb < qsa::DOWN_K / 64; ++kb) {
                int r = threadIdx.x;
                uint32_t scales = 0;
                if (r < 8 && n0 + r < count) {
                    int64_t source_row = int64_t(e) * rp + n0 + r;
                    if constexpr (Bulk) source_row = route_slots[e * rows + n0 + r];
                    scales = *reinterpret_cast<const uint32_t*>(
                        xs + source_row * (qsa::DOWN_K / 16) + kb * 4);
                }
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sm[0].sfb.begin())
                    + sf_offset<qsa::DOWN_K>(r,kb * 64)) = scales;
            }
        }
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if constexpr (Bulk) {
            if (n0 == 0) wait_barrier(weights_ready,0);
        }
        if (threadIdx.x < 32) {
            if (elect_one_sync()) copy(cb,cbs,cbd);
            #pragma unroll
            for (int part = 0; part < Parts; ++part) {
                acc.data() = sm[0].tmem + part * acols;
                tsa.data() = sm[0].tmem + Parts * acols + part * scols;
                auto sa = make_tensor(make_smem_ptr(sm[part].a.begin()),LA{});
                auto ra = cta.make_fragment_A(sa);
                auto sfa = make_tensor(make_smem_ptr(sm[part].sfa.begin()),LSA{});
                auto sca = make_tensor(sfa.data(),filter_zeros(sfa.layout()));
                auto tca = make_tensor(tsa.data(),filter_zeros(tsa.layout()));
                auto ca = make_utccp_copy(U{},tca);
                auto cas = get_utccp_smem_desc_tensor<U>(ca.get_slice(0).partition_S(sca));
                auto cad = ca.get_slice(0).partition_D(tca);
                if (elect_one_sync()) copy(ca,cas,cad);
                mma.accumulate_ = UMMA::ScaleOut::Zero;
                #pragma unroll
                for (int kb = 0; kb < qsa::DOWN_K / 64; ++kb) {
                    gemm(mma.with(mma.accumulate_,tsa(_,_,kb),tsb(_,_,kb)),ra(_,_,kb),rb(_,_,kb),acc);
                    mma.accumulate_ = UMMA::ScaleOut::One;
                }
            }
            cutlass::arch::umma_arrive(&sm[0].barrier);
        }
        wait_barrier(sm[0].barrier,phase);
        phase ^= 1;
        #pragma unroll
        for (int part = 0; part < Parts; ++part) {
            acc.data() = sm[0].tmem + part * acols;
            auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b8x{},acc);
            auto thread_copy = t2r.get_slice(threadIdx.x);
            auto coordinates = thread_copy.partition_D(partition);
            auto values = make_tensor<float>(shape(coordinates));
            copy(t2r,thread_copy.partition_S(acc),values);
            #pragma unroll
            for (int i = 0; i < size(values); ++i) {
                int m = get<0>(coordinates(i)), n = get<1>(coordinates(i));
                int output_slot = 0;
                if constexpr (PrefetchScales) output_slot = __shfl_sync(0xffffffff,route_slot,n);
                if (n0 + n < count) {
                    int64_t output_row = int64_t(e) * rp + n0 + n;
                    if constexpr (Bulk) {
                        if constexpr (PrefetchScales) output_row = output_slot;
                        else output_row = route_slots[e * rows + n0 + n];
                    }
                    out[output_row * width + m0 + part * 128 + m] = values(i);
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < 32) allocator.free(sm[0].tmem,columns);
}

__global__ void pack_down_tiles_kernel(const uint8_t* w, const uint8_t* ws, uint8_t* tiled) {
    // A tile: 128 rows of `DOWN_K` FP4 values in the SW32 K-major layout (`DOWN_VALUE_BYTES`), then
    // their swizzled scales (`DOWN_SCALE_BYTES`, `DOWN_K / 2` 16-byte words). The repacked rows
    // already carry the zero codes and zero scales of the padded K columns.
    constexpr int Values = qsa::DOWN_VALUE_BYTES / 16, Scales = qsa::DOWN_K / 2;
    using C = Configuration<qsa::DOWN_K>;
    int e = blockIdx.x, m0 = blockIdx.y * 128;
    __shared__ DownShared sm;
    auto sa = make_tensor(make_smem_ptr(sm.a.begin()),C::LA{});
    auto sa16 = recast<uint128_t>(sa);
    #pragma unroll
    for (int i = threadIdx.x; i < 128 * (qsa::DOWN_K / 32); i += 128) {
        int r = i / (qsa::DOWN_K / 32), k = i % (qsa::DOWN_K / 32) * 32;
        copy16(&sa16(make_coord(r,(k % 64) / 32),0,k / 64),
            w + (int64_t(e) * 2560 + m0 + r) * (qsa::DOWN_K / 2) + k / 2);
    }
    if (threadIdx.x < Scales)
        copy16(reinterpret_cast<uint8_t*>(sm.sfa.begin()) + threadIdx.x * 16,
            ws + int64_t(e) * 2560 * (qsa::DOWN_K / 16) + (m0 / 128) * qsa::DOWN_SCALE_BYTES
                + threadIdx.x * 16);
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    auto* source = reinterpret_cast<const uint4*>(&sm);
    auto* destination = reinterpret_cast<uint4*>(
        tiled + (int64_t(e) * 20 + blockIdx.y) * qsa::DOWN_TILE_BYTES);
    #pragma unroll
    for (int i = threadIdx.x; i < Values; i += 128) destination[i] = source[i];
    if (threadIdx.x < Scales)
        destination[Values + threadIdx.x] = reinterpret_cast<const uint4*>(sm.sfa.begin())[threadIdx.x];
}
} // namespace smalln

namespace {

/// A launch of `kernel` that may begin while the preceding kernel of the stream finishes
/// (programmatic dependent launch); the kernel waits for it where it reads its output.
template<typename... Params, typename... Args>
cudaError_t launch_dependent(void (*kernel)(Params...), dim3 grid, dim3 block, size_t shared,
    cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
}

}  // namespace

cudaError_t qsa_pack_down_tiles(const uint8_t* w, const uint8_t* ws, uint8_t* tiled,
    cudaStream_t stream) {
    smalln::pack_down_tiles_kernel<<<dim3(512, 20), 128, 0, stream>>>(w, ws, tiled);
    return cudaGetLastError();
}

cudaError_t qsa_down_from_partials(const float* partials, const uint8_t* tiled, const int* counts,
    const int* active, const float* first_scales, int groups, const int* route_slots, int rows,
    float* out, cudaStream_t stream) {
    return launch_dependent(smalln::down_wide_kernel<2, true, true, true>, dim3(10, groups),
        dim3(128), 0, stream, nullptr, nullptr, nullptr, nullptr, counts, active, out, 128, 2560,
        tiled, route_slots, rows, first_scales, partials);
}

/// Dynamic shared memory of the first split product, bytes.
constexpr int FIRST_SPLIT_SHARED = int(sizeof(smalln::Configuration<1280>::Shared));

cudaError_t qsa_first_split_attributes() {
    cudaFuncAttributes now{};
    cudaError_t status = cudaFuncGetAttributes(&now, smalln::first_split_kernel);
    if (status != cudaSuccess) return status;

    if (now.maxDynamicSharedSizeBytes < FIRST_SPLIT_SHARED) {
        status = cudaFuncSetAttribute(smalln::first_split_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, FIRST_SPLIT_SHARED);
        if (status != cudaSuccess) return status;
    }
    if (now.preferredShmemCarveout != cudaSharedmemCarveoutMaxShared) {
        status = cudaFuncSetAttribute(smalln::first_split_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    return status;
}

cudaError_t qsa_first_split_partials(const uint8_t* a, const uint8_t* sfa, const uint8_t* full13,
    const int* counts, const int* active, const float* first_scales, int groups,
    const int* route_rows, const int* route_slots, int rows, float* partial, cudaStream_t stream) {
    // Two K halves of each of the expert's 128-row segments.
    return launch_dependent(smalln::first_split_kernel, dim3(2 * qsa::EXPERT_SEGMENTS, groups),
        dim3(128), FIRST_SPLIT_SHARED, stream,
        a, sfa, full13, counts, active, first_scales, route_rows, route_slots, rows, partial,
        nullptr, nullptr);
}
