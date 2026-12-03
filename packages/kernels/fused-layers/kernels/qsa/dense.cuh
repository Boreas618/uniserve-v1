// SPDX-License-Identifier: Apache-2.0
//
// Four-token BF16 dense products: a weight `[columns, inner]` packed into the operand fragments of
// `mma.m16n8k16` (one 16-column tile a block, eight warps splitting the inner dimension), so a
// step of four tokens reads every weight byte once, in 16-byte vector loads issued before the
// step's input is ready.
//
// `pack_dense_four_kernel` packs a weight at the model's open; the products read the packed tiles
// `[ceil(columns / 16), 8, steps, 32, 16 bytes]`, `steps = ceil(inner / 128)`.

#pragma once

#include <cuda.h>
#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/detail/sm100_tmem_helper.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

namespace qsa {

__global__ void pack_dense_four_kernel(const unsigned* weight, uint4* packed,
    int columns, int inner, int steps) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int m = lane / 4, column = lane % 4;
    for (int tile = 0; tile < steps; ++tile) {
        int k = (warp * steps + tile) * 8 + column;
        int row0 = blockIdx.x * 16 + m, row1 = row0 + 8;
        uint4 value = {0, 0, 0, 0};
        if (row0 < columns && k < inner / 2) value.x = weight[row0 * (inner / 2) + k];
        if (row1 < columns && k < inner / 2) value.y = weight[row1 * (inner / 2) + k];
        if (row0 < columns && k + 4 < inner / 2) value.z = weight[row0 * (inner / 2) + k + 4];
        if (row1 < columns && k + 4 < inner / 2) value.w = weight[row1 * (inner / 2) + k + 4];
        packed[((blockIdx.x * 8 + warp) * steps + tile) * 32 + lane] = value;
    }
}

/// The bytes of a weight `[columns, inner]` packed by `pack_dense_four_kernel`.
inline int64_t dense_four_bytes(int64_t columns, int64_t inner) {
    return (columns + 15) / 16 * 8 * ((inner + 127) / 128) * 32 * 16;
}

/// The `ready` of a `dense_four_body` caller that reads nothing of the step besides `x`.
struct Unready {
    __device__ __forceinline__ void operator()() const {}
};

/// The product of `x` (`TokenRows` token rows) by a packed weight. With `WaitDependency` the
/// weight's loads are issued before `griddepcontrol.wait` and every read of the step after it:
/// what `ready` reads (the caller's own step data, issued before the product's arithmetic), then
/// `x`.
template<int Inner, bool FP32 = false, bool WaitDependency = false, int TokenRows = 4,
    bool TileOutput = false, typename Ready = Unready>
__device__ __forceinline__ void dense_four_body(const bf16* x,
    const uint4* weight, void* out, int columns, Ready ready = {}) {
    constexpr int Steps = (Inner + 127) / 128;
    // The epilogue that follows reads this kernel's output only at its last step; let it start here.
    cudaTriggerProgrammaticLaunchCompletion();
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, m = lane / 4;
    uint4 a[Steps];
    unsigned b0[Steps], b1[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        const uint4* ptr = weight + ((blockIdx.x * 8 + warp) * Steps + tile) * 32 + lane;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(a[tile].x), "=r"(a[tile].y), "=r"(a[tile].z), "=r"(a[tile].w)
            : "l"(ptr));
        if constexpr (!WaitDependency) {
            int k = (warp * Steps + tile) * 8 + lane % 4;
            const unsigned* input = reinterpret_cast<const unsigned*>(x) + m * (Inner / 2) + k;
            b0[tile] = m < TokenRows && k < Inner / 2 ? input[0] : 0;
            b1[tile] = m < TokenRows && k + 4 < Inner / 2 ? input[4] : 0;
        }
    }
    if constexpr (WaitDependency) {
        cudaGridDependencySynchronize();
        ready();
        #pragma unroll
        for (int tile = 0; tile < Steps; ++tile) {
            int k = (warp * Steps + tile) * 8 + lane % 4;
            const unsigned* input = reinterpret_cast<const unsigned*>(x) + m * (Inner / 2) + k;
            b0[tile] = m < TokenRows && k < Inner / 2 ? input[0] : 0;
            b1[tile] = m < TokenRows && k + 4 < Inner / 2 ? input[4] : 0;
        }
    }
    float c[4] = {};
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[tile].x), "r"(a[tile].y), "r"(a[tile].z), "r"(a[tile].w),
              "r"(b0[tile]), "r"(b1[tile]));
    }
    __shared__ float partial[8][4][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][j][lane] = c[j];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.f;
        #pragma unroll
        for (int part = 0; part < 8; ++part) sum += partial[part][j][lane];
        int token = (lane % 4) * 2 + j % 2;
        int column = blockIdx.x * 16 + m + (j / 2) * 8;
        if (token < TokenRows && column < columns) {
            int index = TileOutput ? token * 16 + m + (j / 2) * 8 : token * columns + column;
            if constexpr (FP32) reinterpret_cast<float*>(out)[index] = sum;
            else reinterpret_cast<bf16*>(out)[index] = __float2bfloat16_rn(sum);
        }
    }
}

/// The output projection of a four-token step and its all-reduce: each block's 16 columns of the
/// four rows, exchanged by the block's first warp.
__global__ __launch_bounds__(256, 2) void dense_four_collective_kernel(const bf16* x,
    const uint4* weight, bf16* out, uint8_t* multicast, uint8_t* unicast,
    uint32_t* state, uint64_t stride, int rank, int rows) {
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(weight);
    LamportFour collective;
    __shared__ __align__(16) bf16 tile[4 * 16];
    // The Lamport state is read after the dependency wait: the previous exchange's last block
    // rewrites it, and a rank that read it before that write would send into the wrong buffer
    // while its peers wait in the right one.
    dense_four_body<1536, false, true, 4, true>(x, weight, tile, H,
        [&] { collective.initialize(multicast, unicast, state, stride, rank); });
    __syncthreads();
    if (threadIdx.x >= 32) return;
    int lane = threadIdx.x;
    uint2 payload = {0, 0};
    if (lane < 16) payload = reinterpret_cast<const uint2*>(tile)[lane];
    collective.exchange_packed(payload, lane / 4, blockIdx.x * 16 + lane % 4 * 4,
                               lane < 16, out, rows);
}

// The dense projection of a four-token step by the 4224 attention and indexer rows.
//
// One block per 16 weight rows (264 blocks), eight warps splitting K, so the whole 21.6 MB of BF16
// weights is in flight from the first microsecond: every warp issues its 20 vector loads before
// it waits on the hyper-connection's output, then does its 20 MMAs and the eight K partitions are
// summed in shared memory. The launch-completion trigger is set first, so the epilogue kernel
// that follows (`prepare_kernel`, programmatic dependent) starts immediately.
//
// The weight loads are evict-first (`ld.global.cs`): a weight byte is read once a step, and an
// ordinary load would keep it in L2 at the expense of the step's activations.
namespace projection {
constexpr int Inner = 2560, Columns = QKV, Steps = 20;   // Steps * 128 = Inner

__device__ __forceinline__ uint4 load_weight(const uint4* ptr) {
    uint4 value;
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(ptr) : "memory");
    return value;
}

__global__ __launch_bounds__(256, 2) void projection_four_kernel(const bf16* x, const uint4* weight,
    bf16* out) {
    // Model parameters read before the dependency wait.
    EVOSERVE_PDL_CONSTANT(weight);
    constexpr int TokenRows = 4;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, m = lane / 4;
    cudaTriggerProgrammaticLaunchCompletion();
    uint4 a[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile)
        a[tile] = load_weight(weight + ((blockIdx.x * 8 + warp) * Steps + tile) * 32 + lane);
    cudaGridDependencySynchronize();
    __shared__ float partial[8][4][32];
    const unsigned* input = reinterpret_cast<const unsigned*>(x);
    int token = m;
    unsigned b0[Steps], b1[Steps];
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        int k = (warp * Steps + tile) * 8 + (lane % 4);
        const unsigned* row = input + (token < TokenRows ? token : 0) * (Inner / 2) + k;
        b0[tile] = token < TokenRows ? row[0] : 0u;
        b1[tile] = token < TokenRows ? row[4] : 0u;
    }
    float c[4] = {};
    #pragma unroll
    for (int tile = 0; tile < Steps; ++tile) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[tile].x), "r"(a[tile].y), "r"(a[tile].z), "r"(a[tile].w),
              "r"(b0[tile]), "r"(b1[tile]));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[warp][j][lane] = c[j];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = 0.f;
            #pragma unroll
            for (int part = 0; part < 8; ++part) sum += partial[part][j][lane];
            int token_out = (lane % 4) * 2 + j % 2;
            int column = blockIdx.x * 16 + (lane / 4) + (j / 2) * 8;
            if (token_out < TokenRows) out[token_out * Columns + column] = __float2bfloat16_rn(sum);
        }
    }
}
}  // namespace projection

/// Fused Blackwell `tcgen05` 2D-TMA PDL output projection (`[rows, 1536] @ [2560, 1536]^T`) and
/// 4-rank Lamport all-reduce for all multi-row steps (`4 < rows <= 256`).
///
/// Each 128-thread CTA owns a `BM x BN` output tile (`BM = 64` for `rows <= 128`, `BM = 128` with
/// `BN = 64` for `129..=256`, keeping `grid <= 80` CTAs so 1 CTA/SM cooperative execution always
/// fits on GB200), preloads immutable `o_proj` weight TMA stages before
/// `cudaGridDependencySynchronize()`, computes the exact BF16 product via `SM100_MMA_F16BF16_SS`,
/// and immediately broadcasts + reduces via Lamport NVSwitch multicast without materializing the
/// intermediate `[rows, 2560]` matrix or breaking PDL with a cuBLASLt launch.
namespace o_proj_fused {

inline CUresult encode_bf16_2d(CUtensorMap* map, const void* ptr, int rows, int cols,
    int box_rows, int box_cols) {
    uint64_t extent[2] = {uint64_t(cols), uint64_t(rows)};
    uint64_t strides[1] = {uint64_t(cols) * 2};
    uint32_t box[2] = {uint32_t(box_cols), uint32_t(box_rows)};
    uint32_t elem[2] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<void*>(ptr), extent, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t& bar,
    int col, int row) {
    uint32_t sa = uint32_t(__cvta_generic_to_shared(dst));
    uint32_t ba = uint32_t(__cvta_generic_to_shared(&bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(sa), "l"(map), "r"(col), "r"(row), "r"(ba) : "memory");
}

template<int BM, int BN, int Stages>
struct Shared {
    using B16 = cutlass::bfloat16_t;
    using Mma = decltype(cute::make_tiled_mma(cute::SM100_MMA_F16BF16_SS<
        B16, B16, float, BM, BN, cute::UMMA::Major::K, cute::UMMA::Major::K>{}));
    using LA = decltype(cute::UMMA::tile_to_mma_shape(cute::UMMA::Layout_K_SW128_Atom<B16>{},
        cute::partition_shape_A(Mma{}, cute::Shape<cute::Int<BM>, cute::_64>{})));
    using LB = decltype(cute::UMMA::tile_to_mma_shape(cute::UMMA::Layout_K_SW128_Atom<B16>{},
        cute::partition_shape_B(Mma{}, cute::Shape<cute::Int<BN>, cute::_64>{})));
    alignas(1024) cute::ArrayEngine<B16, cute::cosize_v<LA>> a[Stages];
    alignas(1024) cute::ArrayEngine<B16, cute::cosize_v<LB>> b[Stages];
    alignas(16) uint64_t a_ready[Stages];
    alignas(16) uint64_t b_ready[Stages];
    alignas(16) uint64_t mma_done;
    alignas(16) uint64_t empty[Stages];
    alignas(16) uint32_t tmem;
};

template<int BM, int BN, int Stages>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, 1) void o_proj_lamport_tcgen05_kernel(
    const __grid_constant__ CUtensorMap w_map,
    const __grid_constant__ CUtensorMap x_map,
    uint4* output, uint8_t* multicast, uint8_t* unicast, uint32_t* state,
    uint64_t stride, int rank, int rows) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
    using namespace cute;
    constexpr int K_DIM = 1536;
    constexpr int k_tiles = K_DIM / 64;
    constexpr int A_BYTES = BM * 64 * 2;
    constexpr int B_BYTES = BN * 64 * 2;
    constexpr int TMEM_COLS = BN < 32 ? 32 : BN;
    constexpr int THREADS = BM == 128 ? 256 : 128;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    using S = Shared<BM, BN, Stages>;
    auto& sm = *reinterpret_cast<S*>(smem_raw);
    using Mma = typename S::Mma;
    using LA = typename S::LA;
    using LB = typename S::LB;

    const int tid = int(threadIdx.x);
    const int m0 = int(blockIdx.x) * BM;
    const int n0 = int(blockIdx.y) * BN;

    TMEM::Allocator1Sm allocator;
    if (tid < 32) {
        allocator.allocate(TMEM_COLS, &sm.tmem);
        allocator.release_allocation_lock();
    }
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            initialize_barrier(sm.a_ready[s], 1);
            initialize_barrier(sm.b_ready[s], 1);
            initialize_barrier(sm.empty[s], 1);
        }
        initialize_barrier(sm.mma_done, 1);
    }
    __syncthreads();

    // Preload immutable `o_proj` weight tiles before waiting on `attention_merge_pairs_kernel`.
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            set_barrier_transaction_bytes(sm.a_ready[s], A_BYTES);
            tma_load_2d(sm.a[s].begin(), &w_map, sm.a_ready[s], s * 64, m0);
        }
    }

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    // Read Lamport ring state after the dependency wait so it overlaps the GEMM pipeline.
    Lamport collective;
    collective.initialize(multicast, unicast, state, stride, rank);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            set_barrier_transaction_bytes(sm.b_ready[s], B_BYTES);
            tma_load_2d(sm.b[s].begin(), &x_map, sm.b_ready[s], s * 64, n0);
        }
    }

    Mma mma;
    auto cta = mma.get_slice(0);
    auto partition = cta.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
    auto acc = cta.make_fragment_C(partition);
    acc.data() = sm.tmem;

    if (tid < 32) {
        mma.accumulate_ = UMMA::ScaleOut::Zero;
        #pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int slot = kt % Stages;
            const int ph = (kt / Stages) & 1;
            wait_barrier(sm.a_ready[slot], ph);
            wait_barrier(sm.b_ready[slot], ph);
            auto sa = make_tensor(make_smem_ptr(sm.a[slot].begin()), LA{});
            auto sb = make_tensor(make_smem_ptr(sm.b[slot].begin()), LB{});
            auto ra = cta.make_fragment_A(sa);
            auto rb = cta.make_fragment_B(sb);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                gemm(mma, ra(_, _, kk), rb(_, _, kk), acc);
                mma.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sm.empty[slot]);
        }
        cutlass::arch::umma_arrive(&sm.mma_done);
    } else if (tid == 32) {
        #pragma unroll 1
        for (int kt = Stages; kt < k_tiles; ++kt) {
            const int slot = kt % Stages;
            const int eph = ((kt - Stages) / Stages) & 1;
            wait_barrier(sm.empty[slot], eph);
            set_barrier_transaction_bytes(sm.a_ready[slot], A_BYTES);
            tma_load_2d(sm.a[slot].begin(), &w_map, sm.a_ready[slot], kt * 64, m0);
            set_barrier_transaction_bytes(sm.b_ready[slot], B_BYTES);
            tma_load_2d(sm.b[slot].begin(), &x_map, sm.b_ready[slot], kt * 64, n0);
        }
    }

    wait_barrier(sm.mma_done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // Reuse `sm.a` (`Stages * BM * 128 B`) as `[BN][BM]` BF16 staging (`<= 16 KB`).
    bf16* ep = reinterpret_cast<bf16*>(sm.a[0].begin());
    if (tid < 128) {
        auto store_ep = [&](auto t2r) {
            auto sl = t2r.get_slice(tid);
            auto coords = sl.partition_D(partition);
            auto vals = make_tensor<float>(shape(coords));
            copy(t2r, sl.partition_S(acc), vals);
            cutlass::arch::fence_view_async_tmem_load();
            #pragma unroll
            for (int i = 0; i < size(vals); ++i)
                ep[get<1>(coords(i)) * BM + get<0>(coords(i))] = __float2bfloat16_rn(vals(i));
        };
        if constexpr (BM == 64 && BN == 16) store_ep(make_tmem_copy(SM100_TMEM_LOAD_16dp256b2x{}, acc));
        else if constexpr (BM == 64 && BN == 32) store_ep(make_tmem_copy(SM100_TMEM_LOAD_16dp256b4x{}, acc));
        else if constexpr (BM == 64 && BN == 64) store_ep(make_tmem_copy(SM100_TMEM_LOAD_16dp256b8x{}, acc));
        else store_ep(make_tmem_copy(SM100_TMEM_LOAD_32dp32b64x{}, acc));
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (tid < 32) allocator.free(sm.tmem, TMEM_COLS);

    auto* sending = reinterpret_cast<uint4*>(collective.send());
    auto* receiving = reinterpret_cast<const uint4*>(collective.receive());
    const unsigned cta_id = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned total_ctas = gridDim.x * gridDim.y;
    const int p0 = (rank + 1) & 3;
    const int p1 = (rank + 2) & 3;
    const int p2 = (rank + 3) & 3;

    if constexpr (BM == 128) {
        // 256 threads x 256-bit (32 B = 16 BF16) Lamport exchange: 8 packs/row -> 32 rows/iter ->
        // only 2 iterations for BN=64, saturating NVSwitch bandwidth with 0 spills.
        const int p32 = tid & 7;
        const int r_base = tid >> 3;
        const int ch_pack16 = (m0 >> 3) + p32 * 2;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = r_base + it * 32;
            const int gr = n0 + r;
            if (gr < rows) {
                uint4* ep4 = reinterpret_cast<uint4*>(ep + r * BM + p32 * 16);
                uint4 a = ep4[0], b = ep4[1];
                a.x = lamport_clean_word(a.x); a.y = lamport_clean_word(a.y);
                a.z = lamport_clean_word(a.z); a.w = lamport_clean_word(a.w);
                b.x = lamport_clean_word(b.x); b.y = lamport_clean_word(b.y);
                b.z = lamport_clean_word(b.z); b.w = lamport_clean_word(b.w);
                ep4[0] = a; ep4[1] = b;
                const unsigned off =
                    unsigned(gr) * (H / 8) * 4 + unsigned(rank) * (H / 8) + unsigned(ch_pack16);
                const uint64_t q0 = (uint64_t(a.y) << 32) | a.x;
                const uint64_t q1 = (uint64_t(a.w) << 32) | a.z;
                const uint64_t q2 = (uint64_t(b.y) << 32) | b.x;
                const uint64_t q3 = (uint64_t(b.w) << 32) | b.z;
                asm volatile("st.relaxed.sys.global.v4.b64 [%0], {%1,%2,%3,%4};"
                    :: "l"(sending + off), "l"(q0), "l"(q1), "l"(q2), "l"(q3) : "memory");
            }
        }
        collective.clear_dirty(cta_id * unsigned(THREADS) + unsigned(tid), total_ctas * unsigned(THREADS));
        __syncthreads();
        if (tid == 0) collective.arrive_and_rotate(total_ctas, unsigned(rows) * (H / 8) * 16u * 4u);

        auto ld256 = [](const uint4* ptr, uint4& a, uint4& b) __attribute__((always_inline)) {
            uint64_t q0, q1, q2, q3;
            asm volatile("ld.relaxed.sys.global.v4.b64 {%0,%1,%2,%3}, [%4];"
                : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
            a.x = uint32_t(q0); a.y = uint32_t(q0 >> 32); a.z = uint32_t(q1); a.w = uint32_t(q1 >> 32);
            b.x = uint32_t(q2); b.y = uint32_t(q2 >> 32); b.z = uint32_t(q3); b.w = uint32_t(q3 >> 32);
        };
        auto empty2 = [](uint4 a, uint4 b) __attribute__((always_inline)) -> bool {
            return a.x == LAMPORT_EMPTY || a.y == LAMPORT_EMPTY || a.z == LAMPORT_EMPTY || a.w == LAMPORT_EMPTY ||
                   b.x == LAMPORT_EMPTY || b.y == LAMPORT_EMPTY || b.z == LAMPORT_EMPTY || b.w == LAMPORT_EMPTY;
        };
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = r_base + it * 32;
            const int gr = n0 + r;
            if (gr < rows) {
                const uint4* ep4 = reinterpret_cast<const uint4*>(ep + r * BM + p32 * 16);
                const uint4 ma = ep4[0], mb = ep4[1];
                const unsigned row_base = unsigned(gr) * (H / 8) * 4 + unsigned(ch_pack16);
                const uint4* ptr0 = receiving + row_base + unsigned(p0) * (H / 8);
                const uint4* ptr1 = receiving + row_base + unsigned(p1) * (H / 8);
                const uint4* ptr2 = receiving + row_base + unsigned(p2) * (H / 8);
                uint4 r0a, r0b, r1a, r1b, r2a, r2b;
                ld256(ptr0, r0a, r0b); ld256(ptr1, r1a, r1b); ld256(ptr2, r2a, r2b);
                uint32_t pending = (empty2(r0a, r0b) ? 1u : 0u)
                    | (empty2(r1a, r1b) ? 2u : 0u) | (empty2(r2a, r2b) ? 4u : 0u);
                while (pending != 0u) {
                    if (pending & 1u) { ld256(ptr0, r0a, r0b); if (!empty2(r0a, r0b)) pending &= ~1u; }
                    if (pending & 2u) { ld256(ptr1, r1a, r1b); if (!empty2(r1a, r1b)) pending &= ~2u; }
                    if (pending & 4u) { ld256(ptr2, r2a, r2b); if (!empty2(r2a, r2b)) pending &= ~4u; }
                }
                auto reduce_write = [&](uint4 myv, uint4 x0, uint4 x1, uint4 x2, unsigned dst_off)
                    __attribute__((always_inline)) {
                    const uint4 v0 = (rank == 0) ? myv : (p0 == 0 ? x0 : (p1 == 0 ? x1 : x2));
                    const uint4 v1 = (rank == 1) ? myv : (p0 == 1 ? x0 : (p1 == 1 ? x1 : x2));
                    const uint4 v2 = (rank == 2) ? myv : (p0 == 2 ? x0 : (p1 == 2 ? x1 : x2));
                    const uint4 v3 = (rank == 3) ? myv : (p0 == 3 ? x0 : (p1 == 3 ? x1 : x2));
                    const uint4 ordered[4] = {v0, v1, v2, v3};
                    float sum[8] = {};
                    #pragma unroll
                    for (int peer = 0; peer < 4; ++peer) {
                        const float2 f0 = unpack_bf16_pair(ordered[peer].x);
                        const float2 f1 = unpack_bf16_pair(ordered[peer].y);
                        const float2 f2 = unpack_bf16_pair(ordered[peer].z);
                        const float2 f3 = unpack_bf16_pair(ordered[peer].w);
                        sum[0] += f0.x; sum[1] += f0.y; sum[2] += f1.x; sum[3] += f1.y;
                        sum[4] += f2.x; sum[5] += f2.y; sum[6] += f3.x; sum[7] += f3.y;
                    }
                    output[dst_off] = make_uint4(
                        pack_bf16_pair(sum[0], sum[1]), pack_bf16_pair(sum[2], sum[3]),
                        pack_bf16_pair(sum[4], sum[5]), pack_bf16_pair(sum[6], sum[7]));
                };
                const unsigned out_base = unsigned(gr) * (H / 8) + unsigned(ch_pack16);
                reduce_write(ma, r0a, r1a, r2a, out_base);
                reduce_write(mb, r0b, r1b, r2b, out_base + 1);
            }
        }
        return;
    }

    constexpr int ITERS = BN / 16;
    const int p_local = tid & 7;
    const int r_base = tid >> 3;
    const int ch_pack = (m0 >> 3) + p_local;

    // Broadcast this CTA's `[BN, 64]` output tile via NVSwitch multicast first.
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int r = r_base + it * 16;
        const int gr = n0 + r;
        if (gr < rows) {
            uint4* ep_slot = reinterpret_cast<uint4*>(ep + r * BM + p_local * 8);
            uint4 v = ep_slot[0];
            v.x = lamport_clean_word(v.x);
            v.y = lamport_clean_word(v.y);
            v.z = lamport_clean_word(v.z);
            v.w = lamport_clean_word(v.w);
            ep_slot[0] = v;
            const unsigned off =
                unsigned(gr) * (H / 8) * 4 + unsigned(rank) * (H / 8) + unsigned(ch_pack);
            asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                :: "l"(sending + off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }

    // Clear previous buffer and rotate Lamport ring state during the NVSwitch flight window.
    collective.clear_dirty(cta_id * 128u + unsigned(tid), total_ctas * 128u);
    __syncthreads();
    if (tid == 0) collective.arrive_and_rotate(total_ctas, unsigned(rows) * (H / 8) * 16u * 4u);

    auto empty_u4 = [](uint4 v) __attribute__((always_inline)) -> bool {
        return v.x == LAMPORT_EMPTY || v.y == LAMPORT_EMPTY ||
               v.z == LAMPORT_EMPTY || v.w == LAMPORT_EMPTY;
    };
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int r = r_base + it * 16;
        const int gr = n0 + r;
        if (gr < rows) {
            const uint4 my_val = reinterpret_cast<const uint4*>(ep + r * BM + p_local * 8)[0];
            const unsigned row_base = unsigned(gr) * (H / 8) * 4 + unsigned(ch_pack);
            const uint4* ptr0 = receiving + row_base + unsigned(p0) * (H / 8);
            const uint4* ptr1 = receiving + row_base + unsigned(p1) * (H / 8);
            const uint4* ptr2 = receiving + row_base + unsigned(p2) * (H / 8);
            uint4 r0, r1, r2;
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r0.x), "=r"(r0.y), "=r"(r0.z), "=r"(r0.w) : "l"(ptr0));
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w) : "l"(ptr1));
            asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(r2.x), "=r"(r2.y), "=r"(r2.z), "=r"(r2.w) : "l"(ptr2));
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
            const uint4 v0 = (rank == 0) ? my_val : (p0 == 0 ? r0 : (p1 == 0 ? r1 : r2));
            const uint4 v1 = (rank == 1) ? my_val : (p0 == 1 ? r0 : (p1 == 1 ? r1 : r2));
            const uint4 v2 = (rank == 2) ? my_val : (p0 == 2 ? r0 : (p1 == 2 ? r1 : r2));
            const uint4 v3 = (rank == 3) ? my_val : (p0 == 3 ? r0 : (p1 == 3 ? r1 : r2));
            const uint4 ordered[4] = {v0, v1, v2, v3};
            float sum[8] = {};
            #pragma unroll
            for (int peer = 0; peer < 4; ++peer) {
                const float2 f0 = unpack_bf16_pair(ordered[peer].x);
                const float2 f1 = unpack_bf16_pair(ordered[peer].y);
                const float2 f2 = unpack_bf16_pair(ordered[peer].z);
                const float2 f3 = unpack_bf16_pair(ordered[peer].w);
                sum[0] += f0.x; sum[1] += f0.y; sum[2] += f1.x; sum[3] += f1.y;
                sum[4] += f2.x; sum[5] += f2.y; sum[6] += f3.x; sum[7] += f3.y;
            }
            output[unsigned(gr) * (H / 8) + unsigned(ch_pack)] = make_uint4(
                pack_bf16_pair(sum[0], sum[1]), pack_bf16_pair(sum[2], sum[3]),
                pack_bf16_pair(sum[4], sum[5]), pack_bf16_pair(sum[6], sum[7]));
        }
    }
#endif
}

}  // namespace o_proj_fused

}  // namespace qsa
