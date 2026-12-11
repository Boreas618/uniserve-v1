// SPDX-License-Identifier: Apache-2.0
//
// The sparse layer module: one step of a decoder layer of indexed sparse attention and a sparse
// MoE over four hyper-connected streams at `RANKS` tensor-parallel ranks, and the open-time
// repacks of its weights. The module is compiled once per rank shape (`shape.h`): the ranks, a
// rank's query heads and its expert columns are the build's constants. The entry (`hlse_launch`) runs one stage a call (`sparse_layer.h`); the
// package sequences the stages of a step with the runtime's GEMM and cache write between them
// (`src/qsa.rs`):
//
//   HYPER_NORM [HYPER_LOW, HYPER_MIX]          attention's hyper-connection
//   [PROJECT] PREPARE (cache write) ATTEND     the attention block
//   OUTPUT                                     its output projection, all-reduced
//   HYPER_NORM [HYPER_LOW, HYPER_MIX]          the MoE block's hyper-connection
//   EXPERTS COMBINE                            the MoE block, all-reduced
//
// A step of four rows (four tokens, or fewer padded to four) runs every product in this module's
// four-row kernels; any other step runs its dense products through the runtime's GEMM. Every
// kernel takes its memory from the call; the module keeps no state between calls, creates no
// stream or handle, and reads the device's multiprocessors from the call.
//
// The kernels are the uploaded QSA layer kernels (`last_judged`), with their numerics and tiling,
// adapted to this repository's boundaries: the cache is the layer's appended context (BF16, or
// E4M3 with one scale a block, in blocks of `page` positions through block tables), the index
// keys BF16, the ring the layer's overwritten context, each token described by the step's
// columns, and both all-reduces through the operator's own symmetric buffer.

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include <hlse_device.h>

#include "fp4.h"
#include "sparse_layer.h"
#include "vendor/vllm/topk_histogram_4096.cuh"
#include "vendor/vllm/topk_histogram_4096_overflow.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#include "common.cuh"
#include "lamport.cuh"
#include "dense.cuh"
#include "hyper.cuh"
#include "moe.cuh"
#include "indexer.cuh"
#include "select.cuh"
#include "attention.cuh"
#include "pack.cuh"

namespace {

using namespace qsa;
using Call = hlse_sparse_layer_call;

/// Maximum column width served by the single-CTA histogram selector (`HLSE_SPARSE_SELECT_HISTOGRAM`).
constexpr int64_t HISTOGRAM_COLUMNS = 20480;

int refuse(Call* call, const char* format, ...) {
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(call->error, sizeof(call->error), format, arguments);
    va_end(arguments);
    return 1;
}

/// A launch's options: a cooperative grid (every block resident, `grid.sync()` and the Lamport
/// exchanges rely on it) and a programmatic dependent launch (the kernel may start while the
/// preceding kernel of the stream finishes and waits for it where it reads its output).
template<typename... Params, typename... Args>
cudaError_t launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t shared,
    cudaStream_t stream, bool cooperative, bool dependent, Args... args) {
    cudaLaunchAttribute attributes[2]{};
    int count = 0;
    if (cooperative) {
        attributes[count].id = cudaLaunchAttributeCooperative;
        attributes[count].val.cooperative = 1;
        ++count;
    }
    if (dependent) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared;
    config.stream = stream;
    config.attrs = attributes;
    config.numAttrs = count;
    return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
}

#define CHECKED(expression)                                                                    \
    do {                                                                                       \
        cudaError_t status_ = (expression);                                                    \
        if (status_ != cudaSuccess)                                                            \
            return refuse(call, "%s: %s", #expression, cudaGetErrorString(status_));           \
    } while (0)

/// A kernel's function attributes that its launches rely on: the dynamic shared memory it is
/// launched with (`shared` bytes; past 48 KiB it also prefers the whole carveout as shared
/// memory), and whether its clusters exceed the portable size.
struct Attributes {
    const void* kernel;
    int shared;
    bool cluster;
};

/// Sets every attribute this unit's kernels launch with, where the device's function does not
/// already hold it, and has the NVFP4 units set theirs. Setting an attribute waits for the
/// device to drain, and the first set of a kernel's attribute takes a lock of the whole process
/// (`ops::collective::wait_unless_captured`), which a stream capture open meanwhile can deadlock
/// against, so it must never run behind a kernel this module already launched nor inside a
/// capture: the plan entry sets them all once per device before any capture of a stage
/// (`attributes_on_device`), and a forward stage launched after it sets and reads none
/// (`chain.cu`'s `set_attributes` holds the same rule).
cudaError_t set_attributes() {
    constexpr int HC_DOWN_32 = int(sizeof(Bf16TmaShared<64, 32, 3>));
    constexpr int HC_DOWN_64 = int(sizeof(Bf16TmaShared<64, 64, 3>));
    const Attributes kernels[] = {
        // The hyper-connection's split-K down products and its up mix (`hyper`).
        {(const void*)hc_down_tcgen05_splitk_kernel<32, 3, 16>, HC_DOWN_32, false},
        {(const void*)hc_down_tcgen05_splitk_kernel<64, 3, 20>, HC_DOWN_64, false},
        {(const void*)hc_down_tcgen05_splitk_kernel<64, 3, 16>, HC_DOWN_64, false},
        {(const void*)hc_up_mix_wsmem_kernel, HC_UP_WSMEM_BYTES, false},
        // The index scores and the attention (`attend`).
        {(const void*)index_scores_gpb16_kernel, INDEX_GPB16_SMEM, false},
        {(const void*)sparse_attention_tcgen05_kernel<3>, int(sizeof(tcgen05::Shared<3>)), false},
        {(const void*)sparse_attention_tcgen05_kernel<5>, int(sizeof(tcgen05::Shared<5>)), false},
        {(const void*)sparse_attention_kernel, int(sizeof(AttentionShared)), false},
        // The radix selector's cluster launches, up to 16 blocks a cluster
        // (`radix::launch_select_range`, sharded and unsharded).
        {(const void*)radix::select_kernel<1, false>, 0, true},
        {(const void*)radix::select_kernel<2, false>, 0, true},
        {(const void*)radix::select_kernel<4, false>, 0, true},
        {(const void*)radix::select_kernel<1, true>, 0, true},
        {(const void*)radix::select_kernel<2, true>, 0, true},
        {(const void*)radix::select_kernel<4, true>, 0, true},
        // The output projection's all-reduced products (`collective`).
        {(const void*)o_proj_fused::o_proj_lamport_tcgen05_kernel<128, 64, 3>,
            int(sizeof(Bf16TmaShared<128, 64, 3>)), false},
        {(const void*)o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 16, 3>,
            int(sizeof(Bf16TmaShared<64, 16, 3>)), false},
        {(const void*)o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 32, 3>,
            int(sizeof(Bf16TmaShared<64, 32, 3>)), false},
        {(const void*)o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 64, 3>,
            int(sizeof(Bf16TmaShared<64, 64, 3>)), false},
    };
    for (const Attributes& attributes : kernels) {
        cudaFuncAttributes now{};
        if (cudaError_t status = cudaFuncGetAttributes(&now, attributes.kernel)) return status;
        if (now.maxDynamicSharedSizeBytes < attributes.shared) {
            if (cudaError_t status = cudaFuncSetAttribute(attributes.kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, attributes.shared))
                return status;
        }
        if (attributes.shared > 48 * 1024
            && now.preferredShmemCarveout != cudaSharedmemCarveoutMaxShared) {
            if (cudaError_t status = cudaFuncSetAttribute(attributes.kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared))
                return status;
        }
        if (attributes.cluster && now.nonPortableClusterSizeAllowed == 0) {
            if (cudaError_t status = cudaFuncSetAttribute(attributes.kernel,
                    cudaFuncAttributeNonPortableClusterSizeAllowed, 1))
                return status;
        }
    }
    if (cudaError_t status = qsa_first_split_attributes()) return status;
    return qsa_expert_fused_attributes();
}

/// Sets the unit's attributes on the current device once (`set_attributes`). They are constants
/// of the kernels, which nothing else in the process changes, so a device whose attributes are
/// set keeps them. The record is atomic per device: plan entries for different devices run on
/// different threads at once.
cudaError_t attributes_on_device() {
    static hlse::OncePerDevice done;
    int device = 0;
    if (cudaError_t status = cudaGetDevice(&device)) return status;
    if (done.is_set(device)) return cudaSuccess;
    if (cudaError_t status = set_attributes()) return status;
    done.mark_set(device);
    return cudaSuccess;
}

template<typename T> T* as(void* pointer) { return static_cast<T*>(pointer); }

/// The bytes of one of the three Lamport buffers of the symmetric buffer: a third of its region,
/// rounded down to whole 32-byte packs so 256-bit `v4.b64` NVSwitch transfers stay aligned.
uint64_t lamport_stride(const Call* call) { return uint64_t(call->region_bytes) / 3 / 32 * 32; }

/// A 2D map of one E4M3 field of the cache as `rows` rows of 256 bytes (consecutive rows 256
/// bytes apart), read in boxes of one row's 128-byte half under the 128-byte swizzle: the layout
/// the tensor-memory attention's four-row gathers and its operands take.
CUresult encode_rows(CUtensorMap* map, const void* field, int64_t rows) {
    uint64_t dimensions[2] = {uint64_t(HD), uint64_t(rows)};
    uint64_t strides[1] = {uint64_t(HD)};
    uint32_t box[2] = {128, 1}, steps[2] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(field),
        dimensions, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

int pack(Call* call, cudaStream_t stream) {
    switch (call->stage) {
    case HLSE_SPARSE_PACK_FIRST: {
        // [512, 2 · ED, 1280] FP4 pairs and their linear scales (`EXPERT_ROWS` rows) repacked
        // into dedicated `pack_scratch`, tiled into `pack_tiles`, then streamed into `pack_stream`.
        if (call->pack_scratch == nullptr)
            return refuse(call, "sparse_layer: PACK_FIRST requires dedicated pack_scratch");
        int n = 2 * ED, k = 2560, kp = 2560, np = EXPERT_ROWS;
        auto* scratch = as<uint8_t>(call->pack_scratch);
        uint8_t* values = scratch;
        uint8_t* scales = scratch + int64_t(EXPERTS) * n * kp / 2;
        int work = n * kp / 2 > np * kp / 16 ? n * kp / 2 : np * kp / 16;
        repack_weights_kernel<<<dim3((work + 255) / 256, EXPERTS), 256, 0, stream>>>(
            as<uint8_t>(call->pack_source), as<uint8_t>(call->pack_scales), values, scales, n, k, kp);
        CHECKED(cudaGetLastError());
        CHECKED(qsa_pack_first_tiles(values, scales, as<uint8_t>(call->pack_tiles), stream));
        stream_first_tiles_kernel<<<dim3(EXPERTS, EXPERT_SEGMENTS), 256, 0, stream>>>(
            as<uint4>(call->pack_tiles), as<uint4>(call->pack_stream));
        CHECKED(cudaGetLastError());
        return 0;
    }
    case HLSE_SPARSE_PACK_SECOND: {
        // [512, 2560, ED / 2] FP4 pairs, contraction `ED` padded to `DOWN_K` with zero codes and
        // zero scales, repacked into dedicated `pack_scratch`, then tiled into `pack_tiles`.
        if (call->pack_scratch == nullptr)
            return refuse(call, "sparse_layer: PACK_SECOND requires dedicated pack_scratch");
        int n = 2560, k = ED, kp = DOWN_K, np = 2560;
        auto* scratch = as<uint8_t>(call->pack_scratch);
        uint8_t* values = scratch;
        uint8_t* scales = scratch + int64_t(EXPERTS) * n * kp / 2;
        int work = n * kp / 2 > np * kp / 16 ? n * kp / 2 : np * kp / 16;
        repack_weights_kernel<<<dim3((work + 255) / 256, EXPERTS), 256, 0, stream>>>(
            as<uint8_t>(call->pack_source), as<uint8_t>(call->pack_scales), values, scales, n, k, kp);
        CHECKED(cudaGetLastError());
        CHECKED(qsa_pack_down_tiles(values, scales, as<uint8_t>(call->pack_tiles), stream));
        return 0;
    }
    case HLSE_SPARSE_PACK_DENSE: {
        int columns = int(call->pack_rows), inner = int(call->pack_columns);
        if (inner % 8 != 0 || columns <= 0) return refuse(call, "a dense weight of %d columns over %d", columns, inner);
        pack_dense_four_kernel<<<(columns + 15) / 16, 256, 0, stream>>>(
            as<unsigned>(call->pack_source), as<uint4>(call->pack_tiles), columns, inner,
            (inner + 127) / 128);
        CHECKED(cudaGetLastError());
        return 0;
    }
    case HLSE_SPARSE_PACK_STREAM_GATES:
        pack_hc_up_kernel<<<H / 4, 128, 0, stream>>>(as<unsigned>(call->pack_source),
            as<uint4>(call->pack_tiles));
        CHECKED(cudaGetLastError());
        return 0;
    case HLSE_SPARSE_PACK_SCALES:
        expert_scales_kernel<<<(EXPERTS + 255) / 256, 256, 0, stream>>>(
            as<float>(call->pack_source), as<float>(call->pack_scales),
            as<float>(call->pack_input_scale), as<float>(call->pack_intermediate_scale),
            as<float>(call->pack_output), as<float>(call->pack_output_scales));
        CHECKED(cudaGetLastError());
        return 0;
    default:
        return refuse(call, "no pack stage %lld", static_cast<long long>(call->stage));
    }
}

int hyper(Call* call, cudaStream_t stream) {
    int rows = int(call->rows);
    switch (call->stage) {
    case HLSE_SPARSE_HYPER_NORM:
        if (rows == 4) {
            CHECKED(launch(hc_fused_four_kernel, dim3(324), dim3(128), 0, stream, true, true,
                as<bf16>(call->hc_hidden), as<bf16>(call->hc_block), as<bf16>(call->hc_logits),
                as<bf16>(call->hc_norm), as<bf16>(call->hc_next), as<bf16>(call->hc_normed),
                int(call->hc_logits_stride), int(call->tokens), as<bf16>(call->hc_down),
                as<uint4>(call->hc_up_tiles), as<bf16>(call->hc_low), as<bf16>(call->hc_injection),
                as<bf16>(call->hc_mixed)));
        } else {
            CHECKED(launch(combine_norm_vector_kernel, dim3(rows * HC), dim3(128), 0, stream, false,
                true, as<bf16>(call->hc_hidden), as<bf16>(call->hc_block), as<bf16>(call->hc_logits),
                as<bf16>(call->hc_norm), as<bf16>(call->hc_next), as<bf16>(call->hc_normed),
                int(call->hc_logits_stride), int(call->tokens)));
        }
        return 0;
    case HLSE_SPARSE_HYPER_LOW: {
        if (call->hc_normed == nullptr || call->hc_down == nullptr || call->hc_product == nullptr)
            return refuse(call, "sparse_layer: hc_down requires normed input, down weights, and partials");
        const int k_splits = int(call->hc_k_splits);
        if (k_splits == 10) {
            if (rows > 16)
                return refuse(call, "sparse_layer: hc_k_splits=10 requires rows <= 16, got %d", rows);
            constexpr int K_SPLITS = 10;
            dim3 grid((HC_DOWN_ROWS + 15) / 16, K_SPLITS, 1);
            CHECKED(launch(hc_down_splitk_kernel<K_SPLITS, 16>, grid, dim3(256), 0, stream, false,
                true, as<bf16>(call->hc_normed), as<bf16>(call->hc_down),
                as<float>(call->hc_product), rows));
            CHECKED(launch(hc_low_reduce_kernel<K_SPLITS>, dim3(rows), dim3(160), 0, stream, false,
                true, as<float>(call->hc_product), as<bf16>(call->hc_low),
                as<bf16>(call->hc_injection), rows));
            return 0;
        }
        if (k_splits != 16 && k_splits != 20)
            return refuse(call, "sparse_layer: unsupported hc_k_splits %lld for %d rows",
                static_cast<long long>(call->hc_k_splits), rows);
        constexpr int HC_K = HC * H;
        const int bn = rows <= 32 ? 32 : 64;
        if (bn == 32 && k_splits != 16)
            return refuse(call, "sparse_layer: hc_k_splits=%d unsupported for rows <= 32", k_splits);
        CUtensorMap w_map{}, x_map{};
        CUresult wr = encode_bf16_2d(&w_map, call->hc_down, HC_DOWN_ROWS, HC_K, 64, 64);
        CUresult xr = encode_bf16_2d(&x_map, call->hc_normed, rows, HC_K, bn, 64);
        if (wr != CUDA_SUCCESS || xr != CUDA_SUCCESS)
            return refuse(call, "sparse_layer: hc_down tensor maps failed: %d, %d", int(wr), int(xr));
        const dim3 grid(6, k_splits, (rows + bn - 1) / bn);
        if (bn == 32) {
            auto k = hc_down_tcgen05_splitk_kernel<32, 3, 16>;
            constexpr int smem = sizeof(Bf16TmaShared<64, 32, 3>);
            CHECKED(launch(k, grid, dim3(128), smem, stream, false, true, w_map, x_map,
                as<float>(call->hc_product), rows));
            CHECKED(launch(hc_low_reduce_kernel<16>, dim3(rows), dim3(160), 0, stream, false,
                true, as<float>(call->hc_product), as<bf16>(call->hc_low),
                as<bf16>(call->hc_injection), rows));
        } else if (k_splits == 20) {
            auto k = hc_down_tcgen05_splitk_kernel<64, 3, 20>;
            constexpr int smem = sizeof(Bf16TmaShared<64, 64, 3>);
            CHECKED(launch(k, grid, dim3(128), smem, stream, false, true, w_map, x_map,
                as<float>(call->hc_product), rows));
            CHECKED(launch(hc_low_reduce_kernel<20>, dim3(rows), dim3(160), 0, stream, false,
                true, as<float>(call->hc_product), as<bf16>(call->hc_low),
                as<bf16>(call->hc_injection), rows));
        } else {
            auto k = hc_down_tcgen05_splitk_kernel<64, 3, 16>;
            constexpr int smem = sizeof(Bf16TmaShared<64, 64, 3>);
            CHECKED(launch(k, grid, dim3(128), smem, stream, false, true, w_map, x_map,
                as<float>(call->hc_product), rows));
            CHECKED(launch(hc_low_reduce_kernel<16>, dim3(rows), dim3(160), 0, stream, false,
                true, as<float>(call->hc_product), as<bf16>(call->hc_low),
                as<bf16>(call->hc_injection), rows));
        }
        return 0;
    }
    case HLSE_SPARSE_HYPER_MIX: {
        int chunks = (rows + 31) / 32;
        int y_splits = chunks < 8 ? chunks : 8;
        CHECKED(launch(hc_up_mix_wsmem_kernel, dim3(H / 16, y_splits), dim3(128),
            HC_UP_WSMEM_BYTES, stream, false, true, as<bf16>(call->hc_low),
            as<uint4>(call->hc_up_tiles), as<bf16>(call->hc_normed), as<bf16>(call->hc_mixed),
            rows));
        return 0;
    }
    default:
        return refuse(call, "no hyper-connection stage %lld", static_cast<long long>(call->stage));
    }
}

Prepare prepare_of(const Call* call) {
    Prepare p{};
    p.projected = as<bf16>(call->projected);
    p.q_norm = as<bf16>(call->q_norm);
    p.k_norm = as<bf16>(call->k_norm);
    p.index_q_norm = as<bf16>(call->index_q_norm);
    p.index_k_norm = as<bf16>(call->index_k_norm);
    p.inv_freq = as<float>(call->inv_freq);
    p.position = as<int>(call->position);
    p.entry = as<uint32_t>(call->entry);
    p.state_entry = as<uint32_t>(call->state_entry);
    p.live = as<uint8_t>(call->live);
    p.leading = as<int>(call->leading);
    p.trailing = as<int>(call->trailing);
    p.tokens = int(call->tokens);
    p.query = call->query;
    p.query_fp8 = call->kv_dtype == HLSE_DTYPE_F8E4M3;
    p.index_query = as<bf16>(call->index_query);
    p.key = as<bf16>(call->key);
    p.value = as<bf16>(call->value);
    p.index_keys = as<bf16>(call->index_keys);
    p.index_stride = call->index_stride;
    p.groups_per_block = int(call->groups_per_block);
    p.index_tables = as<uint32_t>(call->index_tables);
    p.index_width = int(call->index_width);
    p.index_written = as<uint8_t>(call->index_written);
    p.slots = as<int64_t>(call->slots);
    p.ring_keys = as<bf16>(call->ring_keys);
    p.ring_positions = as<int>(call->ring_positions);
    p.ring_key_pages = as<int64_t>(call->ring_key_pages);
    p.ring_position_pages = as<int64_t>(call->ring_position_pages);
    p.token_key_pages = as<int64_t>(call->token_key_pages);
    p.token_position_pages = as<int64_t>(call->token_position_pages);
    p.ring_override = as<uint32_t>(call->ring_override);
    if (call->kv_dtype == HLSE_DTYPE_BF16) {
        p.cache_keys = as<bf16>(call->kv_keys);
        p.cache_values = as<bf16>(call->kv_values);
        p.cache_stride = call->kv_stride;
        p.page = int(call->page);
        p.key_written = as<uint8_t>(call->key_written);
        p.value_written = as<uint8_t>(call->value_written);
    }
    p.capacity = int(call->capacity);
    p.lanes = int(call->lanes);
    p.axes = int(call->axes);
    return p;
}

int attend(Call* call, cudaStream_t stream) {
    int rows = int(call->rows), tokens = int(call->tokens);
    int64_t columns = call->columns;
    const int* position = as<int>(call->position);
    const uint8_t* live = as<uint8_t>(call->live);

    // Validate the host-planned sharding and selection mode (`src/qsa.rs` is the sole planner).
    const uint64_t l_stride = lamport_stride(call);
    const bool sharded = call->shard_attend != 0;
    if (sharded) {
        if ((rows % RANKS) != 0
            || call->ranks != RANKS || call->rank < 0 || call->rank >= RANKS
            || call->multicast == nullptr || call->unicast == nullptr || call->local == nullptr
            || l_stride < uint64_t(rows) * BLOCK_TOPK * sizeof(int)
            || call->multiprocessors < (rows / RANKS))
            return refuse(call, "sparse_layer: invalid sharded attend call (rows=%d ranks=%lld sm=%lld)",
                rows, static_cast<long long>(call->ranks),
                static_cast<long long>(call->multiprocessors));
    }
    const int chunk = sharded ? (rows / RANKS) : rows;
    const int row_start = sharded ? (int(call->rank) * chunk) : 0;
    const int row_end = sharded ? (row_start + chunk) : rows;
    const int base_t = row_start > 3 ? row_start - 3 : 0;
    const int grid_rows = row_end - base_t;

    // The index scores of every request: one block a request and 64 groups a tile, the tiles of
    // a request spread over at most 16384 / active_rows blocks.
    Scores s{};
    s.index_query = as<bf16>(call->index_query);
    s.index_keys = as<bf16>(call->index_keys);
    s.index_stride = call->index_stride;
    s.groups_per_block = int(call->groups_per_block);
    s.index_tables = as<uint32_t>(call->index_tables);
    s.index_width = int(call->index_width);
    s.position = position;
    s.entry = as<uint32_t>(call->entry);
    s.live = live;
    s.leading = as<int>(call->leading);
    s.trailing = as<int>(call->trailing);
    s.tokens = tokens;
    s.scores = as<float>(call->scores);
    s.columns = columns;
    s.row_start = row_start;
    s.row_end = row_end;
    int64_t tiles = (columns + 63) / 64;
    // Scale tile spread to ~4 active CTAs/SM for decode/verify (`chunk / 4` active requests) while
    // capping small-row spread at `2 * SMs` so every active CTA streams multiple tiles through
    // the 3-stage `cp.async` pipeline with minimal wave tail.
    int64_t spread = (int64_t(call->multiprocessors) * 16) / chunk;
    int64_t max_spread = int64_t(call->multiprocessors) * 2;
    if (spread > max_spread) spread = max_spread;
    if (spread < 4) spread = 4;
    int across = int(tiles < spread ? tiles : spread);
    if (s.groups_per_block == 16) {
        CHECKED(launch(index_scores_gpb16_kernel, dim3(grid_rows, across > 0 ? across : 1),
            dim3(128), INDEX_GPB16_SMEM, stream, false, true, s));
    } else {
        CHECKED(launch(index_scores_kernel, dim3(grid_rows, across > 0 ? across : 1), dim3(128), 0,
            stream, false, true, s));
    }

    // The selection, dispatched directly from the host-planned `select_mode` / `radix_parts`.
    int* chosen = as<int>(call->chosen);
    const float* scores = as<float>(call->scores);
    switch (call->select_mode) {
    case HLSE_SPARSE_SELECT_HISTOGRAM: {
        if (columns > HISTOGRAM_COLUMNS)
            return refuse(call, "sparse_layer: histogram selection takes <= %lld columns, got %lld",
                static_cast<long long>(HISTOGRAM_COLUMNS), static_cast<long long>(columns));
        if (sharded) {
            auto kernel = columns <= 4096 ? histogram_select_sharded_kernel<1>
                                          : histogram_select_sharded_kernel<5>;
            CHECKED(launch(kernel, dim3(chunk), dim3(1024), 0, stream, true, true, scores, position,
                live, tokens, chosen, columns, as<uint8_t>(call->multicast),
                as<uint8_t>(call->unicast), as<uint32_t>(call->local), l_stride, int(call->rank),
                rows, chunk));
        } else {
            auto kernel = columns <= 4096 ? histogram_select_kernel<1> : histogram_select_kernel<5>;
            CHECKED(launch(kernel, dim3(rows), dim3(1024), 0, stream, false, true, scores, position,
                live, tokens, chosen, columns));
        }
        break;
    }
    case HLSE_SPARSE_SELECT_RADIX: {
        const int parts = int(call->radix_parts);
        if (call->select_scratch == nullptr || parts <= 0)
            return refuse(call, "sparse_layer: radix selection requires select_scratch and radix_parts > 0");
        if (sharded) {
            CHECKED(radix::launch_select_range<true>(stream, scores, position, live, tokens, chosen,
                as<uint32_t>(call->select_scratch), columns, row_start, chunk, parts));
            CHECKED(launch(allgather_chosen_lamport_kernel, dim3(chunk), dim3(256), 0, stream, true,
                true, position, live, tokens, chosen, as<uint8_t>(call->multicast),
                as<uint8_t>(call->unicast), as<uint32_t>(call->local), l_stride, int(call->rank),
                rows, chunk));
        } else {
            CHECKED(radix::launch_select_range<false>(stream, scores, position, live, tokens, chosen,
                as<uint32_t>(call->select_scratch), columns, 0, rows, parts));
        }
        break;
    }
    case HLSE_SPARSE_SELECT_PARTITION: {
        if (sharded)
            return refuse(call, "sparse_layer: partition selection does not support sharded attend");
        if (columns > 4096
            && (call->top_scores == nullptr || call->top_indices == nullptr || call->top_width <= 0))
            return refuse(call, "sparse_layer: partition selection requires top_scores/top_indices");
        // Partitions of 4096 groups reduced to their best 512 until one partition remains, the
        // levels alternating between the two halves of the selector's buffers.
        int64_t width = columns, top_width = call->top_width;
        const float* level_scores = scores;
        const int* level_indices = nullptr;
        int level = 0;
        while (width > 4096) {
            int64_t partitions = (width + 4095) / 4096, next = partitions * 512;
            float* out_scores = as<float>(call->top_scores) + (level % 2) * rows * top_width;
            int* out_indices = as<int>(call->top_indices) + (level % 2) * rows * top_width;
            partition_top512_kernel<false><<<dim3(rows, unsigned(partitions)), 256, 0, stream>>>(
                level_scores, level_indices, out_scores, out_indices, width, int(next), position,
                live, tokens);
            CHECKED(cudaGetLastError());
            level_scores = out_scores;
            level_indices = out_indices;
            width = next;
            ++level;
        }
        partition_top512_kernel<true><<<rows, 256, 0, stream>>>(level_scores, level_indices,
            nullptr, chosen, width, SELECTION, position, live, tokens);
        CHECKED(cudaGetLastError());
        break;
    }
    default:
        return refuse(call, "sparse_layer: unsupported select_mode %lld",
            static_cast<long long>(call->select_mode));
    }

    // The attention over the selection and the merge of its splits.
    Attend a{};
    a.query = as<bf16>(call->query);
    a.keys = call->kv_keys;
    a.values = call->kv_values;
    a.key_scales = as<float>(call->key_scales);
    a.value_scales = as<float>(call->value_scales);
    a.stride = call->kv_stride;
    a.page = int(call->page);
    a.tables = as<uint32_t>(call->kv_tables);
    a.width = int(call->kv_width);
    a.entry = as<uint32_t>(call->entry);
    a.tokens = tokens;
    a.chosen = chosen;
    a.partial = as<float>(call->partial);
    a.lse = as<float>(call->lse);
    bool encoded = call->kv_dtype == HLSE_DTYPE_F8E4M3;
    const int splits = int(call->attention_splits);
    const bool valid_splits = encoded && rows > 4
        ? (splits == 8 || splits == 4)
        : (splits == 33 ? rows == 4 : (splits == 8 || splits == 4));
    if (!valid_splits)
        return refuse(call, "sparse_layer: unsupported attention_splits %lld for %d rows",
            static_cast<long long>(call->attention_splits), rows);
    a.splits = splits;
    if (encoded && rows > 4) {
        // The fields as maps of 256-byte rows: block `b`'s row `r` is row `b · stride / 256 + r`,
        // so a block's stride (bytes) must be whole rows; the maps span every block's page.
        if (call->kv_stride % HD != 0 || call->kv_blocks <= 0)
            return refuse(call, "sparse_layer: an E4M3 cache of %lld blocks %lld bytes apart: "
                "blocks of whole 256-byte rows expected", (long long)call->kv_blocks,
                (long long)call->kv_stride);
        int64_t cache_rows = (call->kv_blocks - 1) * (call->kv_stride / HD) + call->page;
        if (cache_rows >= (int64_t(1) << 31))
            return refuse(call, "sparse_layer: an E4M3 cache of %lld rows: at most 2^31 - 1 "
                "addressable", (long long)cache_rows);
        a.cache_rows = int(cache_rows);
        CUtensorMap key_map{}, value_map{};
        CUresult keys = encode_rows(&key_map, a.keys, cache_rows);
        CUresult values = encode_rows(&value_map, a.values, cache_rows);
        if (keys != CUDA_SUCCESS || values != CUDA_SUCCESS)
            return refuse(call, "sparse_layer: the E4M3 cache's tensor maps: %d, %d", int(keys),
                int(values));
        if (a.splits == 8) {
            auto kernel = sparse_attention_tcgen05_kernel<3>;
            constexpr int shared = sizeof(tcgen05::Shared<3>);
            CHECKED(launch(kernel, dim3(rows, a.splits), dim3(128), shared, stream, false, true, a,
                key_map, value_map));
        } else {
            auto kernel = sparse_attention_tcgen05_kernel<5>;
            constexpr int shared = sizeof(tcgen05::Shared<5>);
            CHECKED(launch(kernel, dim3(rows, a.splits), dim3(128), shared, stream, false, true, a,
                key_map, value_map));
        }
    } else if (encoded) {
        CHECKED(launch(sparse_attention_fp8_kernel<4, 1>, dim3(rows, a.splits), dim3(128), 0,
            stream, false, true, a));
    } else {
        auto kernel = sparse_attention_kernel;
        constexpr int shared = sizeof(AttentionShared);
        CHECKED(launch(kernel, dim3(rows, a.splits), dim3(128), shared, stream, false, true, a));
    }
    const bf16* projected = as<bf16>(call->projected);
    bf16* attended = as<bf16>(call->attended);
    if (a.splits == 33) {
        CHECKED(launch(attention_merge_tiled_kernel, dim3(rows * HEADS, 8), dim3(128), 0, stream,
            false, true, a.partial, a.lse, projected, attended));
    } else if (a.splits == 8) {
        CHECKED(launch(attention_merge_pairs_kernel<8>, dim3(rows * HEADS), dim3(128), 0, stream,
            false, true, a.partial, a.lse, projected, attended));
    } else {
        CHECKED(launch(attention_merge_pairs_kernel<4>, dim3(rows * HEADS), dim3(128), 0, stream,
            false, true, a.partial, a.lse, projected, attended));
    }
    return 0;
}

int experts(Call* call, cudaStream_t stream) {
    int rows = int(call->rows);
    int groups = rows * TOP < EXPERTS ? rows * TOP : EXPERTS;
    const bf16* x = as<bf16>(call->block_input);
    const uint4* gate_tiles = as<uint4>(call->gate_tiles);
    float* logits = as<float>(call->logits);
    int* counts = as<int>(call->counts);
    int* active = as<int>(call->active);
    int* route_rows = as<int>(call->route_rows);
    int* route_slots = as<int>(call->route_slots);
    int* slot_experts = as<int>(call->slot_experts);
    int* slot_indices = as<int>(call->slot_indices);
    float* route_weights = as<float>(call->route_weights);
    float* route_scales = as<float>(call->route_scales);
    bf16* shared_mid = as<bf16>(call->shared_mid);
    uint8_t* quantized = as<uint8_t>(call->quantized);
    fp8* quantized_scales = as<fp8>(call->quantized_scales);
    const float* first_scales = as<float>(call->first_scales);
    const float* second_scales = as<float>(call->second_scales);
    if (call->fuse_router != 0) {
        if (gate_tiles == nullptr)
            return refuse(call, "sparse_layer: fused router requires gate_tiles");
        if (rows == 4) {
            CHECKED(launch(gate_route_quantize_four_kernel, dim3(GATE_FOUR_BLOCKS), dim3(256), 0,
                stream, true, true, x, gate_tiles, logits, counts, route_rows, route_slots,
                route_weights, active, slot_experts, slot_indices, shared_mid, quantized,
                quantized_scales, first_scales));
        } else if (rows == 32) {
            CHECKED(launch(gate_route_quantize_thirtytwo_kernel, dim3(GATE_TILES, 4), dim3(256), 0,
                stream, true, true, x, gate_tiles, logits, counts, route_rows, route_slots,
                route_weights, active, slot_experts, slot_indices, shared_mid, quantized,
                quantized_scales, first_scales, second_scales, route_scales));
        } else {
            return refuse(call, "sparse_layer: fused router supports 4 or 32 rows, not %d", rows);
        }
    } else {
        // The router's product is the runtime's GEMM, which the package ran before this stage.
        // Quantize `x` and clear `counts` in one PDL launch so `route_cutoff_kernel` and
        // `expert_fused_kernel` chain directly via PDL without a `cudaMemsetAsync` barrier.
        CHECKED(launch(route_quantize_kernel, dim3(rows, H / 256), dim3(256), 0, stream, false,
            true, x, first_scales, quantized, quantized_scales, counts));
        CHECKED(launch(qsa_routing::route_cutoff_kernel, dim3(rows), dim3(256), 0, stream, false,
            true, logits, counts, route_rows, route_slots, route_weights, active, slot_experts,
            slot_indices, shared_mid, rows, GATE_ROWS, second_scales, route_scales));
    }
    const uint8_t* a = quantized;
    const uint8_t* sfa = reinterpret_cast<const uint8_t*>(quantized_scales);
    float* routed = as<float>(call->routed);
    if (rows == 4) {
        if (call->expert_partials == nullptr)
            return refuse(call, "sparse_layer: four-row experts require expert_partials");
        CHECKED(qsa_first_split_partials(a, sfa, as<uint8_t>(call->first_stream), counts, active,
            first_scales, groups, route_rows, route_slots, rows, as<float>(call->expert_partials),
            stream));
        CHECKED(qsa_down_from_partials(as<float>(call->expert_partials),
            as<uint8_t>(call->second_tiles), counts, active, first_scales, groups, route_slots,
            rows, routed, stream));
    } else {
        CHECKED(qsa_expert_fused(a, sfa, as<uint8_t>(call->first_tiles),
            as<uint8_t>(call->second_tiles), counts, active, first_scales, groups, route_rows,
            route_slots, rows, routed, stream));
    }
    return 0;
}

int collective(Call* call, cudaStream_t stream) {
    int rows = int(call->rows);
    if (call->ranks != RANKS || call->rank < 0 || call->rank >= RANKS)
        return refuse(call, "the sparse layer's module meets %d ranks, not %lld", RANKS,
            static_cast<long long>(call->ranks));
    uint64_t stride = lamport_stride(call);
    if (stride < uint64_t(rows) * H * RANKS * sizeof(bf16))
        return refuse(call, "a symmetric buffer of %lld bytes holds no three Lamport buffers of %d rows",
            static_cast<long long>(call->region_bytes), rows);
    auto* multicast = as<uint8_t>(call->multicast);
    auto* unicast = as<uint8_t>(call->unicast);
    auto* state = as<uint32_t>(call->local);
    int rank = int(call->rank);
    switch (call->stage) {
    case HLSE_SPARSE_OUTPUT:
        if (rows == 4) {
            CHECKED(launch(dense_four_collective_kernel, dim3(H / 16), dim3(256), 0, stream, true,
                true, as<bf16>(call->attended), as<uint4>(call->o_tiles),
                as<bf16>(call->reduce_output), multicast, unicast, state, stride, rank, rows));
        } else if (rows <= 256 && call->reduce_input != nullptr) {
            constexpr int K_DIM = HEADS * HD;  // the rank's attended heads
            const int bm = rows <= 128 ? 64 : 128;
            const int bn = rows <= 32 ? 16 : (rows <= 64 ? 32 : 64);
            CUtensorMap w_map{}, x_map{};
            CUresult wr = encode_bf16_2d(&w_map, call->reduce_input, H, K_DIM, bm, 64);
            CUresult xr = encode_bf16_2d(&x_map, call->attended, rows, K_DIM, bn, 64);
            if (wr != CUDA_SUCCESS || xr != CUDA_SUCCESS)
                return refuse(call, "sparse_layer: o_proj tensor maps failed: %d, %d", int(wr), int(xr));
            const dim3 grid(H / bm, (rows + bn - 1) / bn);
            if (bm == 128) {
                auto k = o_proj_fused::o_proj_lamport_tcgen05_kernel<128, 64, 3>;
                constexpr int smem = sizeof(Bf16TmaShared<128, 64, 3>);
                CHECKED(launch(k, grid, dim3(256), smem, stream, true, true, w_map, x_map,
                    as<uint4>(call->reduce_output), multicast, unicast, state, stride, rank, rows));
            } else if (bn == 16) {
                auto k = o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 16, 3>;
                constexpr int smem = sizeof(Bf16TmaShared<64, 16, 3>);
                CHECKED(launch(k, grid, dim3(128), smem, stream, true, true, w_map, x_map,
                    as<uint4>(call->reduce_output), multicast, unicast, state, stride, rank, rows));
            } else if (bn == 32) {
                auto k = o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 32, 3>;
                constexpr int smem = sizeof(Bf16TmaShared<64, 32, 3>);
                CHECKED(launch(k, grid, dim3(128), smem, stream, true, true, w_map, x_map,
                    as<uint4>(call->reduce_output), multicast, unicast, state, stride, rank, rows));
            } else {
                auto k = o_proj_fused::o_proj_lamport_tcgen05_kernel<64, 64, 3>;
                constexpr int smem = sizeof(Bf16TmaShared<64, 64, 3>);
                CHECKED(launch(k, grid, dim3(128), smem, stream, true, true, w_map, x_map,
                    as<uint4>(call->reduce_output), multicast, unicast, state, stride, rank, rows));
            }
        } else {
            return refuse(call, "the fused output projection takes 4..=256 rows, not %d", rows);
        }
        return 0;
    case HLSE_SPARSE_COMBINE:
        if (rows == 4) {
            CHECKED(launch(expert_reduce_shared_four_kernel, dim3(H / 4), dim3(32), 0, stream, true,
                true, as<bf16>(call->shared_mid), as<bf16>(call->shared_down),
                as<float>(call->routed), as<float>(call->route_weights), as<float>(call->logits),
                as<int>(call->slot_experts), as<float>(call->second_scales),
                as<bf16>(call->combined), GATE_ROWS, multicast, unicast, state, stride, rank, rows));
        } else {
            int desired_yt = rows <= 32 ? 1 : (rows <= 64 ? 2 : 4);
            int max_yt = int((call->multiprocessors * 5) / (H / 16));
            if (max_yt < 1) max_yt = 1;
            int yt = desired_yt < max_yt ? desired_yt : max_yt;
            CHECKED(launch(expert_reduce_shared_packed_collective_kernel, dim3(H / 16, yt),
                dim3(128), 0, stream, true, true, as<bf16>(call->shared_mid),
                as<bf16>(call->shared_down), as<float>(call->routed), as<float>(call->route_weights),
                as<float>(call->logits), as<float>(call->route_scales), as<uint4>(call->combined),
                rows, GATE_ROWS, multicast, unicast, state, stride, rank));
        }
        return 0;
    default:
        return refuse(call, "no collective stage %lld", static_cast<long long>(call->stage));
    }
}

int run(Call* call, cudaStream_t stream) {
    if (call->stage < HLSE_SPARSE_HYPER_NORM) return pack(call, stream);
    int rows = int(call->rows);
    if (rows < 4 || rows > 256 || call->tokens < 1 || call->tokens > rows || (rows > 4 && call->tokens != rows))
        return refuse(call, "a step of %lld tokens in %d rows: 1 to 256 tokens, padded to four rows",
            static_cast<long long>(call->tokens), rows);

    // Set by the plan entry before any capture; a stage launched without one sets them here,
    // before it launches anything, so no attribute is set behind a kernel of its own.
    CHECKED(attributes_on_device());

    switch (call->stage) {
    case HLSE_SPARSE_HYPER_NORM:
    case HLSE_SPARSE_HYPER_LOW:
    case HLSE_SPARSE_HYPER_MIX:
        return hyper(call, stream);
    case HLSE_SPARSE_PROJECT:
        if (rows != 4) return refuse(call, "the four-row projection takes four rows, not %d", rows);
        CHECKED(launch(projection::projection_four_kernel, dim3(QKV / 16), dim3(256), 0, stream, false,
            true, as<bf16>(call->block_input), as<uint4>(call->qkv_tiles), as<bf16>(call->projected)));
        return 0;
    case HLSE_SPARSE_PREPARE: {
        if (call->capacity < 1 || call->capacity > RING_ROWS || call->lanes < call->axes ||
            call->capacity * call->lanes > 32)
            return refuse(call, "a ring of %lld rows of %lld lanes", static_cast<long long>(call->capacity),
                static_cast<long long>(call->lanes));
        CHECKED(launch(prepare_kernel<true>, dim3(2 * rows), dim3(PREPARE_THREADS), 0, stream, false, true,
            prepare_of(call), rows));
        return 0;
    }
    case HLSE_SPARSE_ATTEND:
        if (call->kv_dtype != HLSE_DTYPE_BF16 && call->kv_dtype != HLSE_DTYPE_F8E4M3)
            return refuse(call, "a cache of element type %lld: BF16 or E4M3", static_cast<long long>(call->kv_dtype));
        return attend(call, stream);
    case HLSE_SPARSE_EXPERTS:
        return experts(call, stream);
    case HLSE_SPARSE_OUTPUT:
    case HLSE_SPARSE_COMBINE:
        return collective(call, stream);
    default:
        return refuse(call, "no stage %lld", static_cast<long long>(call->stage));
    }
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_sparse_layer_call* call, void* stream) {
    if (call == nullptr) return 1;
    return run(call, static_cast<cudaStream_t>(stream));
}

/// The module's plan entry (`hlse_plan.h`): the host work a forward stage's launch does first on
/// the current device, done before any capture of a launch. It sets the function attributes
/// every forward stage shares (`attributes_on_device`) and runs nothing on the device
/// (`plan->runs` stays 0): the all-reduced stages are issued as collectives. A weight repack is
/// no forward stage and plans nothing.
extern "C" int32_t hlse_plan(const hlse_sparse_layer_call* call, struct hlse_plan* plan, void* stream) {
    (void)plan;
    (void)stream;
    if (call == nullptr) return 1;
    if (call->stage < HLSE_SPARSE_HYPER_NORM) return 0;

    // The call structure is the caller's writable one; only its message is written.
    Call* reported = const_cast<Call*>(call);
    if (cudaError_t status = attributes_on_device())
        return refuse(reported, "setting the kernels' attributes: %s", cudaGetErrorString(status));
    return 0;
}
