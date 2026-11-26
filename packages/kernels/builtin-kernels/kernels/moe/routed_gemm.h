// SPDX-License-Identifier: Apache-2.0

// The entry of a routed product of trtllm-gen's batched-GEMM library: the call, checked against
// the shape the module was compiled for, passed to the library's runner.
//
// What the entry owns: the checks that turn a misplaced operand into a message (the compiled
// shape, the operand dtypes, the scratch floor), the per-call tactic choice, and the device word
// the GEMM bounds its M by -- the padded route count. What it does not own: any arithmetic. The
// product is the library's, and everything the call states is either its shape or an operand.
//
// The routed products (the BF16 first product, `gate_up.cu`, and second, `down.cu`, and their
// NVFP4 forms, `nvfp4_gate_up.cu` and `nvfp4_down.cu`) differ only in their runner, the element
// type they write, the rows the runner sizes its tactics by, what the call's counts must satisfy
// and the operands the runner takes. An entry unit includes its call structure's header, then
// this one, states those differences as a `Product` (`using Runner`, `kOutput`, `runner()`,
// `rows(call)`, `counts(call)`, `run(...)`) and defines its C entry as
// `evoserve::trtllm::routed::entry<Product>(call, stream)`.
//
// The build states the shape as definitions (`evoserve_compile.trtllm.shape_definitions`).

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <type_traits>

#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h"
#include "flashinfer/trtllm/fused_moe/runner.h"

#include <evoserve_trtllm/cubins.h>

#ifndef EVOSERVE_HIDDEN
#error "EVOSERVE_HIDDEN is not defined; the build states the module's shape"
#endif
#ifndef EVOSERVE_INTERMEDIATE
#error "EVOSERVE_INTERMEDIATE is not defined"
#endif
#ifndef EVOSERVE_EXPERTS
#error "EVOSERVE_EXPERTS is not defined"
#endif
#ifndef EVOSERVE_TOP
#error "EVOSERVE_TOP is not defined"
#endif
#ifndef EVOSERVE_TILE_TOKENS
#error "EVOSERVE_TILE_TOKENS is not defined"
#endif
#ifndef EVOSERVE_TILE_COLUMNS
#error "EVOSERVE_TILE_COLUMNS is not defined"
#endif
#ifndef EVOSERVE_CLUSTER_ROWS
#error "EVOSERVE_CLUSTER_ROWS is not defined"
#endif
#ifndef EVOSERVE_CLUSTER_COLUMNS
#error "EVOSERVE_CLUSTER_COLUMNS is not defined"
#endif

namespace evoserve::trtllm::routed {
namespace {

namespace btg = batchedGemm::trtllm::gen;

constexpr int32_t kHidden = EVOSERVE_HIDDEN;
constexpr int32_t kIntermediate = EVOSERVE_INTERMEDIATE;
constexpr int32_t kExperts = EVOSERVE_EXPERTS;
constexpr int32_t kTop = EVOSERVE_TOP;
// The MMA tactic the module's cubins were selected for: the module's constant tile and cluster.
constexpr int32_t kTileTokens = EVOSERVE_TILE_TOKENS;
constexpr int32_t kTileColumns = EVOSERVE_TILE_COLUMNS;
constexpr int32_t kClusterRows = EVOSERVE_CLUSTER_ROWS;
constexpr int32_t kClusterColumns = EVOSERVE_CLUSTER_COLUMNS;

// The weights' block scales: the module serves the library's variants whose *weight* scales are
// the plain `[experts, rows, columns/16]` table. The 8x4-tiled variants are a different shard
// layout and other constants, and a module built for one may not read the other.
constexpr batchedGemm::gemm::MatrixLayout kWeightLayout = batchedGemm::gemm::MatrixLayout::MajorK;

// The problem a call states, as the runner takes it.
struct Problem {
  int32_t top;
  int32_t hidden;
  int32_t intermediate;
  int32_t experts;
  // The rows the runner sizes its tactics by: the product's own (`Product::rows`).
  int32_t rows;
};

template <typename Call>
int refuse(Call* call, char const* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

// Whether the call's shape is the one the module was compiled for, and its counts are what the
// product needs. The tactic is compiled in: the tiles, the cluster, the operand types and the
// epilogue belong to the cubins the module published, so a call of another shape would be read by
// a kernel addressing rows and columns it does not have.
template <typename Product, typename Call>
bool compiled_for(Call const* call) {
  if (call->hidden_size != kHidden || call->intermediate != kIntermediate ||
      call->experts != kExperts) {
    return false;
  }
  if (call->top > kTop || call->top <= 0) {
    return false;
  }
  return Product::counts(call);
}

// The message for a refused shape.
template <typename Call>
int refuse_shape(Call* call) {
  char message[512];
  std::snprintf(message, sizeof(message),
                "this module is compiled for hidden %d, intermediate %d, experts %d, top up to %d "
                "and was passed hidden %lld, intermediate %lld, experts %lld, top %lld",
                kHidden, kIntermediate, kExperts, kTop, static_cast<long long>(call->hidden_size),
                static_cast<long long>(call->intermediate), static_cast<long long>(call->experts),
                static_cast<long long>(call->top));
  return refuse(call, message);
}

// `TrtllmGenBatchedGemmRunner::run` reads and inserts into a module-global
// `globalTrtllmGenBatchedGemmModuleCache` (`std::unordered_map`) without
// internal locking. Serialize `Product::run` across ranks of the same process
// so concurrent multi-GPU rehearsal/capture threads cannot corrupt the table.
std::mutex& runner_mutex() {
  static std::mutex mutex;
  return mutex;
}

// The launch itself: every check the entry makes, then the library's product.
//
// It returns 0 or a refusal with `call->error` filled, and it may throw: the library's runner
// construction and its own `TLLM_CHECK`s raise `TllmException`, which `entry` turns into a message.
template <typename Product, typename Call>
int launch(Call* call, void* stream) {
  std::memset(call->error, 0, sizeof(call->error));
  // The element type of the call's output tensor (`abi::code`) is the one the module's cubins
  // write: BF16 rows, or the bytes of NVFP4 codes.
  if (call->dtype != Product::kOutput) {
    char message[256];
    std::snprintf(message, sizeof(message),
                  "this module writes element type %d and the call's output is %lld",
                  static_cast<int>(Product::kOutput), static_cast<long long>(call->dtype));
    return refuse(call, message);
  }
  if (!compiled_for<Product>(call)) {
    return refuse_shape(call);
  }
  // The tile and cluster the module's constants state are the ones the published cubins carry; a call of
  // another tactic belongs to another module, and this is the refusal that says so rather than a
  // launch into a shape mismatch.
  if (call->tile_m != kTileTokens || call->tile_n != kTileColumns ||
      call->cluster_m != kClusterRows || call->cluster_n != kClusterColumns) {
    char message[512];
    std::snprintf(message, sizeof(message),
                  "this module's cubins are tile %dx%d, cluster %dx%d, and the call states tile "
                  "%lldx%lld, cluster %lldx%lld",
                  kTileTokens, kTileColumns, kClusterRows, kClusterColumns,
                  static_cast<long long>(call->tile_m), static_cast<long long>(call->tile_n),
                  static_cast<long long>(call->cluster_m), static_cast<long long>(call->cluster_n));
    return refuse(call, message);
  }

  Problem const problem{
      static_cast<int32_t>(call->top),          static_cast<int32_t>(call->hidden_size),
      static_cast<int32_t>(call->intermediate), static_cast<int32_t>(call->experts),
      Product::rows(call),
  };

  auto& runner = Product::runner();
  int32_t config = runner.getDefaultValidConfigIndex(
      problem.top, problem.hidden, problem.intermediate, problem.experts, problem.rows);
  if (config < 0) {
    return refuse(call, "no compiled tactic serves this problem's shape");
  }

  // Blackwell SM100 tactic refinements over FlashInfer's generic default heuristic:
  //
  // 1. Single-K-tile routed GEMM (`contraction_k <= mTileK`, e.g. FC2 at `K = 128`): MMA duration
  //    already hides TMA latency with 4 stages, while deeper pipelines consume 218-230 KB of SMEM
  //    and impede downstream PDL co-residency (`evoserve_combine_add_f32_bf16`). Selecting the
  //    minimum-SMEM valid config unlocks PDL overlap across all token tile sizes (`mTileN >= 8`).
  // 2. Narrow memory-bound multi-K-tile GEMM (`mTileN <= 8`, `contraction_k > mTileK`, e.g. FC1
  //    at `K = 2048`): 8-row MMA tiles are weight-bandwidth bound, so disabling 2x MMA loop
  //    unrolling (`mUseUnrollLoop2xForMma = false`) avoids double-stage stall/register overhead
  //    while retaining the full persistent TMA prefetch depth (`s6`).
  constexpr bool kIsGemm2 =
      std::is_same_v<typename Product::Runner,
                     tensorrt_llm::kernels::trtllmgen_moe::Gemm2::Runner>;
  int32_t const contraction_k = kIsGemm2 ? problem.intermediate : problem.hidden;
  batchedGemm::batchedGemm::BatchedGemmInterface const iface;
  auto const* configs = iface.getBatchedGemmConfigs();
  size_t const num_configs = iface.getNumBatchedGemmConfigs();
  if (configs != nullptr && static_cast<size_t>(config) < num_configs) {
    auto const& def = configs[config];
    if (contraction_k <= def.mOptions.mTileK && def.mOptions.mTileN >= 16) {
      uint32_t best_smem = def.mSharedMemSize;
      for (int64_t const cand_i64 : runner.getPassingConfigIndices()) {
        int32_t const cand = static_cast<int32_t>(cand_i64);
        if (cand < 0 || static_cast<size_t>(cand) >= num_configs || cand == config) {
          continue;
        }
        auto const& c = configs[cand];
        if (c.mSharedMemSize >= best_smem) {
          continue;
        }
        if (c.mOptions.mTileM == def.mOptions.mTileM &&
            c.mOptions.mTileN == def.mOptions.mTileN &&
            c.mOptions.mTileK == def.mOptions.mTileK &&
            c.mOptions.mClusterDimX == def.mOptions.mClusterDimX &&
            c.mOptions.mClusterDimY == def.mOptions.mClusterDimY &&
            c.mOptions.mTileScheduler == def.mOptions.mTileScheduler &&
            c.mOptions.mNumSlicesForSplitK == def.mOptions.mNumSlicesForSplitK &&
            c.mOptions.mUseUnrollLoop2xForMma == def.mOptions.mUseUnrollLoop2xForMma &&
            runner.isValidConfigIndex(cand, problem.top, problem.hidden, problem.intermediate,
                                      problem.experts, problem.rows)) {
          best_smem = c.mSharedMemSize;
          config = cand;
        }
      }
    } else if (def.mOptions.mTileN <= 8 && def.mOptions.mUseUnrollLoop2xForMma) {
      uint32_t best_smem = 0;
      for (int64_t const cand_i64 : runner.getPassingConfigIndices()) {
        int32_t const cand = static_cast<int32_t>(cand_i64);
        if (cand < 0 || static_cast<size_t>(cand) >= num_configs || cand == config) {
          continue;
        }
        auto const& c = configs[cand];
        if (c.mOptions.mUseUnrollLoop2xForMma || c.mSharedMemSize <= best_smem) {
          continue;
        }
        if (c.mOptions.mTileM == def.mOptions.mTileM &&
            c.mOptions.mTileN == def.mOptions.mTileN &&
            c.mOptions.mTileK == def.mOptions.mTileK &&
            c.mOptions.mClusterDimX == def.mOptions.mClusterDimX &&
            c.mOptions.mClusterDimY == def.mOptions.mClusterDimY &&
            c.mOptions.mTileScheduler == def.mOptions.mTileScheduler &&
            c.mOptions.mNumSlicesForSplitK == def.mOptions.mNumSlicesForSplitK &&
            runner.isValidConfigIndex(cand, problem.top, problem.hidden, problem.intermediate,
                                      problem.experts, problem.rows)) {
          best_smem = c.mSharedMemSize;
          config = cand;
        }
      }
    }
  }
  // The library's own requirement for the chosen tactic. A buffer shorter than that is refused
  // with both numbers -- the caller sizes it from the bucket's route count
  // (`nn::functional::moe`), and a step that grows one is a host allocation inside a captured
  // graph. No bias table: the kernels index one per expert, the operator has none, and a null
  // pointer is what the runner takes for that.
  size_t const needed = runner.getWorkspaceSizeInBytes(
      problem.top, problem.hidden, problem.intermediate, problem.experts, problem.rows, config);
  if (static_cast<size_t>(call->workspace_bytes) < needed) {
    char message[512];
    std::snprintf(message, sizeof(message),
                  "the product's tactic needs %zu bytes of scratch and the step provided %lld: the "
                  "caller sizes this buffer, and the entry never grows one",
                  needed, static_cast<long long>(call->workspace_bytes));
    return refuse(call, message);
  }
  cudaStream_t const order = reinterpret_cast<cudaStream_t>(stream);

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return refuse(call, "the entry could not read the device the call runs on");
  }

  // The GEMM bounds its M by the padded route count the sort wrote on the device, which is the
  // replay's own: a graph captured once reads each step's count.
  auto* padded_routes = const_cast<int32_t*>(call->total_padded_tokens);
  {
    std::lock_guard<std::mutex> held(runner_mutex());
    Product::run(runner, call, problem, padded_routes, call->workspace, device, order, config);
  }
  return 0;
}

// The operator's entry: the launch, and the library's exceptions turned into messages.
//
// An exception raised inside the library's runner would otherwise cross the C boundary, where
// nothing may unwind: the process ends and the only message a log holds is the runtime's own
// (`internal error: entered unreachable code`), which names neither the operator nor the reason
// the library refused. A thrown `TllmException` states one, so it goes into the call's error buffer
// and the entry returns a refusal like every other one it makes.
template <typename Product, typename Call>
int entry(Call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch<Product>(call, stream);
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "the library's launch failed without stating why");
  }
}

}  // namespace
}  // namespace evoserve::trtllm::routed
