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
// An entry unit includes its call structure's header, then
// this one, states those differences as a `Product` (`using Runner`, `kOutput`, `make_runner()`,
// `rows(call)`, `counts(call)`, `out_bytes(rows)`, `run(...)`, and `out_scale_bytes(rows)` when
// the call has an `out_scale`) and defines its C entries as
// `hlse::trtllm::routed::entry<Product>(call, stream)`,
// `hlse::trtllm::routed::plan_entry<Product>(call, plan, stream)` and
// `hlse::trtllm::routed::unload<Product>()`.
//
// The plan entry (`hlse_plan`, `hlse_planning.h`) makes, before any capture, the host work of a
// call's first launch: the runner's construction and its tactic choice, and the load of the chosen
// tactic's cubin, which the library makes inside its first `run` of the tactic on a context
// (`BatchedGemmInterface::run`'s module cache, keyed by context and kernel name). It runs each
// tactic once per device, with the routing counts zeroed so every CTA exits before reading an
// operand (`plan`).
//
// A launch holds the same rule from its side (`launch`): under a capture it refuses a tactic its
// device has not run outside one, so the cubin's load is never captured, and a launch outside a
// capture records its tactic as a plan's run does.
//
// The build states the shape as definitions (`routed_gemm_build.shape_definitions`).

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h"
#include "flashinfer/trtllm/fused_moe/runner.h"

#include <hlse_planning.h>
#include <hlse_trtllm/cubins.h>

#ifndef HLSE_HIDDEN
#error "HLSE_HIDDEN is not defined; the build states the module's shape"
#endif
#ifndef HLSE_INTERMEDIATE
#error "HLSE_INTERMEDIATE is not defined"
#endif
#ifndef HLSE_EXPERTS
#error "HLSE_EXPERTS is not defined"
#endif
#ifndef HLSE_TOP
#error "HLSE_TOP is not defined"
#endif
#ifndef HLSE_TILE_TOKENS
#error "HLSE_TILE_TOKENS is not defined"
#endif
#ifndef HLSE_TILE_COLUMNS
#error "HLSE_TILE_COLUMNS is not defined"
#endif
#ifndef HLSE_CLUSTER_ROWS
#error "HLSE_CLUSTER_ROWS is not defined"
#endif
#ifndef HLSE_CLUSTER_COLUMNS
#error "HLSE_CLUSTER_COLUMNS is not defined"
#endif

namespace hlse::trtllm::routed {
namespace {

namespace btg = batchedGemm::trtllm::gen;

constexpr int32_t kHidden = HLSE_HIDDEN;
constexpr int32_t kIntermediate = HLSE_INTERMEDIATE;
constexpr int32_t kExperts = HLSE_EXPERTS;
constexpr int32_t kTop = HLSE_TOP;
// The MMA tactic the module's cubins were selected for: the module's constant tile and cluster.
constexpr int32_t kTileTokens = HLSE_TILE_TOKENS;
constexpr int32_t kTileColumns = HLSE_TILE_COLUMNS;
constexpr int32_t kClusterRows = HLSE_CLUSTER_ROWS;
constexpr int32_t kClusterColumns = HLSE_CLUSTER_COLUMNS;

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
// internal locking. Serialize `Product::run` and runner lifetime across ranks
// of the same process so concurrent device threads cannot corrupt the table.
std::mutex& runner_mutex() {
  static std::mutex mutex;
  return mutex;
}

template <typename Product>
std::unique_ptr<typename Product::Runner>& runner_slot() {
  static std::unique_ptr<typename Product::Runner> slot;
  return slot;
}

template <typename Product>
typename Product::Runner& runner_of() {
  std::lock_guard<std::mutex> held(runner_mutex());
  auto& slot = runner_slot<Product>();
  if (!slot) {
    slot = Product::make_runner();
  }
  return *slot;
}

// Every check of the call the entries make before they choose a tactic: the output's element
// type, the compiled shape and counts, and the compiled tile and cluster. Returns 0 or a refusal
// with `call->error` filled.
template <typename Product, typename Call>
int check(Call* call) {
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
  return 0;
}

// The problem a checked call states.
template <typename Product, typename Call>
Problem problem_of(Call const* call) {
  return Problem{
      static_cast<int32_t>(call->top),          static_cast<int32_t>(call->hidden_size),
      static_cast<int32_t>(call->intermediate), static_cast<int32_t>(call->experts),
      Product::rows(call),
  };
}

template <typename Config>
bool same_tile_and_scheduler(Config const& candidate, Config const& baseline) {
  return candidate.mOptions.mTileM == baseline.mOptions.mTileM &&
         candidate.mOptions.mTileN == baseline.mOptions.mTileN &&
         candidate.mOptions.mTileK == baseline.mOptions.mTileK &&
         candidate.mOptions.mClusterDimX == baseline.mOptions.mClusterDimX &&
         candidate.mOptions.mClusterDimY == baseline.mOptions.mClusterDimY &&
         candidate.mOptions.mTileScheduler == baseline.mOptions.mTileScheduler &&
         candidate.mOptions.mNumSlicesForSplitK == baseline.mOptions.mNumSlicesForSplitK;
}

// The tactic (the runner's config index) the entries run for `problem`, or a negative index when
// no compiled tactic serves it. The choice is host work over the runner's table alone, so the
// plan entry and a launch of one problem choose the same tactic.
template <typename Product>
int32_t tactic(typename Product::Runner& runner, Problem const& problem) {
  int32_t config = runner.getDefaultValidConfigIndex(
      problem.top, problem.hidden, problem.intermediate, problem.experts, problem.rows);
  if (config < 0) {
    return config;
  }

  // Blackwell SM100 tactic refinements over FlashInfer's generic default heuristic:
  //
  // 1. Single-K-tile routed GEMM (`contraction_k <= mTileK`, e.g. FC2 at `K = 128`): MMA duration
  //    already hides TMA latency with 4 stages, while deeper pipelines consume 218-230 KB of SMEM
  //    and impede downstream PDL co-residency (`hlse_combine_add_f32_bf16`). Selecting the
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
        if (same_tile_and_scheduler(c, def) &&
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
        if (same_tile_and_scheduler(c, def) &&
            runner.isValidConfigIndex(cand, problem.top, problem.hidden, problem.intermediate,
                                      problem.experts, problem.rows)) {
          best_smem = c.mSharedMemSize;
          config = cand;
        }
      }
    }
  }
  return config;
}

// The library's own workspace requirement for the chosen tactic, or a refusal (nonzero, with
// `call->error` filled) when the call's workspace is shorter. A buffer shorter than that is
// refused with both numbers -- the caller sizes it from the bucket's route count
// (`nn::functional::moe`), and a step that grows one is a host allocation inside a captured
// graph. No bias table: the kernels index one per expert, the operator has none, and a null
// pointer is what the runner takes for that.
template <typename Product, typename Call>
int workspace_of(Call* call, typename Product::Runner& runner, Problem const& problem,
                 int32_t config, size_t* needed) {
  *needed = runner.getWorkspaceSizeInBytes(problem.top, problem.hidden, problem.intermediate,
                                           problem.experts, problem.rows, config);
  if (static_cast<size_t>(call->workspace_bytes) < *needed) {
    char message[512];
    std::snprintf(message, sizeof(message),
                  "the product's tactic needs %zu bytes of scratch and the step provided %lld: the "
                  "caller sizes this buffer, and the entry never grows one",
                  *needed, static_cast<long long>(call->workspace_bytes));
    return refuse(call, message);
  }
  return 0;
}

// The tactics each device ran outside a capture, by a plan's run or by a launch: a tactic is one
// kernel of the runner's table, and the library loads its cubin inside the tactic's first run on a
// context.
hlse::DeviceSet<int32_t>& planned_tactics() {
  static hlse::DeviceSet<int32_t> set;
  return set;
}

// The launch itself: every check the entry makes, then the library's product.
//
// It returns 0 or a refusal with `call->error` filled, and it may throw: the library's runner
// construction and its own `TLLM_CHECK`s raise `TllmException`, which `entry` turns into a message.
template <typename Product, typename Call>
int launch(Call* call, void* stream) {
  if (int const refused = check<Product>(call)) {
    return refused;
  }
  Problem const problem = problem_of<Product>(call);
  auto& runner = runner_of<Product>();
  int32_t const config = tactic<Product>(runner, problem);
  if (config < 0) {
    return refuse(call, "no compiled tactic serves this problem's shape");
  }
  size_t needed = 0;
  if (int const refused = workspace_of<Product>(call, runner, problem, config, &needed)) {
    return refused;
  }
  cudaStream_t const order = reinterpret_cast<cudaStream_t>(stream);

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return refuse(call, "the entry could not read the device the call runs on");
  }

  // The tactic's first run on a device loads its cubin, and a load is never captured
  // (`hlse_planning.h`): a capture that reaches a tactic this device has not run is refused, and
  // the step runs eagerly instead, which is the run that records the tactic below.
  bool const captured = hlse::capturing(stream);
  if (hlse::captures_first_use(planned_tactics(), device, config, captured)) {
    return refuse(call,
                  "this graph was captured before the routed product ran this tactic on this "
                  "device: plan the call (hlse_plan) or run it once outside a capture first");
  }

  // The GEMM bounds its M by the padded route count the sort wrote on the device, which is the
  // replay's own: a graph captured once reads each step's count.
  auto* padded_routes = const_cast<int32_t*>(call->total_padded_tokens);
  {
    std::lock_guard<std::mutex> held(runner_mutex());
    Product::run(runner, call, problem, padded_routes, call->workspace, device, order, config);
  }
  if (!captured) {
    planned_tactics().insert(device, config);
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

// Whether a call gathers its routes' tokens through a permuted index (the first products), and
// whether it writes block scales beside its output (the NVFP4 and MXFP4 first products).
template <typename Call, typename = void>
struct Gathers : std::false_type {};
template <typename Call>
struct Gathers<Call, std::void_t<decltype(std::declval<Call&>().permuted_to_token)>>
    : std::true_type {};

template <typename Call, typename = void>
struct Scales : std::false_type {};
template <typename Call>
struct Scales<Call, std::void_t<decltype(std::declval<Call&>().out_scale)>> : std::true_type {};

// The plan itself: the launch's checks and tactic choice, then, once per device and tactic, the
// library's product over the plan's scratch.
//
// The run reads the call's weights, weight scales and activations where they lie, and nothing
// else of the call. Its routing operands are on the scratch, zeroed: no CTA is non-exiting and the
// padded route count is zero, so every CTA of the grid exits before it reads an operand or writes
// a row. The scratch holds, front to back,
//   tile_to_expert, tile_to_limit  `ctas` int32 each, zeroed;
//   num_non_exiting_tiles, total_padded_tokens  one int32 each, zeroed;
//   permuted_to_token (first products)  `padded` int32, zeroed;
//   workspace  the tactic's `getWorkspaceSizeInBytes`, zeroed;
//   out  `Product::out_bytes(padded)`;
//   out_scale (block-scaled first products)  `Product::out_scale_bytes(padded)`,
// where `ctas` is the library's bound on the grid's tiles for the problem
// (`Routing::getMaxNumCtasInBatchDim`) and `padded = ctas * tile_tokens` its bound on the padded
// routes, the sizes the runner builds its descriptors over.
template <typename Product, typename Call>
int plan(Call* call, hlse_plan* plan, void* stream) {
  if (int const refused = check<Product>(call)) {
    return refused;
  }
  Problem const problem = problem_of<Product>(call);
  auto& runner = runner_of<Product>();
  int32_t const config = tactic<Product>(runner, problem);
  if (config < 0) {
    return refuse(call, "no compiled tactic serves this problem's shape");
  }
  size_t needed = 0;
  if (int const refused = workspace_of<Product>(call, runner, problem, config, &needed)) {
    return refused;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return refuse(call, "the entry could not read the device the call runs on");
  }
  if (planned_tactics().contains(device, config)) {
    return 0;
  }

  int32_t const ctas = tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
      problem.rows, problem.top, problem.experts, kTileTokens);
  uint64_t const padded = static_cast<uint64_t>(ctas) * static_cast<uint64_t>(kTileTokens);
  uint64_t const tile_bytes = static_cast<uint64_t>(ctas) * sizeof(int32_t);

  // The operands the run reads as indices and counts first, so that one clear covers them.
  hlse::Scratch scratch(*plan);
  Call planned = *call;
  auto* tile_to_expert = static_cast<int32_t*>(scratch.take(tile_bytes));
  auto* tile_to_limit = static_cast<int32_t*>(scratch.take(tile_bytes));
  auto* counts = static_cast<int32_t*>(scratch.take(2 * sizeof(int32_t)));
  planned.tile_to_expert = tile_to_expert;
  planned.tile_to_limit = tile_to_limit;
  planned.num_non_exiting_tiles = counts;
  planned.total_padded_tokens = counts + 1;
  if constexpr (Gathers<Call>::value) {
    planned.permuted_to_token = static_cast<int32_t*>(scratch.take(padded * sizeof(int32_t)));
  }
  planned.workspace = scratch.take(needed);
  planned.workspace_bytes = static_cast<int64_t>(needed);
  uint64_t const cleared = scratch.needed();

  planned.out = scratch.take(Product::out_bytes(padded));
  if constexpr (Scales<Call>::value) {
    planned.out_scale = scratch.take(Product::out_scale_bytes(padded));
  }
  if (!scratch.fits()) {
    char message[256];
    std::snprintf(message, sizeof(message),
                  "planning the routed product needs %llu bytes of scratch and the plan holds %llu",
                  static_cast<unsigned long long>(scratch.needed()),
                  static_cast<unsigned long long>(scratch.held()));
    refuse(call, message);
    return scratch.request_more(plan);
  }

  cudaStream_t const order = reinterpret_cast<cudaStream_t>(stream);
  if (cudaMemsetAsync(tile_to_expert, 0, cleared, order) != cudaSuccess) {
    return refuse(call, "planning the routed product could not clear its routing operands");
  }
  {
    std::lock_guard<std::mutex> held(runner_mutex());
    Product::run(runner, &planned, problem, counts + 1, planned.workspace, device, order, config);
  }
  plan->runs += 1;
  planned_tactics().insert(device, config);
  return 0;
}

// The operator's plan entry: the plan, and the library's exceptions turned into messages, as
// `entry` turns a launch's.
template <typename Product, typename Call>
int plan_entry(Call* call, hlse_plan* plan_record, void* stream) {
  if (call == nullptr || plan_record == nullptr) {
    return 1;
  }
  try {
    return plan<Product>(call, plan_record, stream);
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "the library's plan failed without stating why");
  }
}

template <typename Product>
void unload() {
  {
    std::lock_guard<std::mutex> held(runner_mutex());
    runner_slot<Product>().reset();
  }
  planned_tactics().clear();
}

}  // namespace
}  // namespace hlse::trtllm::routed
