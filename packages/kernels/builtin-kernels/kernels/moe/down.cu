// SPDX-License-Identifier: Apache-2.0

// The route_gemm_bf16 entry: trtllm-gen's routed BF16 second matrix (`BlockMajorK(64)` +
// `Shuffled(128)`) behind `routed_gemm.h`.

#include "down.h"

#include "routed_gemm.h"

namespace {

namespace routed = hlse::trtllm::routed;

struct SecondMatrixBf16 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::Gemm2::Runner;
  using Call = hlse_route_gemm_bf16_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_BF16;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::Bfloat16,
        /*dtypeWeights=*/routed::btg::Dtype::Bfloat16,
        /*dtypeOutput=*/routed::btg::Dtype::Bfloat16,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/batchedGemm::gemm::MatrixLayout::BlockMajorK,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  static int32_t rows(Call const* call) { return static_cast<int32_t>(call->tokens); }

  // The routes' BF16 rows: `[rows, hidden]`.
  static uint64_t out_bytes(uint64_t rows) { return rows * routed::kHidden * 2; }

  static bool counts(Call const* call) {
    return call->tokens > 0 && call->routes >= call->tokens * call->top;
  }

  static void run(Runner& runner, Call* call, routed::Problem const& problem,
                  int32_t* padded_routes, void* workspace, int device, cudaStream_t order,
                  int32_t config) {
    runner.run(const_cast<void*>(call->hidden), /*permutedHiddenStateScale=*/nullptr,
               const_cast<void*>(call->weights), /*weightScale=*/nullptr,
               /*perTokenScales=*/nullptr, /*perChannelScales=*/nullptr,
               /*outputScalesScalar=*/nullptr, /*ptrBias=*/nullptr, call->out,
               /*outputScale=*/nullptr, problem.top, problem.hidden, problem.intermediate,
               problem.experts, problem.rows, const_cast<int32_t*>(call->num_non_exiting_tiles),
               padded_routes, const_cast<int32_t*>(call->tile_to_expert),
               const_cast<int32_t*>(call->tile_to_limit), workspace, device, order, config,
               /*enable_pdl=*/true);
  }
};

}  // namespace

extern "C" int hlse_launch(hlse_route_gemm_bf16_call* call, void* stream) {
  return routed::entry<SecondMatrixBf16>(call, stream);
}

extern "C" int hlse_plan(hlse_route_gemm_bf16_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<SecondMatrixBf16>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<SecondMatrixBf16>(); }
