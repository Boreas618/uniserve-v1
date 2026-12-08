// SPDX-License-Identifier: Apache-2.0

// The routed BF16 first product's entry: trtllm-gen's routed BF16 first matrix (`BlockMajorK(64)` +
// `InterleavedShuffled(128)`, fused SwiGLU) behind `routed_gemm.h`.

#include "gate_up.h"

#include "routed_gemm.h"

namespace {

namespace routed = hlse::trtllm::routed;

using ActivationType = tensorrt_llm::kernels::trtllmgen_moe::MoE::ActivationType;

struct FirstMatrixBf16 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::PermuteGemm1::Runner;
  using Call = hlse_gather_gemm_bf16_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_BF16;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::Bfloat16,
        /*dtypeWeights=*/routed::btg::Dtype::Bfloat16,
        /*dtypeOutput=*/routed::btg::Dtype::Bfloat16,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*activationType=*/ActivationType::Swiglu,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/batchedGemm::gemm::MatrixLayout::BlockMajorK,
        /*biasType=*/batchedGemm::gemm::BiasType::None,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  static int32_t rows(Call const* call) { return static_cast<int32_t>(call->tokens); }

  // The gated BF16 rows: `[rows, intermediate]`.
  static uint64_t out_bytes(uint64_t rows) { return rows * routed::kIntermediate * 2; }

  static bool counts(Call const* call) {
    return call->tokens > 0 && call->routes >= call->tokens * call->top;
  }

  static void run(Runner& runner, Call* call, routed::Problem const& problem,
                  int32_t* padded_routes, void* workspace, int device, cudaStream_t order,
                  int32_t config) {
    runner.run(const_cast<void*>(call->hidden), /*hiddenStateScale=*/nullptr,
               const_cast<void*>(call->weights), /*weightScale=*/nullptr,
               /*perTokenScales=*/nullptr, /*perChannelScales=*/nullptr,
               /*outputScalesScalar=*/nullptr, /*outputScalesGateScalar=*/nullptr,
               /*bias=*/nullptr, /*gatedActAlpha=*/nullptr, /*gatedActBeta=*/nullptr,
               /*clampLimit=*/nullptr, /*permutedIdxToBiasRowIdx=*/nullptr, call->out,
               /*outputScale=*/nullptr, problem.top, problem.hidden, problem.intermediate,
               problem.experts, problem.rows, const_cast<int32_t*>(call->permuted_to_token),
               const_cast<int32_t*>(call->num_non_exiting_tiles), padded_routes,
               const_cast<int32_t*>(call->tile_to_expert),
               const_cast<int32_t*>(call->tile_to_limit), workspace,
               /*useRoutingScalesOnInput=*/false, device, order, config, /*enable_pdl=*/true);
  }
};

}  // namespace

extern "C" int hlse_launch(hlse_gather_gemm_bf16_call* call, void* stream) {
  return routed::entry<FirstMatrixBf16>(call, stream);
}

extern "C" int hlse_plan(hlse_gather_gemm_bf16_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<FirstMatrixBf16>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<FirstMatrixBf16>(); }
