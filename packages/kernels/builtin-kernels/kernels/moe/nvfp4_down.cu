// SPDX-License-Identifier: Apache-2.0

// The routed NVFP4 second product's entry: trtllm-gen's routed block-scaled second matrix over the
// gated rows' E2M1 codes the first product wrote, behind `routed_gemm.h`. It is FlashInfer's
// trtllm-gen FP4 MoE second product (`Gemm2::Runner`): each permuted row's product with its
// expert's down rows, times the expert's alpha (`KernelParams`'s `ptrScaleC`), rounded once into
// a BF16 row.

#include "nvfp4_down.h"

#include "routed_gemm.h"

namespace {

namespace routed = hlse::trtllm::routed;

struct SecondMatrixNvfp4 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::Gemm2::Runner;
  using Call = hlse_route_gemm_nvfp4_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_BF16;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::E2m1,
        /*dtypeWeights=*/routed::btg::Dtype::E2m1,
        /*dtypeOutput=*/routed::btg::Dtype::Bfloat16,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/routed::kWeightLayout,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  // The second product's tactics and grid are sized by the tokens whose routes it reads: the
  // sort's tiles of `tokens · top` routes are what it launches for.
  static int32_t rows(Call const* call) { return static_cast<int32_t>(call->tokens); }

  // The routes' BF16 rows: `[rows, hidden]`.
  static uint64_t out_bytes(uint64_t rows) { return rows * routed::kHidden * 2; }

  static bool counts(Call const* call) {
    return call->tokens > 0 && call->routes >= call->tokens * call->top;
  }

  static void run(Runner& runner, Call* call, routed::Problem const& problem,
                  int32_t* padded_routes, void* workspace, int device, cudaStream_t order,
                  int32_t config) {
    runner.run(const_cast<void*>(call->hidden), const_cast<void*>(call->hidden_scale),
               const_cast<void*>(call->weights), const_cast<void*>(call->weight_scales),
               /*perTokenScales=*/nullptr, /*perChannelScales=*/nullptr,
               const_cast<float*>(call->alpha), /*ptrBias=*/nullptr, call->out,
               /*outputScale=*/nullptr, problem.top, problem.hidden, problem.intermediate,
               problem.experts, problem.rows, const_cast<int32_t*>(call->num_non_exiting_tiles),
               padded_routes, const_cast<int32_t*>(call->tile_to_expert),
               const_cast<int32_t*>(call->tile_to_limit), workspace, device, order, config,
               /*enable_pdl=*/true);
  }
};

}  // namespace

extern "C" int hlse_launch(hlse_route_gemm_nvfp4_call* call, void* stream) {
  return routed::entry<SecondMatrixNvfp4>(call, stream);
}

extern "C" int hlse_plan(hlse_route_gemm_nvfp4_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<SecondMatrixNvfp4>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<SecondMatrixNvfp4>(); }
