// SPDX-License-Identifier: Apache-2.0

// The routed MXFP4 second product's entry: trtllm-gen's routed block-scaled second matrix over the
// activated rows' MXFP8 codes the first product wrote and the expert's MXFP4 down rows, behind
// `routed_gemm.h`. It is FlashInfer's trtllm-gen MXFP4 MoE second product (`Gemm2::Runner`):
// each permuted row's product, rounded once into a BF16 row. No tensor scale exists, so the
// runner is handed no output scale scalar.

#include "mxfp4_down.h"

#include "routed_gemm.h"

namespace {

namespace routed = hlse::trtllm::routed;

struct SecondMatrixMxfp4 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::Gemm2::Runner;
  using Call = hlse_route_gemm_mxfp4_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_BF16;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::MxE4m3,
        /*dtypeWeights=*/routed::btg::Dtype::MxE2m1,
        /*dtypeOutput=*/routed::btg::Dtype::Bfloat16,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/routed::kWeightLayout,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  // The second product's tactics and grid are sized by the tokens whose routes it reads.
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
               /*outputScalesScalar=*/nullptr, /*ptrBias=*/nullptr, call->out,
               /*outputScale=*/nullptr, problem.top, problem.hidden, problem.intermediate,
               problem.experts, problem.rows, const_cast<int32_t*>(call->num_non_exiting_tiles),
               padded_routes, const_cast<int32_t*>(call->tile_to_expert),
               const_cast<int32_t*>(call->tile_to_limit), workspace, device, order, config,
               /*enable_pdl=*/true);
  }
};

}  // namespace

extern "C" int hlse_launch(hlse_route_gemm_mxfp4_call* call, void* stream) {
  return routed::entry<SecondMatrixMxfp4>(call, stream);
}

extern "C" int hlse_plan(hlse_route_gemm_mxfp4_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<SecondMatrixMxfp4>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<SecondMatrixMxfp4>(); }
