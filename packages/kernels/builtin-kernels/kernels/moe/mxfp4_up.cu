// SPDX-License-Identifier: Apache-2.0

// The routed MXFP4 first product's entry: trtllm-gen's routed block-scaled first matrix of MXFP8
// activations (E4M3 codes, UE8M0 scales of 32) and MXFP4 weights (E2M1 codes, UE8M0 scales of 32),
// fused with the expert's activation and the MXFP8 encoding of the activated rows, behind
// `routed_gemm.h`. It is FlashInfer's trtllm-gen MXFP4 MoE first product (`PermuteGemm1::Runner`
// with an MxE4m3 output).
//
// The block scales are the operands' whole scaling: no tensor scale exists, so the runner is
// handed no output scale scalars. The activation is `relu(up)²` (non-gated, the library's
// element-wise Relu2 epilogue) or `silu(gate) · up` (gated, its SwiGlu).

#include "mxfp4_up.h"

#include "routed_gemm.h"

#ifndef HLSE_RELU2
#error "HLSE_RELU2 is not defined; the build states the activation"
#endif

namespace {

namespace routed = hlse::trtllm::routed;

using ActivationType = tensorrt_llm::kernels::trtllmgen_moe::MoE::ActivationType;

// The epilogue the module's `activation` constant names; the cubins the build published are the
// same activation's.
constexpr ActivationType kActivation =
    HLSE_RELU2 ? ActivationType::Relu2 : ActivationType::Swiglu;

struct FirstMatrixMxfp4 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::PermuteGemm1::Runner;
  using Call = hlse_gather_gemm_mxfp4_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_U8;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::MxE4m3,
        /*dtypeWeights=*/routed::btg::Dtype::MxE2m1,
        /*dtypeOutput=*/routed::btg::Dtype::MxE4m3,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*activationType=*/kActivation,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/routed::kWeightLayout,
        // The operator has no bias. The library's MXFP4 cubins carry a per-row FP32 bias table
        // (`BiasType::M`); with `None` the runner skips its bias checks and the kernels read the
        // null pointer as no bias.
        /*biasType=*/batchedGemm::gemm::BiasType::None,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  static int32_t rows(Call const* call) { return static_cast<int32_t>(call->tokens); }

  // The rows' MXFP8 E4M3 codes: `[rows, intermediate]` bytes.
  static uint64_t out_bytes(uint64_t rows) { return rows * routed::kIntermediate; }

  // Their UE8M0 scales, one per 32 codes, in the 128x4-swizzled table: rows padded to 128 and
  // scale columns to 4.
  static uint64_t out_scale_bytes(uint64_t rows) {
    return (rows + 127) / 128 * 128 * ((routed::kIntermediate / 32 + 3) / 4 * 4);
  }

  static bool counts(Call const* call) {
    return call->tokens > 0 && call->routes >= call->tokens * call->top;
  }

  static void run(Runner& runner, Call* call, routed::Problem const& problem,
                  int32_t* padded_routes, void* workspace, int device, cudaStream_t order,
                  int32_t config) {
    runner.run(const_cast<void*>(call->hidden), const_cast<void*>(call->hidden_scale),
               const_cast<void*>(call->weights), const_cast<void*>(call->weight_scales),
               /*perTokenScales=*/nullptr, /*perChannelScales=*/nullptr,
               /*outputScalesScalar=*/nullptr, /*outputScalesGateScalar=*/nullptr,
               /*bias=*/nullptr, /*gatedActAlpha=*/nullptr, /*gatedActBeta=*/nullptr,
               /*clampLimit=*/nullptr, /*permutedIdxToBiasRowIdx=*/nullptr, call->out,
               call->out_scale, problem.top, problem.hidden, problem.intermediate,
               problem.experts, problem.rows, const_cast<int32_t*>(call->permuted_to_token),
               const_cast<int32_t*>(call->num_non_exiting_tiles), padded_routes,
               const_cast<int32_t*>(call->tile_to_expert),
               const_cast<int32_t*>(call->tile_to_limit), workspace,
               /*useRoutingScalesOnInput=*/false, device, order, config, /*enable_pdl=*/true);
  }
};

}  // namespace

extern "C" int hlse_launch(hlse_gather_gemm_mxfp4_call* call, void* stream) {
  return routed::entry<FirstMatrixMxfp4>(call, stream);
}

extern "C" int hlse_plan(hlse_gather_gemm_mxfp4_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<FirstMatrixMxfp4>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<FirstMatrixMxfp4>(); }
