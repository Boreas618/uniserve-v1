// SPDX-License-Identifier: Apache-2.0

// The routed NVFP4 first product's entry: trtllm-gen's routed block-scaled first matrix over the
// E2M1 codes of both operands, fused with the gated activation and the NVFP4 encoding of the gated
// rows, behind `routed_gemm.h`. It is FlashInfer's trtllm-gen FP4 MoE first product
// (`PermuteGemm1::Runner` with an E2M1 output).
//
// The epilogue computes, for each gated column of a route of expert `e`,
//
//   y = act(gate · gate_alpha[e]) · (up · up_alpha[e])
//
// on the FP32 accumulators of the code products (`KernelParams`'s `ptrScaleGate` and
// `ptrScaleC`), and writes y's NVFP4 encoding of unit tensor scale: the gated row's encoding
// under `gated_scale`, which `up_alpha` divides by.

#include "nvfp4_gate_up.h"

#include "routed_gemm.h"

#ifndef HLSE_GELU_TANH
#error "HLSE_GELU_TANH is not defined; the build states the activation"
#endif

namespace {

namespace routed = hlse::trtllm::routed;

using ActivationType = tensorrt_llm::kernels::trtllmgen_moe::MoE::ActivationType;

// The fused gated epilogue the module's `activation` constant names: the library calls
// `silu(gate) · up` Swiglu and `gelu_tanh(gate) · up` Geglu, and the cubins the build published
// are the same activation's.
constexpr ActivationType kActivation =
    HLSE_GELU_TANH ? ActivationType::Geglu : ActivationType::Swiglu;

struct FirstMatrixNvfp4 {
  using Runner = tensorrt_llm::kernels::trtllmgen_moe::PermuteGemm1::Runner;
  using Call = hlse_gather_gemm_nvfp4_call;
  static constexpr int64_t kOutput = HLSE_DTYPE_U8;

  static std::unique_ptr<Runner> make_runner() {
    return std::make_unique<Runner>(
        /*dtypeAct=*/routed::btg::Dtype::E2m1,
        /*dtypeWeights=*/routed::btg::Dtype::E2m1,
        /*dtypeOutput=*/routed::btg::Dtype::E2m1,
        /*useDeepSeekFp8=*/false,
        /*tileTokensDim=*/routed::kTileTokens,
        /*activationType=*/kActivation,
        /*useShuffledMatrix=*/true,
        /*weight_layout=*/routed::kWeightLayout,
        // The operator has no bias. The library's E2M1 gated cubins all carry a per-row FP32 bias
        // table (`BiasType::M`); with `None` the runner skips its bias checks and the kernels read
        // the null pointer as no bias.
        /*biasType=*/batchedGemm::gemm::BiasType::None,
        /*usePerTokenScaling=*/false,
        /*usePerChannelScaling=*/false);
  }

  static int32_t rows(Call const* call) { return static_cast<int32_t>(call->tokens); }

  // The gated rows' E2M1 codes, two a byte: `[rows, intermediate / 2]` bytes.
  static uint64_t out_bytes(uint64_t rows) { return rows * routed::kIntermediate / 2; }

  // Their E4M3 scales, one per 16 codes, in the 128x4-swizzled table: rows padded to 128 and
  // scale columns to 4.
  static uint64_t out_scale_bytes(uint64_t rows) {
    return (rows + 127) / 128 * 128 * ((routed::kIntermediate / 16 + 3) / 4 * 4);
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
               const_cast<float*>(call->up_alpha), const_cast<float*>(call->gate_alpha),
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

extern "C" int hlse_launch(hlse_gather_gemm_nvfp4_call* call, void* stream) {
  return routed::entry<FirstMatrixNvfp4>(call, stream);
}

extern "C" int hlse_plan(hlse_gather_gemm_nvfp4_call* call, struct hlse_plan* plan, void* stream) {
  return routed::plan_entry<FirstMatrixNvfp4>(call, plan, stream);
}

extern "C" void hlse_unload() { routed::unload<FirstMatrixNvfp4>(); }
