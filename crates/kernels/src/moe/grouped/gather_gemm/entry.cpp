// SPDX-License-Identifier: Apache-2.0

// The gather_gemm module's C entry: checks the operator's call against the
// compiled specialization, then launches the exported module.
//
// The generated header this file is compiled with (`gather_gemm.h`, written by
// `export_to_c` during the module's build) declares the module handle and the
// wrapper the export emits; the kernel library's ABI header, generated from the
// kernel's call structure, declares what the kernel's launch passes, and
// `uniserve_cute_dsl.h` is what every CuTe DSL entry shares.

#include "gather_gemm.h"

#include <uniserve_gather_gemm.h>

#include <uniserve_cute_dsl.h>

int32_t launch(const uniserve_gather_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  // The specialization is a BF16 or an FP16 kernel, the element type its key names: a dtype
  // it does not serve is a refusal here, not a reinterpreted buffer.
  if (call->dtype != UNISERVE_DTYPE_BF16 && call->dtype != UNISERVE_DTYPE_F16) {
    return cute_dsl_refuse(call, "gather_gemm serves bf16 and f16 only");
  }
  if (call->hidden == nullptr || call->weights == nullptr || call->out == nullptr) {
    return cute_dsl_refuse(call, "gather_gemm needs hidden, weights and out");
  }
  // Each expert holds its `intermediate` up rows and then its `intermediate`
  // gate rows, so the weight's N extent is twice the output's.
  if (call->width % 2 != 0) {
    return cute_dsl_refuse(call, "gather_gemm needs an even 2*intermediate width");
  }
  // The persistent grid keeps at most one CTA on each multiprocessor of the
  // device the stream runs on. The operator states that device's count in the
  // call, so the entry asks the runtime nothing while the stream may capture;
  // the launcher takes it as a 32-bit word.
  if (call->multiprocessors <= 0 || call->multiprocessors > INT32_MAX) {
    return cute_dsl_refuse(call, "gather_gemm needs its device's multiprocessor count");
  }
  return cute_dsl_gather_gemm_wrapper(
      &cute_dsl_module<gather_gemm_Kernel_Module_t, gather_gemm_Kernel_Module_Load>(),
      const_cast<void*>(call->hidden),
      const_cast<void*>(call->weights),
      call->out,
      const_cast<void*>(static_cast<const void*>(call->tile_to_expert)),
      const_cast<void*>(static_cast<const void*>(call->tile_to_limit)),
      const_cast<void*>(static_cast<const void*>(call->permuted_to_expanded)),
      const_cast<void*>(static_cast<const void*>(call->num_non_exiting_tiles)),
      call->tokens,
      call->permuted_rows,
      call->width,
      call->hidden_size,
      call->experts,
      static_cast<int32_t>(call->multiprocessors),
      reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int32_t uniserve_launch(const uniserve_gather_call* call, void* stream) {
  return cute_dsl_entry<uniserve_gather_call, launch>(call, stream);
}
