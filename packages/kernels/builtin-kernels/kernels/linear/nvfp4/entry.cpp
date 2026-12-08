// SPDX-License-Identifier: Apache-2.0

// The C entries of `nvfp4_gemm`'s module: the launch checks the call against
// the compiled problem, then launches the exported product; the plan loads the
// exported module (`cute_dsl_plan`).
//
// `nvfp4_product.h` is the header the CuTe DSL export writes during the build
// (`build.py`), declaring the module handle, its loader and the launcher;
// `nvfp4_gemm.h` declares the call structure the compile base packs, and
// `hlse_cute_dsl.h` what every CuTe DSL entry shares.

#include "nvfp4_product.h"

#include "nvfp4_gemm.h"

#include <hlse_cute_dsl.h>
#include <hlse_plan.h>

#if !defined(HLSE_NVFP4_N) || !defined(HLSE_NVFP4_K) || !defined(HLSE_NVFP4_BIAS)
#error "the build defines the module's compiled problem"
#endif

namespace {

int32_t launch(const HlseNvfp4GemmCall* call, void* stream) {
  if (call->x_values == nullptr || call->x_scales == nullptr || call->x_scale == nullptr ||
      call->values == nullptr || call->scales == nullptr || call->scale == nullptr ||
      call->out == nullptr) {
    return cute_dsl_refuse(call,
                           "nvfp4_gemm needs the activation, the weight, their block and tensor "
                           "scales and out");
  }
  if (HLSE_NVFP4_BIAS && call->bias == nullptr) {
    return cute_dsl_refuse(call, "the module adds a bias and the call binds none");
  }
  // The columns and the contraction are compiled into the tiles, so the call must name the
  // problem the module was built for; the rows are the launch's own.
  if (call->n != HLSE_NVFP4_N || call->k != HLSE_NVFP4_K) {
    return cute_dsl_refuse(call, "the module is compiled for other columns or contraction");
  }
  if (call->rows <= 0 || call->rows > INT32_MAX) {
    return cute_dsl_refuse(call, "nvfp4_gemm takes between 1 and 2^31 - 1 rows");
  }
  cute_dsl_nvfp4_product_wrapper(
      &cute_dsl_module<nvfp4_product_Kernel_Module_t, nvfp4_product_Kernel_Module_Load,
                       nvfp4_product_Kernel_Module_Unload>(),
      const_cast<void*>(call->x_values), const_cast<void*>(call->values),
      const_cast<void*>(call->x_scales), const_cast<void*>(call->scales),
      const_cast<float*>(call->x_scale), const_cast<float*>(call->scale),
      const_cast<void*>(call->bias), call->out, static_cast<int32_t>(call->rows),
      reinterpret_cast<cudaStream_t>(stream));
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(const HlseNvfp4GemmCall* call, void* stream) {
  return cute_dsl_entry<HlseNvfp4GemmCall, launch>(call, stream);
}

extern "C" int32_t hlse_plan(const HlseNvfp4GemmCall* call, struct hlse_plan* plan,
                             void* stream) {
  (void)call;
  (void)plan;
  (void)stream;
  return cute_dsl_plan<nvfp4_product_Kernel_Module_t, nvfp4_product_Kernel_Module_Load,
                       nvfp4_product_Kernel_Module_Unload>();
}

extern "C" void hlse_unload() {
  cute_dsl_unload<nvfp4_product_Kernel_Module_t, nvfp4_product_Kernel_Module_Load,
                  nvfp4_product_Kernel_Module_Unload>();
}
