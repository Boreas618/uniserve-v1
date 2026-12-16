// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a DeepGEMM persistent Mega-mHC wrapper for DeepSeek-V4.1:
// Fuses one full shifted hyper-connection boundary into a single persistent SM100 kernel:
//   1. `new_residual = post_mix * x + comb_res_mix @ residual` (BF16)
//   2. Next sublayer TF32 UMMA `hc_mix` + RMS + affine + Sinkhorn -> `(new_prev, new_post, new_comb)`
//   3. `x1 = shifted_prev_mix @ new_residual` -> `rms_norm(x1, weight)` -> `y_bf16`
//   4. Optional MXFP8 quantization (`y_fp8`, strided U32 `y_primary_sf`, optional UTCCP `y_shared_sf`
//      directly into DeepGEMM MegaMoE's symmetric heap `sym.unicast`)
//
// Uses `sched::mega_mhc::SplitBarrier` tagged by hardware `%gridid`, so the per-device 4 MiB
// split-barrier buffer is allocated and zero-initialized ONCE on first plan/launch and NEVER
// memset between launches (zero CUDA-graph barrier memset nodes).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef DG_HOST_ASSERT
#define DG_HOST_ASSERT(cond) assert(cond)
#endif

// Restrict instantiation of `sm100_mega_mhc_impl` to `sm_100a`/`sm_100f` (and host pass) so
// CUDA 13's portable `compute_100` PTX pass never sees `tcgen05` instructions without feature flags.
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM100_ALL)
#pragma push_macro("__CUDA_ARCH__")
#undef __CUDA_ARCH__
#include <deep_gemm/impls/sm100_mega_mhc.cuh>
#pragma pop_macro("__CUDA_ARCH__")
#else
#include <deep_gemm/impls/sm100_mega_mhc.cuh>
#endif

#include "device_state.cuh"
#include "hlse_plan.h"

#ifndef DG_MEGA_MHC_HIDDEN
#define DG_MEGA_MHC_HIDDEN 5120
#endif
#ifndef DG_MEGA_MHC_SPLITS
#define DG_MEGA_MHC_SPLITS 27
#endif
#ifndef DG_MEGA_MHC_SMS
#define DG_MEGA_MHC_SMS 148
#endif
#ifndef DG_MEGA_MHC_STORE_BF16
#define DG_MEGA_MHC_STORE_BF16 1
#endif
#ifndef DG_MEGA_MHC_STORE_FP8
#define DG_MEGA_MHC_STORE_FP8 1
#endif
#ifndef DG_MEGA_MHC_SF_BLOCK_M
#define DG_MEGA_MHC_SF_BLOCK_M 0
#endif

typedef struct hlse_mega_mhc_call {
  const void* x_ptr;                  // *bf16 [tokens, hidden]
  const void* residual_ptr;           // *bf16 [tokens, 4, hidden]
  const void* prev_mix_ptr;           // *fp32 [tokens, 4] (strided by prev_stride_bytes)
  const void* post_mix_ptr;           // *fp32 [tokens, 4] (strided by post_stride_bytes)
  const void* comb_mix_ptr;           // *fp32 [tokens, 16] (strided by comb_stride_bytes)
  const void* fn_ptr;                 // *fp32 [24, 4, hidden]
  const void* mix_scales_ptr;         // *fp32 [3]
  const void* mix_bases_ptr;          // *fp32 [24]
  const void* norm_weight_ptr;        // *bf16 [hidden]
  void* new_residual_ptr;             // *bf16 [tokens, 4, hidden]
  void* new_prev_mix_ptr;             // *fp32 [tokens, 4]
  void* new_post_mix_ptr;             // *fp32 [tokens, 4]
  void* new_comb_mix_ptr;             // *fp32 [tokens, 16]
  void* y_bf16_ptr;                   // *bf16 [tokens, hidden] (always bound; holds x1 + optional normed)
  void* y_fp8_ptr;                    // *u8   optional [tokens, hidden] FP8
  void* y_primary_sf_ptr;             // *u8   optional strided u32 UE8M0 scales
  void* y_shared_sf_ptr;              // *u8   optional UTCCP shared_l1_sf (when SF_BLOCK_M > 0)
  void* scratch_ptr;                  // *u8   split-K partials workspace
  int64_t tokens;
  int64_t prev_stride_bytes;
  int64_t post_stride_bytes;
  int64_t comb_stride_bytes;
  int64_t post_byte_offset;
  int64_t comb_byte_offset;
  int64_t y_primary_sf_stride_token;  // in uint32_t elements
  int64_t y_primary_sf_stride_word;   // in uint32_t elements
  int64_t y_shared_sf_stride_word;    // in uint32_t elements
  int64_t y_fp8_byte_offset;          // byte offset applied to y_fp8_ptr (e.g. MegaMoE sym.unicast)
  int64_t y_primary_sf_byte_offset;   // byte offset applied to y_primary_sf_ptr (or y_fp8_ptr if null)
  int64_t y_shared_sf_byte_offset;    // byte offset applied to y_shared_sf_ptr (or y_fp8_ptr if null)
  int64_t sinkhorn_iters;
  float hc_norm_eps;
  float hc_pre_eps;
  float hc_post_scale;
  float sinkhorn_eps;
  float norm_eps;
  float norm_scale;
  char error[512];
} hlse_mega_mhc_call;

static_assert(offsetof(hlse_mega_mhc_call, error) == 272,
              "hlse_mega_mhc_call::error offset must match mega_mhc_sm100_build.py");
static_assert(sizeof(hlse_mega_mhc_call) == 784,
              "hlse_mega_mhc_call size must match mega_mhc_sm100_build.py");

namespace {

using namespace deep_gemm;
using namespace deep_gemm::layout::mega_mhc;

static constexpr uint32_t kHidden = static_cast<uint32_t>(DG_MEGA_MHC_HIDDEN);
static constexpr uint32_t kNumSplits = static_cast<uint32_t>(DG_MEGA_MHC_SPLITS);
static constexpr uint32_t kNumSMs = static_cast<uint32_t>(DG_MEGA_MHC_SMS);
static constexpr bool kStoreBF16 = (DG_MEGA_MHC_STORE_BF16 != 0);
static constexpr bool kStoreFP8 = (DG_MEGA_MHC_STORE_FP8 != 0);
static constexpr uint32_t kSfBlockM = static_cast<uint32_t>(DG_MEGA_MHC_SF_BLOCK_M);
static constexpr size_t kMegaMhcSmemBytes = sizeof(SharedStorage);
static constexpr size_t kSplitBarriersBytes =
    static_cast<size_t>(kNumSplitBarriers) * kNumMaxMBlocks * kSplitBarrierLineBytes;

static_assert(kMegaMhcSmemBytes <= 227u * 1024u,
              "MegaMHC SharedStorage exceeds SM100 dynamic shared memory limit");

int32_t fail(hlse_mega_mhc_call* call, const char* msg) {
  if (call != nullptr && msg != nullptr) {
    std::snprintf(call->error, sizeof(call->error), "%s", msg);
  }
  return 1;
}

// Persistent per-device 4 MiB split-barrier buffer: allocated and zero-initialized once outside
// graph capture (`hlse_plan` / `RelaxedCaptureMode`), never memset again because every launch
// tags its barrier state with hardware `%gridid`.
class SplitBarrierPool {
 public:
  cudaError_t get(int device, uint64_t** out) {
    if (!hlse_device::valid_device(device) || out == nullptr) {
      return cudaErrorInvalidValue;
    }
    uint64_t* cached = ptrs_[device].load(std::memory_order_acquire);
    if (cached != nullptr) {
      *out = cached;
      return cudaSuccess;
    }
    const cudaError_t err = once_.run_on(device, [&]() -> cudaError_t {
      void* mem = nullptr;
      cudaError_t alloc_err = cudaMalloc(&mem, kSplitBarriersBytes);
      if (alloc_err != cudaSuccess) {
        return alloc_err;
      }
      // Zero once on an isolated non-blocking stream so even an un-planned first launch inside
      // graph capture never touches the legacy stream.
      cudaStream_t init_stream = nullptr;
      cudaError_t stream_err = cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking);
      if (stream_err != cudaSuccess) {
        (void)cudaFree(mem);
        return stream_err;
      }
      cudaError_t zero_err = cudaMemsetAsync(mem, 0, kSplitBarriersBytes, init_stream);
      if (zero_err == cudaSuccess) {
        zero_err = cudaStreamSynchronize(init_stream);
      }
      (void)cudaStreamDestroy(init_stream);
      if (zero_err != cudaSuccess) {
        (void)cudaFree(mem);
        return zero_err;
      }
      ptrs_[device].store(static_cast<uint64_t*>(mem), std::memory_order_release);
      return cudaSuccess;
    });
    if (err != cudaSuccess) {
      return err;
    }
    *out = ptrs_[device].load(std::memory_order_acquire);
    return (*out != nullptr) ? cudaSuccess : cudaErrorMemoryAllocation;
  }

 private:
  hlse_device::DeviceOnce once_;
  std::atomic<uint64_t*> ptrs_[hlse_device::kMaxDevices]{};
};

bool encode_tma_2d(
    cute::TmaDescriptor* map,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t row_stride_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {row_stride_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  return cuTensorMapEncodeTiled(
             map,
             dtype,
             2u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool encode_tma_3d(
    cute::TmaDescriptor* map,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t dim2,
    uint64_t stride1_bytes,
    uint64_t stride2_bytes,
    uint32_t box0,
    uint32_t box1,
    uint32_t box2,
    CUtensorMapSwizzle swizzle) {
  const cuuint64_t global_dim[3] = {dim0, dim1, dim2};
  const cuuint64_t global_strides[2] = {stride1_bytes, stride2_bytes};
  const cuuint32_t box_dim[3] = {box0, box1, box2};
  const cuuint32_t elem_strides[3] = {1u, 1u, 1u};
  return cuTensorMapEncodeTiled(
             map,
             dtype,
             3u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

constexpr auto kMegaMhcKernel = &sm100_mega_mhc_impl<
    kHidden,
    kNumSplits,
    kNumSMs,
    true,  // kIsShifted (DeepSeek-V4.1 shifted pre-from-prev mHC)
    kStoreBF16,
    kStoreFP8,
    kSfBlockM>;

enum class Use { kPlan, kLaunch };

template <Use U>
int32_t use_mega_mhc(hlse_mega_mhc_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  if (call->tokens < 0 || static_cast<uint64_t>(call->tokens) > kNumMaxTokens) {
    return fail(call, "mega_mhc_sm100: tokens out of range");
  }
  if (call->tokens == 0) {
    return 0;
  }
  if (call->x_ptr == nullptr || call->residual_ptr == nullptr ||
      call->prev_mix_ptr == nullptr || call->post_mix_ptr == nullptr ||
      call->comb_mix_ptr == nullptr || call->fn_ptr == nullptr ||
      call->mix_scales_ptr == nullptr || call->mix_bases_ptr == nullptr ||
      call->norm_weight_ptr == nullptr || call->new_residual_ptr == nullptr ||
      call->new_prev_mix_ptr == nullptr || call->new_post_mix_ptr == nullptr ||
      call->new_comb_mix_ptr == nullptr || call->y_bf16_ptr == nullptr ||
      call->scratch_ptr == nullptr) {
    return fail(call, "mega_mhc_sm100: null required pointer");
  }
  if constexpr (kStoreFP8) {
    if (call->y_fp8_ptr == nullptr) {
      return fail(call, "mega_mhc_sm100: null FP8 output pointer");
    }
    if (call->y_primary_sf_ptr == nullptr && call->y_primary_sf_byte_offset == 0) {
      return fail(call, "mega_mhc_sm100: null primary scale pointer");
    }
    if constexpr (kSfBlockM > 0) {
      if (call->y_shared_sf_ptr == nullptr && call->y_shared_sf_byte_offset == 0) {
        return fail(call, "mega_mhc_sm100: null shared scale pointer when SF_BLOCK_M > 0");
      }
    }
  }

  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail(call, "mega_mhc_sm100: cannot read CUDA device");
  }

  static hlse_device::KernelSmemCache<1> smem_cache;
  const cudaError_t attr_err =
      smem_cache.ensure(device, 0, kMegaMhcKernel, kMegaMhcSmemBytes, /*max_shared=*/true);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  static SplitBarrierPool barrier_pool;
  uint64_t* split_barriers = nullptr;
  const cudaError_t bar_err = barrier_pool.get(device, &split_barriers);
  if (bar_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(bar_err));
  }
  if constexpr (U == Use::kPlan) {
    return 0;
  }

  const uint32_t tokens = static_cast<uint32_t>(call->tokens);
  const uint64_t row_bf16_bytes = static_cast<uint64_t>(kHidden) * sizeof(nv_bfloat16);
  const uint64_t res_tok_bytes = static_cast<uint64_t>(kNumRoutes) * row_bf16_bytes;
  const uint64_t fn_route_bytes = static_cast<uint64_t>(kHidden) * sizeof(float);
  const uint64_t fn_out_bytes = static_cast<uint64_t>(kNumRoutes) * fn_route_bytes;

  cute::TmaDescriptor tm_residual{}, tm_x{}, tm_fn{};
  cute::TmaDescriptor tm_post{}, tm_comb{}, tm_prev{};
  cute::TmaDescriptor tm_new_residual{}, tm_y_bf16{};

  bool tma_ok = true;
  // 3D residual: [tokens, 4, hidden] -> TMA dims (hidden, tokens, 4), box (BLOCK_K=64, BLOCK_M=64, 4)
  tma_ok &= encode_tma_3d(
      &tm_residual, call->residual_ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      kHidden, tokens, kNumRoutes, res_tok_bytes, row_bf16_bytes,
      BLOCK_K, BLOCK_M, kNumRoutes, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_x, call->x_ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      kHidden, tokens, row_bf16_bytes, BLOCK_K, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_128B);
  // 3D fn: [24, 4, hidden] -> TMA dims (hidden, 24, 4), box (kFnAtomK=32, 24, 4)
  tma_ok &= encode_tma_3d(
      &tm_fn, call->fn_ptr, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      kHidden, kNumHCOutputs, kNumRoutes, fn_out_bytes, fn_route_bytes,
      kFnAtomK, kNumHCOutputs, kNumRoutes, CU_TENSOR_MAP_SWIZZLE_128B);
  const void* post_base =
      static_cast<const uint8_t*>(call->post_mix_ptr) + call->post_byte_offset;
  const void* comb_base =
      static_cast<const uint8_t*>(call->comb_mix_ptr) + call->comb_byte_offset;
  tma_ok &= encode_tma_2d(
      &tm_post, post_base, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      kNumRoutes, tokens, static_cast<uint64_t>(call->post_stride_bytes),
      kNumRoutes, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_NONE);
  tma_ok &= encode_tma_2d(
      &tm_comb, comb_base, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      kNumRoutes * kNumRoutes, tokens, static_cast<uint64_t>(call->comb_stride_bytes),
      kNumRoutes * kNumRoutes, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_64B);
  tma_ok &= encode_tma_2d(
      &tm_prev, call->prev_mix_ptr, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      kNumRoutes, tokens, static_cast<uint64_t>(call->prev_stride_bytes),
      kNumRoutes, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_NONE);
  tma_ok &= encode_tma_3d(
      &tm_new_residual, call->new_residual_ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      kHidden, tokens, kNumRoutes, res_tok_bytes, row_bf16_bytes,
      BLOCK_K, BLOCK_M, kNumRoutes, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_y_bf16, call->y_bf16_ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      kHidden, tokens, row_bf16_bytes, BLOCK_K, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!tma_ok) {
    return fail(call, "mega_mhc_sm100: cuTensorMapEncodeTiled failed");
  }

  MixArgs mix_args{};
  mix_args.scales = static_cast<const float*>(call->mix_scales_ptr);
  mix_args.bases = static_cast<const float*>(call->mix_bases_ptr);
  mix_args.new_prev_mix = static_cast<float*>(call->new_prev_mix_ptr);
  mix_args.new_post_mix = static_cast<float*>(call->new_post_mix_ptr);
  mix_args.new_comb_res_mix = static_cast<float*>(call->new_comb_mix_ptr);
  mix_args.hc_norm_eps = call->hc_norm_eps;
  mix_args.hc_pre_eps = call->hc_pre_eps;
  mix_args.hc_post_scale = call->hc_post_scale;
  mix_args.sinkhorn_eps = call->sinkhorn_eps;
  mix_args.num_sinkhorn_iters = static_cast<uint32_t>(call->sinkhorn_iters);

  NormArgs norm_args{};
  norm_args.num_tokens = tokens;
  norm_args.weight = static_cast<const nv_bfloat16*>(call->norm_weight_ptr);
  norm_args.new_residual = static_cast<const nv_bfloat16*>(call->new_residual_ptr);
  norm_args.eps = call->norm_eps;
  norm_args.scale = call->norm_scale;
  norm_args.y_bf16 = static_cast<nv_bfloat16*>(call->y_bf16_ptr);
  if constexpr (kStoreFP8) {
    uint8_t* const fp8_base = static_cast<uint8_t*>(call->y_fp8_ptr);
    uint8_t* const primary_sf_base = (call->y_primary_sf_ptr != nullptr)
                                         ? static_cast<uint8_t*>(call->y_primary_sf_ptr)
                                         : fp8_base;
    norm_args.y_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(fp8_base + call->y_fp8_byte_offset);
    norm_args.y_primary_sf =
        reinterpret_cast<uint32_t*>(primary_sf_base + call->y_primary_sf_byte_offset);
    norm_args.y_primary_sf_stride_token = call->y_primary_sf_stride_token;
    norm_args.y_primary_sf_stride_word = call->y_primary_sf_stride_word;
    if constexpr (kSfBlockM > 0) {
      uint8_t* const shared_sf_base = (call->y_shared_sf_ptr != nullptr)
                                          ? static_cast<uint8_t*>(call->y_shared_sf_ptr)
                                          : fp8_base;
      norm_args.y_shared_sf =
          reinterpret_cast<uint32_t*>(shared_sf_base + call->y_shared_sf_byte_offset);
      norm_args.y_shared_sf_stride_word = call->y_shared_sf_stride_word;
    }
  }

  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kNumSMs, 1u, 1u);
  config.blockDim = dim3(kNumThreads, 1u, 1u);
  config.dynamicSmemBytes = kMegaMhcSmemBytes;
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;

  const cudaError_t err = cudaLaunchKernelEx(
      &config,
      kMegaMhcKernel,
      tm_residual,
      tm_x,
      tm_fn,
      tm_post,
      tm_comb,
      tm_prev,
      tm_new_residual,
      tm_y_bf16,
      mix_args,
      norm_args,
      call->scratch_ptr,
      split_barriers);
  return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_mega_mhc_call* call, void* raw_stream) {
  return use_mega_mhc<Use::kLaunch>(call, raw_stream);
}

extern "C" int32_t hlse_plan(
    const hlse_mega_mhc_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  return use_mega_mhc<Use::kPlan>(const_cast<hlse_mega_mhc_call*>(call), raw_stream);
}
