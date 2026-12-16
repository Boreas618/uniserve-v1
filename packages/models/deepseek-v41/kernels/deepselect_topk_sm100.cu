// SPDX-License-Identifier: Apache-2.0
//
// Direct `#include` of DeepSelect's SM100 BF16 TopK (`TopkSelectKernelBF16Normal`) with PDL
// prologue/epilogue wrapper for DeepSeek-V4.1-Flash indexer top-512 selection.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

// PDL coherent load: `args.end_ptr` (`vis_lens`) and `args.page_table` (`candidates`) are
// step-written buffers and must not be read through non-coherent `ld.global.nc` (`__ldg`).
template <typename T>
__device__ __forceinline__ T hlse_coherent_ldg(const T* ptr) {
  return *ptr;
}
#define __ldg(ptr) hlse_coherent_ldg(ptr)

#include <cuda_kernels/v3/topk_select.cuh>
#undef __ldg

#include "hlse_device.h"

namespace {

using DeepSelectConfig512Raw = TopkSelectConfig<
    nv_bfloat16,
    int32_t,
    false,  // sorted_value
    false,  // sorted_index
    false,  // return_value
    512,    // max_topk
    256,    // num_threads
    2,      // target_occupancy (2 CTAs/SM)
    4096,   // elements_per_round
    4096,   // reconstruct_threshold
    4,      // tma_buffer_depth
    512,    // elements_per_segment
    1,      // cluster_size
    false   // page_transform
>;

using DeepSelectConfig512Cand = TopkSelectConfig<
    nv_bfloat16,
    int32_t,
    false,  // sorted_value
    false,  // sorted_index
    false,  // return_value
    512,    // max_topk
    256,    // num_threads
    2,      // target_occupancy (2 CTAs/SM)
    4096,   // elements_per_round
    4096,   // reconstruct_threshold
    4,      // tma_buffer_depth
    512,    // elements_per_segment
    1,      // cluster_size
    true    // page_transform (maps [0..16384) via candidates[row, idx>>3]*8 + (idx&7))
>;

template <typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY, 1)
__global__ void hlse_deepselect_topk_bf16_kernel(
    __grid_constant__ const TopkSelectArgs args,
    __grid_constant__ const typename Kernel::TmaParams tma_params) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  Kernel::topk_select_kernel_devfunc(args, tma_params);
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

struct TopkDeviceState {
  std::mutex init_mu;
  std::atomic<bool> ready[2];
  int max_smem_per_block = 0;

  TopkDeviceState() {
    ready[0].store(false, std::memory_order_relaxed);
    ready[1].store(false, std::memory_order_relaxed);
  }
};

TopkDeviceState* topk_device_state(int device) {
  static hlse::PerDevice<TopkDeviceState> states;
  return states.of(device);
}

template <typename Config>
cudaError_t ensure_topk_smem(TopkDeviceState& state, int slot, int device) {
  if (state.ready[slot].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(state.init_mu);
  if (state.ready[slot].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  if (state.max_smem_per_block == 0) {
    int smem_optin = 0;
    cudaError_t err = cudaDeviceGetAttribute(
        &smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (err != cudaSuccess) return err;
    state.max_smem_per_block = smem_optin;
  }
  using Kernel = topk_select_bf16_normal::TopkSelectKernelBF16Normal<Config>;
  constexpr size_t kSmem = sizeof(typename Kernel::SharedMemoryPlan);
  auto* fn = &hlse_deepselect_topk_bf16_kernel<Kernel>;
  cudaError_t err =
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
  if (err != cudaSuccess) return err;
  state.ready[slot].store(true, std::memory_order_release);
  return cudaSuccess;
}

template <typename Config>
cudaError_t launch_deepselect_impl(
    TopkDeviceState& state,
    int slot,
    int device,
    const void* scores_ptr,
    const int32_t* vis_lens_ptr,
    const int32_t* candidates_ptr,
    void* out_ptr,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint64_t score_stride,
    uint32_t topk,
    uint64_t cand_stride,
    uint32_t page_bits,
    cudaStream_t stream) {
  cudaError_t err = ensure_topk_smem<Config>(state, slot, device);
  if (err != cudaSuccess) return err;

  using Kernel = topk_select_bf16_normal::TopkSelectKernelBF16Normal<Config>;
  constexpr size_t kSmem = sizeof(typename Kernel::SharedMemoryPlan);

  TopkSelectArgs args{};
  args.batch_size = batch_size;
  args.vocab_size = vocab_size;
  args.topk = topk;
  args.input = const_cast<void*>(scores_ptr);
  args.output_value = nullptr;
  args.output_index = out_ptr;
  args.begin_ptr = nullptr;
  args.end_ptr = const_cast<int*>(vis_lens_ptr);
  args.output_idx_offset = nullptr;
  args.stride_input_batch = score_stride;
  args.stride_output_value_batch = 0;
  args.stride_output_index_batch = topk;
  args.sorted_value = false;
  args.sorted_index = false;
  args.return_value = false;
  args.idx_oob_fill_value = -1;
  args.value_oob_fill_value = 0.0f;
  args.abort_when_nan_found = false;
  args.shared_memory_size_per_sm = static_cast<uint64_t>(state.max_smem_per_block);
  args.stream = stream;
  args.page_table = candidates_ptr;
  args.stride_page_table_batch = cand_stride;
  args.page_bits = page_bits;

  typename Kernel::TmaParams tma_params = {Kernel::make_topk_tensor_map(args)};

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(batch_size, 1u, 1u);
  config.blockDim = dim3(Kernel::NUM_THREADS, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  return cudaLaunchKernelEx(
      &config, &hlse_deepselect_topk_bf16_kernel<Kernel>, args, tma_params);
}

}  // namespace

extern "C" int32_t hlse_plan_deepselect_topk_bf16(int device, char* err_buf, size_t err_cap) {
  TopkDeviceState* state = topk_device_state(device);
  if (state == nullptr) {
    snprintf(err_buf, err_cap, "deepselect_topk_sm100: invalid CUDA device");
    return -1;
  }
  cudaError_t err = ensure_topk_smem<DeepSelectConfig512Raw>(*state, 0, device);
  if (err == cudaSuccess) {
    err = ensure_topk_smem<DeepSelectConfig512Cand>(*state, 1, device);
  }
  if (err != cudaSuccess) {
    snprintf(err_buf, err_cap, "deepselect_topk_sm100: %s", cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

extern "C" int32_t hlse_launch_deepselect_topk_bf16(
    int device,
    const void* scores_ptr,
    const int32_t* vis_lens_ptr,
    const int32_t* candidates_ptr,
    void* out_ptr,
    uint32_t batch_size,
    uint32_t vocab_size,
    uint64_t score_stride,
    uint32_t topk,
    uint64_t cand_stride,
    bool page_transform,
    cudaStream_t stream,
    char* err_buf,
    size_t err_cap) {
  if (batch_size == 0u) return 0;
  TopkDeviceState* state = topk_device_state(device);
  if (state == nullptr) {
    snprintf(err_buf, err_cap, "deepselect_topk_sm100: invalid CUDA device");
    return -1;
  }
  cudaError_t err = page_transform
                        ? launch_deepselect_impl<DeepSelectConfig512Cand>(
                              *state,
                              1,
                              device,
                              scores_ptr,
                              vis_lens_ptr,
                              candidates_ptr,
                              out_ptr,
                              batch_size,
                              vocab_size,
                              score_stride,
                              topk,
                              cand_stride,
                              3u,  // candidate_block_size = 8 -> page_bits = 3
                              stream)
                        : launch_deepselect_impl<DeepSelectConfig512Raw>(
                              *state,
                              0,
                              device,
                              scores_ptr,
                              vis_lens_ptr,
                              nullptr,
                              out_ptr,
                              batch_size,
                              vocab_size,
                              score_stride,
                              topk,
                              0u,
                              0u,
                              stream);
  if (err != cudaSuccess) {
    snprintf(err_buf, err_cap, "deepselect_topk_sm100: %s", cudaGetErrorString(err));
    return -1;
  }
  return 0;
}
