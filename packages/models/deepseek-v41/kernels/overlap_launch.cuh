// SPDX-License-Identifier: Apache-2.0
//
// Launch helpers of the modules whose kernels the model starts beside the forward.
//
// A layer's hyper-connection spread, its shared expert, its router and parts of its indexer
// depend only on tensors an earlier kernel wrote, and their results are first read one whole
// attention or MoE block later. The model starts them (`evoserve::compute::start`): the base
// issues the module's launch on the forward's branch stream, after everything the forward issued
// so far, and orders the forward after it where the model waits for it (`Started::wait`). Under
// CUDA graph capture the two orderings are the graph's branch edges. A module launches on the
// stream it is given and keeps no stream or event of its own, so two forwards computing at once
// (serving and a rehearsal, a paired forward) never share one.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace evoserve_overlap {

/// Records a message into a call structure's `error` field and returns the failure code.
inline int32_t fail(char* error, size_t bytes, const char* message) {
  std::snprintf(error, bytes, "%s", message);
  return 1;
}

/// The device the calling thread's stream launches on.
inline bool device_of(int* device) { return cudaGetDevice(device) == cudaSuccess; }

/// Programmatic dependent launch: a successor kernel may start while this one drains. Only a
/// kernel that resolves the dependency itself (``griddepcontrol.wait`` before it reads its
/// predecessor's output) may be launched this way.
template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), dim3 grid, int threads, size_t smem,
                       cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace evoserve_overlap
