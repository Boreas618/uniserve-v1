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

/// Programmatic dependent launch: the kernel may start while its predecessor and earlier kernels
/// of the step still run. Before ``griddepcontrol.wait`` it reads only weights and constants and
/// writes nothing another kernel of the step reads or writes; every buffer the step writes
/// (activations, indices, routing, positions, slots, workspaces, flags) is touched only after the
/// wait. Every grid executes the wait before it completes, so its completion implies that of all
/// earlier kernels of the step. An address-only ``prefetch.global.L2`` returns no data and only
/// warms the coherent L2, so it may name a step-written buffer before the wait. After the wait,
/// step-written data is read with ordinary coherent loads, never ``__ldg`` or ``ld.global.nc``: a
/// read-only load may be served from an L1 line fetched before the predecessor's writes, and
/// ``ptxas`` may hoist it above the wait. Weights and constants may use the read-only path.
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
