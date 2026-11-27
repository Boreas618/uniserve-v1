// SPDX-License-Identifier: Apache-2.0
//
// The auxiliary stream a decode's per-layer work forks to, and the events that order the fork
// and the join.
//
// A layer's hyper-connection spread and its shared-expert up projection depend only on tensors
// an earlier kernel wrote, and their results are first read one whole attention or MoE block
// later. Running them serially on the forward's stream leaves the multiprocessors they do not
// fill idle and adds their full latency to every layer. A module that includes this header forks
// a non-blocking stream per `(device, main stream)`, launches that work there, and joins the main
// stream before the block that first reads it. Under CUDA graph capture the fork and join are
// captured as ordinary cross-stream edges, so a replay costs only the overlap.
//
// One slot per main stream means serving and a background capture never share an auxiliary
// stream. The stream and its events are created on first use, which is outside a capture: a
// capture could not create them.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace evoserve_overlap {

struct Slot {
  cudaStream_t aux = nullptr;
  cudaEvent_t fork = nullptr;
  cudaEvent_t join = nullptr;
};

namespace detail {

struct Key {
  int device;
  uintptr_t stream;
  bool operator==(const Key& other) const {
    return device == other.device && stream == other.stream;
  }
};

struct KeyHash {
  size_t operator()(const Key& key) const {
    return std::hash<int>()(key.device) ^ (std::hash<uintptr_t>()(key.stream) << 1);
  }
};

class Registry {
 public:
  /// The slot of `(device, main_stream)`, created on first use.
  bool get_or_create(int device, cudaStream_t main_stream, Slot* out) {
    const Key key{device, reinterpret_cast<uintptr_t>(main_stream)};
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = slots_.find(key);
      if (it != slots_.end()) {
        *out = it->second;
        return true;
      }
    }

    Slot slot{};
    if (cudaStreamCreateWithFlags(&slot.aux, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&slot.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&slot.join, cudaEventDisableTiming) != cudaSuccess) {
      if (slot.join) cudaEventDestroy(slot.join);
      if (slot.fork) cudaEventDestroy(slot.fork);
      if (slot.aux) cudaStreamDestroy(slot.aux);
      return false;
    }

    std::lock_guard<std::mutex> lock(mu_);
    auto [it, inserted] = slots_.emplace(key, slot);
    if (!inserted) {
      cudaEventDestroy(slot.join);
      cudaEventDestroy(slot.fork);
      cudaStreamDestroy(slot.aux);
    }
    *out = it->second;
    return true;
  }

  bool find(int device, cudaStream_t main_stream, Slot* out) {
    const Key key{device, reinterpret_cast<uintptr_t>(main_stream)};
    std::lock_guard<std::mutex> lock(mu_);
    auto it = slots_.find(key);
    if (it == slots_.end()) {
      return false;
    }
    *out = it->second;
    return true;
  }

 private:
  std::mutex mu_;
  std::unordered_map<Key, Slot, KeyHash> slots_;
};

}  // namespace detail

inline detail::Registry& registry() {
  static detail::Registry instance;
  return instance;
}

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

/// Orders `slot.aux` after everything `main_stream` issued so far, so the auxiliary kernels read
/// only tensors whose producers already ran.
inline cudaError_t fork(const Slot& slot, cudaStream_t main_stream) {
  if (cudaEventRecord(slot.fork, main_stream) != cudaSuccess) {
    return cudaGetLastError();
  }
  return cudaStreamWaitEvent(slot.aux, slot.fork, 0);
}

/// Marks the end of the auxiliary kernels' work for the join that follows.
inline cudaError_t mark_join(const Slot& slot) { return cudaEventRecord(slot.join, slot.aux); }

/// Orders `main_stream` after the auxiliary kernels the matching `mark_join` ended.
inline cudaError_t join(const Slot& slot, cudaStream_t main_stream) {
  return cudaStreamWaitEvent(main_stream, slot.join, 0);
}

}  // namespace evoserve_overlap
