// SPDX-License-Identifier: Apache-2.0

// Shared per-device host state for native CUDA modules.
//
// Replaces hardcoded `counts[64]`, `set[64]`, and `states[16]` device tables with dynamic
// vectors sized once from `cudaGetDeviceCount()`. Everything here has internal linkage so each
// loaded module owns its own table without cross-module symbol collision.

#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace hlse {
namespace {

// A fixed-size-after-init table with one `T` per CUDA device visible to this process.
// Lock-free lookup after first initialization; returns `nullptr` for out-of-range devices.
template <typename T>
class PerDevice {
 public:
  PerDevice() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 0) {
      count = 0;
    }
    entries_.reserve(static_cast<size_t>(count));
    for (int index = 0; index < count; ++index) {
      entries_.push_back(std::make_unique<T>());
    }
  }

  T* of(int device) {
    if (device < 0 || static_cast<size_t>(device) >= entries_.size()) {
      return nullptr;
    }
    return entries_[static_cast<size_t>(device)].get();
  }

  size_t count() const { return entries_.size(); }

 private:
  std::vector<std::unique_ptr<T>> entries_;
};

// Caches `cudaDevAttrMultiProcessorCount` per CUDA device without a hardcoded device cap.
class SmCountCache {
 public:
  int of(int device) {
    std::atomic<int>* slot = counts_.of(device);
    if (slot == nullptr) {
      return query_uncached(device);
    }
    int cached = slot->load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
    cached = query_uncached(device);
    if (cached > 0) {
      slot->store(cached, std::memory_order_relaxed);
    }
    return cached;
  }

  int current() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
      return 0;
    }
    return of(device);
  }

  void clear() {
    for (size_t index = 0; index < counts_.count(); ++index) {
      if (std::atomic<int>* slot = counts_.of(static_cast<int>(index))) {
        slot->store(0, std::memory_order_relaxed);
      }
    }
  }

 private:
  static int query_uncached(int device) {
    int multiprocessors = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess ||
        multiprocessors <= 0) {
      return 0;
    }
    return multiprocessors;
  }

  PerDevice<std::atomic<int>> counts_;
};

// One-time per-device boolean flag (e.g. for `cudaFuncSetAttribute` dynamic shared memory setup).
class OncePerDevice {
 public:
  bool is_set(int device) {
    std::atomic<bool>* slot = flags_.of(device);
    return slot != nullptr && slot->load(std::memory_order_acquire);
  }

  void mark_set(int device) {
    if (std::atomic<bool>* slot = flags_.of(device)) {
      slot->store(true, std::memory_order_release);
    }
  }

  void clear() {
    for (size_t index = 0; index < flags_.count(); ++index) {
      if (std::atomic<bool>* slot = flags_.of(static_cast<int>(index))) {
        slot->store(false, std::memory_order_release);
      }
    }
  }

 private:
  PerDevice<std::atomic<bool>> flags_;
};

}  // namespace
}  // namespace hlse
