// SPDX-License-Identifier: Apache-2.0
//
// Shared bounds-checked per-device state, SM/SMEM attribute caches, and one-time kernel attribute
// setup for DeepSeek-V4.1's native SM100 CUDA modules.
//
// Every lookup validates `0 <= device < kMaxDevices` (returning `cudaErrorInvalidDevice` or `0`
// for attribute queries instead of indexing process-global arrays out of bounds) and serializes
// first-time `cudaFuncSetAttribute` calls under `cudaStreamCaptureModeRelaxed` so an un-planned
// launch during stream capture cannot fail on a driver capture lock.

#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>

namespace hlse_device {

/// Maximum CUDA device ordinal tracked by per-device attribute caches.
constexpr int kMaxDevices = 64;

/// Returns whether `device` is within `[0, kMaxDevices)`.
inline bool valid_device(int device) { return device >= 0 && device < kMaxDevices; }

/// Reads the calling thread's current CUDA device and verifies `[0, kMaxDevices)`.
inline cudaError_t current_device(int* device) {
  if (device == nullptr) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t err = cudaGetDevice(device);
  if (err != cudaSuccess) {
    return err;
  }
  return valid_device(*device) ? cudaSuccess : cudaErrorInvalidDevice;
}

/// Temporarily switches the calling thread's stream capture mode to `Relaxed` and restores the
/// previous mode on scope exit.
class RelaxedCaptureMode {
 public:
  RelaxedCaptureMode() {
    prev_ = cudaStreamCaptureModeRelaxed;
    swapped_ = (cudaThreadExchangeStreamCaptureMode(&prev_) == cudaSuccess);
  }

  ~RelaxedCaptureMode() {
    if (swapped_) {
      cudaStreamCaptureMode restore = prev_;
      (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
  }

  RelaxedCaptureMode(const RelaxedCaptureMode&) = delete;
  RelaxedCaptureMode& operator=(const RelaxedCaptureMode&) = delete;

 private:
  cudaStreamCaptureMode prev_{cudaStreamCaptureModeRelaxed};
  bool swapped_{false};
};

/// Bounds-checked per-device cache for raising dynamic shared memory (above 40 KiB) and optional
/// `MaxShared` carveout across `NumSlots` kernel slots.
template <int NumSlots>
class KernelSmemCache {
 public:
  static_assert(NumSlots > 0, "KernelSmemCache requires at least one slot");

  template <typename KernelFn>
  cudaError_t ensure(
      int device, int slot, KernelFn kernel, size_t smem, bool max_shared = false) {
    if (!valid_device(device)) {
      return cudaErrorInvalidDevice;
    }
    if (slot < 0 || slot >= NumSlots) {
      return cudaErrorInvalidValue;
    }
    if (smem <= 40u * 1024u && !max_shared) {
      return cudaSuccess;
    }
    DeviceEntry& entry = devices_[device];
    if (entry.ready[slot].load(std::memory_order_acquire)) {
      return cudaSuccess;
    }
    std::lock_guard<std::mutex> lock(entry.mu);
    if (entry.ready[slot].load(std::memory_order_relaxed)) {
      return cudaSuccess;
    }
    RelaxedCaptureMode relaxed;
    cudaError_t err = cudaSuccess;
    if (smem > 40u * 1024u) {
      err = cudaFuncSetAttribute(
          reinterpret_cast<const void*>(kernel),
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem));
    }
    if (err == cudaSuccess && max_shared) {
      err = cudaFuncSetAttribute(
          reinterpret_cast<const void*>(kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout,
          static_cast<int>(cudaSharedmemCarveoutMaxShared));
    }
    if (err == cudaSuccess) {
      entry.ready[slot].store(true, std::memory_order_release);
    }
    return err;
  }

 private:
  struct DeviceEntry {
    std::mutex mu;
    std::atomic<bool> ready[NumSlots];

    DeviceEntry() {
      for (int i = 0; i < NumSlots; ++i) {
        ready[i].store(false, std::memory_order_relaxed);
      }
    }
  };

  DeviceEntry devices_[kMaxDevices];
};

/// Bounds-checked per-device one-time initialization guard over `[0, kMaxDevices)`.
class DeviceOnce {
 public:
  template <typename Fn>
  cudaError_t run_on(int device, Fn&& fn, bool relax_capture = true) {
    if (!valid_device(device)) {
      return cudaErrorInvalidDevice;
    }
    Entry& entry = devices_[device];
    if (entry.done.load(std::memory_order_acquire)) {
      return cudaSuccess;
    }
    std::lock_guard<std::mutex> lock(entry.mu);
    if (entry.done.load(std::memory_order_relaxed)) {
      return cudaSuccess;
    }
    cudaError_t err = cudaSuccess;
    if (relax_capture) {
      RelaxedCaptureMode relaxed;
      err = std::forward<Fn>(fn)();
    } else {
      err = std::forward<Fn>(fn)();
    }
    if (err == cudaSuccess) {
      entry.done.store(true, std::memory_order_release);
    }
    return err;
  }

  template <typename Fn>
  cudaError_t run_current(Fn&& fn, bool relax_capture = true) {
    int device = 0;
    const cudaError_t dev_err = current_device(&device);
    if (dev_err != cudaSuccess) {
      return dev_err;
    }
    return run_on(device, std::forward<Fn>(fn), relax_capture);
  }

 private:
  struct Entry {
    std::mutex mu;
    std::atomic<bool> done{false};
  };

  Entry devices_[kMaxDevices];
};

/// Reads and caches a positive CUDA device attribute for `device`; returns `0` if `device` is
/// out of range or the driver query fails.
inline int cached_attribute(
    std::atomic<int> (&cache)[kMaxDevices], cudaDeviceAttr attribute, int device) {
  if (!valid_device(device)) {
    return 0;
  }
  const int cached = cache[device].load(std::memory_order_acquire);
  if (cached > 0) {
    return cached;
  }
  int value = 0;
  if (cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess || value <= 0) {
    return 0;
  }
  cache[device].store(value, std::memory_order_release);
  return value;
}

/// Multiprocessor count of `device`, cached once per device; `0` if invalid or unreadable.
inline int sm_count(int device) {
  static std::atomic<int> cache[kMaxDevices]{};
  return cached_attribute(cache, cudaDevAttrMultiProcessorCount, device);
}

/// Multiprocessor count of the calling thread's current device; `0` if invalid or unreadable.
inline int current_sm_count() {
  int device = 0;
  if (current_device(&device) != cudaSuccess) {
    return 0;
  }
  return sm_count(device);
}

/// Maximum opt-in dynamic shared memory per CTA of `device`, cached once; `0` if unreadable.
inline int smem_optin(int device) {
  static std::atomic<int> cache[kMaxDevices]{};
  return cached_attribute(cache, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
}

/// Best-effort `MaxShared` carveout and optional non-portable cluster opt-in, cached once per
/// `(device, Fn)`. Returns whether non-portable cluster sizes are permitted (or `true` when
/// `non_portable_cluster` is false and the device is valid).
template <auto Fn>
inline bool ensure_carveout_and_cluster(bool non_portable_cluster = false) {
  static std::atomic<uint8_t> ready[kMaxDevices]{};
  static std::mutex mu[kMaxDevices];
  int device = 0;
  if (current_device(&device) != cudaSuccess) {
    return false;
  }
  const uint8_t state = ready[device].load(std::memory_order_acquire);
  if (state != 0u) {
    return state == 2u;
  }
  std::lock_guard<std::mutex> lock(mu[device]);
  const uint8_t locked_state = ready[device].load(std::memory_order_relaxed);
  if (locked_state != 0u) {
    return locked_state == 2u;
  }
  RelaxedCaptureMode relaxed;
  const void* const fn_ptr = reinterpret_cast<const void*>(Fn);
  if (cudaFuncSetAttribute(
          fn_ptr,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          static_cast<int>(cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
    (void)cudaGetLastError();
  }
  bool np_ok = true;
  if (non_portable_cluster) {
    if (cudaFuncSetAttribute(fn_ptr, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      np_ok = false;
    }
  }
  ready[device].store(np_ok ? 2u : 1u, std::memory_order_release);
  return np_ok;
}

}  // namespace hlse_device
