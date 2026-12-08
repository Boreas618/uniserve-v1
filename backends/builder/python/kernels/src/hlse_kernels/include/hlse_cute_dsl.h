// SPDX-License-Identifier: Apache-2.0

// What every CuTe DSL module's C entries share: the exported module loaded once
// and unloaded on `hlse_unload` / module teardown, the refusal written into the
// call's error buffer, the C boundary that turns an exception into a refusal,
// and the plan entry that loads the module before any capture.
//
// A CuTe DSL package's entry unit (`src/entry.cpp`) includes the header the
// export generates (`<name>.h`, which declares the module handle, its loader,
// its unloader and the launcher), its operator's call structure and then this
// header, which the compile environment's CuTe DSL driver puts on the include
// path from the built-in kernel package's shared sources (`hlse_kernels`).
// Everything here has internal linkage: each module is one translation unit and
// exports only its C entries.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>

namespace {

// The exported module, holding the kernel's cubin and its host launcher. The
// module is loaded into this process's devices once, by the export's `Load`, on
// the first plan or launch, and released by `Unload` (`cudaLibraryUnload`) on
// `hlse_unload` or library teardown while the CUDA runtime is still alive.
template <typename Module, void (*Load)(Module*), void (*Unload)(Module*)>
struct CuteDslModuleState {
  std::mutex mutex;
  Module handle{};
  bool loaded = false;

  ~CuteDslModuleState() { unload(); }

  Module& get() {
    std::lock_guard<std::mutex> held(mutex);
    if (!loaded) {
      Load(&handle);
      loaded = true;
    }
    return handle;
  }

  void unload() {
    std::lock_guard<std::mutex> held(mutex);
    if (!loaded) {
      return;
    }
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      Unload(&handle);
    }
    handle = Module{};
    loaded = false;
  }
};

template <typename Module, void (*Load)(Module*), void (*Unload)(Module*)>
CuteDslModuleState<Module, Load, Unload>& cute_dsl_state() {
  static CuteDslModuleState<Module, Load, Unload> state;
  return state;
}

template <typename Module, void (*Load)(Module*), void (*Unload)(Module*)>
Module& cute_dsl_module() {
  return cute_dsl_state<Module, Load, Unload>().get();
}

template <typename Module, void (*Load)(Module*), void (*Unload)(Module*)>
void cute_dsl_unload() {
  cute_dsl_state<Module, Load, Unload>().unload();
}

// The message an entry writes before it returns a nonzero status: the call
// structure's `error` buffer holds it, NUL-terminated.
template <typename Call>
int32_t cute_dsl_refuse(const Call* call, const char* message) {
  std::snprintf(const_cast<Call*>(call)->error, sizeof(call->error), "%s", message);
  return 1;
}

// The operator's entry: `Launch`, and an exception turned into a message.
//
// An exception raised inside the kernel's own code would otherwise cross the C
// boundary, where nothing may unwind: the process ends and the only message a
// log holds is the runtime's own (`internal error: entered unreachable code`),
// which names neither the operator nor the reason. A thrown exception states
// one, so it goes into the call's error buffer and the entry returns a refusal
// like every other one it makes.
template <typename Call, int32_t (*Launch)(const Call*, void*)>
int32_t cute_dsl_entry(const Call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return Launch(call, stream);
  } catch (std::exception const& thrown) {
    return cute_dsl_refuse(call, thrown.what());
  } catch (...) {
    return cute_dsl_refuse(call, "the kernel's launch failed without stating why");
  }
}

// The operator's plan entry (`hlse_plan`, `backends/ops/src/plan.rs`): the
// module loaded into every device of the process. The export's `Load` is all the
// host work a module does beyond a launch's own: it loads the cubin as a CUDA
// library (`cudaLibraryLoadData`) and, on each device, looks its kernels up and
// raises their dynamic shared memory limit (`cudaLibraryGetKernel`,
// `cudaKernelSetAttributeForDevice`), all behind locks of the driver that an open
// capture can deadlock against. The export's launcher then only packs its
// arguments and calls `cudaLaunchKernelEx` on the kernel `Load` found, so a plan
// enqueues nothing.
template <typename Module, void (*Load)(Module*), void (*Unload)(Module*)>
int32_t cute_dsl_plan() {
  cute_dsl_module<Module, Load, Unload>();
  return 0;
}

}  // namespace
