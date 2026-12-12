// SPDX-License-Identifier: Apache-2.0

// What the plan entries of native modules share: the record of what an entry did once on each
// device, and the placement of a run's operands in the plan's scratch memory.
//
// A module's plan entry (`hlse_plan`, declared by `hlse_plan.h`; the contract is
// `backends/ops/src/plan.rs`) does, before any capture of a call, the host work the module's launch
// of the call's shape would do first. Some of that work happens only when a kernel runs: cuBLASLt
// loads an algorithm's kernels at its first enqueue, a trtllm-gen runner loads a cubin inside its
// `run`. The entry then makes a **run**, once for each thing it loads on a device: `DeviceSet` is
// the record of those things, and `Scratch` places the run's operands in the plan's scratch, which
// no replay reads.
//
// Everything here has internal linkage, as in the other shared module headers: every module holds
// its own record, so one module's runs never stand for another's.

#pragma once

#include <cstdint>
#include <mutex>
#include <set>
#include <utility>

#include "hlse_plan.h"

namespace hlse {
namespace {

// The keys a module recorded on each device: the algorithms whose kernels a run loaded, the kernel
// configurations a run went through.
//
// Plan entries of different devices are called at once from their devices' threads, so the set
// takes a lock; it holds it only while it reads or inserts, never across device work. An entry
// asks `contains` before its run and calls `insert` after the run was enqueued: two threads that
// plan one key at once may both run it, which loads nothing twice, and a run that failed is not
// recorded.
template <typename Key>
class DeviceSet {
 public:
  bool contains(int device, const Key& key) {
    std::lock_guard<std::mutex> held(mutex_);
    return keys_.count(std::make_pair(device, key)) != 0;
  }

  void insert(int device, const Key& key) {
    std::lock_guard<std::mutex> held(mutex_);
    keys_.insert(std::make_pair(device, key));
  }

  void clear() {
    std::lock_guard<std::mutex> held(mutex_);
    keys_.clear();
  }

 private:
  std::mutex mutex_;
  std::set<std::pair<int, Key>> keys_;
};

// Status returned by `hlse_plan` when a run needs more scratch than `plan->scratch_bytes` held:
// the entry writes the exact bytes it needs into `plan->scratch_bytes` without enqueuing device
// work (`Scratch::request_more`). A growing planning region reallocates to that exact size and
// calls the entry again; a settled region refuses the call with `call->error`.
constexpr int32_t kNeedScratch = 2;

// The plan's scratch memory, carved front to back into a run's operands.
//
// Every operand starts on a 256-byte boundary (the scratch itself is so aligned), which every
// operand alignment a library asks for divides. `take` hands out addresses past the end as well,
// so an entry carves all of a run's operands first and then asks `fits` once, reporting `needed`
// through `request_more` (with `call->error` set for settled regions); nothing may be enqueued on
// an operand before that check.
class Scratch {
 public:
  static constexpr uint64_t kAlignment = 256;

  explicit Scratch(const hlse_plan& plan)
      : base_(plan.scratch),
        held_(plan.scratch_bytes > 0 ? static_cast<uint64_t>(plan.scratch_bytes) : 0) {}

  // The device address of the next `bytes` bytes.
  void* take(uint64_t bytes) {
    void* at = reinterpret_cast<void*>(base_ + used_);
    used_ += (bytes + kAlignment - 1) / kAlignment * kAlignment;
    return at;
  }

  // The bytes the operands taken so far span.
  uint64_t needed() const { return used_; }

  // The bytes of scratch memory the plan holds.
  uint64_t held() const { return held_; }

  bool fits() const { return used_ <= held_; }

  // Writes the exact bytes this run needs into `plan->scratch_bytes` and returns `kNeedScratch`
  // so a growing planning region can reallocate to `needed()` and retry the entry.
  int32_t request_more(hlse_plan* plan) const {
    plan->scratch_bytes = static_cast<int64_t>(used_);
    return kNeedScratch;
  }

 private:
  uint64_t base_;
  uint64_t held_;
  uint64_t used_ = 0;
};

}  // namespace
}  // namespace hlse
