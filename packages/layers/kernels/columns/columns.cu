// SPDX-License-Identifier: Apache-2.0
//
// PDL-enabled CUDA kernel building a step's per-token columns (`layers::nn::Columns`).
//
// Every input (`offsets`, `lengths`) is produced within the step and read only after
// `griddepcontrol.wait`, with ordinary coherent loads (no `__restrict__`).

#include <cuda_runtime.h>

#include <cstdint>

// Grid: `(ceil(tokens / 128), 1, 1)`, Block: `(128, 1, 1)` (4 warps).
extern "C" __global__ void __launch_bounds__(128) hlse_columns_build(
    const uint32_t* offsets,
    const uint32_t* lengths,
    const uint32_t* queries,
    uint32_t* __restrict__ entry_out,
    int32_t* __restrict__ position_out,
    uint8_t* __restrict__ live_out,
    int32_t* __restrict__ leading_out,
    int32_t* __restrict__ trailing_out,
    int32_t tokens,
    int32_t entries,
    int32_t has_queries) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);

  // Before `griddepcontrol.wait` this grid reads and writes nothing.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs, and their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (t < tokens) {
    // Upper bound over the non-decreasing entry end offsets `offsets[1..=entries]`,
    // clamped to the last entry (`entries - 1`). Matches `min(sum(t >= ends), entries - 1)`.
    int32_t lo = 0;
    int32_t hi = entries;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (static_cast<int32_t>(offsets[mid + 1]) <= t) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int32_t e = (lo < entries - 1) ? lo : (entries - 1);
    const int32_t first = static_cast<int32_t>(offsets[e]);
    const int32_t end = static_cast<int32_t>(offsets[e + 1]);
    const int32_t seen = static_cast<int32_t>(lengths[e]);

    int32_t pos = seen - end + t;
    if (pos < 0) {
      pos = 0;
    }
    int32_t lead = t - first;
    if (lead < 0) {
      lead = 0;
    }

    const bool active = (t < end) && (has_queries == 0 || queries[e] > 0u);

    entry_out[t] = static_cast<uint32_t>(e);
    position_out[t] = pos;
    live_out[t] = active ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
    leading_out[t] = lead;
    trailing_out[t] = end - t - 1;
  }
}
