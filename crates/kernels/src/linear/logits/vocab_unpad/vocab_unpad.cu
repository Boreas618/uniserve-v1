// Vectorized 128-bit coalesced CUDA `vocab_unpad` kernel for `ops::logits::VocabUnpad`.
//
// Copies `[ranks, rows, width]` -> `[rows, vocabulary]` where rank `r` holds vocabulary slice
// `[r * shard, min((r + 1) * shard, vocabulary))`. Grid: `[rows, ranks, 1]`, 256 threads/CTA.

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef UNISERVE_ELEM_BYTES
#define UNISERVE_ELEM_BYTES 4
#endif

extern "C" __global__ void __launch_bounds__(256) uniserve_vocab_unpad(
    const uint8_t* __restrict__ gathered,
    uint8_t* __restrict__ out,
    int64_t rows,
    int32_t width,
    int32_t shard,
    int32_t vocabulary,
    int32_t ranks) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t rank = static_cast<int64_t>(blockIdx.y);
  if (row >= rows || rank >= ranks) return;

  const int64_t col_start = rank * static_cast<int64_t>(shard);
  const int64_t col_end = min(col_start + static_cast<int64_t>(shard),
                              static_cast<int64_t>(vocabulary));
  const int64_t count = col_end - col_start;
  if (count <= 0) return;

  const size_t n_bytes = static_cast<size_t>(count) * UNISERVE_ELEM_BYTES;
  const uint8_t* src = gathered +
      ((rank * rows + row) * static_cast<int64_t>(width)) * UNISERVE_ELEM_BYTES;
  uint8_t* dst = out + (row * static_cast<int64_t>(vocabulary) + col_start) * UNISERVE_ELEM_BYTES;

  const int tid = threadIdx.x;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  if (aligned16) {
    const size_t n16 = n_bytes >> 4;
    const uint4* s16 = reinterpret_cast<const uint4*>(src);
    uint4* d16 = reinterpret_cast<uint4*>(dst);
    for (size_t i = tid; i < n16; i += 256) {
      d16[i] = __ldg(s16 + i);
    }
    const size_t rem_start = n16 << 4;
    for (size_t i = rem_start + tid; i < n_bytes; i += 256) {
      dst[i] = src[i];
    }
  } else {
    for (size_t i = tid; i < n_bytes; i += 256) {
      dst[i] = src[i];
    }
  }
}
