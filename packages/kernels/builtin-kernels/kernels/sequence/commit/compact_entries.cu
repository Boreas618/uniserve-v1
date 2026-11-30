// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell/Hopper PDL CUDA kernel for `compact_entries` (`evoserve::progress`).
//
// Moves cache entries of compacted speculative tree paths across up to 32 `[units, page, entry]`
// field views of one layout. Each CTA is a single warp (32 threads) owning one `(row, view, chunk)`
// slice (`kBlock = 256` words = 8 words/thread).
//
// For linear speculation (no branch compaction, all `cache_into == -1`), the warp confirms zero
// moves via `__any_sync` without touching any view pointer or slot table and exits immediately.
// Every operand is produced or mutated within the step, so all reads and writes follow
// `griddepcontrol.wait` with ordinary coherent loads.

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr uint32_t kNone = 0xffffffffu;
constexpr int32_t kFields = 6;
constexpr int32_t kBlock = 256;
constexpr int32_t kWordsPerLane = kBlock / 32;

template <typename WordT>
__device__ __forceinline__ WordT* select_view(
    int32_t idx,
    WordT* v0, WordT* v1, WordT* v2, WordT* v3,
    WordT* v4, WordT* v5, WordT* v6, WordT* v7,
    WordT* v8, WordT* v9, WordT* v10, WordT* v11,
    WordT* v12, WordT* v13, WordT* v14, WordT* v15,
    WordT* v16, WordT* v17, WordT* v18, WordT* v19,
    WordT* v20, WordT* v21, WordT* v22, WordT* v23,
    WordT* v24, WordT* v25, WordT* v26, WordT* v27,
    WordT* v28, WordT* v29, WordT* v30, WordT* v31) {
  switch (idx & 31) {
    case 0: return v0;   case 1: return v1;   case 2: return v2;   case 3: return v3;
    case 4: return v4;   case 5: return v5;   case 6: return v6;   case 7: return v7;
    case 8: return v8;   case 9: return v9;   case 10: return v10; case 11: return v11;
    case 12: return v12; case 13: return v13; case 14: return v14; case 15: return v15;
    case 16: return v16; case 17: return v17; case 18: return v18; case 19: return v19;
    case 20: return v20; case 21: return v21; case 22: return v22; case 23: return v23;
    case 24: return v24; case 25: return v25; case 26: return v26; case 27: return v27;
    case 28: return v28; case 29: return v29; case 30: return v30; default: return v31;
  }
}

__device__ __forceinline__ int64_t select_layer(
    int32_t idx,
    int64_t l0, int64_t l1, int64_t l2, int64_t l3,
    int64_t l4, int64_t l5, int64_t l6, int64_t l7,
    int64_t l8, int64_t l9, int64_t l10, int64_t l11,
    int64_t l12, int64_t l13, int64_t l14, int64_t l15,
    int64_t l16, int64_t l17, int64_t l18, int64_t l19,
    int64_t l20, int64_t l21, int64_t l22, int64_t l23,
    int64_t l24, int64_t l25, int64_t l26, int64_t l27,
    int64_t l28, int64_t l29, int64_t l30, int64_t l31) {
  switch (idx & 31) {
    case 0: return l0;   case 1: return l1;   case 2: return l2;   case 3: return l3;
    case 4: return l4;   case 5: return l5;   case 6: return l6;   case 7: return l7;
    case 8: return l8;   case 9: return l9;   case 10: return l10; case 11: return l11;
    case 12: return l12; case 13: return l13; case 14: return l14; case 15: return l15;
    case 16: return l16; case 17: return l17; case 18: return l18; case 19: return l19;
    case 20: return l20; case 21: return l21; case 22: return l22; case 23: return l23;
    case 24: return l24; case 25: return l25; case 26: return l26; case 27: return l27;
    case 28: return l28; case 29: return l29; case 30: return l30; default: return l31;
  }
}

template <typename WordT>
__device__ __forceinline__ void compact_entries_impl(
    WordT* v0, WordT* v1, WordT* v2, WordT* v3,
    WordT* v4, WordT* v5, WordT* v6, WordT* v7,
    WordT* v8, WordT* v9, WordT* v10, WordT* v11,
    WordT* v12, WordT* v13, WordT* v14, WordT* v15,
    WordT* v16, WordT* v17, WordT* v18, WordT* v19,
    WordT* v20, WordT* v21, WordT* v22, WordT* v23,
    WordT* v24, WordT* v25, WordT* v26, WordT* v27,
    WordT* v28, WordT* v29, WordT* v30, WordT* v31,
    int64_t l0, int64_t l1, int64_t l2, int64_t l3,
    int64_t l4, int64_t l5, int64_t l6, int64_t l7,
    int64_t l8, int64_t l9, int64_t l10, int64_t l11,
    int64_t l12, int64_t l13, int64_t l14, int64_t l15,
    int64_t l16, int64_t l17, int64_t l18, int64_t l19,
    int64_t l20, int64_t l21, int64_t l22, int64_t l23,
    int64_t l24, int64_t l25, int64_t l26, int64_t l27,
    int64_t l28, int64_t l29, int64_t l30, int64_t l31,
    const uint32_t* rows,
    const uint32_t* slots,
    const int32_t* cache_into,
    const int32_t* cache_from,
    int64_t unit_stride,
    int64_t slot_stride,
    int64_t units,
    int64_t token_count,
    int64_t entry,
    int64_t page) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t view_idx = static_cast<int32_t>(blockIdx.y);
  const int64_t chunk_base = static_cast<int64_t>(blockIdx.z) * kBlock;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint32_t* fields = rows + row * kFields;
  const uint32_t slot = fields[0];
  if (slot != kNone) {
    const int64_t first = static_cast<int64_t>(fields[1]);
    int64_t count = static_cast<int64_t>(fields[2]);
    const int64_t avail = token_count - first;
    if (avail <= 0) {
      count = 0;
    } else if (count > avail) {
      count = avail;
    }

    WordT* view = nullptr;
    const uint32_t* layer_slots = nullptr;

    for (int64_t begin = 0; begin < count; begin += 32) {
      const int64_t t = begin + lane;
      const int32_t into_val = (t < count) ? cache_into[first + t] : -1;
      if (!__any_sync(0xffffffffu, into_val >= 0)) {
        continue;
      }

      if (view == nullptr) {
        view = select_view<WordT>(
            view_idx,
            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
            v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31);
        const int64_t layer = select_layer(
            view_idx,
            l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15,
            l16, l17, l18, l19, l20, l21, l22, l23, l24, l25, l26, l27, l28, l29, l30, l31);
        layer_slots = slots + layer * token_count;
      }

      const int64_t limit = (count - begin < 32) ? (count - begin) : 32;
      for (int64_t j = 0; j < limit; ++j) {
        const int64_t at = first + begin + j;
        const int64_t destination = static_cast<int64_t>(cache_into[at]);
        const int64_t source = static_cast<int64_t>(cache_from[at]);
        if (destination < 0 || destination >= token_count || source < 0 || source >= token_count) {
          continue;
        }
        const uint32_t read_slot = layer_slots[source];
        const uint32_t write_slot = layer_slots[destination];
        if (read_slot == kNone || write_slot == kNone) {
          continue;
        }
        const int64_t r_unit = static_cast<int64_t>(read_slot) / page;
        const int64_t w_unit = static_cast<int64_t>(write_slot) / page;
        if (r_unit >= units || w_unit >= units) {
          continue;
        }
        const int64_t r_off =
            r_unit * unit_stride + (static_cast<int64_t>(read_slot) % page) * slot_stride;
        const int64_t w_off =
            w_unit * unit_stride + (static_cast<int64_t>(write_slot) % page) * slot_stride;

        WordT held[kWordsPerLane];
#pragma unroll
        for (int k = 0; k < kWordsPerLane; ++k) {
          const int64_t w = chunk_base + k * 32 + lane;
          if (w < entry) {
            held[k] = view[r_off + w];
          }
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < kWordsPerLane; ++k) {
          const int64_t w = chunk_base + k * 32 + lane;
          if (w < entry) {
            view[w_off + w] = held[k];
          }
        }
        __syncwarp();
      }
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

#define DEFINE_COMPACT_ENTRIES(NAME, WORD_T)                                                       \
  extern "C" __global__ void __launch_bounds__(32) NAME(                                           \
      WORD_T* v0, WORD_T* v1, WORD_T* v2, WORD_T* v3,                                              \
      WORD_T* v4, WORD_T* v5, WORD_T* v6, WORD_T* v7,                                              \
      WORD_T* v8, WORD_T* v9, WORD_T* v10, WORD_T* v11,                                            \
      WORD_T* v12, WORD_T* v13, WORD_T* v14, WORD_T* v15,                                          \
      WORD_T* v16, WORD_T* v17, WORD_T* v18, WORD_T* v19,                                          \
      WORD_T* v20, WORD_T* v21, WORD_T* v22, WORD_T* v23,                                          \
      WORD_T* v24, WORD_T* v25, WORD_T* v26, WORD_T* v27,                                          \
      WORD_T* v28, WORD_T* v29, WORD_T* v30, WORD_T* v31,                                          \
      int64_t l0, int64_t l1, int64_t l2, int64_t l3,                                              \
      int64_t l4, int64_t l5, int64_t l6, int64_t l7,                                              \
      int64_t l8, int64_t l9, int64_t l10, int64_t l11,                                            \
      int64_t l12, int64_t l13, int64_t l14, int64_t l15,                                          \
      int64_t l16, int64_t l17, int64_t l18, int64_t l19,                                          \
      int64_t l20, int64_t l21, int64_t l22, int64_t l23,                                          \
      int64_t l24, int64_t l25, int64_t l26, int64_t l27,                                          \
      int64_t l28, int64_t l29, int64_t l30, int64_t l31,                                          \
      const uint32_t* rows,                                                                        \
      const uint32_t* slots,                                                                       \
      const int32_t* cache_into,                                                                   \
      const int32_t* cache_from,                                                                   \
      int64_t unit_stride,                                                                         \
      int64_t slot_stride,                                                                         \
      int64_t units,                                                                               \
      int64_t token_count,                                                                         \
      int64_t entry,                                                                               \
      int64_t page) {                                                                              \
    compact_entries_impl<WORD_T>(                                                                  \
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,                      \
        v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31,            \
        l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15,                      \
        l16, l17, l18, l19, l20, l21, l22, l23, l24, l25, l26, l27, l28, l29, l30, l31,            \
        rows, slots, cache_into, cache_from, unit_stride, slot_stride, units, token_count,         \
        entry, page);                                                                              \
  }

DEFINE_COMPACT_ENTRIES(evoserve_compact_entries_u32, uint32_t)
DEFINE_COMPACT_ENTRIES(evoserve_compact_entries_u8, uint8_t)
