// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell/Hopper PDL CUDA kernel for `compact_entries` (`hlse::progress`).
//
// Moves cache entries of compacted speculative tree paths across up to 32 field views of a step's
// appended contexts in one launch. Each view states its own `[units, page, entry]` layout and the
// `[tokens]` cache slots of its layer, so the fields of every layer of every context move in the
// same launch. Each CTA is a single warp (32 threads) owning one `(row, view, chunk)` slice
// (`kBlock = 256` words = 8 words/thread); a chunk past its view's entry has nothing to move.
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

// One field view of one layer of an appended context, in the words the launch moves: its
// entries (`words`, slot `u · page + o` at `u · unit_stride + o · slot_stride`), the `[tokens]`
// cache slots of its layer, its units, the slots of a unit and the words of an entry.
template <typename WordT>
struct View {
  WordT* words;
  const uint32_t* slots;
  int64_t unit_stride;
  int64_t slot_stride;
  int64_t units;
  int64_t entry;
  int64_t page;
};

template <typename WordT>
__device__ __forceinline__ void compact_entries_impl(
    const View<WordT>& view,
    const uint32_t* rows,
    const int32_t* cache_into,
    const int32_t* cache_from,
    int64_t token_count) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t chunk_base = static_cast<int64_t>(blockIdx.z) * kBlock;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint32_t* fields = rows + row * kFields;
  const uint32_t slot = fields[0];
  // The grid's chunks cover the widest view of the launch; a narrower view's excess CTAs move
  // nothing.
  if (slot != kNone && chunk_base < view.entry) {
    const int64_t first = static_cast<int64_t>(fields[1]);
    int64_t count = static_cast<int64_t>(fields[2]);
    const int64_t avail = token_count - first;
    if (avail <= 0) {
      count = 0;
    } else if (count > avail) {
      count = avail;
    }

    for (int64_t begin = 0; begin < count; begin += 32) {
      const int64_t t = begin + lane;
      const int32_t into_val = (t < count) ? cache_into[first + t] : -1;
      if (!__any_sync(0xffffffffu, into_val >= 0)) {
        continue;
      }

      const int64_t limit = (count - begin < 32) ? (count - begin) : 32;
      for (int64_t j = 0; j < limit; ++j) {
        const int64_t at = first + begin + j;
        const int64_t destination = static_cast<int64_t>(cache_into[at]);
        const int64_t source = static_cast<int64_t>(cache_from[at]);
        if (destination < 0 || destination >= token_count || source < 0 || source >= token_count) {
          continue;
        }
        const uint32_t read_slot = view.slots[source];
        const uint32_t write_slot = view.slots[destination];
        if (read_slot == kNone || write_slot == kNone) {
          continue;
        }
        const int64_t r_unit = static_cast<int64_t>(read_slot) / view.page;
        const int64_t w_unit = static_cast<int64_t>(write_slot) / view.page;
        if (r_unit >= view.units || w_unit >= view.units) {
          continue;
        }
        const int64_t r_off = r_unit * view.unit_stride +
                              (static_cast<int64_t>(read_slot) % view.page) * view.slot_stride;
        const int64_t w_off = w_unit * view.unit_stride +
                              (static_cast<int64_t>(write_slot) % view.page) * view.slot_stride;

        WordT held[kWordsPerLane];
#pragma unroll
        for (int k = 0; k < kWordsPerLane; ++k) {
          const int64_t w = chunk_base + k * 32 + lane;
          if (w < view.entry) {
            held[k] = view.words[r_off + w];
          }
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < kWordsPerLane; ++k) {
          const int64_t w = chunk_base + k * 32 + lane;
          if (w < view.entry) {
            view.words[w_off + w] = held[k];
          }
        }
        __syncwarp();
      }
    }
  }
}

}  // namespace

// The parameters of view `i`: its words, its layer's slots and its layout (`View`). A view the
// launch binds none of is a null pointer and zero extents, which no CTA selects.
#define COMPACT_VIEW_PARAMS(WORD_T, i)                                                             \
  WORD_T *v##i, const uint32_t *s##i, int64_t unit_stride##i, int64_t slot_stride##i,              \
      int64_t units##i, int64_t entry##i, int64_t page##i

#define COMPACT_VIEW_CASE(i)                                                                       \
  case i:                                                                                          \
    view = {v##i, s##i, unit_stride##i, slot_stride##i, units##i, entry##i, page##i};              \
    break;

#define COMPACT_VIEW_CASES                                                                         \
  COMPACT_VIEW_CASE(0) COMPACT_VIEW_CASE(1) COMPACT_VIEW_CASE(2) COMPACT_VIEW_CASE(3)              \
  COMPACT_VIEW_CASE(4) COMPACT_VIEW_CASE(5) COMPACT_VIEW_CASE(6) COMPACT_VIEW_CASE(7)              \
  COMPACT_VIEW_CASE(8) COMPACT_VIEW_CASE(9) COMPACT_VIEW_CASE(10) COMPACT_VIEW_CASE(11)            \
  COMPACT_VIEW_CASE(12) COMPACT_VIEW_CASE(13) COMPACT_VIEW_CASE(14) COMPACT_VIEW_CASE(15)          \
  COMPACT_VIEW_CASE(16) COMPACT_VIEW_CASE(17) COMPACT_VIEW_CASE(18) COMPACT_VIEW_CASE(19)          \
  COMPACT_VIEW_CASE(20) COMPACT_VIEW_CASE(21) COMPACT_VIEW_CASE(22) COMPACT_VIEW_CASE(23)          \
  COMPACT_VIEW_CASE(24) COMPACT_VIEW_CASE(25) COMPACT_VIEW_CASE(26) COMPACT_VIEW_CASE(27)          \
  COMPACT_VIEW_CASE(28) COMPACT_VIEW_CASE(29) COMPACT_VIEW_CASE(30) COMPACT_VIEW_CASE(31)

#define DEFINE_COMPACT_ENTRIES(NAME, WORD_T)                                                       \
  extern "C" __global__ void __launch_bounds__(32) NAME(                                           \
      COMPACT_VIEW_PARAMS(WORD_T, 0), COMPACT_VIEW_PARAMS(WORD_T, 1),                              \
      COMPACT_VIEW_PARAMS(WORD_T, 2), COMPACT_VIEW_PARAMS(WORD_T, 3),                              \
      COMPACT_VIEW_PARAMS(WORD_T, 4), COMPACT_VIEW_PARAMS(WORD_T, 5),                              \
      COMPACT_VIEW_PARAMS(WORD_T, 6), COMPACT_VIEW_PARAMS(WORD_T, 7),                              \
      COMPACT_VIEW_PARAMS(WORD_T, 8), COMPACT_VIEW_PARAMS(WORD_T, 9),                              \
      COMPACT_VIEW_PARAMS(WORD_T, 10), COMPACT_VIEW_PARAMS(WORD_T, 11),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 12), COMPACT_VIEW_PARAMS(WORD_T, 13),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 14), COMPACT_VIEW_PARAMS(WORD_T, 15),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 16), COMPACT_VIEW_PARAMS(WORD_T, 17),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 18), COMPACT_VIEW_PARAMS(WORD_T, 19),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 20), COMPACT_VIEW_PARAMS(WORD_T, 21),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 22), COMPACT_VIEW_PARAMS(WORD_T, 23),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 24), COMPACT_VIEW_PARAMS(WORD_T, 25),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 26), COMPACT_VIEW_PARAMS(WORD_T, 27),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 28), COMPACT_VIEW_PARAMS(WORD_T, 29),                            \
      COMPACT_VIEW_PARAMS(WORD_T, 30), COMPACT_VIEW_PARAMS(WORD_T, 31),                            \
      const uint32_t* rows,                                                                        \
      const int32_t* cache_into,                                                                   \
      const int32_t* cache_from,                                                                   \
      int64_t token_count) {                                                                       \
    /* `blockIdx.y` selects the view; the parameters are constant, so no memory is read. */        \
    View<WORD_T> view{nullptr, nullptr, 0, 0, 0, 0, 1};                                            \
    switch (blockIdx.y & 31) { COMPACT_VIEW_CASES }                                                \
    compact_entries_impl<WORD_T>(view, rows, cache_into, cache_from, token_count);                 \
  }

DEFINE_COMPACT_ENTRIES(hlse_compact_entries_u32, uint32_t)
DEFINE_COMPACT_ENTRIES(hlse_compact_entries_u8, uint8_t)
