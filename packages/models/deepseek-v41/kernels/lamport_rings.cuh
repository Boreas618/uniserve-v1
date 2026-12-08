// SPDX-License-Identifier: Apache-2.0
//
// Layout of DeepSeek-V4.1's Lamport ring buffer, the symmetric buffer `src/kernels/hyper.rs`
// reserves as `deepseek-v41/lamport_rings` (filled with `0x8000` in every BF16 word, the rings'
// empty value). Two modules address it: `hc_allreduce_lamport_sm100.cu`, which owns the ring
// protocols, and `block_linear_sm100.cu`, whose `wo_b` product (`op=6`) stores its rows straight
// into the data ring for the following fused HC all-reduce. Both include this header, so the
// offsets they address cannot drift apart.
//
//   [0, 24 MiB)              3 x 8 MiB data ring slots; slot `seq % 3` of a call. The first
//                            `kBtInBytes` of a slot hold one input lane per rank (rank `r`'s at
//                            `r * kBtInBytes / ranks`), the rest the broadcast sums.
//   [24 MiB, 24.375 MiB)     3 x 128 KiB argmax ring slots, one lane per rank.
//   local [0, 256)           data-ring state, 64-bit words: [1] next sequence, [2] arrivals,
//                            [3] two-shot consumer arrivals, [5..7] per-slot clear extents,
//                            [8] published sequence
//   local [256, 512)         argmax-ring state: [1] sequence, [2] arrivals, [5..7] clear extents

#pragma once

#include <cstddef>
#include <cstdint>

namespace lamport_rings {

// Data ring: 3 slots of 8 MiB.
constexpr size_t kDataLamportOffset = 0u;
constexpr int64_t kDataSlotBytes = 8LL * 1024LL * 1024LL;
constexpr size_t kDataLamportEnd = kDataLamportOffset + 3u * static_cast<size_t>(kDataSlotBytes);
// The per-rank input lanes at the start of each data slot.
constexpr int64_t kBtInBytes = 4LL * 1024LL * 1024LL;

// Argmax ring: 3 slots of 128 KiB after the data ring.
constexpr size_t kArgmaxLamportOffset = kDataLamportEnd;
constexpr int64_t kArgmaxSlotBytes = 128LL * 1024LL;
constexpr size_t kArgmaxLamportEnd =
    kArgmaxLamportOffset + 3u * static_cast<size_t>(kArgmaxSlotBytes);

// The bytes of every rank's memory the buffer takes (`LAMPORT_RINGS_BYTES` in `src/kernels/mod.rs`).
constexpr size_t kRingsBytes = kArgmaxLamportEnd;

// Ring state in the buffer's local memory, 256 bytes per ring.
constexpr size_t kDataLocalOffset = 0u;
constexpr size_t kArgmaxLocalOffset = 256u;
// The bytes of the rank's own memory the buffer takes (`LAMPORT_RINGS_LOCAL_BYTES`).
constexpr size_t kRingsLocalBytes = 512u;

// Two-shot buffer: the window, then the barrier flag on a 128-byte line of its own.
constexpr size_t kTwoShotOffset = 0u;
constexpr int64_t kTwoShotBytes = 24LL * 1024LL * 1024LL;
constexpr size_t kTwoShotFlagOffset = kTwoShotOffset + static_cast<size_t>(kTwoShotBytes);
// The bytes of every rank's memory the two-shot buffer takes (`LAMPORT_TWO_SHOT_BYTES`).
constexpr size_t kTwoShotRegionBytes = kTwoShotFlagOffset + 128u;
constexpr size_t kTwoShotLocalOffset = 0u;
// The bytes of the rank's own memory the two-shot buffer takes (`LAMPORT_TWO_SHOT_LOCAL_BYTES`).
constexpr size_t kTwoShotLocalBytes = 256u;

// The empty value of a ring entry: `-0.0` in both BF16 halves of a 32-bit word. Producers store
// `+0.0` in place of `-0.0` so a stored value is never mistaken for an empty one.
constexpr uint32_t kNegZero2 = 0x80008000u;

// Compile-time layout invariants checked against the symmetric reservations in `src/kernels/mod.rs`.
static_assert(kDataLamportOffset == 0u, "data ring must start at offset 0");
static_assert(kBtInBytes * 2 == kDataSlotBytes,
              "per-rank input lanes must occupy the first half of each data slot");
static_assert(kBtInBytes % 8 == 0, "input lanes must divide evenly across 2, 4, or 8 ranks");
static_assert(kDataLamportEnd == 3u * 8u * 1024u * 1024u,
              "data ring must hold 3 x 8 MiB slots");
static_assert(kArgmaxLamportOffset == kDataLamportEnd,
              "argmax ring must immediately follow the data ring");
static_assert(kArgmaxLamportEnd == kDataLamportEnd + 3u * 128u * 1024u,
              "argmax ring must hold 3 x 128 KiB slots");
static_assert(kRingsBytes == 3u * 8u * 1024u * 1024u + 3u * 128u * 1024u,
              "Lamport rings total byte reservation mismatch");
static_assert(kDataLocalOffset == 0u && kArgmaxLocalOffset == 256u &&
                  kArgmaxLocalOffset + 256u == kRingsLocalBytes,
              "Lamport local ring state must allocate two 256-byte regions");
static_assert(kTwoShotOffset == 0u && kTwoShotFlagOffset == 24u * 1024u * 1024u &&
                  kTwoShotRegionBytes == 24u * 1024u * 1024u + 128u &&
                  kTwoShotLocalOffset == 0u && kTwoShotLocalBytes == 256u,
              "Lamport two-shot buffer layout mismatch");
static_assert((kNegZero2 >> 16) == 0x8000u && (kNegZero2 & 0xFFFFu) == 0x8000u,
              "empty sentinel must be -0.0 in both BF16 halves");

}  // namespace lamport_rings
