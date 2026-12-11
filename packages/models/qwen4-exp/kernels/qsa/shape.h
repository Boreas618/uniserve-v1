// SPDX-License-Identifier: Apache-2.0
//
// The rank shape the sparse layer's module is compiled for, and every per-rank extent derived
// from it. The build defines three constants once for all of the module's translation units
// (`sparse_layer_build.py`), from the layer's shape on its tensor-parallel axis
// (`layers::ops::SparseShape`):
//
//   QSA_RANKS            the ranks the layer's products are split over and its all-reduces meet
//                        (4 or 8); the long-context index top-k is sharded over the same ranks
//   QSA_HEADS            the query heads of 256 a rank holds (24 / ranks: 6 or 3)
//   QSA_EXPERT_COLUMNS   the intermediate columns of every routed expert, and of the shared
//                        expert, a rank holds (640 / ranks: 160 or 80)
//
// The NVFP4 products step their K in 64 values (the block-scaled MMA's K step). An expert's 2 ·
// columns first-product rows run in 128-row segments, each 64 gate rows then the matching 64 up
// rows, and the last segment `EXPERT_LAST` gate then `EXPERT_LAST` up rows with zero rows after
// them; its second product's K is padded to whole 64-value steps (`DOWN_K`). How each padded row
// or column contributes zero is stated where it is written (`pack.cuh`, `fp4_fused.cu`,
// `fp4_smalln.cu`).
//
//   columns   segments   first rows   last split   DOWN_K
//   160       3          384          32           192      TP4
//   80        2          256          16           128      TP8

#pragma once

#if !defined(QSA_RANKS) || !defined(QSA_HEADS) || !defined(QSA_EXPERT_COLUMNS)
#error "the sparse layer's module is compiled for one rank shape: QSA_RANKS, QSA_HEADS, QSA_EXPERT_COLUMNS"
#endif

namespace qsa {

/// The ranks of the tensor-parallel axis, the query heads of a rank, a rank's intermediate
/// columns of each expert.
constexpr int RANKS = QSA_RANKS, HEADS = QSA_HEADS, ED = QSA_EXPERT_COLUMNS;

/// The 128-row segments of an expert's first product, its rows padded to whole segments, the gate
/// (and up) rows of its last segment, and the second product's K padded to whole 64-value steps.
/// The second product's K steps are the first product's segments: segment `s` produces the
/// activation's columns `64 s .. 64 s + 63`.
constexpr int EXPERT_SEGMENTS = (ED + 63) / 64;
constexpr int EXPERT_ROWS = 128 * EXPERT_SEGMENTS;
constexpr int EXPERT_LAST = ED - 64 * (EXPERT_SEGMENTS - 1);
constexpr int DOWN_K = 64 * EXPERT_SEGMENTS;

/// The first row of the last segment, and the gate (and up) rows of the segment at row `m0`.
constexpr int EXPERT_LAST_ROW = 128 * (EXPERT_SEGMENTS - 1);
__host__ __device__ constexpr int expert_split(int m0) { return m0 < EXPERT_LAST_ROW ? 64 : EXPERT_LAST; }

/// The bytes of one 128-row tile of the second product: its FP4 rows of `DOWN_K` values, then
/// their E4M3 scales (one a 16 values).
constexpr int DOWN_VALUE_BYTES = 128 * DOWN_K / 2, DOWN_SCALE_BYTES = 128 * DOWN_K / 16;
constexpr int DOWN_TILE_BYTES = DOWN_VALUE_BYTES + DOWN_SCALE_BYTES;

// The Lamport exchanges index a peer as `(rank + offset) & (RANKS - 1)`; the 8-column MMAs of the
// attention hold a rank's heads as columns; the first product interleaves gate and up rows in
// groups of 16 (`fp4_fused.cu`) and the repack indexes a last segment's rows by a mask
// (`pack.cuh`).
static_assert(RANKS >= 2 && RANKS <= 8 && (RANKS & (RANKS - 1)) == 0,
    "the Lamport exchanges serve a power-of-two count of 2 to 8 ranks");
static_assert(HEADS >= 1 && HEADS <= 8, "the attention's MMAs hold at most eight heads a rank");
static_assert(ED % 16 == 0 && ED <= 192, "whole 16-column groups, at most three segments");
static_assert((EXPERT_LAST & (EXPERT_LAST - 1)) == 0,
    "the last segment's gate rows are a power of two (16, 32 or 64)");

}  // namespace qsa
