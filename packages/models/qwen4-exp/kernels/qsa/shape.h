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
// The routed experts' products are the gated delta layer's (`experts.cu`), whose layout and
// parts follow from the same columns (`gdn/weights.cuh`).

#pragma once

#if !defined(QSA_RANKS) || !defined(QSA_HEADS) || !defined(QSA_EXPERT_COLUMNS)
#error "the sparse layer's module is compiled for one rank shape: QSA_RANKS, QSA_HEADS, QSA_EXPERT_COLUMNS"
#endif

namespace qsa {

/// The ranks of the tensor-parallel axis, the query heads of a rank, a rank's intermediate
/// columns of each expert.
constexpr int RANKS = QSA_RANKS, HEADS = QSA_HEADS, ED = QSA_EXPERT_COLUMNS;

// The Lamport exchanges index a peer as `(rank + offset) & (RANKS - 1)`; the 8-column MMAs of the
// attention hold a rank's heads as columns; the shared expert's combine reads whole 16-column
// groups (`moe.cuh`).
static_assert(RANKS >= 2 && RANKS <= 8 && (RANKS & (RANKS - 1)) == 0,
    "the Lamport exchanges serve a power-of-two count of 2 to 8 ranks");
static_assert(HEADS >= 1 && HEADS <= 8, "the attention's MMAs hold at most eight heads a rank");
static_assert(ED % 16 == 0 && ED <= 256, "whole 16-column groups, a routing thread a shared column");

}  // namespace qsa
