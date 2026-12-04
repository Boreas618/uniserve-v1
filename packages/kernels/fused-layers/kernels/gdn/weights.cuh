// SPDX-License-Identifier: Apache-2.0
//
// The packed weights of one gated delta + routed experts layer on one rank of its tensor split: one
// byte buffer, the regions below at fixed offsets, written once at the model's open by the pack
// module (`pack.cu`) from the rank's checkpoint shards and read by the layer's kernels (`chain.cu`).
//
// BF16 matrices are packed into the tensor cores' K-major operand layout without swizzle: a matrix
// W[R, K] is cut into tiles of `tile` rows; a tile's K step (16 elements) is two 16-byte columns,
// each the tile's row groups of 8 rows x 16 bytes; the last tile keeps only the row groups it
// needs. Tile-major stores a tile's K steps contiguously ([tile][K step][tile bytes]); step-major
// stores one K step of every tile contiguously ([K step][tile][tile bytes]). The routed experts'
// NVFP4 weights are packed per expert, part (64 intermediate channels, the last part of a rank
// whose channels are no multiple of 64 holding 32) and K step or row tile, each followed by its
// block scales in the 128x4 order the block-scaled tensor cores read.
//
// Both modules are compiled once per rank shape of the layer's tensor split
// (`layers::ops::DeltaShape`); the build defines its constants for every unit (`chain_build.py`,
// `pack_build.py`):
//
//   GDN_RANKS            the ranks the layer is split over, which its two all-reduces meet
//   GDN_KEY_HEADS        the key heads of 128 a rank holds (16 / ranks)
//   GDN_VALUE_HEADS      the value heads of 128 a rank holds (48 / ranks)
//   GDN_EXPERT_COLUMNS   the intermediate columns of every routed expert, and of the shared
//                        expert, a rank holds (640 / ranks)
//
//   ranks   key heads   value heads   columns   expert parts
//   4       4           12            160       64, 64, 32
//   8       2           6             80        64, 32 (16 of them zero)

#pragma once

#include <cstdint>

namespace gdn {

#if !defined(GDN_RANKS) || !defined(GDN_KEY_HEADS) || !defined(GDN_VALUE_HEADS) || !defined(GDN_EXPERT_COLUMNS)
#error "the layer's modules are compiled for one rank shape: GDN_RANKS, GDN_KEY_HEADS, GDN_VALUE_HEADS, GDN_EXPERT_COLUMNS"
#endif

// The layer's shape on one rank: four residual streams of 2560, a low-rank stream gate of 320
// (replicated on every rank), KH key heads and VH value heads of 128, a convolution of width 4,
// 512 experts of which 10 are routed a token, each rank holding ED of every expert's
// intermediate channels and ED of the shared expert's.
constexpr int RANKS = GDN_RANKS;
constexpr int HIDDEN = 2560, HC = 4, HC_RANK = 320, DOWN_ROWS = 324;
constexpr int KH = GDN_KEY_HEADS, VH = GDN_VALUE_HEADS, HD = 128;
// The convolution's channels (q and k of the key heads, v of the value heads), the gate's, the
// in-projection's q, k, v and z rows and its rows with b and a of each value head after them.
constexpr int CONV_DIM = (2 * KH + VH) * HD, Z_DIM = VH * HD, QKVZ = CONV_DIM + Z_DIM, INPROJ_ROWS = QKVZ + 2 * VH;
// The value heads that read one key head (the heads' grouping), and the in-projection's 128-row
// groups where q, k, v, z and the b and a rows begin: rows are [q | k | v | z | b | a].
constexpr int GQA = VH / KH;
constexpr int G_Q = 0, G_K = KH, G_V = 2 * KH, G_Z = 2 * KH + VH, G_BA = QKVZ / HD;
constexpr int CONV_WIDTH = 4, WINDOW_ROWS = CONV_WIDTH - 1;
constexpr int NE = 512, TOPK = 10, ED = GDN_EXPERT_COLUMNS, ROUTER_ROWS = NE + 2 * ED + 1;
// The router's 128-row groups (router logits, the shared expert's gate and up rows, its gate).
constexpr int ROUTER_GROUPS = (ROUTER_ROWS + 127) / 128;
// The most tokens one step holds, and the most positions one request advances in a step (the
// token sampled last and up to three drafts).
constexpr int T_MAX = 256, SPAN_MAX = 4;

// The routed experts' parts: NFULL of 64 intermediate channels, then, when a rank's channels are
// no multiple of 64, one of 32 whose channels past ED are zero (their gate and up rows, their
// down columns and every block scale of them, so silu(0) * 0 adds nothing); TAIL_Q of the tail's
// two 16-channel blocks hold channels.
constexpr int NFULL = ED / 64, TAIL = ED % 64, NPART = NFULL + (TAIL ? 1 : 0), TAIL_Q = TAIL / 16;
// Bytes of one expert's packed GEMM1 (gate and up: per K step of 64) and GEMM2 (down: per
// 128-row tile) weights of part j, the same for both: a full part's 2 columns of 16 row groups,
// the tail's 1 of 16 (GEMM2) or 2 of 8 (GEMM1), and their 512-byte block-scale chunk; see
// `pack.cu`.
__host__ __device__ constexpr int PB(int j) { return j < NFULL ? 4608 : 2560; }
constexpr int W13_E = 40 * (NFULL * 4608 + (TAIL ? 2560 : 0)), W2_E = 20 * (NFULL * 4608 + (TAIL ? 2560 : 0));
// Part j's offset in an expert's bytes: only the last part (j < NPART <= 3) may be the tail, so every part before j
// is a full one.
__host__ __device__ constexpr int W13_OFF(int j) { return j == 0 ? 0 : j == 1 ? 40 * 4608 : 2 * 40 * 4608; }
__host__ __device__ constexpr int W2_OFF(int j) { return j == 0 ? 0 : j == 1 ? 20 * 4608 : 2 * 20 * 4608; }

static_assert(RANKS >= 2 && RANKS <= 32, "the all-reduces track the ranks' slots in one 32-bit mask");
static_assert(KH >= 1 && VH % KH == 0, "whole groups of value heads over each key head");
static_assert(2 * VH <= 128, "the b and a rows of the value heads share one 128-row group");
static_assert(ED % 16 == 0 && ED / 8 <= 32, "whole NVFP4 blocks; the fused shared expert gives a lane 8 channels");
static_assert(TAIL == 0 || TAIL <= 32, "a part of 32 channels holds the channels past the whole parts of 64");
static_assert(NPART >= 1 && NPART <= 3, "parts j and j + 2 share one pair of GEMM1 accumulators in tensor memory");
static_assert(ROUTER_GROUPS <= 8, "a warp of the routing kernel reduces each 128-row group");

// Row groups of tile `m` of `rows` rows cut into tiles of `tile` rows.
__host__ __device__ constexpr int tile_groups(int rows, int tile, int m) {
  return ((rows - tile * m < tile ? rows - tile * m : tile) + 7) / 8;
}
// Bytes of a packed BF16 matrix (tile-major and step-major hold the same bytes).
__host__ __device__ constexpr uint64_t packed_bytes(int rows, int k, int tile) {
  uint64_t groups = 0;
  for (int m = 0; m * tile < rows; m++) groups += tile_groups(rows, tile, m);
  return groups * 256 * (uint64_t)(k / 16);
}

// The regions of the packed buffer, byte offsets. Index 0 of a pair is the token mixer's
// hyper-connection (`attn`), 1 the routed block's (`mlp`).
struct WeightLayout {
  uint64_t down_k[2];  // stream gate down projection (+ combine logits rows), [324, 10240], step-major
  uint64_t down_t[2];  // the same, tile-major
  uint64_t up[2];      // stream gate up projection, rows reordered (see `pack.cu`), [10240, 320], 128-row tiles
  uint64_t up160[2];   // the same in 160-row tiles
  uint64_t norm[2];    // 1 + the per-stream norm gain, [4][2560] f32
  uint64_t inproj;     // in-projection q, k, v ‖ z ‖ b ‖ a, [INPROJ_ROWS, 2560], tile-major
  uint64_t outproj;    // out projection, [2560, Z_DIM], tile-major
  uint64_t router;     // router ‖ shared gate ‖ shared up ‖ shared-expert gate, [ROUTER_ROWS, 2560], tile-major
  uint64_t router_cc;  // the same rows as [80 K blocks][4 K columns][ROUTER_ROWS][8] bf16
  uint64_t shdown;     // shared expert's down projection, [2560, ED], tile-major
  uint64_t shrows;     // the same, row-major bf16
  uint64_t conv;       // convolution taps, [CONV_DIM][4] f32
  uint64_t a;          // exp(A_log), [VH] f32
  uint64_t dt_bias;    // [VH] f32
  uint64_t gnorm;      // gated norm gain, [128] f32
  uint64_t scales;     // activation scales of the experts' two products, [2] f32
  uint64_t alpha1;     // per expert the GEMM1 output scales of its gate and up rows, [512][2] f32
  uint64_t alpha2;     // per expert the GEMM2 output scale, [512] f32
  uint64_t w13;        // routed experts' gate and up, NVFP4, W13_E bytes an expert
  uint64_t w2;         // routed experts' down, NVFP4, W2_E bytes an expert
  uint64_t total;
};

constexpr WeightLayout make_weight_layout() {
  WeightLayout L{};
  uint64_t at = 0;
  auto take = [&](uint64_t bytes) constexpr {
    const uint64_t r = at;
    at += (bytes + 255) / 256 * 256;
    return r;
  };
  for (int i = 0; i < 2; i++) {
    L.down_k[i] = take(packed_bytes(DOWN_ROWS, HC * HIDDEN, 128));
    L.down_t[i] = take(packed_bytes(DOWN_ROWS, HC * HIDDEN, 128));
    L.up[i] = take(packed_bytes(HC * HIDDEN, HC_RANK, 128));
    L.up160[i] = take(packed_bytes(HC * HIDDEN, HC_RANK, 160));
    L.norm[i] = take(HC * HIDDEN * 4);
  }
  L.inproj = take(packed_bytes(INPROJ_ROWS, HIDDEN, 128));
  L.outproj = take(packed_bytes(HIDDEN, Z_DIM, 128));
  L.router = take(packed_bytes(ROUTER_ROWS, HIDDEN, 128));
  L.router_cc = take((uint64_t)ROUTER_ROWS * HIDDEN * 2);
  L.shdown = take(packed_bytes(HIDDEN, ED, 128));
  L.shrows = take((uint64_t)HIDDEN * ED * 2);
  L.conv = take(CONV_DIM * CONV_WIDTH * 4);
  L.a = take(VH * 4);
  L.dt_bias = take(VH * 4);
  L.gnorm = take(HD * 4);
  L.scales = take(2 * 4);
  L.alpha1 = take(NE * 2 * 4);
  L.alpha2 = take(NE * 4);
  L.w13 = take((uint64_t)NE * W13_E);
  L.w2 = take((uint64_t)NE * W2_E);
  L.total = at;
  return L;
}
constexpr WeightLayout kW = make_weight_layout();
// The bytes the package allocates for each shape it builds (`src/gdn.rs`'s `Layout::of`).
static_assert(RANKS != 4 || kW.total == 454136064, "sync Layout::of in gdn.rs (and test_fused_gdn_layer_kernel.py)");
static_assert(RANKS != 8 || kW.total == 295641344, "sync Layout::of in gdn.rs");

}  // namespace gdn
