// SPDX-License-Identifier: Apache-2.0
//
// The packed weights of one gated delta + routed experts layer on one rank of a four-way tensor
// split: one byte buffer, the regions below at fixed offsets, written once at the model's open by
// the pack module (`pack.cu`) from the rank's checkpoint shards and read by the layer's kernels
// (`chain.cu`, `persistent.cu`).
//
// BF16 matrices are packed into the tensor cores' K-major operand layout without swizzle: a matrix
// W[R, K] is cut into tiles of `tile` rows; a tile's K step (16 elements) is two 16-byte columns,
// each the tile's row groups of 8 rows x 16 bytes; the last tile keeps only the row groups it
// needs. Tile-major stores a tile's K steps contiguously ([tile][K step][tile bytes]); step-major
// stores one K step of every tile contiguously ([K step][tile][tile bytes]). The routed experts'
// NVFP4 weights are packed per expert, part (64 intermediate channels) and K step or row tile, each
// followed by its block scales in the 128x4 order the block-scaled tensor cores read.

#pragma once

#include <cstdint>

namespace gdn {

// The layer's shape on one rank (`TASK.md` of the challenge the kernels were written for): four
// residual streams of 2560, a low-rank stream gate of 320, 4 of 16 key heads and 12 of 48 value
// heads of 128, a convolution of width 4, 512 experts of which 10 are routed a token, each rank
// holding 160 of every expert's 640 intermediate channels and of the shared expert's 640.
constexpr int HIDDEN = 2560, HC = 4, HC_RANK = 320, DOWN_ROWS = 324;
constexpr int KH = 4, VH = 12, HD = 128, CONV_DIM = 2560, Z_DIM = 1536, QKVZ = 4096, INPROJ_ROWS = 4120;
constexpr int CONV_WIDTH = 4, WINDOW_ROWS = CONV_WIDTH - 1;
constexpr int NE = 512, TOPK = 10, ED = 160, ROUTER_ROWS = 833;
// The most tokens one step holds, and the most positions one request advances in a step (the
// token sampled last and up to three drafts).
constexpr int T_MAX = 256, SPAN_MAX = 4;

// Bytes of one expert's packed GEMM1 (gate and up) and GEMM2 (down) weights; see `pack.cu`.
__host__ __device__ constexpr int PB(int j) { return j < 2 ? 4608 : 2560; }
constexpr int W13_E = 40 * (4608 + 4608 + 2560), W2_E = 20 * (4608 + 4608 + 2560);
__host__ __device__ constexpr int W13_OFF(int j) { return j == 0 ? 0 : j == 1 ? 40 * 4608 : 80 * 4608; }
__host__ __device__ constexpr int W2_OFF(int j) { return j == 0 ? 0 : j == 1 ? 20 * 4608 : 40 * 4608; }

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
  uint64_t inproj;     // in-projection q, k, v ‖ z ‖ b ‖ a, [4120, 2560], tile-major
  uint64_t outproj;    // out projection, [2560, 1536], tile-major
  uint64_t router;     // router ‖ shared gate ‖ shared up ‖ shared-expert gate, [833, 2560], tile-major
  uint64_t router_cc;  // the same rows as [80 K blocks][4 K columns][833 rows][8] bf16
  uint64_t shdown;     // shared expert's down projection, [2560, 160], tile-major
  uint64_t shrows;     // the same, row-major bf16
  uint64_t conv;       // convolution taps, [2560][4] f32
  uint64_t a;          // exp(A_log), [12] f32
  uint64_t dt_bias;    // [12] f32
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

}  // namespace gdn
