// SPDX-License-Identifier: Apache-2.0
//
// The choice of a BF16 MoE step's routes over 256 experts, 8 routes a token with renormalized
// weights, as the device functions its routers share, so every router that holds a token's scores
// chooses its routes with the same instructions and writes them bit for bit alike:
//
// - `select_top8_bf16`: one warp chooses one token's 8 experts and their weights (the arithmetic
//   of `topk_softmax`'s BF16 path, layers::ops::TopkSoftmax);
// - `write_token_routes`: the chosen routes of one token as `topk_softmax` writes them (each
//   route's weight and slot) and the live routes' expert load.
//
// `topk_sort.cu` runs the selection in its 8-CTA cluster before sorting the routes; a model's
// normalization kernel that holds each token's scores in one CTA runs the selection and the
// token's writes in that CTA (layers::ops::RoutedExperts then sorts them on the rank).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>

namespace hlse_route {

constexpr int kExperts = 256;
constexpr int kTop = 8;
constexpr unsigned kAll = 0xffffffffu;

// Maps raw BF16 bits to an order-preserving unsigned 16-bit key (canonicalizing `-0.0` to `+0.0`
// and mapping NaN to `0`, below `-inf`) for a single-instruction `redux.sync.max.u32` argmax.
__device__ __forceinline__ uint16_t bf16_to_ordered_u16(uint16_t raw) {
  if ((raw & 0x7fffu) > 0x7f80u) return 0u;
  if (raw == 0x8000u) raw = 0x0000u;
  return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw ^ 0x8000u);
}

__device__ __forceinline__ float ordered_u16_to_f32(uint16_t ord) {
  const uint16_t raw =
      (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u) : static_cast<uint16_t>(~ord);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

// One warp chooses one token's top 8 of its 256 BF16 router scores and their renormalized softmax
// weights. Every lane of the warp calls it with `raw`, the raw BF16 bits of scores
// `8 · lane .. 8 · lane + 7`; lane `j < 8` gets pick `j` (descending, equal scores in ascending
// expert order): its `expert` (`INT_MAX` where the row names none, a NaN row) and its `weight`.
//
// Each score packs `(ordered_bf16 << 16) | (0xffff - expert)` into one `uint32_t`, so a pick is
// one `redux.sync.max.u32` and ties break by ascending expert. With renormalization the softmax's
// normalizer cancels: the weights are `expf(s - s_max)` of the picks over their sum, the sum the
// xor butterfly over the 8 pick lanes and floored at `FLT_EPSILON`, in exact IEEE FP32 (`expf`
// and the division without fast math), as `topk_softmax.cu` computes them.
__device__ __forceinline__ void select_top8_bf16(
    uint4 raw, int32_t lane, int32_t& expert, float& weight) {
  // Score `8 · lane + it` is halfword `it % 2` (low first) of word `it / 2`.
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  const int32_t base = lane * 8;
  uint32_t packed[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const uint16_t ord = bf16_to_ordered_u16(
        static_cast<uint16_t>(words[it >> 1] >> ((it & 1) * 16)));
    packed[it] = (ord == 0u)
                     ? 0u
                     : ((static_cast<uint32_t>(ord) << 16) |
                        static_cast<uint32_t>(0xffffu - static_cast<uint32_t>(base + it)));
  }

  float top_max = -INFINITY;
  float my_raw = 0.0f;
  int32_t my_expert = INT_MAX;

#pragma unroll
  for (int j = 0; j < kTop; ++j) {
    const uint32_t b0 = packed[0] > packed[1] ? packed[0] : packed[1];
    const uint32_t b1 = packed[2] > packed[3] ? packed[2] : packed[3];
    const uint32_t b2 = packed[4] > packed[5] ? packed[4] : packed[5];
    const uint32_t b3 = packed[6] > packed[7] ? packed[6] : packed[7];
    const uint32_t b01 = b0 > b1 ? b0 : b1;
    const uint32_t b23 = b2 > b3 ? b2 : b3;
    const uint32_t local_best = b01 > b23 ? b01 : b23;

    uint32_t winner = local_best;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(winner) : "r"(local_best));
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const uint32_t other = __shfl_xor_sync(kAll, winner, offset);
      winner = other > winner ? other : winner;
    }
#endif
    float pick_val = -INFINITY;
    int32_t pick_expert = INT_MAX;
    if (winner != 0u) {
      pick_val = ordered_u16_to_f32(static_cast<uint16_t>(winner >> 16));
      pick_expert = static_cast<int32_t>(0xffffu - (winner & 0xffffu));
      // A nonzero key names its expert in its low half, so at most one of the warp's keys is the
      // winner: taking every equal key takes exactly it, with static indices that keep `packed`
      // in registers.
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        packed[it] = (packed[it] == winner) ? 0u : packed[it];
      }
    }
    if (j == 0) {
      top_max = pick_val;
    }
    if (lane == j) {
      my_raw = pick_val;
      my_expert = pick_expert;
    }
  }

  const bool max_finite = isfinite(top_max);
  float my_val = 0.0f;
  if (lane < kTop) {
    const bool pick_valid = max_finite && (my_expert < kExperts) && isfinite(my_raw);
    my_val = pick_valid ? expf(my_raw - top_max) : -1.0f;
  }
  float sum = (lane < kTop) ? my_val : 0.0f;
#pragma unroll
  for (int offset = kTop / 2; offset > 0; offset >>= 1) {
    sum += __shfl_xor_sync(kAll, sum, offset);
  }

  const float total = sum < FLT_EPSILON ? FLT_EPSILON : sum;
  expert = my_expert;
  weight = (lane < kTop) ? my_val / total : 0.0f;
}

// The count of a step's leading rows that hold a token: `live[0]` clamped to `0 ..= tokens`, every
// row where `live` is null.
__device__ __forceinline__ int32_t live_rows(const int32_t* live, int32_t tokens) {
  int32_t rows = (live != nullptr) ? live[0] : tokens;
  if (rows < 0) rows = 0;
  if (rows > tokens) rows = tokens;
  return rows;
}

// Whether a pick names an expert (a NaN row's picks name none, `INT_MAX`).
__device__ __forceinline__ bool named(int32_t expert) {
  return expert >= 0 && expert < kExperts;
}

// A pick's slot: `map`'s entry for a named expert, the expert itself without a map or for an
// unnamed pick. `map` is read with an ordinary coherent load (after a PDL caller's wait).
__device__ __forceinline__ int32_t slot_of(int32_t expert, const int32_t* map) {
  return (map != nullptr && named(expert)) ? map[expert] : expert;
}

// A slot's held expert (`slot − local_offset` within `0 .. local_experts`), `-1` for a slot
// another rank holds.
__device__ __forceinline__ int32_t held_of(int32_t slot, int32_t local_experts, int32_t local_offset) {
  const int32_t loc = slot - local_offset;
  return (loc >= 0 && loc < local_experts) ? loc : -1;
}

// Writes route `lane` (`lane < 8`) of token `row`, the pick `select_top8_bf16` gave the lane, as
// `topk_softmax` writes it: `weights[row · 8 + lane]`, the route's weight, and
// `ids[row · 8 + lane]`, the pick's slot (`slot_of`); and, with an expert `load`, one more route
// of the named expert for a row below `live_rows`, the expert's own id counted, before the map.
//
// `map` and the outputs are read and written with ordinary coherent accesses: a caller launched
// with PDL reads and writes them after its `griddepcontrol.wait`.
__device__ __forceinline__ void write_token_routes(
    int32_t row,
    int32_t lane,
    int32_t expert,
    float weight,
    int32_t live_rows,
    const int32_t* map,
    unsigned long long* load,
    float* weights,
    int32_t* ids) {
  if (lane >= kTop) {
    return;
  }
  const int64_t route = static_cast<int64_t>(row) * kTop + lane;
  weights[route] = weight;
  ids[route] = slot_of(expert, map);
  if (row < live_rows && load != nullptr && named(expert)) {
    atomicAdd(load + expert, 1ull);
  }
}

}  // namespace hlse_route
