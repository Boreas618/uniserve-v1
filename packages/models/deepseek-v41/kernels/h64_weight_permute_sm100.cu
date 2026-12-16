// SPDX-License-Identifier: Apache-2.0
//
// Load-time (`Model::open`) 0-ULP lossless weight and E8M0 scale permutations for unsharded
// 64-head DeepSeek-V4.1 attention (`heads = 64, head_dim = 512, groups = 8`):
//
// 1. `permute_h64_wq_b_sm100`:
//    Permutes `wq_b` rows from `[64_h, 16_blk32, 32_d, K]` -> `[16_blk32, 64_h, 32_d, K]` and its
//    32x32 E8M0 scales `[64_h, 16_blk32, K/32]` -> `[16_blk32, 64_h, K/32]` so every `wq_b`
//    projection emits `Q` directly in `[tokens, 16_blk32, 64_h, 32_bf16]` (4096 B contiguous per
//    32-dim chunk across all 64 heads for coalesced 4-warp `LDG.256` directly into TMEM).
//
// 2. `permute_h64_wo_a_sm100`:
//    Permutes `wo_a` input columns within each of the 8 head groups from
//    `[8_g, rank, 8_h, 16_blk32, 32_d]` -> `[8_g, rank, 16_blk32, 8_h, 32_d]` and its E8M0 scales
//    `[8_g, rank/32, 8_h, 16_blk32]` -> `[8_g, rank/32, 16_blk32, 8_h]` so `attend_h64_k64`
//    epilogues write quantized `O` directly in `[tokens, 8_g, 16_blk32, 8_h, 32_fp8]` with
//    coalesced 4-warp `STG.256` and zero SMEM round-trip.

#include <cstdint>

#ifdef HLSE_KERNEL_PERMUTE_H64_WQ_B
extern "C" __global__ void __launch_bounds__(256) permute_h64_wq_b_sm100(
    const uint8_t* __restrict__ raw_weight_ptr,
    const uint8_t* __restrict__ raw_scale_ptr,
    uint8_t* __restrict__ weight_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t k_dim) {
  // Grid: [total_rows / 32, 1, 1] (`1024` for standalone 32768-row `wq_b`, or `1152` for
  // 36864-row `MERGE_INDEX_Q`). Leading `1024` scale blocks (`16_blk32 * 64_h`) are interleaved;
  // any trailing `indexer.wq_b` rows (`>= 1024`) are copied verbatim.
  const int64_t dst_srow = static_cast<int64_t>(blockIdx.x);
  const int64_t src_srow =
      (dst_srow < 1024) ? (((dst_srow & 63) << 4) | (dst_srow >> 6)) : dst_srow;
  const int64_t tid = static_cast<int64_t>(threadIdx.x);

  const int64_t k_u4 = k_dim >> 4;
  const uint4* raw_w4 = reinterpret_cast<const uint4*>(raw_weight_ptr);
  uint4* dst_w4 = reinterpret_cast<uint4*>(weight_ptr);
  const int64_t total_u4 = 32 * k_u4;
  for (int64_t idx = tid; idx < total_u4; idx += 256) {
    const int64_t d = idx / k_u4;
    const int64_t c4 = idx - d * k_u4;
    const int64_t src_row = (src_srow << 5) + d;
    const int64_t dst_row = (dst_srow << 5) + d;
    dst_w4[dst_row * k_u4 + c4] = raw_w4[src_row * k_u4 + c4];
  }

  const int64_t k_scales = k_dim >> 5;
  for (int64_t ks = tid; ks < k_scales; ks += 256) {
    scale_ptr[dst_srow * k_scales + ks] = raw_scale_ptr[src_srow * k_scales + ks];
  }
}
#endif

#ifdef HLSE_KERNEL_PERMUTE_H64_WO_A
extern "C" __global__ void __launch_bounds__(256) permute_h64_wo_a_sm100(
    const uint8_t* __restrict__ raw_weight_ptr,
    const uint8_t* __restrict__ raw_scale_ptr,
    uint8_t* __restrict__ weight_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t rows) {
  // Grid: [rows, 1, 1] (`rows = 8 * o_lora_rank`); each CTA permutes one 4096-byte row
  // (`256` uint4 elements = `128` 32-byte blocks = `16_blk32 x 8_h`).
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int64_t tid = static_cast<int64_t>(threadIdx.x);
  const int64_t dst_chunk = tid >> 1;
  const int64_t half = tid & 1;
  const int64_t blk32 = dst_chunk >> 3;
  const int64_t h = dst_chunk & 7;
  const int64_t src_chunk = (h << 4) | blk32;

  const uint4* raw_w4 = reinterpret_cast<const uint4*>(raw_weight_ptr) + row * 256;
  uint4* dst_w4 = reinterpret_cast<uint4*>(weight_ptr) + row * 256;
  dst_w4[tid] = raw_w4[(src_chunk << 1) | half];

  if ((row & 31) == 0 && tid < 128) {
    const int64_t srow = row >> 5;
    const int64_t s_blk32 = tid >> 3;
    const int64_t s_h = tid & 7;
    const int64_t src_scol = (s_h << 4) | s_blk32;
    scale_ptr[srow * 128 + tid] = raw_scale_ptr[srow * 128 + src_scol];
  }
}
#endif
