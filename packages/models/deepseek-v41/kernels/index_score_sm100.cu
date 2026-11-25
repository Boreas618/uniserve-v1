// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX `tcgen05.mma.kind::mxf8f6f4.block_scale`
// 128K Indexer Suite for DeepSeek-V4.1-Flash (compiled via `evoserve_compile.cuda.cubin`).
//
// Kernels (selected via -DEVOSERVE_KERNEL_<NAME>):
//   1. `index_score_full_sm100` (Level-1 full-context 64K/128K indexer):
//      Persistent wave-exact `grid = min(requests * splits, 304)` (2 CTAs/SM), 7-warp (224 thr),
//      STAGES=4 (85 KB dyn SMEM) hardware 2D-TMA (`16U4_ALIGN16B`, `SWIZZLE_128B`,
//      `L2_EVICT_LAST`) kernel with decoupled TMA warp (`warp 4`) and dedicated scale-loader
//      warp (`warp 6`), single-instruction `tcgen05.ld.sync.aligned.32x32b.x32.b32`, tree
//      `reduce32_relu_weighted`, and streaming `st.global.cs.u32` score stores.
//   2. `index_score_cand_sm100` (Level-2 candidate-block indexer, low-BS `tokens < 48`):
//      Persistent `grid = min(tokens * splits, 608)` (4 CTAs/SM, STAGES=2, ACC_BUFS=2,
//      4 loader warps, 8-lane coalesced block/page lookup).
//   3. `index_score_cand_g4_sm100` (Level-2 4-token request-grouped candidate indexer,
//      `tokens >= 48`):
//      Persistent 9-warp (288 thr), 2 CTAs/SM (`94 KB` dyn SMEM, 256 TMEM cols, STAGES=2)
//      `M=128 x N=128 x K=128` kernel grouping up to 4 verification tokens per request and
//      deduplicating `TOPK_BLOCKS` in 4096-block slices via zero-collision `s_slot[4][4096]` +
//      4096-bit compaction bitmap `s_present[128]`. Bit-exact to per-token scoring.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef DSV41_RATIO
#define DSV41_RATIO 1
#endif
#ifndef DSV41_HEADS
#define DSV41_HEADS 32
#endif
#ifndef DSV41_INDEX
#define DSV41_INDEX 128
#endif
#ifndef DSV41_TOPK
#define DSV41_TOPK 512
#endif
#ifndef DSV41_PAGE
#define DSV41_PAGE 64
#endif
#ifndef DSV41_CBLOCK
#define DSV41_CBLOCK 8
#endif
#ifndef DSV41_TOPK_BLOCKS
#define DSV41_TOPK_BLOCKS 2048
#endif

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_FULL
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;
#endif

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr));
}

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_FULL
__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(addr), "r"(tx_bytes));
}
#endif

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      :
      : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
}

__device__ __forceinline__ uint64_t make_smem_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ uint64_t make_sf_smem_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | (1ULL << 46) | (1ULL << 16) |
         (8ULL << 32);
}

__device__ __forceinline__ void tcgen05_cp_sf(uint32_t tmem_col, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               :
               : "r"(tmem_col), "l"(desc));
}

__device__ __forceinline__ void tcgen05_mma_mxf4_f8(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %6, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
      "[%0], %1, %2, %3, [%4], [%5], p; }"
      :
      : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc));
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :
               : "r"(mbar));
}

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_FULL
// A rank-3 tile map `[pages, BOX1, dim0]` of a plane: `dim0` elements of a row, `BOX1` rows of
// a page `row_stride_bytes` apart, and `pages` pages `page_stride_bytes` apart (a field of the
// context's pages in the device arena, whose pages lie at the stride of their alignment). A load
// names coordinates `{0, 0, page}` and brings one page's `BOX1` rows.
template <uint32_t ELEM_TYPE, uint32_t BOX0, uint32_t BOX1>
__device__ __forceinline__ void init_tensormap_3d(
    uint8_t* tmap_gmem,
    uint32_t* tmap_smem,
    const void* base_ptr,
    uint32_t pages,
    uint32_t dim0,
    uint64_t row_stride_bytes,
    uint64_t page_stride_bytes) {
  const int lane = threadIdx.x & 31;
  tmap_smem[lane] = 0u;
  __syncwarp();
  uint64_t s64 = static_cast<uint64_t>(smem_u32(tmap_smem));
  if (lane == 0) {
    uint64_t gptr = reinterpret_cast<uint64_t>(base_ptr);
    uint32_t b0 = BOX0;
    uint32_t b1 = BOX1;
    uint32_t one = 1u;
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;"
                 :
                 : "l"(s64), "l"(gptr));
    asm volatile("tensormap.replace.tile.rank.shared::cta.b1024.b32 [%0], 0x2;"
                 :
                 : "l"(s64));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(s64), "r"(b0));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(s64), "r"(b1));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x2, %1;"
                 :
                 : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(s64), "r"(dim0));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(s64), "r"(b1));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x2, %1;"
                 :
                 : "l"(s64), "r"(pages));
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0], 0x0, %1;"
                 :
                 : "l"(s64), "l"(row_stride_bytes));
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0], 0x1, %1;"
                 :
                 : "l"(s64), "l"(page_stride_bytes));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x2, %1;"
                 :
                 : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%0], %1;"
                 :
                 : "l"(s64), "n"(ELEM_TYPE));
    asm volatile("tensormap.replace.tile.interleave_layout.shared::cta.b1024.b32 [%0], 0x0;"
                 :
                 : "l"(s64));
    asm volatile("tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%0], 0x3;"
                 :
                 : "l"(s64));
    asm volatile("tensormap.replace.tile.fill_mode.shared::cta.b1024.b32 [%0], 0x0;"
                 :
                 : "l"(s64));
  }
  __syncwarp();
  uint64_t gdst = reinterpret_cast<uint64_t>(tmap_gmem);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned "
      "[%0], [%1], 0x80;"
      :
      : "l"(gdst), "l"(s64)
      : "memory");
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 0x80;"
               :
               : "l"(gdst)
               : "memory");
}

__device__ __forceinline__ void tma_load_3d_hint(
    uint32_t dst_smem,
    const void* tmap,
    int c0,
    int c1,
    int c2,
    uint32_t mbar_smem,
    uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_smem), "l"(hint)
      : "memory");
}
#endif

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  uint32_t bits = __float_as_uint(v);
  return (bits >> 31) ? ~bits : (bits | 0x80000000u);
}

#if defined(EVOSERVE_KERNEL_INDEX_SCORE_FULL) || defined(EVOSERVE_KERNEL_INDEX_SCORE_CAND_G4)
__device__ __forceinline__ void st_global_cs_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ bool same_req_table_4pt(
    const int32_t* tab0, const int32_t* tabg, int32_t pos0, int32_t posg, int32_t max_tok) {
  int32_t last_pg0 = min(pos0, max_tok) / DSV41_PAGE;
  int32_t last_pgg = min(posg, max_tok) / DSV41_PAGE;
  int32_t mid_pg0 = last_pg0 >> 1;
  if (tabg[0] != tab0[0] || tabg[mid_pg0] != tab0[mid_pg0] || tabg[last_pg0] != tab0[last_pg0]) {
    return false;
  }
  if (last_pg0 > 0 && tabg[last_pg0 - 1] != tab0[last_pg0 - 1]) return false;
  if (last_pgg != last_pg0 && tabg[last_pgg] != tab0[last_pgg]) return false;
  return true;
}
#endif

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_CAND
__device__ __forceinline__ int32_t find_request(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  int32_t lo = 0, hi = requests - 1;
  while (lo < hi) {
    int32_t mid = (lo + hi + 1) >> 1;
    if (offsets[mid] <= token) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
#endif

__device__ __forceinline__ void store_k_16u4(
    uint8_t* sk, int r, uint4 k0, uint4 k1, uint4 k2, uint4 k3) {
  int sw = r & 7;
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((0 ^ sw) << 4)]) = make_uint4(k0.x, k0.y, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((1 ^ sw) << 4)]) = make_uint4(k0.z, k0.w, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((2 ^ sw) << 4)]) = make_uint4(k1.x, k1.y, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((3 ^ sw) << 4)]) = make_uint4(k1.z, k1.w, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((4 ^ sw) << 4)]) = make_uint4(k2.x, k2.y, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((5 ^ sw) << 4)]) = make_uint4(k2.z, k2.w, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((6 ^ sw) << 4)]) = make_uint4(k3.x, k3.y, 0u, 0u);
  *reinterpret_cast<uint4*>(&sk[r * 128 + ((7 ^ sw) << 4)]) = make_uint4(k3.z, k3.w, 0u, 0u);
}

__device__ __forceinline__ float reduce32_relu_weighted(const float v[32], const float* s_w) {
  float u[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = fmaxf(v[4 * i + 0], 0.0f) * s_w[4 * i + 0];
    float b = fmaxf(v[4 * i + 1], 0.0f) * s_w[4 * i + 1];
    float c = fmaxf(v[4 * i + 2], 0.0f) * s_w[4 * i + 2];
    float d = fmaxf(v[4 * i + 3], 0.0f) * s_w[4 * i + 3];
    u[i] = (a + b) + (c + d);
  }
  return ((u[0] + u[1]) + (u[2] + u[3])) + ((u[4] + u[5]) + (u[6] + u[7]));
}

}  // namespace

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_FULL
// Persistent Wave-Exact 2D-TMA Level-1 Indexer:
// Grid: [min(requests * splits, 304), 1, 1], Block: 224 threads (7 warps), 2 CTAs/SM.
// Dynamic SMEM: 86,016 B (STAGES = 4 -> 2 CTAs/SM with 256 TMEM cols).
// Warp 4 issues 4-deep hardware 2D-TMA loads (`L2_EVICT_LAST`), warp 6 independently loads
// UE8M0 scales, warp 5 issues `tcgen05` MXFP4xE4M3 MMA, and warps 0..3 drain TMEM via x32
// loads and emit streaming `st.global.cs.u32` scores.
// When `EVOSERVE_EMIT_BLKMAX` is defined, also emits 8-key block-maxima `blk_max[q, b]` via
// 3 warp-shuffle reductions and a single coalesced `uint4` store per warp for exact block-max
// superset top-k selection (`SelectTopkFullBlkmax` & `SelectCandidateBlocksBlkmax`).
#ifdef EVOSERVE_EMIT_BLKMAX
extern "C" __global__ void __launch_bounds__(224, 2) dsv41_index_score_full_blkmax_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
    uint32_t* __restrict__ blk_max_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t total_pages,
    int64_t q_offset,
    int64_t q_count,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t key_off,
    int64_t capacity,
    int64_t max_blocks,
    float scale,
    int64_t splits) {
#else
extern "C" __global__ void __launch_bounds__(224, 2) dsv41_index_score_full_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t total_pages,
    int64_t q_offset,
    int64_t q_count,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t key_off,
    int64_t capacity,
    float scale,
    int64_t splits) {
#endif
  static_assert(DSV41_HEADS == 32 && DSV41_INDEX == 128, "requires 32 heads x 128 index_dim");
  static constexpr int STAGES = 4;
  static constexpr int TMEM_COLS = 256;
  static constexpr int KEYS_PER_PAGE = DSV41_PAGE / DSV41_RATIO;
  static constexpr int PAGES_PER_SLAB = 128 / KEYS_PER_PAGE;
  static constexpr uint32_t IDESC[4] = {0x08a00280u, 0x28a00290u, 0x48a002a0u, 0x68a002b0u};

  // Dynamic SMEM: 4*16384 + 16384 + 4*512 + 512 + 512 + 128 = 85,120 B (<= 86,016 B).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_k)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw);
  uint8_t* s_q = smem_raw + STAGES * 16384;
  uint8_t (*s_sfa)[512] = reinterpret_cast<uint8_t (*)[512]>(s_q + 16384);
  uint8_t* s_sfb = reinterpret_cast<uint8_t*>(s_sfa + STAGES);
  float (*s_w)[32] = reinterpret_cast<float (*)[32]>(s_sfb + 512);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + 4);
  __shared__ __align__(128) uint32_t s_tmap_tmp[32];
  __shared__ uint32_t s_tmem_addr;
  __shared__ int32_t s_vis[4];
  __shared__ int32_t s_req_range[2];
  __shared__ int32_t s_meta[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint8_t* k_tmap_mut =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
      static_cast<size_t>(blockIdx.x) * 128;

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(
        src_plane_ptr + static_cast<int64_t>(DSV41_RATIO - 1) * width + key_off);
    init_tensormap_3d<0xe, 128, KEYS_PER_PAGE>(
        k_tmap_mut,
        s_tmap_tmp,
        k_base,
        static_cast<uint32_t>(total_pages),
        128u,
        static_cast<uint64_t>(width * 2 * DSV41_RATIO),
        static_cast<uint64_t>(page_stride * 2));
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr;
  const uint8_t* k_tmap = k_tmap_mut;
  const bool per_token_rows = (requests == tokens);
  const int num_groups =
      per_token_rows ? static_cast<int>((requests + 3) >> 2) : static_cast<int>(requests);
  const int total_work = num_groups * static_cast<int>(splits);

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int grp = work % num_groups;
    const int split = work / num_groups;

    if (tid == 0) {
      int32_t q_lo = static_cast<int32_t>(q_offset);
      int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), static_cast<int32_t>(tokens));
      int32_t req_start = per_token_rows ? (grp * 4) : offsets_ptr[grp];
      int32_t req_end = per_token_rows
                            ? min(grp * 4 + 4, static_cast<int32_t>(tokens))
                            : ((grp + 1 < static_cast<int>(requests))
                                   ? offsets_ptr[grp + 1]
                                   : static_cast<int32_t>(tokens));
      s_req_range[0] = max(req_start, q_lo);
      s_req_range[1] = min(req_end, q_hi);
    }
    __syncthreads();
    const int32_t req_r_lo = s_req_range[0];
    const int32_t req_r_hi = s_req_range[1];

    for (int32_t t0 = req_r_lo; t0 < req_r_hi;) {
      if (tid == 0) {
        int32_t rem = min(4, req_r_hi - t0);
        int32_t g_cnt = 1;
        int32_t slot0 = slots_ptr[t0];
        int32_t pos0 = positions_ptr[t0];
        if (!per_token_rows) {
          g_cnt = rem;
        } else if (slot0 >= 0 && pos0 >= 0) {
          const int32_t* tab0 = tables_ptr + static_cast<int64_t>(t0) * pitch;
          int32_t max_tok = static_cast<int32_t>(capacity * DSV41_RATIO) - 1;
          for (int g = 1; g < rem; ++g) {
            int32_t tg = t0 + g;
            int32_t slotg = slots_ptr[tg];
            int32_t posg = positions_ptr[tg];
            if (slotg < 0 || posg < 0) {
              g_cnt = g + 1;
              continue;
            }
            if (posg != pos0 + g) break;
            if (!same_req_table_4pt(
                    tab0, tables_ptr + static_cast<int64_t>(tg) * pitch, pos0, posg, max_tok)) {
              break;
            }
            g_cnt = g + 1;
          }
        }
        int32_t max_vis = 0;
        for (int g = 0; g < 4; ++g) {
          int32_t v = 0;
          if (g < g_cnt) {
            int32_t tok = t0 + g;
            int32_t sl = slots_ptr[tok];
            int32_t ps = positions_ptr[tok];
            if (sl >= 0 && ps >= 0) {
              v = min((ps + 1) / DSV41_RATIO, static_cast<int32_t>(capacity));
            }
          }
          s_vis[g] = v;
          max_vis = max(max_vis, v);
        }
        int32_t s_start = 0, s_end = 0;
        if (max_vis > DSV41_TOPK) {
          int32_t per =
              (((max_vis + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits) + 127) /
               128) *
              128;
          s_start = split * per;
          s_end = min(s_start + per, max_vis);
        }
        s_meta[0] = t0;
        s_meta[1] = g_cnt;
        s_meta[2] = s_start;
        s_meta[3] = s_end;
      }
      if (tid == 32) {
        for (int s = 0; s < STAGES; ++s) {
          mbar_init(smem_u32(&s_mbars[s]), 2);
          mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
        }
        mbar_init(smem_u32(&s_mbars[2 * STAGES + 0]), 1);
        mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 4);
        asm volatile("fence.mbarrier_init.release.cluster;");
      }
      __syncthreads();

      const int32_t g_cnt = s_meta[1];
      const int32_t s_start = s_meta[2];
      const int32_t s_end = s_meta[3];
      if (s_start >= s_end || g_cnt == 0) {
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }
      const int32_t* req_table = tables_ptr + static_cast<int64_t>(per_token_rows ? t0 : grp) * pitch;

      for (int idx = tid; idx < 128 * 8; idx += 224) {
        int r = idx >> 3;
        int c16 = idx & 7;
        int g = r >> 5;
        int h = r & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
          v = *reinterpret_cast<const uint4*>(
              q_codes_ptr + (static_cast<int64_t>(t0 + g) * 32 + h) * 128 + c16 * 16);
        }
        *reinterpret_cast<uint4*>(&s_q[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
      }
      if (tid < 32) {
        uint4 sv;
        sv.x = (0 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 0) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.y = (1 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 1) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.z = (2 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 2) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.w = (3 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 3) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb)[tid] = sv;
      }
      if (tid < 128) {
        int g = tid >> 5;
        int h = tid & 31;
        float wf = 0.0f;
        if (g < g_cnt) {
          float raw = __bfloat162float(w_ptr[static_cast<int64_t>(t0 + g) * 32 + h]) * scale;
          wf = __bfloat162float(__float2bfloat16(raw));
        }
        s_w[g][h] = wf;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      uint32_t full_bar[STAGES];
      uint32_t empty_bar[STAGES];
#pragma unroll
      for (int s = 0; s < STAGES; ++s) {
        full_bar[s] = smem_u32(&s_mbars[s]);
        empty_bar[s] = smem_u32(&s_mbars[STAGES + s]);
      }
      uint32_t acc_full_bar = smem_u32(&s_mbars[2 * STAGES + 0]);
      uint32_t acc_empty_bar = smem_u32(&s_mbars[2 * STAGES + 1]);
      const int n_blocks = (s_end - s_start + 127) >> 7;
      const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
      // A plane's rows of a page lie `row_bytes` apart and its pages `page_bytes` apart: a
      // field of the context's pages in the device arena, whose pages hold every plane of a block.
      const int64_t row_bytes = width * 2;
      const int64_t page_bytes = page_stride * 2;
      const int64_t sc_off = key_off * 2 + 64;

      if (warp == 4) {
        int stage = 0;
        uint32_t empty_phase = 1;
        for (int bi = 0; bi < n_blocks; ++bi) {
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(empty_bar[stage], empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          if (base_at + 128 <= s_end) {
            if (lane == 0) {
              int32_t pg_base = base_at / KEYS_PER_PAGE;
              uint32_t dst = smem_u32(s_k[stage]);
              mbar_expect_tx(full_bar[stage], 8192u);
#pragma unroll
              for (int p = 0; p < PAGES_PER_SLAB; ++p) {
                int32_t pg = __ldg(req_table + pg_base + p);
                tma_load_3d_hint(
                    dst + static_cast<uint32_t>(p) * (16384u / PAGES_PER_SLAB),
                    k_tmap,
                    0,
                    0,
                    pg,
                    full_bar[stage],
                    L2_EVICT_LAST);
              }
            }
          } else {
            for (int q = 0; q < 4; ++q) {
              int r0 = q * 32 + lane;
              int32_t at0 = base_at + r0;
              uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, a2 = a0, a3 = a0;
              if (at0 < s_end) {
                int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
                int64_t held =
                    static_cast<int64_t>(__ldg(req_table + (pk / DSV41_PAGE))) * page_stride +
                    static_cast<int64_t>(pk % DSV41_PAGE) * width;
                const uint4* k4 =
                    reinterpret_cast<const uint4*>(plane_u8 + held * 2 + key_off * 2);
                a0 = __ldg(k4 + 0);
                a1 = __ldg(k4 + 1);
                a2 = __ldg(k4 + 2);
                a3 = __ldg(k4 + 3);
              }
              store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(full_bar[stage]);
          }
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        }
      } else if (warp == 6) {
        int stage = 0;
        uint32_t empty_phase = 1;
        for (int bi = 0; bi < n_blocks; ++bi) {
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(empty_bar[stage], empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          uint4 sc4;
          if (base_at + 128 <= s_end) {
            int32_t pg_base = base_at / KEYS_PER_PAGE;
            if constexpr (DSV41_RATIO == 1) {
              // Each page's first row, in bytes of the plane: rows of a page lie `row_bytes`
              // apart, pages `page_bytes`.
              int64_t p0 = static_cast<int64_t>(__ldg(req_table + pg_base + 0)) * page_bytes;
              int64_t p1 = static_cast<int64_t>(__ldg(req_table + pg_base + 1)) * page_bytes;
              sc4.x = __ldg(
                  reinterpret_cast<const uint32_t*>(plane_u8 + p0 + lane * row_bytes + sc_off));
              sc4.y = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p0 + (32 + lane) * row_bytes + sc_off));
              sc4.z = __ldg(
                  reinterpret_cast<const uint32_t*>(plane_u8 + p1 + lane * row_bytes + sc_off));
              sc4.w = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p1 + (32 + lane) * row_bytes + sc_off));
            } else {
              // Each page's second row (its first group's last), in bytes of the plane.
              int64_t p0 =
                  static_cast<int64_t>(__ldg(req_table + pg_base + 0)) * page_bytes + row_bytes;
              int64_t p1 =
                  static_cast<int64_t>(__ldg(req_table + pg_base + 1)) * page_bytes + row_bytes;
              int64_t p2 =
                  static_cast<int64_t>(__ldg(req_table + pg_base + 2)) * page_bytes + row_bytes;
              int64_t p3 =
                  static_cast<int64_t>(__ldg(req_table + pg_base + 3)) * page_bytes + row_bytes;
              sc4.x = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p0 + lane * 2 * row_bytes + sc_off));
              sc4.y = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p1 + lane * 2 * row_bytes + sc_off));
              sc4.z = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p2 + lane * 2 * row_bytes + sc_off));
              sc4.w = __ldg(reinterpret_cast<const uint32_t*>(
                  plane_u8 + p3 + lane * 2 * row_bytes + sc_off));
            }
          } else {
            uint32_t sc_a[4] = {0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu};
            for (int q = 0; q < 4; ++q) {
              int32_t at0 = base_at + q * 32 + lane;
              if (at0 < s_end) {
                int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
                int64_t held =
                    static_cast<int64_t>(__ldg(req_table + (pk / DSV41_PAGE))) * page_stride +
                    static_cast<int64_t>(pk % DSV41_PAGE) * width;
                sc_a[q] =
                    __ldg(reinterpret_cast<const uint32_t*>(plane_u8 + held * 2 + sc_off));
              }
            }
            sc4 = make_uint4(sc_a[0], sc_a[1], sc_a[2], sc_a[3]);
          }
          reinterpret_cast<uint4*>(s_sfa[stage])[lane] = sc4;
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(full_bar[stage]);
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        }
      } else if (warp == 5) {
        if (elect_one()) {
          tcgen05_fence_after_sync();
          const uint32_t tmem_sfb = tmem_base + 128u + static_cast<uint32_t>(STAGES) * 4u;
          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(smem_u32(s_sfb)));
          uint64_t db = make_smem_desc_sw128(smem_u32(s_q));
          int stage = 0;
          uint32_t full_phase = 0;
          uint32_t acc_empty_phase = 0;
          for (int bi = 0; bi < n_blocks; ++bi) {
            mbar_wait(full_bar[stage], full_phase);
            if (bi > 0) {
              mbar_wait(acc_empty_bar, acc_empty_phase);
              acc_empty_phase ^= 1u;
            }
            tcgen05_fence_after_sync();
            uint32_t tmem_sfa = tmem_base + 128u + static_cast<uint32_t>(stage) * 4u;
            tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
            uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
            tcgen05_mma_mxf4_f8(tmem_base, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
            tcgen05_mma_mxf4_f8(tmem_base, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_base, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_base, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
            tcgen05_commit(empty_bar[stage]);
            tcgen05_commit(acc_full_bar);
            if (++stage == STAGES) {
              stage = 0;
              full_phase ^= 1u;
            }
          }
        }
      } else {
        const int32_t vis0 = s_vis[0];
        const int32_t vis1 = s_vis[1];
        const int32_t vis2 = s_vis[2];
        const int32_t vis3 = s_vis[3];
        const int64_t local_t0 = static_cast<int64_t>(t0) - q_offset;
        uint32_t* out0 = scores_ptr + (local_t0 + 0) * capacity;
        uint32_t* out1 = scores_ptr + (local_t0 + 1) * capacity;
        uint32_t* out2 = scores_ptr + (local_t0 + 2) * capacity;
        uint32_t* out3 = scores_ptr + (local_t0 + 3) * capacity;
#ifdef EVOSERVE_EMIT_BLKMAX
        uint32_t* bm0 = blk_max_ptr + (local_t0 + 0) * max_blocks;
        uint32_t* bm1 = blk_max_ptr + (local_t0 + 1) * max_blocks;
        uint32_t* bm2 = blk_max_ptr + (local_t0 + 2) * max_blocks;
        uint32_t* bm3 = blk_max_ptr + (local_t0 + 3) * max_blocks;
#endif
        const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
        uint32_t acc_full_phase = 0;

        for (int bi = 0; bi < n_blocks; ++bi) {
          mbar_wait(acc_full_bar, acc_full_phase);
          acc_full_phase ^= 1u;
          tcgen05_fence_after_sync();
          int32_t at = s_start + bi * 128 + warp * 32 + lane;
          float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            if (g >= g_cnt) break;
            uint32_t taddr = (tmem_base + static_cast<uint32_t>(g) * 32u) | my_row_tmem;
            float v[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                "tcgen05.wait::ld.sync.aligned;\n"
                : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                  "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                  "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]),
                  "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                  "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]),
                  "=f"(v[30]), "=f"(v[31])
                : "r"(taddr));
            if (g == g_cnt - 1) {
              tcgen05_fence_before_sync();
              __syncwarp();
              if (lane == 0) mbar_arrive(acc_empty_bar);
            }
            sums[g] = reduce32_relu_weighted(v, s_w[g]);
          }
#ifdef EVOSERVE_EMIT_BLKMAX
          const bool in_range = (at < s_end);
          const int32_t blk0 = (s_start + bi * 128 + warp * 32) >> 3;
          const bool can_vec4 = ((max_blocks & 3) == 0) && (blk0 + 4 <= max_blocks);
          auto emit_tok = [&](int g, int32_t vis, uint32_t* outp, uint32_t* bmp) {
            if (g_cnt <= g || vis <= DSV41_TOPK) return;
            bool ok = in_range && (at < vis);
            uint32_t u = ok ? float_to_ordered_u32(sums[g]) : 0u;
            if (ok) st_global_cs_u32(outp + at, u);
            uint32_t bm = u;
            bm = max(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1, 8));
            bm = max(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2, 8));
            bm = max(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4, 8));
            uint32_t m0 = __shfl_sync(0xFFFFFFFFu, bm, 0);
            uint32_t m1 = __shfl_sync(0xFFFFFFFFu, bm, 8);
            uint32_t m2 = __shfl_sync(0xFFFFFFFFu, bm, 16);
            uint32_t m3 = __shfl_sync(0xFFFFFFFFu, bm, 24);
            if (lane == 0 && blk0 < (vis >> 3)) {
              if (can_vec4) {
                *reinterpret_cast<uint4*>(bmp + blk0) = make_uint4(m0, m1, m2, m3);
              } else {
                if (blk0 + 0 < max_blocks) bmp[blk0 + 0] = m0;
                if (blk0 + 1 < max_blocks) bmp[blk0 + 1] = m1;
                if (blk0 + 2 < max_blocks) bmp[blk0 + 2] = m2;
                if (blk0 + 3 < max_blocks) bmp[blk0 + 3] = m3;
              }
            }
          };
          emit_tok(0, vis0, out0, bm0);
          emit_tok(1, vis1, out1, bm1);
          emit_tok(2, vis2, out2, bm2);
          emit_tok(3, vis3, out3, bm3);
#else
          if (at < s_end) {
            if (g_cnt > 0 && at < vis0 && vis0 > DSV41_TOPK) {
              st_global_cs_u32(out0 + at, float_to_ordered_u32(sums[0]));
            }
            if (g_cnt > 1 && at < vis1 && vis1 > DSV41_TOPK) {
              st_global_cs_u32(out1 + at, float_to_ordered_u32(sums[1]));
            }
            if (g_cnt > 2 && at < vis2 && vis2 > DSV41_TOPK) {
              st_global_cs_u32(out2 + at, float_to_ordered_u32(sums[2]));
            }
            if (g_cnt > 3 && at < vis3 && vis3 > DSV41_TOPK) {
              st_global_cs_u32(out3 + at, float_to_ordered_u32(sums[3]));
            }
          }
#endif
        }
      }
      __syncthreads();
      t0 += max(g_cnt, 1);
    }
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_CAND
// Level-2 candidate-block indexer (low-BS `tokens < 48`):
//   - Persistent `grid = min(tokens * splits, 608)` (TRUE 4 CTAs/SM = 608 slots).
//   - STAGES = 2 (~39 KB static SMEM), ACC_BUFS = 2 (double-buffered TMEM acc[0..1] = 64 cols),
//     4 loader warps (9 warps = 288 threads) + 8-lane warp-coalesced candidate-block/page lookup.
//   - Single-instruction `tcgen05.ld.sync.aligned.32x32b.x32.b32` + early `acc_empty` release.
extern "C" __global__ void __launch_bounds__(288, 4) dsv41_index_score_cand_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const int32_t* __restrict__ candidates_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t key_off,
    int64_t capacity,
    float scale,
    int64_t splits) {
  static_assert(DSV41_HEADS == 32 && DSV41_INDEX == 128, "requires 32 heads x 128 index_dim");
  static constexpr int STAGES = 2;
  static constexpr int ACC_BUFS = 2;
  static constexpr int LOADER_WARPS = 4;
  static constexpr int VALID_SLOTS = 8;
  static constexpr int TMEM_COLS = 128;
  static constexpr int CAND_CAP = DSV41_TOPK_BLOCKS * DSV41_CBLOCK;
  static constexpr uint32_t IDESC[4] = {0x08880280u, 0x28880290u, 0x488802a0u, 0x688802b0u};

  __shared__ __align__(1024) uint8_t s_k[STAGES][16384];
  __shared__ __align__(1024) uint8_t s_q[4096];
  __shared__ __align__(128) uint8_t s_sfa[STAGES][512];
  __shared__ __align__(128) uint8_t s_sfb[512];
  __shared__ float s_w[32];
  __shared__ uint8_t s_valid[VALID_SLOTS][128];
  __shared__ uint64_t s_mbars[2 * STAGES + 2 * ACC_BUFS];
  __shared__ uint32_t s_tmem_addr;
  __shared__ int32_t s_meta[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mma_warp = 4 + LOADER_WARPS;

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr;
  const int total_work = static_cast<int>(tokens) * static_cast<int>(splits);

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int token = work % static_cast<int>(tokens);
    const int split = work / static_cast<int>(tokens);

    if (tid == 0) {
      int32_t req = find_request(offsets_ptr, static_cast<int32_t>(requests), token);
      int32_t slot = slots_ptr[token];
      int32_t pos = positions_ptr[token];
      int32_t visible =
          (slot >= 0 && pos >= 0) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity)) : 0;
      int32_t s_start = 0, s_end = 0;
      if (visible > DSV41_TOPK) {
        int32_t per =
            (((CAND_CAP + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits) + 127) /
             128) *
            128;
        s_start = split * per;
        s_end = min(s_start + per, CAND_CAP);
      }
      s_meta[0] = req;
      s_meta[1] = visible;
      s_meta[2] = s_start;
      s_meta[3] = s_end;
    }
    if (tid == 32) {
      for (int s = 0; s < STAGES; ++s) {
        mbar_init(smem_u32(&s_mbars[s]), LOADER_WARPS * 32);
        mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
      }
      for (int b = 0; b < ACC_BUFS; ++b) {
        mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
        mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + b]), 4);
      }
      asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();

    const int32_t req = s_meta[0];
    const int32_t visible = s_meta[1];
    const int32_t s_start = s_meta[2];
    const int32_t s_end = s_meta[3];
    if (s_start >= s_end) {
      __syncthreads();
      continue;
    }

    for (int idx = tid; idx < 32 * 8; idx += blockDim.x) {
      int h = idx >> 3;
      int c16 = idx & 7;
      uint4 v = *reinterpret_cast<const uint4*>(
          q_codes_ptr + (static_cast<int64_t>(token) * 32 + h) * 128 + c16 * 16);
      *reinterpret_cast<uint4*>(&s_q[h * 128 + ((c16 ^ (h & 7)) << 4)]) = v;
    }
    if (tid < 32) {
      uint32_t qs = *reinterpret_cast<const uint32_t*>(
          q_scales_ptr + (static_cast<int64_t>(token) * 32 + tid) * 4);
      reinterpret_cast<uint4*>(s_sfb)[tid] = make_uint4(qs, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
      float raw = __bfloat162float(w_ptr[static_cast<int64_t>(token) * 32 + tid]) * scale;
      s_w[tid] = __bfloat162float(__float2bfloat16(raw));
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    uint32_t full_bar[STAGES], empty_bar[STAGES], acc_full[ACC_BUFS], acc_empty[ACC_BUFS];
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      full_bar[s] = smem_u32(&s_mbars[s]);
      empty_bar[s] = smem_u32(&s_mbars[STAGES + s]);
    }
#pragma unroll
    for (int b = 0; b < ACC_BUFS; ++b) {
      acc_full[b] = smem_u32(&s_mbars[2 * STAGES + b]);
      acc_empty[b] = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + b]);
    }
    const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;
    const int32_t* cand_row = candidates_ptr + static_cast<int64_t>(token) * DSV41_TOPK_BLOCKS;
    const int n_blocks = (s_end - s_start + 127) >> 7;

    if (warp >= 4 && warp < mma_warp) {
      const int lw = warp - 4;
      int stage = 0;
      uint32_t empty_phase = 1;

      for (int bi = 0; bi < n_blocks; ++bi) {
        if (bi >= STAGES) {
          mbar_wait(empty_bar[stage], empty_phase);
        }
        int32_t base_c = s_start + bi * 128;
        int r0 = lw * 32 + lane;
        int32_t c = base_c + r0;
        int vslot = bi & (VALID_SLOTS - 1);

        uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, a2 = a0, a3 = a0;
        uint32_t sc0 = 0x7F7F7F7Fu;
        uint8_t v0 = 0;
        if constexpr (DSV41_CBLOCK == 8 && DSV41_RATIO == 1 && DSV41_PAGE == 64) {
          int32_t blk = ((lane & 7) == 0 && c < s_end) ? __ldg(cand_row + (c >> 3)) : 0;
          blk = __shfl_sync(0xFFFFFFFFu, blk, lane & ~7);
          int32_t ent = blk * 8 + (c & 7);
          int32_t pg =
              ((lane & 7) == 0 && blk >= 0 && ent < visible) ? __ldg(req_table + (ent >> 6)) : 0;
          pg = __shfl_sync(0xFFFFFFFFu, pg, lane & ~7);
          if (c < s_end && blk >= 0 && ent < visible) {
            v0 = 1;
            int64_t held =
                static_cast<int64_t>(pg) * page_stride + static_cast<int64_t>(ent & 63) * width;
            const uint8_t* kb =
                reinterpret_cast<const uint8_t*>(src_plane_ptr + held + key_off);
            const uint4* k4 = reinterpret_cast<const uint4*>(kb);
            a0 = __ldg(k4 + 0);
            a1 = __ldg(k4 + 1);
            a2 = __ldg(k4 + 2);
            a3 = __ldg(k4 + 3);
            sc0 = __ldg(reinterpret_cast<const uint32_t*>(kb + 64));
          }
        } else if (c < s_end) {
          int32_t blk = __ldg(cand_row + (c / DSV41_CBLOCK));
          int32_t entry = blk * DSV41_CBLOCK + (c % DSV41_CBLOCK);
          if (blk >= 0 && entry < visible) {
            v0 = 1;
            int32_t pk = entry * DSV41_RATIO + (DSV41_RATIO - 1);
            int64_t held =
                static_cast<int64_t>(__ldg(req_table + (pk / DSV41_PAGE))) * page_stride +
                static_cast<int64_t>(pk % DSV41_PAGE) * width;
            const uint8_t* kb =
                reinterpret_cast<const uint8_t*>(src_plane_ptr + held + key_off);
            const uint4* k4 = reinterpret_cast<const uint4*>(kb);
            a0 = __ldg(k4 + 0);
            a1 = __ldg(k4 + 1);
            a2 = __ldg(k4 + 2);
            a3 = __ldg(k4 + 3);
            sc0 = __ldg(reinterpret_cast<const uint32_t*>(kb + 64));
          }
        }
        s_valid[vslot][r0] = v0;
        store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
        *reinterpret_cast<uint32_t*>(&s_sfa[stage][lane * 16 + lw * 4]) = sc0;
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(full_bar[stage]);
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      }
    } else if (warp == mma_warp) {
      if (elect_one()) {
        tcgen05_fence_after_sync();
        const uint32_t tmem_sfb = tmem_base + (ACC_BUFS * 32u) + (STAGES * 4u);
        tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(smem_u32(s_sfb)));
        uint64_t db = make_smem_desc_sw128(smem_u32(s_q));

        int stage = 0;
        int abuf = 0;
        uint32_t full_phase = 0;
        uint32_t acc_empty_phase = 0;
        for (int bi = 0; bi < n_blocks; ++bi) {
          mbar_wait(full_bar[stage], full_phase);
          if (bi >= ACC_BUFS) {
            mbar_wait(acc_empty[abuf], acc_empty_phase);
            if (abuf == ACC_BUFS - 1) acc_empty_phase ^= 1u;
          }
          tcgen05_fence_after_sync();
          uint32_t tmem_acc = tmem_base + static_cast<uint32_t>(abuf) * 32u;
          uint32_t tmem_sfa = tmem_base + (ACC_BUFS * 32u) + static_cast<uint32_t>(stage) * 4u;
          tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
          uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
          tcgen05_mma_mxf4_f8(tmem_acc, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
          tcgen05_mma_mxf4_f8(tmem_acc, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_acc, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_acc, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
          tcgen05_commit(empty_bar[stage]);
          tcgen05_commit(acc_full[abuf]);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
          if (++abuf == ACC_BUFS) abuf = 0;
        }
      }
    } else {
      uint32_t* row_out = scores_ptr + static_cast<int64_t>(token) * CAND_CAP;
      const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
      uint32_t acc_full_phase = 0;
      int abuf = 0;

      for (int bi = 0; bi < n_blocks; ++bi) {
        mbar_wait(acc_full[abuf], acc_full_phase);
        if (abuf == ACC_BUFS - 1) acc_full_phase ^= 1u;
        tcgen05_fence_after_sync();
        int32_t local_row = warp * 32 + lane;
        uint32_t taddr = tmem_base + static_cast<uint32_t>(abuf) * 32u + my_row_tmem;
        float v[32];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
              "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
              "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
              "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
              "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
              "=f"(v[31])
            : "r"(taddr));
        uint8_t is_valid = s_valid[bi & (VALID_SLOTS - 1)][local_row];
        tcgen05_fence_before_sync();
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(acc_empty[abuf]);
        }
        int32_t c = s_start + bi * 128 + local_row;
        if (c < s_end) {
          row_out[c] = is_valid ? float_to_ordered_u32(reduce32_relu_weighted(v, s_w)) : 0u;
        }
        if (++abuf == ACC_BUFS) abuf = 0;
      }
    }
    __syncthreads();
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif

#ifdef EVOSERVE_KERNEL_INDEX_SCORE_CAND_G4
// 4-Token Request-Grouped Level-2 Candidate Indexer (`dsv41_index_score_cand_g4_sm100`):
//   - 9 warps (288 threads), 2 CTAs/SM (`94,208 B` dyn SMEM, 256 TMEM cols, STAGES=2).
//   - Groups up to 4 consecutive tokens of a request (`M=128 x N=128 x K=128` tcgen05).
//   - Deduplicates candidate blocks in 4096-block-ID slices via zero-collision SMEM lookup
//     `s_slot[4][4096]` + 4096-bit compaction bitmap `s_present[128]`.
//   - Bit-exact to per-token `dsv41_index_score_cand_sm100` for arbitrary candidate lists.
extern "C" __global__ void __launch_bounds__(288, 2) dsv41_index_score_cand_g4_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const int32_t* __restrict__ candidates_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t key_off,
    int64_t capacity,
    float scale,
    int64_t splits) {
  static_assert(DSV41_HEADS == 32 && DSV41_INDEX == 128, "requires 32 heads x 128 index_dim");
  static_assert(DSV41_CBLOCK == 8 && DSV41_RATIO == 1 && DSV41_PAGE == 64,
                "cand_g4 requires cblock=8, ratio=1, page=64");
  static constexpr int STAGES = 2;
  static constexpr int LOADER_WARPS = 4;
  static constexpr int TMEM_COLS = 256;
  static constexpr int CHUNK_BLKS = 4096;
  static constexpr int CAND_CAP = DSV41_TOPK_BLOCKS * DSV41_CBLOCK;
  static constexpr uint32_t IDESC[4] = {0x08a00280u, 0x28a00290u, 0x48a002a0u, 0x68a002b0u};

  // Dynamic SMEM layout (93,376 B <= 94,208 B -> 2 CTAs/SM):
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_k)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw);
  uint8_t* s_q = smem_raw + STAGES * 16384;
  uint16_t (*s_slot)[CHUNK_BLKS] = reinterpret_cast<uint16_t (*)[CHUNK_BLKS]>(s_q + 16384);
  uint16_t* s_ublk = reinterpret_cast<uint16_t*>(s_slot + 4);
  uint8_t (*s_sfa)[512] = reinterpret_cast<uint8_t (*)[512]>(s_ublk + CHUNK_BLKS);
  uint8_t* s_sfb = reinterpret_cast<uint8_t*>(s_sfa + STAGES);
  float (*s_w)[32] = reinterpret_cast<float (*)[32]>(s_sfb + 512);
  uint32_t* s_present = reinterpret_cast<uint32_t*>(s_w + 4);
  uint32_t* s_wcnt = s_present + 128;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_wcnt + 160);

  __shared__ uint32_t s_tmem_addr;
  __shared__ int32_t s_vis[4];
  __shared__ int32_t s_req_range[2];
  __shared__ int32_t s_meta[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mma_warp = 4 + LOADER_WARPS;

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr;
  const bool per_token_rows = (requests == tokens);
  const int num_groups =
      per_token_rows ? static_cast<int>((requests + 3) >> 2) : static_cast<int>(requests);
  const int max_blocks = static_cast<int>((capacity + DSV41_CBLOCK - 1) / DSV41_CBLOCK);
  const int total_work = num_groups * static_cast<int>(splits);
  const int blks_per_split =
      (max_blocks + static_cast<int>(splits) - 1) / static_cast<int>(splits);

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int grp = work % num_groups;
    const int split = work / num_groups;
    const int s_blk_lo = split * blks_per_split;
    const int s_blk_hi = min(s_blk_lo + blks_per_split, max_blocks);
    if (s_blk_lo >= s_blk_hi) continue;

    if (tid == 0) {
      s_req_range[0] = per_token_rows ? (grp * 4) : offsets_ptr[grp];
      s_req_range[1] = per_token_rows
                           ? min(grp * 4 + 4, static_cast<int32_t>(tokens))
                           : ((grp + 1 < static_cast<int>(requests))
                                  ? offsets_ptr[grp + 1]
                                  : static_cast<int32_t>(tokens));
    }
    __syncthreads();
    const int32_t req_lo = s_req_range[0];
    const int32_t req_hi = s_req_range[1];

    for (int32_t t0 = req_lo; t0 < req_hi;) {
      if (tid == 0) {
        int32_t rem = min(4, req_hi - t0);
        int32_t g_cnt = 1;
        int32_t slot0 = slots_ptr[t0];
        int32_t pos0 = positions_ptr[t0];
        if (!per_token_rows) {
          g_cnt = rem;
        } else if (slot0 >= 0 && pos0 >= 0) {
          const int32_t* tab0 = tables_ptr + static_cast<int64_t>(t0) * pitch;
          int32_t max_tok = static_cast<int32_t>(capacity * DSV41_RATIO) - 1;
          for (int g = 1; g < rem; ++g) {
            int32_t tg = t0 + g;
            int32_t slotg = slots_ptr[tg];
            int32_t posg = positions_ptr[tg];
            if (slotg < 0 || posg < 0) {
              g_cnt = g + 1;
              continue;
            }
            if (posg != pos0 + g) break;
            if (!same_req_table_4pt(
                    tab0, tables_ptr + static_cast<int64_t>(tg) * pitch, pos0, posg, max_tok)) {
              break;
            }
            g_cnt = g + 1;
          }
        }
        int32_t max_vis = 0;
        for (int g = 0; g < 4; ++g) {
          int32_t v = 0;
          if (g < g_cnt) {
            int32_t tok = t0 + g;
            int32_t sl = slots_ptr[tok];
            int32_t ps = positions_ptr[tok];
            if (sl >= 0 && ps >= 0) {
              v = min((ps + 1) / DSV41_RATIO, static_cast<int32_t>(capacity));
            }
          }
          s_vis[g] = v;
          max_vis = max(max_vis, v);
        }
        s_meta[0] = t0;
        s_meta[1] = g_cnt;
        s_meta[3] = max_vis;
      }
      __syncthreads();

      const int32_t g_cnt = s_meta[1];
      const int32_t max_vis = s_meta[3];
      if (max_vis <= DSV41_TOPK || g_cnt == 0) {
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }
      const int32_t* req_table = tables_ptr + static_cast<int64_t>(per_token_rows ? t0 : grp) * pitch;

      for (int idx = tid; idx < 128 * 8; idx += 288) {
        int r = idx >> 3;
        int c16 = idx & 7;
        int g = r >> 5;
        int h = r & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
          v = *reinterpret_cast<const uint4*>(
              q_codes_ptr + (static_cast<int64_t>(t0 + g) * 32 + h) * 128 + c16 * 16);
        }
        *reinterpret_cast<uint4*>(&s_q[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
      }
      if (tid < 32) {
        uint4 sv;
        sv.x = (0 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 0) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.y = (1 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 1) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.z = (2 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 2) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.w = (3 < g_cnt)
                   ? *reinterpret_cast<const uint32_t*>(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 3) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb)[tid] = sv;
      }
      if (tid < 128) {
        int g = tid >> 5;
        int h = tid & 31;
        float wf = 0.0f;
        if (g < g_cnt) {
          float raw = __bfloat162float(w_ptr[static_cast<int64_t>(t0 + g) * 32 + h]) * scale;
          wf = __bfloat162float(__float2bfloat16(raw));
        }
        s_w[g][h] = wf;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      for (int blk_lo = s_blk_lo; blk_lo < s_blk_hi; blk_lo += CHUNK_BLKS) {
        const int blk_hi = min(blk_lo + CHUNK_BLKS, s_blk_hi);
        const int span = blk_hi - blk_lo;
        const int n_words = (span + 31) >> 5;

        uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        const int u4_per_tok = (span + 7) >> 3;
        const int tot_u4 = g_cnt * u4_per_tok;
        for (int i = tid; i < tot_u4; i += 288) {
          int g = i / u4_per_tok;
          int off = i - g * u4_per_tok;
          reinterpret_cast<uint4*>(s_slot[g])[off] = ff4;
        }
        if (tid < n_words) s_present[tid] = 0u;
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_init(smem_u32(&s_mbars[s]), LOADER_WARPS * 32);
            mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
          }
          mbar_init(smem_u32(&s_mbars[2 * STAGES + 0]), 1);
          mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 4);
          asm volatile("fence.mbarrier_init.release.cluster;");
        }
        __syncthreads();

        const int tot_cands = g_cnt * DSV41_TOPK_BLOCKS;
        for (int i = tid; i < tot_cands; i += 288) {
          int g = i / DSV41_TOPK_BLOCKS;
          int b = i - g * DSV41_TOPK_BLOCKS;
          int32_t blk =
              __ldg(candidates_ptr + static_cast<int64_t>(t0 + g) * DSV41_TOPK_BLOCKS + b);
          if (blk >= blk_lo && blk < blk_hi) {
            int loc = blk - blk_lo;
            s_slot[g][loc] = static_cast<uint16_t>(b);
            atomicOr(&s_present[loc >> 5], 1u << (loc & 31));
          } else if (blk < 0 && split == 0 && blk_lo == 0 && s_vis[g] > DSV41_TOPK) {
            uint32_t* out_g =
                scores_ptr + static_cast<int64_t>(t0 + g) * CAND_CAP + b * DSV41_CBLOCK;
#pragma unroll
            for (int k = 0; k < DSV41_CBLOCK; ++k) out_g[k] = 0u;
          }
        }
        __syncthreads();

        if (tid < 128) {
          uint32_t wv = (tid < n_words) ? s_present[tid] : 0u;
          uint32_t cnt = __popc(wv);
          uint32_t inc = cnt;
#pragma unroll
          for (int d = 1; d < 32; d <<= 1) {
            uint32_t u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
            if (lane >= d) inc += u;
          }
          if (lane == 31) s_wcnt[warp] = inc;
          s_wcnt[16 + tid] = inc - cnt;
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t a0 = s_wcnt[0];
          uint32_t a1 = s_wcnt[1];
          uint32_t a2 = s_wcnt[2];
          uint32_t a3 = s_wcnt[3];
          s_wcnt[0] = 0u;
          s_wcnt[1] = a0;
          s_wcnt[2] = a0 + a1;
          s_wcnt[3] = a0 + a1 + a2;
          s_meta[2] = static_cast<int32_t>(a0 + a1 + a2 + a3);
        }
        __syncthreads();
        if (tid < n_words) {
          uint32_t wv = s_present[tid];
          uint32_t pos = s_wcnt[warp] + s_wcnt[16 + tid];
          uint32_t base = static_cast<uint32_t>(tid << 5);
          while (wv) {
            int bit = __ffs(wv) - 1;
            s_ublk[pos++] = static_cast<uint16_t>(base + bit);
            wv &= (wv - 1u);
          }
        }
        __syncthreads();

        const int ucnt = s_meta[2];
        if (ucnt == 0) continue;

        uint32_t full_bar[STAGES];
        uint32_t empty_bar[STAGES];
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
          full_bar[s] = smem_u32(&s_mbars[s]);
          empty_bar[s] = smem_u32(&s_mbars[STAGES + s]);
        }
        uint32_t acc_full_bar = smem_u32(&s_mbars[2 * STAGES + 0]);
        uint32_t acc_empty_bar = smem_u32(&s_mbars[2 * STAGES + 1]);

        const int u_keys = ucnt * DSV41_CBLOCK;
        const int n_blocks = (u_keys + 127) >> 7;

        if (warp >= 4 && warp < mma_warp) {
          const int lw = warp - 4;
          int stage = 0;
          uint32_t empty_phase = 1;
          for (int bi = 0; bi < n_blocks; ++bi) {
            if (bi >= STAGES) mbar_wait(empty_bar[stage], empty_phase);
            int r0 = lw * 32 + lane;
            int c = bi * 128 + r0;
            int u_idx = c >> 3;
            uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, a2 = a0, a3 = a0;
            uint32_t sc0 = 0x7F7F7F7Fu;
            bool in_u = (u_idx < ucnt);
            int32_t blk =
                (in_u && (lane & 7) == 0) ? (blk_lo + static_cast<int32_t>(s_ublk[u_idx])) : 0;
            blk = __shfl_sync(0xFFFFFFFFu, blk, lane & ~7);
            int32_t ent = blk * 8 + (c & 7);
            int32_t pg =
                (in_u && (lane & 7) == 0 && ent < max_vis) ? __ldg(req_table + (ent >> 6)) : 0;
            pg = __shfl_sync(0xFFFFFFFFu, pg, lane & ~7);
            if (in_u && ent < max_vis) {
              int64_t held =
                  static_cast<int64_t>(pg) * page_stride + static_cast<int64_t>(ent & 63) * width;
              const uint8_t* kb =
                  reinterpret_cast<const uint8_t*>(src_plane_ptr + held + key_off);
              const uint4* k4 = reinterpret_cast<const uint4*>(kb);
              a0 = __ldg(k4 + 0);
              a1 = __ldg(k4 + 1);
              a2 = __ldg(k4 + 2);
              a3 = __ldg(k4 + 3);
              sc0 = __ldg(reinterpret_cast<const uint32_t*>(kb + 64));
            }
            store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_sfa[stage][lane * 16 + lw * 4]) = sc0;
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            mbar_arrive(full_bar[stage]);
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        } else if (warp == mma_warp) {
          if (elect_one()) {
            tcgen05_fence_after_sync();
            const uint32_t tmem_sfb = tmem_base + 128u + static_cast<uint32_t>(STAGES) * 4u;
            tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(smem_u32(s_sfb)));
            uint64_t db = make_smem_desc_sw128(smem_u32(s_q));
            int stage = 0;
            uint32_t full_phase = 0;
            uint32_t acc_empty_phase = 0;
            for (int bi = 0; bi < n_blocks; ++bi) {
              mbar_wait(full_bar[stage], full_phase);
              if (bi > 0) {
                mbar_wait(acc_empty_bar, acc_empty_phase);
                acc_empty_phase ^= 1u;
              }
              tcgen05_fence_after_sync();
              uint32_t tmem_sfa = tmem_base + 128u + static_cast<uint32_t>(stage) * 4u;
              tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
              uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
              tcgen05_mma_mxf4_f8(tmem_base, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
              tcgen05_mma_mxf4_f8(tmem_base, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_base, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_base, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
              tcgen05_commit(empty_bar[stage]);
              tcgen05_commit(acc_full_bar);
              if (++stage == STAGES) {
                stage = 0;
                full_phase ^= 1u;
              }
            }
          }
        } else {
          const int32_t vis0 = s_vis[0];
          const int32_t vis1 = s_vis[1];
          const int32_t vis2 = s_vis[2];
          const int32_t vis3 = s_vis[3];
          uint32_t* out0 = scores_ptr + static_cast<int64_t>(t0 + 0) * CAND_CAP;
          uint32_t* out1 = scores_ptr + static_cast<int64_t>(t0 + 1) * CAND_CAP;
          uint32_t* out2 = scores_ptr + static_cast<int64_t>(t0 + 2) * CAND_CAP;
          uint32_t* out3 = scores_ptr + static_cast<int64_t>(t0 + 3) * CAND_CAP;
          const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
          uint32_t acc_full_phase = 0;

          for (int bi = 0; bi < n_blocks; ++bi) {
            mbar_wait(acc_full_bar, acc_full_phase);
            acc_full_phase ^= 1u;
            tcgen05_fence_after_sync();
            int local_row = warp * 32 + lane;
            int c = bi * 128 + local_row;
            int u_idx = c >> 3;
            int sub = c & 7;
            bool in_u = (u_idx < ucnt);
            uint16_t loc = in_u ? s_ublk[u_idx] : 0u;
            int32_t ent = (blk_lo + static_cast<int32_t>(loc)) * 8 + sub;

            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              if (g >= g_cnt) break;
              uint32_t taddr = (tmem_base + static_cast<uint32_t>(g) * 32u) | my_row_tmem;
              float v[32];
              asm volatile(
                  "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                  "tcgen05.wait::ld.sync.aligned;\n"
                  : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                    "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                    "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]),
                    "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
                    "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]),
                    "=f"(v[30]), "=f"(v[31])
                  : "r"(taddr));
              if (g == g_cnt - 1) {
                tcgen05_fence_before_sync();
                __syncwarp();
                if (lane == 0) mbar_arrive(acc_empty_bar);
              }
              sums[g] = reduce32_relu_weighted(v, s_w[g]);
            }
            if (in_u) {
              if (g_cnt > 0 && vis0 > DSV41_TOPK) {
                uint16_t sl = s_slot[0][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out0 + sl * 8 + sub, (ent < vis0) ? float_to_ordered_u32(sums[0]) : 0u);
                }
              }
              if (g_cnt > 1 && vis1 > DSV41_TOPK) {
                uint16_t sl = s_slot[1][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out1 + sl * 8 + sub, (ent < vis1) ? float_to_ordered_u32(sums[1]) : 0u);
                }
              }
              if (g_cnt > 2 && vis2 > DSV41_TOPK) {
                uint16_t sl = s_slot[2][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out2 + sl * 8 + sub, (ent < vis2) ? float_to_ordered_u32(sums[2]) : 0u);
                }
              }
              if (g_cnt > 3 && vis3 > DSV41_TOPK) {
                uint16_t sl = s_slot[3][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out3 + sl * 8 + sub, (ent < vis3) ? float_to_ordered_u32(sums[3]) : 0u);
                }
              }
            }
          }
        }
        __syncthreads();
      }
      t0 += max(g_cnt, 1);
    }
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif
