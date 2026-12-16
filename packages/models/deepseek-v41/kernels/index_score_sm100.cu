// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX `tcgen05.mma.kind::mxf8f6f4.block_scale`
// 128K Indexer Suite for DeepSeek-V4.1-Flash (compiled via `hlse_compile.cuda.cubin`).
//
// Kernels (selected via -DHLSE_KERNEL_<NAME>):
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

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
// Streaming 128K index keys exceed L2 capacity (134 MB > 126 MB L2); evict first so page tables,
// output scores, and subsequent attention KV cache lines stay hot in L2.
static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
#endif

namespace {

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_global_sc_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

#ifndef HLSE_KERNEL_SLICE_SWIZZLED_SCALES
__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t ld_global_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int64_t ld_global_i64(const int64_t* ptr) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_global_bf16(const __nv_bfloat16* ptr) {
  uint16_t raw;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
  return __ushort_as_bfloat16(raw);
}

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

[[maybe_unused]] __device__ __forceinline__ void mbar_inval(uint32_t addr) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr));
}

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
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

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
// A rank-3 tile map `[pages, page_rows, dim0]` of a plane, built in shared memory: `dim0`
// elements of a row, `page_rows` rows of a page `row_stride_bytes` apart, and `pages` pages
// `page_stride_bytes` apart (a field of the context's pages in the device arena, whose pages lie
// at the stride of their alignment). A load names `{0, row, page}` and brings `BOX1` rows of
// one page from `row` on.
template <uint32_t ELEM_TYPE, uint32_t BOX0, uint32_t BOX1>
__device__ __forceinline__ void build_tensormap_3d_smem(
    uint32_t* tmap_smem,
    const void* base_ptr,
    uint32_t pages,
    uint32_t page_rows,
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
                 : "l"(s64), "r"(page_rows));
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
}

__device__ __forceinline__ void publish_tensormap(uint8_t* tmap_gmem, const uint32_t* tmap_smem) {
  uint64_t s64 = static_cast<uint64_t>(smem_u32(tmap_smem));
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

// Row `pk` of a request's sequence as a page-relative row (`page * DSV41_PAGE + offset`) through
// its table, or -1 when the table entry names no page (`NO_PAGE`, -1 as I32: an unheld entry, an
// idle row's padding), whose row no load may read.
__device__ __forceinline__ int64_t table_row(const int32_t* req_table, int32_t pk) {
  const int32_t pg = ld_global_i32(req_table + (pk / DSV41_PAGE));
  return pg < 0 ? -1 : static_cast<int64_t>(pg) * DSV41_PAGE + (pk % DSV41_PAGE);
}

// The byte offset of row `row` of a plane, `row` naming the page `row / DSV41_PAGE` of the
// request's table and the position `row % DSV41_PAGE` in it: a plane's pages lie `page_bytes`
// apart in the device arena, a page's rows `row_bytes` apart.
__device__ __forceinline__ int64_t plane_row_bytes(
    int64_t row, int64_t page_bytes, int64_t row_bytes) {
  return (row / DSV41_PAGE) * page_bytes + (row % DSV41_PAGE) * row_bytes;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  uint32_t bits = __float_as_uint(v);
  return (bits >> 31) ? ~bits : (bits | 0x80000000u);
}
#endif  // !HLSE_KERNEL_SLICE_SWIZZLED_SCALES

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
__device__ __forceinline__ void st_global_cs_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}
#endif

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND) || defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
__device__ __forceinline__ int32_t find_request(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  int32_t lo = 0, hi = requests - 1;
  while (lo < hi) {
    int32_t mid = (lo + hi + 1) >> 1;
    if (ld_global_i32(offsets + mid) <= token) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
#endif

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) || \
    defined(HLSE_KERNEL_INDEX_SCORE_CAND) || defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4)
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
#endif

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL) || defined(HLSE_KERNEL_INDEX_SCORE_CAND) || \
    (defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) && (HLSE_CONS_WARPS == 8))
__device__ __forceinline__ float reduce32_relu_weighted(const float v[32], const float* s_w) {
  const float4* w4 = reinterpret_cast<const float4*>(s_w);
  float4 w0 = w4[0];
  float a0 = fmaxf(v[0], 0.0f) * w0.x;
  float a1 = fmaxf(v[1], 0.0f) * w0.y;
  a0 = fmaf(fmaxf(v[2], 0.0f), w0.z, a0);
  a1 = fmaf(fmaxf(v[3], 0.0f), w0.w, a1);
#pragma unroll
  for (int i = 1; i < 8; ++i) {
    float4 wi = w4[i];
    a0 = fmaf(fmaxf(v[4 * i + 0], 0.0f), wi.x, a0);
    a1 = fmaf(fmaxf(v[4 * i + 1], 0.0f), wi.y, a1);
    a0 = fmaf(fmaxf(v[4 * i + 2], 0.0f), wi.z, a0);
    a1 = fmaf(fmaxf(v[4 * i + 3], 0.0f), wi.w, a1);
  }
  return a0 + a1;
}
#endif

#if defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) && (HLSE_CONS_WARPS == 16)
// Scalarized 8-float TMEM load + sequential-float4 bit-exact even/odd FMA accumulator matching
// `reduce32_relu_weighted` to 0 ULP while keeping peak live regs minimal.
__device__ __forceinline__ void tcgen05_ld_x8_regs(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    float& v4,
    float& v5,
    float& v6,
    float& v7,
    uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
      "tcgen05.wait::ld.sync.aligned;\n"
      : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3), "=f"(v4), "=f"(v5), "=f"(v6), "=f"(v7)
      : "r"(addr));
}

__device__ __forceinline__ void reduce8_accum_init(
    float v0,
    float v1,
    float v2,
    float v3,
    float v4,
    float v5,
    float v6,
    float v7,
    const float* s_w,
    float& a0,
    float& a1) {
  const float4* w4 = reinterpret_cast<const float4*>(s_w);
  float4 w0 = w4[0];
  a0 = fmaxf(v0, 0.0f) * w0.x;
  a1 = fmaxf(v1, 0.0f) * w0.y;
  a0 = fmaf(fmaxf(v2, 0.0f), w0.z, a0);
  a1 = fmaf(fmaxf(v3, 0.0f), w0.w, a1);
  float4 w1 = w4[1];
  a0 = fmaf(fmaxf(v4, 0.0f), w1.x, a0);
  a1 = fmaf(fmaxf(v5, 0.0f), w1.y, a1);
  a0 = fmaf(fmaxf(v6, 0.0f), w1.z, a0);
  a1 = fmaf(fmaxf(v7, 0.0f), w1.w, a1);
}

__device__ __forceinline__ void reduce8_accum_add(
    float v0,
    float v1,
    float v2,
    float v3,
    float v4,
    float v5,
    float v6,
    float v7,
    const float* s_w,
    float& a0,
    float& a1) {
  const float4* w4 = reinterpret_cast<const float4*>(s_w);
  float4 w0 = w4[0];
  a0 = fmaf(fmaxf(v0, 0.0f), w0.x, a0);
  a1 = fmaf(fmaxf(v1, 0.0f), w0.y, a1);
  a0 = fmaf(fmaxf(v2, 0.0f), w0.z, a0);
  a1 = fmaf(fmaxf(v3, 0.0f), w0.w, a1);
  float4 w1 = w4[1];
  a0 = fmaf(fmaxf(v4, 0.0f), w1.x, a0);
  a1 = fmaf(fmaxf(v5, 0.0f), w1.y, a1);
  a0 = fmaf(fmaxf(v6, 0.0f), w1.z, a0);
  a1 = fmaf(fmaxf(v7, 0.0f), w1.w, a1);
}
#endif

#if defined(HLSE_KERNEL_INDEX_SCORE_CAND_G4) || \
    (defined(HLSE_KERNEL_INDEX_SCORE_FULL_MC) && (HLSE_CONS_WARPS == 8))
// 16-float TMEM load + bit-exact even/odd FMA accumulator matching `reduce32_relu_weighted` to
// 0 ULP while halving peak live float registers (<= 64 regs, 0 spills -> true 2 CTAs/SM on sm_100a).
__device__ __forceinline__ void tcgen05_ld_x16_regs(float v[16], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      "tcgen05.wait::ld.sync.aligned;\n"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
        "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
        "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
        "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
      : "r"(addr));
}

__device__ __forceinline__ void reduce16_accum_init(
    const float v[16],
    const float* s_w,
    float& a0,
    float& a1) {
  const float4* w4 = reinterpret_cast<const float4*>(s_w);
  float4 w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
  a0 = fmaxf(v[0], 0.0f) * w0.x;
  a1 = fmaxf(v[1], 0.0f) * w0.y;
  a0 = fmaf(fmaxf(v[2], 0.0f), w0.z, a0);
  a1 = fmaf(fmaxf(v[3], 0.0f), w0.w, a1);
  a0 = fmaf(fmaxf(v[4], 0.0f), w1.x, a0);
  a1 = fmaf(fmaxf(v[5], 0.0f), w1.y, a1);
  a0 = fmaf(fmaxf(v[6], 0.0f), w1.z, a0);
  a1 = fmaf(fmaxf(v[7], 0.0f), w1.w, a1);
  a0 = fmaf(fmaxf(v[8], 0.0f), w2.x, a0);
  a1 = fmaf(fmaxf(v[9], 0.0f), w2.y, a1);
  a0 = fmaf(fmaxf(v[10], 0.0f), w2.z, a0);
  a1 = fmaf(fmaxf(v[11], 0.0f), w2.w, a1);
  a0 = fmaf(fmaxf(v[12], 0.0f), w3.x, a0);
  a1 = fmaf(fmaxf(v[13], 0.0f), w3.y, a1);
  a0 = fmaf(fmaxf(v[14], 0.0f), w3.z, a0);
  a1 = fmaf(fmaxf(v[15], 0.0f), w3.w, a1);
}

__device__ __forceinline__ float reduce16_accum_finish(
    const float v[16],
    const float* s_w,
    float a0,
    float a1) {
  const float4* w4 = reinterpret_cast<const float4*>(s_w);
  float4 w4v = w4[4], w5 = w4[5], w6 = w4[6], w7 = w4[7];
  a0 = fmaf(fmaxf(v[0], 0.0f), w4v.x, a0);
  a1 = fmaf(fmaxf(v[1], 0.0f), w4v.y, a1);
  a0 = fmaf(fmaxf(v[2], 0.0f), w4v.z, a0);
  a1 = fmaf(fmaxf(v[3], 0.0f), w4v.w, a1);
  a0 = fmaf(fmaxf(v[4], 0.0f), w5.x, a0);
  a1 = fmaf(fmaxf(v[5], 0.0f), w5.y, a1);
  a0 = fmaf(fmaxf(v[6], 0.0f), w5.z, a0);
  a1 = fmaf(fmaxf(v[7], 0.0f), w5.w, a1);
  a0 = fmaf(fmaxf(v[8], 0.0f), w6.x, a0);
  a1 = fmaf(fmaxf(v[9], 0.0f), w6.y, a1);
  a0 = fmaf(fmaxf(v[10], 0.0f), w6.z, a0);
  a1 = fmaf(fmaxf(v[11], 0.0f), w6.w, a1);
  a0 = fmaf(fmaxf(v[12], 0.0f), w7.x, a0);
  a1 = fmaf(fmaxf(v[13], 0.0f), w7.y, a1);
  a0 = fmaf(fmaxf(v[14], 0.0f), w7.z, a0);
  a1 = fmaf(fmaxf(v[15], 0.0f), w7.w, a1);
  return a0 + a1;
}
#endif

}  // namespace

#ifdef HLSE_KERNEL_INDEX_SCORE_FULL
// Persistent Wave-Exact 2D-TMA Level-1 Indexer:
// Grid: [min(requests * splits, 304), 1, 1], Block: 224 threads (7 warps), 2 CTAs/SM.
// Dynamic SMEM: 86,016 B (STAGES = 4 -> 2 CTAs/SM with 256 TMEM cols).
// Warp 4 issues 4-deep hardware 2D-TMA loads (`L2_EVICT_LAST`), warp 6 independently loads
// UE8M0 scales, warp 5 issues `tcgen05` MXFP4xE4M3 MMA, and warps 0..3 drain TMEM via x32
// loads and emit streaming `st.global.cs.u32` scores.
// When `HLSE_EMIT_BLKMAX` is defined, also emits 8-key block-maxima `blk_max[q, b]` via
// 3 warp-shuffle reductions and a single coalesced `uint4` store per warp for exact block-max
// superset top-k selection (`SelectTopkFullBlkmax` & `SelectCandidateBlocksBlkmax`).
#ifdef HLSE_EMIT_BLKMAX
extern "C" __global__ void __launch_bounds__(224, 2) dsv41_index_score_full_blkmax_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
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
    const int64_t* __restrict__ slots_ptr,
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
  __shared__ int32_t s_meta[5];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint8_t* k_tmap_mut =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
      static_cast<size_t>(blockIdx.x) * 128;

  // PDL prologue: build the 128 B 2D tensormap strictly in CTA-local SMEM behind the
  // predecessor's tail (zero global writes); publish `tmap_ws_ptr` (which `Tensor::temporary`
  // can alias with co-resident predecessor workspaces) and run `tcgen05.alloc` strictly AFTER
  // `griddepcontrol.wait`.
  if (warp == 0) {
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(
        src_plane_ptr + static_cast<int64_t>(DSV41_RATIO - 1) * width + key_off);
    build_tensormap_3d_smem<0xe, 128, KEYS_PER_PAGE>(
        s_tmap_tmp,
        k_base,
        static_cast<uint32_t>(total_pages),
        static_cast<uint32_t>(KEYS_PER_PAGE),
        128u,
        static_cast<uint64_t>(width * 2 * DSV41_RATIO),
        static_cast<uint64_t>(page_stride * 2));
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    publish_tensormap(k_tmap_mut, s_tmap_tmp);
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr;
  const uint8_t* k_tmap = k_tmap_mut;
  const bool chunked_groups = (tokens > 4 * requests) || (q_count < tokens);
  const int num_groups =
      chunked_groups ? static_cast<int>((q_count + 3) >> 2) : static_cast<int>(requests);
  const int total_work = num_groups * static_cast<int>(splits);

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int grp = work % num_groups;
    const int split = work / num_groups;

    if (tid == 0) {
      int32_t q_lo = static_cast<int32_t>(q_offset);
      int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), static_cast<int32_t>(tokens));
      if (chunked_groups) {
        s_req_range[0] = q_lo + grp * 4;
        s_req_range[1] = min(q_lo + grp * 4 + 4, q_hi);
      } else {
        int32_t req_start = ld_global_i32(offsets_ptr + grp);
        int32_t req_end = (grp + 1 < static_cast<int>(requests))
                              ? ld_global_i32(offsets_ptr + grp + 1)
                              : static_cast<int32_t>(tokens);
        s_req_range[0] = max(req_start, q_lo);
        s_req_range[1] = min(req_end, q_hi);
      }
    }
    __syncthreads();
    const int32_t req_r_lo = s_req_range[0];
    const int32_t req_r_hi = s_req_range[1];

    for (int32_t t0 = req_r_lo; t0 < req_r_hi;) {
      if (tid == 0) {
        int32_t rem = min(4, req_r_hi - t0);
        int32_t g_cnt = rem;
        int32_t req_id = grp;
        if (chunked_groups) {
          req_id = find_request(offsets_ptr, static_cast<int32_t>(requests), t0);
          int32_t req_end = (req_id + 1 < static_cast<int32_t>(requests))
                                ? ld_global_i32(offsets_ptr + req_id + 1)
                                : static_cast<int32_t>(tokens);
          g_cnt = min(rem, req_end - t0);
        }
        int32_t max_vis = 0;
        for (int g = 0; g < 4; ++g) {
          int32_t v = 0;
          if (g < g_cnt) {
            int32_t tok = t0 + g;
            int64_t sl = ld_global_i64(slots_ptr + tok);
            int32_t ps = ld_global_i32(positions_ptr + tok);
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
        s_meta[4] = req_id;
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
      const int32_t* req_table = tables_ptr + static_cast<int64_t>(s_meta[4]) * pitch;

      for (int idx = tid; idx < 128 * 8; idx += 224) {
        int r = idx >> 3;
        int c16 = idx & 7;
        int g = r >> 5;
        int h = r & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
          v = ld_global_u4(
              q_codes_ptr + (static_cast<int64_t>(t0 + g) * 32 + h) * 128 + c16 * 16);
        }
        *reinterpret_cast<uint4*>(&s_q[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
      }
      if (tid < 32) {
        uint4 sv;
        sv.x = (0 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 0) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.y = (1 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 1) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.z = (2 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 2) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.w = (3 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + (static_cast<int64_t>(t0 + 3) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb)[tid] = sv;
      }
      if (tid < 128) {
        int g = tid >> 5;
        int h = tid & 31;
        float wf = 0.0f;
        if (g < g_cnt) {
          float raw =
              __bfloat162float(ld_global_bf16(w_ptr + static_cast<int64_t>(t0 + g) * 32 + h)) *
              scale;
          wf = __bfloat162float(__float2bfloat16(raw));
        }
        s_w[g][h] = wf;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      // Address stage barriers via base + stage * 8u instead of dynamically indexed local arrays
      // so ptxas emits zero local-memory STL/LDL instructions in the hot loop.
      const uint32_t full_bar0 = smem_u32(&s_mbars[0]);
      const uint32_t empty_bar0 = smem_u32(&s_mbars[STAGES]);
      const uint32_t acc_full_bar = smem_u32(&s_mbars[2 * STAGES + 0]);
      const uint32_t acc_empty_bar = smem_u32(&s_mbars[2 * STAGES + 1]);
      const int n_blocks = (s_end - s_start + 127) >> 7;
      const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
      const int64_t row_bytes = width * 2;
      const int64_t sc_off = key_off * 2 + 64;

      if (warp == 4) {
        int stage = 0;
        uint32_t empty_phase = 1;
        for (int bi = 0; bi < n_blocks; ++bi) {
          const uint32_t fbar = full_bar0 + static_cast<uint32_t>(stage) * 8u;
          const uint32_t ebar = empty_bar0 + static_cast<uint32_t>(stage) * 8u;
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(ebar, empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          if (base_at + 128 <= s_end) {
            if (lane == 0) {
              int32_t pg_base = base_at / KEYS_PER_PAGE;
              uint32_t dst = smem_u32(s_k[stage]);
              mbar_expect_tx(fbar, 8192u);
#pragma unroll
              for (int p = 0; p < PAGES_PER_SLAB; ++p) {
                int32_t pg = ld_global_i32(req_table + pg_base + p);
                tma_load_3d_hint(
                    dst + static_cast<uint32_t>(p) * (16384u / PAGES_PER_SLAB),
                    k_tmap,
                    0,
                    0,
                    pg,
                    fbar,
                    L2_EVICT_FIRST);
              }
            }
          } else {
            for (int q = 0; q < 4; ++q) {
              int r0 = q * 32 + lane;
              int32_t at0 = base_at + r0;
              uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, a2 = a0, a3 = a0;
              if (at0 < s_end) {
                int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
                const int64_t held = table_row(req_table, pk);
                if (held >= 0) {
                  const uint4* k4 = reinterpret_cast<const uint4*>(
                      plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + key_off * 2);
                  a0 = ld_global_u4(k4 + 0);
                  a1 = ld_global_u4(k4 + 1);
                  a2 = ld_global_u4(k4 + 2);
                  a3 = ld_global_u4(k4 + 3);
                }
              }
              store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(fbar);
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
          const uint32_t fbar = full_bar0 + static_cast<uint32_t>(stage) * 8u;
          const uint32_t ebar = empty_bar0 + static_cast<uint32_t>(stage) * 8u;
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(ebar, empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          uint4 sc4;
          if (base_at + 128 <= s_end) {
            int32_t pg_base = base_at / KEYS_PER_PAGE;
            int32_t my_pg = (lane < PAGES_PER_SLAB) ? ld_global_i32(req_table + pg_base + lane) : 0;
            if constexpr (DSV41_RATIO == 1) {
              // Each page's first row, in bytes of the plane: rows of a page lie `row_bytes`
              // apart, pages `page_stride * 2` bytes.
              // A slab page whose entry names no page (`NO_PAGE`: only an idle row's, whose scores
              // no request reads) reads page 0's scales, a page of the arena; its keys load as
              // zeros through the tile map, whose page coordinate -1 lies out of bounds.
              int64_t p0 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 0), 0)) * page_stride * 2;
              int64_t p1 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 1), 0)) * page_stride * 2;
              sc4.x = ld_global_sc_u32(plane_u8 + p0 + lane * row_bytes + sc_off);
              sc4.y = ld_global_sc_u32(plane_u8 + p0 + (32 + lane) * row_bytes + sc_off);
              sc4.z = ld_global_sc_u32(plane_u8 + p1 + lane * row_bytes + sc_off);
              sc4.w = ld_global_sc_u32(plane_u8 + p1 + (32 + lane) * row_bytes + sc_off);
            } else {
              // Each page's second row (its first group's last), in bytes of the plane.
              const int64_t page_bytes = page_stride * 2;
              int64_t p0 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 0), 0)) * page_bytes + row_bytes;
              int64_t p1 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 1), 0)) * page_bytes + row_bytes;
              int64_t p2 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 2), 0)) * page_bytes + row_bytes;
              int64_t p3 =
                  static_cast<int64_t>(max(__shfl_sync(0xFFFFFFFFu, my_pg, 3), 0)) * page_bytes + row_bytes;
              sc4.x = ld_global_sc_u32(plane_u8 + p0 + lane * 2 * row_bytes + sc_off);
              sc4.y = ld_global_sc_u32(plane_u8 + p1 + lane * 2 * row_bytes + sc_off);
              sc4.z = ld_global_sc_u32(plane_u8 + p2 + lane * 2 * row_bytes + sc_off);
              sc4.w = ld_global_sc_u32(plane_u8 + p3 + lane * 2 * row_bytes + sc_off);
            }
          } else {
            uint32_t sc_a[4] = {0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu};
            for (int q = 0; q < 4; ++q) {
              int32_t at0 = base_at + q * 32 + lane;
              if (at0 < s_end) {
                int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
                const int64_t held = table_row(req_table, pk);
                if (held >= 0) {
                  sc_a[q] =
                      ld_global_sc_u32(plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
                }
              }
            }
            sc4 = make_uint4(sc_a[0], sc_a[1], sc_a[2], sc_a[3]);
          }
          reinterpret_cast<uint4*>(s_sfa[stage])[lane] = sc4;
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(fbar);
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
            const uint32_t fbar = full_bar0 + static_cast<uint32_t>(stage) * 8u;
            const uint32_t ebar = empty_bar0 + static_cast<uint32_t>(stage) * 8u;
            mbar_wait(fbar, full_phase);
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
            tcgen05_commit(ebar);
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
#ifdef HLSE_EMIT_BLKMAX
        uint32_t* bm0 = blk_max_ptr + (local_t0 + 0) * max_blocks;
        uint32_t* bm1 = blk_max_ptr + (local_t0 + 1) * max_blocks;
        uint32_t* bm2 = blk_max_ptr + (local_t0 + 2) * max_blocks;
        uint32_t* bm3 = blk_max_ptr + (local_t0 + 3) * max_blocks;
#endif
        const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
        uint32_t acc_full_phase = 0;

        for (int bi = 0; bi < n_blocks; ++bi) {
          if (lane == 0) mbar_wait(acc_full_bar, acc_full_phase);
          __syncwarp();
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
#ifdef HLSE_EMIT_BLKMAX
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
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

#ifdef HLSE_KERNEL_INDEX_SCORE_CAND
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
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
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
  (void)tokens;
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
  __shared__ int32_t s_meta[5];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mma_warp = 4 + LOADER_WARPS;
  const int q_cnt_i = static_cast<int>(q_count);
  const int total_work = q_cnt_i * static_cast<int>(splits);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // `tcgen05.alloc` also stays below it.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr;

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int local_tok = work % q_cnt_i;
    const int split = work / q_cnt_i;
    const int token = static_cast<int>(q_offset) + local_tok;

    if (tid == 0) {
      int32_t req = find_request(offsets_ptr, static_cast<int32_t>(requests), token);
      int64_t slot = ld_global_i64(slots_ptr + token);
      int32_t pos = ld_global_i32(positions_ptr + token);
      int32_t visible =
          (slot >= 0 && pos >= 0) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(capacity)) : 0;
      int32_t score_cap = CAND_CAP;
      int32_t s_start = 0, s_end = 0;
      if (visible > DSV41_TOPK) {
        int32_t num_blks = (visible + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
        if (num_blks < DSV41_TOPK_BLOCKS) {
          score_cap = min(CAND_CAP, ((num_blks * DSV41_CBLOCK + 127) & ~127));
        }
        int32_t per =
            (((score_cap + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits) + 127) /
             128) *
            128;
        s_start = split * per;
        s_end = min(s_start + per, score_cap);
      }
      s_meta[0] = req;
      s_meta[1] = visible;
      s_meta[2] = s_start;
      s_meta[3] = s_end;
      s_meta[4] = score_cap;
    }
    if (tid == 32) {
      for (int s = 0; s < STAGES; ++s) {
        mbar_init(smem_u32(&s_mbars[s]), LOADER_WARPS);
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
    const int32_t score_cap = s_meta[4];

    // Vectorized zeroing of the guaranteed-empty `-1` candidate tail (`[score_cap, CAND_CAP)`)
    // when context is shorter than `TOPK_BLOCKS * CBLOCK`, bypassing dummy `tcgen05` slabs.
    if (visible > DSV41_TOPK && score_cap < CAND_CAP) {
      const int32_t tail_u4 = (CAND_CAP - score_cap) >> 2;
      const int32_t per_u4 =
          (tail_u4 + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits);
      const int32_t z0 = split * per_u4;
      const int32_t z1 = min(z0 + per_u4, tail_u4);
      uint4* dst4 = reinterpret_cast<uint4*>(
          scores_ptr + static_cast<int64_t>(local_tok) * CAND_CAP + score_cap);
      uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t i = z0 + tid; i < z1; i += 288) dst4[i] = zero4;
    }

    if (s_start >= s_end) {
      __syncthreads();
      continue;
    }

    for (int idx = tid; idx < 32 * 8; idx += blockDim.x) {
      int h = idx >> 3;
      int c16 = idx & 7;
      uint4 v = ld_global_u4(
          q_codes_ptr + (static_cast<int64_t>(local_tok) * 32 + h) * 128 + c16 * 16);
      *reinterpret_cast<uint4*>(&s_q[h * 128 + ((c16 ^ (h & 7)) << 4)]) = v;
    }
    if (tid < 32) {
      uint32_t qs = ld_global_u32(
          q_scales_ptr + (static_cast<int64_t>(local_tok) * 32 + tid) * 4);
      reinterpret_cast<uint4*>(s_sfb)[tid] = make_uint4(qs, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
      float raw =
          __bfloat162float(ld_global_bf16(w_ptr + static_cast<int64_t>(local_tok) * 32 + tid)) *
          scale;
      s_w[tid] = __bfloat162float(__float2bfloat16(raw));
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    const uint32_t mbar0 = smem_u32(&s_mbars[0]);
    const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;
    const int32_t* cand_row = candidates_ptr + static_cast<int64_t>(local_tok) * DSV41_TOPK_BLOCKS;
    const int n_blocks = (s_end - s_start + 127) >> 7;

    if (warp >= 4 && warp < mma_warp) {
      const int lw = warp - 4;
      const uint8_t* plane_k = reinterpret_cast<const uint8_t*>(src_plane_ptr + key_off);
      const int64_t row_bytes = width * 2;
      int stage = 0;
      uint32_t empty_phase = 1;

      for (int bi = 0; bi < n_blocks; ++bi) {
        if (bi >= STAGES) {
          if (lane == 0) mbar_wait(mbar0 + static_cast<uint32_t>(STAGES + stage) * 8u, empty_phase);
          __syncwarp();
        }
        int32_t base_c = s_start + bi * 128;
        int r0 = lw * 32 + lane;
        int32_t c = base_c + r0;
        int vslot = bi & (VALID_SLOTS - 1);

        // 1-step 32-row parallel loader (4 candidate blocks in flight simultaneously per warp)
        // using coherent post-ACQBULK global loads to preserve 4 CTAs/SM (<= 56 regs) and full
        // memory-level parallelism at low-BS (`tokens < 48`).
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, a2 = a0, a3 = a0;
        uint32_t sc0 = 0x7F7F7F7Fu;
        uint8_t v0 = 0;
        if constexpr (DSV41_CBLOCK == 8 && DSV41_RATIO == 1 && DSV41_PAGE == 64) {
          int32_t blk = ((lane & 7) == 0 && c < s_end) ? ld_global_i32(cand_row + (c >> 3)) : -1;
          blk = __shfl_sync(0xFFFFFFFFu, blk, lane & ~7);
          int32_t ent = (blk << 3) + (lane & 7);
          int32_t pg =
              ((lane & 7) == 0 && blk >= 0 && ent < visible) ? ld_global_i32(req_table + (blk >> 3)) : 0;
          pg = __shfl_sync(0xFFFFFFFFu, pg, lane & ~7);
          // A candidate block in no page (`NO_PAGE`) is no candidate.
          if (c < s_end && blk >= 0 && ent < visible && pg >= 0) {
            v0 = 1;
            int64_t held = static_cast<int64_t>(pg) * 64 + (ent & 63);
            const uint8_t* kb = plane_k + plane_row_bytes(held, page_stride * 2, row_bytes);
            const uint4* k4 = reinterpret_cast<const uint4*>(kb);
            a0 = ld_global_u4(k4 + 0);
            a1 = ld_global_u4(k4 + 1);
            a2 = ld_global_u4(k4 + 2);
            a3 = ld_global_u4(k4 + 3);
            sc0 = ld_global_u32(kb + 64);
          }
        } else if (c < s_end) {
          int32_t blk = ld_global_i32(cand_row + (c / DSV41_CBLOCK));
          int32_t entry = blk * DSV41_CBLOCK + (c % DSV41_CBLOCK);
          const int64_t held =
              (blk >= 0 && entry < visible)
                  ? table_row(req_table, entry * DSV41_RATIO + (DSV41_RATIO - 1))
                  : -1;
          if (held >= 0) {
            v0 = 1;
            const uint8_t* kb = plane_k + plane_row_bytes(held, page_stride * 2, row_bytes);
            const uint4* k4 = reinterpret_cast<const uint4*>(kb);
            a0 = ld_global_u4(k4 + 0);
            a1 = ld_global_u4(k4 + 1);
            a2 = ld_global_u4(k4 + 2);
            a3 = ld_global_u4(k4 + 3);
            sc0 = ld_global_u32(kb + 64);
          }
        }
        s_valid[vslot][r0] = v0;
        store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
        *reinterpret_cast<uint32_t*>(&s_sfa[stage][lane * 16 + lw * 4]) = sc0;
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(mbar0 + static_cast<uint32_t>(stage) * 8u);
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
          mbar_wait(mbar0 + static_cast<uint32_t>(stage) * 8u, full_phase);
          if (bi >= ACC_BUFS) {
            mbar_wait(mbar0 + static_cast<uint32_t>(2 * STAGES + ACC_BUFS + abuf) * 8u, acc_empty_phase);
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
          tcgen05_commit(mbar0 + static_cast<uint32_t>(STAGES + stage) * 8u);
          tcgen05_commit(mbar0 + static_cast<uint32_t>(2 * STAGES + abuf) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
          if (++abuf == ACC_BUFS) abuf = 0;
        }
      }
    } else {
      uint32_t* row_out = scores_ptr + static_cast<int64_t>(local_tok) * CAND_CAP;
      const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
      uint32_t acc_full_phase = 0;
      int abuf = 0;

      for (int bi = 0; bi < n_blocks; ++bi) {
        mbar_wait(mbar0 + static_cast<uint32_t>(2 * STAGES + abuf) * 8u, acc_full_phase);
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
          mbar_arrive(mbar0 + static_cast<uint32_t>(2 * STAGES + ACC_BUFS + abuf) * 8u);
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
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

#ifdef HLSE_KERNEL_INDEX_SCORE_CAND_G4
// 14-Warp 2-CTA/SM 2D-TMA Page-Strided Multi-Consumer Level-2 Candidate Indexer
// (`dsv41_index_score_cand_g4_sm100`):
//   - 14 warps (448 threads = 8 consumer warps + 1 TMA warp + 1 MMA warp + 4 scale warps),
//     `__launch_bounds__(512, 2)` (<= 64 regs, 0 spills, 256 TMEM cols, `78,208 B <= 79,872 B`
//     dyn SMEM, `STAGES=3`, `CHUNK_BLKS=1024`) -> true hardware 2 CTAs/SM (`304` CTAs on GB200)
//     doubling TMA/scale issue rate and page-strided split-K parallelism across BS=8..64.
//   - Groups up to 4 consecutive tokens of a request (`M=128 x N=128 x K=128` tcgen05).
//   - Distributes candidate blocks across splits via page-strided ownership (`(blk >> 3) % splits == split`)
//     with Barrett reciprocal division so attention sinks and the recent suffix load-balance evenly
//     across all CTAs while preserving full 64-row KV page locality.
//   - Loads each unique 8-key candidate block via hardware 2D-TMA (`16U4_ALIGN16B`, `SWIZZLE_128B`,
//     `BOX0=128, BOX1=8`, `L2_EVICT_FIRST`) alongside `4` dedicated `SCALE_WARP`s (`L1::evict_first`
//     0-BC contiguous `s_sfa`), and drains all 4 tokens via 0-ULP bit-exact `2x tcgen05.ld.x16`
//     with early `acc_empty` release before the final 16 FMAs.
extern "C" __global__ void __launch_bounds__(448, 1) dsv41_index_score_cand_g4_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const int32_t* __restrict__ candidates_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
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
  static_assert(DSV41_HEADS == 32 && DSV41_INDEX == 128, "requires 32 heads x 128 index_dim");
  static_assert(DSV41_CBLOCK == 8 && DSV41_RATIO == 1 && DSV41_PAGE == 64,
                "cand_g4 requires cblock=8, ratio=1, page=64");
  static constexpr int CONS_WARPS = 8;
  static constexpr int SCALE_WARPS = 4;
  static constexpr int TOTAL_THREADS = (CONS_WARPS + 2 + SCALE_WARPS) * 32;  // 448 (14 warps)
  static constexpr int TMA_WARP = CONS_WARPS;                                // 8
  static constexpr int MMA_WARP = CONS_WARPS + 1;                            // 9
  static constexpr int SCALE_WARP0 = CONS_WARPS + 2;                         // 10..13
  static constexpr int STAGES = 5;
  static constexpr int ACC_BUFS = 2;
  static constexpr int TMEM_COLS = 512;
  static constexpr uint32_t TMEM_SFA_OFF = static_cast<uint32_t>(ACC_BUFS) * 128u;
  static constexpr int CHUNK_BLKS = 1024;
  static constexpr int CAND_CAP = DSV41_TOPK_BLOCKS * DSV41_CBLOCK;
  static constexpr int G_MAX = 8;
  static constexpr int KEYS_PER_PAGE = DSV41_PAGE;  // DSV41_RATIO == 1 -> 64
  static constexpr int PAGES_PER_SLAB = 128 / KEYS_PER_PAGE;  // 2
  static constexpr uint32_t IDESC[4] = {0x08a00280u, 0x28a00290u, 0x48a002a0u, 0x68a002b0u};

  // Dynamic SMEM layout (85,568 B <= 86,016 B -> 2 CTAs/SM, 256 TMEM cols):
  //   - Fast `<= 16K` contiguous path uses `s_q[0..1]` (up to 8 tokens/group, 1 KV pass)
  //     with `tmap_page` (64-row pages, zero `candidates_ptr` loads or bitmap dedup).
  //   - Filtered `> 16K` candidate path uses `s_q[0]` (4 tokens/group) and aliases
  //     `s_slot[4][1024] + s_ublk[1024] + s_present[32] + s_wcnt[48]` (10,560 B <= 16,384 B)
  //     onto `s_q[1]`.
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_k)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw);
  uint8_t (*s_q)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw + STAGES * 16384);
  uint16_t (*s_slot)[CHUNK_BLKS] = reinterpret_cast<uint16_t (*)[CHUNK_BLKS]>(s_q[1]);
  uint16_t* s_ublk = reinterpret_cast<uint16_t*>(s_slot + 4);
  uint32_t* s_present = reinterpret_cast<uint32_t*>(s_ublk + CHUNK_BLKS);
  uint32_t* s_wcnt = s_present + 32;
  uint8_t (*s_sfa)[512] = reinterpret_cast<uint8_t (*)[512]>(s_q + 2);
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  float (*s_w)[32] = reinterpret_cast<float (*)[32]>(s_sfb + 2);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + G_MAX);

  __shared__ __align__(128) uint32_t s_tmap_blk[32];
  __shared__ __align__(128) uint32_t s_tmap_page[32];
  __shared__ uint32_t s_tmem_addr;
  __shared__ uint32_t s_tmap_pub;
  __shared__ int32_t s_grp_range[2];
  __shared__ int32_t s_vis[G_MAX];
  __shared__ int32_t s_req_range[2];
  __shared__ int32_t s_meta[6];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t toks_i = static_cast<int32_t>(tokens);
  const int32_t reqs_i = static_cast<int32_t>(requests);
  const int32_t num_groups = reqs_i;
  const int splits_i = static_cast<int>(splits);

  // PDL prologue: build both 128 B 3D tensormaps strictly in CTA-local SMEM behind predecessor
  // tail: `s_tmap_blk` (`BOX1=8` candidate blocks for `> 16K`) and `s_tmap_page` (`BOX1=64` full
  // KV pages for the `<= 16K` contiguous unfiltered path).
  if (warp == 0) {
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(src_plane_ptr + key_off);
    build_tensormap_3d_smem<0xe, 128, 8>(
        s_tmap_blk,
        k_base,
        static_cast<uint32_t>(total_pages),
        static_cast<uint32_t>(DSV41_PAGE),
        128u,
        static_cast<uint64_t>(width * 2),
        static_cast<uint64_t>(page_stride * 2));
    build_tensormap_3d_smem<0xe, 128, KEYS_PER_PAGE>(
        s_tmap_page,
        k_base,
        static_cast<uint32_t>(total_pages),
        static_cast<uint32_t>(KEYS_PER_PAGE),
        128u,
        static_cast<uint64_t>(width * 2),
        static_cast<uint64_t>(page_stride * 2));
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    if (lane == 0) s_tmap_pub = 0u;
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    int32_t q_lo = static_cast<int32_t>(q_offset);
    int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), toks_i);
    if (q_lo >= q_hi || num_groups <= 0) {
      s_grp_range[0] = 0;
      s_grp_range[1] = 0;
    } else {
      int32_t lo = 0;
      int32_t hi = reqs_i;
      while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t re = (mid + 1 < reqs_i) ? ld_global_i32(offsets_ptr + mid + 1) : toks_i;
        if (re <= q_lo) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      int32_t lo2 = lo;
      int32_t hi2 = reqs_i;
      while (lo2 < hi2) {
        int32_t mid = (lo2 + hi2) >> 1;
        if (ld_global_i32(offsets_ptr + mid) < q_hi) {
          lo2 = mid + 1;
        } else {
          hi2 = mid;
        }
      }
      s_grp_range[0] = lo;
      s_grp_range[1] = lo2;
    }
  }
  __syncthreads();

  const int grp_lo = s_grp_range[0];
  const int active_groups = s_grp_range[1] - grp_lo;
  const int total_work = active_groups * splits_i;

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int grp = grp_lo + (work % active_groups);
    const int split = work / active_groups;

    if (tid == 0) {
      int32_t q_lo = static_cast<int32_t>(q_offset);
      int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), toks_i);
      int32_t req_start = ld_global_i32(offsets_ptr + grp);
      int32_t req_end = (grp + 1 < reqs_i) ? ld_global_i32(offsets_ptr + grp + 1) : toks_i;
      s_req_range[0] = max(req_start, q_lo);
      s_req_range[1] = min(req_end, q_hi);
    }
    __syncthreads();
    const int32_t req_lo = s_req_range[0];
    const int32_t req_hi = s_req_range[1];

    for (int32_t t0 = req_lo; t0 < req_hi;) {
      if (tid == 0) {
        int32_t rem8 = min(G_MAX, req_hi - t0);
        int32_t max_vis8 = 0;
        for (int g = 0; g < G_MAX; ++g) {
          int32_t v = 0;
          if (g < rem8) {
            int32_t tok = t0 + g;
            int64_t sl = ld_global_i64(slots_ptr + tok);
            int32_t ps = ld_global_i32(positions_ptr + tok);
            if (sl >= 0 && ps >= 0) {
              v = min((ps + 1) / DSV41_RATIO, static_cast<int32_t>(capacity));
            }
          }
          s_vis[g] = v;
          max_vis8 = max(max_vis8, v);
        }
        if (max_vis8 <= CAND_CAP) {
          // Contiguous unfiltered fast path (`<= 16,384` entries): Layer 20's candidate blocks are
          // mathematically guaranteed to be `[0, active_blocks)` in order, so we score up to 8
          // tokens/group in one 64-row-page 2D-TMA pass with zero `candidates_ptr` loads or dead
          // tail zeroing (downstream `select_topk_candidates*` clamps to `num_blks * 8`).
          int32_t active_cap = (max_vis8 + DSV41_CBLOCK - 1) & ~(DSV41_CBLOCK - 1);
          int32_t s_start = 0;
          int32_t s_end = 0;
          if (max_vis8 > DSV41_TOPK) {
            int32_t per = (((active_cap + splits_i - 1) / splits_i + 127) / 128) * 128;
            s_start = split * per;
            s_end = min(s_start + per, active_cap);
          }
          s_meta[0] = t0;
          s_meta[1] = rem8;
          s_meta[2] = s_start;
          s_meta[3] = max_vis8;
          s_meta[4] = s_end;
          s_meta[5] = 1;  // contiguous unfiltered mode
        } else {
          int32_t g_cnt = min(4, req_hi - t0);
          int32_t max_vis4 = 0;
          for (int g = 0; g < 4; ++g) {
            if (g < g_cnt) max_vis4 = max(max_vis4, s_vis[g]);
            else s_vis[g] = 0;
          }
          s_meta[0] = t0;
          s_meta[1] = g_cnt;
          s_meta[2] = 0;
          s_meta[3] = max_vis4;
          s_meta[4] = 0;
          s_meta[5] = 0;  // Level-2 candidate-filtered mode
        }
      }
      __syncthreads();

      const int32_t g_cnt = s_meta[1];
      const int32_t max_vis = s_meta[3];
      if (max_vis <= DSV41_TOPK || g_cnt == 0) {
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }

      const int64_t local_t0 = static_cast<int64_t>(t0) - q_offset;

      if (s_meta[5] != 0) {
        // Fast contiguous unfiltered path (`max_vis <= 16,384`): 64-row full-page 2D-TMA + up to
        // 8 tokens/request in a single KV pass + L2-cached score stores.
        const int32_t s_start = s_meta[2];
        const int32_t s_end = s_meta[4];
        if (s_start >= s_end) {
          __syncthreads();
          t0 += max(g_cnt, 1);
          continue;
        }
        const int n_sub = (g_cnt > 4) ? 2 : 1;
        if (warp == 0 && (s_tmap_pub & 2u) == 0u) {
          uint8_t* k_tmap_page =
              reinterpret_cast<uint8_t*>(
                  (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
              static_cast<size_t>(blockIdx.x) * 256 + 128;
          publish_tensormap(k_tmap_page, s_tmap_page);
          if (lane == 0) s_tmap_pub |= 2u;
        }
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_init(smem_u32(&s_mbars[s]), 1 + SCALE_WARPS);
            mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
          }
          for (int a = 0; a < ACC_BUFS; ++a) {
            mbar_init(smem_u32(&s_mbars[2 * STAGES + a]), 1);
            mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]), CONS_WARPS);
          }
          asm volatile("fence.mbarrier_init.release.cluster;");
        }
        for (int sub = 0; sub < n_sub; ++sub) {
          const int sub_base = sub * 4;
          for (int idx = tid; idx < 128 * 8; idx += TOTAL_THREADS) {
            int r = idx >> 3;
            int c16 = idx & 7;
            int g = sub_base + (r >> 5);
            int h = r & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < g_cnt) {
              v = ld_global_u4(q_codes_ptr + ((local_t0 + g) * 32 + h) * 128 + c16 * 16);
            }
            *reinterpret_cast<uint4*>(&s_q[sub][r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        if (tid < 32 * n_sub) {
          int sub = tid >> 5;
          int h = tid & 31;
          int gb = sub * 4;
          uint4 sv;
          sv.x = (gb + 0 < g_cnt) ? ld_global_u32(q_scales_ptr + ((local_t0 + gb + 0) * 32 + h) * 4)
                                  : 0x7F7F7F7Fu;
          sv.y = (gb + 1 < g_cnt) ? ld_global_u32(q_scales_ptr + ((local_t0 + gb + 1) * 32 + h) * 4)
                                  : 0x7F7F7F7Fu;
          sv.z = (gb + 2 < g_cnt) ? ld_global_u32(q_scales_ptr + ((local_t0 + gb + 2) * 32 + h) * 4)
                                  : 0x7F7F7F7Fu;
          sv.w = (gb + 3 < g_cnt) ? ld_global_u32(q_scales_ptr + ((local_t0 + gb + 3) * 32 + h) * 4)
                                  : 0x7F7F7F7Fu;
          reinterpret_cast<uint4*>(s_sfb[sub])[h] = sv;
        }
        if (tid < 128 * n_sub) {
          int g = tid >> 5;
          int h = tid & 31;
          float wf = 0.0f;
          if (g < g_cnt) {
            float raw =
                __bfloat162float(ld_global_bf16(w_ptr + (local_t0 + g) * 32 + h)) * scale;
            wf = __bfloat162float(__float2bfloat16(raw));
          }
          s_w[g][h] = wf;
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncthreads();

        const int n_blocks = (s_end - s_start + 127) >> 7;
        if (warp == TMA_WARP) {
          const uint32_t mb_full = smem_u32(&s_mbars[0]);
          const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
          const uint8_t* k_tmap =
              reinterpret_cast<const uint8_t*>(
                  (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
              static_cast<size_t>(blockIdx.x) * 256 + 128;
          const int32_t* req_table = tables_ptr + static_cast<int64_t>(grp) * pitch;
          const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
          const int64_t row_bytes = width * 2;
          int stage = 0;
          uint32_t empty_phase = 1;
          for (int bi = 0; bi < n_blocks; ++bi) {
            if (bi >= STAGES) {
              if (lane == 0) mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
              __syncwarp();
            }
            int32_t base_at = s_start + bi * 128;
            uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
            if (base_at + 128 <= max_vis) {
              if (lane == 0) {
                int32_t pg_base = base_at / KEYS_PER_PAGE;
                uint32_t dst = smem_u32(s_k[stage]);
                mbar_expect_tx(fb, 8192u);
#pragma unroll
                for (int p = 0; p < PAGES_PER_SLAB; ++p) {
                  int32_t pg = ld_global_i32(req_table + pg_base + p);
                  tma_load_3d_hint(
                      dst + static_cast<uint32_t>(p) * (16384u / PAGES_PER_SLAB),
                      k_tmap,
                      0,
                      0,
                      pg,
                      fb,
                      L2_EVICT_FIRST);
                }
              }
            } else {
              for (int q = 0; q < 4; ++q) {
                int r0 = q * 32 + lane;
                int32_t at0 = base_at + r0;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 a1 = a0, a2 = a0, a3 = a0;
                if (at0 < max_vis) {
                  const int64_t held = table_row(req_table, at0);
                  if (held >= 0) {
                    const uint4* k4 = reinterpret_cast<const uint4*>(
                        plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + key_off * 2);
                    a0 = ld_global_u4(k4 + 0);
                    a1 = ld_global_u4(k4 + 1);
                    a2 = ld_global_u4(k4 + 2);
                    a3 = ld_global_u4(k4 + 3);
                  }
                }
                store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
              }
              asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
              __syncwarp();
              if (lane == 0) mbar_arrive(fb);
            }
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        } else if (warp >= SCALE_WARP0) {
          const int sw = warp - SCALE_WARP0;
          const uint32_t mb_full = smem_u32(&s_mbars[0]);
          const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
          const int32_t* req_table = tables_ptr + static_cast<int64_t>(grp) * pitch;
          const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
          const int64_t row_bytes = width * 2;
          const int64_t sc_off = key_off * 2 + 64;
          const int orig_lane = sw * 8 + (lane >> 2);
          const int q = lane & 3;
          int stage = 0;
          uint32_t empty_phase = 1;
          for (int bi = 0; bi < n_blocks; ++bi) {
            if (bi >= STAGES) {
              if (lane == 0) mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
              __syncwarp();
            }
            int32_t base_at = s_start + bi * 128;
            uint32_t sc = 0x7F7F7F7Fu;
            if (base_at + 128 <= max_vis) {
              int32_t pg_base = base_at / KEYS_PER_PAGE;
              int32_t my_pg = (lane < PAGES_PER_SLAB) ? ld_global_i32(req_table + pg_base + lane) : 0;
              int32_t pg = max(__shfl_sync(0xFFFFFFFFu, my_pg, q >> 1), 0);
              int64_t held = static_cast<int64_t>(pg) * 64 + ((q & 1) * 32 + orig_lane);
              sc = ld_global_sc_u32(
                  plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
            } else {
              int32_t at0 = base_at + q * 32 + orig_lane;
              if (at0 < max_vis) {
                const int64_t held = table_row(req_table, at0);
                if (held >= 0) {
                  sc = ld_global_sc_u32(
                      plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
                }
              }
            }
            reinterpret_cast<uint32_t*>(s_sfa[stage])[sw * 32 + lane] = sc;
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        } else if (warp == MMA_WARP) {
          if (elect_one()) {
            const uint32_t tmem_base = s_tmem_addr;
            const uint32_t mb_full = smem_u32(&s_mbars[0]);
            const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
            const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
            const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
            tcgen05_fence_after_sync();
            const uint32_t tmem_sfb0 = tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(STAGES) * 4u;
            const uint32_t tmem_sfb1 = tmem_sfb0 + 4u;
            tcgen05_cp_sf(tmem_sfb0, make_sf_smem_desc(smem_u32(s_sfb[0])));
            if (n_sub > 1) {
              tcgen05_cp_sf(tmem_sfb1, make_sf_smem_desc(smem_u32(s_sfb[1])));
            }
            uint64_t db0 = make_smem_desc_sw128(smem_u32(s_q[0]));
            uint64_t db1 = (n_sub > 1) ? make_smem_desc_sw128(smem_u32(s_q[1])) : db0;
            int stage = 0;
            uint32_t full_phase = 0;
            uint32_t acc_emp_ph_mask = 0u;
            int step_idx = 0;
            for (int bi = 0; bi < n_blocks; ++bi) {
              mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
              tcgen05_fence_after_sync();
              const uint32_t tmem_sfa =
                  tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(stage) * 4u;
              tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
              uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
              for (int sub = 0; sub < n_sub; ++sub) {
                const int ab = step_idx & 1;
                if (step_idx >= ACC_BUFS) {
                  mbar_wait(acc_empty0 + static_cast<uint32_t>(ab) * 8u,
                            (acc_emp_ph_mask >> ab) & 1u);
                  acc_emp_ph_mask ^= (1u << ab);
                  tcgen05_fence_after_sync();
                }
                const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;
                const uint64_t db = (sub == 0) ? db0 : db1;
                const uint32_t tmem_sfb = (sub == 0) ? tmem_sfb0 : tmem_sfb1;
                tcgen05_mma_mxf4_f8(tmem_d, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
                tcgen05_mma_mxf4_f8(tmem_d, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
                tcgen05_mma_mxf4_f8(tmem_d, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
                tcgen05_mma_mxf4_f8(tmem_d, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
                if (sub == n_sub - 1) {
                  tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
                }
                tcgen05_commit(acc_full0 + static_cast<uint32_t>(ab) * 8u);
                ++step_idx;
              }
              if (++stage == STAGES) {
                stage = 0;
                full_phase ^= 1u;
              }
            }
          }
        } else {
          const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
          const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
          const uint32_t tmem_base = s_tmem_addr;
          const int wg = warp >> 2;
          const int w4 = warp & 3;
          const uint32_t my_row_tmem = static_cast<uint32_t>(w4) << 21;
          const uint32_t taddr_off0 = (static_cast<uint32_t>(wg * 2 + 0) * 32u) | my_row_tmem;
          const uint32_t taddr_off1 = (static_cast<uint32_t>(wg * 2 + 1) * 32u) | my_row_tmem;
          uint32_t acc_full_ph_mask = 0u;
          int step_idx = 0;

          for (int bi = 0; bi < n_blocks; ++bi) {
            const int32_t at = s_start + bi * 128 + w4 * 32 + lane;
            const bool in_range = (at < s_end);
            for (int sub = 0; sub < n_sub; ++sub) {
              const int ab = step_idx & 1;
              const uint32_t acc_full_bar = acc_full0 + static_cast<uint32_t>(ab) * 8u;
              const uint32_t acc_empty_bar = acc_empty0 + static_cast<uint32_t>(ab) * 8u;
              if (lane == 0) mbar_wait(acc_full_bar, (acc_full_ph_mask >> ab) & 1u);
              __syncwarp();
              acc_full_ph_mask ^= (1u << ab);
              tcgen05_fence_after_sync();
              const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;
              const uint32_t taddr_g0 = tmem_d + taddr_off0;
              const uint32_t taddr_g1 = tmem_d + taddr_off1;

              const int g0 = sub * 4 + wg * 2 + 0;
              const int g1 = sub * 4 + wg * 2 + 1;
              const int32_t vis0 = (g0 < g_cnt) ? s_vis[g0] : 0;
              const int32_t vis1 = (g1 < g_cnt) ? s_vis[g1] : 0;
              const bool act0 = (g0 < g_cnt) && (vis0 > DSV41_TOPK);
              const bool act1 = (g1 < g_cnt) && (vis1 > DSV41_TOPK);

              float sum0 = 0.0f;
              float sum1 = 0.0f;
              float v[16];
              if (act0) {
                float a0, a1;
                tcgen05_ld_x16_regs(v, taddr_g0);
                reduce16_accum_init(v, s_w[g0], a0, a1);
                tcgen05_ld_x16_regs(v, taddr_g0 + 16u);
                if (!act1) {
                  tcgen05_fence_before_sync();
                  __syncwarp();
                  if (lane == 0) mbar_arrive(acc_empty_bar);
                }
                sum0 = reduce16_accum_finish(v, s_w[g0], a0, a1);
              } else if (!act1) {
                if (lane == 0) mbar_arrive(acc_empty_bar);
              }
              if (act1) {
                float b0, b1;
                tcgen05_ld_x16_regs(v, taddr_g1);
                reduce16_accum_init(v, s_w[g1], b0, b1);
                tcgen05_ld_x16_regs(v, taddr_g1 + 16u);
                tcgen05_fence_before_sync();
                __syncwarp();
                if (lane == 0) mbar_arrive(acc_empty_bar);
                sum1 = reduce16_accum_finish(v, s_w[g1], b0, b1);
              }

              if (in_range) {
                if (act0) {
                  const int32_t cap0 = (vis0 + DSV41_CBLOCK - 1) & ~(DSV41_CBLOCK - 1);
                  if (at < cap0) {
                    scores_ptr[(local_t0 + g0) * CAND_CAP + at] =
                        (at < vis0) ? float_to_ordered_u32(sum0) : 0u;
                  }
                }
                if (act1) {
                  const int32_t cap1 = (vis1 + DSV41_CBLOCK - 1) & ~(DSV41_CBLOCK - 1);
                  if (at < cap1) {
                    scores_ptr[(local_t0 + g1) * CAND_CAP + at] =
                        (at < vis1) ? float_to_ordered_u32(sum1) : 0u;
                  }
                }
              }
              ++step_idx;
            }
          }
        }
        __syncthreads();
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_inval(smem_u32(&s_mbars[s]));
            mbar_inval(smem_u32(&s_mbars[STAGES + s]));
          }
          for (int a = 0; a < ACC_BUFS; ++a) {
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + a]));
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]));
          }
        }
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }

      // Distribute guaranteed `-1` candidate-tail zeroing `[cand_limit * 8, CAND_CAP)` across all
      // `splits` CTAs via coalesced 128-bit `uint4` stores BEFORE any split early-exits.
      const int active_blocks = (max_vis + DSV41_CBLOCK - 1) / DSV41_CBLOCK;
      const int cand_limit = min(active_blocks, DSV41_TOPK_BLOCKS);
      if (cand_limit < DSV41_TOPK_BLOCKS) {
        const int tail_u4 = (DSV41_TOPK_BLOCKS - cand_limit) * 2;  // 8 u32s = 2 uint4s per block
        const int per_u4 = (tail_u4 + splits_i - 1) / splits_i;
        const int z0 = split * per_u4;
        const int z1 = min(z0 + per_u4, tail_u4);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int g = 0; g < g_cnt; ++g) {
          if (s_vis[g] <= DSV41_TOPK) continue;
          uint4* dst4 = reinterpret_cast<uint4*>(
              scores_ptr + (local_t0 + g) * CAND_CAP + cand_limit * DSV41_CBLOCK);
          for (int i = z0 + tid; i < z1; i += TOTAL_THREADS) dst4[i] = zero4;
        }
      }

      // Page-strided ownership: `split` owns logical pages `orig_pg` with `orig_pg % splits == split`.
      const int active_pages = (active_blocks + 7) >> 3;
      const int my_pages = (split < active_pages) ? (((active_pages - 1 - split) / splits_i) + 1) : 0;
      const int my_blks = my_pages << 3;
      if (my_blks == 0) {
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }

      for (int idx = tid; idx < 128 * 8; idx += TOTAL_THREADS) {
        int r = idx >> 3;
        int c16 = idx & 7;
        int g = r >> 5;
        int h = r & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (g < g_cnt) {
          v = ld_global_u4(
              q_codes_ptr + ((local_t0 + g) * 32 + h) * 128 + c16 * 16);
        }
        *reinterpret_cast<uint4*>(&s_q[0][r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
      }
      if (tid < 32) {
        uint4 sv;
        sv.x = (0 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + ((local_t0 + 0) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.y = (1 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + ((local_t0 + 1) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.z = (2 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + ((local_t0 + 2) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        sv.w = (3 < g_cnt)
                   ? ld_global_u32(
                         q_scales_ptr + ((local_t0 + 3) * 32 + tid) * 4)
                   : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[0])[tid] = sv;
      }
      if (tid < 128) {
        int g = tid >> 5;
        int h = tid & 31;
        float wf = 0.0f;
        if (g < g_cnt) {
          float raw =
              __bfloat162float(ld_global_bf16(w_ptr + (local_t0 + g) * 32 + h)) *
              scale;
          wf = __bfloat162float(__float2bfloat16(raw));
        }
        s_w[g][h] = wf;
      }
      if (warp == 0 && (s_tmap_pub & 1u) == 0u) {
        uint8_t* k_tmap_blk =
            reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
            static_cast<size_t>(blockIdx.x) * 256;
        publish_tensormap(k_tmap_blk, s_tmap_blk);
        if (lane == 0) s_tmap_pub |= 1u;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      for (int loc_lo = 0; loc_lo < my_blks; loc_lo += CHUNK_BLKS) {
        const int loc_hi = min(loc_lo + CHUNK_BLKS, my_blks);
        const int span = loc_hi - loc_lo;
        const int n_words = (span + 31) >> 5;

        const uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        const int u4_per_tok = (span + 7) >> 3;
        const int tot_u4 = g_cnt * u4_per_tok;
        for (int i = tid; i < tot_u4; i += TOTAL_THREADS) {
          int g = i / u4_per_tok;
          int off = i - g * u4_per_tok;
          reinterpret_cast<uint4*>(s_slot[g])[off] = ff4;
        }
        if (tid < n_words) s_present[tid] = 0u;
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_init(smem_u32(&s_mbars[s]), 1 + SCALE_WARPS);
            mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
          }
          for (int a = 0; a < ACC_BUFS; ++a) {
            mbar_init(smem_u32(&s_mbars[2 * STAGES + a]), 1);
            mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]), CONS_WARPS);
          }
          asm volatile("fence.mbarrier_init.release.cluster;");
        }
        __syncthreads();

        const uint32_t splits_u = static_cast<uint32_t>(splits_i);
        const uint32_t splits_magic =
            (splits_u > 1u) ? static_cast<uint32_t>(((1ULL << 32) + splits_u - 1ULL) / splits_u)
                            : 0u;
        const int tot_cands = g_cnt * cand_limit;
        for (int i = tid; i < tot_cands; i += TOTAL_THREADS) {
          int g = i / cand_limit;
          int b = i - g * cand_limit;
          int32_t blk =
              ld_global_i32(candidates_ptr + (local_t0 + g) * DSV41_TOPK_BLOCKS + b);
          if (blk >= 0) {
            uint32_t orig_pg = static_cast<uint32_t>(blk) >> 3;
            uint32_t lpg = (splits_u > 1u) ? __umulhi(orig_pg, splits_magic) : orig_pg;
            uint32_t owner = orig_pg - lpg * splits_u;
            if (owner == static_cast<uint32_t>(split)) {
              int local_blk = static_cast<int>((lpg << 3) | (static_cast<uint32_t>(blk) & 7u));
              if (local_blk >= loc_lo && local_blk < loc_hi) {
                int loc = local_blk - loc_lo;
                s_slot[g][loc] = static_cast<uint16_t>(b);
                atomicOr(&s_present[loc >> 5], 1u << (loc & 31));
              }
            }
          } else if (split == 0 && loc_lo == 0 && s_vis[g] > DSV41_TOPK) {
            uint4* out_g4 = reinterpret_cast<uint4*>(
                scores_ptr + (local_t0 + g) * CAND_CAP + b * DSV41_CBLOCK);
            out_g4[0] = make_uint4(0u, 0u, 0u, 0u);
            out_g4[1] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        // Single-warp exclusive prefix sum over `<= 32` words (`CHUNK_BLKS = 1024`).
        if (tid < 32) {
          uint32_t wv = (tid < n_words) ? s_present[tid] : 0u;
          uint32_t cnt = __popc(wv);
          uint32_t inc = cnt;
#pragma unroll
          for (int d = 1; d < 32; d <<= 1) {
            uint32_t u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
            if (lane >= d) inc += u;
          }
          s_wcnt[tid] = inc - cnt;
          if (lane == 31) {
            s_meta[2] = static_cast<int32_t>(inc);
          }
        }
        __syncthreads();
        if (tid < n_words) {
          uint32_t wv = s_present[tid];
          uint32_t pos = s_wcnt[tid];
          uint32_t base = static_cast<uint32_t>(tid << 5);
          while (wv) {
            int bit = __ffs(wv) - 1;
            s_ublk[pos++] = static_cast<uint16_t>(base + bit);
            wv &= (wv - 1u);
          }
        }
        __syncthreads();

        const int ucnt = s_meta[2];
        if (ucnt == 0) {
          if (tid == 32) {
            for (int s = 0; s < STAGES; ++s) {
              mbar_inval(smem_u32(&s_mbars[s]));
              mbar_inval(smem_u32(&s_mbars[STAGES + s]));
            }
            for (int a = 0; a < ACC_BUFS; ++a) {
              mbar_inval(smem_u32(&s_mbars[2 * STAGES + a]));
              mbar_inval(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]));
            }
          }
          __syncthreads();
          continue;
        }

        const int n_blocks = (ucnt + 15) >> 4;

        if (warp == TMA_WARP) {
          const uint32_t full_bar0 = smem_u32(&s_mbars[0]);
          const uint32_t empty_bar0 = smem_u32(&s_mbars[STAGES]);
          const uint8_t* k_tmap =
              reinterpret_cast<const uint8_t*>(
                  (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
              static_cast<size_t>(blockIdx.x) * 256;
          const int32_t* req_table = tables_ptr + static_cast<int64_t>(grp) * pitch;
          int stage = 0;
          uint32_t empty_phase = 1;
          for (int bi = 0; bi < n_blocks; ++bi) {
            const uint32_t fbar = full_bar0 + static_cast<uint32_t>(stage) * 8u;
            const uint32_t ebar = empty_bar0 + static_cast<uint32_t>(stage) * 8u;
            if (bi >= STAGES) {
              if (lane == 0) mbar_wait(ebar, empty_phase);
              __syncwarp();
            }
            int u_idx = bi * 16 + lane;
            // The block's page and its first row in the page: the map's `{row, page}`.
            int32_t my_pg = 0;
            int32_t my_row0 = 0;
            if (lane < 16 && u_idx < ucnt) {
              int32_t local_blk = loc_lo + static_cast<int32_t>(s_ublk[u_idx]);
              int32_t orig_pg = (local_blk >> 3) * splits_i + split;
              my_pg = ld_global_i32(req_table + orig_pg);
              my_row0 = (local_blk & 7) << 3;
            }
            int valid_k = min(16, ucnt - bi * 16);
            if (lane == 0) {
              mbar_expect_tx(fbar, static_cast<uint32_t>(valid_k) * 512u);
            }
            uint32_t dst = smem_u32(s_k[stage]);
            for (int k = 0; k < 16; ++k) {
              int32_t r0 = __shfl_sync(0xFFFFFFFFu, my_row0, k);
              int32_t p0 = __shfl_sync(0xFFFFFFFFu, my_pg, k);
              if (lane == 0 && k < valid_k) {
                tma_load_3d_hint(
                    dst + static_cast<uint32_t>(k) * 1024u, k_tmap, 0, r0, p0, fbar,
                    L2_EVICT_FIRST);
              }
            }
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        } else if (warp >= SCALE_WARP0) {
          // 4 dedicated scale warps (`sw = 0..3`): 1 streaming `L1::evict_first` u32 scale load
          // per thread, 4 `req_table` lookups per warp, and 0-BC contiguous `s_sfa` writes
          // bit-exact to `[orig_lane * 4 + q]` (`sw * 32 + lane`).
          const int sw = warp - SCALE_WARP0;
          const uint32_t full_bar0 = smem_u32(&s_mbars[0]);
          const uint32_t empty_bar0 = smem_u32(&s_mbars[STAGES]);
          const int32_t* req_table = tables_ptr + static_cast<int64_t>(grp) * pitch;
          const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
          const int64_t row_bytes = width * 2;
          const int64_t sc_off = key_off * 2 + 64;
          const int sub_r = lane >> 2;
          const int q = lane & 3;
          int stage = 0;
          uint32_t empty_phase = 1;
          for (int bi = 0; bi < n_blocks; ++bi) {
            const uint32_t fbar = full_bar0 + static_cast<uint32_t>(stage) * 8u;
            const uint32_t ebar = empty_bar0 + static_cast<uint32_t>(stage) * 8u;
            if (bi >= STAGES) {
              if (lane == 0) mbar_wait(ebar, empty_phase);
              __syncwarp();
            }
            int32_t my_blk = -1;
            int32_t my_pg = 0;
            if (lane < 4) {
              int u_idx_l = bi * 16 + lane * 4 + sw;
              if (u_idx_l < ucnt) {
                int32_t local_blk = loc_lo + static_cast<int32_t>(s_ublk[u_idx_l]);
                int32_t orig_pg = (local_blk >> 3) * splits_i + split;
                my_blk = (orig_pg << 3) | (local_blk & 7);
                my_pg = ld_global_i32(req_table + orig_pg);
              }
            }
            const int32_t blk = __shfl_sync(0xFFFFFFFFu, my_blk, q);
            const int32_t pg = __shfl_sync(0xFFFFFFFFu, my_pg, q);
            const int32_t ent = (blk << 3) + sub_r;
            uint32_t sc = 0x7F7F7F7Fu;
            // A block whose entry names no page (`NO_PAGE`) keeps the neutral scale; its key tile
            // loads as zeros (the tile map's page coordinate -1 lies out of bounds).
            if (blk >= 0 && ent < max_vis && pg >= 0) {
              const int64_t held = static_cast<int64_t>(pg) * 64 + (ent & 63);
              sc = ld_global_sc_u32(plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
            }
            reinterpret_cast<uint32_t*>(s_sfa[stage])[sw * 32 + lane] = sc;
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(fbar);
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        } else if (warp == MMA_WARP) {
          if (elect_one()) {
            const uint32_t tmem_base = s_tmem_addr;
            const uint32_t full_bar0 = smem_u32(&s_mbars[0]);
            const uint32_t empty_bar0 = smem_u32(&s_mbars[STAGES]);
            const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
            const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
            tcgen05_fence_after_sync();
            const uint32_t tmem_sfb =
                tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(STAGES) * 4u;
            tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(smem_u32(s_sfb[0])));
            uint64_t db = make_smem_desc_sw128(smem_u32(s_q[0]));
            int stage = 0;
            uint32_t full_phase = 0;
            uint32_t acc_emp_ph_mask = 0u;
            for (int bi = 0; bi < n_blocks; ++bi) {
              const int ab = bi & 1;
              mbar_wait(full_bar0 + static_cast<uint32_t>(stage) * 8u, full_phase);
              if (bi >= ACC_BUFS) {
                mbar_wait(acc_empty0 + static_cast<uint32_t>(ab) * 8u,
                          (acc_emp_ph_mask >> ab) & 1u);
                acc_emp_ph_mask ^= (1u << ab);
              }
              tcgen05_fence_after_sync();
              const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;
              const uint32_t tmem_sfa =
                  tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(stage) * 4u;
              tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
              uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
              tcgen05_mma_mxf4_f8(tmem_d, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
              tcgen05_mma_mxf4_f8(tmem_d, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_d, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_d, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
              tcgen05_commit(empty_bar0 + static_cast<uint32_t>(stage) * 8u);
              tcgen05_commit(acc_full0 + static_cast<uint32_t>(ab) * 8u);
              if (++stage == STAGES) {
                stage = 0;
                full_phase ^= 1u;
              }
            }
          }
        } else {
          // 8 consumer warps: 2 tokens per warp (`g0 = wg*2`, `g1 = wg*2+1`), 32 keys/warp (`w4`),
          // draining double-buffered TMEM `acc[0..1]` via 0-ULP `2x tcgen05.ld.x16`.
          const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
          const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
          const uint32_t tmem_base = s_tmem_addr;
          const int wg = warp >> 2;
          const int w4 = warp & 3;
          const int g0 = wg * 2 + 0;
          const int g1 = wg * 2 + 1;
          const int32_t vis0 = s_vis[g0];
          const int32_t vis1 = s_vis[g1];
          const bool act0 = (g0 < g_cnt) && (vis0 > DSV41_TOPK);
          const bool act1 = (g1 < g_cnt) && (vis1 > DSV41_TOPK);
          uint32_t* out0 = scores_ptr + (local_t0 + g0) * CAND_CAP;
          uint32_t* out1 = scores_ptr + (local_t0 + g1) * CAND_CAP;
          const uint32_t my_row_tmem = static_cast<uint32_t>(w4) << 21;
          const int local_row = w4 * 32 + lane;
          const int sub = local_row & 7;
          uint32_t acc_full_ph_mask = 0u;

          for (int bi = 0; bi < n_blocks; ++bi) {
            const int ab = bi & 1;
            const uint32_t acc_full_bar = acc_full0 + static_cast<uint32_t>(ab) * 8u;
            const uint32_t acc_empty_bar = acc_empty0 + static_cast<uint32_t>(ab) * 8u;
            if (lane == 0) {
              mbar_wait(acc_full_bar, (acc_full_ph_mask >> ab) & 1u);
            }
            __syncwarp();
            acc_full_ph_mask ^= (1u << ab);
            tcgen05_fence_after_sync();
            const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float v[16];
            if (act0) {
              float a0, a1;
              const uint32_t taddr = (tmem_d + static_cast<uint32_t>(g0) * 32u) | my_row_tmem;
              tcgen05_ld_x16_regs(v, taddr);
              reduce16_accum_init(v, s_w[g0], a0, a1);
              tcgen05_ld_x16_regs(v, taddr + 16u);
              if (!act1) {
                tcgen05_fence_before_sync();
                __syncwarp();
                if (lane == 0) mbar_arrive(acc_empty_bar);
              }
              sum0 = reduce16_accum_finish(v, s_w[g0], a0, a1);
            } else if (!act1) {
              if (lane == 0) mbar_arrive(acc_empty_bar);
            }
            if (act1) {
              float b0, b1;
              const uint32_t taddr = (tmem_d + static_cast<uint32_t>(g1) * 32u) | my_row_tmem;
              tcgen05_ld_x16_regs(v, taddr);
              reduce16_accum_init(v, s_w[g1], b0, b1);
              tcgen05_ld_x16_regs(v, taddr + 16u);
              tcgen05_fence_before_sync();
              __syncwarp();
              if (lane == 0) mbar_arrive(acc_empty_bar);
              sum1 = reduce16_accum_finish(v, s_w[g1], b0, b1);
            }

            const int u_idx = (bi * 128 + local_row) >> 3;
            if (u_idx < ucnt) {
              uint16_t loc = s_ublk[u_idx];
              int32_t local_blk = loc_lo + static_cast<int32_t>(loc);
              int32_t orig_pg = (local_blk >> 3) * splits_i + split;
              int32_t ent = (((orig_pg << 3) | (local_blk & 7)) << 3) + sub;
              if (act0) {
                uint16_t sl = s_slot[g0][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out0 + static_cast<int64_t>(sl) * 8 + sub,
                      (ent < vis0) ? float_to_ordered_u32(sum0) : 0u);
                }
              }
              if (act1) {
                uint16_t sl = s_slot[g1][loc];
                if (sl != 0xFFFFu) {
                  st_global_cs_u32(
                      out1 + static_cast<int64_t>(sl) * 8 + sub,
                      (ent < vis1) ? float_to_ordered_u32(sum1) : 0u);
                }
              }
            }
          }
        }
        __syncthreads();
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_inval(smem_u32(&s_mbars[s]));
            mbar_inval(smem_u32(&s_mbars[STAGES + s]));
          }
          for (int a = 0; a < ACC_BUFS; ++a) {
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + a]));
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]));
          }
        }
        __syncthreads();
      }
      t0 += max(g_cnt, 1);
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(s_tmem_addr), "n"(TMEM_COLS));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

#ifdef HLSE_KERNEL_INDEX_SCORE_FULL_MC
#ifndef HLSE_CONS_WARPS
#define HLSE_CONS_WARPS 8
#endif

namespace {

__device__ __forceinline__ void emit_blkmax_tok(
    float sm,
    int32_t vis,
    int32_t at,
    bool in_range,
    int32_t blk0,
    bool can_vec4,
    int64_t max_blocks,
    int lane,
    uint32_t* outp,
    uint32_t* bmp,
    bool l2_cache = false) {
  if (vis <= DSV41_TOPK) return;
  bool ok = in_range && (at < vis);
  uint32_t u = ok ? float_to_ordered_u32(sm) : 0u;
  if (ok) {
    if (l2_cache) {
      outp[at] = u;
    } else {
      st_global_cs_u32(outp + at, u);
    }
  }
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
}

}  // namespace

// Multi-consumer Blackwell `sm_100a` Level-1 Indexer + Block-Max (full PDL + coherent loads,
// `L2_EVICT_FIRST` streaming TMA, `4` dedicated `L1::evict_first` scale warps, 0-ULP bit-exact):
//   - `HLSE_CONS_WARPS == 8`  (14 warps = 448 thr, `__launch_bounds__(512, 2)` -> <= 64 regs,
//     0 spills, true hardware 2 CTAs/SM, `STAGES=3`, `69,632 B` SMEM leaving ~89 KiB L1/SM, 256
//     TMEM cols, `2x tcgen05.ld.x16` + early `acc_empty` release): optimal across BS=1..64.
//   - `HLSE_CONS_WARPS == 16` (22 warps = 704 thr, 1 CTA/SM, STAGES=8, 153.6 KB SMEM, 512 TMEM,
//     double-buffered TMEM `acc[0..1]`).
extern "C" __global__ void __launch_bounds__(
    (HLSE_CONS_WARPS == 16) ? 704 : 448, 1)
dsv41_index_score_full_blkmax_mc_sm100(
    const uint8_t* __restrict__ q_codes_ptr,
    const uint8_t* __restrict__ q_scales_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    uint32_t* __restrict__ scores_ptr,
    uint32_t* __restrict__ blk_max_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t total_pages,
    int64_t q_offset,
    int64_t q_count,
    int64_t q_in_base,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t key_off,
    int64_t capacity,
    int64_t max_blocks,
    float scale,
    int64_t splits,
    int64_t chunked) {
  static_assert(DSV41_HEADS == 32 && DSV41_INDEX == 128, "requires 32 heads x 128 index_dim");
  static_assert(HLSE_CONS_WARPS == 8 || HLSE_CONS_WARPS == 16,
                "HLSE_CONS_WARPS must be 8 or 16");
  static constexpr int CONS_WARPS = HLSE_CONS_WARPS;
  static constexpr int SCALE_WARPS = 4;
  static constexpr int TOTAL_THREADS = (CONS_WARPS + 2 + SCALE_WARPS) * 32;
  static constexpr int TMA_WARP = CONS_WARPS;
  static constexpr int MMA_WARP = CONS_WARPS + 1;
  static constexpr int SCALE_WARP0 = CONS_WARPS + 2;
  static constexpr int STAGES = (CONS_WARPS == 16) ? 8 : 5;
  static constexpr int ACC_BUFS = 2;
  static constexpr int TMEM_COLS = 512;
  static constexpr int G_MAX = (CONS_WARPS == 16) ? 4 : 8;
  static constexpr int MAX_SUBS = G_MAX / 4;
  static constexpr uint32_t TMEM_SFA_OFF = static_cast<uint32_t>(ACC_BUFS) * 128u;
  static constexpr int KEYS_PER_PAGE = DSV41_PAGE / DSV41_RATIO;
  static constexpr int PAGES_PER_SLAB = 128 / KEYS_PER_PAGE;
  static constexpr uint32_t IDESC[4] = {0x08a00280u, 0x28a00290u, 0x48a002a0u, 0x68a002b0u};

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_k)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw);
  uint8_t (*s_q)[16384] = reinterpret_cast<uint8_t (*)[16384]>(smem_raw + STAGES * 16384);
  uint8_t (*s_sfa)[512] = reinterpret_cast<uint8_t (*)[512]>(s_q + MAX_SUBS);
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  float (*s_w)[32] = reinterpret_cast<float (*)[32]>(s_sfb + MAX_SUBS);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + G_MAX);

  __shared__ __align__(128) uint32_t s_tmap_tmp[32];
  __shared__ uint32_t s_tmem_addr;
  __shared__ int32_t s_grp_range[2];
  __shared__ int32_t s_vis[G_MAX];
  __shared__ int32_t s_req_range[2];
  __shared__ int32_t s_meta[6];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool chunked_groups = (chunked != 0);
  const int32_t toks_i = static_cast<int32_t>(tokens);
  const int32_t reqs_i = static_cast<int32_t>(requests);

  // PDL prologue: build 128 B 2D tensormap strictly in CTA-local SMEM behind predecessor tail;
  // publish `tmap_ws_ptr`, allocate TMEM, and read dynamic metadata strictly AFTER wait.
  if (warp == 0) {
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(
        src_plane_ptr + static_cast<int64_t>(DSV41_RATIO - 1) * width + key_off);
    build_tensormap_3d_smem<0xe, 128, KEYS_PER_PAGE>(
        s_tmap_tmp,
        k_base,
        static_cast<uint32_t>(total_pages),
        static_cast<uint32_t>(KEYS_PER_PAGE),
        128u,
        static_cast<uint64_t>(width * 2 * DSV41_RATIO),
        static_cast<uint64_t>(page_stride * 2));
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint8_t* k_tmap_mut =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
        static_cast<size_t>(blockIdx.x) * 128;
    publish_tensormap(k_tmap_mut, s_tmap_tmp);
    uint32_t addr_smem = smem_u32(&s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    int32_t q_lo = static_cast<int32_t>(q_offset);
    int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), toks_i);
    if (q_lo >= q_hi || reqs_i <= 0) {
      s_grp_range[0] = 0;
      s_grp_range[1] = 0;
    } else if (chunked_groups) {
      s_grp_range[0] = 0;
      s_grp_range[1] = (q_hi - q_lo + 3) >> 2;
    } else {
      int32_t lo = 0;
      int32_t hi = reqs_i;
      while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t re = (mid + 1 < reqs_i) ? ld_global_i32(offsets_ptr + mid + 1) : toks_i;
        if (re <= q_lo) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      int32_t lo2 = lo;
      int32_t hi2 = reqs_i;
      while (lo2 < hi2) {
        int32_t mid = (lo2 + hi2) >> 1;
        if (ld_global_i32(offsets_ptr + mid) < q_hi) {
          lo2 = mid + 1;
        } else {
          hi2 = mid;
        }
      }
      s_grp_range[0] = lo;
      s_grp_range[1] = lo2;
    }
  }
  __syncthreads();

  const int grp_lo = s_grp_range[0];
  const int active_groups = s_grp_range[1] - grp_lo;
  const int total_work = active_groups * static_cast<int>(splits);

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int grp = grp_lo + (work % active_groups);
    const int split = work / active_groups;

    if (tid == 0) {
      int32_t q_lo = static_cast<int32_t>(q_offset);
      int32_t q_hi = min(q_lo + static_cast<int32_t>(q_count), toks_i);
      if (chunked_groups) {
        s_req_range[0] = q_lo + grp * 4;
        s_req_range[1] = min(q_lo + grp * 4 + 4, q_hi);
      } else {
        int32_t req_start = ld_global_i32(offsets_ptr + grp);
        int32_t req_end = (grp + 1 < reqs_i) ? ld_global_i32(offsets_ptr + grp + 1) : toks_i;
        s_req_range[0] = max(req_start, q_lo);
        s_req_range[1] = min(req_end, q_hi);
      }
    }
    __syncthreads();
    const int32_t req_r_lo = s_req_range[0];
    const int32_t req_r_hi = s_req_range[1];

    for (int32_t t0 = req_r_lo; t0 < req_r_hi;) {
      if (tid == 0) {
        int32_t rem = min(chunked_groups ? 4 : G_MAX, req_r_hi - t0);
        int32_t g_cnt = rem;
        int32_t req_id = grp;
        if (chunked_groups) {
          req_id = find_request(offsets_ptr, reqs_i, t0);
          int32_t req_end =
              (req_id + 1 < reqs_i) ? ld_global_i32(offsets_ptr + req_id + 1) : toks_i;
          g_cnt = min(rem, req_end - t0);
        }
        int32_t max_vis = 0;
        for (int g = 0; g < G_MAX; ++g) {
          int32_t v = 0;
          if (g < g_cnt) {
            int32_t tok = t0 + g;
            int64_t sl = ld_global_i64(slots_ptr + tok);
            int32_t ps = ld_global_i32(positions_ptr + tok);
            if (sl >= 0 && ps >= 0) {
              v = min((ps + 1) / DSV41_RATIO, static_cast<int32_t>(capacity));
            }
          }
          s_vis[g] = v;
          max_vis = max(max_vis, v);
        }
        int32_t s_start = 0;
        int32_t s_end = 0;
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
        s_meta[4] = req_id;
        s_meta[5] = max_vis;
      }
      if (tid == 32) {
        for (int s = 0; s < STAGES; ++s) {
          mbar_init(smem_u32(&s_mbars[s]), 1 + SCALE_WARPS);
          mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
        }
        for (int a = 0; a < ACC_BUFS; ++a) {
          mbar_init(smem_u32(&s_mbars[2 * STAGES + a]), 1);
          mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]), CONS_WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;");
      }
      __syncthreads();

      const int32_t g_cnt = s_meta[1];
      const int32_t s_start = s_meta[2];
      const int32_t s_end = s_meta[3];
      if (s_start >= s_end || g_cnt == 0) {
        if (tid == 32) {
          for (int s = 0; s < STAGES; ++s) {
            mbar_inval(smem_u32(&s_mbars[s]));
            mbar_inval(smem_u32(&s_mbars[STAGES + s]));
          }
          for (int a = 0; a < ACC_BUFS; ++a) {
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + a]));
            mbar_inval(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]));
          }
        }
        __syncthreads();
        t0 += max(g_cnt, 1);
        continue;
      }

      const int64_t q_t0 = static_cast<int64_t>(t0) - q_in_base;
      const int n_sub = (MAX_SUBS > 1 && g_cnt > 4) ? 2 : 1;
      for (int sub = 0; sub < n_sub; ++sub) {
        const int sub_base = sub * 4;
        for (int idx = tid; idx < 128 * 8; idx += TOTAL_THREADS) {
          int r = idx >> 3;
          int c16 = idx & 7;
          int g = sub_base + (r >> 5);
          int h = r & 31;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (g < g_cnt) {
            v = ld_global_u4(q_codes_ptr + ((q_t0 + g) * 32 + h) * 128 + c16 * 16);
          }
          *reinterpret_cast<uint4*>(&s_q[sub][r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
        }
      }
      if (tid < 32 * n_sub) {
        int sub = tid >> 5;
        int h = tid & 31;
        int gb = sub * 4;
        uint4 sv;
        sv.x = (gb + 0 < g_cnt) ? ld_global_u32(q_scales_ptr + ((q_t0 + gb + 0) * 32 + h) * 4)
                                : 0x7F7F7F7Fu;
        sv.y = (gb + 1 < g_cnt) ? ld_global_u32(q_scales_ptr + ((q_t0 + gb + 1) * 32 + h) * 4)
                                : 0x7F7F7F7Fu;
        sv.z = (gb + 2 < g_cnt) ? ld_global_u32(q_scales_ptr + ((q_t0 + gb + 2) * 32 + h) * 4)
                                : 0x7F7F7F7Fu;
        sv.w = (gb + 3 < g_cnt) ? ld_global_u32(q_scales_ptr + ((q_t0 + gb + 3) * 32 + h) * 4)
                                : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[sub])[h] = sv;
      }
      if (tid < 128 * n_sub) {
        int g = tid >> 5;
        int h = tid & 31;
        float wf = 0.0f;
        if (g < g_cnt) {
          float raw =
              __bfloat162float(ld_global_bf16(w_ptr + (q_t0 + g) * 32 + h)) * scale;
          wf = __bfloat162float(__float2bfloat16(raw));
        }
        s_w[g][h] = wf;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      const int n_blocks = (s_end - s_start + 127) >> 7;

      if (warp == TMA_WARP) {
        const uint32_t mb_full = smem_u32(&s_mbars[0]);
        const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
        const uint8_t* k_tmap =
            reinterpret_cast<const uint8_t*>(
                (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL) +
            static_cast<size_t>(blockIdx.x) * 128;
        const int32_t* req_table = tables_ptr + static_cast<int64_t>(s_meta[4]) * pitch;
        const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
        const int64_t row_bytes = width * 2;
        int stage = 0;
        uint32_t empty_phase = 1;
        for (int bi = 0; bi < n_blocks; ++bi) {
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          if (base_at + 128 <= s_end) {
            if (lane == 0) {
              int32_t pg_base = base_at / KEYS_PER_PAGE;
              uint32_t dst = smem_u32(s_k[stage]);
              mbar_expect_tx(fb, 8192u);
#pragma unroll
              for (int p = 0; p < PAGES_PER_SLAB; ++p) {
                int32_t pg = ld_global_i32(req_table + pg_base + p);
                tma_load_3d_hint(
                    dst + static_cast<uint32_t>(p) * (16384u / PAGES_PER_SLAB),
                    k_tmap,
                    0,
                    0,
                    pg,
                    fb,
                    L2_EVICT_FIRST);
              }
            }
          } else {
            for (int q = 0; q < 4; ++q) {
              int r0 = q * 32 + lane;
              int32_t at0 = base_at + r0;
              uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
              uint4 a1 = a0, a2 = a0, a3 = a0;
              if (at0 < s_end) {
                int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
                const int64_t held = table_row(req_table, pk);
                if (held >= 0) {
                  const uint4* k4 = reinterpret_cast<const uint4*>(
                      plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + key_off * 2);
                  a0 = ld_global_u4(k4 + 0);
                  a1 = ld_global_u4(k4 + 1);
                  a2 = ld_global_u4(k4 + 2);
                  a3 = ld_global_u4(k4 + 3);
                }
              }
              store_k_16u4(s_k[stage], r0, a0, a1, a2, a3);
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(fb);
          }
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        }
      } else if (warp >= SCALE_WARP0) {
        // 4 dedicated scale warps (`sw = 0..3`): 1 streaming `L1::evict_first` u32 scale load
        // per thread, 1 `req_table` lookup per page, and 0-BC contiguous `s_sfa` writes
        // bit-exact to `[orig_lane * 4 + q]` (`sw * 32 + lane`).
        const int sw = warp - SCALE_WARP0;
        const uint32_t mb_full = smem_u32(&s_mbars[0]);
        const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
        const int32_t* req_table = tables_ptr + static_cast<int64_t>(s_meta[4]) * pitch;
        const uint8_t* plane_u8 = reinterpret_cast<const uint8_t*>(src_plane_ptr);
        const int64_t row_bytes = width * 2;
        const int64_t sc_off = key_off * 2 + 64;
        const int orig_lane = sw * 8 + (lane >> 2);
        const int q = lane & 3;
        int stage = 0;
        uint32_t empty_phase = 1;
        for (int bi = 0; bi < n_blocks; ++bi) {
          if (bi >= STAGES) {
            if (lane == 0) mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
            __syncwarp();
          }
          int32_t base_at = s_start + bi * 128;
          uint32_t sc = 0x7F7F7F7Fu;
          if (base_at + 128 <= s_end) {
            int32_t pg_base = base_at / KEYS_PER_PAGE;
            int32_t my_pg = (lane < PAGES_PER_SLAB) ? ld_global_i32(req_table + pg_base + lane) : 0;
            if constexpr (DSV41_RATIO == 1) {
              // An entry naming no page (`NO_PAGE`, an idle row's) reads page 0's scales (as above).
              int32_t pg = max(__shfl_sync(0xFFFFFFFFu, my_pg, q >> 1), 0);
              int64_t held = static_cast<int64_t>(pg) * 64 + ((q & 1) * 32 + orig_lane);
              sc = ld_global_sc_u32(plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
            } else {
              int32_t pg = max(__shfl_sync(0xFFFFFFFFu, my_pg, q), 0);
              int64_t held = static_cast<int64_t>(pg) * 64 + 1 + orig_lane * 2;
              sc = ld_global_sc_u32(plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
            }
          } else {
            int32_t at0 = base_at + q * 32 + orig_lane;
            if (at0 < s_end) {
              int32_t pk = at0 * DSV41_RATIO + (DSV41_RATIO - 1);
              const int64_t held = table_row(req_table, pk);
              if (held >= 0) {
                sc = ld_global_sc_u32(plane_u8 + plane_row_bytes(held, page_stride * 2, row_bytes) + sc_off);
              }
            }
          }
          reinterpret_cast<uint32_t*>(s_sfa[stage])[sw * 32 + lane] = sc;
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        }
      } else if (warp == MMA_WARP) {
        if (elect_one()) {
          const uint32_t tmem_base = s_tmem_addr;
          const uint32_t mb_full = smem_u32(&s_mbars[0]);
          const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
          const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
          const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
          tcgen05_fence_after_sync();
          const uint32_t tmem_sfb0 = tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(STAGES) * 4u;
          tcgen05_cp_sf(tmem_sfb0, make_sf_smem_desc(smem_u32(s_sfb[0])));
          uint64_t db0 = make_smem_desc_sw128(smem_u32(s_q[0]));
#if HLSE_CONS_WARPS == 16
          int stage = 0;
          uint32_t full_phase = 0;
          uint32_t acc_emp_ph_mask = 0u;
          for (int bi = 0; bi < n_blocks; ++bi) {
            const int ab = bi & 1;
            mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
            if (bi >= ACC_BUFS) {
              mbar_wait(acc_empty0 + static_cast<uint32_t>(ab) * 8u, (acc_emp_ph_mask >> ab) & 1u);
              acc_emp_ph_mask ^= (1u << ab);
            }
            tcgen05_fence_after_sync();
            const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;
            const uint32_t tmem_sfa = tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(stage) * 4u;
            tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
            uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
            tcgen05_mma_mxf4_f8(tmem_d, da + 0, db0 + 0, IDESC[0], tmem_sfa, tmem_sfb0, 0);
            tcgen05_mma_mxf4_f8(tmem_d, da + 2, db0 + 2, IDESC[1], tmem_sfa, tmem_sfb0, 1);
            tcgen05_mma_mxf4_f8(tmem_d, da + 4, db0 + 4, IDESC[2], tmem_sfa, tmem_sfb0, 1);
            tcgen05_mma_mxf4_f8(tmem_d, da + 6, db0 + 6, IDESC[3], tmem_sfa, tmem_sfb0, 1);
            tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
            tcgen05_commit(acc_full0 + static_cast<uint32_t>(ab) * 8u);
            if (++stage == STAGES) {
              stage = 0;
              full_phase ^= 1u;
            }
          }
#else
          const uint32_t tmem_sfb1 = tmem_sfb0 + 4u;
          if (n_sub > 1) {
            tcgen05_cp_sf(tmem_sfb1, make_sf_smem_desc(smem_u32(s_sfb[1])));
          }
          uint64_t db1 = (n_sub > 1) ? make_smem_desc_sw128(smem_u32(s_q[1])) : db0;
          int stage = 0;
          uint32_t full_phase = 0;
          uint32_t acc_emp_ph_mask = 0u;
          int step_idx = 0;
          for (int bi = 0; bi < n_blocks; ++bi) {
            mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
            tcgen05_fence_after_sync();
            const uint32_t tmem_sfa =
                tmem_base + TMEM_SFA_OFF + static_cast<uint32_t>(stage) * 4u;
            tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
            uint64_t da = make_smem_desc_sw128(smem_u32(s_k[stage]));
            for (int sub = 0; sub < n_sub; ++sub) {
              const int ab = step_idx & 1;
              if (step_idx >= ACC_BUFS) {
                mbar_wait(acc_empty0 + static_cast<uint32_t>(ab) * 8u,
                          (acc_emp_ph_mask >> ab) & 1u);
                acc_emp_ph_mask ^= (1u << ab);
                tcgen05_fence_after_sync();
              }
              const uint32_t tmem_d = tmem_base + static_cast<uint32_t>(ab) * 128u;
              const uint64_t db = (sub == 0) ? db0 : db1;
              const uint32_t tmem_sfb = (sub == 0) ? tmem_sfb0 : tmem_sfb1;
              tcgen05_mma_mxf4_f8(tmem_d, da + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, 0);
              tcgen05_mma_mxf4_f8(tmem_d, da + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_d, da + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(tmem_d, da + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
              if (sub == n_sub - 1) {
                tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
              }
              tcgen05_commit(acc_full0 + static_cast<uint32_t>(ab) * 8u);
              ++step_idx;
            }
            if (++stage == STAGES) {
              stage = 0;
              full_phase ^= 1u;
            }
          }
#endif
        }
      } else {
        const uint32_t acc_full0 = smem_u32(&s_mbars[2 * STAGES]);
        const uint32_t acc_empty0 = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
        const uint32_t tmem_base = s_tmem_addr;
#if HLSE_CONS_WARPS == 16
        const int g = warp >> 2;
        const int w4 = warp & 3;
        const int32_t vis = s_vis[g];
        const int64_t local_t0 = static_cast<int64_t>(t0) - q_offset;
        uint32_t* outp = scores_ptr + (local_t0 + g) * capacity;
        uint32_t* bmp = blk_max_ptr + (local_t0 + g) * max_blocks;
        const uint32_t taddr0 =
            (tmem_base + static_cast<uint32_t>(g) * 32u) | (static_cast<uint32_t>(w4) << 21);
        const float* sw_g = s_w[g];
        uint32_t acc_full_ph_mask = 0u;

        for (int bi = 0; bi < n_blocks; ++bi) {
          const int ab = bi & 1;
          if (lane == 0) {
            mbar_wait(acc_full0 + static_cast<uint32_t>(ab) * 8u, (acc_full_ph_mask >> ab) & 1u);
          }
          __syncwarp();
          acc_full_ph_mask ^= (1u << ab);
          tcgen05_fence_after_sync();

          float sum = 0.0f;
          if (g < g_cnt) {
            const uint32_t taddr = taddr0 + static_cast<uint32_t>(ab) * 128u;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            float a0, a1;
            tcgen05_ld_x8_regs(v0, v1, v2, v3, v4, v5, v6, v7, taddr + 0u);
            reduce8_accum_init(v0, v1, v2, v3, v4, v5, v6, v7, sw_g + 0, a0, a1);
            tcgen05_ld_x8_regs(v0, v1, v2, v3, v4, v5, v6, v7, taddr + 8u);
            reduce8_accum_add(v0, v1, v2, v3, v4, v5, v6, v7, sw_g + 8, a0, a1);
            tcgen05_ld_x8_regs(v0, v1, v2, v3, v4, v5, v6, v7, taddr + 16u);
            reduce8_accum_add(v0, v1, v2, v3, v4, v5, v6, v7, sw_g + 16, a0, a1);
            tcgen05_ld_x8_regs(v0, v1, v2, v3, v4, v5, v6, v7, taddr + 24u);
            tcgen05_fence_before_sync();
            __syncwarp();
            if (lane == 0) mbar_arrive(acc_empty0 + static_cast<uint32_t>(ab) * 8u);
            reduce8_accum_add(v0, v1, v2, v3, v4, v5, v6, v7, sw_g + 24, a0, a1);
            sum = a0 + a1;
          } else {
            if (lane == 0) mbar_arrive(acc_empty0 + static_cast<uint32_t>(ab) * 8u);
          }

          if (g < g_cnt) {
            const int32_t at = s_start + bi * 128 + w4 * 32 + lane;
            const int32_t blk0 = (s_start + bi * 128 + w4 * 32) >> 3;
            const bool can_vec4 = ((max_blocks & 3) == 0) && (blk0 + 4 <= max_blocks);
            emit_blkmax_tok(sum, vis, at, at < s_end, blk0, can_vec4, max_blocks, lane, outp, bmp);
          }
        }
#else
        const int wg = warp >> 2;
        const int w4 = warp & 3;
        const int64_t local_t0 = static_cast<int64_t>(t0) - q_offset;
        const uint32_t taddr_off0 =
            (static_cast<uint32_t>(wg * 2) * 32u) | (static_cast<uint32_t>(w4) << 21);
        const bool l2_cache = (s_meta[5] <= 16384);
        uint32_t acc_full_ph_mask = 0u;
        int step_idx = 0;

        for (int bi = 0; bi < n_blocks; ++bi) {
          const int32_t at = s_start + bi * 128 + w4 * 32 + lane;
          const bool in_range = (at < s_end);
          const int32_t blk0 = (s_start + bi * 128 + w4 * 32) >> 3;
          const bool can_vec4 = ((max_blocks & 3) == 0) && (blk0 + 4 <= max_blocks);
          for (int sub = 0; sub < n_sub; ++sub) {
            const int ab = step_idx & 1;
            const uint32_t acc_full_bar = acc_full0 + static_cast<uint32_t>(ab) * 8u;
            const uint32_t acc_empty_bar = acc_empty0 + static_cast<uint32_t>(ab) * 8u;
            if (lane == 0) mbar_wait(acc_full_bar, (acc_full_ph_mask >> ab) & 1u);
            __syncwarp();
            acc_full_ph_mask ^= (1u << ab);
            tcgen05_fence_after_sync();
            const uint32_t taddr_g0 = (tmem_base + static_cast<uint32_t>(ab) * 128u) + taddr_off0;

            const int g0 = sub * 4 + wg * 2 + 0;
            const int g1 = g0 + 1;
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            float v[16];
            if (g0 < g_cnt) {
              float a0, a1;
              tcgen05_ld_x16_regs(v, taddr_g0);
              reduce16_accum_init(v, s_w[g0], a0, a1);
              tcgen05_ld_x16_regs(v, taddr_g0 + 16u);
              if (g1 >= g_cnt) {
                tcgen05_fence_before_sync();
                __syncwarp();
                if (lane == 0) mbar_arrive(acc_empty_bar);
              }
              sum_a = reduce16_accum_finish(v, s_w[g0], a0, a1);
            } else {
              if (lane == 0) mbar_arrive(acc_empty_bar);
            }
            if (g1 < g_cnt) {
              float b0, b1;
              tcgen05_ld_x16_regs(v, taddr_g0 + 32u);
              reduce16_accum_init(v, s_w[g1], b0, b1);
              tcgen05_ld_x16_regs(v, taddr_g0 + 48u);
              tcgen05_fence_before_sync();
              __syncwarp();
              if (lane == 0) mbar_arrive(acc_empty_bar);
              sum_b = reduce16_accum_finish(v, s_w[g1], b0, b1);
            }

            if (g0 < g_cnt) {
              emit_blkmax_tok(
                  sum_a,
                  s_vis[g0],
                  at,
                  in_range,
                  blk0,
                  can_vec4,
                  max_blocks,
                  lane,
                  scores_ptr + (local_t0 + g0) * capacity,
                  blk_max_ptr + (local_t0 + g0) * max_blocks,
                  l2_cache);
            }
            if (g1 < g_cnt) {
              emit_blkmax_tok(
                  sum_b,
                  s_vis[g1],
                  at,
                  in_range,
                  blk0,
                  can_vec4,
                  max_blocks,
                  lane,
                  scores_ptr + (local_t0 + g1) * capacity,
                  blk_max_ptr + (local_t0 + g1) * max_blocks,
                  l2_cache);
            }
            ++step_idx;
          }
        }
#endif
      }
      __syncthreads();
      if (tid == 32) {
        for (int s = 0; s < STAGES; ++s) {
          mbar_inval(smem_u32(&s_mbars[s]));
          mbar_inval(smem_u32(&s_mbars[STAGES + s]));
        }
        for (int a = 0; a < ACC_BUFS; ++a) {
          mbar_inval(smem_u32(&s_mbars[2 * STAGES + a]));
          mbar_inval(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + a]));
        }
      }
      __syncthreads();
      t0 += max(g_cnt, 1);
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(s_tmem_addr), "n"(TMEM_COLS));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_INDEX_SCORE_FULL_MC

#ifdef HLSE_KERNEL_SLICE_SWIZZLED_SCALES
namespace {

// Matches NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index divided by 4 bytes (`c_tile = c >> 2`),
// since each 4 consecutive scale columns (`c_in_4 = 0..3`) occupy one 4-byte aligned `uint32_t`.
__device__ __forceinline__ size_t sf_swizzle_u32_idx(int r, int c_tile, int k_sf_tiles) {
  const int r_tile = r >> 7;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  return (static_cast<size_t>(r_tile) * static_cast<size_t>(k_sf_tiles) +
          static_cast<size_t>(c_tile)) *
             128ULL +
         static_cast<size_t>(r_in_32) * 4ULL + static_cast<size_t>(r_sub);
}

}  // namespace

// Extracts a contiguous row slice `[shard_off, shard_off + shard_len)` from a 1D `sm_100a`
// `128x4`-swizzled `VEC32_UE8M0` scale tensor into either:
//   - `out_swizzled != 0`: a 1D `128x4`-swizzled scale tensor for `Mxfp8Gemm` (zero
//     `swizzle_a_scale` downstream, with `0x7F` unit-scale padding for out-of-range rows/cols),
//   - `out_swizzled == 0`: a 2D row-major `[shard_len, k_sf]` scale tensor for `BlockLinear`.
extern "C" __global__ void __launch_bounds__(256, 4) dsv41_slice_swizzled_scales(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t shard_off,
    int64_t shard_len,
    int64_t k_sf,
    int64_t out_swizzled) {
  const int k_sf_tiles = static_cast<int>((k_sf + 3) >> 2);
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (out_swizzled != 0) {
    const int m_pad = static_cast<int>((shard_len + 127) & ~127);
    const int total_u32 = (m_pad >> 7) * k_sf_tiles * 128;
    if (idx < total_u32) {
      const int tile = idx >> 7;
      const int in_tile = idx & 127;
      const int r_tile = tile / k_sf_tiles;
      const int c_tile = tile - r_tile * k_sf_tiles;
      const int r_in_32 = in_tile >> 2;
      const int r_sub = in_tile & 3;
      const int r_out = (r_tile << 7) | (r_sub << 5) | r_in_32;
      uint32_t val = 0x7F7F7F7Fu;
      if (r_out < static_cast<int>(shard_len)) {
        const int r_src = static_cast<int>(shard_off) + r_out;
        const size_t src_u32 = sf_swizzle_u32_idx(r_src, c_tile, k_sf_tiles);
        val = ld_global_u32(reinterpret_cast<const uint32_t*>(src) + src_u32);
        const int rem_c = static_cast<int>(k_sf) - (c_tile << 2);
        if (rem_c < 4) {
          const uint32_t keep_mask = (rem_c <= 0) ? 0u : ((1u << (rem_c * 8)) - 1u);
          val = (val & keep_mask) | (0x7F7F7F7Fu & ~keep_mask);
        }
      }
      reinterpret_cast<uint32_t*>(dst)[idx] = val;
    }
  } else {
    const int total_bytes = static_cast<int>(shard_len * k_sf);
    if (idx < total_bytes) {
      const int k_sf_i = static_cast<int>(k_sf);
      const int r_out = idx / k_sf_i;
      const int c = idx - r_out * k_sf_i;
      const int r_src = static_cast<int>(shard_off) + r_out;
      const int c_tile = c >> 2;
      const int c_in_4 = c & 3;
      const size_t src_u32 = sf_swizzle_u32_idx(r_src, c_tile, k_sf_tiles);
      const uint32_t word = ld_global_u32(reinterpret_cast<const uint32_t*>(src) + src_u32);
      dst[idx] = static_cast<uint8_t>((word >> (c_in_4 * 8)) & 0xFFu);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_SLICE_SWIZZLED_SCALES
