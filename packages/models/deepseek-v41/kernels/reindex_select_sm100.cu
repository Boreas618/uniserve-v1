// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Adapted from sgl-nvidia-mega sgl_nvidia_mega/deepseek_v41/sm103/attention/src/reindex_select.cu
// @c77ff2e (slot `attn_indexer_fused`), compiled for sm_100a.
//
// The DeepSeek-V4.1 indexer's candidate consumer at decode (layers 24, 28, 32 and 36) in one
// cluster launch: the scores of a query row's candidate blocks (the 2048 blocks of 8 index keys
// layer 20 selected for it) and their top-k, written as the row's selected index entries. It
// replaces the candidate indexer (`dsv41_index_score_cand_sm100` / `_cand_g4_sm100`) and the
// candidate top-k (`select_topk_candidates_reg512_aux_sm100`) and reproduces both bit for bit:
//
// - Scores: per 128-key tile, the four K-32 `kind::mxf8f6f4` block-scaled MMAs the candidate
//   indexer issues (the keys, MXFP4 in 16U4_ALIGN16B containers, as UMMA M; the row's 32 heads,
//   MXFP8, as N; an accumulator element does not depend on the tiling), then the candidate
//   indexer's head sum `reduce32_relu_weighted` in FP32 over the BF16-rounded `w * scale`, as an
//   order-preserving U32 (`float_to_ordered_u32`). A column holding no key (a block past the
//   row's candidates, a block in no page, an entry past the row's visible keys) scores 0, which
//   the selection never takes.
// - Top-k: the candidate top-k's selection: every key above the k-th largest score and, of the
//   keys equal to it, the lowest columns; the selected entries `(block << 3) | (column & 7)` in
//   ascending column order. Layer 20 publishes each row's candidate blocks in ascending order
//   (its block selection emits them sorted), so ascending columns are ascending entries, the
//   order the candidate top-k emits.
//
// Upstream's design is kept: grid (cluster, rows), cluster (16, 1, 1), 256 threads; CTA r of a
// row scores columns [r * 1024, r * 1024 + 1024), 8 tiles of 16 candidate blocks: warp w gathers
// tile w (one TMA per block of 8 keys, cp.async for the keys' scales), warp 4 issues the MMAs,
// warps 0-3 read the accumulators. The select runs radix rounds over the cluster, each CTA
// sending its histogram into every CTA with st.async; each keeps every source CTA's counts,
// which give it the keys above the pivot and equal to it in every CTA before it, so each CTA
// writes its selected keys at their final positions with no further exchange.
//
// Adapted to HLSE's indexer: the query is MXFP8 (E4M3 codes, UE8M0 scale per 32 dims) and
// the keys MXFP4 rows of the layer's source plane (64 B codes, then 4 B of UE8M0 scales, at
// `key_off` of a row), so the MMA is `kind::mxf8f6f4` with the keys in 16-byte containers (128 B
// a key in shared memory, SW128) rather than upstream's packed `kind::mxf4`; the candidate blocks
// are a request's logical blocks, resolved to pages through its table; the scores are 32-bit,
// so the select takes up to four 8-bit radix rounds (upstream: two over BF16) and stops at the
// first round whose pivot bin is taken whole; the tie rule is the lowest columns (upstream
// reproduces another kernel's slice order, which needs a third exchange). The histograms of
// rounds 1-3 reuse the key tiles' shared memory: a CTA receives them only after every CTA,
// itself included, has sent round 0, which it does after its last MMA completed.
//
// PDL: every input is written by the step, so all of them are read after the grid-dependency
// wait; TMEM, barriers and the cluster arrival come before it. The dependents launch once the
// selection is written and fenced.

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "hlse_plan.h"
#include "overlap_launch.cuh"

/// The module's call: the query row's inputs, the step's place and the source plane.
typedef struct hlse_reindex_select_call {
  const void* q_codes;     // E4M3 [rows, 32, 128]
  const void* q_scales;    // UE8M0 [rows, 32, 4]
  const void* weights;     // BF16 [rows, 32]
  const void* candidates;  // I32 [rows, 2048]: ascending logical blocks, -1 past the last
  const void* plane;       // BF16 source plane [pages, 64, width]
  const void* tables;      // I32 [requests, pitch]
  const void* slots;       // I64 [tokens]
  const void* positions;   // I32 [tokens]
  const void* offsets;     // I32 [requests + 1]
  void* out;               // I32 [rows, topk]
  int64_t rows;
  int64_t q_offset;     // the rows' first token
  int64_t requests;
  int64_t pages;        // pages of the plane
  int64_t width;        // BF16 elements of a plane row
  int64_t pitch;        // table width
  int64_t page_stride;  // BF16 elements between pages
  int64_t key_off;      // BF16 offset of the index key in a row
  int64_t capacity;     // keys of the source
  int64_t topk;
  float scale;
  char error[512];
} hlse_reindex_select_call;

static_assert(offsetof(hlse_reindex_select_call, error) == 164,
              "hlse_reindex_select_call::error offset must match reindex_select_sm100_build.py");
static_assert(sizeof(hlse_reindex_select_call) == 680,
              "hlse_reindex_select_call size must match reindex_select_sm100_build.py");

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;
constexpr uint32_t kCluster = 16;
constexpr uint32_t kTiles = 8;
constexpr uint32_t kSlots = 4;  // TMEM accumulator ring
constexpr uint32_t kHeads = 32;
constexpr uint32_t kIndex = 128;
constexpr uint32_t kKeyBytes = 128;  // a key's 16U4_ALIGN16B container in shared memory
constexpr uint32_t kKeyCodes = 64;   // its packed MXFP4 codes in the plane; its scales follow
constexpr uint32_t kTileKeys = 128;
constexpr uint32_t kBlockKeys = 8;
constexpr uint32_t kTileBlocks = kTileKeys / kBlockKeys;
constexpr uint32_t kCols = kTiles * kTileKeys;  // columns per CTA
constexpr uint32_t kBlocks = kCols / kBlockKeys;
constexpr uint32_t kWidth = kCluster * kCols;  // 16384: 2048 candidate blocks of 8 keys
constexpr uint32_t kRowBlocks = kWidth / kBlockKeys;
constexpr uint32_t kPage = 64;  // keys of a page (ratio 1)
constexpr uint32_t kPerThread = kCols / kThreads;
constexpr uint32_t kBins = 256;
constexpr uint32_t kRounds = 4;
constexpr uint32_t kGroups = kBins / 4;  // 16-byte words of a histogram message
constexpr uint32_t kTmemCols = 256;
constexpr uint32_t kSfkCol = kSlots * kHeads;
constexpr uint32_t kSfqCol = kSfkCol + kTiles * 4;
constexpr uint32_t kMaxRows = 8;  // rows * kCluster CTAs within one wave
constexpr uint32_t kMaxTopk = 2048;
// The plane bytes a block's TMA counts: 8 keys of packed codes
constexpr uint32_t kBlockTx = kBlockKeys * kKeyCodes;
// Instruction descriptors of the candidate indexer's four K-32 steps: kind::mxf8f6f4 block32,
// E2M1 keys x E4M3 query -> F32, UE8M0 scales, M 128, N 32, both K-major; scale ids per step
__device__ constexpr uint32_t kInstrDesc[4] = {0x08880280u, 0x28880290u, 0x488802a0u, 0x688802b0u};
// The index keys stream once: evict them first so the step's other lines stay in L2
constexpr uint64_t kEvictFirst = 0x12F0000000000000ULL;
static_assert(kTiles == kWarps, "one gathering warp per tile");
static_assert(kPerThread == 4, "four contiguous columns per thread");
static_assert(kSfqCol + 4 <= kTmemCols, "TMEM columns");
static_assert(kThreads == kCluster * 16, "16 lanes per source CTA");
static_assert((kRounds - 1) * kCluster * kBins * 4 <= kTiles * kTileKeys * kKeyBytes,
              "rounds 1-3 histograms fit the key tiles");

struct Smem {
  // SW128 K-major key tiles; after the last MMA, the histograms of rounds 1-3
  alignas(1024) uint8_t k[kTiles][kTileKeys * kKeyBytes];
  alignas(1024) uint8_t q[kHeads * kKeyBytes];  // SW128 K-major
  alignas(16) uint8_t sf_k[kTiles][kTileKeys * 4];  // UTCCP 32x128b order
  alignas(16) uint8_t sf_q[kHeads * 16];            // a head's 4 scales, then 1.0 padding
  alignas(16) uint32_t logits[kCols];               // ordered scores; 0 = no key
  int32_t blocks[kBlocks];                          // logical block, -1 for none
  int32_t pages[kBlocks];                           // its page
  alignas(16) float w[kHeads];                      // BF16-rounded w * scale
  alignas(16) uint32_t hist_local[kRounds][kBins];
  alignas(16) uint32_t hist0[kCluster][kBins];  // round 0, [source CTA], st.async
  uint32_t above[kCluster];                     // per source CTA: keys above the pivot
  uint32_t equal[kCluster];                     // and equal to it
  uint32_t scan[kWarps];
  uint32_t pivot[kRounds];  // bin | keys of it to take << 8
  uint32_t whole[kRounds];  // the pivot bin is taken whole
  int32_t meta[3];          // visible keys, request, blocks
  alignas(8) uint64_t round_full[kRounds];
  uint64_t tile_full[kTiles];
  uint64_t mma_done[kTiles];
  uint64_t slot_free[kSlots];
  uint32_t tmem_base;
};
constexpr uint32_t kSmemBytes = sizeof(Smem) + 1024;  // room for the 1024-byte alignment

constexpr uint32_t kNoPivot = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t remote_addr(const void* local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_addr(local)), "r"(rank));
  return r;
}

__device__ __forceinline__ void st_async4(uint32_t addr, uint4 v, uint32_t bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
      "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(bar)) : "memory");
}

__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(smem_addr(bar)),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(smem_addr(bar)),
      "r"(phase)
      : "memory");
}

// One candidate block: 8 key rows of one page, landing as 16U4_ALIGN16B containers, SW128
__device__ __forceinline__ void tma_block(void* dst, const CUtensorMap* map, int32_t row, int32_t page,
                                          uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(smem_addr(dst)),
      "l"(map), "r"(0), "r"(row), "r"(page), "r"(smem_addr(bar)), "l"(kEvictFirst)
      : "memory");
}

__device__ __forceinline__ void tc_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }

// UMMA shared-memory descriptor of a SW128 K-major operand (8-row groups 1024 B apart), as the
// candidate indexer builds it
__device__ __forceinline__ uint64_t smem_desc_sw128(const void* p) {
  return static_cast<uint64_t>((smem_addr(p) >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

// Descriptor of a 32x128b scale tile for UTCCP
__device__ __forceinline__ uint64_t sf_desc(const void* p) {
  return static_cast<uint64_t>((smem_addr(p) >> 4) & 0x3FFFu) | (1ULL << 46) | (1ULL << 16) | (8ULL << 32);
}

__device__ __forceinline__ void utccp_32x128b(uint32_t tmem, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(desc) : "memory");
}

__device__ __forceinline__ void mma_mxf8f6f4(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc,
                                             uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%5], [%6], p;\n\t}" ::"r"(
          d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}

__device__ __forceinline__ void mma_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_addr(bar))
               : "memory");
}

// two adjacent accumulators: columns [taddr, taddr + 64)
__device__ __forceinline__ void tmem_ld64(uint32_t taddr, float (&v)[64]) {
  uint32_t r[64];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
      "%15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63}, [%64];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
        "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
        "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
        "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
        "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 64; ++i) v[i] = __uint_as_float(r[i]);
}

// The candidate indexer's head sum (`index_score_sm100.cu`), bit for bit: two FMA chains over
// the even and odd heads of relu(logit) * w, then their sum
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

// The candidate indexer's score order: an order-preserving U32 of the float, never 0 for a
// number
__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  uint32_t bits = __float_as_uint(v);
  return (bits >> 31) ? ~bits : (bits | 0x80000000u);
}

// Step-written data after the grid-dependency wait: coherent loads
__device__ __forceinline__ int32_t ld_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int64_t ld_i64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint16_t ld_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

// The request a token belongs to: the last whose offset is at or below it
__device__ __forceinline__ int32_t find_request(const int32_t* offsets, int32_t requests, int32_t token) {
  int32_t lo = 0, hi = requests - 1;
  while (lo < hi) {
    const int32_t mid = (lo + hi + 1) >> 1;
    if (ld_i32(offsets + mid) <= token)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

// Exclusive prefix over the block in thread order; *total gets the sum
__device__ __forceinline__ uint32_t block_exclusive_scan(uint32_t v, uint32_t* scratch, uint32_t* total) {
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  uint32_t inc = v;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) scratch[warp] = inc;
  __syncthreads();
  uint32_t before = 0, sum = 0;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    const uint32_t s = scratch[w];
    before += w < warp ? s : 0;
    sum += s;
  }
  __syncthreads();
  *total = sum;
  return before + inc - v;
}

// Round `round`'s histogram received from source CTA `src`: round 0 in its own buffer, later
// rounds in the key tiles
__device__ __forceinline__ uint32_t* round_hist(Smem& s, uint32_t round, uint32_t src) {
  if (round == 0) return s.hist0[src];
  return reinterpret_cast<uint32_t*>(&s.k[0][0]) + ((round - 1) * kCluster + src) * kBins;
}

// One radix round over the cluster: every CTA sends its whole local histogram into its slot of
// every CTA's `round` histograms (st.async, counted by round_full[round]); thread b then sums
// bin b over the sources, and the bin holding the k-th largest key is stored as
// pivot[round] = bin | (keys of it to take) << 8, with whole[round] when they are all of it.
// With fewer than k keys in all, pivot[round] stays kNoPivot.
__device__ __forceinline__ void radix_round(Smem& s, uint32_t round, uint32_t me, uint32_t k) {
  const uint32_t tid = threadIdx.x;
  if (tid == 0) s.pivot[round] = kNoPivot;
  __syncthreads();  // hist_local[round]
  for (uint32_t i = tid; i < kCluster * kGroups; i += kThreads) {
    const uint32_t r = i / kGroups, g = i % kGroups;
    st_async4(remote_addr(round_hist(s, round, me) + 4 * g, r), reinterpret_cast<const uint4*>(s.hist_local[round])[g],
              remote_addr(&s.round_full[round], r));
  }
  mbar_wait_cluster(&s.round_full[round], 0);
  uint32_t count = 0;
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) count += round_hist(s, round, r)[tid];
  uint32_t total;
  const uint32_t below = block_exclusive_scan(count, s.scan, &total);
  // keys in bins >= b, and in bins > b
  const uint32_t at_or_above = total - below;
  const uint32_t above = at_or_above - count;
  if (at_or_above >= k && above < k) {
    s.pivot[round] = tid | ((k - above) << 8);
    s.whole[round] = count == k - above;
  }
  __syncthreads();
}

__global__ __launch_bounds__(kThreads, 1) void dsv41_reindex_select(
    const __grid_constant__ CUtensorMap k_map, const uint8_t* __restrict__ q_codes,
    const uint8_t* __restrict__ q_scales, const __nv_bfloat16* __restrict__ weights,
    const int32_t* __restrict__ candidates, const uint8_t* __restrict__ plane, const int32_t* __restrict__ tables,
    const int64_t* __restrict__ slots, const int32_t* __restrict__ positions, const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out, int64_t q_offset, int64_t requests, int64_t row_bytes, int64_t page_bytes,
    int64_t key_bytes, int64_t pitch, int64_t capacity, int32_t topk, float scale) {
  // tcgen05 exists in the architecture-specific code only; the family pass compiles no body
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ uint8_t smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
  const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const uint32_t me = cluster_rank();
  const uint32_t row = blockIdx.y;
  const uint32_t col0 = me * kCols;
  const uint32_t k = static_cast<uint32_t>(topk);

  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_addr(&s.tmem_base)),
                 "r"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&k_map) : "memory");
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      mbar_init(&s.tile_full[t], 32 + 1);  // the warp's cp.async arrivals + the TMA bytes
      mbar_init(&s.mma_done[t], 1);
    }
#pragma unroll
    for (uint32_t t = 0; t < kSlots; ++t) mbar_init(&s.slot_free[t], 128);
    // each round: every CTA's message
#pragma unroll
    for (uint32_t r = 0; r < kRounds; ++r) {
      mbar_init(&s.round_full[r], 1);
      mbar_arrive_expect_tx(&s.round_full[r], kCluster * kGroups * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (uint32_t i = tid; i < kRounds * kBins; i += kThreads) (&s.hist_local[0][0])[i] = 0;
  // no CTA sends into another before that one's round barriers are initialized
  cluster_arrive();
  tc_before_sync();
  __syncthreads();
  tc_after_sync();
  const uint32_t tmem = s.tmem_base;
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int64_t token = q_offset + row;
  if (tid == 0) {
    // the candidate top-k's visible keys (ratio 1)
    const int32_t pos = max(ld_i32(positions + token), 0);
    const int32_t visible = ld_i64(slots + token) >= 0 ? min(pos + 1, static_cast<int32_t>(capacity)) : 0;
    s.meta[0] = visible;
    s.meta[1] = find_request(offsets, static_cast<int32_t>(requests), static_cast<int32_t>(token));
    s.meta[2] = min((visible + static_cast<int32_t>(kBlockKeys) - 1) / static_cast<int32_t>(kBlockKeys),
                    static_cast<int32_t>(kRowBlocks));
  }
  __syncthreads();
  const int32_t visible = s.meta[0];
  int32_t* row_out = out + static_cast<int64_t>(row) * k;

  if (visible <= static_cast<int32_t>(k)) {
    // the candidate top-k's short row: every visible entry, -1 past them
    for (uint32_t t = me * kThreads + tid; t < k; t += kCluster * kThreads)
      row_out[t] = static_cast<int32_t>(t) < visible ? static_cast<int32_t>(t) : -1;
    __threadfence();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    cluster_wait();
    __syncthreads();
    if (warp == 5) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols));
    return;
  }

  // ---- inputs: the CTA's candidate blocks and their pages, the query, the head weights ----
  {
    const int32_t* req_table = tables + static_cast<int64_t>(s.meta[1]) * pitch;
    const int32_t row_blocks = s.meta[2];
    if (tid < kBlocks) {
      const int32_t at = static_cast<int32_t>(col0 / kBlockKeys + tid);
      int32_t blk = at < row_blocks ? ld_i32(candidates + static_cast<int64_t>(row) * kRowBlocks + at) : -1;
      // A candidate block in no page (`NO_PAGE`) is no candidate.
      const int32_t page = blk >= 0 ? ld_i32(req_table + (blk * static_cast<int32_t>(kBlockKeys)) / kPage) : -1;
      if (page < 0) blk = -1;
      s.blocks[tid] = blk;
      s.pages[tid] = page;
    }
    {
      const uint32_t h = tid / 8, c16 = tid % 8;
      const uint4 v = ld_u4(q_codes + (static_cast<int64_t>(row) * kHeads + h) * kIndex + c16 * 16);
      *reinterpret_cast<uint4*>(&s.q[h * kKeyBytes + ((c16 ^ (h & 7)) << 4)]) = v;
    }
    if (tid < kHeads) {
      const uint32_t qs = ld_u32(q_scales + (static_cast<int64_t>(row) * kHeads + tid) * 4);
      reinterpret_cast<uint4*>(s.sf_q)[tid] = make_uint4(qs, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
      const float raw =
          __bfloat162float(__ushort_as_bfloat16(ld_u16(weights + static_cast<int64_t>(row) * kHeads + tid))) * scale;
      s.w[tid] = __bfloat162float(__float2bfloat16(raw));
    }
    fence_proxy_async();
    __syncthreads();
  }

  // ---- gather: warp w loads tile w ----
  {
    const uint32_t tile = warp;
    uint64_t* full = &s.tile_full[tile];
    const uint32_t j = tile * kTileBlocks + lane % kTileBlocks;
    const int32_t mine = s.blocks[j];
    if (lane < kTileBlocks && mine >= 0)
      tma_block(&s.k[tile][lane * kBlockKeys * kKeyBytes], &k_map,
                static_cast<int32_t>((mine * kBlockKeys) % kPage), s.pages[j], full);
    const uint32_t loaded = __popc(__ballot_sync(0xFFFFFFFFu, lane < kTileBlocks && mine >= 0));
    if (lane == 0) mbar_arrive_expect_tx(full, loaded * kBlockTx);
    // keys lane + 32 i fill this lane's 16-byte UTCCP row; a key of no block keeps stale bytes,
    // whose score is masked
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t key = lane + 32 * i;
      const uint32_t b = tile * kTileBlocks + key / kBlockKeys;
      const int32_t blk = s.blocks[b];
      if (blk >= 0) {
        const int64_t in_page = (blk * kBlockKeys) % kPage + key % kBlockKeys;
        const uint8_t* at = plane + key_bytes + static_cast<int64_t>(s.pages[b]) * page_bytes + in_page * row_bytes;
        cp_async4(&s.sf_k[tile][lane * 16 + i * 4], at + kKeyCodes);
      }
    }
    cp_async_arrive(full);
  }

  if (warp == 4 && lane == 0) {
    tc_after_sync();
    utccp_32x128b(tmem + kSfqCol, sf_desc(s.sf_q));
    const uint64_t q_desc = smem_desc_sw128(s.q);
#pragma unroll 1
    for (uint32_t tile = 0; tile < kTiles; ++tile) {
      const uint32_t slot = tile % kSlots;
      mbar_wait(&s.tile_full[tile], 0);
      fence_proxy_async();
      if (tile >= kSlots) mbar_wait(&s.slot_free[slot], 0);
      tc_after_sync();
      const uint32_t sfa = tmem + kSfkCol + tile * 4;
      utccp_32x128b(sfa, sf_desc(s.sf_k[tile]));
      const uint64_t k_desc = smem_desc_sw128(s.k[tile]);
#pragma unroll
      for (uint32_t kk = 0; kk < 4; ++kk) {
        // the operands advance 32 bytes (one K-32 step of the 128-byte rows) a step
        mma_mxf8f6f4(tmem + slot * kHeads, k_desc + kk * 2, q_desc + kk * 2, kInstrDesc[kk], kk, sfa,
                     tmem + kSfqCol);
      }
      mma_commit(&s.mma_done[tile]);
    }
  }

  // ---- epilogue: warps 0-3 own TMEM lanes 32w..32w+31, two tiles per load ----
  if (warp < 4) {
    const int32_t visible_keys = visible;
#pragma unroll 1
    for (uint32_t pair = 0; pair < kTiles; pair += 2) {
      const uint32_t slot = pair % kSlots;
      // a commit tracks every MMA issued before it
      mbar_wait(&s.mma_done[pair + 1], 0);
      tc_after_sync();
      float acc[64];
      tmem_ld64(tmem + ((warp * 32) << 16) + slot * kHeads, acc);
      tc_before_sync();
      if (pair + kSlots < kTiles) {
        mbar_arrive(&s.slot_free[slot]);
        mbar_arrive(&s.slot_free[slot + 1]);
      }
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t col = (pair + half) * kTileKeys + warp * 32 + lane;
        const int32_t blk = s.blocks[col / kBlockKeys];
        const bool valid = blk >= 0 && blk * static_cast<int32_t>(kBlockKeys) + static_cast<int32_t>(col % kBlockKeys) <
                                           visible_keys;
        const uint32_t key = valid ? float_to_ordered_u32(reduce32_relu_weighted(acc + half * kHeads, s.w)) : 0u;
        s.logits[col] = key;
        if (key != 0u) atomicAdd(&s.hist_local[0][key >> 24], 1u);
      }
    }
  }
  tc_before_sync();

  // ---- top-k: radix rounds over the cluster ----
  cluster_wait();  // every CTA's round barriers are initialized
  radix_round(s, 0, me, k);
  if (warp == 5) {
    tc_after_sync();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols));
  }
  const uint32_t first = tid * kPerThread;
  uint32_t keys[kPerThread];
  {
    const uint4 four = *reinterpret_cast<const uint4*>(&s.logits[first]);
    keys[0] = four.x, keys[1] = four.y, keys[2] = four.z, keys[3] = four.w;
  }
  // The pivot prefix: the top 8 (last + 1) bits of the k-th largest key. With fewer than k keys
  // in the row, every key is above a pivot below all of them.
  const bool every = s.pivot[0] == kNoPivot;
  uint32_t last = 0, prefix = every ? 0u : (s.pivot[0] & 0xFF);
  while (!every && !s.whole[last] && last + 1 < kRounds) {
    const uint32_t shift = 24 - 8 * last;
#pragma unroll
    for (uint32_t i = 0; i < kPerThread; ++i) {
      if (keys[i] != 0u && (keys[i] >> shift) == prefix)
        atomicAdd(&s.hist_local[last + 1][(keys[i] >> (shift - 8)) & 0xFF], 1u);
    }
    radix_round(s, last + 1, me, s.pivot[last] >> 8);
    ++last;
    prefix = (prefix << 8) | (s.pivot[last] & 0xFF);
  }
  const uint32_t shift = 24 - 8 * last;
  const uint32_t eq_take = every ? 0u : (s.pivot[last] >> 8);

  // Per source CTA: keys above the pivot prefix and equal to it; thread (r, j) sums bins j,
  // j + 16, ... of source r over the rounds (a round's histogram holds the keys matching the
  // earlier rounds' pivots).
  {
    const uint32_t r = tid / 16, j = tid % 16;
    uint32_t above = 0;
    for (uint32_t round = 0; round <= last; ++round) {
      const uint32_t* hist = round_hist(s, round, r);
      const uint32_t pivot = every ? 0u : (s.pivot[round] & 0xFF);
#pragma unroll
      for (uint32_t b = j; b < kBins; b += 16) above += (every || b > pivot) ? hist[b] : 0u;
    }
#pragma unroll
    for (uint32_t o = 8; o > 0; o >>= 1) above += __shfl_xor_sync(0xFFFFFFFFu, above, o);
    if (j == 0) {
      s.above[r] = above;
      s.equal[r] = every ? 0u : round_hist(s, last, r)[s.pivot[last] & 0xFF];
    }
  }
  // the census of this thread's columns, and its warp's inclusive prefix
  uint32_t gt_bits = 0, eq_bits = 0;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    const bool key = keys[i] != 0u;
    gt_bits |= (key && (every || (keys[i] >> shift) > prefix)) ? 1u << i : 0u;
    eq_bits |= (key && !every && (keys[i] >> shift) == prefix) ? 1u << i : 0u;
  }
  const uint32_t packed = __popc(gt_bits) << 16 | __popc(eq_bits);
  uint32_t packed_inc = packed;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, packed_inc, o);
    if (lane >= o) packed_inc += t;
  }
  if (lane == 31) s.scan[warp] = packed_inc;
  __syncthreads();
  uint32_t above_all = 0, above_before = 0, eq_before = 0;
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) {
    above_all += s.above[r];
    above_before += r < me ? s.above[r] : 0;
    eq_before += r < me ? s.equal[r] : 0;
  }
  uint32_t packed_before = packed_inc - packed;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) packed_before += w < warp ? s.scan[w] : 0;
  // the equal keys taken are the eq_take lowest columns of the row
  uint32_t eq_rank = eq_before + (packed_before & 0xFFFF);
  uint32_t pos = above_before + (packed_before >> 16) + min(eq_rank, eq_take);
  uint32_t take_bits = gt_bits;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if (eq_bits >> i & 1u) {
      if (eq_rank < eq_take) take_bits |= 1u << i;
      ++eq_rank;
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if (take_bits >> i & 1u) {
      const uint32_t local = first + i;
      row_out[pos++] = (s.blocks[local / kBlockKeys] << 3) | static_cast<int32_t>(local & 7);
    }
  }
  // fewer than k keys: -1 past them
  if (every && me == 0) {
    for (uint32_t t = above_all + tid; t < k; t += kThreads) row_out[t] = -1;
  }
  // a dependent that reads the selection before its own wait sees it
  __threadfence();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif  // __CUDA_ARCH_FEAT_SM100_ALL
}

// cuTensorMapEncodeTiled through the runtime's driver entry point (the module links cudart only), resolved once per
// process (the plan entry resolves it before any capture); atomic, as plan entries for different devices run on
// different threads at once.
PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static std::atomic<PFN_cuTensorMapEncodeTiled_v12000> resolved{nullptr};
  PFN_cuTensorMapEncodeTiled_v12000 encode = resolved.load(std::memory_order_acquire);
  if (encode == nullptr) {
    void* entry = nullptr;
    cudaDriverEntryPointQueryResult found;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found) ==
            cudaSuccess &&
        found == cudaDriverEntryPointSuccess) {
      encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
      resolved.store(encode, std::memory_order_release);
    }
  }
  return encode;
}

// Raises the kernel's dynamic shared memory to `kSmemBytes` and allows its 16-CTA clusters on the current device, once
// per device: both are constants of the kernel, so a later launch on the device finds them set and changes nothing
// (the plan entry sets them before any capture).
cudaError_t raise_attributes() {
  static std::atomic<bool> raised[64]{};
  int device = 0;
  if (!hlse_overlap::device_of(&device)) return cudaErrorInvalidDevice;
  if (device < 0 || device >= 64) return cudaErrorInvalidDevice;
  if (raised[device].load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t status = cudaFuncSetAttribute(dsv41_reindex_select, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kSmemBytes));
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(dsv41_reindex_select, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (status == cudaSuccess) raised[device].store(true, std::memory_order_release);
  return status;
}

// What a call of the module does: the plan entry's host work alone, or that work and the launch.
enum class Use { kPlan, kLaunch };

// Checks the call; resolves the tensor-map encoder and raises the kernel's attributes (`raise_attributes`); for a
// launch, encodes the keys' tensor map and launches. A call of no rows does nothing.
template <Use U>
int32_t use_reindex_select(hlse_reindex_select_call* call, void* raw_stream) {
  call->error[0] = '\0';
  char* error = call->error;
  const size_t bytes = sizeof(call->error);
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);

  const int64_t rows = call->rows;
  if (rows == 0) return 0;
  if (rows < 0 || rows > static_cast<int64_t>(kMaxRows))
    return hlse_overlap::fail(error, bytes, "reindex_select_sm100: rows must be 1..8");
  if (call->topk <= 0 || call->topk > static_cast<int64_t>(kMaxTopk))
    return hlse_overlap::fail(error, bytes, "reindex_select_sm100: topk must be 1..2048");
  if (call->q_codes == nullptr || call->q_scales == nullptr || call->weights == nullptr ||
      call->candidates == nullptr || call->plane == nullptr || call->tables == nullptr || call->slots == nullptr ||
      call->positions == nullptr || call->offsets == nullptr || call->out == nullptr)
    return hlse_overlap::fail(error, bytes, "reindex_select_sm100: null pointer");

  // The keys as a [pages, 64, 128] map of 4-bit codes: rows `row_bytes` apart, pages
  // `page_bytes` apart, the key at `key_off` of a row; a load brings one block of 8 rows.
  const uint64_t row_bytes = static_cast<uint64_t>(call->width) * 2;
  const uint64_t page_bytes = static_cast<uint64_t>(call->page_stride) * 2;
  const uint64_t key_bytes = static_cast<uint64_t>(call->key_off) * 2;
  const uint8_t* keys = static_cast<const uint8_t*>(call->plane) + key_bytes;
  if ((reinterpret_cast<uintptr_t>(keys) & 31u) != 0 || (row_bytes & 31u) != 0 || (page_bytes & 31u) != 0)
    return hlse_overlap::fail(error, bytes,
                                  "reindex_select_sm100: the index keys need 32-byte aligned rows and pages");
  const PFN_cuTensorMapEncodeTiled_v12000 encode = encode_tiled();
  if (encode == nullptr)
    return hlse_overlap::fail(error, bytes, "reindex_select_sm100: no cuTensorMapEncodeTiled");

  cudaError_t status = raise_attributes();
  if (status != cudaSuccess) return hlse_overlap::fail(error, bytes, cudaGetErrorString(status));
  if constexpr (U == Use::kPlan) return 0;

  // The keys' tensor map is a launch's own work on the call's addresses; a plan encodes none.
  CUtensorMap k_map;
  const cuuint64_t dims[3] = {kIndex, kPage, static_cast<cuuint64_t>(call->pages)};
  const cuuint64_t strides[2] = {row_bytes, page_bytes};
  const cuuint32_t box[3] = {kIndex, kBlockKeys, 1};
  const cuuint32_t element[3] = {1, 1, 1};
  if (encode(&k_map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 3, const_cast<uint8_t*>(keys), dims, strides, box,
             element, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return hlse_overlap::fail(error, bytes, "reindex_select_sm100: cuTensorMapEncodeTiled failed");

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kCluster, static_cast<unsigned>(rows), 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attributes[2] = {};
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = kCluster;
  attributes[0].val.clusterDim.y = 1;
  attributes[0].val.clusterDim.z = 1;
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  status = cudaLaunchKernelEx(
      &config, dsv41_reindex_select, k_map, static_cast<const uint8_t*>(call->q_codes),
      static_cast<const uint8_t*>(call->q_scales), static_cast<const __nv_bfloat16*>(call->weights),
      static_cast<const int32_t*>(call->candidates), static_cast<const uint8_t*>(call->plane),
      static_cast<const int32_t*>(call->tables), static_cast<const int64_t*>(call->slots),
      static_cast<const int32_t*>(call->positions), static_cast<const int32_t*>(call->offsets),
      static_cast<int32_t*>(call->out), call->q_offset, call->requests, static_cast<int64_t>(row_bytes),
      static_cast<int64_t>(page_bytes), static_cast<int64_t>(key_bytes), call->pitch, call->capacity,
      static_cast<int32_t>(call->topk), call->scale);
  if (status != cudaSuccess) return hlse_overlap::fail(error, bytes, cudaGetErrorString(status));
  return 0;
}

}  // namespace

/// Launches the fused candidate consumer on `raw_stream`: grid (16, rows) of 16-CTA clusters
/// with programmatic dependent launch. Rows past 8, a top-k past 2048, or a plane layout the TMA
/// cannot address are refused with a message in `call->error`.
extern "C" int32_t hlse_launch(hlse_reindex_select_call* call, void* raw_stream) {
  if (call == nullptr) return 1;
  return use_reindex_select<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first, done before any
/// capture of a launch. It resolves the tensor-map encoder and raises the kernel's attributes on
/// the current device (`raise_attributes`), runs nothing on the device (`plan->runs` stays 0) and
/// refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(const hlse_reindex_select_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) return 1;

  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_reindex_select_call*>(call);
  return use_reindex_select<Use::kPlan>(reported, raw_stream);
}
