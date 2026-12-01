// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a native CUDA library (`cuda.native`, linked with `-lcuda`) for
// dense and fused grouped MXFP8 linear projections:
// - `block_linear_tcgen05_sm100` (`tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale`, M_mma=128,
//   N_mma=BM in {8,16,32,64,128}, 7-warp split TMA/scale producers, STAGES=4 at BM=64 / STAGES=3
//   at BM<=32 and BM=128), supporting BF16 output with 2D `a_scale` (`op=0`), fused MXFP8 quant
//   with 2D scales (`op=1`), fused MXFP8 quant with 1D 128x4 VEC32_UE8M0 pre-swizzled scales
//   (`op=2`), and BF16 output consuming native 1D 128x4 VEC32_UE8M0 pre-swizzled `a_scale`
//   (`op=4`, zero transpose/swizzle launch).
// - `mxfp8_warp_splitk_sm100` (`op=3` dense BF16 output, `op=5` grouped fused MXFP8 quant,
//   `op=6` dense BF16 output whose epilogue also stores the rows into the Lamport HC all-reduce's
//   data ring): zero-TMEM single-launch `cp.async` + warp split-K `mma.m16n8k16` for small
//   batches (`rows <= 16`), with no partials and no split-K reduction launch.
// - `block_linear_c4_dsmem_kernel` (`op=7`): cluster `(1, 1, 4)` split-K=4 `tcgen05` whose four
//   CTAs reduce their accumulators through distributed shared memory (deep wide `wq_kv`,
//   `33 <= rows <= 256`), with no partial buffer.
//
// Key Blackwell optimizations:
// - Host-side `cuTensorMapEncodeTiled` passed via `__grid_constant__ CUtensorMap` eliminates all
//   per-CTA GPU `tensormap.cp_fenceproxy` / `UTMACCTL.IV` / `tmap_ws` workspace allocations and
//   fires cycle-1 static weight `cp.async.bulk.prefetch.tensor.2d` + static `w_sc` preloads before
//   `griddepcontrol.wait`.
// - Dedicated Warp 4 (pure async TMA) and Warp 6 (scales + small-BM activations) decouple TMA
//   dispatch from global `LDG` latency so all `STAGES` pipeline slabs stay continuously in flight.
// - TMEM + SMEM budgets sustain 3 CTAs/SM @ BM<=32 (128 cols, ACC_BUFS=2, STAGES=3), 2 CTAs/SM @
//   BM=64 (256 cols, ACC_BUFS=2, STAGES=4), and 2 CTAs/SM @ BM=128 (256 cols, ACC_BUFS=1, STAGES=3,
//   100.1 KiB SMEM/CTA), with single-instruction coalesced 128-bit `a_scale` loads on `op=4`.
// - Zero local-memory stack spills (`0 LDL/STL`), 4-way batched coherent `float4` split-K loads in
//   `linear_sum_sm100` / `linear_sum_quant_sm100`, and power-of-2 shift indexing (0 64-bit div).
// - Full Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization=1`)
//   with `tcgen05.alloc` and coherent activation/scale loads strictly after `griddepcontrol.wait`,
//   and `tcgen05.dealloc` strictly before `griddepcontrol.launch_dependents`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <type_traits>

#include "lamport_rings.cuh"

typedef struct evoserve_block_linear_call {
  const void* a_ptr;
  const void* a_sc_ptr;
  const void* w_ptr;
  const void* w_sc_ptr;
  void* out_ptr;
  void* out_scales_ptr;
  void* part_ptr;
  int64_t rows;
  int64_t width;
  int64_t depth;
  int64_t a_pitch;
  int64_t s_pitch;
  int64_t out_pitch;
  int64_t groups;
  int64_t splits;
  int64_t chunk_k;
  int64_t bm;
  int64_t grid_blocks;
  int64_t op;
  char error[512];
} evoserve_block_linear_call;

static_assert(sizeof(evoserve_block_linear_call) == 664,
              "evoserve_block_linear_call size must match block_linear_sm100_build.py");
static_assert(offsetof(evoserve_block_linear_call, error) == 152,
              "evoserve_block_linear_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxDevices = 16;
static constexpr int kNumKernelSlots = 96;

template <int BM>
__host__ __device__ constexpr int bl_stages() {
  return (BM == 64) ? 4 : 3;
}

template <int BM>
__host__ __device__ constexpr int bl_acc_bufs() {
  return (BM >= 128) ? 1 : 2;
}

template <int BM>
__host__ __device__ constexpr size_t bl_smem_bytes() {
  return static_cast<size_t>(bl_stages<BM>()) * (16384u + static_cast<size_t>(BM) * 128u + 1024u) +
         128u;
}

template <int BM>
__host__ __device__ constexpr size_t bl_c4_dsmem_smem_bytes() {
  constexpr int STAGES = 3;
  const size_t raw = static_cast<size_t>(STAGES) *
                         (16384u + static_cast<size_t>(BM) * 128u + 1024u) +
                     static_cast<size_t>(2 * STAGES + 2) * 8u + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

// ---------------------------------------------------------------------------
// Shared device helpers (used across both reduction and tcgen05 kernels)
// ---------------------------------------------------------------------------

// Re-anchor a step-produced global pointer immediately after `griddepcontrol.wait` so non-volatile
// `ld.global.ca.*` loads stay strictly below `ACQBULK` while letting `ptxas` overlap consecutive
// activation and split-K partial loads in flight without `::: "memory"` serialization.
template <typename T>
__device__ __forceinline__ const T* launder_after_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

// Coherent non-`.nc` global load for upstream-produced buffers (paired with `launder_after_wait`
// after `griddepcontrol.wait`) so `ptxas` emits weak `LDG.E.128` strictly post-`ACQBULK` (avoiding
// `.ca` which lowers to `.STRONG.SM` on sm_100a) and schedules 4-way split-K loads back-to-back.
__device__ __forceinline__ float4 ld_global_f4(const void* ptr) {
  float4 v;
  asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  const uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index within `[ceil128(rows), ceil4(k_sf)]`.
__device__ __forceinline__ size_t bl_sf_swizzle_idx(int r, int c, int k_sf_tiles) {
  const int r_tile = r >> 7;
  const int c_tile = c >> 2;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  const int c_in_4 = c & 3;
  return (static_cast<size_t>(r_tile) * k_sf_tiles + c_tile) * 512ULL +
         (static_cast<size_t>(r_in_32) * 16ULL + r_sub * 4ULL + c_in_4);
}

// Writes one UE8M0 scale byte into NVIDIA 128x4 VEC32_UE8M0 pre-swizzled layout and distributes
// trailing column (`k_sf..k_sf_pad`) and row (`rows..m_pad`) `127u` (`1.0`) padding across all
// active rows (`pr = rows + r; pr < m_pad; pr += rows`) so no single boundary thread serializes.
__device__ __forceinline__ void store_swizzled_scale(
    uint8_t* __restrict__ out_scales_ptr,
    int r,
    int c,
    int rows,
    int k_sf,
    uint8_t ec) {
  const int k_sf_tiles = (k_sf + 3) >> 2;
  const int k_sf_pad = k_sf_tiles << 2;
  out_scales_ptr[bl_sf_swizzle_idx(r, c, k_sf_tiles)] = ec;
  if (c == k_sf - 1) {
#pragma unroll 1
    for (int pc = k_sf; pc < k_sf_pad; ++pc) {
      out_scales_ptr[bl_sf_swizzle_idx(r, pc, k_sf_tiles)] = 127u;
    }
  }
  if (rows & 127) {
    const int m_pad = (rows + 127) & ~127;
#pragma unroll 1
    for (int pr = rows + r; pr < m_pad; pr += rows) {
      out_scales_ptr[bl_sf_swizzle_idx(pr, c, k_sf_tiles)] = 127u;
      if (c == k_sf - 1) {
#pragma unroll 1
        for (int pc = k_sf; pc < k_sf_pad; ++pc) {
          out_scales_ptr[bl_sf_swizzle_idx(pr, pc, k_sf_tiles)] = 127u;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Blackwell sm_100a inline PTX primitives (compiled only in sm_100a pass)
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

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

__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               : : "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_expect_tx_only(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;"
               : : "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ uint64_t l2_evict_normal() {
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
}

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst_smem,
    const CUtensorMap* tmap,
    int c0,
    int c1,
    uint32_t mbar_smem,
    uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      : : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
}

// Pin pre-wait static weight/scale loads in live registers before `griddepcontrol.wait` so
// `ptxas` cannot sink immutable preloads below `ACQBULK`.
__device__ __forceinline__ void pin_before_wait_u32x4(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : : "memory");
}

// Streaming read-only load for warp-coalesced static weight scales (loaded once per 4096-K block
// in DSMEM split-K kernels with zero L1 reuse): bypasses L1 (`L1::no_allocate`), requests 256B L2
// sectors (`L2::256B`), and applies `hint` (`L2_EVICT_FIRST` when `tiles_m == 1`).
__device__ __forceinline__ uint32_t ld_weight_sc_stream_u32(const void* ptr, uint64_t hint) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
      : "=r"(v)
      : "l"(ptr), "l"(hint));
  return v;
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm("ld.global.v2.u32 {%0, %1}, [%2];"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
}

__device__ __forceinline__ void cp_async_cg16(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_cg16_hint(
    uint32_t dst_smem, const void* src_gmem, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               : : "r"(dst_smem), "l"(src_gmem), "l"(policy));
}

__device__ __forceinline__ void cp_async_cg16_zfill_hint(
    uint32_t dst_smem, const void* src_gmem, int src_bytes, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               : : "r"(dst_smem), "l"(src_gmem), "r"(src_bytes), "l"(policy));
}

__device__ __forceinline__ void cp_async_ca4(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_ca4_zfill(
    uint32_t dst_smem, const void* src_gmem, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               : : "r"(dst_smem), "l"(src_gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(mbar_smem));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

template <int BYTE_IDX>
__device__ __forceinline__ float e8m0_byte_to_f32(uint32_t w) {
  float out;
  if constexpr (BYTE_IDX == 0) {
    asm("{ .reg .b16 lo, hi; .reg .b32 t; mov.b32 {lo, hi}, %1; "
        "cvt.rn.bf16x2.ue8m0x2 t, lo; shl.b32 %0, t, 16; }"
        : "=f"(out) : "r"(w));
  } else if constexpr (BYTE_IDX == 1) {
    asm("{ .reg .b16 lo, hi; .reg .b32 t; mov.b32 {lo, hi}, %1; "
        "cvt.rn.bf16x2.ue8m0x2 t, lo; and.b32 %0, t, 0xFFFF0000; }"
        : "=f"(out) : "r"(w));
  } else if constexpr (BYTE_IDX == 2) {
    asm("{ .reg .b16 lo, hi; .reg .b32 t; mov.b32 {lo, hi}, %1; "
        "cvt.rn.bf16x2.ue8m0x2 t, hi; shl.b32 %0, t, 16; }"
        : "=f"(out) : "r"(w));
  } else {
    asm("{ .reg .b16 lo, hi; .reg .b32 t; mov.b32 {lo, hi}, %1; "
        "cvt.rn.bf16x2.ue8m0x2 t, hi; and.b32 %0, t, 0xFFFF0000; }"
        : "=f"(out) : "r"(w));
  }
  return out;
}

__device__ __forceinline__ void unpack_e4m3x4_to_f16x2(
    uint32_t reg, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; "
      "cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }"
      : "=r"(lo), "=r"(hi) : "r"(reg));
}

__device__ __forceinline__ void mma_m16n8k16_dual_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a_lo0, uint32_t a_lo1, uint32_t a_hi0, uint32_t a_hi1,
    uint32_t b_lo0, uint32_t b_hi0,
    uint32_t a_lo2, uint32_t a_lo3, uint32_t a_hi2, uint32_t a_hi3,
    uint32_t b_lo1, uint32_t b_hi1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%10, %11, %12, %13}, {%14, %15}, {%0, %1, %2, %3};"
      : "=&f"(d0), "=&f"(d1), "=&f"(d2), "=&f"(d3)
      : "r"(a_lo0), "r"(a_lo1), "r"(a_hi0), "r"(a_hi1),
        "r"(b_lo0), "r"(b_hi0),
        "r"(a_lo2), "r"(a_lo3), "r"(a_hi2), "r"(a_hi3),
        "r"(b_lo1), "r"(b_hi1));
}

__device__ __forceinline__ float scaled_fma_rn(float d, float ws, float xs, float acc) {
  float out;
  asm("{ .reg .f32 s; mul.rn.f32 s, %2, %3; fma.rn.f32 %0, %1, s, %4; }"
      : "=f"(out) : "f"(d), "f"(ws), "f"(xs), "f"(acc));
  return out;
}

__device__ __forceinline__ uint64_t make_smem_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ uint64_t make_sf_smem_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | (1ULL << 46) | (1ULL << 16) | (8ULL << 32);
}

__device__ __forceinline__ void tcgen05_cp_sf(uint32_t tmem_col, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               : : "r"(tmem_col), "l"(smem_desc));
}

__device__ __forceinline__ void tcgen05_mma_mxf8(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %6, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
      "[%0], %1, %2, %3, [%4], [%5], p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc));
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

__device__ __forceinline__ uint32_t bl_cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void bl_cluster_sync_relaxed() {
  asm volatile(
      "barrier.cluster.arrive.relaxed.aligned;\n"
      "barrier.cluster.wait.aligned;\n"
      :
      :
      : "memory");
}

__device__ __forceinline__ void bl_stas_cluster_f1(
    void* dst_local_smem, uint32_t local_mbar_smem, uint32_t peer_rank, float val) {
  const uint32_t dst_addr = smem_u32(dst_local_smem);
  asm volatile(
      "{\n"
      "  .reg .u32 rem, rmb;\n"
      "  mapa.shared::cluster.u32 rem, %0, %2;\n"
      "  mapa.shared::cluster.u32 rmb, %1, %2;\n"
      "  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 "
      "[rem], %3, [rmb];\n"
      "}\n"
      :
      : "r"(dst_addr), "r"(local_mbar_smem), "r"(peer_rank), "f"(val)
      : "memory");
}

__device__ __forceinline__ void bl_stas_cluster_f2(
    void* dst_local_smem, uint32_t local_mbar_smem, uint32_t peer_rank, float2 val) {
  const uint32_t dst_addr = smem_u32(dst_local_smem);
  asm volatile(
      "{\n"
      "  .reg .u32 rem, rmb;\n"
      "  mapa.shared::cluster.u32 rem, %0, %2;\n"
      "  mapa.shared::cluster.u32 rmb, %1, %2;\n"
      "  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 "
      "[rem], {%3, %4}, [rmb];\n"
      "}\n"
      :
      : "r"(dst_addr), "r"(local_mbar_smem), "r"(peer_rank), "f"(val.x), "f"(val.y)
      : "memory");
}

__device__ __forceinline__ void bl_stas_cluster_f4(
    void* dst_local_smem, uint32_t local_mbar_smem, uint32_t peer_rank, float4 val) {
  const uint32_t dst_addr = smem_u32(dst_local_smem);
  asm volatile(
      "{\n"
      "  .reg .u32 rem, rmb;\n"
      "  mapa.shared::cluster.u32 rem, %0, %2;\n"
      "  mapa.shared::cluster.u32 rmb, %1, %2;\n"
      "  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[rem], {%3, %4, %5, %6}, [rmb];\n"
      "}\n"
      :
      : "r"(dst_addr), "r"(local_mbar_smem), "r"(peer_rank), "f"(val.x), "f"(val.y), "f"(val.z),
        "f"(val.w)
      : "memory");
}

// Quantizes one row of 32 contiguous columns held across the 32 lanes of a single epilogue warp
// (`n_global = nt_g * 128 + warp * 32 + lane`), bit-exact with `linear_sum_quant_sm100`.
template <bool SWIZZLE_SCALES>
__device__ __forceinline__ void store_quant_row(
    float raw_val,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t row,
    int64_t out_pitch,
    int n_global,
    int lane) {
  const float val = __bfloat162float(__float2bfloat16(raw_val));
  float amax = fmaxf(fabsf(val), 1e-4f);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
  }
  const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
  const uint16_t pk = dsv41_pack_e4m3x2(val * inv_s, val * inv_s);
  const uint32_t b0 = static_cast<uint32_t>(pk & 0xFFu);
  const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
  const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
  const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
  if ((lane & 3) == 0) {
    *reinterpret_cast<uint32_t*>(out_codes_ptr + row * out_pitch + n_global) =
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  if (lane == 0) {
    if constexpr (SWIZZLE_SCALES) {
      store_swizzled_scale(
          out_scales_ptr, static_cast<int>(row), n_global >> 5, static_cast<int>(rows),
          static_cast<int>(out_pitch >> 5), ec);
    } else {
      out_scales_ptr[row * (out_pitch >> 5) + (n_global >> 5)] = ec;
    }
  }
}

// Fully unrolled epilogue store keeping `v[0..CHUNK-1]` 100% in registers (0 local stack).
// When `PUBLISH_MC == true` (`wo_b` `op=8`), scrubs `-0.0`, packs 8 adjacent lanes via warp
// shuffles into coalesced 128-bit `uint4` writes to `out_ptr`, and immediately emits
// `multimem.st.relaxed.sys.global.v4.bf16x2` directly into the Lamport data ring (`mc_lane_base`).
template <int CHUNK, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES, bool PUBLISH_MC = false>
__device__ __forceinline__ void store_mxfp8_chunk(
    const float (&v)[CHUNK],
    int cur_lim,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int sp,
    int64_t rows,
    int row0,
    int64_t out_pitch,
    int n_global,
    int lane,
    uint4* mc_lane_base = nullptr) {
  if constexpr (SPLIT_K) {
    (void)mc_lane_base;
    float* pb = part_ptr + (static_cast<int64_t>(sp) * rows + row0) * out_pitch + n_global;
    if (cur_lim == CHUNK) {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        pb[static_cast<int64_t>(m) * out_pitch] = v[m];
      }
    } else {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        if (m < cur_lim) {
          pb[static_cast<int64_t>(m) * out_pitch] = v[m];
        }
      }
    }
  } else if constexpr (QUANT_OUT) {
    (void)mc_lane_base;
    if (cur_lim == CHUNK) {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        store_quant_row<SWIZZLE_SCALES>(
            v[m], out_codes_ptr, out_scales_ptr, rows, row0 + m, out_pitch, n_global, lane);
      }
    } else {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        if (m < cur_lim) {
          store_quant_row<SWIZZLE_SCALES>(
              v[m], out_codes_ptr, out_scales_ptr, rows, row0 + m, out_pitch, n_global, lane);
        }
      }
    }
  } else if constexpr (PUBLISH_MC) {
    const int64_t out_pitch_u4 = out_pitch >> 3;
    const int64_t col_u4 = static_cast<int64_t>(n_global) >> 3;
    auto emit_row = [&](int m) {
      uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16(v[m]));
      if (b16 == 0x8000u) {
        b16 = 0u;
      }
      const uint32_t b_lo = static_cast<uint32_t>(b16);
      const uint32_t b_hi = __shfl_down_sync(0xFFFFFFFFu, b_lo, 1);
      const uint32_t pair = b_lo | (b_hi << 16);
      const uint32_t w0 = pair;
      const uint32_t w1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
      const uint32_t w2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
      const uint32_t w3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
      if ((lane & 7) == 0) {
        const int64_t u4_idx = static_cast<int64_t>(row0 + m) * out_pitch_u4 + col_u4;
        reinterpret_cast<uint4*>(out_ptr)[u4_idx] = make_uint4(w0, w1, w2, w3);
        uint4* dst = mc_lane_base + u4_idx;
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                     : "memory");
      }
    };
    if (cur_lim == CHUNK) {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        emit_row(m);
      }
    } else {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        if (m < cur_lim) {
          emit_row(m);
        }
      }
    }
  } else {
    (void)mc_lane_base;
    __nv_bfloat16* ob = out_ptr + static_cast<int64_t>(row0) * out_pitch + n_global;
    if (cur_lim == CHUNK) {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        ob[static_cast<int64_t>(m) * out_pitch] = __float2bfloat16(v[m]);
      }
    } else {
#pragma unroll
      for (int m = 0; m < CHUNK; ++m) {
        if (m < cur_lim) {
          ob[static_cast<int64_t>(m) * out_pitch] = __float2bfloat16(v[m]);
        }
      }
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// 1. MXFP8 `block_linear_tcgen05_sm100` (M_mma=128, N_mma=BM, 7 warps)
// ---------------------------------------------------------------------------

template <
    int BM,
    bool SPLIT_K,
    bool QUANT_OUT,
    bool SWIZZLE_SCALES,
    bool SWIZZLED_A_SC = false,
    bool PUBLISH_MC = false>
__device__ __forceinline__ void block_linear_tcgen05_body(
    const CUtensorMap* w_tmap,
    const CUtensorMap* a_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t groups,
    int64_t splits,
    int64_t chunk_k,
    void* mc_window_base = nullptr,
    void* local_window_base = nullptr,
    int64_t rank = 0,
    int64_t ranks = 1) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64 || BM == 128,
                "BM must be 8, 16, 32, 64, or 128");
  static_assert(!(SPLIT_K && QUANT_OUT), "SPLIT_K writes FP32 partials for linear_sum_quant_sm100");
  static_assert(!SWIZZLED_A_SC || BM >= 32, "SWIZZLED_A_SC requires BM >= 32");
  // BM == 64: 4 stages + ACC_BUFS=2 at 2 CTAs/SM (`2 * 100.1 KiB <= 227 KiB`, 160 <= 256 TMEM).
  // BM == 128: 3 stages + ACC_BUFS=1 at 2 CTAs/SM (`2 * 100.1 KiB <= 227 KiB`, 152 <= 256 TMEM).
  // BM <= 32: 3 stages + ACC_BUFS=2 at 3 CTAs/SM (`3 * 63.1 KiB <= 227 KiB`, 88 <= 128 TMEM).
  static constexpr int STAGES = bl_stages<BM>();
  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int ACC_BUFS = bl_acc_bufs<BM>();
  static constexpr int TMEM_COLS = (BM >= 64) ? 256 : 128;
  static_assert(ACC_BUFS * ACC_COLS + STAGES * 8 <= TMEM_COLS,
                "TMEM accumulator + scale-factor columns must fit in TMEM_COLS");
  static_assert((2 * STAGES + 2 * ACC_BUFS) * 8 <= 128, "mbarrier array must fit in 128B tail");
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BM / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800000u | N_BITS | 0x00u,
      0x28800000u | N_BITS | 0x10u,
      0x48800000u | N_BITS | 0x20u,
      0x68800000u | N_BITS | 0x30u,
  };
  static constexpr int W_BYTES = 16384;
  static constexpr int A_BYTES = BM * 128;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_a)[A_BYTES] = reinterpret_cast<uint8_t (*)[A_BYTES]>(smem_raw + STAGES * W_BYTES);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + STAGES * (W_BYTES + A_BYTES));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sfb + STAGES);
  __shared__ uint32_t s_tmem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles_per_g = static_cast<int>(width >> 7);
  const int total_n_tiles = n_tiles_per_g * static_cast<int>(groups);
  const int tiles_m = static_cast<int>((rows + BM - 1) / BM);
  const int total_work = total_n_tiles * tiles_m * static_cast<int>(splits);
  const int ks_w = static_cast<int>(depth >> 5);
  const uint64_t pf_policy = l2_evict_normal();

  // Keep concurrent M-tile weights warm in L2 without evicting `L2_EVICT_LAST` activations;
  // stream single-M-tile weights with `L2_EVICT_FIRST`.
  const uint64_t w_hint = (tiles_m > 1) ? pf_policy : L2_EVICT_FIRST;

  // Prologue strictly BEFORE `griddepcontrol.wait` (zero dynamic reads, zero TMEM, zero
  // `__syncthreads`): Warp 4's elected lane initializes mbarriers (keeping uniform 33-arrival
  // `full_bar` so Warp 6 avoids `WARPSYNC` divergence) and immediately TMA-streams static weight
  // slabs `0..pre_w-1` directly into `s_w`, while Warp 6 preloads slab-0 static weight scales.
  int pre_w = 0;
  uint32_t ws0_pre = 0x7F7F7F7Fu;
  uint32_t ws1_pre = 0x7F7F7F7Fu;
  uint32_t ws2_pre = 0x7F7F7F7Fu;
  uint32_t ws3_pre = 0x7F7F7F7Fu;
  if (warp == 4) {
    if (elect_one()) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) {
        // 1 tx-arrive from Warp 4 TMA + 32 uniform lane arrives from Warp 6 scale/act loader.
        mbar_init(smem_u32(&s_mbars[s]), 33);
        mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
      }
#pragma unroll
      for (int b = 0; b < ACC_BUFS; ++b) {
        mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
        mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + b]), 4);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
      if (blockIdx.x < static_cast<unsigned>(total_work)) {
        const int work0 = static_cast<int>(blockIdx.x);
        const int sp0 = SPLIT_K ? (work0 % static_cast<int>(splits)) : 0;
        const int tmp0 = SPLIT_K ? (work0 / static_cast<int>(splits)) : work0;
        const int nt_g0 = tmp0 / tiles_m;
        const int n0_g0 = nt_g0 * 128;
        const int k_start0 = SPLIT_K ? (sp0 * static_cast<int>(chunk_k)) : 0;
        const int k_end0 = SPLIT_K ? min(k_start0 + static_cast<int>(chunk_k), static_cast<int>(depth))
                                   : static_cast<int>(depth);
        pre_w = min(STAGES, (k_end0 - k_start0) >> 7);
        for (int s = 0; s < pre_w; ++s) {
          const uint32_t fb = smem_u32(&s_mbars[s]);
          mbar_expect_tx_only(fb, static_cast<uint32_t>(W_BYTES));
          tma_load_2d_hint(smem_u32(s_w[s]), w_tmap, k_start0 + s * 128, n0_g0, fb, w_hint);
        }
      }
    }
  } else if (warp == 6) {
    if (blockIdx.x < static_cast<unsigned>(total_work)) {
      const int work0 = static_cast<int>(blockIdx.x);
      const int sp0 = SPLIT_K ? (work0 % static_cast<int>(splits)) : 0;
      const int tmp0 = SPLIT_K ? (work0 / static_cast<int>(splits)) : work0;
      const int nt_g0 = tmp0 / tiles_m;
      const int n0_g0 = nt_g0 * 128;
      const int k_start0 = SPLIT_K ? (sp0 * static_cast<int>(chunk_k)) : 0;
      const int k_end0 = SPLIT_K ? min(k_start0 + static_cast<int>(chunk_k), static_cast<int>(depth))
                                 : static_cast<int>(depth);
      if (k_start0 < k_end0) {
        const uint8_t* w_sc_g0 = w_sc_ptr + static_cast<int64_t>(n0_g0 >> 5) * ks_w;
        const int ks0 = k_start0 >> 5;
        ws0_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g0 + 0 * ks_w + ks0));
        ws1_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g0 + 1 * ks_w + ks0));
        ws2_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g0 + 2 * ks_w + ks0));
        ws3_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g0 + 3 * ks_w + ks0));
      }
    }
    pin_before_wait_u32x4(ws0_pre, ws1_pre, ws2_pre, ws3_pre);
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // `tcgen05.alloc` also stays below it.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_ptr = launder_after_wait(a_ptr);
  a_sc_ptr = launder_after_wait(a_sc_ptr);
  if (warp == 0) {
    const uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 : : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  const uint32_t full_bar_base = smem_u32(&s_mbars[0]);
  const uint32_t empty_bar_base = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full_base = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty_base = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);

  if (warp == 4) {
    // Pure async TMA producer: zero global `LDG` stalls so all `STAGES` stay in flight.
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
        const int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
        const int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
        const int mt = tmp % tiles_m;
        const int nt_g = tmp / tiles_m;
        const int g = nt_g / n_tiles_per_g;
        const int n0_global = nt_g * 128;
        const int m0 = mt * BM;
        const int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
        const int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                                  : static_cast<int>(depth);
        const int k_base_a = g * static_cast<int>(depth);
        const uint32_t tx = W_BYTES + ((BM >= 32) ? A_BYTES : 0);

        for (int k = k_start; k < k_end; k += 128) {
          const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
          const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
          if (slab_total >= STAGES) {
            mbar_wait(empty_bar, empty_ph);
          }
          if (slab_total < pre_w) {
            if constexpr (BM >= 32) {
              mbar_expect_tx(full_bar, static_cast<uint32_t>(A_BYTES));
              tma_load_2d_hint(
                  smem_u32(s_a[stage]), a_tmap, k_base_a + k, m0, full_bar, L2_EVICT_LAST);
            } else {
              mbar_arrive(full_bar);
            }
          } else {
            mbar_expect_tx(full_bar, tx);
            tma_load_2d_hint(smem_u32(s_w[stage]), w_tmap, k, n0_global, full_bar, w_hint);
            if constexpr (BM >= 32) {
              tma_load_2d_hint(
                  smem_u32(s_a[stage]), a_tmap, k_base_a + k, m0, full_bar, L2_EVICT_LAST);
            }
          }
          if (++stage == STAGES) {
            stage = 0;
            empty_ph ^= 1u;
          }
          ++slab_total;
        }
      }
    }
    // For single-pass projections (`!SPLIT_K`), release PDL dependents immediately once all TMA
    // loads are issued so downstream kernels stream their weights while our epilogue drains.
    // Keep split-K release after `tcgen05.dealloc` so 512..1024-CTA `linear_sum*` does not contend
    // with 2-CTA/SM split-K epilogues.
    if constexpr (!SPLIT_K) {
      __syncwarp();
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    }
  } else if (warp == 6) {
    // Dedicated scale (and small-BM activation) producer decoupled from TMA issue.
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
      const int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
      const int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
      const int mt = tmp % tiles_m;
      const int nt_g = tmp / tiles_m;
      const int g = nt_g / n_tiles_per_g;
      const int n0_global = nt_g * 128;
      const int m0 = mt * BM;
      const int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
      const int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                                : static_cast<int>(depth);
      const int k_base_a = g * static_cast<int>(depth);
      const int ks_base_a = g * ks_w;
      const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0_global >> 5) * ks_w;

      for (int k = k_start; k < k_end; k += 128) {
        const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
        const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
        if (slab_total >= STAGES) {
          mbar_wait(empty_bar, empty_ph);
        }

        const int ks = k >> 5;
        uint32_t ws0, ws1, ws2, ws3;
        if (slab_total == 0) {
          ws0 = ws0_pre;
          ws1 = ws1_pre;
          ws2 = ws2_pre;
          ws3 = ws3_pre;
        } else {
          ws0 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 0 * ks_w + ks));
          ws1 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 1 * ks_w + ks));
          ws2 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 2 * ks_w + ks));
          ws3 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 3 * ks_w + ks));
        }
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(ws0, ws1, ws2, ws3);

        if constexpr (BM <= 16) {
          uint8_t* sa = s_a[stage];
          constexpr int ITERS = (BM * 8) / 32;
#pragma unroll
          for (int it = 0; it < ITERS; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int tok = m0 + r;
            const uint4 v =
                (tok < rows)
                    ? ld_global_u4(
                          a_ptr + static_cast<int64_t>(tok) * a_pitch + k_base_a + k + (c16 << 4))
                    : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }

        if constexpr (SWIZZLED_A_SC) {
          // 1D NVIDIA sm_100a 128x4 VEC32_UE8M0 pre-swizzled `a_sc_ptr`: `s_pitch` carries
          // `k_sf_tiles = a_pitch >> 7`. Each 128-row x 4-scale-col tile is a contiguous 512 B
          // block (`32 lanes x 16 B`) matching `s_sfb[stage]` layout directly with `0x7F` OOB pad.
          const size_t r_tile = static_cast<size_t>(m0 >> 7);
          const size_t c_tile = static_cast<size_t>((ks_base_a + ks) >> 2);
          const size_t tile_off =
              (r_tile * static_cast<size_t>(s_pitch) + c_tile) * 512ULL +
              static_cast<size_t>(lane) * 16ULL;
          if constexpr (BM == 128) {
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] = ld_global_u4(a_sc_ptr + tile_off);
          } else if constexpr (BM == 64) {
            const size_t sub_off = static_cast<size_t>((m0 & 64) >> 3);
            const uint2 v2 = ld_global_u2(a_sc_ptr + tile_off + sub_off);
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(v2.x, v2.y, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          } else {
            const size_t sub_off = static_cast<size_t>((m0 >> 3) & 12);
            const uint32_t as0 = ld_global_u32(a_sc_ptr + tile_off + sub_off);
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(as0, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
        } else {
          const uint32_t as0 =
              (lane < BM && m0 + lane < rows)
                  ? ld_global_u32(
                        a_sc_ptr + static_cast<int64_t>(m0 + lane) * s_pitch + ks_base_a + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as1 =
              (BM >= 64 && m0 + 32 + lane < rows)
                  ? ld_global_u32(
                        a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * s_pitch + ks_base_a + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as2 =
              (BM >= 128 && m0 + 64 + lane < rows)
                  ? ld_global_u32(
                        a_sc_ptr + static_cast<int64_t>(m0 + 64 + lane) * s_pitch + ks_base_a + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as3 =
              (BM >= 128 && m0 + 96 + lane < rows)
                  ? ld_global_u32(
                        a_sc_ptr + static_cast<int64_t>(m0 + 96 + lane) * s_pitch + ks_base_a + ks)
                  : 0x7F7F7F7Fu;
          reinterpret_cast<uint4*>(s_sfb[stage])[lane] = make_uint4(as0, as1, as2, as3);
        }

        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(full_bar);
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
        ++slab_total;
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      const uint32_t t_sf_base = tmem + static_cast<uint32_t>(ACC_BUFS * ACC_COLS);
      int stage = 0;
      uint32_t full_ph = 0u;
      int w_idx = 0;
      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
        const int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
        const int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
        const int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                                  : static_cast<int>(depth);
        const int n_slabs = (k_end - k_start) >> 7;
        const uint32_t acc_buf = static_cast<uint32_t>(w_idx % ACC_BUFS);
        if (w_idx >= ACC_BUFS) {
          const uint32_t acc_empty_ph = static_cast<uint32_t>(((w_idx / ACC_BUFS) - 1) & 1);
          mbar_wait(acc_empty_base + acc_buf * 8u, acc_empty_ph);
        }
        const uint32_t t_acc = tmem + acc_buf * static_cast<uint32_t>(ACC_COLS);
        for (int si = 0; si < n_slabs; ++si) {
          const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
          const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
          mbar_wait(full_bar, full_ph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t t_sfa = t_sf_base + static_cast<uint32_t>(stage * 8);
          const uint32_t t_sfb = t_sfa + 4u;
          tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
          tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
          const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
          const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
          const int acc = (si > 0) ? 1 : 0;
          tcgen05_mma_mxf8(t_acc, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
          tcgen05_mma_mxf8(t_acc, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf8(t_acc, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf8(t_acc, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
          tcgen05_commit(empty_bar);
          if (++stage == STAGES) {
            stage = 0;
            full_ph ^= 1u;
          }
        }
        tcgen05_commit(acc_full_base + acc_buf * 8u);
        ++w_idx;
      }
    }
  } else {
    uint64_t pub_seq = 0ULL;
    uint64_t* pub_lstate = nullptr;
    uint4* mc_lane_base = nullptr;
    if constexpr (PUBLISH_MC) {
      using lamport_rings::kBtInBytes;
      using lamport_rings::kDataLamportOffset;
      using lamport_rings::kDataLocalOffset;
      using lamport_rings::kDataSlotBytes;
      pub_lstate = reinterpret_cast<uint64_t*>(
          static_cast<char*>(local_window_base) + kDataLocalOffset);
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(pub_seq) : "l"(pub_lstate + 1));
      const int slot = static_cast<int>(pub_seq % 3ULL);
      const int64_t ll_lane_u4 = (kBtInBytes / ranks) >> 4;
      uint4* mc_slot = reinterpret_cast<uint4*>(
          static_cast<char*>(mc_window_base) + kDataLamportOffset +
          static_cast<int64_t>(slot) * kDataSlotBytes);
      mc_lane_base = mc_slot + rank * ll_lane_u4;
    } else {
      (void)mc_window_base;
      (void)local_window_base;
      (void)rank;
      (void)ranks;
    }
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    int w_idx = 0;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
      const int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
      const int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
      const int mt = tmp % tiles_m;
      const int nt_g = tmp / tiles_m;
      const int m0 = mt * BM;
      const int m_lim = min(BM, static_cast<int>(rows) - m0);
      const int n_global = nt_g * 128 + warp * 32 + lane;
      const uint32_t acc_buf = static_cast<uint32_t>(w_idx % ACC_BUFS);
      const uint32_t acc_full_ph = static_cast<uint32_t>((w_idx / ACC_BUFS) & 1);
      mbar_wait(acc_full_base + acc_buf * 8u, acc_full_ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      const uint32_t td = tmem + acc_buf * static_cast<uint32_t>(ACC_COLS) + my_row_tmem;

      if constexpr (BM == 8) {
        float v[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
              "=f"(v[7])
            : "r"(td));
        store_mxfp8_chunk<8, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, PUBLISH_MC>(
            v, m_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0, out_pitch,
            n_global, lane, mc_lane_base);
      } else if constexpr (BM == 16) {
        float v[16];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
              "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
              "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
            : "r"(td));
        store_mxfp8_chunk<16, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, PUBLISH_MC>(
            v, m_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0, out_pitch,
            n_global, lane, mc_lane_base);
      } else {
#pragma unroll 1
        for (int mc = 0; mc < BM; mc += 32) {
          if (mc >= m_lim) {
            break;
          }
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
              : "r"(td + static_cast<uint32_t>(mc)));
          const int cur_lim = min(32, m_lim - mc);
          store_mxfp8_chunk<32, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, PUBLISH_MC>(
              v, cur_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0 + mc,
              out_pitch, n_global, lane, mc_lane_base);
        }
      }

      asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(acc_empty_base + acc_buf * 8u);
      }
      ++w_idx;
    }
    if constexpr (PUBLISH_MC) {
      if (blockIdx.x == 0 && warp == 0 && lane == 0) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(pub_lstate + 8), "l"(pub_seq)
                     : "memory");
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 : : "r"(tmem), "n"(TMEM_COLS));
    if constexpr (SPLIT_K) {
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    }
  }
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_ptr;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)out_ptr;
  (void)part_ptr;
  (void)out_codes_ptr;
  (void)out_scales_ptr;
  (void)rows;
  (void)width;
  (void)depth;
  (void)a_pitch;
  (void)s_pitch;
  (void)out_pitch;
  (void)groups;
  (void)splits;
  (void)chunk_k;
  __trap();
#endif
}

template <int BM, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES>
__global__ void __launch_bounds__(224, (BM >= 64) ? 2 : 3)
block_linear_mxfp8_small_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t groups,
    int64_t splits,
    int64_t chunk_k) {
  block_linear_tcgen05_body<BM, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES>(
      &w_tmap, nullptr, a_ptr, a_sc_ptr, w_sc_ptr, out_ptr, part_ptr, out_codes_ptr,
      out_scales_ptr, rows, width, depth, a_pitch, s_pitch, out_pitch, groups, splits, chunk_k);
}

template <int BM, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES, bool SWIZZLED_A_SC = false>
__global__ void __launch_bounds__(224, (BM >= 64) ? 2 : 3)
block_linear_mxfp8_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t groups,
    int64_t splits,
    int64_t chunk_k) {
  block_linear_tcgen05_body<BM, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, SWIZZLED_A_SC>(
      &w_tmap, &a_tmap, nullptr, a_sc_ptr, w_sc_ptr, out_ptr, part_ptr, out_codes_ptr,
      out_scales_ptr, rows, width, depth, a_pitch, s_pitch, out_pitch, groups, splits, chunk_k);
}

// Single-pass `wo_b` (`rows in 17..76`, `SWIZZLED_A_SC = true`) MXFP8 `tcgen05` kernel whose
// epilogue emits `multimem.st.relaxed.sys.global.v4.bf16x2` directly into the Lamport data ring
// (`op = 8`), hiding NVSwitch multicast behind `wo_b` and `dsv41_lamport_mhc_consumer` prefetches.
template <int BM>
__global__ void __launch_bounds__(224, (BM >= 64) ? 2 : 3)
block_linear_mxfp8_tma_publish_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    void* __restrict__ mc_window_base,
    void* __restrict__ local_window_base,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t rank,
    int64_t ranks) {
  block_linear_tcgen05_body<BM, false, false, false, true, true>(
      &w_tmap, &a_tmap, nullptr, a_sc_ptr, w_sc_ptr, out_ptr, nullptr, nullptr, nullptr, rows,
      width, depth, a_pitch, s_pitch, out_pitch, 1, 1, depth, mc_window_base, local_window_base,
      rank, ranks);
}

// High-BS (`17 <= rows <= 256`, `groups == 1`, `depth % 512 == 0`, `width % 128 == 0`, e.g.
// `wq_kv` `K=5120, N=1792`) single-kernel fused `cluster=(1,1,4)` symmetric 4-way `STAS.128`
// DSMEM split-K=4 MXFP8 `tcgen05` (`op = 7`):
// - Grid `(n_tiles, tiles_m, 4)` -> `112` CTAs (`28` 4-CTA clusters) at `BM = 32` (BS=16),
//   `BM = 64` (BS=32), and `BM = 128` (BS=64), `10` K-slabs/CTA, `0 B` global partial buffer,
//   `0` `linear_sum_sm100` 2nd launch, full Blackwell PDL (`all_reduce -> wq_kv -> split_q_kv_norm`).
// - Preloads all first-4096-K `w_sc` slabs warp-coalesced before `griddepcontrol.wait` and reuses
//   dead `s_w/s_a` (`60 KiB` @ BM=32, `72 KiB` @ BM=64, `96 KiB` @ BM=128) for `12/24/48 KiB` DSMEM.
template <int BM, bool SWIZZLED_A_SC>
__global__ void __cluster_dims__(1, 1, 4) __launch_bounds__(224, 1)
    block_linear_c4_dsmem_kernel(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap a_tmap,
        const uint8_t* __restrict__ a_sc_ptr,
        const uint8_t* __restrict__ w_sc_ptr,
        __nv_bfloat16* __restrict__ out_ptr,
        int64_t rows,
        int64_t depth,
        int64_t s_pitch,
        int64_t out_pitch) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static_assert(BM == 32 || BM == 64 || BM == 128,
                "block_linear_c4_dsmem_kernel supports BM in {32, 64, 128}");
  static constexpr int STAGES = 3;
  static constexpr int ACC_COLS = BM;
  static constexpr int TMEM_COLS = (BM >= 128) ? 256 : 128;
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BM / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800000u | N_BITS | 0x00u,
      0x28800000u | N_BITS | 0x10u,
      0x48800000u | N_BITS | 0x20u,
      0x68800000u | N_BITS | 0x30u,
  };
  static constexpr int W_BYTES = 16384;
  static constexpr int A_BYTES = BM * 128;
  static constexpr int CHUNK = BM / 4;  //  8 @ BM=32, 16 @ BM=64, 32 @ BM=128
  static constexpr int NG = CHUNK / 4;  //  2 @ BM=32,  4 @ BM=64,  8 @ BM=128
  static constexpr uint32_t DSMEM_TX_BYTES = static_cast<uint32_t>(3 * CHUNK * 128 * 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_a)[A_BYTES] = reinterpret_cast<uint8_t (*)[A_BYTES]>(smem_raw + STAGES * W_BYTES);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + STAGES * (W_BYTES + A_BYTES));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sfb + STAGES);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = static_cast<int>(blockIdx.x);
  const int mt = static_cast<int>(blockIdx.y);
  const uint32_t rank = bl_cluster_ctarank();
  const int k_quarter = static_cast<int>(depth >> 2);
  const int k_start = static_cast<int>(rank) * k_quarter;
  const int k_end = k_start + k_quarter;
  const int n_slabs = k_quarter >> 7;
  const int n0 = nt * 128;
  const int m0 = mt * BM;
  const int ks_w = static_cast<int>(depth >> 5);
  const int k_end_s = k_end >> 5;
  const uint64_t pf_policy = (gridDim.y > 1u) ? l2_evict_normal() : L2_EVICT_FIRST;

  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t mb_dsmem = smem_u32(&s_mbars[2 * STAGES + 1]);

  // Prologue strictly BEFORE `griddepcontrol.wait` (zero dynamic reads, zero TMEM, zero
  // `__syncthreads`): Warp 4's elected lane initializes mbarriers (uniform 33-arrival `mb_full`
  // eliminates both Warp 6 `WARPSYNC`s) and TMA-streams static weight slabs `0..pre_w-1` into
  // `s_w`, while Warp 6 preloads the first 4096-K block of `w_sc` (all 10 slabs for K=5120).
  const int pre_w = min(STAGES, n_slabs);
  uint32_t ws0_pre = 0u;
  uint32_t ws1_pre = 0u;
  uint32_t ws2_pre = 0u;
  uint32_t ws3_pre = 0u;
  if (warp == 4) {
    if (elect_one()) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) {
        mbar_init(mb_full + static_cast<uint32_t>(s) * 8u, 33);
        mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1);
      }
      mbar_init(acc_full, 1);
      mbar_init(mb_dsmem, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
      for (int s = 0; s < pre_w; ++s) {
        const uint32_t fb = mb_full + static_cast<uint32_t>(s) * 8u;
        mbar_expect_tx_only(fb, static_cast<uint32_t>(W_BYTES));
        tma_load_2d_hint(smem_u32(s_w[s]), &w_tmap, k_start + s * 128, n0, fb, pf_policy);
      }
    }
  } else if (warp == 6) {
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0 >> 5) * ks_w;
    const int ks_l = (k_start >> 5) + lane * 4;
    if (ks_l < k_end_s) {
      ws0_pre = ld_weight_sc_stream_u32(w_sc_g + 0 * ks_w + ks_l, pf_policy);
      ws1_pre = ld_weight_sc_stream_u32(w_sc_g + 1 * ks_w + ks_l, pf_policy);
      ws2_pre = ld_weight_sc_stream_u32(w_sc_g + 2 * ks_w + ks_l, pf_policy);
      ws3_pre = ld_weight_sc_stream_u32(w_sc_g + 3 * ks_w + ks_l, pf_policy);
    }
    pin_before_wait_u32x4(ws0_pre, ws1_pre, ws2_pre, ws3_pre);
  }

  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_sc_ptr = launder_after_wait(a_sc_ptr);
  if (warp == 0) {
    const uint32_t a = smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];

  if (warp == 4) {
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int k = k_start; k < k_end; k += 128) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        if (slab_total < pre_w) {
          mbar_expect_tx(fb, static_cast<uint32_t>(A_BYTES));
          tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, m0, fb, L2_EVICT_LAST);
        } else {
          mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + A_BYTES));
          tma_load_2d_hint(smem_u32(s_w[stage]), &w_tmap, k, n0, fb, pf_policy);
          tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, m0, fb, L2_EVICT_LAST);
        }
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
        ++slab_total;
      }
    }
  } else if (warp == 6) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0 >> 5) * ks_w;
    for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
      const int blk_end = min(k_blk + 4096, k_end);
      uint32_t ws0 = ws0_pre;
      uint32_t ws1 = ws1_pre;
      uint32_t ws2 = ws2_pre;
      uint32_t ws3 = ws3_pre;
      if (k_blk > k_start) {
        const int ks_l = (k_blk >> 5) + lane * 4;
        ws0 = 0u;
        ws1 = 0u;
        ws2 = 0u;
        ws3 = 0u;
        if (ks_l < k_end_s) {
          ws0 = ld_weight_sc_stream_u32(w_sc_g + 0 * ks_w + ks_l, pf_policy);
          ws1 = ld_weight_sc_stream_u32(w_sc_g + 1 * ks_w + ks_l, pf_policy);
          ws2 = ld_weight_sc_stream_u32(w_sc_g + 2 * ks_w + ks_l, pf_policy);
          ws3 = ld_weight_sc_stream_u32(w_sc_g + 3 * ks_w + ks_l, pf_policy);
        }
      }

      int slab_in_blk = 0;
      for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            __shfl_sync(0xFFFFFFFFu, ws0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws1, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws2, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws3, slab_in_blk));
        const int ks = k >> 5;
        if constexpr (SWIZZLED_A_SC) {
          const size_t r_tile = static_cast<size_t>(m0 >> 7);
          const size_t c_tile = static_cast<size_t>(ks >> 2);
          const size_t tile_off =
              (r_tile * static_cast<size_t>(s_pitch) + c_tile) * 512ULL +
              static_cast<size_t>(lane) * 16ULL;
          if constexpr (BM == 128) {
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] = ld_global_u4(a_sc_ptr + tile_off);
          } else if constexpr (BM == 64) {
            const size_t sub_off = static_cast<size_t>((m0 & 64) >> 3);
            const uint2 v2 = ld_global_u2(a_sc_ptr + tile_off + sub_off);
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(v2.x, v2.y, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          } else {
            const size_t sub_off = static_cast<size_t>((m0 & 96) >> 3);
            const uint32_t v1 = ld_global_u32(a_sc_ptr + tile_off + sub_off);
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(v1, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
        } else {
          const uint32_t as0 =
              (m0 + lane < rows)
                  ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * s_pitch + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as1 =
              (BM >= 64 && m0 + 32 + lane < rows)
                  ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * s_pitch + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as2 =
              (BM >= 128 && m0 + 64 + lane < rows)
                  ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 64 + lane) * s_pitch + ks)
                  : 0x7F7F7F7Fu;
          const uint32_t as3 =
              (BM >= 128 && m0 + 96 + lane < rows)
                  ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 96 + lane) * s_pitch + ks)
                  : 0x7F7F7F7Fu;
          reinterpret_cast<uint4*>(s_sfb[stage])[lane] = make_uint4(as0, as1, as2, as3);
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
        ++slab_total;
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t full_ph = 0u;
      for (int si = 0; si < n_slabs; ++si) {
        mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t t_sfa = tmem + ACC_COLS + static_cast<uint32_t>(stage * 8);
        const uint32_t t_sfb = t_sfa + 4u;
        tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
        tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
        const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
        const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
        const int acc = (si > 0) ? 1 : 0;
        tcgen05_mma_mxf8(tmem, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
        tcgen05_mma_mxf8(tmem, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
        tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
        if (++stage == STAGES) {
          stage = 0;
          full_ph ^= 1u;
        }
      }
      tcgen05_commit(acc_full);
    }
  } else {
    mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
  }

  if (tid == 0) {
    mbar_expect_tx(mb_dsmem, DSMEM_TX_BYTES);
  }
  __syncthreads();
  bl_cluster_sync_relaxed();

  if (warp < 4) {
    const uint32_t td = tmem + (static_cast<uint32_t>(warp) << 21);
    const uint32_t own_mc = rank * static_cast<uint32_t>(CHUNK);
    float4* const s_dsmem_f4 = reinterpret_cast<float4*>(smem_raw);

    // Phase 1: Full-duplex 4-way `STAS.128` scatter of each peer's owned `CHUNK`-row slice.
#pragma unroll
    for (int step = 1; step < 4; ++step) {
      const uint32_t peer = (rank + static_cast<uint32_t>(step)) & 3u;
      const uint32_t peer_mc = peer * static_cast<uint32_t>(CHUNK);
      const uint32_t slot = static_cast<uint32_t>(3 - step);
      float sv[CHUNK];
      if constexpr (CHUNK == 8) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
              "=f"(sv[6]), "=f"(sv[7])
            : "r"(td + peer_mc));
      } else if constexpr (CHUNK == 16) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
              "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]),
              "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15])
            : "r"(td + peer_mc));
      } else {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
              "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]),
              "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]),
              "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]),
              "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]),
              "=f"(sv[30]), "=f"(sv[31])
            : "r"(td + peer_mc));
      }
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        bl_stas_cluster_f4(
            &s_dsmem_f4[(slot * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid],
            mb_dsmem,
            peer,
            make_float4(sv[g * 4 + 0], sv[g * 4 + 1], sv[g * 4 + 2], sv[g * 4 + 3]));
      }
    }

    // Phase 2: Load own `CHUNK` rows overlapped with incoming peer `STAS.128`, pairwise-sum all
    // 4 K-slices, and write coalesced BF16 output directly.
    float ov[CHUNK];
    if constexpr (CHUNK == 8) {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]),
            "=f"(ov[6]), "=f"(ov[7])
          : "r"(td + own_mc));
    } else if constexpr (CHUNK == 16) {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]),
            "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]),
            "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15])
          : "r"(td + own_mc));
    } else {
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
          "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]),
            "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]),
            "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15]), "=f"(ov[16]), "=f"(ov[17]),
            "=f"(ov[18]), "=f"(ov[19]), "=f"(ov[20]), "=f"(ov[21]), "=f"(ov[22]), "=f"(ov[23]),
            "=f"(ov[24]), "=f"(ov[25]), "=f"(ov[26]), "=f"(ov[27]), "=f"(ov[28]), "=f"(ov[29]),
            "=f"(ov[30]), "=f"(ov[31])
          : "r"(td + own_mc));
    }

    mbar_wait(mb_dsmem, 0u);

    const int row_base = m0 + static_cast<int>(own_mc);
    const int own_lim = max(0, min(CHUNK, static_cast<int>(rows) - row_base));
    const int n_global = n0 + warp * 32 + lane;
    __nv_bfloat16* const ob = out_ptr + static_cast<int64_t>(row_base) * out_pitch + n_global;

    if (own_lim == CHUNK) {
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        const float4 p0 = s_dsmem_f4[(0u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p1 = s_dsmem_f4[(1u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p2 = s_dsmem_f4[(2u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        ob[static_cast<int64_t>(g * 4 + 0) * out_pitch] =
            __float2bfloat16((ov[g * 4 + 0] + p0.x) + (p1.x + p2.x));
        ob[static_cast<int64_t>(g * 4 + 1) * out_pitch] =
            __float2bfloat16((ov[g * 4 + 1] + p0.y) + (p1.y + p2.y));
        ob[static_cast<int64_t>(g * 4 + 2) * out_pitch] =
            __float2bfloat16((ov[g * 4 + 2] + p0.z) + (p1.z + p2.z));
        ob[static_cast<int64_t>(g * 4 + 3) * out_pitch] =
            __float2bfloat16((ov[g * 4 + 3] + p0.w) + (p1.w + p2.w));
      }
    } else if (own_lim > 0) {
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        const float4 p0 = s_dsmem_f4[(0u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p1 = s_dsmem_f4[(1u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p2 = s_dsmem_f4[(2u * static_cast<uint32_t>(NG) + static_cast<uint32_t>(g)) * 128u + tid];
        const int r0 = g * 4;
        if (r0 + 0 < own_lim) {
          ob[static_cast<int64_t>(r0 + 0) * out_pitch] =
              __float2bfloat16((ov[r0 + 0] + p0.x) + (p1.x + p2.x));
        }
        if (r0 + 1 < own_lim) {
          ob[static_cast<int64_t>(r0 + 1) * out_pitch] =
              __float2bfloat16((ov[r0 + 1] + p0.y) + (p1.y + p2.y));
        }
        if (r0 + 2 < own_lim) {
          ob[static_cast<int64_t>(r0 + 2) * out_pitch] =
              __float2bfloat16((ov[r0 + 2] + p0.z) + (p1.z + p2.z));
        }
        if (r0 + 3 < own_lim) {
          ob[static_cast<int64_t>(r0 + 3) * out_pitch] =
              __float2bfloat16((ov[r0 + 3] + p0.w) + (p1.w + p2.w));
        }
      }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
  }

  __syncthreads();
  bl_cluster_sync_relaxed();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  }
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)out_ptr;
  (void)rows;
  (void)depth;
  (void)s_pitch;
  (void)out_pitch;
  __trap();
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
template <int N>
__device__ __forceinline__ void bl_tmem_ld(float (&v)[N], uint32_t addr) {
  if constexpr (N == 4) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
        : "r"(addr));
  } else if constexpr (N == 8) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
          "=f"(v[7])
        : "r"(addr));
  } else if constexpr (N == 16) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
          "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
          "=f"(v[14]), "=f"(v[15])
        : "r"(addr));
  } else {
    static_assert(N == 32, "bl_tmem_ld supports N in {4, 8, 16, 32}");
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
          "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
          "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]),
          "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]),
          "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
        : "r"(addr));
  }
}
#endif

// Generalized single-kernel `cluster=(1,1,CLUSTER_Z)` (`CLUSTER_Z in {4, 8}`) DSMEM split-K
// MXFP8 `tcgen05` with exact left-to-right FP32 reduction order (`0 ULP` with `linear_sum*`):
// - `CLUSTER_Z = 8, QUANT_OUT = false, BM in {8, 16}` (`op = 13`): serves BS=1..4 deep `wq_kv`
//   (`K=5120, N=1792`) and `dspark.wkv`, eliminating 46 `linear_sum_sm100` launches/step.
// - `CLUSTER_Z in {4, 8}, QUANT_OUT = true, BM in {32, 64, 128}` (`op = 11 / 12`): serves grouped
//   `wo_a` (`groups=2, N=1024, K=4096`) across BS=8..64, eliminating 43 `linear_sum_quant_sm100`
//   launches/step and up to 360 MB/step of FP32 partial round-trips (0 ULP exact).
template <int CLUSTER_Z, int BM, bool QUANT_OUT, bool SWIZZLE_SCALES>
__device__ __forceinline__ void block_linear_cluster_dsmem_body(
    const CUtensorMap& w_tmap,
    const CUtensorMap& a_tmap,
    const uint8_t* a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t groups) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static_assert(CLUSTER_Z == 4 || CLUSTER_Z == 8, "CLUSTER_Z must be 4 or 8");
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64 || BM == 128, "invalid BM");
  static_assert(BM >= CLUSTER_Z, "BM must be >= CLUSTER_Z");
  static constexpr int STAGES = 3;
  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = (BM >= 128) ? 256 : ((BM < 32) ? 64 : 128);
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BM / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800000u | N_BITS | 0x00u,
      0x28800000u | N_BITS | 0x10u,
      0x48800000u | N_BITS | 0x20u,
      0x68800000u | N_BITS | 0x30u,
  };
  static constexpr int W_BYTES = 16384;
  static constexpr int A_BYTES = BM * 128;
  static constexpr int PEERS = CLUSTER_Z - 1;
  static constexpr int CHUNK = BM / CLUSTER_Z;
  static constexpr uint32_t DSMEM_TX_BYTES = static_cast<uint32_t>(PEERS * CHUNK * 128 * 4);
  static_assert(DSMEM_TX_BYTES <= static_cast<uint32_t>(STAGES * (W_BYTES + A_BYTES)),
                "DSMEM staging must fit inside dead s_w/s_a SMEM before s_sfa/s_mbars");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_a)[A_BYTES] = reinterpret_cast<uint8_t (*)[A_BYTES]>(smem_raw + STAGES * W_BYTES);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + STAGES * (W_BYTES + A_BYTES));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sfb + STAGES);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt_total = static_cast<int>(blockIdx.x);
  const int n_tiles_per_g = static_cast<int>(width >> 7);
  const int g = (groups > 1) ? (nt_total / n_tiles_per_g) : 0;
  const int mt = static_cast<int>(blockIdx.y);
  const uint32_t rank = bl_cluster_ctarank();
  const int k_slice = static_cast<int>(depth / CLUSTER_Z);
  const int k_start = static_cast<int>(rank) * k_slice;
  const int k_end = k_start + k_slice;
  const int n_slabs = k_slice >> 7;
  const int n0 = nt_total * 128;
  const int m0 = mt * BM;
  const int k_a_base = g * static_cast<int>(depth);
  const int ks_w = static_cast<int>(depth >> 5);
  const int k_end_s = k_end >> 5;
  const uint64_t pf_policy = (gridDim.y > 1u) ? l2_evict_normal() : L2_EVICT_FIRST;

  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t mb_dsmem = smem_u32(&s_mbars[2 * STAGES + 1]);

  // Prologue strictly BEFORE `griddepcontrol.wait` (static weights + mbarrier init only).
  const int pre_w = min(STAGES, n_slabs);
  uint32_t ws0_pre = 0u;
  uint32_t ws1_pre = 0u;
  uint32_t ws2_pre = 0u;
  uint32_t ws3_pre = 0u;
  if (warp == 4) {
    if (elect_one()) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) {
        mbar_init(mb_full + static_cast<uint32_t>(s) * 8u, 33);
        mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1);
      }
      mbar_init(acc_full, 1);
      mbar_init(mb_dsmem, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
      for (int s = 0; s < pre_w; ++s) {
        const uint32_t fb = mb_full + static_cast<uint32_t>(s) * 8u;
        mbar_expect_tx_only(fb, static_cast<uint32_t>(W_BYTES));
        tma_load_2d_hint(smem_u32(s_w[s]), &w_tmap, k_start + s * 128, n0, fb, pf_policy);
      }
    }
  } else if (warp == 6) {
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0 >> 5) * ks_w;
    const int ks_l = (k_start >> 5) + lane * 4;
    if (ks_l < k_end_s) {
      ws0_pre = ld_weight_sc_stream_u32(w_sc_g + 0 * ks_w + ks_l, pf_policy);
      ws1_pre = ld_weight_sc_stream_u32(w_sc_g + 1 * ks_w + ks_l, pf_policy);
      ws2_pre = ld_weight_sc_stream_u32(w_sc_g + 2 * ks_w + ks_l, pf_policy);
      ws3_pre = ld_weight_sc_stream_u32(w_sc_g + 3 * ks_w + ks_l, pf_policy);
    }
    pin_before_wait_u32x4(ws0_pre, ws1_pre, ws2_pre, ws3_pre);
  }

  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_sc_ptr = launder_after_wait(a_sc_ptr);
  if (warp == 0) {
    const uint32_t a = smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];

  if (warp == 4) {
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int k = k_start; k < k_end; k += 128) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        if (slab_total < pre_w) {
          mbar_expect_tx(fb, static_cast<uint32_t>(A_BYTES));
          tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k_a_base + k, m0, fb, L2_EVICT_LAST);
        } else {
          mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + A_BYTES));
          tma_load_2d_hint(smem_u32(s_w[stage]), &w_tmap, k, n0, fb, pf_policy);
          tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k_a_base + k, m0, fb, L2_EVICT_LAST);
        }
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
        ++slab_total;
      }
    }
  } else if (warp == 6) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0 >> 5) * ks_w;
    for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
      const int blk_end = min(k_blk + 4096, k_end);
      uint32_t ws0 = ws0_pre;
      uint32_t ws1 = ws1_pre;
      uint32_t ws2 = ws2_pre;
      uint32_t ws3 = ws3_pre;
      if (k_blk > k_start) {
        const int ks_l = (k_blk >> 5) + lane * 4;
        ws0 = 0u;
        ws1 = 0u;
        ws2 = 0u;
        ws3 = 0u;
        if (ks_l < k_end_s) {
          ws0 = ld_weight_sc_stream_u32(w_sc_g + 0 * ks_w + ks_l, pf_policy);
          ws1 = ld_weight_sc_stream_u32(w_sc_g + 1 * ks_w + ks_l, pf_policy);
          ws2 = ld_weight_sc_stream_u32(w_sc_g + 2 * ks_w + ks_l, pf_policy);
          ws3 = ld_weight_sc_stream_u32(w_sc_g + 3 * ks_w + ks_l, pf_policy);
        }
      }
      int slab_in_blk = 0;
      for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            __shfl_sync(0xFFFFFFFFu, ws0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws1, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws2, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, ws3, slab_in_blk));
        const int ks_a = (k_a_base + k) >> 5;
        const uint32_t as0 =
            (lane < BM && m0 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * s_pitch + ks_a)
                : 0x7F7F7F7Fu;
        const uint32_t as1 =
            (BM >= 64 && m0 + 32 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * s_pitch + ks_a)
                : 0x7F7F7F7Fu;
        const uint32_t as2 =
            (BM >= 128 && m0 + 64 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 64 + lane) * s_pitch + ks_a)
                : 0x7F7F7F7Fu;
        const uint32_t as3 =
            (BM >= 128 && m0 + 96 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 96 + lane) * s_pitch + ks_a)
                : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] = make_uint4(as0, as1, as2, as3);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
        ++slab_total;
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t full_ph = 0u;
      for (int si = 0; si < n_slabs; ++si) {
        mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t t_sfa = tmem + ACC_COLS + static_cast<uint32_t>(stage * 8);
        const uint32_t t_sfb = t_sfa + 4u;
        tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
        tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
        const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
        const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
        const int acc = (si > 0) ? 1 : 0;
        tcgen05_mma_mxf8(tmem, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
        tcgen05_mma_mxf8(tmem, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
        tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
        if (++stage == STAGES) {
          stage = 0;
          full_ph ^= 1u;
        }
      }
      tcgen05_commit(acc_full);
    }
  } else {
    mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
  }

  if (tid == 0) {
    mbar_expect_tx(mb_dsmem, DSMEM_TX_BYTES);
  }
  __syncthreads();
  bl_cluster_sync_relaxed();

  if (warp < 4) {
    const uint32_t td = tmem + (static_cast<uint32_t>(warp) << 21);
    const int n_global = n0 + warp * 32 + lane;
    const int row_base = m0 + static_cast<int>(rank) * CHUNK;

    if constexpr (CHUNK == 1) {
      // `CLUSTER_Z == 8, BM == 8`: load all 8 rows into registers (static-index select avoids
      // local-memory stack spills) and scatter 1 float/peer via `STAS.32`.
      float tv[8];
      bl_tmem_ld<8>(tv, td);
      auto pick1 = [&](uint32_t idx) __attribute__((always_inline)) -> float {
        float r = tv[0];
        if (idx == 1u) r = tv[1];
        if (idx == 2u) r = tv[2];
        if (idx == 3u) r = tv[3];
        if (idx == 4u) r = tv[4];
        if (idx == 5u) r = tv[5];
        if (idx == 6u) r = tv[6];
        if (idx == 7u) r = tv[7];
        return r;
      };
      float* const s_f1 = reinterpret_cast<float*>(smem_raw);
#pragma unroll
      for (int step = 1; step < 8; ++step) {
        const uint32_t peer = (rank + static_cast<uint32_t>(step)) & 7u;
        const uint32_t slot = (rank < peer) ? rank : (rank - 1u);
        bl_stas_cluster_f1(&s_f1[slot * 128u + tid], mb_dsmem, peer, pick1(peer));
      }
      const float own_val = pick1(rank);
      mbar_wait(mb_dsmem, 0u);
      if (row_base < static_cast<int>(rows)) {
        float acc = 0.0f;
#pragma unroll
        for (int kr = 0; kr < 8; ++kr) {
          const float v = (kr == static_cast<int>(rank))
                              ? own_val
                              : s_f1[static_cast<uint32_t>((kr < static_cast<int>(rank)) ? kr : (kr - 1)) * 128u + tid];
          acc += v;
        }
        if constexpr (QUANT_OUT) {
          store_quant_row<SWIZZLE_SCALES>(
              acc, out_codes_ptr, out_scales_ptr, rows, row_base, out_pitch, n_global, lane);
        } else {
          out_ptr[static_cast<int64_t>(row_base) * out_pitch + n_global] = __float2bfloat16(acc);
        }
      }
    } else if constexpr (CHUNK == 2) {
      // `CLUSTER_Z == 8, BM == 16`: load all 16 rows into registers (static-index select avoids
      // local-memory stack spills) and scatter 1 `float2`/peer via `STAS.64`.
      float tv[16];
      bl_tmem_ld<16>(tv, td);
      auto pick2 = [&](uint32_t idx) __attribute__((always_inline)) -> float2 {
        float2 r = make_float2(tv[0], tv[1]);
        if (idx == 1u) r = make_float2(tv[2], tv[3]);
        if (idx == 2u) r = make_float2(tv[4], tv[5]);
        if (idx == 3u) r = make_float2(tv[6], tv[7]);
        if (idx == 4u) r = make_float2(tv[8], tv[9]);
        if (idx == 5u) r = make_float2(tv[10], tv[11]);
        if (idx == 6u) r = make_float2(tv[12], tv[13]);
        if (idx == 7u) r = make_float2(tv[14], tv[15]);
        return r;
      };
      float2* const s_f2 = reinterpret_cast<float2*>(smem_raw);
#pragma unroll
      for (int step = 1; step < 8; ++step) {
        const uint32_t peer = (rank + static_cast<uint32_t>(step)) & 7u;
        const uint32_t slot = (rank < peer) ? rank : (rank - 1u);
        bl_stas_cluster_f2(&s_f2[slot * 128u + tid], mb_dsmem, peer, pick2(peer));
      }
      const float2 own_val = pick2(rank);
      mbar_wait(mb_dsmem, 0u);
      const int own_lim = max(0, min(2, static_cast<int>(rows) - row_base));
      if (own_lim > 0) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (int kr = 0; kr < 8; ++kr) {
          if (kr == static_cast<int>(rank)) {
            acc0 += own_val.x;
            acc1 += own_val.y;
          } else {
            const uint32_t sl = static_cast<uint32_t>((kr < static_cast<int>(rank)) ? kr : (kr - 1));
            const float2 p = s_f2[sl * 128u + tid];
            acc0 += p.x;
            acc1 += p.y;
          }
        }
        if constexpr (QUANT_OUT) {
          store_quant_row<SWIZZLE_SCALES>(
              acc0, out_codes_ptr, out_scales_ptr, rows, row_base, out_pitch, n_global, lane);
          if (own_lim > 1) {
            store_quant_row<SWIZZLE_SCALES>(
                acc1, out_codes_ptr, out_scales_ptr, rows, row_base + 1, out_pitch, n_global, lane);
          }
        } else {
          out_ptr[static_cast<int64_t>(row_base) * out_pitch + n_global] = __float2bfloat16(acc0);
          if (own_lim > 1) {
            out_ptr[static_cast<int64_t>(row_base + 1) * out_pitch + n_global] =
                __float2bfloat16(acc1);
          }
        }
      }
    } else {
      // `CHUNK in {4, 8, 16, 32}` (`NG = CHUNK / 4`): full-duplex `STAS.128` scatter with
      // sender-indexed slots `slot = (rank < peer) ? rank : (rank - 1)` for exact 0-ULP order.
      static constexpr int NG = CHUNK / 4;
      float4* const s_f4 = reinterpret_cast<float4*>(smem_raw);
#pragma unroll
      for (int step = 1; step < CLUSTER_Z; ++step) {
        const uint32_t peer = (rank + static_cast<uint32_t>(step)) & static_cast<uint32_t>(CLUSTER_Z - 1);
        const uint32_t peer_mc = peer * static_cast<uint32_t>(CHUNK);
        const uint32_t slot = (rank < peer) ? rank : (rank - 1u);
        float sv[CHUNK];
        bl_tmem_ld<CHUNK>(sv, td + peer_mc);
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
          bl_stas_cluster_f4(
              &s_f4[(slot * static_cast<uint32_t>(NG) + static_cast<uint32_t>(gi)) * 128u + tid],
              mb_dsmem,
              peer,
              make_float4(sv[gi * 4 + 0], sv[gi * 4 + 1], sv[gi * 4 + 2], sv[gi * 4 + 3]));
        }
      }
      float ov[CHUNK];
      bl_tmem_ld<CHUNK>(ov, td + rank * static_cast<uint32_t>(CHUNK));
      mbar_wait(mb_dsmem, 0u);

      const int own_lim = max(0, min(CHUNK, static_cast<int>(rows) - row_base));
      if (own_lim > 0) {
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
          float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
          for (int kr = 0; kr < CLUSTER_Z; ++kr) {
            if (kr == static_cast<int>(rank)) {
              acc.x += ov[gi * 4 + 0];
              acc.y += ov[gi * 4 + 1];
              acc.z += ov[gi * 4 + 2];
              acc.w += ov[gi * 4 + 3];
            } else {
              const uint32_t sl = static_cast<uint32_t>((kr < static_cast<int>(rank)) ? kr : (kr - 1));
              const float4 p = s_f4[(sl * static_cast<uint32_t>(NG) + static_cast<uint32_t>(gi)) * 128u + tid];
              acc.x += p.x;
              acc.y += p.y;
              acc.z += p.z;
              acc.w += p.w;
            }
          }
          const int r0 = gi * 4;
          if constexpr (QUANT_OUT) {
            if (r0 + 0 < own_lim) {
              store_quant_row<SWIZZLE_SCALES>(
                  acc.x, out_codes_ptr, out_scales_ptr, rows, row_base + r0 + 0, out_pitch,
                  n_global, lane);
            }
            if (r0 + 1 < own_lim) {
              store_quant_row<SWIZZLE_SCALES>(
                  acc.y, out_codes_ptr, out_scales_ptr, rows, row_base + r0 + 1, out_pitch,
                  n_global, lane);
            }
            if (r0 + 2 < own_lim) {
              store_quant_row<SWIZZLE_SCALES>(
                  acc.z, out_codes_ptr, out_scales_ptr, rows, row_base + r0 + 2, out_pitch,
                  n_global, lane);
            }
            if (r0 + 3 < own_lim) {
              store_quant_row<SWIZZLE_SCALES>(
                  acc.w, out_codes_ptr, out_scales_ptr, rows, row_base + r0 + 3, out_pitch,
                  n_global, lane);
            }
          } else {
            __nv_bfloat16* const ob =
                out_ptr + static_cast<int64_t>(row_base + r0) * out_pitch + n_global;
            if (r0 + 0 < own_lim) ob[0 * out_pitch] = __float2bfloat16(acc.x);
            if (r0 + 1 < own_lim) ob[1 * out_pitch] = __float2bfloat16(acc.y);
            if (r0 + 2 < own_lim) ob[2 * out_pitch] = __float2bfloat16(acc.z);
            if (r0 + 3 < own_lim) ob[3 * out_pitch] = __float2bfloat16(acc.w);
          }
        }
      }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
  }

  __syncthreads();
  bl_cluster_sync_relaxed();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  }
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)out_ptr;
  (void)out_codes_ptr;
  (void)out_scales_ptr;
  (void)rows;
  (void)width;
  (void)depth;
  (void)s_pitch;
  (void)out_pitch;
  (void)groups;
  __trap();
#endif
}

template <int BM>
__global__ void __cluster_dims__(1, 1, 8) __launch_bounds__(224, 1)
    block_linear_c8_dsmem_bf16_kernel(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap a_tmap,
        const uint8_t* a_sc_ptr,
        const uint8_t* __restrict__ w_sc_ptr,
        __nv_bfloat16* __restrict__ out_ptr,
        int64_t rows,
        int64_t width,
        int64_t depth,
        int64_t s_pitch,
        int64_t out_pitch) {
  block_linear_cluster_dsmem_body<8, BM, false, false>(
      w_tmap, a_tmap, a_sc_ptr, w_sc_ptr, out_ptr, nullptr, nullptr, rows, width, depth, s_pitch,
      out_pitch, 1);
}

// ---------------------------------------------------------------------------
// 2. Vectorized PDL split-K reductions (4-way batched coherent loads, 0 64b div)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) linear_sum_sm100(
    const float* __restrict__ part_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t count,
    int64_t splits) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  part_ptr = launder_after_wait(part_ptr);
  // Zero SMEM / zero TMEM reduction: allow downstream PDL kernels to launch immediately and
  // stream immutable weights into SMEM while partials are reduced and stored.
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  if (idx < count) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int n_splits = static_cast<int>(splits);
    int s = 0;
    for (; s + 4 <= n_splits; s += 4) {
      const float* bp = part_ptr + static_cast<int64_t>(s) * count + idx;
      const float4 p0 = ld_global_f4(bp + 0 * count);
      const float4 p1 = ld_global_f4(bp + 1 * count);
      const float4 p2 = ld_global_f4(bp + 2 * count);
      const float4 p3 = ld_global_f4(bp + 3 * count);
      acc.x = (((acc.x + p0.x) + p1.x) + p2.x) + p3.x;
      acc.y = (((acc.y + p0.y) + p1.y) + p2.y) + p3.y;
      acc.z = (((acc.z + p0.z) + p1.z) + p2.z) + p3.z;
      acc.w = (((acc.w + p0.w) + p1.w) + p2.w) + p3.w;
    }
    for (; s < n_splits; ++s) {
      const float4 p = ld_global_f4(part_ptr + static_cast<int64_t>(s) * count + idx);
      acc.x += p.x;
      acc.y += p.y;
      acc.z += p.z;
      acc.w += p.w;
    }
    const __nv_bfloat162 o[2] = {
        __floats2bfloat162_rn(acc.x, acc.y),
        __floats2bfloat162_rn(acc.z, acc.w),
    };
    *reinterpret_cast<uint2*>(out_ptr + idx) = *reinterpret_cast<const uint2*>(o);
  }
}

__device__ __forceinline__ uint32_t scrub_neg_zero_bf16x2(uint32_t p) {
  uint32_t lo = p & 0xFFFFu;
  uint32_t hi = p >> 16;
  if (lo == 0x8000u) lo = 0u;
  if (hi == 0x8000u) hi = 0u;
  return lo | (hi << 16);
}

// Split-K reduction fused with NVSwitch Lamport `multimem.st` publish (`op = 10`, used by `wo_b`
// at `rows in 17..47`, e.g. BS=8 draft 24 / verify 32). Preserves the exact FP32 accumulation
// order of `linear_sum_sm100` (0 ULP), stores coalesced 128-bit `uint4` to `out_ptr`, and
// multicasts directly into the Lamport data ring (`mc_slot + rank * ll_lane_u4`).
__global__ void __launch_bounds__(256) linear_sum_publish_sm100(
    const float* part_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    void* __restrict__ mc_window_base,
    void* __restrict__ local_window_base,
    int64_t count,
    int64_t splits,
    int64_t rank,
    int64_t ranks) {
  const int64_t u4_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t count_u4 = count >> 3;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  part_ptr = launder_after_wait(part_ptr);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  using lamport_rings::kBtInBytes;
  using lamport_rings::kDataLamportOffset;
  using lamport_rings::kDataLocalOffset;
  using lamport_rings::kDataSlotBytes;
  auto* lstate = reinterpret_cast<uint64_t*>(
      static_cast<char*>(local_window_base) + kDataLocalOffset);
  uint64_t seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :
                 : "l"(lstate + 8), "l"(seq)
                 : "memory");
  }
  if (u4_idx < count_u4) {
    const int64_t elem_idx = u4_idx << 3;
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int n_splits = static_cast<int>(splits);
    int s = 0;
    for (; s + 4 <= n_splits; s += 4) {
      const float* bp0 = part_ptr + static_cast<int64_t>(s) * count + elem_idx;
      const float4 a0 = ld_global_f4(bp0 + 0 * count);
      const float4 a1 = ld_global_f4(bp0 + 1 * count);
      const float4 a2 = ld_global_f4(bp0 + 2 * count);
      const float4 a3 = ld_global_f4(bp0 + 3 * count);
      acc0.x = (((acc0.x + a0.x) + a1.x) + a2.x) + a3.x;
      acc0.y = (((acc0.y + a0.y) + a1.y) + a2.y) + a3.y;
      acc0.z = (((acc0.z + a0.z) + a1.z) + a2.z) + a3.z;
      acc0.w = (((acc0.w + a0.w) + a1.w) + a2.w) + a3.w;
      const float* bp1 = bp0 + 4;
      const float4 b0 = ld_global_f4(bp1 + 0 * count);
      const float4 b1 = ld_global_f4(bp1 + 1 * count);
      const float4 b2 = ld_global_f4(bp1 + 2 * count);
      const float4 b3 = ld_global_f4(bp1 + 3 * count);
      acc1.x = (((acc1.x + b0.x) + b1.x) + b2.x) + b3.x;
      acc1.y = (((acc1.y + b0.y) + b1.y) + b2.y) + b3.y;
      acc1.z = (((acc1.z + b0.z) + b1.z) + b2.z) + b3.z;
      acc1.w = (((acc1.w + b0.w) + b1.w) + b2.w) + b3.w;
    }
    for (; s < n_splits; ++s) {
      const float* bp = part_ptr + static_cast<int64_t>(s) * count + elem_idx;
      const float4 a = ld_global_f4(bp);
      const float4 b = ld_global_f4(bp + 4);
      acc0.x += a.x;
      acc0.y += a.y;
      acc0.z += a.z;
      acc0.w += a.w;
      acc1.x += b.x;
      acc1.y += b.y;
      acc1.z += b.z;
      acc1.w += b.w;
    }
    const __nv_bfloat162 o[4] = {
        __floats2bfloat162_rn(acc0.x, acc0.y),
        __floats2bfloat162_rn(acc0.z, acc0.w),
        __floats2bfloat162_rn(acc1.x, acc1.y),
        __floats2bfloat162_rn(acc1.z, acc1.w),
    };
    const uint4 raw = *reinterpret_cast<const uint4*>(o);
    const uint32_t w0 = scrub_neg_zero_bf16x2(raw.x);
    const uint32_t w1 = scrub_neg_zero_bf16x2(raw.y);
    const uint32_t w2 = scrub_neg_zero_bf16x2(raw.z);
    const uint32_t w3 = scrub_neg_zero_bf16x2(raw.w);
    reinterpret_cast<uint4*>(out_ptr)[u4_idx] = make_uint4(w0, w1, w2, w3);
    const int slot = static_cast<int>(seq % 3ULL);
    const int64_t ll_lane_u4 = (kBtInBytes / ranks) >> 4;
    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_window_base) + kDataLamportOffset +
        static_cast<int64_t>(slot) * kDataSlotBytes);
    uint4* dst = mc_slot + rank * ll_lane_u4 + u4_idx;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                 : "memory");
  }
}

// 128 threads/CTA, 8 lanes per 32-element scale block (16 blocks/CTA), 4-way batched 128-bit
// `float4` partial loads, 3-shuffle sub-warp amax reduction, exact power-of-2 reciprocal, and
// coalesced 32-bit `uint32_t` E4M3 stores (bit-exact with `linear_sum_sm100 -> BF16 -> quantize`).
// When `SWIZZLE_SCALES == true`, emits scales directly into 1D 128x4 VEC32_UE8M0 layout with
// `127u` padding so downstream `Mxfp8Gemm` (`wo_b`) skips `swizzle_a_scale` completely.
template <bool SWIZZLE_SCALES>
__global__ void __launch_bounds__(128) linear_sum_quant_sm100(
    const float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t count,
    int64_t splits,
    int64_t rows,
    uint32_t k_sf_u32,
    int k_sf_shift) {
  const int tid = threadIdx.x;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 16 + (tid >> 3);
  const int lane8 = tid & 7;
  const int64_t n_blks = count >> 5;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  part_ptr = launder_after_wait(part_ptr);
  // Zero SMEM / zero TMEM reduction: allow downstream `wo_b` to launch immediately and stream its
  // immutable weights into SMEM while partials are reduced, quantized, and stored.
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  if (blk < n_blks) {
    const int64_t idx4 = (blk << 5) + (lane8 << 2);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int n_splits = static_cast<int>(splits);
    int s = 0;
    for (; s + 4 <= n_splits; s += 4) {
      const float* bp = part_ptr + static_cast<int64_t>(s) * count + idx4;
      const float4 p0 = ld_global_f4(bp + 0 * count);
      const float4 p1 = ld_global_f4(bp + 1 * count);
      const float4 p2 = ld_global_f4(bp + 2 * count);
      const float4 p3 = ld_global_f4(bp + 3 * count);
      acc.x = (((acc.x + p0.x) + p1.x) + p2.x) + p3.x;
      acc.y = (((acc.y + p0.y) + p1.y) + p2.y) + p3.y;
      acc.z = (((acc.z + p0.z) + p1.z) + p2.z) + p3.z;
      acc.w = (((acc.w + p0.w) + p1.w) + p2.w) + p3.w;
    }
    for (; s < n_splits; ++s) {
      const float4 p = ld_global_f4(part_ptr + static_cast<int64_t>(s) * count + idx4);
      acc.x += p.x;
      acc.y += p.y;
      acc.z += p.z;
      acc.w += p.w;
    }
    const float v0 = __bfloat162float(__float2bfloat16(acc.x));
    const float v1 = __bfloat162float(__float2bfloat16(acc.y));
    const float v2 = __bfloat162float(__float2bfloat16(acc.z));
    const float v3 = __bfloat162float(__float2bfloat16(acc.w));
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, 1e-4f);
    const unsigned mask = __activemask();
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(mask, amax, d, 8));
    }
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    const uint16_t p01 = dsv41_pack_e4m3x2(v0 * inv_s, v1 * inv_s);
    const uint16_t p23 = dsv41_pack_e4m3x2(v2 * inv_s, v3 * inv_s);
    const uint32_t pk4 = static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
    *reinterpret_cast<uint32_t*>(out_codes_ptr + idx4) = pk4;
    if (lane8 == 0) {
      if constexpr (SWIZZLE_SCALES) {
        int r, c;
        if (k_sf_shift >= 0) {
          r = static_cast<int>(static_cast<uint64_t>(blk) >> k_sf_shift);
          c = static_cast<int>(static_cast<uint32_t>(blk) & (k_sf_u32 - 1u));
        } else {
          const uint32_t bu = static_cast<uint32_t>(blk);
          r = static_cast<int>(bu / k_sf_u32);
          c = static_cast<int>(bu - static_cast<uint32_t>(r) * k_sf_u32);
        }
        store_swizzled_scale(
            out_scales_ptr, r, c, static_cast<int>(rows), static_cast<int>(k_sf_u32), ec);
      } else {
        (void)rows;
        (void)k_sf_u32;
        (void)k_sf_shift;
        out_scales_ptr[blk] = ec;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Zero-TMEM single-launch `CpAsyncMxFp8WarpSplitK` (`op=3` BF16, `op=5` grouped MXFP8 quant)
//    Ported from FlashInfer SM100 WarpSplitK with EvoServe-native 32-row shared weight scales,
//    pre-`griddepcontrol.wait` static weight streaming, runtime `L2::evict_first`, and ptxas 13.0
//    tile-0 plain-`cp.async` workaround. Eliminates TMEM alloc/dealloc and all split-K partials.
// ---------------------------------------------------------------------------

template <int OUTPUT_TILE, int TOKEN_TILE, int K_TILE, int STAGES>
__host__ __device__ constexpr size_t wsk_smem_bytes() {
  constexpr size_t sA = static_cast<size_t>(STAGES) * OUTPUT_TILE * K_TILE;
  constexpr size_t sB_off = (sA + 1023u) & ~1023u;
  constexpr size_t sB = static_cast<size_t>(STAGES) * TOKEN_TILE * K_TILE;
  constexpr size_t sSFA_off = (sB_off + sB + 15u) & ~15u;
  constexpr size_t sSFA = static_cast<size_t>(STAGES) * (K_TILE / 128) * 4u;
  constexpr size_t sSFB_off = (sSFA_off + sSFA + 15u) & ~15u;
  constexpr size_t sSFB = static_cast<size_t>(STAGES) * TOKEN_TILE * (K_TILE / 128) * 4u;
  constexpr size_t part_off = (sSFB_off + sSFB + 15u) & ~15u;
  constexpr size_t part = 4u * ((OUTPUT_TILE * TOKEN_TILE) / 32u) * 34u * 4u;
  constexpr size_t mbar_off = (part_off + part + 15u) & ~15u;
  constexpr size_t mbar = static_cast<size_t>(2 * STAGES) * 8u;
  return (mbar_off + mbar + 15u) & ~15u;
}

template <int TOKEN_TILE>
__device__ __forceinline__ int wsk_partial_off(int feature, int token) {
  constexpr int kGroupRows = 32 / TOKEN_TILE;
  return (feature % kGroupRows) * TOKEN_TILE + (feature / kGroupRows) * 34 + token;
}

template <
    int OUTPUT_TILE,
    int TOKEN_TILE,
    int K_TILE,
    int STAGES,
    int B_LOADER_WARPS,
    bool REUSE_STAGES,
    bool QUANT_OUT,
    bool GROUPED,
    bool PUBLISH_MC = false>
__global__ void __launch_bounds__((6 + B_LOADER_WARPS) * 32)
mxfp8_warp_splitk_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    void* __restrict__ mc_window_base,
    void* __restrict__ local_window_base,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t rank,
    int64_t ranks) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static_assert(OUTPUT_TILE == 16 || OUTPUT_TILE == 32, "OUTPUT_TILE must be 16 or 32");
  static_assert(TOKEN_TILE == 8 || TOKEN_TILE == 16, "TOKEN_TILE must be 8 or 16");
  static_assert(K_TILE == 256 || K_TILE == 512, "K_TILE must be 256 or 512");
  static_assert(!QUANT_OUT || OUTPUT_TILE == 32, "QUANT_OUT requires OUTPUT_TILE == 32");
  static_assert(!PUBLISH_MC || (!QUANT_OUT && !GROUPED && OUTPUT_TILE == 32),
                "PUBLISH_MC requires dense BF16 OUTPUT_TILE == 32");
  static_assert(!REUSE_STAGES || (STAGES & (STAGES - 1)) == 0,
                "REUSE_STAGES requires power-of-2 STAGES");

  constexpr int A_LOADER_WARPS = 2;
  constexpr int A_LOADER_THREADS = A_LOADER_WARPS * 32;  // 64
  constexpr int B_LOADER_THREADS = B_LOADER_WARPS * 32;  // 32 or 64
  constexpr int COMPUTE_WARP_BASE = A_LOADER_WARPS + B_LOADER_WARPS;
  constexpr int LOAD_THREADS = A_LOADER_THREADS + B_LOADER_THREADS;
  constexpr int K_TILE16 = K_TILE / 2;
  constexpr int K_PHASES = K_TILE / 128;  // 2 or 4
  constexpr int SF_GROUPS = K_PHASES;     // 128 K elems = 4 scales = 1 uint32_t
  constexpr int M_ITERS = OUTPUT_TILE / 16;
  constexpr int N_ITERS = TOKEN_TILE / 8;
  constexpr int VALUES_PER_LANE = (OUTPUT_TILE * TOKEN_TILE) / 32;
  constexpr int PARTIAL_STRIDE = VALUES_PER_LANE * 34;
  constexpr int A_STAGE_BYTES = OUTPUT_TILE * K_TILE;
  constexpr int B_STAGE_BYTES = TOKEN_TILE * K_TILE;
  constexpr int B_SF_WORDS = TOKEN_TILE * SF_GROUPS;
  constexpr int A_COPY_ITERS = (OUTPUT_TILE * K_TILE16) / (8 * A_LOADER_THREADS);
  constexpr int B_COPY_ITERS = (TOKEN_TILE * K_TILE16) / (8 * B_LOADER_THREADS);

  constexpr size_t sA_bytes = static_cast<size_t>(STAGES) * A_STAGE_BYTES;
  constexpr size_t sB_off = (sA_bytes + 1023u) & ~1023u;
  constexpr size_t sB_bytes = static_cast<size_t>(STAGES) * B_STAGE_BYTES;
  constexpr size_t sSFA_off = (sB_off + sB_bytes + 15u) & ~15u;
  constexpr size_t sSFA_bytes = static_cast<size_t>(STAGES) * SF_GROUPS * 4u;
  constexpr size_t sSFB_off = (sSFA_off + sSFA_bytes + 15u) & ~15u;
  constexpr size_t sSFB_bytes = static_cast<size_t>(STAGES) * B_SF_WORDS * 4u;
  constexpr size_t part_off = (sSFB_off + sSFB_bytes + 15u) & ~15u;
  constexpr size_t part_bytes = 4u * PARTIAL_STRIDE * 4u;
  constexpr size_t mbar_off = (part_off + part_bytes + 15u) & ~15u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw;
  uint8_t* sB = smem_raw + sB_off;
  uint32_t* sSFA = reinterpret_cast<uint32_t*>(smem_raw + sSFA_off);
  uint32_t* sSFB = reinterpret_cast<uint32_t*>(smem_raw + sSFB_off);
  float* partials = reinterpret_cast<float*>(smem_raw + part_off);
  uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_raw + mbar_off);
  uint64_t* bar_empty = bar_full + STAGES;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_idx = tid >> 5;
  const int lane = tid & 31;

  const int tiles_per_g = static_cast<int>(width / OUTPUT_TILE);
  const int g = GROUPED ? (static_cast<int>(blockIdx.x) / tiles_per_g) : 0;
  const int n_tile_in_g = GROUPED ? (static_cast<int>(blockIdx.x) - g * tiles_per_g)
                                  : static_cast<int>(blockIdx.x);
  const int n_global_base = g * static_cast<int>(width) + n_tile_in_g * OUTPUT_TILE;
  const int token_base = static_cast<int>(blockIdx.y) * TOKEN_TILE;
  const int k_tile_count = REUSE_STAGES ? static_cast<int>(depth / K_TILE) : STAGES;
  const int ks_w = static_cast<int>(depth >> 5);
  const int a_k_base = g * static_cast<int>(depth);
  const int a_sc_k_base = g * ks_w;
  const int w_sc_row = n_global_base >> 5;

  const uint32_t sA_base_u32 = smem_u32(sA);
  const uint32_t sB_base_u32 = smem_u32(sB);
  const uint32_t sSFA_base_u32 = smem_u32(sSFA);
  const uint32_t sSFB_base_u32 = smem_u32(sSFB);
  const uint32_t bar_full_u32 = smem_u32(bar_full);
  const uint32_t bar_empty_u32 = smem_u32(bar_empty);

  // Pre-`__syncthreads()` prologue:
  // - A-loader warps (0..1) immediately stream static weight tile 0 (NO `griddepcontrol.wait`
  //   since weights are immutable; plain `cp.async.cg` with NO `.L2::cache_hint` before the
  //   barrier per ptxas 13.0 workaround).
  // - First compute warp initializes `bar_full` and `bar_empty`.
  if (warp_idx < A_LOADER_WARPS) {
#pragma unroll
    for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
      const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
      const int row = lin16 / K_TILE16;
      const int col16 = lin16 - row * K_TILE16;
      const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
      const uint8_t* src =
          w_ptr + static_cast<int64_t>(n_global_base + row) * depth + col16 * 2;
      cp_async_cg16(sA_base_u32 + static_cast<uint32_t>(dst16 * 2), src);
    }
    if (tid < SF_GROUPS) {
      const uint8_t* src_sf =
          w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w + static_cast<int64_t>(tid) * 4;
      cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>(tid * 4), src_sf);
    }
  } else if (warp_idx == COMPUTE_WARP_BASE) {
    if (lane < STAGES) {
      mbar_init(bar_full_u32 + static_cast<uint32_t>(lane * 8), LOAD_THREADS);
      if constexpr (REUSE_STAGES) {
        mbar_init(bar_empty_u32 + static_cast<uint32_t>(lane * 8), 4u);
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  if (warp_idx < A_LOADER_WARPS) {
    // Arrive tile 0 now that `bar_full[0]` is initialized, then stream remaining static weight
    // tiles with runtime `L2::evict_first` (still overlapping with upstream producer!).
    cp_async_mbar_arrive(bar_full_u32);
    const uint64_t evict_first = l2_evict_first_policy();
#pragma unroll 1
    for (int kt = 1; kt < k_tile_count; ++kt) {
      const int stage = REUSE_STAGES ? (kt & (STAGES - 1)) : kt;
      if constexpr (REUSE_STAGES) {
        if (kt >= STAGES) {
          const uint32_t emp_ph = static_cast<uint32_t>(((kt / STAGES) - 1) & 1);
          mbar_wait(bar_empty_u32 + static_cast<uint32_t>(stage * 8), emp_ph);
        }
      }
      const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(stage * A_STAGE_BYTES);
      const int k_byte = kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
        const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const uint8_t* src =
            w_ptr + static_cast<int64_t>(n_global_base + row) * depth + k_byte + col16 * 2;
        cp_async_cg16_hint(stage_sA_u32 + static_cast<uint32_t>(dst16 * 2), src, evict_first);
      }
      if (tid < SF_GROUPS) {
        const uint8_t* src_sf = w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w +
                                static_cast<int64_t>(kt) * (K_TILE >> 5) +
                                static_cast<int64_t>(tid) * 4;
        cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>((stage * SF_GROUPS + tid) * 4), src_sf);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(stage * 8));
    }
    return;
  }

  if (warp_idx < COMPUTE_WARP_BASE) {
    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    asm volatile("griddepcontrol.wait;" : : : "memory");
    a_ptr = launder_after_wait(a_ptr);
    a_sc_ptr = launder_after_wait(a_sc_ptr);
    const int local_tid = tid - A_LOADER_THREADS;
#pragma unroll 1
    for (int kt = 0; kt < k_tile_count; ++kt) {
      const int stage = REUSE_STAGES ? (kt & (STAGES - 1)) : kt;
      if constexpr (REUSE_STAGES) {
        if (kt >= STAGES) {
          const uint32_t emp_ph = static_cast<uint32_t>(((kt / STAGES) - 1) & 1);
          mbar_wait(bar_empty_u32 + static_cast<uint32_t>(stage * 8), emp_ph);
        }
      }
      const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(stage * B_STAGE_BYTES);
      const int k_byte = a_k_base + kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < B_COPY_ITERS; ++ci) {
        const int lin16 = local_tid * 8 + ci * (B_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const int global_r = token_base + row;
        const int safe_r = (global_r < static_cast<int>(rows)) ? global_r
                                                               : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 16 : 0;
        const uint8_t* src =
            a_ptr + static_cast<int64_t>(safe_r) * a_pitch + k_byte + col16 * 2;
        cp_async_cg16_zfill_hint(
            stage_sB_u32 + static_cast<uint32_t>(dst16 * 2), src, src_bytes, L2_EVICT_LAST);
      }
      const int k_sf_off = a_sc_k_base + kt * (K_TILE >> 5);
#pragma unroll
      for (int idx = local_tid; idx < B_SF_WORDS; idx += B_LOADER_THREADS) {
        const int row = idx / SF_GROUPS;
        const int w_idx = idx - row * SF_GROUPS;
        const int global_r = token_base + row;
        const int safe_r = (global_r < static_cast<int>(rows)) ? global_r
                                                               : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 4 : 0;
        const uint8_t* src_sf =
            a_sc_ptr + static_cast<int64_t>(safe_r) * s_pitch + k_sf_off + w_idx * 4;
        cp_async_ca4_zfill(
            sSFB_base_u32 + static_cast<uint32_t>((stage * B_SF_WORDS + idx) * 4),
            src_sf, src_bytes);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(stage * 8));
    }
    // Release dependent PDL kernel's pre-wait prologue (static weight pre-streaming) as soon as
    // activation loads finish; dependent `griddepcontrol.wait` still waits for our compute exit.
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  // 4 compute warps (warp-split-K): each warp owns `K_TILE / 4` FP8 elements (`K_PHASES` 32B
  // scale blocks) per K-tile.
  const int compute_warp = warp_idx - COMPUTE_WARP_BASE;
  const int kb_base = compute_warp * K_PHASES;
  const int sf_word = kb_base >> 2;
  const int word_shift = (K_PHASES == 4) ? 0 : ((kb_base & 3) * 8);
  const int k_col16_base = compute_warp * (K_TILE16 / 4);

  uint32_t a_off_bytes[M_ITERS][K_PHASES];
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int ph = 0; ph < K_PHASES; ++ph) {
      const int a_lin = (lane & 15) + (lane >> 4) * 128 + ph * 256;
      const int a_row = (a_lin & 15) + m_it * 16;
      const int a_col16 = (a_lin >> 4) + k_col16_base;
      const int a_off16 = a_row * K_TILE16 + (a_col16 ^ ((a_row & 7) * 8));
      a_off_bytes[m_it][ph] = static_cast<uint32_t>(a_off16 * 2);
    }
  }

  constexpr int B_PAIRS = K_PHASES / 2;
  uint32_t b_off_bytes[N_ITERS][B_PAIRS];
#pragma unroll
  for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
    for (int pair = 0; pair < B_PAIRS; ++pair) {
      const int b_atom = (lane & 7) + (lane >> 3) * (TOKEN_TILE * 8);
      const int b_lin = b_atom + pair * (2 * TOKEN_TILE * 16) + n_it * 8;
      const int b_row = b_lin % TOKEN_TILE;
      const int b_col16 = (b_lin / TOKEN_TILE) + k_col16_base;
      const int b_off16 = b_row * K_TILE16 + (b_col16 ^ ((b_row & 7) * 8));
      b_off_bytes[n_it][pair] = static_cast<uint32_t>(b_off16 * 2);
    }
  }

  int x_row_idx[N_ITERS][2];
#pragma unroll
  for (int n_it = 0; n_it < N_ITERS; ++n_it) {
    x_row_idx[n_it][0] = n_it * 8 + 2 * (lane & 3) + 0;
    x_row_idx[n_it][1] = n_it * 8 + 2 * (lane & 3) + 1;
  }

  float acc[M_ITERS][N_ITERS][4];
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      acc[m_it][n_it][0] = 0.0f;
      acc[m_it][n_it][1] = 0.0f;
      acc[m_it][n_it][2] = 0.0f;
      acc[m_it][n_it][3] = 0.0f;
    }
  }

  auto run_stage = [&](int stage, uint32_t full_ph) {
    mbar_wait(bar_full_u32 + static_cast<uint32_t>(stage * 8), full_ph);

    const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(stage * A_STAGE_BYTES);
    const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(stage * B_STAGE_BYTES);
    uint32_t a_regs[M_ITERS][K_PHASES][4];
    uint32_t b_regs[N_ITERS][B_PAIRS][4];
#pragma unroll
    for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
      for (int ph = 0; ph < K_PHASES; ++ph) {
        ldmatrix_x4(a_regs[m_it][ph][0], a_regs[m_it][ph][1], a_regs[m_it][ph][2],
                    a_regs[m_it][ph][3], stage_sA_u32 + a_off_bytes[m_it][ph]);
      }
    }
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
      for (int pair = 0; pair < B_PAIRS; ++pair) {
        ldmatrix_x4(b_regs[n_it][pair][0], b_regs[n_it][pair][1], b_regs[n_it][pair][2],
                    b_regs[n_it][pair][3], stage_sB_u32 + b_off_bytes[n_it][pair]);
      }
    }

    const uint32_t w_word = sSFA[stage * SF_GROUPS + sf_word] >> word_shift;
    uint32_t x_words[N_ITERS][2];
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      x_words[n_it][0] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][0] * SF_GROUPS + sf_word] >>
                         word_shift;
      x_words[n_it][1] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][1] * SF_GROUPS + sf_word] >>
                         word_shift;
    }

    // Release stage back to loaders immediately after all SMEM reads complete so the next K-tile
    // overlaps with FP16 unpack + MMA + scaled FMA math.
    if constexpr (REUSE_STAGES) {
      if (elect_one()) {
        mbar_arrive(bar_empty_u32 + static_cast<uint32_t>(stage * 8));
      }
    }

    auto run_phase = [&](auto ph_ic) {
      constexpr int PH = decltype(ph_ic)::value;
      const float ws = e8m0_byte_to_f32<PH>(w_word);
      float xs[N_ITERS][2];
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        xs[n_it][0] = e8m0_byte_to_f32<PH>(x_words[n_it][0]);
        xs[n_it][1] = e8m0_byte_to_f32<PH>(x_words[n_it][1]);
      }

      uint32_t a_lo[M_ITERS][4], a_hi[M_ITERS][4];
#pragma unroll
      for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          unpack_e4m3x4_to_f16x2(a_regs[m_it][PH][r], a_lo[m_it][r], a_hi[m_it][r]);
        }
      }

      uint32_t b_lo[N_ITERS][2], b_hi[N_ITERS][2];
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        constexpr int PAIR = PH / 2;
        constexpr int HALF = (PH & 1) * 2;
        unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 0], b_lo[n_it][0], b_hi[n_it][0]);
        unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 1], b_lo[n_it][1], b_hi[n_it][1]);
      }

#pragma unroll
      for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
        for (int n_it = 0; n_it < N_ITERS; ++n_it) {
          float d0, d1, d2, d3;
          mma_m16n8k16_dual_f16(
              d0, d1, d2, d3,
              a_lo[m_it][0], a_lo[m_it][1], a_hi[m_it][0], a_hi[m_it][1],
              b_lo[n_it][0], b_hi[n_it][0],
              a_lo[m_it][2], a_lo[m_it][3], a_hi[m_it][2], a_hi[m_it][3],
              b_lo[n_it][1], b_hi[n_it][1]);
          acc[m_it][n_it][0] = scaled_fma_rn(d0, ws, xs[n_it][0], acc[m_it][n_it][0]);
          acc[m_it][n_it][1] = scaled_fma_rn(d1, ws, xs[n_it][1], acc[m_it][n_it][1]);
          acc[m_it][n_it][2] = scaled_fma_rn(d2, ws, xs[n_it][0], acc[m_it][n_it][2]);
          acc[m_it][n_it][3] = scaled_fma_rn(d3, ws, xs[n_it][1], acc[m_it][n_it][3]);
        }
      }
    };

    run_phase(std::integral_constant<int, 0>{});
    run_phase(std::integral_constant<int, 1>{});
    if constexpr (K_PHASES == 4) {
      run_phase(std::integral_constant<int, 2>{});
      run_phase(std::integral_constant<int, 3>{});
    }
  };

  if constexpr (!REUSE_STAGES) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      run_stage(s, 0u);
    }
  } else {
#pragma unroll 1
    for (int kt = 0; kt < k_tile_count; ++kt) {
      run_stage(kt & (STAGES - 1), static_cast<uint32_t>((kt / STAGES) & 1));
    }
  }

  // Deposit warp-split-K partials into padded SMEM mailbox and synchronize only the 4 compute
  // warps via named barrier 1 (`128` threads).
  float* my_part = partials + compute_warp * PARTIAL_STRIDE;
  const int feat_base = lane >> 2;
  const int tok_pair = 2 * (lane & 3);
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      const int f0 = feat_base + m_it * 16;
      const int f1 = f0 + 8;
      const int t0 = n_it * 8 + tok_pair;
      const int t1 = t0 + 1;
      my_part[wsk_partial_off<TOKEN_TILE>(f0, t0)] = acc[m_it][n_it][0];
      my_part[wsk_partial_off<TOKEN_TILE>(f0, t1)] = acc[m_it][n_it][1];
      my_part[wsk_partial_off<TOKEN_TILE>(f1, t0)] = acc[m_it][n_it][2];
      my_part[wsk_partial_off<TOKEN_TILE>(f1, t1)] = acc[m_it][n_it][3];
    }
  }
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");

  if (compute_warp == 0) {
    if constexpr (QUANT_OUT) {
      // `OUTPUT_TILE == 32`: lane `0..31` directly holds one complete 32-channel MXFP8 scale
      // block per token (`n_global = n_global_base + lane`), 100% bit-exact with `store_quant_row`.
#pragma unroll
      for (int token = 0; token < TOKEN_TILE; ++token) {
        const int global_r = token_base + token;
        if (global_r < static_cast<int>(rows)) {
          const int off = wsk_partial_off<TOKEN_TILE>(lane, token);
          const float sum = (partials[0 * PARTIAL_STRIDE + off] + partials[1 * PARTIAL_STRIDE + off]) +
                            (partials[2 * PARTIAL_STRIDE + off] + partials[3 * PARTIAL_STRIDE + off]);
          store_quant_row<false>(
              sum, out_codes_ptr, out_scales_ptr, rows, global_r, out_pitch,
              n_global_base + lane, lane);
        }
      }
    } else if constexpr (OUTPUT_TILE == 32) {
      // `OUTPUT_TILE == 32`: lane `0..31` owns 32 contiguous BF16 outputs per token (`4 x uint4`).
      // Pack 8 adjacent lanes via warp shuffle into coalesced 128-bit `STG.E.128` bursts and, when
      // `PUBLISH_MC` is enabled (`wo_b` `op=6`), scrub `-0.0` (`0x8000 -> 0x0000`) and emit
      // `multimem.st.relaxed.sys.global.v4.bf16x2` directly into the Lamport data ring
      // slot `seq % 3` (eliminating 43 `dsv41_ll_publish` launches/step at BS=1..4).
      uint64_t seq = 0ULL;
      uint64_t* lstate = nullptr;
      uint4* mc_lane_base = nullptr;
      if constexpr (PUBLISH_MC) {
        using lamport_rings::kBtInBytes;
        using lamport_rings::kDataLamportOffset;
        using lamport_rings::kDataLocalOffset;
        using lamport_rings::kDataSlotBytes;
        lstate = reinterpret_cast<uint64_t*>(
            static_cast<char*>(local_window_base) + kDataLocalOffset);
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
        const int slot = static_cast<int>(seq % 3ULL);
        const int64_t ll_lane_u4 = (kBtInBytes / ranks) >> 4;
        uint4* mc_slot = reinterpret_cast<uint4*>(
            static_cast<char*>(mc_window_base) + kDataLamportOffset +
            static_cast<int64_t>(slot) * kDataSlotBytes);
        mc_lane_base = mc_slot + rank * ll_lane_u4;
      } else {
        (void)mc_window_base;
        (void)local_window_base;
        (void)rank;
        (void)ranks;
      }
      const int64_t out_pitch_u4 = out_pitch >> 3;
      const int64_t col_u4 = (n_global_base + lane) >> 3;
#pragma unroll
      for (int token = 0; token < TOKEN_TILE; ++token) {
        const int global_r = token_base + token;
        if (global_r >= static_cast<int>(rows)) {
          break;
        }
        const int off = wsk_partial_off<TOKEN_TILE>(lane, token);
        const float sum = (partials[0 * PARTIAL_STRIDE + off] + partials[1 * PARTIAL_STRIDE + off]) +
                          (partials[2 * PARTIAL_STRIDE + off] + partials[3 * PARTIAL_STRIDE + off]);
        uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16(sum));
        if constexpr (PUBLISH_MC) {
          if (b16 == 0x8000u) {
            b16 = 0u;
          }
        }
        const uint32_t b_lo = static_cast<uint32_t>(b16);
        const uint32_t b_hi = __shfl_down_sync(0xFFFFFFFFu, b_lo, 1);
        const uint32_t pair = b_lo | (b_hi << 16);
        const uint32_t w0 = pair;
        const uint32_t w1 = __shfl_down_sync(0xFFFFFFFFu, pair, 2);
        const uint32_t w2 = __shfl_down_sync(0xFFFFFFFFu, pair, 4);
        const uint32_t w3 = __shfl_down_sync(0xFFFFFFFFu, pair, 6);
        if ((lane & 7) == 0) {
          const int64_t u4_idx = static_cast<int64_t>(global_r) * out_pitch_u4 + col_u4;
          reinterpret_cast<uint4*>(out_ptr)[u4_idx] = make_uint4(w0, w1, w2, w3);
          if constexpr (PUBLISH_MC) {
            uint4* dst = mc_lane_base + u4_idx;
            asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                         : "memory");
          }
        }
      }
      if constexpr (PUBLISH_MC) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) {
          asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                       :
                       : "l"(lstate + 8), "l"(seq)
                       : "memory");
        }
      }
    } else {
      (void)mc_window_base;
      (void)local_window_base;
      (void)rank;
      (void)ranks;
#pragma unroll
      for (int v = 0; v < VALUES_PER_LANE; ++v) {
        const int linear = v * 32 + lane;
        const int feature = linear % OUTPUT_TILE;
        const int token = linear / OUTPUT_TILE;
        const int global_r = token_base + token;
        if (global_r < static_cast<int>(rows)) {
          const int off = wsk_partial_off<TOKEN_TILE>(feature, token);
          const float sum = (partials[0 * PARTIAL_STRIDE + off] + partials[1 * PARTIAL_STRIDE + off]) +
                            (partials[2 * PARTIAL_STRIDE + off] + partials[3 * PARTIAL_STRIDE + off]);
          out_ptr[static_cast<int64_t>(global_r) * out_pitch + n_global_base + feature] =
              __float2bfloat16(sum);
        }
      }
    }
  }
#else
  (void)a_ptr;
  (void)a_sc_ptr;
  (void)w_ptr;
  (void)w_sc_ptr;
  (void)out_ptr;
  (void)out_codes_ptr;
  (void)out_scales_ptr;
  (void)mc_window_base;
  (void)local_window_base;
  (void)rows;
  (void)width;
  (void)depth;
  (void)a_pitch;
  (void)s_pitch;
  (void)out_pitch;
  (void)rank;
  (void)ranks;
  __trap();
#endif
}

// 2-CTA Cluster (`cluster=(1,1,2)`) split-K=2 DSMEM grouped WarpSplitK + MXFP8 quant kernel for
// `wo_a` (`op=5`, `groups=2, width=1024, depth=4096`, `rows <= 16`): doubles SM utilization from
// `64 -> 128` CTAs (`<= 148` SMs single wave), halves K per CTA (`2048 = 4 * 512`, `REUSE_STAGES=false`,
// zero `bar_empty` waits), and merges `TOKEN_TILE x 32` FP32 outputs via DSMEM with zero GMEM partials.
template <int TOKEN_TILE>
__global__ void __cluster_dims__(1, 1, 2) __launch_bounds__(256)
mxfp8_warp_splitk_c2_quant_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int OUTPUT_TILE = 32;
  constexpr int K_TILE = 512;
  constexpr int STAGES = 4;
  constexpr int A_LOADER_WARPS = 2;
  constexpr int B_LOADER_WARPS = 2;
  constexpr int A_LOADER_THREADS = A_LOADER_WARPS * 32;  // 64
  constexpr int B_LOADER_THREADS = B_LOADER_WARPS * 32;  // 64
  constexpr int COMPUTE_WARP_BASE = A_LOADER_WARPS + B_LOADER_WARPS;
  constexpr int LOAD_THREADS = A_LOADER_THREADS + B_LOADER_THREADS;
  constexpr int K_TILE16 = K_TILE / 2;
  constexpr int K_PHASES = K_TILE / 128;  // 4
  constexpr int SF_GROUPS = K_PHASES;     // 4
  constexpr int M_ITERS = OUTPUT_TILE / 16;
  constexpr int N_ITERS = TOKEN_TILE / 8;
  constexpr int VALUES_PER_LANE = (OUTPUT_TILE * TOKEN_TILE) / 32;
  constexpr int PARTIAL_STRIDE = VALUES_PER_LANE * 34;
  constexpr int A_STAGE_BYTES = OUTPUT_TILE * K_TILE;
  constexpr int B_STAGE_BYTES = TOKEN_TILE * K_TILE;
  constexpr int B_SF_WORDS = TOKEN_TILE * SF_GROUPS;
  constexpr int A_COPY_ITERS = (OUTPUT_TILE * K_TILE16) / (8 * A_LOADER_THREADS);
  constexpr int B_COPY_ITERS = (TOKEN_TILE * K_TILE16) / (8 * B_LOADER_THREADS);

  constexpr size_t sA_bytes = static_cast<size_t>(STAGES) * A_STAGE_BYTES;
  constexpr size_t sB_off = (sA_bytes + 1023u) & ~1023u;
  constexpr size_t sB_bytes = static_cast<size_t>(STAGES) * B_STAGE_BYTES;
  constexpr size_t sSFA_off = (sB_off + sB_bytes + 15u) & ~15u;
  constexpr size_t sSFA_bytes = static_cast<size_t>(STAGES) * SF_GROUPS * 4u;
  constexpr size_t sSFB_off = (sSFA_off + sSFA_bytes + 15u) & ~15u;
  constexpr size_t sSFB_bytes = static_cast<size_t>(STAGES) * B_SF_WORDS * 4u;
  constexpr size_t part_off = (sSFB_off + sSFB_bytes + 15u) & ~15u;
  constexpr size_t part_bytes = 4u * PARTIAL_STRIDE * 4u;
  constexpr size_t mbar_off = (part_off + part_bytes + 15u) & ~15u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw;
  uint8_t* sB = smem_raw + sB_off;
  uint32_t* sSFA = reinterpret_cast<uint32_t*>(smem_raw + sSFA_off);
  uint32_t* sSFB = reinterpret_cast<uint32_t*>(smem_raw + sSFB_off);
  float* partials = reinterpret_cast<float*>(smem_raw + part_off);
  uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_raw + mbar_off);
  __shared__ __align__(16) float s_peer[TOKEN_TILE][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_idx = tid >> 5;
  const int lane = tid & 31;
  const int cluster_k = static_cast<int>(blockIdx.z);  // 0 or 1

  const int tiles_per_g = static_cast<int>(width / OUTPUT_TILE);
  const int g = static_cast<int>(blockIdx.x) / tiles_per_g;
  const int n_tile_in_g = static_cast<int>(blockIdx.x) - g * tiles_per_g;
  const int n_global_base = g * static_cast<int>(width) + n_tile_in_g * OUTPUT_TILE;
  const int token_base = static_cast<int>(blockIdx.y) * TOKEN_TILE;
  const int ks_w = static_cast<int>(depth >> 5);
  const int k_base = cluster_k * (STAGES * K_TILE);
  const int k_sc_base = k_base >> 5;
  const int a_k_base = g * static_cast<int>(depth) + k_base;
  const int a_sc_k_base = g * ks_w + k_sc_base;
  const int w_sc_row = n_global_base >> 5;

  const uint32_t sA_base_u32 = smem_u32(sA);
  const uint32_t sB_base_u32 = smem_u32(sB);
  const uint32_t sSFA_base_u32 = smem_u32(sSFA);
  const uint32_t sSFB_base_u32 = smem_u32(sSFB);
  const uint32_t bar_full_u32 = smem_u32(bar_full);

  if (warp_idx < A_LOADER_WARPS) {
#pragma unroll
    for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
      const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
      const int row = lin16 / K_TILE16;
      const int col16 = lin16 - row * K_TILE16;
      const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
      const uint8_t* src =
          w_ptr + static_cast<int64_t>(n_global_base + row) * depth + k_base + col16 * 2;
      cp_async_cg16(sA_base_u32 + static_cast<uint32_t>(dst16 * 2), src);
    }
    if (tid < SF_GROUPS) {
      const uint8_t* src_sf = w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w + k_sc_base +
                              static_cast<int64_t>(tid) * 4;
      cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>(tid * 4), src_sf);
    }
  } else if (warp_idx == COMPUTE_WARP_BASE) {
    if (lane < STAGES) {
      mbar_init(bar_full_u32 + static_cast<uint32_t>(lane * 8), LOAD_THREADS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  float sum_tok[TOKEN_TILE];
  if (warp_idx < A_LOADER_WARPS) {
    cp_async_mbar_arrive(bar_full_u32);
    const uint64_t evict_first = l2_evict_first_policy();
#pragma unroll 1
    for (int kt = 1; kt < STAGES; ++kt) {
      const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(kt * A_STAGE_BYTES);
      const int k_byte = k_base + kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
        const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const uint8_t* src =
            w_ptr + static_cast<int64_t>(n_global_base + row) * depth + k_byte + col16 * 2;
        cp_async_cg16_hint(stage_sA_u32 + static_cast<uint32_t>(dst16 * 2), src, evict_first);
      }
      if (tid < SF_GROUPS) {
        const uint8_t* src_sf = w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w + k_sc_base +
                                static_cast<int64_t>(kt) * (K_TILE >> 5) +
                                static_cast<int64_t>(tid) * 4;
        cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>((kt * SF_GROUPS + tid) * 4), src_sf);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(kt * 8));
    }
  } else if (warp_idx < COMPUTE_WARP_BASE) {
    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    asm volatile("griddepcontrol.wait;" : : : "memory");
    const int local_tid = tid - A_LOADER_THREADS;
#pragma unroll 1
    for (int kt = 0; kt < STAGES; ++kt) {
      const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(kt * B_STAGE_BYTES);
      const int k_byte = a_k_base + kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < B_COPY_ITERS; ++ci) {
        const int lin16 = local_tid * 8 + ci * (B_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const int global_r = token_base + row;
        const int safe_r =
            (global_r < static_cast<int>(rows)) ? global_r : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 16 : 0;
        const uint8_t* src =
            a_ptr + static_cast<int64_t>(safe_r) * a_pitch + k_byte + col16 * 2;
        cp_async_cg16_zfill_hint(
            stage_sB_u32 + static_cast<uint32_t>(dst16 * 2), src, src_bytes, L2_EVICT_LAST);
      }
      const int k_sf_off = a_sc_k_base + kt * (K_TILE >> 5);
#pragma unroll
      for (int idx = local_tid; idx < B_SF_WORDS; idx += B_LOADER_THREADS) {
        const int row = idx / SF_GROUPS;
        const int w_idx = idx - row * SF_GROUPS;
        const int global_r = token_base + row;
        const int safe_r =
            (global_r < static_cast<int>(rows)) ? global_r : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 4 : 0;
        const uint8_t* src_sf =
            a_sc_ptr + static_cast<int64_t>(safe_r) * s_pitch + k_sf_off + w_idx * 4;
        cp_async_ca4_zfill(
            sSFB_base_u32 + static_cast<uint32_t>((kt * B_SF_WORDS + idx) * 4), src_sf, src_bytes);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(kt * 8));
    }
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  } else {
    const int compute_warp = warp_idx - COMPUTE_WARP_BASE;
    const int kb_base = compute_warp * K_PHASES;
    const int sf_word = kb_base >> 2;
    const int k_col16_base = compute_warp * (K_TILE16 / 4);

    uint32_t a_off_bytes[M_ITERS][K_PHASES];
#pragma unroll
    for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
      for (int ph = 0; ph < K_PHASES; ++ph) {
        const int a_lin = (lane & 15) + (lane >> 4) * 128 + ph * 256;
        const int a_row = (a_lin & 15) + m_it * 16;
        const int a_col16 = (a_lin >> 4) + k_col16_base;
        const int a_off16 = a_row * K_TILE16 + (a_col16 ^ ((a_row & 7) * 8));
        a_off_bytes[m_it][ph] = static_cast<uint32_t>(a_off16 * 2);
      }
    }

    constexpr int B_PAIRS = K_PHASES / 2;
    uint32_t b_off_bytes[N_ITERS][B_PAIRS];
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
      for (int pair = 0; pair < B_PAIRS; ++pair) {
        const int b_atom = (lane & 7) + (lane >> 3) * (TOKEN_TILE * 8);
        const int b_lin = b_atom + pair * (2 * TOKEN_TILE * 16) + n_it * 8;
        const int b_row = b_lin % TOKEN_TILE;
        const int b_col16 = (b_lin / TOKEN_TILE) + k_col16_base;
        const int b_off16 = b_row * K_TILE16 + (b_col16 ^ ((b_row & 7) * 8));
        b_off_bytes[n_it][pair] = static_cast<uint32_t>(b_off16 * 2);
      }
    }

    int x_row_idx[N_ITERS][2];
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      x_row_idx[n_it][0] = n_it * 8 + 2 * (lane & 3) + 0;
      x_row_idx[n_it][1] = n_it * 8 + 2 * (lane & 3) + 1;
    }

    float acc[M_ITERS][N_ITERS][4];
#pragma unroll
    for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        acc[m_it][n_it][0] = 0.0f;
        acc[m_it][n_it][1] = 0.0f;
        acc[m_it][n_it][2] = 0.0f;
        acc[m_it][n_it][3] = 0.0f;
      }
    }

#pragma unroll
    for (int stage = 0; stage < STAGES; ++stage) {
      mbar_wait(bar_full_u32 + static_cast<uint32_t>(stage * 8), 0u);
      const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(stage * A_STAGE_BYTES);
      const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(stage * B_STAGE_BYTES);
      uint32_t a_regs[M_ITERS][K_PHASES][4];
      uint32_t b_regs[N_ITERS][B_PAIRS][4];
#pragma unroll
      for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
        for (int ph = 0; ph < K_PHASES; ++ph) {
          ldmatrix_x4(a_regs[m_it][ph][0], a_regs[m_it][ph][1], a_regs[m_it][ph][2],
                      a_regs[m_it][ph][3], stage_sA_u32 + a_off_bytes[m_it][ph]);
        }
      }
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
        for (int pair = 0; pair < B_PAIRS; ++pair) {
          ldmatrix_x4(b_regs[n_it][pair][0], b_regs[n_it][pair][1], b_regs[n_it][pair][2],
                      b_regs[n_it][pair][3], stage_sB_u32 + b_off_bytes[n_it][pair]);
        }
      }

      const uint32_t w_word = sSFA[stage * SF_GROUPS + sf_word];
      uint32_t x_words[N_ITERS][2];
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        x_words[n_it][0] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][0] * SF_GROUPS + sf_word];
        x_words[n_it][1] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][1] * SF_GROUPS + sf_word];
      }

      auto run_phase = [&](auto ph_ic) {
        constexpr int PH = decltype(ph_ic)::value;
        const float ws = e8m0_byte_to_f32<PH>(w_word);
        float xs[N_ITERS][2];
#pragma unroll
        for (int n_it = 0; n_it < N_ITERS; ++n_it) {
          xs[n_it][0] = e8m0_byte_to_f32<PH>(x_words[n_it][0]);
          xs[n_it][1] = e8m0_byte_to_f32<PH>(x_words[n_it][1]);
        }
        uint32_t a_lo[M_ITERS][4], a_hi[M_ITERS][4];
#pragma unroll
        for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            unpack_e4m3x4_to_f16x2(a_regs[m_it][PH][r], a_lo[m_it][r], a_hi[m_it][r]);
          }
        }
        uint32_t b_lo[N_ITERS][2], b_hi[N_ITERS][2];
#pragma unroll
        for (int n_it = 0; n_it < N_ITERS; ++n_it) {
          constexpr int PAIR = PH / 2;
          constexpr int HALF = (PH & 1) * 2;
          unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 0], b_lo[n_it][0], b_hi[n_it][0]);
          unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 1], b_lo[n_it][1], b_hi[n_it][1]);
        }
#pragma unroll
        for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
          for (int n_it = 0; n_it < N_ITERS; ++n_it) {
            float d0, d1, d2, d3;
            mma_m16n8k16_dual_f16(
                d0, d1, d2, d3,
                a_lo[m_it][0], a_lo[m_it][1], a_hi[m_it][0], a_hi[m_it][1],
                b_lo[n_it][0], b_hi[n_it][0],
                a_lo[m_it][2], a_lo[m_it][3], a_hi[m_it][2], a_hi[m_it][3],
                b_lo[n_it][1], b_hi[n_it][1]);
            acc[m_it][n_it][0] = scaled_fma_rn(d0, ws, xs[n_it][0], acc[m_it][n_it][0]);
            acc[m_it][n_it][1] = scaled_fma_rn(d1, ws, xs[n_it][1], acc[m_it][n_it][1]);
            acc[m_it][n_it][2] = scaled_fma_rn(d2, ws, xs[n_it][0], acc[m_it][n_it][2]);
            acc[m_it][n_it][3] = scaled_fma_rn(d3, ws, xs[n_it][1], acc[m_it][n_it][3]);
          }
        }
      };

      run_phase(std::integral_constant<int, 0>{});
      run_phase(std::integral_constant<int, 1>{});
      run_phase(std::integral_constant<int, 2>{});
      run_phase(std::integral_constant<int, 3>{});
    }

    float* my_part = partials + compute_warp * PARTIAL_STRIDE;
    const int feat_base = lane >> 2;
    const int tok_pair = 2 * (lane & 3);
#pragma unroll
    for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        const int f0 = feat_base + m_it * 16;
        const int f1 = f0 + 8;
        const int t0 = n_it * 8 + tok_pair;
        const int t1 = t0 + 1;
        my_part[wsk_partial_off<TOKEN_TILE>(f0, t0)] = acc[m_it][n_it][0];
        my_part[wsk_partial_off<TOKEN_TILE>(f0, t1)] = acc[m_it][n_it][1];
        my_part[wsk_partial_off<TOKEN_TILE>(f1, t0)] = acc[m_it][n_it][2];
        my_part[wsk_partial_off<TOKEN_TILE>(f1, t1)] = acc[m_it][n_it][3];
      }
    }
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");

    if (compute_warp == 0) {
#pragma unroll
      for (int token = 0; token < TOKEN_TILE; ++token) {
        const int global_r = token_base + token;
        if (global_r < static_cast<int>(rows)) {
          const int off = wsk_partial_off<TOKEN_TILE>(lane, token);
          const float s = (partials[0 * PARTIAL_STRIDE + off] + partials[1 * PARTIAL_STRIDE + off]) +
                          (partials[2 * PARTIAL_STRIDE + off] + partials[3 * PARTIAL_STRIDE + off]);
          sum_tok[token] = s;
          if (cluster_k == 1) {
            const uint32_t local_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&s_peer[token][lane]));
            uint32_t rem_addr;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rem_addr) : "r"(local_addr));
            asm volatile("st.shared::cluster.f32 [%0], %1;" : : "r"(rem_addr), "f"(s) : "memory");
          }
        }
      }
    }
  }

  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

  if (cluster_k == 0 && warp_idx == COMPUTE_WARP_BASE) {
#pragma unroll
    for (int token = 0; token < TOKEN_TILE; ++token) {
      const int global_r = token_base + token;
      if (global_r < static_cast<int>(rows)) {
        const float sum = sum_tok[token] + s_peer[token][lane];
        store_quant_row<false>(
            sum, out_codes_ptr, out_scales_ptr, rows, global_r, out_pitch,
            n_global_base + lane, lane);
      }
    }
  }
#else
  (void)a_ptr;
  (void)a_sc_ptr;
  (void)w_ptr;
  (void)w_sc_ptr;
  (void)out_codes_ptr;
  (void)out_scales_ptr;
  (void)rows;
  (void)width;
  (void)depth;
  (void)a_pitch;
  (void)s_pitch;
  (void)out_pitch;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 4. Host tensor map encoding, cached dynamic SMEM, and PDL launcher
// ---------------------------------------------------------------------------

struct DeviceState {
  std::mutex init_mu;
  std::atomic<bool> smem_ready[kNumKernelSlots];

  DeviceState() {
    for (int i = 0; i < kNumKernelSlots; ++i) {
      smem_ready[i].store(false, std::memory_order_relaxed);
    }
  }
};

DeviceState& device_state(int device) {
  static DeviceState states[kMaxDevices];
  return states[device];
}

int32_t fail(evoserve_block_linear_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <typename KernelFn>
cudaError_t ensure_smem(
    DeviceState& state, int kid, KernelFn kernel, size_t smem, bool max_shared = false) {
  if (smem <= 40u * 1024u && !max_shared) {
    return cudaSuccess;
  }
  if (state.smem_ready[kid].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(state.init_mu);
  if (state.smem_ready[kid].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
  cudaError_t err = cudaSuccess;
  if (smem > 40u * 1024u) {
    err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem));
  }
  if (err == cudaSuccess && max_shared) {
    err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel), cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
  }
  if (swapped) {
    cudaStreamCaptureMode restore_mode = prev_mode;
    (void)cudaThreadExchangeStreamCaptureMode(&restore_mode);
  }
  if (err == cudaSuccess) {
    state.smem_ready[kid].store(true, std::memory_order_release);
  }
  return err;
}

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...),
    dim3 grid,
    int threads,
    size_t smem,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <int CLUSTER_Z, typename... Args>
cudaError_t launch_pdl_cluster_z(
    void (*kernel)(Args...),
    dim3 grid,
    int threads,
    size_t smem,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 1u;
  attrs[1].val.clusterDim.y = 1u;
  attrs[1].val.clusterDim.z = static_cast<unsigned>(CLUSTER_Z);
  config.attrs = attrs;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <int BM, bool SWIZZLED_A_SC>
cudaError_t launch_c4_dsmem_variant(
    DeviceState& state,
    int kid,
    const evoserve_block_linear_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& a_tmap,
    unsigned n_tiles,
    unsigned tiles_m,
    cudaStream_t stream) {
  constexpr size_t kSmem = bl_c4_dsmem_smem_bytes<BM>();
  auto kernel = block_linear_c4_dsmem_kernel<BM, SWIZZLED_A_SC>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem, /*max_shared=*/BM >= 64);
  if (attr_err != cudaSuccess) return attr_err;
  return launch_pdl_cluster_z<4>(
      kernel, dim3(n_tiles, tiles_m, 4u), 224, kSmem, stream, w_tmap, a_tmap,
      static_cast<const uint8_t*>(call->a_sc_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
      static_cast<__nv_bfloat16*>(call->out_ptr), call->rows, call->depth, call->s_pitch,
      call->out_pitch);
}

template <int BM>
cudaError_t launch_c8_dsmem_bf16_variant(
    DeviceState& state,
    int kid,
    const evoserve_block_linear_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& a_tmap,
    unsigned n_tiles,
    unsigned tiles_m,
    cudaStream_t stream) {
  constexpr size_t kSmem = bl_c4_dsmem_smem_bytes<BM>();
  auto kernel = block_linear_c8_dsmem_bf16_kernel<BM>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem, /*max_shared=*/true);
  if (attr_err != cudaSuccess) return attr_err;
  return launch_pdl_cluster_z<8>(
      kernel, dim3(n_tiles, tiles_m, 8u), 224, kSmem, stream, w_tmap, a_tmap,
      static_cast<const uint8_t*>(call->a_sc_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
      static_cast<__nv_bfloat16*>(call->out_ptr), call->rows, call->width, call->depth,
      call->s_pitch, call->out_pitch);
}

bool encode_tmap_u8_2d(
    CUtensorMap* map,
    const void* base,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t row_stride_bytes,
    uint32_t box0,
    uint32_t box1) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {row_stride_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  return cuTensorMapEncodeTiled(
             map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(base), global_dim,
             global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int BM, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES, bool SWIZZLED_A_SC = false>
cudaError_t launch_mxfp8_variant(
    DeviceState& state,
    int kid,
    const evoserve_block_linear_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    unsigned grid_blocks,
    cudaStream_t stream) {
  constexpr size_t kSmem = bl_smem_bytes<BM>();
  if constexpr (BM <= 16) {
    static_assert(!SWIZZLED_A_SC, "SWIZZLED_A_SC requires BM >= 32");
    auto kernel = block_linear_mxfp8_small_kernel<BM, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES>;
    const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
    if (attr_err != cudaSuccess) return attr_err;
    return launch_pdl(
        kernel, dim3(grid_blocks, 1, 1), 224, kSmem, stream, w_tmap,
        static_cast<const uint8_t*>(call->a_ptr), static_cast<const uint8_t*>(call->a_sc_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr),
        QUANT_OUT ? static_cast<__nv_bfloat16*>(nullptr)
                  : static_cast<__nv_bfloat16*>(call->out_ptr),
        static_cast<float*>(call->part_ptr),
        QUANT_OUT ? static_cast<uint8_t*>(call->out_ptr) : static_cast<uint8_t*>(nullptr),
        QUANT_OUT ? static_cast<uint8_t*>(call->out_scales_ptr) : static_cast<uint8_t*>(nullptr),
        call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch,
        call->groups, call->splits, call->chunk_k);
  } else {
    auto kernel =
        block_linear_mxfp8_tma_kernel<BM, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, SWIZZLED_A_SC>;
    const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
    if (attr_err != cudaSuccess) return attr_err;
    return launch_pdl(
        kernel, dim3(grid_blocks, 1, 1), 224, kSmem, stream, w_tmap, *a_tmap,
        static_cast<const uint8_t*>(call->a_sc_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
        QUANT_OUT ? static_cast<__nv_bfloat16*>(nullptr)
                  : static_cast<__nv_bfloat16*>(call->out_ptr),
        static_cast<float*>(call->part_ptr),
        QUANT_OUT ? static_cast<uint8_t*>(call->out_ptr) : static_cast<uint8_t*>(nullptr),
        QUANT_OUT ? static_cast<uint8_t*>(call->out_scales_ptr) : static_cast<uint8_t*>(nullptr),
        call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch,
        call->groups, call->splits, call->chunk_k);
  }
}

template <bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES>
cudaError_t dispatch_mxfp8_bm(
    DeviceState& state,
    int base_kid,
    const evoserve_block_linear_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    unsigned grid_blocks,
    cudaStream_t stream) {
  switch (call->bm) {
    case 8:
      return launch_mxfp8_variant<8, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, false>(
          state, base_kid + 0, call, w_tmap, a_tmap, grid_blocks, stream);
    case 16:
      return launch_mxfp8_variant<16, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, false>(
          state, base_kid + 1, call, w_tmap, a_tmap, grid_blocks, stream);
    case 32:
      return launch_mxfp8_variant<32, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, false>(
          state, base_kid + 2, call, w_tmap, a_tmap, grid_blocks, stream);
    case 64:
      return launch_mxfp8_variant<64, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, false>(
          state, base_kid + 3, call, w_tmap, a_tmap, grid_blocks, stream);
    case 128:
      return launch_mxfp8_variant<128, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES, false>(
          state, base_kid + 4, call, w_tmap, a_tmap, grid_blocks, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

template <bool SPLIT_K>
cudaError_t dispatch_mxfp8_swizzled_bm(
    DeviceState& state,
    int base_kid,
    const evoserve_block_linear_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    unsigned grid_blocks,
    cudaStream_t stream) {
  switch (call->bm) {
    case 32:
      return launch_mxfp8_variant<32, SPLIT_K, false, false, true>(
          state, base_kid + 0, call, w_tmap, a_tmap, grid_blocks, stream);
    case 64:
      return launch_mxfp8_variant<64, SPLIT_K, false, false, true>(
          state, base_kid + 1, call, w_tmap, a_tmap, grid_blocks, stream);
    case 128:
      return launch_mxfp8_variant<128, SPLIT_K, false, false, true>(
          state, base_kid + 2, call, w_tmap, a_tmap, grid_blocks, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

template <
    int OUTPUT_TILE,
    int TOKEN_TILE,
    int K_TILE,
    int STAGES,
    int B_LOADER_WARPS,
    bool REUSE_STAGES,
    bool QUANT_OUT,
    bool GROUPED,
    bool PUBLISH_MC = false>
cudaError_t launch_wsk_variant(
    DeviceState& state,
    int kid,
    const evoserve_block_linear_call* call,
    cudaStream_t stream) {
  constexpr size_t kSmem = wsk_smem_bytes<OUTPUT_TILE, TOKEN_TILE, K_TILE, STAGES>();
  constexpr int kThreads = (6 + B_LOADER_WARPS) * 32;
  auto kernel = mxfp8_warp_splitk_sm100<
      OUTPUT_TILE, TOKEN_TILE, K_TILE, STAGES, B_LOADER_WARPS, REUSE_STAGES, QUANT_OUT, GROUPED,
      PUBLISH_MC>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess) return attr_err;
  const unsigned gx = static_cast<unsigned>(call->groups * (call->width / OUTPUT_TILE));
  const unsigned gy = static_cast<unsigned>((call->rows + TOKEN_TILE - 1) / TOKEN_TILE);
  return launch_pdl(
      kernel, dim3(gx, gy, 1), kThreads, kSmem, stream,
      static_cast<const uint8_t*>(call->a_ptr), static_cast<const uint8_t*>(call->a_sc_ptr),
      static_cast<const uint8_t*>(call->w_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
      QUANT_OUT ? static_cast<__nv_bfloat16*>(nullptr) : static_cast<__nv_bfloat16*>(call->out_ptr),
      QUANT_OUT ? static_cast<uint8_t*>(call->out_ptr) : static_cast<uint8_t*>(nullptr),
      QUANT_OUT ? static_cast<uint8_t*>(call->out_scales_ptr) : static_cast<uint8_t*>(nullptr),
      PUBLISH_MC ? call->out_scales_ptr : static_cast<void*>(nullptr),
      PUBLISH_MC ? call->part_ptr : static_cast<void*>(nullptr),
      call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch,
      PUBLISH_MC ? call->bm : static_cast<int64_t>(0),
      PUBLISH_MC ? call->splits : static_cast<int64_t>(1));
}

template <int TOKEN_TILE>
cudaError_t launch_wsk_c2_quant_variant(
    DeviceState& state,
    int kid,
    const evoserve_block_linear_call* call,
    cudaStream_t stream) {
  constexpr size_t kSmem = wsk_smem_bytes<32, TOKEN_TILE, 512, 4>();
  auto kernel = mxfp8_warp_splitk_c2_quant_sm100<TOKEN_TILE>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess) return attr_err;
  const unsigned gx = static_cast<unsigned>(call->groups * (call->width / 32));
  const unsigned gy = static_cast<unsigned>((call->rows + TOKEN_TILE - 1) / TOKEN_TILE);
  return launch_pdl_cluster_z<2>(
      kernel, dim3(gx, gy, 2u), 256, kSmem, stream,
      static_cast<const uint8_t*>(call->a_ptr), static_cast<const uint8_t*>(call->a_sc_ptr),
      static_cast<const uint8_t*>(call->w_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
      static_cast<uint8_t*>(call->out_ptr), static_cast<uint8_t*>(call->out_scales_ptr),
      call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch);
}

template <int TOKEN_TILE>
cudaError_t dispatch_wsk_dense(
    DeviceState& state,
    int base_kid,
    const evoserve_block_linear_call* call,
    cudaStream_t stream) {
  constexpr int B_WARPS_DEEP = 2;
  constexpr int B_WARPS_SHALLOW = (TOKEN_TILE >= 16) ? 2 : 1;
  const int64_t n = call->width;
  const int64_t k = call->depth;
  // Exact 1-wave shape specializations (avoiding ptxas 13.0 `K_TILE==512 && k_tile_count==2` bug):
  // - `K == 512`: 1-stage K_TILE=512 (zero `bar_empty` waits).
  // - `K == 2048` (`wo_b`, N=5120): 4-stage K_TILE=512, OUTPUT_TILE=32 (160 CTAs, 0 reuse).
  // - `K == 1280` (`wq_b` N=8192 -> OT=32 256 CTAs; `indexer.wq_b` N=2048 -> OT=16 128 CTAs):
  //   5-stage K_TILE=256 (0 reuse).
  // - `K >= 2560 && K % 512 == 0` (`wq_kv` N=1792, K=5120 -> OT=16 112 CTAs): 4-stage K_TILE=512.
  // - Fallback (`K % 256 == 0`): 4-stage K_TILE=256 (or 1/2-stage if K <= 512).
  if (k == 512) {
    if ((n & 31) == 0 && n >= 4096) {
      return launch_wsk_variant<32, TOKEN_TILE, 512, 1, B_WARPS_SHALLOW, false, false, false>(
          state, base_kid + 0, call, stream);
    }
    return launch_wsk_variant<16, TOKEN_TILE, 512, 1, B_WARPS_SHALLOW, false, false, false>(
        state, base_kid + 1, call, stream);
  }
  if (k == 2048) {
    if ((n & 31) == 0 && n >= 3072) {
      return launch_wsk_variant<32, TOKEN_TILE, 512, 4, B_WARPS_SHALLOW, false, false, false>(
          state, base_kid + 2, call, stream);
    }
    return launch_wsk_variant<16, TOKEN_TILE, 512, 4, B_WARPS_SHALLOW, false, false, false>(
        state, base_kid + 3, call, stream);
  }
  if (k == 1280) {
    if ((n & 31) == 0 && n >= 4096) {
      return launch_wsk_variant<32, TOKEN_TILE, 256, 5, B_WARPS_SHALLOW, false, false, false>(
          state, base_kid + 4, call, stream);
    }
    return launch_wsk_variant<16, TOKEN_TILE, 256, 5, B_WARPS_SHALLOW, false, false, false>(
        state, base_kid + 5, call, stream);
  }
  if ((k & 511) == 0 && k >= 2560) {
    if ((n & 31) == 0 && n >= 4096) {
      return launch_wsk_variant<32, TOKEN_TILE, 512, 4, B_WARPS_DEEP, true, false, false>(
          state, base_kid + 6, call, stream);
    }
    return launch_wsk_variant<16, TOKEN_TILE, 512, 4, B_WARPS_DEEP, true, false, false>(
        state, base_kid + 7, call, stream);
  }
  if (k == 256) {
    return launch_wsk_variant<16, TOKEN_TILE, 256, 1, B_WARPS_SHALLOW, false, false, false>(
        state, base_kid + 8, call, stream);
  }
  if (k == 1024) {
    return launch_wsk_variant<16, TOKEN_TILE, 256, 4, B_WARPS_SHALLOW, false, false, false>(
        state, base_kid + 9, call, stream);
  }
  return launch_wsk_variant<16, TOKEN_TILE, 256, 4, B_WARPS_DEEP, true, false, false>(
      state, base_kid + 10, call, stream);
}

}  // namespace

extern "C" int32_t evoserve_launch(evoserve_block_linear_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->rows <= 0 || call->width <= 0) {
    return 0;
  }

  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail(call, "block_linear_sm100: invalid CUDA device");
  }
  DeviceState& state = device_state(device);

  if (call->op == 7) {
    // Single-kernel `cluster=(1,1,4)` DSMEM split-K=4 MXFP8 `tcgen05` (`BM in {32, 64, 128}`,
    // `groups == 1`, `width % 128 == 0`, `depth % 512 == 0`, BF16 output). `grid_blocks != 0`
    // indicates 1D 128x4 pre-swizzled `a_scale`.
    const bool swizzled_a_sc = (call->grid_blocks != 0);
    if (call->groups != 1 || (call->bm != 32 && call->bm != 64 && call->bm != 128) ||
        (call->width & 127) != 0 || call->depth < 512 || (call->depth & 511) != 0 ||
        (call->a_pitch & 127) != 0) {
      return fail(call, "block_linear_sm100: op=7 requires groups==1, bm in {32,64,128}, depth%512==0");
    }
    if (swizzled_a_sc && call->s_pitch != (call->a_pitch >> 7)) {
      return fail(call, "block_linear_sm100: op=7 swizzled a_scale requires s_pitch == a_pitch / 128");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=7");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
        (swizzled_a_sc && (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 15u) != 0)) {
      return fail(call, "block_linear_sm100: operand pointers must be 16-byte aligned for op=7");
    }
    CUtensorMap w_tmap{};
    if (!encode_tmap_u8_2d(
            &w_tmap, call->w_ptr, static_cast<uint64_t>(call->depth),
            static_cast<uint64_t>(call->width), static_cast<uint64_t>(call->depth), 128u, 128u)) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=7 weight");
    }
    CUtensorMap a_tmap{};
    if (!encode_tmap_u8_2d(
            &a_tmap, call->a_ptr, static_cast<uint64_t>(call->a_pitch),
            static_cast<uint64_t>(call->rows), static_cast<uint64_t>(call->a_pitch), 128u,
            static_cast<uint32_t>(call->bm))) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=7 activation");
    }
    const unsigned n_tiles = static_cast<unsigned>(call->width >> 7);
    const unsigned tiles_m = static_cast<unsigned>((call->rows + call->bm - 1) / call->bm);
    cudaError_t err = cudaSuccess;
    if (call->bm == 32) {
      err = swizzled_a_sc
                ? launch_c4_dsmem_variant<32, true>(
                      state, 61, call, w_tmap, a_tmap, n_tiles, tiles_m, stream)
                : launch_c4_dsmem_variant<32, false>(
                      state, 60, call, w_tmap, a_tmap, n_tiles, tiles_m, stream);
    } else if (call->bm == 64) {
      err = swizzled_a_sc
                ? launch_c4_dsmem_variant<64, true>(
                      state, 57, call, w_tmap, a_tmap, n_tiles, tiles_m, stream)
                : launch_c4_dsmem_variant<64, false>(
                      state, 56, call, w_tmap, a_tmap, n_tiles, tiles_m, stream);
    } else {
      err = swizzled_a_sc
                ? launch_c4_dsmem_variant<128, true>(
                      state, 59, call, w_tmap, a_tmap, n_tiles, tiles_m, stream)
                : launch_c4_dsmem_variant<128, false>(
                      state, 58, call, w_tmap, a_tmap, n_tiles, tiles_m, stream);
    }
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 13) {
    // Small-BS (`rows <= 16`, BS=1..4) deep `cluster=(1,1,8)` DSMEM split-K=8 MXFP8 `tcgen05`
    // (`wq_kv` `K=5120, N=1792`, `dspark.wkv`): `0 B` partials, `0` `linear_sum_sm100`, 0 ULP.
    if (call->groups != 1 || (call->bm != 8 && call->bm != 16) || (call->width & 127) != 0 ||
        call->depth < 1024 || (call->depth & 1023) != 0 || (call->a_pitch & 127) != 0) {
      return fail(call, "block_linear_sm100: op=13 requires groups==1, bm in {8,16}, depth%1024==0");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=13");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0) {
      return fail(call, "block_linear_sm100: operand pointers must be 16-byte aligned for op=13");
    }
    CUtensorMap w_tmap{};
    if (!encode_tmap_u8_2d(
            &w_tmap, call->w_ptr, static_cast<uint64_t>(call->depth),
            static_cast<uint64_t>(call->width), static_cast<uint64_t>(call->depth), 128u, 128u)) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=13 weight");
    }
    CUtensorMap a_tmap{};
    if (!encode_tmap_u8_2d(
            &a_tmap, call->a_ptr, static_cast<uint64_t>(call->a_pitch),
            static_cast<uint64_t>(call->rows), static_cast<uint64_t>(call->a_pitch), 128u,
            static_cast<uint32_t>(call->bm))) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=13 activation");
    }
    const unsigned n_tiles = static_cast<unsigned>(call->width >> 7);
    const unsigned tiles_m = static_cast<unsigned>((call->rows + call->bm - 1) / call->bm);
    const cudaError_t err = (call->bm == 8)
                                ? launch_c8_dsmem_bf16_variant<8>(
                                      state, 64, call, w_tmap, a_tmap, n_tiles, tiles_m, stream)
                                : launch_c8_dsmem_bf16_variant<16>(
                                      state, 65, call, w_tmap, a_tmap, n_tiles, tiles_m, stream);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 8) {
    // Single-pass publishing `tcgen05` (`wo_b`, `rows in 17..76`, `width == 5120`, `depth == 2048`,
    // 1D 128x4 pre-swizzled `a_scale`): `out_scales_ptr = multicast`, `part_ptr = local`,
    // `bm = rank`, `splits = ranks`, `chunk_k = tile_bm in {32, 64}`.
    const int64_t tile_bm = call->chunk_k;
    if (call->rows <= 0 || call->rows > 76 || call->groups != 1 || call->width != 5120 ||
        call->depth != 2048 || call->out_pitch != 5120 || (call->a_pitch & 127) != 0 ||
        call->s_pitch != (call->a_pitch >> 7) || (tile_bm != 32 && tile_bm != 64)) {
      return fail(call, "block_linear_sm100: invalid shape for op=8 publish tcgen05");
    }
    if ((call->splits != 2 && call->splits != 4 && call->splits != 8) || call->bm < 0 ||
        call->bm >= call->splits) {
      return fail(call, "block_linear_sm100: op=8 requires ranks in {2,4,8} and 0<=rank<ranks");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr || call->out_scales_ptr == nullptr ||
        call->part_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=8");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 15u) != 0) {
      return fail(call, "block_linear_sm100: unaligned operand pointer for op=8");
    }
    CUtensorMap w_tmap{};
    if (!encode_tmap_u8_2d(
            &w_tmap, call->w_ptr, static_cast<uint64_t>(call->depth),
            static_cast<uint64_t>(call->width), static_cast<uint64_t>(call->depth), 128u, 128u)) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=8 weight");
    }
    CUtensorMap a_tmap{};
    if (!encode_tmap_u8_2d(
            &a_tmap, call->a_ptr, static_cast<uint64_t>(call->a_pitch),
            static_cast<uint64_t>(call->rows), static_cast<uint64_t>(call->a_pitch), 128u,
            static_cast<uint32_t>(tile_bm))) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for op=8 activation");
    }
    const int64_t tiles_m = (call->rows + tile_bm - 1) / tile_bm;
    const int64_t total_work = (call->width >> 7) * tiles_m;
    const int64_t clamped_blocks =
        (call->grid_blocks > 0 && call->grid_blocks < total_work) ? call->grid_blocks : total_work;
    const unsigned grid_blocks = static_cast<unsigned>(clamped_blocks);
    cudaError_t err = cudaSuccess;
    if (tile_bm == 32) {
      constexpr size_t kSmem = bl_smem_bytes<32>();
      auto kernel = block_linear_mxfp8_tma_publish_kernel<32>;
      err = ensure_smem(state, 62, kernel, kSmem);
      if (err == cudaSuccess) {
        err = launch_pdl(
            kernel, dim3(grid_blocks, 1, 1), 224, kSmem, stream, w_tmap, a_tmap,
            static_cast<const uint8_t*>(call->a_sc_ptr),
            static_cast<const uint8_t*>(call->w_sc_ptr),
            static_cast<__nv_bfloat16*>(call->out_ptr), call->out_scales_ptr, call->part_ptr,
            call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch,
            call->bm, call->splits);
      }
    } else {
      constexpr size_t kSmem = bl_smem_bytes<64>();
      auto kernel = block_linear_mxfp8_tma_publish_kernel<64>;
      err = ensure_smem(state, 63, kernel, kSmem);
      if (err == cudaSuccess) {
        err = launch_pdl(
            kernel, dim3(grid_blocks, 1, 1), 224, kSmem, stream, w_tmap, a_tmap,
            static_cast<const uint8_t*>(call->a_sc_ptr),
            static_cast<const uint8_t*>(call->w_sc_ptr),
            static_cast<__nv_bfloat16*>(call->out_ptr), call->out_scales_ptr, call->part_ptr,
            call->rows, call->width, call->depth, call->a_pitch, call->s_pitch, call->out_pitch,
            call->bm, call->splits);
      }
    }
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 10) {
    // Split-K reduction fused with NVSwitch Lamport `multimem.st` publish:
    // `a_ptr = part_ptr`, `out_ptr = BF16 out`, `out_scales_ptr = multicast`, `part_ptr = local`,
    // `bm = rank`, `splits = ranks`, `chunk_k = num_splits`.
    if (call->rows <= 0 || call->width != 5120 || call->out_pitch != 5120 || call->chunk_k < 1) {
      return fail(call, "block_linear_sm100: invalid shape for op=10 linear_sum_publish");
    }
    if ((call->splits != 2 && call->splits != 4 && call->splits != 8) || call->bm < 0 ||
        call->bm >= call->splits) {
      return fail(call, "block_linear_sm100: op=10 requires ranks in {2,4,8} and 0<=rank<ranks");
    }
    if (call->a_ptr == nullptr || call->out_ptr == nullptr || call->out_scales_ptr == nullptr ||
        call->part_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=10");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 15u) != 0) {
      return fail(call, "block_linear_sm100: unaligned operand pointer for op=10");
    }
    const int64_t count = call->rows * call->out_pitch;
    const int64_t count_u4 = count >> 3;
    const unsigned blocks = static_cast<unsigned>((count_u4 + 255) / 256);
    const cudaError_t err = launch_pdl(
        linear_sum_publish_sm100, dim3(blocks, 1, 1), 256, 0, stream,
        static_cast<const float*>(call->a_ptr), static_cast<__nv_bfloat16*>(call->out_ptr),
        call->out_scales_ptr, call->part_ptr, count, call->chunk_k, call->bm, call->splits);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 6) {
    // Publishing WarpSplitK (`wo_b`, `rows <= 16`, `width == 5120`, `depth == 2048`): computes
    // local BF16 `out_ptr` and stores the rows by `multimem.st` into this rank's input lane of the
    // Lamport data ring's slot `seq % 3` (`lamport_rings.cuh`). The call carries the Lamport ring
    // buffer in fields op 6 has no other use for: `out_scales_ptr` is its multicast range,
    // `part_ptr` its local state, `bm` the rank and `splits` the ranks. `rows <= 16` rows of
    // 5120 BF16 fit any rank's lane (`kBtInBytes / ranks` >= 512 KiB).
    if (call->rows > 16 || call->groups != 1 || call->width != 5120 || call->depth != 2048 ||
        call->out_pitch != 5120 || (call->a_pitch & 15) != 0 || (call->s_pitch & 3) != 0) {
      return fail(
          call, "block_linear_sm100: op=6 requires rows<=16, groups==1, width==5120, depth==2048");
    }
    if ((call->splits != 2 && call->splits != 4 && call->splits != 8) || call->bm < 0 ||
        call->bm >= call->splits) {
      return fail(call, "block_linear_sm100: op=6 requires ranks in {2,4,8} and 0<=rank<ranks");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr || call->out_scales_ptr == nullptr ||
        call->part_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=6");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_sc_ptr) & 3u) != 0) {
      return fail(call, "block_linear_sm100: unaligned operand pointer for op=6");
    }
    const cudaError_t err =
        (call->rows <= 8)
            ? launch_wsk_variant<32, 8, 512, 4, 1, false, false, false, true>(
                  state, 54, call, stream)
            : launch_wsk_variant<32, 16, 512, 4, 2, false, false, false, true>(
                  state, 55, call, stream);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 3 || call->op == 5) {
    const bool quant_out = (call->op == 5);
    if (call->rows > 16 || call->depth <= 0 || (call->depth & 255) != 0 ||
        (call->a_pitch & 15) != 0 || (call->s_pitch & 3) != 0) {
      return fail(
          call, "block_linear_sm100: op=3/5 requires rows<=16, depth%256==0, aligned pitches");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr ||
        (quant_out && call->out_scales_ptr == nullptr)) {
      return fail(call, "block_linear_sm100: null operand pointer for op=3/5");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_sc_ptr) & 3u) != 0) {
      return fail(call, "block_linear_sm100: unaligned operand pointer for op=3/5");
    }
    if (quant_out) {
      if ((call->width & 31) != 0 || (call->depth & 511) != 0 || call->groups < 1) {
        return fail(call, "block_linear_sm100: op=5 requires width%32==0 and depth%512==0");
      }
      cudaError_t err = cudaSuccess;
      if (call->depth == 512) {
        if (call->rows <= 8) {
          err = launch_wsk_variant<32, 8, 512, 1, 1, false, true, true>(state, 50, call, stream);
        } else {
          err = launch_wsk_variant<32, 16, 512, 1, 2, false, true, true>(state, 51, call, stream);
        }
      } else if (call->depth == 4096) {
        // Grouped `wo_a` (`groups=2, width=1024, depth=4096`): 2-CTA Cluster split-K=2 DSMEM
        // (`128` CTAs <= `148` SMs single wave, `4` stages = `2048` K/CTA, `0` `bar_empty` waits).
        if (call->rows <= 8) {
          err = launch_wsk_c2_quant_variant<8>(state, 66, call, stream);
        } else {
          err = launch_wsk_c2_quant_variant<16>(state, 67, call, stream);
        }
      } else {
        if (call->rows <= 8) {
          err = launch_wsk_variant<32, 8, 512, 4, 2, true, true, true>(state, 52, call, stream);
        } else {
          err = launch_wsk_variant<32, 16, 512, 4, 2, true, true, true>(state, 53, call, stream);
        }
      }
      return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
    }
    if (call->groups != 1 || (call->width & 15) != 0) {
      return fail(call, "block_linear_sm100: op=3 requires groups==1 and width%16==0");
    }
    const cudaError_t err = (call->rows <= 8)
                                ? dispatch_wsk_dense<8>(state, 26, call, stream)
                                : dispatch_wsk_dense<16>(state, 38, call, stream);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op != 0 && call->op != 1 && call->op != 2 && call->op != 4 && call->op != 9) {
    return fail(
        call,
        "block_linear_sm100: op must be 0 (BF16), 1 (MXFP8 2D), 2 (MXFP8 1D swz), 3 (WarpSplitK), "
        "4 (BF16 1D swz a_scale), 5 (grouped WarpSplitK quant), 6/8/9/10 (Lamport publish), or 7");
  }
  const bool swizzled_a_sc = (call->op == 4 || call->op == 9);
  const bool skip_split_sum = (call->op == 9);
  if (call->bm != 8 && call->bm != 16 && call->bm != 32 && call->bm != 64 && call->bm != 128) {
    return fail(call, "block_linear_sm100: bm must be 8, 16, 32, 64, or 128");
  }
  if (swizzled_a_sc && call->bm < 32) {
    return fail(call, "block_linear_sm100: op=4 (swizzled a_scale) requires bm in {32, 64, 128}");
  }
  if (call->groups < 1 || call->splits < 1 || call->chunk_k <= 0 || call->depth <= 0) {
    return fail(call, "block_linear_sm100: invalid shape or split parameters");
  }
  if ((call->splits - 1) * call->chunk_k >= call->depth) {
    return fail(call, "block_linear_sm100: empty split-K slice");
  }
  if ((call->width & 127) != 0 || (call->depth & 127) != 0 || (call->chunk_k & 127) != 0 ||
      (call->a_pitch & 127) != 0) {
    return fail(call, "block_linear_sm100: MXFP8 requires 128-aligned width, depth, chunk_k");
  }
  if (swizzled_a_sc && call->s_pitch != (call->a_pitch >> 7)) {
    return fail(call, "block_linear_sm100: op=4 requires s_pitch == a_pitch / 128 (k_sf_tiles)");
  }
  const bool quant_out = (call->op == 1 || call->op == 2);
  const bool swizzle_scales = (call->op == 2);
  if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
      call->w_sc_ptr == nullptr || call->out_ptr == nullptr ||
      (quant_out && call->out_scales_ptr == nullptr)) {
    return fail(call, "block_linear_sm100: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
      (swizzled_a_sc && (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 15u) != 0)) {
    return fail(call, "block_linear_sm100: operand pointers must be 16-byte aligned");
  }
  if (call->splits > 1 && call->part_ptr == nullptr) {
    return fail(call, "block_linear_sm100: split-K requires non-null part_ptr");
  }

  const bool is_split = call->splits > 1;
  const int64_t tiles_m = (call->rows + call->bm - 1) / call->bm;
  const int64_t total_work = call->groups * (call->width >> 7) * tiles_m * call->splits;
  const int64_t clamped_blocks =
      (call->grid_blocks > 0 && call->grid_blocks < total_work) ? call->grid_blocks : total_work;
  const unsigned grid_blocks = static_cast<unsigned>(clamped_blocks);

  CUtensorMap w_tmap{};
  if (!encode_tmap_u8_2d(
          &w_tmap, call->w_ptr, static_cast<uint64_t>(call->depth),
          static_cast<uint64_t>(call->width * call->groups), static_cast<uint64_t>(call->depth),
          128u, 128u)) {
    return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for weight");
  }
  CUtensorMap a_tmap{};
  const CUtensorMap* a_tmap_ptr = nullptr;
  if (call->bm >= 32) {
    if (!encode_tmap_u8_2d(
            &a_tmap, call->a_ptr, static_cast<uint64_t>(call->a_pitch),
            static_cast<uint64_t>(call->rows), static_cast<uint64_t>(call->a_pitch), 128u,
            static_cast<uint32_t>(call->bm))) {
      return fail(call, "block_linear_sm100: cuTensorMapEncodeTiled failed for activation");
    }
    a_tmap_ptr = &a_tmap;
  }

  cudaError_t err = cudaSuccess;
  if (swizzled_a_sc) {
    if (is_split) {
      err = dispatch_mxfp8_swizzled_bm<true>(
          state, 23, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
    } else {
      err = dispatch_mxfp8_swizzled_bm<false>(
          state, 20, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
    }
  } else if (is_split) {
    err = dispatch_mxfp8_bm<true, false, false>(
        state, 5, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
  } else if (swizzle_scales) {
    err = dispatch_mxfp8_bm<false, true, true>(
        state, 15, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
  } else if (quant_out) {
    err = dispatch_mxfp8_bm<false, true, false>(
        state, 10, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
  } else {
    err = dispatch_mxfp8_bm<false, false, false>(
        state, 0, call, w_tmap, a_tmap_ptr, grid_blocks, stream);
  }
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }

  if (is_split && !skip_split_sum) {
    const int64_t count = call->rows * call->out_pitch;
    if (quant_out) {
      const unsigned blocks = static_cast<unsigned>(((count >> 5) + 15) / 16);
      const uint32_t k_sf_u32 = static_cast<uint32_t>(call->out_pitch >> 5);
      const int k_sf_shift =
          (k_sf_u32 != 0u && (k_sf_u32 & (k_sf_u32 - 1u)) == 0u) ? __builtin_ctz(k_sf_u32) : -1;
      if (swizzle_scales) {
        err = launch_pdl(
            linear_sum_quant_sm100<true>, dim3(blocks, 1, 1), 128, 0, stream,
            static_cast<const float*>(call->part_ptr), static_cast<uint8_t*>(call->out_ptr),
            static_cast<uint8_t*>(call->out_scales_ptr), count, call->splits, call->rows, k_sf_u32,
            k_sf_shift);
      } else {
        err = launch_pdl(
            linear_sum_quant_sm100<false>, dim3(blocks, 1, 1), 128, 0, stream,
            static_cast<const float*>(call->part_ptr), static_cast<uint8_t*>(call->out_ptr),
            static_cast<uint8_t*>(call->out_scales_ptr), count, call->splits, call->rows, k_sf_u32,
            k_sf_shift);
      }
    } else {
      const unsigned blocks = static_cast<unsigned>((count + 1023) / 1024);
      err = launch_pdl(
          linear_sum_sm100, dim3(blocks, 1, 1), 256, 0, stream,
          static_cast<const float*>(call->part_ptr), static_cast<__nv_bfloat16*>(call->out_ptr),
          count, call->splits);
    }
    if (err != cudaSuccess) {
      return fail(call, cudaGetErrorString(err));
    }
  }
  return 0;
}
