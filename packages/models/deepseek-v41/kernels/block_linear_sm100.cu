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
// - `mxfp8_stream_linear_sm100` (`op=3`): zero-TMEM single-launch PDL streaming warp-MMA
//   (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) for small-batch dense projections
//   (`rows <= 8`, `groups == 1`, BF16 output), saturating HBM3e weight bandwidth without TMEM
//   alloc/dealloc or split-K launch overhead.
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

typedef struct evoserve_block_linear_call {
  const void* a_ptr;
  const void* a_sc_ptr;
  const void* w_ptr;
  const void* w_sc_ptr;
  void* out_ptr;
  void* out_scales_ptr;
  float* part_ptr;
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
static constexpr int kNumKernelSlots = 26;
static constexpr int64_t kMaxStreamTiles = 1024;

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

// ---------------------------------------------------------------------------
// Shared device helpers (used across both reduction and tcgen05 kernels)
// ---------------------------------------------------------------------------

// Coherent non-`.nc` global load for upstream-produced buffers so `ptxas` never emits
// `LDG.E.CONSTANT` or hoists loads above `griddepcontrol.wait`.
__device__ __forceinline__ float4 ld_global_f4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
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

// Writes one UE8M0 scale byte into NVIDIA 128x4 VEC32_UE8M0 pre-swizzled layout and fills any
// trailing column (`k_sf..k_sf_pad`) and row (`rows..m_pad`) padding entries with `127u` (`1.0`).
// Disjoint boundary ownership guarantees every padded slot is written exactly once with 0 races.
__device__ __forceinline__ void store_swizzled_scale(
    uint8_t* __restrict__ out_scales_ptr,
    int r,
    int c,
    int rows,
    int k_sf,
    uint8_t ec) {
  const int k_sf_tiles = (k_sf + 3) >> 2;
  const int k_sf_pad = k_sf_tiles << 2;
  const int m_pad = (rows + 127) & ~127;
  out_scales_ptr[bl_sf_swizzle_idx(r, c, k_sf_tiles)] = ec;
  if (c == k_sf - 1) {
    for (int pc = k_sf; pc < k_sf_pad; ++pc) {
      out_scales_ptr[bl_sf_swizzle_idx(r, pc, k_sf_tiles)] = 127u;
    }
  }
  if (r == rows - 1) {
    for (int pr = rows; pr < m_pad; ++pr) {
      out_scales_ptr[bl_sf_swizzle_idx(pr, c, k_sf_tiles)] = 127u;
      if (c == k_sf - 1) {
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

// Warms L2 with one 2-D box of a static weight tensor map without writing SMEM or mbarriers.
__device__ __forceinline__ void tma_prefetch_2d(
    const CUtensorMap* tmap, int c0, int c1, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;"
      : : "l"(tmap), "r"(c0), "r"(c1), "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint16_t ld_global_u16(const void* ptr) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
  return v;
}

// Non-allocating L1 read-only load strictly for immutable static weights in streaming warp-MMA.
__device__ __forceinline__ uint4 stream_ldg_nc_noalloc_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// Exact FP32 product of two OCP UE8M0 block scales `2^(w_exp - 127) * 2^(a_exp - 127)`, including
// FP32 subnormals down to `2^-149`.
__device__ __forceinline__ float stream_e8m0_pair_scale(uint8_t w_exp, uint8_t a_exp) {
  const int e = static_cast<int>(w_exp) + static_cast<int>(a_exp) - 127;
  uint32_t bits = 0u;
  if (e > 0 && e < 255) {
    bits = static_cast<uint32_t>(e) << 23;
  } else if (e <= 0 && e > -23) {
    bits = 1u << (22 + e);
  }
  return __uint_as_float(bits);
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
  out_codes_ptr[row * out_pitch + n_global] = static_cast<uint8_t>(pk & 0xFFu);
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
template <int CHUNK, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES>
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
    int lane) {
  if constexpr (SPLIT_K) {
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
  } else {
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

template <int BM, bool SPLIT_K, bool QUANT_OUT, bool SWIZZLE_SCALES, bool SWIZZLED_A_SC = false>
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
    int64_t chunk_k) {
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

  // Prologue strictly BEFORE `griddepcontrol.wait`: initialize mbarriers, fire cycle-1 L2
  // prefetches on the host-encoded static weight tensor map, and preload slab-0 static weight
  // scales in Warp 6 while upstream kernels drain.
  uint32_t ws0_pre = 0x7F7F7F7Fu;
  uint32_t ws1_pre = 0x7F7F7F7Fu;
  uint32_t ws2_pre = 0x7F7F7F7Fu;
  uint32_t ws3_pre = 0x7F7F7F7Fu;
  if (warp == 0) {
    if (blockIdx.x < static_cast<unsigned>(total_work) && elect_one()) {
      const int work0 = static_cast<int>(blockIdx.x);
      const int sp0 = SPLIT_K ? (work0 % static_cast<int>(splits)) : 0;
      const int tmp0 = SPLIT_K ? (work0 / static_cast<int>(splits)) : work0;
      const int nt_g0 = tmp0 / tiles_m;
      const int n0_g0 = nt_g0 * 128;
      const int k_start0 = SPLIT_K ? (sp0 * static_cast<int>(chunk_k)) : 0;
      const int k_end0 = SPLIT_K ? min(k_start0 + static_cast<int>(chunk_k), static_cast<int>(depth))
                                 : static_cast<int>(depth);
      if (k_start0 < k_end0) {
        tma_prefetch_2d(w_tmap, k_start0, n0_g0, pf_policy);
        if (k_start0 + 128 < k_end0) {
          tma_prefetch_2d(w_tmap, k_start0 + 128, n0_g0, pf_policy);
        }
      }
    }
  } else if (tid == 32) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      // 1 tx-arrive from Warp 4 TMA + 32 lane arrives from Warp 6 scale/activation loader.
      mbar_init(smem_u32(&s_mbars[s]), 33);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
#pragma unroll
    for (int b = 0; b < ACC_BUFS; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + ACC_BUFS + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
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
  }

  // Resolve stream dependency before allocating TMEM or reading upstream activations.
  asm volatile("griddepcontrol.wait;" : : : "memory");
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
  // Keep concurrent M-tile weights warm in L2 without evicting `L2_EVICT_LAST` activations;
  // stream single-M-tile weights with `L2_EVICT_FIRST`.
  const uint64_t w_hint = (tiles_m > 1) ? pf_policy : L2_EVICT_FIRST;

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
          mbar_expect_tx(full_bar, tx);
          tma_load_2d_hint(smem_u32(s_w[stage]), w_tmap, k, n0_global, full_bar, w_hint);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(
                smem_u32(s_a[stage]), a_tmap, k_base_a + k, m0, full_bar, L2_EVICT_LAST);
          }
          if (++stage == STAGES) {
            stage = 0;
            empty_ph ^= 1u;
          }
          ++slab_total;
        }
      }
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
        store_mxfp8_chunk<8, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES>(
            v, m_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0, out_pitch,
            n_global, lane);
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
        store_mxfp8_chunk<16, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES>(
            v, m_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0, out_pitch,
            n_global, lane);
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
          store_mxfp8_chunk<32, SPLIT_K, QUANT_OUT, SWIZZLE_SCALES>(
              v, cur_lim, out_ptr, part_ptr, out_codes_ptr, out_scales_ptr, sp, rows, m0 + mc,
              out_pitch, n_global, lane);
        }
      }

      asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(acc_empty_base + acc_buf * 8u);
      }
      ++w_idx;
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 : : "r"(tmem), "n"(TMEM_COLS));
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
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

// ---------------------------------------------------------------------------
// 2. Vectorized PDL split-K reductions (4-way batched coherent loads, 0 64b div)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) linear_sum_sm100(
    const float* __restrict__ part_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t count,
    int64_t splits) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
  asm volatile("griddepcontrol.wait;" : : : "memory");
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
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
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
  asm volatile("griddepcontrol.wait;" : : : "memory");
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
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// 3. Zero-TMEM single-launch streaming warp-MMA MXFP8 linear (`op=3`, rows<=8)
// ---------------------------------------------------------------------------

template <int K_WARPS, int UNROLL_K2, bool SPLIT_K>
__global__ void __launch_bounds__(K_WARPS * 32) mxfp8_stream_linear_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint32_t* __restrict__ tile_cnt_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t split_k) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static constexpr int THREADS = K_WARPS * 32;
  static constexpr int TILE_ELEMS = 8 * 16;

  const int tid = threadIdx.x;
  const int k_warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int n_base = static_cast<int>(blockIdx.x) * 16;
  const int M = static_cast<int>(rows);
  const int N = static_cast<int>(width);
  const int K = static_cast<int>(depth);

  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (n_base >= N) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const int k_sf_total = K >> 5;
  const int k2_total = k_sf_total >> 1;
  int sp_start = 0;
  int sp_end = k2_total;
  int sp = 0;
  int nsp = 1;
  if constexpr (SPLIT_K) {
    sp = static_cast<int>(blockIdx.z);
    nsp = static_cast<int>(split_k);
    const int k2_per_sp = (k2_total + nsp - 1) / nsp;
    sp_start = sp * k2_per_sp;
    sp_end = min(sp_start + k2_per_sp, k2_total);
  } else {
    (void)part_ptr;
    (void)tile_cnt_ptr;
    (void)split_k;
    (void)sp;
    (void)nsp;
  }

  const uint8_t* w_row0 = w_ptr + static_cast<size_t>(n_base + gid) * K;
  const uint8_t* w_row1 = w_ptr + static_cast<size_t>(n_base + gid + 8) * K;
  const uint8_t* wsf_ptr = w_sc_ptr + static_cast<size_t>(n_base >> 5) * k_sf_total;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  auto transpose4 = [&](uint4 v, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    const uint32_t a = v.x;
    const uint32_t b = v.y;
    const uint32_t c = v.z;
    const uint32_t d = v.w;
    const uint32_t r1_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? a : b, 1);
    const uint32_t r1_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? c : d, 1);
    const uint32_t p0 = (tid4 & 1) ? r1_0 : a;
    const uint32_t p1 = (tid4 & 1) ? b : r1_0;
    const uint32_t p2 = (tid4 & 1) ? r1_1 : c;
    const uint32_t p3 = (tid4 & 1) ? d : r1_1;
    const uint32_t r2_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p0 : p2, 2);
    const uint32_t r2_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p1 : p3, 2);
    o0 = (tid4 & 2) ? r2_0 : p0;
    o1 = (tid4 & 2) ? r2_1 : p1;
    o2 = (tid4 & 2) ? p2 : r2_0;
    o3 = (tid4 & 2) ? p3 : r2_1;
  };

  auto accum_k2 = [&](int kk, uint4 r0_raw, uint4 r1_raw, uint16_t wsf2) {
    const int kb0 = kk * 2;
    uint32_t r0s0, r0s1, r0s2, r0s3, r1s0, r1s1, r1s2, r1s3;
    transpose4(r0_raw, r0s0, r0s1, r0s2, r0s3);
    transpose4(r1_raw, r1s0, r1s1, r1s2, r1s3);

    // Coherent non-`.nc` loads for upstream-produced dynamic activations and activation scales.
    uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
    if (gid < M) {
      const uint32_t* ap = reinterpret_cast<const uint32_t*>(
          a_ptr + static_cast<size_t>(gid) * a_pitch + static_cast<size_t>(kk) * 64);
      b0_0 = ld_global_u32(ap + tid4);
      b1_0 = ld_global_u32(ap + 4 + tid4);
      b0_1 = ld_global_u32(ap + 8 + tid4);
      b1_1 = ld_global_u32(ap + 12 + tid4);
    }
    const int m0 = tid4 * 2;
    const int m1 = m0 + 1;
    const uint16_t am0 = (m0 < M)
                             ? ld_global_u16(a_sc_ptr + static_cast<size_t>(m0) * s_pitch + kb0)
                             : 0u;
    const uint16_t am1 = (m1 < M)
                             ? ld_global_u16(a_sc_ptr + static_cast<size_t>(m1) * s_pitch + kb0)
                             : 0u;

    {
      float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(z0), "+f"(z1), "+f"(z2), "+f"(z3)
          : "r"(r0s0), "r"(r1s0), "r"(r0s1), "r"(r1s1), "r"(b0_0), "r"(b1_0));
      const float s0 = stream_e8m0_pair_scale(
          static_cast<uint8_t>(wsf2 & 0xFFu), static_cast<uint8_t>(am0 & 0xFFu));
      const float s1 = stream_e8m0_pair_scale(
          static_cast<uint8_t>(wsf2 & 0xFFu), static_cast<uint8_t>(am1 & 0xFFu));
      acc0 = fmaf(z0, s0, acc0);
      acc1 = fmaf(z1, s1, acc1);
      acc2 = fmaf(z2, s0, acc2);
      acc3 = fmaf(z3, s1, acc3);
    }
    {
      float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(z0), "+f"(z1), "+f"(z2), "+f"(z3)
          : "r"(r0s2), "r"(r1s2), "r"(r0s3), "r"(r1s3), "r"(b0_1), "r"(b1_1));
      const float s0 = stream_e8m0_pair_scale(
          static_cast<uint8_t>(wsf2 >> 8), static_cast<uint8_t>(am0 >> 8));
      const float s1 = stream_e8m0_pair_scale(
          static_cast<uint8_t>(wsf2 >> 8), static_cast<uint8_t>(am1 >> 8));
      acc0 = fmaf(z0, s0, acc0);
      acc1 = fmaf(z1, s1, acc1);
      acc2 = fmaf(z2, s0, acc2);
      acc3 = fmaf(z3, s1, acc3);
    }
  };

  int k2 = sp_start + k_warp;
  for (; k2 + (UNROLL_K2 - 1) * K_WARPS < sp_end; k2 += UNROLL_K2 * K_WARPS) {
    uint4 r0_raw[UNROLL_K2];
    uint4 r1_raw[UNROLL_K2];
    uint16_t wsf2[UNROLL_K2];
#pragma unroll
    for (int u = 0; u < UNROLL_K2; ++u) {
      const int kk = k2 + u * K_WARPS;
      const size_t bo = static_cast<size_t>(kk) * 64 + static_cast<size_t>(tid4) * 16;
      r0_raw[u] = stream_ldg_nc_noalloc_u4(w_row0 + bo);
      r1_raw[u] = stream_ldg_nc_noalloc_u4(w_row1 + bo);
      wsf2[u] = __ldg(reinterpret_cast<const uint16_t*>(wsf_ptr + kk * 2));
    }
#pragma unroll
    for (int u = 0; u < UNROLL_K2; ++u) {
      accum_k2(k2 + u * K_WARPS, r0_raw[u], r1_raw[u], wsf2[u]);
    }
  }
  for (; k2 < sp_end; k2 += K_WARPS) {
    const size_t bo = static_cast<size_t>(k2) * 64 + static_cast<size_t>(tid4) * 16;
    const uint4 r0_raw = stream_ldg_nc_noalloc_u4(w_row0 + bo);
    const uint4 r1_raw = stream_ldg_nc_noalloc_u4(w_row1 + bo);
    const uint16_t wsf2 = __ldg(reinterpret_cast<const uint16_t*>(wsf_ptr + k2 * 2));
    accum_k2(k2, r0_raw, r1_raw, wsf2);
  }

  __shared__ float sRed[K_WARPS][8][17];
  const int mc0 = tid4 * 2;
  const int mc1 = mc0 + 1;
  sRed[k_warp][mc0][gid] = acc0;
  sRed[k_warp][mc1][gid] = acc1;
  sRed[k_warp][mc0][gid + 8] = acc2;
  sRed[k_warp][mc1][gid + 8] = acc3;
  __syncthreads();

  if constexpr (!SPLIT_K) {
    for (int idx = tid; idx < TILE_ELEMS; idx += THREADS) {
      const int mr = idx >> 4;
      const int nr = idx & 15;
      if (mr < M && n_base + nr < N) {
        float s = 0.0f;
#pragma unroll
        for (int kw = 0; kw < K_WARPS; ++kw) {
          s += sRed[kw][mr][nr];
        }
        out_ptr[static_cast<size_t>(mr) * out_pitch + n_base + nr] = __float2bfloat16(s);
      }
    }
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  } else {
    const int tile_id = static_cast<int>(blockIdx.x);
    float* tile_p = part_ptr + static_cast<size_t>(tile_id) * nsp * TILE_ELEMS;
    float* my_p = tile_p + static_cast<size_t>(sp) * TILE_ELEMS;
    for (int idx = tid; idx < TILE_ELEMS; idx += THREADS) {
      const int mr = idx >> 4;
      const int nr = idx & 15;
      float s = 0.0f;
#pragma unroll
      for (int kw = 0; kw < K_WARPS; ++kw) {
        s += sRed[kw][mr][nr];
      }
      asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" : : "l"(my_p + idx), "f"(s) : "memory");
    }
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" : : : "memory");
      uint32_t prev;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(prev)
                   : "l"(tile_cnt_ptr + tile_id)
                   : "memory");
      is_last = (prev + 1u == static_cast<uint32_t>(nsp)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
      return;
    }
    asm volatile("fence.acq_rel.gpu;" : : : "memory");

    for (int idx = tid; idx < TILE_ELEMS; idx += THREADS) {
      const int mr = idx >> 4;
      const int nr = idx & 15;
      if (mr < M && n_base + nr < N) {
        float s = 0.0f;
        for (int k = 0; k < nsp; ++k) {
          float pv;
          asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];"
                       : "=f"(pv)
                       : "l"(tile_p + static_cast<size_t>(k) * TILE_ELEMS + idx));
          s += pv;
        }
        out_ptr[static_cast<size_t>(mr) * out_pitch + n_base + nr] = __float2bfloat16(s);
      }
    }
    __syncthreads();
    if (tid == 0) {
      asm volatile("st.relaxed.gpu.global.u32 [%0], 0;"
                   : : "l"(tile_cnt_ptr + tile_id)
                   : "memory");
      asm volatile("fence.acq_rel.gpu;" : : : "memory");
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    }
  }
#else
  (void)a_ptr;
  (void)a_sc_ptr;
  (void)w_ptr;
  (void)w_sc_ptr;
  (void)out_ptr;
  (void)part_ptr;
  (void)tile_cnt_ptr;
  (void)rows;
  (void)width;
  (void)depth;
  (void)a_pitch;
  (void)s_pitch;
  (void)out_pitch;
  (void)split_k;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 4. Host tensor map encoding, cached dynamic SMEM, and PDL launcher
// ---------------------------------------------------------------------------

struct DeviceState {
  std::mutex init_mu;
  std::atomic<bool> smem_ready[kNumKernelSlots];
  std::atomic<uint32_t*> tile_cnt{nullptr};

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

// Allocates and zeroes the single per-device 4 KiB self-resetting split-K arrival counter buffer
// (`kMaxStreamTiles * 4 B`) once outside CUDA graph capture.
uint32_t* ensure_tile_cnt(DeviceState& state) {
  uint32_t* existing = state.tile_cnt.load(std::memory_order_acquire);
  if (existing != nullptr) {
    return existing;
  }
  std::lock_guard<std::mutex> lock(state.init_mu);
  existing = state.tile_cnt.load(std::memory_order_relaxed);
  if (existing != nullptr) {
    return existing;
  }

  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);

  uint32_t* ptr = nullptr;
  cudaStream_t init_stream = nullptr;
  const size_t bytes = static_cast<size_t>(kMaxStreamTiles) * sizeof(uint32_t);
  cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), bytes);
  if (err == cudaSuccess) {
    err = cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking);
  }
  if (err == cudaSuccess) {
    err = cudaMemsetAsync(ptr, 0, bytes, init_stream);
  }
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(init_stream);
  }
  if (init_stream != nullptr) {
    cudaStreamDestroy(init_stream);
  }
  if (err != cudaSuccess) {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    (void)cudaGetLastError();
  } else {
    state.tile_cnt.store(ptr, std::memory_order_release);
  }

  if (swapped) {
    cudaThreadExchangeStreamCaptureMode(&mode);
  }
  return ptr;
}

template <typename KernelFn>
cudaError_t ensure_smem(DeviceState& state, int kid, KernelFn kernel, size_t smem) {
  if (smem <= 40u * 1024u) {
    return cudaSuccess;
  }
  if (state.smem_ready[kid].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(state.init_mu);
  if (state.smem_ready[kid].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  const cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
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
        call->part_ptr,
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
        call->part_ptr,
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

  if (call->op == 3) {
    if (call->groups != 1 || call->rows > 8 || call->depth <= 0 || call->splits < 1 ||
        call->splits > 16) {
      return fail(call, "block_linear_sm100: op=3 requires groups=1, rows<=8, splits in 1..16");
    }
    if ((call->width & 31) != 0 || (call->depth & 63) != 0 || (call->a_pitch & 15) != 0 ||
        (call->s_pitch & 1) != 0) {
      return fail(call, "block_linear_sm100: op=3 requires aligned width/depth/a_pitch/s_pitch");
    }
    if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
        call->w_sc_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "block_linear_sm100: null operand pointer for op=3");
    }
    if ((reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->a_sc_ptr) & 1u) != 0 ||
        (reinterpret_cast<uintptr_t>(call->w_sc_ptr) & 1u) != 0) {
      return fail(call, "block_linear_sm100: unaligned operand pointer for op=3");
    }
    const int64_t n_tiles = call->width >> 4;
    if (call->splits == 1) {
      const cudaError_t err = launch_pdl(
          mxfp8_stream_linear_sm100<4, 4, false>,
          dim3(static_cast<unsigned>(n_tiles), 1, 1), 128, 0, stream,
          static_cast<const uint8_t*>(call->a_ptr), static_cast<const uint8_t*>(call->a_sc_ptr),
          static_cast<const uint8_t*>(call->w_ptr), static_cast<const uint8_t*>(call->w_sc_ptr),
          static_cast<__nv_bfloat16*>(call->out_ptr), static_cast<float*>(nullptr),
          static_cast<uint32_t*>(nullptr), call->rows, call->width, call->depth, call->a_pitch,
          call->s_pitch, call->out_pitch, static_cast<int64_t>(1));
      return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
    }
    if (call->part_ptr == nullptr || n_tiles > kMaxStreamTiles) {
      return fail(call, "block_linear_sm100: op=3 split-K requires valid part_ptr and n_tiles<=1024");
    }
    uint32_t* tile_cnt = ensure_tile_cnt(state);
    if (tile_cnt == nullptr) {
      return fail(call, "block_linear_sm100: failed to allocate 4 KiB split-K tile_cnt buffer");
    }
    const cudaError_t err = launch_pdl(
        mxfp8_stream_linear_sm100<2, 4, true>,
        dim3(static_cast<unsigned>(n_tiles), 1, static_cast<unsigned>(call->splits)), 64, 0,
        stream, static_cast<const uint8_t*>(call->a_ptr),
        static_cast<const uint8_t*>(call->a_sc_ptr), static_cast<const uint8_t*>(call->w_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr), static_cast<__nv_bfloat16*>(call->out_ptr),
        call->part_ptr, tile_cnt, call->rows, call->width, call->depth, call->a_pitch,
        call->s_pitch, call->out_pitch, call->splits);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op != 0 && call->op != 1 && call->op != 2 && call->op != 4) {
    return fail(
        call,
        "block_linear_sm100: op must be 0 (BF16), 1 (MXFP8 2D), 2 (MXFP8 1D swz), 3 (stream), or "
        "4 (BF16 1D swz a_scale)");
  }
  const bool swizzled_a_sc = (call->op == 4);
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

  if (is_split) {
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
