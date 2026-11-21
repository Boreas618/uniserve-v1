// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a `tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale`
// dense and fused grouped MXFP8 linear cubins (`block_linear_tcgen05_sm100` +
// `linear_sum_sm100`).
//
// Design:
// - Weight `W` is the `M_mma = 128` A-operand loaded via 2D TMA (`SWIZZLE_128B`),
//   activation `A` is the `N_mma = BM` (`8, 16, 32, 64`) B-operand loaded via
//   cooperative `__ldg` (`BM <= 16`) or 2D TMA (`BM >= 32`).
// - Per-32x32 weight UE8M0 scales (`s_sfa`) are gathered on the fly in warp 4
//   with 4 `uint32_t` loads per K=128 slab — zero persistent weight scale
//   pre-packing and zero `swizzle_a_scale` launch overhead.
// - All `groups` (e.g. `wo_a`'s 8 groups) execute inside a single persistent
//   launch instead of 1 scale-swizzle + 8 serial cuBLASLt launches.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef EVOSERVE_BM
#define EVOSERVE_BM 64
#endif
#ifndef EVOSERVE_STAGES
#define EVOSERVE_STAGES 3
#endif
#ifndef EVOSERVE_SPLIT_K
#define EVOSERVE_SPLIT_K 0
#endif

#ifdef EVOSERVE_KERNEL_BLOCK_LINEAR_TCGEN05
namespace {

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

template <uint32_t BOX0, uint32_t BOX1>
__device__ __forceinline__ void build_tmap_2d(
    uint8_t* tmap_gmem,
    uint32_t* tmap_smem,
    const void* base_ptr,
    uint32_t total_rows,
    uint32_t dim0,
    uint64_t row_stride_bytes) {
  int lane = threadIdx.x & 31;
  tmap_smem[lane] = 0u;
  __syncwarp();
  uint64_t s64 = static_cast<uint64_t>(smem_u32(tmap_smem));
  if (lane == 0) {
    uint64_t gptr = reinterpret_cast<uint64_t>(base_ptr);
    uint32_t b0 = BOX0;
    uint32_t b1 = BOX1;
    uint32_t one = 1u;
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;"
                 : : "l"(s64), "l"(gptr));
    asm volatile("tensormap.replace.tile.rank.shared::cta.b1024.b32 [%0], 0x1;"
                 : : "l"(s64));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 : : "l"(s64), "r"(b0));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 : : "l"(s64), "r"(b1));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 : : "l"(s64), "r"(dim0));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 : : "l"(s64), "r"(total_rows));
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0], 0x0, %1;"
                 : : "l"(s64), "l"(row_stride_bytes));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 : : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 : : "l"(s64), "r"(one));
    asm volatile("tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%0], 0x0;"
                 : : "l"(s64));
    asm volatile("tensormap.replace.tile.interleave_layout.shared::cta.b1024.b32 [%0], 0x0;"
                 : : "l"(s64));
    asm volatile("tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%0], 0x3;"
                 : : "l"(s64));
    asm volatile("tensormap.replace.tile.fill_mode.shared::cta.b1024.b32 [%0], 0x0;"
                 : : "l"(s64));
  }
  __syncwarp();
  uint64_t gdst = reinterpret_cast<uint64_t>(tmap_gmem);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned "
      "[%0], [%1], 0x80;"
      : : "l"(gdst), "l"(s64)
      : "memory");
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 0x80;"
               : : "l"(gdst)
               : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst_smem, const void* tmap, int c0, int c1, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      : : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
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

}  // namespace

extern "C" __global__ void __launch_bounds__(192, 3) block_linear_tcgen05_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth,
    int64_t a_pitch,
    int64_t s_pitch,
    int64_t out_pitch,
    int64_t groups,
    int64_t splits,
    int64_t chunk_k) {
  static constexpr int BM = EVOSERVE_BM;
  static constexpr int STAGES = EVOSERVE_STAGES;
  static constexpr bool SPLIT_K = (EVOSERVE_SPLIT_K != 0);
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64, "BM must be 8, 16, 32, or 64");

  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = 128;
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
  __shared__ __align__(128) uint32_t s_tmap_tmp[32];
  __shared__ uint32_t s_tmem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles_per_g = static_cast<int>(width >> 7);
  const int total_n_tiles = n_tiles_per_g * static_cast<int>(groups);
  const int tiles_m = static_cast<int>((rows + BM - 1) / BM);
  const int total_work = total_n_tiles * tiles_m * static_cast<int>(splits);

  uint8_t* tmap_base = reinterpret_cast<uint8_t*>(
      (reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w_tmap_mut = tmap_base + static_cast<size_t>(blockIdx.x) * 256;
  uint8_t* a_tmap_mut = w_tmap_mut + 128;

  if (warp == 0) {
    uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 : : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    build_tmap_2d<128, 128>(
        w_tmap_mut,
        s_tmap_tmp,
        w_ptr,
        static_cast<uint32_t>(width * groups),
        static_cast<uint32_t>(depth),
        static_cast<uint64_t>(depth));
    if constexpr (BM >= 32) {
      build_tmap_2d<128, BM>(
          a_tmap_mut,
          s_tmap_tmp,
          a_ptr,
          static_cast<uint32_t>(rows),
          static_cast<uint32_t>(a_pitch),
          static_cast<uint64_t>(a_pitch));
    }
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[s]), 33);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES]), 1);
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  const uint8_t* w_tmap = w_tmap_mut;
  const uint8_t* a_tmap = a_tmap_mut;
  uint32_t full_bar[STAGES];
  uint32_t empty_bar[STAGES];
#pragma unroll
  for (int s = 0; s < STAGES; ++s) {
    full_bar[s] = smem_u32(&s_mbars[s]);
    empty_bar[s] = smem_u32(&s_mbars[STAGES + s]);
  }
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty = smem_u32(&s_mbars[2 * STAGES + 1]);
  const int ks_w = static_cast<int>(depth >> 5);

  if (warp == 4) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
      int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
      int nt_g = tmp % total_n_tiles;
      int mt = tmp / total_n_tiles;
      int g = nt_g / n_tiles_per_g;
      int n0_global = nt_g * 128;
      int m0 = mt * BM;
      int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
      int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                          : static_cast<int>(depth);
      int k_base_a = g * static_cast<int>(depth);
      int ks_base_a = g * ks_w;
      const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0_global >> 5) * ks_w;

      for (int k = k_start; k < k_end; k += 128) {
        if (slab_total >= STAGES) {
          mbar_wait(empty_bar[stage], empty_ph);
        }
        if (elect_one()) {
          uint32_t tx = W_BYTES + ((BM >= 32) ? A_BYTES : 0);
          mbar_expect_tx(full_bar[stage], tx);
          tma_load_2d_hint(
              smem_u32(s_w[stage]), w_tmap, k, n0_global, full_bar[stage], L2_EVICT_FIRST);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(
                smem_u32(s_a[stage]), a_tmap, k_base_a + k, m0, full_bar[stage], L2_EVICT_LAST);
          }
        }

        int ks = k >> 5;
        uint32_t ws0 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 0 * ks_w + ks));
        uint32_t ws1 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 1 * ks_w + ks));
        uint32_t ws2 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 2 * ks_w + ks));
        uint32_t ws3 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 3 * ks_w + ks));
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(ws0, ws1, ws2, ws3);

        if constexpr (BM <= 16) {
          uint8_t* sa = s_a[stage];
          constexpr int ITERS = (BM * 8) / 32;
#pragma unroll
          for (int it = 0; it < ITERS; ++it) {
            int idx = it * 32 + lane;
            int r = idx >> 3;
            int c16 = idx & 7;
            int tok = m0 + r;
            uint4 v = (tok < rows)
                          ? __ldg(reinterpret_cast<const uint4*>(
                                a_ptr + static_cast<int64_t>(tok) * a_pitch + k_base_a + k +
                                (c16 << 4)))
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        uint32_t as0 = (lane < BM && m0 + lane < rows)
                           ? __ldg(reinterpret_cast<const uint32_t*>(
                                 a_sc_ptr + static_cast<int64_t>(m0 + lane) * s_pitch + ks_base_a +
                                 ks))
                           : 0x7F7F7F7Fu;
        uint32_t as1 = (BM == 64 && m0 + 32 + lane < rows)
                           ? __ldg(reinterpret_cast<const uint32_t*>(
                                 a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * s_pitch +
                                 ks_base_a + ks))
                           : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(full_bar[stage]);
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
      uint32_t acc_empty_ph = 0u;
      int w_idx = 0;
      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
        int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
        int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                            : static_cast<int>(depth);
        int n_slabs = (k_end - k_start) >> 7;
        if (w_idx > 0) {
          mbar_wait(acc_empty, acc_empty_ph);
          acc_empty_ph ^= 1u;
        }
        for (int si = 0; si < n_slabs; ++si) {
          mbar_wait(full_bar[stage], full_ph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          uint32_t t_sfa = tmem + ACC_COLS + static_cast<uint32_t>(stage * 8);
          uint32_t t_sfb = t_sfa + 4u;
          tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
          tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
          uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
          uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
          int acc = (si > 0) ? 1 : 0;
          tcgen05_mma_mxf8(tmem, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
          tcgen05_mma_mxf8(tmem, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf8(tmem, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf8(tmem, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
          tcgen05_commit(empty_bar[stage]);
          if (++stage == STAGES) {
            stage = 0;
            full_ph ^= 1u;
          }
        }
        tcgen05_commit(acc_full);
        ++w_idx;
      }
    }
  } else {
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    uint32_t acc_full_ph = 0u;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
      int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
      int nt_g = tmp % total_n_tiles;
      int mt = tmp / total_n_tiles;
      int m0 = mt * BM;
      int m_lim = min(BM, static_cast<int>(rows) - m0);
      int n_global = nt_g * 128 + warp * 32 + lane;
      mbar_wait(acc_full, acc_full_ph);
      acc_full_ph ^= 1u;
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      uint32_t td = tmem + my_row_tmem;
      if constexpr (BM == 8) {
        float v[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
              "=f"(v[7])
            : "r"(td));
        if constexpr (SPLIT_K) {
          float* pb = part_ptr + (static_cast<int64_t>(sp) * rows + m0) * out_pitch + n_global;
          for (int m = 0; m < m_lim; ++m) {
            pb[static_cast<int64_t>(m) * out_pitch] = v[m];
          }
        } else {
          __nv_bfloat16* ob = out_ptr + static_cast<int64_t>(m0) * out_pitch + n_global;
          for (int m = 0; m < m_lim; ++m) {
            ob[static_cast<int64_t>(m) * out_pitch] = __float2bfloat16(v[m]);
          }
        }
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
        if constexpr (SPLIT_K) {
          float* pb = part_ptr + (static_cast<int64_t>(sp) * rows + m0) * out_pitch + n_global;
          for (int m = 0; m < m_lim; ++m) {
            pb[static_cast<int64_t>(m) * out_pitch] = v[m];
          }
        } else {
          __nv_bfloat16* ob = out_ptr + static_cast<int64_t>(m0) * out_pitch + n_global;
          for (int m = 0; m < m_lim; ++m) {
            ob[static_cast<int64_t>(m) * out_pitch] = __float2bfloat16(v[m]);
          }
        }
      } else {
        for (int mc = 0; mc < BM; mc += 32) {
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
          int cur_lim = min(32, m_lim - mc);
          if constexpr (SPLIT_K) {
            float* pb =
                part_ptr + (static_cast<int64_t>(sp) * rows + m0 + mc) * out_pitch + n_global;
            for (int m = 0; m < cur_lim; ++m) {
              pb[static_cast<int64_t>(m) * out_pitch] = v[m];
            }
          } else {
            __nv_bfloat16* ob =
                out_ptr + static_cast<int64_t>(m0 + mc) * out_pitch + n_global;
            for (int m = 0; m < cur_lim; ++m) {
              ob[static_cast<int64_t>(m) * out_pitch] = __float2bfloat16(v[m]);
            }
          }
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(acc_empty);
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 : : "r"(tmem), "n"(TMEM_COLS));
  }
}
#endif

#ifdef EVOSERVE_KERNEL_LINEAR_SUM
extern "C" __global__ void __launch_bounds__(256) linear_sum_sm100(
    const float* __restrict__ part_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t count,
    int64_t splits) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
  if (idx >= count) {
    return;
  }
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < static_cast<int>(splits); ++s) {
    float4 p =
        __ldg(reinterpret_cast<const float4*>(part_ptr + static_cast<int64_t>(s) * count + idx));
    acc.x += p.x;
    acc.y += p.y;
    acc.z += p.z;
    acc.w += p.w;
  }
  __nv_bfloat162 o[2] = {
      __floats2bfloat162_rn(acc.x, acc.y),
      __floats2bfloat162_rn(acc.z, acc.w),
  };
  *reinterpret_cast<uint2*>(out_ptr + idx) = *reinterpret_cast<const uint2*>(o);
}
#endif

#ifdef EVOSERVE_KERNEL_LINEAR_SUM_QUANT
// Fused split-K FP32 partial reduction + BF16 rounding + per-32 MXFP8 E4M3/UE8M0 quantization
// (bit-exact with `linear_sum_sm100 -> BF16 -> quantize`, eliminating 43 standalone `quantize`
// launches and the `[M, 2048]` BF16 buffer between `wo_a` and `wo_b`).
extern "C" __global__ void __launch_bounds__(256) linear_sum_quant_sm100(
    const float* __restrict__ part_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t count,
    int64_t splits) {
  int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int64_t n_blks = count >> 5;
  if (blk >= n_blks) {
    return;
  }
  int64_t idx = (blk << 5) + lane;
  float acc = 0.0f;
  for (int s = 0; s < static_cast<int>(splits); ++s) {
    acc += __ldg(part_ptr + static_cast<int64_t>(s) * count + idx);
  }
  float val = __bfloat162float(__float2bfloat16(acc));
  float amax = fmaxf(fabsf(val), 1e-4f);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
  }
  uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint8_t ec = static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
  float inv_s = 1.0f / __uint_as_float(static_cast<uint32_t>(ec) << 23);
  uint16_t pk;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pk) : "f"(val * inv_s));
  out_codes_ptr[idx] = static_cast<uint8_t>(pk & 0xFFu);
  if (lane == 0) {
    out_scales_ptr[blk] = ec;
  }
}
#endif
