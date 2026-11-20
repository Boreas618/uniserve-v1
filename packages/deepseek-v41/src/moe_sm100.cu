// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX MXFP4 MoE and fused
// MXFP8 shared-expert + combine kernels for DeepSeek-V4.1-Flash (compiled to
// standalone zero-scratch, zero-spill cubins via `uniserve_compile.cuda.cubin`).
//
// Architecture (TP4 Intermediate-Sharded MoE, `E=384/128, I=576, H=5120`):
//   - `align_and_pack_sm100`: fused 1-CTA route aligner + self-initializing
//     one-time UE8M0 scale packer (`state[0] == 0` packs once on first call,
//     then skips on a cached scalar read in ~2 ns — eliminates all 43
//     `ensure_packed_expert_scales` kernel launches per step). Packs `up_gate`
//     into `[held, 2*(I/128) + has_half, H/128, 512]` (stacking the trailing
//     64-row gate + 64-row up slices into one 128-row tile) and `down` into
//     `[held, H/128, ceil(I/128), 512]` (padding K-tail scales with 0x7F).
//   - `expert_up_direct_sm100` / `expert_up_direct_sk_sm100` /
//     `expert_up_sk_reduce_sm100`: 7-warp direct-A-load persistent `tcgen05`
//     UP + SwiGLU + per-32 E4M3 quantization (zero `gather_a`, SPLIT_K=2 at
//     BS=1, SPLIT_K=1 at BS=8..32), supporting `I % 64 == 0` via stacked
//     `BOX1=64` 2D-TMA for the trailing half tile.
//   - `gather_a_sm100` + `expert_up_sm100`: 6-warp ALL-TMA persistent `tcgen05`
//     UP + SwiGLU + quant for BS >= 64 and prefill (`BLOCK_M=16/32`).
//   - `expert_dn_sm100`: 6-warp ALL-TMA `N=256` persistent `tcgen05` DOWN
//     consuming `I=576` (`K=512+64`) natively with hardware `16U4_ALIGN16B`
//     2D-TMA (`global_dim[0] = ceil(K/128)*128`, `global_dim[1] = rows - tail`)
//     plus a race-free dedicated-mbarrier boundary guard on the single final
//     row of the weight tensor (zero OOB reads, zero software unpack).
//   - `shared_up_sk_sm100` / `shared_swiglu_quant_reduce_sm100` /
//     `shared_up_swiglu_quant_sm100`: fused MXFP8 shared-expert up/gate GEMM +
//     bounded SwiGLU + per-32 E4M3 quantization (Split-K for M <= 512).
//   - `shared_down_combine_sm100`: double-buffered TMEM `tcgen05` MXFP8
//     shared-expert down GEMM fused with top-K routed product accumulation in
//     FP32 -> BF16 output (eliminates standalone `Combine` launch).
//
// Zero `global_scratch` and zero local stack/spills (`LOCAL: 0`): all mbarrier
// rings use scalar SMEM base + `stage * 8` addressing, and each persistent CTA
// builds its TMA tensor maps once at entry in caller-provided scratch.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
      : "=r"(addr)
      : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile(
      "{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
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
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
      :
      : "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      :
      : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void tma_load_1d_hint(
    uint32_t dst_smem, const void* src_gmem, uint32_t bytes, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      :
      : "r"(dst_smem), "l"(src_gmem), "r"(bytes), "r"(mbar_smem), "l"(hint)
      : "memory");
}

template <uint32_t ELEM_TYPE, uint32_t BOX0, uint32_t BOX1>
__device__ __forceinline__ void init_tensormap_2d(
    uint8_t* tmap_gmem,
    uint32_t* tmap_smem,
    const void* base_ptr,
    uint32_t total_rows,
    uint32_t dim0,
    uint64_t row_stride_bytes) {
  const int lane = threadIdx.x & 31;
  tmap_smem[lane] = 0u;
  __syncwarp();
  uint64_t smem64 = static_cast<uint64_t>(smem_u32(tmap_smem));
  if (lane == 0) {
    uint64_t gptr = reinterpret_cast<uint64_t>(base_ptr);
    uint32_t b0 = BOX0;
    uint32_t b1 = BOX1;
    uint32_t one = 1u;
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;"
                 :
                 : "l"(smem64), "l"(gptr));
    asm volatile("tensormap.replace.tile.rank.shared::cta.b1024.b32 [%0], 0x1;"
                 :
                 : "l"(smem64));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(smem64), "r"(b0));
    asm volatile("tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(smem64), "r"(b1));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(smem64), "r"(dim0));
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(smem64), "r"(total_rows));
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0], 0x0, %1;"
                 :
                 : "l"(smem64), "l"(row_stride_bytes));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x0, %1;"
                 :
                 : "l"(smem64), "r"(one));
    asm volatile("tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%0], 0x1, %1;"
                 :
                 : "l"(smem64), "r"(one));
    asm volatile("tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%0], %1;"
                 :
                 : "l"(smem64), "n"(ELEM_TYPE));
    asm volatile("tensormap.replace.tile.interleave_layout.shared::cta.b1024.b32 [%0], 0x0;"
                 :
                 : "l"(smem64));
    asm volatile("tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%0], 0x3;"
                 :
                 : "l"(smem64));
    asm volatile("tensormap.replace.tile.fill_mode.shared::cta.b1024.b32 [%0], 0x0;"
                 :
                 : "l"(smem64));
  }
  __syncwarp();
  uint64_t gdst = reinterpret_cast<uint64_t>(tmap_gmem);
  asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned "
      "[%0], [%1], 0x80;"
      :
      : "l"(gdst), "l"(smem64)
      : "memory");
  asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 0x80;"
               :
               : "l"(gdst)
               : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst_smem, const void* tmap, int c0, int c1, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
}

__device__ __forceinline__ uint64_t make_smem_desc_sw128(uint32_t smem_addr) {
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ uint64_t make_sf_smem_desc(uint32_t smem_addr) {
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | (1ULL << 46) | (1ULL << 16) |
         (8ULL << 32);
}

__device__ __forceinline__ void tcgen05_cp_sf(uint32_t tmem_col, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               :
               : "r"(tmem_col), "l"(smem_desc));
}

__device__ __forceinline__ void tcgen05_mma_mxf4_f8(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %6, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
      "[%0], %1, %2, %3, [%4], [%5], p; }"
      :
      : "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(acc));
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_smem) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
      :
      : "r"(mbar_smem));
}

__device__ __forceinline__ float silu_fast(float g) {
  float t = (-g) * __uint_as_float(0x3FB8AA3Bu);
  float e, s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  float denom = e + 1.0f;
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(denom));
  return s;
}

__device__ __forceinline__ uint8_t pow2_ceil_exp(float x) {
  uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}

template <int TOP, int BLOCK_M>
__device__ __forceinline__ void align_body(
    uint8_t* smem_scratch,
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t routes,
    int64_t capacity,
    int64_t block_count,
    int64_t first,
    int64_t held) {
  int32_t* s_cnt = reinterpret_cast<int32_t*>(smem_scratch);
  int32_t* s_end = s_cnt + 512;
  int32_t* s_cur = s_end + 512;
  int32_t* s_wsum = s_cur + 512;
  int32_t* s_total_padded = s_wsum + 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < held; e += 256) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int at = tid; at < routes; at += 256) {
    int tok = at / TOP;
    int r = at % TOP;
    int local = routes_ptr[static_cast<int64_t>(tok) * (2 * TOP) + r] - static_cast<int>(first);
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      atomicAdd(&s_cnt[local], 1);
    }
  }
  __syncthreads();

  const int n_warps = static_cast<int>((held + 31) >> 5);
  for (int base = 0; base < held; base += 256) {
    int e = base + tid;
    int c = (e < held) ? s_cnt[e] : 0;
    if (e < held) {
      out_ptr[e] = c;
    }
    int padded = ((c + BLOCK_M - 1) / BLOCK_M) * BLOCK_M;
    int v = padded;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int u = __shfl_up_sync(0xFFFFFFFFu, v, d);
      if (lane >= d) v += u;
    }
    if (e < held) {
      s_end[e] = v;
      s_cur[e] = v - padded;
    }
    int w_idx = (base >> 5) + warp;
    if (lane == 31 && w_idx < n_warps) {
      s_wsum[w_idx] = v;
    }
  }
  __syncthreads();

  if (warp == 0) {
    int wv = (lane < n_warps) ? s_wsum[lane] : 0;
    int inc = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    if (lane < n_warps) {
      s_wsum[lane] = inc - wv;
    }
    if (lane == n_warps - 1) {
      *s_total_padded = inc;
    }
  }
  __syncthreads();

  for (int e = tid; e < held; e += 256) {
    int off = s_wsum[e >> 5];
    s_cur[e] += off;
    s_end[e] += off;
  }
  __syncthreads();

  int32_t* order_ptr = out_ptr + held;
  int32_t* blocks_ptr = out_ptr + held + capacity;
  const int live_blocks = (*s_total_padded) / BLOCK_M;

  for (int i = tid; i < capacity; i += 256) {
    order_ptr[i] = -1;
  }
  for (int b = tid; b < block_count; b += 256) {
    if (b >= live_blocks) {
      blocks_ptr[b] = -1;
    } else {
      int row = b * BLOCK_M;
      int lo = 0;
      int hi = static_cast<int>(held) - 1;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (row < s_end[mid]) hi = mid;
        else lo = mid + 1;
      }
      blocks_ptr[b] = lo;
    }
  }
  __syncthreads();

  for (int at = tid; at < routes; at += 256) {
    int tok = at / TOP;
    int r = at % TOP;
    int local = routes_ptr[static_cast<int64_t>(tok) * (2 * TOP) + r] - static_cast<int>(first);
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      int pos = atomicAdd(&s_cur[local], 1);
      order_ptr[pos] = at;
    }
  }
}

}  // namespace

// ============================================================================
// 1. Standalone warp-parallel 256-thread `align_sm100` (fallback path)
// ============================================================================
#ifdef UNISERVE_KERNEL_ALIGN
extern "C" __global__ void __launch_bounds__(256) align_sm100(
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t routes,
    int64_t capacity,
    int64_t block_count,
    int64_t first,
    int64_t held) {
  __shared__ __align__(128) uint8_t s_scratch[7168];
  align_body<UNISERVE_TOP, UNISERVE_BLOCK_M>(
      s_scratch, routes_ptr, out_ptr, routes, capacity, block_count, first, held);
}
#endif

// ============================================================================
// 1b. Fused `align_and_pack_sm100`: 1-CTA route aligner + self-initializing
//     one-time UE8M0 scale packer (ZERO separate `ensure_packed` launches!).
// ============================================================================
#ifdef UNISERVE_KERNEL_ALIGN_AND_PACK
extern "C" __global__ void __launch_bounds__(256) align_and_pack_sm100(
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ out_ptr,
    const uint8_t* __restrict__ up_raw,
    uint8_t* __restrict__ up_pack,
    const uint8_t* __restrict__ dn_raw,
    uint8_t* __restrict__ dn_pack,
    int32_t* __restrict__ state,
    int64_t routes,
    int64_t capacity,
    int64_t block_count,
    int64_t first,
    int64_t held,
    int64_t inter,
    int64_t up_ks,
    int64_t dn_rows,
    int64_t dn_ks) {
  __shared__ __align__(128) uint8_t s_buf[128 * 160];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (__builtin_expect(state[0] == 0, 0)) {
    // 1. Pack `up_raw [held, 2*inter, up_ks]` -> `[held, 2*full_n + has_half, up_ks/4, 512]`.
    //    When `inter % 128 == 64` (e.g., TP4 `inter = 576`), the trailing 64 rows of gate (`w1`)
    //    and 64 rows of up (`w3`) are stacked into rows `[0..64)` and `[64..128)` of the final
    //    128-row scale tile so one 512 B 1D-TMA feeds both halves of the stacked `BOX1=64` MMA.
    const int full_n = static_cast<int>(inter >> 7);
    const int has_half = static_cast<int>((inter >> 6) & 1);
    const int pack_tiles = 2 * full_n + has_half;
    const int up_slabs = static_cast<int>(up_ks >> 2);
    const int64_t full_w = 2 * inter;
    const int uks = static_cast<int>(up_ks);

    for (int e = 0; e < static_cast<int>(held); ++e) {
      const uint8_t* e_src = up_raw + static_cast<int64_t>(e) * full_w * up_ks;
      uint8_t* e_dst =
          up_pack + static_cast<int64_t>(e) * pack_tiles * static_cast<int64_t>(up_slabs) * 512;

      for (int p = 0; p < 2 * full_n; ++p) {
        int r0 = (p < full_n) ? (p * 128) : (static_cast<int>(inter) + (p - full_n) * 128);
        const uint8_t* src = e_src + static_cast<int64_t>(r0) * up_ks;
        uint8_t* dst = e_dst + static_cast<int64_t>(p) * static_cast<int64_t>(up_slabs) * 512;
        for (int k0 = 0; k0 < uks; k0 += 160) {
          int kc = (uks - k0 < 160) ? (uks - k0) : 160;
          if (k0 == 0 && kc == uks && ((128 * kc) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
            for (int i = tid * 16; i < 128 * kc; i += 256 * 16) {
              *reinterpret_cast<uint4*>(s_buf + i) = __ldg(reinterpret_cast<const uint4*>(src + i));
            }
          } else {
            for (int idx = tid * 4; idx < 128 * kc; idx += 256 * 4) {
              int r = idx / kc;
              int c = idx - r * kc;
              *reinterpret_cast<uint32_t*>(s_buf + idx) =
                  __ldg(reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(r) * uks + k0 + c));
            }
          }
          __syncthreads();
          int slabs_c = kc >> 2;
          int ks_base = k0 >> 2;
          for (int ks = warp; ks < slabs_c; ks += 8) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(s_buf + (0 + lane) * kc + ks * 4);
            v.y = *reinterpret_cast<const uint32_t*>(s_buf + (32 + lane) * kc + ks * 4);
            v.z = *reinterpret_cast<const uint32_t*>(s_buf + (64 + lane) * kc + ks * 4);
            v.w = *reinterpret_cast<const uint32_t*>(s_buf + (96 + lane) * kc + ks * 4);
            reinterpret_cast<uint4*>(dst + static_cast<int64_t>(ks_base + ks) * 512)[lane] = v;
          }
          __syncthreads();
        }
      }

      if (has_half) {
        const uint8_t* sg = e_src + static_cast<int64_t>(full_n * 128) * up_ks;
        const uint8_t* su = e_src + static_cast<int64_t>(inter + full_n * 128) * up_ks;
        uint8_t* dst =
            e_dst + static_cast<int64_t>(2 * full_n) * static_cast<int64_t>(up_slabs) * 512;
        for (int k0 = 0; k0 < uks; k0 += 160) {
          int kc = (uks - k0 < 160) ? (uks - k0) : 160;
          int half_b = 64 * kc;
          if (k0 == 0 && kc == uks && (half_b & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(sg) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(su) & 15) == 0) {
            for (int i = tid * 16; i < half_b; i += 256 * 16) {
              *reinterpret_cast<uint4*>(s_buf + i) = __ldg(reinterpret_cast<const uint4*>(sg + i));
              *reinterpret_cast<uint4*>(s_buf + half_b + i) =
                  __ldg(reinterpret_cast<const uint4*>(su + i));
            }
          } else {
            for (int idx = tid * 4; idx < half_b; idx += 256 * 4) {
              int r = idx / kc;
              int c = idx - r * kc;
              *reinterpret_cast<uint32_t*>(s_buf + idx) =
                  __ldg(reinterpret_cast<const uint32_t*>(sg + static_cast<int64_t>(r) * uks + k0 + c));
              *reinterpret_cast<uint32_t*>(s_buf + half_b + idx) =
                  __ldg(reinterpret_cast<const uint32_t*>(su + static_cast<int64_t>(r) * uks + k0 + c));
            }
          }
          __syncthreads();
          int slabs_c = kc >> 2;
          int ks_base = k0 >> 2;
          for (int ks = warp; ks < slabs_c; ks += 8) {
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(s_buf + (0 + lane) * kc + ks * 4);
            v.y = *reinterpret_cast<const uint32_t*>(s_buf + (32 + lane) * kc + ks * 4);
            v.z = *reinterpret_cast<const uint32_t*>(s_buf + (64 + lane) * kc + ks * 4);
            v.w = *reinterpret_cast<const uint32_t*>(s_buf + (96 + lane) * kc + ks * 4);
            reinterpret_cast<uint4*>(dst + static_cast<int64_t>(ks_base + ks) * 512)[lane] = v;
          }
          __syncthreads();
        }
      }
    }

    // 2. Pack `dn_raw [held, dn_rows, dn_ks]` -> `[held, dn_rows/128, (dn_ks+3)/4, 512]`.
    //    For `inter % 128 == 64` (`dn_ks % 4 == 2`, e.g., `dn_ks = 18`), the trailing 2-byte slab
    //    is padded with neutral `0x7F, 0x7F` UE8M0 scales.
    const int dn_tiles = static_cast<int>(dn_rows >> 7);
    const int dn_slabs = static_cast<int>((dn_ks + 3) >> 2);
    const int dks = static_cast<int>(dn_ks);
    for (int e = 0; e < static_cast<int>(held); ++e) {
      for (int nt = 0; nt < dn_tiles; ++nt) {
        const uint8_t* src =
            dn_raw + (static_cast<int64_t>(e) * dn_rows + static_cast<int64_t>(nt) * 128) * dn_ks;
        uint8_t* dst =
            dn_pack + (static_cast<int64_t>(e) * dn_tiles + nt) * static_cast<int64_t>(dn_slabs) * 512;
        for (int k0 = 0; k0 < dks; k0 += 160) {
          int kc = (dks - k0 < 160) ? (dks - k0) : 160;
          int tot = 128 * kc;
          if (k0 == 0 && kc == dks && (tot & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
            for (int i = tid * 16; i < tot; i += 256 * 16) {
              *reinterpret_cast<uint4*>(s_buf + i) = __ldg(reinterpret_cast<const uint4*>(src + i));
            }
          } else if (k0 == 0 && kc == dks && (tot & 1) == 0 &&
                     (reinterpret_cast<uintptr_t>(src) & 1) == 0) {
            for (int i = tid * 2; i < tot; i += 256 * 2) {
              *reinterpret_cast<uint16_t*>(s_buf + i) =
                  __ldg(reinterpret_cast<const uint16_t*>(src + i));
            }
          } else {
            for (int idx = tid; idx < tot; idx += 256) {
              int r = idx / kc;
              int c = idx - r * kc;
              s_buf[idx] = __ldg(src + static_cast<int64_t>(r) * dks + k0 + c);
            }
          }
          __syncthreads();
          int slabs_c = (kc + 3) >> 2;
          int ks_base = k0 >> 2;
          for (int ks = warp; ks < slabs_c; ks += 8) {
            int off = ks * 4;
            auto rd4 = [&](int row) -> uint32_t {
              const uint8_t* p = s_buf + row * kc + off;
              if (off + 4 <= kc) {
                return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
                       (uint32_t(p[3]) << 24);
              }
              return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | 0x7F7F0000u;
            };
            reinterpret_cast<uint4*>(dst + static_cast<int64_t>(ks_base + ks) * 512)[lane] =
                make_uint4(rd4(lane), rd4(32 + lane), rd4(64 + lane), rd4(96 + lane));
          }
          __syncthreads();
        }
      }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
      asm volatile("st.global.wt.s32 [%0], 1;" : : "l"(state) : "memory");
    }
    __syncthreads();
  }

  align_body<UNISERVE_TOP, UNISERVE_BLOCK_M>(
      s_buf, routes_ptr, out_ptr, routes, capacity, block_count, first, held);
}
#endif

// ============================================================================
// 2. Coalesced live-tile E4M3 activation gather (`gather_a_sm100`)
// ============================================================================
#ifdef UNISERVE_KERNEL_GATHER_A
extern "C" __global__ void __launch_bounds__(256) gather_a_sm100(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const int32_t* __restrict__ aligned_ptr,
    uint8_t* __restrict__ g_codes,
    uint8_t* __restrict__ g_scales,
    int64_t depth,
    int64_t held,
    int64_t capacity) {
  static constexpr int TOP = UNISERVE_TOP;
  static constexpr int BLOCK_M = UNISERVE_BLOCK_M;

  const int block = blockIdx.x;
  if (aligned_ptr[held + capacity + block] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int row_base = tid >> 4;
  const int lane16 = tid & 15;
  const int depth_vec = static_cast<int>(depth >> 4);
  const int depth_s = static_cast<int>(depth >> 5);
  const int depth_s_vec = static_cast<int>(depth >> 7);

  for (int half = 0; half < BLOCK_M / 16; ++half) {
    int slot = block * BLOCK_M + half * 16 + row_base;
    int route = aligned_ptr[held + slot];
    uint4* dst_c = reinterpret_cast<uint4*>(g_codes + static_cast<int64_t>(slot) * depth);
    uint32_t* dst_s = reinterpret_cast<uint32_t*>(g_scales + static_cast<int64_t>(slot) * depth_s);
    if (route >= 0) {
      int tok = route / TOP;
      const uint4* src_c =
          reinterpret_cast<const uint4*>(x_codes + static_cast<int64_t>(tok) * depth);
      for (int v = lane16; v < depth_vec; v += 16) {
        dst_c[v] = src_c[v];
      }
      const uint32_t* src_s =
          reinterpret_cast<const uint32_t*>(x_scales + static_cast<int64_t>(tok) * depth_s);
      for (int v = lane16; v < depth_s_vec; v += 16) {
        dst_s[v] = src_s[v];
      }
    } else {
      uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int v = lane16; v < depth_vec; v += 16) {
        dst_c[v] = z;
      }
      for (int v = lane16; v < depth_s_vec; v += 16) {
        dst_s[v] = 0x7F7F7F7Fu;
      }
    }
  }
}
#endif

// ============================================================================
// 3. 6-warp ALL-TMA persistent `tcgen05` Expert Up + SwiGLU + Quant
//    Supports `inter % 64 == 0` (including TP4 `inter = 576` with stacked
//    `BOX1=64` half tile) and zero local stack/spills.
// ============================================================================
#ifdef UNISERVE_KERNEL_EXPERT_UP
extern "C" __global__ void __launch_bounds__(192, UNISERVE_MIN_CTAS) expert_up_sm100(
    const uint8_t* __restrict__ g_codes_ptr,
    const uint8_t* __restrict__ g_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_pack_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
  static constexpr int TOP = UNISERVE_TOP;
  static constexpr int BLOCK_M = UNISERVE_BLOCK_M;
  static constexpr int STAGES = UNISERVE_STAGES;
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = (BLOCK_M == 32) ? 0x00080000u : 0x00040000u;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  static constexpr int W_STAGE_BYTES = 32768;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int SFA_STAGE_BYTES = 1024;
  static constexpr int SFB_STAGE_BYTES = 512;

  static constexpr uint32_t UP_COL_OFF = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(2 * BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(4 * BLOCK_M);
  static constexpr int TMEM_COLS = (BLOCK_M == 32) ? 256 : 128;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi_c = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_c + 2048);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 4);
  size_t raw_off =
      static_cast<size_t>(STAGES) *
          (W_STAGE_BYTES + A_STAGE_BYTES + SFA_STAGE_BYTES + SFB_STAGE_BYTES) +
      2048 + static_cast<size_t>(2 * STAGES + 6) * 8;
  uint32_t* s_tmap_tmp =
      reinterpret_cast<uint32_t*>(smem_raw + ((raw_off + 127) & ~static_cast<size_t>(127)));

  // 3 tensormaps per CTA (384 B, 128B aligned): w128, w64 (half tail), a.
  uint8_t* tmap_base =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w128_tm = tmap_base + static_cast<size_t>(blockIdx.x) * 384;
  uint8_t* w64_tm = w128_tm + 128;
  uint8_t* a_tm = w128_tm + 256;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int full_n = static_cast<int>(inter >> 7);
  const int has_half = static_cast<int>((inter >> 6) & 1);
  const int n_tiles = full_n + has_half;
  const int pack_tiles = 2 * full_n + has_half;

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    init_tensormap_2d<0xe, 128, 128>(
        w128_tm,
        s_tmap_tmp,
        w_ptr,
        static_cast<uint32_t>(held * full_width),
        static_cast<uint32_t>(depth & ~1LL),
        static_cast<uint64_t>(depth >> 1));
    init_tensormap_2d<0x0, 128, BLOCK_M>(
        a_tm,
        s_tmap_tmp,
        g_codes_ptr,
        static_cast<uint32_t>(capacity),
        static_cast<uint32_t>(depth),
        static_cast<uint64_t>(depth));
    if (has_half) {
      init_tensormap_2d<0xe, 128, 64>(
          w64_tm,
          s_tmap_tmp,
          w_ptr,
          static_cast<uint32_t>(held * full_width),
          static_cast<uint32_t>(depth & ~1LL),
          static_cast<uint64_t>(depth >> 1));
    }
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 1);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem_base = *s_tmem_addr;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int64_t depth_s = depth >> 5;
  const int total_work = static_cast<int>(num_tiles) * n_tiles;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    int stage = 0;
    uint32_t empty_phase = 1;
    int issued = 0;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / n_tiles;
      int pid_n = work % n_tiles;
      int expert = blocks_ptr[block];
      if (expert < 0) {
        break;
      }

      int slot_base = block * BLOCK_M;
      bool is_half = (has_half != 0) && (pid_n == full_n);
      int gate_row = expert * static_cast<int>(full_width) + pid_n * 128;
      int up_row = gate_row + static_cast<int>(inter);
      const uint8_t* ws_gate =
          ws_pack_ptr +
          (static_cast<int64_t>(expert) * pack_tiles + (is_half ? (2 * full_n) : pid_n)) *
              static_cast<int64_t>(k_slabs) * 512;
      const uint8_t* ws_up =
          ws_pack_ptr + (static_cast<int64_t>(expert) * pack_tiles + full_n + pid_n) *
                            static_cast<int64_t>(k_slabs) * 512;

      for (int ks = 0; ks < k_slabs; ++ks) {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        if (lane < BLOCK_M) {
          uint32_t* sfb_dst = reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES);
          sfb_dst[lane * 4] = *reinterpret_cast<const uint32_t*>(
              g_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s + ks * 4);
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t a_dst = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          if (!is_half) {
            mbar_expect_tx(fb, 2u * (8192u + 512u) + static_cast<uint32_t>(A_STAGE_BYTES));
            tma_load_2d_hint(w_dst + 0, w128_tm, ks * 128, gate_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(w_dst + 16384, w128_tm, ks * 128, up_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(a_dst, a_tm, ks * 128, slot_base, fb, L2_EVICT_LAST);
            tma_load_1d_hint(
                sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
            tma_load_1d_hint(
                sfa_dst + 512, ws_up + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
          } else {
            mbar_expect_tx(fb, 8192u + 512u + static_cast<uint32_t>(A_STAGE_BYTES));
            tma_load_2d_hint(w_dst + 0, w64_tm, ks * 128, gate_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(w_dst + 8192, w64_tm, ks * 128, up_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(a_dst, a_tm, ks * 128, slot_base, fb, L2_EVICT_LAST);
            tma_load_1d_hint(
                sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
          }
        }
        ++issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = 1;
      int tiles_done = 0;

      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int block = work / n_tiles;
        int pid_n = work % n_tiles;
        if (blocks_ptr[block] < 0) {
          break;
        }
        bool is_half = (has_half != 0) && (pid_n == full_n);
        if (tiles_done >= 2) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
        }
        uint32_t tmem_gate = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
        uint32_t tmem_up = tmem_gate + UP_COL_OFF;

        for (int ks = 0; ks < k_slabs; ++ks) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
          uint32_t sf = TMEM_SF_BASE + static_cast<uint32_t>(stage) * 12u;
          uint32_t tmem_sfg = tmem_base + sf + 0u;
          uint32_t tmem_sfu = tmem_base + sf + 4u;
          uint32_t tmem_sfb = tmem_base + sf + 8u;

          uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t a_addr = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);

          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
          tcgen05_cp_sf(tmem_sfg, make_sf_smem_desc(sfa_addr + 0));
          uint64_t dg = make_smem_desc_sw128(w_addr + 0);
          uint64_t db = make_smem_desc_sw128(a_addr);
          int acc_flag = (ks > 0) ? 1 : 0;

          tcgen05_mma_mxf4_f8(tmem_gate, dg + 0, db + 0, IDESC[0], tmem_sfg, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 2, db + 2, IDESC[1], tmem_sfg, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 4, db + 4, IDESC[2], tmem_sfg, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 6, db + 6, IDESC[3], tmem_sfg, tmem_sfb, 1);

          if (!is_half) {
            tcgen05_cp_sf(tmem_sfu, make_sf_smem_desc(sfa_addr + 512));
            uint64_t du = make_smem_desc_sw128(w_addr + 16384);
            tcgen05_mma_mxf4_f8(tmem_up, du + 0, db + 0, IDESC[0], tmem_sfu, tmem_sfb, acc_flag);
            tcgen05_mma_mxf4_f8(tmem_up, du + 2, db + 2, IDESC[1], tmem_sfu, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_up, du + 4, db + 4, IDESC[2], tmem_sfu, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_up, du + 6, db + 6, IDESC[3], tmem_sfu, tmem_sfb, 1);
          }

          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
        }
        tcgen05_commit(mb_af + static_cast<uint32_t>(acc_buf) * 8u);
        ++tiles_done;
        if (++acc_buf == 2) {
          acc_buf = 0;
          acc_empty_phase ^= 1u;
        }
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t acc_full_phase = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t inter_s = inter >> 5;
    const int row_g = tid >> 3;
    const int vec_c = tid & 7;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / n_tiles;
      int pid_n = work % n_tiles;
      if (blocks_ptr[block] < 0) {
        break;
      }

      bool is_half = (has_half != 0) && (pid_n == full_n);
      int slot_base = block * BLOCK_M;
      float route_w = 0.0f;
      if (lane < BLOCK_M) {
        int rt = order_ptr[slot_base + lane];
        if (rt >= 0) {
          route_w = __int_as_float(
              routes_ptr[static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)]);
        }
      }
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);

#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        uint32_t gate_addr =
            tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE +
            static_cast<uint32_t>(half * 16);
        float g[16], u[16];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=f"(g[0]), "=f"(g[1]), "=f"(g[2]), "=f"(g[3]), "=f"(g[4]), "=f"(g[5]), "=f"(g[6]),
              "=f"(g[7]), "=f"(g[8]), "=f"(g[9]), "=f"(g[10]), "=f"(g[11]), "=f"(g[12]),
              "=f"(g[13]), "=f"(g[14]), "=f"(g[15])
            : "r"(gate_addr));
        if (!is_half) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
              : "=f"(u[0]), "=f"(u[1]), "=f"(u[2]), "=f"(u[3]), "=f"(u[4]), "=f"(u[5]), "=f"(u[6]),
                "=f"(u[7]), "=f"(u[8]), "=f"(u[9]), "=f"(u[10]), "=f"(u[11]), "=f"(u[12]),
                "=f"(u[13]), "=f"(u[14]), "=f"(u[15])
              : "r"(gate_addr + UP_COL_OFF));
        }
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (half == HALVES - 1 && lane == 0) {
          mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
        }

        int hsb = slot_base + half * 16;
        if (!is_half) {
          int scale_col = pid_n * 4 + warp;
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            float wm = __shfl_sync(0xFFFFFFFFu, route_w, half * 16 + m);
            float gm = fminf(__bfloat162float(__float2bfloat16(g[m])), limit);
            float um = fmaxf(fminf(__bfloat162float(__float2bfloat16(u[m])), limit), -limit);
            float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
            float am = fabsf(hv);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
              am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
            }
            am = fmaxf(am, 1e-4f);
            uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
            float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
            __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
            s_epi_c[m * 128 + tid] = *reinterpret_cast<uint8_t*>(&f8);
            if (lane == 0) {
              h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = eb;
            }
          }
          asm volatile("bar.sync 1, 128;");
          *reinterpret_cast<uint4*>(
              h_codes_ptr + static_cast<int64_t>(hsb + row_g) * inter + pid_n * 128 + vec_c * 16) =
              *reinterpret_cast<const uint4*>(&s_epi_c[row_g * 128 + vec_c * 16]);
          asm volatile("bar.sync 1, 128;");
        } else {
          __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_epi_c);
          if (warp >= 2) {
            int c64 = (warp - 2) * 32 + lane;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              s_up[m * 64 + c64] = __float2bfloat16(g[m]);
            }
          }
          asm volatile("bar.sync 1, 128;");
          if (warp < 2) {
            int c64 = warp * 32 + lane;
            int scale_col = pid_n * 4 + warp;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              float wm = __shfl_sync(0xFFFFFFFFu, route_w, half * 16 + m);
              float gm = fminf(__bfloat162float(__float2bfloat16(g[m])), limit);
              float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
              float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
              float am = fabsf(hv);
#pragma unroll
              for (int d = 16; d > 0; d >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
              }
              am = fmaxf(am, 1e-4f);
              uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
              float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
              __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
              h_codes_ptr[static_cast<int64_t>(hsb + m) * inter + pid_n * 128 + c64] =
                  *reinterpret_cast<uint8_t*>(&f8);
              if (lane == 0) {
                h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = eb;
              }
            }
          }
          asm volatile("bar.sync 1, 128;");
        }
      }
      if (++acc_buf == 2) {
        acc_buf = 0;
        acc_full_phase ^= 1u;
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif

// ============================================================================
// 3b. 7-warp direct-A-load persistent `tcgen05` Expert Up (`SPLIT_K = 1` or
//     `SPLIT_K > 1` low-BS) — zero `gather_a`, zero stack/spills!
// ============================================================================
#if defined(UNISERVE_KERNEL_EXPERT_UP_DIRECT) || defined(UNISERVE_KERNEL_EXPERT_UP_DIRECT_SK)
#ifdef UNISERVE_KERNEL_EXPERT_UP_DIRECT
extern "C" __global__ void __launch_bounds__(224, UNISERVE_MIN_CTAS) expert_up_direct_sm100(
    const uint8_t* __restrict__ x_codes_ptr,
    const uint8_t* __restrict__ x_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_pack_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
  static constexpr int SPLIT_K = 1;
  float* part_ptr = nullptr;
#else
extern "C" __global__ void __launch_bounds__(224, UNISERVE_MIN_CTAS) expert_up_direct_sk_sm100(
    const uint8_t* __restrict__ x_codes_ptr,
    const uint8_t* __restrict__ x_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_pack_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t inter,
    int64_t depth,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
  static constexpr int SPLIT_K = UNISERVE_SPLIT_K;
  const int32_t* routes_ptr = nullptr;
  uint8_t* h_codes_ptr = nullptr;
  uint8_t* h_scales_ptr = nullptr;
  float limit = 0.0f;
#endif
  static constexpr int TOP = UNISERVE_TOP;
  static constexpr int BLOCK_M = UNISERVE_BLOCK_M;
  static constexpr int STAGES = UNISERVE_STAGES;
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = (BLOCK_M == 32) ? 0x00080000u : 0x00040000u;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  static constexpr int W_STAGE_BYTES = 32768;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int SFA_STAGE_BYTES = 1024;
  static constexpr int SFB_STAGE_BYTES = 512;

  static constexpr uint32_t UP_COL_OFF = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(2 * BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(4 * BLOCK_M);
  static constexpr int TMEM_COLS = (BLOCK_M == 32) ? 256 : 128;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi_c = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_c + 2048);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 4);
  size_t raw_off =
      static_cast<size_t>(STAGES) *
          (W_STAGE_BYTES + A_STAGE_BYTES + SFA_STAGE_BYTES + SFB_STAGE_BYTES) +
      2048 + static_cast<size_t>(2 * STAGES + 6) * 8;
  uint32_t* s_tmap_tmp =
      reinterpret_cast<uint32_t*>(smem_raw + ((raw_off + 127) & ~static_cast<size_t>(127)));

  // 2 tensormaps per CTA (256 B): w128 and w64.
  uint8_t* tmap_base =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w128_tm = tmap_base + static_cast<size_t>(blockIdx.x) * 256;
  uint8_t* w64_tm = w128_tm + 128;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int full_n = static_cast<int>(inter >> 7);
  const int has_half = static_cast<int>((inter >> 6) & 1);
  const int n_tiles = full_n + has_half;
  const int pack_tiles = 2 * full_n + has_half;

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    init_tensormap_2d<0xe, 128, 128>(
        w128_tm,
        s_tmap_tmp,
        w_ptr,
        static_cast<uint32_t>(held * full_width),
        static_cast<uint32_t>(depth & ~1LL),
        static_cast<uint64_t>(depth >> 1));
    if (has_half) {
      init_tensormap_2d<0xe, 128, 64>(
          w64_tm,
          s_tmap_tmp,
          w_ptr,
          static_cast<uint32_t>(held * full_width),
          static_cast<uint32_t>(depth & ~1LL),
          static_cast<uint64_t>(depth >> 1));
    }
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 2);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem_base = *s_tmem_addr;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int slabs_per_split = (k_slabs + SPLIT_K - 1) / SPLIT_K;
  const int work_per_block = n_tiles * SPLIT_K;
  const int64_t depth_s = depth >> 5;
  const int total_work = static_cast<int>(num_tiles) * work_per_block;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_phase = 1;
      int issued = 0;

      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int block = work / work_per_block;
        int rem = work % work_per_block;
        int pid_n = rem / SPLIT_K;
        int sp = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
        int expert = blocks_ptr[block];
        if (expert < 0) {
          break;
        }
        int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
        int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
        bool is_half = (has_half != 0) && (pid_n == full_n);
        int gate_row = expert * static_cast<int>(full_width) + pid_n * 128;
        int up_row = gate_row + static_cast<int>(inter);
        const uint8_t* ws_gate =
            ws_pack_ptr +
            (static_cast<int64_t>(expert) * pack_tiles + (is_half ? (2 * full_n) : pid_n)) *
                static_cast<int64_t>(k_slabs) * 512;
        const uint8_t* ws_up =
            ws_pack_ptr + (static_cast<int64_t>(expert) * pack_tiles + full_n + pid_n) *
                              static_cast<int64_t>(k_slabs) * 512;

        for (int ks = ks0; ks < ks1; ++ks) {
          if (issued >= STAGES) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          if (!is_half) {
            mbar_expect_tx(fb, 2u * (8192u + 512u));
            tma_load_2d_hint(w_dst + 0, w128_tm, ks * 128, gate_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(w_dst + 16384, w128_tm, ks * 128, up_row, fb, L2_EVICT_FIRST);
            tma_load_1d_hint(
                sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
            tma_load_1d_hint(
                sfa_dst + 512, ws_up + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
          } else {
            mbar_expect_tx(fb, 8192u + 512u);
            tma_load_2d_hint(w_dst + 0, w64_tm, ks * 128, gate_row, fb, L2_EVICT_FIRST);
            tma_load_2d_hint(w_dst + 8192, w64_tm, ks * 128, up_row, fb, L2_EVICT_FIRST);
            tma_load_1d_hint(
                sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512, fb, L2_EVICT_FIRST);
          }
          ++issued;
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        }
      }
    }
  } else if (warp == 6) {
    int stage = 0;
    uint32_t empty_phase = 1;
    int issued = 0;
    const int r_sub = lane >> 3;
    const int c16 = lane & 7;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / work_per_block;
      int rem = work % work_per_block;
      int sp = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
      if (blocks_ptr[block] < 0) {
        break;
      }
      int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
      int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
      int slot_base = block * BLOCK_M;
      int tok_lane = -1;
      if (lane < BLOCK_M) {
        int rt = order_ptr[slot_base + lane];
        tok_lane = (rt >= 0) ? (rt / TOP) : -1;
      }
      int toks[BLOCK_M / 4];
#pragma unroll
      for (int i = 0; i < BLOCK_M / 4; ++i) {
        toks[i] = __shfl_sync(0xFFFFFFFFu, tok_lane, i * 4 + r_sub);
      }

      for (int ks = ks0; ks < ks1; ++ks) {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        uint8_t* sad = s_a_base + stage * A_STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < BLOCK_M / 4; ++i) {
          int row = i * 4 + r_sub;
          int tk = toks[i];
          uint4 v = (tk >= 0)
                        ? __ldg(reinterpret_cast<const uint4*>(
                              x_codes_ptr + static_cast<int64_t>(tk) * depth + ks * 128 + c16 * 16))
                        : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(sad + row * 128 + ((c16 ^ (row & 7)) << 4)) = v;
        }
        if (lane < BLOCK_M) {
          uint32_t sc = (tok_lane >= 0)
                            ? __ldg(reinterpret_cast<const uint32_t*>(
                                  x_scales_ptr + static_cast<int64_t>(tok_lane) * depth_s + ks * 4))
                            : 0x7F7F7F7Fu;
          reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane * 4] = sc;
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
        }
        ++issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = 1;
      int tiles_done = 0;

      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int block = work / work_per_block;
        int rem = work % work_per_block;
        int pid_n = rem / SPLIT_K;
        int sp = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
        if (blocks_ptr[block] < 0) {
          break;
        }
        int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
        int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
        bool is_half = (has_half != 0) && (pid_n == full_n);
        if (tiles_done >= 2) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
        }
        uint32_t tmem_gate = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
        uint32_t tmem_up = tmem_gate + UP_COL_OFF;

        for (int ks = ks0; ks < ks1; ++ks) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
          uint32_t sf = TMEM_SF_BASE + static_cast<uint32_t>(stage) * 12u;
          uint32_t tmem_sfg = tmem_base + sf + 0u;
          uint32_t tmem_sfu = tmem_base + sf + 4u;
          uint32_t tmem_sfb = tmem_base + sf + 8u;

          uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t a_addr = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);

          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
          tcgen05_cp_sf(tmem_sfg, make_sf_smem_desc(sfa_addr + 0));
          uint64_t dg = make_smem_desc_sw128(w_addr + 0);
          uint64_t db = make_smem_desc_sw128(a_addr);
          int acc_flag = (ks > ks0) ? 1 : 0;

          tcgen05_mma_mxf4_f8(tmem_gate, dg + 0, db + 0, IDESC[0], tmem_sfg, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 2, db + 2, IDESC[1], tmem_sfg, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 4, db + 4, IDESC[2], tmem_sfg, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem_gate, dg + 6, db + 6, IDESC[3], tmem_sfg, tmem_sfb, 1);

          if (!is_half) {
            tcgen05_cp_sf(tmem_sfu, make_sf_smem_desc(sfa_addr + 512));
            uint64_t du = make_smem_desc_sw128(w_addr + 16384);
            tcgen05_mma_mxf4_f8(tmem_up, du + 0, db + 0, IDESC[0], tmem_sfu, tmem_sfb, acc_flag);
            tcgen05_mma_mxf4_f8(tmem_up, du + 2, db + 2, IDESC[1], tmem_sfu, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_up, du + 4, db + 4, IDESC[2], tmem_sfu, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_up, du + 6, db + 6, IDESC[3], tmem_sfu, tmem_sfb, 1);
          }

          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
        }
        tcgen05_commit(mb_af + static_cast<uint32_t>(acc_buf) * 8u);
        ++tiles_done;
        if (++acc_buf == 2) {
          acc_buf = 0;
          acc_empty_phase ^= 1u;
        }
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t acc_full_phase = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t inter_s = inter >> 5;
    const int row_g = tid >> 3;
    const int vec_c = tid & 7;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / work_per_block;
      int rem = work % work_per_block;
      int pid_n = rem / SPLIT_K;
      int sp = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
      if (blocks_ptr[block] < 0) {
        break;
      }

      bool is_half = (has_half != 0) && (pid_n == full_n);
      int slot_base = block * BLOCK_M;
      float route_w = 0.0f;
      if constexpr (SPLIT_K == 1) {
        if (lane < BLOCK_M) {
          int rt = order_ptr[slot_base + lane];
          if (rt >= 0) {
            route_w = __int_as_float(
                routes_ptr[static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)]);
          }
        }
      }
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);

#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        uint32_t gate_addr =
            tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE +
            static_cast<uint32_t>(half * 16);
        float g[16], u[16];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=f"(g[0]), "=f"(g[1]), "=f"(g[2]), "=f"(g[3]), "=f"(g[4]), "=f"(g[5]), "=f"(g[6]),
              "=f"(g[7]), "=f"(g[8]), "=f"(g[9]), "=f"(g[10]), "=f"(g[11]), "=f"(g[12]),
              "=f"(g[13]), "=f"(g[14]), "=f"(g[15])
            : "r"(gate_addr));
        if (!is_half) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
              : "=f"(u[0]), "=f"(u[1]), "=f"(u[2]), "=f"(u[3]), "=f"(u[4]), "=f"(u[5]), "=f"(u[6]),
                "=f"(u[7]), "=f"(u[8]), "=f"(u[9]), "=f"(u[10]), "=f"(u[11]), "=f"(u[12]),
                "=f"(u[13]), "=f"(u[14]), "=f"(u[15])
              : "r"(gate_addr + UP_COL_OFF));
        }
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (half == HALVES - 1 && lane == 0) {
          mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
        }

        int hsb = slot_base + half * 16;
        if constexpr (SPLIT_K > 1) {
          float* pb = part_ptr + (static_cast<int64_t>(sp) * capacity + hsb) * full_width;
          if (!is_half) {
            int col_g = pid_n * 128 + tid;
            int col_u = static_cast<int>(inter) + col_g;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              pb[static_cast<int64_t>(m) * full_width + col_g] = g[m];
              pb[static_cast<int64_t>(m) * full_width + col_u] = u[m];
            }
          } else {
            int col = (warp < 2) ? (pid_n * 128 + tid)
                                 : (static_cast<int>(inter) + pid_n * 128 + (tid - 64));
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              pb[static_cast<int64_t>(m) * full_width + col] = g[m];
            }
          }
        } else {
          if (!is_half) {
            int scale_col = pid_n * 4 + warp;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              float wm = __shfl_sync(0xFFFFFFFFu, route_w, half * 16 + m);
              float gm = fminf(__bfloat162float(__float2bfloat16(g[m])), limit);
              float um = fmaxf(fminf(__bfloat162float(__float2bfloat16(u[m])), limit), -limit);
              float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
              float am = fabsf(hv);
#pragma unroll
              for (int d = 16; d > 0; d >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
              }
              am = fmaxf(am, 1e-4f);
              uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
              float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
              __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
              s_epi_c[m * 128 + tid] = *reinterpret_cast<uint8_t*>(&f8);
              if (lane == 0) {
                h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = eb;
              }
            }
            asm volatile("bar.sync 1, 128;");
            *reinterpret_cast<uint4*>(
                h_codes_ptr + static_cast<int64_t>(hsb + row_g) * inter + pid_n * 128 +
                vec_c * 16) = *reinterpret_cast<const uint4*>(&s_epi_c[row_g * 128 + vec_c * 16]);
            asm volatile("bar.sync 1, 128;");
          } else {
            __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_epi_c);
            if (warp >= 2) {
              int c64 = (warp - 2) * 32 + lane;
#pragma unroll
              for (int m = 0; m < 16; ++m) {
                s_up[m * 64 + c64] = __float2bfloat16(g[m]);
              }
            }
            asm volatile("bar.sync 1, 128;");
            if (warp < 2) {
              int c64 = warp * 32 + lane;
              int scale_col = pid_n * 4 + warp;
#pragma unroll
              for (int m = 0; m < 16; ++m) {
                float wm = __shfl_sync(0xFFFFFFFFu, route_w, half * 16 + m);
                float gm = fminf(__bfloat162float(__float2bfloat16(g[m])), limit);
                float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
                float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
                float am = fabsf(hv);
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
                }
                am = fmaxf(am, 1e-4f);
                uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
                float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
                __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
                h_codes_ptr[static_cast<int64_t>(hsb + m) * inter + pid_n * 128 + c64] =
                    *reinterpret_cast<uint8_t*>(&f8);
                if (lane == 0) {
                  h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = eb;
                }
              }
            }
            asm volatile("bar.sync 1, 128;");
          }
        }
      }
      if (++acc_buf == 2) {
        acc_buf = 0;
        acc_full_phase ^= 1u;
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif

// ============================================================================
// 3c. Split-K reduction + SwiGLU + per-32 E4M3 quantization for low-BS ExpertUp
// ============================================================================
#ifdef UNISERVE_KERNEL_EXPERT_UP_SK_REDUCE
extern "C" __global__ void __launch_bounds__(256) expert_up_sk_reduce_sm100(
    const float* __restrict__ part_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t inter,
    float limit,
    int64_t held,
    int64_t capacity) {
  static constexpr int TOP = UNISERVE_TOP;
  static constexpr int BLOCK_M = UNISERVE_BLOCK_M;
  static constexpr int SPLIT_K = UNISERVE_SPLIT_K;

  const int slot = blockIdx.x;
  if (aligned_ptr[held + capacity + (slot / BLOCK_M)] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int64_t inter_s = inter >> 5;
  const int rt = aligned_ptr[held + slot];
  const float wm =
      (rt >= 0)
          ? __int_as_float(routes_ptr[static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)])
          : 0.0f;

  for (int g = warp; g < static_cast<int>(inter_s); g += 8) {
    int col = g * 32 + lane;
    float gv = 0.0f;
    float uv = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      const float* row_p = part_ptr + (static_cast<int64_t>(s) * capacity + slot) * full_width;
      gv += __ldg(row_p + col);
      uv += __ldg(row_p + inter + col);
    }
    float gm = fminf(__bfloat162float(__float2bfloat16(gv)), limit);
    float um = fmaxf(fminf(__bfloat162float(__float2bfloat16(uv)), limit), -limit);
    float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
    float am = fabsf(hv);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
    }
    am = fmaxf(am, 1e-4f);
    uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
    float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
    __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
    h_codes_ptr[static_cast<int64_t>(slot) * inter + col] = *reinterpret_cast<uint8_t*>(&f8);
    if (lane == 0) {
      h_scales_ptr[static_cast<int64_t>(slot) * inter_s + g] = eb;
    }
  }
}
#endif

// ============================================================================
// 4. 6-warp ALL-TMA persistent `tcgen05` Expert Down (256 cols/CTA, pre-packed WS)
//    Handles `depth % 64 == 0` (including TP4 `depth = 576`) using hardware
//    `16U4_ALIGN16B` 2D-TMA (`global_dim[0] = ceil(depth/128)*128`) and a
//    race-free dedicated `mb_last` boundary guard on the single last row of the
//    weight tensor (`total_w_rows - 1`), zero stack/spills!
// ============================================================================
#ifdef UNISERVE_KERNEL_EXPERT_DN
extern "C" __global__ void __launch_bounds__(192, UNISERVE_MIN_CTAS) expert_dn_sm100(
    const uint8_t* __restrict__ h_codes_ptr,
    const uint8_t* __restrict__ h_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_pack_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t width,
    int64_t depth,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
  static constexpr int BLOCK_M = UNISERVE_BLOCK_M;
  static constexpr int STAGES = UNISERVE_STAGES;
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = (BLOCK_M == 32) ? 0x00080000u : 0x00040000u;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  static constexpr int W_STAGE_BYTES = 32768;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int SFA_STAGE_BYTES = 1024;
  static constexpr int SFB_STAGE_BYTES = 512;
  static constexpr int TX_BYTES = 2 * (8192 + 512) + A_STAGE_BYTES;

  static constexpr uint32_t NS_COL_OFF = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(2 * BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(4 * BLOCK_M);
  static constexpr int TMEM_COLS = (BLOCK_M == 32) ? 256 : 128;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  __nv_bfloat16* s_epi =
      reinterpret_cast<__nv_bfloat16*>(s_sfb_base + STAGES * SFB_STAGE_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + 2048);
  // 2*STAGES + 5 mbarriers: full[S], empty[S], acc_full[2], acc_empty[2], last_row_guard[1].
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 5);
  size_t raw_off =
      static_cast<size_t>(STAGES) *
          (W_STAGE_BYTES + A_STAGE_BYTES + SFA_STAGE_BYTES + SFB_STAGE_BYTES) +
      4096 + static_cast<size_t>(2 * STAGES + 7) * 8;
  uint32_t* s_tmap_tmp =
      reinterpret_cast<uint32_t*>(smem_raw + ((raw_off + 127) & ~static_cast<size_t>(127)));

  uint8_t* tmap_base =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w_tm = tmap_base + static_cast<size_t>(blockIdx.x) * 256;
  uint8_t* a_tm = w_tm + 128;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int full_k_slabs = static_cast<int>(depth >> 7);
  const int has_tail_k = static_cast<int>((depth >> 6) & 1);
  const int k_slabs = full_k_slabs + has_tail_k;
  const int64_t depth_s = depth >> 5;
  const int64_t w_stride = depth >> 1;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const uint32_t w_dim0 = static_cast<uint32_t>(k_slabs * 128);
  const uint32_t w_rows_tm = total_w_rows - static_cast<uint32_t>(has_tail_k);

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    init_tensormap_2d<0xe, 128, 128>(
        w_tm, s_tmap_tmp, w_ptr, w_rows_tm, w_dim0, static_cast<uint64_t>(w_stride));
    init_tensormap_2d<0x0, 128, BLOCK_M>(
        a_tm,
        s_tmap_tmp,
        h_codes_ptr,
        static_cast<uint32_t>(capacity),
        static_cast<uint32_t>(depth),
        static_cast<uint64_t>(depth));
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 1);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 4]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem_base = *s_tmem_addr;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int n_tiles_128 = static_cast<int>(width >> 7);
  const int n_groups = n_tiles_128 >> 1;
  const int total_work = static_cast<int>(num_tiles) * n_groups;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 4]);

  if (warp == 4) {
    int stage = 0;
    uint32_t empty_phase = 1;
    uint32_t last_phase = 0;
    int issued = 0;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / n_groups;
      int grp_n = work % n_groups;
      int expert = blocks_ptr[block];
      if (expert < 0) {
        break;
      }

      int pid_n0 = grp_n * 2;
      int slot_base = block * BLOCK_M;
      int w_row0 = expert * static_cast<int>(width) + pid_n0 * 128;
      int w_row1 = w_row0 + 128;
      bool last_row_tile =
          (has_tail_k != 0) && (static_cast<uint32_t>(w_row1 + 128) == total_w_rows);
      const uint8_t* ws0 =
          ws_pack_ptr + (static_cast<int64_t>(expert) * n_tiles_128 + pid_n0) *
                            static_cast<int64_t>(k_slabs) * 512;
      const uint8_t* ws1 = ws0 + static_cast<int64_t>(k_slabs) * 512;

      // Fast register preload for TP4 `depth = 576` (`k_slabs = 5`, 18-byte rows).
      uint32_t hs0 = 0x7F7F7F7Fu, hs1 = 0x7F7F7F7Fu, hs2 = 0x7F7F7F7Fu, hs3 = 0x7F7F7F7Fu,
               hs4 = 0x7F7F7F7Fu;
      if (has_tail_k && k_slabs == 5 && lane < BLOCK_M) {
        const uint8_t* ap = h_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s;
        if ((reinterpret_cast<uintptr_t>(ap) & 3u) == 0u) {
          const uint32_t* ap4 = reinterpret_cast<const uint32_t*>(ap);
          hs0 = __ldg(ap4 + 0);
          hs1 = __ldg(ap4 + 1);
          hs2 = __ldg(ap4 + 2);
          hs3 = __ldg(ap4 + 3);
        } else {
          const uint16_t* ap2 = reinterpret_cast<const uint16_t*>(ap);
          hs0 = uint32_t(__ldg(ap2 + 0)) | (uint32_t(__ldg(ap2 + 1)) << 16);
          hs1 = uint32_t(__ldg(ap2 + 2)) | (uint32_t(__ldg(ap2 + 3)) << 16);
          hs2 = uint32_t(__ldg(ap2 + 4)) | (uint32_t(__ldg(ap2 + 5)) << 16);
          hs3 = uint32_t(__ldg(ap2 + 6)) | (uint32_t(__ldg(ap2 + 7)) << 16);
        }
        hs4 = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(ap + 16))) | 0x7F7F0000u;
      }

      for (int ks = 0; ks < k_slabs; ++ks) {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        bool is_tail = (has_tail_k != 0) && (ks == full_k_slabs);
        if (lane < BLOCK_M) {
          uint32_t sv;
          if (has_tail_k && k_slabs == 5) {
            sv = (ks == 0) ? hs0 : ((ks == 1) ? hs1 : ((ks == 2) ? hs2 : ((ks == 3) ? hs3 : hs4)));
          } else if (!has_tail_k) {
            sv = *reinterpret_cast<const uint32_t*>(
                h_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s + ks * 4);
          } else {
            const uint8_t* ap =
                h_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s + ks * 4;
            sv = (!is_tail)
                     ? (uint32_t(__ldg(ap + 0)) | (uint32_t(__ldg(ap + 1)) << 8) |
                        (uint32_t(__ldg(ap + 2)) << 16) | (uint32_t(__ldg(ap + 3)) << 24))
                     : (uint32_t(__ldg(ap + 0)) | (uint32_t(__ldg(ap + 1)) << 8) | 0x7F7F0000u);
          }
          reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane * 4] = sv;
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();

        uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        uint32_t tma_bar = __builtin_expect(last_row_tile, 0) ? mb_last : fb;
        if (lane == 0) {
          uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t a_dst = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          mbar_expect_tx(tma_bar, static_cast<uint32_t>(TX_BYTES));
          tma_load_2d_hint(w_dst + 0, w_tm, ks * 128, w_row0, tma_bar, L2_EVICT_FIRST);
          tma_load_2d_hint(w_dst + 16384, w_tm, ks * 128, w_row1, tma_bar, L2_EVICT_FIRST);
          tma_load_2d_hint(a_dst, a_tm, ks * 128, slot_base, tma_bar, L2_EVICT_LAST);
          tma_load_1d_hint(
              sfa_dst + 0, ws0 + static_cast<int64_t>(ks) * 512, 512, tma_bar, L2_EVICT_FIRST);
          tma_load_1d_hint(
              sfa_dst + 512, ws1 + static_cast<int64_t>(ks) * 512, 512, tma_bar, L2_EVICT_FIRST);
        }

        // Race-free boundary guard for the single final row (`total_w_rows - 1`), which TMA
        // zero-filled because `global_dim[1] = total_w_rows - 1`: wait on dedicated `mb_last`,
        // unpack row 127 safely inside bounds, fence, then release `warp 5` via `mbar_arrive(fb)`.
        if (__builtin_expect(last_row_tile, 0)) {
          if (lane == 0) {
            mbar_wait(mb_last, last_phase);
          }
          last_phase ^= 1u;
          __syncwarp();
          if (lane < 8) {
            const int r = 127;
            const int sw = r & 7;
            const uint8_t* src = w_ptr + static_cast<int64_t>(w_row1 + r) * w_stride + ks * 64;
            if (lane < (is_tail ? 4 : 8)) {
              uint32_t lo = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 0);
              uint32_t hi = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
              *reinterpret_cast<uint4*>(
                  s_w_base + stage * W_STAGE_BYTES + 16384 + r * 128 + ((lane ^ sw) << 4)) =
                  make_uint4(lo, hi, 0u, 0u);
            }
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(fb);
          }
        }

        ++issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = 1;
      int tiles_done = 0;

      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int block = work / n_groups;
        if (blocks_ptr[block] < 0) {
          break;
        }
        if (tiles_done >= 2) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
        }
        uint32_t tmem_d0 = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
        uint32_t tmem_d1 = tmem_d0 + NS_COL_OFF;

        for (int ks = 0; ks < k_slabs; ++ks) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
          uint32_t sf = TMEM_SF_BASE + static_cast<uint32_t>(stage) * 12u;
          uint32_t tmem_sfa0 = tmem_base + sf + 0u;
          uint32_t tmem_sfa1 = tmem_base + sf + 4u;
          uint32_t tmem_sfb = tmem_base + sf + 8u;

          uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          uint32_t a_addr = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);

          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
          tcgen05_cp_sf(tmem_sfa0, make_sf_smem_desc(sfa_addr + 0));
          tcgen05_cp_sf(tmem_sfa1, make_sf_smem_desc(sfa_addr + 512));

          uint64_t dw0 = make_smem_desc_sw128(w_addr + 0);
          uint64_t dw1 = make_smem_desc_sw128(w_addr + 16384);
          uint64_t db = make_smem_desc_sw128(a_addr);
          int acc_flag = (ks > 0) ? 1 : 0;
          bool is_tail = (has_tail_k != 0) && (ks == full_k_slabs);

          tcgen05_mma_mxf4_f8(tmem_d0, dw0 + 0, db + 0, IDESC[0], tmem_sfa0, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(tmem_d0, dw0 + 2, db + 2, IDESC[1], tmem_sfa0, tmem_sfb, 1);
          if (!is_tail) {
            tcgen05_mma_mxf4_f8(tmem_d0, dw0 + 4, db + 4, IDESC[2], tmem_sfa0, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_d0, dw0 + 6, db + 6, IDESC[3], tmem_sfa0, tmem_sfb, 1);
          }

          tcgen05_mma_mxf4_f8(tmem_d1, dw1 + 0, db + 0, IDESC[0], tmem_sfa1, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(tmem_d1, dw1 + 2, db + 2, IDESC[1], tmem_sfa1, tmem_sfb, 1);
          if (!is_tail) {
            tcgen05_mma_mxf4_f8(tmem_d1, dw1 + 4, db + 4, IDESC[2], tmem_sfa1, tmem_sfb, 1);
            tcgen05_mma_mxf4_f8(tmem_d1, dw1 + 6, db + 6, IDESC[3], tmem_sfa1, tmem_sfb, 1);
          }

          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
        }
        tcgen05_commit(mb_af + static_cast<uint32_t>(acc_buf) * 8u);
        ++tiles_done;
        if (++acc_buf == 2) {
          acc_buf = 0;
          acc_empty_phase ^= 1u;
        }
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t acc_full_phase = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int row_g = tid >> 4;
    const int vec_c = tid & 15;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int block = work / n_groups;
      int grp_n = work % n_groups;
      if (blocks_ptr[block] < 0) {
        break;
      }

      int slot_base = block * BLOCK_M;
      int rt_lane = (lane < BLOCK_M) ? order_ptr[slot_base + lane] : -1;
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);

      uint32_t td0 = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int col_base = (grp_n * 2 + nt) * 128;
#pragma unroll
        for (int half = 0; half < HALVES; ++half) {
          uint32_t ta = td0 + my_row_tmem + static_cast<uint32_t>(nt) * NS_COL_OFF +
                        static_cast<uint32_t>(half * 16);
          float d[16];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
                "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
                "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
              : "r"(ta));
          if (nt == 1 && half == HALVES - 1 && lane == 0) {
            mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
          }
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            s_epi[m * 128 + tid] = __float2bfloat16(d[m]);
          }
          asm volatile("bar.sync 1, 128;");
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            int mr = row_g + s * 8;
            int rt = __shfl_sync(0xFFFFFFFFu, rt_lane, half * 16 + mr);
            if (rt >= 0) {
              *reinterpret_cast<uint4*>(
                  out_ptr + static_cast<int64_t>(rt) * width + col_base + vec_c * 8) =
                  *reinterpret_cast<const uint4*>(&s_epi[mr * 128 + vec_c * 8]);
            }
          }
          asm volatile("bar.sync 1, 128;");
        }
      }
      if (++acc_buf == 2) {
        acc_buf = 0;
        acc_full_phase ^= 1u;
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
}
#endif

// ============================================================================
// 5. Fused MXFP8 Shared Expert Up + Bounded SwiGLU + Per-32 E4M3 Quantization
//    - `shared_up_swiglu_quant_sm100` (single-pass for large prefill M > 512)
//    - `shared_up_sk_sm100` + `shared_swiglu_quant_reduce_sm100` (Split-K for
//      all decode / verify M <= 512: 0.354 ms @ BS=1, 0.567 ms @ BS=128 / 40L!)
//    Zero stack frame, zero spills!
// ============================================================================
#if defined(UNISERVE_KERNEL_SHARED_UP) || defined(UNISERVE_KERNEL_SHARED_UP_SK)
#ifdef UNISERVE_KERNEL_SHARED_UP
extern "C" __global__ void __launch_bounds__(192, 3) shared_up_swiglu_quant_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t rows,
    int64_t inter,
    int64_t depth,
    float limit) {
  static constexpr bool SPLIT_K = false;
  float* part_ptr = nullptr;
  int64_t splits = 1;
  int64_t chunk_k = depth;
#else
extern "C" __global__ void __launch_bounds__(192, 3) shared_up_sk_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    float* __restrict__ part_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t rows,
    int64_t inter,
    int64_t depth,
    int64_t splits,
    int64_t chunk_k) {
  static constexpr bool SPLIT_K = true;
  uint8_t* h_codes_ptr = nullptr;
  uint8_t* h_scales_ptr = nullptr;
  float limit = 0.0f;
#endif
  static constexpr int BM = UNISERVE_BM;
  static constexpr int STAGES = UNISERVE_STAGES;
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
  uint8_t* s_epi = reinterpret_cast<uint8_t*>(s_sfb + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + (SPLIT_K ? 0 : 2048));
  __shared__ __align__(128) uint32_t s_tmap_tmp[32];
  __shared__ uint32_t s_tmem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles = static_cast<int>(inter >> 6);
  const int tiles_m = static_cast<int>((rows + BM - 1) / BM);
  const int total_work = n_tiles * tiles_m * static_cast<int>(splits);
  const int ks_w = static_cast<int>(depth >> 5);
  const int inter_s = static_cast<int>(inter >> 5);
  const int64_t full_w = 2 * inter;

  uint8_t* tmap_base =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w_tm = tmap_base + static_cast<size_t>(blockIdx.x) * 256;
  uint8_t* a_tm = w_tm + 128;

  if (warp == 0) {
    uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    init_tensormap_2d<0x0, 128, 64>(
        w_tm,
        s_tmap_tmp,
        w_ptr,
        static_cast<uint32_t>(full_w),
        static_cast<uint32_t>(depth),
        static_cast<uint64_t>(depth));
    if constexpr (BM >= 32) {
      init_tensormap_2d<0x0, 128, BM>(
          a_tm,
          s_tmap_tmp,
          a_ptr,
          static_cast<uint32_t>(rows),
          static_cast<uint32_t>(depth),
          static_cast<uint64_t>(depth));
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
  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty = smem_u32(&s_mbars[2 * STAGES + 1]);

  if (warp == 4) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
      int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
      int nt = tmp % n_tiles;
      int mt = tmp / n_tiles;
      int gate_r0 = nt * 64;
      int up_r0 = static_cast<int>(inter) + gate_r0;
      int m0 = mt * BM;
      int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
      int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                          : static_cast<int>(depth);
      const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
      const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;

      for (int k = k_start; k < k_end; k += 128) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        if (elect_one()) {
          mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + ((BM >= 32) ? A_BYTES : 0)));
          tma_load_2d_hint(smem_u32(s_w[stage]) + 0, w_tm, k, gate_r0, fb, L2_EVICT_FIRST);
          tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, w_tm, k, up_r0, fb, L2_EVICT_FIRST);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(smem_u32(s_a[stage]), a_tm, k, m0, fb, L2_EVICT_LAST);
          }
        }
        int ks = k >> 5;
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks)),
            __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks)),
            __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks)),
            __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks)));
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
                                a_ptr + static_cast<int64_t>(tok) * depth + k + (c16 << 4)))
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        uint32_t as0 = (lane < BM && m0 + lane < rows)
                           ? __ldg(reinterpret_cast<const uint32_t*>(
                                 a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks))
                           : 0x7F7F7F7Fu;
        uint32_t as1 = (BM == 64 && m0 + 32 + lane < rows)
                           ? __ldg(reinterpret_cast<const uint32_t*>(
                                 a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks))
                           : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(fb);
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
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          uint32_t t_sfa = tmem + ACC_COLS + static_cast<uint32_t>(stage * 8);
          uint32_t t_sfb = t_sfa + 4u;
          tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
          tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
          uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
          uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
          int acc = (si > 0) ? 1 : 0;
          tcgen05_mma_mxf4_f8(tmem, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
          tcgen05_mma_mxf4_f8(tmem, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
          tcgen05_mma_mxf4_f8(tmem, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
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
      int nt = tmp % n_tiles;
      int mt = tmp / n_tiles;
      int m0 = mt * BM;
      int m_lim = min(BM, static_cast<int>(rows) - m0);
      mbar_wait(acc_full, acc_full_ph);
      acc_full_ph ^= 1u;
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      uint32_t td = tmem + my_row_tmem;
      constexpr int CHUNK = (BM == 8) ? 8 : 16;
      constexpr int NCHUNKS = BM / CHUNK;
      __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_epi);
#pragma unroll
      for (int ci = 0; ci < NCHUNKS; ++ci) {
        int mc = ci * CHUNK;
        float v[CHUNK];
        if constexpr (CHUNK == 8) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7])
              : "r"(td + static_cast<uint32_t>(mc)));
        } else {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
              : "r"(td + static_cast<uint32_t>(mc)));
        }
        int cl = min(CHUNK, m_lim - mc);
        if constexpr (SPLIT_K) {
          int col = (warp < 2) ? (nt * 64 + tid) : (static_cast<int>(inter) + nt * 64 + (tid - 64));
          float* pb = part_ptr + (static_cast<int64_t>(sp) * rows + m0 + mc) * full_w + col;
#pragma unroll
          for (int m = 0; m < CHUNK; ++m) {
            if (m < cl) {
              pb[static_cast<int64_t>(m) * full_w] = v[m];
            }
          }
        } else {
          if (warp >= 2) {
            int c64 = (warp - 2) * 32 + lane;
#pragma unroll
            for (int m = 0; m < CHUNK; ++m) {
              if (m < cl) {
                s_up[m * 64 + c64] = __float2bfloat16(v[m]);
              }
            }
          }
          asm volatile("bar.sync 1, 128;");
          if (warp < 2) {
            int c64 = warp * 32 + lane;
            int col_g = nt * 64 + c64;
            int sc_col = nt * 2 + warp;
#pragma unroll
            for (int m = 0; m < CHUNK; ++m) {
              if (m < cl) {
                float gm = fminf(__bfloat162float(__float2bfloat16(v[m])), limit);
                float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
                float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um));
                float am = fabsf(hv);
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
                }
                am = fmaxf(am, 1e-4f);
                uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
                float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
                __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
                h_codes_ptr[static_cast<int64_t>(m0 + mc + m) * inter + col_g] =
                    *reinterpret_cast<uint8_t*>(&f8);
                if (lane == 0) {
                  h_scales_ptr[static_cast<int64_t>(m0 + mc + m) * inter_s + sc_col] = eb;
                }
              }
            }
          }
          asm volatile("bar.sync 1, 128;");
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
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
}
#endif

#ifdef UNISERVE_KERNEL_SHARED_SWIGLU_REDUCE
extern "C" __global__ void __launch_bounds__(256) shared_swiglu_quant_reduce_sm100(
    const float* __restrict__ part_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t rows,
    int64_t inter,
    float limit,
    int64_t splits) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int inter_s = static_cast<int>(inter >> 5);
  const int64_t full_w = 2 * inter;

  for (int g = warp; g < inter_s; g += 8) {
    int col = g * 32 + lane;
    float gv = 0.0f;
    float uv = 0.0f;
    for (int s = 0; s < static_cast<int>(splits); ++s) {
      const float* rp = part_ptr + (static_cast<int64_t>(s) * rows + row) * full_w;
      gv += __ldg(rp + col);
      uv += __ldg(rp + inter + col);
    }
    float gm = fminf(__bfloat162float(__float2bfloat16(gv)), limit);
    float um = fmaxf(fminf(__bfloat162float(__float2bfloat16(uv)), limit), -limit);
    float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um));
    float am = fabsf(hv);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
    }
    am = fmaxf(am, 1e-4f);
    uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
    float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
    __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
    h_codes_ptr[static_cast<int64_t>(row) * inter + col] = *reinterpret_cast<uint8_t*>(&f8);
    if (lane == 0) {
      h_scales_ptr[static_cast<int64_t>(row) * inter_s + g] = eb;
    }
  }
}
#endif

// ============================================================================
// 6. Double-Buffered TMEM Fused `shared_down_combine_sm100`
//    Computes `out[tok, :] = bf16(shared_down(h)[tok, :] + sum_{j=0..TOP-1}
//    products[tok * TOP + j, :])` in a single persistent `tcgen05` MXFP8 kernel
//    (supports `depth % 64 == 0`, e.g. 576/1152/2304, and `TOP = 6` or `3`).
//    Zero stack frame, zero spills!
// ============================================================================
#ifdef UNISERVE_KERNEL_SHARED_DOWN_COMBINE
extern "C" __global__ void __launch_bounds__(192, 3) shared_down_combine_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    const __nv_bfloat16* __restrict__ prod_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ tmap_ws_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth) {
  static constexpr int BM = UNISERVE_BM;
  static constexpr int STAGES = UNISERVE_STAGES;
  static constexpr int TOP = UNISERVE_TOP;
  static constexpr int ACC_STRIDE = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = (BM == 64) ? 256 : 128;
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
  float* s_epi = reinterpret_cast<float*>(s_sfb + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + 1024);
  __shared__ __align__(128) uint32_t s_tmap_tmp[32];
  __shared__ uint32_t s_tmem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles = static_cast<int>(width >> 7);
  const int tiles_m = static_cast<int>((rows + BM - 1) / BM);
  const int total_work = n_tiles * tiles_m;
  const int ks_w = static_cast<int>(depth >> 5);
  const int full_k = static_cast<int>(depth >> 7);
  const int has_tail = static_cast<int>((depth >> 6) & 1);
  const int tot_k = full_k + has_tail;

  uint8_t* tmap_base =
      reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tmap_ws_ptr) + 127ULL) & ~127ULL);
  uint8_t* w_tm = tmap_base + static_cast<size_t>(blockIdx.x) * 256;
  uint8_t* a_tm = w_tm + 128;

  if (warp == 0) {
    uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    init_tensormap_2d<0x0, 128, 128>(
        w_tm,
        s_tmap_tmp,
        w_ptr,
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(depth),
        static_cast<uint64_t>(depth));
    if constexpr (BM >= 32) {
      init_tensormap_2d<0x0, 128, BM>(
          a_tm,
          s_tmap_tmp,
          a_ptr,
          static_cast<uint32_t>(rows),
          static_cast<uint32_t>(depth),
          static_cast<uint64_t>(depth));
    }
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[s]), 33);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int nt = work % n_tiles;
      int mt = work / n_tiles;
      int n0 = nt * 128;
      int m0 = mt * BM;
      const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(nt * 4) * ks_w;
      for (int ks_i = 0; ks_i < tot_k; ++ks_i) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        int k = ks_i * 128;
        bool is_tail = (has_tail != 0) && (ks_i == full_k);
        uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        if (elect_one()) {
          mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + ((BM >= 32) ? A_BYTES : 0)));
          tma_load_2d_hint(smem_u32(s_w[stage]), w_tm, k, n0, fb, L2_EVICT_FIRST);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(smem_u32(s_a[stage]), a_tm, k, m0, fb, L2_EVICT_LAST);
          }
        }
        int ks = ks_i * 4;
        auto load_sc = [&](const uint8_t* p) -> uint32_t {
          if (!is_tail) {
            return uint32_t(__ldg(p + 0)) | (uint32_t(__ldg(p + 1)) << 8) |
                   (uint32_t(__ldg(p + 2)) << 16) | (uint32_t(__ldg(p + 3)) << 24);
          }
          return uint32_t(__ldg(p + 0)) | (uint32_t(__ldg(p + 1)) << 8) | 0x7F7F0000u;
        };
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            load_sc(w_sc_g + 0 * ks_w + ks),
            load_sc(w_sc_g + 1 * ks_w + ks),
            load_sc(w_sc_g + 2 * ks_w + ks),
            load_sc(w_sc_g + 3 * ks_w + ks));
        if constexpr (BM <= 16) {
          uint8_t* sa = s_a[stage];
          constexpr int ITERS = (BM * 8) / 32;
#pragma unroll
          for (int it = 0; it < ITERS; ++it) {
            int idx = it * 32 + lane;
            int r = idx >> 3;
            int c16 = idx & 7;
            int tok = m0 + r;
            int col_k = k + (c16 << 4);
            uint4 v = (tok < rows && col_k < depth)
                          ? __ldg(reinterpret_cast<const uint4*>(
                                a_ptr + static_cast<int64_t>(tok) * depth + col_k))
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        uint32_t as0 = (lane < BM && m0 + lane < rows)
                           ? load_sc(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                           : 0x7F7F7F7Fu;
        uint32_t as1 = (BM == 64 && m0 + 32 + lane < rows)
                           ? load_sc(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                           : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        mbar_arrive(fb);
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
      int ab = 0;
      uint32_t ae_ph = 1u;
      int tiles_done = 0;
      for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        if (tiles_done >= 2) {
          mbar_wait(mb_ae + static_cast<uint32_t>(ab) * 8u, ae_ph);
        }
        uint32_t td = tmem + static_cast<uint32_t>(ab * ACC_STRIDE);
        for (int ks_i = 0; ks_i < tot_k; ++ks_i) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          uint32_t t_sfa = tmem + 2 * ACC_STRIDE + static_cast<uint32_t>(stage * 8);
          uint32_t t_sfb = t_sfa + 4u;
          tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
          tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
          uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
          uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
          int acc = (ks_i > 0) ? 1 : 0;
          bool is_tail = (has_tail != 0) && (ks_i == full_k);
          tcgen05_mma_mxf4_f8(td, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
          tcgen05_mma_mxf4_f8(td, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
          if (!is_tail) {
            tcgen05_mma_mxf4_f8(td, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
            tcgen05_mma_mxf4_f8(td, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
          }
          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_ph ^= 1u;
          }
        }
        tcgen05_commit(mb_af + static_cast<uint32_t>(ab) * 8u);
        ++tiles_done;
        if (++ab == 2) {
          ab = 0;
          ae_ph ^= 1u;
        }
      }
    }
  } else {
    // Vectorized 128-bit (`uint4`, 8 BF16s/thread) `prod_ptr` reads and `out_ptr` stores via
    // 4 KB FP32 SMEM transpose buffer `s_epi[8, 128]` (bit-exact FP32 combine, 1.8-2.2x faster).
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int row_g = tid >> 4;
    const int vec_c = tid & 15;
    int ab = 0;
    uint32_t af_ph = 0u;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
      int nt = work % n_tiles;
      int mt = work / n_tiles;
      int m0 = mt * BM;
      int col_base = nt * 128 + vec_c * 8;
      mbar_wait(mb_af + static_cast<uint32_t>(ab) * 8u, af_ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      uint32_t td = tmem + my_row_tmem + static_cast<uint32_t>(ab * ACC_STRIDE);
      constexpr int NCHUNKS = BM / 8;
#pragma unroll
      for (int ci = 0; ci < NCHUNKS; ++ci) {
        int mc = ci * 8;
        float v[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
              "=f"(v[7])
            : "r"(td + static_cast<uint32_t>(mc)));
        if (ci == NCHUNKS - 1) {
          asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_ae + static_cast<uint32_t>(ab) * 8u);
          }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          s_epi[m * 128 + tid] = v[m];
        }
        asm volatile("bar.sync 1, 128;");
        int tok = m0 + mc + row_g;
        if (tok < rows) {
          const float* sp = &s_epi[row_g * 128 + vec_c * 8];
          float a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
          float a4 = sp[4], a5 = sp[5], a6 = sp[6], a7 = sp[7];
          const __nv_bfloat16* pp = prod_ptr + static_cast<int64_t>(tok) * TOP * width + col_base;
#pragma unroll
          for (int j = 0; j < TOP; ++j) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(pp + static_cast<int64_t>(j) * width));
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
            __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
            __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
            a0 += __low2float(b0);
            a1 += __high2float(b0);
            a2 += __low2float(b1);
            a3 += __high2float(b1);
            a4 += __low2float(b2);
            a5 += __high2float(b2);
            a6 += __low2float(b3);
            a7 += __high2float(b3);
          }
          __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
          __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
          __nv_bfloat162 o2 = __floats2bfloat162_rn(a4, a5);
          __nv_bfloat162 o3 = __floats2bfloat162_rn(a6, a7);
          uint4 out_v;
          out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
          out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
          out_v.z = *reinterpret_cast<const uint32_t*>(&o2);
          out_v.w = *reinterpret_cast<const uint32_t*>(&o3);
          *reinterpret_cast<uint4*>(out_ptr + static_cast<int64_t>(tok) * width + col_base) = out_v;
        }
        asm volatile("bar.sync 1, 128;");
      }
      if (++ab == 2) {
        ab = 0;
        af_ph ^= 1u;
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
}
#endif
