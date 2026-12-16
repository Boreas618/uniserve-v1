// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX MXFP4 MoE and fused
// MXFP8 shared-expert + combine kernels for DeepSeek-V4.1-Flash.
//
// `align_sm100` compiles to a standalone PDL cubin (`cuda.cubin`). All seven
// `tcgen05` MoE/shared kernels and their split-K / gather helpers compile into
// focused native libraries (`cuda.native`, linked with `-lcuda`) with
// host-encoded `__grid_constant__ CUtensorMap` descriptors (zero per-CTA GPU
// `tensormap.cp_fenceproxy` / `UTMACCTL` / `tmap_ws` workspaces, cycle-1
// pre-`ACQBULK` `UTMAPF.L2.2D` static weight prefetches in shared experts,
// coherent post-`ACQBULK` loads on all upstream buffers, `tcgen05.dealloc`
// strictly before `griddepcontrol.launch_dependents`, and zero local spills).

#if defined(HLSE_NATIVE_EXPERT_UP) || defined(HLSE_NATIVE_EXPERT_DN) || \
    defined(HLSE_NATIVE_SHARED_UP) || defined(HLSE_NATIVE_SHARED_DN)
#define HLSE_MOE_NATIVE 1
#endif

#ifdef HLSE_MOE_NATIVE
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#else
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#endif
#include "hlse_pdl.h"
#ifdef HLSE_MOE_NATIVE
#include "device_state.cuh"
#include "hlse_plan.h"
#endif

namespace {

#ifdef HLSE_MOE_NATIVE

static constexpr int kNumKernelSlots = 24;

hlse_device::KernelSmemCache<kNumKernelSlots>& smem_cache() {
  static hlse_device::KernelSmemCache<kNumKernelSlots> cache;
  return cache;
}

template <typename KernelFn>
cudaError_t ensure_smem(
    int device, int kid, KernelFn kernel, size_t smem, bool max_shared = false) {
  return smem_cache().ensure(device, kid, kernel, smem, max_shared);
}

// What a module's dispatch over the call's kernel instances does with the instances it selects:
// the plan entry's host work alone (raising their attributes, reading device properties), or that
// work and the launches.
enum class Use { kPlan, kLaunch };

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
             map,
             CU_TENSOR_MAP_DATA_TYPE_UINT8,
             2u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#if defined(HLSE_NATIVE_EXPERT_UP) || defined(HLSE_NATIVE_EXPERT_DN)
bool encode_tmap_u4_2d(
    CUtensorMap* map,
    const void* base,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t row_stride_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {row_stride_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  return cuTensorMapEncodeTiled(
             map,
             CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
             2u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B,
             l2_promo,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
#endif

#if defined(HLSE_NATIVE_EXPERT_UP) || defined(HLSE_NATIVE_SHARED_UP)
float bits_to_f32(int64_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
#endif

// Coherent non-`.nc` global loads for upstream-produced buffers so `ptxas` never emits
// `LDG.E.CONSTANT` or hoists dynamic reads above `griddepcontrol.wait`.
[[maybe_unused]] __device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

// Coherent L1-pinned / L2-256B-sector global loads for hot upstream activation tensors (`x_codes`,
// `x_scales`) when Warp 4 uses 1D TMA (bypassing L1 completely, so Warp 6 owns L1 exclusively with
// zero `LDG.E.CONSTANT` and zero hoisting above `griddepcontrol.wait`).
[[maybe_unused]] __device__ __forceinline__ uint4 ld_global_u4_el256(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_global_u32_el256(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.L1::evict_last.L2::256B.u32 %0, [%1];"
               : "=r"(v)
               : "l"(ptr)
               : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint16_t ld_global_u16(const void* ptr) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint8_t ld_global_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return static_cast<uint8_t>(v);
}

[[maybe_unused]] __device__ __forceinline__ int32_t ld_global_i32(const void* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float ld_global_f32(const void* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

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

[[maybe_unused]] __device__ __forceinline__ uint64_t l2_evict_normal() {
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
}

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst_smem, const CUtensorMap* tmap, int c0, int c1, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tma_load_1d_hint(
    uint32_t dst_smem, const void* src_gmem, uint32_t bytes, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      :
      : "r"(dst_smem), "l"(src_gmem), "r"(bytes), "r"(mbar_smem), "l"(hint)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void tma_prefetch_2d(
    const CUtensorMap* tmap, int c0, int c1, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;"
      :
      : "l"(tmap), "r"(c0), "r"(c1), "l"(policy)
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

// Zero-filling 16-byte `cp.async` (`src_bytes < 16` fills the rest with zeros) and its arrival on
// an mbarrier once this thread's outstanding copies land (the N64 kernels' activation loads).
[[maybe_unused]] __device__ __forceinline__ void cp_async_cg16_zfill(
    uint32_t dst_smem, const void* src_gmem, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :
               : "r"(dst_smem), "l"(src_gmem), "r"(src_bytes)
               : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
               :
               : "r"(mbar_smem)
               : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
}
#endif  // __CUDA_ARCH_FEAT_SM100_ALL

#if defined(HLSE_NATIVE_EXPERT_UP) || defined(HLSE_NATIVE_SHARED_UP)
[[maybe_unused]] __device__ __forceinline__ float silu_fast(float g) {
  float t = (-g) * __uint_as_float(0x3FB8AA3Bu);
  float e, s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  float denom = e + 1.0f;
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(denom));
  return s;
}

[[maybe_unused]] __device__ __forceinline__ uint8_t pow2_ceil_exp(float x) {
  uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}
#endif

#ifdef HLSE_NATIVE_EXPERT_UP
// Exact UE8M0 scale byte `pow2_ceil_exp(1e-4f * (1.0f / 448.0f))` produced for all-zero padding
// rows (bits 0x346facad -> exponent 104 + 1 = 105).
[[maybe_unused]] static constexpr uint8_t ZERO_ROW_SCALE = 105u;
#endif

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) && \
    (defined(HLSE_NATIVE_EXPERT_UP) || defined(HLSE_NATIVE_EXPERT_DN))

// Binary search the count of live tiles in `blocks_ptr[0..num_tiles)`, where `align_sm100`
// guarantees `blocks_ptr[0..live) >= 0` and `blocks_ptr[live..num_tiles) == -1`.
__device__ __forceinline__ int find_live_blocks(const int32_t* blocks_ptr, int num_tiles) {
  int lo = 0;
  int hi = num_tiles;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (ld_global_i32(blocks_ptr + mid) >= 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

#ifdef HLSE_NATIVE_EXPERT_UP
// O(1) closed-form bijection assigning `live_blocks * full_n` full 128-col tiles round-robin and
// water-filling `live_blocks` half 64-col tiles onto trailing CTAs (up to 2 half tiles = 1 full
// tile equivalent per trailing CTA) before distributing any remainder round-robin. Eliminates
// full-vs-half wave-tail imbalance across all CTAs with zero atomics.
struct UpSchedule {
  int full_n;
  int grid_size;
  int cta;
  int rem;
  int cap;
  int n_full;
  int n_catch;
  int total;

  __device__ __forceinline__ void init(
      int live_blocks, int full_n_, int has_half, int grid_size_, int cta_) {
    full_n = full_n_;
    grid_size = grid_size_;
    cta = cta_;
    int f_total = live_blocks * full_n;
    rem = (grid_size > 0) ? (f_total % grid_size) : 0;
    n_full = (cta < f_total) ? ((f_total - 1 - cta) / grid_size + 1) : 0;
    if (has_half != 0) {
      int tail = (rem > 0) ? (grid_size - rem) : 0;
      cap = 2 * tail;
      n_catch = 0;
      if (rem > 0 && cta >= rem) {
        int h0 = cta - rem;
        if (h0 < live_blocks) {
          n_catch = (h0 + tail < live_blocks) ? 2 : 1;
        }
      }
      int n_rem = (cap + cta < live_blocks)
                      ? ((live_blocks - 1 - (cap + cta)) / grid_size + 1)
                      : 0;
      total = n_full + n_catch + n_rem;
    } else {
      cap = 0;
      n_catch = 0;
      total = n_full;
    }
  }

  __device__ __forceinline__ void get(int idx, int& block, int& pid_n) const {
    if (idx < n_full) {
      int w = cta + idx * grid_size;
      block = w / full_n;
      pid_n = w % full_n;
    } else if (idx < n_full + n_catch) {
      int k = idx - n_full;
      block = (cta - rem) + k * (grid_size - rem);
      pid_n = full_n;
    } else {
      int k = idx - n_full - n_catch;
      block = cap + cta + k * grid_size;
      pid_n = full_n;
    }
  }
};
#endif  // HLSE_NATIVE_EXPERT_UP

#ifdef HLSE_NATIVE_EXPERT_DN
// Choose `G` consecutive `grp_n` tiles per CTA strip for SMEM+TMEM-resident activation reuse in
// `expert_dn_sm100` by minimizing `ceil(strips / grid_size) * (G * 100 + alpha_pct)` over divisors
// of `n_groups` in `{1, 2, 4, 5, 10}` (balancing activation reuse against wave quantization tail).
__device__ __forceinline__ int pick_dn_strip_g(
    int live_blocks, int n_groups, int grid_size, bool fast_576, int alpha_pct) {
  if (!fast_576 || live_blocks <= 0 || grid_size <= 0) {
    return 1;
  }
  static constexpr int CANDS[5] = {1, 2, 4, 5, 10};
  int best_g = 1;
  int64_t best_cost = (1LL << 60);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    int g = CANDS[i];
    if ((n_groups % g) == 0) {
      int strips = live_blocks * (n_groups / g);
      int waves = (strips + grid_size - 1) / grid_size;
      int64_t cost = static_cast<int64_t>(waves) * static_cast<int64_t>(g * 100 + alpha_pct);
      if (cost <= best_cost) {
        best_cost = cost;
        best_g = g;
      }
    }
  }
  return best_g;
}

// Load an 18-byte UE8M0 immutable weight scale row (`depth = 576`, `depth_s = 18`) into 5
// `uint32_t` K-slab words (tail word high 16 bits padded with neutral `0x7F, 0x7F`).
__device__ __forceinline__ void load_row_18b_nc(
    const uint8_t* p,
    uint32_t& s0,
    uint32_t& s1,
    uint32_t& s2,
    uint32_t& s3,
    uint32_t& s4) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p);
    s0 = __ldg(p4 + 0);
    s1 = __ldg(p4 + 1);
    s2 = __ldg(p4 + 2);
    s3 = __ldg(p4 + 3);
    s4 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 16))) | 0x7F7F0000u;
  } else {
    uint32_t a0 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p + 2);
    uint32_t a1 = __ldg(p4 + 0);
    uint32_t a2 = __ldg(p4 + 1);
    uint32_t a3 = __ldg(p4 + 2);
    uint32_t a4 = __ldg(p4 + 3);
    s0 = a0 | (a1 << 16);
    s1 = __funnelshift_r(a1, a2, 16);
    s2 = __funnelshift_r(a2, a3, 16);
    s3 = __funnelshift_r(a3, a4, 16);
    s4 = (a4 >> 16) | 0x7F7F0000u;
  }
}

// Coherent load of an 18-byte upstream activation scale row (`h_scales_ptr`, `depth = 576`).
__device__ __forceinline__ void load_row_18b_coh(
    const uint8_t* p,
    uint32_t& s0,
    uint32_t& s1,
    uint32_t& s2,
    uint32_t& s3,
    uint32_t& s4) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    s0 = ld_global_u32(p + 0);
    s1 = ld_global_u32(p + 4);
    s2 = ld_global_u32(p + 8);
    s3 = ld_global_u32(p + 12);
    s4 = static_cast<uint32_t>(ld_global_u16(p + 16)) | 0x7F7F0000u;
  } else {
    uint32_t a0 = static_cast<uint32_t>(ld_global_u16(p));
    uint32_t a1 = ld_global_u32(p + 2);
    uint32_t a2 = ld_global_u32(p + 6);
    uint32_t a3 = ld_global_u32(p + 10);
    uint32_t a4 = ld_global_u32(p + 14);
    s0 = a0 | (a1 << 16);
    s1 = __funnelshift_r(a1, a2, 16);
    s2 = __funnelshift_r(a2, a3, 16);
    s3 = __funnelshift_r(a3, a4, 16);
    s4 = (a4 >> 16) | 0x7F7F0000u;
  }
}
#endif  // HLSE_NATIVE_EXPERT_DN

#endif  // HLSE_NATIVE_EXPERT_UP || HLSE_NATIVE_EXPERT_DN
#endif  // HLSE_MOE_NATIVE

#ifdef HLSE_KERNEL_ALIGN
#ifndef HLSE_ALIGN_THREADS
#define HLSE_ALIGN_THREADS 256
#endif

// `routes_ptr` holds the step's routing results and is read after `griddepcontrol.wait`; it is
// not `__restrict__` so `nvcc` emits ordinary coherent loads for it, never a read-only `.nc`
// load that may be served from a stale L1 line or hoisted above the wait.
template <int TOP, int BLOCK_M, int THREADS>
__device__ __forceinline__ void align_body(
    uint8_t* smem_scratch,
    const int32_t* routes_ptr,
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

  for (int e = tid; e < held; e += THREADS) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int at = tid; at < routes; at += THREADS) {
    int tok = at / TOP;
    int r = at % TOP;
    int local = routes_ptr[static_cast<int64_t>(tok) * (2 * TOP) + r] - static_cast<int>(first);
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      atomicAdd(&s_cnt[local], 1);
    }
  }
  __syncthreads();

  const int n_warps = static_cast<int>((held + 31) >> 5);
  for (int base = 0; base < held; base += THREADS) {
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

  for (int e = tid; e < held; e += THREADS) {
    int off = s_wsum[e >> 5];
    s_cur[e] += off;
    s_end[e] += off;
  }
  __syncthreads();

  int32_t* order_ptr = out_ptr + held;
  int32_t* blocks_ptr = out_ptr + held + capacity;
  const int live_blocks = (*s_total_padded) / BLOCK_M;

  if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u) {
    int4* order_v4 = reinterpret_cast<int4*>(order_ptr);
    const int cap4 = static_cast<int>(capacity >> 2);
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    for (int i = tid; i < cap4; i += THREADS) {
      order_v4[i] = neg1;
    }
    for (int i = (cap4 << 2) + tid; i < capacity; i += THREADS) {
      order_ptr[i] = -1;
    }
  } else {
    for (int i = tid; i < capacity; i += THREADS) {
      order_ptr[i] = -1;
    }
  }
  for (int b = tid; b < block_count; b += THREADS) {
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

  for (int at = tid; at < routes; at += THREADS) {
    int tok = at / TOP;
    int r = at % TOP;
    int local = routes_ptr[static_cast<int64_t>(tok) * (2 * TOP) + r] - static_cast<int>(first);
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      int pos = atomicAdd(&s_cur[local], 1);
      order_ptr[pos] = at;
    }
  }
}
#endif  // HLSE_KERNEL_ALIGN

}  // namespace

// ============================================================================
// 1. Standalone warp-parallel `align_sm100` (PDL cubin: 256 thr for BM=16, 1024 thr for BM>=32)
// ============================================================================
#ifdef HLSE_KERNEL_ALIGN
extern "C" __global__ void __launch_bounds__(HLSE_ALIGN_THREADS) align_sm100(
    const int32_t* routes_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t routes,
    int64_t capacity,
    int64_t block_count,
    int64_t first,
    int64_t held) {
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  __shared__ __align__(128) uint8_t s_scratch[7168];
  align_body<HLSE_TOP, HLSE_BLOCK_M, HLSE_ALIGN_THREADS>(
      s_scratch, routes_ptr, out_ptr, routes, capacity, block_count, first, held);
  // Every slot and tile map is committed, so the expert grids may begin.
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

// ============================================================================
// 2 & 3. Native `ExpertUp` (`gather_a`, `expert_up`, `expert_up_direct[_sk]`,
//        `expert_up_sk_reduce`, host-encoded `__grid_constant__ CUtensorMap`)
// ============================================================================
#ifdef HLSE_NATIVE_EXPERT_UP

// The layout of the weight scales the launch reads (`moe_sm100_build.py`, `packed_scales`):
// `0` the checkpoint's rows, `1` the model's 512-byte `tcgen05.cp` slabs.
#ifndef HLSE_UP_PACKED_SCALES
#define HLSE_UP_PACKED_SCALES 0
#endif

typedef struct hlse_expert_up_call {
  const void* codes_ptr;
  const void* scales_ptr;
  const void* aligned_ptr;
  const void* routes_ptr;
  const void* w_ptr;
  const void* ws_raw_ptr;
  void* h_codes_ptr;
  void* h_scales_ptr;
  void* scratch0_ptr;
  void* scratch1_ptr;
  int64_t inter;
  int64_t depth;
  int64_t limit_bits;
  int64_t held;
  int64_t capacity;
  int64_t num_tiles;
  int64_t block_m;
  int64_t split_k;
  int64_t grid_blocks;
  int64_t mode;
  char error[512];
} hlse_expert_up_call;

static_assert(sizeof(hlse_expert_up_call) == 672,
              "hlse_expert_up_call size must match moe_sm100_build.py");
static_assert(offsetof(hlse_expert_up_call, error) == 160,
              "hlse_expert_up_call::error offset must match metadata.json");

namespace {

template <int TOP, int BLOCK_M>
__global__ void __launch_bounds__(256) gather_a_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const int32_t* __restrict__ aligned_ptr,
    uint8_t* __restrict__ g_codes,
    uint8_t* __restrict__ g_scales,
    int64_t depth,
    int64_t held,
    int64_t capacity) {
  const int block = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_base = tid >> 4;
  const int lane16 = tid & 15;
  const int depth_vec = static_cast<int>(depth >> 4);
  const int depth_vec32 = static_cast<int>(depth >> 5);
  const int depth_s = static_cast<int>(depth >> 5);
  const int depth_s_vec = static_cast<int>(depth >> 7);
  const bool fast_32b =
      ((depth & 31) == 0) &&
      (((reinterpret_cast<uintptr_t>(x_codes) | reinterpret_cast<uintptr_t>(g_codes)) & 31u) == 0u);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (ld_global_i32(aligned_ptr + held + capacity + block) < 0) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  for (int half = 0; half < BLOCK_M / 16; ++half) {
    int slot = block * BLOCK_M + half * 16 + row_base;
    int route = ld_global_i32(aligned_ptr + held + slot);
    uint8_t* dst_c_u8 = g_codes + static_cast<int64_t>(slot) * depth;
    uint32_t* dst_s = reinterpret_cast<uint32_t*>(g_scales + static_cast<int64_t>(slot) * depth_s);
    if (route >= 0) {
      int tok = route / TOP;
      const uint8_t* src_c = x_codes + static_cast<int64_t>(tok) * depth;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      if (fast_32b) {
        for (int v = lane16; v < depth_vec32; v += 16) {
          uint64_t q0, q1, q2, q3;
          asm volatile("ld.global.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
                       : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
                       : "l"(src_c + static_cast<int64_t>(v) * 32)
                       : "memory");
          asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(dst_c_u8 + static_cast<int64_t>(v) * 32), "l"(q0), "l"(q1), "l"(q2),
                         "l"(q3)
                       : "memory");
        }
      } else
#endif
      {
        uint4* dst_c = reinterpret_cast<uint4*>(dst_c_u8);
        for (int v = lane16; v < depth_vec; v += 16) {
          dst_c[v] = ld_global_u4(src_c + static_cast<int64_t>(v) * 16);
        }
      }
      const uint8_t* src_s = x_scales + static_cast<int64_t>(tok) * depth_s;
      for (int v = lane16; v < depth_s_vec; v += 16) {
        dst_s[v] = ld_global_u32(src_s + static_cast<int64_t>(v) * 4);
      }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      if (fast_32b) {
        const uint64_t z64 = 0ULL;
        for (int v = lane16; v < depth_vec32; v += 16) {
          asm volatile("st.global.cs.v4.u64 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(dst_c_u8 + static_cast<int64_t>(v) * 32), "l"(z64), "l"(z64), "l"(z64),
                         "l"(z64)
                       : "memory");
        }
      } else
#endif
      {
        uint4* dst_c = reinterpret_cast<uint4*>(dst_c_u8);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = lane16; v < depth_vec; v += 16) {
          dst_c[v] = z;
        }
      }
      for (int v = lane16; v < depth_s_vec; v += 16) {
        dst_s[v] = 0x7F7F7F7Fu;
      }
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

template <int TOP, int BLOCK_M, int STAGES, int MIN_CTAS, bool PACKED>
__global__ void __launch_bounds__(192, MIN_CTAS) expert_up_kernel(
    const __grid_constant__ CUtensorMap w128_tmap,
    const __grid_constant__ CUtensorMap w64_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ g_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ ws_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(ws_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BLOCK_M / 8) << 17;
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

  static constexpr int ACC_BUFS = 2;
  static constexpr uint32_t UP_COL_OFF = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(2 * BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(4 * BLOCK_M);
  static constexpr int TMEM_COLS = (BLOCK_M == 64) ? 512 : ((BLOCK_M == 32) ? 256 : 128);

  static_assert(sizeof(UpSchedule) <= 48, "UpSchedule must fit in dynamic SMEM tail");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi_c = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_c + 2048);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 4);
  UpSchedule* s_sched = reinterpret_cast<UpSchedule*>(s_tmem_addr + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int full_n = static_cast<int>(inter >> 7);
  const int has_half = static_cast<int>((inter >> 6) & 1);
  // Packed scales come in the load's fused order (`moe::up_gate_scales`): per expert, one 128-row
  // slab per 64 output columns (`pack_tiles = inter / 64` of them), its 64 gate rows then the 64
  // matching up rows. A full 128-column tile `p` reads slabs `2p` and `2p + 1`, the tail tile
  // (`p = full_n`) slab `2 * full_n`; the schedule is the same `full_n` full tiles plus the tail
  // as with checkpoint-order scales.
  const int pack_tiles = 2 * full_n + has_half;

  // Programmatic dependent launch: initialize mbarriers before `griddepcontrol.wait` with zero
  // global memory traffic; `tcgen05.alloc` and upstream reads stay strictly after `wait`.
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 after scale packing/staging.
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 2);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    // Compute live block count and CTA schedule once in Warp 1 while Warp 0 runs `tcgen05.alloc`.
    const int live = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    s_tmem_addr[1] = static_cast<uint32_t>(live);
    s_sched->init(live, full_n, has_half, gridDim.x, blockIdx.x);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int64_t depth_s = depth >> 5;
  const int total_tasks = s_sched->total;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    const uint64_t evict_norm = l2_evict_normal();
    int stage = 0;
    uint32_t empty_phase = 1;
    int issued = 0;
    const bool fast_gs16 =
        ((depth_s & 15) == 0) && ((reinterpret_cast<uintptr_t>(g_scales_ptr) & 15u) == 0u);
    const bool fast_ws16 =
        fast_gs16 && ((reinterpret_cast<uintptr_t>(ws_ptr) & 15u) == 0u);

    for (int task = 0; task < total_tasks; ++task) {
      int block, pid_n;
      s_sched->get(task, block, pid_n);
      int expert = ld_global_i32(blocks_ptr + block);
      const bool is_shared_expert =
          (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
          (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
      const uint64_t w_hint = is_shared_expert ? evict_norm : L2_EVICT_FIRST;
      int slot_base = block * BLOCK_M;
      bool is_half = (has_half != 0) && (pid_n == full_n);
      int gate_row = expert * static_cast<int>(full_width) + pid_n * 128;
      int up_row = gate_row + static_cast<int>(inter);
      const uint8_t* gs_row = g_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s;
      const uint8_t* gs_row1 =
          g_scales_ptr + static_cast<int64_t>(slot_base + 32 + lane) * depth_s;
      const uint8_t* gs_row2 =
          g_scales_ptr + static_cast<int64_t>(slot_base + 64 + lane) * depth_s;
      const uint8_t* gs_row3 =
          g_scales_ptr + static_cast<int64_t>(slot_base + 96 + lane) * depth_s;

      if constexpr (PACKED) {
        // Fused slab `2 * pid_n` (both the full tile's first slab and the tail tile's only one),
        // then slab `2 * pid_n + 1` (the full tile's second); each is `k_slabs` 512-byte slabs.
        const uint8_t* ws_lo =
            ws_ptr + (static_cast<int64_t>(expert) * pack_tiles + 2 * pid_n) *
                         static_cast<int64_t>(k_slabs) * 512;
        const uint8_t* ws_hi = ws_lo + static_cast<int64_t>(k_slabs) * 512;

        // A packed full tile is two fused 128-row operand tiles, each loaded as two 64-row boxes
        // into the slots of the checkpoint order's 128-row gate and up tiles (a 64-row box of the
        // 128B-swizzled 16U4 rows fills 8192 bytes of shared memory, 4096 bytes of transfer):
        //   +0     gate rows 128p..128p+63         | operand tile 0 (scales: slab 2p) -> gate MMA
        //   +8192  up rows 128p..128p+63           |
        //   +16384 gate rows 128p+64..128p+127     | operand tile 1 (scales: slab 2p+1) -> up MMA
        //   +24576 up rows 128p+64..128p+127       |
        // The transaction bytes equal the two 128-row loads'. The tail tile is operand tile 0
        // alone over rows 128 * full_n.. (slab 2 * full_n).
        auto issue_tma_packed = [&](int ks) -> uint32_t {
          if (issued >= STAGES) {
            if (lane == 0) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
            }
            __syncwarp();
          }
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          if (lane == 0) {
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            uint32_t a_dst = smem_u32(s_a_base + stage * A_STAGE_BYTES);
            uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
            if (!is_half) {
              mbar_expect_tx(fb, 2u * (8192u + 512u) + static_cast<uint32_t>(A_STAGE_BYTES));
              tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 16384, &w64_tmap, ks * 128, gate_row + 64, fb, w_hint);
              tma_load_2d_hint(w_dst + 24576, &w64_tmap, ks * 128, up_row + 64, fb, w_hint);
              tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, fb, L2_EVICT_LAST);
              tma_load_1d_hint(
                  sfa_dst + 0, ws_lo + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
              tma_load_1d_hint(
                  sfa_dst + 512, ws_hi + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
            } else {
              mbar_expect_tx(fb, (8192u + 512u) + static_cast<uint32_t>(A_STAGE_BYTES));
              tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, fb, L2_EVICT_LAST);
              tma_load_1d_hint(
                  sfa_dst + 0, ws_lo + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
            }
          }
          return fb;
        };

        auto commit_sfb_only = [&](uint32_t fb, uint4 sfb_u4) {
          if constexpr (BLOCK_M >= 64) {
            reinterpret_cast<uint4*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane] = sfb_u4;
          } else if (lane < BLOCK_M) {
            reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane * 4] = sfb_u4.x;
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(fb);
          }
          ++issued;
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        };

        int ks = 0;
        if (fast_gs16) {
          for (; ks + 3 < k_slabs; ks += 4) {
            uint4 gsc = (lane < BLOCK_M)
                            ? ld_global_u4(gs_row + ks * 4)
                            : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc1 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc2 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc3 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            if constexpr (BLOCK_M >= 64) {
              gsc1 = ld_global_u4(gs_row1 + ks * 4);
            }
            if constexpr (BLOCK_M == 128) {
              gsc2 = ld_global_u4(gs_row2 + ks * 4);
              gsc3 = ld_global_u4(gs_row3 + ks * 4);
            }
            commit_sfb_only(issue_tma_packed(ks + 0), make_uint4(gsc.x, gsc1.x, gsc2.x, gsc3.x));
            commit_sfb_only(issue_tma_packed(ks + 1), make_uint4(gsc.y, gsc1.y, gsc2.y, gsc3.y));
            commit_sfb_only(issue_tma_packed(ks + 2), make_uint4(gsc.z, gsc1.z, gsc2.z, gsc3.z));
            commit_sfb_only(issue_tma_packed(ks + 3), make_uint4(gsc.w, gsc1.w, gsc2.w, gsc3.w));
          }
        }
        for (; ks < k_slabs; ++ks) {
          uint32_t gsc = (lane < BLOCK_M) ? ld_global_u32(gs_row + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc1 = (BLOCK_M >= 64) ? ld_global_u32(gs_row1 + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc2 = (BLOCK_M == 128) ? ld_global_u32(gs_row2 + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc3 = (BLOCK_M == 128) ? ld_global_u32(gs_row3 + ks * 4) : 0x7F7F7F7Fu;
          commit_sfb_only(issue_tma_packed(ks), make_uint4(gsc, gsc1, gsc2, gsc3));
        }
      } else {
        const uint8_t* sg_base = ws_ptr + static_cast<int64_t>(gate_row) * depth_s;
        const uint8_t* su_base = ws_ptr + static_cast<int64_t>(up_row) * depth_s;

        const uint8_t* next_sg_base = nullptr;
        const uint8_t* next_su_base = nullptr;
        bool next_is_half = false;
        if (task + 1 < total_tasks) {
          int nb, np;
          s_sched->get(task + 1, nb, np);
          int ne = ld_global_i32(blocks_ptr + nb);
          next_is_half = (has_half != 0) && (np == full_n);
          int ng = ne * static_cast<int>(full_width) + np * 128;
          next_sg_base = ws_ptr + static_cast<int64_t>(ng) * depth_s;
          next_su_base = ws_ptr + static_cast<int64_t>(ng + static_cast<int>(inter)) * depth_s;
        }

        auto issue_tma_up = [&](int ks) -> uint32_t {
          if (issued >= STAGES) {
            if (lane == 0) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
            }
            __syncwarp();
          }
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          if (lane == 0) {
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            uint32_t a_dst = smem_u32(s_a_base + stage * A_STAGE_BYTES);
            if (!is_half) {
              mbar_expect_tx(fb, 2u * 8192u + static_cast<uint32_t>(A_STAGE_BYTES));
              tma_load_2d_hint(w_dst + 0, &w128_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 16384, &w128_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, fb, L2_EVICT_LAST);
            } else {
              mbar_expect_tx(fb, 8192u + static_cast<uint32_t>(A_STAGE_BYTES));
              tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, fb, L2_EVICT_LAST);
            }
          }
          return fb;
        };

        auto commit_slab_up = [&](uint32_t fb, uint4 sfb_u4, uint4 sfa0, uint4 sfa1) {
          if constexpr (BLOCK_M >= 64) {
            reinterpret_cast<uint4*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane] = sfb_u4;
          } else if (lane < BLOCK_M) {
            reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane * 4] = sfb_u4.x;
          }
          uint4* sfa = reinterpret_cast<uint4*>(s_sfa_base + stage * SFA_STAGE_BYTES);
          sfa[lane] = sfa0;
          if (!is_half) {
            sfa[32 + lane] = sfa1;
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(fb);
          }
          ++issued;
          if (++stage == STAGES) {
            stage = 0;
            empty_phase ^= 1u;
          }
        };

        int ks = 0;
        if (fast_ws16) {
          // Batch 4 consecutive K-slabs per 16-byte `uint4` load (4x fewer LDGs and 4x less L1/L2
          // sector amplification across the 160-byte strided raw scale rows).
          auto rd16 = [&](const uint8_t* base, int row) -> uint4 {
            return __ldg(reinterpret_cast<const uint4*>(
                base + static_cast<int64_t>(row) * depth_s));
          };
          for (; ks + 3 < k_slabs; ks += 4) {
            uint32_t fb0 = issue_tma_up(ks);
            uint4 gsc = (lane < BLOCK_M)
                            ? ld_global_u4(gs_row + ks * 4)
                            : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc1 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc2 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint4 gsc3 = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            if constexpr (BLOCK_M >= 64) {
              gsc1 = ld_global_u4(gs_row1 + ks * 4);
            }
            if constexpr (BLOCK_M == 128) {
              gsc2 = ld_global_u4(gs_row2 + ks * 4);
              gsc3 = ld_global_u4(gs_row3 + ks * 4);
            }
            const uint8_t* sg = sg_base + ks * 4;
            const uint8_t* su = su_base + ks * 4;
            uint4 wg0 = rd16(sg, lane);
            uint4 wg1 = rd16(sg, 32 + lane);
            uint4 wg2, wg3, wu0, wu1, wu2, wu3;
            if (!is_half) {
              wg2 = rd16(sg, 64 + lane);
              wg3 = rd16(sg, 96 + lane);
              wu0 = rd16(su, lane);
              wu1 = rd16(su, 32 + lane);
              wu2 = rd16(su, 64 + lane);
              wu3 = rd16(su, 96 + lane);
            } else {
              wg2 = rd16(su, lane);
              wg3 = rd16(su, 32 + lane);
              wu0 = make_uint4(0u, 0u, 0u, 0u);
              wu1 = wu0;
              wu2 = wu0;
              wu3 = wu0;
            }
            commit_slab_up(
                fb0, make_uint4(gsc.x, gsc1.x, gsc2.x, gsc3.x),
                make_uint4(wg0.x, wg1.x, wg2.x, wg3.x), make_uint4(wu0.x, wu1.x, wu2.x, wu3.x));

            if (ks == 24 && depth_s > 128) {
              prefetch_l2(sg_base + static_cast<int64_t>(lane) * depth_s + 128);
              prefetch_l2(sg_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
              if (!is_half) {
                prefetch_l2(sg_base + static_cast<int64_t>(64 + lane) * depth_s + 128);
                prefetch_l2(sg_base + static_cast<int64_t>(96 + lane) * depth_s + 128);
                prefetch_l2(su_base + static_cast<int64_t>(lane) * depth_s + 128);
                prefetch_l2(su_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
                prefetch_l2(su_base + static_cast<int64_t>(64 + lane) * depth_s + 128);
                prefetch_l2(su_base + static_cast<int64_t>(96 + lane) * depth_s + 128);
              } else {
                prefetch_l2(su_base + static_cast<int64_t>(lane) * depth_s + 128);
                prefetch_l2(su_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
              }
            }
            if (ks + 8 == k_slabs && next_sg_base != nullptr) {
              prefetch_l2(next_sg_base + static_cast<int64_t>(lane) * depth_s);
              prefetch_l2(next_sg_base + static_cast<int64_t>(32 + lane) * depth_s);
              if (!next_is_half) {
                prefetch_l2(next_sg_base + static_cast<int64_t>(64 + lane) * depth_s);
                prefetch_l2(next_sg_base + static_cast<int64_t>(96 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(32 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(64 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(96 + lane) * depth_s);
              } else {
                prefetch_l2(next_su_base + static_cast<int64_t>(lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(32 + lane) * depth_s);
              }
            }

            uint32_t fb1 = issue_tma_up(ks + 1);
            commit_slab_up(
                fb1, make_uint4(gsc.y, gsc1.y, gsc2.y, gsc3.y),
                make_uint4(wg0.y, wg1.y, wg2.y, wg3.y), make_uint4(wu0.y, wu1.y, wu2.y, wu3.y));
            uint32_t fb2 = issue_tma_up(ks + 2);
            commit_slab_up(
                fb2, make_uint4(gsc.z, gsc1.z, gsc2.z, gsc3.z),
                make_uint4(wg0.z, wg1.z, wg2.z, wg3.z), make_uint4(wu0.z, wu1.z, wu2.z, wu3.z));
            uint32_t fb3 = issue_tma_up(ks + 3);
            commit_slab_up(
                fb3, make_uint4(gsc.w, gsc1.w, gsc2.w, gsc3.w),
                make_uint4(wg0.w, wg1.w, wg2.w, wg3.w), make_uint4(wu0.w, wu1.w, wu2.w, wu3.w));
          }
        }
        for (; ks < k_slabs; ++ks) {
          uint32_t fb = issue_tma_up(ks);
          uint32_t gsc = (lane < BLOCK_M) ? ld_global_u32(gs_row + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc1 = (BLOCK_M >= 64) ? ld_global_u32(gs_row1 + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc2 = (BLOCK_M == 128) ? ld_global_u32(gs_row2 + ks * 4) : 0x7F7F7F7Fu;
          uint32_t gsc3 = (BLOCK_M == 128) ? ld_global_u32(gs_row3 + ks * 4) : 0x7F7F7F7Fu;
          const uint8_t* sg = sg_base + ks * 4;
          const uint8_t* su = su_base + ks * 4;
          auto rd4 = [&](const uint8_t* base, int row) -> uint32_t {
            return __ldg(reinterpret_cast<const uint32_t*>(
                base + static_cast<int64_t>(row) * depth_s));
          };
          uint4 sfa0, sfa1;
          if (!is_half) {
            sfa0 = make_uint4(
                rd4(sg, lane), rd4(sg, 32 + lane), rd4(sg, 64 + lane), rd4(sg, 96 + lane));
            sfa1 = make_uint4(
                rd4(su, lane), rd4(su, 32 + lane), rd4(su, 64 + lane), rd4(su, 96 + lane));
          } else {
            sfa0 = make_uint4(rd4(sg, lane), rd4(sg, 32 + lane), rd4(su, lane), rd4(su, 32 + lane));
            sfa1 = make_uint4(0u, 0u, 0u, 0u);
          }
          commit_slab_up(fb, make_uint4(gsc, gsc1, gsc2, gsc3), sfa0, sfa1);
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = (ACC_BUFS == 2) ? 1u : 0u;
      int tiles_done = 0;

      for (int task = 0; task < total_tasks; ++task) {
        int block, pid_n;
        s_sched->get(task, block, pid_n);
        // A full tile issues two M = 128 MMAs per k-slab, operand tile 0 into the gate accumulator
        // and operand tile 1 into the up accumulator. With checkpoint-order scales those are the
        // 128 gate rows and the 128 up rows; with packed scales each is a fused tile (64 gate rows
        // then their 64 up rows, see the producer), so the same instructions serve both orders.
        bool is_half = (has_half != 0) && (pid_n == full_n);
        if (tiles_done >= ACC_BUFS) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
          if constexpr (ACC_BUFS == 1) {
            acc_empty_phase ^= 1u;
          }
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
        if constexpr (ACC_BUFS == 2) {
          if (++acc_buf == 2) {
            acc_buf = 0;
            acc_empty_phase ^= 1u;
          }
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
    static constexpr int QUARTERS = (BLOCK_M + 31) / 32;

    for (int task = 0; task < total_tasks; ++task) {
      int block, pid_n;
      s_sched->get(task, block, pid_n);

      bool is_half = (has_half != 0) && (pid_n == full_n);
      int slot_base = block * BLOCK_M;
      float route_w[QUARTERS];
      uint32_t valid_mask[QUARTERS];
#pragma unroll
      for (int q = 0; q < QUARTERS; ++q) {
        float rw = 0.0f;
        int rv = 0;
        const int off = q * 32 + lane;
        if (off < BLOCK_M) {
          int rt = ld_global_i32(order_ptr + slot_base + off);
          if (rt >= 0) {
            rv = 1;
            rw = __int_as_float(ld_global_i32(
                routes_ptr + static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)));
          }
        }
        route_w[q] = rw;
        valid_mask[q] = __ballot_sync(0xFFFFFFFFu, rv != 0);
      }
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);
      if constexpr (ACC_BUFS == 1) {
        acc_full_phase ^= 1u;
      }

#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        int hsb = slot_base + half * 16;
        const int q = half >> 1;
        const int half_in_32 = half & 1;
        uint32_t half_mask = (valid_mask[q] >> (half_in_32 * 16)) & 0xFFFFu;
        const float route_w_cur = route_w[q];
        uint32_t gate_addr =
            tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE +
            static_cast<uint32_t>(half * 16);
        float g[16], u[16];
        if (half_mask != 0u) {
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
                : "=f"(u[0]), "=f"(u[1]), "=f"(u[2]), "=f"(u[3]), "=f"(u[4]), "=f"(u[5]),
                  "=f"(u[6]), "=f"(u[7]), "=f"(u[8]), "=f"(u[9]), "=f"(u[10]), "=f"(u[11]),
                  "=f"(u[12]), "=f"(u[13]), "=f"(u[14]), "=f"(u[15])
                : "r"(gate_addr + UP_COL_OFF));
          }
          asm volatile("tcgen05.wait::ld.sync.aligned;");
        }
        if (half == HALVES - 1 && lane == 0) {
          mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
        }
        if (PACKED && !is_half) {
          // Packed full tile `p`: TMEM lane `r` of accumulator 0 (`g`) holds gate row `128p + r`
          // for `r < 64` and up row `128p + r - 64` above; accumulator 1 (`u`) holds the next 64
          // columns the same way. Thread `tid` finishes column `128p + tid`, the column the
          // gate/up full-tile path below gives it: warps 0-1 own that column's gate (in `g`) and
          // take its up from warps 2-3's `g`; warps 2-3 own its up (in `u`) and take its gate from
          // warps 0-1's `u`. The exchange goes through `s_epi_c` as BF16, 8 tokens at a time
          // (`[0, 512)` up values for warps 0-1, `[512, 1024)` gate values for warps 2-3).
          //
          // Bit identity with the gate/up full-tile path: each gate and up value is the same dot
          // product (the same weight rows, scale bytes, activations and MMA sequence; only its
          // TMEM lane differs). Both paths round it to BF16 before any use (a BF16 store here,
          // `__float2bfloat16` there), then apply the same clamps, SiLU, products, BF16 rounding
          // and E4M3 quantization in the same order. The per-32 scale is the maximum over the
          // same 32 columns (warp `w` holds columns `128p + 32w ..`, scale column `4p + w`), and
          // empty rows get the same zero code and `ZERO_ROW_SCALE`.
          __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_epi_c);
          const bool owns_gate = warp < 2;
          const int c64 = (warp & 1) * 32 + lane;
          const int scale_col = pid_n * 4 + warp;
          const int64_t col = static_cast<int64_t>(pid_n) * 128 + tid;
#pragma unroll
          for (int m0 = 0; m0 < 16; m0 += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (((half_mask >> (m0 + j)) & 1u) != 0u) {
                if (owns_gate) {
                  s_x[512 + j * 64 + c64] = __float2bfloat16(u[m0 + j]);
                } else {
                  s_x[j * 64 + c64] = __float2bfloat16(g[m0 + j]);
                }
              }
            }
            asm volatile("bar.sync 1, 128;");
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int m = m0 + j;
              if (((half_mask >> m) & 1u) == 0u) {
                h_codes_ptr[static_cast<int64_t>(hsb + m) * inter + col] = 0u;
                if (lane == 0) {
                  h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] =
                      ZERO_ROW_SCALE;
                }
              } else {
                float wm = __shfl_sync(0xFFFFFFFFu, route_w_cur, half_in_32 * 16 + m);
                float gate, up;
                if (owns_gate) {
                  gate = __bfloat162float(__float2bfloat16(g[m]));
                  up = __bfloat162float(s_x[j * 64 + c64]);
                } else {
                  gate = __bfloat162float(s_x[512 + j * 64 + c64]);
                  up = __bfloat162float(__float2bfloat16(u[m]));
                }
                float gm = fminf(gate, limit);
                float um = fmaxf(fminf(up, limit), -limit);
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
                h_codes_ptr[static_cast<int64_t>(hsb + m) * inter + col] =
                    *reinterpret_cast<uint8_t*>(&f8);
                if (lane == 0) {
                  h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = eb;
                }
              }
            }
            // `s_epi_c` is rewritten by the next 8 tokens (or the next half's exchange).
            asm volatile("bar.sync 1, 128;");
          }
        } else if (!is_half) {
          int scale_col = pid_n * 4 + warp;
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (((half_mask >> m) & 1u) == 0u) {
              s_epi_c[m * 128 + tid] = 0u;
              if (lane == 0) {
                h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] = ZERO_ROW_SCALE;
              }
            } else {
              float wm = __shfl_sync(0xFFFFFFFFu, route_w_cur, half_in_32 * 16 + m);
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
              if (((half_mask >> m) & 1u) != 0u) {
                s_up[m * 64 + c64] = __float2bfloat16(g[m]);
              }
            }
          }
          asm volatile("bar.sync 1, 128;");
          if (warp < 2) {
            int c64 = warp * 32 + lane;
            int scale_col = pid_n * 4 + warp;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              if (((half_mask >> m) & 1u) == 0u) {
                h_codes_ptr[static_cast<int64_t>(hsb + m) * inter + pid_n * 128 + c64] = 0u;
                if (lane == 0) {
                  h_scales_ptr[static_cast<int64_t>(hsb + m) * inter_s + scale_col] =
                      ZERO_ROW_SCALE;
                }
              } else {
                float wm = __shfl_sync(0xFFFFFFFFu, route_w_cur, half_in_32 * 16 + m);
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
          }
          asm volatile("bar.sync 1, 128;");
        }
      }
      if constexpr (ACC_BUFS == 2) {
        if (++acc_buf == 2) {
          acc_buf = 0;
          acc_full_phase ^= 1u;
        }
      }
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <int TOP, int BLOCK_M, int STAGES, int MIN_CTAS, int SPLIT_K, bool PACKED>
__global__ void __launch_bounds__(224, MIN_CTAS) expert_up_direct_kernel(
    const __grid_constant__ CUtensorMap w128_tmap,
    const __grid_constant__ CUtensorMap w64_tmap,
    const uint8_t* __restrict__ x_codes_ptr,
    const uint8_t* __restrict__ x_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ ws_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    float* __restrict__ part_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(ws_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BLOCK_M / 8) << 17;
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
  static constexpr int TMEM_COLS = (BLOCK_M == 64) ? 512 : ((BLOCK_M == 32) ? 256 : 128);

  static_assert(sizeof(UpSchedule) <= 48, "UpSchedule must fit in dynamic SMEM tail");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi_c = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_c + 2048);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 4);
  UpSchedule* s_sched = reinterpret_cast<UpSchedule*>(s_tmem_addr + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int full_n = static_cast<int>(inter >> 7);
  const int has_half = static_cast<int>((inter >> 6) & 1);
  const int n_tiles = full_n + has_half;
  const int pack_tiles = 2 * full_n + has_half;

  // Programmatic dependent launch: initialize mbarriers before `griddepcontrol.wait` with zero
  // global memory traffic; `tcgen05.alloc` and upstream reads stay strictly after `wait`.
  if (tid == 32) {
    // Packed 1D-TMA mode has arrival count 2 (TMA `expect_tx` + Warp 6 acts); raw scale fallback
    // adds a 3rd arrival from Warp 4 after packing raw UE8M0 scales into `s_sfa_base`.
    constexpr uint32_t kStageArrivals = PACKED ? 2u : 3u;
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), kStageArrivals);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    // Compute live block count and (for `SPLIT_K == 1`) CTA schedule once in Warp 1 while Warp 0
    // runs `tcgen05.alloc`, keeping zero static SMEM and zero schedule registers in all 7 warps.
    const int live = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    s_tmem_addr[1] = static_cast<uint32_t>(live);
    if constexpr (SPLIT_K == 1) {
      s_sched->init(live, full_n, has_half, gridDim.x, blockIdx.x);
    }
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int slabs_per_split = (k_slabs + SPLIT_K - 1) / SPLIT_K;
  const int work_per_block = n_tiles * SPLIT_K;
  const int64_t depth_s = depth >> 5;

  int total_tasks = 0;
  if constexpr (SPLIT_K == 1) {
    total_tasks = s_sched->total;
  } else {
    int live_work = live_blocks * work_per_block;
    total_tasks = (static_cast<int>(blockIdx.x) < live_work)
                      ? ((live_work - 1 - static_cast<int>(blockIdx.x)) /
                             static_cast<int>(gridDim.x) +
                         1)
                      : 0;
  }

  auto decode_task = [&](int task, int& block, int& pid_n, int& sp) {
    if constexpr (SPLIT_K == 1) {
      s_sched->get(task, block, pid_n);
      sp = 0;
    } else {
      int work = static_cast<int>(blockIdx.x) + task * static_cast<int>(gridDim.x);
      block = work / work_per_block;
      int rem = work % work_per_block;
      pid_n = rem / SPLIT_K;
      sp = rem % SPLIT_K;
    }
  };

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    if constexpr (PACKED) {
      // Single elected thread issues 2D TMA weights + 1D TMA pre-packed UE8M0 scales, completely
      // bypassing L1 so Warp 6 owns L1 exclusively for `x_codes`. Retain multi-block shared expert
      // weights in L2 (`evict_norm`) since `UpSchedule` runs `(block, pid_n)` and `(block+1, pid_n)`
      // concurrently across peer CTAs (`cta` and `cta + full_n`), while single-block experts stream
      // with `L2_EVICT_FIRST`.
      if (elect_one()) {
        const uint64_t evict_norm = l2_evict_normal();
        int stage = 0;
        uint32_t empty_phase = 1;
        int issued = 0;

        for (int task = 0; task < total_tasks; ++task) {
          int block, pid_n, sp;
          decode_task(task, block, pid_n, sp);
          int expert = ld_global_i32(blocks_ptr + block);
          const bool is_shared_expert =
              (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
              (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
          const uint64_t w_hint = is_shared_expert ? evict_norm : L2_EVICT_FIRST;
          int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
          int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
          bool is_half = (has_half != 0) && (pid_n == full_n);
          int gate_row = expert * static_cast<int>(full_width) + pid_n * 128;
          int up_row = gate_row + static_cast<int>(inter);
          const uint8_t* ws_gate =
              ws_ptr +
              (static_cast<int64_t>(expert) * pack_tiles + (is_half ? (2 * full_n) : pid_n)) *
                  static_cast<int64_t>(k_slabs) * 512;
          const uint8_t* ws_up =
              ws_ptr + (static_cast<int64_t>(expert) * pack_tiles + full_n + pid_n) *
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
              tma_load_2d_hint(w_dst + 0, &w128_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 16384, &w128_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_1d_hint(
                  sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
              tma_load_1d_hint(
                  sfa_dst + 512, ws_up + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
            } else {
              mbar_expect_tx(fb, 8192u + 512u);
              tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, w_hint);
              tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, w_hint);
              tma_load_1d_hint(
                  sfa_dst + 0, ws_gate + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
            }
            ++issued;
            if (++stage == STAGES) {
              stage = 0;
              empty_phase ^= 1u;
            }
          }
        }
      }
    } else {
      const uint64_t evict_norm = l2_evict_normal();
      int stage = 0;
      uint32_t empty_phase = 1;
      int issued = 0;
      const bool fast_ws16 =
          ((depth_s & 15) == 0) && ((reinterpret_cast<uintptr_t>(ws_ptr) & 15u) == 0u);

      for (int task = 0; task < total_tasks; ++task) {
        int block, pid_n, sp;
        decode_task(task, block, pid_n, sp);
        int expert = ld_global_i32(blocks_ptr + block);
        const bool is_shared_expert =
            (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
            (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
        const uint64_t w_hint = is_shared_expert ? evict_norm : L2_EVICT_FIRST;
        int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
        int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
        bool is_half = (has_half != 0) && (pid_n == full_n);
        int gate_row = expert * static_cast<int>(full_width) + pid_n * 128;
        int up_row = gate_row + static_cast<int>(inter);
        const uint8_t* sg_base = ws_ptr + static_cast<int64_t>(gate_row) * depth_s;
        const uint8_t* su_base = ws_ptr + static_cast<int64_t>(up_row) * depth_s;

        const uint8_t* next_sg_base = nullptr;
        const uint8_t* next_su_base = nullptr;
        bool next_is_half = false;
        if constexpr (SPLIT_K == 1) {
          if (task + 1 < total_tasks) {
            int nb, np, nsp;
            decode_task(task + 1, nb, np, nsp);
            int ne = ld_global_i32(blocks_ptr + nb);
            next_is_half = (has_half != 0) && (np == full_n);
            int ng = ne * static_cast<int>(full_width) + np * 128;
            next_sg_base = ws_ptr + static_cast<int64_t>(ng) * depth_s;
            next_su_base = ws_ptr + static_cast<int64_t>(ng + static_cast<int>(inter)) * depth_s;
          }
        }

      auto issue_tma_dir = [&](int ks) -> uint32_t {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        // Issue weight TMA FIRST so HBM weight transfers overlap raw UE8M0 scale packing.
        if (lane == 0) {
          uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          if (!is_half) {
            mbar_expect_tx(fb, 2u * 8192u);
            tma_load_2d_hint(w_dst + 0, &w128_tmap, ks * 128, gate_row, fb, w_hint);
            tma_load_2d_hint(w_dst + 16384, &w128_tmap, ks * 128, up_row, fb, w_hint);
          } else {
            mbar_expect_tx(fb, 8192u);
            tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, w_hint);
            tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, w_hint);
          }
        }
        return fb;
      };

      auto commit_slab_dir = [&](uint32_t fb, uint4 sfa0, uint4 sfa1) {
        uint4* sfa = reinterpret_cast<uint4*>(s_sfa_base + stage * SFA_STAGE_BYTES);
        sfa[lane] = sfa0;
        if (!is_half) {
          sfa[32 + lane] = sfa1;
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(fb);
        }
        ++issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      };

      auto run_scalar_slab = [&](int ks) {
        uint32_t fb = issue_tma_dir(ks);
        const uint8_t* sg = sg_base + ks * 4;
        const uint8_t* su = su_base + ks * 4;
        auto rd4 = [&](const uint8_t* base, int row) -> uint32_t {
          return __ldg(reinterpret_cast<const uint32_t*>(
              base + static_cast<int64_t>(row) * depth_s));
        };
        uint4 sfa0, sfa1;
        if (!is_half) {
          sfa0 = make_uint4(
              rd4(sg, lane), rd4(sg, 32 + lane), rd4(sg, 64 + lane), rd4(sg, 96 + lane));
          sfa1 = make_uint4(
              rd4(su, lane), rd4(su, 32 + lane), rd4(su, 64 + lane), rd4(su, 96 + lane));
        } else {
          sfa0 = make_uint4(rd4(sg, lane), rd4(sg, 32 + lane), rd4(su, lane), rd4(su, 32 + lane));
          sfa1 = make_uint4(0u, 0u, 0u, 0u);
        }
        commit_slab_dir(fb, sfa0, sfa1);
      };

      int ks = ks0;
      if (fast_ws16) {
        // Handle any unaligned split-K prefix (`ks & 3 != 0`, e.g. SPLIT_K = 4, 8).
        while (ks < ks1 && (ks & 3) != 0) {
          run_scalar_slab(ks);
          ++ks;
        }
        // Batch 4 consecutive K-slabs per 16-byte `uint4` load (4x fewer LDGs and 4x less L1/L2
        // sector amplification across the 160-byte strided raw scale rows).
        auto rd16 = [&](const uint8_t* base, int row) -> uint4 {
          return __ldg(reinterpret_cast<const uint4*>(
              base + static_cast<int64_t>(row) * depth_s));
        };
        for (; ks + 3 < ks1; ks += 4) {
          uint32_t fb0 = issue_tma_dir(ks);
          const uint8_t* sg = sg_base + ks * 4;
          const uint8_t* su = su_base + ks * 4;
          uint4 wg0 = rd16(sg, lane);
          uint4 wg1 = rd16(sg, 32 + lane);
          uint4 wg2, wg3, wu0, wu1, wu2, wu3;
          if (!is_half) {
            wg2 = rd16(sg, 64 + lane);
            wg3 = rd16(sg, 96 + lane);
            wu0 = rd16(su, lane);
            wu1 = rd16(su, 32 + lane);
            wu2 = rd16(su, 64 + lane);
            wu3 = rd16(su, 96 + lane);
          } else {
            wg2 = rd16(su, lane);
            wg3 = rd16(su, 32 + lane);
            wu0 = make_uint4(0u, 0u, 0u, 0u);
            wu1 = wu0;
            wu2 = wu0;
            wu3 = wu0;
          }
          commit_slab_dir(
              fb0, make_uint4(wg0.x, wg1.x, wg2.x, wg3.x),
              make_uint4(wu0.x, wu1.x, wu2.x, wu3.x));

          if (ks == 24 && depth_s > 128) {
            prefetch_l2(sg_base + static_cast<int64_t>(lane) * depth_s + 128);
            prefetch_l2(sg_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
            if (!is_half) {
              prefetch_l2(sg_base + static_cast<int64_t>(64 + lane) * depth_s + 128);
              prefetch_l2(sg_base + static_cast<int64_t>(96 + lane) * depth_s + 128);
              prefetch_l2(su_base + static_cast<int64_t>(lane) * depth_s + 128);
              prefetch_l2(su_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
              prefetch_l2(su_base + static_cast<int64_t>(64 + lane) * depth_s + 128);
              prefetch_l2(su_base + static_cast<int64_t>(96 + lane) * depth_s + 128);
            } else {
              prefetch_l2(su_base + static_cast<int64_t>(lane) * depth_s + 128);
              prefetch_l2(su_base + static_cast<int64_t>(32 + lane) * depth_s + 128);
            }
          }
          if constexpr (SPLIT_K == 1) {
            if (ks + 8 == ks1 && next_sg_base != nullptr) {
              prefetch_l2(next_sg_base + static_cast<int64_t>(lane) * depth_s);
              prefetch_l2(next_sg_base + static_cast<int64_t>(32 + lane) * depth_s);
              if (!next_is_half) {
                prefetch_l2(next_sg_base + static_cast<int64_t>(64 + lane) * depth_s);
                prefetch_l2(next_sg_base + static_cast<int64_t>(96 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(32 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(64 + lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(96 + lane) * depth_s);
              } else {
                prefetch_l2(next_su_base + static_cast<int64_t>(lane) * depth_s);
                prefetch_l2(next_su_base + static_cast<int64_t>(32 + lane) * depth_s);
              }
            }
          }

          uint32_t fb1 = issue_tma_dir(ks + 1);
          commit_slab_dir(
              fb1, make_uint4(wg0.y, wg1.y, wg2.y, wg3.y),
              make_uint4(wu0.y, wu1.y, wu2.y, wu3.y));
          uint32_t fb2 = issue_tma_dir(ks + 2);
          commit_slab_dir(
              fb2, make_uint4(wg0.z, wg1.z, wg2.z, wg3.z),
              make_uint4(wu0.z, wu1.z, wu2.z, wu3.z));
          uint32_t fb3 = issue_tma_dir(ks + 3);
          commit_slab_dir(
              fb3, make_uint4(wg0.w, wg1.w, wg2.w, wg3.w),
              make_uint4(wu0.w, wu1.w, wu2.w, wu3.w));
        }
      }
      for (; ks < ks1; ++ks) {
        run_scalar_slab(ks);
      }
      }
    }
  } else if (warp == 6) {
    int stage = 0;
    uint32_t empty_phase = 1;
    int issued = 0;
    const int r_sub = lane >> 3;
    const int c16 = lane & 7;
    const bool fast_xs16 =
        ((depth_s & 15) == 0) && ((reinterpret_cast<uintptr_t>(x_scales_ptr) & 15u) == 0u);

    for (int task = 0; task < total_tasks; ++task) {
      int block, pid_n, sp;
      decode_task(task, block, pid_n, sp);
      int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
      int ks1 = (SPLIT_K > 1) ? min(ks0 + slabs_per_split, k_slabs) : k_slabs;
      int slot_base = block * BLOCK_M;
      int tok_lane = -1;
      if (lane < BLOCK_M) {
        int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lane = (rt >= 0) ? (rt / TOP) : -1;
      }

      if constexpr (PACKED) {
        // Warp 4 uses 1D TMA (bypassing L1), so Warp 6 owns L1 exclusively for hot `x_codes` /
        // `x_scales`, precomputing per-row pointers once per task, batching `x_scales` in 16-byte
        // `uint4`s (4x fewer scale LDGs), and issuing `L1::evict_last.L2::256B` loads BEFORE
        // `mbar_wait` to hide gather latency behind `tcgen05` draining the previous stage.
        const uint8_t* x_row_ptr[BLOCK_M / 4];
#pragma unroll
        for (int i = 0; i < BLOCK_M / 4; ++i) {
          int tk = __shfl_sync(0xFFFFFFFFu, tok_lane, i * 4 + r_sub);
          x_row_ptr[i] =
              (tk >= 0) ? (x_codes_ptr + static_cast<int64_t>(tk) * depth + c16 * 16) : nullptr;
        }
        const uint8_t* xs_row_ptr =
            (lane < BLOCK_M && tok_lane >= 0)
                ? (x_scales_ptr + static_cast<int64_t>(tok_lane) * depth_s)
                : nullptr;
        const bool use_xs16 = fast_xs16 && ((ks0 & 3) == 0) && ((ks1 & 3) == 0);
        uint4 xsc_buf = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        for (int ks = ks0; ks < ks1; ++ks) {
          uint4 vs[BLOCK_M / 4];
#pragma unroll
          for (int i = 0; i < BLOCK_M / 4; ++i) {
            const uint8_t* xp = x_row_ptr[i];
            vs[i] = (xp != nullptr) ? ld_global_u4_el256(xp + ks * 128)
                                    : make_uint4(0u, 0u, 0u, 0u);
          }
          uint32_t sc = 0x7F7F7F7Fu;
          if (lane < BLOCK_M) {
            if (use_xs16) {
              const int sub = ks & 3;
              if (sub == 0) {
                xsc_buf = (xs_row_ptr != nullptr)
                              ? ld_global_u4_el256(xs_row_ptr + ks * 4)
                              : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
              }
              sc = (sub == 0) ? xsc_buf.x
                              : ((sub == 1) ? xsc_buf.y : ((sub == 2) ? xsc_buf.z : xsc_buf.w));
            } else if (xs_row_ptr != nullptr) {
              sc = ld_global_u32_el256(xs_row_ptr + ks * 4);
            }
          }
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
            *reinterpret_cast<uint4*>(sad + row * 128 + ((c16 ^ (row & 7)) << 4)) = vs[i];
          }
          if (lane < BLOCK_M) {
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
      } else {
        const uint8_t* x_row_ptr[BLOCK_M / 4];
#pragma unroll
        for (int i = 0; i < BLOCK_M / 4; ++i) {
          int tk = __shfl_sync(0xFFFFFFFFu, tok_lane, i * 4 + r_sub);
          x_row_ptr[i] =
              (tk >= 0) ? (x_codes_ptr + static_cast<int64_t>(tk) * depth + c16 * 16) : nullptr;
        }
        const uint8_t* xs_row_ptr =
            (tok_lane >= 0) ? (x_scales_ptr + static_cast<int64_t>(tok_lane) * depth_s) : nullptr;
        const bool use_xs16 = fast_xs16 && ((ks0 & 3) == 0) && ((ks1 & 3) == 0);
        uint4 xsc_buf = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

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
            const uint8_t* xp = x_row_ptr[i];
            uint4 v = (xp != nullptr) ? ld_global_u4(xp + ks * 128) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sad + row * 128 + ((c16 ^ (row & 7)) << 4)) = v;
          }
          if (lane < BLOCK_M) {
            uint32_t sc;
            if (use_xs16) {
              int sub = ks & 3;
              if (sub == 0) {
                xsc_buf = (xs_row_ptr != nullptr)
                              ? ld_global_u4(xs_row_ptr + ks * 4)
                              : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
              }
              sc = (sub == 0) ? xsc_buf.x
                              : ((sub == 1) ? xsc_buf.y : ((sub == 2) ? xsc_buf.z : xsc_buf.w));
            } else {
              sc = (xs_row_ptr != nullptr) ? ld_global_u32(xs_row_ptr + ks * 4) : 0x7F7F7F7Fu;
            }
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
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = 1;
      int tiles_done = 0;

      for (int task = 0; task < total_tasks; ++task) {
        int block, pid_n, sp;
        decode_task(task, block, pid_n, sp);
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

    for (int task = 0; task < total_tasks; ++task) {
      int block, pid_n, sp;
      decode_task(task, block, pid_n, sp);

      bool is_half = (has_half != 0) && (pid_n == full_n);
      int slot_base = block * BLOCK_M;
      float route_w = 0.0f;
      int rt_valid = 0;
      if (lane < BLOCK_M) {
        int rt = ld_global_i32(order_ptr + slot_base + lane);
        if (rt >= 0) {
          rt_valid = 1;
          if constexpr (SPLIT_K == 1) {
            route_w = __int_as_float(ld_global_i32(
                routes_ptr + static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)));
          }
        }
      }
      uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, rt_valid != 0);
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);

#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        int hsb = slot_base + half * 16;
        uint32_t half_mask = (valid_mask >> (half * 16)) & 0xFFFFu;
        uint32_t gate_addr =
            tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE +
            static_cast<uint32_t>(half * 16);
        float g[16], u[16];
        if (half_mask != 0u) {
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
                : "=f"(u[0]), "=f"(u[1]), "=f"(u[2]), "=f"(u[3]), "=f"(u[4]), "=f"(u[5]),
                  "=f"(u[6]), "=f"(u[7]), "=f"(u[8]), "=f"(u[9]), "=f"(u[10]), "=f"(u[11]),
                  "=f"(u[12]), "=f"(u[13]), "=f"(u[14]), "=f"(u[15])
                : "r"(gate_addr + UP_COL_OFF));
          }
          asm volatile("tcgen05.wait::ld.sync.aligned;");
        }
        if (half == HALVES - 1 && lane == 0) {
          mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
        }
        if constexpr (SPLIT_K > 1) {
          // Only live routes are read by `expert_up_sk_reduce_sm100`; skipping empty padding rows
          // avoids ~90%+ of wasted FP32 partial HBM writes at low BS.
          float* pb = part_ptr + (static_cast<int64_t>(sp) * capacity + hsb) * full_width;
          if (!is_half) {
            int col_g = pid_n * 128 + tid;
            int col_u = static_cast<int>(inter) + col_g;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              if (((half_mask >> m) & 1u) != 0u) {
                pb[static_cast<int64_t>(m) * full_width + col_g] = g[m];
                pb[static_cast<int64_t>(m) * full_width + col_u] = u[m];
              }
            }
          } else {
            int col = (warp < 2) ? (pid_n * 128 + tid)
                                 : (static_cast<int>(inter) + pid_n * 128 + (tid - 64));
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              if (((half_mask >> m) & 1u) != 0u) {
                pb[static_cast<int64_t>(m) * full_width + col] = g[m];
              }
            }
          }
        } else {
          if (!is_half) {
            int scale_col = pid_n * 4 + warp;
            uint8_t* const hs_base = h_scales_ptr + static_cast<int64_t>(hsb) * inter_s + scale_col;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
              if (((half_mask >> m) & 1u) == 0u) {
                s_epi_c[m * 128 + tid] = 0u;
                if (lane == 0) {
                  hs_base[static_cast<int64_t>(m) * inter_s] = ZERO_ROW_SCALE;
                }
              } else {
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
                  hs_base[static_cast<int64_t>(m) * inter_s] = eb;
                }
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
                if (((half_mask >> m) & 1u) != 0u) {
                  s_up[m * 64 + c64] = __float2bfloat16(g[m]);
                }
              }
            }
            asm volatile("bar.sync 1, 128;");
            if (warp < 2) {
              int c64 = warp * 32 + lane;
              int scale_col = pid_n * 4 + warp;
              uint8_t* const hc_base =
                  h_codes_ptr + static_cast<int64_t>(hsb) * inter + pid_n * 128 + c64;
              uint8_t* const hs_base =
                  h_scales_ptr + static_cast<int64_t>(hsb) * inter_s + scale_col;
#pragma unroll
              for (int m = 0; m < 16; ++m) {
                if (((half_mask >> m) & 1u) == 0u) {
                  if ((lane & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(hc_base + static_cast<int64_t>(m) * inter) = 0u;
                  }
                  if (lane == 0) {
                    hs_base[static_cast<int64_t>(m) * inter_s] = ZERO_ROW_SCALE;
                  }
                } else {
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
                  const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&f8));
                  const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                  const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                  const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
                  if ((lane & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(hc_base + static_cast<int64_t>(m) * inter) =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                  }
                  if (lane == 0) {
                    hs_base[static_cast<int64_t>(m) * inter_s] = eb;
                  }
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
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <int TOP, int BLOCK_M, int SPLIT_K>
__global__ void __launch_bounds__(256) expert_up_sk_reduce_kernel(
    const float* __restrict__ part_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t inter,
    float limit,
    int64_t held,
    int64_t capacity) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int64_t inter_s = inter >> 5;
  const bool fast_zero16 =
      ((inter & 15) == 0) && ((reinterpret_cast<uintptr_t>(h_codes_ptr) & 15u) == 0u);
  const int zero_vecs = static_cast<int>(inter >> 4);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  for (int slot = static_cast<int>(blockIdx.x); slot < static_cast<int>(capacity);
       slot += static_cast<int>(gridDim.x)) {
    const int block_exp = ld_global_i32(aligned_ptr + held + capacity + (slot / BLOCK_M));
    if (block_exp < 0) {
      break;
    }
    const int rt = ld_global_i32(aligned_ptr + held + slot);
    if (rt < 0) {
      // Empty padding slot: vectorized 16-byte zero stores + ZERO_ROW_SCALE without reading `part`.
      if (fast_zero16) {
        uint4* dst4 = reinterpret_cast<uint4*>(h_codes_ptr + static_cast<int64_t>(slot) * inter);
        for (int v = tid; v < zero_vecs; v += 256) {
          dst4[v] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        for (int g = warp; g < static_cast<int>(inter_s); g += 8) {
          h_codes_ptr[static_cast<int64_t>(slot) * inter + g * 32 + lane] = 0u;
        }
      }
      for (int g = tid; g < static_cast<int>(inter_s); g += 256) {
        h_scales_ptr[static_cast<int64_t>(slot) * inter_s + g] = ZERO_ROW_SCALE;
      }
    } else {
      const float wm = __int_as_float(ld_global_i32(
          routes_ptr + static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)));
      for (int g = warp; g < static_cast<int>(inter_s); g += 8) {
        int col = g * 32 + lane;
        float gv = 0.0f;
        float uv = 0.0f;
#pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
          const float* row_p = part_ptr + (static_cast<int64_t>(s) * capacity + slot) * full_width;
          gv += ld_global_f32(row_p + col);
          uv += ld_global_f32(row_p + inter + col);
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
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail_up(hlse_expert_up_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <int STAGES, int BLOCK_M>
constexpr size_t expert_up_smem_bytes() {
  const size_t per_stage = 32768u + static_cast<size_t>(BLOCK_M) * 128u + 1024u + 512u;
  // Tail after `s_epi_c`: `(2*STAGES + 4)*8` mbarriers + `8B` `s_tmem_addr[2]` + `<= 48B`
  // `UpSchedule` = `2*STAGES + 4` qwords + `64B` (`74,880 B` for `STAGES=2, BLOCK_M=16`, 3 CTAs/SM).
  const size_t raw = static_cast<size_t>(STAGES) * per_stage + 2048u +
                     static_cast<size_t>(2 * STAGES + 4) * 8u + 64u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

template <Use U, int STAGES, int MIN_CTAS, int SPLIT_K, bool PACKED>
cudaError_t launch_direct_sk_pair(
    int device,
    int kid,
    const hlse_expert_up_call* call,
    const CUtensorMap& w128_tmap,
    const CUtensorMap& w64_tmap,
    const uint8_t* ws_ptr,
    unsigned gemm_grid,
    unsigned red_grid,
    float limit,
    cudaStream_t stream) {
  constexpr size_t kSmem = expert_up_smem_bytes<STAGES, 16>();
  auto k_gemm = expert_up_direct_kernel<HLSE_TOP, 16, STAGES, MIN_CTAS, SPLIT_K, PACKED>;
  const cudaError_t attr_err = ensure_smem(device, kid, k_gemm, kSmem);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  const cudaError_t err = launch_pdl(
      k_gemm,
      dim3(gemm_grid, 1, 1),
      224,
      kSmem,
      stream,
      w128_tmap,
      w64_tmap,
      static_cast<const uint8_t*>(call->codes_ptr),
      static_cast<const uint8_t*>(call->scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(nullptr),
      ws_ptr,
      static_cast<uint8_t*>(nullptr),
      static_cast<uint8_t*>(nullptr),
      static_cast<float*>(call->scratch0_ptr),
      call->inter,
      call->depth,
      0.0f,
      call->held,
      call->capacity,
      call->num_tiles);
  if (err != cudaSuccess) {
    return err;
  }
  return launch_pdl(
      expert_up_sk_reduce_kernel<HLSE_TOP, 16, SPLIT_K>,
      dim3(red_grid, 1, 1),
      256,
      0,
      stream,
      static_cast<const float*>(call->scratch0_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(call->routes_ptr),
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->inter,
      limit,
      call->held,
      call->capacity);
}

// Fused `N_TILE = 64`, `BLOCK_M = 64` packed `ExpertUp` (`STAGES = 4`, `ACC_BUFS = 2`,
// `TMEM_COLS = 256`, `102.25 KiB` SMEM -> `2 CTAs/SM` with `cudaSharedmemCarveoutMaxShared`):
// - Exact `inter / 64` identical tiles (9 tiles for `inter = 576`), zero half-tile tail;
// - Block-major persistent schedule `wid = block * n_tiles64 + nt` runs all 9 N-tiles of each
//   `BM = 64` block concurrently on adjacent CTAs (`~11 MB` active `g_codes` <= 96 MB L2),
//   eliminating 4x HBM re-reads of `g_codes` while retaining multi-block expert weights in L2;
// - Vectorized 128-bit `uint4` (`STG.E.128`) FP8 `h_codes` epilogue (zero byte-wide `STG.E.U8`).
template <int STAGES>
constexpr size_t expert_up_n64_m64_smem_bytes() {
  const size_t raw = static_cast<size_t>(STAGES) * (16384u + 8192u + 512u + 512u) + 2048u +
                     static_cast<size_t>(2 * STAGES + 4) * 8u + 32u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

template <int TOP, int STAGES, int MIN_CTAS>
__global__ void __launch_bounds__(192, MIN_CTAS) expert_up_n64_m64_kernel(
    const __grid_constant__ CUtensorMap w64_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ g_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ ws64_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(ws64_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  static constexpr int BLOCK_M = 64;
  static constexpr int HALVES = 4;
  static constexpr int W_STAGE_BYTES = 16384;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int SFA_STAGE_BYTES = 512;
  static constexpr int SFB_STAGE_BYTES = 512;
  static constexpr uint32_t ACC_STRIDE = 64u;
  static constexpr uint32_t TMEM_SF_BASE = 128u;
  static constexpr int TMEM_COLS = 256;
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BLOCK_M / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + 2048);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 4);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int n_tiles64 = static_cast<int>(inter >> 6);

  if (tid == 32) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 after `g_scales` staging.
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 2u);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1u);
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1u);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("griddepcontrol.wait;" : : : "memory");

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    const int live = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    s_tmem_addr[1] = static_cast<uint32_t>(live);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int total_work = live_blocks * n_tiles64;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int64_t depth_s = depth >> 5;
  const int cta_id = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);

  if (warp == 4) {
    const uint64_t evict_norm = l2_evict_normal();
    int stage = 0;
    uint32_t empty_phase = 1u;
    int issued = 0;
    const bool fast_gs16 =
        ((depth_s & 15) == 0) && ((reinterpret_cast<uintptr_t>(g_scales_ptr) & 15u) == 0u);

    for (int wid = cta_id; wid < total_work; wid += num_ctas) {
      const int block = wid / n_tiles64;
      const int nt = wid - block * n_tiles64;
      const int expert = ld_global_i32(blocks_ptr + block);
      const bool is_shared_expert =
          (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
          (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
      const uint64_t w_hint = is_shared_expert ? evict_norm : L2_EVICT_FIRST;
      const int slot_base = block * BLOCK_M;
      const int gate_row = expert * static_cast<int>(full_width) + nt * 64;
      const int up_row = gate_row + static_cast<int>(inter);
      const uint8_t* ws =
          ws64_ptr +
          (static_cast<int64_t>(expert) * n_tiles64 + nt) * static_cast<int64_t>(k_slabs) * 512;
      const uint8_t* gs_row0 = g_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s;
      const uint8_t* gs_row1 =
          g_scales_ptr + static_cast<int64_t>(slot_base + 32 + lane) * depth_s;

      auto issue_tma = [&](int ks) -> uint32_t {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
        if (lane == 0) {
          const uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          const uint32_t a_dst = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          const uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          const uint64_t hint =
              (is_shared_expert || ((ks & 3) != 3)) ? evict_norm : L2_EVICT_FIRST;
          mbar_expect_tx(fb, 8192u + 512u + static_cast<uint32_t>(A_STAGE_BYTES));
          tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, hint);
          tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, hint);
          tma_load_1d_hint(sfa_dst, ws + static_cast<int64_t>(ks) * 512, 512u, fb, w_hint);
          tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, fb, L2_EVICT_LAST);
        }
        return fb;
      };

      auto commit_sfb = [&](uint32_t fb, uint32_t v0, uint32_t v1) {
        reinterpret_cast<uint4*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane] =
            make_uint4(v0, v1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(fb);
        }
        ++issued;
        if (++stage == STAGES) {
          stage = 0;
          empty_phase ^= 1u;
        }
      };

      int ks = 0;
      if (fast_gs16) {
        for (; ks + 3 < k_slabs; ks += 4) {
          const uint4 g0 = ld_global_u4(gs_row0 + ks * 4);
          const uint4 g1 = ld_global_u4(gs_row1 + ks * 4);
          commit_sfb(issue_tma(ks + 0), g0.x, g1.x);
          commit_sfb(issue_tma(ks + 1), g0.y, g1.y);
          commit_sfb(issue_tma(ks + 2), g0.z, g1.z);
          commit_sfb(issue_tma(ks + 3), g0.w, g1.w);
        }
      }
      for (; ks < k_slabs; ++ks) {
        const uint32_t g0 = ld_global_u32(gs_row0 + ks * 4);
        const uint32_t g1 = ld_global_u32(gs_row1 + ks * 4);
        commit_sfb(issue_tma(ks), g0, g1);
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      int acc_buf = 0;
      int tiles_done = 0;
      uint32_t full_phase = 0u;
      uint32_t acc_empty_phase = 1u;

      for (int wid = cta_id; wid < total_work; wid += num_ctas) {
        if (tiles_done >= 2) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
        }
        const uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
        for (int ks = 0; ks < k_slabs; ++ks) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t sf = TMEM_SF_BASE + static_cast<uint32_t>(stage) * 8u;
          const uint32_t tmem_sfa = tmem_base + sf;
          const uint32_t tmem_sfb = tmem_base + sf + 4u;
          const uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          const uint32_t a_addr = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          const uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          const uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);
          tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(sfa_addr));
          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
          const uint64_t dw = make_smem_desc_sw128(w_addr);
          const uint64_t db = make_smem_desc_sw128(a_addr);
          const int acc_flag = (ks > 0) ? 1 : 0;
          tcgen05_mma_mxf4_f8(td, dw + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(td, dw + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(td, dw + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(td, dw + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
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
    uint32_t acc_full_phase = 0u;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t inter_s = inter >> 5;
    const int c64 = (warp & 1) * 32 + lane;
    const int row_st = c64 >> 2;
    const int vec_st = c64 & 3;
    __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_epi);
    uint8_t* s_epi_c = s_epi;

    for (int wid = cta_id; wid < total_work; wid += num_ctas) {
      const int block = wid / n_tiles64;
      const int nt = wid - block * n_tiles64;
      const int slot_base = block * BLOCK_M;
      float route_w0 = 0.0f;
      int rt_valid0 = 0;
      const int rt0 = ld_global_i32(order_ptr + slot_base + lane);
      if (rt0 >= 0) {
        rt_valid0 = 1;
        route_w0 = __int_as_float(ld_global_i32(
            routes_ptr + static_cast<int64_t>(rt0 / TOP) * (2 * TOP) + TOP + (rt0 % TOP)));
      }
      const uint32_t valid_mask0 = __ballot_sync(0xFFFFFFFFu, rt_valid0 != 0);
      float route_w1 = 0.0f;
      int rt_valid1 = 0;
      const int rt1 = ld_global_i32(order_ptr + slot_base + 32 + lane);
      if (rt1 >= 0) {
        rt_valid1 = 1;
        route_w1 = __int_as_float(ld_global_i32(
            routes_ptr + static_cast<int64_t>(rt1 / TOP) * (2 * TOP) + TOP + (rt1 % TOP)));
      }
      const uint32_t valid_mask1 = __ballot_sync(0xFFFFFFFFu, rt_valid1 != 0);

      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);

#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        const int hsb = slot_base + half * 16;
        const uint32_t half_mask = (half < 2) ? ((valid_mask0 >> (half * 16)) & 0xFFFFu)
                                              : ((valid_mask1 >> ((half - 2) * 16)) & 0xFFFFu);
        const float route_w_cur = (half < 2) ? route_w0 : route_w1;
        const int half_in_32 = half & 1;
        const uint32_t td = tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE +
                            static_cast<uint32_t>(half * 16);
        float d[16];
        if (half_mask != 0u) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
                "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
                "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
              : "r"(td));
        }
        if (half == HALVES - 1 && lane == 0) {
          mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
        }
        if (warp >= 2) {
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (((half_mask >> m) & 1u) != 0u) {
              s_up[m * 64 + c64] = __float2bfloat16(d[m]);
            }
          }
        }
        asm volatile("bar.sync 1, 128;");
        if (warp < 2) {
          const int scale_col = nt * 2 + warp;
          uint8_t* const hs_base = h_scales_ptr + static_cast<int64_t>(hsb) * inter_s + scale_col;
          uint8_t f8_local[16];
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (((half_mask >> m) & 1u) == 0u) {
              f8_local[m] = 0u;
              if (lane == 0) {
                hs_base[static_cast<int64_t>(m) * inter_s] = ZERO_ROW_SCALE;
              }
            } else {
              const float wm = __shfl_sync(0xFFFFFFFFu, route_w_cur, half_in_32 * 16 + m);
              const float gm = fminf(__bfloat162float(__float2bfloat16(d[m])), limit);
              const float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
              const float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
              float am = fabsf(hv);
#pragma unroll
              for (int dd = 16; dd > 0; dd >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, dd));
              }
              am = fmaxf(am, 1e-4f);
              const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
              const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
              __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
              f8_local[m] = *reinterpret_cast<uint8_t*>(&f8);
              if (lane == 0) {
                hs_base[static_cast<int64_t>(m) * inter_s] = eb;
              }
            }
          }
          asm volatile("bar.sync 2, 64;");
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            s_epi_c[m * 64 + c64] = f8_local[m];
          }
          asm volatile("bar.sync 2, 64;");
          *reinterpret_cast<uint4*>(
              h_codes_ptr + static_cast<int64_t>(hsb + row_st) * inter + nt * 64 + vec_st * 16) =
              *reinterpret_cast<const uint4*>(&s_epi_c[row_st * 64 + vec_st * 16]);
        }
        asm volatile("bar.sync 1, 128;");
      }
      if (++acc_buf == 2) {
        acc_buf = 0;
        acc_full_phase ^= 1u;
      }
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <Use U>
cudaError_t launch_gather_up_n64_m64(
    int device,
    int kid,
    const hlse_expert_up_call* call,
    const CUtensorMap& w64_tmap,
    const CUtensorMap& a_tmap,
    const uint8_t* ws64_ptr,
    unsigned up_grid,
    float limit,
    cudaStream_t stream) {
  constexpr size_t kSmem = expert_up_n64_m64_smem_bytes<4>();
  auto k_up = expert_up_n64_m64_kernel<HLSE_TOP, 4, 2>;
  if constexpr (U == Use::kPlan) {
    return ensure_smem(device, kid, k_up, kSmem, /*max_shared=*/true);
  }
  const cudaError_t err = launch_pdl(
      gather_a_kernel<HLSE_TOP, 64>,
      dim3(static_cast<unsigned>(call->num_tiles), 1, 1),
      256,
      0,
      stream,
      static_cast<const uint8_t*>(call->codes_ptr),
      static_cast<const uint8_t*>(call->scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<uint8_t*>(call->scratch0_ptr),
      static_cast<uint8_t*>(call->scratch1_ptr),
      call->depth,
      call->held,
      call->capacity);
  if (err != cudaSuccess) {
    return err;
  }
  const cudaError_t attr_err = ensure_smem(device, kid, k_up, kSmem, /*max_shared=*/true);
  if (attr_err != cudaSuccess) {
    return attr_err;
  }
  return launch_pdl(
      k_up,
      dim3(up_grid, 1, 1),
      192,
      kSmem,
      stream,
      w64_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->scratch1_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(call->routes_ptr),
      ws64_ptr,
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->inter,
      call->depth,
      limit,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <Use U, int BLOCK_M, int STAGES, int MIN_CTAS, bool PACKED>
cudaError_t launch_gather_up_pair(
    int device,
    int kid,
    const hlse_expert_up_call* call,
    const CUtensorMap& w128_tmap,
    const CUtensorMap& w64_tmap,
    const CUtensorMap& a_tmap,
    const uint8_t* ws_ptr,
    unsigned up_grid,
    float limit,
    cudaStream_t stream) {
  constexpr size_t kSmem = expert_up_smem_bytes<STAGES, BLOCK_M>();
  constexpr bool kMaxShared = (BLOCK_M == 128);
  auto k_up = expert_up_kernel<HLSE_TOP, BLOCK_M, STAGES, MIN_CTAS, PACKED>;
  if constexpr (U == Use::kPlan) {
    return ensure_smem(device, kid, k_up, kSmem, kMaxShared);
  }
  const cudaError_t err = launch_pdl(
      gather_a_kernel<HLSE_TOP, BLOCK_M>,
      dim3(static_cast<unsigned>(call->num_tiles), 1, 1),
      256,
      0,
      stream,
      static_cast<const uint8_t*>(call->codes_ptr),
      static_cast<const uint8_t*>(call->scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<uint8_t*>(call->scratch0_ptr),
      static_cast<uint8_t*>(call->scratch1_ptr),
      call->depth,
      call->held,
      call->capacity);
  if (err != cudaSuccess) {
    return err;
  }
  const cudaError_t attr_err = ensure_smem(device, kid, k_up, kSmem, kMaxShared);
  if (attr_err != cudaSuccess) {
    return attr_err;
  }
  return launch_pdl(
      k_up,
      dim3(up_grid, 1, 1),
      192,
      kSmem,
      stream,
      w128_tmap,
      w64_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->scratch1_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(call->routes_ptr),
      ws_ptr,
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->inter,
      call->depth,
      limit,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <int STAGES, int ACC_BUFS, int SPLIT_K, bool DYN>
constexpr size_t expert_up_n64_smem_bytes() {
  constexpr int kWidRing = 4;
  constexpr int kNumMbars = 2 * STAGES + 2 * ACC_BUFS + (DYN ? (2 * kWidRing) : 0);
  constexpr size_t kEpiBytes = (SPLIT_K == 1) ? 2048u : 0u;
  return static_cast<size_t>(STAGES) * (16384u + 2048u + 512u + 512u) + kEpiBytes +
         static_cast<size_t>(kNumMbars) * 8u + 128u;
}

// Unified fused `N_TILE = 64` (64 gate rows `M=0..63` + 64 up rows `M=64..127` in one `M=128`
// `tcgen05` tile) `ExpertUp` for both direct decode (`SPLIT_K == 1`) and low-BS split-K decode
// (`SPLIT_K in {2, 4, 8}`), reading the weight scales the model's load packed in this tile order
// (`[held, inter / 64, depth / 128, 512]`, `moe::up_gate_scales`):
// - Exact `inter / 64` identical tiles (9 tiles for `inter = 576`), zero half-tile imbalance;
// - `W_STAGE = 16 KiB` fits `STAGES = 3` + `ACC_BUFS = 2` (`<= 60,672 B` SMEM, `<= 64` regs, `0`
//   spills) at `3 CTAs/SM` with `cudaSharedmemCarveoutMaxShared`, strictly bounded to `<= 3` CTAs/SM
//   (`<= 384/512` TMEM cols) alongside concurrent `SharedOverlap` (`59,392 B` SMEM);
// - 100% async `cp.async.cg.shared.global` + `cp.async.mbarrier.arrive.noinc` in Warp 6;
// - `L2_PROMOTION_L2_256B` + burst-aligned L2 cache policy (`(ks & 3) != 3 ? normal : evict_first`);
// - Self-resetting `atomicAdd` dynamic work-stealing (`DYN = true`, `SPLIT_K == 1`) with static
//   `step = 0` cold start and zero atomics when `total_work <= gridDim.x`.
template <int TOP, int STAGES, int ACC_BUFS, int MIN_CTAS, int SPLIT_K, bool DYN>
__global__ void __launch_bounds__(224, MIN_CTAS) expert_up_n64_dyn_kernel(
    const __grid_constant__ CUtensorMap w64_tmap,
    const uint8_t* __restrict__ x_codes_ptr,
    const uint8_t* __restrict__ x_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const int32_t* __restrict__ routes_ptr,
    const uint8_t* __restrict__ ws64_ptr,
    uint32_t* __restrict__ work_ctr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    float* __restrict__ part_ptr,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static constexpr int BLOCK_M = 16;
  static constexpr int W_STAGE_BYTES = 16384;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int SFA_STAGE_BYTES = 512;
  static constexpr int SFB_STAGE_BYTES = 512;
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(ACC_BUFS * BLOCK_M);
  static constexpr int TMEM_COLS = 128;
  static constexpr int WID_RING = 4;
  static constexpr int NUM_MBARS = 2 * STAGES + 2 * ACC_BUFS + (DYN ? (2 * WID_RING) : 0);
  static constexpr int EPI_BYTES = (SPLIT_K == 1) ? 2048 : 0;
  static constexpr uint32_t IDESC[4] = {
      0x08840280u,
      0x28840290u,
      0x488402a0u,
      0x688402b0u,
  };

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + STAGES * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  uint8_t* s_epi = s_sfb_base + STAGES * SFB_STAGE_BYTES;
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + EPI_BYTES);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + NUM_MBARS);
  int32_t* s_wid_ring = reinterpret_cast<int32_t*>(s_tmem_addr + 4);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t full_width = 2 * inter;
  const int n_tiles64 = static_cast<int>(inter >> 6);
  const int work_per_block = n_tiles64 * SPLIT_K;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);
  const uint32_t mb_wr = DYN ? smem_u32(&s_mbars[2 * STAGES + 2 * ACC_BUFS]) : 0u;
  const uint32_t mb_wf = DYN ? smem_u32(&s_mbars[2 * STAGES + 2 * ACC_BUFS + WID_RING]) : 0u;

  if (tid == 32) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      // 1 TMA `expect_tx` arrival + 32 Warp-6 `cp.async.mbarrier.arrive.noinc` arrivals.
      mbar_init(mb_full + static_cast<uint32_t>(s) * 8u, 33u);
      mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1u);
    }
#pragma unroll
    for (int b = 0; b < ACC_BUFS; ++b) {
      mbar_init(mb_af + static_cast<uint32_t>(b) * 8u, 1u);
      mbar_init(mb_ae + static_cast<uint32_t>(b) * 8u, 4u);
    }
    if constexpr (DYN) {
#pragma unroll
      for (int r = 0; r < WID_RING; ++r) {
        mbar_init(mb_wr + static_cast<uint32_t>(r) * 8u, 1u);
        mbar_init(mb_wf + static_cast<uint32_t>(r) * 8u, 6u);
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  asm volatile("griddepcontrol.wait;" : : : "memory");

  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    const int live = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    s_tmem_addr[1] = static_cast<uint32_t>(live);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int total_work = live_blocks * work_per_block;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int k_slabs = static_cast<int>(depth >> 7);
  const int slabs_per_split = k_slabs / SPLIT_K;
  const int64_t depth_s = depth >> 5;
  const int num_ctas = static_cast<int>(gridDim.x);
  const int cta_id = static_cast<int>(blockIdx.x);

  auto decode_wid = [&](int wid, int& block, int& nt, int& sp) {
    if constexpr (SPLIT_K == 1) {
      block = wid / n_tiles64;
      nt = wid - block * n_tiles64;
      sp = 0;
    } else {
      block = wid / work_per_block;
      const int rem = wid - block * work_per_block;
      nt = rem / SPLIT_K;
      sp = rem - nt * SPLIT_K;
    }
  };

  auto fetch_wid_consumer = [&](int step) -> int {
    if constexpr (!DYN) {
      if constexpr (SPLIT_K == 1) {
        const int col = ((step & 1) == 0) ? cta_id : (num_ctas - 1 - cta_id);
        return step * num_ctas + col;
      } else {
        return cta_id + step * num_ctas;
      }
    } else {
      if (step == 0) {
        return cta_id;
      }
      const int rseq = step - 1;
      const int slot = rseq & (WID_RING - 1);
      const uint32_t ph = static_cast<uint32_t>((rseq >> 2) & 1);
      if (lane == 0) {
        mbar_wait(mb_wr + static_cast<uint32_t>(slot) * 8u, ph);
      }
      __syncwarp();
      const int w = s_wid_ring[slot];
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(mb_wf + static_cast<uint32_t>(slot) * 8u);
      }
      return w;
    }
  };

  if (warp == 4) {
    if (elect_one()) {
      const uint64_t evict_norm = l2_evict_normal();
      int stage = 0;
      int issued = 0;
      uint32_t empty_phase = 1u;
      for (int step = 0;; ++step) {
        int wid;
        if constexpr (!DYN) {
          if constexpr (SPLIT_K == 1) {
            const int col = ((step & 1) == 0) ? cta_id : (num_ctas - 1 - cta_id);
            wid = step * num_ctas + col;
          } else {
            wid = cta_id + step * num_ctas;
          }
        } else {
          if (step == 0) {
            wid = cta_id;
          } else {
            const int rseq = step - 1;
            const int slot = rseq & (WID_RING - 1);
            if (rseq >= WID_RING) {
              const uint32_t fph = static_cast<uint32_t>(((rseq >> 2) - 1) & 1);
              mbar_wait(mb_wf + static_cast<uint32_t>(slot) * 8u, fph);
            }
            wid = (total_work <= num_ctas)
                      ? total_work
                      : static_cast<int>(num_ctas + atomicAdd(&work_ctr[0], 1u));
            s_wid_ring[slot] = wid;
            mbar_arrive(mb_wr + static_cast<uint32_t>(slot) * 8u);
          }
        }
        if (wid >= total_work) {
          break;
        }
        int block, nt, sp;
        decode_wid(wid, block, nt, sp);
        const int expert = ld_global_i32(blocks_ptr + block);
        const bool is_shared_expert =
            (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
            (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
        const int gate_row = expert * static_cast<int>(full_width) + nt * 64;
        const int up_row = gate_row + static_cast<int>(inter);
        const uint8_t* ws =
            ws64_ptr +
            (static_cast<int64_t>(expert) * n_tiles64 + nt) * static_cast<int64_t>(k_slabs) * 512;
        const int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
        const int ks1 = (SPLIT_K > 1) ? (ks0 + slabs_per_split) : k_slabs;
        for (int ks = ks0; ks < ks1; ++ks) {
          if (issued >= STAGES) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          const uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          const uint32_t sfa_dst = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          // Retain 256B L2 bursts across the 4 consecutive `64 B` slabs (`ks & 3 = 0,1,2`), then
          // mark the final slab (`ks & 3 == 3`) evict-first unless the expert spans peer blocks.
          const uint64_t hint =
              (is_shared_expert || ((ks & 3) != 3)) ? evict_norm : L2_EVICT_FIRST;
          mbar_expect_tx(fb, 8192u + 512u);
          tma_load_2d_hint(w_dst + 0, &w64_tmap, ks * 128, gate_row, fb, hint);
          tma_load_2d_hint(w_dst + 8192, &w64_tmap, ks * 128, up_row, fb, hint);
          tma_load_1d_hint(sfa_dst, ws + static_cast<int64_t>(ks) * 512, 512u, fb, hint);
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
    int issued = 0;
    uint32_t empty_phase = 1u;
    const int r_sub = lane >> 3;
    const int c16 = lane & 7;
    const uint8_t* const x_c16_base = x_codes_ptr + c16 * 16;
    for (int step = 0;; ++step) {
      const int wid = fetch_wid_consumer(step);
      if (wid >= total_work) {
        break;
      }
      int block, nt, sp;
      decode_wid(wid, block, nt, sp);
      const int slot_base = block * BLOCK_M;
      int tok_lane = -1;
      if (lane < BLOCK_M) {
        const int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lane = (rt >= 0) ? (rt / TOP) : -1;
      }
      const uint8_t* xs_ptr =
          (tok_lane >= 0) ? (x_scales_ptr + static_cast<int64_t>(tok_lane) * depth_s) : nullptr;
      uint4 xsc_pack = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

      const int tk0 = __shfl_sync(0xFFFFFFFFu, tok_lane, 0 + r_sub);
      const int tk1 = __shfl_sync(0xFFFFFFFFu, tok_lane, 4 + r_sub);
      const int tk2 = __shfl_sync(0xFFFFFFFFu, tok_lane, 8 + r_sub);
      const int tk3 = __shfl_sync(0xFFFFFFFFu, tok_lane, 12 + r_sub);
      const int sb0 = (tk0 >= 0) ? 16 : 0;
      const int sb1 = (tk1 >= 0) ? 16 : 0;
      const int sb2 = (tk2 >= 0) ? 16 : 0;
      const int sb3 = (tk3 >= 0) ? 16 : 0;
      const uint8_t* xp0 = x_c16_base + static_cast<int64_t>(tk0 >= 0 ? tk0 : 0) * depth;
      const uint8_t* xp1 = x_c16_base + static_cast<int64_t>(tk1 >= 0 ? tk1 : 0) * depth;
      const uint8_t* xp2 = x_c16_base + static_cast<int64_t>(tk2 >= 0 ? tk2 : 0) * depth;
      const uint8_t* xp3 = x_c16_base + static_cast<int64_t>(tk3 >= 0 ? tk3 : 0) * depth;

      const int ks0 = (SPLIT_K > 1) ? (sp * slabs_per_split) : 0;
      const int ks1 = (SPLIT_K > 1) ? (ks0 + slabs_per_split) : k_slabs;
      for (int ks = ks0; ks < ks1; ++ks) {
        if (issued >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
          }
          __syncwarp();
        }
        const int koff = ks * 128;
        const uint32_t sad_u32 = smem_u32(s_a_base + stage * A_STAGE_BYTES);
        cp_async_cg16_zfill(
            sad_u32 + static_cast<uint32_t>((0 + r_sub) * 128 + ((c16 ^ (r_sub & 7)) << 4)),
            xp0 + koff,
            sb0);
        cp_async_cg16_zfill(
            sad_u32 + static_cast<uint32_t>((4 + r_sub) * 128 + ((c16 ^ ((4 + r_sub) & 7)) << 4)),
            xp1 + koff,
            sb1);
        cp_async_cg16_zfill(
            sad_u32 + static_cast<uint32_t>((8 + r_sub) * 128 + ((c16 ^ (r_sub & 7)) << 4)),
            xp2 + koff,
            sb2);
        cp_async_cg16_zfill(
            sad_u32 + static_cast<uint32_t>((12 + r_sub) * 128 + ((c16 ^ ((4 + r_sub) & 7)) << 4)),
            xp3 + koff,
            sb3);

        const int sub = ks & 3;
        uint32_t sc0;
        if ((depth_s & 15) == 0 && (ks0 & 3) == 0) {
          if (sub == 0) {
            xsc_pack = (xs_ptr != nullptr)
                           ? ld_global_u4_el256(xs_ptr + ks * 4)
                           : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
          sc0 = (sub == 0)   ? xsc_pack.x
                : (sub == 1) ? xsc_pack.y
                : (sub == 2) ? xsc_pack.z
                             : xsc_pack.w;
        } else {
          sc0 = (xs_ptr != nullptr) ? ld_global_u32_el256(xs_ptr + ks * 4) : 0x7F7F7F7Fu;
        }
        reinterpret_cast<uint4*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane] =
            make_uint4(sc0, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        cp_async_mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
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
      int acc_buf = 0;
      int tiles_done = 0;
      uint32_t full_phase = 0u;
      uint32_t acc_empty_phase = (ACC_BUFS == 2) ? 1u : 0u;
      for (int step = 0;; ++step) {
        int wid;
        if constexpr (!DYN) {
          if constexpr (SPLIT_K == 1) {
            const int col = ((step & 1) == 0) ? cta_id : (num_ctas - 1 - cta_id);
            wid = step * num_ctas + col;
          } else {
            wid = cta_id + step * num_ctas;
          }
        } else {
          if (step == 0) {
            wid = cta_id;
          } else {
            const int rseq = step - 1;
            const int slot = rseq & (WID_RING - 1);
            const uint32_t ph = static_cast<uint32_t>((rseq >> 2) & 1);
            mbar_wait(mb_wr + static_cast<uint32_t>(slot) * 8u, ph);
            wid = s_wid_ring[slot];
            mbar_arrive(mb_wf + static_cast<uint32_t>(slot) * 8u);
          }
        }
        if (wid >= total_work) {
          break;
        }
        if (tiles_done >= ACC_BUFS) {
          mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
          if constexpr (ACC_BUFS == 1) {
            acc_empty_phase ^= 1u;
          }
        }
        const uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
        const int n_slabs = (SPLIT_K > 1) ? slabs_per_split : k_slabs;
        for (int s_i = 0; s_i < n_slabs; ++s_i) {
          mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t sf = TMEM_SF_BASE + static_cast<uint32_t>(stage) * 8u;
          const uint32_t tmem_sfa = tmem_base + sf;
          const uint32_t tmem_sfb = tmem_base + sf + 4u;
          const uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
          const uint32_t a_addr = smem_u32(s_a_base + stage * A_STAGE_BYTES);
          const uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
          const uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);
          tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(sfa_addr));
          tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
          const uint64_t dw = make_smem_desc_sw128(w_addr);
          const uint64_t db = make_smem_desc_sw128(a_addr);
          const int acc_flag = (s_i > 0) ? 1 : 0;
          tcgen05_mma_mxf4_f8(td, dw + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, acc_flag);
          tcgen05_mma_mxf4_f8(td, dw + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(td, dw + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
          tcgen05_mma_mxf4_f8(td, dw + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
          tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
          if (++stage == STAGES) {
            stage = 0;
            full_phase ^= 1u;
          }
        }
        tcgen05_commit(mb_af + static_cast<uint32_t>(acc_buf) * 8u);
        ++tiles_done;
        if constexpr (ACC_BUFS == 2) {
          if (++acc_buf == 2) {
            acc_buf = 0;
            acc_empty_phase ^= 1u;
          }
        }
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t acc_full_phase = 0u;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t inter_s = inter >> 5;
    const int c64 = (warp & 1) * 32 + lane;
    const int row_st = c64 >> 2;
    const int vec_st = c64 & 3;
    __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_epi);
    uint8_t* s_epi_c = s_epi;
    for (int step = 0;; ++step) {
      const int wid = fetch_wid_consumer(step);
      if (wid >= total_work) {
        break;
      }
      int block, nt, sp;
      decode_wid(wid, block, nt, sp);
      const int slot_base = block * BLOCK_M;
      float route_w = 0.0f;
      int rt_valid = 0;
      if (lane < BLOCK_M) {
        const int rt = ld_global_i32(order_ptr + slot_base + lane);
        if (rt >= 0) {
          rt_valid = 1;
          if constexpr (SPLIT_K == 1) {
            route_w = __int_as_float(ld_global_i32(
                routes_ptr + static_cast<int64_t>(rt / TOP) * (2 * TOP) + TOP + (rt % TOP)));
          }
        }
      }
      const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, rt_valid != 0);
      mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);
      if constexpr (ACC_BUFS == 1) {
        acc_full_phase ^= 1u;
      }

      const uint32_t td = tmem_base + my_row_tmem + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
      float d[16];
      if (valid_mask != 0u) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
              "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
              "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
            : "r"(td));
      }
      if (lane == 0) {
        mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
      }

      if constexpr (SPLIT_K > 1) {
        // Warps 0..1 hold gate columns `[nt*64 .. nt*64+64)`; warps 2..3 hold up columns
        // `[inter + nt*64 .. inter + nt*64+64)`. Matches `expert_up_sk_reduce_kernel` layout.
        float* pb = part_ptr + (static_cast<int64_t>(sp) * capacity + slot_base) * full_width;
        const int col = (warp < 2) ? (nt * 64 + tid)
                                   : (static_cast<int>(inter) + nt * 64 + (tid - 64));
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (((valid_mask >> m) & 1u) != 0u) {
            pb[static_cast<int64_t>(m) * full_width + col] = d[m];
          }
        }
      } else {
        if (warp >= 2) {
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (((valid_mask >> m) & 1u) != 0u) {
              s_up[m * 64 + c64] = __float2bfloat16(d[m]);
            }
          }
        }
        asm volatile("bar.sync 1, 128;");
        if (warp < 2) {
          const int scale_col = nt * 2 + warp;
          uint8_t* const hs_base =
              h_scales_ptr + static_cast<int64_t>(slot_base) * inter_s + scale_col;
          uint8_t f8_local[16];
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (((valid_mask >> m) & 1u) == 0u) {
              f8_local[m] = 0u;
              if (lane == 0) {
                hs_base[static_cast<int64_t>(m) * inter_s] = ZERO_ROW_SCALE;
              }
            } else {
              const float wm = __shfl_sync(0xFFFFFFFFu, route_w, m);
              const float gm = fminf(__bfloat162float(__float2bfloat16(d[m])), limit);
              const float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
              const float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um * wm));
              float am = fabsf(hv);
#pragma unroll
              for (int dd = 16; dd > 0; dd >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, dd));
              }
              am = fmaxf(am, 1e-4f);
              const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
              const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
              __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
              f8_local[m] = *reinterpret_cast<uint8_t*>(&f8);
              if (lane == 0) {
                hs_base[static_cast<int64_t>(m) * inter_s] = eb;
              }
            }
          }
          asm volatile("bar.sync 2, 64;");
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            s_epi_c[m * 64 + c64] = f8_local[m];
          }
          asm volatile("bar.sync 2, 64;");
          *reinterpret_cast<uint4*>(
              h_codes_ptr + static_cast<int64_t>(slot_base + row_st) * inter + nt * 64 +
              vec_st * 16) = *reinterpret_cast<const uint4*>(&s_epi_c[row_st * 64 + vec_st * 16]);
        }
        asm volatile("bar.sync 1, 128;");
      }
      if constexpr (ACC_BUFS == 2) {
        if (++acc_buf == 2) {
          acc_buf = 0;
          acc_full_phase ^= 1u;
        }
      }
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing dependents via PDL. When `DYN` is true, `work_ctr`
  // is a per-layer temporary zeroed by the preceding router gate (`counters[32]`), so no exit
  // self-reset atomic or GPU-wide fence is needed before `griddepcontrol.launch_dependents`.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

// The fused `N_TILE = 64` kernel without a depth split (mode 0): each tile's SwiGLU and E4M3
// quantization run in its own epilogue. When `call->scratch1_ptr` holds the caller's pre-zeroed
// `counters` temporary (`[64] U32`), runs with `DYN = true` over `counters[32]` (slot `kid + 4`).
template <Use U>
cudaError_t launch_n64_direct(
    int device,
    int kid,
    const hlse_expert_up_call* call,
    const CUtensorMap& w64_tmap_256,
    const uint8_t* ws64_ptr,
    unsigned grid,
    float limit,
    cudaStream_t stream) {
  if (call->scratch1_ptr != nullptr) {
    constexpr size_t kSmem = expert_up_n64_smem_bytes<3, 2, 1, true>();
    auto k_n64 = expert_up_n64_dyn_kernel<HLSE_TOP, 3, 2, 3, 1, true>;
    const cudaError_t err = ensure_smem(device, kid + 4, k_n64, kSmem, /*max_shared=*/true);
    if (err != cudaSuccess || U == Use::kPlan) {
      return err;
    }
    return launch_pdl(
        k_n64,
        dim3(grid, 1, 1),
        224,
        kSmem,
        stream,
        w64_tmap_256,
        static_cast<const uint8_t*>(call->codes_ptr),
        static_cast<const uint8_t*>(call->scales_ptr),
        static_cast<const int32_t*>(call->aligned_ptr),
        static_cast<const int32_t*>(call->routes_ptr),
        ws64_ptr,
        static_cast<uint32_t*>(call->scratch1_ptr) + 32,
        static_cast<uint8_t*>(call->h_codes_ptr),
        static_cast<uint8_t*>(call->h_scales_ptr),
        static_cast<float*>(nullptr),
        call->inter,
        call->depth,
        limit,
        call->held,
        call->capacity,
        call->num_tiles);
  }
  constexpr size_t kSmem = expert_up_n64_smem_bytes<3, 2, 1, false>();
  auto k_n64 = expert_up_n64_dyn_kernel<HLSE_TOP, 3, 2, 3, 1, false>;
  const cudaError_t err = ensure_smem(device, kid, k_n64, kSmem, /*max_shared=*/true);
  if (err != cudaSuccess || U == Use::kPlan) {
    return err;
  }
  return launch_pdl(
      k_n64,
      dim3(grid, 1, 1),
      224,
      kSmem,
      stream,
      w64_tmap_256,
      static_cast<const uint8_t*>(call->codes_ptr),
      static_cast<const uint8_t*>(call->scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(call->routes_ptr),
      ws64_ptr,
      static_cast<uint32_t*>(nullptr),
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      static_cast<float*>(nullptr),
      call->inter,
      call->depth,
      limit,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <Use U, int SPLIT_K>
cudaError_t launch_n64_sk_pair(
    int device,
    int kid,
    const hlse_expert_up_call* call,
    const CUtensorMap& w64_tmap_256,
    const uint8_t* ws64_ptr,
    unsigned gemm_grid,
    unsigned red_grid,
    float limit,
    cudaStream_t stream) {
  cudaError_t err = cudaSuccess;
  if (call->scratch1_ptr != nullptr) {
    constexpr size_t kSmem = expert_up_n64_smem_bytes<3, 2, SPLIT_K, true>();
    auto k_sk = expert_up_n64_dyn_kernel<HLSE_TOP, 3, 2, 3, SPLIT_K, true>;
    err = ensure_smem(device, kid + 4, k_sk, kSmem, /*max_shared=*/true);
    if (err != cudaSuccess || U == Use::kPlan) {
      return err;
    }
    err = launch_pdl(
        k_sk,
        dim3(gemm_grid, 1, 1),
        224,
        kSmem,
        stream,
        w64_tmap_256,
        static_cast<const uint8_t*>(call->codes_ptr),
        static_cast<const uint8_t*>(call->scales_ptr),
        static_cast<const int32_t*>(call->aligned_ptr),
        static_cast<const int32_t*>(call->routes_ptr),
        ws64_ptr,
        static_cast<uint32_t*>(call->scratch1_ptr) + 32,
        static_cast<uint8_t*>(call->h_codes_ptr),
        static_cast<uint8_t*>(call->h_scales_ptr),
        static_cast<float*>(call->scratch0_ptr),
        call->inter,
        call->depth,
        limit,
        call->held,
        call->capacity,
        call->num_tiles);
  } else {
    constexpr size_t kSmem = expert_up_n64_smem_bytes<3, 2, SPLIT_K, false>();
    auto k_sk = expert_up_n64_dyn_kernel<HLSE_TOP, 3, 2, 3, SPLIT_K, false>;
    err = ensure_smem(device, kid, k_sk, kSmem, /*max_shared=*/true);
    if (err != cudaSuccess || U == Use::kPlan) {
      return err;
    }
    err = launch_pdl(
        k_sk,
        dim3(gemm_grid, 1, 1),
        224,
        kSmem,
        stream,
        w64_tmap_256,
        static_cast<const uint8_t*>(call->codes_ptr),
        static_cast<const uint8_t*>(call->scales_ptr),
        static_cast<const int32_t*>(call->aligned_ptr),
        static_cast<const int32_t*>(call->routes_ptr),
        ws64_ptr,
        static_cast<uint32_t*>(nullptr),
        static_cast<uint8_t*>(call->h_codes_ptr),
        static_cast<uint8_t*>(call->h_scales_ptr),
        static_cast<float*>(call->scratch0_ptr),
        call->inter,
        call->depth,
        limit,
        call->held,
        call->capacity,
        call->num_tiles);
  }
  if (err != cudaSuccess) {
    return err;
  }
  auto k_red = expert_up_sk_reduce_kernel<HLSE_TOP, 16, SPLIT_K>;
  return launch_pdl(
      k_red,
      dim3(red_grid, 1, 1),
      256,
      0,
      stream,
      static_cast<const float*>(call->scratch0_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const int32_t*>(call->routes_ptr),
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->inter,
      limit,
      call->held,
      call->capacity);
}

// Checks the call and dispatches it to the kernel instances (and their per-device slots) its mode,
// block rows, split and scale layout select, which `U` plans or launches. A call of no tiles does
// nothing.
template <Use U>
int32_t use_expert_up(hlse_expert_up_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->num_tiles <= 0 || call->capacity <= 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail_up(call, "expert_up_native: invalid CUDA device");
  }

  if (call->codes_ptr == nullptr || call->scales_ptr == nullptr || call->aligned_ptr == nullptr ||
      call->routes_ptr == nullptr || call->w_ptr == nullptr || call->ws_raw_ptr == nullptr ||
      call->h_codes_ptr == nullptr || call->h_scales_ptr == nullptr) {
    return fail_up(call, "expert_up_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 31u) != 0u) {
    return fail_up(call, "expert_up_native: weight pointer must be 32-byte aligned");
  }
  if (call->held <= 0 || call->inter < 128 || (call->inter & 63) != 0 || call->depth < 128 ||
      (call->depth & 127) != 0 || call->grid_blocks <= 0) {
    return fail_up(call, "expert_up_native: invalid shape or grid");
  }

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  constexpr bool encoding = U == Use::kLaunch;
  const uint64_t total_w_rows = static_cast<uint64_t>(call->held * (2 * call->inter));
  const uint64_t w_stride = static_cast<uint64_t>(call->depth >> 1);
  CUtensorMap w128_tmap{};
  if (encoding && !encode_tmap_u4_2d(
                      &w128_tmap,
                      call->w_ptr,
                      static_cast<uint64_t>(call->depth),
                      total_w_rows,
                      w_stride,
                      128u,
                      128u)) {
    return fail_up(call, "expert_up_native: cuTensorMapEncodeTiled failed for w128");
  }
  // The 64-row box map. Every kernel that reads it expects 64 rows (4096 bytes) per load. The
  // 64-column tail tile (`inter / 64` odd) reads it, and so does every full tile of the packed
  // gather kernel (`expert_up_kernel` with packed scales), which loads each 128-row operand tile
  // as two 64-row boxes. So it is encoded for every width. A 128-row box in its place delivers
  // twice the bytes the stage's `expect_tx` counts, and the full barrier never completes.
  CUtensorMap w64_tmap{};
  if (encoding && !encode_tmap_u4_2d(
                      &w64_tmap,
                      call->w_ptr,
                      static_cast<uint64_t>(call->depth),
                      total_w_rows,
                      w_stride,
                      128u,
                      64u,
                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
    return fail_up(call, "expert_up_native: cuTensorMapEncodeTiled failed for w64");
  }

  // The UE8M0 up/gate scales, in the layout this module is built for
  // (`HLSE_UP_PACKED_SCALES`): the checkpoint's rows `[held, 2*inter, depth/32]`, which each
  // CTA gathers per row, or the 512-byte slabs `[held, inter/64, depth/128, 512]` the model's
  // load arranged (`moe::up_gate_scales`: per 64 output columns, those gate rows then the
  // matching up rows), which one thread copies per k-slab with a 1D TMA. The packed decode
  // kernels run one tile per slab; the gather kernel's 128-column tiles take two slabs each. The
  // packed kernels hold fewer stage arrivals and run 3 CTAs/SM over the whole grid (the gather
  // kernel at `block_m == 16`; `block_m == 32` runs 1 CTA/SM); the raw ones, which spend
  // registers on the gathers, are capped at 2 CTAs/SM.
  constexpr bool packed = HLSE_UP_PACKED_SCALES != 0;
  const uint8_t* ws_ptr = static_cast<const uint8_t*>(call->ws_raw_ptr);
  const int sms = hlse_device::sm_count(device);
  if (sms <= 0) {
    return fail_up(call, "expert_up_native: cannot read the device's multiprocessor count");
  }
  const int64_t raw_cap_16 = static_cast<int64_t>(2 * sms);
  const unsigned gemm_grid_16 = static_cast<unsigned>(
      (packed || call->grid_blocks < raw_cap_16) ? call->grid_blocks : raw_cap_16);

  const float limit = bits_to_f32(call->limit_bits);
  cudaError_t err = cudaSuccess;

  // Packed decode (modes 0 and 1, `block_m == 16`): the fused `N_TILE = 64` kernels, each tile one
  // 128-row MMA over 64 gate rows and the 64 matching up rows, whose scales are one 512-byte slab
  // per k-slab in the load's order (`[held, inter / 64, depth / 128, 512]`). 3 CTAs/SM need the
  // largest shared-memory carveout. Mode 0 runs `SPLIT_K = 1`; mode 1 splits the depth
  // (`split_k` in {2, 4, 8}, chosen by the caller from the N64 tile count) and reduces after.
  if constexpr (packed) {
    if ((call->mode == 0 || call->mode == 1) && call->block_m == 16) {
      CUtensorMap w64_tmap_256{};
      if (encoding && !encode_tmap_u4_2d(
                          &w64_tmap_256,
                          call->w_ptr,
                          static_cast<uint64_t>(call->depth),
                          total_w_rows,
                          w_stride,
                          128u,
                          64u,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
        return fail_up(call, "expert_up_native: cuTensorMapEncodeTiled failed for w64_256");
      }
      const unsigned grid = static_cast<unsigned>(call->grid_blocks);
      if (call->mode == 0) {
        err = launch_n64_direct<U>(device, 12, call, w64_tmap_256, ws_ptr, grid, limit, stream);
      } else {
        if (call->scratch0_ptr == nullptr) {
          return fail_up(call, "expert_up_native: split-K mode requires a part buffer");
        }
        if (call->split_k <= 0 || ((call->depth >> 7) % call->split_k) != 0) {
          return fail_up(call, "expert_up_native: split_k must evenly divide depth / 128");
        }
        const int64_t red_cap = static_cast<int64_t>(6 * sms);
        const unsigned red_grid =
            static_cast<unsigned>((call->capacity < red_cap) ? call->capacity : red_cap);
        switch (call->split_k) {
          case 2:
            err = launch_n64_sk_pair<U, 2>(
                device, 13, call, w64_tmap_256, ws_ptr, grid, red_grid, limit, stream);
            break;
          case 4:
            err = launch_n64_sk_pair<U, 4>(
                device, 14, call, w64_tmap_256, ws_ptr, grid, red_grid, limit, stream);
            break;
          case 8:
            err = launch_n64_sk_pair<U, 8>(
                device, 15, call, w64_tmap_256, ws_ptr, grid, red_grid, limit, stream);
            break;
          default:
            return fail_up(call, "expert_up_native: unsupported split_k (expected 2, 4 or 8)");
        }
      }
      if (err != cudaSuccess) {
        return fail_up(call, cudaGetErrorString(err));
      }
      return 0;
    }
  }

  if (call->mode == 0) {
    if (call->block_m != 16) {
      return fail_up(call, "expert_up_native: direct mode requires block_m == 16");
    }
    // Checkpoint-order scales (packed decode returned above): 3 stages at 2 CTAs/SM.
    constexpr int kStages = 3;
    constexpr int kMinCtas = 2;
    constexpr size_t kSmem = expert_up_smem_bytes<kStages, 16>();
    auto k_dir = expert_up_direct_kernel<HLSE_TOP, 16, kStages, kMinCtas, 1, false>;
    err = ensure_smem(device, 0, k_dir, kSmem);
    if (err == cudaSuccess && U == Use::kLaunch) {
      err = launch_pdl(
          k_dir,
          dim3(gemm_grid_16, 1, 1),
          224,
          kSmem,
          stream,
          w128_tmap,
          w64_tmap,
          static_cast<const uint8_t*>(call->codes_ptr),
          static_cast<const uint8_t*>(call->scales_ptr),
          static_cast<const int32_t*>(call->aligned_ptr),
          static_cast<const int32_t*>(call->routes_ptr),
          ws_ptr,
          static_cast<uint8_t*>(call->h_codes_ptr),
          static_cast<uint8_t*>(call->h_scales_ptr),
          static_cast<float*>(nullptr),
          call->inter,
          call->depth,
          limit,
          call->held,
          call->capacity,
          call->num_tiles);
    }
  } else if (call->mode == 1) {
    if (call->block_m != 16 || call->scratch0_ptr == nullptr) {
      return fail_up(call, "expert_up_native: split-K mode requires block_m == 16 and part buffer");
    }
    if (call->split_k <= 0 || ((call->depth >> 7) % call->split_k) != 0) {
      return fail_up(call, "expert_up_native: split_k must evenly divide depth / 128");
    }
    const int64_t red_cap = static_cast<int64_t>(6 * sms);
    const unsigned red_grid = static_cast<unsigned>(
        (call->capacity < red_cap) ? call->capacity : red_cap);
    constexpr int kStages = 3;
    constexpr int kMinCtas = 2;
    switch (call->split_k) {
      case 2:
        err = launch_direct_sk_pair<U, kStages, kMinCtas, 2, false>(
            device, 1, call, w128_tmap, w64_tmap, ws_ptr, gemm_grid_16, red_grid,
            limit, stream);
        break;
      case 4:
        err = launch_direct_sk_pair<U, kStages, kMinCtas, 4, false>(
            device, 2, call, w128_tmap, w64_tmap, ws_ptr, gemm_grid_16, red_grid,
            limit, stream);
        break;
      case 8:
        err = launch_direct_sk_pair<U, kStages, kMinCtas, 8, false>(
            device, 3, call, w128_tmap, w64_tmap, ws_ptr, gemm_grid_16, red_grid,
            limit, stream);
        break;
      default:
        return fail_up(call, "expert_up_native: unsupported split_k (expected 2, 4, or 8)");
    }
  } else if (call->mode == 2) {
    if (call->scratch0_ptr == nullptr || call->scratch1_ptr == nullptr) {
      return fail_up(call, "expert_up_native: gather mode requires g_codes and g_scales buffers");
    }
    if ((reinterpret_cast<uintptr_t>(call->scratch0_ptr) & 15u) != 0u) {
      return fail_up(call, "expert_up_native: g_codes pointer must be 16-byte aligned");
    }
    if (call->block_m != 16 && call->block_m != 32 && call->block_m != 64) {
      return fail_up(call, "expert_up_native: gather mode requires block_m in {16, 32, 64}");
    }
    CUtensorMap a_tmap{};
    if (encoding && !encode_tmap_u8_2d(
                        &a_tmap,
                        call->scratch0_ptr,
                        static_cast<uint64_t>(call->depth),
                        static_cast<uint64_t>(call->capacity),
                        static_cast<uint64_t>(call->depth),
                        128u,
                        static_cast<uint32_t>(call->block_m))) {
      return fail_up(call, "expert_up_native: cuTensorMapEncodeTiled failed for g_codes");
    }
    if (call->block_m == 16) {
      // Packed: 2 pipeline stages at 3 CTAs/SM over the caller's whole grid; raw: 3 stages at
      // 2 CTAs/SM (`gemm_grid_16` caps the raw grid at two CTAs per SM).
      constexpr int kStages = packed ? 2 : 3;
      constexpr int kMinCtas = packed ? 3 : 2;
      err = launch_gather_up_pair<U, 16, kStages, kMinCtas, packed>(
          device, packed ? 10 : 4, call, w128_tmap, w64_tmap, a_tmap, ws_ptr, gemm_grid_16, limit,
          stream);
    } else if (call->block_m == 32) {
      const unsigned up_grid_32 = static_cast<unsigned>(call->grid_blocks);
      err = launch_gather_up_pair<U, 32, 4, 1, packed>(
          device, packed ? 11 : 5, call, w128_tmap, w64_tmap, a_tmap, ws_ptr, up_grid_32, limit,
          stream);
    } else if constexpr (packed) {
      const unsigned up_grid_64 = static_cast<unsigned>(call->grid_blocks);
      err = launch_gather_up_n64_m64<U>(
          device, 21, call, w64_tmap, a_tmap, ws_ptr, up_grid_64, limit, stream);
    } else {
      const unsigned up_grid_64 = static_cast<unsigned>(call->grid_blocks);
      err = launch_gather_up_pair<U, 64, 4, 1, false>(
          device, 20, call, w128_tmap, w64_tmap, a_tmap, ws_ptr, up_grid_64, limit, stream);
    }
  } else {
    return fail_up(call, "expert_up_native: mode must be 0, 1, or 2");
  }
  if (err != cudaSuccess) {
    return fail_up(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_expert_up_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_expert_up<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It reads the device's multiprocessor
/// count into its per-device cache and raises the dynamic shared memory (and carveout) of the
/// kernel instances the call selects (once per device and instance); it runs nothing on the
/// device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(const hlse_expert_up_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_expert_up_call*>(call);
  return use_expert_up<Use::kPlan>(reported, raw_stream);
}
#endif  // HLSE_NATIVE_EXPERT_UP

// ============================================================================
// 4. Native 6-warp ALL-TMA persistent `tcgen05` Expert Down (raw WS):
//    - Mode 0: `N=256` (`expert_dn_kernel`) writing `[tokens * top, width]`
//      BF16 `products` (BS=1..16 `SharedOverlap` + prefill `tile == 32`).
//    - Mode 1/2: 5-stage 2-CTA/SM `S5C2` `N=128` (`expert_dn_accum_v3_kernel`,
//      `depth == 576`, `BLOCK_M == 16`, disjoint SMEM `s_epi_f`, runtime
//      `live_blocks` `n_chunk` selector) accumulating directly into L2-hot
//      FP32 `accum_ptr[tokens, width]` via hardware `REDG.E.ADD.F32x4`, plus
//      fused coherent PDL `cast_f32_to_bf16_kernel` when `mode == 1`.
//    All variants use host-encoded `16U4_ALIGN16B` `__grid_constant__
//    CUtensorMap`s (`w_tmap` + `w_tail_tmap` + `a_tmap`), zero `tmap_ws`,
//    zero dynamic `LDG.E.CONSTANT`, `dealloc < preexit`, zero stack/spills!
// ============================================================================
#ifdef HLSE_NATIVE_EXPERT_DN

typedef struct hlse_expert_dn_call {
  const void* h_codes_ptr;
  const void* h_scales_ptr;
  const void* aligned_ptr;
  const void* w_ptr;
  const void* ws_raw_ptr;
  void* accum_ptr;
  void* out_ptr;
  int64_t width;
  int64_t depth;
  int64_t held;
  int64_t capacity;
  int64_t num_tiles;
  int64_t block_m;
  int64_t grid_blocks;
  int64_t top;
  int64_t tokens;
  int64_t mode;
  char error[512];
} hlse_expert_dn_call;

static_assert(sizeof(hlse_expert_dn_call) == 648,
              "hlse_expert_dn_call size must match moe_sm100_build.py");
static_assert(offsetof(hlse_expert_dn_call, error) == 136,
              "hlse_expert_dn_call::error offset must match metadata.json");

namespace {

__device__ __forceinline__ float4 ld_global_f32x4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void red_global_add_v4_f32(float* dst, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

// Picks the exact divisor `nc` of `n_tiles_128` (40 for `width = 5120`) that minimizes worst-case
// CTA wave cost `waves * (10 * nc + 3)` on the actual runtime `live_blocks` and `grid_x`, trading
// 10 KB resident activation loads (`~0.3` N-tile weight cost) against tail-wave imbalance.
__device__ __forceinline__ int pick_dn_v3_n_chunk(int live_blocks, int n_tiles_128, int grid_x) {
  if (live_blocks <= 0 || grid_x <= 0 || n_tiles_128 <= 1) {
    return (n_tiles_128 > 0) ? n_tiles_128 : 1;
  }
  static constexpr int kCands[8] = {1, 2, 4, 5, 8, 10, 20, 40};
  int best_nc = 1;
  int64_t best_cost = (1LL << 60);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int nc = kCands[i];
    if (nc <= n_tiles_128 && (n_tiles_128 % nc) == 0) {
      int64_t work = static_cast<int64_t>(live_blocks) * (n_tiles_128 / nc);
      int64_t waves = (work + grid_x - 1) / grid_x;
      int64_t cost = waves * static_cast<int64_t>(10 * nc + 3);
      if (cost <= best_cost) {
        best_cost = cost;
        best_nc = nc;
      }
    }
  }
  if (n_tiles_128 > 40) {
    int64_t waves = (static_cast<int64_t>(live_blocks) + grid_x - 1) / grid_x;
    int64_t cost = waves * static_cast<int64_t>(10 * n_tiles_128 + 3);
    if (cost <= best_cost) {
      best_nc = n_tiles_128;
    }
  }
  return best_nc;
}
#endif

template <int BLOCK_M, int STAGES, int MIN_CTAS, bool OUT_F32 = false>
__global__ void __launch_bounds__(192, MIN_CTAS) expert_dn_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap w_tail_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ h_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_raw_ptr,
    void* __restrict__ out_ptr,
    int64_t width,
    int64_t depth,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(w_ptr);
  HLSE_PDL_CONSTANT(ws_raw_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(depth);
  static constexpr int HALVES = BLOCK_M / 16;

  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BLOCK_M / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  static constexpr int W_STAGE_BYTES = 32768;
  static constexpr int A_STAGE_BYTES = BLOCK_M * 128;
  static constexpr int A_SLOTS = (STAGES > 5) ? STAGES : 5;
  static constexpr int SFA_STAGE_BYTES = 1024;
  static constexpr int SFB_STAGE_BYTES = 512;
  static constexpr int W_TX_BYTES = 2 * 8192;
  static constexpr int TX_BYTES = W_TX_BYTES + A_STAGE_BYTES;

  static constexpr int ACC_BUFS = (BLOCK_M == 128) ? 1 : 2;
  static constexpr uint32_t NS_COL_OFF = static_cast<uint32_t>(BLOCK_M);
  static constexpr uint32_t ACC_STRIDE = static_cast<uint32_t>(2 * BLOCK_M);
  static constexpr uint32_t TMEM_SF_BASE = static_cast<uint32_t>(ACC_BUFS * 2 * BLOCK_M);
  static constexpr uint32_t TMEM_SFB_RES_BASE =
      TMEM_SF_BASE + static_cast<uint32_t>(STAGES * 8);
  static constexpr int TMEM_COLS =
      (BLOCK_M >= 64) ? 512 : ((BLOCK_M == 32) ? 256 : 128);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_base = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_base + A_SLOTS * A_STAGE_BYTES;
  uint8_t* s_sfb_base = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  // Halved 8-row `s_epi` (`2048 B`) frees SMEM for 5 resident `s_a` slabs while keeping
  // `115,328 B x 2 = 225.25 KiB <= 227 KiB` (full 2 CTAs/SM occupancy at `BLOCK_M = 16`).
  __nv_bfloat16* s_epi =
      reinterpret_cast<__nv_bfloat16*>(s_sfb_base + STAGES * SFB_STAGE_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + 1024);
  // 2*STAGES + 5 mbarriers: full[S], empty[S], acc_full[2], acc_empty[2], last_row_guard[1].
  // `s_tmem_addr[0..2]` holds `tmem_base`, `live_blocks`, and `strip_g` (12 B <= 16 B reserved).
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 5);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int full_k_slabs = static_cast<int>(depth >> 7);
  const int has_tail_k = static_cast<int>((depth >> 6) & 1);
  const int k_slabs = full_k_slabs + has_tail_k;
  const int64_t depth_s = depth >> 5;
  const int64_t w_stride = depth >> 1;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const int n_tiles_128 = static_cast<int>(width >> 7);
  const int n_groups = n_tiles_128 >> 1;
  const bool fast_576 =
      (has_tail_k != 0) && (k_slabs == 5) &&
      (((reinterpret_cast<uintptr_t>(ws_raw_ptr) | reinterpret_cast<uintptr_t>(h_scales_ptr)) &
        3u) == 0u);

  // Programmatic dependent launch: initialize mbarriers before `griddepcontrol.wait` with zero
  // global memory traffic; `tcgen05.alloc` and upstream reads stay strictly after `wait`.
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 after scale packing.
      mbar_init(smem_u32(&s_mbars[0 * STAGES + s]), 2);
      mbar_init(smem_u32(&s_mbars[1 * STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 4]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    // Compute `live_blocks` and cost-optimal strip reuse factor `G` once in Warp 1 while Warp 0
    // runs `tcgen05.alloc`.
    int lb = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    int sg = pick_dn_strip_g(
        lb, n_groups, static_cast<int>(gridDim.x), fast_576,
        (BLOCK_M == 128) ? 80 : ((BLOCK_M == 64) ? 40 : ((BLOCK_M == 32) ? 25 : 15)));
    s_tmem_addr[1] = static_cast<uint32_t>(lb);
    s_tmem_addr[2] = static_cast<uint32_t>(sg);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int strip_g = static_cast<int>(s_tmem_addr[2]);
  const int strips_per_block = n_groups / strip_g;
  const int total_strips = live_blocks * strips_per_block;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;

  const uint32_t mb_full = smem_u32(&s_mbars[0 * STAGES]);
  const uint32_t mb_emp = smem_u32(&s_mbars[1 * STAGES]);
  const uint32_t mb_af = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_ae = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 4]);

  if (warp == 4) {
    const uint64_t evict_norm = l2_evict_normal();
    int stage = 0;
    uint32_t empty_phase = 1;
    uint32_t last_phase = 0;
    int issued = 0;

    for (int strip = blockIdx.x; strip < total_strips; strip += gridDim.x) {
      int block = strip / strips_per_block;
      int strip_n = strip % strips_per_block;
      int expert = ld_global_i32(blocks_ptr + block);
      const bool is_shared_expert =
          (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
          (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
      const uint64_t w_hint = is_shared_expert ? evict_norm : L2_EVICT_FIRST;
      int slot_base = block * BLOCK_M;
      int grp_base = strip_n * strip_g;

      const uint8_t* next_strip_ws = nullptr;
      if (strip + static_cast<int>(gridDim.x) < total_strips) {
        int ns = strip + static_cast<int>(gridDim.x);
        int nb = ns / strips_per_block;
        int nsn = ns % strips_per_block;
        int ne = ld_global_i32(blocks_ptr + nb);
        int nw_row0 = ne * static_cast<int>(width) + (nsn * strip_g) * 256;
        next_strip_ws = ws_raw_ptr + static_cast<int64_t>(nw_row0) * depth_s;
      }

      for (int g = 0; g < strip_g; ++g) {
        int grp_n = grp_base + g;
        int pid_n0 = grp_n * 2;
        int w_row0 = expert * static_cast<int>(width) + pid_n0 * 128;
        int w_row1 = w_row0 + 128;
        bool last_row_tile =
            (has_tail_k != 0) && (static_cast<uint32_t>(w_row1 + 128) == total_w_rows);
        const uint8_t* ws0_base = ws_raw_ptr + static_cast<int64_t>(w_row0) * depth_s;
        const uint8_t* ws1_base = ws_raw_ptr + static_cast<int64_t>(w_row1) * depth_s;
        const bool load_a = (g == 0);

        auto issue_tma = [&](int ks, int a_slot, bool is_tail) -> uint32_t {
          if (issued >= STAGES) {
            if (lane == 0) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_phase);
            }
            __syncwarp();
          }
          uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
          uint32_t tma_bar = __builtin_expect(is_tail && last_row_tile, 0) ? mb_last : fb;
          if (lane == 0) {
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            const CUtensorMap* wt = is_tail ? &w_tail_tmap : &w_tmap;
            int c0 = is_tail ? 0 : (ks * 128);
            mbar_expect_tx(tma_bar, static_cast<uint32_t>(load_a ? TX_BYTES : W_TX_BYTES));
            tma_load_2d_hint(w_dst + 0, wt, c0, w_row0, tma_bar, w_hint);
            tma_load_2d_hint(w_dst + 16384, wt, c0, w_row1, tma_bar, w_hint);
            if (load_a) {
              uint32_t a_dst = smem_u32(s_a_base + a_slot * A_STAGE_BYTES);
              tma_load_2d_hint(a_dst, &a_tmap, ks * 128, slot_base, tma_bar, L2_EVICT_LAST);
            }
          }
          return fb;
        };

        auto finish_slab = [&](int ks, uint32_t fb, uint4 sfb_u4, uint4 sfa0, uint4 sfa1,
                               bool is_tail) {
          if (load_a) {
            if constexpr (BLOCK_M >= 64) {
              reinterpret_cast<uint4*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane] = sfb_u4;
            } else if (lane < BLOCK_M) {
              reinterpret_cast<uint32_t*>(s_sfb_base + stage * SFB_STAGE_BYTES)[lane * 4] =
                  sfb_u4.x;
            }
          }
          uint4* sfa = reinterpret_cast<uint4*>(s_sfa_base + stage * SFA_STAGE_BYTES);
          sfa[lane] = sfa0;
          sfa[32 + lane] = sfa1;

          if (__builtin_expect(is_tail && last_row_tile, 0)) {
            // Race-free boundary guard for the single final row (`total_w_rows - 1`) on the tail
            // slab, which `w_tail_tmap` zero-filled because `global_dim[1] = total_w_rows - 1`:
            // wait on dedicated `mb_last`, unpack row 127's 32 tail bytes safely inside bounds,
            // fence, then release `warp 5` with 2 arrivals.
            if (lane == 0) {
              mbar_wait(mb_last, last_phase);
            }
            last_phase ^= 1u;
            __syncwarp();
            if (lane < 4) {
              const int r = 127;
              const int sw = r & 7;
              const uint8_t* src = w_ptr + static_cast<int64_t>(w_row1 + r) * w_stride + ks * 64;
              uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(src + lane * 8 + 0));
              uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(src + lane * 8 + 4));
              *reinterpret_cast<uint4*>(
                  s_w_base + stage * W_STAGE_BYTES + 16384 + r * 128 + ((lane ^ sw) << 4)) =
                  make_uint4(lo, hi, 0u, 0u);
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane < 2) {
              mbar_arrive(fb);
            }
          } else {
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
        };

        if (fast_576) {
          // Fast TP4 `depth = 576` (`depth_s = 18`, 5 K-slabs): keep all 5 slabs of `h_codes`
          // resident in `s_a_base[0..4]` and `h_scales` resident in `tmem_sfb[0..4]` across the
          // `G` consecutive `grp_n` tiles of this strip (since `5 > STAGES`, `mb_emp` guarantees
          // zero race on `s_a_base[ks]` across consecutive strips). Prefetch all 4,608 B (36 cache
          // lines) of the next `grp_n` / next strip's `ws_raw` into L2 right after `ks = 0`.
          uint32_t fb0 = issue_tma(0, 0, false);
          uint4 hs[5];
#pragma unroll
          for (int k = 0; k < 5; ++k) {
            hs[k] = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
          if (load_a && lane < BLOCK_M) {
            load_row_18b_coh(
                h_scales_ptr + static_cast<int64_t>(slot_base + lane) * 18,
                hs[0].x, hs[1].x, hs[2].x, hs[3].x, hs[4].x);
            if constexpr (BLOCK_M >= 64) {
              load_row_18b_coh(
                  h_scales_ptr + static_cast<int64_t>(slot_base + 32 + lane) * 18,
                  hs[0].y, hs[1].y, hs[2].y, hs[3].y, hs[4].y);
            }
            if constexpr (BLOCK_M == 128) {
              load_row_18b_coh(
                  h_scales_ptr + static_cast<int64_t>(slot_base + 64 + lane) * 18,
                  hs[0].z, hs[1].z, hs[2].z, hs[3].z, hs[4].z);
              load_row_18b_coh(
                  h_scales_ptr + static_cast<int64_t>(slot_base + 96 + lane) * 18,
                  hs[0].w, hs[1].w, hs[2].w, hs[3].w, hs[4].w);
            }
          }
          uint32_t w00_0, w00_1, w00_2, w00_3, w00_4;
          uint32_t w01_0, w01_1, w01_2, w01_3, w01_4;
          uint32_t w02_0, w02_1, w02_2, w02_3, w02_4;
          uint32_t w03_0, w03_1, w03_2, w03_3, w03_4;
          uint32_t w10_0, w10_1, w10_2, w10_3, w10_4;
          uint32_t w11_0, w11_1, w11_2, w11_3, w11_4;
          uint32_t w12_0, w12_1, w12_2, w12_3, w12_4;
          uint32_t w13_0, w13_1, w13_2, w13_3, w13_4;
          load_row_18b_nc(
              ws0_base + static_cast<int64_t>(lane) * 18, w00_0, w00_1, w00_2, w00_3, w00_4);
          load_row_18b_nc(
              ws0_base + static_cast<int64_t>(32 + lane) * 18, w01_0, w01_1, w01_2, w01_3, w01_4);
          load_row_18b_nc(
              ws0_base + static_cast<int64_t>(64 + lane) * 18, w02_0, w02_1, w02_2, w02_3, w02_4);
          load_row_18b_nc(
              ws0_base + static_cast<int64_t>(96 + lane) * 18, w03_0, w03_1, w03_2, w03_3, w03_4);
          load_row_18b_nc(
              ws1_base + static_cast<int64_t>(lane) * 18, w10_0, w10_1, w10_2, w10_3, w10_4);
          load_row_18b_nc(
              ws1_base + static_cast<int64_t>(32 + lane) * 18, w11_0, w11_1, w11_2, w11_3, w11_4);
          load_row_18b_nc(
              ws1_base + static_cast<int64_t>(64 + lane) * 18, w12_0, w12_1, w12_2, w12_3, w12_4);
          load_row_18b_nc(
              ws1_base + static_cast<int64_t>(96 + lane) * 18, w13_0, w13_1, w13_2, w13_3, w13_4);

          finish_slab(
              0, fb0, hs[0], make_uint4(w00_0, w01_0, w02_0, w03_0),
              make_uint4(w10_0, w11_0, w12_0, w13_0), false);

          const uint8_t* next_ws = (g + 1 < strip_g) ? (ws0_base + 256 * 18) : next_strip_ws;
          if (next_ws != nullptr) {
            prefetch_l2(next_ws + lane * 128);
            if (lane < 4) {
              prefetch_l2(next_ws + 4096 + lane * 128);
            }
          }

          uint32_t fb1 = issue_tma(1, 1, false);
          finish_slab(
              1, fb1, hs[1], make_uint4(w00_1, w01_1, w02_1, w03_1),
              make_uint4(w10_1, w11_1, w12_1, w13_1), false);
          uint32_t fb2 = issue_tma(2, 2, false);
          finish_slab(
              2, fb2, hs[2], make_uint4(w00_2, w01_2, w02_2, w03_2),
              make_uint4(w10_2, w11_2, w12_2, w13_2), false);
          uint32_t fb3 = issue_tma(3, 3, false);
          finish_slab(
              3, fb3, hs[3], make_uint4(w00_3, w01_3, w02_3, w03_3),
              make_uint4(w10_3, w11_3, w12_3, w13_3), false);
          uint32_t fb4 = issue_tma(4, 4, true);
          finish_slab(
              4, fb4, hs[4], make_uint4(w00_4, w01_4, w02_4, w03_4),
              make_uint4(w10_4, w11_4, w12_4, w13_4), true);
        } else if (!has_tail_k && ((depth_s & 7) == 0) && ((k_slabs & 1) == 0) &&
                   (((reinterpret_cast<uintptr_t>(ws_raw_ptr) |
                      reinterpret_cast<uintptr_t>(h_scales_ptr)) &
                     7u) == 0u)) {
          // Vectorized paired-slab (`8 B` `uint2`) scale path for aligned depths such as `depth =
          // 2304` (`depth_s = 72`, `k_slabs = 18` under DEP4/TEP4): halves scale load instructions,
          // doubles L2 sector utilization, and prefetches the next tile's contiguous `ws_raw`
          // (`256 * depth_s` B) into L2 in 128 B cache-line bursts to eliminate DRAM amplification.
          const int ws_tile_bytes = static_cast<int>(256 * depth_s);
          const uint8_t* next_ws = (g + 1 < strip_g) ? (ws0_base + ws_tile_bytes) : next_strip_ws;
          if (strip == static_cast<int>(blockIdx.x) && g == 0) {
            for (int off = lane * 128; off < ws_tile_bytes; off += 32 * 128) {
              prefetch_l2(ws0_base + off);
            }
          }
          for (int ks = 0; ks < k_slabs; ks += 2) {
            uint32_t fb0 = issue_tma(ks, stage, false);
            uint2 sv01 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint2 sv01_1 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint2 sv01_2 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            uint2 sv01_3 = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            if (lane < BLOCK_M) {
              const uint8_t* ap =
                  h_scales_ptr + static_cast<int64_t>(slot_base + lane) * depth_s + ks * 4;
              sv01 = ld_global_u2(ap);
              if constexpr (BLOCK_M >= 64) {
                const uint8_t* ap1 =
                    h_scales_ptr + static_cast<int64_t>(slot_base + 32 + lane) * depth_s + ks * 4;
                sv01_1 = ld_global_u2(ap1);
              }
              if constexpr (BLOCK_M == 128) {
                sv01_2 = ld_global_u2(
                    h_scales_ptr + static_cast<int64_t>(slot_base + 64 + lane) * depth_s + ks * 4);
                sv01_3 = ld_global_u2(
                    h_scales_ptr + static_cast<int64_t>(slot_base + 96 + lane) * depth_s + ks * 4);
              }
            }
            const uint8_t* ws0 = ws0_base + ks * 4;
            const uint8_t* ws1 = ws1_base + ks * 4;
            auto rd8 = [&](const uint8_t* base, int row) -> uint2 {
              return __ldg(
                  reinterpret_cast<const uint2*>(base + static_cast<int64_t>(row) * depth_s));
            };
            const uint2 a0 = rd8(ws0, lane);
            const uint2 a1 = rd8(ws0, 32 + lane);
            const uint2 a2 = rd8(ws0, 64 + lane);
            const uint2 a3 = rd8(ws0, 96 + lane);
            const uint2 b0 = rd8(ws1, lane);
            const uint2 b1 = rd8(ws1, 32 + lane);
            const uint2 b2 = rd8(ws1, 64 + lane);
            const uint2 b3 = rd8(ws1, 96 + lane);
            finish_slab(
                ks, fb0, make_uint4(sv01.x, sv01_1.x, sv01_2.x, sv01_3.x),
                make_uint4(a0.x, a1.x, a2.x, a3.x), make_uint4(b0.x, b1.x, b2.x, b3.x), false);
            if (ks == 0 && next_ws != nullptr) {
              for (int off = lane * 128; off < ws_tile_bytes; off += 32 * 128) {
                prefetch_l2(next_ws + off);
              }
            }
            uint32_t fb1 = issue_tma(ks + 1, stage, false);
            finish_slab(
                ks + 1, fb1, make_uint4(sv01.y, sv01_1.y, sv01_2.y, sv01_3.y),
                make_uint4(a0.y, a1.y, a2.y, a3.y), make_uint4(b0.y, b1.y, b2.y, b3.y), false);
          }
        } else {
          auto read_h_scale = [&](int row, int ks, bool is_tail) -> uint32_t {
            const uint8_t* ap = h_scales_ptr + static_cast<int64_t>(row) * depth_s + ks * 4;
            if (!has_tail_k) {
              return ld_global_u32(ap);
            }
            return (!is_tail)
                       ? (uint32_t(ld_global_u8(ap + 0)) | (uint32_t(ld_global_u8(ap + 1)) << 8) |
                          (uint32_t(ld_global_u8(ap + 2)) << 16) |
                          (uint32_t(ld_global_u8(ap + 3)) << 24))
                       : (uint32_t(ld_global_u8(ap + 0)) | (uint32_t(ld_global_u8(ap + 1)) << 8) |
                          0x7F7F0000u);
          };
          for (int ks = 0; ks < k_slabs; ++ks) {
            bool is_tail = (has_tail_k != 0) && (ks == full_k_slabs);
            uint32_t fb = issue_tma(ks, stage, is_tail);
            uint32_t sv = (lane < BLOCK_M) ? read_h_scale(slot_base + lane, ks, is_tail)
                                           : 0x7F7F7F7Fu;
            uint32_t sv1 = (BLOCK_M >= 64) ? read_h_scale(slot_base + 32 + lane, ks, is_tail)
                                           : 0x7F7F7F7Fu;
            uint32_t sv2 = (BLOCK_M == 128) ? read_h_scale(slot_base + 64 + lane, ks, is_tail)
                                            : 0x7F7F7F7Fu;
            uint32_t sv3 = (BLOCK_M == 128) ? read_h_scale(slot_base + 96 + lane, ks, is_tail)
                                            : 0x7F7F7F7Fu;
            const uint8_t* ws0 = ws0_base + ks * 4;
            const uint8_t* ws1 = ws1_base + ks * 4;
            auto rd4 = [&](const uint8_t* base, int row) -> uint32_t {
              const uint8_t* p = base + static_cast<int64_t>(row) * depth_s;
              if (is_tail) {
                return uint32_t(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
              }
              if ((depth_s & 3) == 0) {
                return __ldg(reinterpret_cast<const uint32_t*>(p));
              }
              const uint16_t* p2 = reinterpret_cast<const uint16_t*>(p);
              return uint32_t(__ldg(p2 + 0)) | (uint32_t(__ldg(p2 + 1)) << 16);
            };
            uint4 sfa0 = make_uint4(
                rd4(ws0, lane), rd4(ws0, 32 + lane), rd4(ws0, 64 + lane), rd4(ws0, 96 + lane));
            uint4 sfa1 = make_uint4(
                rd4(ws1, lane), rd4(ws1, 32 + lane), rd4(ws1, 64 + lane), rd4(ws1, 96 + lane));
            finish_slab(ks, fb, make_uint4(sv, sv1, sv2, sv3), sfa0, sfa1, is_tail);
          }
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      int stage = 0;
      uint32_t full_phase = 0;
      int acc_buf = 0;
      uint32_t acc_empty_phase = (ACC_BUFS == 2) ? 1u : 0u;
      int tiles_done = 0;

      for (int strip = blockIdx.x; strip < total_strips; strip += gridDim.x) {
        for (int g = 0; g < strip_g; ++g) {
          if (tiles_done >= ACC_BUFS) {
            mbar_wait(mb_ae + static_cast<uint32_t>(acc_buf) * 8u, acc_empty_phase);
            if constexpr (ACC_BUFS == 1) {
              acc_empty_phase ^= 1u;
            }
          }
          uint32_t tmem_d0 = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
          uint32_t tmem_d1 = tmem_d0 + NS_COL_OFF;

          for (int ks = 0; ks < k_slabs; ++ks) {
            mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_phase);
            uint32_t tmem_sfa0 = tmem_base + TMEM_SF_BASE + static_cast<uint32_t>(stage) * 8u;
            uint32_t tmem_sfa1 = tmem_sfa0 + 4u;
            int a_slot = fast_576 ? ks : stage;
            uint32_t tmem_sfb =
                tmem_base + TMEM_SFB_RES_BASE + static_cast<uint32_t>(a_slot) * 4u;

            uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            uint32_t a_addr = smem_u32(s_a_base + a_slot * A_STAGE_BYTES);
            uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);

            if (g == 0) {
              uint32_t sfb_addr = smem_u32(s_sfb_base + stage * SFB_STAGE_BYTES);
              tcgen05_cp_sf(tmem_sfb, make_sf_smem_desc(sfb_addr));
            }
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
          if constexpr (ACC_BUFS == 2) {
            if (++acc_buf == 2) {
              acc_buf = 0;
              acc_empty_phase ^= 1u;
            }
          }
        }
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t acc_full_phase = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int row_g = tid >> 4;
    const int vec_c = tid & 15;
    static constexpr int QUARTERS = (BLOCK_M + 31) / 32;

    for (int strip = blockIdx.x; strip < total_strips; strip += gridDim.x) {
      int block = strip / strips_per_block;
      int strip_n = strip % strips_per_block;
      int slot_base = block * BLOCK_M;
      int grp_base = strip_n * strip_g;
      // Load route indices once per strip and reuse across all `G` consecutive `grp_n` tiles.
      int rt_lane[QUARTERS];
      uint32_t valid_mask[QUARTERS];
#pragma unroll
      for (int q = 0; q < QUARTERS; ++q) {
        const int off = q * 32 + lane;
        const int rt = (off < BLOCK_M) ? ld_global_i32(order_ptr + slot_base + off) : -1;
        rt_lane[q] = rt;
        valid_mask[q] = __ballot_sync(0xFFFFFFFFu, rt >= 0);
      }

      for (int g = 0; g < strip_g; ++g) {
        int grp_n = grp_base + g;
        mbar_wait(mb_af + static_cast<uint32_t>(acc_buf) * 8u, acc_full_phase);
        if constexpr (ACC_BUFS == 1) {
          acc_full_phase ^= 1u;
        }

        uint32_t td0 = tmem_base + static_cast<uint32_t>(acc_buf) * ACC_STRIDE;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int col_base = (grp_n * 2 + nt) * 128;
#pragma unroll
          for (int half = 0; half < HALVES; ++half) {
            const int q = half >> 1;
            const int half_in_32 = half & 1;
            uint32_t half_mask = (valid_mask[q] >> (half_in_32 * 16)) & 0xFFFFu;
            const int rt_src = rt_lane[q];
            uint32_t ta = td0 + my_row_tmem + static_cast<uint32_t>(nt) * NS_COL_OFF +
                          static_cast<uint32_t>(half * 16);
            float d[16];
            if (half_mask != 0u) {
              asm volatile(
                  "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                  "tcgen05.wait::ld.sync.aligned;\n"
                  : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]),
                    "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]),
                    "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
                  : "r"(ta));
            }
            if (nt == 1 && half == HALVES - 1 && lane == 0) {
              mbar_arrive(mb_ae + static_cast<uint32_t>(acc_buf) * 8u);
            }
            if constexpr (OUT_F32) {
              // Reuse the 2048 B `s_epi` buffer as 4 x 128 FP32 rows (4 sub-passes over 16 rows)
              // so routed down-projection products remain exact FP32 before cross-route/cross-rank
              // reduction with zero additional SMEM or register pressure.
              float* s_epi_f = reinterpret_cast<float*>(s_epi);
              float* out_f32 = static_cast<float*>(out_ptr);
              const int row4 = tid >> 5;
              const int col4 = (tid & 31) << 2;
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                uint32_t sub_mask = (half_mask >> (sub * 4)) & 0xFu;
                if (sub_mask != 0u) {
#pragma unroll
                  for (int m = 0; m < 4; ++m) {
                    if (((sub_mask >> m) & 1u) != 0u) {
                      s_epi_f[m * 128 + tid] = d[sub * 4 + m];
                    }
                  }
                  asm volatile("bar.sync 1, 128;");
                  int rt = __shfl_sync(0xFFFFFFFFu, rt_src, half_in_32 * 16 + sub * 4 + row4);
                  if (rt >= 0) {
                    *reinterpret_cast<float4*>(
                        out_f32 + static_cast<int64_t>(rt) * width + col_base + col4) =
                        *reinterpret_cast<const float4*>(&s_epi_f[row4 * 128 + col4]);
                  }
                  asm volatile("bar.sync 1, 128;");
                }
              }
            } else {
              __nv_bfloat16* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
              uint32_t lo_mask = half_mask & 0xFFu;
              if (lo_mask != 0u) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                  if (((lo_mask >> m) & 1u) != 0u) {
                    s_epi[m * 128 + tid] = __float2bfloat16(d[m]);
                  }
                }
                asm volatile("bar.sync 1, 128;");
                int rt = __shfl_sync(0xFFFFFFFFu, rt_src, half_in_32 * 16 + row_g);
                if (rt >= 0) {
                  const uint4 v = *reinterpret_cast<const uint4*>(&s_epi[row_g * 128 + vec_c * 8]);
                  __nv_bfloat16* dst =
                      out_bf16 + static_cast<int64_t>(rt) * width + col_base + vec_c * 8;
                  if constexpr (BLOCK_M == 64) {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :
                                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                                 : "memory");
                  } else {
                    *reinterpret_cast<uint4*>(dst) = v;
                  }
                }
                asm volatile("bar.sync 1, 128;");
              }
              uint32_t hi_mask = (half_mask >> 8) & 0xFFu;
              if (hi_mask != 0u) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                  if (((hi_mask >> m) & 1u) != 0u) {
                    s_epi[m * 128 + tid] = __float2bfloat16(d[8 + m]);
                  }
                }
                asm volatile("bar.sync 1, 128;");
                int rt = __shfl_sync(0xFFFFFFFFu, rt_src, half_in_32 * 16 + 8 + row_g);
                if (rt >= 0) {
                  const uint4 v = *reinterpret_cast<const uint4*>(&s_epi[row_g * 128 + vec_c * 8]);
                  __nv_bfloat16* dst =
                      out_bf16 + static_cast<int64_t>(rt) * width + col_base + vec_c * 8;
                  if constexpr (BLOCK_M == 64) {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :
                                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                                 : "memory");
                  } else {
                    *reinterpret_cast<uint4*>(dst) = v;
                  }
                }
                asm volatile("bar.sync 1, 128;");
              }
            }
          }
        }
        if constexpr (ACC_BUFS == 2) {
          if (++acc_buf == 2) {
            acc_buf = 0;
            acc_full_phase ^= 1u;
          }
        }
      }
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <int TOP, int STAGES, int MIN_CTAS>
__global__ void __launch_bounds__(192, MIN_CTAS) expert_dn_accum_v3_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap w_tail_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ h_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_raw_ptr,
    float* __restrict__ accum_f32_ptr,
    int64_t width,
    int64_t held,
    int64_t capacity,
    int64_t num_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(w_ptr);
  HLSE_PDL_CONSTANT(ws_raw_ptr);
  HLSE_PDL_CONSTANT(width);
  static constexpr int BLOCK_M = 16;
  static constexpr int K_SLABS = 5;
  static constexpr uint32_t TMEM_COLS = 128u;
  static constexpr uint32_t N_BITS = 0x00040000u;
  static constexpr uint32_t IDESC[4] = {
      0x08800280u | N_BITS,
      0x28800290u | N_BITS,
      0x488002a0u | N_BITS,
      0x688002b0u | N_BITS,
  };

  static constexpr int W_STAGE_BYTES = 16384;
  static constexpr int SFA_STAGE_BYTES = 512;
  static constexpr int A_ALL_BYTES = K_SLABS * BLOCK_M * 128;  // 10,240 B
  static constexpr int SFB_ALL_BYTES = K_SLABS * 512;          //  2,560 B
  static constexpr int EPI_F_FLOATS = 4 * 132;                 //  2,112 B (disjoint from s_sfb_buf)
  static constexpr uint32_t W_TX_BYTES = 8192u;
  static constexpr uint32_t A_TX_BYTES = static_cast<uint32_t>(A_ALL_BYTES);

  // TMEM layout (128 cols): 0..32 acc[0..1], 32..52 resident sfb[0..4], 52..52+STAGES*4 sfa[stage].
  static constexpr uint32_t TMEM_SFB_BASE = 32u;
  static constexpr uint32_t TMEM_SFA_BASE = 52u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_buf = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_base = s_a_buf + A_ALL_BYTES;
  uint8_t* s_sfb_buf = s_sfa_base + STAGES * SFA_STAGE_BYTES;
  float* s_epi_f = reinterpret_cast<float*>(s_sfb_buf + SFB_ALL_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_f + EPI_F_FLOATS);
  // 2*STAGES + 7 mbarriers: wfull[S], wemp[S], afull, aemp, dfull[2], demp[2], last_guard.
  // `s_tmem_addr[0..2]` holds `tmem_base`, `live_blocks`, and `n_chunk` (`nc`).
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 7);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t w_stride = 288;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const int n_tiles_128 = static_cast<int>(width >> 7);

  // Initialize mbarriers strictly before `griddepcontrol.wait` with zero global memory traffic.
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 lane 0 after `sfa` store.
      mbar_init(smem_u32(&s_mbars[s]), 2);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 0]), 1);  // mb_afull
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 1);  // mb_aemp
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 2]), 1);  // mb_dfull 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 3]), 1);  // mb_dfull 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 4]), 4);  // mb_demp 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 5]), 4);  // mb_demp 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 6]), 1);  // mb_last
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  } else if (tid == 32) {
    int lb = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    int nc = pick_dn_v3_n_chunk(lb, n_tiles_128, static_cast<int>(gridDim.x));
    s_tmem_addr[1] = static_cast<uint32_t>(lb);
    s_tmem_addr[2] = static_cast<uint32_t>(nc);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  const int nc = static_cast<int>(s_tmem_addr[2]);
  const int n_chunks = n_tiles_128 / nc;
  const int total_work = live_blocks * n_chunks;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;

  const uint32_t mb_wfull = smem_u32(&s_mbars[0]);
  const uint32_t mb_wemp = smem_u32(&s_mbars[STAGES]);
  const uint32_t mb_afull = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_aemp = smem_u32(&s_mbars[2 * STAGES + 1]);
  const uint32_t mb_dfull = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_demp = smem_u32(&s_mbars[2 * STAGES + 4]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 6]);

  if (warp == 4) {
    int stage = 0;
    uint32_t wemp_ph = 1u;
    int issued_w = 0;
    uint32_t aemp_ph = 0u;
    int issued_a = 0;
    uint32_t last_ph = 0u;

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
      int block = work / n_chunks;
      int chunk = work - block * n_chunks;
      int expert = ld_global_i32(blocks_ptr + block);
      int slot_base = block * BLOCK_M;
      int n0 = chunk * nc;
      int n1 = n0 + nc;

      if (issued_a >= 1) {
        if (lane == 0) {
          mbar_wait(mb_aemp, aemp_ph);
        }
        aemp_ph ^= 1u;
        __syncwarp();
      }
      // Coherently load all 5 K-slabs of `h_scales` (`depth = 576 => 18 B/row`) once per chunk.
      if (lane < BLOCK_M) {
        uint32_t hs0, hs1, hs2, hs3, hs4;
        load_row_18b_coh(
            h_scales_ptr + static_cast<int64_t>(slot_base + lane) * 18, hs0, hs1, hs2, hs3, hs4);
        reinterpret_cast<uint32_t*>(s_sfb_buf + 0 * 512)[lane * 4] = hs0;
        reinterpret_cast<uint32_t*>(s_sfb_buf + 1 * 512)[lane * 4] = hs1;
        reinterpret_cast<uint32_t*>(s_sfb_buf + 2 * 512)[lane * 4] = hs2;
        reinterpret_cast<uint32_t*>(s_sfb_buf + 3 * 512)[lane * 4] = hs3;
        reinterpret_cast<uint32_t*>(s_sfb_buf + 4 * 512)[lane * 4] = hs4;
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        uint32_t a_base = smem_u32(s_a_buf);
        mbar_expect_tx(mb_afull, A_TX_BYTES);
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          tma_load_2d_hint(
              a_base + static_cast<uint32_t>(ks * BLOCK_M * 128),
              &a_tmap,
              ks * 128,
              slot_base,
              mb_afull,
              L2_EVICT_LAST);
        }
      }
      ++issued_a;

      const uint8_t* next_work_ws = nullptr;
      if (work + static_cast<int>(gridDim.x) < total_work) {
        int nw = work + static_cast<int>(gridDim.x);
        int nb = nw / n_chunks;
        int nch = nw - nb * n_chunks;
        int ne = ld_global_i32(blocks_ptr + nb);
        int nw_row = ne * static_cast<int>(width) + (nch * nc) * 128;
        next_work_ws = ws_raw_ptr + static_cast<int64_t>(nw_row) * 18;
      }

      for (int pid_n = n0; pid_n < n1; ++pid_n) {
        int w_row = expert * static_cast<int>(width) + pid_n * 128;
        bool last_row_tile = (static_cast<uint32_t>(w_row + 128) == total_w_rows);
        const uint8_t* ws_base = ws_raw_ptr + static_cast<int64_t>(w_row) * 18;

        auto issue_w_tma = [&](int ks, bool is_tail) -> uint32_t {
          if (issued_w >= STAGES) {
            if (lane == 0) {
              mbar_wait(mb_wemp + static_cast<uint32_t>(stage) * 8u, wemp_ph);
            }
            __syncwarp();
          }
          uint32_t fb = mb_wfull + static_cast<uint32_t>(stage) * 8u;
          uint32_t tma_bar = __builtin_expect(is_tail && last_row_tile, 0) ? mb_last : fb;
          if (lane == 0) {
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            const CUtensorMap* wt = is_tail ? &w_tail_tmap : &w_tmap;
            int c0 = is_tail ? 0 : (ks * 128);
            mbar_expect_tx(tma_bar, W_TX_BYTES);
            tma_load_2d_hint(w_dst, wt, c0, w_row, tma_bar, L2_EVICT_FIRST);
          }
          return fb;
        };

        auto finish_w_slab = [&](uint32_t fb, uint4 sfa_v, bool is_tail) {
          reinterpret_cast<uint4*>(s_sfa_base + stage * SFA_STAGE_BYTES)[lane] = sfa_v;
          if (__builtin_expect(is_tail && last_row_tile, 0)) {
            if (lane == 0) {
              mbar_wait(mb_last, last_ph);
            }
            last_ph ^= 1u;
            __syncwarp();
            if (lane < 4) {
              const int r = 127;
              const int sw = r & 7;
              const uint8_t* src = w_ptr + static_cast<int64_t>(w_row + r) * w_stride + 256;
              uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(src + lane * 8 + 0));
              uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(src + lane * 8 + 4));
              *reinterpret_cast<uint4*>(
                  s_w_base + stage * W_STAGE_BYTES + r * 128 + ((lane ^ sw) << 4)) =
                  make_uint4(lo, hi, 0u, 0u);
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane < 2) {
              mbar_arrive(fb);
            }
          } else {
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(fb);
            }
          }
          ++issued_w;
          if (++stage == STAGES) {
            stage = 0;
            wemp_ph ^= 1u;
          }
        };

        // Issue slab-0 weight TMA first, then load all 5 K-slabs of 128-row raw UE8M0 scales
        // (4 rows/lane = 20 regs) overlapped with TMA transfer, and prefetch next tile's 18 lines.
        uint32_t fb0 = issue_w_tma(0, false);
        uint32_t w0_0, w0_1, w0_2, w0_3, w0_4;
        uint32_t w1_0, w1_1, w1_2, w1_3, w1_4;
        uint32_t w2_0, w2_1, w2_2, w2_3, w2_4;
        uint32_t w3_0, w3_1, w3_2, w3_3, w3_4;
        load_row_18b_nc(ws_base + static_cast<int64_t>(lane) * 18, w0_0, w0_1, w0_2, w0_3, w0_4);
        load_row_18b_nc(
            ws_base + static_cast<int64_t>(32 + lane) * 18, w1_0, w1_1, w1_2, w1_3, w1_4);
        load_row_18b_nc(
            ws_base + static_cast<int64_t>(64 + lane) * 18, w2_0, w2_1, w2_2, w2_3, w2_4);
        load_row_18b_nc(
            ws_base + static_cast<int64_t>(96 + lane) * 18, w3_0, w3_1, w3_2, w3_3, w3_4);
        finish_w_slab(fb0, make_uint4(w0_0, w1_0, w2_0, w3_0), false);

        const uint8_t* next_ws = (pid_n + 1 < n1) ? (ws_base + 128 * 18) : next_work_ws;
        if (next_ws != nullptr && lane < 18) {
          prefetch_l2(next_ws + lane * 128);
        }

        uint32_t fb1 = issue_w_tma(1, false);
        finish_w_slab(fb1, make_uint4(w0_1, w1_1, w2_1, w3_1), false);
        uint32_t fb2 = issue_w_tma(2, false);
        finish_w_slab(fb2, make_uint4(w0_2, w1_2, w2_2, w3_2), false);
        uint32_t fb3 = issue_w_tma(3, false);
        finish_w_slab(fb3, make_uint4(w0_3, w1_3, w2_3, w3_3), false);
        uint32_t fb4 = issue_w_tma(4, true);
        finish_w_slab(fb4, make_uint4(w0_4, w1_4, w2_4, w3_4), true);
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t wfull_ph = 0u;
      uint32_t afull_ph = 0u;
      int acc_buf = 0;
      uint32_t demp_ph = 1u;
      int tiles_done = 0;
      const uint32_t a_base = smem_u32(s_a_buf);
      const uint32_t sfb_base = smem_u32(s_sfb_buf);

      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
        mbar_wait(mb_afull, afull_ph);
        afull_ph ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          tcgen05_cp_sf(
              tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks * 4),
              make_sf_smem_desc(sfb_base + static_cast<uint32_t>(ks * 512)));
        }

        for (int p = 0; p < nc; ++p) {
          if (tiles_done >= 2) {
            mbar_wait(mb_demp + static_cast<uint32_t>(acc_buf) * 8u, demp_ph);
          }
          uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * 16u;
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            mbar_wait(mb_wfull + static_cast<uint32_t>(stage) * 8u, wfull_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            uint32_t tmem_sfa = tmem_base + TMEM_SFA_BASE + static_cast<uint32_t>(stage) * 4u;
            uint32_t tmem_sfb = tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks) * 4u;
            uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            uint32_t sfa_addr = smem_u32(s_sfa_base + stage * SFA_STAGE_BYTES);
            tcgen05_cp_sf(tmem_sfa, make_sf_smem_desc(sfa_addr));

            uint64_t dw = make_smem_desc_sw128(w_addr);
            uint64_t db = make_smem_desc_sw128(a_base + static_cast<uint32_t>(ks * BLOCK_M * 128));
            int acc_flag = (ks > 0) ? 1 : 0;
            tcgen05_mma_mxf4_f8(td, dw + 0, db + 0, IDESC[0], tmem_sfa, tmem_sfb, acc_flag);
            tcgen05_mma_mxf4_f8(td, dw + 2, db + 2, IDESC[1], tmem_sfa, tmem_sfb, 1);
            if (ks < 4) {
              tcgen05_mma_mxf4_f8(td, dw + 4, db + 4, IDESC[2], tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(td, dw + 6, db + 6, IDESC[3], tmem_sfa, tmem_sfb, 1);
            }
            tcgen05_commit(mb_wemp + static_cast<uint32_t>(stage) * 8u);
            if (++stage == STAGES) {
              stage = 0;
              wfull_ph ^= 1u;
            }
          }
          tcgen05_commit(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u);
          ++tiles_done;
          if (++acc_buf == 2) {
            acc_buf = 0;
            demp_ph ^= 1u;
          }
        }
        tcgen05_commit(mb_aemp);
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t dfull_ph = 0u;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
      int block = work / n_chunks;
      int chunk = work - block * n_chunks;
      int slot_base = block * BLOCK_M;
      int tok_lane = -1;
      if (lane < BLOCK_M) {
        int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lane = (rt >= 0) ? (rt / TOP) : -1;
      }
      uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, tok_lane >= 0);

      int n0 = chunk * nc;
      int n1 = n0 + nc;
      for (int pid_n = n0; pid_n < n1; ++pid_n) {
        mbar_wait(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u, dfull_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        uint32_t ta = tmem_base + static_cast<uint32_t>(acc_buf) * 16u + my_row_tmem;
        float d[16];
        if (valid_mask != 0u) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
                "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
                "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
              : "r"(ta));
        }
        asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_demp + static_cast<uint32_t>(acc_buf) * 8u);
        }

        int col_base = pid_n * 128;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          if (((valid_mask >> (sub * 4)) & 0xFu) == 0u) {
            continue;
          }
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            s_epi_f[m * 132 + tid] = d[sub * 4 + m];
          }
          asm volatile("bar.sync 1, 128;");
          int tok = __shfl_sync(0xFFFFFFFFu, tok_lane, sub * 4 + warp);
          if (tok >= 0) {
            float4 v4 = *reinterpret_cast<const float4*>(&s_epi_f[warp * 132 + lane * 4]);
            red_global_add_v4_f32(
                accum_f32_ptr + static_cast<int64_t>(tok) * width + col_base + lane * 4, v4);
          }
          asm volatile("bar.sync 1, 128;");
        }
        if (++acc_buf == 2) {
          acc_buf = 0;
          dfull_ph ^= 1u;
        }
      }
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent `cast_f32_to_bf16` / `Lamport` via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

__global__ void __launch_bounds__(256) cast_f32_to_bf16_kernel(
    const float* __restrict__ src_ptr,
    __nv_bfloat16* __restrict__ dst_ptr,
    int64_t n_elems) {
  int64_t i8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total8 = n_elems >> 3;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst_ptr);
  for (; i8 < total8; i8 += stride) {
    const float* sp = src_ptr + (i8 << 3);
    float4 a = ld_global_f32x4(sp + 0);
    float4 b = ld_global_f32x4(sp + 4);
    __nv_bfloat162 h[4] = {
        __floats2bfloat162_rn(a.x, a.y),
        __floats2bfloat162_rn(a.z, a.w),
        __floats2bfloat162_rn(b.x, b.y),
        __floats2bfloat162_rn(b.z, b.w),
    };
    d4[i8] = *reinterpret_cast<const uint4*>(h);
  }
  const int64_t tail_base = total8 << 3;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (tail_base + t < n_elems) {
    dst_ptr[tail_base + t] = __float2bfloat16(ld_global_f32(src_ptr + tail_base + t));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail_dn(hlse_expert_dn_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <int STAGES, int BLOCK_M>
constexpr size_t expert_dn_smem_bytes() {
  const size_t a_slots = (STAGES > 5) ? static_cast<size_t>(STAGES) : 5u;
  const size_t raw = static_cast<size_t>(STAGES) * (32768u + 1024u + 512u) +
                     a_slots * static_cast<size_t>(BLOCK_M) * 128u + 2048u +
                     static_cast<size_t>(2 * STAGES + 7) * 8u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

template <int STAGES>
constexpr size_t expert_dn_accum_v3_smem_bytes() {
  const size_t raw = static_cast<size_t>(STAGES) * (16384u + 512u) + 5u * 16u * 128u +
                     5u * 512u + 4u * 132u * 4u + static_cast<size_t>(2 * STAGES + 7) * 8u + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

template <Use U, int BLOCK_M, int STAGES, int MIN_CTAS, bool OUT_F32 = false>
cudaError_t launch_dn_variant(
    int device,
    int kid,
    const hlse_expert_dn_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& w_tail_tmap,
    const CUtensorMap& a_tmap,
    cudaStream_t stream) {
  constexpr size_t kSmem = expert_dn_smem_bytes<STAGES, BLOCK_M>();
  constexpr bool kMaxShared = (BLOCK_M == 128);
  auto kernel = expert_dn_kernel<BLOCK_M, STAGES, MIN_CTAS, OUT_F32>;
  const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem, kMaxShared);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  return launch_pdl(
      kernel,
      dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
      192,
      kSmem,
      stream,
      w_tmap,
      w_tail_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->h_scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const uint8_t*>(call->w_ptr),
      static_cast<const uint8_t*>(call->ws_raw_ptr),
      call->out_ptr,
      call->width,
      call->depth,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <Use U, int TOP>
cudaError_t launch_dn_accum_v3(
    int device,
    int sms,
    int kid,
    const hlse_expert_dn_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& w_tail_tmap,
    const CUtensorMap& a_tmap,
    cudaStream_t stream) {
  constexpr size_t kSmem = expert_dn_accum_v3_smem_bytes<5>();
  auto kernel = expert_dn_accum_v3_kernel<TOP, 5, 2>;
  const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  const cudaError_t err = launch_pdl(
      kernel,
      dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
      192,
      kSmem,
      stream,
      w_tmap,
      w_tail_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->h_scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const uint8_t*>(call->w_ptr),
      static_cast<const uint8_t*>(call->ws_raw_ptr),
      static_cast<float*>(call->accum_ptr),
      call->width,
      call->held,
      call->capacity,
      call->num_tiles);
  if (err != cudaSuccess || call->mode == 2) {
    return err;
  }
  const int64_t n_elems = call->tokens * call->width;
  const int64_t vec_blocks = ((n_elems + 7) / 8 + 255) / 256;
  const int64_t max_cast = static_cast<int64_t>(8 * sms);
  const int64_t cast_blocks =
      (vec_blocks < 1) ? 1 : ((vec_blocks > max_cast) ? max_cast : vec_blocks);
  return launch_pdl(
      cast_f32_to_bf16_kernel,
      dim3(static_cast<unsigned>(cast_blocks), 1, 1),
      256,
      0,
      stream,
      static_cast<const float*>(call->accum_ptr),
      static_cast<__nv_bfloat16*>(call->out_ptr),
      n_elems);
}

// Checks the call and dispatches it to the kernel instance (and its per-device slot) its mode,
// block rows and `top` select, which `U` plans or launches. A call of no tiles does nothing.
template <Use U>
int32_t use_expert_dn(hlse_expert_dn_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->num_tiles <= 0 || call->capacity <= 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail_dn(call, "expert_dn_native: invalid CUDA device");
  }

  if (call->h_codes_ptr == nullptr || call->h_scales_ptr == nullptr ||
      call->aligned_ptr == nullptr || call->w_ptr == nullptr || call->ws_raw_ptr == nullptr) {
    return fail_dn(call, "expert_dn_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 31u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->h_codes_ptr) & 15u) != 0u) {
    return fail_dn(call, "expert_dn_native: operand pointer alignment violation");
  }
  if (call->held <= 0 || call->depth < 128 || (call->depth & 63) != 0 ||
      (call->block_m != 16 && call->block_m != 32 && call->block_m != 64) ||
      call->grid_blocks <= 0) {
    return fail_dn(call, "expert_dn_native: invalid shape or grid");
  }
  if (call->mode == 0 || call->mode == 3) {
    if (call->out_ptr == nullptr || call->width < 256 || (call->width & 255) != 0 ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 15u) != 0u) {
      return fail_dn(
          call, "expert_dn_native: mode 0/3 requires 16B-aligned out_ptr and width % 256 == 0");
    }
  } else if (call->mode == 1 || call->mode == 2) {
    if (call->accum_ptr == nullptr || (call->mode == 1 && call->out_ptr == nullptr)) {
      return fail_dn(call, "expert_dn_native: accum mode requires accum_ptr and out_ptr");
    }
    if (call->block_m != 16 || call->depth != 576 || call->width < 128 ||
        (call->width & 127) != 0 || call->tokens <= 0 || (call->top != 3 && call->top != 6)) {
      return fail_dn(call, "expert_dn_native: accum mode requires tile=16, depth=576, top in {3,6}");
    }
    if (((reinterpret_cast<uintptr_t>(call->ws_raw_ptr) |
          reinterpret_cast<uintptr_t>(call->h_scales_ptr)) &
         3u) != 0u ||
        (reinterpret_cast<uintptr_t>(call->accum_ptr) & 15u) != 0u) {
      return fail_dn(call, "expert_dn_native: accum mode scale/accum alignment violation");
    }
  } else {
    return fail_dn(call, "expert_dn_native: mode must be 0, 1, 2, or 3");
  }

  const uint64_t total_w_rows = static_cast<uint64_t>(call->held * call->width);
  const uint64_t w_stride = static_cast<uint64_t>(call->depth >> 1);
  const uint64_t full_k_slabs = static_cast<uint64_t>(call->depth >> 7);
  const bool has_tail_k = ((call->depth >> 6) & 1) != 0;

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  constexpr bool encoding = U == Use::kLaunch;
  CUtensorMap w_tmap{};
  if (encoding && !encode_tmap_u4_2d(
                      &w_tmap,
                      call->w_ptr,
                      full_k_slabs * 128u,
                      total_w_rows,
                      w_stride,
                      128u,
                      128u,
                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
    return fail_dn(call, "expert_dn_native: cuTensorMapEncodeTiled failed for w_tmap");
  }
  CUtensorMap w_tail_tmap = w_tmap;
  if (encoding && has_tail_k) {
    const uint8_t* tail_base =
        static_cast<const uint8_t*>(call->w_ptr) + static_cast<size_t>(full_k_slabs * 64u);
    if (!encode_tmap_u4_2d(
            &w_tail_tmap,
            tail_base,
            128u,
            total_w_rows - 1u,
            w_stride,
            128u,
            128u,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
      return fail_dn(call, "expert_dn_native: cuTensorMapEncodeTiled failed for w_tail_tmap");
    }
  }
  CUtensorMap a_tmap{};
  if (encoding && !encode_tmap_u8_2d(
                      &a_tmap,
                      call->h_codes_ptr,
                      static_cast<uint64_t>(call->depth),
                      static_cast<uint64_t>(call->capacity),
                      static_cast<uint64_t>(call->depth),
                      128u,
                      static_cast<uint32_t>(call->block_m))) {
    return fail_dn(call, "expert_dn_native: cuTensorMapEncodeTiled failed for a_tmap");
  }

  cudaError_t err = cudaSuccess;
  if (call->mode == 0) {
    err = (call->block_m == 16)
              ? launch_dn_variant<U, 16, 3, 2, false>(
                    device, 0, call, w_tmap, w_tail_tmap, a_tmap, stream)
              : ((call->block_m == 32)
                     ? launch_dn_variant<U, 32, 4, 1, false>(
                           device, 1, call, w_tmap, w_tail_tmap, a_tmap, stream)
                     : launch_dn_variant<U, 64, 4, 1, false>(
                           device, 6, call, w_tmap, w_tail_tmap, a_tmap, stream));
  } else if (call->mode == 3) {
    err = (call->block_m == 16)
              ? launch_dn_variant<U, 16, 3, 2, true>(
                    device, 4, call, w_tmap, w_tail_tmap, a_tmap, stream)
              : ((call->block_m == 32)
                     ? launch_dn_variant<U, 32, 4, 1, true>(
                           device, 5, call, w_tmap, w_tail_tmap, a_tmap, stream)
                     : launch_dn_variant<U, 64, 4, 1, true>(
                           device, 7, call, w_tmap, w_tail_tmap, a_tmap, stream));
  } else {
    // The accumulating modes cast the FP32 sums back on a grid of 8 CTAs per multiprocessor.
    const int sms = hlse_device::sm_count(device);
    if (sms <= 0) {
      return fail_dn(call, "expert_dn_native: cannot read the device's multiprocessor count");
    }
    err = (call->top == 6)
              ? launch_dn_accum_v3<U, 6>(device, sms, 2, call, w_tmap, w_tail_tmap, a_tmap, stream)
              : launch_dn_accum_v3<U, 3>(device, sms, 3, call, w_tmap, w_tail_tmap, a_tmap, stream);
  }
  if (err != cudaSuccess) {
    return fail_dn(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_expert_dn_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_expert_dn<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It raises the dynamic shared memory of
/// the kernel instance the call selects (once per device and instance) and, for the accumulating
/// modes, reads the device's multiprocessor count into its per-device cache; it runs nothing on
/// the device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(const hlse_expert_dn_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_expert_dn_call*>(call);
  return use_expert_dn<Use::kPlan>(reported, raw_stream);
}
#endif  // HLSE_NATIVE_EXPERT_DN

// ============================================================================
// 5. Native Fused MXFP8 Shared Expert Up + Bounded SwiGLU + Per-32 E4M3 Quant
//    - Host-encoded `__grid_constant__ CUtensorMap` (zero `tmap_ws`, zero
//      GPU `tensormap.cp_fenceproxy`), cycle-1 `mt0 == 0` `UTMAPF.L2.2D` static
//      weight prefetch before `ACQBULK`, L2 weight retention across `tiles_m > 1`,
//      coherent post-`ACQBULK` dynamic loads, and fused split-K + reduce launch.
// ============================================================================
#ifdef HLSE_NATIVE_SHARED_UP

typedef struct hlse_shared_up_call {
  const void* a_ptr;
  const void* a_sc_ptr;
  const void* w_ptr;
  const void* w_sc_ptr;
  void* h_codes_ptr;
  void* h_scales_ptr;
  float* part_ptr;
  int64_t rows;
  int64_t inter;
  int64_t depth;
  int64_t limit_bits;
  int64_t splits;
  int64_t chunk_k;
  int64_t bm;
  int64_t grid_blocks;
  char error[512];
} hlse_shared_up_call;

static_assert(sizeof(hlse_shared_up_call) == 632,
              "hlse_shared_up_call size must match moe_sm100_build.py");
static_assert(offsetof(hlse_shared_up_call, error) == 120,
              "hlse_shared_up_call::error offset must match metadata.json");

namespace {

template <int BM, int STAGES, bool SPLIT_K>
__device__ __forceinline__ void shared_up_impl(
    const CUtensorMap* w_tmap,
    const CUtensorMap* a_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    float* __restrict__ part_ptr,
    int64_t rows,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t splits,
    int64_t chunk_k) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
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
  const uint64_t pf_policy = l2_evict_normal();
  const uint64_t w_hint = (tiles_m > 1) ? pf_policy : L2_EVICT_FIRST;

  // Prologue strictly BEFORE `griddepcontrol.wait`: initialize mbarriers and fire cycle-1
  // 1-thread TMA L2 prefetches (`mt0 == 0` only, avoiding duplicate prefetches across M-tiles)
  // on the host-encoded immutable checkpoint weight tensor map while upstream kernels drain.
  if (warp == 0) {
    if (blockIdx.x < static_cast<unsigned>(total_work) && elect_one()) {
      const int work0 = static_cast<int>(blockIdx.x);
      const int sp0 = SPLIT_K ? (work0 % static_cast<int>(splits)) : 0;
      const int tmp0 = SPLIT_K ? (work0 / static_cast<int>(splits)) : work0;
      const int nt0 = tmp0 % n_tiles;
      const int mt0 = tmp0 / n_tiles;
      const int k0 = SPLIT_K ? (sp0 * static_cast<int>(chunk_k)) : 0;
      const int k1 = SPLIT_K ? min(k0 + static_cast<int>(chunk_k), static_cast<int>(depth))
                             : static_cast<int>(depth);
      if (mt0 == 0 && k0 < k1) {
        const int gate_r0 = nt0 * 64;
        const int up_r0 = static_cast<int>(inter) + gate_r0;
        tma_prefetch_2d(w_tmap, k0, gate_r0, pf_policy);
        tma_prefetch_2d(w_tmap, k0, up_r0, pf_policy);
      }
    }
  } else if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 lane 0 after scale/A packing.
      mbar_init(smem_u32(&s_mbars[s]), 2);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES]), 1);
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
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
          tma_load_2d_hint(smem_u32(s_w[stage]) + 0, w_tmap, k, gate_r0, fb, w_hint);
          tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, w_tmap, k, up_r0, fb, w_hint);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(smem_u32(s_a[stage]), a_tmap, k, m0, fb, L2_EVICT_LAST);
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
                          ? ld_global_u4(a_ptr + static_cast<int64_t>(tok) * depth + k + (c16 << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        uint32_t as0 = (lane < BM && m0 + lane < rows)
                           ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                           : 0x7F7F7F7Fu;
        uint32_t as1 =
            (BM == 64 && m0 + 32 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(fb);
        }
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
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <int BM, int STAGES, bool SPLIT_K>
__global__ void __launch_bounds__(192, 3) shared_up_small_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    float* __restrict__ part_ptr,
    int64_t rows,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t splits,
    int64_t chunk_k) {
  // The weights' scales are a model parameter, which no kernel of a step writes, read through
  // the read-only path; the extents that address them are the module's shape.
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  HLSE_PDL_CONSTANT(chunk_k);
  shared_up_impl<BM, STAGES, SPLIT_K>(
      &w_tmap,
      nullptr,
      a_ptr,
      a_sc_ptr,
      w_sc_ptr,
      h_codes_ptr,
      h_scales_ptr,
      part_ptr,
      rows,
      inter,
      depth,
      limit,
      splits,
      chunk_k);
}

template <int BM, int STAGES, bool SPLIT_K>
__global__ void __launch_bounds__(192, 3) shared_up_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    float* __restrict__ part_ptr,
    int64_t rows,
    int64_t inter,
    int64_t depth,
    float limit,
    int64_t splits,
    int64_t chunk_k) {
  // The weights' scales are a model parameter, which no kernel of a step writes, read through
  // the read-only path; the extents that address them are the module's shape.
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  HLSE_PDL_CONSTANT(chunk_k);
  shared_up_impl<BM, STAGES, SPLIT_K>(
      &w_tmap,
      &a_tmap,
      nullptr,
      a_sc_ptr,
      w_sc_ptr,
      h_codes_ptr,
      h_scales_ptr,
      part_ptr,
      rows,
      inter,
      depth,
      limit,
      splits,
      chunk_k);
}

__global__ void __launch_bounds__(256) shared_swiglu_quant_reduce_kernel(
    const float* __restrict__ part_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t rows,
    int64_t inter,
    float limit,
    int64_t splits) {
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const int row = blockIdx.x;
  if (row >= rows) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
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
#pragma unroll 4
    for (int s = 0; s < static_cast<int>(splits); ++s) {
      const float* rp = part_ptr + (static_cast<int64_t>(s) * rows + row) * full_w;
      gv += ld_global_f32(rp + col);
      uv += ld_global_f32(rp + inter + col);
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
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail_sh_up(hlse_shared_up_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <Use U, int BM, bool SPLIT_K>
cudaError_t launch_shared_up_variant(
    int device,
    int kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    float limit,
    cudaStream_t stream) {
  constexpr int STAGES = 3;
  constexpr size_t kSmem = static_cast<size_t>(STAGES) * (16384u + static_cast<size_t>(BM) * 128u +
                                                          1024u) +
                           (SPLIT_K ? 0u : 2048u) + static_cast<size_t>(2 * STAGES + 2) * 8u + 64u;
  if constexpr (BM <= 16) {
    auto kernel = shared_up_small_kernel<BM, STAGES, SPLIT_K>;
    const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem);
    if (attr_err != cudaSuccess || U == Use::kPlan) {
      return attr_err;
    }
    return launch_pdl(
        kernel,
        dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
        192,
        kSmem,
        stream,
        w_tmap,
        static_cast<const uint8_t*>(call->a_ptr),
        static_cast<const uint8_t*>(call->a_sc_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr),
        SPLIT_K ? static_cast<uint8_t*>(nullptr) : static_cast<uint8_t*>(call->h_codes_ptr),
        SPLIT_K ? static_cast<uint8_t*>(nullptr) : static_cast<uint8_t*>(call->h_scales_ptr),
        SPLIT_K ? call->part_ptr : static_cast<float*>(nullptr),
        call->rows,
        call->inter,
        call->depth,
        limit,
        call->splits,
        call->chunk_k);
  } else {
    auto kernel = shared_up_tma_kernel<BM, STAGES, SPLIT_K>;
    const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem);
    if (attr_err != cudaSuccess || U == Use::kPlan) {
      return attr_err;
    }
    return launch_pdl(
        kernel,
        dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
        192,
        kSmem,
        stream,
        w_tmap,
        *a_tmap,
        static_cast<const uint8_t*>(call->a_sc_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr),
        SPLIT_K ? static_cast<uint8_t*>(nullptr) : static_cast<uint8_t*>(call->h_codes_ptr),
        SPLIT_K ? static_cast<uint8_t*>(nullptr) : static_cast<uint8_t*>(call->h_scales_ptr),
        SPLIT_K ? call->part_ptr : static_cast<float*>(nullptr),
        call->rows,
        call->inter,
        call->depth,
        limit,
        call->splits,
        call->chunk_k);
  }
}

template <Use U, bool SPLIT_K>
cudaError_t dispatch_shared_up_bm(
    int device,
    int base_kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    float limit,
    cudaStream_t stream) {
  switch (call->bm) {
    case 8:
      return launch_shared_up_variant<U, 8, SPLIT_K>(
          device, base_kid + 0, call, w_tmap, a_tmap, limit, stream);
    case 16:
      return launch_shared_up_variant<U, 16, SPLIT_K>(
          device, base_kid + 1, call, w_tmap, a_tmap, limit, stream);
    case 32:
      return launch_shared_up_variant<U, 32, SPLIT_K>(
          device, base_kid + 2, call, w_tmap, a_tmap, limit, stream);
    case 64:
      return launch_shared_up_variant<U, 64, SPLIT_K>(
          device, base_kid + 3, call, w_tmap, a_tmap, limit, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

// Checks the call and dispatches it to the kernel instance (and its per-device slot) its block
// rows and split select, which `U` plans or launches. A call of no rows does nothing.
template <Use U>
int32_t use_shared_up(hlse_shared_up_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->rows <= 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail_sh_up(call, "shared_up_native: invalid CUDA device");
  }

  if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
      call->w_sc_ptr == nullptr || call->h_codes_ptr == nullptr || call->h_scales_ptr == nullptr) {
    return fail_sh_up(call, "shared_up_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0u) {
    return fail_sh_up(call, "shared_up_native: operand pointers must be 16-byte aligned");
  }
  if (call->inter < 64 || (call->inter & 63) != 0 || call->depth < 128 ||
      (call->depth & 127) != 0 || call->splits < 1 || call->chunk_k < 128 ||
      (call->chunk_k & 127) != 0 || call->grid_blocks <= 0) {
    return fail_sh_up(call, "shared_up_native: invalid shape or split parameters");
  }
  if (call->splits > 1 && call->part_ptr == nullptr) {
    return fail_sh_up(call, "shared_up_native: split-K requires non-null part_ptr");
  }

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  constexpr bool encoding = U == Use::kLaunch;
  CUtensorMap w_tmap{};
  if (encoding && !encode_tmap_u8_2d(
                      &w_tmap,
                      call->w_ptr,
                      static_cast<uint64_t>(call->depth),
                      static_cast<uint64_t>(2 * call->inter),
                      static_cast<uint64_t>(call->depth),
                      128u,
                      64u)) {
    return fail_sh_up(call, "shared_up_native: cuTensorMapEncodeTiled failed for w_tmap");
  }
  CUtensorMap a_tmap{};
  const CUtensorMap* a_tmap_ptr = nullptr;
  if (call->bm >= 32) {
    if (encoding && !encode_tmap_u8_2d(
                        &a_tmap,
                        call->a_ptr,
                        static_cast<uint64_t>(call->depth),
                        static_cast<uint64_t>(call->rows),
                        static_cast<uint64_t>(call->depth),
                        128u,
                        static_cast<uint32_t>(call->bm))) {
      return fail_sh_up(call, "shared_up_native: cuTensorMapEncodeTiled failed for a_tmap");
    }
    a_tmap_ptr = &a_tmap;
  }

  const float limit = bits_to_f32(call->limit_bits);
  const bool is_split = call->splits > 1;
  cudaError_t err =
      is_split ? dispatch_shared_up_bm<U, true>(device, 4, call, w_tmap, a_tmap_ptr, limit, stream)
               : dispatch_shared_up_bm<U, false>(device, 0, call, w_tmap, a_tmap_ptr, limit, stream);
  if (err != cudaSuccess) {
    return fail_sh_up(call, cudaGetErrorString(err));
  }
  if (is_split && U == Use::kLaunch) {
    err = launch_pdl(
        shared_swiglu_quant_reduce_kernel,
        dim3(static_cast<unsigned>(call->rows), 1, 1),
        256,
        0,
        stream,
        static_cast<const float*>(call->part_ptr),
        static_cast<uint8_t*>(call->h_codes_ptr),
        static_cast<uint8_t*>(call->h_scales_ptr),
        call->rows,
        call->inter,
        limit,
        call->splits);
    if (err != cudaSuccess) {
      return fail_sh_up(call, cudaGetErrorString(err));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_shared_up_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_shared_up<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It raises the dynamic shared memory of
/// the kernel instance the call selects (once per device and instance), runs nothing on the
/// device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(const hlse_shared_up_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_shared_up_call*>(call);
  return use_shared_up<Use::kPlan>(reported, raw_stream);
}
#endif  // HLSE_NATIVE_SHARED_UP

// ============================================================================
// 6. Native Double-Buffered TMEM Fused `shared_down_combine`
//    Computes `out[tok, :] = bf16(shared_down(h)[tok, :] + sum_{j=0..TOP-1}
//    products[tok * TOP + j, :])` with host-encoded `__grid_constant__
//    CUtensorMap`, cycle-1 `mt0 == 0` `UTMAPF.L2.2D` static weight prefetch
//    before `ACQBULK`, L2 weight retention across `tiles_m > 1`, coherent
//    post-`ACQBULK` dynamic loads, and `dealloc < preexit`.
// ============================================================================
#ifdef HLSE_NATIVE_SHARED_DN

typedef struct hlse_shared_dn_call {
  const void* a_ptr;
  const void* a_sc_ptr;
  const void* w_ptr;
  const void* w_sc_ptr;
  const void* prod_ptr;
  void* out_ptr;
  int64_t rows;
  int64_t width;
  int64_t depth;
  int64_t bm;
  int64_t grid_blocks;
  char error[512];
} hlse_shared_dn_call;

static_assert(sizeof(hlse_shared_dn_call) == 600,
              "hlse_shared_dn_call size must match moe_sm100_build.py");
static_assert(offsetof(hlse_shared_dn_call, error) == 88,
              "hlse_shared_dn_call::error offset must match metadata.json");

namespace {

template <int BM, int STAGES, int TOP>
__device__ __forceinline__ void shared_dn_impl(
    const CUtensorMap* w_tmap,
    const CUtensorMap* a_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    const __nv_bfloat16* __restrict__ prod_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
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
  const uint64_t pf_policy = l2_evict_normal();
  const uint64_t w_hint = (tiles_m > 1) ? pf_policy : L2_EVICT_FIRST;

  // Prologue strictly BEFORE `griddepcontrol.wait`: initialize mbarriers and fire cycle-1
  // 1-thread TMA L2 prefetches (`mt0 == 0` only, avoiding duplicate prefetches across M-tiles)
  // on the host-encoded immutable checkpoint weight tensor map while upstream kernels drain.
  if (warp == 0) {
    if (blockIdx.x < static_cast<unsigned>(total_work) && elect_one()) {
      const int work0 = static_cast<int>(blockIdx.x);
      const int nt0 = work0 % n_tiles;
      const int mt0 = work0 / n_tiles;
      if (mt0 == 0) {
        tma_prefetch_2d(w_tmap, 0, nt0 * 128, pf_policy);
        if (depth >= 256) {
          tma_prefetch_2d(w_tmap, 128, nt0 * 128, pf_policy);
        }
      }
    }
  } else if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx`, 1 from Warp 4 lane 0 after scale/A packing.
      mbar_init(smem_u32(&s_mbars[s]), 2);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + b]), 1);
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 2 + b]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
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
          tma_load_2d_hint(smem_u32(s_w[stage]), w_tmap, k, n0, fb, w_hint);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(smem_u32(s_a[stage]), a_tmap, k, m0, fb, L2_EVICT_LAST);
          }
        }
        int ks = ks_i * 4;
        // `depth % 64 == 0` => `ks_w = depth / 32` is even and `ks` is a multiple of 4, so every
        // scale pointer `p` is at least 2-byte aligned.
        auto load_sc_nc = [&](const uint8_t* p) -> uint32_t {
          if (is_tail) {
            return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
          }
          if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
          }
          const uint16_t* p2 = reinterpret_cast<const uint16_t*>(p);
          return static_cast<uint32_t>(__ldg(p2 + 0)) |
                 (static_cast<uint32_t>(__ldg(p2 + 1)) << 16);
        };
        auto load_sc_coh = [&](const uint8_t* p) -> uint32_t {
          if (is_tail) {
            return static_cast<uint32_t>(ld_global_u16(p)) | 0x7F7F0000u;
          }
          if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return ld_global_u32(p);
          }
          return static_cast<uint32_t>(ld_global_u16(p)) |
                 (static_cast<uint32_t>(ld_global_u16(p + 2)) << 16);
        };
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            load_sc_nc(w_sc_g + 0 * ks_w + ks),
            load_sc_nc(w_sc_g + 1 * ks_w + ks),
            load_sc_nc(w_sc_g + 2 * ks_w + ks),
            load_sc_nc(w_sc_g + 3 * ks_w + ks));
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
                          ? ld_global_u4(a_ptr + static_cast<int64_t>(tok) * depth + col_k)
                          : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
          }
        }
        uint32_t as0 = (lane < BM && m0 + lane < rows)
                           ? load_sc_coh(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                           : 0x7F7F7F7Fu;
        uint32_t as1 = (BM == 64 && m0 + 32 + lane < rows)
                           ? load_sc_coh(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                           : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(fb);
        }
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
      // Overlap chunk-0 routed-expert product loads with Warp 4/5 `tcgen05` GEMM while preserving
      // bit-exact FP32 accumulation order (`shared + prod[0] + ... + prod[TOP-1]`).
      uint4 p_pre[TOP];
      int tok0 = m0 + row_g;
      if (tok0 < rows) {
        const __nv_bfloat16* pp0 =
            prod_ptr + static_cast<int64_t>(tok0) * TOP * width + col_base;
#pragma unroll
        for (int j = 0; j < TOP; ++j) {
          p_pre[j] = ld_global_u4(pp0 + static_cast<int64_t>(j) * width);
        }
      }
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
            uint4 u = (ci == 0) ? p_pre[j] : ld_global_u4(pp + static_cast<int64_t>(j) * width);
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
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  __trap();
#endif
}

template <int BM, int STAGES, int TOP>
__global__ void __launch_bounds__(192, 3) shared_dn_small_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    const __nv_bfloat16* __restrict__ prod_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth) {
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(depth);
  shared_dn_impl<BM, STAGES, TOP>(
      &w_tmap, nullptr, a_ptr, a_sc_ptr, w_sc_ptr, prod_ptr, out_ptr, rows, width, depth);
}

template <int BM, int STAGES, int TOP>
__global__ void __launch_bounds__(192, 3) shared_dn_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    const __nv_bfloat16* __restrict__ prod_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t width,
    int64_t depth) {
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(depth);
  shared_dn_impl<BM, STAGES, TOP>(
      &w_tmap, &a_tmap, nullptr, a_sc_ptr, w_sc_ptr, prod_ptr, out_ptr, rows, width, depth);
}

int32_t fail_sh_dn(hlse_shared_dn_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <Use U, int BM>
cudaError_t launch_shared_dn_variant(
    int device,
    int kid,
    const hlse_shared_dn_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    cudaStream_t stream) {
  constexpr int STAGES = 3;
  constexpr size_t kSmem = static_cast<size_t>(STAGES) * (16384u + static_cast<size_t>(BM) * 128u +
                                                          1024u) +
                           4096u + static_cast<size_t>(2 * STAGES + 4) * 8u + 64u;
  if constexpr (BM <= 16) {
    auto kernel = shared_dn_small_kernel<BM, STAGES, HLSE_TOP>;
    const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem);
    if (attr_err != cudaSuccess || U == Use::kPlan) {
      return attr_err;
    }
    return launch_pdl(
        kernel,
        dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
        192,
        kSmem,
        stream,
        w_tmap,
        static_cast<const uint8_t*>(call->a_ptr),
        static_cast<const uint8_t*>(call->a_sc_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr),
        static_cast<const __nv_bfloat16*>(call->prod_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->rows,
        call->width,
        call->depth);
  } else {
    auto kernel = shared_dn_tma_kernel<BM, STAGES, HLSE_TOP>;
    const cudaError_t attr_err = ensure_smem(device, kid, kernel, kSmem);
    if (attr_err != cudaSuccess || U == Use::kPlan) {
      return attr_err;
    }
    return launch_pdl(
        kernel,
        dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
        192,
        kSmem,
        stream,
        w_tmap,
        *a_tmap,
        static_cast<const uint8_t*>(call->a_sc_ptr),
        static_cast<const uint8_t*>(call->w_sc_ptr),
        static_cast<const __nv_bfloat16*>(call->prod_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->rows,
        call->width,
        call->depth);
  }
}

// Checks the call and dispatches it to the kernel instance (and its per-device slot) its block
// rows select, which `U` plans or launches. A call of no rows does nothing.
template <Use U>
int32_t use_shared_dn(hlse_shared_dn_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->rows <= 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail_sh_dn(call, "shared_dn_native: invalid CUDA device");
  }

  if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
      call->w_sc_ptr == nullptr || call->prod_ptr == nullptr || call->out_ptr == nullptr) {
    return fail_sh_dn(call, "shared_dn_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0u) {
    return fail_sh_dn(call, "shared_dn_native: operand pointers must be 16-byte aligned");
  }
  if (call->width < 128 || (call->width & 127) != 0 || call->depth < 64 ||
      (call->depth & 63) != 0 || call->grid_blocks <= 0) {
    return fail_sh_dn(call, "shared_dn_native: invalid shape or grid");
  }

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  constexpr bool encoding = U == Use::kLaunch;
  CUtensorMap w_tmap{};
  if (encoding && !encode_tmap_u8_2d(
                      &w_tmap,
                      call->w_ptr,
                      static_cast<uint64_t>(call->depth),
                      static_cast<uint64_t>(call->width),
                      static_cast<uint64_t>(call->depth),
                      128u,
                      128u)) {
    return fail_sh_dn(call, "shared_dn_native: cuTensorMapEncodeTiled failed for w_tmap");
  }
  CUtensorMap a_tmap{};
  const CUtensorMap* a_tmap_ptr = nullptr;
  if (call->bm >= 32) {
    if (encoding && !encode_tmap_u8_2d(
            &a_tmap,
            call->a_ptr,
            static_cast<uint64_t>(call->depth),
            static_cast<uint64_t>(call->rows),
            static_cast<uint64_t>(call->depth),
            128u,
            static_cast<uint32_t>(call->bm))) {
      return fail_sh_dn(call, "shared_dn_native: cuTensorMapEncodeTiled failed for a_tmap");
    }
    a_tmap_ptr = &a_tmap;
  }

  cudaError_t err = cudaSuccess;
  switch (call->bm) {
    case 8:
      err = launch_shared_dn_variant<U, 8>(device, 0, call, w_tmap, a_tmap_ptr, stream);
      break;
    case 16:
      err = launch_shared_dn_variant<U, 16>(device, 1, call, w_tmap, a_tmap_ptr, stream);
      break;
    case 32:
      err = launch_shared_dn_variant<U, 32>(device, 2, call, w_tmap, a_tmap_ptr, stream);
      break;
    case 64:
      err = launch_shared_dn_variant<U, 64>(device, 3, call, w_tmap, a_tmap_ptr, stream);
      break;
    default:
      return fail_sh_dn(call, "shared_dn_native: bm must be 8, 16, 32, or 64");
  }
  if (err != cudaSuccess) {
    return fail_sh_dn(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_shared_dn_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_shared_dn<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It raises the dynamic shared memory of
/// the kernel instance the call selects (once per device and instance), runs nothing on the
/// device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(const hlse_shared_dn_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_shared_dn_call*>(call);
  return use_shared_dn<Use::kPlan>(reported, raw_stream);
}
#endif  // HLSE_NATIVE_SHARED_DN
