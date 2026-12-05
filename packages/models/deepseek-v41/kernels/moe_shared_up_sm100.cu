// SPDX-License-Identifier: Apache-2.0
//
// Standalone Blackwell `sm_100a` zero-VRAM `SharedUpSwigluQuant` native module.
//
// Kept separate from `moe_sm100.cu` so `expert_up_native`'s module digest and packed-scale
// cache remain frozen at `0 B` extra VRAM across hot updates. Key optimizations:
//   1. `0 B` static SMEM (moves `s_tmem` into the dynamic SMEM tail, eliminating `nvcc`'s
//      1,024 B static alignment pad and unlocking true 3 CTAs/SM across `BM = 8..64` split-K).
//   2. Warp-coalesced `w_scale` preload + `__shfl_sync` broadcast (up to 32 K-slabs loaded once
//      in 4 coalesced 128 B transactions instead of 4 scalar `__ldg`s per K-slab).
//   3. Optional 1D NVIDIA `128x4 VEC32_UE8M0` pre-swizzled `h_scales` output with mandatory
//      `127u` (`1.0`) row/column padding in both split-K reduce and single-pass fused epilogue,
//      eliminating all 43 `swizzle_a_scale` launches/step before cuBLASLt `Mxfp8Gemm`.
//   4. High-BS (`129 <= rows <= 256`, `bm = 64`, `splits >= 2`, `depth % 256 == 0`) single-kernel
//      `cluster=(1,1,2)` symmetric 50/50 `STAS.128` DSMEM split-K=2 `tcgen05` (`72` CTAs Target /
//      `54` CTAs DSpark, default L1 carveout preserved, `0 B` global `part` traffic, `0` separate
//      `256`-CTA `reduce` launches, `1` epilogue `bar.sync`, 4-warp parallel SwiGLU+MXFP8 quant).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include "hlse_pdl.h"
#include "hlse_plan.h"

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
  int64_t swizzle_scales;
  char error[512];
} hlse_shared_up_call;

static_assert(sizeof(hlse_shared_up_call) == 640,
              "hlse_shared_up_call size must match moe_shared_up_sm100_build.py");
static_assert(offsetof(hlse_shared_up_call, error) == 128,
              "hlse_shared_up_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxDevices = 16;
static constexpr int kNumKernelSlots = 20;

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
  // The plan entry raises the attributes before any capture of a launch; a launch no plan
  // preceded raises them itself, possibly while a capture is open: swap to `Relaxed` and restore.
  // Align `MaxShared` (`228 KiB` SMEM) with `router_gate_tcgen05`, concurrent `route_align_sk_16w`,
  // `SharedDown`, and `ExpertUp` to eliminate per-layer SMEM/L1 carveout drains (`84`/step at BS=64).
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
  cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(kernel),
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel),
        cudaFuncAttributePreferredSharedMemoryCarveout,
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
cudaError_t launch_pdl_cluster_z2(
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
  attrs[1].val.clusterDim.z = 2u;
  config.attrs = attrs;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename... Args>
cudaError_t launch_pdl_cluster_z4(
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
  attrs[1].val.clusterDim.z = 4u;
  config.attrs = attrs;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, kernel, args...);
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

float bits_to_f32(int64_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Coherent non-`.nc` global load for upstream-produced `part_ptr`.
__device__ __forceinline__ float ld_global_f32(const void* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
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

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index within one [ceil128(m), ceil4(k_sf)] group.
__device__ __forceinline__ size_t dsv41_sf_swizzle_idx(int r, int c, int k_sf_tiles) {
  const int r_tile = r >> 7;
  const int c_tile = c >> 2;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  const int c_in_4 = c & 3;
  return (static_cast<size_t>(r_tile) * k_sf_tiles + c_tile) * 512ULL +
         (static_cast<size_t>(r_in_32) * 16ULL + r_sub * 4ULL + c_in_4);
}

// Writes one UE8M0 scale byte in 128x4 swizzled layout and distributes mandatory 127u (`1.0`)
// padding across all rows in [n_rows, ceil128(n_rows)) and all cols in [k_sf, ceil4(k_sf)).
__device__ __forceinline__ void dsv41_store_sf_swizzled(
    uint8_t* __restrict__ scales_ptr,
    int r,
    int c,
    int n_rows,
    int k_sf,
    uint8_t exp_code) {
  const int k_sf_tiles = (k_sf + 3) >> 2;
  const int k_sf_pad = k_sf_tiles << 2;
  scales_ptr[dsv41_sf_swizzle_idx(r, c, k_sf_tiles)] = exp_code;
  if (c == k_sf - 1) {
#pragma unroll 1
    for (int pc = k_sf; pc < k_sf_pad; ++pc) {
      scales_ptr[dsv41_sf_swizzle_idx(r, pc, k_sf_tiles)] = 127u;
    }
  }
  if (n_rows & 127) {
    const int m_pad = (n_rows + 127) & ~127;
#pragma unroll 1
    for (int pr = n_rows + r; pr < m_pad; pr += n_rows) {
      scales_ptr[dsv41_sf_swizzle_idx(pr, c, k_sf_tiles)] = 127u;
      if (c == k_sf - 1) {
#pragma unroll 1
        for (int pc = k_sf; pc < k_sf_pad; ++pc) {
          scales_ptr[dsv41_sf_swizzle_idx(pr, pc, k_sf_tiles)] = 127u;
        }
      }
    }
  }
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

// Pin pre-`ACQBULK` immutable weight/scale loads strictly above `griddepcontrol.wait` via a
// never-taken predicated trap so `ptxas` cannot sink them below `ACQBULK`.
__device__ __forceinline__ void pin_before_wait(uint32_t dep, const void* non_null_ptr) {
  const uint64_t never = reinterpret_cast<uint64_t>(non_null_ptr);
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :
      : "r"(dep), "l"(never)
      : "memory");
}

template <typename T>
__device__ __forceinline__ const T* launder_after_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ uint32_t ld_nc_noalloc_256b_u32(const void* ptr) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// Weak coherent non-`.nc` global load for laundered step-written tensors (`a_sc_ptr`, `part_ptr`).
__device__ __forceinline__ uint32_t ld_global_weak_u32(const void* ptr) {
  uint32_t v;
  asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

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

__device__ __forceinline__ void mbar_expect_tx_only(uint32_t addr, uint32_t tx_bytes) {
  asm volatile(
      "mbarrier.expect_tx.shared::cta.b64 [%0], %1;"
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

__device__ __forceinline__ uint64_t l2_evict_normal() {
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

__device__ __forceinline__ void tma_prefetch_2d(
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

__device__ __forceinline__ uint32_t shared_cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void shared_cluster_sync_relaxed() {
  asm volatile(
      "barrier.cluster.arrive.relaxed.aligned;\n"
      "barrier.cluster.wait.aligned;\n"
      :
      :
      : "memory");
}

__device__ __forceinline__ void shared_stas_cluster_f4(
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
#endif  // __CUDA_ARCH_FEAT_SM100_ALL

template <int BM, int STAGES, bool SPLIT_K, bool SWIZZLE>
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

  // Dynamic-only SMEM (`0 B` static SMEM — avoids `nvcc`'s 1,024 B static alignment pad).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_a)[A_BYTES] = reinterpret_cast<uint8_t (*)[A_BYTES]>(smem_raw + STAGES * W_BYTES);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + STAGES * (W_BYTES + A_BYTES));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + STAGES);
  uint8_t* s_epi = reinterpret_cast<uint8_t*>(s_sfb + STAGES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi + (SPLIT_K ? 0 : 2048));
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 2 * STAGES + 2);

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
  const uint64_t w_hint = (tiles_m > 1) ? L2_EVICT_LAST : L2_EVICT_FIRST;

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
        if constexpr (BM >= 32) {
          if (k0 + 128 < k1) {
            tma_prefetch_2d(w_tmap, k0 + 128, gate_r0, pf_policy);
            tma_prefetch_2d(w_tmap, k0 + 128, up_r0, pf_policy);
          }
        }
      }
    }
  } else if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 2: 1 from TMA `expect_tx` (Warp 4), 1 from scale/A packing (Warp 6 for
      // `BM >= 32`, Warp 4 lane 0 for `BM <= 16`).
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
    uint32_t a = smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];
  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty = smem_u32(&s_mbars[2 * STAGES + 1]);

  if (warp == 4) {
    if constexpr (BM >= 32) {
      // Pure 1-thread `elect_one()` hardware TMA producer: fires `w_gate`, `w_up`, and `a` 2D TMA
      // loads completely decoupled from Warp 6's `a_sc_ptr` loads and `fence.proxy.async`.
      if (elect_one()) {
        int stage = 0;
        uint32_t empty_ph = 1u;
        int slab_total = 0;
        for (int work = static_cast<int>(blockIdx.x); work < total_work;
             work += static_cast<int>(gridDim.x)) {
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
          for (int k = k_start; k < k_end; k += 128) {
            if (slab_total >= STAGES) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
            }
            uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
            mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + A_BYTES));
            tma_load_2d_hint(smem_u32(s_w[stage]) + 0, w_tmap, k, gate_r0, fb, w_hint);
            tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, w_tmap, k, up_r0, fb, w_hint);
            tma_load_2d_hint(smem_u32(s_a[stage]), a_tmap, k, m0, fb, L2_EVICT_LAST);
            if (++stage == STAGES) {
              stage = 0;
              empty_ph ^= 1u;
            }
            ++slab_total;
          }
        }
      }
    } else {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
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
        const int k_end_s = k_end >> 5;
        const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
        const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;

        // Preload up to 32 K-slabs (`4,096` K elements) of immutable `w_scale` in 4 coalesced
        // 128-byte warp transactions, then broadcast via `__shfl_sync` inside the K-slab loop.
        for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
          const int blk_end = min(k_blk + 4096, k_end);
          const int ks_l = (k_blk >> 5) + lane * 4;
          uint32_t wg0 = 0u;
          uint32_t wg1 = 0u;
          uint32_t wu0 = 0u;
          uint32_t wu1 = 0u;
          if (ks_l < k_end_s) {
            wg0 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks_l));
            wg1 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks_l));
            wu0 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks_l));
            wu1 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks_l));
          }

          int slab_in_blk = 0;
          for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
            if (slab_total >= STAGES) {
              if (lane == 0) {
                mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
              }
              __syncwarp();
            }
            uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
            if (lane == 0) {
              mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES));
              tma_load_2d_hint(smem_u32(s_w[stage]) + 0, w_tmap, k, gate_r0, fb, w_hint);
              tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, w_tmap, k, up_r0, fb, w_hint);
            }
            reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
                __shfl_sync(0xFFFFFFFFu, wg0, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wg1, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wu0, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wu1, slab_in_blk));
            uint8_t* sa = s_a[stage];
            constexpr int ITERS = (BM * 8) / 32;
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
              int idx = it * 32 + lane;
              int r = idx >> 3;
              int c16 = idx & 7;
              int tok = m0 + r;
              uint4 v =
                  (tok < rows)
                      ? ld_global_u4(a_ptr + static_cast<int64_t>(tok) * depth + k + (c16 << 4))
                      : make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
            }
            int ks = k >> 5;
            uint32_t as0 = (lane < BM && m0 + lane < rows)
                               ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                               : 0x7F7F7F7Fu;
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(as0, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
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
      }
    }
  } else if (BM >= 32 && warp == 6) {
    if constexpr (BM >= 32) {
      // Dedicated async scale worker: coalesced `w_scale` preload + coherent `a_scale` packing
      // into `s_sfa[stage]`/`s_sfb[stage]`, overlapping 100% with Warp 4's hardware TMA queue.
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
        int sp = SPLIT_K ? (work % static_cast<int>(splits)) : 0;
        int tmp = SPLIT_K ? (work / static_cast<int>(splits)) : work;
        int nt = tmp % n_tiles;
        int mt = tmp / n_tiles;
        int m0 = mt * BM;
        int k_start = SPLIT_K ? (sp * static_cast<int>(chunk_k)) : 0;
        int k_end = SPLIT_K ? min(k_start + static_cast<int>(chunk_k), static_cast<int>(depth))
                            : static_cast<int>(depth);
        const int k_end_s = k_end >> 5;
        const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
        const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;

        for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
          const int blk_end = min(k_blk + 4096, k_end);
          const int ks_l = (k_blk >> 5) + lane * 4;
          uint32_t wg0 = 0u;
          uint32_t wg1 = 0u;
          uint32_t wu0 = 0u;
          uint32_t wu1 = 0u;
          if (ks_l < k_end_s) {
            wg0 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks_l));
            wg1 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks_l));
            wu0 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks_l));
            wu1 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks_l));
          }

          int slab_in_blk = 0;
          for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
            if (slab_total >= STAGES) {
              if (lane == 0) {
                mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
              }
              __syncwarp();
            }
            reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
                __shfl_sync(0xFFFFFFFFu, wg0, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wg1, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wu0, slab_in_blk),
                __shfl_sync(0xFFFFFFFFu, wu1, slab_in_blk));
            int ks = k >> 5;
            uint32_t as0 =
                (m0 + lane < rows)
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
              mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
            }
            if (++stage == STAGES) {
              stage = 0;
              empty_ph ^= 1u;
            }
            ++slab_total;
          }
        }
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t full_ph = 0u;
      uint32_t acc_empty_ph = 0u;
      int w_idx = 0;
      for (int work = static_cast<int>(blockIdx.x); work < total_work;
           work += static_cast<int>(gridDim.x)) {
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
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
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
                int r_idx = m0 + mc + m;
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
                if constexpr (BM >= 32) {
                  const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&f8));
                  const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                  const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                  const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
                  if ((lane & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(
                        h_codes_ptr + static_cast<int64_t>(r_idx) * inter + col_g) =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                  }
                } else {
                  h_codes_ptr[static_cast<int64_t>(r_idx) * inter + col_g] =
                      *reinterpret_cast<uint8_t*>(&f8);
                }
                if (lane == 0) {
                  if constexpr (SWIZZLE) {
                    dsv41_store_sf_swizzled(
                        h_scales_ptr, r_idx, sc_col, static_cast<int>(rows), inter_s, eb);
                  } else {
                    h_scales_ptr[static_cast<int64_t>(r_idx) * inter_s + sc_col] = eb;
                  }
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

template <int BM, int STAGES, bool SPLIT_K, bool SWIZZLE>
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
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  HLSE_PDL_CONSTANT(chunk_k);
  shared_up_impl<BM, STAGES, SPLIT_K, SWIZZLE>(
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

template <int BM, int STAGES, bool SPLIT_K, bool SWIZZLE>
__global__ void __launch_bounds__(224, (BM == 64 && !SPLIT_K) ? 2 : 3) shared_up_tma_kernel(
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
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  HLSE_PDL_CONSTANT(chunk_k);
  shared_up_impl<BM, STAGES, SPLIT_K, SWIZZLE>(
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

// High-BS (`129 <= rows <= 256`, `bm = 64`, `depth % 256 == 0`) single-kernel fused
// `cluster=(1,1,2)` symmetric 50/50 `STAS.128` DSMEM split-K=2 `SharedUpSwigluQuant`:
// - Grid `(n_tiles, tiles_m, 2)` -> `72` CTAs (`36` pairs) at `rows = 256`, `54` CTAs (`27` pairs)
//   at `rows = 192`: fits in 1 wave alongside `64`-CTA `route_align_sk_16w` (`72 + 64 = 136 <= 148`
//   SMs) on default `100 KiB` SMEM / `156 KiB` L1D carveout (zero L1 starvation).
// - Zero `barrier.cluster` before `ACQBULK` or inside the `cta_group::1` mainloop; after `acc_full`
//   and `__syncthreads()`, dead `s_w/s_a` (`72 KiB`) hosts `16 KiB` `s_dsmem_f4` + `4 KiB` `s_up` +
//   `4 KiB` `s_gate` (`+0 B` extra SMEM, `0 B` global `part` traffic, `0` `reduce` kernel launches).
// - Symmetric 50/50 split: `rank 0` reduces+quantizes rows `0..31` (`m0..m0+31`) and `rank 1`
//   reduces+quantizes rows `32..63` (`m0+32..m0+63`) using all 4 epilogue warps (`1` `bar.sync`).
template <bool SWIZZLE>
__global__ void __cluster_dims__(1, 1, 2) __launch_bounds__(224, 1)
    shared_up_bm64_c2_dsmem_kernel(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap a_tmap,
        const uint8_t* __restrict__ a_sc_ptr,
        const uint8_t* __restrict__ w_sc_ptr,
        uint8_t* __restrict__ h_codes_ptr,
        uint8_t* __restrict__ h_scales_ptr,
        int64_t rows,
        int64_t inter,
        int64_t depth,
        float limit) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  static constexpr int BM = 64;
  static constexpr int STAGES = 3;
  static constexpr int ACC_COLS = 64;
  static constexpr int TMEM_COLS = 128;
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BM / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800000u | N_BITS | 0x00u,
      0x28800000u | N_BITS | 0x10u,
      0x48800000u | N_BITS | 0x20u,
      0x68800000u | N_BITS | 0x30u,
  };
  static constexpr int W_BYTES = 16384;
  static constexpr int A_BYTES = BM * 128;  // 8,192 B
  static constexpr uint32_t DSMEM_TX_BYTES = 16384u;

  // Dynamic-only SMEM (`0 B` static SMEM): `49,152 + 24,576 + 1,536 + 1,536 + 72 + 16 = 76,888 ->
  // 76,928 B` (`75.125 KiB`; `+ 1,024 B` reserved = `77,952 <= 102,400 B` -> `156 KiB` L1D).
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
  const uint32_t rank = shared_cluster_ctarank();
  const uint32_t peer = rank ^ 1u;
  const int k_half = static_cast<int>(depth >> 1);
  const int k_start = (rank == 0u) ? 0 : k_half;
  const int k_end = (rank == 0u) ? k_half : static_cast<int>(depth);
  const int n_slabs = k_half >> 7;
  const int gate_r0 = nt * 64;
  const int up_r0 = static_cast<int>(inter) + gate_r0;
  const int m0 = mt * BM;
  const int ks_w = static_cast<int>(depth >> 5);
  const int inter_s = static_cast<int>(inter >> 5);
  const uint64_t pf_policy = l2_evict_normal();

  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t mb_dsmem = smem_u32(&s_mbars[2 * STAGES + 1]);

  // Prologue strictly BEFORE `griddepcontrol.wait` (zero dynamic reads, zero TMEM, zero cluster
  // barrier): initialize all mbarriers with cluster release fence and prefetch immutable W tiles.
  if (warp == 0) {
    if (mt == 0 && elect_one()) {
      tma_prefetch_2d(&w_tmap, k_start, gate_r0, pf_policy);
      tma_prefetch_2d(&w_tmap, k_start, up_r0, pf_policy);
      if (k_start + 128 < k_end) {
        tma_prefetch_2d(&w_tmap, k_start + 128, gate_r0, pf_policy);
        tma_prefetch_2d(&w_tmap, k_start + 128, up_r0, pf_policy);
      }
    }
  } else if (tid == 32) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(mb_full + static_cast<uint32_t>(s) * 8u, 2);
      mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1);
    }
    mbar_init(acc_full, 1);
    mbar_init(mb_dsmem, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem_ptr);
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
        mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES + A_BYTES));
        tma_load_2d_hint(smem_u32(s_w[stage]) + 0, &w_tmap, k, gate_r0, fb, L2_EVICT_LAST);
        tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, &w_tmap, k, up_r0, fb, L2_EVICT_LAST);
        tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, m0, fb, L2_EVICT_LAST);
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
    const int k_end_s = k_end >> 5;
    const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
    const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;

    for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
      const int blk_end = min(k_blk + 4096, k_end);
      const int ks_l = (k_blk >> 5) + lane * 4;
      uint32_t wg0 = 0u;
      uint32_t wg1 = 0u;
      uint32_t wu0 = 0u;
      uint32_t wu1 = 0u;
      if (ks_l < k_end_s) {
        wg0 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks_l));
        wg1 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks_l));
        wu0 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks_l));
        wu1 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks_l));
      }

      int slab_in_blk = 0;
      for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
        if (slab_total >= STAGES) {
          if (lane == 0) {
            mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
          }
          __syncwarp();
        }
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            __shfl_sync(0xFFFFFFFFu, wg0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wg1, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wu0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wu1, slab_in_blk));
        const int ks = k >> 5;
        const uint32_t as0 =
            (m0 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        const uint32_t as1 =
            (m0 + 32 + lane < rows)
                ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
            make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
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
    }
  } else {
    mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
  }

  // Arm local `mb_dsmem` for `16 KiB` incoming `STAS.128` from cluster peer, sync CTA so all
  // mainloop `s_w`/`s_a` reads are 100% finished before reusing `smem_raw`, then Cluster Sync #1.
  if (tid == 0) {
    mbar_expect_tx(mb_dsmem, DSMEM_TX_BYTES);
  }
  __syncthreads();
  shared_cluster_sync_relaxed();

  if (warp < 4) {
    const uint32_t td = tmem + (static_cast<uint32_t>(warp) << 21);
    const uint32_t own_mc = (rank == 0u) ? 0u : 32u;
    const uint32_t peer_mc = (rank == 0u) ? 32u : 0u;
    float4* const s_dsmem_f4 = reinterpret_cast<float4*>(smem_raw);
    __nv_bfloat16* const s_up = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* const s_gate = reinterpret_cast<__nv_bfloat16*>(smem_raw + 20480);

    // Phase 1: Full-duplex `16 KiB` `STAS.128` exchange of the peer CTA's 32 rows (2x `x16`
    // TMEM loads -> 8x `STAS.128`, reusing only 16 float registers).
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float sv[16];
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
            "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]),
            "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15])
          : "r"(td + peer_mc + static_cast<uint32_t>(half * 16)));
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        shared_stas_cluster_f4(
            &s_dsmem_f4[(half * 4 + g) * 128 + tid],
            mb_dsmem,
            peer,
            make_float4(sv[g * 4 + 0], sv[g * 4 + 1], sv[g * 4 + 2], sv[g * 4 + 3]));
      }
    }

    // Phase 2: Load own first 16 TMEM rows overlapped with peer's in-flight `16 KiB` `STAS.128`,
    // then wait `mb_dsmem` and reduce both 16-row halves into `s_gate[32][64]` / `s_up[32][64]`.
    const int row_base = m0 + static_cast<int>(own_mc);
    const int own_lim = max(0, min(32, static_cast<int>(rows) - row_base));
    const int c64 = (warp & 1) * 32 + lane;
    __nv_bfloat16* const dst_bf16 = (warp < 2) ? s_gate : s_up;

    float ov0[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(ov0[0]), "=f"(ov0[1]), "=f"(ov0[2]), "=f"(ov0[3]), "=f"(ov0[4]), "=f"(ov0[5]),
          "=f"(ov0[6]), "=f"(ov0[7]), "=f"(ov0[8]), "=f"(ov0[9]), "=f"(ov0[10]), "=f"(ov0[11]),
          "=f"(ov0[12]), "=f"(ov0[13]), "=f"(ov0[14]), "=f"(ov0[15])
        : "r"(td + own_mc + 0u));

    mbar_wait(mb_dsmem, 0u);

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 pv = s_dsmem_f4[g * 128 + tid];
      dst_bf16[(g * 4 + 0) * 64 + c64] = __float2bfloat16(ov0[g * 4 + 0] + pv.x);
      dst_bf16[(g * 4 + 1) * 64 + c64] = __float2bfloat16(ov0[g * 4 + 1] + pv.y);
      dst_bf16[(g * 4 + 2) * 64 + c64] = __float2bfloat16(ov0[g * 4 + 2] + pv.z);
      dst_bf16[(g * 4 + 3) * 64 + c64] = __float2bfloat16(ov0[g * 4 + 3] + pv.w);
    }

    float ov1[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(ov1[0]), "=f"(ov1[1]), "=f"(ov1[2]), "=f"(ov1[3]), "=f"(ov1[4]), "=f"(ov1[5]),
          "=f"(ov1[6]), "=f"(ov1[7]), "=f"(ov1[8]), "=f"(ov1[9]), "=f"(ov1[10]), "=f"(ov1[11]),
          "=f"(ov1[12]), "=f"(ov1[13]), "=f"(ov1[14]), "=f"(ov1[15])
        : "r"(td + own_mc + 16u));

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 pv = s_dsmem_f4[(4 + g) * 128 + tid];
      dst_bf16[(16 + g * 4 + 0) * 64 + c64] = __float2bfloat16(ov1[g * 4 + 0] + pv.x);
      dst_bf16[(16 + g * 4 + 1) * 64 + c64] = __float2bfloat16(ov1[g * 4 + 1] + pv.y);
      dst_bf16[(16 + g * 4 + 2) * 64 + c64] = __float2bfloat16(ov1[g * 4 + 2] + pv.z);
      dst_bf16[(16 + g * 4 + 3) * 64 + c64] = __float2bfloat16(ov1[g * 4 + 3] + pv.w);
    }

    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
    asm volatile("bar.sync 1, 128;");

    // Phase 3: All 4 epilogue warps (`128` threads) run SwiGLU + MXFP8 quantize in parallel:
    // warps `0, 1` process even rows `m = 0, 2, ...`, warps `2, 3` process odd rows `m = 1, 3, ...`.
    const int col_g = nt * 64 + c64;
    const int sc_col = nt * 2 + (warp & 1);
    const int m_start = warp >> 1;
#pragma unroll 4
    for (int m = m_start; m < own_lim; m += 2) {
      const int r_idx = row_base + m;
      const float gm = fminf(__bfloat162float(s_gate[m * 64 + c64]), limit);
      const float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
      const float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um));
      float am = fabsf(hv);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
      }
      am = fmaxf(am, 1e-4f);
      const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
      const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
      const __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
      const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f8));
      const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
      const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
      const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
      if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(h_codes_ptr + static_cast<int64_t>(r_idx) * inter + col_g) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
      if (lane == 0) {
        if constexpr (SWIZZLE) {
          dsv41_store_sf_swizzled(
              h_scales_ptr, r_idx, sc_col, static_cast<int>(rows), inter_s, eb);
        } else {
          h_scales_ptr[static_cast<int64_t>(r_idx) * inter_s + sc_col] = eb;
        }
      }
    }
  }

  // Cluster Sync #2 preserves peer DSMEM lifetime until both CTAs finish `STAS.128` + `STG`,
  // strictly before TMEM deallocation and PDL `launch_dependents`.
  __syncthreads();
  shared_cluster_sync_relaxed();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)h_codes_ptr;
  (void)h_scales_ptr;
  (void)rows;
  (void)inter;
  (void)depth;
  (void)limit;
  __trap();
#endif
}

// Single-kernel 4-CTA `cluster=(1,1,4)` DSMEM split-K=4 fused `SharedUpSwigluQuant` (`BM in
// {32, 64, 128}`):
// - Launches `n_tiles * tiles_m * 4` CTAs (`72` CTAs at BS=64 `BM=128`, `72` at BS=32 `BM=64`,
//   `72` at BS=16 `BM=32`), keeping the default `156 KiB` L1D carveout (`64.6 KiB` / `76.9 KiB` /
//   `66.1 KiB` dynamic SMEM, `0 B` static SMEM) and leaving `76` SMs free for concurrent `router_aux`.
// - Pre-`griddepcontrol.wait` prologue initializes uniform 33-arrival `mb_full` barriers,
//   TMA-streams static weight slabs `0..pre_w-1` into `s_w`, and preloads the first 4096-K block
//   of `w_sc` (all 10 slabs for `K=5120`).
// - Post-mainloop dead `s_w/s_a` hosts `12–48 KiB` `s_dsmem_f4` + `2–8 KiB` `s_up`/`s_gate`
//   (`+0 B` extra SMEM, `0 B` HBM partials, `0` reduce launches). Each rank owns `CHUNK = BM / 4`
//   rows (`8` @ BM=32, `16` @ BM=64, `32` @ BM=128), scatters 3 peer slices via full-duplex
//   `STAS.128`, reduces in-register into BF16 SMEM, and runs 4-warp parallel SwiGLU + MXFP8 quant.
template <int BM, bool SWIZZLE>
__global__ void __cluster_dims__(1, 1, 4) __launch_bounds__(224, 1)
    shared_up_c4_dsmem_kernel(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap a_tmap,
        const uint8_t* __restrict__ a_sc_ptr,
        const uint8_t* __restrict__ w_sc_ptr,
        uint8_t* __restrict__ h_codes_ptr,
        uint8_t* __restrict__ h_scales_ptr,
        int64_t rows,
        int64_t inter,
        int64_t depth,
        float limit) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(inter);
  HLSE_PDL_CONSTANT(depth);
  static_assert(
      BM == 32 || BM == 64 || BM == 128,
      "shared_up_c4_dsmem_kernel supports BM in {32, 64, 128}");
  static constexpr int STAGES = 3;
  static constexpr int ACC_COLS = BM;
  static constexpr int TMEM_COLS = (BM == 128) ? 256 : 128;
  static constexpr uint32_t N_BITS = static_cast<uint32_t>(BM / 8) << 17;
  static constexpr uint32_t IDESC[4] = {
      0x08800000u | N_BITS | 0x00u,
      0x28800000u | N_BITS | 0x10u,
      0x48800000u | N_BITS | 0x20u,
      0x68800000u | N_BITS | 0x30u,
  };
  static constexpr int W_BYTES = 16384;
  static constexpr int A_BYTES = BM * 128;
  static constexpr int CHUNK = BM / 4;  // 8 @ BM=32, 16 @ BM=64, 32 @ BM=128
  static constexpr int NG = CHUNK / 4;  // 2 @ BM=32,  4 @ BM=64,  8 @ BM=128
  static constexpr uint32_t DSMEM_TX_BYTES = 3u * 128u * static_cast<uint32_t>(CHUNK) * 4u;
  static_assert(
      DSMEM_TX_BYTES + 2u * static_cast<uint32_t>(CHUNK) * 128u <=
          static_cast<uint32_t>(STAGES) * static_cast<uint32_t>(W_BYTES + A_BYTES + 1024),
      "c4_dsmem epilogue staging must fit strictly before s_mbars");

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
  const uint32_t rank = shared_cluster_ctarank();
  const int k_quarter = static_cast<int>(depth >> 2);
  const int k_start = static_cast<int>(rank) * k_quarter;
  const int k_end = k_start + k_quarter;
  const int n_slabs = k_quarter >> 7;
  const int gate_r0 = nt * 64;
  const int up_r0 = static_cast<int>(inter) + gate_r0;
  const int m0 = mt * BM;
  const int ks_w = static_cast<int>(depth >> 5);
  const int k_end_s = k_end >> 5;
  const int inter_s = static_cast<int>(inter >> 5);

  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t mb_dsmem = smem_u32(&s_mbars[2 * STAGES + 1]);

  // Pre-wait prologue: initialize uniform 33-arrival `mb_full` barriers, TMA-stream initial
  // static weight slabs `0..pre_w-1` into `s_w`, and preload the first 4096-K block of `w_sc`.
  // When `rows <= BM` (`tiles_m == 1`, BS=1..8), weights have no cross-M-tile reuse so use
  // `L2_EVICT_FIRST` to avoid evicting hot activations/KV from L2.
  const uint64_t w_hint = (rows > BM) ? L2_EVICT_LAST : L2_EVICT_FIRST;
  const int pre_w = min(STAGES, n_slabs);
  uint32_t wg0_pre = 0u;
  uint32_t wg1_pre = 0u;
  uint32_t wu0_pre = 0u;
  uint32_t wu1_pre = 0u;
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
        const int ks_slab = k_start + s * 128;
        mbar_expect_tx_only(fb, static_cast<uint32_t>(W_BYTES));
        tma_load_2d_hint(smem_u32(s_w[s]) + 0, &w_tmap, ks_slab, gate_r0, fb, w_hint);
        tma_load_2d_hint(smem_u32(s_w[s]) + 8192, &w_tmap, ks_slab, up_r0, fb, w_hint);
      }
    }
  } else if (warp == 6) {
    const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
    const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;
    const int ks_l = (k_start >> 5) + lane * 4;
    if (ks_l < k_end_s) {
      wg0_pre = ld_nc_noalloc_256b_u32(w_scg + 0 * ks_w + ks_l);
      wg1_pre = ld_nc_noalloc_256b_u32(w_scg + 1 * ks_w + ks_l);
      wu0_pre = ld_nc_noalloc_256b_u32(w_scu + 0 * ks_w + ks_l);
      wu1_pre = ld_nc_noalloc_256b_u32(w_scu + 1 * ks_w + ks_l);
      pin_before_wait(wg0_pre ^ wg1_pre ^ wu0_pre ^ wu1_pre, w_sc_ptr);
    }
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
          tma_load_2d_hint(smem_u32(s_w[stage]) + 0, &w_tmap, k, gate_r0, fb, w_hint);
          tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, &w_tmap, k, up_r0, fb, w_hint);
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
    const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
    const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;

    for (int k_blk = k_start; k_blk < k_end; k_blk += 4096) {
      const int blk_end = min(k_blk + 4096, k_end);
      uint32_t wg0 = wg0_pre;
      uint32_t wg1 = wg1_pre;
      uint32_t wu0 = wu0_pre;
      uint32_t wu1 = wu1_pre;
      if (k_blk > k_start) {
        const int ks_l = (k_blk >> 5) + lane * 4;
        wg0 = 0u;
        wg1 = 0u;
        wu0 = 0u;
        wu1 = 0u;
        if (ks_l < k_end_s) {
          wg0 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks_l));
          wg1 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks_l));
          wu0 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks_l));
          wu1 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks_l));
        }
      }

      int slab_in_blk = 0;
      for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
        if (slab_total >= STAGES) {
          mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
        }
        reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
            __shfl_sync(0xFFFFFFFFu, wg0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wg1, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wu0, slab_in_blk),
            __shfl_sync(0xFFFFFFFFu, wu1, slab_in_blk));
        const int ks = k >> 5;
        const uint32_t as0 =
            (m0 + lane < rows)
                ? ld_global_weak_u32(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        const uint32_t as1 =
            (BM >= 64 && m0 + 32 + lane < rows)
                ? ld_global_weak_u32(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        const uint32_t as2 =
            (BM >= 128 && m0 + 64 + lane < rows)
                ? ld_global_weak_u32(a_sc_ptr + static_cast<int64_t>(m0 + 64 + lane) * ks_w + ks)
                : 0x7F7F7F7Fu;
        const uint32_t as3 =
            (BM >= 128 && m0 + 96 + lane < rows)
                ? ld_global_weak_u32(a_sc_ptr + static_cast<int64_t>(m0 + 96 + lane) * ks_w + ks)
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
    }
  } else {
    mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
  }

  if (tid == 0) {
    mbar_expect_tx(mb_dsmem, DSMEM_TX_BYTES);
  }
  __syncthreads();
  shared_cluster_sync_relaxed();

  if (warp < 4) {
    const uint32_t td = tmem + (static_cast<uint32_t>(warp) << 21);
    const uint32_t own_mc = rank * static_cast<uint32_t>(CHUNK);
    float4* const s_dsmem_f4 = reinterpret_cast<float4*>(smem_raw);
    __nv_bfloat16* const s_up = reinterpret_cast<__nv_bfloat16*>(smem_raw + DSMEM_TX_BYTES);
    __nv_bfloat16* const s_gate =
        reinterpret_cast<__nv_bfloat16*>(smem_raw + DSMEM_TX_BYTES + static_cast<uint32_t>(CHUNK) * 128u);

    // Phase 1: Full-duplex 4-way `STAS.128` scatter of each peer's owned `CHUNK`-row slice.
#pragma unroll
    for (int step = 1; step < 4; ++step) {
      const uint32_t peer = (rank + static_cast<uint32_t>(step)) & 3u;
      const uint32_t peer_mc = peer * static_cast<uint32_t>(CHUNK);
      const uint32_t slot = static_cast<uint32_t>(3 - step);
      if constexpr (CHUNK == 8) {
        float sv[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
              "=f"(sv[6]), "=f"(sv[7])
            : "r"(td + peer_mc));
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          shared_stas_cluster_f4(
              &s_dsmem_f4[(slot * 2u + static_cast<uint32_t>(g)) * 128u + tid],
              mb_dsmem,
              peer,
              make_float4(sv[g * 4 + 0], sv[g * 4 + 1], sv[g * 4 + 2], sv[g * 4 + 3]));
        }
      } else {
        constexpr int HALVES = CHUNK / 16;  // 1 @ BM=64, 2 @ BM=128
#pragma unroll
        for (int half = 0; half < HALVES; ++half) {
          float sv[16];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]),
                "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]),
                "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15])
              : "r"(td + peer_mc + static_cast<uint32_t>(half * 16)));
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const uint32_t g_idx = static_cast<uint32_t>(half * 4 + g);
            shared_stas_cluster_f4(
                &s_dsmem_f4[(slot * static_cast<uint32_t>(NG) + g_idx) * 128u + tid],
                mb_dsmem,
                peer,
                make_float4(sv[g * 4 + 0], sv[g * 4 + 1], sv[g * 4 + 2], sv[g * 4 + 3]));
          }
        }
      }
    }

    // Phase 2: Load own `CHUNK` TMEM rows overlapped with peer `STAS.128`, wait `mb_dsmem`, and
    // reduce all 4 K-quarters into `s_gate[CHUNK][64]` / `s_up[CHUNK][64]`.
    const int row_base = m0 + static_cast<int>(own_mc);
    const int own_lim = max(0, min(CHUNK, static_cast<int>(rows) - row_base));
    const int c64 = (warp & 1) * 32 + lane;
    __nv_bfloat16* const dst_bf16 = (warp < 2) ? s_gate : s_up;

    if constexpr (CHUNK == 8) {
      float ov[8];
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]),
            "=f"(ov[6]), "=f"(ov[7])
          : "r"(td + own_mc));
      mbar_wait(mb_dsmem, 0u);
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const float4 p0 = s_dsmem_f4[(0u * 2u + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p1 = s_dsmem_f4[(1u * 2u + static_cast<uint32_t>(g)) * 128u + tid];
        const float4 p2 = s_dsmem_f4[(2u * 2u + static_cast<uint32_t>(g)) * 128u + tid];
        dst_bf16[(g * 4 + 0) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 0] + p0.x) + p1.x) + p2.x);
        dst_bf16[(g * 4 + 1) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 1] + p0.y) + p1.y) + p2.y);
        dst_bf16[(g * 4 + 2) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 2] + p0.z) + p1.z) + p2.z);
        dst_bf16[(g * 4 + 3) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 3] + p0.w) + p1.w) + p2.w);
      }
    } else {
      constexpr int HALVES = CHUNK / 16;  // 1 @ BM=64, 2 @ BM=128
#pragma unroll
      for (int half = 0; half < HALVES; ++half) {
        float ov[16];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
            "tcgen05.wait::ld.sync.aligned;\n"
            : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]),
              "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]),
              "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15])
            : "r"(td + own_mc + static_cast<uint32_t>(half * 16)));
        if (half == 0) {
          mbar_wait(mb_dsmem, 0u);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const uint32_t g_idx = static_cast<uint32_t>(half * 4 + g);
          const float4 p0 =
              s_dsmem_f4[(0u * static_cast<uint32_t>(NG) + g_idx) * 128u + tid];
          const float4 p1 =
              s_dsmem_f4[(1u * static_cast<uint32_t>(NG) + g_idx) * 128u + tid];
          const float4 p2 =
              s_dsmem_f4[(2u * static_cast<uint32_t>(NG) + g_idx) * 128u + tid];
          const int rb = half * 16 + g * 4;
          dst_bf16[(rb + 0) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 0] + p0.x) + p1.x) + p2.x);
          dst_bf16[(rb + 1) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 1] + p0.y) + p1.y) + p2.y);
          dst_bf16[(rb + 2) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 2] + p0.z) + p1.z) + p2.z);
          dst_bf16[(rb + 3) * 64 + c64] = __float2bfloat16(((ov[g * 4 + 3] + p0.w) + p1.w) + p2.w);
        }
      }
    }

    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
    asm volatile("bar.sync 1, 128;");

    // Phase 3: All 4 epilogue warps (`128` threads) run SwiGLU + MXFP8 quantize in parallel.
    const int col_g = nt * 64 + c64;
    const int sc_col = nt * 2 + (warp & 1);
    const int m_start = warp >> 1;
#pragma unroll 4
    for (int m = m_start; m < own_lim; m += 2) {
      const int r_idx = row_base + m;
      const float gm = fminf(__bfloat162float(s_gate[m * 64 + c64]), limit);
      const float um = fmaxf(fminf(__bfloat162float(s_up[m * 64 + c64]), limit), -limit);
      const float hv = __bfloat162float(__float2bfloat16(silu_fast(gm) * um));
      float am = fabsf(hv);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
      }
      am = fmaxf(am, 1e-4f);
      const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
      const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
      const __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
      const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f8));
      const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
      const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
      const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
      if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(h_codes_ptr + static_cast<int64_t>(r_idx) * inter + col_g) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
      if (lane == 0) {
        if constexpr (SWIZZLE) {
          dsv41_store_sf_swizzled(
              h_scales_ptr, r_idx, sc_col, static_cast<int>(rows), inter_s, eb);
        } else {
          h_scales_ptr[static_cast<int64_t>(r_idx) * inter_s + sc_col] = eb;
        }
      }
    }
  }

  __syncthreads();
  shared_cluster_sync_relaxed();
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
  (void)h_codes_ptr;
  (void)h_scales_ptr;
  (void)rows;
  (void)inter;
  (void)depth;
  (void)limit;
  __trap();
#endif
}

template <bool SWIZZLE>
__global__ void __launch_bounds__(576, 2) shared_swiglu_quant_reduce_kernel(
    const float* __restrict__ part_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int64_t rows,
    int64_t inter,
    float limit,
    int64_t splits) {
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = static_cast<int>(blockDim.x) >> 5;
  const int inter_s = static_cast<int>(inter >> 5);
  const int64_t full_w = 2 * inter;
  const int64_t split_stride = rows * full_w;
  const float* row_base = part_ptr + static_cast<int64_t>(row) * full_w;
  uint8_t* row_codes = h_codes_ptr + static_cast<int64_t>(row) * inter;
  const int n_splits = static_cast<int>(splits);

  for (int g = warp; g < inter_s; g += n_warps) {
    const int col = g * 32 + lane;
    const float* pg = row_base + col;
    const float* pu = pg + inter;
    float gv = 0.0f;
    float uv = 0.0f;
#pragma unroll 1
    for (int s = 0; s < n_splits; ++s) {
      gv += ld_global_f32(pg);
      uv += ld_global_f32(pu);
      pg += split_stride;
      pu += split_stride;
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
    const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&f8));
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
    if ((lane & 3) == 0) {
      *reinterpret_cast<uint32_t*>(row_codes + col) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0) {
      if constexpr (SWIZZLE) {
        dsv41_store_sf_swizzled(h_scales_ptr, row, g, static_cast<int>(rows), inter_s, eb);
      } else {
        h_scales_ptr[static_cast<int64_t>(row) * inter_s + g] = eb;
      }
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail_sh_up(hlse_shared_up_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <int BM, bool SPLIT_K>
constexpr size_t shared_up_smem_bytes() {
  constexpr int STAGES = 3;
  const size_t raw = static_cast<size_t>(STAGES) *
                         (16384u + static_cast<size_t>(BM) * 128u + 1024u) +
                     (SPLIT_K ? 0u : 2048u) + static_cast<size_t>(2 * STAGES + 2) * 8u + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

constexpr size_t shared_up_c2_dsmem_smem_bytes() {
  constexpr int STAGES = 3;
  // `3 * (16384 + 8192 + 1024) + 8 * 8 + 16 = 76,880 -> 76,928 B` (`75.125 KiB`, default L1).
  const size_t raw = static_cast<size_t>(STAGES) * (16384u + 64u * 128u + 1024u) +
                     static_cast<size_t>(2 * STAGES + 2) * 8u + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

static_assert(
    shared_up_c2_dsmem_smem_bytes() <= 101376u,
    "shared_up_bm64_c2_dsmem_kernel dynamic SMEM must stay <= 101,376 B (default 100 KiB SMEM / 156 KiB L1D carveout)");

template <int BM>
constexpr size_t shared_up_c4_dsmem_smem_bytes() {
  constexpr int STAGES = 3;
  const size_t raw = static_cast<size_t>(STAGES) *
                         (16384u + static_cast<size_t>(BM) * 128u + 1024u) +
                     static_cast<size_t>(2 * STAGES + 2) * 8u + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

static_assert(
    shared_up_c4_dsmem_smem_bytes<32>() <= 106496u &&
        shared_up_c4_dsmem_smem_bytes<64>() <= 106496u &&
        shared_up_c4_dsmem_smem_bytes<128>() <= 106496u,
    "shared_up_c4_dsmem_kernel dynamic SMEM must stay <= 104 KiB (228 KiB MaxShared carveout)");

// What the dispatch over the call's kernel instance does with the instance it selects: the plan
// entry's host work alone, or that work and the launch.
enum class Use { kPlan, kLaunch };

template <Use U, int BM, bool SWIZZLE>
cudaError_t launch_shared_up_c4_dsmem(
    DeviceState& state,
    int kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& a_tmap,
    unsigned n_tiles,
    unsigned tiles_m,
    float limit,
    cudaStream_t stream) {
  constexpr size_t kSmem = shared_up_c4_dsmem_smem_bytes<BM>();
  auto kernel = shared_up_c4_dsmem_kernel<BM, SWIZZLE>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  return launch_pdl_cluster_z4(
      kernel,
      dim3(n_tiles, tiles_m, 4u),
      224,
      kSmem,
      stream,
      w_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->a_sc_ptr),
      static_cast<const uint8_t*>(call->w_sc_ptr),
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->rows,
      call->inter,
      call->depth,
      limit);
}

template <Use U, bool SWIZZLE>
cudaError_t launch_shared_up_c2_dsmem(
    DeviceState& state,
    int kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& a_tmap,
    unsigned n_tiles,
    unsigned tiles_m,
    float limit,
    cudaStream_t stream) {
  constexpr size_t kSmem = shared_up_c2_dsmem_smem_bytes();
  auto kernel = shared_up_bm64_c2_dsmem_kernel<SWIZZLE>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  return launch_pdl_cluster_z2(
      kernel,
      dim3(n_tiles, tiles_m, 2u),
      224,
      kSmem,
      stream,
      w_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->a_sc_ptr),
      static_cast<const uint8_t*>(call->w_sc_ptr),
      static_cast<uint8_t*>(call->h_codes_ptr),
      static_cast<uint8_t*>(call->h_scales_ptr),
      call->rows,
      call->inter,
      call->depth,
      limit);
}

template <Use U, int BM, bool SPLIT_K, bool SWIZZLE>
cudaError_t launch_shared_up_variant(
    DeviceState& state,
    int kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    float limit,
    cudaStream_t stream) {
  constexpr int STAGES = 3;
  constexpr size_t kSmem = shared_up_smem_bytes<BM, SPLIT_K>();
  if constexpr (BM <= 16) {
    auto kernel = shared_up_small_kernel<BM, STAGES, SPLIT_K, SWIZZLE>;
    const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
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
    auto kernel = shared_up_tma_kernel<BM, STAGES, SPLIT_K, SWIZZLE>;
    const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
    if (attr_err != cudaSuccess || U == Use::kPlan) {
      return attr_err;
    }
    return launch_pdl(
        kernel,
        dim3(static_cast<unsigned>(call->grid_blocks), 1, 1),
        224,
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

template <Use U, bool SPLIT_K, bool SWIZZLE>
cudaError_t dispatch_shared_up_bm(
    DeviceState& state,
    int base_kid,
    const hlse_shared_up_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap* a_tmap,
    float limit,
    cudaStream_t stream) {
  switch (call->bm) {
    case 8:
      return launch_shared_up_variant<U, 8, SPLIT_K, SWIZZLE>(
          state, base_kid + 0, call, w_tmap, a_tmap, limit, stream);
    case 16:
      return launch_shared_up_variant<U, 16, SPLIT_K, SWIZZLE>(
          state, base_kid + 1, call, w_tmap, a_tmap, limit, stream);
    case 32:
      return launch_shared_up_variant<U, 32, SPLIT_K, SWIZZLE>(
          state, base_kid + 2, call, w_tmap, a_tmap, limit, stream);
    case 64:
      return launch_shared_up_variant<U, 64, SPLIT_K, SWIZZLE>(
          state, base_kid + 3, call, w_tmap, a_tmap, limit, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

// Checks the call and dispatches it to the kernel instance (and its per-device slot) its rows,
// block rows, split and scale layout select, which `U` plans or launches. A call of no rows does
// nothing.
template <Use U>
int32_t use_shared_up(hlse_shared_up_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->rows <= 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail_sh_up(call, "shared_up_native: invalid CUDA device");
  }
  DeviceState& state = device_state(device);

  if (call->a_ptr == nullptr || call->a_sc_ptr == nullptr || call->w_ptr == nullptr ||
      call->w_sc_ptr == nullptr || call->h_codes_ptr == nullptr || call->h_scales_ptr == nullptr) {
    return fail_sh_up(call, "shared_up_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->a_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->h_codes_ptr) & 3u) != 0u ||
      ((reinterpret_cast<uintptr_t>(call->w_sc_ptr) |
        reinterpret_cast<uintptr_t>(call->a_sc_ptr)) &
       3u) != 0u) {
    return fail_sh_up(call, "shared_up_native: operand pointer alignment violation");
  }
  if (call->inter < 64 || (call->inter & 63) != 0 || call->depth < 128 ||
      (call->depth & 127) != 0 || call->splits < 1 || call->chunk_k < 128 ||
      (call->chunk_k & 127) != 0 || call->grid_blocks <= 0 ||
      (call->swizzle_scales != 0 && call->swizzle_scales != 1)) {
    return fail_sh_up(call, "shared_up_native: invalid shape or split parameters");
  }
  if (call->splits > 1 &&
      (call->part_ptr == nullptr || (reinterpret_cast<uintptr_t>(call->part_ptr) & 15u) != 0u)) {
    return fail_sh_up(call, "shared_up_native: split-K requires 16-byte aligned part_ptr");
  }

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  CUtensorMap w_tmap{};
  if constexpr (U == Use::kLaunch) {
    if (!encode_tmap_u8_2d(
            &w_tmap,
            call->w_ptr,
            static_cast<uint64_t>(call->depth),
            static_cast<uint64_t>(2 * call->inter),
            static_cast<uint64_t>(call->depth),
            128u,
            64u)) {
      return fail_sh_up(call, "shared_up_native: cuTensorMapEncodeTiled failed for w_tmap");
    }
  }
  CUtensorMap a_tmap{};
  const CUtensorMap* a_tmap_ptr = nullptr;
  if (call->bm >= 32) {
    if constexpr (U == Use::kLaunch) {
      if (!encode_tmap_u8_2d(
              &a_tmap,
              call->a_ptr,
              static_cast<uint64_t>(call->depth),
              static_cast<uint64_t>(call->rows),
              static_cast<uint64_t>(call->depth),
              128u,
              static_cast<uint32_t>(call->bm))) {
        return fail_sh_up(call, "shared_up_native: cuTensorMapEncodeTiled failed for a_tmap");
      }
    }
    a_tmap_ptr = &a_tmap;
  }

  const float limit = bits_to_f32(call->limit_bits);
  const bool is_split = call->splits > 1;
  const bool swizzle = call->swizzle_scales != 0;
  const int64_t n_tiles = call->inter >> 6;
  const int64_t tiles_m = (call->rows + call->bm - 1) / call->bm;
  // Allow up to `36` `cluster=(1,1,4)` groups (`144` CTAs <= `148` SMs single wave on GB200) so
  // BS=64 (`rows=256`, `bm=64`, `n_tiles=9`, `tiles_m=4`) runs `144` triple-buffered `STAGES=3`
  // CTAs (`CHUNK=16`, `75 KiB` SMEM, `128` TMEM cols, `MaxShared`) and co-schedules concurrently
  // with `16`-CTA `MaxShared` `route_align_sk_16w` with zero carveout drains.
  const bool use_c4_dsmem =
      is_split && (call->bm == 32 || call->bm == 64 || call->bm == 128) && (call->rows >= 17) &&
      (call->rows <= 256) && (call->depth >= 512) && ((call->depth & 511) == 0) && (n_tiles > 0) &&
      (tiles_m > 0) && (n_tiles * tiles_m <= 36);
  const bool use_c2_dsmem = !use_c4_dsmem && is_split && (call->bm == 64) && (call->rows >= 129) &&
                            (call->rows <= 256) && (call->depth >= 256) &&
                            ((call->depth & 255) == 0) && (n_tiles > 0) && (tiles_m > 0) &&
                            (n_tiles * tiles_m <= 74);

  cudaError_t err = cudaSuccess;
  if (use_c4_dsmem) {
    if (call->bm == 32) {
      err = swizzle ? launch_shared_up_c4_dsmem<U, 32, true>(
                          state,
                          15,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream)
                    : launch_shared_up_c4_dsmem<U, 32, false>(
                          state,
                          14,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream);
    } else if (call->bm == 64) {
      err = swizzle ? launch_shared_up_c4_dsmem<U, 64, true>(
                          state,
                          17,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream)
                    : launch_shared_up_c4_dsmem<U, 64, false>(
                          state,
                          16,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream);
    } else {
      err = swizzle ? launch_shared_up_c4_dsmem<U, 128, true>(
                          state,
                          19,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream)
                    : launch_shared_up_c4_dsmem<U, 128, false>(
                          state,
                          18,
                          call,
                          w_tmap,
                          *a_tmap_ptr,
                          static_cast<unsigned>(n_tiles),
                          static_cast<unsigned>(tiles_m),
                          limit,
                          stream);
    }
    if (err != cudaSuccess) {
      return fail_sh_up(call, cudaGetErrorString(err));
    }
    return 0;
  }
  if (use_c2_dsmem) {
    err = swizzle ? launch_shared_up_c2_dsmem<U, true>(
                        state,
                        13,
                        call,
                        w_tmap,
                        *a_tmap_ptr,
                        static_cast<unsigned>(n_tiles),
                        static_cast<unsigned>(tiles_m),
                        limit,
                        stream)
                  : launch_shared_up_c2_dsmem<U, false>(
                        state,
                        12,
                        call,
                        w_tmap,
                        *a_tmap_ptr,
                        static_cast<unsigned>(n_tiles),
                        static_cast<unsigned>(tiles_m),
                        limit,
                        stream);
    if (err != cudaSuccess) {
      return fail_sh_up(call, cudaGetErrorString(err));
    }
    return 0;
  }

  if (is_split) {
    err = dispatch_shared_up_bm<U, true, false>(state, 0, call, w_tmap, a_tmap_ptr, limit, stream);
  } else if (swizzle) {
    err = dispatch_shared_up_bm<U, false, true>(state, 8, call, w_tmap, a_tmap_ptr, limit, stream);
  } else {
    err = dispatch_shared_up_bm<U, false, false>(state, 4, call, w_tmap, a_tmap_ptr, limit, stream);
  }
  if (err != cudaSuccess) {
    return fail_sh_up(call, cudaGetErrorString(err));
  }
  if (is_split && U == Use::kLaunch) {
    auto reduce_kernel = swizzle ? shared_swiglu_quant_reduce_kernel<true>
                                 : shared_swiglu_quant_reduce_kernel<false>;
    // Launch 1 warp per 32-element MXFP8 group when `inter_s <= 18` (`576` threads = 18 warps
    // for TP4 `inter = 576`, 1-wave zero-loop with 2 CTAs/SM) and fall back to 256 threads
    // (`8` warps) for wider `inter`.
    const int inter_s = static_cast<int>(call->inter >> 5);
    const int reduce_threads = (inter_s > 0 && inter_s <= 18) ? (inter_s * 32) : 256;
    err = launch_pdl(
        reduce_kernel,
        dim3(static_cast<unsigned>(call->rows), 1, 1),
        reduce_threads,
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
/// current device, done before any capture of a launch. It raises the dynamic shared memory and
/// carveout of the kernel instance the call selects (once per device and instance), runs nothing
/// on the device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(
    const hlse_shared_up_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_shared_up_call*>(call);
  return use_shared_up<Use::kPlan>(reported, raw_stream);
}
