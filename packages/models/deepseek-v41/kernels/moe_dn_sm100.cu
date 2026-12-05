// SPDX-License-Identifier: Apache-2.0
//
// Standalone Blackwell `sm_100a` 1D-TMA `ExpertDownAccum` and its route-order combine. The call's
// `mode` selects the operation:
// - `mode = 0`: the routed down projection. Each route's FP32 row (`rt = token * top + k`) is
//   stored once into `partials` `[tokens * top, width]`; nothing is accumulated, so the bits do
//   not depend on which CTA finishes first. A consumer adds the rows to the shared expert's
//   output in route order: `combine_routes_kernel` (`mode = 1`) or the fused HC all-reduce's
//   FP32 input load (`hc_allreduce_lamport_sm100.cu`), which give the same bits.
// - `mode = 1`: the combine,
//   `out[t] = bf16(accum[t] + partials[t * top + 0] + ... + partials[t * top + top - 1])`.
//
// The down projection's kernels:
// - `tokens <= 64` (BS=1..16): 1SM 3-CTA/SM `S3C3` (`nb = 1`, `74,112 B` dynamic SMEM, `128` TMEM
//   cols, `444` CTAs on GB200).
// - `tokens > 64 && width >= 512 && width % 256 == 0 && sms >= 2` (BS=32/64 Target `128/256` &
//   DSpark `96/192`, prefill `512`): native 7-warp (`224`-thread) 2SM `tcgen05.cta_group::2`
//   (`clusterDim = (2, 1, 1)`, `74` persistent clusters = `148` CTAs on GB200, `M_mma = 256`,
//   dynamic `nb in {1, 2, 3, 4}` -> `N_mma in {16, 32, 48, 64}`) with:
//   * 4-slot `s_sfa_tile[0..3]` (`10 KiB`) + 4-slot `tmem_sfa[0..3]` (`248 <= 256` TMEM cols)
//     unlocking full 9-stage (`73.7 KiB/SM`) continuous cross-strip weight TMA + 2-ahead `ws_raw`;
//   * Register-first epilogue loading all `nb` (`1..4`) TMEM blocks into registers and releasing
//     `mb_demp` BEFORE any `bar.sync` / row store (zero `nb >= 2` MMA/TMA backpressure);
//   * 4-bucket LPT descending super-tile sort (`nb = 4, 3, 2, 1`) in persistent `s_sup_lpt` +
//     deterministic 2-way snake stride over `5`-N-tile strips (`148` persistent CTAs -> zero
//     surplus CLC teardown overhead on downstream `AllReduce`, `210,304 B` dynamic SMEM + `1,024 B`
//     reserved = `211,328 <= 233,472 B`, `0 B` static SMEM, zero `Effect::Epoch`).
// - Fallback (`tokens > 128 && routes > held` when `width < 512 || width % 256 != 0`): 1SM `S3C3`
//   `nb in {1, 2}`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_expert_dn_accum_call {
  const void* h_codes_ptr;
  const void* h_scales_ptr;
  const void* aligned_ptr;
  const void* w_ptr;
  const void* ws_raw_ptr;
  // `mode = 1`: `[tokens, width]` FP32 shared-expert output the routed rows are added to, and
  // the `[tokens, width]` BF16 sum. Unused (null) by `mode = 0`.
  void* accum_ptr;
  void* out_ptr;
  // `[tokens * top, width]` FP32: each route's down-projected row, written once by `mode = 0`'s
  // plain stores and read by `mode = 1`.
  void* partials_ptr;
  int64_t width;
  int64_t depth;
  int64_t held;
  int64_t capacity;
  int64_t num_tiles;
  int64_t block_m;
  int64_t grid_blocks;
  int64_t top;
  int64_t tokens;
  int64_t mode;  // 0: down projection into `partials`; 1: combine into `out`
  char error[512];
} hlse_expert_dn_accum_call;

static_assert(sizeof(hlse_expert_dn_accum_call) == 656,
              "hlse_expert_dn_accum_call size must match moe_dn_sm100_build.py");
static_assert(offsetof(hlse_expert_dn_accum_call, error) == 144,
              "hlse_expert_dn_accum_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxDevices = 16;
static constexpr int kNumKernelSlots = 16;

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

// The multiprocessors of `device`, read once; `0` when they cannot be read, which the launch
// refuses: the grids are sized from the device's own count.
int dn_device_sms(int device) {
  static std::atomic<int> cached_sms[kMaxDevices];
  int count = cached_sms[device].load(std::memory_order_acquire);
  if (count > 0) {
    return count;
  }
  int attr = 0;
  if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
      attr > 0) {
    cached_sms[device].store(attr, std::memory_order_release);
    return attr;
  }
  return 0;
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
  // The plan entry raises the attributes before any capture of a launch. A launch no plan
  // preceded raises them itself, possibly while a capture is open: exchange the thread's capture
  // mode to `Relaxed` and unconditionally restore it before returning.
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
  cudaError_t err = cudaSuccess;
  if (smem > 40u * 1024u) {
    err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(kernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem));
  }
  if (err == cudaSuccess && max_shared) {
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

template <typename... Args>
cudaError_t launch_pdl_cluster_2sm(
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
  attrs[1].val.clusterDim.x = 2u;
  attrs[1].val.clusterDim.y = 1u;
  attrs[1].val.clusterDim.z = 1u;
  config.attrs = attrs;
  config.numAttrs = 2;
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

bool encode_tmap_u4_2d(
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
             CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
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

// Coherent non-`.nc` global loads for upstream-produced buffers (`accum_ptr`, `partials_ptr`) so
// `ptxas` never emits `LDG.E.CONSTANT` or hoists reads above `griddepcontrol.wait`.
__device__ __forceinline__ float4 ld_global_f32x4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

// Choose `strips_per_sup in {4, 2, 1}` dividing `n_tiles_256` with `tiles_per_strip >= 2`
// (for DeepSeek-V4.1-Flash `width = 5120`, `n_tiles_256 = 20 -> 4 strips x 5 N-tiles`).
__host__ __device__ __forceinline__ int dn_2sm_strips_per_sup(int n_tiles_256) {
  if (n_tiles_256 >= 8 && ((n_tiles_256 & 3) == 0)) {
    return 4;
  }
  if (n_tiles_256 >= 4 && ((n_tiles_256 & 1) == 0)) {
    return 2;
  }
  return 1;
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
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

__device__ __forceinline__ int32_t ld_global_i32(const void* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

__device__ __forceinline__ uint64_t l2_evict_normal() {
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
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

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      :
      : "r"(addr), "r"(phase)
      : "memory");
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

__device__ __forceinline__ void tma_load_1d_hint(
    uint32_t dst_smem, const void* src_gmem, uint32_t bytes, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;"
      :
      : "r"(dst_smem), "l"(src_gmem), "r"(bytes), "r"(mbar_smem), "l"(hint)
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

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t mapa_cluster(uint32_t local_addr, uint32_t peer_rank) {
  uint32_t rem;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(rem)
               : "r"(local_addr), "r"(peer_rank));
  return rem;
}

__device__ __forceinline__ void cluster_barrier_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
  asm volatile("barrier.cluster.wait.aligned;" : : : "memory");
}

__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" : : "r"(remote_addr) : "memory");
}

__device__ __forceinline__ void tma_load_2d_2sm_hint(
    uint32_t dst_smem,
    const CUtensorMap* tmap,
    int c0,
    int c1,
    uint32_t remote_mbar,
    uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(remote_mbar), "l"(hint)
      : "memory");
}

__device__ __forceinline__ void tcgen05_cp_sf_2sm(uint32_t tmem_col, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
               :
               : "r"(tmem_col), "l"(smem_desc));
}

__device__ __forceinline__ void tcgen05_mma_mxf4_f8_2sm(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %6, 0; "
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.scale_vec::1X "
      "[%0], %1, %2, %3, [%4], [%5], p; }"
      :
      : "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(acc));
}

__device__ __forceinline__ void tcgen05_commit_2sm_mcast(uint32_t local_mbar, uint16_t cta_mask) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
      "[%0], %1;"
      :
      : "r"(local_mbar), "h"(cta_mask));
}

// Deterministic 2-way snake assignment over descending LPT work items `[0, total_work)`:
// even rows ascend `0 .. num_clusters - 1` and odd rows reverse `num_clusters - 1 .. 0`,
// balancing heavy `nb = 4, 3, 2` strips across all persistent clusters with zero atomics.
__device__ __forceinline__ int lpt_snake_wid(int step, int cluster_id, int num_clusters) {
  const int col = ((step & 1) == 0) ? cluster_id : (num_clusters - 1 - cluster_id);
  return step * num_clusters + col;
}

__device__ __forceinline__ void tcgen05_ld_x16(float (&d)[16], uint32_t tmem_addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]),
        "=f"(d[14]), "=f"(d[15])
      : "r"(tmem_addr));
}

// The epilogues store each route's row (`rt = token * top + k`) into `partials` once; a consumer
// sums them in route order, so the result does not depend on which CTA finishes first.
// `L1::no_allocate` (`STG.E.NA.{128,256}`) bypasses L1 write-allocate (preventing thrashing of
// L1 `h_scales`/`aligned` loads) while retaining `partials` in L2 for the fused HC all-reduce.
__device__ __forceinline__ void st_global_na_v4_f32(float* dst, float4 v) {
  asm volatile("st.global.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_global_na_v4_u64(
    float* dst, uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3) {
  asm volatile("st.global.L1::no_allocate.v4.u64 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "l"(u0), "l"(u1), "l"(u2), "l"(u3)
               : "memory");
}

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

// Fallback unaligned global 18-byte immutable weight scale row load (used only if `ws_raw_ptr` is
// not 16-byte aligned; real checkpoint tensors are 256-byte aligned and use 1D TMA `UBLKCP.S.G`).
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

// Pure-SMEM aligned 16-bit read of one K-slab (4 bytes for `ks < 4`, 2 bytes + `0x7F7F` for
// `ks == 4`) from a 2,304-byte 1D-TMA-staged `s_ws_raw` tile (`row * 18 + ks * 4` is always
// 2-byte aligned inside 256-byte-aligned SMEM).
__device__ __forceinline__ uint32_t load_smem_slab_18b(const uint8_t* row_p, int ks) {
  const uint16_t* p2 = reinterpret_cast<const uint16_t*>(row_p + ks * 4);
  if (ks < 4) {
    return static_cast<uint32_t>(p2[0]) | (static_cast<uint32_t>(p2[1]) << 16);
  }
  return static_cast<uint32_t>(p2[0]) | 0x7F7F0000u;
}

// Pure-SMEM aligned full-row 18-byte read into 5 slab registers (`s0..s4`) for in-place transpose
// inside 512B-aligned `s_sfa_tile[b]`. `aligned4 == ((lane & 1) == 0)` selects 4B-aligned `LDS.32`
// vs 2B-offset `LDS.U16 + 4x LDS.32`, cutting SMEM loads from 9x `LDS.U16` to 5 loads per row.
__device__ __forceinline__ void load_smem_row_18b(
    const uint8_t* row_p,
    bool aligned4,
    uint32_t& s0,
    uint32_t& s1,
    uint32_t& s2,
    uint32_t& s3,
    uint32_t& s4) {
  if (aligned4) {
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(row_p);
    s0 = p4[0];
    s1 = p4[1];
    s2 = p4[2];
    s3 = p4[3];
    s4 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(row_p + 16)) | 0x7F7F0000u;
  } else {
    const uint32_t a0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(row_p));
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(row_p + 2);
    const uint32_t a1 = p4[0];
    const uint32_t a2 = p4[1];
    const uint32_t a3 = p4[2];
    const uint32_t a4 = p4[3];
    s0 = a0 | (a1 << 16);
    s1 = __funnelshift_r(a1, a2, 16);
    s2 = __funnelshift_r(a2, a3, 16);
    s3 = __funnelshift_r(a3, a4, 16);
    s4 = (a4 >> 16) | 0x7F7F0000u;
  }
}

__device__ __forceinline__ int rot_pid_n(int p, int rot, int n_tiles_128) {
  int pid_n = p + rot;
  if (pid_n >= n_tiles_128) {
    pid_n -= n_tiles_128;
  }
  return pid_n;
}
#endif  // __CUDA_ARCH_FEAT_SM100_ALL

template <int TOP, int STAGES, int MIN_CTAS, bool TMA_WS>
__global__ void __launch_bounds__(224, MIN_CTAS) expert_dn_accum_s3c3_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap w_tail_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ h_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_raw_ptr,
    float* __restrict__ rows_ptr,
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
  static constexpr int A_ALL_BYTES = K_SLABS * BLOCK_M * 128;  // 10,240 B
  static constexpr int SFA_TILE_BYTES = K_SLABS * 512;         //  2,560 B (all 5 slabs of 1 tile)
  static constexpr int SFB_ALL_BYTES = K_SLABS * 512;          //  2,560 B
  static constexpr int WS_RAW_TILE_BYTES = 128 * 18;           //  2,304 B (multiple of 256 B)
  static constexpr int WS_BUF_BYTES = TMA_WS ? (2 * WS_RAW_TILE_BYTES) : 0;
  static constexpr int EPI_F_STRIDE = 132;
  // Double-buffered 4-row staging (`2 * 4 * 132 * 4 = 4,224 B`): eliminates the trailing
  // `bar.sync 1, 128` per 4-row sub-block while staying `<= 76,800 B` (exact `3 CTAs/SM`).
  static constexpr int EPI_F_FLOATS = 2 * 4 * EPI_F_STRIDE;    //  4,224 B
  static constexpr uint32_t W_TX_BYTES = 8192u;
  static constexpr uint32_t A_TX_BYTES = static_cast<uint32_t>(A_ALL_BYTES);
  // Mbarriers: wfull[S], wemp[S], afull, aemp, sfbfull, sfbemp, dfull[2], demp[2], last,
  // sfafull[2], sfaemp[2], (+ wsfull[2], wsemp[2] when TMA_WS).
  static constexpr int NUM_MBARS = 2 * STAGES + (TMA_WS ? 17 : 13);

  // TMEM layout (128 cols):
  //   0..32: acc[0..1]
  //  32..52: resident sfb[0..4]
  //  52..72: sfa[0][0..4] (double-buffered full-tile sfa)
  //  72..92: sfa[1][0..4]
  static constexpr uint32_t TMEM_SFB_BASE = 32u;
  static constexpr uint32_t TMEM_SFA_BASE = 52u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;
  uint8_t* s_a_buf = s_w_base + STAGES * W_STAGE_BYTES;
  uint8_t* s_sfa_tile = s_a_buf + A_ALL_BYTES;
  uint8_t* s_sfb_buf = s_sfa_tile + 2 * SFA_TILE_BYTES;
  // For `STAGES = 3`: `s_ws_raw` sits at offset `67,072 B` (`262 * 256`), both halves 256B-aligned.
  uint8_t* s_ws_raw = s_sfb_buf + SFB_ALL_BYTES;
  float* s_epi_f = reinterpret_cast<float*>(s_ws_raw + WS_BUF_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_f + EPI_F_FLOATS);
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + NUM_MBARS);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t w_stride = 288;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const int n_tiles_128 = static_cast<int>(width >> 7);

  // Initialize mbarriers strictly before `griddepcontrol.wait` with zero global memory traffic.
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      // Arrival count 1: Warp 4 pure TMA (`expect_tx`) only — zero Warp-4 scale barrier!
      mbar_init(smem_u32(&s_mbars[s]), 1);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 0]), 1);   // mb_afull
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 1);   // mb_aemp
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 2]), 1);   // mb_sfb_full
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 3]), 1);   // mb_sfb_emp
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 4]), 1);   // mb_dfull 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 5]), 1);   // mb_dfull 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 6]), 4);   // mb_demp 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 7]), 4);   // mb_demp 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 8]), 1);   // mb_last
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 9]), 1);   // mb_sfa_full 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 10]), 1);  // mb_sfa_full 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 11]), 1);  // mb_sfa_emp 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 12]), 1);  // mb_sfa_emp 1
    if constexpr (TMA_WS) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 13]), 1);  // mb_ws_full 0
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 14]), 1);  // mb_ws_full 1
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 15]), 1);  // mb_ws_emp 0
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 16]), 1);  // mb_ws_emp 1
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
    int lb = find_live_blocks(aligned_ptr + held + capacity, static_cast<int>(num_tiles));
    s_tmem_addr[1] = static_cast<uint32_t>(lb);
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const int live_blocks = static_cast<int>(s_tmem_addr[1]);
  // Contiguous water-filling over `[0, live_blocks * n_tiles_128)`: guarantees optimal
  // `<= 1`-tile load balance across all CTAs while limiting each CTA to `<= 2` block transitions
  // (eliminating divisor-quantization tail waves and redundant `a_tmap`/`h_scales`/`mb_aemp`
  // reloads).
  const int total_tiles = live_blocks * n_tiles_128;
  const int grid_x = static_cast<int>(gridDim.x);
  const int cta = static_cast<int>(blockIdx.x);
  const int q_tiles = total_tiles / grid_x;
  const int rem_tiles = total_tiles - q_tiles * grid_x;
  const int t_begin = cta * q_tiles + ((cta < rem_tiles) ? cta : rem_tiles);
  const int t_end = t_begin + q_tiles + ((cta < rem_tiles) ? 1 : 0);
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;

  const uint32_t mb_wfull = smem_u32(&s_mbars[0]);
  const uint32_t mb_wemp = smem_u32(&s_mbars[STAGES]);
  const uint32_t mb_afull = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_aemp = smem_u32(&s_mbars[2 * STAGES + 1]);
  const uint32_t mb_sfb_full = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_sfb_emp = smem_u32(&s_mbars[2 * STAGES + 3]);
  const uint32_t mb_dfull = smem_u32(&s_mbars[2 * STAGES + 4]);
  const uint32_t mb_demp = smem_u32(&s_mbars[2 * STAGES + 6]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 8]);
  const uint32_t mb_sfa_full = smem_u32(&s_mbars[2 * STAGES + 9]);
  const uint32_t mb_sfa_emp = smem_u32(&s_mbars[2 * STAGES + 11]);
  const uint32_t mb_ws_full = TMA_WS ? smem_u32(&s_mbars[2 * STAGES + 13]) : 0u;
  const uint32_t mb_ws_emp = TMA_WS ? smem_u32(&s_mbars[2 * STAGES + 15]) : 0u;

  if (warp == 4) {
    // Pure 1-thread `elect_one()` hardware TMA engine: zero `LDS`/`STS`, zero warp sync, zero
    // `MEMBAR.ALL.CTA` on the normal hot path (identical discipline to the packed `expert_up`,
    // 2 stages at 3 CTAs/SM).
    if (elect_one()) {
      const uint64_t evict_norm = l2_evict_normal();
      int stage = 0;
      uint32_t wemp_ph = 1u;
      int issued_w = 0;
      uint32_t aemp_ph = 0u;
      int issued_a = 0;
      uint32_t last_ph = 0u;
      int ws_buf = 0;
      int ws_issued = 0;
      uint32_t ws_emp_ph0 = 0u;
      uint32_t ws_emp_ph1 = 0u;

      auto is_shared_expert = [&](int block, int expert) -> bool {
        return (block + 1 < live_blocks && ld_global_i32(blocks_ptr + block + 1) == expert) ||
               (block > 0 && ld_global_i32(blocks_ptr + block - 1) == expert);
      };

      auto issue_ws_tma = [&](int buf, int row, uint64_t hint) {
        if (ws_issued >= 2) {
          uint32_t ph = (buf == 0) ? ws_emp_ph0 : ws_emp_ph1;
          mbar_wait(mb_ws_emp + static_cast<uint32_t>(buf) * 8u, ph);
          if (buf == 0) {
            ws_emp_ph0 ^= 1u;
          } else {
            ws_emp_ph1 ^= 1u;
          }
        }
        uint32_t mb = mb_ws_full + static_cast<uint32_t>(buf) * 8u;
        mbar_expect_tx(mb, static_cast<uint32_t>(WS_RAW_TILE_BYTES));
        tma_load_1d_hint(
            smem_u32(s_ws_raw + buf * WS_RAW_TILE_BYTES),
            ws_raw_ptr + static_cast<int64_t>(row) * 18,
            static_cast<uint32_t>(WS_RAW_TILE_BYTES),
            mb,
            hint);
        ++ws_issued;
      };

      if constexpr (TMA_WS) {
        if (t_begin < t_end) {
          int b0 = t_begin / n_tiles_128;
          int n0_first = t_begin - b0 * n_tiles_128;
          int e0 = ld_global_i32(blocks_ptr + b0);
          uint64_t h0 = is_shared_expert(b0, e0) ? evict_norm : L2_EVICT_FIRST;
          issue_ws_tma(0, e0 * static_cast<int>(width) + n0_first * 128, h0);
        }
      }

      for (int t = t_begin; t < t_end;) {
        int block = t / n_tiles_128;
        int n0 = t - block * n_tiles_128;
        int rem_in_range = t_end - t;
        int n1 = (rem_in_range < (n_tiles_128 - n0)) ? (n0 + rem_in_range) : n_tiles_128;
        int next_t = t + (n1 - n0);
        int expert = ld_global_i32(blocks_ptr + block);
        int slot_base = block * BLOCK_M;
        // Retain weights in L2 only for multi-tile hot experts shared with an adjacent block;
        // single-tile experts keep `L2_EVICT_FIRST` so `accum_f32` and `h_codes` stay L2-hot.
        const uint64_t w_hint = is_shared_expert(block, expert) ? evict_norm : L2_EVICT_FIRST;

        if (issued_a >= 1) {
          mbar_wait(mb_aemp, aemp_ph);
          aemp_ph ^= 1u;
        }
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
        ++issued_a;

        const bool has_next_work = (next_t < t_end);
        int next_work_w_row = 0;
        uint64_t next_work_hint = L2_EVICT_FIRST;
        if constexpr (TMA_WS) {
          if (has_next_work) {
            int nb = next_t / n_tiles_128;
            int nn0 = next_t - nb * n_tiles_128;
            int ne = ld_global_i32(blocks_ptr + nb);
            next_work_w_row = ne * static_cast<int>(width) + nn0 * 128;
            next_work_hint = is_shared_expert(nb, ne) ? evict_norm : L2_EVICT_FIRST;
          }
        }

        for (int pid_n = n0; pid_n < n1; ++pid_n) {
          int w_row = expert * static_cast<int>(width) + pid_n * 128;
          bool last_row_tile = (static_cast<uint32_t>(w_row + 128) == total_w_rows);

          if constexpr (TMA_WS) {
            int nxt = ws_buf ^ 1;
            bool has_nxt = (pid_n + 1 < n1) || has_next_work;
            if (has_nxt) {
              int nxt_row = (pid_n + 1 < n1) ? (w_row + 128) : next_work_w_row;
              uint64_t nxt_hint = (pid_n + 1 < n1) ? w_hint : next_work_hint;
              issue_ws_tma(nxt, nxt_row, nxt_hint);
            }
            ws_buf = nxt;
          }

#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            const bool is_tail = (ks == 4);
            if (issued_w >= STAGES) {
              mbar_wait(mb_wemp + static_cast<uint32_t>(stage) * 8u, wemp_ph);
            }
            uint32_t fb = mb_wfull + static_cast<uint32_t>(stage) * 8u;
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            const CUtensorMap* wt = is_tail ? &w_tail_tmap : &w_tmap;
            int c0 = is_tail ? 0 : (ks * 128);
            if (__builtin_expect(is_tail && last_row_tile, 0)) {
              // Single boundary tile (`1` out of `15,360` tiles): load rows 0..126 via `w_tail_tmap`
              // into `mb_last`, then manually unpack row 127's 32 bytes inside bounds before
              // releasing `fb` (arrival count 1).
              mbar_expect_tx(mb_last, W_TX_BYTES);
              tma_load_2d_hint(w_dst, wt, 0, w_row, mb_last, w_hint);
              mbar_wait(mb_last, last_ph);
              last_ph ^= 1u;
              const int r = 127;
              const int sw = r & 7;
              const uint8_t* src = w_ptr + static_cast<int64_t>(w_row + r) * w_stride + 256;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 0));
                uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 4));
                *reinterpret_cast<uint4*>(
                    s_w_base + stage * W_STAGE_BYTES + r * 128 + ((c ^ sw) << 4)) =
                    make_uint4(lo, hi, 0u, 0u);
              }
              asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
              mbar_arrive(fb);
            } else {
              mbar_expect_tx(fb, W_TX_BYTES);
              tma_load_2d_hint(w_dst, wt, c0, w_row, fb, w_hint);
            }
            ++issued_w;
            if (++stage == STAGES) {
              stage = 0;
              wemp_ph ^= 1u;
            }
          }
        }
        t = next_t;
      }
    }
  } else if (warp == 6) {
    // Dedicated async scale worker: runs completely decoupled from Warp 4 TMA and Warp 5 MMA.
    // Performs ONLY 1 `fence.proxy.async.shared::cta` per full 5-slab N-tile (5x fewer than S5C2).
    uint32_t sfb_emp_ph = 0u;
    int issued_sfb = 0;
    int cur = 0;
    int tiles_done = 0;
    uint32_t ws_full_ph0 = 0u;
    uint32_t ws_full_ph1 = 0u;
    uint32_t sfa_emp_ph0 = 0u;
    uint32_t sfa_emp_ph1 = 0u;

    for (int t = t_begin; t < t_end;) {
      int block = t / n_tiles_128;
      int n0 = t - block * n_tiles_128;
      int rem_in_range = t_end - t;
      int n1 = (rem_in_range < (n_tiles_128 - n0)) ? (n0 + rem_in_range) : n_tiles_128;
      int next_t = t + (n1 - n0);
      int expert = ld_global_i32(blocks_ptr + block);
      int slot_base = block * BLOCK_M;

      if (issued_sfb >= 1) {
        if (lane == 0) {
          mbar_wait(mb_sfb_emp, sfb_emp_ph);
        }
        sfb_emp_ph ^= 1u;
        __syncwarp();
      }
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
        mbar_arrive(mb_sfb_full);
      }
      ++issued_sfb;

      for (int pid_n = n0; pid_n < n1; ++pid_n) {
        if (tiles_done >= 2) {
          if (lane == 0) {
            uint32_t ph = (cur == 0) ? sfa_emp_ph0 : sfa_emp_ph1;
            mbar_wait(mb_sfa_emp + static_cast<uint32_t>(cur) * 8u, ph);
          }
          if (cur == 0) {
            sfa_emp_ph0 ^= 1u;
          } else {
            sfa_emp_ph1 ^= 1u;
          }
          __syncwarp();
        }
        uint8_t* dst_tile = s_sfa_tile + cur * SFA_TILE_BYTES;

        if constexpr (TMA_WS) {
          if (lane == 0) {
            uint32_t ph = (cur == 0) ? ws_full_ph0 : ws_full_ph1;
            mbar_wait(mb_ws_full + static_cast<uint32_t>(cur) * 8u, ph);
          }
          if (cur == 0) {
            ws_full_ph0 ^= 1u;
          } else {
            ws_full_ph1 ^= 1u;
          }
          __syncwarp();
          const uint8_t* ws_sm = s_ws_raw + cur * WS_RAW_TILE_BYTES;
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            reinterpret_cast<uint4*>(dst_tile + ks * 512)[lane] = make_uint4(
                load_smem_slab_18b(ws_sm + (0 + lane) * 18, ks),
                load_smem_slab_18b(ws_sm + (32 + lane) * 18, ks),
                load_smem_slab_18b(ws_sm + (64 + lane) * 18, ks),
                load_smem_slab_18b(ws_sm + (96 + lane) * 18, ks));
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            // Release `s_ws_raw[cur]` to Warp 4 (WAR-fenced above) and publish `s_sfa_tile[cur]`.
            mbar_arrive(mb_ws_emp + static_cast<uint32_t>(cur) * 8u);
            mbar_arrive(mb_sfa_full + static_cast<uint32_t>(cur) * 8u);
          }
        } else {
          int w_row = expert * static_cast<int>(width) + pid_n * 128;
          const uint8_t* ws_base = ws_raw_ptr + static_cast<int64_t>(w_row) * 18;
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
          reinterpret_cast<uint4*>(dst_tile + 0 * 512)[lane] = make_uint4(w0_0, w1_0, w2_0, w3_0);
          reinterpret_cast<uint4*>(dst_tile + 1 * 512)[lane] = make_uint4(w0_1, w1_1, w2_1, w3_1);
          reinterpret_cast<uint4*>(dst_tile + 2 * 512)[lane] = make_uint4(w0_2, w1_2, w2_2, w3_2);
          reinterpret_cast<uint4*>(dst_tile + 3 * 512)[lane] = make_uint4(w0_3, w1_3, w2_3, w3_3);
          reinterpret_cast<uint4*>(dst_tile + 4 * 512)[lane] = make_uint4(w0_4, w1_4, w2_4, w3_4);
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_sfa_full + static_cast<uint32_t>(cur) * 8u);
          }
        }
        cur ^= 1;
        ++tiles_done;
      }
      t = next_t;
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t wfull_ph = 0u;
      uint32_t afull_ph = 0u;
      uint32_t sfb_full_ph = 0u;
      int cur = 0;
      uint32_t sfa_full_ph0 = 0u;
      uint32_t sfa_full_ph1 = 0u;
      int acc_buf = 0;
      uint32_t demp_ph = 1u;
      int tiles_done = 0;
      const uint32_t a_base = smem_u32(s_a_buf);
      const uint32_t sfb_base = smem_u32(s_sfb_buf);

      for (int t = t_begin; t < t_end;) {
        int block = t / n_tiles_128;
        int n0 = t - block * n_tiles_128;
        int rem_in_range = t_end - t;
        int span = (rem_in_range < (n_tiles_128 - n0)) ? rem_in_range : (n_tiles_128 - n0);
        int next_t = t + span;

        mbar_wait(mb_afull, afull_ph);
        afull_ph ^= 1u;
        mbar_wait(mb_sfb_full, sfb_full_ph);
        sfb_full_ph ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          tcgen05_cp_sf(
              tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks * 4),
              make_sf_smem_desc(sfb_base + static_cast<uint32_t>(ks * 512)));
        }
        // Release `s_sfb_buf` immediately after `tcgen05_cp_sf` reads it into TMEM.
        tcgen05_commit(mb_sfb_emp);

        for (int p = 0; p < span; ++p) {
          uint32_t sph = (cur == 0) ? sfa_full_ph0 : sfa_full_ph1;
          mbar_wait(mb_sfa_full + static_cast<uint32_t>(cur) * 8u, sph);
          if (cur == 0) {
            sfa_full_ph0 ^= 1u;
          } else {
            sfa_full_ph1 ^= 1u;
          }
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          uint32_t tmem_sfa_base = tmem_base + TMEM_SFA_BASE + static_cast<uint32_t>(cur * 20);
          uint32_t sfa_tile_addr = smem_u32(s_sfa_tile + cur * SFA_TILE_BYTES);
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            tcgen05_cp_sf(
                tmem_sfa_base + static_cast<uint32_t>(ks * 4),
                make_sf_smem_desc(sfa_tile_addr + static_cast<uint32_t>(ks * 512)));
          }
          // Release SMEM `s_sfa_tile[cur]` back to Warp 6 immediately after `tcgen05_cp_sf`.
          tcgen05_commit(mb_sfa_emp + static_cast<uint32_t>(cur) * 8u);

          if (tiles_done >= 2) {
            mbar_wait(mb_demp + static_cast<uint32_t>(acc_buf) * 8u, demp_ph);
          }
          uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * 16u;
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            mbar_wait(mb_wfull + static_cast<uint32_t>(stage) * 8u, wfull_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            uint32_t tmem_sfa = tmem_sfa_base + static_cast<uint32_t>(ks) * 4u;
            uint32_t tmem_sfb = tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks) * 4u;
            uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);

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
          cur ^= 1;
          ++tiles_done;
          if (++acc_buf == 2) {
            acc_buf = 0;
            demp_ph ^= 1u;
          }
        }
        tcgen05_commit(mb_aemp);
        t = next_t;
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t dfull_ph = 0u;
    int epi_buf = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;

    for (int t = t_begin; t < t_end;) {
      int block = t / n_tiles_128;
      int n0 = t - block * n_tiles_128;
      int rem_in_range = t_end - t;
      int n1 = (rem_in_range < (n_tiles_128 - n0)) ? (n0 + rem_in_range) : n_tiles_128;
      int next_t = t + (n1 - n0);
      int slot_base = block * BLOCK_M;
      int tok_lane = -1;
      if (lane < BLOCK_M) {
        int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lane = (rt >= 0) ? rt : -1;
      }
      uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, tok_lane >= 0);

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
          float* epi_slot = s_epi_f + epi_buf * (4 * EPI_F_STRIDE);
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            epi_slot[m * EPI_F_STRIDE + tid] = d[sub * 4 + m];
          }
          asm volatile("bar.sync 1, 128;");
          int tok = __shfl_sync(0xFFFFFFFFu, tok_lane, sub * 4 + warp);
          if (tok >= 0) {
            float4 v4 = *reinterpret_cast<const float4*>(&epi_slot[warp * EPI_F_STRIDE + lane * 4]);
            st_global_na_v4_f32(
                rows_ptr + static_cast<int64_t>(tok) * width + col_base + lane * 4, v4);
          }
          epi_buf ^= 1;
        }
        if (++acc_buf == 2) {
          acc_buf = 0;
          dfull_ph ^= 1u;
        }
      }
      t = next_t;
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing the dependent consumer of the rows via PDL.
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

// High-BS (`tokens > 128 && tokens * top > held`) dynamic `nb in {1, 2}` per-expert super-tiled
// `S3C3` kernel:
// - Preserves full `STAGES = 3` weight TMA, `3 CTAs/SM` (`444` CTAs on GB200), 100% resident
//   `s_a_buf` (`20,480 B`, `SWIZZLE_128B`), 100% double-buffered `acc[0..1]` & `tmem_sfa[0..1]`.
// - Keeps 100% double-buffered `s_sfa_tile[0..1]` (`5,120 B`) with in-place 1D-TMA `ws_raw`
//   prefetch issued 1 full N-tile ahead BEFORE `ks = 0` (eliminating separate `s_ws_raw` SMEM
//   while maintaining zero single-buffer stalls; chunk-start `sfb` shares the same double-buffered
//   `slot_idx` ring in parallel with `p = 0`'s `ws_tma`).
// - Exact 1:1 contiguous water-filling over `super_count * n_tiles_128` (zero `4:5` imbalance tail)
//   and per-expert `pid_n` rotation (`(p + expert * 7) % n_tiles_128`) to eliminate `accum_f32`
//   L2 atomic hotspots while keeping adjacent super-tiles of hot experts L2-synchronized.
template <int TOP, int STAGES, int MIN_CTAS, bool TMA_WS>
__global__ void __launch_bounds__(224, MIN_CTAS) expert_dn_accum_s3c3_nb2_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap w_tail_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ h_scales_ptr,
    const int32_t* __restrict__ aligned_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ ws_raw_ptr,
    float* __restrict__ rows_ptr,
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
  static constexpr int MAX_SUPER_BLOCKS = 1024;
  static constexpr int MAX_MY_SUP = 32;
  static constexpr uint32_t TMEM_COLS = 128u;

  static constexpr int W_STAGE_BYTES = 16384;
  static constexpr int A_RES_MAX_BYTES = K_SLABS * 2 * BLOCK_M * 128;  // 20,480 B (`nb = 1..2`)
  static constexpr int SFA_TILE_BYTES = K_SLABS * 512;                 //  2,560 B (2x = 5,120 B)
  static constexpr int WS_RAW_TILE_BYTES = 128 * 18;                   //  2,304 B (in-place!)
  static constexpr int EPI_F_FLOATS = 2 * 128;                         //  1,024 B (2-row pairs)
  static constexpr uint32_t W_TX_BYTES = 8192u;
  // Mbarriers: wfull[S], wemp[S], afull, aemp, dfull[2], demp[2], last,
  // sfafull[2], sfaemp[2], (+ wsfull[2] when TMA_WS).
  static constexpr int NUM_MBARS = 2 * STAGES + (TMA_WS ? 13 : 11);

  static_assert(WS_RAW_TILE_BYTES <= SFA_TILE_BYTES,
                "in-place 1D-TMA ws_raw must fit inside one s_sfa_tile slot");
  static_assert(6144 <= STAGES * W_STAGE_BYTES,
                "Warp 1 staging (s_blocks + s_sup) must fit inside s_w_base");

  // TMEM layout (128 cols, 3 CTAs/SM = 384 <= 512):
  //    0..31: acc[0] (nb=1 uses 0..15, nb=2 uses 0..31)
  //   32..63: acc[1] (nb=1 uses 32..47, nb=2 uses 32..63)
  //   64..83: resident sfb[0..4] (covers all 32 rows of nb=1..2)
  //   84..103: sfa[0][0..4] (double-buffered weight scales)
  //  104..123: sfa[1][0..4]
  static constexpr uint32_t TMEM_SFB_BASE = 64u;
  static constexpr uint32_t TMEM_SFA_BASE = 84u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;                                        //      0 .. 49,151 (% 1024)
  uint8_t* s_a_buf = s_w_base + STAGES * W_STAGE_BYTES;                // 49,152 .. 69,631 (% 1024)
  uint8_t* s_sfa_tile = s_a_buf + A_RES_MAX_BYTES;                     // 69,632 .. 74,751 (% 512)
  float* s_epi_f = reinterpret_cast<float*>(s_sfa_tile + 2 * SFA_TILE_BYTES);  // 74,752 .. 75,775
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_epi_f + EPI_F_FLOATS);     // 75,776 .. 75,927
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + NUM_MBARS);    // 75,928 .. 75,943
  uint16_t* s_my_sup = reinterpret_cast<uint16_t*>(s_tmem_addr + 4);           // 75,944 .. 76,007

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t w_stride = 288;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const int n_tiles_128 = static_cast<int>(width >> 7);

  // Initialize mbarriers strictly before `griddepcontrol.wait` with zero global memory traffic.
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(smem_u32(&s_mbars[s]), 1);
      mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 0]), 1);  // mb_afull
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 1]), 1);  // mb_aemp
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 2]), 1);  // mb_dfull 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 3]), 1);  // mb_dfull 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 4]), 4);  // mb_demp 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 5]), 4);  // mb_demp 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 6]), 1);  // mb_last
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 7]), 1);  // mb_sfa_full 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 8]), 1);  // mb_sfa_full 1
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 9]), 1);  // mb_sfa_emp 0
    mbar_init(smem_u32(&s_mbars[2 * STAGES + 10]), 1);  // mb_sfa_emp 1
    if constexpr (TMA_WS) {
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 11]), 1);  // mb_ws_full 0
      mbar_init(smem_u32(&s_mbars[2 * STAGES + 12]), 1);  // mb_ws_full 1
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
  } else if (warp == 1) {
    // Coalesced parallel `nb in {1, 2}` super-tile scan + exact 1:1 contiguous water-filling
    // overlapping `tcgen05.alloc`, staging temporaries inside unused `s_w_base`.
    const int32_t* bp = aligned_ptr + held + capacity;
    int lb = 0;
    if (lane == 0) {
      lb = find_live_blocks(bp, static_cast<int>(num_tiles));
    }
    lb = __shfl_sync(0xFFFFFFFFu, lb, 0);
    const int grid_x = static_cast<int>(gridDim.x);
    const int cta = static_cast<int>(blockIdx.x);
    if (lb <= MAX_SUPER_BLOCKS) {
      int32_t* s_blocks = reinterpret_cast<int32_t*>(s_w_base);
      uint16_t* s_sup = reinterpret_cast<uint16_t*>(s_w_base + 4096);
      for (int i = lane; i < lb; i += 32) {
        s_blocks[i] = ld_global_i32(bp + i);
      }
      __syncwarp();
      int super_count = 0;
      int carry_start = 0;
      for (int base = 0; base < lb; base += 32) {
        const int idx = base + lane;
        const bool valid = (idx < lb);
        const int e = valid ? s_blocks[idx] : -2;
        const bool is_new = valid && (idx == 0 || e != s_blocks[idx - 1]);
        const uint32_t new_mask = __ballot_sync(0xFFFFFFFFu, is_new);
        const uint32_t before = new_mask & (0xFFFFFFFFu >> (31 - lane));
        const int run_start = (before != 0u) ? (base + 31 - __clz(before)) : carry_start;
        const bool is_super_start = valid && (((idx - run_start) & 1) == 0);
        const uint32_t super_mask = __ballot_sync(0xFFFFFFFFu, is_super_start);
        if (is_super_start) {
          const int nb = (idx + 1 < lb && s_blocks[idx + 1] == e) ? 2 : 1;
          const int dst = super_count + __popc(super_mask & ((1u << lane) - 1u));
          s_sup[dst] = static_cast<uint16_t>((idx << 1) | (nb - 1));
        }
        super_count += __popc(super_mask);
        carry_start = __shfl_sync(0xFFFFFFFFu, run_start, 31);
      }
      __syncwarp();
      // Global CTA-uniform capacity guard: `n_sup <= floor(super_count / grid_x) + 2 <= MAX_MY_SUP`
      // whenever `super_count <= (MAX_MY_SUP - 2) * grid_x` (`<= 13,320` on 444 CTAs).
      const bool fits_globally =
          (static_cast<int64_t>(super_count) <=
           static_cast<int64_t>(MAX_MY_SUP - 2) * static_cast<int64_t>(grid_x));
      if (fits_globally) {
        int s_beg = 0;
        int n_sup = 0;
        if (lane == 0) {
          const int total_tiles = super_count * n_tiles_128;
          const int q = total_tiles / grid_x;
          const int r = total_tiles - q * grid_x;
          const int t0 = cta * q + ((cta < r) ? cta : r);
          const int t1 = t0 + q + ((cta < r) ? 1 : 0);
          if (t0 < t1) {
            s_beg = t0 / n_tiles_128;
            const int s_end = (t1 - 1) / n_tiles_128;
            n_sup = s_end - s_beg + 1;
          }
          s_tmem_addr[1] = static_cast<uint32_t>(lb) | 0x80000000u;
          s_tmem_addr[2] = static_cast<uint32_t>(t0);
          s_tmem_addr[3] = static_cast<uint32_t>(t1);
        }
        s_beg = __shfl_sync(0xFFFFFFFFu, s_beg, 0);
        n_sup = __shfl_sync(0xFFFFFFFFu, n_sup, 0);
        if (lane < n_sup) {
          s_my_sup[lane] = s_sup[s_beg + lane];
        }
      } else if (lane == 0) {
        const int total_tiles = lb * n_tiles_128;
        const int q = total_tiles / grid_x;
        const int r = total_tiles - q * grid_x;
        const int t0 = cta * q + ((cta < r) ? cta : r);
        const int t1 = t0 + q + ((cta < r) ? 1 : 0);
        s_tmem_addr[1] = static_cast<uint32_t>(lb);
        s_tmem_addr[2] = static_cast<uint32_t>(t0);
        s_tmem_addr[3] = static_cast<uint32_t>(t1);
      }
    } else if (lane == 0) {
      const int total_tiles = lb * n_tiles_128;
      const int q = total_tiles / grid_x;
      const int r = total_tiles - q * grid_x;
      const int t0 = cta * q + ((cta < r) ? cta : r);
      const int t1 = t0 + q + ((cta < r) ? 1 : 0);
      s_tmem_addr[1] = static_cast<uint32_t>(lb);
      s_tmem_addr[2] = static_cast<uint32_t>(t0);
      s_tmem_addr[3] = static_cast<uint32_t>(t1);
    }
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const uint32_t lb_packed = s_tmem_addr[1];
  const int live_blocks = static_cast<int>(lb_packed & 0x7FFFFFFFu);
  const bool use_super = ((lb_packed & 0x80000000u) != 0u);
  const int t_begin = static_cast<int>(s_tmem_addr[2]);
  const int t_end = static_cast<int>(s_tmem_addr[3]);
  const int s_beg_cta = (t_begin < t_end) ? (t_begin / n_tiles_128) : 0;
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;

  auto decode_s = [&](int s_idx, int& b_start, int& nb) {
    if (use_super) {
      uint16_t pk = s_my_sup[s_idx - s_beg_cta];
      b_start = static_cast<int>(pk >> 1);
      nb = static_cast<int>(pk & 1u) + 1;
    } else {
      b_start = s_idx;
      nb = 1;
    }
  };

  const uint32_t mb_wfull = smem_u32(&s_mbars[0]);
  const uint32_t mb_wemp = smem_u32(&s_mbars[STAGES]);
  const uint32_t mb_afull = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_aemp = smem_u32(&s_mbars[2 * STAGES + 1]);
  const uint32_t mb_dfull = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_demp = smem_u32(&s_mbars[2 * STAGES + 4]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 6]);
  const uint32_t mb_sfa_full = smem_u32(&s_mbars[2 * STAGES + 7]);
  const uint32_t mb_sfa_emp = smem_u32(&s_mbars[2 * STAGES + 9]);
  const uint32_t mb_ws_full = TMA_WS ? smem_u32(&s_mbars[2 * STAGES + 11]) : 0u;

  if (warp == 4) {
    if (elect_one()) {
      const uint64_t evict_norm = l2_evict_normal();
      int stage = 0;
      uint32_t wemp_ph = 1u;
      int issued_w = 0;
      uint32_t aemp_ph = 0u;
      int issued_a = 0;
      uint32_t last_ph = 0u;
      int slot_idx = 0;

      // Retain weights in L2 when an expert spans > 2 blocks (> 32 tokens) across super-tiles;
      // 1..32-token experts read weights once and keep `L2_EVICT_FIRST`.
      auto is_shared_expert = [&](int b_start, int nb, int expert) -> bool {
        return (b_start + nb < live_blocks && ld_global_i32(blocks_ptr + b_start + nb) == expert) ||
               (b_start > 0 && ld_global_i32(blocks_ptr + b_start - 1) == expert);
      };

      auto issue_ws_tma = [&](int sidx, int row, uint64_t hint) {
        const int b = sidx & 1;
        if (sidx >= 2) {
          const uint32_t ph = static_cast<uint32_t>(((sidx >> 1) - 1) & 1);
          mbar_wait(mb_sfa_emp + static_cast<uint32_t>(b) * 8u, ph);
        }
        const uint32_t mb = mb_ws_full + static_cast<uint32_t>(b) * 8u;
        mbar_expect_tx(mb, static_cast<uint32_t>(WS_RAW_TILE_BYTES));
        tma_load_1d_hint(
            smem_u32(s_sfa_tile + b * SFA_TILE_BYTES),
            ws_raw_ptr + static_cast<int64_t>(row) * 18,
            static_cast<uint32_t>(WS_RAW_TILE_BYTES),
            mb,
            hint);
      };

      for (int t = t_begin; t < t_end;) {
        const int s_idx = t / n_tiles_128;
        const int p0 = t - s_idx * n_tiles_128;
        const int rem_in_range = t_end - t;
        const int p1 = (rem_in_range < (n_tiles_128 - p0)) ? (p0 + rem_in_range) : n_tiles_128;
        const int next_t = t + (p1 - p0);
        int b_start, nb;
        decode_s(s_idx, b_start, nb);
        const int expert = ld_global_i32(blocks_ptr + b_start);
        const int rot = (expert * 7) % n_tiles_128;
        const int slot_base = b_start * BLOCK_M;
        const uint64_t w_hint = is_shared_expert(b_start, nb, expert) ? evict_norm : L2_EVICT_FIRST;

        if (issued_a >= 1) {
          mbar_wait(mb_aemp, aemp_ph);
          aemp_ph ^= 1u;
        }
        const uint32_t a_base = smem_u32(s_a_buf);
        const uint32_t a_tx = static_cast<uint32_t>(K_SLABS * nb * BLOCK_M * 128);
        mbar_expect_tx(mb_afull, a_tx);
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          uint32_t ks_dst = a_base + static_cast<uint32_t>(ks * nb * BLOCK_M * 128);
          tma_load_2d_hint(ks_dst, &a_tmap, ks * 128, slot_base, mb_afull, L2_EVICT_LAST);
          if (nb == 2) {
            tma_load_2d_hint(
                ks_dst + 2048u, &a_tmap, ks * 128, slot_base + BLOCK_M, mb_afull, L2_EVICT_LAST);
          }
        }
        ++issued_a;

        // `slot_idx` belongs to chunk-start `sfb` (written by Warp 6); advance past it and
        // immediately issue `p0`'s `ws_tma` into the opposite buffer (`slot_idx & 1`) in parallel.
        ++slot_idx;
        if constexpr (TMA_WS) {
          const int pid0 = rot_pid_n(p0, rot, n_tiles_128);
          issue_ws_tma(slot_idx, expert * static_cast<int>(width) + pid0 * 128, w_hint);
        }

        for (int p = p0; p < p1; ++p) {
          const int pid_n = rot_pid_n(p, rot, n_tiles_128);
          const int w_row = expert * static_cast<int>(width) + pid_n * 128;
          const bool last_row_tile = (static_cast<uint32_t>(w_row + 128) == total_w_rows);

          // Prefetch `p + 1`'s raw weight scales into the opposite `s_sfa_tile` slot BEFORE
          // `ks = 0..4` of `p` (1 full N-tile ahead, 100% overlapped with `p`'s 5 weight slabs).
          if constexpr (TMA_WS) {
            if (p + 1 < p1) {
              const int nxt_pid = rot_pid_n(p + 1, rot, n_tiles_128);
              issue_ws_tma(slot_idx + 1, expert * static_cast<int>(width) + nxt_pid * 128, w_hint);
            }
          }

#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            const bool is_tail = (ks == 4);
            if (issued_w >= STAGES) {
              mbar_wait(mb_wemp + static_cast<uint32_t>(stage) * 8u, wemp_ph);
            }
            uint32_t fb = mb_wfull + static_cast<uint32_t>(stage) * 8u;
            uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            const CUtensorMap* wt = is_tail ? &w_tail_tmap : &w_tmap;
            int c0 = is_tail ? 0 : (ks * 128);
            if (__builtin_expect(is_tail && last_row_tile, 0)) {
              mbar_expect_tx(mb_last, W_TX_BYTES);
              tma_load_2d_hint(w_dst, wt, 0, w_row, mb_last, w_hint);
              mbar_wait(mb_last, last_ph);
              last_ph ^= 1u;
              const int r = 127;
              const int sw = r & 7;
              const uint8_t* src = w_ptr + static_cast<int64_t>(w_row + r) * w_stride + 256;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 0));
                uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 4));
                *reinterpret_cast<uint4*>(
                    s_w_base + stage * W_STAGE_BYTES + r * 128 + ((c ^ sw) << 4)) =
                    make_uint4(lo, hi, 0u, 0u);
              }
              asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
              mbar_arrive(fb);
            } else {
              mbar_expect_tx(fb, W_TX_BYTES);
              tma_load_2d_hint(w_dst, wt, c0, w_row, fb, w_hint);
            }
            ++issued_w;
            if (++stage == STAGES) {
              stage = 0;
              wemp_ph ^= 1u;
            }
          }
          ++slot_idx;
        }
        t = next_t;
      }
    }
  } else if (warp == 6) {
    int slot_idx = 0;
    uint32_t ws_ph0 = 0u;
    uint32_t ws_ph1 = 0u;
    const bool aligned4 = ((lane & 1) == 0);

    for (int t = t_begin; t < t_end;) {
      const int s_idx = t / n_tiles_128;
      const int p0 = t - s_idx * n_tiles_128;
      const int rem_in_range = t_end - t;
      const int p1 = (rem_in_range < (n_tiles_128 - p0)) ? (p0 + rem_in_range) : n_tiles_128;
      const int next_t = t + (p1 - p0);
      int b_start, nb;
      decode_s(s_idx, b_start, nb);
      const int expert = ld_global_i32(blocks_ptr + b_start);
      const int rot = TMA_WS ? 0 : ((expert * 7) % n_tiles_128);
      const int slot_base = b_start * BLOCK_M;
      const int n_slots = nb * BLOCK_M;

      // Chunk-start `sfb` owns `slot_idx` inside `s_sfa_tile[b_sfb]`.
      {
        const int b_sfb = slot_idx & 1;
        if (slot_idx >= 2) {
          if (lane == 0) {
            const uint32_t ph = static_cast<uint32_t>(((slot_idx >> 1) - 1) & 1);
            mbar_wait(mb_sfa_emp + static_cast<uint32_t>(b_sfb) * 8u, ph);
          }
          __syncwarp();
        }
        uint32_t a0 = 0x7F7F7F7Fu, a1 = 0x7F7F7F7Fu, a2 = 0x7F7F7F7Fu, a3 = 0x7F7F7F7Fu,
                 a4 = 0x7F7F7F7Fu;
        if (lane < n_slots) {
          load_row_18b_coh(
              h_scales_ptr + static_cast<int64_t>(slot_base + lane) * 18, a0, a1, a2, a3, a4);
        }
        uint8_t* dst = s_sfa_tile + b_sfb * SFA_TILE_BYTES;
        reinterpret_cast<uint4*>(dst + 0 * 512)[lane] =
            make_uint4(a0, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 1 * 512)[lane] =
            make_uint4(a1, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 2 * 512)[lane] =
            make_uint4(a2, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 3 * 512)[lane] =
            make_uint4(a3, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 4 * 512)[lane] =
            make_uint4(a4, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_sfa_full + static_cast<uint32_t>(b_sfb) * 8u);
        }
        ++slot_idx;
      }

      for (int p = p0; p < p1; ++p) {
        const int b = slot_idx & 1;
        uint8_t* dst_tile = s_sfa_tile + b * SFA_TILE_BYTES;
        uint32_t w0_0, w0_1, w0_2, w0_3, w0_4;
        uint32_t w1_0, w1_1, w1_2, w1_3, w1_4;
        uint32_t w2_0, w2_1, w2_2, w2_3, w2_4;
        uint32_t w3_0, w3_1, w3_2, w3_3, w3_4;

        if constexpr (TMA_WS) {
          if (lane == 0) {
            const uint32_t ph = (b == 0) ? ws_ph0 : ws_ph1;
            mbar_wait(mb_ws_full + static_cast<uint32_t>(b) * 8u, ph);
          }
          if (b == 0) {
            ws_ph0 ^= 1u;
          } else {
            ws_ph1 ^= 1u;
          }
          __syncwarp();
          // Load all 4 raw 18B rows into registers, barrier warp before overwriting `dst_tile`
          // in-place with transposed 5x512B `tcgen05.cp` slabs.
          load_smem_row_18b(dst_tile + (0 + lane) * 18, aligned4, w0_0, w0_1, w0_2, w0_3, w0_4);
          load_smem_row_18b(dst_tile + (32 + lane) * 18, aligned4, w1_0, w1_1, w1_2, w1_3, w1_4);
          load_smem_row_18b(dst_tile + (64 + lane) * 18, aligned4, w2_0, w2_1, w2_2, w2_3, w2_4);
          load_smem_row_18b(dst_tile + (96 + lane) * 18, aligned4, w3_0, w3_1, w3_2, w3_3, w3_4);
          __syncwarp();
        } else {
          if (slot_idx >= 2) {
            if (lane == 0) {
              const uint32_t ph = static_cast<uint32_t>(((slot_idx >> 1) - 1) & 1);
              mbar_wait(mb_sfa_emp + static_cast<uint32_t>(b) * 8u, ph);
            }
            __syncwarp();
          }
          const int pid_n = rot_pid_n(p, rot, n_tiles_128);
          const int w_row = expert * static_cast<int>(width) + pid_n * 128;
          const uint8_t* ws_base = ws_raw_ptr + static_cast<int64_t>(w_row) * 18;
          load_row_18b_nc(ws_base + static_cast<int64_t>(lane) * 18, w0_0, w0_1, w0_2, w0_3, w0_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(32 + lane) * 18, w1_0, w1_1, w1_2, w1_3, w1_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(64 + lane) * 18, w2_0, w2_1, w2_2, w2_3, w2_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(96 + lane) * 18, w3_0, w3_1, w3_2, w3_3, w3_4);
        }

        reinterpret_cast<uint4*>(dst_tile + 0 * 512)[lane] = make_uint4(w0_0, w1_0, w2_0, w3_0);
        reinterpret_cast<uint4*>(dst_tile + 1 * 512)[lane] = make_uint4(w0_1, w1_1, w2_1, w3_1);
        reinterpret_cast<uint4*>(dst_tile + 2 * 512)[lane] = make_uint4(w0_2, w1_2, w2_2, w3_2);
        reinterpret_cast<uint4*>(dst_tile + 3 * 512)[lane] = make_uint4(w0_3, w1_3, w2_3, w3_3);
        reinterpret_cast<uint4*>(dst_tile + 4 * 512)[lane] = make_uint4(w0_4, w1_4, w2_4, w3_4);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_sfa_full + static_cast<uint32_t>(b) * 8u);
        }
        ++slot_idx;
      }
      t = next_t;
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t wfull_ph = 0u;
      uint32_t afull_ph = 0u;
      int slot_idx = 0;
      int tmem_cur = 0;
      int acc_buf = 0;
      uint32_t demp_ph = 1u;
      int tiles_done = 0;
      const uint32_t a_base = smem_u32(s_a_buf);
      const uint32_t sfa_base = smem_u32(s_sfa_tile);

      for (int t = t_begin; t < t_end;) {
        const int s_idx = t / n_tiles_128;
        const int p0 = t - s_idx * n_tiles_128;
        const int rem_in_range = t_end - t;
        const int span = (rem_in_range < (n_tiles_128 - p0)) ? rem_in_range : (n_tiles_128 - p0);
        const int next_t = t + span;
        int b_start, nb;
        decode_s(s_idx, b_start, nb);
        (void)b_start;

        const uint32_t n_bits = (nb == 2) ? 0x00080000u : 0x00040000u;
        const uint32_t id0 = 0x08800280u | n_bits;
        const uint32_t id1 = 0x28800290u | n_bits;
        const uint32_t id2 = 0x488002a0u | n_bits;
        const uint32_t id3 = 0x688002b0u | n_bits;
        const uint32_t a_slab_bytes = static_cast<uint32_t>(nb * BLOCK_M * 128);

        mbar_wait(mb_afull, afull_ph);
        afull_ph ^= 1u;
        {
          const int b_sfb = slot_idx & 1;
          const uint32_t fph = static_cast<uint32_t>((slot_idx >> 1) & 1);
          mbar_wait(mb_sfa_full + static_cast<uint32_t>(b_sfb) * 8u, fph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t src_addr = sfa_base + static_cast<uint32_t>(b_sfb * SFA_TILE_BYTES);
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            tcgen05_cp_sf(
                tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks * 4),
                make_sf_smem_desc(src_addr + static_cast<uint32_t>(ks * 512)));
          }
          tcgen05_commit(mb_sfa_emp + static_cast<uint32_t>(b_sfb) * 8u);
          ++slot_idx;
        }

        for (int p = 0; p < span; ++p) {
          const int b = slot_idx & 1;
          const uint32_t fph = static_cast<uint32_t>((slot_idx >> 1) & 1);
          mbar_wait(mb_sfa_full + static_cast<uint32_t>(b) * 8u, fph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t tmem_sfa_base =
              tmem_base + TMEM_SFA_BASE + static_cast<uint32_t>(tmem_cur * 20);
          const uint32_t src_addr = sfa_base + static_cast<uint32_t>(b * SFA_TILE_BYTES);
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            tcgen05_cp_sf(
                tmem_sfa_base + static_cast<uint32_t>(ks * 4),
                make_sf_smem_desc(src_addr + static_cast<uint32_t>(ks * 512)));
          }
          tcgen05_commit(mb_sfa_emp + static_cast<uint32_t>(b) * 8u);
          ++slot_idx;

          if (tiles_done >= 2) {
            mbar_wait(mb_demp + static_cast<uint32_t>(acc_buf) * 8u, demp_ph);
          }
          const uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * 32u;
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            mbar_wait(mb_wfull + static_cast<uint32_t>(stage) * 8u, wfull_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            const uint32_t tmem_sfa = tmem_sfa_base + static_cast<uint32_t>(ks) * 4u;
            const uint32_t tmem_sfb = tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(ks) * 4u;
            const uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);

            const uint64_t dw = make_smem_desc_sw128(w_addr);
            const uint64_t db = make_smem_desc_sw128(a_base + static_cast<uint32_t>(ks) * a_slab_bytes);
            const int acc_flag = (ks > 0) ? 1 : 0;
            tcgen05_mma_mxf4_f8(td, dw + 0, db + 0, id0, tmem_sfa, tmem_sfb, acc_flag);
            tcgen05_mma_mxf4_f8(td, dw + 2, db + 2, id1, tmem_sfa, tmem_sfb, 1);
            if (ks < 4) {
              tcgen05_mma_mxf4_f8(td, dw + 4, db + 4, id2, tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8(td, dw + 6, db + 6, id3, tmem_sfa, tmem_sfb, 1);
            }
            tcgen05_commit(mb_wemp + static_cast<uint32_t>(stage) * 8u);
            if (++stage == STAGES) {
              stage = 0;
              wfull_ph ^= 1u;
            }
          }
          tcgen05_commit(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u);
          tmem_cur ^= 1;
          ++tiles_done;
          if (++acc_buf == 2) {
            acc_buf = 0;
            demp_ph ^= 1u;
          }
        }
        tcgen05_commit(mb_aemp);
        t = next_t;
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t dfull_ph = 0u;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;

    for (int t = t_begin; t < t_end;) {
      const int s_idx = t / n_tiles_128;
      const int p0 = t - s_idx * n_tiles_128;
      const int rem_in_range = t_end - t;
      const int p1 = (rem_in_range < (n_tiles_128 - p0)) ? (p0 + rem_in_range) : n_tiles_128;
      const int next_t = t + (p1 - p0);
      int b_start, nb;
      decode_s(s_idx, b_start, nb);
      const int expert = ld_global_i32(blocks_ptr + b_start);
      const int rot = (expert * 7) % n_tiles_128;
      const int slot_base = b_start * BLOCK_M;
      const int n_slots = nb * BLOCK_M;
      int tok_lane = -1;
      if (lane < n_slots) {
        int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lane = (rt >= 0) ? rt : -1;
      }
      const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, tok_lane >= 0);

      for (int p = p0; p < p1; ++p) {
        const int pid_n = rot_pid_n(p, rot, n_tiles_128);
        mbar_wait(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u, dfull_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t td_base = tmem_base + static_cast<uint32_t>(acc_buf) * 32u + my_row_tmem;
        const int col_base = pid_n * 128;

        for (int b = 0; b < nb; ++b) {
          const uint32_t b_valid = (valid_mask >> (b * 16)) & 0xFFFFu;
          float d[16];
          if (b_valid != 0u) {
            uint32_t ta = td_base + static_cast<uint32_t>(b * 16);
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                "tcgen05.wait::ld.sync.aligned;\n"
                : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]),
                  "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]),
                  "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
                : "r"(ta));
          }
          if (b == nb - 1) {
            asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(mb_demp + static_cast<uint32_t>(acc_buf) * 8u);
            }
          }
          if (b_valid == 0u) {
            continue;
          }
          const int lane_off = b * 16;
#pragma unroll
          for (int sub = 0; sub < 8; ++sub) {
            if (((b_valid >> (sub * 2)) & 0x3u) == 0u) {
              continue;
            }
            s_epi_f[0 * 128 + tid] = d[sub * 2 + 0];
            s_epi_f[1 * 128 + tid] = d[sub * 2 + 1];
            asm volatile("bar.sync 1, 128;");
            if (warp < 2) {
              int tok = __shfl_sync(0xFFFFFFFFu, tok_lane, lane_off + sub * 2 + warp);
              if (tok >= 0) {
                float4 v4 = *reinterpret_cast<const float4*>(&s_epi_f[warp * 128 + lane * 4]);
                st_global_na_v4_f32(
                    rows_ptr + static_cast<int64_t>(tok) * width + col_base + lane * 4, v4);
              }
            }
            asm volatile("bar.sync 1, 128;");
          }
        }
        if (++acc_buf == 2) {
          acc_buf = 0;
          dfull_ph ^= 1u;
        }
      }
      t = next_t;
    }
  }
  __syncthreads();
  // Deallocate TMEM strictly before releasing the dependent consumer of the rows via PDL.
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

// High-BS (`tokens > 64 && width >= 512 && width % 256 == 0 && sms >= 2`) native Blackwell 2SM
// `tcgen05.cta_group::2` dynamic `nb in {1, 2, 3, 4}` (`N_mma in {16, 32, 48, 64}`) super-tiled
// `ExpertDownAccum` with 74-cluster persistent 4-bucket LPT Snake scheduling:
// - Pairs two CTAs (`clusterDim = (2, 1, 1)`) across `<= sms / 2` persistent clusters (`148` CTAs
//   on GB200) — eliminating surplus CLC teardown overhead on downstream `AllReduce` while keeping
//   all three of these optimizations intact:
//   1. 4-slot `s_sfa_tile[0..3]` + 4-slot `tmem_sfa[0..3]` (`248 <= 256` TMEM cols) with 2-ahead
//      cross-strip 1D-TMA `ws_raw` prefetch, unthrottling all `STAGES = 9` weight TMA slabs
//      (`73.7 KiB/SM`).
//   2. Register-first 4-warp epilogue draining all `nb in {1..4}` TMEM blocks (`d0..d3`) and
//      releasing `mb_demp` BEFORE the first `bar.sync` / row store.
//   3. Warp-1 4-bucket LPT descending sort (`nb = 4, 3, 2, 1`) into persistent `s_sup_lpt`
//      overlapped with Warp-0 `tcgen05.alloc` + deterministic 2-way snake stride (`lpt_snake_wid`)
//      over `5`-N-tile strips (`width = 5120`).
// - Total dynamic SMEM = `210,304 B` (`205.375 KiB`; `+ 1,024 B` reserved = `211,328 <= 233,472 B`
//   under `MaxShared` carveout; `0 B` static SMEM; max SMEM desc offset `0x31A0 <= 0x3FFF`).
template <int TOP, int STAGES, bool TMA_WS>
__global__ void __launch_bounds__(224, 1) __cluster_dims__(2, 1, 1)
    expert_dn_accum_2sm_lpt_kernel(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap w_tail_tmap,
        const __grid_constant__ CUtensorMap a_tmap_8,
        const uint8_t* __restrict__ h_scales_ptr,
        const int32_t* __restrict__ aligned_ptr,
        const uint8_t* __restrict__ w_ptr,
        const uint8_t* __restrict__ ws_raw_ptr,
        float* __restrict__ rows_ptr,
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
  static constexpr int SFA_SLOTS = 4;
  static constexpr int MAX_SUPER_BLOCKS = 2048;
  static constexpr uint32_t TMEM_COLS = 256u;

  static constexpr int W_STAGE_BYTES = 16384;
  // Per CTA: max `nb = 4` -> `8 * 4 = 32` rows x `5` K-slabs x `128 B` = `20,480 B` per buffer.
  static constexpr int A_BUF_BYTES = K_SLABS * 32 * 128;  // 20,480 B (2x = 40,960 B)
  static constexpr int SFA_TILE_BYTES = K_SLABS * 512;    //  2,560 B (4x = 10,240 B)
  static constexpr int SFB_BUF_BYTES = K_SLABS * 512;     //  2,560 B (2x =  5,120 B)
  static constexpr int WS_RAW_TILE_BYTES = 128 * 18;      //  2,304 B (in-place inside s_sfa_tile)
  static constexpr int EPI_F_STRIDE = 132;
  // Double-buffered 16-row staging (`2 * 16 * 132 * 4 = 16,896 B`): 1 `bar.sync 1, 128` per
  // 16-row block (8x fewer barriers) + 8 half-warps issuing 256-bit L2-direct `STG.E.CG.256`.
  static constexpr int EPI_F_FLOATS = 2 * 16 * EPI_F_STRIDE;  // 16,896 B
  static constexpr uint32_t W_TX_BYTES = 8192u;
  // Mbarriers: wfull[S], wemp[S], afull[2], aemp[2], sfbfull[2], dfull[2], demp[2], last[1],
  // sfafull[4], sfaemp[4] (+ wsfull[4] when TMA_WS).
  static constexpr int NUM_MBARS = 2 * STAGES + (TMA_WS ? 23 : 19);

  static_assert(WS_RAW_TILE_BYTES <= SFA_TILE_BYTES,
                "in-place 1D-TMA ws_raw must fit inside one s_sfa_tile slot");
  static_assert(MAX_SUPER_BLOCKS * 6 <= STAGES * W_STAGE_BYTES,
                "Warp 1 staging (s_blocks + s_sup) must fit inside s_w_base");

  // TMEM layout (248 / 256 cols):
  //    0..63:  acc[0] (nb=1..4 -> 16..64 cols)
  //   64..127: acc[1]
  //  128..147: tmem_sfb[0][0..4] (double-buffered per strip)
  //  148..167: tmem_sfb[1][0..4]
  //  168..247: tmem_sfa[0..3][0..4] (4-slot pipelined per N-tile)
  static constexpr uint32_t TMEM_SFB_BASE = 128u;
  static constexpr uint32_t TMEM_SFA_BASE = 168u;
  static_assert(TMEM_SFA_BASE + SFA_SLOTS * 20u <= TMEM_COLS,
                "4-slot tmem_sfa must fit inside 256 TMEM cols");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_w_base = smem_raw;                                              //       0 .. 147,455
  uint8_t* s_a_buf = s_w_base + STAGES * W_STAGE_BYTES;                      // 147,456 .. 188,415
  uint8_t* s_sfa_tile = s_a_buf + 2 * A_BUF_BYTES;                           // 188,416 .. 198,655
  uint8_t* s_sfb_buf = s_sfa_tile + SFA_SLOTS * SFA_TILE_BYTES;              // 198,656 .. 203,775
  float* s_epi_f = reinterpret_cast<float*>(s_sfb_buf + 2 * SFB_BUF_BYTES);  // 203,776 .. 205,823
  uint16_t* s_sup_lpt = reinterpret_cast<uint16_t*>(s_epi_f + EPI_F_FLOATS); // 205,824 .. 209,919
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sup_lpt + MAX_SUPER_BLOCKS);  // 209,920 .. 210,247
  uint32_t* s_tmem_addr = reinterpret_cast<uint32_t*>(s_mbars + NUM_MBARS);       // 210,248 .. 210,263

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t pair_id = cluster_rank();
  const bool is_leader = (pair_id == 0u);
  const int num_clusters = static_cast<int>(gridDim.x >> 1);
  const int cluster_id = static_cast<int>(blockIdx.x >> 1);
  const int64_t w_stride = 288;
  const uint32_t total_w_rows = static_cast<uint32_t>(held * width);
  const int n_tiles_256 = static_cast<int>(width >> 8);
  const int strips_per_sup = dn_2sm_strips_per_sup(n_tiles_256);
  const int tiles_per_strip = n_tiles_256 / strips_per_sup;

  const uint32_t mb_wfull = smem_u32(&s_mbars[0]);
  const uint32_t mb_wemp = smem_u32(&s_mbars[STAGES]);
  const uint32_t mb_afull = smem_u32(&s_mbars[2 * STAGES + 0]);
  const uint32_t mb_aemp = smem_u32(&s_mbars[2 * STAGES + 2]);
  const uint32_t mb_sfb_full = smem_u32(&s_mbars[2 * STAGES + 4]);
  const uint32_t mb_dfull = smem_u32(&s_mbars[2 * STAGES + 6]);
  const uint32_t mb_demp = smem_u32(&s_mbars[2 * STAGES + 8]);
  const uint32_t mb_last = smem_u32(&s_mbars[2 * STAGES + 10]);
  const uint32_t mb_sfa_full = smem_u32(&s_mbars[2 * STAGES + 11]);
  const uint32_t mb_sfa_emp = smem_u32(&s_mbars[2 * STAGES + 15]);
  const uint32_t mb_ws_full = TMA_WS ? smem_u32(&s_mbars[2 * STAGES + 19]) : 0u;

  // Initialize mbarriers strictly before `griddepcontrol.wait` with zero global memory traffic.
  if (tid == 32) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(mb_wfull + static_cast<uint32_t>(s) * 8u, 2);  // Leader + Peer Warp 4
      mbar_init(mb_wemp + static_cast<uint32_t>(s) * 8u, 1);   // mcast from Leader Warp 5
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t off = static_cast<uint32_t>(b) * 8u;
      mbar_init(mb_afull + off, 2);     // Leader + Peer Warp 4
      mbar_init(mb_aemp + off, 1);      // mcast from Leader Warp 5
      mbar_init(mb_sfb_full + off, 2);  // Leader + Peer Warp 6 lane 0
      mbar_init(mb_dfull + off, 1);     // mcast from Leader Warp 5
      mbar_init(mb_demp + off, 8);      // 4 Leader + 4 Peer epilogue warps
    }
    mbar_init(mb_last, 1);  // local CTA 1 boundary tile
#pragma unroll
    for (int f = 0; f < SFA_SLOTS; ++f) {
      const uint32_t off = static_cast<uint32_t>(f) * 8u;
      mbar_init(mb_sfa_full + off, 2);  // Leader + Peer Warp 6 lane 0
      mbar_init(mb_sfa_emp + off, 1);   // mcast from Leader Warp 5
      if constexpr (TMA_WS) {
        mbar_init(mb_ws_full + off, 1);  // local 1D-TMA on each CTA
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // The cluster barrier below it aligns the 2SM pair before collective TMEM allocation and
  // publishes all initialized cluster mbarriers across both CTAs.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  cluster_barrier_relaxed();
  if (warp == 0) {
    uint32_t addr_smem = smem_u32(s_tmem_addr);
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(addr_smem), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  } else if (warp == 1) {
    // Coalesced parallel `nb in {1..4}` scan + 1-pass 4-bucket descending LPT scatter into
    // persistent `s_sup_lpt`, overlapped directly with Warp 0's `tcgen05.alloc`.
    const int32_t* bp = aligned_ptr + held + capacity;
    int lb = 0;
    if (lane == 0) {
      lb = find_live_blocks(bp, static_cast<int>(num_tiles));
    }
    lb = __shfl_sync(0xFFFFFFFFu, lb, 0);
    if (lb <= MAX_SUPER_BLOCKS) {
      int32_t* s_blocks = reinterpret_cast<int32_t*>(s_w_base);
      uint16_t* s_sup = reinterpret_cast<uint16_t*>(s_w_base + MAX_SUPER_BLOCKS * 4);
      for (int i = lane; i < lb; i += 32) {
        s_blocks[i] = ld_global_i32(bp + i);
      }
      __syncwarp();
      int super_count = 0;
      int carry_start = 0;
      int cnt4 = 0;
      int cnt3 = 0;
      int cnt2 = 0;
      const uint32_t lt_mask = (1u << lane) - 1u;
      for (int base = 0; base < lb; base += 32) {
        const int idx = base + lane;
        const bool valid = (idx < lb);
        const int e = valid ? s_blocks[idx] : -2;
        const bool is_new = valid && (idx == 0 || e != s_blocks[idx - 1]);
        const uint32_t new_mask = __ballot_sync(0xFFFFFFFFu, is_new);
        const uint32_t before = new_mask & (0xFFFFFFFFu >> (31 - lane));
        const int run_start = (before != 0u) ? (base + 31 - __clz(before)) : carry_start;
        const bool is_super_start = valid && (((idx - run_start) & 3) == 0);
        const uint32_t super_mask = __ballot_sync(0xFFFFFFFFu, is_super_start);
        int nb = 0;
        if (is_super_start) {
          nb = 1;
          if (idx + 1 < lb && s_blocks[idx + 1] == e) {
            nb = 2;
            if (idx + 2 < lb && s_blocks[idx + 2] == e) {
              nb = 3;
              if (idx + 3 < lb && s_blocks[idx + 3] == e) {
                nb = 4;
              }
            }
          }
          const int dst = super_count + __popc(super_mask & lt_mask);
          s_sup[dst] = static_cast<uint16_t>((idx << 2) | (nb - 1));
        }
        cnt4 += __popc(__ballot_sync(0xFFFFFFFFu, nb == 4));
        cnt3 += __popc(__ballot_sync(0xFFFFFFFFu, nb == 3));
        cnt2 += __popc(__ballot_sync(0xFFFFFFFFu, nb == 2));
        super_count += __popc(super_mask);
        carry_start = __shfl_sync(0xFFFFFFFFu, run_start, 31);
      }
      __syncwarp();
      int pos4 = 0;
      int pos3 = cnt4;
      int pos2 = cnt4 + cnt3;
      int pos1 = cnt4 + cnt3 + cnt2;
      for (int base = 0; base < super_count; base += 32) {
        const int idx = base + lane;
        const bool v = (idx < super_count);
        const uint16_t pk = v ? s_sup[idx] : 0u;
        const int nb_m1 = v ? static_cast<int>(pk & 3u) : -1;
        const uint32_t m4 = __ballot_sync(0xFFFFFFFFu, nb_m1 == 3);
        const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, nb_m1 == 2);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, nb_m1 == 1);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, nb_m1 == 0);
        if (v) {
          int dst;
          if (nb_m1 == 3) {
            dst = pos4 + __popc(m4 & lt_mask);
          } else if (nb_m1 == 2) {
            dst = pos3 + __popc(m3 & lt_mask);
          } else if (nb_m1 == 1) {
            dst = pos2 + __popc(m2 & lt_mask);
          } else {
            dst = pos1 + __popc(m1 & lt_mask);
          }
          s_sup_lpt[dst] = pk;
        }
        pos4 += __popc(m4);
        pos3 += __popc(m3);
        pos2 += __popc(m2);
        pos1 += __popc(m1);
      }
      if (lane == 0) {
        s_tmem_addr[1] = static_cast<uint32_t>(lb) | 0x80000000u;
        s_tmem_addr[2] = static_cast<uint32_t>(super_count * strips_per_sup);
      }
    } else if (lane == 0) {
      s_tmem_addr[1] = static_cast<uint32_t>(lb);
      s_tmem_addr[2] = static_cast<uint32_t>(lb * strips_per_sup);
    }
  }
  __syncthreads();

  const uint32_t tmem_base = s_tmem_addr[0];
  const uint32_t lb_packed = s_tmem_addr[1];
  const int live_blocks = static_cast<int>(lb_packed & 0x7FFFFFFFu);
  const bool use_super = ((lb_packed & 0x80000000u) != 0u);
  const int total_work = static_cast<int>(s_tmem_addr[2]);
  const int32_t* order_ptr = aligned_ptr + held;
  const int32_t* blocks_ptr = aligned_ptr + held + capacity;

  auto decode_s = [&](int s_idx, int& b_start, int& nb) {
    if (use_super) {
      const uint16_t pk = s_sup_lpt[s_idx];
      b_start = static_cast<int>(pk >> 2);
      nb = static_cast<int>(pk & 3u) + 1;
    } else {
      b_start = s_idx;
      nb = 1;
    }
  };

  if (warp == 4) {
    if (elect_one()) {
      const uint64_t evict_norm = l2_evict_normal();
      int stage = 0;
      uint32_t wemp_ph = 1u;
      int issued_w = 0;
      int chunk_idx = 0;
      int tile_idx = 0;
      uint32_t last_ph = 0u;

      auto is_shared_expert = [&](int b_start, int nb, int expert) -> bool {
        return (b_start + nb < live_blocks && ld_global_i32(blocks_ptr + b_start + nb) == expert) ||
               (b_start > 0 && ld_global_i32(blocks_ptr + b_start - 1) == expert);
      };

      auto wid_tile_ws_info = [&](int wid, int local_p, int& row_out, uint64_t& hint_out) {
        const int s_i = wid / strips_per_sup;
        const int p_i = (wid - s_i * strips_per_sup) * tiles_per_strip + local_p;
        int bs_i, nb_i;
        decode_s(s_i, bs_i, nb_i);
        const int e_i = ld_global_i32(blocks_ptr + bs_i);
        const int r_i = (e_i * 7) % n_tiles_256;
        const int pid_i = rot_pid_n(p_i, r_i, n_tiles_256);
        row_out = e_i * static_cast<int>(width) + pid_i * 256 + static_cast<int>(pair_id) * 128;
        hint_out = is_shared_expert(bs_i, nb_i, e_i) ? evict_norm : L2_EVICT_FIRST;
      };

      auto issue_ws_tma = [&](int tidx, int row, uint64_t hint) {
        const int b = tidx & 3;
        if (tidx >= SFA_SLOTS) {
          const uint32_t ph = static_cast<uint32_t>(((tidx >> 2) - 1) & 1);
          mbar_wait(mb_sfa_emp + static_cast<uint32_t>(b) * 8u, ph);
        }
        const uint32_t mb = mb_ws_full + static_cast<uint32_t>(b) * 8u;
        mbar_expect_tx(mb, static_cast<uint32_t>(WS_RAW_TILE_BYTES));
        tma_load_1d_hint(
            smem_u32(s_sfa_tile + b * SFA_TILE_BYTES),
            ws_raw_ptr + static_cast<int64_t>(row) * 18,
            static_cast<uint32_t>(WS_RAW_TILE_BYTES),
            mb,
            hint);
      };

      const int wid0 = lpt_snake_wid(0, cluster_id, num_clusters);
      if constexpr (TMA_WS) {
        if (wid0 < total_work) {
          int r0, r1;
          uint64_t h0, h1;
          wid_tile_ws_info(wid0, 0, r0, h0);
          wid_tile_ws_info(wid0, 1, r1, h1);
          issue_ws_tma(0, r0, h0);
          issue_ws_tma(1, r1, h1);
        }
      }

      for (int step = 0;; ++step) {
        const int cur_wid = lpt_snake_wid(step, cluster_id, num_clusters);
        if (cur_wid >= total_work) {
          break;
        }
        const int next_wid = lpt_snake_wid(step + 1, cluster_id, num_clusters);
        const int s_idx = cur_wid / strips_per_sup;
        const int p0 = (cur_wid - s_idx * strips_per_sup) * tiles_per_strip;
        int b_start, nb;
        decode_s(s_idx, b_start, nb);
        const int expert = ld_global_i32(blocks_ptr + b_start);
        const int rot = (expert * 7) % n_tiles_256;
        const int slot_base = b_start * BLOCK_M;
        const int row_cta = slot_base + static_cast<int>(pair_id) * (nb * 8);
        const uint64_t w_hint = is_shared_expert(b_start, nb, expert) ? evict_norm : L2_EVICT_FIRST;

        const int abuf = chunk_idx & 1;
        if (chunk_idx >= 2) {
          const uint32_t ph = static_cast<uint32_t>(((chunk_idx >> 1) - 1) & 1);
          mbar_wait(mb_aemp + static_cast<uint32_t>(abuf) * 8u, ph);
        }
        const uint32_t a_base = smem_u32(s_a_buf + abuf * A_BUF_BYTES);
        const uint32_t afull_local = mb_afull + static_cast<uint32_t>(abuf) * 8u;
        const uint32_t remote_afull = mapa_cluster(afull_local, 0u);
        const uint32_t a_tx_per_cta = static_cast<uint32_t>(K_SLABS * nb * 1024);
        if (is_leader) {
          mbar_expect_tx(afull_local, 2u * a_tx_per_cta);
        }
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          const uint32_t ks_dst = a_base + static_cast<uint32_t>(ks * nb * 1024);
          for (int j = 0; j < nb; ++j) {
            tma_load_2d_2sm_hint(
                ks_dst + static_cast<uint32_t>(j * 1024),
                &a_tmap_8,
                ks * 128,
                row_cta + j * 8,
                remote_afull,
                L2_EVICT_LAST);
          }
        }
        if (!is_leader) {
          mbar_arrive_cluster(remote_afull);
        }
        ++chunk_idx;

        for (int lp = 0; lp < tiles_per_strip; ++lp) {
          const int p = p0 + lp;
          const int pid_n2 = rot_pid_n(p, rot, n_tiles_256);
          const int w_row_0 = expert * static_cast<int>(width) + pid_n2 * 256;
          const int w_row_cta = w_row_0 + static_cast<int>(pair_id) * 128;
          const bool cluster_has_last_row =
              (static_cast<uint32_t>(w_row_0 + 256) == total_w_rows);

          if constexpr (TMA_WS) {
            if (lp + 2 < tiles_per_strip) {
              const int nxt_pid = rot_pid_n(p + 2, rot, n_tiles_256);
              const int nxt_row = expert * static_cast<int>(width) + nxt_pid * 256 +
                                  static_cast<int>(pair_id) * 128;
              issue_ws_tma(tile_idx + 2, nxt_row, w_hint);
            } else if (next_wid < total_work) {
              int nxt_row;
              uint64_t nxt_hint;
              wid_tile_ws_info(next_wid, lp + 2 - tiles_per_strip, nxt_row, nxt_hint);
              issue_ws_tma(tile_idx + 2, nxt_row, nxt_hint);
            }
          }

#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            const bool is_tail = (ks == 4);
            if (issued_w >= STAGES) {
              mbar_wait(mb_wemp + static_cast<uint32_t>(stage) * 8u, wemp_ph);
            }
            const uint32_t fb_local = mb_wfull + static_cast<uint32_t>(stage) * 8u;
            const uint32_t remote_fb = mapa_cluster(fb_local, 0u);
            const uint32_t w_dst = smem_u32(s_w_base + stage * W_STAGE_BYTES);
            const CUtensorMap* wt = is_tail ? &w_tail_tmap : &w_tmap;
            const int c0 = is_tail ? 0 : (ks * 128);

            if (__builtin_expect(is_tail && cluster_has_last_row, 0)) {
              if (is_leader) {
                mbar_expect_tx(fb_local, W_TX_BYTES);
                tma_load_2d_2sm_hint(w_dst, wt, 0, w_row_cta, remote_fb, w_hint);
              } else {
                mbar_expect_tx(mb_last, W_TX_BYTES);
                tma_load_2d_hint(w_dst, wt, 0, w_row_cta, mb_last, w_hint);
                mbar_wait(mb_last, last_ph);
                last_ph ^= 1u;
                const int r = 127;
                const int sw = r & 7;
                const uint8_t* src = w_ptr + static_cast<int64_t>(w_row_cta + r) * w_stride + 256;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 0));
                  uint32_t hi = __ldg(reinterpret_cast<const uint32_t*>(src + c * 8 + 4));
                  *reinterpret_cast<uint4*>(
                      s_w_base + stage * W_STAGE_BYTES + r * 128 + ((c ^ sw) << 4)) =
                      make_uint4(lo, hi, 0u, 0u);
                }
                asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
                mbar_arrive_cluster(remote_fb);
              }
            } else {
              if (is_leader) {
                mbar_expect_tx(fb_local, 2u * W_TX_BYTES);
              }
              tma_load_2d_2sm_hint(w_dst, wt, c0, w_row_cta, remote_fb, w_hint);
              if (!is_leader) {
                mbar_arrive_cluster(remote_fb);
              }
            }
            ++issued_w;
            if (++stage == STAGES) {
              stage = 0;
              wemp_ph ^= 1u;
            }
          }
          ++tile_idx;
        }
      }
    }
  } else if (warp == 6) {
    int chunk_idx = 0;
    int tile_idx = 0;
    const bool aligned4 = ((lane & 1) == 0);

    for (int step = 0;; ++step) {
      const int wid = lpt_snake_wid(step, cluster_id, num_clusters);
      if (wid >= total_work) {
        break;
      }
      const int s_idx = wid / strips_per_sup;
      const int p0 = (wid - s_idx * strips_per_sup) * tiles_per_strip;
      int b_start, nb;
      decode_s(s_idx, b_start, nb);
      const int expert = ld_global_i32(blocks_ptr + b_start);
      const int rot = TMA_WS ? 0 : ((expert * 7) % n_tiles_256);
      const int slot_base = b_start * BLOCK_M;
      const int n_slots = nb * BLOCK_M;

      // Full `16 * nb`-row activation scales (`s_sfb_buf`) duplicated on BOTH CTAs (`uint4.x` =
      // rows `0..31`, `uint4.y` = rows `32..63`, `z/w` = `0x7F`), double-buffered via `abuf`.
      {
        const int abuf = chunk_idx & 1;
        if (chunk_idx >= 2) {
          if (lane == 0) {
            const uint32_t ph = static_cast<uint32_t>(((chunk_idx >> 1) - 1) & 1);
            mbar_wait(mb_aemp + static_cast<uint32_t>(abuf) * 8u, ph);
          }
          __syncwarp();
        }
        uint32_t a0 = 0x7F7F7F7Fu, a1 = 0x7F7F7F7Fu, a2 = 0x7F7F7F7Fu, a3 = 0x7F7F7F7Fu,
                 a4 = 0x7F7F7F7Fu;
        uint32_t b0 = 0x7F7F7F7Fu, b1 = 0x7F7F7F7Fu, b2 = 0x7F7F7F7Fu, b3 = 0x7F7F7F7Fu,
                 b4 = 0x7F7F7F7Fu;
        if (lane < n_slots) {
          load_row_18b_coh(
              h_scales_ptr + static_cast<int64_t>(slot_base + lane) * 18, a0, a1, a2, a3, a4);
        }
        if (32 + lane < n_slots) {
          load_row_18b_coh(
              h_scales_ptr + static_cast<int64_t>(slot_base + 32 + lane) * 18, b0, b1, b2, b3, b4);
        }
        uint8_t* dst = s_sfb_buf + abuf * SFB_BUF_BYTES;
        reinterpret_cast<uint4*>(dst + 0 * 512)[lane] =
            make_uint4(a0, b0, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 1 * 512)[lane] =
            make_uint4(a1, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 2 * 512)[lane] =
            make_uint4(a2, b2, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 3 * 512)[lane] =
            make_uint4(a3, b3, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        reinterpret_cast<uint4*>(dst + 4 * 512)[lane] =
            make_uint4(a4, b4, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          const uint32_t mb = mb_sfb_full + static_cast<uint32_t>(abuf) * 8u;
          if (is_leader) {
            mbar_arrive(mb);
          } else {
            mbar_arrive_cluster(mapa_cluster(mb, 0u));
          }
        }
        ++chunk_idx;
      }

      for (int lp = 0; lp < tiles_per_strip; ++lp) {
        const int b = tile_idx & 3;
        uint8_t* dst_tile = s_sfa_tile + b * SFA_TILE_BYTES;
        uint32_t w0_0, w0_1, w0_2, w0_3, w0_4;
        uint32_t w1_0, w1_1, w1_2, w1_3, w1_4;
        uint32_t w2_0, w2_1, w2_2, w2_3, w2_4;
        uint32_t w3_0, w3_1, w3_2, w3_3, w3_4;

        if constexpr (TMA_WS) {
          if (lane == 0) {
            const uint32_t ph = static_cast<uint32_t>((tile_idx >> 2) & 1);
            mbar_wait(mb_ws_full + static_cast<uint32_t>(b) * 8u, ph);
          }
          __syncwarp();
          load_smem_row_18b(dst_tile + (0 + lane) * 18, aligned4, w0_0, w0_1, w0_2, w0_3, w0_4);
          load_smem_row_18b(dst_tile + (32 + lane) * 18, aligned4, w1_0, w1_1, w1_2, w1_3, w1_4);
          load_smem_row_18b(dst_tile + (64 + lane) * 18, aligned4, w2_0, w2_1, w2_2, w2_3, w2_4);
          load_smem_row_18b(dst_tile + (96 + lane) * 18, aligned4, w3_0, w3_1, w3_2, w3_3, w3_4);
          __syncwarp();
        } else {
          if (tile_idx >= SFA_SLOTS) {
            if (lane == 0) {
              const uint32_t ph = static_cast<uint32_t>(((tile_idx >> 2) - 1) & 1);
              mbar_wait(mb_sfa_emp + static_cast<uint32_t>(b) * 8u, ph);
            }
            __syncwarp();
          }
          const int pid_n2 = rot_pid_n(p0 + lp, rot, n_tiles_256);
          const int w_row_cta =
              expert * static_cast<int>(width) + pid_n2 * 256 + static_cast<int>(pair_id) * 128;
          const uint8_t* ws_base = ws_raw_ptr + static_cast<int64_t>(w_row_cta) * 18;
          load_row_18b_nc(ws_base + static_cast<int64_t>(lane) * 18, w0_0, w0_1, w0_2, w0_3, w0_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(32 + lane) * 18, w1_0, w1_1, w1_2, w1_3, w1_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(64 + lane) * 18, w2_0, w2_1, w2_2, w2_3, w2_4);
          load_row_18b_nc(
              ws_base + static_cast<int64_t>(96 + lane) * 18, w3_0, w3_1, w3_2, w3_3, w3_4);
        }

        reinterpret_cast<uint4*>(dst_tile + 0 * 512)[lane] = make_uint4(w0_0, w1_0, w2_0, w3_0);
        reinterpret_cast<uint4*>(dst_tile + 1 * 512)[lane] = make_uint4(w0_1, w1_1, w2_1, w3_1);
        reinterpret_cast<uint4*>(dst_tile + 2 * 512)[lane] = make_uint4(w0_2, w1_2, w2_2, w3_2);
        reinterpret_cast<uint4*>(dst_tile + 3 * 512)[lane] = make_uint4(w0_3, w1_3, w2_3, w3_3);
        reinterpret_cast<uint4*>(dst_tile + 4 * 512)[lane] = make_uint4(w0_4, w1_4, w2_4, w3_4);
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          const uint32_t mb = mb_sfa_full + static_cast<uint32_t>(b) * 8u;
          if (is_leader) {
            mbar_arrive(mb);
          } else {
            mbar_arrive_cluster(mapa_cluster(mb, 0u));
          }
        }
        ++tile_idx;
      }
    }
  } else if (warp == 5) {
    if (is_leader && elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t wfull_ph = 0u;
      int chunk_idx = 0;
      int tile_idx = 0;
      int acc_buf = 0;
      uint32_t demp_ph = 1u;
      const uint32_t a_base0 = smem_u32(s_a_buf);
      const uint32_t sfa_base0 = smem_u32(s_sfa_tile);
      const uint32_t sfb_base0 = smem_u32(s_sfb_buf);

      for (int step = 0;; ++step) {
        const int wid = lpt_snake_wid(step, cluster_id, num_clusters);
        if (wid >= total_work) {
          break;
        }
        const int s_idx = wid / strips_per_sup;
        int b_start, nb;
        decode_s(s_idx, b_start, nb);
        (void)b_start;

        // `InstrDescriptorBlockScaled` for 2SM `M_mma = 256` (`0x10 << 24`), `N_mma = 16 * nb`
        // (`(nb * 2) << 17`), `A = E2M1` (`0x280`), `B = E4M3`, `UE8M0` (`0x80 << 16`).
        const uint32_t n_bits = static_cast<uint32_t>(nb * 2) << 17;
        const uint32_t id0 = 0x10800280u | n_bits;
        const uint32_t id1 = 0x30800290u | n_bits;
        const uint32_t id2 = 0x508002a0u | n_bits;
        const uint32_t id3 = 0x708002b0u | n_bits;
        const uint32_t a_slab_bytes = static_cast<uint32_t>(nb * 1024);

        const int abuf = chunk_idx & 1;
        const uint32_t cph = static_cast<uint32_t>((chunk_idx >> 1) & 1);
        mbar_wait(mb_afull + static_cast<uint32_t>(abuf) * 8u, cph);
        mbar_wait(mb_sfb_full + static_cast<uint32_t>(abuf) * 8u, cph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t tmem_sfb_base =
            tmem_base + TMEM_SFB_BASE + static_cast<uint32_t>(abuf * 20);
        const uint32_t sfb_addr = sfb_base0 + static_cast<uint32_t>(abuf * SFB_BUF_BYTES);
#pragma unroll
        for (int ks = 0; ks < K_SLABS; ++ks) {
          tcgen05_cp_sf_2sm(
              tmem_sfb_base + static_cast<uint32_t>(ks * 4),
              make_sf_smem_desc(sfb_addr + static_cast<uint32_t>(ks * 512)));
        }
        const uint32_t a_cur_base = a_base0 + static_cast<uint32_t>(abuf * A_BUF_BYTES);

        for (int lp = 0; lp < tiles_per_strip; ++lp) {
          const int b = tile_idx & 3;
          const uint32_t fph = static_cast<uint32_t>((tile_idx >> 2) & 1);
          mbar_wait(mb_sfa_full + static_cast<uint32_t>(b) * 8u, fph);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint32_t tmem_sfa_base =
              tmem_base + TMEM_SFA_BASE + static_cast<uint32_t>(b * 20);
          const uint32_t sfa_addr = sfa_base0 + static_cast<uint32_t>(b * SFA_TILE_BYTES);
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            tcgen05_cp_sf_2sm(
                tmem_sfa_base + static_cast<uint32_t>(ks * 4),
                make_sf_smem_desc(sfa_addr + static_cast<uint32_t>(ks * 512)));
          }
          // Release 4-slot `s_sfa_tile[b]` on both CTAs back to Warp 4 / Warp 6.
          tcgen05_commit_2sm_mcast(mb_sfa_emp + static_cast<uint32_t>(b) * 8u, 0x3u);

          if (tile_idx >= 2) {
            mbar_wait(mb_demp + static_cast<uint32_t>(acc_buf) * 8u, demp_ph);
          }
          const uint32_t td = tmem_base + static_cast<uint32_t>(acc_buf) * 64u;
#pragma unroll
          for (int ks = 0; ks < K_SLABS; ++ks) {
            mbar_wait(mb_wfull + static_cast<uint32_t>(stage) * 8u, wfull_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            const uint32_t tmem_sfa = tmem_sfa_base + static_cast<uint32_t>(ks) * 4u;
            const uint32_t tmem_sfb = tmem_sfb_base + static_cast<uint32_t>(ks) * 4u;
            const uint32_t w_addr = smem_u32(s_w_base + stage * W_STAGE_BYTES);

            const uint64_t dw = make_smem_desc_sw128(w_addr);
            const uint64_t db =
                make_smem_desc_sw128(a_cur_base + static_cast<uint32_t>(ks) * a_slab_bytes);
            const int acc_flag = (ks > 0) ? 1 : 0;
            tcgen05_mma_mxf4_f8_2sm(td, dw + 0, db + 0, id0, tmem_sfa, tmem_sfb, acc_flag);
            tcgen05_mma_mxf4_f8_2sm(td, dw + 2, db + 2, id1, tmem_sfa, tmem_sfb, 1);
            if (ks < 4) {
              tcgen05_mma_mxf4_f8_2sm(td, dw + 4, db + 4, id2, tmem_sfa, tmem_sfb, 1);
              tcgen05_mma_mxf4_f8_2sm(td, dw + 6, db + 6, id3, tmem_sfa, tmem_sfb, 1);
            }
            tcgen05_commit_2sm_mcast(mb_wemp + static_cast<uint32_t>(stage) * 8u, 0x3u);
            if (++stage == STAGES) {
              stage = 0;
              wfull_ph ^= 1u;
            }
          }
          tcgen05_commit_2sm_mcast(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u, 0x3u);
          ++tile_idx;
          if (++acc_buf == 2) {
            acc_buf = 0;
            demp_ph ^= 1u;
          }
        }
        // Release BOTH `s_a_buf[abuf]` AND `s_sfb_buf[abuf]` on both CTAs only after all MMAs
        // of this strip complete.
        tcgen05_commit_2sm_mcast(mb_aemp + static_cast<uint32_t>(abuf) * 8u, 0x3u);
        ++chunk_idx;
      }
    }
  } else {
    int acc_buf = 0;
    uint32_t dfull_ph = 0u;
    int epi_buf = 0;
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int cta_col_off = static_cast<int>(pair_id) * 128;
    const int hw = tid >> 4;  // 0..7 half-warp index across the 4 epilogue warps
    const int hl = tid & 15;  // 0..15 lane inside half-warp (each writes 8 f32 = 32 B)
    const bool align32 = ((reinterpret_cast<uintptr_t>(rows_ptr) & 31u) == 0u);

    auto flush_block = [&](const float (&d)[16],
                           uint32_t b_valid,
                           int tok_src,
                           int lane_off,
                           int col_base) {
      float* epi_slot = s_epi_f + epi_buf * (16 * EPI_F_STRIDE);
      const bool has_hi = ((b_valid >> 8) & 0xFFu) != 0u;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        epi_slot[m * EPI_F_STRIDE + tid] = d[m];
      }
      if (has_hi) {
#pragma unroll
        for (int m = 8; m < 16; ++m) {
          epi_slot[m * EPI_F_STRIDE + tid] = d[m];
        }
      }
      asm volatile("bar.sync 1, 128;");
      const int tok0 = __shfl_sync(0xFFFFFFFFu, tok_src, lane_off + hw);
      const int tok1 = has_hi ? __shfl_sync(0xFFFFFFFFu, tok_src, lane_off + 8 + hw) : -1;
      if (tok0 >= 0) {
        const float* sp0 = &epi_slot[hw * EPI_F_STRIDE + hl * 8];
        float* dst0 = rows_ptr + static_cast<int64_t>(tok0) * width + col_base + hl * 8;
        if (align32) {
          const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(sp0);
          const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(sp0 + 4);
          st_global_na_v4_u64(dst0, a.x, a.y, b.x, b.y);
        } else {
          st_global_na_v4_f32(dst0, *reinterpret_cast<const float4*>(sp0));
          st_global_na_v4_f32(dst0 + 4, *reinterpret_cast<const float4*>(sp0 + 4));
        }
      }
      if (tok1 >= 0) {
        const float* sp1 = &epi_slot[(hw + 8) * EPI_F_STRIDE + hl * 8];
        float* dst1 = rows_ptr + static_cast<int64_t>(tok1) * width + col_base + hl * 8;
        if (align32) {
          const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(sp1);
          const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(sp1 + 4);
          st_global_na_v4_u64(dst1, a.x, a.y, b.x, b.y);
        } else {
          st_global_na_v4_f32(dst1, *reinterpret_cast<const float4*>(sp1));
          st_global_na_v4_f32(dst1 + 4, *reinterpret_cast<const float4*>(sp1 + 4));
        }
      }
      epi_buf ^= 1;
    };

    for (int step = 0;; ++step) {
      const int wid = lpt_snake_wid(step, cluster_id, num_clusters);
      if (wid >= total_work) {
        break;
      }
      const int s_idx = wid / strips_per_sup;
      const int p0 = (wid - s_idx * strips_per_sup) * tiles_per_strip;
      int b_start, nb;
      decode_s(s_idx, b_start, nb);
      const int expert = ld_global_i32(blocks_ptr + b_start);
      const int rot = (expert * 7) % n_tiles_256;
      const int slot_base = b_start * BLOCK_M;
      const int n_slots = nb * BLOCK_M;

      int tok_lo = -1;
      if (lane < n_slots) {
        const int rt = ld_global_i32(order_ptr + slot_base + lane);
        tok_lo = (rt >= 0) ? rt : -1;
      }
      const uint32_t valid_lo = __ballot_sync(0xFFFFFFFFu, tok_lo >= 0);

      int tok_hi = -1;
      uint32_t valid_hi = 0u;
      if (nb > 2) {
        if (32 + lane < n_slots) {
          const int rt = ld_global_i32(order_ptr + slot_base + 32 + lane);
          tok_hi = (rt >= 0) ? rt : -1;
        }
        valid_hi = __ballot_sync(0xFFFFFFFFu, tok_hi >= 0);
      }

      const uint32_t v0 = valid_lo & 0xFFFFu;
      const uint32_t v1 = (nb > 1) ? ((valid_lo >> 16) & 0xFFFFu) : 0u;
      const uint32_t v2 = (nb > 2) ? (valid_hi & 0xFFFFu) : 0u;
      const uint32_t v3 = (nb > 3) ? ((valid_hi >> 16) & 0xFFFFu) : 0u;

      for (int lp = 0; lp < tiles_per_strip; ++lp) {
        const int pid_n2 = rot_pid_n(p0 + lp, rot, n_tiles_256);
        mbar_wait(mb_dfull + static_cast<uint32_t>(acc_buf) * 8u, dfull_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t td_base = tmem_base + static_cast<uint32_t>(acc_buf) * 64u + my_row_tmem;
        const int col_base = pid_n2 * 256 + cta_col_off;

        // Register-first TMEM drain: load all active `nb in {1..4}` blocks into `d0..d3` with a
        // single `tcgen05.wait::ld` and release `mb_demp` BEFORE any `bar.sync` / row store so
        // `Warp 5` immediately reuses `acc_buf` without waiting on epilogue global stores.
        float d0[16], d1[16], d2[16], d3[16];
        if (v0 != 0u) {
          tcgen05_ld_x16(d0, td_base + 0u);
        }
        if (v1 != 0u) {
          tcgen05_ld_x16(d1, td_base + 16u);
        }
        if (v2 != 0u) {
          tcgen05_ld_x16(d2, td_base + 32u);
        }
        if (v3 != 0u) {
          tcgen05_ld_x16(d3, td_base + 48u);
        }
        asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          const uint32_t mb = mb_demp + static_cast<uint32_t>(acc_buf) * 8u;
          if (is_leader) {
            mbar_arrive(mb);
          } else {
            mbar_arrive_cluster(mapa_cluster(mb, 0u));
          }
        }

        if (v0 != 0u) {
          flush_block(d0, v0, tok_lo, 0, col_base);
        }
        if (v1 != 0u) {
          flush_block(d1, v1, tok_lo, 16, col_base);
        }
        if (v2 != 0u) {
          flush_block(d2, v2, tok_hi, 0, col_base);
        }
        if (v3 != 0u) {
          flush_block(d3, v3, tok_hi, 16, col_base);
        }

        if (++acc_buf == 2) {
          acc_buf = 0;
          dfull_ph ^= 1u;
        }
      }
    }
  }
  __syncthreads();
  // Align both CTAs before collective 2SM TMEM deallocation and PDL dependent launch.
  cluster_barrier_relaxed();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem_base), "n"(TMEM_COLS));
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  }
#else
  (void)w_tmap;
  (void)w_tail_tmap;
  (void)a_tmap_8;
  (void)h_scales_ptr;
  (void)aligned_ptr;
  (void)w_ptr;
  (void)ws_raw_ptr;
  (void)rows_ptr;
  (void)width;
  (void)held;
  (void)capacity;
  (void)num_tiles;
  __trap();
#endif
}

// out[t, c] = bf16(accum[t, c] + partials[t * top + 0, c] + ... + partials[t * top + top - 1, c]):
// FP32 adds rounded to nearest in exactly this order (the shared expert's output, then the routes
// k = 0..top-1), then a single RN rounding to BF16. The fused HC all-reduce's FP32 input load
// (`ld_f32x8_as_bf16_u4` in `hc_allreduce_lamport_sm100.cu`) computes the same bits; keep the two
// in step. One thread per 4 columns.
__global__ void __launch_bounds__(256) combine_routes_kernel(
    const float* accum_ptr,
    const float* partials_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t tokens,
    int64_t top,
    int64_t width) {
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const int64_t quads = width >> 2;
  const int64_t total = tokens * quads;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < total; i += stride) {
    const int64_t t = i / quads;
    const int64_t c = (i - t * quads) << 2;
    float4 acc = ld_global_f32x4(accum_ptr + t * width + c);
    for (int64_t k = 0; k < top; ++k) {
      const float4 p = ld_global_f32x4(partials_ptr + (t * top + k) * width + c);
      acc.x += p.x;
      acc.y += p.y;
      acc.z += p.z;
      acc.w += p.w;
    }
    __nv_bfloat162 h[2] = {
        __floats2bfloat162_rn(acc.x, acc.y),
        __floats2bfloat162_rn(acc.z, acc.w),
    };
    *reinterpret_cast<uint2*>(out_ptr + t * width + c) = *reinterpret_cast<const uint2*>(h);
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail_dn_accum(hlse_expert_dn_accum_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <int STAGES, bool TMA_WS>
constexpr size_t dn_accum_s3c3_smem_bytes() {
  const size_t ws_bytes = TMA_WS ? (2u * 128u * 18u) : 0u;
  const size_t mbar_bytes = static_cast<size_t>(2 * STAGES + (TMA_WS ? 17 : 13)) * 8u;
  const size_t raw = static_cast<size_t>(STAGES) * 16384u + 5u * 16u * 128u + 2u * 5u * 512u +
                     5u * 512u + ws_bytes + 2u * 4u * 132u * 4u + mbar_bytes + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

static_assert(
    dn_accum_s3c3_smem_bytes<3, true>() <= 76800u,
    "expert_dn_accum_s3c3_kernel dynamic SMEM must stay <= 76,800 B (3 CTAs/SM with 1 KiB/CTA reserved SMEM on sm_100a)");

template <int STAGES, bool TMA_WS>
constexpr size_t dn_accum_s3c3_nb2_smem_bytes() {
  const size_t mbar_bytes = static_cast<size_t>(2 * STAGES + (TMA_WS ? 13 : 11)) * 8u;
  // `3*16384 + 20480 + 5120 + 1024 + 152 + 16 + 64 = 76,008 -> 76,032 B` (`74.25 KiB`):
  // `3 x (76,032 + 1,024 reserved/CTA) = 231,168 <= 233,472 B` (228 KiB -> exact `3 CTAs/SM`!).
  const size_t raw = static_cast<size_t>(STAGES) * 16384u + 5u * 32u * 128u + 2u * 5u * 512u +
                     2u * 128u * 4u + mbar_bytes + 16u + 32u * 2u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

static_assert(
    dn_accum_s3c3_nb2_smem_bytes<3, true>() <= 76800u,
    "expert_dn_accum_s3c3_nb2_kernel dynamic SMEM must stay <= 76,800 B (3 CTAs/SM with 1 KiB/CTA reserved SMEM on sm_100a)");

template <int STAGES, bool TMA_WS>
constexpr size_t dn_accum_2sm_lpt_smem_bytes() {
  const size_t mbar_bytes = static_cast<size_t>(2 * STAGES + (TMA_WS ? 23 : 19)) * 8u;
  // `9*16384 + 2*20480 + 4*2560 + 2*2560 + 16896 + 4096 + 328 + 16 = 225,112 ->
  // 225,152 B` (`219.875 KiB`; `+ 1,024 B` reserved = `226,176 <= 233,472 B` under `MaxShared`).
  const size_t raw = static_cast<size_t>(STAGES) * 16384u + 2u * 5u * 32u * 128u +
                     4u * 5u * 512u + 2u * 5u * 512u + 2u * 16u * 132u * 4u + 2048u * 2u +
                     mbar_bytes + 16u;
  return (raw + 127u) & ~static_cast<size_t>(127u);
}

static_assert(
    dn_accum_2sm_lpt_smem_bytes<9, true>() <= 232448u,
    "expert_dn_accum_2sm_lpt_kernel dynamic SMEM must stay <= 232,448 B (1 KiB reserved headroom on sm_100a)");

// What the dispatch over the call's kernel instance does with the instance it selects: the plan
// entry's host work alone, or that work and the launch.
enum class Use { kPlan, kLaunch };

// Combines the routes' products on a grid of at most 8 CTAs per multiprocessor of the device's
// `sms`.
cudaError_t launch_dn_combine(
    int sms, const hlse_expert_dn_accum_call* call, cudaStream_t stream) {
  const int64_t quads = call->tokens * (call->width >> 2);
  const int64_t vec_blocks = (quads + 255) / 256;
  const int64_t max_blocks = static_cast<int64_t>(8 * sms);
  const int64_t blocks =
      (vec_blocks < 1) ? 1 : ((vec_blocks > max_blocks) ? max_blocks : vec_blocks);
  return launch_pdl(
      combine_routes_kernel,
      dim3(static_cast<unsigned>(blocks), 1, 1),
      256,
      0,
      stream,
      static_cast<const float*>(call->accum_ptr),
      static_cast<const float*>(call->partials_ptr),
      static_cast<__nv_bfloat16*>(call->out_ptr),
      call->tokens,
      call->top,
      call->width);
}

template <Use U, int TOP, bool TMA_WS>
cudaError_t launch_dn_accum_s3c3(
    DeviceState& state,
    int kid,
    const hlse_expert_dn_accum_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& w_tail_tmap,
    const CUtensorMap& a_tmap,
    cudaStream_t stream) {
  constexpr size_t kSmem = dn_accum_s3c3_smem_bytes<3, TMA_WS>();
  auto kernel = expert_dn_accum_s3c3_kernel<TOP, 3, 3, TMA_WS>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem, /*max_shared=*/true);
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
      w_tail_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->h_scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const uint8_t*>(call->w_ptr),
      static_cast<const uint8_t*>(call->ws_raw_ptr),
      static_cast<float*>(call->partials_ptr),
      call->width,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <Use U, int TOP, bool TMA_WS>
cudaError_t launch_dn_accum_s3c3_nb2(
    DeviceState& state,
    int kid,
    const hlse_expert_dn_accum_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& w_tail_tmap,
    const CUtensorMap& a_tmap,
    cudaStream_t stream) {
  constexpr size_t kSmem = dn_accum_s3c3_nb2_smem_bytes<3, TMA_WS>();
  auto kernel = expert_dn_accum_s3c3_nb2_kernel<TOP, 3, 3, TMA_WS>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem, /*max_shared=*/true);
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
      w_tail_tmap,
      a_tmap,
      static_cast<const uint8_t*>(call->h_scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const uint8_t*>(call->w_ptr),
      static_cast<const uint8_t*>(call->ws_raw_ptr),
      static_cast<float*>(call->partials_ptr),
      call->width,
      call->held,
      call->capacity,
      call->num_tiles);
}

template <Use U, int TOP, bool TMA_WS>
cudaError_t launch_dn_accum_2sm_lpt(
    DeviceState& state,
    int kid,
    const hlse_expert_dn_accum_call* call,
    const CUtensorMap& w_tmap,
    const CUtensorMap& w_tail_tmap,
    const CUtensorMap& a_tmap_8,
    unsigned grid_2sm,
    cudaStream_t stream) {
  constexpr size_t kSmem = dn_accum_2sm_lpt_smem_bytes<9, TMA_WS>();
  auto kernel = expert_dn_accum_2sm_lpt_kernel<TOP, 9, TMA_WS>;
  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem, /*max_shared=*/true);
  if (attr_err != cudaSuccess || U == Use::kPlan) {
    return attr_err;
  }
  return launch_pdl_cluster_2sm(
      kernel,
      dim3(grid_2sm, 1, 1),
      224,
      kSmem,
      stream,
      w_tmap,
      w_tail_tmap,
      a_tmap_8,
      static_cast<const uint8_t*>(call->h_scales_ptr),
      static_cast<const int32_t*>(call->aligned_ptr),
      static_cast<const uint8_t*>(call->w_ptr),
      static_cast<const uint8_t*>(call->ws_raw_ptr),
      static_cast<float*>(call->partials_ptr),
      call->width,
      call->held,
      call->capacity,
      call->num_tiles);
}

// Checks the call and dispatches it to the operation its mode selects and, for the down
// projection, to the kernel instance (and its per-device slot) its tokens, width, `top` and
// weight-scale alignment select, which `U` plans or launches.
template <Use U>
int32_t use_dn_accum(hlse_expert_dn_accum_call* call, void* raw_stream) {
  call->error[0] = '\0';
  if (call->mode != 0 && call->mode != 1) {
    return fail_dn_accum(
        call, "expert_dn_accum_native: mode must be 0 (down projection) or 1 (combine)");
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail_dn_accum(call, "expert_dn_accum_native: invalid CUDA device");
  }

  if (call->mode == 1) {
    if (call->tokens <= 0) {
      return 0;
    }
    if (call->accum_ptr == nullptr || call->partials_ptr == nullptr || call->out_ptr == nullptr) {
      return fail_dn_accum(call, "expert_dn_accum_native: combine null operand pointer");
    }
    if (((reinterpret_cast<uintptr_t>(call->accum_ptr) |
          reinterpret_cast<uintptr_t>(call->partials_ptr) |
          reinterpret_cast<uintptr_t>(call->out_ptr)) &
         15u) != 0u) {
      return fail_dn_accum(call, "expert_dn_accum_native: combine operand alignment violation");
    }
    if (call->width <= 0 || (call->width & 3) != 0 || call->top < 1) {
      return fail_dn_accum(call, "expert_dn_accum_native: combine requires width%4==0, top>=1");
    }
    const int sms = dn_device_sms(device);
    if (sms <= 0) {
      return fail_dn_accum(
          call, "expert_dn_accum_native: cannot read the device's multiprocessor count");
    }
    if constexpr (U == Use::kPlan) {
      return 0;
    }
    const cudaError_t err = launch_dn_combine(sms, call, stream);
    if (err != cudaSuccess) {
      return fail_dn_accum(call, cudaGetErrorString(err));
    }
    return 0;
  }

  if (call->num_tiles <= 0 || call->capacity <= 0) {
    return 0;
  }
  DeviceState& state = device_state(device);

  if (call->h_codes_ptr == nullptr || call->h_scales_ptr == nullptr ||
      call->aligned_ptr == nullptr || call->w_ptr == nullptr || call->ws_raw_ptr == nullptr ||
      call->partials_ptr == nullptr) {
    return fail_dn_accum(call, "expert_dn_accum_native: null operand pointer");
  }
  if ((reinterpret_cast<uintptr_t>(call->w_ptr) & 31u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->h_codes_ptr) & 15u) != 0u ||
      ((reinterpret_cast<uintptr_t>(call->ws_raw_ptr) |
        reinterpret_cast<uintptr_t>(call->h_scales_ptr)) &
       3u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->partials_ptr) & 15u) != 0u) {
    return fail_dn_accum(call, "expert_dn_accum_native: operand pointer alignment violation");
  }
  if (call->held <= 0 || call->block_m != 16 || call->depth != 576 || call->width < 128 ||
      (call->width & 127) != 0 || call->tokens <= 0 || (call->top != 3 && call->top != 6) ||
      call->grid_blocks <= 0) {
    return fail_dn_accum(
        call, "expert_dn_accum_native: requires tile=16, depth=576, width%128==0, top in {3,6}");
  }

  // The tensor maps are a launch's own work on the call's addresses; a plan encodes none.
  const uint64_t total_w_rows = static_cast<uint64_t>(call->held * call->width);
  const uint64_t w_stride = 288u;
  CUtensorMap w_tmap{};
  CUtensorMap w_tail_tmap{};
  if constexpr (U == Use::kLaunch) {
    if (!encode_tmap_u4_2d(
            &w_tmap, call->w_ptr, 512u, total_w_rows, w_stride, 128u, 128u)) {
      return fail_dn_accum(
          call, "expert_dn_accum_native: cuTensorMapEncodeTiled failed for w_tmap");
    }
    const uint8_t* tail_base = static_cast<const uint8_t*>(call->w_ptr) + 256u;
    if (!encode_tmap_u4_2d(
            &w_tail_tmap, tail_base, 128u, total_w_rows - 1u, w_stride, 128u, 128u)) {
      return fail_dn_accum(
          call, "expert_dn_accum_native: cuTensorMapEncodeTiled failed for w_tail_tmap");
    }
  }
  const bool use_tma_ws = ((reinterpret_cast<uintptr_t>(call->ws_raw_ptr) & 15u) == 0u);
  const int sms = dn_device_sms(device);
  if (sms <= 0) {
    return fail_dn_accum(
        call, "expert_dn_accum_native: cannot read the device's multiprocessor count");
  }
  // Route BS=32/64 and prefill (`tokens > 64`, `width >= 512`, `width % 256 == 0`, `sms >= 2`)
  // to 2SM `tcgen05.cta_group::2` persistent 76-cluster LPT Snake (`nb in {1..4}`, `STAGES = 9`,
  // `4`-slot `s_sfa_tile`, `5`-N-tile strips); keep BS=1..16 (`tokens <= 64`) on 1SM `S3C3`
  // `nb = 1`, which measured faster at 16 requests (64 tokens) than the 2SM path. The bound is
  // fitted on the 128K Pareto points (two fresh-server samples at 16 requests); no general rule
  // is derived.
  const bool use_2sm =
      (call->tokens > 64) && (call->width >= 512) && ((call->width & 255) == 0) && (sms >= 2);
  const bool use_super =
      !use_2sm && (call->tokens > 128) && (call->tokens * call->top > call->held);
  CUtensorMap a_tmap{};
  if constexpr (U == Use::kLaunch) {
    if (!encode_tmap_u8_2d(
            &a_tmap,
            call->h_codes_ptr,
            576u,
            static_cast<uint64_t>(call->capacity),
            576u,
            128u,
            use_2sm ? 8u : 16u)) {
      return fail_dn_accum(
          call, "expert_dn_accum_native: cuTensorMapEncodeTiled failed for a_tmap");
    }
  }

  cudaError_t err = cudaSuccess;
  if (use_2sm) {
    // Launch exact persistent cluster count (`<= sms / 2 = 74` clusters = `148` CTAs on GB200)
    // so every CTA executes `PREEXIT` cleanly with zero surplus CLC teardown overhead on
    // downstream `AllReduce`.
    const int64_t max_clusters = static_cast<int64_t>(sms >> 1);
    const int n_tiles_256 = static_cast<int>(call->width >> 8);
    const int strips_per_sup = dn_2sm_strips_per_sup(n_tiles_256);
    const int64_t total_possible = call->num_tiles * static_cast<int64_t>(strips_per_sup);
    int64_t clusters = (total_possible < max_clusters) ? total_possible : max_clusters;
    if (clusters < 1) {
      clusters = 1;
    }
    const unsigned grid_2sm = static_cast<unsigned>(clusters * 2);
    if (call->top == 6) {
      err = use_tma_ws
                ? launch_dn_accum_2sm_lpt<U, 6, true>(
                      state, 8, call, w_tmap, w_tail_tmap, a_tmap, grid_2sm, stream)
                : launch_dn_accum_2sm_lpt<U, 6, false>(
                      state, 9, call, w_tmap, w_tail_tmap, a_tmap, grid_2sm, stream);
    } else {
      err = use_tma_ws
                ? launch_dn_accum_2sm_lpt<U, 3, true>(
                      state, 10, call, w_tmap, w_tail_tmap, a_tmap, grid_2sm, stream)
                : launch_dn_accum_2sm_lpt<U, 3, false>(
                      state, 11, call, w_tmap, w_tail_tmap, a_tmap, grid_2sm, stream);
    }
  } else if (use_super) {
    if (call->top == 6) {
      err = use_tma_ws
                ? launch_dn_accum_s3c3_nb2<U, 6, true>(
                      state, 4, call, w_tmap, w_tail_tmap, a_tmap, stream)
                : launch_dn_accum_s3c3_nb2<U, 6, false>(
                      state, 5, call, w_tmap, w_tail_tmap, a_tmap, stream);
    } else {
      err = use_tma_ws
                ? launch_dn_accum_s3c3_nb2<U, 3, true>(
                      state, 6, call, w_tmap, w_tail_tmap, a_tmap, stream)
                : launch_dn_accum_s3c3_nb2<U, 3, false>(
                      state, 7, call, w_tmap, w_tail_tmap, a_tmap, stream);
    }
  } else if (call->top == 6) {
    err = use_tma_ws
              ? launch_dn_accum_s3c3<U, 6, true>(
                    state, 0, call, w_tmap, w_tail_tmap, a_tmap, stream)
              : launch_dn_accum_s3c3<U, 6, false>(
                    state, 1, call, w_tmap, w_tail_tmap, a_tmap, stream);
  } else {
    err = use_tma_ws
              ? launch_dn_accum_s3c3<U, 3, true>(
                    state, 2, call, w_tmap, w_tail_tmap, a_tmap, stream)
              : launch_dn_accum_s3c3<U, 3, false>(
                    state, 3, call, w_tmap, w_tail_tmap, a_tmap, stream);
  }
  if (err != cudaSuccess) {
    return fail_dn_accum(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_expert_dn_accum_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_dn_accum<Use::kLaunch>(call, raw_stream);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It reads the device's multiprocessor
/// count into its per-device cache and, for the down projection, raises the dynamic shared memory
/// and carveout of the kernel instance the call selects (once per device and instance); it runs
/// nothing on the device (`plan->runs` stays 0) and refuses the calls the launch refuses.
extern "C" int32_t hlse_plan(
    const hlse_expert_dn_accum_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_expert_dn_accum_call*>(call);
  return use_dn_accum<Use::kPlan>(reported, raw_stream);
}
