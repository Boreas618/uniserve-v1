// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a 2SM (`cta_group::2`) DeepGEMM dense & batched MXFP8 linear wrapper
// (`sm100_fp8_fp4_gemm_1d1d_impl`, `kSwapAB = true`, `BLOCK_N = 128`, `BLOCK_K = 128`,
// `kNumMulticast = 2`, `kIsMulticastOnA = true`, `BM in {32, 64, 128, 192, 256}`).
//
// Operations:
// - `op = 0` (`deepgemm_pack_weight_scales_sm100`): one-shot load-time conversion of checkpoint
//   2D block scales `[N / 32, K / 32]` E8M0 into DeepGEMM's MN-major `[K / 128, N]` u32 layout.
// - `op = 1` (`deepgemm_mxfp8_linear_sm100`): single-group MXFP8xMXFP8 -> BF16 linear. Accepts
//   activation scales in 2D row-major (`a_scale_layout = 0`), 1D NVIDIA `128x4` swizzled
//   (`a_scale_layout = 1`), or already-packed MN-major `[K / 128, align128(M)]` u32
//   (`a_scale_layout = 2`, zero-repack fast path from `op = 2` `wo_a` -> `wo_b`).
// - `op = 2` (`deepgemm_batched_mxfp8_quant_sm100`): 8-group batched MXFP8xMXFP8 -> MXFP8
//   (`wo_a`, `GemmType::Batched`, `EpilogueDynamicScaledFP8`), emitting FP8 `[M, 8 * N_g]` and
//   MN-major `[8 * N_g / 128, align128(M)]` u32 `sfd` ready for zero-repack consumption by `wo_b`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

#ifndef DG_HOST_ASSERT
#define DG_HOST_ASSERT(cond) assert(cond)
#endif

// Restrict instantiation of DeepGEMM's `tcgen05` device body to `sm_100a`/`sm_100f` (masking the
// extra portable `compute_100` pass emitted by CUDA 13 `nvcc -arch=sm_100a`).
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM100_ALL)
#pragma push_macro("__CUDA_ARCH__")
#undef __CUDA_ARCH__
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>
#pragma pop_macro("__CUDA_ARCH__")
#else
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>
#endif

#include "hlse_device.h"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#ifndef DG_LINEAR_SMS
#define DG_LINEAR_SMS 148
#endif

typedef struct hlse_deepgemm_linear_call {
  const void* a_codes_ptr;   // *fp8  [M, K] (op=1) or [M, groups * K_g] (op=2)
  const void* a_scales_ptr;  // *u8   2D/swizzled or *u32 MN-major (op=1,2)
  const void* b_codes_ptr;   // *fp8  [N, K] (op=1) or [groups * N_g, K_g] (op=2)
  const void* b_scales_ptr;  // *u8   [N/32, K/32] (op=0,2) or *u32 [K/128, N] MN-major (op=1)
  void* sfa_scratch_ptr;     // *u32  [total_k/128, align128(M)] (op=1 when layout<2, op=2)
  void* aux_ptr;             // *u32  sfb_scratch [groups*K_g/128, N_g] (op=2)
  void* out_ptr;             // *u32  [K/128, N] (op=0), *bf16 [M, N] (op=1), *fp8 [M, G*N_g] (op=2)
  void* out_scales_ptr;      // *u32  [groups*N_g/128, align128(M)] MN-major sfd (op=2)
  int64_t m;
  int64_t n;                 // N (op=0,1) or per-group N_g (op=2)
  int64_t k;                 // K (op=0,1) or per-group K_g (op=2)
  int64_t groups;            // 1 (op=0,1) or 8 (op=2)
  int64_t a_scale_layout;    // 0 = 2D row-major, 1 = 1D 128x4 swizzled, 2 = MN-major u32
  int64_t op;                // 0 = pack_weight_scales, 1 = gemm_nt, 2 = batched_quant_8g
  char error[512];
} hlse_deepgemm_linear_call;

static_assert(offsetof(hlse_deepgemm_linear_call, error) == 112,
              "hlse_deepgemm_linear_call::error offset must match deepgemm_linear_sm100_build.py");
static_assert(sizeof(hlse_deepgemm_linear_call) == 624,
              "hlse_deepgemm_linear_call size must match deepgemm_linear_sm100_build.py");

namespace {

using namespace deep_gemm;

static constexpr uint32_t kNumSMs = static_cast<uint32_t>(DG_LINEAR_SMS & ~1);
static constexpr uint32_t kBlockN = 128u;
static constexpr uint32_t kBlockK = 128u;
static constexpr uint32_t kNumMulticast = 2u;
static constexpr bool kIsMulticastOnA = true;
static constexpr bool kSwapAB = true;

// 5 Normal BM tiers (0..4: 32,64,128,192,256) + 4 Batched-8g Quant BM tiers (5..8: 64,128,192,256).
static constexpr int kNumKernelSlots = 9;

struct LinearDeviceState {
  std::mutex init_mu;
  std::atomic<bool> smem_ready[kNumKernelSlots];

  LinearDeviceState() {
    for (int i = 0; i < kNumKernelSlots; ++i) {
      smem_ready[i].store(false, std::memory_order_relaxed);
    }
  }
};

LinearDeviceState* device_state(int device) {
  static hlse::PerDevice<LinearDeviceState> states;
  return states.of(device);
}

template <typename T>
__device__ __forceinline__ T* launder_after_wait(T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// One-shot load-time conversion of checkpoint 2D `[N / 32, K / 32]` E8M0 block scales into
// DeepGEMM's MN-major `[K / 128, N]` packed `uint32_t` layout (every 32 output rows share one
// block-scale row, and every 4 K-scale bytes pack into one `uint32_t`).
__global__ void __launch_bounds__(256) deepgemm_pack_weight_scales_sm100(
    const uint32_t* __restrict__ src_scales_u32,
    uint32_t* __restrict__ dst_sfb_u32,
    uint32_t n,
    uint32_t k_sf_u32) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  src_scales_u32 = launder_after_wait(src_scales_u32);

  const uint32_t kg = blockIdx.y;
  const uint32_t col = blockIdx.x * 256u + threadIdx.x;
  if (kg < k_sf_u32 && col < n) {
    const uint32_t nb = col >> 5;
    const uint32_t packed = ld_global_u32(src_scales_u32 + static_cast<size_t>(nb) * k_sf_u32 + kg);
    dst_sfb_u32[static_cast<size_t>(kg) * n + col] = packed;
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// Zero-SMEM PDL repack of activation scales into DeepGEMM's MN-major `[total_k / 128, aligned_m]`
// u32 layout (`aligned_m = align_up(m, 128)`). Supports both 2D row-major `[M, total_k / 32]`
// (`a_swizzled = 0`) and 1D NVIDIA `128x4` swizzled `VEC32_UE8M0` (`a_swizzled = 1`).
// When `sfd_pad_u32 != nullptr` (batched FP8 output), also writes unit `0x7F7F7F7Fu` scales into
// `sfd` padding rows `m .. aligned_m` so downstream consumers never see stale NaN (`0xFF`) bytes.
__global__ void __launch_bounds__(128) deepgemm_repack_sfa_sm100(
    const uint32_t* __restrict__ a_scales_u32,
    uint32_t* __restrict__ dst_sfa_u32,
    uint32_t* __restrict__ sfd_pad_u32,
    uint32_t m,
    uint32_t aligned_m,
    uint32_t total_k_sf_u32,
    uint32_t sfd_k_sf_u32,
    uint32_t a_swizzled) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_scales_u32 = launder_after_wait(a_scales_u32);

  const uint32_t kg = blockIdx.y;
  const uint32_t row = blockIdx.x * 128u + threadIdx.x;
  if (kg < total_k_sf_u32 && row < aligned_m) {
    uint32_t packed = 0x7F7F7F7Fu;
    if (row < m) {
      if (a_swizzled != 0u) {
        const uint32_t r_tile = row >> 7;
        const uint32_t r_in_32 = row & 31u;
        const uint32_t r_sub = (row >> 5) & 3u;
        const size_t idx = (static_cast<size_t>(r_tile) * total_k_sf_u32 + kg) * 128u +
                           static_cast<size_t>(r_in_32) * 4u + r_sub;
        packed = ld_global_u32(a_scales_u32 + idx);
      } else {
        packed = ld_global_u32(a_scales_u32 + static_cast<size_t>(row) * total_k_sf_u32 + kg);
      }
    }
    dst_sfa_u32[static_cast<size_t>(kg) * aligned_m + row] = packed;
    if (sfd_pad_u32 != nullptr && row >= m && kg < sfd_k_sf_u32) {
      sfd_pad_u32[static_cast<size_t>(kg) * aligned_m + row] = 0x7F7F7F7Fu;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// Packs batched 2D `[groups * (N_g / 32), K_g / 32]` E8M0 weight scales into DeepGEMM Batched
// MN-major `[groups * (K_g / 128), N_g]` u32 (`wo_a`: 8 KB input -> 256 KB L2-resident output).
__global__ void __launch_bounds__(256) deepgemm_pack_batched_sfb_sm100(
    const uint32_t* __restrict__ src_scales_u32,
    uint32_t* __restrict__ dst_sfb_u32,
    uint32_t n_g,
    uint32_t k_g_sf_u32,
    uint32_t groups) {
  HLSE_PDL_CONSTANT(src_scales_u32);
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const uint32_t gk = blockIdx.y;  // 0 .. groups * k_g_sf_u32
  const uint32_t col = blockIdx.x * 256u + threadIdx.x;
  if (gk < groups * k_g_sf_u32 && col < n_g) {
    const uint32_t g = gk / k_g_sf_u32;
    const uint32_t kg = gk - g * k_g_sf_u32;
    const uint32_t nb = g * (n_g >> 5) + (col >> 5);
    const uint32_t packed = __ldg(src_scales_u32 + static_cast<size_t>(nb) * k_g_sf_u32 + kg);
    dst_sfb_u32[static_cast<size_t>(gk) * n_g + col] = packed;
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

template <uint32_t BLOCK_M, uint32_t kNumStages, typename cd_dtype_t>
constexpr size_t gemm_smem_bytes() {
  constexpr uint32_t kLoadBlockM = BLOCK_M / kNumMulticast;
  constexpr uint32_t kSFBlockM = (BLOCK_M + 127u) & ~127u;
  using Storage = layout::SM100FP8FP4GemmSharedStorage<
      kNumStages,
      2u,
      2u,
      kLoadBlockM,
      kBlockN,
      kBlockK,
      16u,
      kBlockN,
      kSFBlockM,
      kBlockN,
      1u,
      cutlass::float_e4m3_t,
      cutlass::float_e4m3_t,
      cd_dtype_t>;
  return (sizeof(Storage) + 1023u) & ~static_cast<size_t>(1023u);
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
constexpr auto kNormalGemmKernel = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K,
    cute::UMMA::Major::K,
    32u,
    32u,
    128u,
    0u,
    0u,
    0u,
    BLOCK_M,
    kBlockN,
    kBlockK,
    1u,
    128u,
    128u,
    128u,
    kNumStages,
    2u,
    128u,
    128u,
    kNumMulticast,
    kIsMulticastOnA,
    kNumSMs,
    kSwapAB,
    true,
    GemmType::Normal,
    false,
    cutlass::float_e4m3_t,
    cutlass::float_e4m3_t,
    cutlass::bfloat16_t,
    epilogue::transform::EpilogueIdentity,
    true>;

template <uint32_t BLOCK_M, uint32_t kNumStages>
constexpr auto kBatched8QuantKernel = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K,
    cute::UMMA::Major::K,
    32u,
    32u,
    128u,
    0u,
    0u,
    0u,
    BLOCK_M,
    kBlockN,
    kBlockK,
    8u,
    128u,
    128u,
    128u,
    kNumStages,
    2u,
    128u,
    128u,
    kNumMulticast,
    kIsMulticastOnA,
    kNumSMs,
    kSwapAB,
    true,
    GemmType::Batched,
    false,
    cutlass::float_e4m3_t,
    cutlass::float_e4m3_t,
    cutlass::float_e4m3_t,
    epilogue::transform::EpilogueDynamicScaledFP8,
    true>;

template <typename KernelFn>
cudaError_t ensure_smem(LinearDeviceState& state, int kid, KernelFn kernel, size_t smem) {
  if (state.smem_ready[kid].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(state.init_mu);
  if (state.smem_ready[kid].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  const cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(kernel),
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
  if (err == cudaSuccess) {
    state.smem_ready[kid].store(true, std::memory_order_release);
  }
  return err;
}

cudaError_t ensure_all_smem(LinearDeviceState& state) {
  const cudaError_t errs[kNumKernelSlots] = {
      ensure_smem(
          state, 0, kNormalGemmKernel<32u, 8u>, gemm_smem_bytes<32u, 8u, cutlass::bfloat16_t>()),
      ensure_smem(
          state, 1, kNormalGemmKernel<64u, 8u>, gemm_smem_bytes<64u, 8u, cutlass::bfloat16_t>()),
      ensure_smem(
          state, 2, kNormalGemmKernel<128u, 7u>, gemm_smem_bytes<128u, 7u, cutlass::bfloat16_t>()),
      ensure_smem(
          state, 3, kNormalGemmKernel<192u, 6u>, gemm_smem_bytes<192u, 6u, cutlass::bfloat16_t>()),
      ensure_smem(
          state, 4, kNormalGemmKernel<256u, 5u>, gemm_smem_bytes<256u, 5u, cutlass::bfloat16_t>()),
      ensure_smem(
          state, 5, kBatched8QuantKernel<64u, 8u>,
          gemm_smem_bytes<64u, 8u, cutlass::float_e4m3_t>()),
      ensure_smem(
          state, 6, kBatched8QuantKernel<128u, 7u>,
          gemm_smem_bytes<128u, 7u, cutlass::float_e4m3_t>()),
      ensure_smem(
          state, 7, kBatched8QuantKernel<192u, 6u>,
          gemm_smem_bytes<192u, 6u, cutlass::float_e4m3_t>()),
      ensure_smem(
          state, 8, kBatched8QuantKernel<256u, 5u>,
          gemm_smem_bytes<256u, 5u, cutlass::float_e4m3_t>()),
  };
  for (int i = 0; i < kNumKernelSlots; ++i) {
    if (errs[i] != cudaSuccess) {
      return errs[i];
    }
  }
  return cudaSuccess;
}

bool encode_tma_2d(
    CUtensorMap* map,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t row_stride_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle) {
  const cuuint64_t global_dim[2] = {dim0, dim1};
  const cuuint64_t global_strides[1] = {row_stride_bytes};
  const cuuint32_t box_dim[2] = {box0, box1};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  return cuTensorMapEncodeTiled(
             map,
             dtype,
             2u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool encode_tma_3d(
    CUtensorMap* map,
    const void* base,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t dim2,
    uint64_t stride1_bytes,
    uint64_t stride2_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle) {
  const cuuint64_t global_dim[3] = {dim0, dim1, dim2};
  const cuuint64_t global_strides[2] = {stride1_bytes, stride2_bytes};
  const cuuint32_t box_dim[3] = {box0, box1, 1u};
  const cuuint32_t elem_strides[3] = {1u, 1u, 1u};
  return cuTensorMapEncodeTiled(
             map,
             dtype,
             3u,
             const_cast<void*>(base),
             global_dim,
             global_strides,
             box_dim,
             elem_strides,
             CU_TENSOR_MAP_INTERLEAVE_NONE,
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...), dim3 grid, int threads, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t fail(hlse_deepgemm_linear_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

enum class Use { kPlan, kLaunch };

// Picks the `BLOCK_M` that minimizes weight re-reads (`num_m_blocks`) while filling >=75% of SMs,
// and breaks ties on equal `num_m_blocks` in favor of the SMALLEST `BLOCK_M` (minimizing wasted
// M-tile MMA work, maximizing SMEM pipeline stages, and avoiding TMEM overlap at M=257..384).
uint32_t select_block_m(uint32_t m, uint32_t n_blocks_total, bool allow_32) {
  const uint32_t target_blocks = (kNumSMs * 3u) / 4u;
  constexpr uint32_t kAll[5] = {32u, 64u, 128u, 192u, 256u};
  const int start = allow_32 ? 0 : 1;

  uint32_t best_bm = kAll[start];
  uint32_t best_m_blocks = UINT32_MAX;
  bool found_full = false;

  for (int i = start; i < 5; ++i) {
    const uint32_t bm = kAll[i];
    const uint32_t m_blocks = (m + bm - 1u) / bm;
    const bool fills_gpu = (m_blocks * n_blocks_total >= target_blocks);
    if (fills_gpu) {
      // Because candidates are visited in ascending order of `bm`, strictly `<` prefers the
      // smallest `bm` that achieves the fewest `m_blocks` (e.g. BM=192 over BM=256 at M=384).
      if (!found_full || m_blocks < best_m_blocks) {
        best_bm = bm;
        best_m_blocks = m_blocks;
        found_full = true;
      }
    } else if (!found_full && m_blocks < best_m_blocks) {
      best_bm = bm;
      best_m_blocks = m_blocks;
    }
  }
  return best_bm;
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
int32_t launch_normal_bm(
    LinearDeviceState& state,
    int kid,
    hlse_deepgemm_linear_call* call,
    uint32_t aligned_m,
    cudaStream_t stream) {
  constexpr size_t kSmem = gemm_smem_bytes<BLOCK_M, kNumStages, cutlass::bfloat16_t>();
  constexpr uint32_t kLoadBlockM = BLOCK_M / kNumMulticast;
  constexpr uint32_t kSFBlockM = (BLOCK_M + 127u) & ~127u;
  auto* kernel = kNormalGemmKernel<BLOCK_M, kNumStages>;

  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n = static_cast<uint32_t>(call->n);
  const uint32_t k = static_cast<uint32_t>(call->k);
  const uint32_t k_sf_u32 = k >> 7;

  const void* sfa_ptr = call->a_scales_ptr;
  if (call->a_scale_layout != 2) {
    // Repack 2D or 1D 128x4 swizzled activation scales into MN-major `[K / 128, aligned_m]` u32.
    const dim3 sf_grid(aligned_m >> 7, k_sf_u32, 1u);
    const cudaError_t sf_err = launch_pdl(
        deepgemm_repack_sfa_sm100,
        sf_grid,
        128,
        stream,
        static_cast<const uint32_t*>(call->a_scales_ptr),
        static_cast<uint32_t*>(call->sfa_scratch_ptr),
        static_cast<uint32_t*>(nullptr),
        m,
        aligned_m,
        k_sf_u32,
        0u,
        static_cast<uint32_t>(call->a_scale_layout == 1));
    if (sf_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(sf_err));
    }
    sfa_ptr = call->sfa_scratch_ptr;
  }

  cute::TmaDescriptor tma_a{}, tma_b{}, tma_sfa{}, tma_sfb{}, tma_cd{};
  const bool ok =
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_a),
          call->a_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          k,
          m,
          k,
          kBlockK,
          kLoadBlockM,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_b),
          call->b_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          k,
          n,
          k,
          kBlockK,
          kBlockN,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfa),
          sfa_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          aligned_m,
          k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          kSFBlockM,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          call->b_scales_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          n,
          k_sf_u32,
          static_cast<uint64_t>(n) * 4u,
          kBlockN,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_cd),
          call->out_ptr,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          n,
          m,
          static_cast<uint64_t>(n) * 2u,
          64u,
          16u,
          CU_TENSOR_MAP_SWIZZLE_128B);
  if (!ok) {
    return fail(call, "deepgemm_linear_sm100: cuTensorMapEncodeTiled failed");
  }

  const uint32_t num_m_blocks = (m + BLOCK_M - 1u) / BLOCK_M;
  const uint32_t num_n_blocks = n / kBlockN;
  const uint32_t num_blocks = num_m_blocks * num_n_blocks;
  const uint32_t grid_x = (num_blocks < kNumSMs) ? num_blocks : kNumSMs;

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(grid_x, 1u, 1u);
  config.blockDim = dim3(256u, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = kNumMulticast;
  attrs[0].val.clusterDim.y = 1u;
  attrs[0].val.clusterDim.z = 1u;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 2;

  epilogue::transform::EpilogueIdentity epilogue_op{};
  epilogue_op.shape_m = m;
  epilogue_op.shape_n = n;
  epilogue_op.alpha = 1.0f;

  int* grouped_layout = nullptr;
  const cudaError_t err = cudaLaunchKernelEx(
      &config,
      kernel,
      grouped_layout,
      m,
      n,
      k,
      epilogue_op,
      tma_a,
      tma_b,
      tma_sfa,
      tma_sfb,
      tma_cd);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  return 0;
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
int32_t launch_batched8_quant_bm(
    LinearDeviceState& state,
    int kid,
    hlse_deepgemm_linear_call* call,
    uint32_t aligned_m,
    cudaStream_t stream) {
  constexpr uint32_t kGroups = 8u;
  constexpr size_t kSmem = gemm_smem_bytes<BLOCK_M, kNumStages, cutlass::float_e4m3_t>();
  constexpr uint32_t kLoadBlockM = BLOCK_M / kNumMulticast;
  constexpr uint32_t kSFBlockM = (BLOCK_M + 127u) & ~127u;
  auto* kernel = kBatched8QuantKernel<BLOCK_M, kNumStages>;

  const cudaError_t attr_err = ensure_smem(state, kid, kernel, kSmem);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n_g = static_cast<uint32_t>(call->n);
  const uint32_t k_g = static_cast<uint32_t>(call->k);
  const uint32_t k_g_sf_u32 = k_g >> 7;
  const uint32_t total_k_sf_u32 = kGroups * k_g_sf_u32;
  const uint32_t sfd_k_sf_u32 = (kGroups * n_g) >> 7;

  // 1. Repack 2D/swizzled activation scales `[M, 8 * K_g / 32]` into `[8 * K_g / 128, aligned_m]`
  //    u32 and initialize `sfd` padding rows `m .. aligned_m` to unit `0x7F7F7F7Fu`.
  const dim3 sfa_grid(aligned_m >> 7, total_k_sf_u32, 1u);
  const cudaError_t sfa_err = launch_pdl(
      deepgemm_repack_sfa_sm100,
      sfa_grid,
      128,
      stream,
      static_cast<const uint32_t*>(call->a_scales_ptr),
      static_cast<uint32_t*>(call->sfa_scratch_ptr),
      static_cast<uint32_t*>(call->out_scales_ptr),
      m,
      aligned_m,
      total_k_sf_u32,
      sfd_k_sf_u32,
      static_cast<uint32_t>(call->a_scale_layout == 1));
  if (sfa_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(sfa_err));
  }

  // 2. Pack 8 KB of checkpoint 2D `wo_a` weight scales into Batched MN-major `[8*K_g/128, N_g]`.
  const dim3 sfb_grid((n_g + 255u) / 256u, total_k_sf_u32, 1u);
  const cudaError_t sfb_err = launch_pdl(
      deepgemm_pack_batched_sfb_sm100,
      sfb_grid,
      256,
      stream,
      static_cast<const uint32_t*>(call->b_scales_ptr),
      static_cast<uint32_t*>(call->aux_ptr),
      n_g,
      k_g_sf_u32,
      kGroups);
  if (sfb_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(sfb_err));
  }

  // 3. Encode 3D TMA descriptors for `[M, 8, K_g] x [8, N_g, K_g]^T -> [M, 8, N_g]` FP8 + sfd.
  cute::TmaDescriptor tma_a{}, tma_b{}, tma_sfa{}, tma_sfb{}, tma_cd{};
  const bool ok =
      encode_tma_3d(
          reinterpret_cast<CUtensorMap*>(&tma_a),
          call->a_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          k_g,
          m,
          kGroups,
          static_cast<uint64_t>(kGroups) * k_g,
          k_g,
          kBlockK,
          kLoadBlockM,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_3d(
          reinterpret_cast<CUtensorMap*>(&tma_b),
          call->b_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          k_g,
          n_g,
          kGroups,
          k_g,
          static_cast<uint64_t>(n_g) * k_g,
          kBlockK,
          kBlockN,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfa),
          call->sfa_scratch_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          aligned_m,
          total_k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          kSFBlockM,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          call->aux_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          n_g,
          total_k_sf_u32,
          static_cast<uint64_t>(n_g) * 4u,
          kBlockN,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_3d(
          reinterpret_cast<CUtensorMap*>(&tma_cd),
          call->out_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          n_g,
          m,
          kGroups,
          static_cast<uint64_t>(kGroups) * n_g,
          n_g,
          128u,
          16u,
          CU_TENSOR_MAP_SWIZZLE_128B);
  if (!ok) {
    return fail(call, "deepgemm_linear_sm100 op=2: cuTensorMapEncodeTiled failed");
  }

  const uint32_t num_m_blocks = (m + BLOCK_M - 1u) / BLOCK_M;
  const uint32_t num_n_blocks = n_g / kBlockN;
  const uint32_t num_blocks = num_m_blocks * num_n_blocks * kGroups;
  const uint32_t grid_x = (num_blocks < kNumSMs) ? num_blocks : kNumSMs;

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(grid_x, 1u, 1u);
  config.blockDim = dim3(256u, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = kNumMulticast;
  attrs[0].val.clusterDim.y = 1u;
  attrs[0].val.clusterDim.z = 1u;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 2;

  epilogue::transform::EpilogueDynamicScaledFP8 epilogue_op{};
  epilogue_op.sfd = static_cast<uint32_t*>(call->out_scales_ptr);
  epilogue_op.sfd_stride = aligned_m;
  epilogue_op.shape_m = m;
  epilogue_op.shape_n = n_g;
  epilogue_op.alpha = 1.0f;

  int* grouped_layout = nullptr;
  const cudaError_t err = cudaLaunchKernelEx(
      &config,
      kernel,
      grouped_layout,
      m,
      n_g,
      k_g,
      epilogue_op,
      tma_a,
      tma_b,
      tma_sfa,
      tma_sfb,
      tma_cd);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  return 0;
}

template <Use U>
int32_t use_deepgemm_linear(hlse_deepgemm_linear_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->op < 0 || call->op > 2) {
    return fail(call, "deepgemm_linear_sm100: invalid op");
  }
  if (call->n <= 0 || call->k <= 0 || (call->n & 255) != 0 || (call->k & 127) != 0) {
    return fail(call, "deepgemm_linear_sm100: requires N % 256 == 0 and K % 128 == 0");
  }

  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  if (call->op == 0) {
    if (call->b_scales_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "deepgemm_linear_sm100 op=0: null scale pointer");
    }
    if constexpr (U == Use::kPlan) {
      return 0;
    }
    const uint32_t n = static_cast<uint32_t>(call->n);
    const uint32_t k_sf_u32 = static_cast<uint32_t>(call->k >> 7);
    const dim3 grid((n + 255u) / 256u, k_sf_u32, 1u);
    const cudaError_t err = launch_pdl(
        deepgemm_pack_weight_scales_sm100,
        grid,
        256,
        stream,
        static_cast<const uint32_t*>(call->b_scales_ptr),
        static_cast<uint32_t*>(call->out_ptr),
        n,
        k_sf_u32);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->m <= 0) {
    return 0;
  }
  if (call->a_codes_ptr == nullptr || call->a_scales_ptr == nullptr ||
      call->b_codes_ptr == nullptr || call->b_scales_ptr == nullptr ||
      call->out_ptr == nullptr) {
    return fail(call, "deepgemm_linear_sm100: null operand pointer");
  }
  if (call->op == 1 && call->a_scale_layout != 2 && call->sfa_scratch_ptr == nullptr) {
    return fail(call, "deepgemm_linear_sm100 op=1: null sfa_scratch_ptr");
  }
  if (call->op == 2 &&
      (call->groups != 8 || call->sfa_scratch_ptr == nullptr || call->aux_ptr == nullptr ||
       call->out_scales_ptr == nullptr)) {
    return fail(call, "deepgemm_linear_sm100 op=2: requires groups==8 and scratch/sfd pointers");
  }

  uintptr_t align_mask = reinterpret_cast<uintptr_t>(call->a_codes_ptr) |
                         reinterpret_cast<uintptr_t>(call->b_codes_ptr) |
                         reinterpret_cast<uintptr_t>(call->b_scales_ptr) |
                         reinterpret_cast<uintptr_t>(call->out_ptr);
  if (call->sfa_scratch_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(call->sfa_scratch_ptr);
  }
  if (call->aux_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(call->aux_ptr);
  }
  if (call->a_scale_layout == 2) {
    align_mask |= reinterpret_cast<uintptr_t>(call->a_scales_ptr);
  }
  if ((align_mask & 15u) != 0u) {
    return fail(call, "deepgemm_linear_sm100: 16B TMA alignment violation");
  }

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return fail(call, "deepgemm_linear_sm100: invalid CUDA device");
  }
  LinearDeviceState* state_ptr = device_state(device);
  if (state_ptr == nullptr) {
    return fail(call, "deepgemm_linear_sm100: invalid CUDA device");
  }
  LinearDeviceState& state = *state_ptr;

  if constexpr (U == Use::kPlan) {
    const cudaError_t err = ensure_all_smem(state);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n = static_cast<uint32_t>(call->n);
  const uint32_t aligned_m = (m + 127u) & ~127u;

  if (call->op == 1) {
    const uint32_t bm = select_block_m(m, n / kBlockN, true);
    switch (bm) {
      case 32u:
        return launch_normal_bm<32u, 8u>(state, 0, call, aligned_m, stream);
      case 64u:
        return launch_normal_bm<64u, 8u>(state, 1, call, aligned_m, stream);
      case 128u:
        return launch_normal_bm<128u, 7u>(state, 2, call, aligned_m, stream);
      case 192u:
        return launch_normal_bm<192u, 6u>(state, 3, call, aligned_m, stream);
      default:
        return launch_normal_bm<256u, 5u>(state, 4, call, aligned_m, stream);
    }
  }

  const uint32_t bm = select_block_m(m, (n / kBlockN) * 8u, false);
  switch (bm) {
    case 64u:
      return launch_batched8_quant_bm<64u, 8u>(state, 5, call, aligned_m, stream);
    case 128u:
      return launch_batched8_quant_bm<128u, 7u>(state, 6, call, aligned_m, stream);
    case 192u:
      return launch_batched8_quant_bm<192u, 6u>(state, 7, call, aligned_m, stream);
    default:
      return launch_batched8_quant_bm<256u, 5u>(state, 8, call, aligned_m, stream);
  }
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_deepgemm_linear_call* call, void* raw_stream) {
  return use_deepgemm_linear<Use::kLaunch>(call, raw_stream);
}

extern "C" int32_t hlse_plan(
    const hlse_deepgemm_linear_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  auto* reported = const_cast<hlse_deepgemm_linear_call*>(call);
  return use_deepgemm_linear<Use::kPlan>(reported, raw_stream);
}
