// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a 2SM (`cta_group::2`) DeepGEMM dense & batched MXFP8 linear wrapper
// (`sm100_fp8_fp4_gemm_1d1d_impl`, `kSwapAB = true`, `BLOCK_N = 128`, `BLOCK_K = 128`,
// `kNumMulticast = 2`, `kIsMulticastOnA = true`, `BM in {32, 64, 128, 192, 256}`).
//
// Operations:
// - `op = 0` (`deepgemm_pack_weight_scales_sm100` / `deepgemm_pack_batched_sfb_sm100`): one-shot
//   load-time conversion of checkpoint 2D block scales `[groups * (N_g / 32), K_g / 32]` E8M0 into
//   DeepGEMM's MN-major `[groups * (K_g / 128), N_g]` u32 layout.
// - `op = 1` (`deepgemm_mxfp8_linear_sm100`): single-group MXFP8xMXFP8 -> BF16 linear. Accepts
//   activation scales in 2D row-major (`a_scale_layout = 0`), 1D NVIDIA `128x4` swizzled
//   (`a_scale_layout = 1`), or already-packed MN-major `[K / 128, align128(M)]` u32
//   (`a_scale_layout = 2`, zero-repack fast path). Uses 2SM non-swapped `128x256` (`kSwapAB = false`,
//   `kIsMulticastOnA = false`, non-transposed 128x64 TMA stores + early TMEM overlap release, with
//   even-128M scheduler padding and `dim0 = M` TMA OOB zero-fill) whenever it reduces or matches SM
//   waves while saturating SMs; falls back to 2SM `kSwapAB = true` otherwise.
// - `op = 2` (`deepgemm_batched_mxfp8_quant_sm100`): 8-group batched MXFP8xMXFP8 -> MXFP8
//   (`wo_a`, `GemmType::Batched`, `EpilogueDynamicScaledFP8`), consuming load-time pre-packed
//   `b_scales` when `aux_ptr == nullptr` (zero runtime `sfb` pack) and emitting FP8 `[M, 8 * N_g]`
//   plus MN-major `[8 * N_g / 128, align128(M)]` u32 `sfd` ready for zero-repack `wo_b`.
//   Uses non-swapped 2SM `128x256` or `128x128` (`store_whole_sf_word = true` coalesced u32 `sfd`
//   stores + 128x128 TMA stores, `dim0 = M` TMA OOB zero-fill eliminating `sfd` tail-padding
//   launches) whenever wave physics favors them over swap-AB.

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
  const void* b_scales_ptr;  // *u8 [G*N_g/32, K_g/32] (op=0, op=2 fallback) or *u32 MN-major (op=1, op=2 prepacked)
  void* sfa_scratch_ptr;     // *u32 [total_k/128, align128(M)] (op=1/2 when a_scale_layout < 2)
  void* aux_ptr;             // *u32 sfb_scratch [G*K_g/128, N_g] (op=2 fallback; nullptr when b_scales_ptr is u32)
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

// 10 Normal swap-AB BM tiers (0..9: 16,32,48,64,96,128,144,192,240,256) +
// 1 Normal non-swap 2SM 128x256 (10) +
// 8 Batched-8g Quant swap-AB BM tiers (11..18: 32,48,64,96,128,144,192,256) +
// 1 Batched-8g non-swap 2SM 128x256 (19) +
// 1 Batched-8g non-swap 1SM 128x256 (20).
static constexpr int kNumKernelSlots = 21;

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
// u32 layout for rows `0 .. m` (rows `>= m` are hardware zero-filled by `tma_sfa` via `dim0 = m`).
__global__ void __launch_bounds__(128) deepgemm_repack_sfa_sm100(
    const uint32_t* __restrict__ a_scales_u32,
    uint32_t* __restrict__ dst_sfa_u32,
    uint32_t m,
    uint32_t aligned_m,
    uint32_t total_k_sf_u32,
    uint32_t a_swizzled) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_scales_u32 = launder_after_wait(a_scales_u32);

  const uint32_t kg = blockIdx.y;
  const uint32_t row = blockIdx.x * 128u + threadIdx.x;
  if (kg < total_k_sf_u32 && row < m) {
    uint32_t packed;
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
    dst_sfa_u32[static_cast<size_t>(kg) * aligned_m + row] = packed;
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// Coalesced bank-conflict-free 32x32 SMEM transpose of 2D row-major `[M, total_k / 32]` E8M0
// (`[M, total_k / 128]` u32) activation scales into DeepGEMM MN-major `[total_k / 128, aligned_m]`
// u32 for rows `0 .. m` (eliminates 32x uncoalesced strided-read amplification on `wo_a`; rows
// `>= m` are hardware zero-filled by `tma_sfa` via `dim0 = m`).
__global__ void __launch_bounds__(256) deepgemm_repack_sfa_2d_sm100(
    const uint32_t* __restrict__ a_scales_u32,
    uint32_t* __restrict__ dst_sfa_u32,
    uint32_t m,
    uint32_t aligned_m,
    uint32_t total_k_sf_u32) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_scales_u32 = launder_after_wait(a_scales_u32);

  __shared__ uint32_t smem[32][33];
  const uint32_t tx = threadIdx.x & 31u;
  const uint32_t ty = threadIdx.x >> 5;
  const uint32_t row0 = blockIdx.x * 32u;
  const uint32_t kg0 = blockIdx.y * 32u;

  const uint32_t kg_in = kg0 + tx;
#pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r_off = ty + i * 8u;
    const uint32_t row = row0 + r_off;
    uint32_t v = 0u;
    if (row < m && kg_in < total_k_sf_u32) {
      v = ld_global_u32(a_scales_u32 + static_cast<size_t>(row) * total_k_sf_u32 + kg_in);
    }
    smem[r_off][tx] = v;
  }
  __syncthreads();

  const uint32_t row_out = row0 + tx;
  if (row_out < m) {
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t k_off = ty + i * 8u;
      const uint32_t kg_out = kg0 + k_off;
      if (kg_out < total_k_sf_u32) {
        dst_sfa_u32[static_cast<size_t>(kg_out) * aligned_m + row_out] = smem[tx][k_off];
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// Packs batched 2D `[groups * (N_g / 32), K_g / 32]` E8M0 weight scales into DeepGEMM Batched
// MN-major `[groups * (K_g / 128), N_g]` u32 (load-time `op=0` with `groups > 1` or `op=2`
// fallback).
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

template <
    uint32_t BLOCK_M,
    uint32_t BLOCK_N,
    uint32_t kNumStages,
    bool kMulticastOnA,
    bool kDoSwapAB,
    typename cd_dtype_t,
    uint32_t kMulticast = kNumMulticast>
constexpr size_t gemm_smem_bytes() {
  constexpr uint32_t kLoadBlockM = kMulticastOnA ? (BLOCK_M / kMulticast) : BLOCK_M;
  constexpr uint32_t kLoadBlockN = kMulticastOnA ? BLOCK_N : (BLOCK_N / kMulticast);
  constexpr uint32_t kStoreBlockM = kDoSwapAB ? 16u : (BLOCK_M < 128u ? BLOCK_M : 128u);
  constexpr uint32_t kStoreBlockN =
      kDoSwapAB ? BLOCK_N : static_cast<uint32_t>(128u / sizeof(cd_dtype_t));
  constexpr uint32_t kSFBlockM = (BLOCK_M + 127u) & ~127u;
  constexpr uint32_t kSFBlockN = (BLOCK_N + 127u) & ~127u;
  using Storage = layout::SM100FP8FP4GemmSharedStorage<
      kNumStages,
      2u,
      2u,
      kLoadBlockM,
      kLoadBlockN,
      kBlockK,
      kStoreBlockM,
      kStoreBlockN,
      kSFBlockM,
      kSFBlockN,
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

// Non-swapped 2SM (`cta_group::2`, multicast on B) 128x256 BF16 kernel for even-128M large batches:
// uses non-transposed 128x64 TMA stores (8x fewer stores than 16x128 swap-AB) and releases
// overlapped TMEM columns after the first 2/8 loads instead of stalling at epilogue end.
constexpr auto kNormalNonSwapKernel = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K,
    cute::UMMA::Major::K,
    32u,
    32u,
    128u,
    0u,
    0u,
    0u,
    128u,
    256u,
    kBlockK,
    1u,
    128u,
    128u,
    128u,
    5u,
    2u,
    128u,
    128u,
    kNumMulticast,
    false,
    kNumSMs,
    false,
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

// Non-swapped 2SM 128x256 8-group Batched FP8+SFD kernel for even-128M batches (`M >= 512`):
// uses coalesced 32-bit `store_whole_sf_word` SFD stores, non-transposed 128x128 FP8 TMA stores,
// and early TMEM overlap release after 1/4 loads.
constexpr auto kBatched8QuantNonSwapKernel = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K,
    cute::UMMA::Major::K,
    32u,
    32u,
    128u,
    0u,
    0u,
    0u,
    128u,
    256u,
    kBlockK,
    8u,
    128u,
    128u,
    128u,
    5u,
    2u,
    128u,
    128u,
    kNumMulticast,
    false,
    kNumSMs,
    false,
    true,
    GemmType::Batched,
    false,
    cutlass::float_e4m3_t,
    cutlass::float_e4m3_t,
    cutlass::float_e4m3_t,
    epilogue::transform::EpilogueDynamicScaledFP8,
    true>;

// Non-swapped 1SM (`cta_group::1`) 128x256 8-group Batched FP8+SFD kernel: avoids 2SM even-128M
// rounding and eliminates 2-wave tail spills on odd-128M decode batches (e.g., `wo_a` at
// `M=288, N_g=1280, G=8`: `3 * 5 * 8 = 120` CTAs = 1 wave vs `2 * 10 * 8 = 160` CTAs = 2 waves).
constexpr auto kBatched8Quant1SmNonSwapKernel = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K,
    cute::UMMA::Major::K,
    32u,
    32u,
    128u,
    0u,
    0u,
    0u,
    128u,
    256u,
    kBlockK,
    8u,
    128u,
    128u,
    128u,
    3u,
    2u,
    128u,
    128u,
    1u,
    false,
    kNumSMs,
    false,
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
          state,
          0,
          kNormalGemmKernel<16u, 12u>,
          gemm_smem_bytes<16u, kBlockN, 12u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          1,
          kNormalGemmKernel<32u, 11u>,
          gemm_smem_bytes<32u, kBlockN, 11u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          2,
          kNormalGemmKernel<48u, 10u>,
          gemm_smem_bytes<48u, kBlockN, 10u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          3,
          kNormalGemmKernel<64u, 10u>,
          gemm_smem_bytes<64u, kBlockN, 10u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          4,
          kNormalGemmKernel<96u, 9u>,
          gemm_smem_bytes<96u, kBlockN, 9u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          5,
          kNormalGemmKernel<128u, 8u>,
          gemm_smem_bytes<128u, kBlockN, 8u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          6,
          kNormalGemmKernel<144u, 8u>,
          gemm_smem_bytes<144u, kBlockN, 8u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          7,
          kNormalGemmKernel<192u, 7u>,
          gemm_smem_bytes<192u, kBlockN, 7u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          8,
          kNormalGemmKernel<240u, 6u>,
          gemm_smem_bytes<240u, kBlockN, 6u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          9,
          kNormalGemmKernel<256u, 6u>,
          gemm_smem_bytes<256u, kBlockN, 6u, true, true, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          10,
          kNormalNonSwapKernel,
          gemm_smem_bytes<128u, 256u, 5u, false, false, cutlass::bfloat16_t>()),
      ensure_smem(
          state,
          11,
          kBatched8QuantKernel<32u, 11u>,
          gemm_smem_bytes<32u, kBlockN, 11u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          12,
          kBatched8QuantKernel<48u, 11u>,
          gemm_smem_bytes<48u, kBlockN, 11u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          13,
          kBatched8QuantKernel<64u, 10u>,
          gemm_smem_bytes<64u, kBlockN, 10u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          14,
          kBatched8QuantKernel<96u, 9u>,
          gemm_smem_bytes<96u, kBlockN, 9u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          15,
          kBatched8QuantKernel<128u, 8u>,
          gemm_smem_bytes<128u, kBlockN, 8u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          16,
          kBatched8QuantKernel<144u, 8u>,
          gemm_smem_bytes<144u, kBlockN, 8u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          17,
          kBatched8QuantKernel<192u, 7u>,
          gemm_smem_bytes<192u, kBlockN, 7u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          18,
          kBatched8QuantKernel<256u, 6u>,
          gemm_smem_bytes<256u, kBlockN, 6u, true, true, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          19,
          kBatched8QuantNonSwapKernel,
          gemm_smem_bytes<128u, 256u, 5u, false, false, cutlass::float_e4m3_t>()),
      ensure_smem(
          state,
          20,
          kBatched8Quant1SmNonSwapKernel,
          gemm_smem_bytes<128u, 256u, 3u, false, false, cutlass::float_e4m3_t, 1u>()),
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

// Dispatches activation-scale repack for rows `0 .. m` (coalesced 32x32 SMEM transpose for 2D
// `layout == 0`, zero-SMEM unswizzle for 1D `128x4` `layout == 1`).
cudaError_t launch_repack_sfa(
    const void* a_scales_ptr,
    void* dst_sfa_ptr,
    uint32_t m,
    uint32_t aligned_m,
    uint32_t total_k_sf_u32,
    int64_t a_scale_layout,
    cudaStream_t stream) {
  if (a_scale_layout == 0) {
    const dim3 sf_grid((m + 31u) >> 5, (total_k_sf_u32 + 31u) >> 5, 1u);
    return launch_pdl(
        deepgemm_repack_sfa_2d_sm100,
        sf_grid,
        256,
        stream,
        static_cast<const uint32_t*>(a_scales_ptr),
        static_cast<uint32_t*>(dst_sfa_ptr),
        m,
        aligned_m,
        total_k_sf_u32);
  }
  const dim3 sf_grid((m + 127u) >> 7, total_k_sf_u32, 1u);
  return launch_pdl(
      deepgemm_repack_sfa_sm100,
      sf_grid,
      128,
      stream,
      static_cast<const uint32_t*>(a_scales_ptr),
      static_cast<uint32_t*>(dst_sfa_ptr),
      m,
      aligned_m,
      total_k_sf_u32,
      1u);
}

int32_t fail(hlse_deepgemm_linear_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

enum class Use { kPlan, kLaunch };

// Selects `BLOCK_M` from Blackwell roofline wave + single-wave L2-reuse physics using only
// `kNumSMs` and `kBlockN = 128`:
// - Single-wave (`waves == 1`): all CTAs execute concurrently and share L2-resident weights, so
//   minimizing `waves * bm` maximizes active SMs and pipeline stages (`wq_kv -> BM=32`,
//   `wo_b -> BM=96`, `wo_a -> BM=144` at `M=288`).
// - Multi-wave (`waves > 1`): balances compute (`waves * bm`) against HBM weight traffic at the
//   256 FLOP/B = `kBlockN` MXFP8 ridge point (`ceil(total_blocks * kBlockN / kNumSMs)`), breaking
//   ties by fewest weight reads (`m_blocks`), then smallest `bm` (`wq_b -> BM=144` at `M=288`,
//   `BM=192` at `M=192`, `BM=96` at `M=96`; `lm_head -> BM=240` at `M=240`).
uint32_t select_block_m(uint32_t m, uint32_t n_blocks_total, bool is_normal) {
  static constexpr uint32_t kNormalBms[10] = {16u, 32u, 48u, 64u, 96u, 128u, 144u, 192u, 240u, 256u};
  static constexpr uint32_t kBatchedBms[8] = {32u, 48u, 64u, 96u, 128u, 144u, 192u, 256u};
  const uint32_t* bms = is_normal ? kNormalBms : kBatchedBms;
  const int count = is_normal ? 10 : 8;

  uint32_t best_bm = bms[0];
  uint64_t best_cost = UINT64_MAX;
  uint32_t best_m_blocks = UINT32_MAX;

  for (int i = 0; i < count; ++i) {
    const uint32_t bm = bms[i];
    const uint32_t m_blocks = (m + bm - 1u) / bm;
    const uint64_t total_blocks = static_cast<uint64_t>(m_blocks) * n_blocks_total;
    const uint64_t waves = (total_blocks + kNumSMs - 1u) / kNumSMs;
    const uint64_t comp = waves * bm;
    const uint64_t mem =
        (waves > 1u) ? ((total_blocks * kBlockN + kNumSMs - 1u) / kNumSMs) : 0u;
    const uint64_t cost = (comp > mem) ? comp : mem;
    if (cost < best_cost || (cost == best_cost && m_blocks < best_m_blocks)) {
      best_bm = bm;
      best_cost = cost;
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
  constexpr size_t kSmem =
      gemm_smem_bytes<BLOCK_M, kBlockN, kNumStages, true, true, cutlass::bfloat16_t>();
  static_assert(kSmem <= 228u * 1024u, "2SM Normal swap-AB SMEM exceeds sm_100a limit");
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
    const cudaError_t sf_err = launch_repack_sfa(
        call->a_scales_ptr,
        call->sfa_scratch_ptr,
        m,
        aligned_m,
        k_sf_u32,
        call->a_scale_layout,
        stream);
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
          m,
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

int32_t launch_normal_nonswap_128x256(
    LinearDeviceState& state,
    hlse_deepgemm_linear_call* call,
    uint32_t aligned_m,
    cudaStream_t stream) {
  constexpr size_t kSmem =
      gemm_smem_bytes<128u, 256u, 5u, false, false, cutlass::bfloat16_t>();
  auto* kernel = kNormalNonSwapKernel;

  const cudaError_t attr_err = ensure_smem(state, 10, kernel, kSmem);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n = static_cast<uint32_t>(call->n);
  const uint32_t k = static_cast<uint32_t>(call->k);
  const uint32_t k_sf_u32 = k >> 7;

  const void* sfa_ptr = call->a_scales_ptr;
  if (call->a_scale_layout != 2) {
    const cudaError_t sf_err = launch_repack_sfa(
        call->a_scales_ptr,
        call->sfa_scratch_ptr,
        m,
        aligned_m,
        k_sf_u32,
        call->a_scale_layout,
        stream);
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
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_b),
          call->b_codes_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          k,
          n,
          k,
          kBlockK,
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfa),
          sfa_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          m,
          k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          128u,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          call->b_scales_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          n,
          k_sf_u32,
          static_cast<uint64_t>(n) * 4u,
          256u,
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
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B);
  if (!ok) {
    return fail(call, "deepgemm_linear_sm100 ns: cuTensorMapEncodeTiled failed");
  }

  // `cta_group::2` with `kIsMulticastOnA = false` pairs consecutive 128-row M-blocks in each
  // 2-CTA cluster. Round scheduler `shape_m` up to a multiple of 256 while keeping exact `m` in
  // TMA descriptors (`tma_a`, `tma_sfa`, `tma_cd`) so rows `>= m` are hardware zero-filled on read
  // and predicated out on store.
  const uint32_t shape_m_sched = (m + 255u) & ~255u;
  const uint32_t num_m_blocks = shape_m_sched >> 7;
  const uint32_t num_n_blocks = n >> 8;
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
      shape_m_sched,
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
  constexpr size_t kSmem =
      gemm_smem_bytes<BLOCK_M, kBlockN, kNumStages, true, true, cutlass::float_e4m3_t>();
  static_assert(kSmem <= 228u * 1024u, "2SM Batched swap-AB SMEM exceeds sm_100a limit");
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

  // 1. Prepare MN-major `sfa` for rows `0 .. m` (rows `>= m` are zero-filled by `tma_sfa`).
  const void* sfa_ptr = call->a_scales_ptr;
  if (call->a_scale_layout != 2) {
    const cudaError_t sfa_err = launch_repack_sfa(
        call->a_scales_ptr,
        call->sfa_scratch_ptr,
        m,
        aligned_m,
        total_k_sf_u32,
        call->a_scale_layout,
        stream);
    if (sfa_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(sfa_err));
    }
    sfa_ptr = call->sfa_scratch_ptr;
  }

  // 2. Use load-time pre-packed `sfb` when `aux_ptr == nullptr`; otherwise pack on the fly.
  const void* sfb_ptr = call->b_scales_ptr;
  if (call->aux_ptr != nullptr) {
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
    sfb_ptr = call->aux_ptr;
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
          sfa_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          m,
          total_k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          kSFBlockM,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          sfb_ptr,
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

int32_t launch_batched8_quant_nonswap_128x256(
    LinearDeviceState& state,
    hlse_deepgemm_linear_call* call,
    uint32_t aligned_m,
    cudaStream_t stream) {
  constexpr uint32_t kGroups = 8u;
  constexpr size_t kSmem =
      gemm_smem_bytes<128u, 256u, 5u, false, false, cutlass::float_e4m3_t>();
  auto* kernel = kBatched8QuantNonSwapKernel;

  const cudaError_t attr_err = ensure_smem(state, 19, kernel, kSmem);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n_g = static_cast<uint32_t>(call->n);
  const uint32_t k_g = static_cast<uint32_t>(call->k);
  const uint32_t k_g_sf_u32 = k_g >> 7;
  const uint32_t total_k_sf_u32 = kGroups * k_g_sf_u32;

  const void* sfa_ptr = call->a_scales_ptr;
  if (call->a_scale_layout != 2) {
    const cudaError_t sfa_err = launch_repack_sfa(
        call->a_scales_ptr,
        call->sfa_scratch_ptr,
        m,
        aligned_m,
        total_k_sf_u32,
        call->a_scale_layout,
        stream);
    if (sfa_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(sfa_err));
    }
    sfa_ptr = call->sfa_scratch_ptr;
  }

  const void* sfb_ptr = call->b_scales_ptr;
  if (call->aux_ptr != nullptr) {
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
    sfb_ptr = call->aux_ptr;
  }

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
          128u,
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
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfa),
          sfa_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          m,
          total_k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          128u,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          sfb_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          n_g,
          total_k_sf_u32,
          static_cast<uint64_t>(n_g) * 4u,
          256u,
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
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B);
  if (!ok) {
    return fail(call, "deepgemm_linear_sm100 op=2 ns: cuTensorMapEncodeTiled failed");
  }

  const uint32_t shape_m_sched = (m + 255u) & ~255u;
  const uint32_t num_m_blocks = shape_m_sched >> 7;
  const uint32_t num_n_blocks = n_g >> 8;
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
      shape_m_sched,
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

int32_t launch_batched8_quant_1sm_nonswap_128x256(
    LinearDeviceState& state,
    hlse_deepgemm_linear_call* call,
    uint32_t aligned_m,
    cudaStream_t stream) {
  constexpr uint32_t kGroups = 8u;
  constexpr size_t kSmem =
      gemm_smem_bytes<128u, 256u, 3u, false, false, cutlass::float_e4m3_t, 1u>();
  static_assert(kSmem <= 228u * 1024u, "1SM Batched non-swap 128x256 SMEM exceeds sm_100a limit");
  auto* kernel = kBatched8Quant1SmNonSwapKernel;

  const cudaError_t attr_err = ensure_smem(state, 20, kernel, kSmem);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }

  const uint32_t m = static_cast<uint32_t>(call->m);
  const uint32_t n_g = static_cast<uint32_t>(call->n);
  const uint32_t k_g = static_cast<uint32_t>(call->k);
  const uint32_t k_g_sf_u32 = k_g >> 7;
  const uint32_t total_k_sf_u32 = kGroups * k_g_sf_u32;

  const void* sfa_ptr = call->a_scales_ptr;
  if (call->a_scale_layout != 2) {
    const cudaError_t sfa_err = launch_repack_sfa(
        call->a_scales_ptr,
        call->sfa_scratch_ptr,
        m,
        aligned_m,
        total_k_sf_u32,
        call->a_scale_layout,
        stream);
    if (sfa_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(sfa_err));
    }
    sfa_ptr = call->sfa_scratch_ptr;
  }

  const void* sfb_ptr = call->b_scales_ptr;
  if (call->aux_ptr != nullptr) {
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
    sfb_ptr = call->aux_ptr;
  }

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
          128u,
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
          256u,
          CU_TENSOR_MAP_SWIZZLE_128B) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfa),
          sfa_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          m,
          total_k_sf_u32,
          static_cast<uint64_t>(aligned_m) * 4u,
          128u,
          1u,
          CU_TENSOR_MAP_SWIZZLE_NONE) &&
      encode_tma_2d(
          reinterpret_cast<CUtensorMap*>(&tma_sfb),
          sfb_ptr,
          CU_TENSOR_MAP_DATA_TYPE_UINT32,
          n_g,
          total_k_sf_u32,
          static_cast<uint64_t>(n_g) * 4u,
          256u,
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
          128u,
          CU_TENSOR_MAP_SWIZZLE_128B);
  if (!ok) {
    return fail(call, "deepgemm_linear_sm100 op=2 1sm: cuTensorMapEncodeTiled failed");
  }

  const uint32_t num_m_blocks = (m + 127u) >> 7;
  const uint32_t num_n_blocks = n_g >> 8;
  const uint32_t num_blocks = num_m_blocks * num_n_blocks * kGroups;
  const uint32_t grid_x = (num_blocks < kNumSMs) ? num_blocks : kNumSMs;

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(grid_x, 1u, 1u);
  config.blockDim = dim3(256u, 1u, 1u);
  config.dynamicSmemBytes = kSmem;
  config.stream = stream;

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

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
    if (call->b_scales_ptr == nullptr || call->out_ptr == nullptr || call->groups <= 0) {
      return fail(call, "deepgemm_linear_sm100 op=0: invalid scale pointer or groups");
    }
    if constexpr (U == Use::kPlan) {
      return 0;
    }
    const uint32_t n = static_cast<uint32_t>(call->n);
    const uint32_t k_sf_u32 = static_cast<uint32_t>(call->k >> 7);
    const uint32_t groups = static_cast<uint32_t>(call->groups);
    if (groups == 1u) {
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
    const dim3 grid((n + 255u) / 256u, groups * k_sf_u32, 1u);
    const cudaError_t err = launch_pdl(
        deepgemm_pack_batched_sfb_sm100,
        grid,
        256,
        stream,
        static_cast<const uint32_t*>(call->b_scales_ptr),
        static_cast<uint32_t*>(call->out_ptr),
        n,
        k_sf_u32,
        groups);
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
  if (call->a_scale_layout != 2 && call->sfa_scratch_ptr == nullptr) {
    return fail(call, "deepgemm_linear_sm100: null sfa_scratch_ptr for non-MN-major a_scales");
  }
  if (call->op == 2 && (call->groups != 8 || call->out_scales_ptr == nullptr)) {
    return fail(call, "deepgemm_linear_sm100 op=2: requires groups==8 and out_scales_ptr");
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
  // Non-swapped 2SM (`cta_group::2`, `kIsMulticastOnA = false`) pairs consecutive 128-row M-blocks
  // in each 2-CTA cluster, so its scheduled M-block count rounds up to the next even integer
  // (`m_blocks_2sm`); rows `>= m` are zero-filled on read and predicated out on store by TMA.
  const bool even_128m = ((aligned_m >> 7) & 1u) == 0u;
  const uint32_t m_blocks_2sm = ((m + 255u) & ~255u) >> 7;

  if (call->op == 1) {
    const uint32_t bm = select_block_m(m, n / kBlockN, true);
    const uint64_t swap_blocks =
        static_cast<uint64_t>((m + bm - 1u) / bm) * static_cast<uint64_t>(n / kBlockN);
    const uint64_t swap_waves = (swap_blocks + kNumSMs - 1u) / kNumSMs;
    const uint64_t ns_blocks =
        static_cast<uint64_t>(m_blocks_2sm) * static_cast<uint64_t>(n >> 8);
    const uint64_t ns_waves = (ns_blocks + kNumSMs - 1u) / kNumSMs;
    // Prefer 2SM non-swapped 128x256 (non-transposed 128x64 TMA stores + early TMEM release) on
    // large even-128M batches (`m >= 256`) where it saturates SMs with no extra waves; decode
    // batches (`m < 256` or odd-128M such as `M=288`) use exact-divisor high-stage swap-AB
    // (`BM=32/11st`, `BM=96/9st`, `BM=144/8st`, `BM=192/7st`, `BM=240/6st`).
    if (even_128m && m >= 256u && ns_blocks >= kNumSMs && ns_waves <= swap_waves) {
      return launch_normal_nonswap_128x256(state, call, aligned_m, stream);
    }
    switch (bm) {
      case 16u:
        return launch_normal_bm<16u, 12u>(state, 0, call, aligned_m, stream);
      case 32u:
        return launch_normal_bm<32u, 11u>(state, 1, call, aligned_m, stream);
      case 48u:
        return launch_normal_bm<48u, 10u>(state, 2, call, aligned_m, stream);
      case 64u:
        return launch_normal_bm<64u, 10u>(state, 3, call, aligned_m, stream);
      case 96u:
        return launch_normal_bm<96u, 9u>(state, 4, call, aligned_m, stream);
      case 128u:
        return launch_normal_bm<128u, 8u>(state, 5, call, aligned_m, stream);
      case 144u:
        return launch_normal_bm<144u, 8u>(state, 6, call, aligned_m, stream);
      case 192u:
        return launch_normal_bm<192u, 7u>(state, 7, call, aligned_m, stream);
      case 240u:
        return launch_normal_bm<240u, 6u>(state, 8, call, aligned_m, stream);
      default:
        return launch_normal_bm<256u, 6u>(state, 9, call, aligned_m, stream);
    }
  }

  const uint32_t bm = select_block_m(m, (n / kBlockN) * 8u, false);
  const uint64_t swap_blocks =
      static_cast<uint64_t>((m + bm - 1u) / bm) * static_cast<uint64_t>((n / kBlockN) * 8u);
  const uint64_t swap_waves = (swap_blocks + kNumSMs - 1u) / kNumSMs;
  const uint64_t ns256_blocks =
      static_cast<uint64_t>(m_blocks_2sm) * static_cast<uint64_t>((n >> 8) * 8u);
  const uint64_t ns256_waves = (ns256_blocks + kNumSMs - 1u) / kNumSMs;
  if (even_128m && m >= 512u && ns256_blocks >= kNumSMs && ns256_waves <= swap_waves) {
    return launch_batched8_quant_nonswap_128x256(state, call, aligned_m, stream);
  }
  const uint64_t ns1sm_blocks =
      static_cast<uint64_t>(aligned_m >> 7) * static_cast<uint64_t>((n >> 8) * 8u);
  const uint64_t ns1sm_waves = (ns1sm_blocks + kNumSMs - 1u) / kNumSMs;
  if (ns1sm_waves < swap_waves && ns1sm_blocks >= (kNumSMs / 2u)) {
    return launch_batched8_quant_1sm_nonswap_128x256(state, call, aligned_m, stream);
  }
  switch (bm) {
    case 32u:
      return launch_batched8_quant_bm<32u, 11u>(state, 11, call, aligned_m, stream);
    case 48u:
      return launch_batched8_quant_bm<48u, 11u>(state, 12, call, aligned_m, stream);
    case 64u:
      return launch_batched8_quant_bm<64u, 10u>(state, 13, call, aligned_m, stream);
    case 96u:
      return launch_batched8_quant_bm<96u, 9u>(state, 14, call, aligned_m, stream);
    case 128u:
      return launch_batched8_quant_bm<128u, 8u>(state, 15, call, aligned_m, stream);
    case 144u:
      return launch_batched8_quant_bm<144u, 8u>(state, 16, call, aligned_m, stream);
    case 192u:
      return launch_batched8_quant_bm<192u, 7u>(state, 17, call, aligned_m, stream);
    default:
      return launch_batched8_quant_bm<256u, 6u>(state, 18, call, aligned_m, stream);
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
