// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a DeepGEMM MegaMoE wrapper for DeepSeek-V4.1 DEP (`Axis::Experts`):
// - Fuses pre-dispatch staging (`x_codes`, `x_scales`, `ids`, `weights`, UTCCP-swizzled
//   `shared_l1_sf`, and `live_ptr` padding-row masking) with DeepGEMM's 2SM (`cta_group::2`)
//   persistent `sm100_fp8_fp4_mega_moe_impl` (routed FP8xFP4 + in-kernel FP8xFP8 shared expert
//   during dispatch RTT + per-K-block L1->L2 overlap + TMA/NVLink combine).
// - Operates directly on EvoServe's `Axis::Experts` `SymmetricHeap` (`sym_unicast` / `sym_peers`
//   with `offsets[r] = (r - rank) * region_bytes`) and supports zero-restart live hot-update.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef DG_HOST_ASSERT
#define DG_HOST_ASSERT(cond) assert(cond)
#endif

// CUDA 13 `nvcc -arch=sm_100a` emits an extra portable `compute_100` PTX pass where
// `__CUDA_ARCH__ == 1000` is defined without `__CUDA_ARCH_FEAT_SM100_ALL`. DeepGEMM's
// `sm100_fp8_fp4_mega_moe.cuh` guards its `tcgen05` / `stmatrix.b8` body only on
// `__CUDA_ARCH__ >= 1000`, so restrict instantiation of the device body to `sm_100a`/`sm_100f`
// (or host compilation) by masking `__CUDA_ARCH__` during the portable `compute_100` pass.
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM100_ALL)
#pragma push_macro("__CUDA_ARCH__")
#undef __CUDA_ARCH__
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>
#pragma pop_macro("__CUDA_ARCH__")
#else
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>
#endif

#include "device_state.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#ifndef DG_MEGA_MAX_TOKENS
#define DG_MEGA_MAX_TOKENS 8192
#endif
#ifndef DG_MEGA_HIDDEN
#define DG_MEGA_HIDDEN 5120
#endif
#ifndef DG_MEGA_INTER
#define DG_MEGA_INTER 2304
#endif
#ifndef DG_MEGA_EXPERTS
#define DG_MEGA_EXPERTS 384
#endif
#ifndef DG_MEGA_SHARED
#define DG_MEGA_SHARED 1
#endif
#ifndef DG_MEGA_TOP
#define DG_MEGA_TOP 6
#endif
#ifndef DG_MEGA_RANKS
#define DG_MEGA_RANKS 4
#endif
#ifndef DG_MEGA_SMS
#define DG_MEGA_SMS 144
#endif
#ifndef DG_MEGA_BLOCK_M
#define DG_MEGA_BLOCK_M 128
#endif
#ifndef DG_MEGA_NUM_STAGES
#define DG_MEGA_NUM_STAGES 7
#endif
#ifndef DG_MEGA_RING_TOKENS
#define DG_MEGA_RING_TOKENS 22656
#endif
#ifndef DG_MEGA_SF_RING_TOKENS
#define DG_MEGA_SF_RING_TOKENS 45312
#endif
#ifndef DG_MEGA_FP8_COMBINE
#define DG_MEGA_FP8_COMBINE 0
#endif

static constexpr uint32_t kStagedActsBit = 1u;
static constexpr uint32_t kStagedTopkBit = 2u;

typedef struct hlse_mega_moe_call {
  const void* x_codes_ptr;            // *u8   [tokens, hidden] FP8 (optional when staged_flags & 1)
  const void* x_scales_ptr;           // *u8   [tokens, hidden / 32] E8M0 (optional when staged_flags & 1)
  const void* ids_ptr;                // *u32  [tokens, top] (optional when staged_flags & 2)
  const void* weights_ptr;            // *fp32 [tokens, top] (optional when staged_flags & 2)
  const void* live_ptr;               // *u32  optional [1] live token count
  const void* l1_weights_ptr;         // *u8   [held, 2 * inter, hidden / 2] FP4 interleaved(8)
  const void* l1_scales_ptr;          // *u8   [held, hidden / 128, 2 * inter] u32 UTCCP
  const void* l2_weights_ptr;         // *u8   [held, hidden, inter / 2] FP4
  const void* l2_scales_ptr;          // *u8   [held, inter / 128, hidden] u32 UTCCP
  const void* shared_l1_weights_ptr;  // *u8   [2 * inter, hidden] FP8 interleaved(8)
  const void* shared_l1_scales_ptr;   // *u8   [hidden / 128, 2 * inter] u32 UTCCP
  const void* shared_l2_weights_ptr;  // *u8   [hidden, inter] FP8
  const void* shared_l2_scales_ptr;   // *u8   [inter / 128, hidden] u32 UTCCP
  void* out_ptr;                      // *bf16 [tokens, hidden]
  void* sym_unicast;                  // *u8   this rank's symmetric region
  void* sym_peers;                    // *u8   ranks * region_bytes side-by-side
  void* sym_local;                    // *u8   unused (DeepGEMM keeps workspace in sym_unicast)
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t tokens;
  int64_t rank;
  int64_t staged_flags;
  char error[512];
} hlse_mega_moe_call;

static_assert(offsetof(hlse_mega_moe_call, error) == 176,
              "hlse_mega_moe_call::error offset must match mega_moe_sm100_build.py");
static_assert(sizeof(hlse_mega_moe_call) == 688,
              "hlse_mega_moe_call size must match mega_moe_sm100_build.py");

namespace {

using namespace deep_gemm;

static constexpr uint32_t kMaxTokens = static_cast<uint32_t>(DG_MEGA_MAX_TOKENS);
static constexpr uint32_t kHidden = static_cast<uint32_t>(DG_MEGA_HIDDEN);
static constexpr uint32_t kInter = static_cast<uint32_t>(DG_MEGA_INTER);
static constexpr uint32_t kExperts = static_cast<uint32_t>(DG_MEGA_EXPERTS);
static constexpr uint32_t kShared = static_cast<uint32_t>(DG_MEGA_SHARED);
static constexpr uint32_t kTop = static_cast<uint32_t>(DG_MEGA_TOP);
static constexpr uint32_t kRanks = static_cast<uint32_t>(DG_MEGA_RANKS);
static constexpr uint32_t kHeld = kExperts / kRanks;
static constexpr uint32_t kNumSMs = static_cast<uint32_t>(DG_MEGA_SMS);
static constexpr uint32_t kRingTokens = static_cast<uint32_t>(DG_MEGA_RING_TOKENS);
static constexpr uint32_t kSFRingTokens = static_cast<uint32_t>(DG_MEGA_SF_RING_TOKENS);
static constexpr bool kUseFp8Combine = (DG_MEGA_FP8_COMBINE != 0);

static constexpr uint32_t kBlockM = static_cast<uint32_t>(DG_MEGA_BLOCK_M);
static constexpr uint32_t kBlockN = 128;
static constexpr uint32_t kBlockK = 128;
static constexpr uint32_t kStoreBlockM = 32;
static constexpr uint32_t kSFBlockM = ((kBlockM + 127u) / 128u) * 128u;
static constexpr uint32_t kSFBlockN = 128;
static constexpr uint32_t kNumStages = static_cast<uint32_t>(DG_MEGA_NUM_STAGES);
static constexpr uint32_t kNumBytesPerPull = (kHidden % 5120u == 0u) ? 5120u : 2560u;
static constexpr uint32_t kNumDispatchThreads = 128;
static constexpr uint32_t kNumNonEpilogueThreads = 128;
static constexpr uint32_t kNumEpilogueThreads = 256;
static constexpr uint32_t kNumMegaThreads =
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
static constexpr uint32_t kSharedSFTokens = layout::get_num_max_shared_sf_tokens(kMaxTokens);

// Exact SharedStorage footprint matching `sm100_fp8_fp4_mega_moe_impl` template parameters
// (mirrors its `alignas(1024) struct SharedStorage` field layout).
struct MegaSmemMirror {
  alignas(1024) uint32_t expert_token_count[kExperts];
  alignas(1024) uint8_t dispatch_send_buffer[kNumDispatchThreads / 32u][kNumBytesPerPull];
  union {
    alignas(1024) uint8_t l1[2][2][kStoreBlockM * (kBlockN / 2u)];
    alignas(1024) nv_bfloat16 l2[2][kStoreBlockM * kBlockN];
  } smem_d;
  alignas(1024) uint8_t smem_a[kNumStages][(kBlockM / 2u) * kBlockK];
  alignas(1024) uint8_t smem_b[kNumStages][kBlockN * kBlockK];
  uint32_t smem_sfa[kNumStages][kSFBlockM];
  uint32_t smem_sfb[kNumStages][kSFBlockN];
  float2 amax_reduction[kNumEpilogueThreads / 32u][kStoreBlockM / 2u];
  sched::TaskInfo<(kShared > 0)> task_infos[2];
  cutlass::arch::ClusterTransactionBarrier dispatch_barriers[kNumDispatchThreads / 32u];
  cutlass::arch::ClusterTransactionBarrier full_barriers[kNumStages];
  cutlass::arch::ClusterTransactionBarrier empty_barriers[kNumStages];
  cutlass::arch::ClusterTransactionBarrier tmem_full_barriers[2];
  cutlass::arch::ClusterTransactionBarrier tmem_empty_barriers[2];
  cutlass::arch::ClusterTransactionBarrier combine_barriers[(kNumEpilogueThreads / 32u) * 2u];
  cutlass::arch::ClusterTransactionBarrier task_info_full_barriers[2];
  cutlass::arch::ClusterTransactionBarrier task_info_empty_barriers[2];
  uint32_t tmem_ptr_in_smem;
  float nvfp4_sf_inv_lut[1];
};
static constexpr size_t kMegaSmemBytes = sizeof(MegaSmemMirror);
static_assert(kMegaSmemBytes <= 227u * 1024u,
              "MegaMoE SharedStorage exceeds SM100 dynamic shared memory limit");

// Stage EvoServe's pre-quantized `(x_codes, x_scales, ids, weights)` into DeepGEMM's symmetric
// input slots (`input_token_buffer`, `input_sf_buffer`, `input_topk_idx_buffer`,
// `input_topk_weights_buffer`, and UTCCP-swizzled `shared_l1_sf_buffer`). Rows `>= live_tokens`
// get `topk_idx = -1, topk_weights = 0.0f` and zeroed `x_codes` so CUDA-graph padded rows emit
// zero routed traffic and clean zeros on shared-expert combine.
// Use 128 threads (`__launch_bounds__(128, 8)`) so up to 1184 tokens fit in one resident wave on
// 148-SM GB200 while issuing coalesced 16 B vector loads/stores.
extern "C" __global__ void __launch_bounds__(128, 8) mega_moe_stage_inputs_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const uint32_t* __restrict__ live_ptr,
    uint8_t* __restrict__ dst_x,
    uint8_t* __restrict__ dst_x_sf,
    int64_t* __restrict__ dst_topk_idx,
    float* __restrict__ dst_topk_weights,
    uint8_t* __restrict__ dst_shared_l1_sf,
    uint32_t tokens) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("griddepcontrol.wait;" : : : "memory");
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (bid >= tokens) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  uint32_t live = tokens;
  if (live_ptr != nullptr) {
    uint32_t raw_live = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(raw_live) : "l"(live_ptr) : "memory");
    if (raw_live < live) {
      live = raw_live;
    }
  }
  const bool is_live = (bid < live);

  // 1. Copy FP8 codes `[tokens, kHidden]` (16 B vectors) or zero padding rows.
  constexpr uint32_t kHiddenU4 = kHidden >> 4;
  uint4* const out_c4 = reinterpret_cast<uint4*>(dst_x + static_cast<size_t>(bid) * kHidden);
  if (is_live) {
    const uint4* const in_c4 =
        reinterpret_cast<const uint4*>(x_codes + static_cast<size_t>(bid) * kHidden);
    for (uint32_t i = tid; i < kHiddenU4; i += blockDim.x) {
      uint4 v;
      asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(in_c4 + i)
                   : "memory");
      out_c4[i] = v;
    }
  } else {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t i = tid; i < kHiddenU4; i += blockDim.x) {
      out_c4[i] = zero4;
    }
  }

  // 2. Copy row-major UE8M0 scales `[tokens, kHidden / 32]` (as `uint32_t` = 4 groups/thread) and
  //    write MN-major UTCCP-swizzled `shared_l1_sf` (`[kHidden / 128, kSharedSFTokens]` u32).
  constexpr uint32_t kSfU32 = kHidden >> 7;
  if (tid < kSfU32) {
    uint32_t s4 = 0x7F7F7F7Fu;
    if (is_live) {
      const uint32_t* const in_s4 =
          reinterpret_cast<const uint32_t*>(x_scales + static_cast<size_t>(bid) * (kHidden >> 5));
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(s4) : "l"(in_s4 + tid) : "memory");
    }
    reinterpret_cast<uint32_t*>(dst_x_sf + static_cast<size_t>(bid) * (kHidden >> 5))[tid] = s4;
    if constexpr (kShared > 0) {
      const uint32_t blk = bid / kBlockM;
      const uint32_t m = bid - blk * kBlockM;
      const uint32_t shared_row =
          blk * kSFBlockM + (m & ~127u) + (m & 31u) * 4u + ((m >> 5) & 3u);
      reinterpret_cast<uint32_t*>(dst_shared_l1_sf)[static_cast<size_t>(tid) * kSharedSFTokens +
                                                    shared_row] = s4;
    }
  }

  // 3. Copy `(ids -> i64, weights -> f32)`, masking padded rows to `(-1, 0.0f)` unless topk was
  //    already written directly into `sym_unicast` (`ids == nullptr`).
  if (tid < kTop && ids != nullptr && weights != nullptr) {
    const size_t off = static_cast<size_t>(bid) * kTop + tid;
    if (is_live) {
      uint32_t eid = 0u;
      float w = 0.0f;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(eid) : "l"(ids + off) : "memory");
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(w) : "l"(weights + off) : "memory");
      dst_topk_idx[off] = static_cast<int64_t>(eid);
      dst_topk_weights[off] = w;
    } else {
      dst_topk_idx[off] = -1;
      dst_topk_weights[off] = 0.0f;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)x_codes;
  (void)x_scales;
  (void)ids;
  (void)weights;
  (void)live_ptr;
  (void)dst_x;
  (void)dst_x_sf;
  (void)dst_topk_idx;
  (void)dst_topk_weights;
  (void)dst_shared_l1_sf;
  (void)tokens;
  __trap();
#endif
}

// Lightweight top-k-only staging kernel used when the preceding RMSNorm+Quant already wrote
// `(input_token_buffer, input_sf_buffer, shared_l1_sf_buffer)` directly into `sym_unicast`
// (`staged_flags == kStagedActsBit`). Converts `(ids: u32 -> i64, weights: f32)` and masks rows
// `>= live_tokens` to `(-1, 0.0f)`.
extern "C" __global__ void __launch_bounds__(256, 4) mega_moe_stage_topk_kernel(
    const uint32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const uint32_t* __restrict__ live_ptr,
    int64_t* __restrict__ dst_topk_idx,
    float* __restrict__ dst_topk_weights,
    uint32_t tokens) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("griddepcontrol.wait;" : : : "memory");
  uint32_t live = tokens;
  if (live_ptr != nullptr) {
    uint32_t raw_live = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(raw_live) : "l"(live_ptr) : "memory");
    if (raw_live < live) {
      live = raw_live;
    }
  }
  const uint32_t total = tokens * kTop;
  const uint32_t live_elems = live * kTop;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total) {
    if (idx < live_elems) {
      uint32_t eid = 0u;
      float w = 0.0f;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(eid) : "l"(ids + idx) : "memory");
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(w) : "l"(weights + idx) : "memory");
      dst_topk_idx[idx] = static_cast<int64_t>(eid);
      dst_topk_weights[idx] = w;
    } else {
      dst_topk_idx[idx] = -1;
      dst_topk_weights[idx] = 0.0f;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)ids;
  (void)weights;
  (void)live_ptr;
  (void)dst_topk_idx;
  (void)dst_topk_weights;
  (void)tokens;
  __trap();
#endif
}

int32_t fail(hlse_mega_moe_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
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

constexpr auto kMegaKernel = &sm100_fp8_fp4_mega_moe_impl<
    kMaxTokens,
    kHidden,
    kInter,
    kExperts,
    kShared,
    kTop,
    kBlockM,
    kBlockN,
    kBlockK,
    kStoreBlockM,
    kSFBlockM,
    kSFBlockN,
    MmaKind::MXFP8FP4,
    kRingTokens,
    kSFRingTokens,
    kNumStages,
    kNumBytesPerPull,
    kNumDispatchThreads,
    kNumNonEpilogueThreads,
    kNumEpilogueThreads,
    kNumSMs,
    kRanks,
    10.0f,  // DeepSeek-V4.1 SwiGLU activation clamp
    0.0f,   // Standard SwiGLU (not OAI)
    false,  // Not SiTU
    true,   // Fast math
    false,  // No per-token outer x scales
    false,  // No L1 alphas
    false,  // No L2 alphas
    false,  // No L2 act scales
    kUseFp8Combine,
    cutlass::detail::float_e2m1_unpacksmem_t>;

enum class Use { kPlan, kLaunch };

template <Use U>
int32_t use_mega_moe(hlse_mega_moe_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  if (call->rank < 0 || static_cast<uint32_t>(call->rank) >= kRanks) {
    return fail(call, "mega_moe_sm100: invalid rank");
  }
  if (call->tokens < 0 || static_cast<uint32_t>(call->tokens) > kMaxTokens) {
    return fail(call, "mega_moe_sm100: tokens exceed compiled max_tokens");
  }
  if (call->sym_unicast == nullptr || call->sym_peers == nullptr ||
      call->l1_weights_ptr == nullptr || call->l1_scales_ptr == nullptr ||
      call->l2_weights_ptr == nullptr || call->l2_scales_ptr == nullptr) {
    return fail(call, "mega_moe_sm100: null weight or symmetric pointer");
  }
  if constexpr (kShared > 0) {
    if (call->shared_l1_weights_ptr == nullptr || call->shared_l1_scales_ptr == nullptr ||
        call->shared_l2_weights_ptr == nullptr || call->shared_l2_scales_ptr == nullptr) {
      return fail(call, "mega_moe_sm100: null shared expert pointer");
    }
  }
  const uint32_t staged_flags = static_cast<uint32_t>(call->staged_flags);
  const bool acts_staged = (staged_flags & kStagedActsBit) != 0u;
  const bool topk_staged = (staged_flags & kStagedTopkBit) != 0u;
  if (call->tokens > 0) {
    if (call->out_ptr == nullptr) {
      return fail(call, "mega_moe_sm100: null out_ptr");
    }
    if (!acts_staged && (call->x_codes_ptr == nullptr || call->x_scales_ptr == nullptr)) {
      return fail(call, "mega_moe_sm100: null activation pointer when acts are not pre-staged");
    }
    if (!topk_staged && (call->ids_ptr == nullptr || call->weights_ptr == nullptr)) {
      return fail(call, "mega_moe_sm100: null route pointer when topk is not pre-staged");
    }
  }

  // Construct DeepGEMM SymBuffer and MegaMoEBuffer from the same rank base VA
  // (`sym_peers + rank * region_bytes`).
  const int64_t peers_base = reinterpret_cast<int64_t>(call->sym_peers);
  const int64_t self_base = peers_base + call->rank * call->region_bytes;
  const layout::MegaMoEBuffer buf(
      reinterpret_cast<void*>(self_base),
      kHidden,
      kInter,
      kRanks,
      kExperts,
      kMaxTokens,
      kTop,
      kRingTokens,
      kSFRingTokens,
      MmaKind::MXFP8FP4,
      kShared,
      kUseFp8Combine);
  if (call->region_bytes < buf.get_num_bytes()) {
    std::snprintf(
        call->error,
        sizeof(call->error),
        "mega_moe_sm100: symmetric region (%lld B) < required (%lld B)",
        static_cast<long long>(call->region_bytes),
        static_cast<long long>(buf.get_num_bytes()));
    return 1;
  }

  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail(call, "mega_moe_sm100: cannot read CUDA device");
  }

  static hlse_device::KernelSmemCache<1> smem_cache;
  const cudaError_t attr_err =
      smem_cache.ensure(device, 0, kMegaKernel, kMegaSmemBytes, /*max_shared=*/true);
  if (attr_err != cudaSuccess) {
    return fail(call, cudaGetErrorString(attr_err));
  }
  if constexpr (U == Use::kPlan) {
    return 0;
  }

  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);

  // 1. Stage local pre-quantized MXFP8 activations, topk routes, and UTCCP shared_l1_sf unless
  //    already written directly into `sym_unicast` by preceding norm/quant and router kernels.
  const uint32_t tokens = static_cast<uint32_t>(call->tokens);
  if (tokens > 0u && !(acts_staged && topk_staged)) {
    cudaLaunchAttribute stage_attr = {};
    stage_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    stage_attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t stage_cfg = {};
    stage_cfg.stream = stream;
    stage_cfg.attrs = &stage_attr;
    stage_cfg.numAttrs = 1;
    cudaError_t stage_err = cudaSuccess;
    if (acts_staged) {
      const uint32_t total = tokens * kTop;
      const uint32_t blocks = (total + 255u) / 256u;
      stage_cfg.gridDim = dim3(blocks, 1u, 1u);
      stage_cfg.blockDim = dim3(256u, 1u, 1u);
      stage_err = cudaLaunchKernelEx(
          &stage_cfg,
          mega_moe_stage_topk_kernel,
          static_cast<const uint32_t*>(call->ids_ptr),
          static_cast<const float*>(call->weights_ptr),
          static_cast<const uint32_t*>(call->live_ptr),
          buf.input_topk_idx_buffer.get_base_ptr<int64_t>(),
          buf.input_topk_weights_buffer.get_base_ptr<float>(),
          tokens);
    } else {
      stage_cfg.gridDim = dim3(tokens, 1u, 1u);
      stage_cfg.blockDim = dim3(128u, 1u, 1u);
      stage_err = cudaLaunchKernelEx(
          &stage_cfg,
          mega_moe_stage_inputs_kernel,
          static_cast<const uint8_t*>(call->x_codes_ptr),
          static_cast<const uint8_t*>(call->x_scales_ptr),
          static_cast<const uint32_t*>(call->ids_ptr),
          static_cast<const float*>(call->weights_ptr),
          static_cast<const uint32_t*>(call->live_ptr),
          buf.input_token_buffer.get_base_ptr<uint8_t>(),
          buf.input_sf_buffer.get_base_ptr<uint8_t>(),
          buf.input_topk_idx_buffer.get_base_ptr<int64_t>(),
          buf.input_topk_weights_buffer.get_base_ptr<float>(),
          buf.shared_l1_sf_buffer.get_base_ptr<uint8_t>(),
          tokens);
    }
    if (stage_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(stage_err));
    }
  }

  // 2. Populate DeepGEMM SymBuffer peer offsets over EvoServe's contiguous `sym_peers`.
  layout::SymBuffer<kRanks> sym_buf{};
  sym_buf.base = self_base;
  sym_buf.rank_idx = static_cast<uint32_t>(call->rank);
  for (uint32_t r = 0; r < kRanks; ++r) {
    sym_buf.offsets[r] = (static_cast<int64_t>(r) - call->rank) * call->region_bytes;
  }

  // 3. Encode all 18 2D TMA descriptors matching `sm100_fp8_fp4_mega_moe_impl`.
  cute::TmaDescriptor tm_l1_a{}, tm_l1_sfa{}, tm_l1_w{}, tm_l1_sfb{}, tm_l1_out{};
  cute::TmaDescriptor tm_l2_a{}, tm_l2_sfa{}, tm_l2_w{}, tm_l2_sfb{};
  cute::TmaDescriptor tm_sh_l1_a{}, tm_sh_l1_sfa{}, tm_sh_l1_w{}, tm_sh_l1_sfb{}, tm_sh_l1_out{};
  cute::TmaDescriptor tm_sh_l2_a{}, tm_sh_l2_sfa{}, tm_sh_l2_w{}, tm_sh_l2_sfb{};

  constexpr uint32_t kLoadBlockM = kBlockM / 2u;  // 64 rows per CTA (2SM multicast split)
  constexpr uint32_t kL1OutNBytes = kBlockN / 2u; // 64 FP8 bytes post-SwiGLU
  constexpr uint32_t kHiddenSfK = kHidden / 128u;
  constexpr uint32_t kInterSfK = kInter / 128u;

  bool tma_ok = true;
  // Routed L1 acts & SF
  tma_ok &= encode_tma_2d(
      &tm_l1_a, buf.l1_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
      kHidden, kRingTokens, kHidden, kBlockK, kLoadBlockM, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_l1_sfa, buf.l1_sf_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32,
      kSFRingTokens, kHiddenSfK, static_cast<uint64_t>(kSFRingTokens) * 4u,
      kSFBlockM, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
  // Routed L1 weights (FP4 unpacked in SMEM) & UTCCP SF `[held, kHidden/128, 2*kInter]` u32
  tma_ok &= encode_tma_2d(
      &tm_l1_w, call->l1_weights_ptr, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      kHidden, static_cast<uint64_t>(kHeld) * (2u * kInter), kHidden >> 1,
      kBlockK, kBlockN, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_l1_sfb, call->l1_scales_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32,
      2u * kInter, static_cast<uint64_t>(kHeld) * kHiddenSfK, static_cast<uint64_t>(2u * kInter) * 4u,
      kSFBlockN, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
  // Routed L1 output store (64B swizzle, box `{64, 32}`)
  tma_ok &= encode_tma_2d(
      &tm_l1_out, buf.l2_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
      kInter, kRingTokens, kInter, kL1OutNBytes, kStoreBlockM, CU_TENSOR_MAP_SWIZZLE_64B);

  // Routed L2 acts & SF
  tma_ok &= encode_tma_2d(
      &tm_l2_a, buf.l2_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
      kInter, kRingTokens, kInter, kBlockK, kLoadBlockM, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_l2_sfa, buf.l2_sf_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32,
      kSFRingTokens, kInterSfK, static_cast<uint64_t>(kSFRingTokens) * 4u,
      kSFBlockM, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
  // Routed L2 weights (FP4 unpacked in SMEM) & UTCCP SF `[held, kInter/128, kHidden]` u32
  tma_ok &= encode_tma_2d(
      &tm_l2_w, call->l2_weights_ptr, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
      kInter, static_cast<uint64_t>(kHeld) * kHidden, kInter >> 1,
      kBlockK, kBlockN, CU_TENSOR_MAP_SWIZZLE_128B);
  tma_ok &= encode_tma_2d(
      &tm_l2_sfb, call->l2_scales_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32,
      kHidden, static_cast<uint64_t>(kHeld) * kInterSfK, static_cast<uint64_t>(kHidden) * 4u,
      kSFBlockN, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);

  if constexpr (kShared > 0) {
    constexpr uint32_t kShInter = kInter * kShared;
    constexpr uint32_t kShInterSfK = kShInter / 128u;
    tma_ok &= encode_tma_2d(
        &tm_sh_l1_a, buf.shared_l1_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kHidden, kMaxTokens, kHidden, kBlockK, kLoadBlockM, CU_TENSOR_MAP_SWIZZLE_128B);
    tma_ok &= encode_tma_2d(
        &tm_sh_l1_sfa, buf.shared_l1_sf_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32,
        kSharedSFTokens, kHiddenSfK, static_cast<uint64_t>(kSharedSFTokens) * 4u,
        kSFBlockM, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
    tma_ok &= encode_tma_2d(
        &tm_sh_l1_w, call->shared_l1_weights_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kHidden, 2u * kShInter, kHidden, kBlockK, kBlockN, CU_TENSOR_MAP_SWIZZLE_128B);
    tma_ok &= encode_tma_2d(
        &tm_sh_l1_sfb, call->shared_l1_scales_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        2u * kShInter, kHiddenSfK, static_cast<uint64_t>(2u * kShInter) * 4u,
        kSFBlockN, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
    tma_ok &= encode_tma_2d(
        &tm_sh_l1_out, buf.shared_l2_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kShInter, kMaxTokens, kShInter, kL1OutNBytes, kStoreBlockM, CU_TENSOR_MAP_SWIZZLE_64B);

    tma_ok &= encode_tma_2d(
        &tm_sh_l2_a, buf.shared_l2_token_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kShInter, kMaxTokens, kShInter, kBlockK, kLoadBlockM, CU_TENSOR_MAP_SWIZZLE_128B);
    tma_ok &= encode_tma_2d(
        &tm_sh_l2_sfa, buf.shared_l2_sf_buffer.get_base_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32,
        kSharedSFTokens, kShInterSfK, static_cast<uint64_t>(kSharedSFTokens) * 4u,
        kSFBlockM, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
    tma_ok &= encode_tma_2d(
        &tm_sh_l2_w, call->shared_l2_weights_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kShInter, kHidden, kShInter, kBlockK, kBlockN, CU_TENSOR_MAP_SWIZZLE_128B);
    tma_ok &= encode_tma_2d(
        &tm_sh_l2_sfb, call->shared_l2_scales_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        kHidden, kShInterSfK, static_cast<uint64_t>(kHidden) * 4u,
        kSFBlockN, 1u, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  if (!tma_ok) {
    return fail(call, "mega_moe_sm100: cuTensorMapEncodeTiled failed");
  }

  // 4. Launch DeepGEMM persistent 2SM MegaMoE (`kNumSMs` CTAs, `clusterDim = (2, 1, 1)`).
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kNumSMs, 1u, 1u);
  config.blockDim = dim3(kNumMegaThreads, 1u, 1u);
  config.dynamicSmemBytes = kMegaSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attrs[3] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = 2u;
  attrs[0].val.clusterDim.y = 1u;
  attrs[0].val.clusterDim.z = 1u;
  attrs[1].id = cudaLaunchAttributeCooperative;
  attrs[1].val.cooperative = 1;
  attrs[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[2].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 3;

  const cudaError_t err = cudaLaunchKernelEx(
      &config,
      kMegaKernel,
      call->out_ptr,
      static_cast<int*>(nullptr),
      static_cast<const float*>(nullptr),
      static_cast<const float*>(nullptr),
      static_cast<const float*>(nullptr),
      static_cast<const float*>(nullptr),
      tokens,
      sym_buf,
      tm_l1_a,
      tm_l1_sfa,
      tm_l1_w,
      tm_l1_sfb,
      tm_l1_out,
      tm_l2_a,
      tm_l2_sfa,
      tm_l2_w,
      tm_l2_sfb,
      tm_sh_l1_a,
      tm_sh_l1_sfa,
      tm_sh_l1_w,
      tm_sh_l1_sfb,
      tm_sh_l1_out,
      tm_sh_l2_a,
      tm_sh_l2_sfa,
      tm_sh_l2_w,
      tm_sh_l2_sfb);
  return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_mega_moe_call* call, void* raw_stream) {
  return use_mega_moe<Use::kLaunch>(call, raw_stream);
}

extern "C" int32_t hlse_plan(
    const hlse_mega_moe_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  return use_mega_moe<Use::kPlan>(const_cast<hlse_mega_moe_call*>(call), raw_stream);
}
