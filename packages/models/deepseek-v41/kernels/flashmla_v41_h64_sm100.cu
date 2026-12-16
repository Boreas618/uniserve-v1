// SPDX-License-Identifier: Apache-2.0
//
// Direct port of FlashMLA SM100 `v41fp4_h64_decode_nonorm` / `v41_h64_decode_nonorm`
// (`tcgen05.mma.ws` dual-rail + CLC persistent + adaptive MMA issue + 184/128/72/128 4-WG
// warp specialization + fused Q-RoPE + fused O inv-RoPE & MXFP8 quant) for HLSE DeepSeek-V4.1
// unsharded 64-head MQA (`H_Q = 64, D_QK = D_VO = 512, CLUSTER_SIZE = 1`).
//
// Adaptations to HLSE's 16-plane paged KV context & 0-ULP weight permutation (`d7ac514036`):
// 1. Warp 10 resolves HLSE paged window (`win_plane`, 528 B MXFP8) and sparse compressed
//    (`src_plane`, 288 B NVFP4) byte offsets directly from `tables_ptr` + `list_ptr`.
// 2. Warp 11 gathers raw 528 B / 288 B rows into `smem.kv_slots` using 32-thread coalesced
//    `cp.async.cg.shared.global.L2::256B` (with hardware zero-fill on invalid slots), leaving
//    FlashMLA's `DequantRows` (WG1), adaptive dual-rail UMMA + CLC (WG2), and Softmax (WG3)
//    unchanged.
// 3. WG0 reads Q in HLSE's 0-ULP 32-row interleaved layout `[16_blk32, 64_h, 32_bf16]` with
//    zero-stack FP64-reduced YaRN `dsv41_sincosf`, and stores `out_codes` in `[8_g, 16_blk32,
//    8_h, 32_fp8]` with 4-lane shuffle-packed `O_SCALE_MN_U32` (`[256, align128(tokens)]` U32)
//    eliminating all 40x Target `wo_a` `deepgemm_repack_sfa` launches.

#ifndef FLASH_MLA_IS_BUILD_ON_CUDA
#define FLASH_MLA_IS_BUILD_ON_CUDA 1
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <type_traits>
#include <utility>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/barrier.h>
#include <cutlass/bfloat16.h>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/fast_math.h>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "cuda_kernels/defines.h"
#include "cuda_kernels/kv_cache_format.h"
#include "cuda_kernels/sm100/common_subroutine.h"
#include "cuda_kernels/sm100/helpers.h"
#include "cuda_kernels/utils.h"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#ifndef HLSE_FM_WINDOW
#define HLSE_FM_WINDOW 128
#endif
#ifndef HLSE_FM_TOPK
#define HLSE_FM_TOPK 512
#endif
#ifndef HLSE_FM_RATIO
#define HLSE_FM_RATIO 1
#endif
#ifndef HLSE_FM_PAGE
#define HLSE_FM_PAGE 64
#endif
#ifndef HLSE_FM_YARN
#define HLSE_FM_YARN 1
#endif
#ifndef HLSE_FM_FP16
#define HLSE_FM_FP16 1
#endif
#ifndef HLSE_FM_TMA_GATHER4
#define HLSE_FM_TMA_GATHER4 1
#endif

typedef struct hlse_flashmla_v41_h64_call {
  const void* q_ptr;           // *bf16  [tokens, q_row_stride]
  const void* list_ptr;        // *i32   [tokens, TOPK] (or positions_ptr when TOPK == 0)
  const void* win_plane_ptr;   // *bf16  [num_pages, PAGE, width]
  const void* src_plane_ptr;   // *bf16  [num_pages, PAGE, width]
  const void* tables_ptr;      // *i32   [requests, pitch]
  const void* slots_ptr;       // *i64   [tokens]
  const void* sink_ptr;        // *fp32  [64]
  const void* positions_ptr;   // *i32   [tokens]
  const void* offsets_ptr;     // *i32   [requests + 1]
  const void* freq_ptr;        // *fp32  [32]
  void* out_codes_ptr;         // *u8    [tokens, 8_g, 16_blk32, 8_h, 32_fp8]
  void* out_scales_ptr;        // *u32   [256, align128(tokens)] or *u8 [tokens, 1024]
  int64_t requests;
  int64_t tokens;
  int64_t q_row_stride;
  int64_t width;
  int64_t pitch;
  int64_t page_stride;
  int64_t pages;
  int64_t window_off;
  int64_t entry_off;
  float scale;
  float factor;
  float low;
  float high;
  int64_t o_scale_mn_u32;
  char error[512];
} hlse_flashmla_v41_h64_call;

static_assert(offsetof(hlse_flashmla_v41_h64_call, error) == 192,
              "hlse_flashmla_v41_h64_call::error offset must match build metadata");
static_assert(sizeof(hlse_flashmla_v41_h64_call) == 704,
              "hlse_flashmla_v41_h64_call size must match build metadata");

namespace hlse_flashmla {

using namespace cute;
using namespace sm100;

static constexpr float MAX_INIT_VAL = -1e30f;
static constexpr float O_QUANT_CLAMP_MIN_VALUE = 1e-4f;

#ifdef KERUTILS_ENABLE_SM103A
static constexpr bool IS_TMEM_LD_WITH_RED_AVAILABLE = true;
#else
static constexpr bool IS_TMEM_LD_WITH_RED_AVAILABLE = false;
#endif

struct HlseKernelParams {
  const bf16* q;
  const int32_t* list;
  const uint8_t* win_plane_u8;
  const uint8_t* src_plane_u8;
  const uint8_t* win_base_u8;
  const uint8_t* src_base_u8;
  const int32_t* tables;
  const int64_t* slots;
  const float* attn_sink;
  const int32_t* positions;
  const int32_t* offsets;
  const float* freq;
  fp8_e4m3* out_fp8;
  uint32_t* out_sf_u32;
  uint8_t* out_sf_u8;
  int32_t requests;
  int32_t tokens;
  int64_t q_row_stride;
  int64_t width_bytes;
  int32_t pitch;
  int64_t page_stride_bytes;
  int64_t window_off_bytes;
  int64_t entry_off_bytes;
  int32_t row_stride_128;
  int32_t page_stride_128;
  float sm_scale_div_log2;
  float factor;
  float low;
  float high;
  int32_t o_scale_mn_u32;
};

struct HlseTmaParams {
#if HLSE_FM_TMA_GATHER4
  CUtensorMap win_map;
  CUtensorMap src_map;
#else
  int32_t unused;
#endif
};

// Native 1-instruction SM100 FP16 dequant helpers (`F2FP.F16.{E2M1,E4M3}.UNPACK_B`) that avoid
// CUDA 13.0's 5-instruction BF16 soft-conversion detour when `SM100_HAS_NATIVE_BF16X2_CVT == 0`.
__device__ __forceinline__ void fp4x8_to_f16x2x4(uint32_t packed, __half2* out) {
  uint32_t o0, o1, o2, o3;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
      : "r"(packed));
  out[0] = *reinterpret_cast<__half2*>(&o0);
  out[1] = *reinterpret_cast<__half2*>(&o1);
  out[2] = *reinterpret_cast<__half2*>(&o2);
  out[3] = *reinterpret_cast<__half2*>(&o3);
}

__device__ __forceinline__ void fp8x4_to_f16x2x2(uint32_t packed, __half2* out) {
  uint32_t o0, o1;
  asm("{\n"
      ".reg .b16 h0, h1;\n"
      "mov.b32 {h0, h1}, %2;\n"
      "cvt.rn.f16x2.e4m3x2 %0, h0;\n"
      "cvt.rn.f16x2.e4m3x2 %1, h1;\n"
      "}\n"
      : "=r"(o0), "=r"(o1)
      : "r"(packed));
  out[0] = *reinterpret_cast<__half2*>(&o0);
  out[1] = *reinterpret_cast<__half2*>(&o1);
}

__device__ __forceinline__ __half2 e8m0_to_f16x2(uint8_t eb) {
  return __half2half2(__float2half_rn(__uint_as_float(static_cast<uint32_t>(eb) << 23)));
}

template <int NUM_ELEMS_PER_THREAD>
__device__ __forceinline__ float get_s_from_p_f16(
    __half2 s[NUM_ELEMS_PER_THREAD / 2],
    float p[NUM_ELEMS_PER_THREAD],
    float scale,
    float new_max) {
  float2 cur_sum = float2{0.0f, 0.0f};
  float2 neg_new_max_float2 = float2{-new_max, -new_max};
  float2 scale_float2 = float2{scale, scale};
  CUTE_UNROLL
  for (int i = 0; i < NUM_ELEMS_PER_THREAD / 2; ++i) {
    float2 d = ku::float2_fma(float2{p[i * 2], p[i * 2 + 1]}, scale_float2, neg_new_max_float2);
    d.x = exp2f(d.x);
    d.y = exp2f(d.y);
    cur_sum = ku::float2_add(cur_sum, d);
    s[i] = __float22half2_rn(d);
  }
  return cur_sum.x + cur_sum.y;
}

__device__ __forceinline__ float2 apply_rope(
    const float2& x, const float& cur_cos, const float& cur_sin) {
  float2 a = {x.x, x.x};
  float2 b = {cur_cos, cur_sin};
  float2 c = {-x.y * cur_sin, +x.y * cur_cos};
  return ku::float2_fma(a, b, c);
}

__device__ __forceinline__ float dsv41_yarn_freq(
    float freq, int pair, float factor, float low, float high) {
  float ramp = fminf(
      fmaxf(__fdiv_rn(__fsub_rn(static_cast<float>(pair), low), __fsub_rn(high, low)), 0.0f),
      1.0f);
  float smooth = __fsub_rn(1.0f, ramp);
  return __fadd_rn(
      __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)), __fmul_rn(freq, smooth));
}

// Branchless 0-stack FP64-reduced sincosf exact to <= 0.5 ULP up to 1M+ context.
__device__ __forceinline__ void dsv41_sincosf(
    float theta, float* __restrict__ s_out, float* __restrict__ c_out) {
  const double td = static_cast<double>(theta);
  const double q = rint(td * 0.63661977236758134307553505349006);
  double r = fma(q, -1.5707963267948965579989817342721, td);
  r = fma(q, -6.123233995736766035868820147292e-17, r);
  const double r2 = r * r;

  double s = -2.505210838544172e-8;
  s = fma(r2, s, 2.755731922398589e-6);
  s = fma(r2, s, -1.984126984126984e-4);
  s = fma(r2, s, 8.333333333333333e-3);
  s = fma(r2, s, -1.6666666666666666e-1);
  s = fma(r * r2, s, r);

  double c = -2.755731922398589e-7;
  c = fma(r2, c, 2.48015873015873e-5);
  c = fma(r2, c, -1.388888888888889e-3);
  c = fma(r2, c, 4.1666666666666664e-2);
  c = fma(r2, c, -0.5);
  c = fma(r2, c, 1.0);

  const uint32_t qi = static_cast<uint32_t>(static_cast<int64_t>(q)) & 3u;
  const float sf = static_cast<float>(s);
  const float cf = static_cast<float>(c);
  const float raw_s = (qi & 1u) ? cf : sf;
  const float raw_c = (qi & 1u) ? sf : cf;
  *s_out = (qi & 2u) ? -raw_s : raw_s;
  *c_out = ((qi + 1u) & 2u) ? -raw_c : raw_c;
}

__device__ __forceinline__ int32_t ld_g_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int64_t ld_g_i64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float ld_g_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int32_t find_request(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  int32_t lo = 0;
  int32_t hi = requests;
  while (lo + 1 < hi) {
    int32_t mid = (lo + hi) >> 1;
    if (ld_g_i32(offsets + mid) <= token) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b(
    uint32_t smem_addr, const void* gmem_ptr, int src_size) {
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
               : "memory");
}

template <bool HAS_SPARSE_FP4>
struct Kernel {
  static constexpr ModelType MODEL_TYPE = ModelType::V41;
  static constexpr ModelType EXTRA_MODEL_TYPE =
      HAS_SPARSE_FP4 ? ModelType::V41_FP4 : ModelType::V41;
  static constexpr bool HAS_FP4_KV = HAS_SPARSE_FP4;

  static constexpr uint32_t H_Q = 64;
  static constexpr uint32_t D_QK = 512;
  static constexpr uint32_t D_VO = 512;
  static constexpr uint32_t O_QUANT_TILE_SIZE = 32;
  static constexpr uint32_t D_ROPE = 64;
  static constexpr uint32_t WV_GROUP_SIZE = 8;

  static constexpr uint32_t CLUSTER_SIZE = 1;
  static constexpr bool IS_2CTA = false;
  static constexpr uint32_t B_TOPK = 64;
  static constexpr uint32_t H_Q_PER_CTA = 64;
  static constexpr uint32_t MMA_M = 64;

  template <ModelType MT>
  struct KVFormat : KVCacheFormat<MT> {
    using Base = KVCacheFormat<MT>;
    static constexpr uint32_t CHUNK_ELEMS = Base::IS_FP4 ? 32 : 16;
  };

  template <ModelType MT, uint32_t CTA>
  struct KVFormatCta : KVCachePart<KVFormat<MT>, CLUSTER_SIZE, CTA> {
    using F = KVFormat<MT>;
    using Part = KVCachePart<F, CLUSTER_SIZE, CTA>;
    static constexpr uint32_t NUM_QUANT_CHUNKS_PER_ROW = Part::QUANT_BYTES / 16;
    static constexpr uint32_t NUM_QUANT_CHUNKS_PER_LANE = NUM_QUANT_CHUNKS_PER_ROW / 4;
    static constexpr uint32_t RAW_TOKEN_SMEM_STRIDE =
        (ku::ceil_div(Part::QUANT_BYTES + F::NUM_SCALES_EACH_TOKEN, 16) | 1) * 16;
    static_assert(NUM_QUANT_CHUNKS_PER_ROW % 4 == 0);
  };

  using OrigFormatCta = KVFormatCta<MODEL_TYPE, 0>;
  using ExtraFormatCta = KVFormatCta<EXTRA_MODEL_TYPE, 0>;

  static constexpr uint32_t RAW_KV_GROUP_BYTES =
      ku::ceil_div(4 * std::max(OrigFormatCta::RAW_TOKEN_SMEM_STRIDE,
                                ExtraFormatCta::RAW_TOKEN_SMEM_STRIDE),
                   128u) *
      128u;
  static_assert(B_TOPK / 4 * RAW_KV_GROUP_BYTES <= B_TOPK * D_QK * sizeof(bf16));

  static constexpr bool COMPACT_PER_JOB_CODE = true;
  static constexpr uint32_t WG0_REGS = 184;
  static constexpr uint32_t WG1_REGS = 128;
  static constexpr uint32_t WG2_REGS = 72;
  static constexpr uint32_t WG3_REGS = 128;
  static_assert(WG0_REGS + WG1_REGS + WG2_REGS + WG3_REGS == 4 * 128);
  static constexpr bool GROUP_Q_LOADS = true;

  static constexpr uint32_t NUM_THREADS = 512;
#if HLSE_FM_TMA_GATHER4
  static constexpr uint32_t NUM_WORKING_THREADS = 128 + 128 + (1 + 1 + 32 + 1) + 128;
#else
  static constexpr uint32_t NUM_WORKING_THREADS = 128 + 128 + (1 + 1 + 32) + 128 + 32;
#endif

  static constexpr uint32_t FOLD_FACTOR = 128 / H_Q_PER_CTA;  // 2
  static constexpr uint32_t NUM_MRGEMM_RAILS = 2;
  static constexpr uint32_t NUM_P_ELEMS_PER_THREAD = H_Q_PER_CTA * B_TOPK / 128;  // 32

  static constexpr uint32_t NUM_KV_SLOTS = 3;
  static constexpr uint32_t NUM_INDICES_BUFS = 4;
  static constexpr uint32_t NUM_RAW_BARS = 2;
  static constexpr uint32_t NUM_P_BUFS = 2;

  struct tmem_cols {
    static constexpr uint32_t O = 0;
    static constexpr uint32_t Q = O + D_VO / FOLD_FACTOR;                     // 256
    static constexpr uint32_t P_0 = Q + D_QK / NUM_MRGEMM_RAILS / 2;          // 384
    static constexpr uint32_t P_1 = P_0 + B_TOPK * NUM_MRGEMM_RAILS / FOLD_FACTOR;  // 448
    static constexpr uint32_t get_p(const uint32_t& p_buf_idx) { return p_buf_idx ? P_1 : P_0; }
    static_assert(P_1 + 64 <= 512);
  };

  using ElemT = std::conditional_t<(HLSE_FM_FP16 != 0), cute::half_t, bf16>;
  static constexpr uint32_t kScaleStageOff = 36864u;
  static_assert(kScaleStageOff + B_TOPK * 32u <= B_TOPK * D_QK * sizeof(ElemT));

  using MMAAtom_QK = SM100_MMA_F16BF16_WS_TS_NOELECT<
      ElemT, ElemT, float, MMA_M, B_TOPK * NUM_MRGEMM_RAILS, UMMA::Major::K, UMMA::Major::K>;
  using TiledMMA_QK = decltype(make_tiled_mma(MMAAtom_QK{}));
  using TiledMMA_SV = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_WS_SS_NOELECT<
          ElemT, ElemT, float, MMA_M, 256, UMMA::Major::K, UMMA::Major::MN>{}));

  struct SharedMemoryPlan {
    CUTE_ALIGNAS(1024) ElemT kv_slots[NUM_KV_SLOTS][B_TOPK * D_QK];
    CUTE_ALIGNAS(1024) ElemT s[H_Q_PER_CTA * B_TOPK];
    CUTE_ALIGNAS(1024) float p_exchange_buf[4][32 * NUM_P_ELEMS_PER_THREAD];
    CUTE_ALIGNAS(1024) uint8_t is_k_valid[NUM_INDICES_BUFS][ku::find_next_power_of_2(B_TOPK / 8)];
#if HLSE_FM_TMA_GATHER4
    CUTE_ALIGNAS(16) int32_t decode_tma_coords[NUM_INDICES_BUFS][B_TOPK];
#else
    CUTE_ALIGNAS(16) int64_t decode_kv_offsets[NUM_INDICES_BUFS][B_TOPK];
#endif
    float rowwise_max_buf[128];
    float rowwise_mi_buf[H_Q_PER_CTA];
    float rowwise_li_buf[128];
    float s_freq[32];
    float s_sink[H_Q_PER_CTA];

    transac_bar_t bar_kv_slot_full[NUM_KV_SLOTS], bar_kv_slot_empty[NUM_KV_SLOTS];
    transac_bar_t bar_indices_full[NUM_INDICES_BUFS], bar_indices_empty[NUM_INDICES_BUFS];
    transac_bar_t bar_tQ_empty, bar_tQ_full;
    transac_bar_t bar_tO_empty, bar_tO_full;
    transac_bar_t bar_tP_full[NUM_P_BUFS];
    transac_bar_t bar_SO_full, bar_SO_empty;
    transac_bar_t bar_clc_full, bar_clc_empty;
    transac_bar_t bar_li_mi_full, bar_li_mi_empty;
    transac_bar_t bar_raw_kv_full[NUM_RAW_BARS];
    transac_bar_t bar_wg1_past_raw[NUM_RAW_BARS];

    ku::CLCResponseObj clc_response_obj;
    array_aligned<uint32_t, 1> tmem_start_addr;
  };
  static_assert(sizeof(SharedMemoryPlan) <= 227 * 1024);

  using AllocatorT = cute::TMEM::Allocator1Sm;

  static __device__ __forceinline__ void umma_arrive_on_every_cta(transac_bar_t& bar) {
    ku::umma_arrive_noelect(bar);
  }
  static __device__ __forceinline__ void arrive_on_cta0_barrier(transac_bar_t& bar) {
    bar.arrive();
  }

  struct barrier_ids {
    static constexpr int WG0_SYNC = 0;
    static constexpr int WG3_SYNC = 1;
    static constexpr int WG3_WARP02_SYNC = 2;
    static constexpr int WG3_WARP13_SYNC = 3;
    static constexpr int WG1_DEQUANT_SYNC = 7;
  };

  struct DequantRows {
    using OrigFormat = OrigFormatCta;
    using ExtraFormat = ExtraFormatCta;
    static constexpr uint32_t NUM_DEQUANT_WARPS = 4, NUM_LANES_PER_ROW = 4;
    static constexpr uint32_t NUM_ROWS_PER_WAVEFRONT = 32 / NUM_LANES_PER_ROW;
    static constexpr uint32_t NUM_TOKENS_PER_THREAD =
        B_TOPK / (NUM_DEQUANT_WARPS * NUM_ROWS_PER_WAVEFRONT);  // 2
    static constexpr uint32_t MAX_QUANT_CHUNKS_PER_LANE =
        std::max(OrigFormat::NUM_QUANT_CHUNKS_PER_LANE, ExtraFormat::NUM_QUANT_CHUNKS_PER_LANE);

    template <typename F>
    static constexpr uint32_t chunks_per_tile() {
      return F::QUANT_TILE_SIZE / F::CHUNK_ELEMS;
    }
    template <typename F>
    static constexpr uint32_t scale_bytes_per_lane() {
      return F::IS_FP4 ? F::NUM_QUANT_CHUNKS_PER_LANE * 2
                       : F::NUM_QUANT_CHUNKS_PER_LANE / chunks_per_tile<F>();
    }
    static constexpr uint32_t SCALE_WORDS_PER_LANE = ku::ceil_div(
        std::max(scale_bytes_per_lane<OrigFormat>(), scale_bytes_per_lane<ExtraFormat>()), 4u);

    template <typename F>
    static constexpr uint32_t chunks_per_atom_row() {
      return 128 / (F::CHUNK_ELEMS * 2);
    }
    template <typename F>
    static constexpr uint32_t num_sts_per_chunk() {
      return F::CHUNK_ELEMS * 2 / 16;
    }
    static constexpr uint32_t STS_ATOM_COL_STRIDE_BYTES = B_TOPK * 128;
    static constexpr uint32_t STS_TOKEN_STRIDE_BYTES = NUM_ROWS_PER_WAVEFRONT * 128;

    SharedMemoryPlan& smem;
    uint32_t local_warp_idx, row_in_wavefront, idx_in_row, chunk_rotation;
    uint32_t sts_offsets[8];

    __device__ __forceinline__ DequantRows(
        SharedMemoryPlan& smem_, uint32_t dq_warp_idx, uint32_t lane_idx)
        : smem(smem_),
          local_warp_idx(dq_warp_idx),
          row_in_wavefront(lane_idx % NUM_ROWS_PER_WAVEFRONT),
          idx_in_row(lane_idx / NUM_ROWS_PER_WAVEFRONT),
          chunk_rotation(lane_idx % NUM_ROWS_PER_WAVEFRONT / 4 * 4) {
      Tensor sKV = make_tensor(
          make_smem_ptr(smem.kv_slots[0]),
          ku::make_umma_canonical_k_major_layout<B_TOPK, D_QK, 128>());
      const uint32_t row = get_row_idx(0);
      const uint32_t row_swizzle = row % 8;
      const uint32_t row_start =
          (uint32_t)((&sKV(row, 0) - smem.kv_slots[0]) * sizeof(ElemT)) - row_swizzle * 16;
      auto part_offset = [&](uint32_t part_idx) {
        return row_start + ((part_idx % 8 ^ row_swizzle) * 16) +
               part_idx / 8 * STS_ATOM_COL_STRIDE_BYTES;
      };
      CUTE_UNROLL
      for (uint32_t p = 0; p < 8; ++p) {
        sts_offsets[p] = part_offset(p);
      }
    }

    __device__ __forceinline__ uint32_t get_row_idx(uint32_t token_idx) const {
      return local_warp_idx * (NUM_TOKENS_PER_THREAD * NUM_ROWS_PER_WAVEFRONT) +
             token_idx * NUM_ROWS_PER_WAVEFRONT + row_in_wavefront;
    }

    template <typename F>
    __device__ __forceinline__ uint32_t get_chunk_base(uint32_t half) const {
      if constexpr (F::NUM_QUANT_CHUNKS_PER_LANE <= 4) {
        return (idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + chunk_rotation) %
               F::NUM_QUANT_CHUNKS_PER_ROW;
      } else {
        return idx_in_row * F::NUM_QUANT_CHUNKS_PER_LANE + (half * 4 ^ chunk_rotation);
      }
    }

    template <typename F>
    __device__ __forceinline__ uint32_t quant_sts_offset(uint32_t g, uint32_t j) const {
      static constexpr uint32_t CHUNKS_PER_ATOM_ROW = chunks_per_atom_row<F>();
      uint32_t atom_col =
          get_chunk_base<F>(g / 4) / CHUNKS_PER_ATOM_ROW + g % 4 / CHUNKS_PER_ATOM_ROW;
      return sts_offsets[g % CHUNKS_PER_ATOM_ROW * num_sts_per_chunk<F>() + j] +
             atom_col * STS_ATOM_COL_STRIDE_BYTES;
    }

    template <typename F>
    __device__ __forceinline__ void body(uint32_t kv_slot_idx, uint32_t indices_buf_idx) const {
      using cutlass::arch::NamedBarrier;
      uint8_t* slot_base = (uint8_t*)smem.kv_slots[kv_slot_idx];

      uint32_t cached_scales[NUM_TOKENS_PER_THREAD][SCALE_WORDS_PER_LANE];
      CUTE_UNROLL
      for (uint32_t token_idx = 0; token_idx < NUM_TOKENS_PER_THREAD; ++token_idx) {
        static constexpr uint32_t SCALE_BYTES_PER_LANE = scale_bytes_per_lane<F>();
        uint32_t row = get_row_idx(token_idx);
        const uint8_t* scale_src =
            slot_base + row / 4 * RAW_KV_GROUP_BYTES + row % 4 * F::RAW_TOKEN_SMEM_STRIDE +
            F::SCALE_OFFSET;
        if constexpr (F::IS_FP4) {
          const uint8_t* src = scale_src + get_chunk_base<F>(0) * 2;
          if constexpr (SCALE_BYTES_PER_LANE == 8) {
            *(uint64_t*)cached_scales[token_idx] = *(const uint64_t*)src;
          } else {
            cached_scales[token_idx][0] = *(const uint32_t*)src;
          }
        } else {
          if constexpr (F::NUM_QUANT_CHUNKS_PER_LANE == 8) {
            uint32_t scales = *(const uint32_t*)(scale_src + idx_in_row * 4);
            cached_scales[token_idx][0] =
                chunk_rotation ? __byte_perm(scales, scales, 0x1032) : scales;
          } else {
            const uint8_t* src = scale_src + get_chunk_base<F>(0) / chunks_per_tile<F>();
            cached_scales[token_idx][0] =
                SCALE_BYTES_PER_LANE == 2 ? *(const uint16_t*)src : *src;
          }
        }
      }
      smem.bar_indices_empty[indices_buf_idx].arrive();

      uint32_t cached_input[NUM_TOKENS_PER_THREAD][MAX_QUANT_CHUNKS_PER_LANE][4];
      CUTE_UNROLL
      for (uint32_t token_idx = 0; token_idx < NUM_TOKENS_PER_THREAD; ++token_idx) {
        uint32_t row = get_row_idx(token_idx);
        uint8_t* row_base =
            slot_base + row / 4 * RAW_KV_GROUP_BYTES + row % 4 * F::RAW_TOKEN_SMEM_STRIDE;
        CUTE_UNROLL
        for (uint32_t g = 0; g < F::NUM_QUANT_CHUNKS_PER_LANE; ++g) {
          *(__int128_t*)(cached_input[token_idx][g]) =
              ku::ld_shared(row_base + (get_chunk_base<F>(g / 4) + g % 4) * 16);
        }
      }
      NamedBarrier::arrive_and_wait(128, barrier_ids::WG1_DEQUANT_SYNC);

      CUTE_UNROLL
      for (uint32_t token_idx = 0; token_idx < NUM_TOKENS_PER_THREAD; ++token_idx) {
        static constexpr uint32_t NUM_STS_PER_CHUNK = num_sts_per_chunk<F>();
        uint8_t* token_base = slot_base + token_idx * STS_TOKEN_STRIDE_BYTES;
#if HLSE_FM_FP16
        __half2 fp4_scales[2];
        __half2 fp8_scale_h2 = __half2half2(__float2half_rn(0.0f));
        CUTE_UNROLL
        for (uint32_t g = 0; g < F::NUM_QUANT_CHUNKS_PER_LANE; ++g) {
          __half2 scale_lo, scale_hi;
          if constexpr (F::IS_FP4) {
            if (g % 2 == 0) {
              fp8x4_to_f16x2x2(cached_scales[token_idx][g / 2], fp4_scales);
            }
            scale_lo = __low2half2(fp4_scales[g % 2]);
            scale_hi = __high2half2(fp4_scales[g % 2]);
          } else {
            if (g % chunks_per_tile<F>() == 0) {
              uint8_t eb = reinterpret_cast<const uint8_t*>(
                  cached_scales[token_idx])[g / chunks_per_tile<F>()];
              fp8_scale_h2 = e8m0_to_f16x2(eb);
            }
          }
          CUTE_UNROLL
          for (uint32_t j = 0; j < NUM_STS_PER_CHUNK; ++j) {
            __half2 quad[4];
            if constexpr (F::IS_FP4) {
              fp4x8_to_f16x2x4(cached_input[token_idx][g][j], quad);
              __half2 sc = j * 4 < F::QUANT_TILE_SIZE / 2 ? scale_lo : scale_hi;
              CUTE_UNROLL
              for (uint32_t k = 0; k < 4; ++k) quad[k] = __hmul2(quad[k], sc);
            } else {
              fp8x4_to_f16x2x2(cached_input[token_idx][g][j * 2 + 0], &quad[0]);
              fp8x4_to_f16x2x2(cached_input[token_idx][g][j * 2 + 1], &quad[2]);
              CUTE_UNROLL
              for (uint32_t k = 0; k < 4; ++k) quad[k] = __hmul2(quad[k], fp8_scale_h2);
            }
            *(uint4*)(token_base + quant_sts_offset<F>(g, j)) = *(const uint4*)quad;
          }
        }
#else
        ku::nvbf16x2 fp4_scales[2];
        CUTE_UNROLL
        for (uint32_t g = 0; g < F::NUM_QUANT_CHUNKS_PER_LANE; ++g) {
          ku::nvbf16x2 scale_lo, scale_hi;
          __nv_fp8_e8m0 fp8_scale;
          if constexpr (F::IS_FP4) {
            if (g % 2 == 0) {
              fp8x4_to_bf16x2x2(cached_scales[token_idx][g / 2], fp4_scales);
            }
            scale_lo = __low2bfloat162(fp4_scales[g % 2]);
            scale_hi = __high2bfloat162(fp4_scales[g % 2]);
          } else {
            fp8_scale = ((__nv_fp8_e8m0*)cached_scales[token_idx])[g / chunks_per_tile<F>()];
          }
          CUTE_UNROLL
          for (uint32_t j = 0; j < NUM_STS_PER_CHUNK; ++j) {
            ku::nvbf16x2 quad[4];
            if constexpr (F::IS_FP4) {
              fp4x8_to_bf16x2x4(cached_input[token_idx][g][j], quad);
              ku::nvbf16x2 sc = j * 4 < F::QUANT_TILE_SIZE / 2 ? scale_lo : scale_hi;
              CUTE_UNROLL
              for (uint32_t k = 0; k < 4; ++k) quad[k] = __hmul2(quad[k], sc);
            } else {
              CUTE_UNROLL
              for (uint32_t k = 0; k < 4; ++k) {
                quad[k] = fp8x2_to_bf16x2_with_scale(
                    ((ku::nve4m3x2*)cached_input[token_idx][g])[j * 4 + k], fp8_scale);
              }
            }
            *(uint4*)(token_base + quant_sts_offset<F>(g, j)) = *(const uint4*)quad;
          }
        }
#endif
      }

      cutlass::arch::fence_view_async_shared();
      arrive_on_cta0_barrier(smem.bar_kv_slot_full[kv_slot_idx]);
    }

    __device__ __forceinline__ void run_block(
        bool is_win, uint32_t kv_slot_idx, uint32_t indices_buf_idx) const {
      if constexpr (!HAS_FP4_KV) {
        body<OrigFormat>(kv_slot_idx, indices_buf_idx);
      } else {
        if (is_win) {
          body<OrigFormat>(kv_slot_idx, indices_buf_idx);
        } else {
          body<ExtraFormat>(kv_slot_idx, indices_buf_idx);
        }
      }
    }
  };

  static __device__ __forceinline__ void devfunc(
      const HlseKernelParams& params, const HlseTmaParams& tma_params) {
#ifdef KERUTILS_ENABLE_SM100A
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const uint32_t idx_in_warpgroup = threadIdx.x % 128;
    const uint32_t lane_idx = threadIdx.x % 32;

    extern __shared__ char smem_buf[];
    SharedMemoryPlan& smem = *reinterpret_cast<SharedMemoryPlan*>(smem_buf);

    if (warp_idx == 0 && elect_one_sync()) {
#if HLSE_FM_TMA_GATHER4
      cute::prefetch_tma_descriptor(&tma_params.win_map);
      if constexpr (HAS_FP4_KV) {
        cute::prefetch_tma_descriptor(&tma_params.src_map);
      }
#else
      (void)tma_params;
#endif
    } else if (warp_idx == 1 && elect_one_sync()) {
      CUTE_UNROLL
      for (uint32_t i = 0; i < NUM_KV_SLOTS; ++i) {
        smem.bar_kv_slot_full[i].init(128 + 1);
        smem.bar_kv_slot_empty[i].init(1);
      }
      CUTE_UNROLL
      for (uint32_t i = 0; i < NUM_INDICES_BUFS; ++i) {
        smem.bar_indices_full[i].init(32);
#if HLSE_FM_TMA_GATHER4
        smem.bar_indices_empty[i].init(128 + 128 + 1);
#else
        smem.bar_indices_empty[i].init(128 + 128 + 32);
#endif
      }
      CUTE_UNROLL
      for (uint32_t i = 0; i < NUM_P_BUFS; ++i) {
        smem.bar_tP_full[i].init(1);
      }
      smem.bar_clc_full.init(1);
      smem.bar_clc_empty.init(NUM_WORKING_THREADS);
      smem.bar_tQ_full.init(128);
      smem.bar_tQ_empty.init(1 + 128);
      smem.bar_tO_full.init(1);
      smem.bar_tO_empty.init(128);
      smem.bar_SO_full.init(128);
      smem.bar_SO_empty.init(1);
      smem.bar_li_mi_full.init(128);
      smem.bar_li_mi_empty.init(128);
      CUTE_UNROLL
      for (uint32_t i = 0; i < NUM_RAW_BARS; ++i) {
#if HLSE_FM_TMA_GATHER4
        smem.bar_raw_kv_full[i].init(1);  // Single elected TMA leader (0 cp.async scales)
#else
        smem.bar_raw_kv_full[i].init(32);  // 32 threads of warp 11 cp.async.mbarrier.arrive.noinc
#endif
        smem.bar_wg1_past_raw[i].init(4);
      }
      fence_barrier_init();
    } else if (warp_idx == 3) {
      AllocatorT().allocate(512, smem.tmem_start_addr.data());
      AllocatorT().release_allocation_lock();
      KU_TRAP_ONLY_DEVICE_ASSERT(smem.tmem_start_addr.data()[0] == 0);
    }

    // Dependency wait: all step-written inputs (Q, KV planes, tables, slots, list, positions,
    // offsets) are touched strictly below.
    asm volatile("griddepcontrol.wait;" : : : "memory");

    if (warp_idx == 0) {
      float f = ld_g_f32(params.freq + lane_idx);
      if constexpr (HLSE_FM_YARN != 0) {
        f = dsv41_yarn_freq(f, static_cast<int>(lane_idx), params.factor, params.low, params.high);
      }
      smem.s_freq[lane_idx] = f;
    } else if (warp_idx == 2) {
      if (params.attn_sink != nullptr) {
        smem.s_sink[lane_idx] = ld_g_f32(params.attn_sink + lane_idx) * CUDART_L2E_F;
        smem.s_sink[lane_idx + 32u] = ld_g_f32(params.attn_sink + lane_idx + 32u) * CUDART_L2E_F;
      } else {
        smem.s_sink[lane_idx] = -CUDART_INF_F;
        smem.s_sink[lane_idx + 32u] = -CUDART_INF_F;
      }
    }
    __syncthreads();

    struct OuterloopArgs {
      bool is_valid;
      uint32_t s_q_idx;
      uint32_t job_idx_mod_2;
      int32_t pos;
      int32_t wstart;
      int32_t nent;
      uint32_t win_blocks;
      uint32_t num_kv_blocks;
    };

    auto _make_outer_loop_args = [&](uint32_t job_idx_mod_2, uint32_t cta_x_idx) -> OuterloopArgs {
      uint32_t s_q_idx = cta_x_idx;
      int64_t sl = ld_g_i64(params.slots + s_q_idx);
      int32_t pos = ld_g_i32(params.positions + s_q_idx);
      if (sl < 0 || pos < 0) {
        return {true, s_q_idx, job_idx_mod_2, -1, 0, 0, 1u, 1u};
      }
      int32_t wstart = max(0, pos + 1 - static_cast<int32_t>(HLSE_FM_WINDOW));
      int32_t wlen = pos - wstart + 1;
      uint32_t win_blocks = static_cast<uint32_t>((wlen + static_cast<int32_t>(B_TOPK) - 1) /
                                                  static_cast<int32_t>(B_TOPK));
      int32_t nent = 0;
      uint32_t sp_blocks = 0;
      if constexpr (HAS_FP4_KV) {
        nent = min((pos + 1) / static_cast<int32_t>(HLSE_FM_RATIO),
                   static_cast<int32_t>(HLSE_FM_TOPK));
        sp_blocks = (nent > 0) ? static_cast<uint32_t>((nent + static_cast<int32_t>(B_TOPK) - 1) /
                                                       static_cast<int32_t>(B_TOPK))
                               : 0u;
      }
      uint32_t num_kv_blocks = max(win_blocks + sp_blocks, 1u);
      return {true, s_q_idx, job_idx_mod_2, pos, wstart, nent, win_blocks, num_kv_blocks};
    };

    auto get_first_job = [&]() -> OuterloopArgs { return _make_outer_loop_args(0, blockIdx.x); };
    auto get_next_job = [&](const OuterloopArgs& cur_args) -> OuterloopArgs {
      smem.bar_clc_full.wait(cur_args.job_idx_mod_2);
      ku::CLCResult next_cta0_idx = ku::get_clc_query_response<true>(smem.clc_response_obj);
      arrive_on_cta0_barrier(smem.bar_clc_empty);
      if (!next_cta0_idx.is_valid) {
        return OuterloopArgs{false};
      }
      return _make_outer_loop_args(cur_args.job_idx_mod_2 ^ 1u, next_cta0_idx.x);
    };

    if (warpgroup_idx == 0) {
      cutlass::arch::warpgroup_reg_alloc<WG0_REGS>();
      const uint32_t rail = warp_idx / 2;

#pragma nv_diag_suppress 549
      float cached_cos[2], cached_sin[2];
      auto shift_cached_cos_and_cached_sin = [&]() {
        cached_cos[0] = cached_cos[1];
        cached_sin[0] = -cached_sin[1];
      };

      auto load_q_and_save_to_tmem = [&](const OuterloopArgs& cur_job) {
        static constexpr uint32_t NUM_CACHED_Q_ELEMS_PER_THREAD = D_QK / NUM_MRGEMM_RAILS;
        static constexpr uint32_t NUM_BF16_PER_LOAD = 256 / 16;  // 16 bf16 = 32 B
        ElemT cached_q[NUM_CACHED_Q_ELEMS_PER_THREAD];

        float pos_f = static_cast<float>(max(0, cur_job.pos));
        dsv41_sincosf(pos_f * smem.s_freq[lane_idx], &cached_sin[1], &cached_cos[1]);

        const bf16* q_token_base = params.q + (uint64_t)cur_job.s_q_idx * params.q_row_stride;

        static constexpr uint32_t TILE_SIZE = 64;
        uint32_t q_load_dep = 0;
        const uint32_t q_zero = cur_job.num_kv_blocks >> 31;
        CUTE_UNROLL
        for (uint32_t local_tile_idx = 3; local_tile_idx != 0xFFFFFFFF; --local_tile_idx) {
          uint32_t tile_idx = local_tile_idx * 2 + rail;
          CUTE_UNROLL
          for (uint32_t i = 0; i < TILE_SIZE / NUM_BF16_PER_LOAD; ++i) {
            uint32_t h_q_idx = idx_in_warpgroup % H_Q_PER_CTA;
            uint32_t d_q_idx = tile_idx * TILE_SIZE + i * NUM_BF16_PER_LOAD;
            // HLSE 0-ULP 32-row interleaved layout (`d7ac514036`): [16_blk32, 64_h, 32_bf16]
            uint64_t q_elem_off = (uint64_t)(d_q_idx >> 5) * (H_Q * 32u) +
                                  (uint64_t)h_q_idx * 32u + (d_q_idx & 31u);
            KU_LDG_256(
                q_token_base + q_elem_off + (GROUP_Q_LOADS ? q_load_dep : 0u),
                cached_q + local_tile_idx * TILE_SIZE + i * NUM_BF16_PER_LOAD,
                "",
                "no_allocate",
                "evict_first",
                "256B");
          }
          if constexpr (GROUP_Q_LOADS) {
            uint32_t tile_words = 0;
            CUTE_UNROLL
            for (uint32_t i = 0; i < TILE_SIZE / NUM_BF16_PER_LOAD; ++i) {
              tile_words ^= *(const uint32_t*)(cached_q + local_tile_idx * TILE_SIZE +
                                               i * NUM_BF16_PER_LOAD + NUM_BF16_PER_LOAD - 2);
            }
            q_load_dep = tile_words & q_zero;
          }
          if (local_tile_idx == 3 && tile_idx == D_VO / TILE_SIZE - 1) {
            CUTE_UNROLL
            for (uint32_t j = 0; j < TILE_SIZE; j += 2) {
              float2 x =
                  bf16x2_to_float2(*(const nv_bfloat162*)(cached_q + local_tile_idx * TILE_SIZE + j));
              float cur_cos = __shfl_sync(0xFFFFFFFFu, cached_cos[1], j / 2);
              float cur_sin = __shfl_sync(0xFFFFFFFFu, cached_sin[1], j / 2);
              float2 y = apply_rope(x, cur_cos, cur_sin);
#if HLSE_FM_FP16
              *(__half2*)(cached_q + local_tile_idx * TILE_SIZE + j) = __float22half2_rn(y);
#else
              *(nv_bfloat162*)(cached_q + local_tile_idx * TILE_SIZE + j) =
                  nv_bfloat162{__float2bfloat16_rn(y.x), __float2bfloat16_rn(y.y)};
#endif
            }
          } else if constexpr (HLSE_FM_FP16 != 0) {
            CUTE_UNROLL
            for (uint32_t j = 0; j < TILE_SIZE; j += 2) {
              float2 x =
                  bf16x2_to_float2(*(const nv_bfloat162*)(cached_q + local_tile_idx * TILE_SIZE + j));
              *(__half2*)(cached_q + local_tile_idx * TILE_SIZE + j) = __float22half2_rn(x);
            }
          }
        }

        smem.bar_tQ_empty.wait(cur_job.job_idx_mod_2 ^ 1u);
        ku::tcgen05_after_thread_sync();

        static constexpr uint32_t NUM_CACHED_UINT32 = NUM_CACHED_Q_ELEMS_PER_THREAD / 2;
        ku::tmem_st_32dp32bNx<NUM_CACHED_UINT32 / 2>(tmem_cols::Q, cached_q);
        ku::tmem_st_32dp32bNx<NUM_CACHED_UINT32 / 2>(
            tmem_cols::Q + NUM_CACHED_UINT32 / 2, cached_q + NUM_CACHED_UINT32 / 2 * 2);
        cutlass::arch::fence_view_async_tmem_store();

        ku::tcgen05_before_thread_sync();
        arrive_on_cta0_barrier(smem.bar_tQ_full);
      };

      auto store_o = [&](const OuterloopArgs& cur_job, const bool& is_last_job) {
        smem.bar_li_mi_full.wait(cur_job.job_idx_mod_2);
        float mi = smem.rowwise_mi_buf[idx_in_warpgroup % H_Q_PER_CTA];
        float li =
            smem.rowwise_li_buf[idx_in_warpgroup] + smem.rowwise_li_buf[idx_in_warpgroup ^ 64];
        smem.bar_li_mi_empty.arrive();

        uint32_t head_idx = idx_in_warpgroup % H_Q_PER_CTA;
        float attn_sink = smem.s_sink[head_idx];
        float output_scale = li == 0.0f ? 0.0f : __fdividef(1.0f, li + exp2f(attn_sink - mi));

        smem.bar_tO_full.wait(cur_job.job_idx_mod_2);
        ku::tcgen05_after_thread_sync();

        static constexpr uint32_t MMA_ATOM_N = 256;
        static constexpr uint32_t NUM_MMA_ATOMS = D_VO / MMA_ATOM_N;
        static constexpr uint32_t NUM_O_TMEM_COLS_PER_ATOM = MMA_ATOM_N / FOLD_FACTOR;
        static constexpr uint32_t EPILOGUE_TILE_SIZE = O_QUANT_TILE_SIZE;
        static constexpr uint32_t NUM_EPILOGUE_TILES_PER_ATOM =
            NUM_O_TMEM_COLS_PER_ATOM / EPILOGUE_TILE_SIZE;
        static constexpr uint32_t OUTPUT_SAVE_AS_SCALE_GRAN = 32;

        uint32_t wv_group_idx = head_idx / WV_GROUP_SIZE;
        uint32_t head_idx_in_wv_group = head_idx % WV_GROUP_SIZE;
        const uint64_t aligned_m = static_cast<uint64_t>((params.tokens + 127) & ~127);

        auto finish_tile = [&](const uint32_t mma_atom_idx,
                               const uint32_t epilogue_tile_idx_in_atom,
                               float (&output)[EPILOGUE_TILE_SIZE],
                               const float reduce_result_by_tmem_ld) {
          bool should_perform_rope =
              mma_atom_idx + 1 == NUM_MMA_ATOMS &&
              epilogue_tile_idx_in_atom >=
                  NUM_EPILOGUE_TILES_PER_ATOM - D_ROPE / EPILOGUE_TILE_SIZE &&
              warp_idx >= (FOLD_FACTOR - 1) * (H_Q_PER_CTA / 32);
          if (should_perform_rope) {
            CUTE_UNROLL
            for (uint32_t j = 0; j < EPILOGUE_TILE_SIZE; j += 2) {
              float2 x = *(float2*)(output + j);
              uint32_t src_lane =
                  j / 2 +
                  (epilogue_tile_idx_in_atom + 1 == NUM_EPILOGUE_TILES_PER_ATOM
                       ? EPILOGUE_TILE_SIZE / 2
                       : 0);
              float cur_cos = __shfl_sync(0xFFFFFFFFu, cached_cos[0], src_lane);
              float cur_sin = __shfl_sync(0xFFFFFFFFu, cached_sin[0], src_lane);
              *(float2*)(output + j) = apply_rope(x, cur_cos, cur_sin);
            }
          }

          float output_abs_max;
          if (!IS_TMEM_LD_WITH_RED_AVAILABLE || should_perform_rope) {
            output_abs_max = get_max<EPILOGUE_TILE_SIZE, true>(output) * output_scale;
          } else {
            output_abs_max = reduce_result_by_tmem_ld * output_scale;
          }
          output_abs_max = max(O_QUANT_CLAMP_MIN_VALUE, output_abs_max);
          float sf = output_abs_max / 448.0f;
          uint32_t sf_as_uint32 = *reinterpret_cast<uint32_t*>(&sf);
          int32_t exp_sf = (int32_t)((sf_as_uint32 - 1u) >> 23) + (1 - 127);
          uint32_t sf_inv_as_uint32 = static_cast<uint32_t>(127 - exp_sf) << 23;
          float sf_inv = *reinterpret_cast<float*>(&sf_inv_as_uint32);
          float cur_multiplier = output_scale * sf_inv;
          float2 cur_multiplier_float2 = float2{cur_multiplier, cur_multiplier};

          fp8_e4m3 tile_fp8[EPILOGUE_TILE_SIZE];
          CUTE_UNROLL
          for (uint32_t j = 0; j < EPILOGUE_TILE_SIZE; j += 2) {
            float2 x = *(float2*)(output + j);
            x = ku::float2_mul(x, cur_multiplier_float2);
            *(__nv_fp8x2_storage_t*)(tile_fp8 + j) = __nv_cvt_float2_to_fp8x2(
                x, __NV_SATFINITE, __nv_fp8_interpretation_t::__NV_E4M3);
          }

          uint32_t head_dim_idx_base =
              mma_atom_idx * MMA_ATOM_N + (warp_idx / (H_Q_PER_CTA / 32)) * (MMA_ATOM_N / FOLD_FACTOR);
          uint32_t head_dim_idx = head_dim_idx_base + epilogue_tile_idx_in_atom * EPILOGUE_TILE_SIZE;
          uint32_t sf_block_idx =
              head_idx_in_wv_group + (head_dim_idx / OUTPUT_SAVE_AS_SCALE_GRAN) * WV_GROUP_SIZE;
          uint32_t sf_byte = static_cast<uint32_t>(static_cast<uint8_t>(exp_sf + 127));

          if (params.o_scale_mn_u32) {
            // Lanes 4*k + {0,1,2,3} share (wv_group_idx, head_dim_idx) with consecutive
            // head_idx_in_wv_group = 4*k + {0,1,2,3}, so pack 4 E8M0 bytes into 1 U32 store.
            uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, sf_byte, 1);
            uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, sf_byte, 2);
            uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, sf_byte, 3);
            if ((lane_idx & 3u) == 0u) {
              uint32_t packed = (sf_byte & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) |
                                ((b3 & 0xFFu) << 24);
              uint32_t k_u32 = wv_group_idx * 32u + (sf_block_idx >> 2);
              params.out_sf_u32[(uint64_t)k_u32 * aligned_m + (uint64_t)cur_job.s_q_idx] = packed;
              if (cur_job.s_q_idx == 0) {
                for (uint64_t p = static_cast<uint64_t>(params.tokens); p < aligned_m; ++p) {
                  params.out_sf_u32[(uint64_t)k_u32 * aligned_m + p] = 0x7F7F7F7Fu;
                }
              }
            }
          } else {
            params.out_sf_u8[(uint64_t)cur_job.s_q_idx * 1024u + wv_group_idx * 128u +
                             sf_block_idx] = static_cast<uint8_t>(sf_byte);
          }

          KU_STG_256(
              params.out_fp8 + (uint64_t)cur_job.s_q_idx * (H_Q * D_VO) +
                  wv_group_idx * (WV_GROUP_SIZE * D_VO) + head_idx_in_wv_group * 32 +
                  head_dim_idx * WV_GROUP_SIZE,
              tile_fp8,
              "no_allocate",
              "evict_first");
        };

#pragma unroll 1
        for (uint32_t mma_atom_idx = 0; mma_atom_idx < NUM_MMA_ATOMS; ++mma_atom_idx)
#pragma unroll 1
          for (uint32_t epilogue_tile_idx_in_atom = 0;
               epilogue_tile_idx_in_atom < NUM_EPILOGUE_TILES_PER_ATOM;
               ++epilogue_tile_idx_in_atom) {
            const bool is_last_tile = mma_atom_idx + 1 == NUM_MMA_ATOMS &&
                                      epilogue_tile_idx_in_atom + 1 == NUM_EPILOGUE_TILES_PER_ATOM;
            uint32_t tmem_col_base = tmem_cols::O + mma_atom_idx * NUM_O_TMEM_COLS_PER_ATOM +
                                     epilogue_tile_idx_in_atom * EPILOGUE_TILE_SIZE;
            float output[EPILOGUE_TILE_SIZE];
            float reduce_result_by_tmem_ld = 0.0f;
            if constexpr (IS_TMEM_LD_WITH_RED_AVAILABLE) {
              ku::tmem_ld_red_32dp32bNx<EPILOGUE_TILE_SIZE, true, true, true>(
                  tmem_col_base, output, reduce_result_by_tmem_ld);
            } else {
              ku::tmem_ld_32dp32bNx<EPILOGUE_TILE_SIZE>(tmem_col_base, output);
            }
            cutlass::arch::fence_view_async_tmem_load();

            if (is_last_tile) {
              ku::tcgen05_before_thread_sync();
              if (!is_last_job) {
                arrive_on_cta0_barrier(smem.bar_tO_empty);
              }
            }
            finish_tile(mma_atom_idx, epilogue_tile_idx_in_atom, output, reduce_result_by_tmem_ld);
          }
      };

      OuterloopArgs cur_job = get_first_job();
      load_q_and_save_to_tmem(cur_job);
      do {
        OuterloopArgs next_job = get_next_job(cur_job);
        shift_cached_cos_and_cached_sin();
        if (next_job.is_valid) {
          load_q_and_save_to_tmem(next_job);
        }
        store_o(cur_job, !next_job.is_valid);
        cur_job = next_job;
      } while (cur_job.is_valid);

      NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);
      if (warp_idx == 0) {
        AllocatorT().free(0, 512);
        if (elect_one_sync()) {
          asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
        }
      }
    } else if (warpgroup_idx == 3) {
      cutlass::arch::warpgroup_reg_alloc<WG3_REGS>();

      OuterloopArgs cur_job = get_first_job();
      uint32_t local_warp_idx = warp_idx - 12;
      const uint32_t token_slice = local_warp_idx >= 2 ? 1u : 0u;
      ElemT* sS_base = smem.s + token_slice * (H_Q_PER_CTA * (B_TOPK / FOLD_FACTOR)) +
                       (idx_in_warpgroup % H_Q_PER_CTA) * 8;
      RingBufferState rs;
      do {
        static constexpr uint32_t NUM_ELEMS_PER_THREAD = B_TOPK * H_Q_PER_CTA / 128;
        float mi = MAX_INIT_VAL;
        float li = 0.0f;
        float real_mi = -CUDART_INF_F;
        float score_multiplier = params.sm_scale_div_log2;

        smem.bar_tQ_empty.arrive();

        CUTE_NO_UNROLL
        for (uint32_t kv_block_idx = 0; kv_block_idx < cur_job.num_kv_blocks; ++kv_block_idx) {
          auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDICES_BUFS>();
          auto [p_buf_idx, p_bar_phase] = rs.get<NUM_P_BUFS>();
          smem.bar_tP_full[p_buf_idx].wait(p_bar_phase);
          smem.bar_indices_full[indices_buf_idx].wait(indices_bar_phase);
          ku::tcgen05_after_thread_sync();

          float p[NUM_ELEMS_PER_THREAD];
          retrieve_mask_and_reduce_p<
              H_Q_PER_CTA,
              NUM_ELEMS_PER_THREAD,
              barrier_ids::WG3_WARP02_SYNC,
              barrier_ids::WG3_WARP13_SYNC>(
              tmem_cols::get_p(p_buf_idx),
              (char*)&smem.is_k_valid[indices_buf_idx],
              local_warp_idx,
              lane_idx,
              [&]() {},
              smem.p_exchange_buf,
              p);

          float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
          cur_pi_max *= score_multiplier;

          smem.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
          NamedBarrier::arrive_and_wait(
              32 * FOLD_FACTOR, barrier_ids::WG3_WARP02_SYNC + (local_warp_idx & 1));
          smem.bar_indices_empty[indices_buf_idx].arrive();
          CUTE_UNROLL
          for (uint32_t g = 1; g < FOLD_FACTOR; ++g) {
            cur_pi_max = max(cur_pi_max, smem.rowwise_max_buf[idx_in_warpgroup ^ (g * H_Q_PER_CTA)]);
          }
          real_mi = max(real_mi, cur_pi_max);
          bool should_scale_o = __any_sync(0xffffffffu, cur_pi_max - mi > 6.0f);

          float new_max, scale_for_old;
          if (!should_scale_o) {
            scale_for_old = 1.0f;
            new_max = mi;
          } else {
            new_max = max(cur_pi_max, mi);
            scale_for_old = exp2f(mi - new_max);
          }
          mi = new_max;

#if HLSE_FM_FP16
          __half s[NUM_ELEMS_PER_THREAD];
          float cur_sum =
              get_s_from_p_f16<NUM_ELEMS_PER_THREAD>((__half2*)s, p, score_multiplier, new_max);
#else
          nv_bfloat16 s[NUM_ELEMS_PER_THREAD];
          float cur_sum =
              get_s_from_p<NUM_ELEMS_PER_THREAD>((nv_bfloat162*)s, p, score_multiplier, new_max);
#endif
          li = fmaf(li, scale_for_old, cur_sum);

          smem.bar_SO_empty.wait(rs.get<1>().second ^ 1u);
          CUTE_UNROLL
          for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; ++i) {
            ku::st_shared(sS_base + i * 8 * H_Q_PER_CTA, *(__int128_t*)(s + i * 8));
          }

          if (kv_block_idx > 0 && should_scale_o) {
            ku::tcgen05_after_thread_sync();
            rescale_O<D_VO / FOLD_FACTOR, 32, tmem_cols::O>(scale_for_old);
            ku::tcgen05_before_thread_sync();
          }

          fence_view_async_shared();
          ku::tcgen05_before_thread_sync();
          arrive_on_cta0_barrier(smem.bar_SO_full);
          rs.update();
        }

        if (real_mi == -CUDART_INF_F) {
          li = 0.0f;
          mi = -CUDART_INF_F;
        }

        smem.bar_li_mi_empty.wait(cur_job.job_idx_mod_2 ^ 1u);
        if (local_warp_idx < H_Q_PER_CTA / 32) {
          smem.rowwise_mi_buf[idx_in_warpgroup] = mi;
        }
        smem.rowwise_li_buf[idx_in_warpgroup] = li;
        smem.bar_li_mi_full.arrive();

        cur_job = get_next_job(cur_job);
      } while (cur_job.is_valid);
    } else if (warpgroup_idx == 2) {
      cutlass::arch::warpgroup_reg_dealloc<WG2_REGS>();
      if (warp_idx == 8 && elect_one_sync()) {
        // Adaptive MMA warp (1:1 from FlashMLA core_attn/kernel.cuh)
        auto tiled_mma_qk = TiledMMA_QK{};
        auto tiled_mma_sv = TiledMMA_SV{};
        Tensor tQ = tiled_mma_qk.get_slice(_0{}).make_fragment_A(
            partition_shape_A(tiled_mma_qk, Shape<Int<H_Q_PER_CTA>, Int<D_QK / NUM_MRGEMM_RAILS>>{}));
        Tensor tP = partition_fragment_C(
            tiled_mma_qk, Shape<Int<H_Q_PER_CTA>, Int<B_TOPK * NUM_MRGEMM_RAILS>>{});
        Tensor sS = make_tensor(
            make_smem_ptr(smem.s), ku::make_umma_canonical_k_major_layout<H_Q_PER_CTA, B_TOPK, 0>());
        Tensor tO = partition_fragment_C(tiled_mma_sv, Shape<Int<H_Q_PER_CTA>, Int<D_VO>>{});
        tQ.data().get() = tmem_cols::Q;
        tO.data().get() = tmem_cols::O;

        RingBufferState rs_qk, rs_sv;
        auto issue_qk = [&](const OuterloopArgs& job, uint32_t kv_block_idx) {
          auto kv_slot_idx = rs_qk.get<NUM_KV_SLOTS>().first;
          Tensor sK = make_tensor(
              make_smem_ptr(smem.kv_slots[kv_slot_idx]),
              ku::make_umma_canonical_k_major_layout<
                  B_TOPK * NUM_MRGEMM_RAILS, D_QK / NUM_MRGEMM_RAILS, 128>());
          auto p_buf_idx = rs_qk.get<NUM_P_BUFS>().first;
          tP.data().get() = tmem_cols::get_p(p_buf_idx);

          ku::tcgen05_after_thread_sync();
          ku::utcmma_ts(tiled_mma_qk, tQ, sK, tP, true);
          umma_arrive_on_every_cta(smem.bar_tP_full[p_buf_idx]);

          if (kv_block_idx == job.num_kv_blocks - 1) {
            umma_arrive_on_every_cta(smem.bar_tQ_empty);
          }
          rs_qk.update();
        };

        auto issue_sv = [&](const OuterloopArgs& job, uint32_t kv_block_idx) {
          auto kv_slot_idx = rs_sv.get<NUM_KV_SLOTS>().first;
          Tensor sV = make_tensor(
              make_smem_ptr(smem.kv_slots[kv_slot_idx]),
              ku::make_umma_canonical_mn_major_layout<D_VO, B_TOPK, 128>());
          ku::tcgen05_after_thread_sync();
          ku::utcmma_ss(tiled_mma_sv, sS, sV, tO, kv_block_idx == 0);
          umma_arrive_on_every_cta(smem.bar_kv_slot_empty[kv_slot_idx]);
          umma_arrive_on_every_cta(smem.bar_SO_empty);
          if (kv_block_idx == job.num_kv_blocks - 1) {
            umma_arrive_on_every_cta(smem.bar_tO_full);
          }
          rs_sv.update();
        };

        OuterloopArgs qk_job = get_first_job();
        OuterloopArgs sv_job = qk_job;
        uint32_t qk_block_idx = 0, sv_block_idx = 0;
        uint32_t num_qk_issued = 0, num_sv_issued = 0;
        uint32_t qk_job_idx = 0, sv_job_idx = 0;
        bool qk_all_done = false;
        bool kv_slot_full_arrived = false;
        while (!qk_all_done || num_sv_issued < num_qk_issued) {
          if (num_sv_issued < num_qk_issued &&
              smem.bar_SO_full.test_wait(rs_sv.get<1>().second) &&
              (sv_block_idx > 0 || smem.bar_tO_empty.test_wait(sv_job.job_idx_mod_2 ^ 1u))) {
            issue_sv(sv_job, sv_block_idx);
            ++num_sv_issued;
            if (++sv_block_idx == sv_job.num_kv_blocks) {
              sv_block_idx = 0;
              ++sv_job_idx;
              sv_job = qk_job;
            }
            continue;
          }
          if (!qk_all_done && num_qk_issued <= num_sv_issued + 1 &&
              (qk_block_idx > 0 || sv_job_idx == qk_job_idx)) {
            auto [kv_slot_idx, kv_bar_phase] = rs_qk.get<NUM_KV_SLOTS>();
            if (!kv_slot_full_arrived) {
              kv_slot_full_arrived = true;
              smem.bar_kv_slot_full[kv_slot_idx].arrive();
            }
            bool ready = smem.bar_kv_slot_full[kv_slot_idx].test_wait(kv_bar_phase);
            if (ready && qk_block_idx == 0) {
              ready = smem.bar_tQ_full.test_wait(qk_job.job_idx_mod_2);
            }
            if (ready) {
              issue_qk(qk_job, qk_block_idx);
              kv_slot_full_arrived = false;
              ++num_qk_issued;
              if (++qk_block_idx == qk_job.num_kv_blocks) {
                qk_block_idx = 0;
                ++qk_job_idx;
                qk_job = get_next_job(qk_job);
                qk_all_done = !qk_job.is_valid;
              }
            }
          }
        }
      } else if (warp_idx == 9 && elect_one_sync()) {
        // CLC warp
        bool phase = 0;
        while (true) {
          smem.bar_clc_empty.wait(phase ^ 1u);
          ku::issue_clc_query_multicast_cluster_all(smem.bar_clc_full, smem.clc_response_obj);
          smem.bar_clc_full.arrive_and_expect_tx(sizeof(smem.clc_response_obj));

          smem.bar_clc_full.wait(phase & 1u);
          ku::CLCResult clc_result = ku::get_clc_query_response<true>(smem.clc_response_obj);
          arrive_on_cta0_barrier(smem.bar_clc_empty);
          if (!clc_result.is_valid) {
            break;
          }
          phase ^= 1u;
        }
      } else if (warp_idx == 10) {
        // HLSE 16-plane page-table resolver -> `decode_tma_coords` (or `decode_kv_offsets`) + `is_k_valid`.
        // `find_request` and the 3-page window table cache run here exclusively (never in WG0/1/3).
        OuterloopArgs cur_job = get_first_job();
        RingBufferState rs;
        static constexpr uint32_t NUM_INDICES_PER_THREAD = B_TOPK / 32;  // 2

        do {
          int32_t req = (lane_idx == 0)
                            ? find_request(params.offsets, params.requests,
                                           static_cast<int32_t>(cur_job.s_q_idx))
                            : 0;
          req = __shfl_sync(0xFFFFFFFFu, req, 0);
          const int32_t* req_table =
              params.tables + static_cast<int64_t>(req) * params.pitch;
          const int32_t* tok_list =
              HAS_FP4_KV ? (params.list + static_cast<int64_t>(cur_job.s_q_idx) * HLSE_FM_TOPK)
                         : nullptr;

          int32_t base_pgi = (cur_job.pos >= 0)
                                 ? (cur_job.wstart / static_cast<int32_t>(HLSE_FM_PAGE))
                                 : 0;
          // Cache the first 128 request pages (0..8,192 tokens) in 4 coalesced warp loads so
          // both window and sparse blocks resolve page tables via 1-cycle __shfl_sync with zero
          // dependent global loads up to 8K context (with full pitch fallback for > 8K / 1M+).
          int32_t pg_cache[4];
          CUTE_UNROLL
          for (uint32_t b = 0; b < 4u; ++b) {
            int32_t pgi_b = static_cast<int32_t>(b * 32u + lane_idx);
            pg_cache[b] =
                (cur_job.pos >= 0 &&
                 static_cast<uint32_t>(pgi_b) < static_cast<uint32_t>(params.pitch))
                    ? ld_g_i32(req_table + pgi_b)
                    : -1;
          }
          int32_t win_pg_lane = -1;
          int32_t win_pg32 = -1;
          if (cur_job.pos >= 0 && base_pgi >= 96) {
            win_pg_lane =
                (static_cast<uint32_t>(base_pgi + static_cast<int32_t>(lane_idx)) <
                 static_cast<uint32_t>(params.pitch))
                    ? ld_g_i32(req_table + base_pgi + static_cast<int32_t>(lane_idx))
                    : -1;
            int32_t w32 =
                (lane_idx == 0u &&
                 static_cast<uint32_t>(base_pgi + 32) < static_cast<uint32_t>(params.pitch))
                    ? ld_g_i32(req_table + base_pgi + 32)
                    : -1;
            win_pg32 = __shfl_sync(0xFFFFFFFFu, w32, 0);
          }

          auto load_sparse_grps = [&](uint32_t sp_blk, int32_t (&dst)[NUM_INDICES_PER_THREAD]) {
            CUTE_UNROLL
            for (uint32_t i = 0; i < NUM_INDICES_PER_THREAD; ++i) {
              int32_t idx = static_cast<int32_t>(sp_blk * B_TOPK + i * 32u + lane_idx);
              dst[i] = (idx < cur_job.nent) ? ld_g_i32(tok_list + idx) : -1;
            }
          };

          // Prefetch sparse block 0's tok_list entries while the window blocks run so Warp 10
          // hides global tok_list latency completely behind TMA + Dequant + UMMA.
          int32_t prefetched_grps[NUM_INDICES_PER_THREAD] = {-1, -1};
          if constexpr (HAS_FP4_KV) {
            if (cur_job.win_blocks < cur_job.num_kv_blocks) {
              load_sparse_grps(0u, prefetched_grps);
            }
          }

          CUTE_NO_UNROLL
          for (uint32_t kv_block_idx = 0; kv_block_idx < cur_job.num_kv_blocks; ++kv_block_idx) {
            auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDICES_BUFS>();
            smem.bar_indices_empty[indices_buf_idx].wait(indices_bar_phase ^ 1u);

            const bool is_win = (kv_block_idx < cur_job.win_blocks);
            int32_t cur_grps[NUM_INDICES_PER_THREAD];
            if constexpr (HAS_FP4_KV) {
              if (!is_win) {
                CUTE_UNROLL
                for (uint32_t i = 0; i < NUM_INDICES_PER_THREAD; ++i) {
                  cur_grps[i] = prefetched_grps[i];
                }
                if (kv_block_idx + 1u < cur_job.num_kv_blocks) {
                  load_sparse_grps(kv_block_idx + 1u - cur_job.win_blocks, prefetched_grps);
                }
              }
            }
            CUTE_UNROLL
            for (uint32_t i = 0; i < NUM_INDICES_PER_THREAD; ++i) {
              uint32_t row = i * 32u + lane_idx;
              int32_t pg = -1;
              int32_t slot = 0;
              if (is_win) {
                int32_t src = cur_job.wstart + static_cast<int32_t>(kv_block_idx * B_TOPK + row);
                int32_t pgi = (cur_job.pos >= 0) ? (src / static_cast<int32_t>(HLSE_FM_PAGE)) : 0;
                int32_t dp = pgi - base_pgi;
                // Keep __shfl_sync warp-convergent across all 32 lanes even on tail blocks.
                int32_t lane_sel = pgi & 31;
                int32_t c0 = __shfl_sync(0xFFFFFFFFu, pg_cache[0], lane_sel);
                int32_t c1 = __shfl_sync(0xFFFFFFFFu, pg_cache[1], lane_sel);
                int32_t c2 = __shfl_sync(0xFFFFFFFFu, pg_cache[2], lane_sel);
                int32_t c3 = __shfl_sync(0xFFFFFFFFu, pg_cache[3], lane_sel);
                int32_t w_pg = __shfl_sync(0xFFFFFFFFu, win_pg_lane, dp & 31);
                if (cur_job.pos >= 0 && src <= cur_job.pos) {
                  if (static_cast<uint32_t>(pgi) < 128u) {
                    pg = (pgi < 64) ? ((pgi < 32) ? c0 : c1) : ((pgi < 96) ? c2 : c3);
                  } else if (base_pgi >= 96 && static_cast<uint32_t>(dp) < 32u) {
                    pg = w_pg;
                  } else if (base_pgi >= 96 && dp == 32) {
                    pg = win_pg32;
                  } else if (static_cast<uint32_t>(pgi) < static_cast<uint32_t>(params.pitch)) {
                    pg = ld_g_i32(req_table + pgi);
                  }
                  slot = src % static_cast<int32_t>(HLSE_FM_PAGE);
                }
              } else if constexpr (HAS_FP4_KV) {
                int32_t grp = cur_grps[i];
                int32_t src =
                    (grp >= 0) ? (grp * static_cast<int32_t>(HLSE_FM_RATIO) + (HLSE_FM_RATIO - 1))
                               : 0;
                int32_t pgi = src / static_cast<int32_t>(HLSE_FM_PAGE);
                int32_t lane_sel = pgi & 31;
                int32_t c0 = __shfl_sync(0xFFFFFFFFu, pg_cache[0], lane_sel);
                int32_t c1 = __shfl_sync(0xFFFFFFFFu, pg_cache[1], lane_sel);
                int32_t c2 = __shfl_sync(0xFFFFFFFFu, pg_cache[2], lane_sel);
                int32_t c3 = __shfl_sync(0xFFFFFFFFu, pg_cache[3], lane_sel);
                if (grp >= 0) {
                  if (static_cast<uint32_t>(pgi) < 128u) {
                    pg = (pgi < 64) ? ((pgi < 32) ? c0 : c1) : ((pgi < 96) ? c2 : c3);
                  } else if (static_cast<uint32_t>(pgi) < static_cast<uint32_t>(params.pitch)) {
                    pg = ld_g_i32(req_table + pgi);
                  }
                  slot = src % static_cast<int32_t>(HLSE_FM_PAGE);
                }
              }
#if HLSE_FM_TMA_GATHER4
              // Invalid rows encode `-1` -> hardware TMA OOB zero-fill of the entire 528B/304B box.
              int32_t coord = (pg >= 0) ? (pg * params.page_stride_128 + slot * params.row_stride_128)
                                        : -1;
              smem.decode_tma_coords[indices_buf_idx][row] = coord;
              uint32_t mask = __ballot_sync(0xFFFFFFFFu, coord >= 0);
#else
              int64_t byte_off = -1;
              if (pg >= 0) {
                byte_off = static_cast<int64_t>(pg) * params.page_stride_bytes +
                           static_cast<int64_t>(slot) * params.width_bytes +
                           (is_win ? params.window_off_bytes : params.entry_off_bytes);
              }
              smem.decode_kv_offsets[indices_buf_idx][row] = byte_off;
              uint32_t mask = __ballot_sync(0xFFFFFFFFu, byte_off >= 0);
#endif
              if (lane_idx == 0) {
                *((uint32_t*)smem.is_k_valid[indices_buf_idx] + i) = mask;
              }
            }

            smem.bar_indices_full[indices_buf_idx].arrive();
            rs.update();
          }

          cur_job = get_next_job(cur_job);
        } while (cur_job.is_valid);
#if HLSE_FM_TMA_GATHER4
      } else if (warp_idx == 11 && elect_one_sync()) {
        // 1:1 FlashMLA single-thread TMA KV gather front: 16 `tma_gather4`s/block fetch full 528B
        // (FP8+scales) or 288B->304B (FP4+scales) directly into verbatim `RAW_TOKEN_SMEM_STRIDE`
        // (0 `cp.async.cg`, 0 `__syncwarp`, `bar_raw_kv_full.init(1)`).
        RingBufferState rs;
        auto issue_front = [&](const OuterloopArgs& job, uint32_t kv_block_idx) {
          uint32_t raw_buf = rs.get<NUM_RAW_BARS>().first;
          auto [kv_slot_idx, kv_bar_phase] = rs.get<NUM_KV_SLOTS>();
          smem.bar_kv_slot_empty[kv_slot_idx].wait(kv_bar_phase ^ 1u);
          auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDICES_BUFS>();
          smem.bar_indices_full[indices_buf_idx].wait(indices_bar_phase);

          uint8_t* slot_base = (uint8_t*)smem.kv_slots[kv_slot_idx];
          const bool is_win = (kv_block_idx < job.win_blocks);
          const int4* coords =
              reinterpret_cast<const int4*>(smem.decode_tma_coords[indices_buf_idx]);
          if (!HAS_FP4_KV || is_win) {
            smem.bar_raw_kv_full[raw_buf].arrive_and_expect_tx(
                B_TOPK * OrigFormatCta::RAW_TOKEN_SMEM_STRIDE);
            CUTE_NO_UNROLL
            for (uint32_t burst = 0; burst < 2; ++burst) {
              int4 bc[8];
              CUTE_UNROLL
              for (uint32_t i = 0; i < 8; ++i) bc[i] = coords[burst * 8 + i];
              CUTE_UNROLL
              for (uint32_t i = 0; i < 8; ++i) {
                uint32_t grp = burst * 8 + i;
                ku::tma_gather4(&tma_params.win_map, smem.bar_raw_kv_full[raw_buf],
                                slot_base + grp * RAW_KV_GROUP_BYTES, 0, bc[i],
                                static_cast<int64_t>(TMA::CacheHintSm90::EVICT_NORMAL));
              }
            }
          } else {
            smem.bar_raw_kv_full[raw_buf].arrive_and_expect_tx(
                B_TOPK * ExtraFormatCta::RAW_TOKEN_SMEM_STRIDE);
            CUTE_NO_UNROLL
            for (uint32_t burst = 0; burst < 2; ++burst) {
              int4 bc[8];
              CUTE_UNROLL
              for (uint32_t i = 0; i < 8; ++i) bc[i] = coords[burst * 8 + i];
              CUTE_UNROLL
              for (uint32_t i = 0; i < 8; ++i) {
                uint32_t grp = burst * 8 + i;
                ku::tma_gather4(&tma_params.src_map, smem.bar_raw_kv_full[raw_buf],
                                slot_base + grp * RAW_KV_GROUP_BYTES, 0, bc[i],
                                static_cast<int64_t>(TMA::CacheHintSm90::EVICT_NORMAL));
              }
            }
          }
          smem.bar_indices_empty[indices_buf_idx].arrive();
          rs.update();
        };
#else
      } else if (warp_idx == 11) {
        // Pure `cp.async.cg` fallback when KV plane strides are not 128B-aligned.
        RingBufferState rs;
        auto issue_front = [&](const OuterloopArgs& job, uint32_t kv_block_idx) {
          uint32_t raw_buf = rs.get<NUM_RAW_BARS>().first;
          auto [kv_slot_idx, kv_bar_phase] = rs.get<NUM_KV_SLOTS>();
          smem.bar_kv_slot_empty[kv_slot_idx].wait(kv_bar_phase ^ 1u);
          auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDICES_BUFS>();
          smem.bar_indices_full[indices_buf_idx].wait(indices_bar_phase);

          uint8_t* slot_base = (uint8_t*)smem.kv_slots[kv_slot_idx];
          const bool is_win = (kv_block_idx < job.win_blocks);
          const int64_t* offs = smem.decode_kv_offsets[indices_buf_idx];
          if (!HAS_FP4_KV || is_win) {
            const uint8_t* plane = params.win_plane_u8;
            CUTE_NO_UNROLL
            for (uint32_t row = 0; row < B_TOPK; ++row) {
              int64_t off = offs[row];
              uint32_t dst_row = cute::cast_smem_ptr_to_uint(
                  slot_base + (row >> 2) * RAW_KV_GROUP_BYTES +
                  (row & 3u) * OrigFormatCta::RAW_TOKEN_SMEM_STRIDE);
              const uint8_t* src_row = (off >= 0) ? (plane + off) : plane;
              int src_sz = (off >= 0) ? 16 : 0;
              cp_async_cg_16_l2_256b(dst_row + lane_idx * 16u, src_row + lane_idx * 16u, src_sz);
              if (lane_idx == 0) {
                cp_async_cg_16_l2_256b(dst_row + 512u, src_row + 512u, src_sz);
              }
            }
          } else {
            const uint8_t* plane = params.src_plane_u8;
            const uint32_t half = lane_idx >> 4;
            const uint32_t sub = lane_idx & 15u;
            CUTE_NO_UNROLL
            for (uint32_t g = 0; g < B_TOPK; g += 2) {
              uint32_t row = g + half;
              int64_t off = offs[row];
              uint32_t dst_row = cute::cast_smem_ptr_to_uint(
                  slot_base + (row >> 2) * RAW_KV_GROUP_BYTES +
                  (row & 3u) * ExtraFormatCta::RAW_TOKEN_SMEM_STRIDE);
              const uint8_t* src_row = (off >= 0) ? (plane + off) : plane;
              int src_sz = (off >= 0) ? 16 : 0;
              cp_async_cg_16_l2_256b(dst_row + sub * 16u, src_row + sub * 16u, src_sz);
              if (sub < 2u) {
                cp_async_cg_16_l2_256b(
                    dst_row + 256u + sub * 16u, src_row + 256u + sub * 16u, src_sz);
              }
            }
          }

          cutlass::arch::cpasync_barrier_arrive_noinc(
              reinterpret_cast<uint64_t const*>(&smem.bar_raw_kv_full[raw_buf]));
          smem.bar_indices_empty[indices_buf_idx].arrive();
          rs.update();
        };
#endif

        OuterloopArgs cur_job = get_first_job();
        issue_front(cur_job, 0);
        uint32_t issued_block_idx = 0;
        do {
          OuterloopArgs next_job;
          next_job.is_valid = false;
          CUTE_NO_UNROLL
          for (uint32_t kv_block_idx = 0; kv_block_idx < cur_job.num_kv_blocks; ++kv_block_idx) {
            if (issued_block_idx + 1 >= NUM_RAW_BARS) {
              auto [past_raw_buf, past_raw_phase] =
                  RingBufferState{issued_block_idx + 1 - NUM_RAW_BARS}.get<NUM_RAW_BARS>();
              smem.bar_wg1_past_raw[past_raw_buf].wait(past_raw_phase);
            }
            bool has_next = true;
            if (kv_block_idx + 1 == cur_job.num_kv_blocks) {
              next_job = get_next_job(cur_job);
              has_next = next_job.is_valid;
            }
            const OuterloopArgs& next_block_job =
                kv_block_idx + 1 < cur_job.num_kv_blocks ? cur_job : next_job;
            uint32_t next_block_idx =
                kv_block_idx + 1 < cur_job.num_kv_blocks ? kv_block_idx + 1 : 0;
            if (has_next) {
              issue_front(next_block_job, next_block_idx);
            }
            ++issued_block_idx;
          }
          cur_job = next_job;
        } while (cur_job.is_valid);
      }
    } else if (warpgroup_idx == 1) {
      cutlass::arch::warpgroup_reg_alloc<WG1_REGS>();
      uint32_t local_warp_idx = warp_idx - 4;
      DequantRows dq_rows(smem, local_warp_idx, lane_idx);
      RingBufferState rs_back;
      OuterloopArgs cur_job = get_first_job();
      do {
        OuterloopArgs next_job;
        next_job.is_valid = false;
        CUTE_NO_UNROLL
        for (uint32_t kv_block_idx = 0; kv_block_idx < cur_job.num_kv_blocks; ++kv_block_idx) {
          auto [raw_buf, raw_bar_phase] = rs_back.get<NUM_RAW_BARS>();
          smem.bar_raw_kv_full[raw_buf].wait(raw_bar_phase);
          if (elect_one_sync()) {
            smem.bar_wg1_past_raw[raw_buf].arrive();
          }
          if (kv_block_idx + 1 == cur_job.num_kv_blocks) {
            next_job = get_next_job(cur_job);
          }
          auto [indices_buf_idx, indices_bar_phase] = rs_back.get<NUM_INDICES_BUFS>();
          auto [kv_slot_idx, kv_bar_phase] = rs_back.get<NUM_KV_SLOTS>();
          dq_rows.run_block(kv_block_idx < cur_job.win_blocks, kv_slot_idx, indices_buf_idx);
          rs_back.update();
        }
        cur_job = next_job;
      } while (cur_job.is_valid);
    }
#else
    if (cute::thread0()) {
      CUTE_INVALID_CONTROL_PATH("flashmla_v41_h64_sm100 requires sm_100a");
    }
#endif
  }
};

using ActiveKernel = Kernel<(HLSE_FM_TOPK > 0)>;

__global__ void __launch_bounds__(ActiveKernel::NUM_THREADS, 1)
    hlse_flashmla_v41_h64_kernel(
        __grid_constant__ const HlseKernelParams params,
        __grid_constant__ const HlseTmaParams tma_params) {
  ActiveKernel::devfunc(params, tma_params);
}

cudaError_t ensure_smem_configured() {
  using K = ActiveKernel;
  constexpr int kSmemSize = static_cast<int>(sizeof(K::SharedMemoryPlan));
  int dev = 0;
  cudaError_t dev_err = cudaGetDevice(&dev);
  if (dev_err != cudaSuccess) {
    return dev_err;
  }
  static std::atomic<uint64_t> ready_mask{0};
  static std::mutex init_mu;
  const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : 0ull;
  if (bit != 0ull && (ready_mask.load(std::memory_order_acquire) & bit) != 0ull) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(init_mu);
  if (bit != 0ull && (ready_mask.load(std::memory_order_relaxed) & bit) != 0ull) {
    return cudaSuccess;
  }
  cudaError_t err = cudaFuncSetAttribute(
      hlse_flashmla_v41_h64_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      kSmemSize);
  if (err != cudaSuccess) {
    return err;
  }
  (void)cudaFuncSetAttribute(
      hlse_flashmla_v41_h64_kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  if (bit != 0ull) {
    ready_mask.fetch_or(bit, std::memory_order_release);
  }
  return cudaSuccess;
}

int32_t fail(hlse_flashmla_v41_h64_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

int32_t validate(hlse_flashmla_v41_h64_call* call) {
  call->error[0] = '\0';
  if (call->tokens < 0 || call->requests < 0) {
    return fail(call, "flashmla_v41_h64: negative tokens or requests");
  }
  if (call->tokens == 0) {
    return 0;
  }
  if (call->q_ptr == nullptr || call->win_plane_ptr == nullptr ||
      call->src_plane_ptr == nullptr || call->tables_ptr == nullptr ||
      call->slots_ptr == nullptr || call->sink_ptr == nullptr ||
      call->positions_ptr == nullptr || call->offsets_ptr == nullptr ||
      call->freq_ptr == nullptr || call->out_codes_ptr == nullptr ||
      call->out_scales_ptr == nullptr) {
    return fail(call, "flashmla_v41_h64: null required pointer");
  }
  if (HLSE_FM_TOPK > 0 && call->list_ptr == nullptr) {
    return fail(call, "flashmla_v41_h64: null list_ptr for sparse attention");
  }
  if ((call->q_row_stride & 15) != 0 || call->q_row_stride < 64 * 512) {
    return fail(call, "flashmla_v41_h64: q_row_stride must be >= 32768 and 16-bf16 aligned");
  }
  if (call->pages < 1) {
    return fail(call, "flashmla_v41_h64: pages must be >= 1");
  }
  if (((call->width * 2) & 15) != 0 || ((call->page_stride * 2) & 15) != 0 ||
      ((call->window_off * 2) & 15) != 0 || ((call->entry_off * 2) & 15) != 0) {
    return fail(call, "flashmla_v41_h64: KV plane strides/offsets must be 16B aligned");
  }
#if HLSE_FM_TMA_GATHER4
  if (((call->width * 2) & 127) != 0 || ((call->page_stride * 2) & 127) != 0) {
    return fail(call, "flashmla_v41_h64: TMA_GATHER4 requires 128B-aligned width and page_stride");
  }
#endif
  return 0;
}

}  // namespace hlse_flashmla

extern "C" int32_t hlse_launch(hlse_flashmla_v41_h64_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  if (hlse_flashmla::validate(call) != 0) {
    return 1;
  }
  if (call->tokens == 0) {
    return 0;
  }

  using K = hlse_flashmla::ActiveKernel;
  constexpr size_t smem_size = sizeof(K::SharedMemoryPlan);
  cudaError_t attr_err = hlse_flashmla::ensure_smem_configured();
  if (attr_err != cudaSuccess) {
    return hlse_flashmla::fail(call, cudaGetErrorString(attr_err));
  }

  const uint64_t row_bytes = static_cast<uint64_t>(call->width) * 2ull;
  const uint64_t page_bytes = static_cast<uint64_t>(call->page_stride) * 2ull;
  const uint64_t win_off_bytes = static_cast<uint64_t>(call->window_off) * 2ull;
  const uint64_t entry_off_bytes = static_cast<uint64_t>(call->entry_off) * 2ull;
  const uint8_t* win_base = static_cast<const uint8_t*>(call->win_plane_ptr) + win_off_bytes;
  const uint8_t* src_base = static_cast<const uint8_t*>(call->src_plane_ptr) + entry_off_bytes;

  hlse_flashmla::HlseTmaParams tma_params = {};
#if HLSE_FM_TMA_GATHER4
  const uint64_t span_bytes =
      static_cast<uint64_t>(call->pages - 1) * page_bytes +
      static_cast<uint64_t>(HLSE_FM_PAGE) * row_bytes;
  auto encode_row_map = [&](CUtensorMap* map, const uint8_t* base, uint64_t off_bytes,
                            uint32_t dim0_bytes, uint32_t box0_bytes, const char* tag) -> bool {
    if ((reinterpret_cast<uintptr_t>(base) & 15u) != 0 || span_bytes < off_bytes + dim0_bytes) {
      std::snprintf(call->error, sizeof(call->error),
                    "flashmla_v41_h64: %s invalid align/span", tag);
      return false;
    }
    const uint64_t dim1 = (span_bytes - off_bytes - dim0_bytes) / 128ull + 1ull;
    if (dim1 == 0 || dim1 > 0x7FFFFFFFull) {
      std::snprintf(call->error, sizeof(call->error),
                    "flashmla_v41_h64: %s dim1=%llu out of range", tag,
                    static_cast<unsigned long long>(dim1));
      return false;
    }
    const cuuint64_t dims[2] = {dim0_bytes / 4u, dim1};
    const cuuint64_t strides[1] = {128ull};
    const cuuint32_t box[2] = {box0_bytes / 4u, 1u};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    CUresult cr = cuTensorMapEncodeTiled(
        map,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        2,
        const_cast<uint8_t*>(base),
        dims,
        strides,
        box,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) {
      std::snprintf(call->error, sizeof(call->error),
                    "flashmla_v41_h64: %s cuTensorMapEncodeTiled failed CUresult=%d", tag,
                    static_cast<int>(cr));
      return false;
    }
    return true;
  };
  if (!encode_row_map(&tma_params.win_map, win_base, win_off_bytes,
                      K::OrigFormatCta::RAW_TOKEN_DATA_BYTES,
                      K::OrigFormatCta::RAW_TOKEN_SMEM_STRIDE, "win_map")) {
    return 1;
  }
  if (HLSE_FM_TOPK > 0 &&
      !encode_row_map(&tma_params.src_map, src_base, entry_off_bytes,
                      K::ExtraFormatCta::RAW_TOKEN_DATA_BYTES,
                      K::ExtraFormatCta::RAW_TOKEN_SMEM_STRIDE, "src_map")) {
    return 1;
  }
#endif

  hlse_flashmla::HlseKernelParams params = {
      static_cast<const bf16*>(call->q_ptr),
      static_cast<const int32_t*>(call->list_ptr),
      static_cast<const uint8_t*>(call->win_plane_ptr),
      static_cast<const uint8_t*>(call->src_plane_ptr),
      win_base,
      src_base,
      static_cast<const int32_t*>(call->tables_ptr),
      static_cast<const int64_t*>(call->slots_ptr),
      static_cast<const float*>(call->sink_ptr),
      static_cast<const int32_t*>(call->positions_ptr),
      static_cast<const int32_t*>(call->offsets_ptr),
      static_cast<const float*>(call->freq_ptr),
      static_cast<fp8_e4m3*>(call->out_codes_ptr),
      static_cast<uint32_t*>(call->out_scales_ptr),
      static_cast<uint8_t*>(call->out_scales_ptr),
      static_cast<int32_t>(call->requests),
      static_cast<int32_t>(call->tokens),
      call->q_row_stride,
      static_cast<int64_t>(row_bytes),
      static_cast<int32_t>(call->pitch),
      static_cast<int64_t>(page_bytes),
      static_cast<int64_t>(win_off_bytes),
      static_cast<int64_t>(entry_off_bytes),
      static_cast<int32_t>(row_bytes / 128ull),
      static_cast<int32_t>(page_bytes / 128ull),
      call->scale * 1.44269504088896340736f,
      call->factor,
      call->low,
      call->high,
      static_cast<int32_t>(call->o_scale_mn_u32),
  };

  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(call->tokens), 1, 1);
  config.blockDim = dim3(K::NUM_THREADS, 1, 1);
  config.dynamicSmemBytes = smem_size;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  cudaError_t err = cudaLaunchKernelEx(
      &config, hlse_flashmla::hlse_flashmla_v41_h64_kernel, params, tma_params);
  if (err != cudaSuccess) {
    return hlse_flashmla::fail(call, cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t hlse_plan(
    const hlse_flashmla_v41_h64_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_flashmla_v41_h64_call*>(call);
  if (hlse_flashmla::validate(reported) != 0) {
    return 1;
  }
  cudaError_t attr_err = hlse_flashmla::ensure_smem_configured();
  if (attr_err != cudaSuccess) {
    return hlse_flashmla::fail(reported, cudaGetErrorString(attr_err));
  }
  return 0;
}
