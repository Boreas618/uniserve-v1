// SPDX-License-Identifier: Apache-2.0
//
// Blackwell `sm_100a` zero-VRAM 2D-TMA `tcgen05` fused multi-depth BF16-base DSpark Markov chain
// (`dspark_markov_bf16_sm100.cu`, `K = 256` BF16 -> FP32 accumulate + BF16 base logits).
//
// Designed for single-shard (`tp = 1`, e.g. `DEP4`) DSpark speculative decoding where the draft
// `lm_head` emits BF16 base logits `[rows * drafts, shard_stride]`:
//   1. Halves base-logit HBM read bandwidth compared to FP32 `local_base`.
//   2. Streams `markov_weight` `[valid_cols, 256]` BF16 (`66.2 MB` for 129,280 vocab) via 2D TMA
//      with `L2_EVICT_LAST` on depths `0 .. drafts - 2` so depths `1 .. drafts - 1` hit Blackwell's
//      L2 cache instead of re-reading `markov_weight` from HBM, and switches to `L2_EVICT_FIRST`
//      on the final depth `drafts - 1` to leave L2 clean for the next forward step.
//   3. Chains all `drafts` depths in one host call with PDL overlap between each depth's
//      `reduce_write` and the next depth's weight TMA load, writing `Proposal::{tokens, parents}`
//      directly and eliminating `drafts` `dspark_reduce_argmax` launches plus `dspark_pack_proposal`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "hlse_device.h"
#include "hlse_device_ops.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_dspark_markov_bf16_call {
  const void* markov_embed_ptr;
  const void* anchors_ptr;
  const void* markov_weight_ptr;
  const void* local_base_ptr;
  void* partial_ptr;
  void* prop_tokens_ptr;
  void* prop_parents_ptr;
  int64_t rows;
  int64_t shard_stride;
  int64_t valid_cols;
  int64_t rank_base;
  int64_t drafts;
  int64_t vocab;
  int64_t parts;
  char error[512];
} hlse_dspark_markov_bf16_call;

static_assert(sizeof(hlse_dspark_markov_bf16_call) == 624,
              "hlse_dspark_markov_bf16_call size must match dspark_markov_bf16_build.py");
static_assert(offsetof(hlse_dspark_markov_bf16_call, error) == 112,
              "hlse_dspark_markov_bf16_call::error offset must match metadata.json");

namespace {

// 5 BM choices ({8,16,32,64,128}) x 2 tile modes (single, multi) x 2 L2 policies (keep, evict).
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

DeviceState* device_state(int device) {
  static hlse::PerDevice<DeviceState> states;
  return states.of(device);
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
      reinterpret_cast<const void*>(kernel),
      cudaFuncAttributeMaxDynamicSharedMemorySize,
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

// Encodes immutable `markov_weight` `[valid_cols, 256]` BF16 (`512 B` row stride) as a
// `SWIZZLE_128B` 2D TMA tensor map with `[128 B (64 BF16), 128 rows]` = `16 KB` boxes.
bool encode_tmap_w_2d(CUtensorMap* map, const void* base, uint64_t valid_cols) {
  const cuuint64_t global_dim[2] = {512u, valid_cols};
  const cuuint64_t global_strides[1] = {512u};
  const cuuint32_t box_dim[2] = {128u, 128u};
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

__device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ bool better_pair(float av, uint32_t ai, float bv, uint32_t bi) {
  return (av > bv) || (av == bv && ai < bi);
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;
static constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ULL;

__device__ __forceinline__ float ld_global_stream_bf16_as_f32(const __nv_bfloat16* ptr) {
  uint16_t raw;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(raw)
               : "l"(ptr), "l"(L2_EVICT_FIRST));
  return __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint4 ld_global_stream_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(L2_EVICT_FIRST));
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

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

using hlse::mbar_arrive;
using hlse::mbar_expect_tx;
using hlse::mbar_init;
using hlse::mbar_wait;

__device__ __forceinline__ void tma_load_2d_hint(
    uint32_t dst_smem, const CUtensorMap* tmap, int c0, int c1, uint32_t mbar_smem, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
}

__device__ __forceinline__ int sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint64_t make_smem_desc_sw128(uint32_t smem_addr) {
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void tcgen05_mma_bf16(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      :
      : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_smem) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :
               : "r"(mbar_smem)
               : "memory");
}
#endif

template <int BM>
constexpr size_t markov_smem_bytes() {
  constexpr size_t kWBytes = 4u * 128u * 128u;       // 65,536 B (1024 B aligned)
  constexpr size_t kEBytes = 4u * BM * 128u;         // 4,096..65,536 B (1024 B aligned)
  constexpr size_t kBaseBytes = 4u * 8u * 32u * 2u;  // 2,048 B (16 B aligned, 0-conflict transpose)
  constexpr size_t kBestBytes = 8u * BM * 4u;        // 256..4,096 B
  constexpr size_t kMetaBytes = 512u + 128u + 16u;   // s_prev[128] + s_mbars[12] + s_tmem
  constexpr size_t kRaw = kWBytes + kEBytes + kBaseBytes + kBestBytes + kMetaBytes;
  return (kRaw + 1023u) & ~static_cast<size_t>(1023u);
}

// Grid: (parts, 1, 1).
// Evaluates one depth `step` over `chunk_rows` (`<= BM <= 128`) starting at `row_offset`:
// reads `prev_ids` from `anchors_ptr[row_offset + r]` when `step == 0` or
// `prop_tokens_ptr[(row_offset + r) * drafts + (step - 1)]` when `step > 0`, streams
// `markov_weight` via 2D TMA with `EVICT_WEIGHT ? L2_EVICT_FIRST : L2_EVICT_LAST`, streams BF16
// `local_base` via coalesced `L1::no_allocate.L2::evict_first` 128-bit loads so `markov_weight`
// stays L2-resident across depths, and writes per-CTA partial `(max_val_bits, global_idx)` into
// `partial_ptr`.
template <int BM, bool SINGLE_TILE, bool EVICT_WEIGHT>
__global__ void __launch_bounds__(SINGLE_TILE ? 160 : 192, (BM <= 16) ? 3 : ((BM <= 64) ? 2 : 1))
dspark_markov_bf16_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __nv_bfloat16* __restrict__ markov_embed_ptr,
    const uint32_t* __restrict__ anchors_ptr,
    const uint32_t* __restrict__ prop_tokens_ptr,
    const __nv_bfloat16* __restrict__ local_base_ptr,
    int32_t* __restrict__ partial_ptr,
    int64_t row_offset,
    int64_t chunk_rows,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t vocab,
    int64_t parts) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  HLSE_PDL_CONSTANT(markov_embed_ptr);
  static_assert(
      BM == 8 || BM == 16 || BM == 32 || BM == 64 || BM == 128,
      "BM must be 8, 16, 32, 64, or 128");
  static constexpr int kThreads = SINGLE_TILE ? 160 : 192;
  static constexpr int STAGES = 4;
  static constexpr int ACC_BUFS = SINGLE_TILE ? 1 : 2;
  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = ACC_BUFS * ACC_COLS;
  static constexpr int W_BYTES = 128 * 128;
  static constexpr int E_BYTES = BM * 128;
  static constexpr uint64_t kWeightHint = EVICT_WEIGHT ? L2_EVICT_FIRST : L2_EVICT_LAST;
  static constexpr uint32_t IDESC =
      (8u << 24) | (static_cast<uint32_t>(BM >> 3) << 17) | (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_e)[E_BYTES] = reinterpret_cast<uint8_t (*)[E_BYTES]>(smem_raw + STAGES * W_BYTES);
  __nv_bfloat16 (*s_base)[8][32] =
      reinterpret_cast<__nv_bfloat16 (*)[8][32]>(smem_raw + STAGES * W_BYTES + 4 * E_BYTES);
  uint8_t* tail_ptr = smem_raw + STAGES * W_BYTES + 4 * E_BYTES + 4u * 8u * 32u * 2u;
  float (*s_best_v)[BM] = reinterpret_cast<float (*)[BM]>(tail_ptr);
  uint32_t (*s_best_i)[BM] = reinterpret_cast<uint32_t (*)[BM]>(tail_ptr + 4 * BM * sizeof(float));
  uint32_t* s_prev = reinterpret_cast<uint32_t*>(tail_ptr + 8 * BM * sizeof(uint32_t));
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_prev + 128);
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 12);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int rows_i32 = static_cast<int>(chunk_rows);
  const int valid_cols_i32 = static_cast<int>(valid_cols);
  const int n_tiles = (valid_cols_i32 + 127) >> 7;
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);

  const uint32_t full_bar_base = smem_u32(&s_mbars[0]);
  const uint32_t empty_bar_base = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full_base = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty_base = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);

  // Pre-`ACQBULK` prologue: init mbarriers and immediately stream tile 0 of immutable
  // `markov_weight` while the preceding depth's `reduce_write` or draft `lm_head` drains.
  if (tid == 128) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full_bar_base + static_cast<uint32_t>(s) * 8u, 1u);
      if constexpr (!SINGLE_TILE) {
        mbar_init(empty_bar_base + static_cast<uint32_t>(s) * 8u, 1u);
      }
    }
#pragma unroll
    for (int b = 0; b < ACC_BUFS; ++b) {
      mbar_init(acc_full_base + static_cast<uint32_t>(b) * 8u, 1u);
      if constexpr (!SINGLE_TILE) {
        mbar_init(acc_empty_base + static_cast<uint32_t>(b) * 8u, 4u);
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (bid < n_tiles) {
      const int c1 = bid * 128;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t fb = full_bar_base + static_cast<uint32_t>(ks) * 8u;
        mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES));
        tma_load_2d_hint(smem_u32(s_w[ks]), &w_tmap, ks * 128, c1, fb, kWeightHint);
      }
    }
  }

  // Dependency wait: touch step-written buffers (`anchors`, `prop_tokens`, `local_base`,
  // `partial`) and allocate TMEM strictly after `ACQBULK`.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");

  if (bid >= n_tiles) {
    if (tid < rows_i32) {
      const int64_t out_off = (static_cast<int64_t>(tid) * parts + bid) * 2;
      *reinterpret_cast<uint2*>(partial_ptr + out_off) = make_uint2(0xFF800000u, 0xFFFFFFFFu);
    }
    return;
  }

  if (warp == 0) {
    const uint32_t tmem_smem = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(tmem_smem), "n"(TMEM_COLS)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid < rows_i32) {
    const int64_t grow = row_offset + static_cast<int64_t>(tid);
    uint32_t tok = (step == 0)
                       ? ld_global_u32(anchors_ptr + grow)
                       : ld_global_u32(prop_tokens_ptr + grow * drafts + (step - 1));
    if (tok >= vocab_u32) tok = vocab_u32 - 1u;
    s_prev[tid] = tok;
  }
  __syncthreads();

  const uint32_t tmem = *s_tmem;

  for (int idx = tid; idx < BM * 32; idx += kThreads) {
    const int r = idx >> 5;
    const int c32 = idx & 31;
    const int ks = c32 >> 3;
    const int c16 = c32 & 7;
    const uint4 ev = (r < rows_i32)
                         ? ld_global_nc_u4(markov_embed_ptr +
                                           static_cast<int64_t>(s_prev[r]) * 256 + (c32 << 3))
                         : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(s_e[ks] + sw128_off(r, c16)) = ev;
  }
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  __syncthreads();

  constexpr int kMmaWarp = SINGLE_TILE ? 4 : 5;
  if constexpr (!SINGLE_TILE) {
    if (warp == 4) {
      if (elect_one()) {
        int tile_idx = 1;
        for (int nt = bid + static_cast<int>(gridDim.x); nt < n_tiles;
             nt += static_cast<int>(gridDim.x), ++tile_idx) {
          const int c1 = nt * 128;
          const uint32_t emp_ph = static_cast<uint32_t>((tile_idx - 1) & 1);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            mbar_wait(empty_bar_base + static_cast<uint32_t>(ks) * 8u, emp_ph);
            const uint32_t fb = full_bar_base + static_cast<uint32_t>(ks) * 8u;
            mbar_expect_tx(fb, static_cast<uint32_t>(W_BYTES));
            tma_load_2d_hint(smem_u32(s_w[ks]), &w_tmap, ks * 128, c1, fb, kWeightHint);
          }
        }
      }
    }
  }

  if (warp == kMmaWarp) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      uint64_t da_base[4];
      uint64_t db_base[4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        da_base[ks] = make_smem_desc_sw128(smem_u32(s_w[ks]));
        db_base[ks] = make_smem_desc_sw128(smem_u32(s_e[ks]));
      }
      if constexpr (SINGLE_TILE) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          mbar_wait(full_bar_base + static_cast<uint32_t>(ks) * 8u, 0u);
          asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          const uint64_t da = da_base[ks];
          const uint64_t db = db_base[ks];
          tcgen05_mma_bf16(tmem, da + 0, db + 0, IDESC, (ks > 0) ? 1 : 0);
          tcgen05_mma_bf16(tmem, da + 2, db + 2, IDESC, 1);
          tcgen05_mma_bf16(tmem, da + 4, db + 4, IDESC, 1);
          tcgen05_mma_bf16(tmem, da + 6, db + 6, IDESC, 1);
        }
        tcgen05_commit(acc_full_base);
      } else {
        int tile_idx = 0;
        for (int nt = bid; nt < n_tiles; nt += static_cast<int>(gridDim.x), ++tile_idx) {
          const uint32_t acc_buf = static_cast<uint32_t>(tile_idx & 1);
          if (tile_idx >= 2) {
            const uint32_t acc_empty_ph = static_cast<uint32_t>(((tile_idx >> 1) - 1) & 1);
            mbar_wait(acc_empty_base + acc_buf * 8u, acc_empty_ph);
          }
          const uint32_t t_acc = tmem + acc_buf * static_cast<uint32_t>(ACC_COLS);
          const uint32_t full_ph = static_cast<uint32_t>(tile_idx & 1);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            mbar_wait(full_bar_base + static_cast<uint32_t>(ks) * 8u, full_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            const uint64_t da = da_base[ks];
            const uint64_t db = db_base[ks];
            tcgen05_mma_bf16(t_acc, da + 0, db + 0, IDESC, (ks > 0) ? 1 : 0);
            tcgen05_mma_bf16(t_acc, da + 2, db + 2, IDESC, 1);
            tcgen05_mma_bf16(t_acc, da + 4, db + 4, IDESC, 1);
            tcgen05_mma_bf16(t_acc, da + 6, db + 6, IDESC, 1);
            tcgen05_commit(empty_bar_base + static_cast<uint32_t>(ks) * 8u);
          }
          tcgen05_commit(acc_full_base + acc_buf * 8u);
        }
      }
    }
  } else if (warp < 4) {
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t row_stride = drafts * shard_stride;
    const __nv_bfloat16* base_step_ptr =
        local_base_ptr + (row_offset * drafts + step) * shard_stride;
    const bool base_aligned =
        ((reinterpret_cast<uintptr_t>(base_step_ptr) & 15u) == 0u) && ((row_stride & 7) == 0);
    const int r_ld = lane >> 2;
    const int c_ld = (lane & 3) << 3;
    const float neg_inf = -__int_as_float(0x7F800000);

    auto run_epilogue_tile = [&](int nt, int tile_idx) {
      const int col_base = nt * 128 + warp * 32;
      const int col = col_base + lane;
      const bool valid_col = (col < valid_cols_i32);
      const bool vec_tile = base_aligned && (col_base + 32 <= valid_cols_i32);
      const uint32_t gcol = static_cast<uint32_t>(rank_base + col);
      const uint32_t acc_buf = SINGLE_TILE ? 0u : static_cast<uint32_t>(tile_idx & 1);
      const uint32_t acc_full_ph = SINGLE_TILE ? 0u : static_cast<uint32_t>((tile_idx >> 1) & 1);
      mbar_wait(acc_full_base + acc_buf * 8u, acc_full_ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      const uint32_t td = tmem + acc_buf * static_cast<uint32_t>(ACC_COLS) + my_row_tmem;

      float v[8];
      float b[8];
      uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
            "=f"(v[7])
          : "r"(td));
      if (vec_tile) {
        if (r_ld < rows_i32) {
          b4 = ld_global_stream_u4(
              base_step_ptr + static_cast<int64_t>(r_ld) * row_stride + col_base + c_ld);
        }
      } else {
        const __nv_bfloat16* bp0 = base_step_ptr + col;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          b[m] = (valid_col && (m < rows_i32))
                     ? ld_global_stream_bf16_as_f32(bp0 + static_cast<int64_t>(m) * row_stride)
                     : 0.0f;
        }
      }

#pragma unroll 1
      for (int mc = 0; mc < BM; mc += 8) {
        if (mc >= rows_i32) break;
        if (vec_tile) {
          *reinterpret_cast<uint4*>(&s_base[warp][r_ld][c_ld]) = b4;
          __syncwarp();
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            b[m] = __bfloat162float(s_base[warp][m][lane]);
          }
          __syncwarp();
        }
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        float bv[8];
        uint32_t bi[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const float sum = v[m] + b[m];
          bv[m] = valid_col ? sum : neg_inf;
          bi[m] = valid_col ? gcol : 0xFFFFFFFFu;
        }

        const int next_mc = mc + 8;
        if (next_mc < BM && next_mc < rows_i32) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7])
              : "r"(td + static_cast<uint32_t>(next_mc)));
          if (vec_tile) {
            b4 = (next_mc + r_ld < rows_i32)
                     ? ld_global_stream_u4(
                           base_step_ptr + static_cast<int64_t>(next_mc + r_ld) * row_stride +
                           col_base + c_ld)
                     : make_uint4(0u, 0u, 0u, 0u);
          } else {
            const __nv_bfloat16* bp_next =
                base_step_ptr + static_cast<int64_t>(next_mc) * row_stride + col;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              b[m] = (valid_col && (next_mc + m < rows_i32))
                         ? ld_global_stream_bf16_as_f32(
                               bp_next + static_cast<int64_t>(m) * row_stride)
                         : 0.0f;
            }
          }
        }

        if (mc + 8 <= rows_i32) {
#pragma unroll
          for (int d = 16; d >= 1; d >>= 1) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv[m], d);
              const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi[m], d);
              if (better_pair(ov, oi, bv[m], bi[m])) {
                bv[m] = ov;
                bi[m] = oi;
              }
            }
          }
          if (lane == 0) {
            if (SINGLE_TILE || tile_idx == 0) {
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                s_best_v[warp][mc + m] = bv[m];
                s_best_i[warp][mc + m] = bi[m];
              }
            } else {
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                const int r = mc + m;
                if (better_pair(bv[m], bi[m], s_best_v[warp][r], s_best_i[warp][r])) {
                  s_best_v[warp][r] = bv[m];
                  s_best_i[warp][r] = bi[m];
                }
              }
            }
          }
        } else {
          const int active = rows_i32 - mc;
#pragma unroll
          for (int d = 16; d >= 1; d >>= 1) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              if (m < active) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv[m], d);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi[m], d);
                if (better_pair(ov, oi, bv[m], bi[m])) {
                  bv[m] = ov;
                  bi[m] = oi;
                }
              }
            }
          }
          if (lane == 0) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              if (m < active) {
                const int r = mc + m;
                if (SINGLE_TILE || tile_idx == 0 ||
                    better_pair(bv[m], bi[m], s_best_v[warp][r], s_best_i[warp][r])) {
                  s_best_v[warp][r] = bv[m];
                  s_best_i[warp][r] = bi[m];
                }
              }
            }
          }
        }
      }

      asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      if constexpr (!SINGLE_TILE) {
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(acc_empty_base + acc_buf * 8u);
        }
      }
    };

    if constexpr (SINGLE_TILE) {
      run_epilogue_tile(bid, 0);
    } else {
      int tile_idx = 0;
      for (int nt = bid; nt < n_tiles; nt += static_cast<int>(gridDim.x), ++tile_idx) {
        run_epilogue_tile(nt, tile_idx);
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS)
                 : "memory");
  }
  if (tid < rows_i32) {
    float bv = s_best_v[0][tid];
    uint32_t bi = s_best_i[0][tid];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (better_pair(s_best_v[w][tid], s_best_i[w][tid], bv, bi)) {
        bv = s_best_v[w][tid];
        bi = s_best_i[w][tid];
      }
    }
    const int64_t out_off = (static_cast<int64_t>(tid) * parts + bid) * 2;
    *reinterpret_cast<uint2*>(partial_ptr + out_off) = make_uint2(__float_as_uint(bv), bi);
  }
#else
  (void)w_tmap;
  (void)markov_embed_ptr;
  (void)anchors_ptr;
  (void)prop_tokens_ptr;
  (void)local_base_ptr;
  (void)partial_ptr;
  (void)row_offset;
  (void)chunk_rows;
  (void)shard_stride;
  (void)valid_cols;
  (void)rank_base;
  (void)step;
  (void)drafts;
  (void)vocab;
  (void)parts;
  __trap();
#endif
}

// Grid: (chunk_rows, 1, 1), Block: (128, 1, 1).
// Reduces `[chunk_rows, parts, 2]` partial pairs directly into
// `prop_tokens[(row_offset + r) * drafts + step]` and
// `prop_parents[(row_offset + r) * drafts + step]`, eliminating standalone
// `dspark_reduce_argmax` and `dspark_pack_proposal` launches.
__global__ void __launch_bounds__(128) dspark_markov_bf16_reduce_write_kernel(
    const int32_t* __restrict__ partial_ptr,
    uint32_t* __restrict__ prop_tokens_ptr,
    int32_t* __restrict__ prop_parents_ptr,
    int64_t row_offset,
    int64_t step,
    int64_t drafts,
    int64_t vocab,
    int64_t parts) {
  const int64_t local_row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float neg_inf = -__int_as_float(0x7F800000);
  float best_v = neg_inf;
  uint32_t best_i = 0xFFFFFFFFu;

  asm volatile("griddepcontrol.wait;" : : : "memory");
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");

  const uint2* __restrict__ row_part =
      reinterpret_cast<const uint2*>(partial_ptr + local_row * parts * 2);
  for (int64_t p = tid; p < parts; p += 128) {
    const uint2 pair = ld_global_u2(row_part + p);
    const float v = __uint_as_float(pair.x);
    const uint32_t idx = pair.y;
    if (better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_v[4];
  __shared__ uint32_t s_i[4];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float rv = (lane < 4) ? s_v[lane] : neg_inf;
    uint32_t ri = (lane < 4) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = 2; d >= 1; d >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, d);
      const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, d);
      if (better_pair(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0) {
      const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
      const uint32_t tok = (ri < vocab_u32) ? ri : 0u;
      const int64_t dst = (row_offset + local_row) * drafts + step;
      prop_tokens_ptr[dst] = tok;
      prop_parents_ptr[dst] = static_cast<int32_t>(step) - 1;
    }
  }
}

int32_t fail_markov(hlse_dspark_markov_bf16_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

enum class Use { kPlan, kLaunch };

template <Use U, int BM, bool SINGLE_TILE, bool EVICT_WEIGHT>
cudaError_t use_markov_step_bm(
    DeviceState& state,
    int kid,
    const hlse_dspark_markov_bf16_call* call,
    const CUtensorMap& w_tmap,
    int64_t row_offset,
    int64_t chunk_rows,
    int64_t step,
    cudaStream_t stream) {
  constexpr size_t kSmem = markov_smem_bytes<BM>();
  constexpr int kThreads = SINGLE_TILE ? 160 : 192;
  auto* kernel = dspark_markov_bf16_tma_kernel<BM, SINGLE_TILE, EVICT_WEIGHT>;
  cudaError_t err = ensure_smem(state, kid, kernel, kSmem);
  if (err != cudaSuccess || U == Use::kPlan) {
    return err;
  }
  err = launch_pdl(
      kernel,
      dim3(static_cast<unsigned>(call->parts), 1, 1),
      kThreads,
      kSmem,
      stream,
      w_tmap,
      static_cast<const __nv_bfloat16*>(call->markov_embed_ptr),
      static_cast<const uint32_t*>(call->anchors_ptr),
      static_cast<const uint32_t*>(call->prop_tokens_ptr),
      static_cast<const __nv_bfloat16*>(call->local_base_ptr),
      static_cast<int32_t*>(call->partial_ptr),
      row_offset,
      chunk_rows,
      call->shard_stride,
      call->valid_cols,
      call->rank_base,
      step,
      call->drafts,
      call->vocab,
      call->parts);
  if (err != cudaSuccess) {
    return err;
  }
  return launch_pdl(
      dspark_markov_bf16_reduce_write_kernel,
      dim3(static_cast<unsigned>(chunk_rows), 1, 1),
      128,
      0,
      stream,
      static_cast<const int32_t*>(call->partial_ptr),
      static_cast<uint32_t*>(call->prop_tokens_ptr),
      static_cast<int32_t*>(call->prop_parents_ptr),
      row_offset,
      step,
      call->drafts,
      call->vocab,
      call->parts);
}

template <Use U, bool SINGLE_TILE, bool EVICT_WEIGHT>
cudaError_t dispatch_bm(
    DeviceState& state,
    int base_kid,
    const hlse_dspark_markov_bf16_call* call,
    const CUtensorMap& w_tmap,
    int64_t row_offset,
    int64_t chunk_rows,
    int64_t step,
    cudaStream_t stream) {
  if (chunk_rows <= 8) {
    return use_markov_step_bm<U, 8, SINGLE_TILE, EVICT_WEIGHT>(
        state, base_kid + 0, call, w_tmap, row_offset, chunk_rows, step, stream);
  }
  if (chunk_rows <= 16) {
    return use_markov_step_bm<U, 16, SINGLE_TILE, EVICT_WEIGHT>(
        state, base_kid + 1, call, w_tmap, row_offset, chunk_rows, step, stream);
  }
  if (chunk_rows <= 32) {
    return use_markov_step_bm<U, 32, SINGLE_TILE, EVICT_WEIGHT>(
        state, base_kid + 2, call, w_tmap, row_offset, chunk_rows, step, stream);
  }
  if (chunk_rows <= 64) {
    return use_markov_step_bm<U, 64, SINGLE_TILE, EVICT_WEIGHT>(
        state, base_kid + 3, call, w_tmap, row_offset, chunk_rows, step, stream);
  }
  return use_markov_step_bm<U, 128, SINGLE_TILE, EVICT_WEIGHT>(
      state, base_kid + 4, call, w_tmap, row_offset, chunk_rows, step, stream);
}

template <Use U>
int32_t use_markov_chain(hlse_dspark_markov_bf16_call* call, cudaStream_t stream) {
  call->error[0] = '\0';
  if (call->rows <= 0 || call->valid_cols <= 0 || call->drafts <= 0) {
    return 0;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return fail_markov(call, "dspark_markov_bf16: invalid CUDA device");
  }
  DeviceState* state_ptr = device_state(device);
  if (state_ptr == nullptr) {
    return fail_markov(call, "dspark_markov_bf16: invalid CUDA device");
  }
  DeviceState& state = *state_ptr;

  if (call->markov_embed_ptr == nullptr || call->anchors_ptr == nullptr ||
      call->markov_weight_ptr == nullptr || call->local_base_ptr == nullptr ||
      call->partial_ptr == nullptr || call->prop_tokens_ptr == nullptr ||
      call->prop_parents_ptr == nullptr) {
    return fail_markov(call, "dspark_markov_bf16: null operand pointer");
  }
  if (call->vocab <= 0 || call->parts <= 0 || call->shard_stride < call->valid_cols) {
    return fail_markov(call, "dspark_markov_bf16: invalid shape parameters");
  }
  if ((reinterpret_cast<uintptr_t>(call->markov_weight_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->markov_embed_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->partial_ptr) & 7u) != 0u) {
    return fail_markov(call, "dspark_markov_bf16: operand pointer alignment violation");
  }

  CUtensorMap w_tmap{};
  if constexpr (U == Use::kLaunch) {
    if (!encode_tmap_w_2d(
            &w_tmap, call->markov_weight_ptr, static_cast<uint64_t>(call->valid_cols))) {
      return fail_markov(call, "dspark_markov_bf16: cuTensorMapEncodeTiled failed");
    }
  }

  const int64_t n_tiles = (call->valid_cols + 127) / 128;
  const bool single_tile = (call->parts >= n_tiles);

  for (int64_t step = 0; step < call->drafts; ++step) {
    for (int64_t row_offset = 0; row_offset < call->rows; row_offset += 128) {
      const int64_t chunk_rows =
          (call->rows - row_offset > 128) ? 128 : (call->rows - row_offset);
      const bool evict = (step + 1 == call->drafts) && (row_offset + chunk_rows >= call->rows);
      cudaError_t err = cudaSuccess;
      if (single_tile) {
        if (evict) {
          err = dispatch_bm<U, true, true>(
              state, 5, call, w_tmap, row_offset, chunk_rows, step, stream);
        } else {
          err = dispatch_bm<U, true, false>(
              state, 0, call, w_tmap, row_offset, chunk_rows, step, stream);
        }
      } else {
        if (evict) {
          err = dispatch_bm<U, false, true>(
              state, 15, call, w_tmap, row_offset, chunk_rows, step, stream);
        } else {
          err = dispatch_bm<U, false, false>(
              state, 10, call, w_tmap, row_offset, chunk_rows, step, stream);
        }
      }
      if (err != cudaSuccess) {
        return fail_markov(call, cudaGetErrorString(err));
      }
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_dspark_markov_bf16_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_markov_chain<Use::kLaunch>(call, static_cast<cudaStream_t>(raw_stream));
}

extern "C" int32_t hlse_plan(
    const hlse_dspark_markov_bf16_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_dspark_markov_bf16_call*>(call);
  return use_markov_chain<Use::kPlan>(reported, static_cast<cudaStream_t>(raw_stream));
}
