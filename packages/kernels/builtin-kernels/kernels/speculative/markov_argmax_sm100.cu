// SPDX-License-Identifier: Apache-2.0
//
// Standalone Blackwell `sm_100a` zero-VRAM 2D-TMA `tcgen05` fused DSpark Markov
// local argmax native module (`1 <= rows <= 64`, `K = 256` BF16 -> FP32).
//
// Streams immutable `markov_weight` `[valid_cols, 256]` BF16 via host-encoded
// 2D TMA (`CU_TENSOR_MAP_SWIZZLE_128B`, `L2_EVICT_FIRST`, `0 B` persistent VRAM),
// pre-issues tile 0's `64 KB` TMA before `griddepcontrol.wait` to overlap with
// upstream `lamport_reduce_argmax` NVLink RTT / `target_head` tail, computes
// `W @ E^T` via double-buffered `tcgen05.mma.cta_group::1.kind::f16`, software-
// pipelines `tcgen05.ld.x8` + coalesced `local_base` loads behind an 8-row-
// pipelined butterfly warp reduction, and finishes with a PDL single-warp
// `uint2`-vectorized reduction kernel. Eliminates `IndexSelect`, cuBLASLt `Gemm`,
// and `[rows, 32320]` FP32 `local_mk` HBM round-trips (`49.6 MB/step` @ BS=64).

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

#ifndef HLSE_MARKOV_ROUNDED
#define HLSE_MARKOV_ROUNDED 0
#endif

typedef struct hlse_dspark_markov_call {
  const void* markov_embed_ptr;
  const void* prev_ids_ptr;
  const void* markov_weight_ptr;
  const void* local_base_ptr;
  void* partial_ptr;
  void* out_best_ptr;
  int64_t rows;
  int64_t shard_stride;
  int64_t valid_cols;
  int64_t rank_base;
  int64_t step;
  int64_t drafts;
  int64_t vocab;
  int64_t parts;
  char error[512];
} hlse_dspark_markov_call;

static_assert(sizeof(hlse_dspark_markov_call) == 624,
              "hlse_dspark_markov_call size must match markov_argmax_sm100_build.py");
static_assert(offsetof(hlse_dspark_markov_call, error) == 112,
              "hlse_dspark_markov_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxDevices = 16;
static constexpr int kNumKernelSlots = 8;  // 4 single-tile + 4 multi-tile for BM in {8,16,32,64}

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

// Coherent non-`.nc` global loads for upstream-produced buffers (`prev_ids`, `local_base`,
// `partial`). `volatile` prevents hoisting past `asm volatile("griddepcontrol.wait;" ::: "memory")`
// while omitting a redundant `"memory"` clobber lets `ptxas` issue multi-row `local_base` and
// `partial` `LDG.E` loads as one overlapping burst rather than serializing each load.
__device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ bool better_pair(float av, uint32_t ai, float bv, uint32_t bi) {
  return (av > bv) || (av == bv && ai < bi);
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ float ld_global_f32(const void* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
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

static constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ULL;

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
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(addr), "r"(tx_bytes)
               : "memory");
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
  constexpr size_t kWBytes = 4u * 128u * 128u;      // 65,536 B (1024 B aligned)
  constexpr size_t kEBytes = 4u * BM * 128u;        // 4,096..32,768 B (1024 B aligned)
  constexpr size_t kBestBytes = 8u * BM * 4u;       // 256..2,048 B
  constexpr size_t kMetaBytes = 256u + 128u + 16u;  // s_prev[64] + s_mbars[12] + s_tmem
  constexpr size_t kRaw = kWBytes + kEBytes + kBestBytes + kMetaBytes;
  return (kRaw + 1023u) & ~static_cast<size_t>(1023u);
}

// Grid: (parts, 1, 1).
// - `SINGLE_TILE = true` (`parts >= n_tiles`): 5 warps (`160` threads: warps 0..3 epilogue,
//   warp 4 MMA consumer), `ACC_BUFS = 1` (`TMEM_COLS = 32..64`), `1` tile/CTA in one full
//   `2 CTAs/SM` wave (`253 <= 296` on GB200) with zero tile-loop or TMA producer warp overhead.
// - `SINGLE_TILE = false` (`parts < n_tiles`): 6 warps (`192` threads: warps 0..3 epilogue,
//   warp 4 TMA producer, warp 5 MMA consumer), `ACC_BUFS = 2`, persistent multi-tile loop.
template <int BM, bool SINGLE_TILE>
__global__ void __launch_bounds__(SINGLE_TILE ? 160 : 192, (BM <= 16) ? 3 : 2)
dspark_markov_tma_kernel(
    const __grid_constant__ CUtensorMap w_tmap,
    const __nv_bfloat16* __restrict__ markov_embed_ptr,
    const uint32_t* __restrict__ prev_ids_ptr,
    const float* __restrict__ local_base_ptr,
    int32_t* __restrict__ partial_ptr,
    int64_t rows,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t vocab,
    int64_t parts) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // The Markov embedding table, a model parameter, read through the non-coherent path.
  HLSE_PDL_CONSTANT(markov_embed_ptr);
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64, "BM must be 8, 16, 32, or 64");
  static constexpr int kThreads = SINGLE_TILE ? 160 : 192;
  static constexpr int STAGES = 4;
  static constexpr int ACC_BUFS = SINGLE_TILE ? 1 : 2;
  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = ACC_BUFS * ACC_COLS;  // 32/64 (1-tile) or 64/128 (multi-tile)
  static constexpr int W_BYTES = 128 * 128;              // 16,384 B (1024 B aligned)
  static constexpr int E_BYTES = BM * 128;               // 1,024..8,192 B (1024 B aligned)
  // `tcgen05.mma.cta_group::1.kind::f16`: D=FP32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10),
  // N=BM ((BM/8)<<17), M=128 (8<<24), K-major A and B.
  static constexpr uint32_t IDESC =
      (8u << 24) | (static_cast<uint32_t>(BM >> 3) << 17) | (1u << 10) | (1u << 7) | (1u << 4);

  // Zero static SMEM: all buffers live in 1024 B aligned dynamic shared memory.
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[W_BYTES] = reinterpret_cast<uint8_t (*)[W_BYTES]>(smem_raw);
  uint8_t (*s_e)[E_BYTES] = reinterpret_cast<uint8_t (*)[E_BYTES]>(smem_raw + STAGES * W_BYTES);
  uint8_t* tail_ptr = smem_raw + STAGES * W_BYTES + 4 * E_BYTES;
  float (*s_best_v)[BM] = reinterpret_cast<float (*)[BM]>(tail_ptr);
  uint32_t (*s_best_i)[BM] = reinterpret_cast<uint32_t (*)[BM]>(tail_ptr + 4 * BM * sizeof(float));
  uint32_t* s_prev = reinterpret_cast<uint32_t*>(tail_ptr + 8 * BM * sizeof(uint32_t));
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_prev + 64);
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 12);

  const int tid = threadIdx.x;  // 0..159 (1-tile) or 0..191 (multi-tile)
  const int warp = tid >> 5;    // 0..4 or 0..5
  const int lane = tid & 31;    // 0..31
  const int bid = static_cast<int>(blockIdx.x);
  const int rows_i32 = static_cast<int>(rows);
  const int valid_cols_i32 = static_cast<int>(valid_cols);
  const int n_tiles = (valid_cols_i32 + 127) >> 7;
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);

  const uint32_t full_bar_base = smem_u32(&s_mbars[0]);
  const uint32_t empty_bar_base = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full_base = smem_u32(&s_mbars[2 * STAGES]);
  const uint32_t acc_empty_base = smem_u32(&s_mbars[2 * STAGES + ACC_BUFS]);

  // Pre-`ACQBULK` prologue (single thread, zero dynamic reads, zero TMEM, zero `__syncthreads`):
  // initialize mbarriers and immediately launch tile 0's `4 x 16 KB` immutable `markov_weight`
  // 2D TMA (`L2_EVICT_FIRST`) directly into `s_w[0..3]` while upstream `lamport_reduce_argmax`
  // or `target_head` drains.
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
        tma_load_2d_hint(smem_u32(s_w[ks]), &w_tmap, ks * 128, c1, fb, L2_EVICT_FIRST);
      }
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // `tcgen05.alloc` also stays below it.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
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
    uint32_t tok = ld_global_u32(prev_ids_ptr + tid);
    if (tok >= vocab_u32) tok = vocab_u32 - 1u;
    s_prev[tid] = tok;
  }
  __syncthreads();

  const uint32_t tmem = *s_tmem;

  // Cooperatively gather `E[BM, 256]` from immutable `markov_embed_ptr` into `s_e[0..3]` (`SW128`)
  // ONCE per CTA while tile 0's 2D TMA streams into `s_w[0..3]`.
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
      // 2D TMA producer warp: tile 0 was already issued pre-`ACQBULK`; stream tile >= 1 as each
      // K-slab drains from `tcgen05.mma`.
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
            tma_load_2d_hint(smem_u32(s_w[ks]), &w_tmap, ks * 128, c1, fb, L2_EVICT_FIRST);
          }
        }
      }
    }
  }

  if (warp == kMmaWarp) {
    // MMA consumer warp: single elected lane issues 4x4 `tcgen05.mma.kind::f16` per N-tile.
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
    // Epilogue warps (0..3): each warp owns 32 contiguous vocab columns (`128 B` coalesced
    // `local_base` loads), software-pipelining next-block `tcgen05.ld.x8` + `local_base` loads
    // behind an 8-row-pipelined butterfly warp reduction.
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    const int64_t row_stride = drafts * shard_stride;
    const float* base_step_ptr = local_base_ptr + step * shard_stride;
    const float neg_inf = -__int_as_float(0x7F800000);

    auto run_epilogue_tile = [&](int nt, int tile_idx) {
      const int col = nt * 128 + warp * 32 + lane;
      const bool valid_col = (col < valid_cols_i32);
      const uint32_t gcol = static_cast<uint32_t>(rank_base + col);
      const uint32_t acc_buf = SINGLE_TILE ? 0u : static_cast<uint32_t>(tile_idx & 1);
      const uint32_t acc_full_ph = SINGLE_TILE ? 0u : static_cast<uint32_t>((tile_idx >> 1) & 1);
      mbar_wait(acc_full_base + acc_buf * 8u, acc_full_ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      const uint32_t td = tmem + acc_buf * static_cast<uint32_t>(ACC_COLS) + my_row_tmem;

      float v[8];
      float b[8];
      // Prime mc = 0 (`rows_i32 >= 1` guaranteed by host dispatch).
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
            "=f"(v[7])
          : "r"(td));
      {
        const float* bp0 = base_step_ptr + col;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          b[m] = (valid_col && (m < rows_i32))
                     ? ld_global_f32(bp0 + static_cast<int64_t>(m) * row_stride)
                     : 0.0f;
        }
      }

#pragma unroll 1
      for (int mc = 0; mc < BM; mc += 8) {
        if (mc >= rows_i32) break;
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        float bv[8];
        uint32_t bi[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
#if HLSE_MARKOV_ROUNDED
          const float sum = __bfloat162float(__float2bfloat16_rn(
              __bfloat162float(__float2bfloat16_rn(b[m])) +
              __bfloat162float(__float2bfloat16_rn(v[m]))));
#else
          const float sum = v[m] + b[m];
#endif
          bv[m] = valid_col ? sum : neg_inf;
          bi[m] = valid_col ? gcol : 0xFFFFFFFFu;
        }

        // Software-pipeline `mc + 8`'s TMEM load + 8 coalesced `local_base` HBM loads into `v`/`b`
        // BEFORE running `mc`'s 5-stage butterfly reduction so memory latency hides completely.
        const int next_mc = mc + 8;
        if (next_mc < BM && next_mc < rows_i32) {
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7])
              : "r"(td + static_cast<uint32_t>(next_mc)));
          const float* bp_next = base_step_ptr + static_cast<int64_t>(next_mc) * row_stride + col;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            b[m] = (valid_col && (next_mc + m < rows_i32))
                       ? ld_global_f32(bp_next + static_cast<int64_t>(m) * row_stride)
                       : 0.0f;
          }
        }

        if (mc + 8 <= rows_i32) {
          // Branch-free full-8 pipelined butterfly: all 8 rows in flight per shuffle stage.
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
          // Tail block (`1..7` active rows; `mc + m < rows_i32` is warp-uniform).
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
  // Deallocate TMEM strictly BEFORE releasing dependent reduction kernel via PDL.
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
  (void)prev_ids_ptr;
  (void)local_base_ptr;
  (void)partial_ptr;
  (void)rows;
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

// Grid: (rows, 1, 1), Block: (128, 1, 1).
// 4-warp vectorized `uint2` (`LDG.E.64` / `STG.E.64`) PDL reduction of `[rows, parts, 2]`
// partial pairs -> `[rows, 2]` I32 (at most 2 L2 loads/lane for TP4 `parts = 253`).
__global__ void __launch_bounds__(128) dspark_markov_reduce_parts_kernel(
    const int32_t* __restrict__ partial_ptr,
    int32_t* __restrict__ out_best_ptr,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float neg_inf = -__int_as_float(0x7F800000);
  float best_v = neg_inf;
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");

  const uint2* __restrict__ row_part =
      reinterpret_cast<const uint2*>(partial_ptr + row * parts * 2);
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
      *reinterpret_cast<uint2*>(out_best_ptr + row * 2) =
          make_uint2(__float_as_uint(rv), ri);
    }
  }
}

int32_t fail_markov(hlse_dspark_markov_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

// What the dispatch over the call's kernel instance does with the instance it selects: the plan
// entry's host work alone, or that work and the launch.
enum class Use { kPlan, kLaunch };

// Raises the selected instance's dynamic shared memory on the device once (`ensure_smem`), then,
// for a launch, launches it and the reduction of its parts.
template <Use U, int BM, bool SINGLE_TILE>
cudaError_t use_markov_bm(
    DeviceState& state,
    int kid,
    const hlse_dspark_markov_call* call,
    const CUtensorMap& w_tmap,
    cudaStream_t stream) {
  constexpr size_t kSmem = markov_smem_bytes<BM>();
  constexpr int kThreads = SINGLE_TILE ? 160 : 192;
  auto* kernel = dspark_markov_tma_kernel<BM, SINGLE_TILE>;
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
      static_cast<const uint32_t*>(call->prev_ids_ptr),
      static_cast<const float*>(call->local_base_ptr),
      static_cast<int32_t*>(call->partial_ptr),
      call->rows,
      call->shard_stride,
      call->valid_cols,
      call->rank_base,
      call->step,
      call->drafts,
      call->vocab,
      call->parts);
  if (err != cudaSuccess) {
    return err;
  }
  return launch_pdl(
      dspark_markov_reduce_parts_kernel,
      dim3(static_cast<unsigned>(call->rows), 1, 1),
      128,
      0,
      stream,
      static_cast<const int32_t*>(call->partial_ptr),
      static_cast<int32_t*>(call->out_best_ptr),
      call->parts);
}

// Checks the call and dispatches it to the kernel instance (and its per-device slot) its rows
// and its single- or multi-tile split select, which `U` plans or launches. A call of no rows or
// no columns does nothing.
template <Use U>
int32_t use_markov(hlse_dspark_markov_call* call, cudaStream_t stream) {
  call->error[0] = '\0';
  if (call->rows <= 0 || call->valid_cols <= 0) {
    return 0;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail_markov(call, "markov_argmax: invalid CUDA device");
  }
  DeviceState& state = device_state(device);

  if (call->markov_embed_ptr == nullptr || call->prev_ids_ptr == nullptr ||
      call->markov_weight_ptr == nullptr || call->local_base_ptr == nullptr ||
      call->partial_ptr == nullptr || call->out_best_ptr == nullptr) {
    return fail_markov(call, "markov_argmax: null operand pointer");
  }
  if (call->rows > 64 || call->vocab <= 0 || call->parts <= 0 || call->drafts <= 0 ||
      call->step < 0 || call->step >= call->drafts || call->shard_stride < call->valid_cols) {
    return fail_markov(call, "markov_argmax: invalid shape parameters");
  }
  if ((reinterpret_cast<uintptr_t>(call->markov_weight_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->markov_embed_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->partial_ptr) & 7u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->out_best_ptr) & 7u) != 0u) {
    return fail_markov(call, "markov_argmax: operand pointer alignment violation");
  }

  // The weight's tensor map is a launch's own work on the call's addresses; a plan encodes none.
  CUtensorMap w_tmap{};
  if constexpr (U == Use::kLaunch) {
    if (!encode_tmap_w_2d(
            &w_tmap, call->markov_weight_ptr, static_cast<uint64_t>(call->valid_cols))) {
      return fail_markov(call, "markov_argmax: cuTensorMapEncodeTiled failed");
    }
  }

  const int64_t n_tiles = (call->valid_cols + 127) / 128;
  const bool single_tile = (call->parts >= n_tiles);
  cudaError_t err = cudaSuccess;
  if (single_tile) {
    if (call->rows <= 8) {
      err = use_markov_bm<U, 8, true>(state, 0, call, w_tmap, stream);
    } else if (call->rows <= 16) {
      err = use_markov_bm<U, 16, true>(state, 1, call, w_tmap, stream);
    } else if (call->rows <= 32) {
      err = use_markov_bm<U, 32, true>(state, 2, call, w_tmap, stream);
    } else {
      err = use_markov_bm<U, 64, true>(state, 3, call, w_tmap, stream);
    }
  } else {
    if (call->rows <= 8) {
      err = use_markov_bm<U, 8, false>(state, 4, call, w_tmap, stream);
    } else if (call->rows <= 16) {
      err = use_markov_bm<U, 16, false>(state, 5, call, w_tmap, stream);
    } else if (call->rows <= 32) {
      err = use_markov_bm<U, 32, false>(state, 6, call, w_tmap, stream);
    } else {
      err = use_markov_bm<U, 64, false>(state, 7, call, w_tmap, stream);
    }
  }
  if (err != cudaSuccess) {
    return fail_markov(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_dspark_markov_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_markov<Use::kLaunch>(call, static_cast<cudaStream_t>(raw_stream));
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It raises the dynamic shared memory of
/// the kernel instance the call's rows and tile split select (once per device and instance), and
/// runs nothing on the device (`plan->runs` stays 0), refusing the calls the launch refuses.
extern "C" int32_t hlse_plan(
    const hlse_dspark_markov_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_dspark_markov_call*>(call);
  return use_markov<Use::kPlan>(reported, static_cast<cudaStream_t>(raw_stream));
}
