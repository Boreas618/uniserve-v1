// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a native CUDA library (`cuda.native`) for side-stream Engram
// prefetch, TP-sharded zero-TMEM MXFP8 WKV quarter projection with NVSwitch tagged mailbox
// publish, and fused PDL mailbox-collect + signed-sqrt stream gate:
// - `op = 0` (`engram_hash_fork_sm100` + `engram_lookup_all_sm100`): the step's n-gram hashes
//   (`engram_hash.cuh`, the main-stream hash kernel's body) and then the multi-layer MXFP8 table
//   lookup writing `[num_layers, tokens, cols * dim]` BF16, both on one branch stream started at
//   the step start, so neither sits on the main stream (sgl-nvidia-mega's `prologue_fork` slot).
//   Built with the hashing's shape as module fields (`HLSE_ENGRAM_HASH`).
// - `op = 1` (`engram_quant_sm100` + `engram_wkv_publish_tcgen05_sm100`): quantizes one reduced
//   Engram layer `[tokens, depth]` BF16 and computes this rank's contiguous `1/TP` WKV output
//   slice (`[tokens, quarter_cols]`) via single-split `tcgen05.mma.kind::mxf8f6f4` (64 TMEM cols
//   for `BM <= 32`, 0-ULP bit-exact with `block_linear_sm100` `op = 0` across `rows = 1..64`),
//   fusing tagged `(tag << 16) | bf16_bits` NVSwitch multicast
//   (`multimem.st.relaxed.sys.global.v4.bf16x2`, peer-unicast fallback) directly in the epilogue.
//   Executes on a branch stream (zero cross-GPU wait!) or inline on the main stream.
// - `op = 2` (`engram_collect_gate_sm100`): preloads immutable `q_weight` / `k_weight` via
//   `ld.global.nc.L1::no_allocate.L2::256B` + `pin_before_wait` before `griddepcontrol.wait`,
//   polls the 2-stage tagged symmetric mailbox with fail-stop `%globaltimer` deadline, computes
//   the exact `engram_gate_sm100` signed-sqrt gate (`0 ULP`), writes `[tokens, hc, hidden]` BF16,
//   and advances the device-side `epoch` counter in the last CTA (100% CUDA-Graph replayable).
// - `op = 3` (`engram_publish_bf16_sm100`): tags and publishes a precomputed local BF16 quarter
//   `[tokens, quarter_cols]` into the symmetric mailbox (used when an external GEMM computes the
//   quarter at larger batch sizes).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <type_traits>
#include "hlse_pdl.h"
#include "hlse_plan.h"

#ifdef HLSE_ENGRAM_HASH
#include "engram_hash.cuh"
#endif

typedef struct hlse_engram_overlap_call {
  const void* hashes_ptr;
  const void* table0_ptr;
  const void* scale0_ptr;
  const void* table1_ptr;
  const void* scale1_ptr;
  const void* table2_ptr;
  const void* scale2_ptr;
  const void* table3_ptr;
  const void* scale3_ptr;
  void* out_ptr;
  void* aux_ptr;
  void* unicast_ptr;
  void* multicast_ptr;
  void* peers_ptr;
  void* local_ptr;
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t first0;
  int64_t rows0;
  int64_t first1;
  int64_t rows1;
  int64_t first2;
  int64_t rows2;
  int64_t first3;
  int64_t rows3;
  int64_t tokens;
  int64_t num_layers;
  int64_t cols;
  int64_t dim;
  int64_t rank;
  int64_t ranks;
  float eps;
  int64_t op;
  // `op = 0` only: the hash kernel's operands (`engram_hash.cuh`); null for the other ops.
  const void* ids_ptr;
  const void* positions_ptr;
  const void* offsets_ptr;
  const void* history_ptr;
  const void* map_ptr;
  const void* multipliers_ptr;
  const void* primes_ptr;
  const void* starts_ptr;
  int64_t requests;
  int64_t vocabulary;
  char error[512];
} hlse_engram_overlap_call;

static_assert(sizeof(hlse_engram_overlap_call) == 856,
              "hlse_engram_overlap_call size must match engram_overlap_build.py");
static_assert(offsetof(hlse_engram_overlap_call, eps) == 248,
              "hlse_engram_overlap_call::eps offset must match engram_overlap_build.py");
static_assert(offsetof(hlse_engram_overlap_call, op) == 256,
              "hlse_engram_overlap_call::op offset must match engram_overlap_build.py");
static_assert(offsetof(hlse_engram_overlap_call, ids_ptr) == 264,
              "hlse_engram_overlap_call::ids_ptr offset must match engram_overlap_build.py");
static_assert(offsetof(hlse_engram_overlap_call, error) == 344,
              "hlse_engram_overlap_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxDevices = 16;
static constexpr int kMaxEngramLayers = 4;
static constexpr int kControlStrideBytes = 64;
static constexpr uint64_t kPollTimeoutNs = 5000000000ULL;  // 5 s fail-stop deadline

// Device-resident per-layer mailbox control state (`Fill::Zero` initialized on allocation).
struct alignas(64) MailboxControl {
  uint32_t epoch;
  uint32_t arrivals;
};

static_assert(sizeof(MailboxControl) == kControlStrideBytes,
              "MailboxControl must match kControlStrideBytes");

// ---------------------------------------------------------------------------
// Shared device helpers
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ const T* launder_after_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t ld_global_i32(const void* ptr) {
  int32_t v;
  asm("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// Pre-wait streaming read-only load for immutable checkpoint weights (`q_weight`, `k_weight`):
// bypasses L1 (`L1::no_allocate`) and prefetches 256B L2 sectors (`L2::256B`). Paired with
// `pdl_wait_pin_u4x4` (which passes the loaded registers as inputs to `griddepcontrol.wait`) so
// `ptxas` cannot sink any pre-wait weight load below `ACQBULK`.
__device__ __forceinline__ uint4 ld_nc_stream_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

// Keep pre-wait static weight loads strictly above `griddepcontrol.wait` (`ACQBULK`).
// Passing `dep` into a never-taken predicated trap (guarded by a non-null runtime pointer `never`)
// creates a real PTX data dependency that `ptxas` cannot sink past `ACQBULK` or dead-code eliminate.
__device__ __forceinline__ void pin_before_wait(uint32_t dep, const void* non_null_ptr) {
  const uint64_t never = reinterpret_cast<uint64_t>(non_null_ptr);
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :
      : "r"(dep), "l"(never)
      : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t tag_for_epoch(uint32_t epoch) {
  return 1u + (epoch % 65535u);
}

__device__ __forceinline__ uint8_t e8m0_pow2_ceil(float x) {
  const uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ void publish_tagged_u4(
    void* multicast_ptr,
    void* peers_ptr,
    int64_t region_bytes,
    int64_t ranks,
    int64_t word_offset,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if (multicast_ptr != nullptr) {
    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<uint32_t*>(multicast_ptr) + word_offset);
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                 : "memory");
    return;
  }
#endif
  for (int64_t p = 0; p < ranks; ++p) {
    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(peers_ptr) + p * region_bytes) +
        word_offset);
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                 : "memory");
  }
}

// ---------------------------------------------------------------------------
// 0a. The step's Engram n-gram hashes (`op = 0`, before the lookup on the same stream).
//     Grid: [ceil(tokens / 4)], Block: 128 threads (one warp per token). The same body as the
//     main-stream `engram_hash_sm100`, so the hashes are bitwise equal to it.
// ---------------------------------------------------------------------------

#ifdef HLSE_ENGRAM_HASH
__global__ void __launch_bounds__(128) engram_hash_fork_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const uint32_t* __restrict__ offsets_ptr,
    const uint32_t* __restrict__ history_ptr,
    const int32_t* __restrict__ map_ptr,
    const uint32_t* __restrict__ multipliers_ptr,
    const int32_t* __restrict__ primes_ptr,
    const int32_t* __restrict__ starts_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t vocabulary) {
  // The engram's vocabulary map and hash tables: model parameters, which no kernel of a step
  // writes, read through the read-only path.
  HLSE_PDL_CONSTANT(map_ptr);
  HLSE_PDL_CONSTANT(multipliers_ptr);
  HLSE_PDL_CONSTANT(primes_ptr);
  HLSE_PDL_CONSTANT(starts_ptr);
  // Dependency wait: the step's ids, positions, offsets and history are read only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  dsv41_engram_hash<HLSE_LAYERS, HLSE_NGRAM, HLSE_HEADS,
                    HLSE_PER_TOKEN_HISTORY != 0>(
      launder_after_wait(ids_ptr), launder_after_wait(positions_ptr),
      launder_after_wait(offsets_ptr), launder_after_wait(history_ptr), map_ptr,
      multipliers_ptr, primes_ptr, starts_ptr, out_ptr, requests, tokens, vocabulary);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif

// ---------------------------------------------------------------------------
// 0. Multi-layer PDL MXFP8 Engram lookup (`op = 0`)
//    Grid: [tokens, cols, num_layers], Block: 32 threads.
//    Writes `[num_layers, tokens, cols * dim]` BF16 (0-ULP identical to `engram_lookup_sm100`).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32) engram_lookup_all_sm100(
    const int32_t* __restrict__ hashes_ptr,
    const uint8_t* __restrict__ t0,
    const uint8_t* __restrict__ s0,
    int64_t first0,
    int64_t rows0,
    const uint8_t* __restrict__ t1,
    const uint8_t* __restrict__ s1,
    int64_t first1,
    int64_t rows1,
    const uint8_t* __restrict__ t2,
    const uint8_t* __restrict__ s2,
    int64_t first2,
    int64_t rows2,
    const uint8_t* __restrict__ t3,
    const uint8_t* __restrict__ s3,
    int64_t first3,
    int64_t rows3,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t tokens,
    int64_t num_layers,
    int64_t cols,
    int64_t dim) {
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(t0);
  HLSE_PDL_CONSTANT(s0);
  HLSE_PDL_CONSTANT(first0);
  HLSE_PDL_CONSTANT(t1);
  HLSE_PDL_CONSTANT(s1);
  HLSE_PDL_CONSTANT(first1);
  HLSE_PDL_CONSTANT(t2);
  HLSE_PDL_CONSTANT(s2);
  HLSE_PDL_CONSTANT(first2);
  HLSE_PDL_CONSTANT(t3);
  HLSE_PDL_CONSTANT(s3);
  HLSE_PDL_CONSTANT(first3);
  HLSE_PDL_CONSTANT(dim);
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t col = static_cast<int64_t>(blockIdx.y);
  const int64_t layer = static_cast<int64_t>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);

  const uint8_t* table_ptr = t0;
  const uint8_t* scale_ptr = s0;
  int64_t first = first0;
  int64_t rows = rows0;
  if (layer == 1) {
    table_ptr = t1;
    scale_ptr = s1;
    first = first1;
    rows = rows1;
  } else if (layer == 2) {
    table_ptr = t2;
    scale_ptr = s2;
    first = first2;
    rows = rows2;
  } else if (layer == 3) {
    table_ptr = t3;
    scale_ptr = s3;
    first = first3;
    rows = rows3;
  }

  // Dependency wait: touch step-written `hashes_ptr` strictly after `ACQBULK`.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  hashes_ptr = launder_after_wait(hashes_ptr);

  const int64_t row =
      static_cast<int64_t>(ld_global_i32(hashes_ptr + (tok * num_layers + layer) * cols + col)) -
      first;
  const bool mine = (row >= 0) && (row < rows);
  __nv_bfloat16* dst = out_ptr + ((layer * tokens + tok) * cols + col) * dim;

  if (!mine) {
    if ((dim & 127) == 0) {
      for (int c4 = lane * 4; c4 < dim; c4 += 128) {
        *reinterpret_cast<uint2*>(dst + c4) = make_uint2(0u, 0u);
      }
    } else if ((dim & 63) == 0) {
      for (int c2 = lane * 2; c2 < dim; c2 += 64) {
        *reinterpret_cast<uint32_t*>(dst + c2) = 0u;
      }
    } else {
      for (int c = lane; c < dim; c += 32) {
        *reinterpret_cast<uint16_t*>(dst + c) = 0u;
      }
    }
  } else {
    const uint8_t* t_row = table_ptr + row * dim;
    const uint8_t* s_row = scale_ptr + row * (dim >> 5);
    if ((dim & 127) == 0) {
      for (int c4 = lane * 4; c4 < dim; c4 += 128) {
        const uint32_t packed4 = __ldg(reinterpret_cast<const uint32_t*>(t_row + c4));
        const uint8_t sc_byte = __ldg(s_row + (c4 >> 5));
        const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
        const float2 f0 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed4 & 0xFFFFu));
        const float2 f1 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed4 >> 16));
        __nv_bfloat162 out2[2] = {
            __floats2bfloat162_rn(f0.x * scale, f0.y * scale),
            __floats2bfloat162_rn(f1.x * scale, f1.y * scale),
        };
        *reinterpret_cast<uint2*>(dst + c4) = *reinterpret_cast<const uint2*>(out2);
      }
    } else if ((dim & 63) == 0) {
      for (int c2 = lane * 2; c2 < dim; c2 += 64) {
        const uint16_t packed2 = __ldg(reinterpret_cast<const uint16_t*>(t_row + c2));
        const uint8_t sc_byte = __ldg(s_row + (c2 >> 5));
        const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
        const float2 f0 = e4m3x2_to_f32x2(packed2);
        *reinterpret_cast<__nv_bfloat162*>(dst + c2) =
            __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
      }
    } else {
      for (int c = lane; c < dim; c += 32) {
        const uint16_t packed1 = static_cast<uint16_t>(__ldg(t_row + c));
        const uint8_t sc_byte = __ldg(s_row + (c >> 5));
        const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
        const float2 f0 = e4m3x2_to_f32x2(packed1);
        dst[c] = __float2bfloat16_rn(f0.x * scale);
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// 1a. Bit-exact MXFP8 quantization (`engram_quant_sm100`, matches `quantize_sm100` 0 ULP)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) engram_quant_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t rows,
    int64_t width) {
  const int64_t n_u4 = rows * (width >> 3);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  asm volatile("griddepcontrol.wait;" : : : "memory");
  x_ptr = launder_after_wait(x_ptr);

  if (idx < n_u4) {
    uint4 raw = ld_global_u4(x_ptr + idx * 8);
    uint32_t* p = reinterpret_cast<uint32_t*>(&raw);
    float v[8];
    float amax = 1e-4f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&p[k]));
      v[2 * k] = f.x;
      v[2 * k + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    const unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

    const uint8_t exp_code = e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      packed[k] = pack_e4m3x2(v[2 * k] * inv_scale, v[2 * k + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] = *reinterpret_cast<uint2*>(packed);
    if ((threadIdx.x & 3) == 0) {
      scales_ptr[idx >> 2] = exp_code;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// 1b. Bit-exact `tcgen05` MXFP8 `engram_wkv_publish_tcgen05_sm100` (`op = 1`)
//     Single-split (`splits = 1`, `K_SLAB = 128`, `STAGES = 3`) `tcgen05.mma.kind::mxf8f6f4`
//     matching `block_linear_sm100` `op = 0` instruction-for-instruction (0-ULP bit-exact on
//     `K = 6144, N = 25600` across `rows = 1..64` so Shadow Sandbox Strict has zero MoE routing
//     drift), using only 64 TMEM cols for `BM <= 32` (12.5% of SM TMEM across 50 CTAs) and fusing
//     NVSwitch `multimem.st` tagged mailbox publish directly into the epilogue.
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ULL;
static constexpr uint64_t kL2EvictLast = 0x14F0000000000000ULL;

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
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr));
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_expect_tx_only(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(tx_bytes));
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

__device__ __forceinline__ void tcgen05_mma_mxf8(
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
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :
               : "r"(mbar_smem));
}

template <int CHUNK>
__device__ __forceinline__ void publish_tmem_chunk(
    const float* v,
    int cur_lim,
    int row0,
    int lane,
    int64_t stage_base,
    int64_t wkv_out,
    int64_t col_global,
    uint32_t tag_hi,
    void* multicast_ptr,
    void* peers_ptr,
    int64_t region_bytes,
    int64_t ranks) {
  auto emit_row = [&](int m) {
    const uint32_t b16 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v[m])));
    const uint32_t tagged = tag_hi | b16;
    const uint32_t w0 = tagged;
    const uint32_t w1 = __shfl_down_sync(0xFFFFFFFFu, tagged, 1);
    const uint32_t w2 = __shfl_down_sync(0xFFFFFFFFu, tagged, 2);
    const uint32_t w3 = __shfl_down_sync(0xFFFFFFFFu, tagged, 3);
    if ((lane & 3) == 0) {
      const int64_t word_off =
          stage_base + static_cast<int64_t>(row0 + m) * wkv_out + col_global;
      publish_tagged_u4(multicast_ptr, peers_ptr, region_bytes, ranks, word_off, w0, w1, w2, w3);
    }
  };
  if (cur_lim == CHUNK) {
#pragma unroll
    for (int m = 0; m < CHUNK; ++m) {
      emit_row(m);
    }
  } else {
#pragma unroll
    for (int m = 0; m < CHUNK; ++m) {
      if (m < cur_lim) {
        emit_row(m);
      }
    }
  }
}
#endif

template <int BM>
__host__ __device__ constexpr size_t tcgen05_wkv_smem_bytes() {
  constexpr int kStages = 3;
  return static_cast<size_t>(kStages) * (16384u + static_cast<size_t>(BM) * 128u + 1024u) + 128u;
}

inline bool encode_tmap_u8_2d(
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
             map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(base), global_dim,
             global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int BM>
__global__ void __launch_bounds__(224, (BM == 64) ? 2 : 3) engram_wkv_publish_tcgen05_sm100(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    void* __restrict__ multicast_ptr,
    void* __restrict__ peers_ptr,
    void* __restrict__ local_ptr,
    int64_t region_bytes,
    int64_t rows,
    int64_t start_col,
    int64_t wkv_out,
    int64_t depth,
    int64_t max_rows,
    int64_t layer_slot,
    int64_t ranks) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(w_sc_ptr);
  HLSE_PDL_CONSTANT(depth);
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64, "BM must be 8, 16, 32, or 64");
  static constexpr int STAGES = 3;
  static constexpr int ACC_COLS = (BM < 32) ? 32 : BM;
  static constexpr int TMEM_COLS = (BM == 64) ? 128 : 64;
  static_assert(ACC_COLS + STAGES * 8 <= TMEM_COLS, "TMEM columns must fit");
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
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sfb + STAGES);
  __shared__ uint32_t s_tmem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = static_cast<int>(blockIdx.x);
  const int n0_local = nt * 128;
  const int ks_w = static_cast<int>(depth >> 5);
  const int n_slabs = static_cast<int>(depth >> 7);
  const int pre_w = min(STAGES, n_slabs);

  // Pre-wait prologue: Warp 4 initializes mbarriers and TMA-streams initial static weight slabs
  // with `L2_EVICT_FIRST`; Warp 6 preloads slab-0 static weight scales pinned above `ACQBULK`.
  uint32_t ws0_pre = 0x7F7F7F7Fu;
  uint32_t ws1_pre = 0x7F7F7F7Fu;
  uint32_t ws2_pre = 0x7F7F7F7Fu;
  uint32_t ws3_pre = 0x7F7F7F7Fu;
  if (warp == 4) {
    if (elect_one()) {
#pragma unroll
      for (int s = 0; s < STAGES; ++s) {
        mbar_init(smem_u32(&s_mbars[s]), 33);
        mbar_init(smem_u32(&s_mbars[STAGES + s]), 1);
      }
      mbar_init(smem_u32(&s_mbars[2 * STAGES]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
      for (int s = 0; s < pre_w; ++s) {
        const uint32_t fb = smem_u32(&s_mbars[s]);
        mbar_expect_tx_only(fb, static_cast<uint32_t>(W_BYTES));
        tma_load_2d_hint(smem_u32(s_w[s]), &w_tmap, s * 128, n0_local, fb, kL2EvictFirst);
      }
    }
  } else if (warp == 6) {
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0_local >> 5) * ks_w;
    ws0_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 0 * ks_w));
    ws1_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 1 * ks_w));
    ws2_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 2 * ks_w));
    ws3_pre = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 3 * ks_w));
    pin_before_wait(ws0_pre ^ ws1_pre ^ ws2_pre ^ ws3_pre, w_sc_ptr);
  }

  // Dependency wait: read only immutable weights above; touch step-written activations below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  a_ptr = launder_after_wait(a_ptr);
  a_sc_ptr = launder_after_wait(a_sc_ptr);
  if (warp == 0) {
    const uint32_t a = smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  const uint32_t full_bar_base = smem_u32(&s_mbars[0]);
  const uint32_t empty_bar_base = smem_u32(&s_mbars[STAGES]);
  const uint32_t acc_full_bar = smem_u32(&s_mbars[2 * STAGES]);

  if (warp == 4) {
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      const uint32_t tx = static_cast<uint32_t>(W_BYTES + ((BM >= 32) ? A_BYTES : 0));
      for (int si = 0; si < n_slabs; ++si) {
        const int k = si * 128;
        const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
        const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
        if (si >= STAGES) {
          mbar_wait(empty_bar, empty_ph);
        }
        if (si < pre_w) {
          if constexpr (BM >= 32) {
            mbar_expect_tx(full_bar, static_cast<uint32_t>(A_BYTES));
            tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, 0, full_bar, kL2EvictLast);
          } else {
            mbar_arrive(full_bar);
          }
        } else {
          mbar_expect_tx(full_bar, tx);
          tma_load_2d_hint(smem_u32(s_w[stage]), &w_tmap, k, n0_local, full_bar, kL2EvictFirst);
          if constexpr (BM >= 32) {
            tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, 0, full_bar, kL2EvictLast);
          }
        }
        if (++stage == STAGES) {
          stage = 0;
          empty_ph ^= 1u;
        }
      }
    }
  } else if (warp == 6) {
    int stage = 0;
    uint32_t empty_ph = 1u;
    const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(n0_local >> 5) * ks_w;
    for (int si = 0; si < n_slabs; ++si) {
      const int k = si * 128;
      const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
      const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
      if (si >= STAGES) {
        mbar_wait(empty_bar, empty_ph);
      }

      const int ks = k >> 5;
      uint32_t ws0, ws1, ws2, ws3;
      if (si == 0) {
        ws0 = ws0_pre;
        ws1 = ws1_pre;
        ws2 = ws2_pre;
        ws3 = ws3_pre;
      } else {
        ws0 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 0 * ks_w + ks));
        ws1 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 1 * ks_w + ks));
        ws2 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 2 * ks_w + ks));
        ws3 = __ldg(reinterpret_cast<const uint32_t*>(w_sc_g + 3 * ks_w + ks));
      }
      reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(ws0, ws1, ws2, ws3);

      if constexpr (BM <= 16) {
        uint8_t* sa = s_a[stage];
        constexpr int ITERS = (BM * 8) / 32;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
          const int idx = it * 32 + lane;
          const int r = idx >> 3;
          const int c16 = idx & 7;
          const uint4 v =
              (r < static_cast<int>(rows))
                  ? ld_global_u4(a_ptr + static_cast<int64_t>(r) * depth + k + (c16 << 4))
                  : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sa[r * 128 + ((c16 ^ (r & 7)) << 4)]) = v;
        }
      }

      const uint32_t as0 =
          (lane < BM && lane < static_cast<int>(rows))
              ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(lane) * ks_w + ks)
              : 0x7F7F7F7Fu;
      const uint32_t as1 =
          (BM >= 64 && 32 + lane < static_cast<int>(rows))
              ? ld_global_u32(a_sc_ptr + static_cast<int64_t>(32 + lane) * ks_w + ks)
              : 0x7F7F7F7Fu;
      reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
          make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      mbar_arrive(full_bar);
      if (++stage == STAGES) {
        stage = 0;
        empty_ph ^= 1u;
      }
    }
  } else if (warp == 5) {
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      const uint32_t t_sf_base = tmem + static_cast<uint32_t>(ACC_COLS);
      int stage = 0;
      uint32_t full_ph = 0u;
      for (int si = 0; si < n_slabs; ++si) {
        const uint32_t full_bar = full_bar_base + static_cast<uint32_t>(stage) * 8u;
        const uint32_t empty_bar = empty_bar_base + static_cast<uint32_t>(stage) * 8u;
        mbar_wait(full_bar, full_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t t_sfa = t_sf_base + static_cast<uint32_t>(stage * 8);
        const uint32_t t_sfb = t_sfa + 4u;
        tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
        tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
        const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
        const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
        const int acc = (si > 0) ? 1 : 0;
        tcgen05_mma_mxf8(tmem, da + 0, db + 0, IDESC[0], t_sfa, t_sfb, acc);
        tcgen05_mma_mxf8(tmem, da + 2, db + 2, IDESC[1], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 4, db + 4, IDESC[2], t_sfa, t_sfb, 1);
        tcgen05_mma_mxf8(tmem, da + 6, db + 6, IDESC[3], t_sfa, t_sfb, 1);
        tcgen05_commit(empty_bar);
        if (++stage == STAGES) {
          stage = 0;
          full_ph ^= 1u;
        }
      }
      tcgen05_commit(acc_full_bar);
    }
  } else {
    // Warps 0..3 epilogue: read 128 output rows from TMEM and publish tagged BF16 directly
    // into all ranks' symmetric mailbox via NVSwitch `multimem.st` (0 HBM round-trip).
    const auto* ctrl = reinterpret_cast<const MailboxControl*>(
        static_cast<const uint8_t*>(local_ptr) + layer_slot * kControlStrideBytes);
    const uint32_t epoch = ld_relaxed_gpu_u32(&ctrl->epoch);
    const int64_t stage_idx = static_cast<int64_t>(epoch & 1u);
    const uint32_t tag_hi = tag_for_epoch(epoch) << 16;
    const int64_t stage_base = (layer_slot * 2 + stage_idx) * max_rows * wkv_out;
    const int64_t col_global = start_col + n0_local + warp * 32 + lane;
    const int m_lim = min(BM, static_cast<int>(rows));

    mbar_wait(acc_full_bar, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    const uint32_t td = tmem + (static_cast<uint32_t>(warp) << 21);

    if constexpr (BM == 8) {
      float v[8];
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
            "=f"(v[7])
          : "r"(td));
      publish_tmem_chunk<8>(
          v, m_lim, 0, lane, stage_base, wkv_out, col_global, tag_hi, multicast_ptr, peers_ptr,
          region_bytes, ranks);
    } else if constexpr (BM == 16) {
      float v[16];
      asm volatile(
          "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
          "tcgen05.wait::ld.sync.aligned;\n"
          : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
            "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
            "=f"(v[14]), "=f"(v[15])
          : "r"(td));
      publish_tmem_chunk<16>(
          v, m_lim, 0, lane, stage_base, wkv_out, col_global, tag_hi, multicast_ptr, peers_ptr,
          region_bytes, ranks);
    } else {
      constexpr int CHUNKS = BM / 16;
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        const int row0 = c * 16;
        if (row0 < m_lim) {
          float v[16];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
              : "r"(td + static_cast<uint32_t>(row0)));
          publish_tmem_chunk<16>(
              v, min(16, m_lim - row0), row0, lane, stage_base, wkv_out, col_global, tag_hi,
              multicast_ptr, peers_ptr, region_bytes, ranks);
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#else
  (void)w_tmap; (void)a_tmap; (void)a_ptr; (void)a_sc_ptr; (void)w_sc_ptr;
  (void)multicast_ptr; (void)peers_ptr; (void)local_ptr;
  (void)region_bytes; (void)rows; (void)start_col; (void)wkv_out;
  (void)depth; (void)max_rows; (void)layer_slot; (void)ranks;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 1c. Standalone BF16-quarter tagged mailbox publish (`op = 3`)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) engram_publish_bf16_sm100(
    const __nv_bfloat16* __restrict__ quarter_ptr,
    void* __restrict__ multicast_ptr,
    void* __restrict__ peers_ptr,
    void* __restrict__ local_ptr,
    int64_t region_bytes,
    int64_t rows,
    int64_t quarter_cols,
    int64_t start_col,
    int64_t wkv_out,
    int64_t max_rows,
    int64_t layer_slot,
    int64_t ranks) {
  const int64_t idx_u4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t cols_u4 = quarter_cols >> 3;
  const int64_t total_u4 = rows * cols_u4;

  asm volatile("griddepcontrol.wait;" : : : "memory");
  quarter_ptr = launder_after_wait(quarter_ptr);

  if (idx_u4 < total_u4) {
    const auto* ctrl = reinterpret_cast<const MailboxControl*>(
        static_cast<const uint8_t*>(local_ptr) + layer_slot * kControlStrideBytes);
    const uint32_t epoch = ld_relaxed_gpu_u32(&ctrl->epoch);
    const int64_t stage = static_cast<int64_t>(epoch & 1u);
    const uint32_t tag_hi = tag_for_epoch(epoch) << 16;

    const int64_t row = idx_u4 / cols_u4;
    const int64_t col = (idx_u4 - row * cols_u4) << 3;
    const uint4 raw = ld_global_u4(quarter_ptr + row * quarter_cols + col);
    const int64_t word_off =
        ((layer_slot * 2 + stage) * max_rows + row) * wkv_out + start_col + col;

    publish_tagged_u4(
        multicast_ptr, peers_ptr, region_bytes, ranks, word_off,
        tag_hi | (raw.x & 0xFFFFu), tag_hi | (raw.x >> 16),
        tag_hi | (raw.y & 0xFFFFu), tag_hi | (raw.y >> 16));
    publish_tagged_u4(
        multicast_ptr, peers_ptr, region_bytes, ranks, word_off + 4,
        tag_hi | (raw.z & 0xFFFFu), tag_hi | (raw.z >> 16),
        tag_hi | (raw.w & 0xFFFFu), tag_hi | (raw.w >> 16));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// 2. Fused PDL Mailbox Collect + Signed-Sqrt Engram Stream Gate (`op = 2`)
//    Grid: [tokens, HC, 1], Block: 320 threads (16 BF16 elements/thread for DIM = 5120).
//    - Preloads immutable `q_weight` and `k_weight` via `LDG.E.NA.LTC256B.CONSTANT` pinned
//      strictly above `ACQBULK` via `pin_before_wait_u4x4`.
//    - Polls this rank's symmetric `unicast` mailbox (`ld.relaxed.sys.global.v4.u32`) for
//      `tag = 1 + (epoch % 65535)` with a 5 s `%globaltimer` fail-stop deadline.
//    - Exact instruction-for-instruction match with `engram_gate_sm100` (0 ULP), eliminating
//      the `[tokens, 25600]` BF16 intermediate buffer and collect launch completely.
//    - Last CTA advances `control[layer_slot].epoch` on device (100% CUDA-Graph replayable).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 poll_mailbox_bf16x8(const uint4* src_u4, uint32_t tag) {
  auto ready = [&](const uint4& v) -> bool {
    return ((v.x >> 16) == tag) && ((v.y >> 16) == tag) &&
           ((v.z >> 16) == tag) && ((v.w >> 16) == tag);
  };
  uint4 a = ld_relaxed_sys_u4(src_u4 + 0);
  uint4 b = ld_relaxed_sys_u4(src_u4 + 1);
  if (!ready(a) || !ready(b)) {
    const uint64_t deadline = read_globaltimer() + kPollTimeoutNs;
    while (!ready(a) || !ready(b)) {
      if (read_globaltimer() > deadline) {
        __trap();
      }
      if (!ready(a)) a = ld_relaxed_sys_u4(src_u4 + 0);
      if (!ready(b)) b = ld_relaxed_sys_u4(src_u4 + 1);
    }
  }
  const uint32_t p0 = (a.x & 0xFFFFu) | ((a.y & 0xFFFFu) << 16);
  const uint32_t p1 = (a.z & 0xFFFFu) | ((a.w & 0xFFFFu) << 16);
  const uint32_t p2 = (b.x & 0xFFFFu) | ((b.y & 0xFFFFu) << 16);
  const uint32_t p3 = (b.z & 0xFFFFu) | ((b.w & 0xFFFFu) << 16);
  return make_uint4(p0, p1, p2, p3);
}

template <int HC>
__global__ void __launch_bounds__(320, 3) engram_collect_gate_sm100(
    const __nv_bfloat16* __restrict__ h_ptr,
    const __nv_bfloat16* __restrict__ q_weight_ptr,
    const __nv_bfloat16* __restrict__ k_weight_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const void* __restrict__ unicast_ptr,
    void* __restrict__ local_ptr,
    int64_t max_rows,
    int64_t layer_slot,
    float eps) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(q_weight_ptr);
  HLSE_PDL_CONSTANT(k_weight_ptr);
  static constexpr int DIM = 5120;
  static constexpr int WKV_OUT = (HC + 1) * DIM;

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t stream = static_cast<int64_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Pre-`griddepcontrol.wait`: L2-prefetch dynamic `h_ptr` and preload immutable `q_weight` /
  // `k_weight` strictly above `ACQBULK`.
  const int64_t h_off = (tok * HC + stream) * DIM;
  const int64_t w_off = stream * DIM;
  asm volatile("prefetch.global.L2 [%0];" : : "l"(h_ptr + h_off + tid * 16));
  const uint4 q0 = ld_nc_stream_u4(q_weight_ptr + w_off + tid * 16 + 0);
  const uint4 q1 = ld_nc_stream_u4(q_weight_ptr + w_off + tid * 16 + 8);
  const uint4 k0 = ld_nc_stream_u4(k_weight_ptr + w_off + tid * 16 + 0);
  const uint4 k1 = ld_nc_stream_u4(k_weight_ptr + w_off + tid * 16 + 8);

  // Dependency wait: pin q0/q1/k0/k1 above `ACQBULK` via `pin_before_wait`.
  pin_before_wait(q0.x ^ q1.x ^ k0.x ^ k1.x, q_weight_ptr);
  asm volatile("griddepcontrol.wait;" : : : "memory");
  h_ptr = launder_after_wait(h_ptr);

  auto* ctrl = reinterpret_cast<MailboxControl*>(
      static_cast<uint8_t*>(local_ptr) + layer_slot * kControlStrideBytes);
  const uint32_t epoch = ld_relaxed_gpu_u32(&ctrl->epoch);
  const int64_t stage = static_cast<int64_t>(epoch & 1u);
  const uint32_t tag = tag_for_epoch(epoch);

  const uint4 h0 = ld_global_u4(h_ptr + h_off + tid * 16 + 0);
  const uint4 h1 = ld_global_u4(h_ptr + h_off + tid * 16 + 8);

  float hs = 0.0f;
  {
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 a = __bfloat1622float2(bh0[j]);
      float2 b = __bfloat1622float2(bh1[j]);
      hs = fmaf(a.x, a.x, fmaf(a.y, a.y, hs));
      hs = fmaf(b.x, b.x, fmaf(b.y, b.y, hs));
    }
  }

  const uint32_t* mb_row = reinterpret_cast<const uint32_t*>(unicast_ptr) +
                           ((layer_slot * 2 + stage) * max_rows + tok) * WKV_OUT;
  const uint4 key0 =
      poll_mailbox_bf16x8(reinterpret_cast<const uint4*>(mb_row + stream * DIM + tid * 16), tag);
  const uint4 key1 = poll_mailbox_bf16x8(
      reinterpret_cast<const uint4*>(mb_row + stream * DIM + tid * 16 + 8), tag);

  float ks = 0.0f;
  float dot = 0.0f;
  {
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
    const __nv_bfloat162* bq0 = reinterpret_cast<const __nv_bfloat162*>(&q0);
    const __nv_bfloat162* bk0 = reinterpret_cast<const __nv_bfloat162*>(&k0);
    const __nv_bfloat162* bkey0 = reinterpret_cast<const __nv_bfloat162*>(&key0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fh = __bfloat1622float2(bh0[j]);
      float2 fq = __bfloat1622float2(bq0[j]);
      float2 fk = __bfloat1622float2(bk0[j]);
      float2 fkey = __bfloat1622float2(bkey0[j]);
      ks = fmaf(fkey.x, fkey.x, fmaf(fkey.y, fkey.y, ks));
      dot = fmaf(fh.x * (fq.x * fk.x), fkey.x, fmaf(fh.y * (fq.y * fk.y), fkey.y, dot));
    }
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
    const __nv_bfloat162* bq1 = reinterpret_cast<const __nv_bfloat162*>(&q1);
    const __nv_bfloat162* bk1 = reinterpret_cast<const __nv_bfloat162*>(&k1);
    const __nv_bfloat162* bkey1 = reinterpret_cast<const __nv_bfloat162*>(&key1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fh = __bfloat1622float2(bh1[j]);
      float2 fq = __bfloat1622float2(bq1[j]);
      float2 fk = __bfloat1622float2(bk1[j]);
      float2 fkey = __bfloat1622float2(bkey1[j]);
      ks = fmaf(fkey.x, fkey.x, fmaf(fkey.y, fkey.y, ks));
      dot = fmaf(fh.x * (fq.x * fk.x), fkey.x, fmaf(fh.y * (fq.y * fk.y), fkey.y, dot));
    }
  }

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    hs += __shfl_xor_sync(0xFFFFFFFFu, hs, d);
    ks += __shfl_xor_sync(0xFFFFFFFFu, ks, d);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
  }
  __shared__ float s_red[3][10];
  if (lane == 0) {
    s_red[0][warp] = hs;
    s_red[1][warp] = ks;
    s_red[2][warp] = dot;
  }
  __syncthreads();
  if (warp == 0) {
    float th = (lane < 10) ? s_red[0][lane] : 0.0f;
    float tk = (lane < 10) ? s_red[1][lane] : 0.0f;
    float td = (lane < 10) ? s_red[2][lane] : 0.0f;
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
      th += __shfl_xor_sync(0xFFFFFFFFu, th, d);
      tk += __shfl_xor_sync(0xFFFFFFFFu, tk, d);
      td += __shfl_xor_sync(0xFFFFFFFFu, td, d);
    }
    if (lane == 0) {
      const float rstd = rsqrtf(th * (1.0f / static_cast<float>(DIM)) + eps) *
                         rsqrtf(tk * (1.0f / static_cast<float>(DIM)) + eps);
      const float d_scaled = td * rstd * rsqrtf(static_cast<float>(DIM));
      const float root = sqrtf(fmaxf(fabsf(d_scaled), 1e-6f));
      const float signed_root = (d_scaled < 0.0f) ? -root : root;
      s_red[0][0] = 1.0f / (1.0f + expf(-signed_root));
    }
  }
  __syncthreads();
  const float gate = s_red[0][0];

  const uint4 val0 =
      poll_mailbox_bf16x8(reinterpret_cast<const uint4*>(mb_row + HC * DIM + tid * 16), tag);
  const uint4 val1 =
      poll_mailbox_bf16x8(reinterpret_cast<const uint4*>(mb_row + HC * DIM + tid * 16 + 8), tag);
  {
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
    const __nv_bfloat162* bv0 = reinterpret_cast<const __nv_bfloat162*>(&val0);
    __nv_bfloat162 o0[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fh = __bfloat1622float2(bh0[j]);
      float2 fv = __bfloat1622float2(bv0[j]);
      o0[j] = __floats2bfloat162_rn(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y));
    }
    *reinterpret_cast<uint4*>(out_ptr + h_off + tid * 16 + 0) = *reinterpret_cast<const uint4*>(o0);

    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
    const __nv_bfloat162* bv1 = reinterpret_cast<const __nv_bfloat162*>(&val1);
    __nv_bfloat162 o1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fh = __bfloat1622float2(bh1[j]);
      float2 fv = __bfloat1622float2(bv1[j]);
      o1[j] = __floats2bfloat162_rn(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y));
    }
    *reinterpret_cast<uint4*>(out_ptr + h_off + tid * 16 + 8) = *reinterpret_cast<const uint4*>(o1);
  }

  // Advance device-side epoch strictly after all CTAs finished reading this stage's mailbox slots.
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const uint32_t total_ctas = gridDim.x * gridDim.y;
    const uint32_t done = atomicAdd(&ctrl->arrivals, 1u) + 1u;
    if (done == total_ctas) {
      ctrl->arrivals = 0u;
      asm volatile("st.release.gpu.global.u32 [%0], %1;"
                   :
                   : "l"(&ctrl->epoch), "r"(epoch + 1u)
                   : "memory");
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

// ---------------------------------------------------------------------------
// Host launch helpers (cached dynamic SMEM attribute + PDL launch)
// ---------------------------------------------------------------------------

struct DeviceState {
  std::mutex mu;
  std::atomic<bool> ready[4];

  DeviceState() {
    for (int i = 0; i < 4; ++i) {
      ready[i].store(false, std::memory_order_relaxed);
    }
  }
};

DeviceState& device_state(int device) {
  static DeviceState states[kMaxDevices];
  return states[device];
}

int32_t fail(hlse_engram_overlap_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

// Raises the dynamic shared memory (past 40 KiB) of the kernel instance in slot `kid` on the
// state's device, once per device and slot. The plan entry reaches it for the slot the call
// selects before any capture of a launch, so a launch finds the slot raised; a launch without a
// plan before it raises it here with the thread's capture mode relaxed, so a capture open
// elsewhere in the process does not refuse the call.
template <typename KernelFn>
cudaError_t ensure_smem(DeviceState& state, int kid, KernelFn kernel, size_t smem) {
  if (smem <= 40u * 1024u || state.ready[kid].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(state.mu);
  if (state.ready[kid].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
  const cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
  if (swapped) {
    cudaStreamCaptureMode restore_mode = prev_mode;
    (void)cudaThreadExchangeStreamCaptureMode(&restore_mode);
  }
  if (err == cudaSuccess) {
    state.ready[kid].store(true, std::memory_order_release);
  }
  return err;
}

// Calls `use` with the tile height (`std::integral_constant<int, BM>`) and the per-device slot of
// the WKV publish instance (op 1) a step of `tokens` rows takes: the one choice the plan entry and
// the launch share.
template <typename Visit>
cudaError_t with_wkv_instance(int64_t tokens, Visit use) {
  if (tokens <= 8) {
    return use(std::integral_constant<int, 8>{}, 0);
  }
  if (tokens <= 16) {
    return use(std::integral_constant<int, 16>{}, 1);
  }
  if (tokens <= 32) {
    return use(std::integral_constant<int, 32>{}, 2);
  }
  return use(std::integral_constant<int, 64>{}, 3);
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

}  // namespace

extern "C" int32_t hlse_launch(hlse_engram_overlap_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->tokens <= 0) {
    return 0;
  }

  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail(call, "engram_overlap_sm100: invalid CUDA device");
  }
  DeviceState& state = device_state(device);

  if (call->op == 0) {
    // The step's hashes (`hashes_ptr`, written here), then the multi-layer MXFP8 table lookup
    // (`[num_layers, tokens, cols * dim]` BF16) reading them, in stream order on one stream.
#ifndef HLSE_ENGRAM_HASH
    return fail(call, "engram_overlap_sm100: op=0 needs the module built with the hashing's shape");
#else
    if (call->num_layers != HLSE_LAYERS ||
        call->cols != (HLSE_NGRAM - 1) * HLSE_HEADS || call->dim <= 0 ||
        (call->dim & 31) != 0) {
      return fail(call, "engram_overlap_sm100: invalid shape for op=0 hash + lookup_all");
    }
    if (call->hashes_ptr == nullptr || call->table0_ptr == nullptr || call->scale0_ptr == nullptr ||
        call->out_ptr == nullptr || call->ids_ptr == nullptr || call->positions_ptr == nullptr ||
        call->offsets_ptr == nullptr || call->history_ptr == nullptr || call->map_ptr == nullptr ||
        call->multipliers_ptr == nullptr || call->primes_ptr == nullptr ||
        call->starts_ptr == nullptr) {
      return fail(call, "engram_overlap_sm100: null operand pointer for op=0");
    }
    const cudaError_t hash_err = launch_pdl(
        engram_hash_fork_sm100, dim3(static_cast<unsigned>((call->tokens + 3) / 4)), 128, 0,
        stream, static_cast<const uint32_t*>(call->ids_ptr),
        static_cast<const int32_t*>(call->positions_ptr),
        static_cast<const uint32_t*>(call->offsets_ptr),
        static_cast<const uint32_t*>(call->history_ptr),
        static_cast<const int32_t*>(call->map_ptr),
        static_cast<const uint32_t*>(call->multipliers_ptr),
        static_cast<const int32_t*>(call->primes_ptr),
        static_cast<const int32_t*>(call->starts_ptr),
        static_cast<int32_t*>(const_cast<void*>(call->hashes_ptr)), call->requests, call->tokens,
        call->vocabulary);
    if (hash_err != cudaSuccess) {
      return fail(call, cudaGetErrorString(hash_err));
    }
    const dim3 grid(
        static_cast<unsigned>(call->tokens), static_cast<unsigned>(call->cols),
        static_cast<unsigned>(call->num_layers));
    const cudaError_t err = launch_pdl(
        engram_lookup_all_sm100, grid, 32, 0, stream,
        static_cast<const int32_t*>(call->hashes_ptr),
        static_cast<const uint8_t*>(call->table0_ptr),
        static_cast<const uint8_t*>(call->scale0_ptr), call->first0, call->rows0,
        static_cast<const uint8_t*>(call->table1_ptr),
        static_cast<const uint8_t*>(call->scale1_ptr), call->first1, call->rows1,
        static_cast<const uint8_t*>(call->table2_ptr),
        static_cast<const uint8_t*>(call->scale2_ptr), call->first2, call->rows2,
        static_cast<const uint8_t*>(call->table3_ptr),
        static_cast<const uint8_t*>(call->scale3_ptr), call->first3, call->rows3,
        static_cast<__nv_bfloat16*>(call->out_ptr), call->tokens, call->num_layers, call->cols,
        call->dim);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
#endif
  }

  if (call->op == 1) {
    // Quantize `[tokens, depth]` BF16 + zero-TMEM MXFP8 WKV quarter + tagged NVSwitch publish.
    // Field mapping: `table0_ptr = w_ptr`, `scale0_ptr = w_sc_ptr`, `table1_ptr = lookup_bf16`,
    // `out_ptr = scratch codes`, `aux_ptr = scratch scales`, `first0 = start_col`,
    // `rows0 = quarter_cols`, `first1 = depth`, `rows1 = wkv_out`, `first2 = max_rows`,
    // `rows2 = layer_slot`.
    const int64_t start_col = call->first0;
    const int64_t quarter_cols = call->rows0;
    const int64_t depth = call->first1;
    const int64_t wkv_out = call->rows1;
    const int64_t max_rows = call->first2;
    const int64_t layer_slot = call->rows2;

    if (quarter_cols <= 0 || (quarter_cols & 127) != 0 || (start_col & 31) != 0 ||
        depth <= 0 || (depth & 127) != 0 || wkv_out <= 0 || (wkv_out & 31) != 0 ||
        start_col + quarter_cols > wkv_out || call->tokens > max_rows || call->tokens > 64 ||
        layer_slot < 0 || layer_slot >= kMaxEngramLayers ||
        call->ranks < 1 || call->ranks > 8) {
      return fail(call, "engram_overlap_sm100: invalid shape for op=1 quant_wkv_publish");
    }
    const int64_t needed_region = (layer_slot + 1) * 2 * max_rows * wkv_out * 4;
    const int64_t needed_local = (layer_slot + 1) * kControlStrideBytes;
    if (call->region_bytes < needed_region || call->local_bytes < needed_local) {
      return fail(call, "engram_overlap_sm100: symmetric mailbox too small for op=1");
    }
    if (call->table0_ptr == nullptr || call->scale0_ptr == nullptr || call->table1_ptr == nullptr ||
        call->out_ptr == nullptr || call->aux_ptr == nullptr || call->local_ptr == nullptr ||
        (call->multicast_ptr == nullptr && call->peers_ptr == nullptr)) {
      return fail(call, "engram_overlap_sm100: null operand pointer for op=1");
    }

    const int64_t n_u4 = call->tokens * (depth >> 3);
    const unsigned q_blocks = static_cast<unsigned>((n_u4 + 255) / 256);
    const __nv_bfloat16* lookup_in =
        static_cast<const __nv_bfloat16*>(call->table1_ptr) + call->first3 * depth;
    cudaError_t err = launch_pdl(
        engram_quant_sm100, dim3(q_blocks, 1, 1), 256, 0, stream,
        lookup_in,
        static_cast<uint8_t*>(call->out_ptr), static_cast<uint8_t*>(call->aux_ptr), call->tokens,
        depth);
    if (err != cudaSuccess) {
      return fail(call, cudaGetErrorString(err));
    }

    CUtensorMap w_tmap = {};
    CUtensorMap a_tmap = {};
    if (!encode_tmap_u8_2d(
            &w_tmap, call->table0_ptr, static_cast<uint64_t>(depth),
            static_cast<uint64_t>(quarter_cols), static_cast<uint64_t>(depth), 128u, 128u)) {
      return fail(call, "engram_overlap_sm100: failed to encode w_tmap");
    }
    const unsigned gx = static_cast<unsigned>(quarter_cols / 128);
    auto launch_tc = [&](auto bm_tag, int kid) -> cudaError_t {
      constexpr int BM = decltype(bm_tag)::value;
      constexpr size_t kSmem = tcgen05_wkv_smem_bytes<BM>();
      if constexpr (BM >= 32) {
        if (!encode_tmap_u8_2d(
                &a_tmap, call->out_ptr, static_cast<uint64_t>(depth),
                static_cast<uint64_t>(call->tokens), static_cast<uint64_t>(depth), 128u,
                static_cast<uint32_t>(BM))) {
          return cudaErrorInvalidValue;
        }
      }
      const cudaError_t serr =
          ensure_smem(state, kid, engram_wkv_publish_tcgen05_sm100<BM>, kSmem);
      if (serr != cudaSuccess) {
        return serr;
      }
      return launch_pdl(
          engram_wkv_publish_tcgen05_sm100<BM>, dim3(gx, 1u, 1u), 224, kSmem, stream,
          w_tmap, a_tmap,
          static_cast<const uint8_t*>(call->out_ptr), static_cast<const uint8_t*>(call->aux_ptr),
          static_cast<const uint8_t*>(call->scale0_ptr), call->multicast_ptr, call->peers_ptr,
          call->local_ptr, call->region_bytes, call->tokens, start_col, wkv_out, depth, max_rows,
          layer_slot, call->ranks);
    };
    err = with_wkv_instance(call->tokens, launch_tc);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 2) {
    // Fused mailbox collect + signed-sqrt Engram stream gate.
    // Field mapping: `table0_ptr = h`, `scale0_ptr = q_weight`, `table1_ptr = k_weight`,
    // `out_ptr = out`, `first2 = max_rows`, `rows2 = layer_slot`, `first3 = hc`, `rows3 = hidden`.
    const int64_t max_rows = call->first2;
    const int64_t layer_slot = call->rows2;
    const int64_t hc = call->first3;
    const int64_t hidden = call->rows3;
    if (hc != 4 || hidden != 5120 || call->tokens > max_rows ||
        layer_slot < 0 || layer_slot >= kMaxEngramLayers) {
      return fail(call, "engram_overlap_sm100: op=2 requires hc==4, hidden==5120, tokens<=max_rows");
    }
    const int64_t needed_region = (layer_slot + 1) * 2 * max_rows * ((hc + 1) * hidden) * 4;
    const int64_t needed_local = (layer_slot + 1) * kControlStrideBytes;
    if (call->region_bytes < needed_region || call->local_bytes < needed_local) {
      return fail(call, "engram_overlap_sm100: symmetric mailbox too small for op=2");
    }
    if (call->table0_ptr == nullptr || call->scale0_ptr == nullptr || call->table1_ptr == nullptr ||
        call->out_ptr == nullptr || call->unicast_ptr == nullptr || call->local_ptr == nullptr) {
      return fail(call, "engram_overlap_sm100: null operand pointer for op=2");
    }
    const dim3 grid(static_cast<unsigned>(call->tokens), static_cast<unsigned>(hc), 1u);
    const cudaError_t err = launch_pdl(
        engram_collect_gate_sm100<4>, grid, 320, 0, stream,
        static_cast<const __nv_bfloat16*>(call->table0_ptr),
        static_cast<const __nv_bfloat16*>(call->scale0_ptr),
        static_cast<const __nv_bfloat16*>(call->table1_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        static_cast<const void*>(call->unicast_ptr), call->local_ptr, max_rows,
        layer_slot, call->eps);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  if (call->op == 3) {
    // Standalone BF16 quarter publish (`table0_ptr = quarter_bf16`).
    const int64_t start_col = call->first0;
    const int64_t quarter_cols = call->rows0;
    const int64_t wkv_out = call->rows1;
    const int64_t max_rows = call->first2;
    const int64_t layer_slot = call->rows2;
    if (quarter_cols <= 0 || (quarter_cols & 7) != 0 || (start_col & 7) != 0 ||
        wkv_out <= 0 || (wkv_out & 7) != 0 || start_col + quarter_cols > wkv_out ||
        call->tokens > max_rows || layer_slot < 0 || layer_slot >= kMaxEngramLayers ||
        call->ranks < 1 || call->ranks > 8) {
      return fail(call, "engram_overlap_sm100: invalid shape for op=3 publish_bf16");
    }
    if (call->table0_ptr == nullptr || call->local_ptr == nullptr ||
        (call->multicast_ptr == nullptr && call->peers_ptr == nullptr)) {
      return fail(call, "engram_overlap_sm100: null operand pointer for op=3");
    }
    const int64_t total_u4 = call->tokens * (quarter_cols >> 3);
    const unsigned blocks = static_cast<unsigned>((total_u4 + 255) / 256);
    const cudaError_t err = launch_pdl(
        engram_publish_bf16_sm100, dim3(blocks, 1, 1), 256, 0, stream,
        static_cast<const __nv_bfloat16*>(call->table0_ptr), call->multicast_ptr, call->peers_ptr,
        call->local_ptr, call->region_bytes, call->tokens, quarter_cols, start_col, wkv_out,
        max_rows, layer_slot, call->ranks);
    return (err == cudaSuccess) ? 0 : fail(call, cudaGetErrorString(err));
  }

  return fail(call, "engram_overlap_sm100: op must be 0, 1, 2, or 3");
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. Only the WKV publish (op 1) has such work:
/// the dynamic shared memory of the instance a step of the call's rows takes, raised once per
/// device (`with_wkv_instance`, `ensure_smem`). The publishes are issued as collectives of the
/// tensor axis, so the entry runs nothing on the device (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(const hlse_engram_overlap_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  if (call->op != 1 || call->tokens <= 0) {
    return 0;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_engram_overlap_call*>(call);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail(reported, "engram_overlap_sm100: invalid CUDA device");
  }
  DeviceState& state = device_state(device);
  const cudaError_t err = with_wkv_instance(call->tokens, [&](auto bm_tag, int kid) {
    constexpr int BM = decltype(bm_tag)::value;
    return ensure_smem(state, kid, engram_wkv_publish_tcgen05_sm100<BM>, tcgen05_wkv_smem_bytes<BM>());
  });
  return (err == cudaSuccess) ? 0 : fail(reported, cudaGetErrorString(err));
}
