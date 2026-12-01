// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a native CUDA library (`cuda.native`) for side-stream Engram
// prefetch, TP-sharded zero-TMEM MXFP8 WKV quarter projection with NVSwitch tagged mailbox
// publish, and fused PDL mailbox-collect + signed-sqrt stream gate:
// - `op = 0` (`engram_lookup_all_sm100`): single-launch multi-layer MXFP8 table lookup writing
//   `[num_layers, tokens, cols * dim]` BF16 on a branch stream while Layer 0 Attention runs.
// - `op = 1` (`engram_quant_sm100` + `engram_wkv_publish_sm100`): quantizes one reduced Engram
//   layer `[tokens, depth]` BF16 and computes this rank's contiguous `1/TP` WKV output slice
//   (`[tokens, quarter_cols]`) via zero-TMEM `CpAsyncMxFp8WarpSplitK` (`0` TMEM contention with
//   main-stream `tcgen05` kernels!), fusing tagged `(tag << 16) | bf16_bits` NVSwitch multicast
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

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <type_traits>

typedef struct evoserve_engram_overlap_call {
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
  char error[512];
} evoserve_engram_overlap_call;

static_assert(sizeof(evoserve_engram_overlap_call) == 776,
              "evoserve_engram_overlap_call size must match engram_overlap_build.py");
static_assert(offsetof(evoserve_engram_overlap_call, eps) == 248,
              "evoserve_engram_overlap_call::eps offset must match engram_overlap_build.py");
static_assert(offsetof(evoserve_engram_overlap_call, op) == 256,
              "evoserve_engram_overlap_call::op offset must match engram_overlap_build.py");
static_assert(offsetof(evoserve_engram_overlap_call, error) == 264,
              "evoserve_engram_overlap_call::error offset must match metadata.json");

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
// 1b. Zero-TMEM `engram_wkv_publish_sm100` (`CpAsyncMxFp8WarpSplitK` + tagged mailbox publish)
//     Zero TMEM -> zero TMEM contention when overlapped on a branch stream with main-stream
//     `tcgen05` MoE/Attention kernels! Static weights pre-streamed before `griddepcontrol.wait`
//     with runtime `L2::evict_first`; activations loaded post-wait with `L2::evict_last`.
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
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

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      :
      : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
}

__device__ __forceinline__ void cp_async_cg16(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_cg16_hint(
    uint32_t dst_smem, const void* src_gmem, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               :
               : "r"(dst_smem), "l"(src_gmem), "l"(policy));
}

__device__ __forceinline__ void cp_async_cg16_zfill_hint(
    uint32_t dst_smem, const void* src_gmem, int src_bytes, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :
               : "r"(dst_smem), "l"(src_gmem), "r"(src_bytes), "l"(policy));
}

__device__ __forceinline__ void cp_async_ca4(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_ca4_zfill(
    uint32_t dst_smem, const void* src_gmem, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :
               : "r"(dst_smem), "l"(src_gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(mbar_smem));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void unpack_e4m3x4_to_f16x2(
    uint32_t packed, uint32_t& lo_f16x2, uint32_t& hi_f16x2) {
  asm("{\n"
      ".reg .b16 lo16, hi16;\n"
      "mov.b32 {lo16, hi16}, %2;\n"
      "cvt.rn.f16x2.e4m3x2 %0, lo16;\n"
      "cvt.rn.f16x2.e4m3x2 %1, hi16;\n"
      "}\n"
      : "=r"(lo_f16x2), "=r"(hi_f16x2)
      : "r"(packed));
}

template <int BYTE_IDX>
__device__ __forceinline__ float e8m0_byte_to_f32(uint32_t word) {
  const uint32_t byte_val = (word >> (BYTE_IDX * 8)) & 0xFFu;
  return __uint_as_float(byte_val << 23);
}

__device__ __forceinline__ float scaled_fma_rn(float dot, float sa, float sb, float acc) {
  float out;
  asm("{\n"
      ".reg .f32 scale;\n"
      "mul.f32 scale, %2, %3;\n"
      "fma.rn.f32 %0, %1, scale, %4;\n"
      "}\n"
      : "=f"(out)
      : "f"(dot), "f"(sa), "f"(sb), "f"(acc));
  return out;
}

__device__ __forceinline__ void mma_m16n8k16_dual_f16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t a4,
    uint32_t a5,
    uint32_t a6,
    uint32_t a7,
    uint32_t b2,
    uint32_t b3) {
  const float zero = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%16, %16, %16, %16};\n"
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%10, %11, %12, %13}, {%14, %15}, {%0, %1, %2, %3};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b2), "r"(b3), "f"(zero));
}
#endif

template <int OUTPUT_TILE, int TOKEN_TILE, int K_TILE, int STAGES>
__host__ __device__ constexpr size_t wsk_smem_bytes() {
  constexpr size_t sA = static_cast<size_t>(STAGES) * OUTPUT_TILE * K_TILE;
  constexpr size_t sB_off = (sA + 1023u) & ~1023u;
  constexpr size_t sB = static_cast<size_t>(STAGES) * TOKEN_TILE * K_TILE;
  constexpr size_t sSFA_off = (sB_off + sB + 15u) & ~15u;
  constexpr size_t sSFA = static_cast<size_t>(STAGES) * (K_TILE / 128) * 4u;
  constexpr size_t sSFB_off = (sSFA_off + sSFA + 15u) & ~15u;
  constexpr size_t sSFB = static_cast<size_t>(STAGES) * TOKEN_TILE * (K_TILE / 128) * 4u;
  constexpr size_t part_off = (sSFB_off + sSFB + 15u) & ~15u;
  constexpr size_t part = 4u * ((OUTPUT_TILE * TOKEN_TILE) / 32u) * 34u * 4u;
  constexpr size_t mbar_off = (part_off + part + 15u) & ~15u;
  constexpr size_t mbar = static_cast<size_t>(2 * STAGES) * 8u;
  return (mbar_off + mbar + 15u) & ~15u;
}

template <int TOKEN_TILE>
__device__ __forceinline__ int wsk_partial_off(int feature, int token) {
  constexpr int kGroupRows = 32 / TOKEN_TILE;
  return (feature % kGroupRows) * TOKEN_TILE + (feature / kGroupRows) * 34 + token;
}

template <int TOKEN_TILE>
__global__ void __launch_bounds__(256) engram_wkv_publish_sm100(
    const uint8_t* __restrict__ a_ptr,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    void* __restrict__ multicast_ptr,
    void* __restrict__ peers_ptr,
    void* __restrict__ local_ptr,
    int64_t region_bytes,
    int64_t rows,
    int64_t quarter_cols,
    int64_t start_col,
    int64_t wkv_out,
    int64_t depth,
    int64_t max_rows,
    int64_t layer_slot,
    int64_t ranks) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int OUTPUT_TILE = 32;
  constexpr int K_TILE = 512;
  constexpr int STAGES = 4;
  constexpr int A_LOADER_WARPS = 2;
  constexpr int B_LOADER_WARPS = 2;
  constexpr int A_LOADER_THREADS = A_LOADER_WARPS * 32;  // 64
  constexpr int B_LOADER_THREADS = B_LOADER_WARPS * 32;  // 64
  constexpr int COMPUTE_WARP_BASE = A_LOADER_WARPS + B_LOADER_WARPS;
  constexpr int LOAD_THREADS = A_LOADER_THREADS + B_LOADER_THREADS;  // 128
  constexpr int K_TILE16 = K_TILE / 2;
  constexpr int K_PHASES = K_TILE / 128;  // 4
  constexpr int SF_GROUPS = K_PHASES;     // 4
  constexpr int M_ITERS = OUTPUT_TILE / 16;  // 2
  constexpr int N_ITERS = TOKEN_TILE / 8;    // 1 or 2
  constexpr int VALUES_PER_LANE = (OUTPUT_TILE * TOKEN_TILE) / 32;
  constexpr int PARTIAL_STRIDE = VALUES_PER_LANE * 34;
  constexpr int A_STAGE_BYTES = OUTPUT_TILE * K_TILE;
  constexpr int B_STAGE_BYTES = TOKEN_TILE * K_TILE;
  constexpr int B_SF_WORDS = TOKEN_TILE * SF_GROUPS;
  constexpr int A_COPY_ITERS = (OUTPUT_TILE * K_TILE16) / (8 * A_LOADER_THREADS);
  constexpr int B_COPY_ITERS = (TOKEN_TILE * K_TILE16) / (8 * B_LOADER_THREADS);

  constexpr size_t sA_bytes = static_cast<size_t>(STAGES) * A_STAGE_BYTES;
  constexpr size_t sB_off = (sA_bytes + 1023u) & ~1023u;
  constexpr size_t sB_bytes = static_cast<size_t>(STAGES) * B_STAGE_BYTES;
  constexpr size_t sSFA_off = (sB_off + sB_bytes + 15u) & ~15u;
  constexpr size_t sSFA_bytes = static_cast<size_t>(STAGES) * SF_GROUPS * 4u;
  constexpr size_t sSFB_off = (sSFA_off + sSFA_bytes + 15u) & ~15u;
  constexpr size_t sSFB_bytes = static_cast<size_t>(STAGES) * B_SF_WORDS * 4u;
  constexpr size_t part_off = (sSFB_off + sSFB_bytes + 15u) & ~15u;
  constexpr size_t part_bytes = 4u * PARTIAL_STRIDE * 4u;
  constexpr size_t mbar_off = (part_off + part_bytes + 15u) & ~15u;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw;
  uint8_t* sB = smem_raw + sB_off;
  uint32_t* sSFA = reinterpret_cast<uint32_t*>(smem_raw + sSFA_off);
  uint32_t* sSFB = reinterpret_cast<uint32_t*>(smem_raw + sSFB_off);
  float* partials = reinterpret_cast<float*>(smem_raw + part_off);
  uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_raw + mbar_off);
  uint64_t* bar_empty = bar_full + STAGES;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_idx = tid >> 5;
  const int lane = tid & 31;

  const int n_local_base = static_cast<int>(blockIdx.x) * OUTPUT_TILE;
  const int token_base = static_cast<int>(blockIdx.y) * TOKEN_TILE;
  const int k_tile_count = static_cast<int>(depth / K_TILE);
  const int ks_w = static_cast<int>(depth >> 5);
  const int w_sc_row = n_local_base >> 5;

  const uint32_t sA_base_u32 = smem_u32(sA);
  const uint32_t sB_base_u32 = smem_u32(sB);
  const uint32_t sSFA_base_u32 = smem_u32(sSFA);
  const uint32_t sSFB_base_u32 = smem_u32(sSFB);
  const uint32_t bar_full_u32 = smem_u32(bar_full);
  const uint32_t bar_empty_u32 = smem_u32(bar_empty);

  // Pre-`__syncthreads()` prologue: stream immutable static weight tile 0 (plain `cp.async.cg`
  // before barrier per ptxas 13.0 workaround) while compute warp initializes mbarriers.
  if (warp_idx < A_LOADER_WARPS) {
#pragma unroll
    for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
      const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
      const int row = lin16 / K_TILE16;
      const int col16 = lin16 - row * K_TILE16;
      const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
      const uint8_t* src = w_ptr + static_cast<int64_t>(n_local_base + row) * depth + col16 * 2;
      cp_async_cg16(sA_base_u32 + static_cast<uint32_t>(dst16 * 2), src);
    }
    if (tid < SF_GROUPS) {
      const uint8_t* src_sf =
          w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w + static_cast<int64_t>(tid) * 4;
      cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>(tid * 4), src_sf);
    }
  } else if (warp_idx == COMPUTE_WARP_BASE) {
    if (lane < STAGES) {
      mbar_init(bar_full_u32 + static_cast<uint32_t>(lane * 8), LOAD_THREADS);
      mbar_init(bar_empty_u32 + static_cast<uint32_t>(lane * 8), 4u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  if (warp_idx < A_LOADER_WARPS) {
    cp_async_mbar_arrive(bar_full_u32);
    const uint64_t evict_first = l2_evict_first_policy();
#pragma unroll 1
    for (int kt = 1; kt < k_tile_count; ++kt) {
      const int stage = kt & (STAGES - 1);
      if (kt >= STAGES) {
        const uint32_t emp_ph = static_cast<uint32_t>(((kt / STAGES) - 1) & 1);
        mbar_wait(bar_empty_u32 + static_cast<uint32_t>(stage * 8), emp_ph);
      }
      const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(stage * A_STAGE_BYTES);
      const int k_byte = kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < A_COPY_ITERS; ++ci) {
        const int lin16 = tid * 8 + ci * (A_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const uint8_t* src =
            w_ptr + static_cast<int64_t>(n_local_base + row) * depth + k_byte + col16 * 2;
        cp_async_cg16_hint(stage_sA_u32 + static_cast<uint32_t>(dst16 * 2), src, evict_first);
      }
      if (tid < SF_GROUPS) {
        const uint8_t* src_sf = w_sc_ptr + static_cast<int64_t>(w_sc_row) * ks_w +
                                static_cast<int64_t>(kt) * (K_TILE >> 5) +
                                static_cast<int64_t>(tid) * 4;
        cp_async_ca4(sSFA_base_u32 + static_cast<uint32_t>((stage * SF_GROUPS + tid) * 4), src_sf);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(stage * 8));
    }
    return;
  }

  if (warp_idx < COMPUTE_WARP_BASE) {
    // Dependency wait: read only immutable weights above; touch quantized activations below.
    asm volatile("griddepcontrol.wait;" : : : "memory");
    a_ptr = launder_after_wait(a_ptr);
    a_sc_ptr = launder_after_wait(a_sc_ptr);
    const int local_tid = tid - A_LOADER_THREADS;
#pragma unroll 1
    for (int kt = 0; kt < k_tile_count; ++kt) {
      const int stage = kt & (STAGES - 1);
      if (kt >= STAGES) {
        const uint32_t emp_ph = static_cast<uint32_t>(((kt / STAGES) - 1) & 1);
        mbar_wait(bar_empty_u32 + static_cast<uint32_t>(stage * 8), emp_ph);
      }
      const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(stage * B_STAGE_BYTES);
      const int k_byte = kt * K_TILE;
#pragma unroll
      for (int ci = 0; ci < B_COPY_ITERS; ++ci) {
        const int lin16 = local_tid * 8 + ci * (B_LOADER_THREADS * 8);
        const int row = lin16 / K_TILE16;
        const int col16 = lin16 - row * K_TILE16;
        const int dst16 = row * K_TILE16 + (col16 ^ ((row & 7) * 8));
        const int global_r = token_base + row;
        const int safe_r =
            (global_r < static_cast<int>(rows)) ? global_r : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 16 : 0;
        const uint8_t* src = a_ptr + static_cast<int64_t>(safe_r) * depth + k_byte + col16 * 2;
        cp_async_cg16_zfill_hint(
            stage_sB_u32 + static_cast<uint32_t>(dst16 * 2), src, src_bytes, kL2EvictLast);
      }
      const int k_sf_off = kt * (K_TILE >> 5);
#pragma unroll
      for (int idx = local_tid; idx < B_SF_WORDS; idx += B_LOADER_THREADS) {
        const int row = idx / SF_GROUPS;
        const int w_idx = idx - row * SF_GROUPS;
        const int global_r = token_base + row;
        const int safe_r =
            (global_r < static_cast<int>(rows)) ? global_r : static_cast<int>(rows - 1);
        const int src_bytes = (global_r < static_cast<int>(rows)) ? 4 : 0;
        const uint8_t* src_sf =
            a_sc_ptr + static_cast<int64_t>(safe_r) * ks_w + k_sf_off + w_idx * 4;
        cp_async_ca4_zfill(
            sSFB_base_u32 + static_cast<uint32_t>((stage * B_SF_WORDS + idx) * 4), src_sf,
            src_bytes);
      }
      cp_async_mbar_arrive(bar_full_u32 + static_cast<uint32_t>(stage * 8));
    }
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  // 4 compute warps (warp-split-K): each warp owns 128 K elements (4 x 32-element scale blocks).
  const int compute_warp = warp_idx - COMPUTE_WARP_BASE;
  const int sf_word = compute_warp;
  const int k_col16_base = compute_warp * (K_TILE16 / 4);

  uint32_t a_off_bytes[M_ITERS][K_PHASES];
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int ph = 0; ph < K_PHASES; ++ph) {
      const int a_lin = (lane & 15) + (lane >> 4) * 128 + ph * 256;
      const int a_row = (a_lin & 15) + m_it * 16;
      const int a_col16 = (a_lin >> 4) + k_col16_base;
      const int a_off16 = a_row * K_TILE16 + (a_col16 ^ ((a_row & 7) * 8));
      a_off_bytes[m_it][ph] = static_cast<uint32_t>(a_off16 * 2);
    }
  }

  constexpr int B_PAIRS = K_PHASES / 2;
  uint32_t b_off_bytes[N_ITERS][B_PAIRS];
#pragma unroll
  for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
    for (int pair = 0; pair < B_PAIRS; ++pair) {
      const int b_atom = (lane & 7) + (lane >> 3) * (TOKEN_TILE * 8);
      const int b_lin = b_atom + pair * (2 * TOKEN_TILE * 16) + n_it * 8;
      const int b_row = b_lin % TOKEN_TILE;
      const int b_col16 = (b_lin / TOKEN_TILE) + k_col16_base;
      const int b_off16 = b_row * K_TILE16 + (b_col16 ^ ((b_row & 7) * 8));
      b_off_bytes[n_it][pair] = static_cast<uint32_t>(b_off16 * 2);
    }
  }

  int x_row_idx[N_ITERS][2];
#pragma unroll
  for (int n_it = 0; n_it < N_ITERS; ++n_it) {
    x_row_idx[n_it][0] = n_it * 8 + 2 * (lane & 3) + 0;
    x_row_idx[n_it][1] = n_it * 8 + 2 * (lane & 3) + 1;
  }

  float acc[M_ITERS][N_ITERS][4];
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      acc[m_it][n_it][0] = 0.0f;
      acc[m_it][n_it][1] = 0.0f;
      acc[m_it][n_it][2] = 0.0f;
      acc[m_it][n_it][3] = 0.0f;
    }
  }

#pragma unroll 1
  for (int kt = 0; kt < k_tile_count; ++kt) {
    const int stage = kt & (STAGES - 1);
    const uint32_t full_ph = static_cast<uint32_t>((kt / STAGES) & 1);
    mbar_wait(bar_full_u32 + static_cast<uint32_t>(stage * 8), full_ph);

    const uint32_t stage_sA_u32 = sA_base_u32 + static_cast<uint32_t>(stage * A_STAGE_BYTES);
    const uint32_t stage_sB_u32 = sB_base_u32 + static_cast<uint32_t>(stage * B_STAGE_BYTES);
    uint32_t a_regs[M_ITERS][K_PHASES][4];
    uint32_t b_regs[N_ITERS][B_PAIRS][4];
#pragma unroll
    for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
      for (int ph = 0; ph < K_PHASES; ++ph) {
        ldmatrix_x4(a_regs[m_it][ph][0], a_regs[m_it][ph][1], a_regs[m_it][ph][2],
                    a_regs[m_it][ph][3], stage_sA_u32 + a_off_bytes[m_it][ph]);
      }
    }
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
#pragma unroll
      for (int pair = 0; pair < B_PAIRS; ++pair) {
        ldmatrix_x4(b_regs[n_it][pair][0], b_regs[n_it][pair][1], b_regs[n_it][pair][2],
                    b_regs[n_it][pair][3], stage_sB_u32 + b_off_bytes[n_it][pair]);
      }
    }

    const uint32_t w_word = sSFA[stage * SF_GROUPS + sf_word];
    uint32_t x_words[N_ITERS][2];
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      x_words[n_it][0] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][0] * SF_GROUPS + sf_word];
      x_words[n_it][1] = sSFB[stage * B_SF_WORDS + x_row_idx[n_it][1] * SF_GROUPS + sf_word];
    }

    if (elect_one()) {
      mbar_arrive(bar_empty_u32 + static_cast<uint32_t>(stage * 8));
    }

    auto run_phase = [&](auto ph_ic) {
      constexpr int PH = decltype(ph_ic)::value;
      const float ws = e8m0_byte_to_f32<PH>(w_word);
      float xs[N_ITERS][2];
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        xs[n_it][0] = e8m0_byte_to_f32<PH>(x_words[n_it][0]);
        xs[n_it][1] = e8m0_byte_to_f32<PH>(x_words[n_it][1]);
      }

      uint32_t a_lo[M_ITERS][4], a_hi[M_ITERS][4];
#pragma unroll
      for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          unpack_e4m3x4_to_f16x2(a_regs[m_it][PH][r], a_lo[m_it][r], a_hi[m_it][r]);
        }
      }

      uint32_t b_lo[N_ITERS][2], b_hi[N_ITERS][2];
#pragma unroll
      for (int n_it = 0; n_it < N_ITERS; ++n_it) {
        constexpr int PAIR = PH / 2;
        constexpr int HALF = (PH & 1) * 2;
        unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 0], b_lo[n_it][0], b_hi[n_it][0]);
        unpack_e4m3x4_to_f16x2(b_regs[n_it][PAIR][HALF + 1], b_lo[n_it][1], b_hi[n_it][1]);
      }

#pragma unroll
      for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
        for (int n_it = 0; n_it < N_ITERS; ++n_it) {
          float d0, d1, d2, d3;
          mma_m16n8k16_dual_f16(
              d0, d1, d2, d3,
              a_lo[m_it][0], a_lo[m_it][1], a_hi[m_it][0], a_hi[m_it][1],
              b_lo[n_it][0], b_hi[n_it][0],
              a_lo[m_it][2], a_lo[m_it][3], a_hi[m_it][2], a_hi[m_it][3],
              b_lo[n_it][1], b_hi[n_it][1]);
          acc[m_it][n_it][0] = scaled_fma_rn(d0, ws, xs[n_it][0], acc[m_it][n_it][0]);
          acc[m_it][n_it][1] = scaled_fma_rn(d1, ws, xs[n_it][1], acc[m_it][n_it][1]);
          acc[m_it][n_it][2] = scaled_fma_rn(d2, ws, xs[n_it][0], acc[m_it][n_it][2]);
          acc[m_it][n_it][3] = scaled_fma_rn(d3, ws, xs[n_it][1], acc[m_it][n_it][3]);
        }
      }
    };

    run_phase(std::integral_constant<int, 0>{});
    run_phase(std::integral_constant<int, 1>{});
    run_phase(std::integral_constant<int, 2>{});
    run_phase(std::integral_constant<int, 3>{});
  }

  float* my_part = partials + compute_warp * PARTIAL_STRIDE;
  const int feat_base = lane >> 2;
  const int tok_pair = 2 * (lane & 3);
#pragma unroll
  for (int m_it = 0; m_it < M_ITERS; ++m_it) {
#pragma unroll
    for (int n_it = 0; n_it < N_ITERS; ++n_it) {
      const int f0 = feat_base + m_it * 16;
      const int f1 = f0 + 8;
      const int t0 = n_it * 8 + tok_pair;
      const int t1 = t0 + 1;
      my_part[wsk_partial_off<TOKEN_TILE>(f0, t0)] = acc[m_it][n_it][0];
      my_part[wsk_partial_off<TOKEN_TILE>(f0, t1)] = acc[m_it][n_it][1];
      my_part[wsk_partial_off<TOKEN_TILE>(f1, t0)] = acc[m_it][n_it][2];
      my_part[wsk_partial_off<TOKEN_TILE>(f1, t1)] = acc[m_it][n_it][3];
    }
  }
  asm volatile("barrier.cta.sync 1, 128;" : : : "memory");

  // Epilogue: pack 32 contiguous BF16 outputs into 8 x 128-bit tagged `(tag << 16) | bf16`
  // bursts and publish directly into all ranks' symmetric mailbox via NVSwitch `multimem.st`
  // (zero HBM intermediate round-trip, zero cross-GPU wait on the branch stream).
  if (compute_warp == 0) {
    (void)quarter_cols;
    const auto* ctrl = reinterpret_cast<const MailboxControl*>(
        static_cast<const uint8_t*>(local_ptr) + layer_slot * kControlStrideBytes);
    const uint32_t epoch = ld_relaxed_gpu_u32(&ctrl->epoch);
    const int64_t stage = static_cast<int64_t>(epoch & 1u);
    const uint32_t tag_hi = tag_for_epoch(epoch) << 16;
    const int64_t stage_base = (layer_slot * 2 + stage) * max_rows * wkv_out;
    const int64_t col_base = start_col + n_local_base + lane;

#pragma unroll
    for (int token = 0; token < TOKEN_TILE; ++token) {
      const int global_r = token_base + token;
      if (global_r >= static_cast<int>(rows)) {
        break;
      }
      const int off = wsk_partial_off<TOKEN_TILE>(lane, token);
      const float sum = (partials[0 * PARTIAL_STRIDE + off] + partials[1 * PARTIAL_STRIDE + off]) +
                        (partials[2 * PARTIAL_STRIDE + off] + partials[3 * PARTIAL_STRIDE + off]);
      const uint32_t b16 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(sum)));
      const uint32_t tagged = tag_hi | b16;
      const uint32_t w0 = tagged;
      const uint32_t w1 = __shfl_down_sync(0xFFFFFFFFu, tagged, 1);
      const uint32_t w2 = __shfl_down_sync(0xFFFFFFFFu, tagged, 2);
      const uint32_t w3 = __shfl_down_sync(0xFFFFFFFFu, tagged, 3);
      if ((lane & 3) == 0) {
        const int64_t word_off = stage_base + static_cast<int64_t>(global_r) * wkv_out + col_base;
        publish_tagged_u4(multicast_ptr, peers_ptr, region_bytes, ranks, word_off, w0, w1, w2, w3);
      }
    }
  }
#else
  (void)a_ptr; (void)a_sc_ptr; (void)w_ptr; (void)w_sc_ptr;
  (void)multicast_ptr; (void)peers_ptr; (void)local_ptr;
  (void)region_bytes; (void)rows; (void)quarter_cols; (void)start_col;
  (void)wkv_out; (void)depth; (void)max_rows; (void)layer_slot; (void)ranks;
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
  std::atomic<bool> ready[2];

  DeviceState() {
    ready[0].store(false, std::memory_order_relaxed);
    ready[1].store(false, std::memory_order_relaxed);
  }
};

DeviceState& device_state(int device) {
  static DeviceState states[kMaxDevices];
  return states[device];
}

int32_t fail(evoserve_engram_overlap_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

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

extern "C" int32_t evoserve_launch(evoserve_engram_overlap_call* call, void* raw_stream) {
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
    // Multi-layer MXFP8 table lookup (`[num_layers, tokens, cols * dim]` BF16).
    if (call->num_layers < 1 || call->num_layers > kMaxEngramLayers || call->cols <= 0 ||
        call->dim <= 0 || (call->dim & 31) != 0) {
      return fail(call, "engram_overlap_sm100: invalid shape for op=0 lookup_all");
    }
    if (call->hashes_ptr == nullptr || call->table0_ptr == nullptr || call->scale0_ptr == nullptr ||
        call->out_ptr == nullptr) {
      return fail(call, "engram_overlap_sm100: null operand pointer for op=0");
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

    if (quarter_cols <= 0 || (quarter_cols & 31) != 0 || (start_col & 31) != 0 ||
        depth <= 0 || (depth & 511) != 0 || wkv_out <= 0 || (wkv_out & 31) != 0 ||
        start_col + quarter_cols > wkv_out || call->tokens > max_rows ||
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

    const unsigned gx = static_cast<unsigned>(quarter_cols / 32);
    if (call->tokens <= 8) {
      constexpr size_t kSmem = wsk_smem_bytes<32, 8, 512, 4>();
      err = ensure_smem(state, 0, engram_wkv_publish_sm100<8>, kSmem);
      if (err == cudaSuccess) {
        err = launch_pdl(
            engram_wkv_publish_sm100<8>, dim3(gx, 1u, 1u), 256, kSmem, stream,
            static_cast<const uint8_t*>(call->out_ptr), static_cast<const uint8_t*>(call->aux_ptr),
            static_cast<const uint8_t*>(call->table0_ptr),
            static_cast<const uint8_t*>(call->scale0_ptr), call->multicast_ptr, call->peers_ptr,
            call->local_ptr, call->region_bytes, call->tokens, quarter_cols, start_col, wkv_out,
            depth, max_rows, layer_slot, call->ranks);
      }
    } else {
      constexpr size_t kSmem = wsk_smem_bytes<32, 16, 512, 4>();
      const unsigned gy = static_cast<unsigned>((call->tokens + 15) / 16);
      err = ensure_smem(state, 1, engram_wkv_publish_sm100<16>, kSmem);
      if (err == cudaSuccess) {
        err = launch_pdl(
            engram_wkv_publish_sm100<16>, dim3(gx, gy, 1u), 256, kSmem, stream,
            static_cast<const uint8_t*>(call->out_ptr), static_cast<const uint8_t*>(call->aux_ptr),
            static_cast<const uint8_t*>(call->table0_ptr),
            static_cast<const uint8_t*>(call->scale0_ptr), call->multicast_ptr, call->peers_ptr,
            call->local_ptr, call->region_bytes, call->tokens, quarter_cols, start_col, wkv_out,
            depth, max_rows, layer_slot, call->ranks);
      }
    }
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
