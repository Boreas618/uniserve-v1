// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a MXFP8 Shared Expert started beside the forward (`SharedUpSwigluQuant` +
// `SharedDown -> FP32 shared_out` for `tokens <= 128`, and `SharedDown`-only `20`-CTA `tcgen05`
// overlap during `ExpertUp` for `129 <= tokens <= 256`), followed by a zero-SMEM Blackwell PDL
// `Combine` or direct `ExpertDownAccum` accumulation into `shared_out`.
//
// Invariants:
// - `phase == 0, tokens <= 48` (the routed 8-row chain's rows): ZERO TMEM (`tcgen05`) — the
//   streamed shared expert (section 4): warp-level `F2FP.F16.E4M3` + `HMMA.16816.F32` +
//   `ldmatrix` fed by TMA, on `inter / 32` (up) and `hidden / 256` (down) CTAs per 16-row tile,
//   each filling its SM's shared memory.
// - `phase == 0, 49 <= tokens <= 64`: ZERO TMEM — uses warp-level `F2FP.F16.E4M3` +
//   `HMMA.16816.F32` + `cp.async` + `ldmatrix` (`m16`, `m32`).
// - `phase == 0, 65 <= tokens <= 128` (BS=32) & `phase == 3, 129 <= tokens <= 256` (BS=64):
//   few-SM (`<= 20` CTAs) `128`-col `tcgen05` MXFP8 kernels (`shared_up_swiglu_quant_tcgen05`
//   `72r` + `shared_down_f32_tcgen05` `48r`; `0 B` static SMEM, `58,368 B` dyn SMEM = `59,392 B`
//   incl. `1,024 B` reserved). Because `4 * 59,392 = 237,568 B > 233,472 B` (228 KiB `MaxShared`),
//   hardware strictly limits every SM to `<= 3` CTAs across ANY mix of the packed `ExpertUp`
//   (2 stages at 3 CTAs/SM; `75,904 B`, `128` TMEM cols) and `SharedOverlap` (`59,392 B`, `128`
//   TMEM cols) -> max TMEM ever requested on any SM is `3 * 128 = 384 <= 512` cols,
//   mathematically guaranteeing ZERO concurrent-TMEM deadlock.
// - Phases 0 and 3 launch on the stream they are given. The model starts them beside the
//   forward (`hlse::compute::start`): the base issues them on the forward's branch stream,
//   after everything the forward issued so far, and the forward waits for them
//   (`Started::wait`) BEFORE `ExpertDown` / `ExpertDownAccum`, preserving an unbroken trailing
//   Blackwell PDL chain into `AllReduce` / `Lamport`. The module keeps no stream or event.
// - Exact numerics matching `moe_sm100.cu` (`shared_up_swiglu_quant_sm100` &
//   `shared_down_combine_sm100`): exact per-32 UE8M0 block scaling, BF16-rounded bounded
//   SwiGLU + per-32 E4M3 quant, unrounded FP32 `shared_out`, and single-rounding FP32->BF16
//   combine over `products[m * top + 0..top-1]`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include "hlse_pdl.h"
#include "hlse_plan.h"

// Call ABI matching `shared_overlap_build.py` `metadata.json`.
typedef struct hlse_shared_overlap_call {
  const void* x_codes;      // *fp8e4nv [tokens, hidden]
  const void* x_scales;     // *u8      [tokens, hidden / 32]
  const void* up_weight;    // *fp8e4nv [2 * inter, hidden]
  const void* up_scale;     // *u8      [2 * inter / 32, hidden / 32]
  const void* down_weight;  // *fp8e4nv [hidden, inter]
  const void* down_scale;   // *u8      [hidden / 32, inter / 32]
  void* sh_codes;           // *fp8e4nv [tokens, inter]
  void* sh_scales;          // *u8      [tokens, inter / 32]
  float* shared_out;        // *fp32    [tokens, hidden]
  const void* products;     // *bf16    [tokens * top, hidden]
  void* out;                // *bf16    [tokens, hidden]
  int64_t tokens;           // i64
  int64_t hidden;           // i64
  int64_t inter;            // i64
  int64_t top;              // i64
  int64_t phase;            // i64 (0 = started Up+Down, 2 = PDL combine, 3 = started Down-only)
  float limit;              // fp32
  char error[512];
} hlse_shared_overlap_call;

static_assert(offsetof(hlse_shared_overlap_call, limit) == 128,
              "limit offset must match shared_overlap_build.py");
static_assert(offsetof(hlse_shared_overlap_call, error) == 132,
              "error offset must match shared_overlap_build.py");
static_assert(sizeof(hlse_shared_overlap_call) == 648,
              "call struct size must match shared_overlap_build.py");

namespace {

// ============================================================================
// Blackwell PDL helpers
// ============================================================================

// Programmatic dependent launch. A grid may start as soon as its predecessor releases it, while
// that predecessor and earlier kernels of the step still run; only the wait guarantees that every
// earlier kernel of the step has completed and its writes are visible. Before the wait a kernel
// reads only weights and constants; every buffer a kernel of the step writes (activations,
// indices, routing, positions, slots, workspaces, flags) is read or written only after it. Every
// grid executes the wait before it completes, so its completion implies that of all earlier
// kernels of the step. An address-only `prefetch.global.L2` returns no data and only warms the
// coherent L2, so it may name a step-written buffer before the wait. After the wait, step-written
// data is read with ordinary coherent loads, never `__ldg` or `ld.global.nc`: a read-only load may
// be served from an L1 line fetched before the predecessor's writes, and `ptxas` may hoist it above
// the wait. Weights and constants may use the read-only path.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SHARED_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define SHARED_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define SHARED_PDL_WAIT()
#define SHARED_PDL_RELEASE()
#endif

// `attribute` of `device`, read once per device into `cache` (the plan entry reads it before any
// capture of a launch); `0` when it cannot be read.
int cached_attribute(std::atomic<int> (&cache)[64], cudaDeviceAttr attribute, int device) {
  const bool cacheable = device >= 0 && device < 64;
  int value = cacheable ? cache[device].load(std::memory_order_relaxed) : 0;
  if (value > 0) {
    return value;
  }
  if (cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess || value <= 0) {
    return 0;
  }
  if (cacheable) {
    cache[device].store(value, std::memory_order_relaxed);
  }
  return value;
}

// The shared memory one CTA of `device` may opt in to, which the streamed shared expert of
// `rows <= kStreamRows` fills (`launch_shared_stream`); `0` when it cannot be read, which the
// launch refuses.
int device_smem_optin(int device) {
  static std::atomic<int> cache[64]{};
  return cached_attribute(cache, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
}

// The multiprocessors of `device`, which bound the few-SM `tcgen05` grids; `0` when they cannot
// be read, which the launch refuses.
int device_sms(int device) {
  static std::atomic<int> cache[64]{};
  return cached_attribute(cache, cudaDevAttrMultiProcessorCount, device);
}

int32_t fail(char* error, size_t bytes, const char* message) {
  std::snprintf(error, bytes, "%s", message);
  return 1;
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...),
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
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

// ============================================================================
// Low-level non-TMEM PTX primitives (`cp.async`, `ldmatrix`, FP8 `mma.sync`)
// ============================================================================

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kRemain>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kRemain) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

// Exact FP8 E4M3 -> FP16 unpack: every finite E4M3 value (`[-448, 448]`, min subnormal 2^-9)
// is bit-exact in FP16 (`[-65504, 65504]`, min normal 2^-14). Leaving the inline asm non-volatile
// allows `ptxas` to CSE `F2FP.F16.E4M3.UNPACK_B` across all M x N MMA partners (achieving the
// theoretical minimum `2.0` `F2FP/HMMA` for `2x2` / `2x4` warp tiles).
__device__ __forceinline__ void unpack_e4m3x4_to_f16x2(
    uint32_t& lo, uint32_t& hi, uint32_t packed) {
  asm("{\n\t"
      ".reg .b16 h0, h1;\n\t"
      "mov.b32 {h0, h1}, %2;\n\t"
      "cvt.rn.f16x2.e4m3x2 %0, h0;\n\t"
      "cvt.rn.f16x2.e4m3x2 %1, h1;\n\t"
      "}"
      : "=r"(lo), "=r"(hi)
      : "r"(packed));
}

__device__ __forceinline__ void mma_m16n8k16_f16_zero_c(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_f16_acc(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Non-TMEM warp-level FP8 E4M3 MMA over one exact 32-element MXFP8 scale block.
// On `sm_100a`, `mma.sync.m16n8k32.e4m3` lowers to `F2FP` + `2x HMMA.16816.F32` plus 4 redundant
// `FADD R, RZ, R` `-0.0` canonicalizers per MMA; emitting the exact `cvt.rn.f16x2.e4m3x2` +
// `2x mma.sync.m16n8k16.f16` sequence directly executes the identical `F2FP` + `HMMA.16816.F32`
// dot product with zero wasted `FADD` instructions.
__device__ __forceinline__ void mma_m16n8k32_e4m3_zero_c(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  uint32_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
  uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
  unpack_e4m3x4_to_f16x2(a0_lo, a0_hi, a0);
  unpack_e4m3x4_to_f16x2(a1_lo, a1_hi, a1);
  unpack_e4m3x4_to_f16x2(a2_lo, a2_hi, a2);
  unpack_e4m3x4_to_f16x2(a3_lo, a3_hi, a3);
  unpack_e4m3x4_to_f16x2(b0_lo, b0_hi, b0);
  unpack_e4m3x4_to_f16x2(b1_lo, b1_hi, b1);
  mma_m16n8k16_f16_zero_c(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);
  mma_m16n8k16_f16_acc(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
}

// Coherent non-`.CONSTANT` loads (never hoisted past `griddepcontrol.wait`).
__device__ __forceinline__ uint8_t load_coherent_u8(const uint8_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint4 load_coherent_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 load_coherent_f4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

// Exact OCP MXFP8 UE8M0 exponent byte -> FP32 power-of-two multiplier.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t eb) {
  const uint32_t bits = (eb == 0u) ? 0x00400000u : (static_cast<uint32_t>(eb) << 23);
  return __uint_as_float(bits);
}

// Exact bounded SwiGLU + BF16 rounding + UE8M0 exponent helpers matching `moe_sm100.cu`.
__device__ __forceinline__ float silu_fast(float g) {
  const float t = (-g) * __uint_as_float(0x3FB8AA3Bu);
  float e;
  float s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  const float denom = e + 1.0f;
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(denom));
  return s;
}

__device__ __forceinline__ uint8_t pow2_ceil_exp(float x) {
  const uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}

__device__ __forceinline__ float bounded_swiglu_bf16(float gv, float uv, float limit) {
  const float gm = fminf(__bfloat162float(__float2bfloat16(gv)), limit);
  const float um = fmaxf(fminf(__bfloat162float(__float2bfloat16(uv)), limit), -limit);
  return __bfloat162float(__float2bfloat16(silu_fast(gm) * um));
}

// ============================================================================
// 1. Single-Pass Non-TMEM MXFP8 `SharedUpSwigluQuant` (kBM in {16, 32})
// ============================================================================
// One CTA owns `kBM` tokens x `32` intermediate channels (`32` gate + `32` up rows = one exact
// per-32 MXFP8 quantization block). Eliminates intermediate split-K partial buffers and the
// separate reduce kernel while staying 100% TMEM-free beside the forward.
// Requires `hidden % 128 == 0`, `inter % 32 == 0`, 16-byte aligned `x_codes` and `up_weight`.

template <int kBM>
__device__ __forceinline__ void shared_up_swiglu_quant_impl(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ up_weight,
    const uint8_t* __restrict__ up_scale,
    uint8_t* __restrict__ sh_codes,
    uint8_t* __restrict__ sh_scales,
    int32_t rows,
    int32_t inter,
    int32_t hidden,
    float limit) {
  static_assert(kBM == 16 || kBM == 32, "kBM must be 16 or 32");
  constexpr int kBK = 128;      // 128 E4M3 bytes = 8 x 16B chunks = 4 scale groups of 32
  constexpr int kStages = 3;

  // Reuse `s_w` storage for the small `kBM x 32` FP32 SwiGLU epilogue buffer after mainloop.
  union alignas(16) UpSmem {
    struct {
      uint8_t w[kStages][64][kBK];       // rows 0..31 = gate, 32..63 = up
      uint8_t a[kStages][kBM][kBK];
      float sa[kStages][kBM][4];
      float sw[kStages][2][4];           // [stage][0=gate|1=up][kl=0..3]
    } pipe;
    float hv[kBM][32];
  };
  static_assert(sizeof(UpSmem) <= 40 * 1024, "UpSmem must stay <= 40 KiB");

  __shared__ UpSmem smem;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;  // 0..7
  const int32_t tid4 = lane & 3;       // 0..3

  const int32_t g_blk = static_cast<int32_t>(blockIdx.x);   // 0 .. inter/32 - 1
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t g_r0 = g_blk * 32;
  const int32_t u_r0 = inter + g_r0;
  const int32_t inter_s = inter >> 5;
  const int32_t ks_w = hidden >> 5;

  // Cooperative 128-thread loader coordinates (`16` rows x `8` 16B chunks = 128 chunks).
  const int32_t ld_r = tid >> 3;        // 0..15
  const int32_t ld_c16 = tid & 7;       // 0..7 (units of 16 bytes)
  const int32_t ld_sc0 = ld_c16 ^ (ld_r & 7);
  const int32_t ld_sc1 = ld_c16 ^ ((ld_r + 16) & 7);

  // Zero OOB `s_a` rows once across all 3 stages before entering the pipeline.
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if (m_base + ld_r >= rows) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&smem.pipe.a[st][ld_r][ld_sc0 * 16]) = zero4;
    }
  }
  if constexpr (kBM == 32) {
    if (m_base + ld_r + 16 >= rows) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&smem.pipe.a[st][ld_r + 16][ld_sc1 * 16]) = zero4;
      }
    }
  }

  auto load_w = [&](int st, int32_t k0) {
    const int64_t col_off = static_cast<int64_t>(k0 + ld_c16 * 16);
    cp_async_cg_16(&smem.pipe.w[st][ld_r][ld_sc0 * 16],
                   up_weight + static_cast<int64_t>(g_r0 + ld_r) * hidden + col_off);
    cp_async_cg_16(&smem.pipe.w[st][ld_r + 16][ld_sc1 * 16],
                   up_weight + static_cast<int64_t>(g_r0 + ld_r + 16) * hidden + col_off);
    cp_async_cg_16(&smem.pipe.w[st][ld_r + 32][ld_sc0 * 16],
                   up_weight + static_cast<int64_t>(u_r0 + ld_r) * hidden + col_off);
    cp_async_cg_16(&smem.pipe.w[st][ld_r + 48][ld_sc1 * 16],
                   up_weight + static_cast<int64_t>(u_r0 + ld_r + 16) * hidden + col_off);
    if (tid < 8) {
      const int32_t is_up = tid >> 2;
      const int32_t kl = tid & 3;
      const int32_t sc_row = is_up ? (inter_s + g_blk) : g_blk;
      smem.pipe.sw[st][is_up][kl] =
          ue8m0_to_f32(__ldg(up_scale + static_cast<int64_t>(sc_row) * ks_w + (k0 >> 5) + kl));
    }
  };

  auto load_a = [&](int st, int32_t k0) {
    const int64_t col_off = static_cast<int64_t>(k0 + ld_c16 * 16);
    if (m_base + ld_r < rows) {
      cp_async_cg_16(&smem.pipe.a[st][ld_r][ld_sc0 * 16],
                     x_codes + static_cast<int64_t>(m_base + ld_r) * hidden + col_off);
    }
    if constexpr (kBM == 32) {
      if (m_base + ld_r + 16 < rows) {
        cp_async_cg_16(&smem.pipe.a[st][ld_r + 16][ld_sc1 * 16],
                       x_codes + static_cast<int64_t>(m_base + ld_r + 16) * hidden + col_off);
      }
    }
    if (tid < kBM * 4) {
      const int32_t mr = tid >> 2;
      const int32_t kl = tid & 3;
      const int32_t gm = m_base + mr;
      smem.pipe.sa[st][mr][kl] =
          (gm < rows)
              ? ue8m0_to_f32(load_coherent_u8(
                    x_scales + static_cast<int64_t>(gm) * ks_w + (k0 >> 5) + kl))
              : 0.0f;
    }
  };

  constexpr int kMmaN = (kBM == 16) ? 1 : 2;
  float dg[kMmaN][4];
  float du[kMmaN][4];
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    dg[ni][0] = 0.0f;
    dg[ni][1] = 0.0f;
    dg[ni][2] = 0.0f;
    dg[ni][3] = 0.0f;
    du[ni][0] = 0.0f;
    du[ni][1] = 0.0f;
    du[ni][2] = 0.0f;
    du[ni][3] = 0.0f;
  }

  const int32_t n_iters = hidden / kBK;
  // Preload 2 static weight stages BEFORE `griddepcontrol.wait`.
  if (n_iters > 0) {
    load_w(0, 0);
    if (n_iters > 1) {
      load_w(1, kBK);
    }
    cp_async_commit();
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (n_iters > 0) {
    load_a(0, 0);
    cp_async_commit();
    if (n_iters > 1) {
      load_a(1, kBK);
      cp_async_commit();
    }
    if (n_iters <= 2) {
      // Early release (`shared_fold_early_release`): all activation loads are in flight; let
      // dependent `SharedDown` preload static weights before SwiGLU + quant finishes.
      SHARED_PDL_RELEASE();
    }

    const int32_t wm = (kBM == 16) ? 0 : (warp >> 1);
    const int32_t wn = (kBM == 16) ? warp : (warp & 1);
    const int32_t a_row = wm * 16 + (lane & 15);
    const int32_t a_c_off = lane >> 4;        // 0 or 1
    const int32_t b_c_off = (lane >> 3) & 1;  // 0 or 1

    for (int32_t iter = 0; iter < n_iters; ++iter) {
      const int cur = iter % kStages;
      if (iter + 1 < n_iters) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (iter + 2 < n_iters) {
        const int nxt = (iter + 2) % kStages;
        const int32_t k_nxt = (iter + 2) * kBK;
        load_w(nxt, k_nxt);
        load_a(nxt, k_nxt);
        cp_async_commit();
        if (iter + 3 == n_iters) {
          SHARED_PDL_RELEASE();
        }
      }

#pragma unroll
      for (int kl = 0; kl < 4; ++kl) {
        const int32_t c_base = kl * 2;
        const int32_t a_sc = (c_base + a_c_off) ^ (a_row & 7);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.a[cur][a_row][a_sc * 16]);

        const float sa0 = smem.pipe.sa[cur][wm * 16 + group_id][kl];
        const float sa1 = smem.pipe.sa[cur][wm * 16 + group_id + 8][kl];
        const float swg = smem.pipe.sw[cur][0][kl];
        const float swu = smem.pipe.sw[cur][1][kl];
        const float sg0 = sa0 * swg;
        const float sg1 = sa1 * swg;
        const float su0 = sa0 * swu;
        const float su1 = sa1 * swu;

        if constexpr (kBM == 16) {
          const int32_t bg_row = wn * 8 + (lane & 7);
          const int32_t bg_sc = (c_base + b_c_off) ^ (bg_row & 7);
          uint32_t bg0, bg1;
          ldmatrix_x2(bg0, bg1, &smem.pipe.w[cur][bg_row][bg_sc * 16]);
          float pg0, pg1, pg2, pg3;
          mma_m16n8k32_e4m3_zero_c(pg0, pg1, pg2, pg3, a0, a1, a2, a3, bg0, bg1);
          dg[0][0] = fmaf(pg0, sg0, dg[0][0]);
          dg[0][1] = fmaf(pg1, sg0, dg[0][1]);
          dg[0][2] = fmaf(pg2, sg1, dg[0][2]);
          dg[0][3] = fmaf(pg3, sg1, dg[0][3]);

          const int32_t bu_row = 32 + bg_row;
          const int32_t bu_sc = (c_base + b_c_off) ^ (bu_row & 7);
          uint32_t bu0, bu1;
          ldmatrix_x2(bu0, bu1, &smem.pipe.w[cur][bu_row][bu_sc * 16]);
          float pu0, pu1, pu2, pu3;
          mma_m16n8k32_e4m3_zero_c(pu0, pu1, pu2, pu3, a0, a1, a2, a3, bu0, bu1);
          du[0][0] = fmaf(pu0, su0, du[0][0]);
          du[0][1] = fmaf(pu1, su0, du[0][1]);
          du[0][2] = fmaf(pu2, su1, du[0][2]);
          du[0][3] = fmaf(pu3, su1, du[0][3]);
        } else {
          const int32_t bg_row = wn * 16 + ((lane >> 4) * 8) + (lane & 7);
          const int32_t bg_sc = (c_base + b_c_off) ^ (bg_row & 7);
          uint32_t bg00, bg01, bg10, bg11;
          ldmatrix_x4(bg00, bg01, bg10, bg11, &smem.pipe.w[cur][bg_row][bg_sc * 16]);
          float p0, p1, p2, p3;
          mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, bg00, bg01);
          dg[0][0] = fmaf(p0, sg0, dg[0][0]);
          dg[0][1] = fmaf(p1, sg0, dg[0][1]);
          dg[0][2] = fmaf(p2, sg1, dg[0][2]);
          dg[0][3] = fmaf(p3, sg1, dg[0][3]);
          mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, bg10, bg11);
          dg[1][0] = fmaf(p0, sg0, dg[1][0]);
          dg[1][1] = fmaf(p1, sg0, dg[1][1]);
          dg[1][2] = fmaf(p2, sg1, dg[1][2]);
          dg[1][3] = fmaf(p3, sg1, dg[1][3]);

          const int32_t bu_row = 32 + bg_row;
          const int32_t bu_sc = (c_base + b_c_off) ^ (bu_row & 7);
          uint32_t bu00, bu01, bu10, bu11;
          ldmatrix_x4(bu00, bu01, bu10, bu11, &smem.pipe.w[cur][bu_row][bu_sc * 16]);
          mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, bu00, bu01);
          du[0][0] = fmaf(p0, su0, du[0][0]);
          du[0][1] = fmaf(p1, su0, du[0][1]);
          du[0][2] = fmaf(p2, su1, du[0][2]);
          du[0][3] = fmaf(p3, su1, du[0][3]);
          mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, bu10, bu11);
          du[1][0] = fmaf(p0, su0, du[1][0]);
          du[1][1] = fmaf(p1, su0, du[1][1]);
          du[1][2] = fmaf(p2, su1, du[1][2]);
          du[1][3] = fmaf(p3, su1, du[1][3]);
        }
      }
    }
  }

  // Ensure all warps finish reading `smem.pipe` before reusing `smem.hv`.
  __syncthreads();

  const int32_t wm = (kBM == 16) ? 0 : (warp >> 1);
  const int32_t wn = (kBM == 16) ? warp : (warp & 1);
  const int32_t r0 = wm * 16 + group_id;
  const int32_t r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    const int32_t col = ((kBM == 16) ? (wn * 8) : (wn * 16 + ni * 8)) + tid4 * 2;
    smem.hv[r0][col + 0] = bounded_swiglu_bf16(dg[ni][0], du[ni][0], limit);
    smem.hv[r0][col + 1] = bounded_swiglu_bf16(dg[ni][1], du[ni][1], limit);
    smem.hv[r1][col + 0] = bounded_swiglu_bf16(dg[ni][2], du[ni][2], limit);
    smem.hv[r1][col + 1] = bounded_swiglu_bf16(dg[ni][3], du[ni][3], limit);
  }
  __syncthreads();

  // Per-32 warp E4M3 quantization: each warp quantizes `kBM / 4` rows, 32 contiguous channels.
  const int32_t col_g = g_r0 + lane;
#pragma unroll
  for (int r = warp; r < kBM; r += 4) {
    const int32_t gm = m_base + r;
    if (gm < rows) {
      const float hv = smem.hv[r][lane];
      float am = fabsf(hv);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
      }
      am = fmaxf(am, 1e-4f);
      const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
      const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
      __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
      sh_codes[static_cast<int64_t>(gm) * inter + col_g] = *reinterpret_cast<uint8_t*>(&f8);
      if (lane == 0) {
        sh_scales[static_cast<int64_t>(gm) * inter_s + g_blk] = eb;
      }
    }
  }

  SHARED_PDL_RELEASE();
}

// ============================================================================
// 2. Non-TMEM MXFP8 `SharedDown -> FP32 shared_out` (kBM in {16, 32, 64}, kBN=64)
// ============================================================================
// 3-stage `cp.async` ring over `kBK = 64` E4M3 bytes (`4` x 16B chunks, bank-conflict-free
// swizzle `c ^ ((r >> 1) & 3)`), 2 scale groups of 32 per stage, direct FP32 `float2` stores
// with zero epilogue barrier. Requires `inter % 64 == 0`, `hidden % 64 == 0`.

template <int kBM>
__device__ __forceinline__ void shared_down_f32_impl(
    const uint8_t* __restrict__ sh_codes,
    const uint8_t* __restrict__ sh_scales,
    const uint8_t* __restrict__ down_weight,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ shared_out,
    int32_t rows,
    int32_t hidden,
    int32_t inter) {
  static_assert(kBM == 16 || kBM == 32 || kBM == 64, "kBM must be 16, 32, or 64");
  constexpr int kBN = 64;
  constexpr int kBK = 64;  // 64 E4M3 bytes = 4 x 16B chunks = 2 scale groups of 32
  constexpr int kStages = 3;

  __shared__ __align__(16) uint8_t s_w[kStages][kBN][kBK];
  __shared__ __align__(16) uint8_t s_a[kStages][kBM][kBK];
  __shared__ float s_sa[kStages][kBM][2];
  __shared__ float s_sw[kStages][2][2];  // [stage][n_grp=0..1][kl=0..1]

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid4 = lane & 3;

  const int32_t n_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = n_blk * kBN;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t ks_w = inter >> 5;

  // 128 threads = 32 rows x 4 16B chunks per pass.
  const int32_t ld_r = tid >> 2;   // 0..31
  const int32_t ld_c16 = tid & 3;  // 0..3
  const int32_t ld_sc = ld_c16 ^ ((ld_r >> 1) & 3);

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kBM == 16) {
    if (ld_r < 16 && m_base + ld_r >= rows) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&s_a[st][ld_r][ld_sc * 16]) = zero4;
      }
    }
  } else {
    if (m_base + ld_r >= rows) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&s_a[st][ld_r][ld_sc * 16]) = zero4;
      }
    }
    if constexpr (kBM == 64) {
      if (m_base + ld_r + 32 >= rows) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
          *reinterpret_cast<uint4*>(&s_a[st][ld_r + 32][ld_sc * 16]) = zero4;
        }
      }
    }
  }

  auto load_w = [&](int st, int32_t k0) {
    const int64_t col_off = static_cast<int64_t>(k0 + ld_c16 * 16);
    cp_async_cg_16(&s_w[st][ld_r][ld_sc * 16],
                   down_weight + static_cast<int64_t>(n_base + ld_r) * inter + col_off);
    cp_async_cg_16(&s_w[st][ld_r + 32][ld_sc * 16],
                   down_weight + static_cast<int64_t>(n_base + ld_r + 32) * inter + col_off);
    if (tid < 4) {
      const int32_t ng = tid >> 1;
      const int32_t kl = tid & 1;
      const int32_t sc_row = n_blk * 2 + ng;
      s_sw[st][ng][kl] =
          ue8m0_to_f32(__ldg(down_scale + static_cast<int64_t>(sc_row) * ks_w + (k0 >> 5) + kl));
    }
  };

  auto load_a = [&](int st, int32_t k0) {
    const int64_t col_off = static_cast<int64_t>(k0 + ld_c16 * 16);
    if constexpr (kBM == 16) {
      if (ld_r < 16 && m_base + ld_r < rows) {
        cp_async_cg_16(&s_a[st][ld_r][ld_sc * 16],
                       sh_codes + static_cast<int64_t>(m_base + ld_r) * inter + col_off);
      }
    } else {
      if (m_base + ld_r < rows) {
        cp_async_cg_16(&s_a[st][ld_r][ld_sc * 16],
                       sh_codes + static_cast<int64_t>(m_base + ld_r) * inter + col_off);
      }
      if constexpr (kBM == 64) {
        if (m_base + ld_r + 32 < rows) {
          cp_async_cg_16(&s_a[st][ld_r + 32][ld_sc * 16],
                         sh_codes + static_cast<int64_t>(m_base + ld_r + 32) * inter + col_off);
        }
      }
    }
    if (tid < kBM * 2) {
      const int32_t mr = tid >> 1;
      const int32_t kl = tid & 1;
      const int32_t gm = m_base + mr;
      s_sa[st][mr][kl] =
          (gm < rows)
              ? ue8m0_to_f32(load_coherent_u8(
                    sh_scales + static_cast<int64_t>(gm) * ks_w + (k0 >> 5) + kl))
              : 0.0f;
    }
  };

  constexpr int kMmaM = (kBM == 64) ? 2 : 1;
  constexpr int kMmaN = (kBM == 16) ? 2 : 4;
  float d[kMmaM][kMmaN][4];
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kMmaN; ++ni) {
      d[mi][ni][0] = 0.0f;
      d[mi][ni][1] = 0.0f;
      d[mi][ni][2] = 0.0f;
      d[mi][ni][3] = 0.0f;
    }
  }

  const int32_t n_iters = inter / kBK;
  if (n_iters > 0) {
    load_w(0, 0);
    if (n_iters > 1) {
      load_w(1, kBK);
    }
    cp_async_commit();
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (n_iters > 0) {
    load_a(0, 0);
    cp_async_commit();
    if (n_iters > 1) {
      load_a(1, kBK);
      cp_async_commit();
    }

    const int32_t wm = (kBM == 16) ? 0 : (warp >> 1);
    const int32_t wn = (kBM == 16) ? warp : (warp & 1);
    const int32_t n_grp = (kBM == 16) ? (wn >> 1) : wn;
    const int32_t warp_m0 = wm * (kMmaM * 16);
    const int32_t warp_n0 = wn * (kMmaN * 8);
    const int32_t a_c_off = lane >> 4;        // 0 or 1
    const int32_t b_c_off = (lane >> 3) & 1;  // 0 or 1

    for (int32_t iter = 0; iter < n_iters; ++iter) {
      const int cur = iter % kStages;
      if (iter + 1 < n_iters) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (iter + 2 < n_iters) {
        const int nxt = (iter + 2) % kStages;
        const int32_t k_nxt = (iter + 2) * kBK;
        load_w(nxt, k_nxt);
        load_a(nxt, k_nxt);
        cp_async_commit();
      }

#pragma unroll
      for (int kl = 0; kl < 2; ++kl) {
        const int32_t c_base = kl * 2;
        const float sw = s_sw[cur][n_grp][kl];

        uint32_t a_frag[kMmaM][4];
        float s0[kMmaM];
        float s1[kMmaM];
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
          const int32_t a_row = warp_m0 + mi * 16 + (lane & 15);
          const int32_t a_sc = (c_base + a_c_off) ^ ((a_row >> 1) & 3);
          ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                      &s_a[cur][a_row][a_sc * 16]);
          s0[mi] = s_sa[cur][warp_m0 + mi * 16 + group_id][kl] * sw;
          s1[mi] = s_sa[cur][warp_m0 + mi * 16 + group_id + 8][kl] * sw;
        }

#pragma unroll
        for (int ni = 0; ni < kMmaN; ni += 2) {
          const int32_t b_row = warp_n0 + (ni + (lane >> 4)) * 8 + (lane & 7);
          const int32_t b_sc = (c_base + b_c_off) ^ ((b_row >> 1) & 3);
          uint32_t b00, b01, b10, b11;
          ldmatrix_x4(b00, b01, b10, b11, &s_w[cur][b_row][b_sc * 16]);
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
            float p0, p1, p2, p3;
            mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3,
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b00, b01);
            d[mi][ni + 0][0] = fmaf(p0, s0[mi], d[mi][ni + 0][0]);
            d[mi][ni + 0][1] = fmaf(p1, s0[mi], d[mi][ni + 0][1]);
            d[mi][ni + 0][2] = fmaf(p2, s1[mi], d[mi][ni + 0][2]);
            d[mi][ni + 0][3] = fmaf(p3, s1[mi], d[mi][ni + 0][3]);

            mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3,
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b10, b11);
            d[mi][ni + 1][0] = fmaf(p0, s0[mi], d[mi][ni + 1][0]);
            d[mi][ni + 1][1] = fmaf(p1, s0[mi], d[mi][ni + 1][1]);
            d[mi][ni + 1][2] = fmaf(p2, s1[mi], d[mi][ni + 1][2]);
            d[mi][ni + 1][3] = fmaf(p3, s1[mi], d[mi][ni + 1][3]);
          }
        }
      }
    }
  }

  // Direct FP32 `float2` stores into `shared_out` (zero epilogue barrier).
  const int32_t wm = (kBM == 16) ? 0 : (warp >> 1);
  const int32_t wn = (kBM == 16) ? warp : (warp & 1);
  const int32_t warp_m0 = wm * (kMmaM * 16);
  const int32_t warp_n0 = wn * (kMmaN * 8);
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
    const int32_t r0 = m_base + warp_m0 + mi * 16 + group_id;
    const int32_t r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < kMmaN; ++ni) {
      const int32_t col = n_base + warp_n0 + ni * 8 + tid4 * 2;
      if (r0 < rows) {
        *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(r0) * hidden + col]) =
            make_float2(d[mi][ni][0], d[mi][ni][1]);
      }
      if (r1 < rows) {
        *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(r1) * hidden + col]) =
            make_float2(d[mi][ni][2], d[mi][ni][3]);
      }
    }
  }

  SHARED_PDL_RELEASE();
}

// ============================================================================
// 3. Zero-SMEM, Zero-Barrier Blackwell PDL Combine (`ExpertDown -> Combine -> AR`)
// ============================================================================
// `out[m, col] = bf16_rn(shared_out[m, col] + sum_{r=0..kTop-1} float(products[m*kTop+r, col]))`
// Keeps ZERO non-static global loads before `griddepcontrol.wait`, then issues coherent
// `float4` (`shared_out`) + `kTop` `uint4` (`products`) loads in one burst after `ACQBULK`.

template <int kTop>
__device__ __forceinline__ void shared_combine_bf16_impl(
    const __nv_bfloat16* __restrict__ products,
    const float* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t hidden) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t col_u4 = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  const int32_t n_u4 = hidden >> 3;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (m < tokens && col_u4 < n_u4) {
    const float4* sh4 = reinterpret_cast<const float4*>(shared_out);
    const int64_t sh_base = static_cast<int64_t>(m) * (n_u4 << 1) + (col_u4 << 1);
    const float4 s_lo = load_coherent_f4(sh4 + sh_base + 0);
    const float4 s_hi = load_coherent_f4(sh4 + sh_base + 1);

    const uint4* prod_u4 = reinterpret_cast<const uint4*>(products) +
                           static_cast<int64_t>(m) * kTop * n_u4 + col_u4;

    // Issue all `kTop` routed product loads in flight, then accumulate in exact order `0..kTop-1`.
    uint4 pv[kTop];
#pragma unroll
    for (int r = 0; r < kTop; ++r) {
      pv[r] = load_coherent_u4(prod_u4 + static_cast<int64_t>(r) * n_u4);
    }

    float a0 = s_lo.x, a1 = s_lo.y, a2 = s_lo.z, a3 = s_lo.w;
    float a4 = s_hi.x, a5 = s_hi.y, a6 = s_hi.z, a7 = s_hi.w;
#pragma unroll
    for (int r = 0; r < kTop; ++r) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[r].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[r].y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[r].z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[r].w));
      a0 += f0.x;
      a1 += f0.y;
      a2 += f1.x;
      a3 += f1.y;
      a4 += f2.x;
      a5 += f2.y;
      a6 += f3.x;
      a7 += f3.y;
    }

    uint4 out_v;
    *reinterpret_cast<__nv_bfloat162*>(&out_v.x) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<__nv_bfloat162*>(&out_v.y) = __floats2bfloat162_rn(a2, a3);
    *reinterpret_cast<__nv_bfloat162*>(&out_v.z) = __floats2bfloat162_rn(a4, a5);
    *reinterpret_cast<__nv_bfloat162*>(&out_v.w) = __floats2bfloat162_rn(a6, a7);
    reinterpret_cast<uint4*>(out)[static_cast<int64_t>(m) * n_u4 + col_u4] = out_v;
  }

  SHARED_PDL_RELEASE();
}

// ============================================================================
// Concrete `__global__` instantiations with explicit `__launch_bounds__`
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 4) shared_up_swiglu_quant_m16_sm100(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ up_weight,
    const uint8_t* __restrict__ up_scale,
    uint8_t* __restrict__ sh_codes,
    uint8_t* __restrict__ sh_scales,
    int32_t rows,
    int32_t inter,
    int32_t hidden,
    float limit) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(up_weight);
  HLSE_PDL_CONSTANT(up_scale);
  shared_up_swiglu_quant_impl<16>(
      x_codes, x_scales, up_weight, up_scale, sh_codes, sh_scales, rows, inter, hidden, limit);
}

extern "C" __global__ void __launch_bounds__(128, 4) shared_down_f32_m16_sm100(
    const uint8_t* __restrict__ sh_codes,
    const uint8_t* __restrict__ sh_scales,
    const uint8_t* __restrict__ down_weight,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ shared_out,
    int32_t rows,
    int32_t hidden,
    int32_t inter) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(down_weight);
  HLSE_PDL_CONSTANT(down_scale);
  shared_down_f32_impl<16>(
      sh_codes, sh_scales, down_weight, down_scale, shared_out, rows, hidden, inter);
}

extern "C" __global__ void __launch_bounds__(128, 4) shared_down_f32_m32_sm100(
    const uint8_t* __restrict__ sh_codes,
    const uint8_t* __restrict__ sh_scales,
    const uint8_t* __restrict__ down_weight,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ shared_out,
    int32_t rows,
    int32_t hidden,
    int32_t inter) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(down_weight);
  HLSE_PDL_CONSTANT(down_scale);
  shared_down_f32_impl<32>(
      sh_codes, sh_scales, down_weight, down_scale, shared_out, rows, hidden, inter);
}

extern "C" __global__ void __launch_bounds__(64, 8) shared_combine_t6_bf16_sm100(
    const __nv_bfloat16* __restrict__ products,
    const float* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t hidden) {
  shared_combine_bf16_impl<6>(products, shared_out, out, tokens, hidden);
}

extern "C" __global__ void __launch_bounds__(64, 8) shared_combine_t3_bf16_sm100(
    const __nv_bfloat16* __restrict__ products,
    const float* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t hidden) {
  shared_combine_bf16_impl<3>(products, shared_out, out, tokens, hidden);
}

// ============================================================================
// 2c. Few-SM (`<= 20` CTAs) Zero-Deadlock `tcgen05` MXFP8 `SharedDown`-Only
//     (`phase == 3`, `129 <= rows <= 256`, BS=64 Target & DSpark)
// ============================================================================
// Hardware SMEM/TMEM Zero-Deadlock Proof (`sm_100a`, `233,472 B` SMEM, `512` TMEM cols):
// - Uses `0 B` static SMEM and `kTcgen05SmemBytes = 58,368 B` dyn SMEM (`58,368 + 1,024 B`
//   reserved = `59,392 B`), `TMEM_COLS = 128`, `224` threads (`48r` = `10,752` regs), under
//   `cudaSharedmemCarveoutMaxShared` (`228 KiB`).
// - The packed `ExpertUp` (2 stages at 3 CTAs/SM) uses `75,904 B` total SMEM, `128` TMEM cols,
//   `16,128..17,920r`.
// - Smallest possible SMEM of ANY 4 CTAs `(s, d)` with `s + d = 4` is `4 * 59,392 = 237,568 B
//   > 233,472 B`: hardware strictly forbids `>= 4` CTAs/SM across ANY mix of packed `ExpertUp` +
//   `SharedDown`.
// - Every 3-CTA tuple `(3, 0), (2, 1), (1, 2), (0, 3)` fits `<= 227,712 B <= 233,472 B` SMEM,
//   `<= 53,760 <= 65,536` regs, and requests AT MOST `3 * 128 = 384 <= 512` TMEM cols (`128` cols
//   always free) -> `tcgen05.alloc(128)` can mathematically never block or deadlock.

static constexpr int kTcgen05Stages = 2;
static constexpr int kTcgen05BM = 64;
static constexpr int kTcgen05TmemCols = 128;
static constexpr int kTcgen05WBytes = 16384;
static constexpr int kTcgen05ABytes = kTcgen05BM * 128;  // 8,192 B
static constexpr int32_t kTcgen05CtaBudget = 20;
// Padded from `53,300 B` (Up) / `51,252 B` (Down) up to `58,368 B` (`57 KiB`, `59,392 B` incl.
// `1,024 B` reserved) so `4 * 59,392 = 237,568 B > 233,472 B` enforces strict `<= 3 CTAs/SM`
// (`<= 384 / 512` TMEM cols) while preserving `>= 21.7 KiB` headroom in every `(s, u, d)` 3-CTA
// tuple with the packed `ExpertUp`.
static constexpr size_t kTcgen05SmemBytes = 58368u;
static_assert(kTcgen05TmemCols == 128 && 3 * kTcgen05TmemCols <= 512,
              "3 CTAs/SM x 128 TMEM cols = 384 <= 512 guarantees zero TMEM deadlock");
static_assert(kTcgen05Stages * (kTcgen05WBytes + kTcgen05ABytes + 1024) + 2048 +
                      (2 * kTcgen05Stages + 2) * 8 + 16 <=
                  kTcgen05SmemBytes,
              "kTcgen05SmemBytes must fit both SharedUp and SharedDown tcgen05 SMEM layouts");

bool encode_tmap_u8_2d(
    CUtensorMap* map,
    const void* base,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t row_stride_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B) {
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
             swizzle,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
static constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ULL;
static constexpr uint64_t kL2EvictLast = 0x14F0000000000000ULL;

__device__ __forceinline__ uint32_t ld_global_u32_coh(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint16_t ld_global_u16_coh(const void* ptr) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

// Alignment-safe scale-group loads for `depth % 64 == 0` (`ks_w = depth / 32` is even, so every
// scale pointer at `ks = ks_i * 4` is at least 2-byte aligned; tail slabs carry 2 valid bytes
// plus `0x7F7F0000u` (`1.0`) upper padding).
__device__ __forceinline__ uint32_t load_sc_nc(const uint8_t* p, bool is_tail) {
  if (is_tail) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u;
  }
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
  }
  const auto* p2 = reinterpret_cast<const uint16_t*>(p);
  return static_cast<uint32_t>(__ldg(p2 + 0)) | (static_cast<uint32_t>(__ldg(p2 + 1)) << 16);
}

__device__ __forceinline__ uint32_t load_sc_coh(const uint8_t* p, bool is_tail) {
  if (is_tail) {
    return static_cast<uint32_t>(ld_global_u16_coh(p)) | 0x7F7F0000u;
  }
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    return ld_global_u32_coh(p);
  }
  return static_cast<uint32_t>(ld_global_u16_coh(p)) |
         (static_cast<uint32_t>(ld_global_u16_coh(p + 2)) << 16);
}

// Asynchronous 4-byte global -> shared copy (`.ca`: the only `cp.async` form below 16 bytes).
__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(smem_addr), "l"(gmem_ptr));
}

// Stages `bytes` UE8M0 scale bytes from `src` into shared `dst` for the whole K extent a CTA
// reads, so its main loop reads scales from shared memory only. The whole 4-byte words go out as
// `cp.async` operations of the caller's next commit group, which therefore covers them; the at
// most 3 trailing bytes are one plain load each, stored before the caller's next barrier. A
// synchronous load per K stage would instead hold the loading warps, and through the stage's
// barrier the whole CTA, for one memory latency per stage. `src` and `dst` are 4-byte aligned.
__device__ __forceinline__ void stage_scale_bytes(
    uint8_t* dst, const uint8_t* src, int32_t bytes, int32_t tid, int32_t threads) {
  const int32_t words = bytes >> 2;
  for (int32_t w = tid; w < words; w += threads) {
    cp_async_ca_4(dst + w * 4, src + w * 4);
  }
  for (int32_t b = (words << 2) + tid; b < bytes; b += threads) {
    dst[b] = load_coherent_u8(src + b);
  }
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
               : "r"(tmem_col), "l"(smem_desc)
               : "memory");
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
      : "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(acc)
      : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_smem) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
      :
      : "r"(mbar_smem)
      : "memory");
}
#endif  // __CUDA_ARCH_FEAT_SM100_ALL

// Few-SM (`<= 20` CTAs) `tcgen05` MXFP8 `SharedUpSwigluQuant` (`BM = 64`, `M_mma = 128` = `64`
// gate + `64` up, `STAGES = 2`, `TMEM_COLS = 128`, `0 B` static SMEM).
extern "C" __global__ void __launch_bounds__(224, 3) shared_up_swiglu_quant_tcgen05_m64_sm100(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    uint8_t* __restrict__ h_codes_ptr,
    uint8_t* __restrict__ h_scales_ptr,
    int32_t rows,
    int32_t inter,
    int32_t hidden,
    float limit) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(w_sc_ptr);
  static constexpr int kStages = kTcgen05Stages;
  static constexpr int kBM = kTcgen05BM;
  static constexpr int kAccCols = 64;
  static constexpr int kTmemCols = kTcgen05TmemCols;
  static constexpr int kWBytes = kTcgen05WBytes;
  static constexpr int kABytes = kTcgen05ABytes;
  static constexpr uint32_t kNBits = static_cast<uint32_t>(kBM / 8) << 17;
  static constexpr uint32_t kIdesc[4] = {
      0x08800000u | kNBits | 0x00u,
      0x28800000u | kNBits | 0x10u,
      0x48800000u | kNBits | 0x20u,
      0x68800000u | kNBits | 0x30u,
  };

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[kWBytes] = reinterpret_cast<uint8_t (*)[kWBytes]>(smem_raw);
  uint8_t (*s_a)[kABytes] = reinterpret_cast<uint8_t (*)[kABytes]>(smem_raw + kStages * kWBytes);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + kStages * (kWBytes + kABytes));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + kStages);
  __nv_bfloat16* s_up = reinterpret_cast<__nv_bfloat16*>(s_sfb + kStages);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(s_up) + 2048);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 2 * kStages + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid_x = static_cast<int>(blockIdx.x);
  const int bid_y = static_cast<int>(blockIdx.y);
  const int gx = static_cast<int>(gridDim.x);
  const int gy = static_cast<int>(gridDim.y);
  const int n_tiles = inter >> 6;
  const int tiles_m = (rows + kBM - 1) / kBM;
  const int m_start = (bid_y * tiles_m) / gy;
  const int m_end = ((bid_y + 1) * tiles_m) / gy;
  const int ks_w = hidden >> 5;
  const int inter_s = inter >> 5;
  const int n_slabs = hidden >> 7;
  const uint64_t pf_policy = l2_evict_normal();

  // Prologue strictly BEFORE `griddepcontrol.wait`: initialize mbarriers and fire cycle-1 L2 TMA
  // prefetches on immutable checkpoint weights (once per `nt` on `bid_y == 0`). Zero dynamic loads
  // or TMAs before `ACQBULK`.
  if (warp == 0) {
    if (bid_x < n_tiles && m_start < m_end && bid_y == 0 && elect_one()) {
      const int gate_r0 = bid_x * 64;
      const int up_r0 = inter + gate_r0;
      tma_prefetch_2d(&w_tmap, 0, gate_r0, pf_policy);
      tma_prefetch_2d(&w_tmap, 0, up_r0, pf_policy);
      if (hidden >= 256) {
        tma_prefetch_2d(&w_tmap, 128, gate_r0, pf_policy);
        tma_prefetch_2d(&w_tmap, 128, up_r0, pf_policy);
      }
    }
  } else if (tid == 32) {
    for (int s = 0; s < kStages; ++s) {
      // Arrival count 2: 1 from Warp 4 TMA `expect_tx`, 1 from Warp 6 scale packing.
      mbar_init(smem_u32(&s_mbars[s]), 2);
      mbar_init(smem_u32(&s_mbars[kStages + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * kStages]), 1);
    mbar_init(smem_u32(&s_mbars[2 * kStages + 1]), 4);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (warp == 0) {
    const uint32_t a = smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];
  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[kStages]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * kStages]);
  const uint32_t acc_empty = smem_u32(&s_mbars[2 * kStages + 1]);

  if (warp == 4) {
    // Dedicated 1-thread TMA producer: retain `up_weight` in L2 via `evict_normal` when sibling
    // `bid_y` CTAs share `nt` (BS=32 `9x2 = 18` CTAs) or when looping over multiple `mt` tiles.
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int nt = bid_x; nt < n_tiles; nt += gx) {
        const int gate_r0 = nt * 64;
        const int up_r0 = inter + gate_r0;
        for (int mt = m_start; mt < m_end; ++mt) {
          const int m0 = mt * kBM;
          const uint64_t w_hint = (gy > 1 || mt + 1 < m_end) ? pf_policy : kL2EvictFirst;
          for (int k = 0; k < hidden; k += 128) {
            if (slab_total >= kStages) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
            }
            const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
            mbar_expect_tx(fb, static_cast<uint32_t>(kWBytes + kABytes));
            tma_load_2d_hint(smem_u32(s_w[stage]) + 0, &w_tmap, k, gate_r0, fb, w_hint);
            tma_load_2d_hint(smem_u32(s_w[stage]) + 8192, &w_tmap, k, up_r0, fb, w_hint);
            tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, m0, fb, kL2EvictLast);
            if (++stage == kStages) {
              stage = 0;
              empty_ph ^= 1u;
            }
            ++slab_total;
          }
        }
      }
    }
  } else if (warp == 6) {
    // Dedicated async scale worker: coalesced `w_scale` preload + coherent `a_scale` packing.
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int nt = bid_x; nt < n_tiles; nt += gx) {
      const uint8_t* w_scg = w_sc_ptr + static_cast<int64_t>(nt * 2) * ks_w;
      const uint8_t* w_scu = w_sc_ptr + static_cast<int64_t>(inter_s + nt * 2) * ks_w;
      for (int mt = m_start; mt < m_end; ++mt) {
        const int m0 = mt * kBM;
        for (int k_blk = 0; k_blk < hidden; k_blk += 4096) {
          const int blk_end = min(k_blk + 4096, hidden);
          const int ks_l = (k_blk >> 5) + lane * 4;
          uint32_t wg0 = 0u;
          uint32_t wg1 = 0u;
          uint32_t wu0 = 0u;
          uint32_t wu1 = 0u;
          if (ks_l < ks_w) {
            wg0 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 0 * ks_w + ks_l));
            wg1 = __ldg(reinterpret_cast<const uint32_t*>(w_scg + 1 * ks_w + ks_l));
            wu0 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 0 * ks_w + ks_l));
            wu1 = __ldg(reinterpret_cast<const uint32_t*>(w_scu + 1 * ks_w + ks_l));
          }
          int slab_in_blk = 0;
          for (int k = k_blk; k < blk_end; k += 128, ++slab_in_blk) {
            if (slab_total >= kStages) {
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
                    ? ld_global_u32_coh(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks)
                    : 0x7F7F7F7Fu;
            const uint32_t as1 =
                (m0 + 32 + lane < rows)
                    ? ld_global_u32_coh(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks)
                    : 0x7F7F7F7Fu;
            reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
                make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
            }
            if (++stage == kStages) {
              stage = 0;
              empty_ph ^= 1u;
            }
            ++slab_total;
          }
        }
      }
    }
  } else if (warp == 5) {
    // Dedicated 1-thread `tcgen05` MMA consumer (`128` TMEM cols = `64` acc + `2x8` sfa/sfb).
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t full_ph = 0u;
      uint32_t acc_empty_ph = 0u;
      int w_idx = 0;
      for (int nt = bid_x; nt < n_tiles; nt += gx) {
        for (int mt = m_start; mt < m_end; ++mt) {
          if (w_idx > 0) {
            mbar_wait(acc_empty, acc_empty_ph);
            acc_empty_ph ^= 1u;
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          }
          for (int si = 0; si < n_slabs; ++si) {
            mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            const uint32_t t_sfa = tmem + kAccCols + static_cast<uint32_t>(stage * 8);
            const uint32_t t_sfb = t_sfa + 4u;
            tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
            tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
            const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
            const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
            const int acc = (si > 0) ? 1 : 0;
            tcgen05_mma_mxf8(tmem, da + 0, db + 0, kIdesc[0], t_sfa, t_sfb, acc);
            tcgen05_mma_mxf8(tmem, da + 2, db + 2, kIdesc[1], t_sfa, t_sfb, 1);
            tcgen05_mma_mxf8(tmem, da + 4, db + 4, kIdesc[2], t_sfa, t_sfb, 1);
            tcgen05_mma_mxf8(tmem, da + 6, db + 6, kIdesc[3], t_sfa, t_sfb, 1);
            tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
            if (++stage == kStages) {
              stage = 0;
              full_ph ^= 1u;
            }
          }
          tcgen05_commit(acc_full);
          ++w_idx;
        }
      }
    }
  } else {
    // Warps 0..3 epilogue: `tcgen05.ld` -> BF16 bounded SwiGLU + per-32 E4M3 quantization.
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    uint32_t acc_full_ph = 0u;
    for (int nt = bid_x; nt < n_tiles; nt += gx) {
      for (int mt = m_start; mt < m_end; ++mt) {
        const int m0 = mt * kBM;
        const int m_lim = min(kBM, rows - m0);
        mbar_wait(acc_full, acc_full_ph);
        acc_full_ph ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t td = tmem + my_row_tmem;
        constexpr int kChunk = 16;
        constexpr int kNChunks = kBM / kChunk;
#pragma unroll 1
        for (int ci = 0; ci < kNChunks; ++ci) {
          const int mc = ci * kChunk;
          float v[kChunk];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
              : "r"(td + static_cast<uint32_t>(mc))
              : "memory");
          if (ci == kNChunks - 1) {
            asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(acc_empty);
            }
          }
          const int cl = min(kChunk, m_lim - mc);
          if (cl > 0) {
            if (warp >= 2) {
              const int c64 = (warp - 2) * 32 + lane;
#pragma unroll
              for (int m = 0; m < kChunk; ++m) {
                if (m < cl) {
                  s_up[m * 64 + c64] = __float2bfloat16(v[m]);
                }
              }
            }
            asm volatile("bar.sync 1, 128;" : : : "memory");
            if (warp < 2) {
              const int c64 = warp * 32 + lane;
              const int col_g = nt * 64 + c64;
              const int sc_col = nt * 2 + warp;
#pragma unroll
              for (int m = 0; m < kChunk; ++m) {
                if (m < cl) {
                  const int r_idx = m0 + mc + m;
                  const float gm = fminf(__bfloat162float(__float2bfloat16(v[m])), limit);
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
                  __nv_fp8_e4m3 f8(fmaxf(fminf(hv * inv, 448.0f), -448.0f));
                  const uint32_t b0 = static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&f8));
                  const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                  const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                  const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
                  if ((lane & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(
                        h_codes_ptr + static_cast<int64_t>(r_idx) * inter + col_g) =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                  }
                  if (lane == 0) {
                    h_scales_ptr[static_cast<int64_t>(r_idx) * inter_s + sc_col] = eb;
                  }
                }
              }
            }
            asm volatile("bar.sync 1, 128;" : : : "memory");
          }
        }
      }
    }
  }

  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent `tcgen05` kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(kTmemCols)
                 : "memory");
  }
  SHARED_PDL_RELEASE();
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)h_codes_ptr;
  (void)h_scales_ptr;
  (void)rows;
  (void)inter;
  (void)hidden;
  (void)limit;
  __trap();
#endif
}

// Few-SM (`<= 20` CTAs) `tcgen05` MXFP8 `SharedDown -> FP32 shared_out` (`BM = 64`, `M_mma = 128`,
// `STAGES = 2`, `TMEM_COLS = 128`, `0 B` static SMEM). Supports any `inter % 64 == 0` including
// TP4 `inter = 576` (`full_k = 4`, `has_tail = 1`, `tot_k = 5`). Direct 128B-coalesced FP32
// warp stores with zero epilogue SMEM transpose and zero epilogue barriers.
extern "C" __global__ void __launch_bounds__(224, 3) shared_down_f32_tcgen05_m64_sm100(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ a_sc_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    float* __restrict__ shared_out,
    int32_t rows,
    int32_t hidden,
    int32_t inter) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(w_sc_ptr);
  static constexpr int kStages = kTcgen05Stages;
  static constexpr int kBM = kTcgen05BM;
  static constexpr int kAccCols = 64;
  static constexpr int kTmemCols = kTcgen05TmemCols;
  static constexpr int kWBytes = kTcgen05WBytes;
  static constexpr int kABytes = kTcgen05ABytes;
  static constexpr uint32_t kNBits = static_cast<uint32_t>(kBM / 8) << 17;
  static constexpr uint32_t kIdesc[4] = {
      0x08800000u | kNBits | 0x00u,
      0x28800000u | kNBits | 0x10u,
      0x48800000u | kNBits | 0x20u,
      0x68800000u | kNBits | 0x30u,
  };

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[kWBytes] = reinterpret_cast<uint8_t (*)[kWBytes]>(smem_raw);
  uint8_t (*s_a)[kABytes] = reinterpret_cast<uint8_t (*)[kABytes]>(smem_raw + kStages * kWBytes);
  uint8_t (*s_sfa)[512] =
      reinterpret_cast<uint8_t (*)[512]>(smem_raw + kStages * (kWBytes + kABytes));
  uint8_t (*s_sfb)[512] = reinterpret_cast<uint8_t (*)[512]>(s_sfa + kStages);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sfb + kStages);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 2 * kStages + 2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid_x = static_cast<int>(blockIdx.x);
  const int bid_y = static_cast<int>(blockIdx.y);
  const int gx = static_cast<int>(gridDim.x);
  const int gy = static_cast<int>(gridDim.y);
  const int n_tiles = hidden >> 7;
  const int tiles_m = (rows + kBM - 1) / kBM;
  const int m_start = (bid_y * tiles_m) / gy;
  const int m_end = ((bid_y + 1) * tiles_m) / gy;
  const int ks_w = inter >> 5;
  const int full_k = inter >> 7;
  const int has_tail = (inter >> 6) & 1;
  const int tot_k = full_k + has_tail;
  const uint64_t pf_policy = l2_evict_normal();

  // Prologue strictly BEFORE `griddepcontrol.wait`: initialize mbarriers and fire cycle-1 L2 TMA
  // prefetches on immutable checkpoint `down_weight`. Zero dynamic loads or TMAs before `ACQBULK`.
  if (warp == 0) {
    if (bid_x < n_tiles && m_start < m_end && bid_y == 0 && elect_one()) {
      const int n0 = bid_x * 128;
      tma_prefetch_2d(&w_tmap, 0, n0, pf_policy);
      if (inter >= 256) {
        tma_prefetch_2d(&w_tmap, 128, n0, pf_policy);
      }
    }
  } else if (tid == 32) {
    for (int s = 0; s < kStages; ++s) {
      // Arrival count 2: 1 from Warp 4 TMA `expect_tx`, 1 from Warp 6 scale packing.
      mbar_init(smem_u32(&s_mbars[s]), 2);
      mbar_init(smem_u32(&s_mbars[kStages + s]), 1);
    }
    mbar_init(smem_u32(&s_mbars[2 * kStages]), 1);
    mbar_init(smem_u32(&s_mbars[2 * kStages + 1]), 4);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (warp == 0) {
    const uint32_t a = smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(a), "n"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];
  const uint32_t mb_full = smem_u32(&s_mbars[0]);
  const uint32_t mb_emp = smem_u32(&s_mbars[kStages]);
  const uint32_t acc_full = smem_u32(&s_mbars[2 * kStages]);
  const uint32_t acc_empty = smem_u32(&s_mbars[2 * kStages + 1]);

  if (warp == 4) {
    // Dedicated 1-thread TMA producer: outer `nt`, inner `mt` -> 1.0x `down_weight` HBM reads.
    if (elect_one()) {
      int stage = 0;
      uint32_t empty_ph = 1u;
      int slab_total = 0;
      for (int nt = bid_x; nt < n_tiles; nt += gx) {
        const int n0 = nt * 128;
        const uint64_t a_hint = (nt + gx < n_tiles) ? kL2EvictLast : kL2EvictFirst;
        for (int mt = m_start; mt < m_end; ++mt) {
          const int m0 = mt * kBM;
          const uint64_t w_hint = (mt + 1 < m_end) ? kL2EvictLast : kL2EvictFirst;
          for (int ks_i = 0; ks_i < tot_k; ++ks_i) {
            if (slab_total >= kStages) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
            }
            const int k = ks_i * 128;
            const uint32_t fb = mb_full + static_cast<uint32_t>(stage) * 8u;
            mbar_expect_tx(fb, static_cast<uint32_t>(kWBytes + kABytes));
            tma_load_2d_hint(smem_u32(s_w[stage]), &w_tmap, k, n0, fb, w_hint);
            tma_load_2d_hint(smem_u32(s_a[stage]), &a_tmap, k, m0, fb, a_hint);
            if (++stage == kStages) {
              stage = 0;
              empty_ph ^= 1u;
            }
            ++slab_total;
          }
        }
      }
    }
  } else if (warp == 6) {
    // Dedicated async scale worker: alignment-safe `w_scale` + coherent `sh_scales` packing.
    int stage = 0;
    uint32_t empty_ph = 1u;
    int slab_total = 0;
    for (int nt = bid_x; nt < n_tiles; nt += gx) {
      const uint8_t* w_sc_g = w_sc_ptr + static_cast<int64_t>(nt * 4) * ks_w;
      for (int mt = m_start; mt < m_end; ++mt) {
        const int m0 = mt * kBM;
        for (int ks_i = 0; ks_i < tot_k; ++ks_i) {
          if (slab_total >= kStages) {
            if (lane == 0) {
              mbar_wait(mb_emp + static_cast<uint32_t>(stage) * 8u, empty_ph);
            }
            __syncwarp();
          }
          const int ks = ks_i * 4;
          const bool is_tail = (has_tail != 0) && (ks_i == full_k);
          uint32_t wv = 0u;
          if (lane < 4) {
            wv = load_sc_nc(w_sc_g + static_cast<int64_t>(lane) * ks_w + ks, is_tail);
          }
          reinterpret_cast<uint4*>(s_sfa[stage])[lane] = make_uint4(
              __shfl_sync(0xFFFFFFFFu, wv, 0),
              __shfl_sync(0xFFFFFFFFu, wv, 1),
              __shfl_sync(0xFFFFFFFFu, wv, 2),
              __shfl_sync(0xFFFFFFFFu, wv, 3));
          const uint32_t as0 =
              (m0 + lane < rows)
                  ? load_sc_coh(a_sc_ptr + static_cast<int64_t>(m0 + lane) * ks_w + ks, is_tail)
                  : 0x7F7F7F7Fu;
          const uint32_t as1 =
              (m0 + 32 + lane < rows)
                  ? load_sc_coh(a_sc_ptr + static_cast<int64_t>(m0 + 32 + lane) * ks_w + ks, is_tail)
                  : 0x7F7F7F7Fu;
          reinterpret_cast<uint4*>(s_sfb[stage])[lane] =
              make_uint4(as0, as1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_full + static_cast<uint32_t>(stage) * 8u);
          }
          if (++stage == kStages) {
            stage = 0;
            empty_ph ^= 1u;
          }
          ++slab_total;
        }
      }
    }
  } else if (warp == 5) {
    // Dedicated 1-thread `tcgen05` MMA consumer (`128` TMEM cols = `64` acc + `2x8` sfa/sfb).
    if (elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      int stage = 0;
      uint32_t full_ph = 0u;
      uint32_t acc_empty_ph = 0u;
      int w_idx = 0;
      for (int nt = bid_x; nt < n_tiles; nt += gx) {
        for (int mt = m_start; mt < m_end; ++mt) {
          if (w_idx > 0) {
            mbar_wait(acc_empty, acc_empty_ph);
            acc_empty_ph ^= 1u;
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
          }
          for (int ks_i = 0; ks_i < tot_k; ++ks_i) {
            mbar_wait(mb_full + static_cast<uint32_t>(stage) * 8u, full_ph);
            asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
            const uint32_t t_sfa = tmem + kAccCols + static_cast<uint32_t>(stage * 8);
            const uint32_t t_sfb = t_sfa + 4u;
            tcgen05_cp_sf(t_sfa, make_sf_smem_desc(smem_u32(s_sfa[stage])));
            tcgen05_cp_sf(t_sfb, make_sf_smem_desc(smem_u32(s_sfb[stage])));
            const uint64_t da = make_smem_desc_sw128(smem_u32(s_w[stage]));
            const uint64_t db = make_smem_desc_sw128(smem_u32(s_a[stage]));
            const int acc = (ks_i > 0) ? 1 : 0;
            const bool is_tail = (has_tail != 0) && (ks_i == full_k);
            tcgen05_mma_mxf8(tmem, da + 0, db + 0, kIdesc[0], t_sfa, t_sfb, acc);
            tcgen05_mma_mxf8(tmem, da + 2, db + 2, kIdesc[1], t_sfa, t_sfb, 1);
            if (!is_tail) {
              tcgen05_mma_mxf8(tmem, da + 4, db + 4, kIdesc[2], t_sfa, t_sfb, 1);
              tcgen05_mma_mxf8(tmem, da + 6, db + 6, kIdesc[3], t_sfa, t_sfb, 1);
            }
            tcgen05_commit(mb_emp + static_cast<uint32_t>(stage) * 8u);
            if (++stage == kStages) {
              stage = 0;
              full_ph ^= 1u;
            }
          }
          tcgen05_commit(acc_full);
          ++w_idx;
        }
      }
    }
  } else {
    // Warps 0..3 epilogue: direct 128B-coalesced FP32 stores to `shared_out` (zero epilogue
    // SMEM transpose, zero barriers; each warp owns 32 contiguous columns = 128 bytes/row).
    const uint32_t my_row_tmem = static_cast<uint32_t>(warp) << 21;
    uint32_t acc_full_ph = 0u;
    for (int nt = bid_x; nt < n_tiles; nt += gx) {
      const int col = nt * 128 + tid;
      for (int mt = m_start; mt < m_end; ++mt) {
        const int m0 = mt * kBM;
        const int m_lim = min(kBM, rows - m0);
        mbar_wait(acc_full, acc_full_ph);
        acc_full_ph ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint32_t td = tmem + my_row_tmem;
        constexpr int kChunk = 16;
        constexpr int kNChunks = kBM / kChunk;
#pragma unroll
        for (int ci = 0; ci < kNChunks; ++ci) {
          const int mc = ci * kChunk;
          float v[kChunk];
          asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
              "tcgen05.wait::ld.sync.aligned;\n"
              : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
              : "r"(td + static_cast<uint32_t>(mc))
              : "memory");
          if (ci == kNChunks - 1) {
            asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(acc_empty);
            }
          }
          const int cl = min(kChunk, m_lim - mc);
          if (cl > 0) {
            float* dst = shared_out + static_cast<int64_t>(m0 + mc) * hidden + col;
#pragma unroll
            for (int m = 0; m < kChunk; ++m) {
              if (m < cl) {
                dst[static_cast<int64_t>(m) * hidden] = v[m];
              }
            }
          }
        }
      }
    }
  }

  __syncthreads();
  // Deallocate TMEM strictly before releasing dependent kernels via PDL.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(tmem), "n"(kTmemCols)
                 : "memory");
  }
  SHARED_PDL_RELEASE();
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)a_sc_ptr;
  (void)w_sc_ptr;
  (void)shared_out;
  (void)rows;
  (void)hidden;
  (void)inter;
  __trap();
#endif
}

// ============================================================================
// 4. Streamed non-TMEM MXFP8 shared expert beside the routed 8-row chain (`rows <= kStreamRows`)
// ============================================================================
// Up to `kStreamRows` rows the routed experts run upstream's 8-row chain, whose GEMM CTAs take
// 216,832 B (GEMM1) and 182,912 B (GEMM2) of an SM's shared memory (`routed_moe_sm100.cu`), so an
// SM that holds any shared-expert CTA holds no routed GEMM CTA beside it, and an SM a shared-expert
// CTA holds while it waits on memory is an SM the routed chain loses. The shared expert therefore
// takes as few SMs as its quantization layout allows and streams through each at the SM's whole
// shared-memory capacity, by TMA:
// - the up projection keeps one CTA per per-32 quantization block and 16-row tile (`inter / 32`
//   CTAs per tile, 18 at DeepSeek V4.1 Flash TP4), fed through a ring of as many
//   `kUpStreamStage`-byte stages as the SM's opt-in shared memory holds (`up_stream_stages`);
// - the down projection takes `kDownStreamBN = 256` output columns per CTA (`hidden / 256` CTAs
//   per tile, 20 at 5120) and loads its whole `256 x inter` weight slice before its dependency
//   wait, overlapping the up projection; after the up projection completes, only the 16-row
//   activation tile (`16 x inter` bytes from L2) remains to load.
// Each CTA stages the UE8M0 scales of its whole K extent once (`stage_scale_bytes`).
//
// Numerics are those of `shared_up_swiglu_quant_impl<16>` and `shared_down_f32_impl<16>` bit for
// bit: every output element gets the same `m16n8k32` E4M3 products over the same fragments
// (the TMA 128-byte / 64-byte swizzles place each 16-byte chunk where those kernels' `cp.async`
// swizzles `c ^ (r & 7)` / `c ^ ((r >> 1) & 3)` place it), the same `activation scale x weight
// scale` factor, and the same `fmaf` chain in K order. Rows past `rows` are zero-filled by TMA
// and never stored.

constexpr int32_t kStreamRows = 48;  // the routed 8-row chain's rows (`routed_moe_sm100.cu`)
constexpr int32_t kStreamBM = 16;    // token rows per CTA
constexpr int32_t kUpStreamBK = 128;  // K bytes per up stage: 4 scale groups of 32
// One up stage: `64 x 128` weight bytes (gate rows 0..31, up rows 32..63) and `16 x 128`
// activation bytes, each a multiple of the 128-byte swizzle's 1,024-byte atom.
constexpr uint32_t kUpStreamStage = (64 + kStreamBM) * kUpStreamBK;
constexpr int32_t kDownStreamBN = 256;  // output columns per down CTA (TMA box rows <= 256)
constexpr int32_t kDownStreamBK = 64;   // K bytes per down chunk (the 64-byte swizzle's row)

__host__ __device__ constexpr uint32_t align16(uint32_t bytes) { return (bytes + 15u) & ~15u; }

// The up projection's dynamic shared memory past its ring: the whole K extent's scales (2 weight
// rows and `kStreamBM` activation rows of `hidden / 32` bytes), the `kStreamBM x 32` FP32 SwiGLU
// tile, and one mbarrier per stage.
__host__ __device__ constexpr uint32_t up_stream_tail(int32_t hidden, int32_t stages) {
  return align16(static_cast<uint32_t>((2 + kStreamBM) * (hidden / 32))) +
         static_cast<uint32_t>(kStreamBM * 32 * sizeof(float)) +
         static_cast<uint32_t>(stages) * 8u;
}

// The down projection's dynamic shared memory: the whole `kDownStreamBN x inter` weight slice and
// `kStreamBM x inter` activation tile, the scales of `kDownStreamBN / 32` weight rows and
// `kStreamBM` activation rows of `inter / 32` bytes, and two mbarriers.
__host__ __device__ constexpr uint32_t down_stream_smem(int32_t inter) {
  return static_cast<uint32_t>((kDownStreamBN + kStreamBM) * inter) +
         align16(static_cast<uint32_t>((kDownStreamBN / 32 + kStreamBM) * (inter / 32))) + 16u;
}

// Up projection: grid `(inter / 32, ceil(rows / 16))`, 128 threads, dynamic shared memory
// `stages * kUpStreamStage + up_stream_tail(hidden, stages)`. `w_tmap` maps `up_weight`
// `[2 * inter, hidden]` with box `{128, 32}`, `a_tmap` maps `x_codes` `[rows, hidden]` with box
// `{128, 16}`, both with the 128-byte swizzle. Releases its dependents once its last stage's
// loads are issued, so the down projection preloads its weights while this kernel finishes.
extern "C" __global__ void __launch_bounds__(128, 1) shared_up_swiglu_quant_stream_sm100(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ up_scale,
    uint8_t* __restrict__ sh_codes,
    uint8_t* __restrict__ sh_scales,
    int32_t rows,
    int32_t inter,
    int32_t hidden,
    int32_t stages,
    float limit) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(up_scale);
  constexpr int32_t kBM = kStreamBM;
  constexpr int32_t kBK = kUpStreamBK;
  constexpr uint32_t kWBox = 32u * kBK;  // 32 weight rows of 128 bytes

  extern __shared__ __align__(1024) uint8_t smem_raw[];

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;  // 0..7
  const int32_t tid4 = lane & 3;       // 0..3

  const int32_t g_blk = static_cast<int32_t>(blockIdx.x);  // 0 .. inter/32 - 1
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t g_r0 = g_blk * 32;
  const int32_t inter_s = inter >> 5;
  const int32_t ks_w = hidden >> 5;
  const int32_t n_iters = hidden / kBK;
  const int32_t valid_rows = (rows - m_base < kBM) ? (rows - m_base) : kBM;

  // Ring stage `s`: weight rows `[64][128]` (gate 0..31, up 32..63), then activation rows
  // `[16][128]`; then the scales `[2][ks_w]` (gate, up) and `[16][ks_w]`, the SwiGLU tile and
  // one mbarrier per stage.
  uint8_t* const ring = smem_raw;
  uint8_t* const w_scales = ring + static_cast<uint32_t>(stages) * kUpStreamStage;
  uint8_t* const a_scales = w_scales + 2 * ks_w;
  float (*const hv)[32] = reinterpret_cast<float (*)[32]>(
      w_scales + align16(static_cast<uint32_t>((2 + kBM) * ks_w)));
  uint64_t* const full = reinterpret_cast<uint64_t*>(&hv[kBM][0]);

  if (tid == 0) {
    for (int32_t s = 0; s < stages; ++s) {
      mbar_init(smem_u32(&full[s]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  // Rows past `rows`: zero scale bytes (their TMA rows are zero and their outputs never stored).
  for (int32_t b = valid_rows * ks_w + tid; b < kBM * ks_w; b += 128) {
    a_scales[b] = 0u;
  }
  __syncthreads();

  const uint64_t a_policy = l2_evict_normal();
  const int32_t prefetch = (n_iters < stages) ? n_iters : stages;

  // The weight halves of the first `prefetch` stages and the weight scales, before the wait.
  // Each stage's barrier expects the whole stage, so it completes once the activation rows
  // issued after the wait have also landed.
  if (tid == 0) {
    for (int32_t s = 0; s < prefetch; ++s) {
      const uint32_t bar = smem_u32(&full[s]);
      const uint32_t dst = smem_u32(ring + static_cast<uint32_t>(s) * kUpStreamStage);
      mbar_expect_tx(bar, kUpStreamStage);
      tma_load_2d_hint(dst, &w_tmap, s * kBK, g_r0, bar, kL2EvictFirst);
      tma_load_2d_hint(dst + kWBox, &w_tmap, s * kBK, inter + g_r0, bar, kL2EvictFirst);
    }
  }
  stage_scale_bytes(w_scales, up_scale + static_cast<int64_t>(g_blk) * ks_w, ks_w, tid, 128);
  stage_scale_bytes(w_scales + ks_w, up_scale + static_cast<int64_t>(inter_s + g_blk) * ks_w,
                    ks_w, tid, 128);
  cp_async_commit();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (tid == 0) {
    for (int32_t s = 0; s < prefetch; ++s) {
      const uint32_t dst = smem_u32(ring + static_cast<uint32_t>(s) * kUpStreamStage);
      tma_load_2d_hint(dst + 2 * kWBox, &a_tmap, s * kBK, m_base, smem_u32(&full[s]), a_policy);
    }
  }
  stage_scale_bytes(a_scales, x_scales + static_cast<int64_t>(m_base) * ks_w, valid_rows * ks_w,
                    tid, 128);
  cp_async_commit();
  if (n_iters <= stages) {
    // Every load is in flight: let the down projection preload its weights.
    SHARED_PDL_RELEASE();
  }
  cp_async_wait<0>();
  __syncthreads();

  // Warp `w` multiplies gate channels `w * 8 .. w * 8 + 7` and the same up channels, as warp `w`
  // of `shared_up_swiglu_quant_impl<16>`.
  const int32_t a_row = lane & 15;
  const int32_t a_c_off = lane >> 4;        // 0 or 1
  const int32_t b_c_off = (lane >> 3) & 1;  // 0 or 1
  const int32_t bg_row = warp * 8 + (lane & 7);
  const int32_t bu_row = 32 + bg_row;
  float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int32_t iter = 0; iter < n_iters; ++iter) {
    const int32_t s = iter % stages;
    mbar_wait(smem_u32(&full[s]), static_cast<uint32_t>((iter / stages) & 1));
    const uint8_t* const w = ring + static_cast<uint32_t>(s) * kUpStreamStage;
    const uint8_t* const a = w + 2 * kWBox;

#pragma unroll
    for (int kl = 0; kl < 4; ++kl) {
      const int32_t c_base = kl * 2;
      const int32_t k32 = iter * (kBK / 32) + kl;
      const int32_t a_sc = (c_base + a_c_off) ^ (a_row & 7);
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, a + a_row * kBK + a_sc * 16);

      const float sa0 = ue8m0_to_f32(a_scales[group_id * ks_w + k32]);
      const float sa1 = ue8m0_to_f32(a_scales[(group_id + 8) * ks_w + k32]);
      const float swg = ue8m0_to_f32(w_scales[k32]);
      const float swu = ue8m0_to_f32(w_scales[ks_w + k32]);
      const float sg0 = sa0 * swg;
      const float sg1 = sa1 * swg;
      const float su0 = sa0 * swu;
      const float su1 = sa1 * swu;

      const int32_t bg_sc = (c_base + b_c_off) ^ (bg_row & 7);
      uint32_t bg0, bg1;
      ldmatrix_x2(bg0, bg1, w + bg_row * kBK + bg_sc * 16);
      float pg0, pg1, pg2, pg3;
      mma_m16n8k32_e4m3_zero_c(pg0, pg1, pg2, pg3, a0, a1, a2, a3, bg0, bg1);
      dg[0] = fmaf(pg0, sg0, dg[0]);
      dg[1] = fmaf(pg1, sg0, dg[1]);
      dg[2] = fmaf(pg2, sg1, dg[2]);
      dg[3] = fmaf(pg3, sg1, dg[3]);

      const int32_t bu_sc = (c_base + b_c_off) ^ (bu_row & 7);
      uint32_t bu0, bu1;
      ldmatrix_x2(bu0, bu1, w + bu_row * kBK + bu_sc * 16);
      float pu0, pu1, pu2, pu3;
      mma_m16n8k32_e4m3_zero_c(pu0, pu1, pu2, pu3, a0, a1, a2, a3, bu0, bu1);
      du[0] = fmaf(pu0, su0, du[0]);
      du[1] = fmaf(pu1, su0, du[1]);
      du[2] = fmaf(pu2, su1, du[2]);
      du[3] = fmaf(pu3, su1, du[3]);
    }

    // Every warp has read stage `s`: refill it with stage `iter + stages`.
    __syncthreads();
    if (iter + stages < n_iters) {
      if (tid == 0) {
        const int32_t k0 = (iter + stages) * kBK;
        const uint32_t bar = smem_u32(&full[s]);
        const uint32_t dst = smem_u32(w);
        mbar_expect_tx(bar, kUpStreamStage);
        tma_load_2d_hint(dst, &w_tmap, k0, g_r0, bar, kL2EvictFirst);
        tma_load_2d_hint(dst + kWBox, &w_tmap, k0, inter + g_r0, bar, kL2EvictFirst);
        tma_load_2d_hint(dst + 2 * kWBox, &a_tmap, k0, m_base, bar, a_policy);
      }
      if (iter + stages == n_iters - 1) {
        SHARED_PDL_RELEASE();
      }
    }
  }

  // Bounded SwiGLU of the `16 x 32` block, then per-32 E4M3 quantization: each warp quantizes
  // 4 rows of 32 contiguous channels (`shared_up_swiglu_quant_impl<16>`'s epilogue).
  {
    const int32_t r0 = group_id;
    const int32_t r1 = group_id + 8;
    const int32_t col = warp * 8 + tid4 * 2;
    hv[r0][col + 0] = bounded_swiglu_bf16(dg[0], du[0], limit);
    hv[r0][col + 1] = bounded_swiglu_bf16(dg[1], du[1], limit);
    hv[r1][col + 0] = bounded_swiglu_bf16(dg[2], du[2], limit);
    hv[r1][col + 1] = bounded_swiglu_bf16(dg[3], du[3], limit);
  }
  __syncthreads();

  const int32_t col_g = g_r0 + lane;
#pragma unroll
  for (int r = warp; r < kBM; r += 4) {
    const int32_t gm = m_base + r;
    if (gm < rows) {
      const float h = hv[r][lane];
      float am = fabsf(h);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
      }
      am = fmaxf(am, 1e-4f);
      const uint8_t eb = pow2_ceil_exp(am * (1.0f / 448.0f));
      const float inv = __uint_as_float(static_cast<uint32_t>(254u - eb) << 23);
      __nv_fp8_e4m3 f8(fmaxf(fminf(h * inv, 448.0f), -448.0f));
      sh_codes[static_cast<int64_t>(gm) * inter + col_g] = *reinterpret_cast<uint8_t*>(&f8);
      if (lane == 0) {
        sh_scales[static_cast<int64_t>(gm) * inter_s + g_blk] = eb;
      }
    }
  }

  SHARED_PDL_RELEASE();
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)x_scales;
  (void)up_scale;
  (void)sh_codes;
  (void)sh_scales;
  (void)rows;
  (void)inter;
  (void)hidden;
  (void)stages;
  (void)limit;
  __trap();
#endif
}

// Down projection: grid `(hidden / 256, ceil(rows / 16))`, 128 threads, dynamic shared memory
// `down_stream_smem(inter)`. `w_tmap` maps `down_weight` `[hidden, inter]` with box `{64, 256}`,
// `a_tmap` maps `sh_codes` `[rows, inter]` with box `{64, 16}`, both with the 64-byte swizzle.
// Warp `w` owns output columns `w * 64 .. w * 64 + 63` of the CTA's 256.
extern "C" __global__ void __launch_bounds__(128, 1) shared_down_f32_stream_sm100(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap a_tmap,
    const uint8_t* __restrict__ sh_scales,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ shared_out,
    int32_t rows,
    int32_t hidden,
    int32_t inter) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(down_scale);
  constexpr int32_t kBM = kStreamBM;
  constexpr int32_t kBN = kDownStreamBN;
  constexpr int32_t kBK = kDownStreamBK;
  constexpr uint32_t kWChunk = static_cast<uint32_t>(kBN * kBK);  // 16,384 B
  constexpr uint32_t kAChunk = static_cast<uint32_t>(kBM * kBK);  // 1,024 B
  constexpr int32_t kMmaN = kBN / 4 / 8;                           // 8 n8 tiles a warp

  extern __shared__ __align__(1024) uint8_t smem_raw[];

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t group_id = lane >> 2;
  const int32_t tid4 = lane & 3;

  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t ks_w = inter >> 5;
  const int32_t chunks = inter / kBK;
  const int32_t valid_rows = (rows - m_base < kBM) ? (rows - m_base) : kBM;

  // Weight chunks `[chunks][256][64]`, activation chunks `[chunks][16][64]`, weight scales
  // `[8][ks_w]` (rows `n_base / 32 ..`), activation scales `[16][ks_w]`, then two mbarriers
  // (weights, activations).
  uint8_t* const w_all = smem_raw;
  uint8_t* const a_all = w_all + static_cast<uint32_t>(chunks) * kWChunk;
  uint8_t* const w_scales = a_all + static_cast<uint32_t>(chunks) * kAChunk;
  uint8_t* const a_scales = w_scales + (kBN / 32) * ks_w;
  uint64_t* const bars = reinterpret_cast<uint64_t*>(
      w_scales + align16(static_cast<uint32_t>((kBN / 32 + kBM) * ks_w)));

  if (tid == 0) {
    mbar_init(smem_u32(&bars[0]), 1);
    mbar_init(smem_u32(&bars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  // Rows past `rows`: zero scale bytes (their TMA rows are zero and their outputs never stored).
  for (int32_t b = valid_rows * ks_w + tid; b < kBM * ks_w; b += 128) {
    a_scales[b] = 0u;
  }
  __syncthreads();

  // The whole weight slice and its scales, before the wait.
  if (tid == 0) {
    const uint32_t bar = smem_u32(&bars[0]);
    mbar_expect_tx(bar, static_cast<uint32_t>(chunks) * kWChunk);
    for (int32_t c = 0; c < chunks; ++c) {
      tma_load_2d_hint(smem_u32(w_all + static_cast<uint32_t>(c) * kWChunk), &w_tmap, c * kBK,
                       n_base, bar, kL2EvictFirst);
    }
  }
  stage_scale_bytes(w_scales, down_scale + static_cast<int64_t>(n_base / 32) * ks_w,
                    (kBN / 32) * ks_w, tid, 128);
  cp_async_commit();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  SHARED_PDL_WAIT();

  if (tid == 0) {
    const uint32_t bar = smem_u32(&bars[1]);
    const uint64_t a_policy = l2_evict_normal();
    mbar_expect_tx(bar, static_cast<uint32_t>(chunks) * kAChunk);
    for (int32_t c = 0; c < chunks; ++c) {
      tma_load_2d_hint(smem_u32(a_all + static_cast<uint32_t>(c) * kAChunk), &a_tmap, c * kBK,
                       m_base, bar, a_policy);
    }
  }
  stage_scale_bytes(a_scales, sh_scales + static_cast<int64_t>(m_base) * ks_w, valid_rows * ks_w,
                    tid, 128);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  mbar_wait(smem_u32(&bars[0]), 0u);
  mbar_wait(smem_u32(&bars[1]), 0u);

  float d[kMmaN][4];
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    d[ni][0] = 0.0f;
    d[ni][1] = 0.0f;
    d[ni][2] = 0.0f;
    d[ni][3] = 0.0f;
  }

  const int32_t warp_n0 = warp * (kMmaN * 8);
  const int32_t a_row = lane & 15;
  const int32_t a_c_off = lane >> 4;        // 0 or 1
  const int32_t b_c_off = (lane >> 3) & 1;  // 0 or 1

  // K in `shared_down_f32_impl<16>`'s order: 32-element group `k32` is half `k32 & 1` of the
  // 64-byte chunk `k32 >> 1`.
  for (int32_t k32 = 0; k32 < ks_w; ++k32) {
    const int32_t c_base = (k32 & 1) * 2;
    const uint8_t* const a = a_all + static_cast<uint32_t>(k32 >> 1) * kAChunk;
    const uint8_t* const w = w_all + static_cast<uint32_t>(k32 >> 1) * kWChunk;

    const int32_t a_sc = (c_base + a_c_off) ^ ((a_row >> 1) & 3);
    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, a + a_row * kBK + a_sc * 16);
    const float sa0 = ue8m0_to_f32(a_scales[group_id * ks_w + k32]);
    const float sa1 = ue8m0_to_f32(a_scales[(group_id + 8) * ks_w + k32]);

#pragma unroll
    for (int ni = 0; ni < kMmaN; ni += 2) {
      // Tiles `ni` and `ni + 1` lie in one 32-column weight scale group.
      const float sw = ue8m0_to_f32(w_scales[((warp_n0 + ni * 8) >> 5) * ks_w + k32]);
      const float s0 = sa0 * sw;
      const float s1 = sa1 * sw;

      const int32_t b_row = warp_n0 + (ni + (lane >> 4)) * 8 + (lane & 7);
      const int32_t b_sc = (c_base + b_c_off) ^ ((b_row >> 1) & 3);
      uint32_t b00, b01, b10, b11;
      ldmatrix_x4(b00, b01, b10, b11, w + b_row * kBK + b_sc * 16);

      float p0, p1, p2, p3;
      mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, b00, b01);
      d[ni + 0][0] = fmaf(p0, s0, d[ni + 0][0]);
      d[ni + 0][1] = fmaf(p1, s0, d[ni + 0][1]);
      d[ni + 0][2] = fmaf(p2, s1, d[ni + 0][2]);
      d[ni + 0][3] = fmaf(p3, s1, d[ni + 0][3]);

      mma_m16n8k32_e4m3_zero_c(p0, p1, p2, p3, a0, a1, a2, a3, b10, b11);
      d[ni + 1][0] = fmaf(p0, s0, d[ni + 1][0]);
      d[ni + 1][1] = fmaf(p1, s0, d[ni + 1][1]);
      d[ni + 1][2] = fmaf(p2, s1, d[ni + 1][2]);
      d[ni + 1][3] = fmaf(p3, s1, d[ni + 1][3]);
    }
  }

  // Direct FP32 `float2` stores into `shared_out`.
  const int32_t r0 = m_base + group_id;
  const int32_t r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    const int32_t col = n_base + warp_n0 + ni * 8 + tid4 * 2;
    if (r0 < rows) {
      *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(r0) * hidden + col]) =
          make_float2(d[ni][0], d[ni][1]);
    }
    if (r1 < rows) {
      *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(r1) * hidden + col]) =
          make_float2(d[ni][2], d[ni][3]);
    }
  }

  SHARED_PDL_RELEASE();
#else
  (void)w_tmap;
  (void)a_tmap;
  (void)sh_scales;
  (void)down_scale;
  (void)shared_out;
  (void)rows;
  (void)hidden;
  (void)inter;
  __trap();
#endif
}

// Configure all SMEM-using started kernels to the `228 KiB` MaxShared carveout (and dynamic SMEM
// limit `kTcgen05SmemBytes` for the `tcgen05` kernels) once per device.
// Without this, static-SMEM (`<= 32 KiB`) kernels default to a `32 KiB` SMEM / `196 KiB` L1
// carveout that hardware cannot co-schedule with `75..89 KiB` `ExpertUp` or `82 KiB` `Router`
// CTAs on the same SM without draining the SM first.
// The plan entry configures them before any capture of a launch; a launch no plan preceded
// configures them itself, possibly while a capture is open, under `cudaStreamCaptureModeRelaxed`.
cudaError_t ensure_max_shared_carveout(int device) {
  static std::atomic<uint32_t> configured_mask{0u};
  static std::mutex carveout_mu;
  const bool trackable = (device >= 0 && device < 32);
  const uint32_t bit = trackable ? (1u << static_cast<unsigned>(device)) : 0u;
  if (trackable && (configured_mask.load(std::memory_order_acquire) & bit) != 0u) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> lock(carveout_mu);
  if (trackable && (configured_mask.load(std::memory_order_relaxed) & bit) != 0u) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
  const void* const kernels[7] = {
      reinterpret_cast<const void*>(shared_up_swiglu_quant_m16_sm100),
      reinterpret_cast<const void*>(shared_down_f32_m16_sm100),
      reinterpret_cast<const void*>(shared_down_f32_m32_sm100),
      reinterpret_cast<const void*>(shared_up_swiglu_quant_tcgen05_m64_sm100),
      reinterpret_cast<const void*>(shared_down_f32_tcgen05_m64_sm100),
      reinterpret_cast<const void*>(shared_up_swiglu_quant_stream_sm100),
      reinterpret_cast<const void*>(shared_down_f32_stream_sm100),
  };
  // The streamed kernels size their dynamic shared memory up to the device's opt-in limit.
  const int optin = device_smem_optin(device);
  cudaError_t err = (optin > 0) ? cudaSuccess : cudaErrorInvalidValue;
  for (int i = 0; err == cudaSuccess && i < 7; ++i) {
    err = cudaFuncSetAttribute(
        kernels[i],
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      break;
    }
    if (i >= 3) {
      err = cudaFuncSetAttribute(
          kernels[i],
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          i >= 5 ? optin : static_cast<int>(kTcgen05SmemBytes));
      if (err != cudaSuccess) {
        break;
      }
    }
  }
  if (swapped) {
    cudaStreamCaptureMode restore_mode = prev_mode;
    (void)cudaThreadExchangeStreamCaptureMode(&restore_mode);
  }
  if (err != cudaSuccess) {
    return err;
  }
  if (trackable) {
    configured_mask.fetch_or(bit, std::memory_order_release);
  }
  return cudaSuccess;
}

// Choose the smallest `gy` in `1 .. min(n_m, max(1, cta_budget / gx))` that achieves the minimum
// per-CTA M-tile ceiling `ceil(n_m / max_y)` while strictly obeying `gx * gy <= cta_budget`.
int32_t choose_m_groups(int32_t gx, int32_t n_m, int32_t cta_budget) {
  const int32_t max_y = (cta_budget / gx > 1) ? (cta_budget / gx) : 1;
  const int32_t max_y_clamped = (n_m < max_y) ? n_m : max_y;
  const int32_t tiles_per_y = (n_m + max_y_clamped - 1) / max_y_clamped;
  return (n_m + tiles_per_y - 1) / tiles_per_y;
}

cudaError_t launch_shared_down_tcgen05(
    const hlse_shared_overlap_call* call, cudaStream_t stream, int32_t sms) {
  const auto* dn_w = static_cast<const uint8_t*>(call->down_weight);
  const auto* dn_s = static_cast<const uint8_t*>(call->down_scale);
  const auto* sh_codes = static_cast<const uint8_t*>(call->sh_codes);
  const auto* sh_scales = static_cast<const uint8_t*>(call->sh_scales);
  float* shared_out = call->shared_out;
  const int32_t rows = static_cast<int32_t>(call->tokens);
  const int32_t hidden = static_cast<int32_t>(call->hidden);
  const int32_t inter = static_cast<int32_t>(call->inter);

  CUtensorMap dn_w_tmap{};
  CUtensorMap sh_a_tmap{};
  if (!encode_tmap_u8_2d(&dn_w_tmap, dn_w, static_cast<uint64_t>(inter),
                         static_cast<uint64_t>(hidden), static_cast<uint64_t>(inter),
                         128u, 128u) ||
      !encode_tmap_u8_2d(&sh_a_tmap, sh_codes, static_cast<uint64_t>(inter),
                         static_cast<uint64_t>(rows), static_cast<uint64_t>(inter),
                         128u, 64u)) {
    return cudaErrorInvalidValue;
  }

  const int32_t cta_budget = (kTcgen05CtaBudget < sms) ? kTcgen05CtaBudget : sms;
  const int32_t n_m = (rows + kTcgen05BM - 1) / kTcgen05BM;
  const int32_t n_dn = hidden / 128;
  const int32_t g_dn_x = (n_dn < cta_budget) ? n_dn : cta_budget;
  const int32_t g_dn_y = choose_m_groups(g_dn_x, n_m, cta_budget);
  return launch_pdl(shared_down_f32_tcgen05_m64_sm100,
                    dim3(static_cast<unsigned>(g_dn_x), static_cast<unsigned>(g_dn_y), 1),
                    224, kTcgen05SmemBytes, stream,
                    dn_w_tmap, sh_a_tmap, sh_scales, dn_s, shared_out,
                    rows, hidden, inter);
}

// The up projection's ring stages that fit `optin` bytes of shared memory beside its tail, at
// most one per K stage; 0 when not even one fits.
int32_t up_stream_stages(int32_t hidden, int32_t optin) {
  const int32_t n_iters = hidden / kUpStreamBK;
  int32_t stages = n_iters;
  while (stages > 0 &&
         static_cast<int64_t>(stages) * kUpStreamStage + up_stream_tail(hidden, stages) >
             static_cast<int64_t>(optin)) {
    --stages;
  }
  return stages;
}

// Whether the streamed shared expert (section 4) serves `rows` on a device with `optin` bytes of
// opt-in shared memory per CTA: up to `kStreamRows` rows, `hidden` a multiple of the down
// projection's 256-column CTA, and both kernels' shared memory within `optin`.
bool shared_stream_serves(int32_t rows, int32_t hidden, int32_t inter, int32_t optin) {
  return rows <= kStreamRows && hidden % kDownStreamBN == 0 && inter % kDownStreamBK == 0 &&
         up_stream_stages(hidden, optin) > 0 &&
         static_cast<int64_t>(down_stream_smem(inter)) <= static_cast<int64_t>(optin);
}

// The streamed shared expert (section 4): the TMA-fed up projection, then the down projection
// that preloads its weight slice before its dependency wait.
cudaError_t launch_shared_stream(
    const hlse_shared_overlap_call* call, cudaStream_t stream, int32_t optin) {
  const auto* up_w = static_cast<const uint8_t*>(call->up_weight);
  const auto* up_s = static_cast<const uint8_t*>(call->up_scale);
  const auto* dn_w = static_cast<const uint8_t*>(call->down_weight);
  const auto* dn_s = static_cast<const uint8_t*>(call->down_scale);
  const auto* x_codes = static_cast<const uint8_t*>(call->x_codes);
  const auto* x_scales = static_cast<const uint8_t*>(call->x_scales);
  auto* sh_codes = static_cast<uint8_t*>(call->sh_codes);
  auto* sh_scales = static_cast<uint8_t*>(call->sh_scales);
  const int32_t rows = static_cast<int32_t>(call->tokens);
  const int32_t hidden = static_cast<int32_t>(call->hidden);
  const int32_t inter = static_cast<int32_t>(call->inter);

  CUtensorMap up_w_tmap{};
  CUtensorMap x_a_tmap{};
  CUtensorMap dn_w_tmap{};
  CUtensorMap sh_a_tmap{};
  if (!encode_tmap_u8_2d(&up_w_tmap, up_w, static_cast<uint64_t>(hidden),
                         static_cast<uint64_t>(2 * inter), static_cast<uint64_t>(hidden),
                         static_cast<uint32_t>(kUpStreamBK), 32u) ||
      !encode_tmap_u8_2d(&x_a_tmap, x_codes, static_cast<uint64_t>(hidden),
                         static_cast<uint64_t>(rows), static_cast<uint64_t>(hidden),
                         static_cast<uint32_t>(kUpStreamBK), static_cast<uint32_t>(kStreamBM)) ||
      !encode_tmap_u8_2d(&dn_w_tmap, dn_w, static_cast<uint64_t>(inter),
                         static_cast<uint64_t>(hidden), static_cast<uint64_t>(inter),
                         static_cast<uint32_t>(kDownStreamBK),
                         static_cast<uint32_t>(kDownStreamBN), CU_TENSOR_MAP_SWIZZLE_64B) ||
      !encode_tmap_u8_2d(&sh_a_tmap, sh_codes, static_cast<uint64_t>(inter),
                         static_cast<uint64_t>(rows), static_cast<uint64_t>(inter),
                         static_cast<uint32_t>(kDownStreamBK), static_cast<uint32_t>(kStreamBM),
                         CU_TENSOR_MAP_SWIZZLE_64B)) {
    return cudaErrorInvalidValue;
  }

  const int32_t tiles = (rows + kStreamBM - 1) / kStreamBM;
  const int32_t stages = up_stream_stages(hidden, optin);
  const size_t up_smem =
      static_cast<size_t>(stages) * kUpStreamStage + up_stream_tail(hidden, stages);
  cudaError_t status = launch_pdl(
      shared_up_swiglu_quant_stream_sm100,
      dim3(static_cast<unsigned>(inter / 32), static_cast<unsigned>(tiles), 1), 128, up_smem,
      stream, up_w_tmap, x_a_tmap, x_scales, up_s, sh_codes, sh_scales, rows, inter, hidden,
      stages, call->limit);
  if (status != cudaSuccess) {
    return status;
  }
  return launch_pdl(
      shared_down_f32_stream_sm100,
      dim3(static_cast<unsigned>(hidden / kDownStreamBN), static_cast<unsigned>(tiles), 1), 128,
      static_cast<size_t>(down_stream_smem(inter)), stream, dn_w_tmap, sh_a_tmap,
      static_cast<const uint8_t*>(sh_scales), dn_s, call->shared_out, rows, hidden, inter);
}

cudaError_t launch_shared_mlp(
    const hlse_shared_overlap_call* call, cudaStream_t stream, int32_t sms, int32_t optin) {
  const auto* x_codes = static_cast<const uint8_t*>(call->x_codes);
  const auto* x_scales = static_cast<const uint8_t*>(call->x_scales);
  const auto* up_w = static_cast<const uint8_t*>(call->up_weight);
  const auto* up_s = static_cast<const uint8_t*>(call->up_scale);
  const auto* dn_w = static_cast<const uint8_t*>(call->down_weight);
  const auto* dn_s = static_cast<const uint8_t*>(call->down_scale);
  auto* sh_codes = static_cast<uint8_t*>(call->sh_codes);
  auto* sh_scales = static_cast<uint8_t*>(call->sh_scales);
  float* shared_out = call->shared_out;
  const int32_t rows = static_cast<int32_t>(call->tokens);
  const int32_t hidden = static_cast<int32_t>(call->hidden);
  const int32_t inter = static_cast<int32_t>(call->inter);

  if (shared_stream_serves(rows, hidden, inter, optin)) {
    return launch_shared_stream(call, stream, optin);
  }

  cudaError_t status;
  if (rows <= 64) {
    const dim3 grid(static_cast<unsigned>(inter / 32), static_cast<unsigned>((rows + 15) / 16), 1);
    status = launch_pdl(shared_up_swiglu_quant_m16_sm100, grid, 128, 0, stream,
                        x_codes, x_scales, up_w, up_s, sh_codes, sh_scales,
                        rows, inter, hidden, call->limit);
    if (status != cudaSuccess) {
      return status;
    }
    const auto* sh_codes_ro = static_cast<const uint8_t*>(sh_codes);
    const auto* sh_scales_ro = static_cast<const uint8_t*>(sh_scales);
    if (rows <= 32) {
      const dim3 dn_grid(static_cast<unsigned>(hidden / 64), static_cast<unsigned>((rows + 15) / 16), 1);
      return launch_pdl(shared_down_f32_m16_sm100, dn_grid, 128, 0, stream,
                        sh_codes_ro, sh_scales_ro, dn_w, dn_s, shared_out, rows, hidden, inter);
    }
    const dim3 dn_grid(static_cast<unsigned>(hidden / 64), static_cast<unsigned>((rows + 31) / 32), 1);
    return launch_pdl(shared_down_f32_m32_sm100, dn_grid, 128, 0, stream,
                      sh_codes_ro, sh_scales_ro, dn_w, dn_s, shared_out, rows, hidden, inter);
  }

  // BS=32 (`65 <= rows <= 128`): few-SM (`<= 20` CTAs) `128`-col `tcgen05` `SharedUp` (`18` CTAs
  // = `9x2`, `1` M-tile/CTA) + `SharedDown` (`20` CTAs = `20x1`, `2` n_tiles x `2` M-tiles/CTA),
  // paired with `3 * sms - 20 = 424` packed `ExpertUp` CTAs (2 stages at 3 CTAs/SM) on 148-SM
  // GB200.
  CUtensorMap up_w_tmap{};
  CUtensorMap x_a_tmap{};
  if (!encode_tmap_u8_2d(&up_w_tmap, up_w, static_cast<uint64_t>(hidden),
                         static_cast<uint64_t>(2 * inter), static_cast<uint64_t>(hidden),
                         128u, 64u) ||
      !encode_tmap_u8_2d(&x_a_tmap, x_codes, static_cast<uint64_t>(hidden),
                         static_cast<uint64_t>(rows), static_cast<uint64_t>(hidden),
                         128u, 64u)) {
    return cudaErrorInvalidValue;
  }

  const int32_t cta_budget = (kTcgen05CtaBudget < sms) ? kTcgen05CtaBudget : sms;
  const int32_t n_m = (rows + kTcgen05BM - 1) / kTcgen05BM;
  const int32_t n_up = inter / 64;
  const int32_t g_up_x = (n_up < cta_budget) ? n_up : cta_budget;
  const int32_t g_up_y = choose_m_groups(g_up_x, n_m, cta_budget);
  status = launch_pdl(shared_up_swiglu_quant_tcgen05_m64_sm100,
                      dim3(static_cast<unsigned>(g_up_x), static_cast<unsigned>(g_up_y), 1),
                      224, kTcgen05SmemBytes, stream,
                      up_w_tmap, x_a_tmap, x_scales, up_s, sh_codes, sh_scales,
                      rows, inter, hidden, call->limit);
  if (status != cudaSuccess) {
    return status;
  }

  return launch_shared_down_tcgen05(call, stream, sms);
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_shared_overlap_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  if (call->tokens <= 0) {
    return 0;
  }
  if ((call->hidden % 128) != 0 || call->hidden <= 0 ||
      (call->top != 3 && call->top != 6)) {
    return fail(call->error, sizeof(call->error),
                "shared_overlap_sm100 hidden or top outside supported bounds");
  }

  // The forward's stream for the combine (phase 2), the forward's branch stream for a started
  // phase 0 or 3.
  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return fail(call->error, sizeof(call->error), "shared_overlap_sm100 cannot read CUDA device");
  }

  if (call->phase == 0) {
    if (call->inter <= 0 || (call->inter % 64) != 0 ||
        call->x_codes == nullptr || call->x_scales == nullptr ||
        call->up_weight == nullptr || call->up_scale == nullptr ||
        call->down_weight == nullptr || call->down_scale == nullptr ||
        call->sh_codes == nullptr || call->sh_scales == nullptr ||
        call->shared_out == nullptr ||
        ((reinterpret_cast<uintptr_t>(call->x_codes) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->up_weight) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->down_weight) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->sh_codes) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->shared_out) & 15u) != 0u) ||
        (((reinterpret_cast<uintptr_t>(call->x_scales) |
           reinterpret_cast<uintptr_t>(call->up_scale) |
           reinterpret_cast<uintptr_t>(call->down_scale) |
           reinterpret_cast<uintptr_t>(call->sh_scales)) &
          3u) != 0u)) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 phase=0 inter or pointer alignment invalid");
    }
    const cudaError_t carve_err = ensure_max_shared_carveout(device);
    if (carve_err != cudaSuccess) {
      return fail(call->error, sizeof(call->error), cudaGetErrorString(carve_err));
    }
    const int sms = device_sms(device);
    if (sms <= 0) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 cannot read the device's multiprocessor count");
    }
    const int optin = device_smem_optin(device);
    if (optin <= 0) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 cannot read the device's opt-in shared memory");
    }
    const cudaError_t status = launch_shared_mlp(call, stream, sms, optin);
    if (status != cudaSuccess) {
      return fail(call->error, sizeof(call->error), cudaGetErrorString(status));
    }
    return 0;
  }

  if (call->phase == 2) {
    if (((reinterpret_cast<uintptr_t>(call->products) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->shared_out) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->out) & 15u) != 0u)) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 phase=2 pointer alignment invalid");
    }
    const int32_t tokens = static_cast<int32_t>(call->tokens);
    const int32_t hidden = static_cast<int32_t>(call->hidden);
    const int32_t n_u4 = hidden >> 3;
    const dim3 grid(static_cast<unsigned>((n_u4 + 63) / 64), static_cast<unsigned>(tokens), 1);
    auto fn = (call->top == 6) ? shared_combine_t6_bf16_sm100 : shared_combine_t3_bf16_sm100;
    const cudaError_t status = launch_pdl(
        fn, grid, 64, 0, stream,
        static_cast<const __nv_bfloat16*>(call->products),
        static_cast<const float*>(call->shared_out),
        static_cast<__nv_bfloat16*>(call->out),
        tokens, hidden);
    return status == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }

  if (call->phase == 3) {
    if (call->inter <= 0 || (call->inter % 64) != 0 ||
        call->down_weight == nullptr || call->down_scale == nullptr ||
        call->sh_codes == nullptr || call->sh_scales == nullptr ||
        call->shared_out == nullptr ||
        ((reinterpret_cast<uintptr_t>(call->down_weight) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->sh_codes) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(call->shared_out) & 15u) != 0u) ||
        (((reinterpret_cast<uintptr_t>(call->down_scale) |
           reinterpret_cast<uintptr_t>(call->sh_scales)) &
          3u) != 0u)) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 phase=3 inter or pointer alignment invalid");
    }
    const cudaError_t carve_err = ensure_max_shared_carveout(device);
    if (carve_err != cudaSuccess) {
      return fail(call->error, sizeof(call->error), cudaGetErrorString(carve_err));
    }
    const int sms = device_sms(device);
    if (sms <= 0) {
      return fail(call->error, sizeof(call->error),
                  "shared_overlap_sm100 cannot read the device's multiprocessor count");
    }
    const cudaError_t status = launch_shared_down_tcgen05(call, stream, sms);
    if (status != cudaSuccess) {
      return fail(call->error, sizeof(call->error), cudaGetErrorString(status));
    }
    return 0;
  }

  return fail(call->error, sizeof(call->error), "shared_overlap_sm100 takes phase 0, 2 or 3");
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. For the shared expert's phases (0 and 3)
/// it configures the kernels' carveout and dynamic shared memory (`ensure_max_shared_carveout`)
/// and reads the device's multiprocessor count and opt-in shared memory into their per-device
/// caches; the combine (phase 2) does no host work. It runs nothing on the device
/// (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(
    const hlse_shared_overlap_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_shared_overlap_call*>(call);
  reported->error[0] = '\0';
  if (call->tokens <= 0 || (call->phase != 0 && call->phase != 3)) {
    return 0;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return fail(reported->error, sizeof(reported->error),
                "shared_overlap_sm100 cannot read CUDA device");
  }
  const cudaError_t carve_err = ensure_max_shared_carveout(device);
  if (carve_err != cudaSuccess) {
    return fail(reported->error, sizeof(reported->error), cudaGetErrorString(carve_err));
  }
  if (device_sms(device) <= 0 || device_smem_optin(device) <= 0) {
    return fail(reported->error, sizeof(reported->error),
                "shared_overlap_sm100 cannot read the device's multiprocessor count or opt-in "
                "shared memory");
  }
  return 0;
}
