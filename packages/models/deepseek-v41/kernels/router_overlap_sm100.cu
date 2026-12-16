// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a PDL MoE router:
// - Main-stream 2D-TMA `tcgen05.mma.cta_group::1.kind::f16` (`M=128 W x N=32 X x K=64`,
//   100% active TMEM lanes, half X L2 traffic, 3-stage `61.7 KiB` dyn SMEM / `32` TMEM cols ->
//   `3 CTAs/SM`) split-K BF16->FP32 `gate` for `65 <= M <= 256` (`phase = 4`, followed by the
//   started `route_align_sk` of `phase = 5`, or `phase = 2` same-stream PDL while the non-TMEM
//   shared expert runs started beside the forward);
// - Zero-TMEM single-launch deterministic `gate+route+align` (`M <= 8`) and lightweight
//   non-TMEM split-K MMA (`9 <= M <= 64`, `phase = 2` alongside the started shared expert);
// - Zero-TMEM 1-launch split-K-reducing `route_align_sk` (`22.0 KiB` SMEM)
//   overlapped concurrently with TMEM `SharedUpSwigluQuant` (`phase = 3` / `phase = 5`);
// - Non-TMEM fallback `gate` GEMV/MMA (`phase = 0` or scratch-free fallback).
//
// Invariants:
// - ZERO TMEM (`tcgen05`) usage beside the forward: `router_gate_tcgen05_w128x32_sk_f32`
//   ONLY launches on the forward's stream (`phase = 4` strictly sequential before
//   `SharedUpSwigluQuant`, or `phase = 2` concurrent with the non-TMEM shared expert), preventing
//   any concurrent-TMEM deadlock across streams.
// - Every phase launches on the stream it is given. Phases 0, 3 and 5 are started beside the
//   forward (`hlse::compute::start`): the base issues them on the forward's branch stream,
//   after everything the forward issued so far, and the forward waits for them
//   (`Started::wait`) before it reads `routes` and `aligned`. The module keeps no stream or
//   event.
// - Exact numerics:
//     logits[t, e] = sum_k float(x[t, k]) * float(weight[e, k])        (FP32)
//     score[t, e]  = sqrt(softplus(logits[t, e]))                      (linear > 20)
//     ids[t, 0..T] = top-T of (score + bias), lowest-index tie-break
//     w[t, s]      = score[t, ids[t, s]] / (sum_r score[t, ids[t, r]] + 1e-20) * scale
//   and exact `Grouping` layout matching `align_sm100` in `moe_sm100.cu`, with
//   strictly deterministic ascending route order per expert via `__popc` bitmasks.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include "device_state.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

#include "routed_route.cuh"

// Call ABI matching `router_overlap_build.py` `metadata.json`.
typedef struct hlse_router_overlap_call {
  const void* x;          // *bf16  [tokens, hidden]
  const void* weight;     // *bf16  [experts, hidden]
  const void* bias;       // *fp32  [experts]
  float* logits;          // *fp32  [tokens, experts]
  int32_t* routes;        // *i32   [tokens, 2 * top]
  int32_t* aligned;       // *i32   [held + capacity + block_count]
  float* partials;        // *fp32  [kMaxPartialFloats] split-K partials, the caller's scratch
  uint32_t* counters;     // *u32   [kCounters] CTA arrival counters, the caller's scratch
  int64_t tokens;         // i64
  int64_t hidden;         // i64
  int64_t experts;        // i64
  int64_t top;            // i64
  int64_t first;          // i64
  int64_t held;           // i64
  int64_t capacity;       // i64
  int64_t block_count;    // i64
  int64_t block_m;        // i64
  int64_t phase;              // i64 (0=started full, 2=sync, 3=started route, 4=tcgen05 gate, 5=started gate reduce, 6=sync without align, 8=ids+weights, 9=mega stage into sym_unicast)
  void* sym_unicast;          // *u8  MegaMoE symmetric unicast region (phase=9)
  const uint32_t* live_ptr;   // *u32 optional [1] live token count (phase=9)
  int64_t topk_idx_bytes;     // i64  byte offset into sym_unicast for i64 topk_idx (phase=9)
  int64_t topk_weights_bytes; // i64  byte offset into sym_unicast for f32 topk_weights (phase=9)
  const uint32_t* slots_ptr;  // *u32 optional [experts] logical -> physical slot map (phase=8,9)
  int64_t* load_ptr;          // *i64 optional [experts] live logical expert load counters
  float scale;                // fp32
  char error[512];
} hlse_router_overlap_call;

static_assert(offsetof(hlse_router_overlap_call, scale) == 192,
              "scale offset must match router_overlap_build.py");
static_assert(offsetof(hlse_router_overlap_call, error) == 196,
              "error offset must match router_overlap_build.py");
static_assert(sizeof(hlse_router_overlap_call) == 712,
              "call struct size must match router_overlap_build.py");

namespace {

// ============================================================================
// Blackwell PDL helpers and the split-K scratch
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
#define ROUTER_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define ROUTER_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define ROUTER_PDL_WAIT()
#define ROUTER_PDL_RELEASE()
#endif

constexpr size_t kMaxPartialFloats = 1048576;  // 4.0 MiB L2-resident split-K partial scratch.
constexpr size_t kCounters = 64;               // The counters' words (256 B).
constexpr int kMaxAlignWords = 10;             // Covers up to 320 tokens (`10 * 32`, c80 x 4).
constexpr int32_t kMaxAlignTokens = kMaxAlignWords * 32;

// The split-K scratch of one launch: the launching forward's memory (the call's `partials` and
// `counters`), so two forwards computing at once (a paired forward) never share partials or
// arrival counters. The split-K gate kernels zero all `kCounters` words
// on CTA `(0,0,0)` right after `griddepcontrol.wait` (keeping the Blackwell PDL chain unbroken
// and also providing `counters[32]` pre-zeroed for downstream dynamic `ExpertUp`); paths that do
// not run a split-K gate (`phase == 3`, 1-kernel `m <= 8`, fallback `launch_gate`) zero them with
// `cudaMemsetAsync` on the launch's stream before their kernel.
struct RouterDeviceScratch {
  float* partials = nullptr;     // [kMaxPartialFloats] FP32 split-K partials
  uint32_t* done_cnt = nullptr;  // [kCounters] U32 CTA arrival counters
};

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

template <typename... Args>
cudaError_t launch_pdl_cluster_smem(void (*kernel)(Args...),
                                    dim3 grid,
                                    int threads,
                                    int cluster,
                                    size_t dynamic_smem,
                                    cudaStream_t stream,
                                    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = dynamic_smem;
  config.stream = stream;
  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  int num_attrs = 1;
  if (cluster > 1) {
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = static_cast<unsigned>(cluster);
    attrs[1].val.clusterDim.y = 1;
    attrs[1].val.clusterDim.z = 1;
    num_attrs = 2;
  }
  config.attrs = attrs;
  config.numAttrs = num_attrs;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename... Args>
cudaError_t launch_pdl_cluster(void (*kernel)(Args...),
                               dim3 grid,
                               int threads,
                               int cluster,
                               cudaStream_t stream,
                               Args... args) {
  return launch_pdl_cluster_smem(kernel, grid, threads, cluster, 0, stream, args...);
}

// ============================================================================
// Low-level PTX primitives (non-TMEM: cp.async, ldmatrix, mma.sync.m16n8k16)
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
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
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Static immutable weight load (read-only cache `__ldg`, safe to preload before `ACQBULK`).
__device__ __forceinline__ uint4 load_weight_bf16x8(const __nv_bfloat16* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

// Coherent upstream-dependent loads: non-`.CONSTANT` global loads without `"memory"` clobber
// so `ptxas` batches all loads in flight while `asm volatile` still cannot hoist past `ACQBULK`.
__device__ __forceinline__ uint4 load_input_bf16x8(const __nv_bfloat16* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float load_coherent_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t load_coherent_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

// GPU-scope L2-coherent loads/stores/atomics for cross-CTA split-K handoff and self-resetting
// CTA arrival counters (bypassing stale SM L1 lines across layers without `.CONSTANT`).
__device__ __forceinline__ void st_relaxed_gpu_f2(float* ptr, float x, float y) {
  asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1, %2};"
               :
               : "l"(ptr), "f"(x), "f"(y)
               : "memory");
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void st_relaxed_gpu_f4(
    float* ptr, float x, float y, float z, float w) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(x), "f"(y), "f"(z), "f"(w)
               : "memory");
}
#endif

__device__ __forceinline__ float4 ld_relaxed_gpu_f4(const float* ptr) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_relaxed_gpu_f32(const float* ptr) {
  float v;
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_i32(int32_t* ptr, int32_t v) {
  asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ int32_t ld_relaxed_gpu_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_relaxed_gpu_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_relaxed_gpu_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_i4(void* ptr, int4 v) {
  asm volatile("st.relaxed.gpu.global.v4.s32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint32_t router_redux_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t r;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
  return r;
#else
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
  }
  return v;
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add_u32(uint32_t* ptr, uint32_t val) {
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(ptr), "r"(val)
               : "memory");
  return prev;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// Monotonic IEEE FP32 -> uint32 order key with `-0.0f` normalized to `+0.0f`, packed with
// `(511 - expert)` in the low 10 bits so a single branchless `u64_max` implements exact
// descending `(score + bias)` ordering with lowest-index tie-break (`0ULL` is the empty sentinel).
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
  const uint32_t u = __float_as_uint(f + 0.0f);
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// Non-zero monotonic IEEE FP32 -> uint32 order key (`0u` reserved strictly as empty sentinel).
__device__ __forceinline__ uint32_t f32_to_ordered_u32_nz(float f) {
  const uint32_t u = f32_to_ordered_u32(f);
  return u ? u : 1u;
}

__device__ __forceinline__ uint64_t pack_route_key(float biased, int32_t expert) {
  return (static_cast<uint64_t>(f32_to_ordered_u32(biased)) << 10) |
         static_cast<uint64_t>(511 - expert);
}

__device__ __forceinline__ uint64_t u64_max(uint64_t a, uint64_t b) {
  return (a > b) ? a : b;
}

// Branchless hardware-SFU `sqrt(softplus(x))` matching Triton `route`: linear above 20.0,
// exact 2nd-order Taylor `ex - 0.5*ex^2` below -7.0 (avoiding `lg2.approx` cancellation near
// 1.0f), and hardware `sqrt.approx.ftz.f32`. 0 CALLs, 0 branches, < 4e-6 max error everywhere.
__device__ __forceinline__ float router_softplus_sqrt(float lg) {
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kLn2 = 0.69314718055994530942f;
  const float clamped = fminf(lg, 20.0f);
  float ex;
  float lg2;
  float sc;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(clamped * kLog2E));
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg2) : "f"(1.0f + ex));
  const float sp_small = fmaf(-0.5f * ex, ex, ex);
  const float sp = (lg > 20.0f) ? lg : ((lg < -7.0f) ? sp_small : (lg2 * kLn2));
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(sc) : "f"(fmaxf(sp, 0.0f)));
  return sc;
}

__device__ __forceinline__ void decode_bf16x8(uint4 packed, float out[8]) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
  out[4] = f2.x;
  out[5] = f2.y;
  out[6] = f3.x;
  out[7] = f3.y;
}

__device__ __forceinline__ float dot_bf16x8_f32(uint4 x_packed, const float w[8], float acc) {
  const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.x));
  const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.y));
  const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.z));
  const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.w));
  acc = fmaf(x0.x, w[0], acc);
  acc = fmaf(x0.y, w[1], acc);
  acc = fmaf(x1.x, w[2], acc);
  acc = fmaf(x1.y, w[3], acc);
  acc = fmaf(x2.x, w[4], acc);
  acc = fmaf(x2.y, w[5], acc);
  acc = fmaf(x3.x, w[6], acc);
  acc = fmaf(x3.y, w[7], acc);
  return acc;
}

// ============================================================================
// 1. Zero-SMEM 2-deep register-prefetched BF16->FP32 router gate GEMV (M <= 8)
// ============================================================================
// `kM`: compile-time token count specialization (`1`, `3`, `4`, `6`, `8`), or
//       `0` for arbitrary `1 <= m <= 8` with statically unrolled predicate loop
//       (0 spills).
// `kRowsPerCta`: expert rows per 128-thread CTA (`1`, `2`, `4`); `4` uses one
//                warp per expert row with zero SMEM and zero `__syncthreads()`.

template <int kM, int kRowsPerCta>
__device__ __forceinline__ void router_gate_gemv_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int32_t m,
    int32_t n,
    int32_t k) {
  static_assert(kM == 0 || kM == 1 || kM == 3 || kM == 4 || kM == 6 || kM == 8,
                "unsupported kM");
  static_assert(kRowsPerCta == 1 || kRowsPerCta == 2 || kRowsPerCta == 4,
                "kRowsPerCta must be 1, 2, or 4");
  constexpr int kWarps = 4;
  constexpr int kWarpsPerRow = kWarps / kRowsPerCta;
  constexpr int kStepK = kWarpsPerRow * 32 * 8;
  constexpr int kAccSize = (kM > 0) ? kM : 8;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_in_cta = warp / kWarpsPerRow;
  const int32_t sub_warp = warp - row_in_cta * kWarpsPerRow;
  const int32_t n_row = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + row_in_cta;

  const __nv_bfloat16* w_row = weight + static_cast<int64_t>(n_row) * k;
  const int32_t col0 = (sub_warp * 32 + lane) * 8;
  const int32_t col1 = col0 + kStepK;
  const bool row_valid = n_row < n;

  // Preload the first two 16B weight tiles BEFORE `griddepcontrol.wait`.
  uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
  if (row_valid && col0 < k) {
    w_cur = load_weight_bf16x8(w_row + col0);
  }
  if (row_valid && col1 < k) {
    w_nxt = load_weight_bf16x8(w_row + col1);
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  float acc[kAccSize];
#pragma unroll
  for (int mi = 0; mi < kAccSize; ++mi) {
    acc[mi] = 0.0f;
  }

  auto accum_tile = [&](int32_t col, uint4 w_packed) {
    float wf[8];
    decode_bf16x8(w_packed, wf);
    if constexpr (kM > 0) {
#pragma unroll
      for (int mi = 0; mi < kM; ++mi) {
        const uint4 x_packed = load_input_bf16x8(input + static_cast<int64_t>(mi) * k + col);
        acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
      }
    } else {
      // Statically unrolled constant indexing keeps `acc[8]` strictly in registers (0 spills).
#pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        if (mi < m) {
          const uint4 x_packed = load_input_bf16x8(input + static_cast<int64_t>(mi) * k + col);
          acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
        }
      }
    }
  };

  if (row_valid && col0 < k) {
    accum_tile(col0, w_cur);
    for (int32_t col = col1; col < k; col += kStepK) {
      uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
      if (col + kStepK < k) {
        w_pref = load_weight_bf16x8(w_row + col + kStepK);
      }
      accum_tile(col, w_nxt);
      w_nxt = w_pref;
    }
  }

  const int32_t m_eff = (kM > 0) ? kM : m;
#pragma unroll
  for (int mi = 0; mi < kAccSize; ++mi) {
    if (kM > 0 || mi < m_eff) {
      float v = acc[mi];
      v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
      acc[mi] = v;
    }
  }

  if constexpr (kWarpsPerRow == 1) {
    if (lane == 0 && row_valid) {
#pragma unroll
      for (int mi = 0; mi < kAccSize; ++mi) {
        if (kM > 0 || mi < m_eff) {
          logits[static_cast<int64_t>(mi) * n + n_row] = acc[mi];
        }
      }
    }
  } else {
    __shared__ float red[kRowsPerCta][kWarpsPerRow][kAccSize];
    if (lane == 0) {
#pragma unroll
      for (int mi = 0; mi < kAccSize; ++mi) {
        if (kM > 0 || mi < m_eff) {
          red[row_in_cta][sub_warp][mi] = acc[mi];
        }
      }
    }
    __syncthreads();
    if (sub_warp == 0 && lane < m_eff && row_valid) {
      float sum = 0.0f;
#pragma unroll
      for (int sw = 0; sw < kWarpsPerRow; ++sw) {
        sum += red[row_in_cta][sw][lane];
      }
      logits[static_cast<int64_t>(lane) * n + n_row] = sum;
    }
  }

  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 2. Non-TMEM 4-warp intra-CTA split-K `mma.sync.m16n8k16` BF16->FP32 GEMM
// ============================================================================
// Zero mainloop `__syncthreads()`, 3-stage `cp.async` ring per warp, bank-conflict-free
// 40-BF16 stride. Used for medium token counts (`9 <= M <= 64`, or narrow `N`).

template <int kBM, int kBN>
__device__ __forceinline__ void router_gate_mma_splitk_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int32_t m,
    int32_t n,
    int32_t k) {
  static_assert(kBM == 16, "kBM must be 16");
  static_assert(kBN == 8 || kBN == 16, "kBN must be 8 or 16");
  constexpr int kWarps = 4;
  constexpr int kStages = 3;
  constexpr int kBK = 32;
  constexpr int kSmemStride = 40;
  constexpr int kStepK = kWarps * kBK;  // 128
  constexpr int kMmaN = kBN / 8;
  constexpr int kRowsA8 = kBM / 8;
  constexpr int kRowsB8 = kBN / 8;

  union alignas(16) WarpSmem {
    struct {
      __nv_bfloat16 x[kStages][kBM][kSmemStride];
      __nv_bfloat16 w[kStages][kBN][kSmemStride];
    } pipes;
    float red[kBM][kBN];
  };
  static_assert(sizeof(WarpSmem) * kWarps <= 32 * 1024, "static smem must stay <= 32 KiB");

  __shared__ WarpSmem smem[kWarps];

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

  const int32_t cp_row = lane >> 2;          // 0..7
  const int32_t cp_col = (lane & 3) << 3;    // 0, 8, 16, 24
  const int32_t a_ld_row = lane & 15;        // 0..15
  const int32_t a_ld_col = (lane >> 1) & 8;  // 0 or 8
  const int32_t b_ld_row = lane & 7;         // 0..7
  const int32_t b_ld_col = lane & 8;         // 0 or 8
  const int32_t group_id = lane >> 2;        // 0..7
  const int32_t tid4 = lane & 3;             // 0..3

  WarpSmem& ws = smem[warp];
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (int rb = 0; rb < kRowsB8; ++rb) {
    const int32_t r = rb * 8 + cp_row;
    if (n_base + r >= n) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&ws.pipes.w[st][r][cp_col]) = zero4;
      }
    }
  }
#pragma unroll
  for (int ra = 0; ra < kRowsA8; ++ra) {
    const int32_t r = ra * 8 + cp_row;
    if (m_base + r >= m) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&ws.pipes.x[st][r][cp_col]) = zero4;
      }
    }
  }

  // Host validates 16-byte alignment of `x` and `weight` so `cp.async.cg.16` stays branchless.
  auto load_w = [&](int st, int32_t k0) {
#pragma unroll
    for (int rb = 0; rb < kRowsB8; ++rb) {
      const int32_t r = rb * 8 + cp_row;
      const int32_t gn = n_base + r;
      if (gn < n) {
        cp_async_cg_16(&ws.pipes.w[st][r][cp_col], weight + static_cast<int64_t>(gn) * k + k0 + cp_col);
      }
    }
  };

  auto load_x = [&](int st, int32_t k0) {
#pragma unroll
    for (int ra = 0; ra < kRowsA8; ++ra) {
      const int32_t r = ra * 8 + cp_row;
      const int32_t gm = m_base + r;
      if (gm < m) {
        cp_async_cg_16(&ws.pipes.x[st][r][cp_col], input + static_cast<int64_t>(gm) * k + k0 + cp_col);
      }
    }
  };

  float d[kMmaN][4];
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    d[ni][0] = 0.0f;
    d[ni][1] = 0.0f;
    d[ni][2] = 0.0f;
    d[ni][3] = 0.0f;
  }

  const int32_t k_start = warp * kBK;
  const int32_t n_iters = (k > k_start) ? ((k - k_start + kStepK - 1) / kStepK) : 0;

  // Stage-0 weights depend only on static gate weights; prefetch before PDL wait.
  if (n_iters > 0) {
    load_w(0, k_start);
    cp_async_commit();
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (n_iters > 0) {
    load_x(0, k_start);
    cp_async_commit();
    if (n_iters > 1) {
      load_w(1, k_start + kStepK);
      load_x(1, k_start + kStepK);
      cp_async_commit();
    }

    for (int32_t iter = 0; iter < n_iters; ++iter) {
      const int cur = iter % kStages;
      if (iter + 1 < n_iters) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();

      if (iter + 2 < n_iters) {
        const int nxt = (iter + 2) % kStages;
        const int32_t k_nxt = k_start + (iter + 2) * kStepK;
        load_w(nxt, k_nxt);
        load_x(nxt, k_nxt);
        cp_async_commit();
      }

#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &ws.pipes.x[cur][a_ld_row][kk + a_ld_col]);
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &ws.pipes.w[cur][ni * 8 + b_ld_row][kk + b_ld_col]);
          mma_m16n8k16_bf16(
              d[ni][0], d[ni][1], d[ni][2], d[ni][3], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncwarp();
  }

  const int32_t row0 = group_id;
  const int32_t row1 = group_id + 8;
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    const int32_t col = ni * 8 + tid4 * 2;
    ws.red[row0][col + 0] = d[ni][0];
    ws.red[row0][col + 1] = d[ni][1];
    ws.red[row1][col + 0] = d[ni][2];
    ws.red[row1][col + 1] = d[ni][3];
  }
  __syncthreads();

  // Fixed-order FP32 tree reduction across the 4 K-warps -> direct FP32 store.
  constexpr int kPairs = kBM * (kBN / 2);
  constexpr int kCols2 = kBN / 2;
  for (int32_t idx = tid; idx < kPairs; idx += 128) {
    const int32_t r = idx / kCols2;
    const int32_t c2 = (idx - r * kCols2) << 1;
    const int32_t gm = m_base + r;
    const int32_t gn = n_base + c2;
    if (gm < m && gn < n) {
      const float s0 = (smem[0].red[r][c2 + 0] + smem[1].red[r][c2 + 0]) +
                       (smem[2].red[r][c2 + 0] + smem[3].red[r][c2 + 0]);
      const float s1 = (smem[0].red[r][c2 + 1] + smem[1].red[r][c2 + 1]) +
                       (smem[2].red[r][c2 + 1] + smem[3].red[r][c2 + 1]);
      float* dst = logits + static_cast<int64_t>(gm) * n + gn;
      if (gn + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        *reinterpret_cast<float2*>(dst) = make_float2(s0, s1);
      } else {
        dst[0] = s0;
        if (gn + 1 < n) {
          dst[1] = s1;
        }
      }
    }
  }

  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 3. Non-TMEM 4-warp cooperative 32x32x64 XOR-swizzled `mma.sync` BF16->FP32
// ============================================================================
// 2x2 warp tiling (each warp owns a disjoint 16x16 FP32 tile), 3-stage `cp.async`
// ring (24 KiB SMEM), zero epilogue reduction, direct `float2` stores.
// Requires `K % 64 == 0`. Used when `ceil(M/32) * ceil(N/32) >= 48` (e.g. M=128..256, N=384).

extern "C" __global__ void __launch_bounds__(128, 4) router_gate_mma_m32n32_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int32_t m,
    int32_t n,
    int32_t k) {
  HLSE_PDL_CONSTANT(weight);
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 64;
  constexpr int kStages = 3;

  __shared__ __align__(16) __nv_bfloat16 s_x[kStages][kBM][kBK];
  __shared__ __align__(16) __nv_bfloat16 s_w[kStages][kBN][kBK];

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = warp >> 1;  // 0..1
  const int32_t wn = warp & 1;   // 0..1
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

  // Cooperative 128-thread loader: 2 x 16B chunks per thread per matrix (`32 rows x 8 chunks`).
  const int32_t ld_r0 = tid >> 3;           // 0..15
  const int32_t ld_c8 = tid & 7;            // 0..7 (units of 8 BF16 = 16 B)
  const int32_t ld_sc0 = ld_c8 ^ (ld_r0 & 7);
  const int32_t ld_r1 = ld_r0 + 16;         // 16..31
  const int32_t ld_sc1 = ld_c8 ^ (ld_r1 & 7);

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if (m_base + ld_r0 >= m) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&s_x[st][ld_r0][ld_sc0 * 8]) = zero4;
    }
  }
  if (m_base + ld_r1 >= m) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&s_x[st][ld_r1][ld_sc1 * 8]) = zero4;
    }
  }
  if (n_base + ld_r0 >= n) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&s_w[st][ld_r0][ld_sc0 * 8]) = zero4;
    }
  }
  if (n_base + ld_r1 >= n) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&s_w[st][ld_r1][ld_sc1 * 8]) = zero4;
    }
  }

  auto load_w = [&](int st, int32_t k0) {
    if (n_base + ld_r0 < n) {
      cp_async_cg_16(&s_w[st][ld_r0][ld_sc0 * 8],
                     weight + static_cast<int64_t>(n_base + ld_r0) * k + k0 + ld_c8 * 8);
    }
    if (n_base + ld_r1 < n) {
      cp_async_cg_16(&s_w[st][ld_r1][ld_sc1 * 8],
                     weight + static_cast<int64_t>(n_base + ld_r1) * k + k0 + ld_c8 * 8);
    }
  };

  auto load_x = [&](int st, int32_t k0) {
    if (m_base + ld_r0 < m) {
      cp_async_cg_16(&s_x[st][ld_r0][ld_sc0 * 8],
                     input + static_cast<int64_t>(m_base + ld_r0) * k + k0 + ld_c8 * 8);
    }
    if (m_base + ld_r1 < m) {
      cp_async_cg_16(&s_x[st][ld_r1][ld_sc1 * 8],
                     input + static_cast<int64_t>(m_base + ld_r1) * k + k0 + ld_c8 * 8);
    }
  };

  float d[2][4];
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    d[ni][0] = 0.0f;
    d[ni][1] = 0.0f;
    d[ni][2] = 0.0f;
    d[ni][3] = 0.0f;
  }

  const int32_t n_iters = k / kBK;
  if (n_iters > 0) {
    load_w(0, 0);
    cp_async_commit();
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (n_iters > 0) {
    load_x(0, 0);
    cp_async_commit();
    if (n_iters > 1) {
      load_w(1, kBK);
      load_x(1, kBK);
      cp_async_commit();
    }

    const int32_t a_row = wm * 16 + (lane & 15);
    const int32_t a_c_off = lane >> 4;         // 0 or 1
    const int32_t b_row0 = wn * 16 + (lane & 7);
    const int32_t b_row1 = b_row0 + 8;
    const int32_t b_c_off = (lane >> 3) & 1;   // 0 or 1

    for (int32_t iter = 0; iter < n_iters; ++iter) {
      const int cur = iter % kStages;
      if (iter + 1 < n_iters) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      // Safe to overwrite `nxt = (iter + 2) % 3 = (iter - 1) % 3` because the barrier
      // above guarantees all warps finished reading `iter - 1`'s stage.
      if (iter + 2 < n_iters) {
        const int nxt = (iter + 2) % kStages;
        const int32_t k_nxt = (iter + 2) * kBK;
        load_w(nxt, k_nxt);
        load_x(nxt, k_nxt);
        cp_async_commit();
      }

#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        const int32_t c_base = kk >> 3;
        const int32_t a_sc = (c_base + a_c_off) ^ (a_row & 7);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &s_x[cur][a_row][a_sc * 8]);

        const int32_t b0_sc = (c_base + b_c_off) ^ (b_row0 & 7);
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, &s_w[cur][b_row0][b0_sc * 8]);
        mma_m16n8k16_bf16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0, b1);

        const int32_t b1_sc = (c_base + b_c_off) ^ (b_row1 & 7);
        uint32_t b2, b3;
        ldmatrix_x2(b2, b3, &s_w[cur][b_row1][b1_sc * 8]);
        mma_m16n8k16_bf16(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b2, b3);
      }
    }
  }

  // Direct FP32 store: each warp owns its disjoint 16x16 tile (zero epilogue barrier).
  const int32_t group_id = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t r0 = m_base + wm * 16 + group_id;
  const int32_t r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int32_t c = n_base + wn * 16 + ni * 8 + tid4 * 2;
    if (c < n) {
      if (r0 < m) {
        float* dst = logits + static_cast<int64_t>(r0) * n + c;
        if (c + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
          *reinterpret_cast<float2*>(dst) = make_float2(d[ni][0], d[ni][1]);
        } else {
          dst[0] = d[ni][0];
          if (c + 1 < n) dst[1] = d[ni][1];
        }
      }
      if (r1 < m) {
        float* dst = logits + static_cast<int64_t>(r1) * n + c;
        if (c + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
          *reinterpret_cast<float2*>(dst) = make_float2(d[ni][2], d[ni][3]);
        } else {
          dst[0] = d[ni][2];
          if (c + 1 < n) dst[1] = d[ni][3];
        }
      }
    }
  }

  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 4. Shared warp-level routing primitive & deterministic bitmask alignment
// ============================================================================

template <int kTop, int kPerLane>
__device__ __forceinline__ void route_token_warp_smem_bias(
    const float* __restrict__ logits_row,
    const float* __restrict__ s_bias,
    int32_t experts,
    float scale,
    int32_t* __restrict__ routes_row,
    int32_t (&chosen_id)[kTop]) {
  const int lane = threadIdx.x & 31;

  float score[kPerLane];
  float biased[kPerLane];
  uint32_t active_mask = 0u;

#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int e = lane + i * 32;
    if (e < experts) {
      const float lg = load_coherent_f32(logits_row + e);
      const float sc = router_softplus_sqrt(lg);
      score[i] = sc;
      biased[i] = sc + s_bias[e];
      active_mask |= (1u << i);
    } else {
      score[i] = 0.0f;
      biased[i] = -INFINITY;
    }
  }

  float chosen_sc[kTop];
#pragma unroll
  for (int s = 0; s < kTop; ++s) {
    float best_v = -INFINITY;
    int best_e = 0x7FFFFFFF;
    float best_s = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      if ((active_mask >> i) & 1u) {
        const int e = lane + i * 32;
        const float v = biased[i];
        if (v > best_v || (v == best_v && e < best_e)) {
          best_v = v;
          best_e = e;
          best_s = score[i];
        }
      }
    }

#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, offset);
      const int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, offset);
      const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, offset);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
        best_s = os;
      }
    }

    chosen_id[s] = best_e;
    chosen_sc[s] = best_s;

#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      if (lane + i * 32 == best_e) {
        active_mask &= ~(1u << i);
      }
    }
  }

  if (lane == 0) {
    float sum_sc = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      sum_sc += chosen_sc[s];
    }
    // Single reciprocal multiply replaces `kTop` slow IEEE division calls (`<= 1 ULP` delta).
    const float inv_scale = scale / (sum_sc + 1e-20f);
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      routes_row[s] = chosen_id[s];
      routes_row[kTop + s] = __float_as_int(chosen_sc[s] * inv_scale);
    }
  }
}

// 4-warp (128-thread) hierarchical top-k routing for one token (`128 < experts <= 512`).
// Each thread holds only `kPerThread` (3 for E<=384, 4 for E<=512) contiguous-coalesced experts;
// each of the 4 warps finds its local top-`kTop`, writes `4 * kTop <= 24` candidates to `s_cand_*`,
// and after one barrier sub-warp 0 merges the 24 candidates into the exact global top-`kTop`.
template <int kTop, int kPerThread>
__device__ __forceinline__ void route_token_4warp_stage1(
    const float* __restrict__ logits_row,
    const float* __restrict__ s_bias,
    int32_t experts,
    int sub_warp,
    float* __restrict__ s_cand_v,
    int32_t* __restrict__ s_cand_e,
    float* __restrict__ s_cand_s) {
  const int lane = threadIdx.x & 31;
  const int tid128 = sub_warp * 32 + lane;

  float score[kPerThread];
  float biased[kPerThread];
  uint32_t active_mask = 0u;

#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int e = tid128 + i * 128;
    if (e < experts) {
      const float lg = load_coherent_f32(logits_row + e);
      const float sc = router_softplus_sqrt(lg);
      score[i] = sc;
      biased[i] = sc + s_bias[e];
      active_mask |= (1u << i);
    } else {
      score[i] = 0.0f;
      biased[i] = -INFINITY;
    }
  }

  float best_vs[kTop];
  int32_t best_es[kTop];
  float best_ss[kTop];
#pragma unroll
  for (int s = 0; s < kTop; ++s) {
    float bv = -INFINITY;
    int be = 0x7FFFFFFF;
    float bs = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      if ((active_mask >> i) & 1u) {
        const int e = tid128 + i * 128;
        const float v = biased[i];
        if (v > bv || (v == bv && e < be)) {
          bv = v;
          be = e;
          bs = score[i];
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
      const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, offset);
      const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, offset);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
        bs = os;
      }
    }
    best_vs[s] = bv;
    best_es[s] = be;
    best_ss[s] = bs;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      if (tid128 + i * 128 == be) {
        active_mask &= ~(1u << i);
      }
    }
  }

  if (lane == 0) {
    const int base = sub_warp * kTop;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      s_cand_v[base + s] = best_vs[s];
      s_cand_e[base + s] = best_es[s];
      s_cand_s[base + s] = best_ss[s];
    }
  }
}

template <int kTop>
__device__ __forceinline__ void route_token_4warp_stage2(
    const float* __restrict__ s_cand_v,
    const int32_t* __restrict__ s_cand_e,
    const float* __restrict__ s_cand_s,
    int32_t experts,
    float scale,
    int32_t* __restrict__ routes_row,
    int32_t (&chosen_id)[kTop]) {
  const int lane = threadIdx.x & 31;
  constexpr int kCand = 4 * kTop;
  bool active = (lane < kCand);
  int32_t me = active ? s_cand_e[lane] : 0x7FFFFFFF;
  if (me >= experts) active = false;
  const float mv = active ? s_cand_v[lane] : -INFINITY;
  const float ms = active ? s_cand_s[lane] : 0.0f;

  float chosen_sc[kTop];
#pragma unroll
  for (int s = 0; s < kTop; ++s) {
    float bv = active ? mv : -INFINITY;
    int be = active ? me : 0x7FFFFFFF;
    float bs = active ? ms : 0.0f;
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
      const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, offset);
      const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, offset);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
        bs = os;
      }
    }
    chosen_id[s] = be;
    chosen_sc[s] = bs;
    if (me == be) {
      active = false;
    }
  }

  if (lane == 0) {
    float sum_sc = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      sum_sc += chosen_sc[s];
    }
    const float inv_scale = scale / (sum_sc + 1e-20f);
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      routes_row[s] = chosen_id[s];
      routes_row[kTop + s] = __float_as_int(chosen_sc[s] * inv_scale);
    }
  }
}

// Deterministic single-CTA alignment body using transposed bitmask `s_mask[kMaxWords][512]`
// and pre-populated `s_route_local[routes]`. Requires `kThreads >= 512` and `held <= 512`.
template <int kTop, int kBlockM, int kThreads, int kMaxWords>
__device__ __forceinline__ void align_from_bitmask(
    uint32_t (&s_mask)[kMaxWords][512],
    const uint16_t* __restrict__ s_route_local,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t capacity,
    int32_t block_count,
    int32_t held) {
  static_assert(kThreads >= 512, "kThreads must be >= 512 for 1-thread-per-expert scan");
  __shared__ int32_t s_start[512];
  __shared__ int32_t s_wsum[16];
  __shared__ int32_t s_total_padded;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = (held + 31) >> 5;

  int c = 0;
  if (tid < 512) {
    if (tid < held) {
#pragma unroll
      for (int w = 0; w < kMaxWords; ++w) {
        c += __popc(s_mask[w][tid]);
      }
      aligned_ptr[tid] = c;
    }
    const int padded = ((c + kBlockM - 1) / kBlockM) * kBlockM;
    int v = padded;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, v, d);
      if (lane >= d) v += u;
    }
    if (tid < held) {
      s_start[tid] = v - padded;
    }
    if (lane == 31 && warp < n_warps) {
      s_wsum[warp] = v;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int wv = (lane < n_warps) ? s_wsum[lane] : 0;
    int inc = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    if (lane < n_warps) {
      s_wsum[lane] = inc - wv;
    }
    if (lane == n_warps - 1) {
      s_total_padded = inc;
    }
  }
  __syncthreads();

  int32_t* order_ptr = aligned_ptr + held;
  int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int live_blocks = s_total_padded / kBlockM;

  if (tid < held) {
    const int start = s_start[tid] + s_wsum[warp];
    s_start[tid] = start;
    const int n_blk = (c + kBlockM - 1) / kBlockM;
    const int b0 = start / kBlockM;
    for (int b = 0; b < n_blk; ++b) {
      blocks_ptr[b0 + b] = tid;
    }
  }
  for (int b = live_blocks + tid; b < block_count; b += kThreads) {
    blocks_ptr[b] = -1;
  }

  // Vectorized 16B `-1` fill of `order_ptr[0..capacity-1]`.
  if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
    int4* order4 = reinterpret_cast<int4*>(order_ptr);
    const int cap4 = capacity >> 2;
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    for (int i = tid; i < cap4; i += kThreads) {
      order4[i] = neg1;
    }
  } else {
    for (int i = tid; i < capacity; i += kThreads) {
      order_ptr[i] = -1;
    }
  }
  __syncthreads();

  // Deterministic zero-atomic scatter: rank of token `tok` in expert `local` via `__popc`.
  const int routes = tokens * kTop;
  for (int at = tid; at < routes; at += kThreads) {
    const uint16_t local = s_route_local[at];
    if (local != 0xFFFFu) {
      const int tok = at / kTop;
      const int word = tok >> 5;
      const uint32_t low_mask = (1u << (tok & 31)) - 1u;
      int rank = 0;
#pragma unroll
      for (int w = 0; w < kMaxWords; ++w) {
        if (w < word) {
          rank += __popc(s_mask[w][local]);
        } else if (w == word) {
          rank += __popc(s_mask[w][local] & low_mask);
        }
      }
      order_ptr[s_start[local] + rank] = at;
    }
  }
}

// ============================================================================
// 5. Fused 1-CTA PDL `route_align_sm100` (tokens <= 64, held <= 512)
// ============================================================================

template <int kTop, int kBlockM, int kPerLane, int kThreads, int kMaxWords>
__device__ __forceinline__ void router_route_align_impl(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  __shared__ uint32_t s_mask[kMaxWords][512];
  __shared__ float s_bias[512];
  __shared__ uint16_t s_route_local[kMaxWords * 32 * kTop];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int kNumWarps = kThreads >> 5;

  // Prologue BEFORE `griddepcontrol.wait`: zero SMEM bitmasks and load static `bias` once.
  for (int i = tid; i < kMaxWords * 512; i += kThreads) {
    s_mask[i >> 9][i & 511] = 0u;
  }
  if (tid < 512) {
    s_bias[tid] = (tid < experts) ? __ldg(bias_ptr + tid) : 0.0f;
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  for (int tok = warp; tok < tokens; tok += kNumWarps) {
    int32_t chosen_id[kTop];
    route_token_warp_smem_bias<kTop, kPerLane>(
        logits_ptr + static_cast<int64_t>(tok) * experts,
        s_bias,
        experts,
        scale,
        routes_ptr + static_cast<int64_t>(tok) * (2 * kTop),
        chosen_id);

    if (lane == 0) {
      const int word = tok >> 5;
      const uint32_t bit = 1u << (tok & 31);
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const int local = chosen_id[s] - first;
        const int at = tok * kTop + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          s_route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&s_mask[word][local], bit);
        } else {
          s_route_local[at] = 0xFFFFu;
        }
      }
    }
  }
  __syncthreads();

  align_from_bitmask<kTop, kBlockM, kThreads, kMaxWords>(
      s_mask, s_route_local, aligned_ptr, tokens, capacity, block_count, held);

  ROUTER_PDL_RELEASE();
}

// 4-warp-per-token fused 1-CTA `route_align` for small batches (`tokens <= 8`, `128 < experts <= 512`):
// 512 threads = 4 token groups x 4 warps/token -> 3-4 elements/thread -> ~2.8 us total!
template <int kTop, int kBlockM, int kPerThread>
__device__ __forceinline__ void router_route_align_4warp_impl(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  constexpr int kThreads = 512;
  constexpr int kGroups = 4;
  constexpr int kCand = 4 * kTop;
  __shared__ uint32_t s_mask[1][512];
  __shared__ float s_bias[512];
  __shared__ uint16_t s_route_local[32 * kTop];
  __shared__ float s_cand_v[kGroups][kCand];
  __shared__ int32_t s_cand_e[kGroups][kCand];
  __shared__ float s_cand_s[kGroups][kCand];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = warp >> 2;      // 0..3
  const int sub_warp = warp & 3;  // 0..3

  // Prologue BEFORE `griddepcontrol.wait`.
  s_mask[0][tid] = 0u;
  s_bias[tid] = (tid < experts) ? __ldg(bias_ptr + tid) : 0.0f;
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  for (int base_t = 0; base_t < tokens; base_t += kGroups) {
    const int tok = base_t + grp;
    if (tok < tokens) {
      route_token_4warp_stage1<kTop, kPerThread>(
          logits_ptr + static_cast<int64_t>(tok) * experts,
          s_bias,
          experts,
          sub_warp,
          s_cand_v[grp],
          s_cand_e[grp],
          s_cand_s[grp]);
    }
    __syncthreads();
    if (tok < tokens && sub_warp == 0) {
      int32_t chosen_id[kTop];
      route_token_4warp_stage2<kTop>(
          s_cand_v[grp],
          s_cand_e[grp],
          s_cand_s[grp],
          experts,
          scale,
          routes_ptr + static_cast<int64_t>(tok) * (2 * kTop),
          chosen_id);
      if (lane == 0) {
        const uint32_t bit = 1u << tok;
#pragma unroll
        for (int s = 0; s < kTop; ++s) {
          const int local = chosen_id[s] - first;
          const int at = tok * kTop + s;
          if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
            s_route_local[at] = static_cast<uint16_t>(local);
            atomicOr(&s_mask[0][local], bit);
          } else {
            s_route_local[at] = 0xFFFFu;
          }
        }
      }
    }
    if (base_t + kGroups < tokens) {
      __syncthreads();
    }
  }
  __syncthreads();

  align_from_bitmask<kTop, kBlockM, kThreads, 1>(
      s_mask, s_route_local, aligned_ptr, tokens, capacity, block_count, held);

  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 6. Split multi-CTA `router_route_sm100` + 1-CTA `router_align_sm100`
// ============================================================================

template <int kTop, int kPerLane>
__device__ __forceinline__ void router_route_impl(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    int32_t* __restrict__ routes_ptr,
    int32_t tokens,
    int32_t experts,
    float scale) {
  __shared__ float s_bias[512];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int tok = static_cast<int>(blockIdx.x) * 4 + warp;

  for (int e = tid; e < experts; e += 128) {
    s_bias[e] = __ldg(bias_ptr + e);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    int32_t chosen_id[kTop];
    route_token_warp_smem_bias<kTop, kPerLane>(
        logits_ptr + static_cast<int64_t>(tok) * experts,
        s_bias,
        experts,
        scale,
        routes_ptr + static_cast<int64_t>(tok) * (2 * kTop),
        chosen_id);
  }

  ROUTER_PDL_RELEASE();
}

// 4-warp-per-token (1 CTA/token, 128 threads) split route kernel for `128 < experts <= 512`.
// 3-4 elems/thread -> ~2.0 us across all `tokens = 9..256` (2.5x faster than 1-warp/token!).
template <int kTop, int kPerThread>
__device__ __forceinline__ void router_route_4warp_impl(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    int32_t* __restrict__ routes_ptr,
    int32_t tokens,
    int32_t experts,
    float scale) {
  constexpr int kCand = 4 * kTop;
  __shared__ float s_bias[512];
  __shared__ float s_cand_v[kCand];
  __shared__ int32_t s_cand_e[kCand];
  __shared__ float s_cand_s[kCand];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int tok = static_cast<int>(blockIdx.x);

  for (int e = tid; e < experts; e += 128) {
    s_bias[e] = __ldg(bias_ptr + e);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    route_token_4warp_stage1<kTop, kPerThread>(
        logits_ptr + static_cast<int64_t>(tok) * experts,
        s_bias,
        experts,
        warp,
        s_cand_v,
        s_cand_e,
        s_cand_s);
    __syncthreads();
    if (warp == 0) {
      int32_t chosen_id[kTop];
      route_token_4warp_stage2<kTop>(
          s_cand_v,
          s_cand_e,
          s_cand_s,
          experts,
          scale,
          routes_ptr + static_cast<int64_t>(tok) * (2 * kTop),
          chosen_id);
    }
  }

  ROUTER_PDL_RELEASE();
}

template <int kTop, int kBlockM>
__device__ __forceinline__ void router_align_impl(
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count) {
  constexpr int kThreads = 512;
  constexpr int kMaxWords = kMaxAlignWords;  // Covers up to `kMaxAlignTokens` (320) tokens.
  __shared__ uint32_t s_mask[kMaxWords][512];
  __shared__ uint16_t s_route_local[kMaxWords * 32 * kTop];

  const int tid = threadIdx.x;
  for (int i = tid; i < kMaxWords * 512; i += kThreads) {
    s_mask[i >> 9][i & 511] = 0u;
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  const int routes = tokens * kTop;
  for (int at = tid; at < routes; at += kThreads) {
    const int tok = at / kTop;
    const int s = at - tok * kTop;
    const int eid = load_coherent_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + s);
    const int local = eid - first;
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      s_route_local[at] = static_cast<uint16_t>(local);
      atomicOr(&s_mask[tok >> 5][local], 1u << (tok & 31));
    } else {
      s_route_local[at] = 0xFFFFu;
    }
  }
  __syncthreads();

  align_from_bitmask<kTop, kBlockM, kThreads, kMaxWords>(
      s_mask, s_route_local, aligned_ptr, tokens, capacity, block_count, held);

  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 7. Split-K Cooperative Gate MMA + Single-Launch Deterministic Route & Align
// ============================================================================

// Unified deterministic bitmask alignment supporting 128, 256, or 512 threads (`held <= 512`)
// using caller-supplied SMEM buffers (reused from GEMM/route scratch with zero extra SMEM).
template <int kTop, int kBlockM, int kThreads, int kMaxWords>
__device__ __forceinline__ void align_from_bitmask_unified(
    uint32_t (&s_mask)[kMaxWords][512],
    const uint16_t* __restrict__ s_route_local,
    int32_t* __restrict__ s_start,
    int32_t* __restrict__ s_wsum,
    int32_t* __restrict__ s_total_padded,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t capacity,
    int32_t block_count,
    int32_t held) {
  static_assert(kThreads == 128 || kThreads == 256 || kThreads == 512,
                "kThreads must be 128, 256, or 512");
  constexpr int kWarps = kThreads >> 5;
  constexpr int kPasses = 512 / kThreads;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = (held + 31) >> 5;

  int local_c[kPasses];
  int local_exc[kPasses];

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int w_idx = p * kWarps + warp;
    const int e = w_idx * 32 + lane;
    int c = 0;
    if (e < held) {
#pragma unroll
      for (int w = 0; w < kMaxWords; ++w) {
        c += __popc(s_mask[w][e]);
      }
      aligned_ptr[e] = c;
    }
    local_c[p] = c;

    const int padded = (e < held) ? ((c + kBlockM - 1) / kBlockM) * kBlockM : 0;
    int inc = padded;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    local_exc[p] = inc - padded;
    if (lane == 31 && w_idx < n_warps) {
      s_wsum[w_idx] = inc;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int wv = (lane < n_warps) ? s_wsum[lane] : 0;
    int inc = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    if (lane < n_warps) {
      s_wsum[lane] = inc - wv;
    }
    if (lane == n_warps - 1) {
      *s_total_padded = inc;
    }
  }
  __syncthreads();

  int32_t* order_ptr = aligned_ptr + held;
  int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int live_blocks = (*s_total_padded) / kBlockM;

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int w_idx = p * kWarps + warp;
    const int e = w_idx * 32 + lane;
    if (e < held) {
      const int start = local_exc[p] + s_wsum[w_idx];
      s_start[e] = start;
      const int n_blk = (local_c[p] + kBlockM - 1) / kBlockM;
      const int b0 = start / kBlockM;
      for (int b = 0; b < n_blk; ++b) {
        blocks_ptr[b0 + b] = e;
      }
    }
  }

  for (int b = live_blocks + tid; b < block_count; b += kThreads) {
    blocks_ptr[b] = -1;
  }

  if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
    int4* order4 = reinterpret_cast<int4*>(order_ptr);
    const int cap4 = capacity >> 2;
    const int4 neg1 = make_int4(-1, -1, -1, -1);
    for (int i = tid; i < cap4; i += kThreads) {
      order4[i] = neg1;
    }
  } else {
    for (int i = tid; i < capacity; i += kThreads) {
      order_ptr[i] = -1;
    }
  }
  __syncthreads();

  if constexpr (kThreads == 512 && kTop == 6) {
    // 512 threads = 2 threads/token per 256-token pass: `word = t >> 5` is warp-uniform
    // (zero warp divergence, zero `at / 6` integer division, 3 routes/thread per pass).
    const int s0 = (tid & 1) * 3;
    for (int t = tid >> 1; t < tokens; t += kThreads >> 1) {
      const int word = t >> 5;
      const uint32_t low_mask = (1u << (t & 31)) - 1u;
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int at = t * 6 + s0 + s;
        const uint16_t local = s_route_local[at];
        if (local != 0xFFFFu) {
          int rank = 0;
          for (int w = 0; w < word; ++w) {
            rank += __popc(s_mask[w][local]);
          }
          rank += __popc(s_mask[word][local] & low_mask);
          order_ptr[s_start[local] + rank] = at;
        }
      }
    }
  } else if constexpr (kThreads == 512 && kTop == 3) {
    // 512 threads = 1 thread/token per 512-token pass: `word = t >> 5` is warp-uniform
    // (zero warp divergence, zero `at / 3` integer division, 3 routes/thread per pass).
    for (int t = tid; t < tokens; t += kThreads) {
      const int word = t >> 5;
      const uint32_t low_mask = (1u << (t & 31)) - 1u;
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int at = t * 3 + s;
        const uint16_t local = s_route_local[at];
        if (local != 0xFFFFu) {
          int rank = 0;
          for (int w = 0; w < word; ++w) {
            rank += __popc(s_mask[w][local]);
          }
          rank += __popc(s_mask[word][local] & low_mask);
          order_ptr[s_start[local] + rank] = at;
        }
      }
    }
  } else {
    const int routes = tokens * kTop;
    for (int at = tid; at < routes; at += kThreads) {
      const uint16_t local = s_route_local[at];
      if (local != 0xFFFFu) {
        const int tok = at / kTop;
        const int word = tok >> 5;
        const uint32_t low_mask = (1u << (tok & 31)) - 1u;
        int rank = 0;
#pragma unroll
        for (int w = 0; w < kMaxWords; ++w) {
          if (w < word) {
            rank += __popc(s_mask[w][local]);
          } else if (w == word) {
            rank += __popc(s_mask[w][local] & low_mask);
          }
        }
        order_ptr[s_start[local] + rank] = at;
      }
    }
  }
}

// Single-launch deterministic split-K `gate + route + align` for `tokens <= 16` (`K % 64 == 0`).
// Grid: `(n_tiles, splits, 1)`, 256 threads (8 warps, 1 warp per 8 N-cols).
// Writes per-split FP32 partials with L2-coherent `STG.E.64` (zero `REDG` non-determinism),
// then the last arriving CTA reduces partials in fixed ascending split order, runs branchless
// packed-uint64 top-k routing and deterministic bitmask alignment, and triggers PDL once.
template <int kTop, int kMaxVecs>
__device__ __forceinline__ void router_gate_route_align_m16n64_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ bias_ptr,
    float* __restrict__ partials,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t m,
    int32_t experts,
    int32_t k,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    int32_t n_pad,
    int32_t slabs_per_split,
    int32_t splits,
    float scale) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kBK = 64;
  constexpr int kStages = 3;
  constexpr int kThreads = 256;

  union alignas(16) SharedBuf {
    struct {
      __nv_bfloat16 x[kStages][kBM][kBK];
      __nv_bfloat16 w[kStages][kBN][kBK];
    } gemm;
    struct {
      uint32_t mask[1][512];
      uint16_t route_local[16 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tn = static_cast<int32_t>(blockIdx.x);
  const int32_t sp = static_cast<int32_t>(blockIdx.y);
  const int32_t n_base = tn * kBN;

  const int32_t k_start = sp * slabs_per_split * kBK;
  const int32_t k_end = min(k_start + slabs_per_split * kBK, k);
  const int32_t n_slabs = (k_end > k_start) ? ((k_end - k_start) / kBK) : 0;

  // Cooperative 256-thread loader: 32 rows x 8 16B chunks per pass.
  const int32_t ld_r = tid >> 3;     // 0..31
  const int32_t ld_c8 = tid & 7;     // 0..7
  const int32_t ld_sc = ld_c8 ^ (ld_r & 7);

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if (ld_r < kBM && ld_r >= m) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&sh.gemm.x[st][ld_r][ld_sc * 8]) = zero4;
    }
  }
  if (n_base + ld_r >= experts) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&sh.gemm.w[st][ld_r][ld_sc * 8]) = zero4;
    }
  }
  if (n_base + ld_r + 32 >= experts) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      *reinterpret_cast<uint4*>(&sh.gemm.w[st][ld_r + 32][ld_sc * 8]) = zero4;
    }
  }

  auto load_w = [&](int st, int32_t k0) {
    if (n_base + ld_r < experts) {
      cp_async_cg_16(&sh.gemm.w[st][ld_r][ld_sc * 8],
                     weight + static_cast<int64_t>(n_base + ld_r) * k + k0 + ld_c8 * 8);
    }
    if (n_base + ld_r + 32 < experts) {
      cp_async_cg_16(&sh.gemm.w[st][ld_r + 32][ld_sc * 8],
                     weight + static_cast<int64_t>(n_base + ld_r + 32) * k + k0 + ld_c8 * 8);
    }
  };

  auto load_x = [&](int st, int32_t k0) {
    if (ld_r < m) {
      cp_async_cg_16(&sh.gemm.x[st][ld_r][ld_sc * 8],
                     input + static_cast<int64_t>(ld_r) * k + k0 + ld_c8 * 8);
    }
  };

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  // Stage-0 weights are static and immutable: prefetch before PDL wait.
  if (n_slabs > 0) {
    load_w(0, k_start);
    cp_async_commit();
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (n_slabs > 0) {
    load_x(0, k_start);
    cp_async_commit();
    if (n_slabs > 1) {
      load_w(1, k_start + kBK);
      load_x(1, k_start + kBK);
      cp_async_commit();
    }

    const int32_t a_row = lane & 15;
    const int32_t a_c_off = lane >> 4;
    const int32_t b_row = warp * 8 + (lane & 7);
    const int32_t b_c_off = (lane >> 3) & 1;

    for (int32_t si = 0; si < n_slabs; ++si) {
      const int cur = si % kStages;
      if (si + 1 < n_slabs) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (si + 2 < n_slabs) {
        const int nxt = (si + 2) % kStages;
        const int32_t k_nxt = k_start + (si + 2) * kBK;
        load_w(nxt, k_nxt);
        load_x(nxt, k_nxt);
        cp_async_commit();
      }

#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        const int32_t c_base = kk >> 3;
        const int32_t a_sc = (c_base + a_c_off) ^ (a_row & 7);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &sh.gemm.x[cur][a_row][a_sc * 8]);

        const int32_t b_sc = (c_base + b_c_off) ^ (b_row & 7);
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, &sh.gemm.w[cur][b_row][b_sc * 8]);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
      }
    }
  }

  // Coherent L2-resident partial store (`n_pad` is a multiple of 64 -> always 8B-aligned).
  const int32_t r0 = lane >> 2;
  const int32_t r1 = r0 + 8;
  const int32_t c = n_base + warp * 8 + (lane & 3) * 2;
  const int64_t sp_base = static_cast<int64_t>(sp) * m * n_pad;
  if (r0 < m) {
    st_relaxed_gpu_f2(partials + sp_base + static_cast<int64_t>(r0) * n_pad + c, acc0, acc1);
  }
  if (r1 < m) {
    st_relaxed_gpu_f2(partials + sp_base + static_cast<int64_t>(r1) * n_pad + c, acc2, acc3);
  }

  fence_acq_rel_gpu();
  __syncthreads();
  if (tid == 0) {
    const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == total_ctas) ? 1u : 0u;
    if (last) {
      st_relaxed_gpu_u32(done_cnt, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  // Last CTA: `tid == 0`'s `atom.acq_rel.gpu` + `__syncthreads()` established GPU-scope
  // happens-before from all other CTAs' partial stores; all subsequent loads are L2-coherent
  // `.STRONG.GPU`. Reuse `sh` SMEM for bitmask alignment, reduce partials deterministically in
  // fixed ascending split order, run packed-uint64 top-k routing, and emit `aligned`.
  sh.align.mask[0][tid] = 0u;
  sh.align.mask[0][tid + 256] = 0u;
  __syncthreads();

  const float4* bias4 = reinterpret_cast<const float4*>(bias_ptr);
  const int64_t sp_stride = static_cast<int64_t>(m) * n_pad;

  for (int tok = warp; tok < m; tok += 8) {
    float sc[kMaxVecs * 4];
    uint64_t key[kMaxVecs * 4];

#pragma unroll
    for (int v = 0; v < kMaxVecs; ++v) {
      const int c4 = v * 32 + lane;
      const int e0 = c4 * 4;
      if (e0 < experts) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* p_tok = partials + static_cast<int64_t>(tok) * n_pad + e0;
#pragma unroll 4
        for (int sp_i = 0; sp_i < splits; ++sp_i) {
          const float4 pv = ld_relaxed_gpu_f4(p_tok + static_cast<int64_t>(sp_i) * sp_stride);
          sum.x += pv.x;
          sum.y += pv.y;
          sum.z += pv.z;
          sum.w += pv.w;
        }
        const float4 bv = __ldg(bias4 + c4);
        const float s0 = router_softplus_sqrt(sum.x);
        const float s1 = router_softplus_sqrt(sum.y);
        const float s2 = router_softplus_sqrt(sum.z);
        const float s3 = router_softplus_sqrt(sum.w);
        sc[v * 4 + 0] = s0;
        sc[v * 4 + 1] = s1;
        sc[v * 4 + 2] = s2;
        sc[v * 4 + 3] = s3;
        key[v * 4 + 0] = pack_route_key(s0 + bv.x, e0 + 0);
        key[v * 4 + 1] = pack_route_key(s1 + bv.y, e0 + 1);
        key[v * 4 + 2] = pack_route_key(s2 + bv.z, e0 + 2);
        key[v * 4 + 3] = pack_route_key(s3 + bv.w, e0 + 3);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sc[v * 4 + j] = 0.0f;
          key[v * 4 + j] = 0ULL;
        }
      }
    }

    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = 0ULL;
#pragma unroll
      for (int j = 0; j < kMaxVecs * 4; ++j) {
        best = u64_max(best, key[j]);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const int32_t bi = 511 - static_cast<int32_t>(best & 1023ULL);
      const int32_t wl = (bi >> 2) & 31;
      float ws = 0.0f;
      if (lane == wl) {
#pragma unroll
        for (int j = 0; j < kMaxVecs * 4; ++j) {
          if (key[j] == best) {
            ws = sc[j];
            key[j] = 0ULL;
          }
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, wl);
      if (lane == s) {
        my_chosen = bi;
        my_sc = ws;
      }
      wsum += ws;
    }

    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      routes_ptr[static_cast<int64_t>(tok) * (2 * kTop) + lane] = my_chosen;
      routes_ptr[static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane] =
          __float_as_int(my_sc * inv_scale);
      const int32_t local = my_chosen - first;
      const int32_t at = tok * kTop + lane;
      if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
        sh.align.route_local[at] = static_cast<uint16_t>(local);
        atomicOr(&sh.align.mask[0][local], 1u << tok);
      } else {
        sh.align.route_local[at] = 0xFFFFu;
      }
    }
  }
  __syncthreads();

  align_from_bitmask_unified<kTop, 16, kThreads, 1>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, m, capacity, block_count, held);

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// Cooperative XOR-swizzled Split-K BF16->FP32 `mma.sync.m16n8k16` gate GEMM for `1 <= M <= 256`
// (`K % 64 == 0`). Eliminates redundant HBM weight loads by matching `kBM` to `M` (`16`, `32`, or
// `64`) and splitting `K` across `blockIdx.z` to fill one SM wave (`~96-120` CTAs).
template <int kBM, int kBN>
__device__ __forceinline__ void router_gate_mma_sk_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
  static_assert((kBM == 16 && kBN == 32) || (kBM == 32 && kBN == 32) ||
                    (kBM == 64 && (kBN == 32 || kBN == 64)),
                "supported tiles: 16x32, 32x32, 64x32, 64x64");
  constexpr int kBK = 64;
  constexpr int kStages = 3;
  constexpr int kThreads = (kBM <= 32) ? 128 : 256;
  constexpr int kWarpN = (kBM == 16) ? (kBN / 4) : (kBN / 2);
  constexpr int kMmaN = kWarpN / 8;  // 1 for 16x32, 2 for 32x32/64x32, 4 for 64x64

  __shared__ __align__(16) __nv_bfloat16 s_x[kStages][kBM][kBK];
  __shared__ __align__(16) __nv_bfloat16 s_w[kStages][kBN][kBK];

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (kBM == 16) ? 0 : (warp >> 1);  // 0 (BM=16), 0..1 (BM=32), 0..3 (BM=64)
  const int32_t wn = (kBM == 16) ? warp : (warp & 1);  // 0..3 (BM=16), 0..1 (BM>=32)
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t sp = static_cast<int32_t>(blockIdx.z);

  const int32_t k_start = sp * slabs_per_split * kBK;
  const int32_t k_end = min(k_start + slabs_per_split * kBK, k);
  const int32_t n_slabs = (k_end > k_start) ? ((k_end - k_start) / kBK) : 0;

  constexpr int kRowsPerPass = kThreads >> 3;  // 16 (128T) or 32 (256T)
  const int32_t ld_r = tid >> 3;               // 0..kRowsPerPass-1
  const int32_t ld_c8 = tid & 7;               // 0..7
  const int32_t ld_sc = ld_c8 ^ (ld_r & 7);

  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int r_off = 0; r_off < kBM; r_off += kRowsPerPass) {
    const int32_t r = r_off + ld_r;
    if (m_base + r >= m) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&s_x[st][r][ld_sc * 8]) = zero4;
      }
    }
  }
#pragma unroll
  for (int r_off = 0; r_off < kBN; r_off += kRowsPerPass) {
    const int32_t r = r_off + ld_r;
    if (n_base + r >= n) {
#pragma unroll
      for (int st = 0; st < kStages; ++st) {
        *reinterpret_cast<uint4*>(&s_w[st][r][ld_sc * 8]) = zero4;
      }
    }
  }

  auto load_w = [&](int st, int32_t k0) {
#pragma unroll
    for (int r_off = 0; r_off < kBN; r_off += kRowsPerPass) {
      const int32_t r = r_off + ld_r;
      if (n_base + r < n) {
        cp_async_cg_16(&s_w[st][r][ld_sc * 8],
                       weight + static_cast<int64_t>(n_base + r) * k + k0 + ld_c8 * 8);
      }
    }
  };

  auto load_x = [&](int st, int32_t k0) {
#pragma unroll
    for (int r_off = 0; r_off < kBM; r_off += kRowsPerPass) {
      const int32_t r = r_off + ld_r;
      if (m_base + r < m) {
        cp_async_cg_16(&s_x[st][r][ld_sc * 8],
                       input + static_cast<int64_t>(m_base + r) * k + k0 + ld_c8 * 8);
      }
    }
  };

  float d[kMmaN][4];
#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    d[ni][0] = 0.0f;
    d[ni][1] = 0.0f;
    d[ni][2] = 0.0f;
    d[ni][3] = 0.0f;
  }

  // Pre-wait prologue: preload the first two static weight slabs into SMEM (`s_w[0..1]`) and warm
  // the remaining static weight slabs (`2..n_slabs-1`) into L2 behind upstream `AllReduceHc`.
  if (n_slabs > 0) {
    load_w(0, k_start);
    if (n_slabs > 1) {
      load_w(1, k_start + kBK);
    }
    cp_async_commit();
    if (ld_c8 == 0) {
      for (int32_t pf = 2; pf < n_slabs; ++pf) {
        const int32_t k_pf = k_start + pf * kBK;
#pragma unroll
        for (int r_off = 0; r_off < kBN; r_off += kRowsPerPass) {
          const int32_t r = r_off + ld_r;
          if (n_base + r < n) {
            const void* addr = weight + static_cast<int64_t>(n_base + r) * k + k_pf;
            asm volatile("prefetch.global.L2 [%0];" : : "l"(addr));
          }
        }
      }
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (counters != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      tid < static_cast<int32_t>(kCounters)) {
    st_relaxed_gpu_u32(counters + tid, 0u);
  }

  if (n_slabs > 0) {
    load_x(0, k_start);
    cp_async_commit();
    if (n_slabs > 1) {
      load_x(1, k_start + kBK);
      cp_async_commit();
    }

    const int32_t a_row = wm * 16 + (lane & 15);
    const int32_t a_c_off = lane >> 4;
    const int32_t b_c_off = (lane >> 3) & 1;

    for (int32_t si = 0; si < n_slabs; ++si) {
      const int cur = si % kStages;
      if (si + 1 < n_slabs) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (si + 2 < n_slabs) {
        const int nxt = (si + 2) % kStages;
        const int32_t k_nxt = k_start + (si + 2) * kBK;
        load_w(nxt, k_nxt);
        load_x(nxt, k_nxt);
        cp_async_commit();
      }

#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        const int32_t c_base = kk >> 3;
        const int32_t a_sc = (c_base + a_c_off) ^ (a_row & 7);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &s_x[cur][a_row][a_sc * 8]);

#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
          const int32_t b_row = wn * kWarpN + ni * 8 + (lane & 7);
          const int32_t b_sc = (c_base + b_c_off) ^ (b_row & 7);
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &s_w[cur][b_row][b_sc * 8]);
          mma_m16n8k16_bf16(d[ni][0], d[ni][1], d[ni][2], d[ni][3], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  }

  const int32_t group_id = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t r0 = m_base + wm * 16 + group_id;
  const int32_t r1 = r0 + 8;
  const int64_t sp_base = static_cast<int64_t>(sp) * m * n_pad;

#pragma unroll
  for (int ni = 0; ni < kMmaN; ++ni) {
    const int32_t c = n_base + wn * kWarpN + ni * 8 + tid4 * 2;
    if (r0 < m) {
      st_relaxed_gpu_f2(partials + sp_base + static_cast<int64_t>(r0) * n_pad + c,
                        d[ni][0], d[ni][1]);
    }
    if (r1 < m) {
      st_relaxed_gpu_f2(partials + sp_base + static_cast<int64_t>(r1) * n_pad + c,
                        d[ni][2], d[ni][3]);
    }
  }

  ROUTER_PDL_RELEASE();
}

// Multi-CTA split-K-reducing `route` + last-CTA deterministic `align` for `128 < experts <= 512`.
// Grid: `(tokens, 1, 1)`, 128 threads (4 warps/token). When `splits == 1`, reads `data_ptr`
// (`logits`) directly (serving `phase == 3` in 1 launch instead of 2).
template <int kTop, int kPerThread, int kMaxWords>
__device__ __forceinline__ void router_route_align_multi_sk_4w_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  constexpr int kThreads = 128;
  constexpr int kCand = 4 * kTop;

  union alignas(16) SharedBuf {
    struct {
      float bias[512];
      uint64_t cand_key[kCand];
      float cand_sc[kCand];
    } route;
    struct {
      uint32_t mask[kMaxWords][512];
      uint16_t route_local[kMaxWords * 32 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x);

  for (int e = tid; e < experts; e += kThreads) {
    sh.route.bias[e] = __ldg(bias_ptr + e);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    float sc[kPerThread];
    uint64_t key[kPerThread];
    const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
    const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n;

#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int e = tid + i * 128;
      if (e < experts) {
        float lg = 0.0f;
        if (splits == 1) {
          lg = load_coherent_f32(row_base + e);
        } else {
#pragma unroll 4
          for (int sp_i = 0; sp_i < splits; ++sp_i) {
            lg += ld_relaxed_gpu_f32(row_base + static_cast<int64_t>(sp_i) * sp_stride + e);
          }
        }
        const float s = router_softplus_sqrt(lg);
        sc[i] = s;
        key[i] = pack_route_key(s + sh.route.bias[e], e);
      } else {
        sc[i] = 0.0f;
        key[i] = 0ULL;
      }
    }

    // Stage 1: per-warp local top-k via single branchless packed-uint64 warp-max.
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = 0ULL;
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        best = u64_max(best, key[i]);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const int32_t bi = 511 - static_cast<int32_t>(best & 1023ULL);
      const int wl = bi & 31;
      float ws = 0.0f;
      if (lane == wl) {
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
          if (key[i] == best) {
            ws = sc[i];
            key[i] = 0ULL;
          }
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, wl);
      if (lane == s) {
        sh.route.cand_key[warp * kTop + s] = best;
        sh.route.cand_sc[warp * kTop + s] = ws;
      }
    }
    __syncthreads();

    // Stage 2: warp 0 merges the 4*kTop candidates and writes `routes[tok]` coherently.
    if (warp == 0) {
      uint64_t my_key = (lane < kCand) ? sh.route.cand_key[lane] : 0ULL;
      float my_cand_sc = (lane < kCand) ? sh.route.cand_sc[lane] : 0.0f;
      int32_t my_chosen = 0;
      float my_sc = 0.0f;
      float wsum = 0.0f;
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        uint64_t best = my_key;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
        }
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, my_key == best);
        const int wl = __ffs(static_cast<int>(wmask)) - 1;
        const float ws = __shfl_sync(0xFFFFFFFFu, my_cand_sc, wl);
        if (lane == wl) {
          my_key = 0ULL;
        }
        if (lane == s) {
          my_chosen = 511 - static_cast<int32_t>(best & 1023ULL);
          my_sc = ws;
        }
        wsum += ws;
      }
      if (lane < kTop) {
        const float inv_scale = scale / (wsum + 1e-20f);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      }
    }
  }

  fence_acq_rel_gpu();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) {
      st_relaxed_gpu_u32(done_cnt, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  for (int i = tid; i < kMaxWords * 512; i += kThreads) {
    sh.align.mask[i >> 9][i & 511] = 0u;
  }
  __syncthreads();

  const int routes = tokens * kTop;
  for (int at = tid; at < routes; at += kThreads) {
    const int t = at / kTop;
    const int s = at - t * kTop;
    const int eid = ld_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(t) * (2 * kTop) + s);
    const int local = eid - first;
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      sh.align.route_local[at] = static_cast<uint16_t>(local);
      atomicOr(&sh.align.mask[t >> 5][local], 1u << (t & 31));
    } else {
      sh.align.route_local[at] = 0xFFFFu;
    }
  }
  __syncthreads();

  align_from_bitmask_unified<kTop, 16, kThreads, kMaxWords>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// Narrow-expert (`experts <= 128`) multi-CTA split-K-reducing `route` + last-CTA `align`.
// Grid: `(ceil(tokens / 4), 1, 1)`, 128 threads (4 warps = 1 warp per token).
template <int kTop, int kMaxWords>
__device__ __forceinline__ void router_route_align_multi_sk_1w_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  constexpr int kThreads = 128;

  union alignas(16) SharedBuf {
    float bias[128];
    struct {
      uint32_t mask[kMaxWords][512];
      uint16_t route_local[kMaxWords * 32 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * 4 + warp;

  if (tid < experts) {
    sh.bias[tid] = __ldg(bias_ptr + tid);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    float sc[4];
    uint64_t key[4];
    const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
    const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = lane + i * 32;
      if (e < experts) {
        float lg = 0.0f;
        if (splits == 1) {
          lg = load_coherent_f32(row_base + e);
        } else {
#pragma unroll 4
          for (int sp_i = 0; sp_i < splits; ++sp_i) {
            lg += ld_relaxed_gpu_f32(row_base + static_cast<int64_t>(sp_i) * sp_stride + e);
          }
        }
        const float s = router_softplus_sqrt(lg);
        sc[i] = s;
        key[i] = pack_route_key(s + sh.bias[e], e);
      } else {
        sc[i] = 0.0f;
        key[i] = 0ULL;
      }
    }

    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = 0ULL;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        best = u64_max(best, key[i]);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const int32_t bi = 511 - static_cast<int32_t>(best & 1023ULL);
      const int wl = bi & 31;
      float ws = 0.0f;
      if (lane == wl) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (key[i] == best) {
            ws = sc[i];
            key[i] = 0ULL;
          }
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, wl);
      if (lane == s) {
        my_chosen = bi;
        my_sc = ws;
      }
      wsum += ws;
    }

    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                         __float_as_int(my_sc * inv_scale));
    }
  }

  fence_acq_rel_gpu();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) {
      st_relaxed_gpu_u32(done_cnt, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  for (int i = tid; i < kMaxWords * 512; i += kThreads) {
    sh.align.mask[i >> 9][i & 511] = 0u;
  }
  __syncthreads();

  const int routes = tokens * kTop;
  for (int at = tid; at < routes; at += kThreads) {
    const int t = at / kTop;
    const int s = at - t * kTop;
    const int eid = ld_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(t) * (2 * kTop) + s);
    const int local = eid - first;
    if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
      sh.align.route_local[at] = static_cast<uint16_t>(local);
      atomicOr(&sh.align.mask[t >> 5][local], 1u << (t & 31));
    } else {
      sh.align.route_local[at] = 0xFFFFu;
    }
  }
  __syncthreads();

  align_from_bitmask_unified<kTop, 16, kThreads, kMaxWords>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// High-BS (`65 <= tokens <= 256`) wide-expert (`experts > 128`) 512-thread (16-warp) multi-CTA
// split-K-reducing `route` (4 tokens/CTA = 4 warps/token) + single-CTA 512-thread deterministic
// bitmask `align`. Cuts BS=64 grid from 256 CTAs (2 waves) to 64 CTAs (1 half-wave), shares
// `bias[512]` across 4 tokens, and accelerates the last-CTA deterministic align 4x.
template <int kTop, int kPerThread, int kMaxWords>
__device__ __forceinline__ void router_route_align_multi_sk_16w_4w_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  static_assert(
      kMaxWords == kMaxAlignWords,
      "16w high-BS route_align_sk targets tokens <= kMaxAlignTokens (kMaxAlignWords=10)");
  constexpr int kThreads = 512;
  constexpr int kCand = 4 * kTop;

  union alignas(16) SharedBuf {
    struct {
      float bias[512];
      uint64_t cand_key[4][kCand];
      float cand_sc[4][kCand];
    } route;
    struct {
      uint32_t mask[kMaxWords][512];
      uint16_t route_local[kMaxWords * 32 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int sub_tok = tid >> 7;        // 0..3 (4 tokens/CTA)
  const int sub_tid = tid & 127;       // 0..127 (4 warps/token)
  const int sub_warp = sub_tid >> 5;   // 0..3
  const int lane = tid & 31;           // 0..31
  const int tok = static_cast<int>(blockIdx.x) * 4 + sub_tok;

  if (tid < experts) {
    sh.route.bias[tid] = __ldg(bias_ptr + tid);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    float sc[kPerThread];
    uint64_t key[kPerThread];
    const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
    const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n;

#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int e = sub_tid + i * 128;
      if (e < experts) {
        float lg = 0.0f;
        if (splits == 1) {
          lg = load_coherent_f32(row_base + e);
        } else {
#pragma unroll 4
          for (int sp_i = 0; sp_i < splits; ++sp_i) {
            lg += ld_relaxed_gpu_f32(row_base + static_cast<int64_t>(sp_i) * sp_stride + e);
          }
        }
        const float s = router_softplus_sqrt(lg);
        sc[i] = s;
        key[i] = pack_route_key(s + sh.route.bias[e], e);
      } else {
        sc[i] = 0.0f;
        key[i] = 0ULL;
      }
    }

    // Stage 1: per-warp local top-k via single branchless packed-uint64 warp-max.
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = 0ULL;
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        best = u64_max(best, key[i]);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const int32_t bi = 511 - static_cast<int32_t>(best & 1023ULL);
      const int wl = bi & 31;
      float ws = 0.0f;
      if (lane == wl) {
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
          if (key[i] == best) {
            ws = sc[i];
            key[i] = 0ULL;
          }
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, wl);
      if (lane == s) {
        sh.route.cand_key[sub_tok][sub_warp * kTop + s] = best;
        sh.route.cand_sc[sub_tok][sub_warp * kTop + s] = ws;
      }
    }
  }
  __syncthreads();

  // Stage 2: each token's lead warp (`sub_warp == 0`) merges its 4*kTop candidates and publishes
  // `routes[tok]` with L2-coherent stores + `.gpu` fence before the CTA arrival atomic.
  if (tok < tokens && sub_warp == 0) {
    uint64_t my_key = (lane < kCand) ? sh.route.cand_key[sub_tok][lane] : 0ULL;
    float my_cand_sc = (lane < kCand) ? sh.route.cand_sc[sub_tok][lane] : 0.0f;
    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = my_key;
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, my_key == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      const float ws = __shfl_sync(0xFFFFFFFFu, my_cand_sc, wl);
      if (lane == wl) {
        my_key = 0ULL;
      }
      if (lane == s) {
        my_chosen = 511 - static_cast<int32_t>(best & 1023ULL);
        my_sc = ws;
      }
      wsum += ws;
    }
    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                         __float_as_int(my_sc * inv_scale));
    }
    fence_acq_rel_gpu();
  }

  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) {
      st_relaxed_gpu_u32(done_cnt, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  // Vectorized 16B zeroing of `sh.align.mask[8][512]` (`1,024 uint4 / 512 threads = 2 STS.128`).
  uint4* mask4 = reinterpret_cast<uint4*>(&sh.align.mask[0][0]);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int i = tid; i < (kMaxWords * 512) / 4; i += kThreads) {
    mask4[i] = z4;
  }
  __syncthreads();

  if constexpr (kTop == 6) {
    const int s0 = (tid & 1) * 3;
    for (int t = tid >> 1; t < tokens; t += kThreads >> 1) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 12 + s0;
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int eid = ld_relaxed_gpu_i32(row + s);
        const int local = eid - first;
        const int at = t * 6 + s0 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  } else {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * (2 * kTop);
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const int eid = ld_relaxed_gpu_i32(row + s);
        const int local = eid - first;
        const int at = t * kTop + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  }
  __syncthreads();

  align_from_bitmask_unified<kTop, 16, kThreads, kMaxWords>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// High-BS (`65 <= tokens <= 256`) narrow-expert (`experts <= 128`, DSpark) 512-thread (16-warp)
// multi-CTA split-K-reducing `route` (16 tokens/CTA = 1 warp/token) + 512-thread deterministic
// bitmask `align`. Cuts DSpark BS=64 grid from 48 CTAs to 12 CTAs and accelerates align 4x.
template <int kTop, int kMaxWords>
__device__ __forceinline__ void router_route_align_multi_sk_16w_1w_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  static_assert(
      kMaxWords == kMaxAlignWords,
      "16w high-BS route_align_sk targets tokens <= kMaxAlignTokens (kMaxAlignWords=10)");
  constexpr int kThreads = 512;

  union alignas(16) SharedBuf {
    float bias[128];
    struct {
      uint32_t mask[kMaxWords][512];
      uint16_t route_local[kMaxWords * 32 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * 16 + warp;

  if (tid < experts) {
    sh.bias[tid] = __ldg(bias_ptr + tid);
  }
  __syncthreads();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    float sc[4];
    uint64_t key[4];
    const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
    const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = lane + i * 32;
      if (e < experts) {
        float lg = 0.0f;
        if (splits == 1) {
          lg = load_coherent_f32(row_base + e);
        } else {
#pragma unroll 4
          for (int sp_i = 0; sp_i < splits; ++sp_i) {
            lg += ld_relaxed_gpu_f32(row_base + static_cast<int64_t>(sp_i) * sp_stride + e);
          }
        }
        const float s = router_softplus_sqrt(lg);
        sc[i] = s;
        key[i] = pack_route_key(s + sh.bias[e], e);
      } else {
        sc[i] = 0.0f;
        key[i] = 0ULL;
      }
    }

    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint64_t best = 0ULL;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        best = u64_max(best, key[i]);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        best = u64_max(best, __shfl_xor_sync(0xFFFFFFFFu, best, d));
      }
      const int32_t bi = 511 - static_cast<int32_t>(best & 1023ULL);
      const int wl = bi & 31;
      float ws = 0.0f;
      if (lane == wl) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (key[i] == best) {
            ws = sc[i];
            key[i] = 0ULL;
          }
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, wl);
      if (lane == s) {
        my_chosen = bi;
        my_sc = ws;
      }
      wsum += ws;
    }

    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
      st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                         __float_as_int(my_sc * inv_scale));
    }
    fence_acq_rel_gpu();
  }

  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) {
      st_relaxed_gpu_u32(done_cnt, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  uint4* mask4 = reinterpret_cast<uint4*>(&sh.align.mask[0][0]);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int i = tid; i < (kMaxWords * 512) / 4; i += kThreads) {
    mask4[i] = z4;
  }
  __syncthreads();

  if constexpr (kTop == 6) {
    const int s0 = (tid & 1) * 3;
    for (int t = tid >> 1; t < tokens; t += kThreads >> 1) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 12 + s0;
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int eid = ld_relaxed_gpu_i32(row + s);
        const int local = eid - first;
        const int at = t * 6 + s0 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  } else {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * (2 * kTop);
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const int eid = ld_relaxed_gpu_i32(row + s);
        const int local = eid - first;
        const int at = t * kTop + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  }
  __syncthreads();

  align_from_bitmask_unified<kTop, 16, kThreads, kMaxWords>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// ============================================================================
// 7b. Hardware `redux.sync.max.u32` + ILP-4 `float4` + Cooperative `order=-1`
//     Route & Align (`16B`-aligned `data_ptr`/`bias_ptr` and `stride_n % 4 == 0`)
// ============================================================================
// Replaces 64-bit `SHFL.BFLY` warp reductions with single-instruction hardware
// `redux.sync.max.u32` + `__ffs(__ballot_sync(...)) - 1` (preserving exact ascending
// lowest-index tie-break), preloads `bias4` into registers before `griddepcontrol.wait`
// (zero bias SMEM), uses 4-way unrolled `ld.relaxed.gpu.global.v4.f32` split-K loads,
// cooperatively fills `order_ptr[0..capacity-1] = -1` across all CTAs before the atomic
// arrival barrier, and eliminates integer division (`at / kTop`) in the scatter loop.

template <int kTop, int kBlockM, int kThreads, int kMaxWords, bool kFillOrder>
__device__ __forceinline__ void align_from_bitmask_coop(
    uint32_t (&s_mask)[kMaxWords][512],
    const uint16_t* __restrict__ s_route_local,
    int32_t* __restrict__ s_start,
    int32_t* __restrict__ s_wsum,
    int32_t* __restrict__ s_total_padded,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t capacity,
    int32_t block_count,
    int32_t held) {
  static_assert(kBlockM == 16, "align_from_bitmask_coop requires kBlockM == 16");
  static_assert(kThreads == 128 || kThreads == 256 || kThreads == 512,
                "kThreads must be 128, 256, or 512");
  constexpr int kWarps = kThreads >> 5;
  constexpr int kPasses = 512 / kThreads;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = (held + 31) >> 5;

  int local_c[kPasses];
  int local_exc[kPasses];

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int w_idx = p * kWarps + warp;
    const int e = w_idx * 32 + lane;
    int c = 0;
    if (e < held) {
#pragma unroll
      for (int w = 0; w < kMaxWords; ++w) {
        c += __popc(s_mask[w][e]);
      }
      st_relaxed_gpu_i32(aligned_ptr + e, c);
    }
    local_c[p] = c;

    const int padded = (e < held) ? ((c + 15) & ~15) : 0;
    int inc = padded;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    local_exc[p] = inc - padded;
    if (lane == 31 && w_idx < n_warps) {
      s_wsum[w_idx] = inc;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int wv = (lane < n_warps) ? s_wsum[lane] : 0;
    int inc = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    if (lane < n_warps) {
      s_wsum[lane] = inc - wv;
    }
    if (lane == n_warps - 1) {
      *s_total_padded = inc;
    }
  }
  __syncthreads();

  int32_t* order_ptr = aligned_ptr + held;
  int32_t* blocks_ptr = aligned_ptr + held + capacity;
  const int live_blocks = (*s_total_padded) >> 4;

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int w_idx = p * kWarps + warp;
    const int e = w_idx * 32 + lane;
    if (e < held) {
      const int start = local_exc[p] + s_wsum[w_idx];
      s_start[e] = start;
      const int n_blk = (local_c[p] + 15) >> 4;
      const int b0 = start >> 4;
      for (int b = 0; b < n_blk; ++b) {
        st_relaxed_gpu_i32(blocks_ptr + b0 + b, e);
      }
    }
  }
  for (int b = live_blocks + tid; b < block_count; b += kThreads) {
    st_relaxed_gpu_i32(blocks_ptr + b, -1);
  }

  if constexpr (kFillOrder) {
    if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
      int4* order4 = reinterpret_cast<int4*>(order_ptr);
      const int cap4 = capacity >> 2;
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int i = tid; i < cap4; i += kThreads) {
        st_relaxed_gpu_i4(order4 + i, neg1);
      }
    } else {
      for (int i = tid; i < capacity; i += kThreads) {
        st_relaxed_gpu_i32(order_ptr + i, -1);
      }
    }
  }
  __syncthreads();

  // Division-free token-major scatter using L2-coherent stores (matching cooperative fill scope).
  if constexpr (kThreads == 512 && kTop == 6) {
    const int s0 = (tid & 1) * 3;
    for (int t = tid >> 1; t < tokens; t += kThreads >> 1) {
      const int word = t >> 5;
      const uint32_t low_mask = (1u << (t & 31)) - 1u;
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int at = t * 6 + s0 + s;
        const uint16_t local = s_route_local[at];
        if (local != 0xFFFFu) {
          int rank = 0;
          for (int w = 0; w < word; ++w) {
            rank += __popc(s_mask[w][local]);
          }
          rank += __popc(s_mask[word][local] & low_mask);
          st_relaxed_gpu_i32(order_ptr + s_start[local] + rank, at);
        }
      }
    }
  } else {
    for (int t = tid; t < tokens; t += kThreads) {
      const int word = t >> 5;
      const uint32_t low_mask = (1u << (t & 31)) - 1u;
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const int at = t * kTop + s;
        const uint16_t local = s_route_local[at];
        if (local != 0xFFFFu) {
          int rank = 0;
          for (int w = 0; w < word; ++w) {
            rank += __popc(s_mask[w][local]);
          }
          rank += __popc(s_mask[word][local] & low_mask);
          st_relaxed_gpu_i32(order_ptr + s_start[local] + rank, at);
        }
      }
    }
  }
}

__device__ __forceinline__ float4 router_reduce_splits_f4(
    const float* __restrict__ row_base,
    int64_t sp_stride,
    int32_t splits) {
  if (splits == 1) {
    return ld_relaxed_gpu_f4(row_base);
  }
  if (splits == 2) {
    const float4 p0 = ld_relaxed_gpu_f4(row_base);
    const float4 p1 = ld_relaxed_gpu_f4(row_base + sp_stride);
    return make_float4(p0.x + p1.x, p0.y + p1.y, p0.z + p1.z, p0.w + p1.w);
  }
  float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  int sp_i = 0;
  for (; sp_i + 3 < splits; sp_i += 4) {
    const float4 p0 = ld_relaxed_gpu_f4(row_base + static_cast<int64_t>(sp_i + 0) * sp_stride);
    const float4 p1 = ld_relaxed_gpu_f4(row_base + static_cast<int64_t>(sp_i + 1) * sp_stride);
    const float4 p2 = ld_relaxed_gpu_f4(row_base + static_cast<int64_t>(sp_i + 2) * sp_stride);
    const float4 p3 = ld_relaxed_gpu_f4(row_base + static_cast<int64_t>(sp_i + 3) * sp_stride);
    s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
    s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
    s2.x += p2.x; s2.y += p2.y; s2.z += p2.z; s2.w += p2.w;
    s3.x += p3.x; s3.y += p3.y; s3.z += p3.z; s3.w += p3.w;
  }
  float4 sum = make_float4(
      (s0.x + s1.x) + (s2.x + s3.x),
      (s0.y + s1.y) + (s2.y + s3.y),
      (s0.z + s1.z) + (s2.z + s3.z),
      (s0.w + s1.w) + (s2.w + s3.w));
  for (; sp_i < splits; ++sp_i) {
    const float4 p = ld_relaxed_gpu_f4(row_base + static_cast<int64_t>(sp_i) * sp_stride);
    sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
  }
  return sum;
}

__device__ __forceinline__ bool router_is_live_tok(
    const uint32_t* __restrict__ live_ptr, int32_t tok, int32_t tokens) {
  if (live_ptr == nullptr) return tok < tokens;
  uint32_t raw_live = 0u;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(raw_live) : "l"(live_ptr) : "memory");
  const uint32_t eff_live =
      (raw_live < static_cast<uint32_t>(tokens)) ? raw_live : static_cast<uint32_t>(tokens);
  return static_cast<uint32_t>(tok) < eff_live;
}

// Increments optional logical expert load counter for live tokens (`ForwardStats::expert_tokens`
// contract: indexed by logical checkpoint expert id) and maps logical expert id through optional
// fixed-VA read-only `slots_ptr` (`[experts] U32`) so in-epoch `CommitExperts` weight/slot rebinds
// take effect without CUDA graph recapture.
__device__ __forceinline__ int32_t router_map_slot_and_count(
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr,
    int32_t logical_expert,
    bool is_live) {
  if (is_live && load_ptr != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(load_ptr + logical_expert), 1ull);
  }
  return (slots_ptr != nullptr)
             ? static_cast<int32_t>(__ldg(slots_ptr + logical_expert))
             : logical_expert;
}

// Single-CTA 512-thread `redux.sync.max.u32` split-K `route_align` for `tokens <= 8, E > 128`:
// zero `atomicAdd`, zero global `routes` re-read, bias + `s_mask=0` preloaded before PDL wait.
template <int kTop, bool kE384>
__device__ __forceinline__ void router_route_align_redux_1cta_m8_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ /*done_cnt*/,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale) {
  constexpr int kThreads = 512;
  constexpr int kCand = (kE384 ? 3 : 4) * kTop;
  __shared__ uint32_t s_cand_val[4][kCand];
  __shared__ int32_t s_cand_e[4][kCand];
  __shared__ float s_cand_sc[4][kCand];
  __shared__ uint32_t s_mask[1][512];
  __shared__ uint16_t s_route_local[32 * kTop];
  __shared__ int32_t s_start[512];
  __shared__ int32_t s_wsum[16];
  __shared__ int32_t s_total_padded;

  const int tid = threadIdx.x;
  const int sub_tok = tid >> 7;
  const int sub_tid = tid & 127;
  const int sub_warp = sub_tid >> 5;
  const int lane = tid & 31;
  const int e0 = sub_tid * 4;

  const float4 bv = (e0 < experts)
                        ? __ldg(reinterpret_cast<const float4*>(bias_ptr) + sub_tid)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  s_mask[0][tid] = 0u;
  __syncthreads();

  ROUTER_PDL_WAIT();

  const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
  for (int base_t = 0; base_t < tokens; base_t += 4) {
    const int tok = base_t + sub_tok;
    if (tok < tokens && (!kE384 || sub_warp < 3)) {
      float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      uint32_t val[4] = {0u, 0u, 0u, 0u};
      if (e0 < experts) {
        const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n + e0;
        const float4 sum = router_reduce_splits_f4(row_base, sp_stride, splits);
        sc[0] = router_softplus_sqrt(sum.x);
        sc[1] = router_softplus_sqrt(sum.y);
        sc[2] = router_softplus_sqrt(sum.z);
        sc[3] = router_softplus_sqrt(sum.w);
        val[0] = f32_to_ordered_u32_nz(sc[0] + bv.x);
        val[1] = f32_to_ordered_u32_nz(sc[1] + bv.y);
        val[2] = f32_to_ordered_u32_nz(sc[2] + bv.z);
        val[3] = f32_to_ordered_u32_nz(sc[3] + bv.w);
      }
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const uint32_t lmax = max(max(val[0], val[1]), max(val[2], val[3]));
        const uint32_t best = router_redux_max_u32(lmax);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, lmax == best);
        const int wl = __ffs(static_cast<int>(wmask)) - 1;
        int32_t win_e = 0;
        float win_sc = 0.0f;
        if (lane == wl) {
          if (val[0] == best)      { win_e = e0 + 0; win_sc = sc[0]; val[0] = 0u; }
          else if (val[1] == best) { win_e = e0 + 1; win_sc = sc[1]; val[1] = 0u; }
          else if (val[2] == best) { win_e = e0 + 2; win_sc = sc[2]; val[2] = 0u; }
          else                     { win_e = e0 + 3; win_sc = sc[3]; val[3] = 0u; }
        }
        win_e = __shfl_sync(0xFFFFFFFFu, win_e, wl);
        win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, wl);
        if (lane == s) {
          s_cand_val[sub_tok][sub_warp * kTop + s] = best;
          s_cand_e[sub_tok][sub_warp * kTop + s] = win_e;
          s_cand_sc[sub_tok][sub_warp * kTop + s] = win_sc;
        }
      }
    }
    __syncthreads();
    if (tok < tokens && sub_warp == 0) {
      uint32_t my_val = (lane < kCand) ? s_cand_val[sub_tok][lane] : 0u;
      int32_t my_ce = (lane < kCand) ? s_cand_e[sub_tok][lane] : 0;
      float my_csc = (lane < kCand) ? s_cand_sc[sub_tok][lane] : 0.0f;
      int32_t my_chosen = 0;
      float my_sc = 0.0f;
      float wsum = 0.0f;
#pragma unroll
      for (int s = 0; s < kTop; ++s) {
        const uint32_t best = router_redux_max_u32(my_val);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, my_val == best);
        const int wl = __ffs(static_cast<int>(wmask)) - 1;
        const int32_t we = __shfl_sync(0xFFFFFFFFu, my_ce, wl);
        const float ws = __shfl_sync(0xFFFFFFFFu, my_csc, wl);
        if (lane == wl) my_val = 0u;
        if (lane == s) { my_chosen = we; my_sc = ws; }
        wsum += ws;
      }
      if (lane < kTop) {
        const float inv_scale = scale / (wsum + 1e-20f);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                           __float_as_int(my_sc * inv_scale));
        const int local = my_chosen - first;
        const int at = tok * kTop + lane;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          s_route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&s_mask[0][local], 1u << tok);
        } else {
          s_route_local[at] = 0xFFFFu;
        }
      }
    }
    if (base_t + 4 < tokens) {
      __syncthreads();
    }
  }
  __syncthreads();

  align_from_bitmask_coop<kTop, 16, kThreads, 1, true>(
      s_mask, s_route_local, s_start, s_wsum, &s_total_padded,
      aligned_ptr, tokens, capacity, block_count, held);
  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// Multi-CTA `redux.sync.max.u32` + ILP-4 `float4` + cooperative `order=-1` for `E > 128`.
// `kTokPerCta = 1` (128T) for `9 <= tokens <= 128`, `kTokPerCta = 2` (256T) for `129 <= tokens <= 256`.
template <int kTop, int kTokPerCta, int kMaxWords, bool kE384>
__device__ __forceinline__ void router_route_align_redux_4w_coop_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale,
    const uint32_t* __restrict__ live_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr) {
  constexpr int kThreads = kTokPerCta * 128;
  constexpr int kCand = (kE384 ? 3 : 4) * kTop;

  union alignas(16) SharedBuf {
    struct {
      uint32_t cand_val[kTokPerCta][kCand];
      int32_t cand_e[kTokPerCta][kCand];
      float cand_sc[kTokPerCta][kCand];
    } route;
    struct {
      uint32_t mask[kMaxWords][512];
      uint16_t route_local[kMaxWords * 32 * kTop];
      int32_t start[512];
      int32_t wsum[16];
      int32_t total_padded;
    } align;
  };
  __shared__ SharedBuf sh;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int sub_tok = tid >> 7;
  const int sub_tid = tid & 127;
  const int sub_warp = sub_tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * kTokPerCta + sub_tok;
  const int e0 = sub_tid * 4;

  const float4 bv = (e0 < experts)
                        ? __ldg(reinterpret_cast<const float4*>(bias_ptr) + sub_tid)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  ROUTER_PDL_WAIT();

  // Cooperatively fill `order_ptr[0..capacity-1] = -1` across ALL CTAs before the atomic barrier
  // (route-only `aligned_ptr == nullptr` and direct `(ids, weights)` `block_count < 0` skip it).
  if (aligned_ptr != nullptr && block_count >= 0) {
    int32_t* order_ptr = aligned_ptr + held;
    const int gid = static_cast<int>(blockIdx.x) * kThreads + tid;
    const int gstr = static_cast<int>(gridDim.x) * kThreads;
    if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
      int4* order4 = reinterpret_cast<int4*>(order_ptr);
      const int cap4 = capacity >> 2;
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int i = gid; i < cap4; i += gstr) {
        st_relaxed_gpu_i4(order4 + i, neg1);
      }
    } else {
      for (int i = gid; i < capacity; i += gstr) {
        st_relaxed_gpu_i32(order_ptr + i, -1);
      }
    }
  }

  if (tok < tokens && (!kE384 || sub_warp < 3)) {
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t val[4] = {0u, 0u, 0u, 0u};
    if (e0 < experts) {
      const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
      const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n + e0;
      const float4 sum = router_reduce_splits_f4(row_base, sp_stride, splits);
      sc[0] = router_softplus_sqrt(sum.x);
      sc[1] = router_softplus_sqrt(sum.y);
      sc[2] = router_softplus_sqrt(sum.z);
      sc[3] = router_softplus_sqrt(sum.w);
      val[0] = f32_to_ordered_u32_nz(sc[0] + bv.x);
      val[1] = f32_to_ordered_u32_nz(sc[1] + bv.y);
      val[2] = f32_to_ordered_u32_nz(sc[2] + bv.z);
      val[3] = f32_to_ordered_u32_nz(sc[3] + bv.w);
    }
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t lmax = max(max(val[0], val[1]), max(val[2], val[3]));
      const uint32_t best = router_redux_max_u32(lmax);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, lmax == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      int32_t win_e = 0;
      float win_sc = 0.0f;
      if (lane == wl) {
        if (val[0] == best)      { win_e = e0 + 0; win_sc = sc[0]; val[0] = 0u; }
        else if (val[1] == best) { win_e = e0 + 1; win_sc = sc[1]; val[1] = 0u; }
        else if (val[2] == best) { win_e = e0 + 2; win_sc = sc[2]; val[2] = 0u; }
        else                     { win_e = e0 + 3; win_sc = sc[3]; val[3] = 0u; }
      }
      win_e = __shfl_sync(0xFFFFFFFFu, win_e, wl);
      win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, wl);
      if (lane == s) {
        sh.route.cand_val[sub_tok][sub_warp * kTop + s] = best;
        sh.route.cand_e[sub_tok][sub_warp * kTop + s] = win_e;
        sh.route.cand_sc[sub_tok][sub_warp * kTop + s] = win_sc;
      }
    }
  }
  __syncthreads();

  if (tok < tokens && sub_warp == 0) {
    uint32_t my_val = (lane < kCand) ? sh.route.cand_val[sub_tok][lane] : 0u;
    int32_t my_ce = (lane < kCand) ? sh.route.cand_e[sub_tok][lane] : 0;
    float my_csc = (lane < kCand) ? sh.route.cand_sc[sub_tok][lane] : 0.0f;
    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t best = router_redux_max_u32(my_val);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, my_val == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      const int32_t we = __shfl_sync(0xFFFFFFFFu, my_ce, wl);
      const float ws = __shfl_sync(0xFFFFFFFFu, my_csc, wl);
      if (lane == wl) my_val = 0u;
      if (lane == s) { my_chosen = we; my_sc = ws; }
      wsum += ws;
    }
    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      if (block_count < 0) {
        const bool is_live = router_is_live_tok(live_ptr, tok, tokens);
        const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * kTop + lane, phys);
        st_relaxed_gpu_i32(aligned_ptr + static_cast<int64_t>(tok) * kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      } else {
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      }
    }
  }

  // A route-only (`aligned_ptr == nullptr`) or direct `(ids, weights)` (`block_count < 0`) call
  // ends right after its row stores and releases dependent grids via PDL.
  if (aligned_ptr == nullptr || block_count < 0) {
    __syncthreads();
    ROUTER_PDL_RELEASE();
    return;
  }

  fence_acq_rel_gpu();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) st_relaxed_gpu_u32(done_cnt, 0u);
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  uint4* mask4 = reinterpret_cast<uint4*>(&sh.align.mask[0][0]);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int i = tid; i < (kMaxWords * 512) / 4; i += kThreads) {
    mask4[i] = z4;
  }
  __syncthreads();

  if constexpr (kTop == 6) {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 12;
      const uint4 r0 = ld_relaxed_gpu_u4(row);
      const uint2 r1 = ld_relaxed_gpu_u2(row + 4);
      const int eids[6] = {
          static_cast<int>(r0.x), static_cast<int>(r0.y), static_cast<int>(r0.z),
          static_cast<int>(r0.w), static_cast<int>(r1.x), static_cast<int>(r1.y)};
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 6; ++s) {
        const int local = eids[s] - first;
        const int at = t * 6 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  } else {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 6;
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int local = ld_relaxed_gpu_i32(row + s) - first;
        const int at = t * 3 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          sh.align.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&sh.align.mask[word][local], bit);
        } else {
          sh.align.route_local[at] = 0xFFFFu;
        }
      }
    }
  }
  __syncthreads();

  align_from_bitmask_coop<kTop, 16, kThreads, kMaxWords, false>(
      sh.align.mask, sh.align.route_local, sh.align.start, sh.align.wsum, &sh.align.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);
  __syncthreads();
  ROUTER_PDL_RELEASE();
}

// Narrow-expert (`experts <= 128`, DSpark) 1-warp/token (`kTokPerCta` in {4 (128T), 16 (512T)})
// `redux.sync.max.u32` + ILP-4 `float4` + cooperative `order=-1` (zero Stage 2, zero cand SMEM).
template <int kTop, int kTokPerCta, int kMaxWords>
__device__ __forceinline__ void router_route_align_redux_1w_e128_coop_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale,
    const uint32_t* __restrict__ live_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr) {
  constexpr int kThreads = kTokPerCta * 32;
  struct AlignBuf {
    uint32_t mask[kMaxWords][512];
    uint16_t route_local[kMaxWords * 32 * kTop];
    int32_t start[512];
    int32_t wsum[16];
    int32_t total_padded;
  };
  __shared__ AlignBuf al;
  __shared__ uint32_t s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * kTokPerCta + warp;
  const int e0 = lane * 4;

  const float4 bv = (e0 < experts)
                        ? __ldg(reinterpret_cast<const float4*>(bias_ptr) + lane)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  ROUTER_PDL_WAIT();

  if (aligned_ptr != nullptr && block_count >= 0) {
    int32_t* order_ptr = aligned_ptr + held;
    const int gid = static_cast<int>(blockIdx.x) * kThreads + tid;
    const int gstr = static_cast<int>(gridDim.x) * kThreads;
    if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
      int4* order4 = reinterpret_cast<int4*>(order_ptr);
      const int cap4 = capacity >> 2;
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int i = gid; i < cap4; i += gstr) {
        st_relaxed_gpu_i4(order4 + i, neg1);
      }
    } else {
      for (int i = gid; i < capacity; i += gstr) {
        st_relaxed_gpu_i32(order_ptr + i, -1);
      }
    }
  }

  if (tok < tokens) {
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t val[4] = {0u, 0u, 0u, 0u};
    if (e0 < experts) {
      const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
      const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n + e0;
      const float4 sum = router_reduce_splits_f4(row_base, sp_stride, splits);
      sc[0] = router_softplus_sqrt(sum.x);
      sc[1] = router_softplus_sqrt(sum.y);
      sc[2] = router_softplus_sqrt(sum.z);
      sc[3] = router_softplus_sqrt(sum.w);
      val[0] = f32_to_ordered_u32_nz(sc[0] + bv.x);
      val[1] = f32_to_ordered_u32_nz(sc[1] + bv.y);
      val[2] = f32_to_ordered_u32_nz(sc[2] + bv.z);
      val[3] = f32_to_ordered_u32_nz(sc[3] + bv.w);
    }

    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t lmax = max(max(val[0], val[1]), max(val[2], val[3]));
      const uint32_t best = router_redux_max_u32(lmax);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, lmax == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      int32_t win_e = 0;
      float win_sc = 0.0f;
      if (lane == wl) {
        if (val[0] == best)      { win_e = e0 + 0; win_sc = sc[0]; val[0] = 0u; }
        else if (val[1] == best) { win_e = e0 + 1; win_sc = sc[1]; val[1] = 0u; }
        else if (val[2] == best) { win_e = e0 + 2; win_sc = sc[2]; val[2] = 0u; }
        else                     { win_e = e0 + 3; win_sc = sc[3]; val[3] = 0u; }
      }
      win_e = __shfl_sync(0xFFFFFFFFu, win_e, wl);
      win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, wl);
      if (lane == s) {
        my_chosen = win_e;
        my_sc = win_sc;
      }
      wsum += win_sc;
    }

    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      if (block_count < 0) {
        const bool is_live = router_is_live_tok(live_ptr, tok, tokens);
        const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * kTop + lane, phys);
        st_relaxed_gpu_i32(aligned_ptr + static_cast<int64_t>(tok) * kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      } else {
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + lane, my_chosen);
        st_relaxed_gpu_i32(routes_ptr + static_cast<int64_t>(tok) * (2 * kTop) + kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      }
    }
  }

  // A route-only (`aligned_ptr == nullptr`) or direct `(ids, weights)` (`block_count < 0`) call
  // ends right after its row stores and releases dependent grids via PDL.
  if (aligned_ptr == nullptr || block_count < 0) {
    __syncthreads();
    ROUTER_PDL_RELEASE();
    return;
  }

  fence_acq_rel_gpu();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = atom_acq_rel_gpu_add_u32(done_cnt, 1u);
    const uint32_t last = (prev + 1u == static_cast<uint32_t>(gridDim.x)) ? 1u : 0u;
    if (last) st_relaxed_gpu_u32(done_cnt, 0u);
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  uint4* mask4 = reinterpret_cast<uint4*>(&al.mask[0][0]);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int i = tid; i < (kMaxWords * 512) / 4; i += kThreads) {
    mask4[i] = z4;
  }
  __syncthreads();

  if constexpr (kTop == 6) {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 12;
      const uint4 r0 = ld_relaxed_gpu_u4(row);
      const uint2 r1 = ld_relaxed_gpu_u2(row + 4);
      const int eids[6] = {
          static_cast<int>(r0.x), static_cast<int>(r0.y), static_cast<int>(r0.z),
          static_cast<int>(r0.w), static_cast<int>(r1.x), static_cast<int>(r1.y)};
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 6; ++s) {
        const int local = eids[s] - first;
        const int at = t * 6 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          al.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&al.mask[word][local], bit);
        } else {
          al.route_local[at] = 0xFFFFu;
        }
      }
    }
  } else {
    for (int t = tid; t < tokens; t += kThreads) {
      const int32_t* row = routes_ptr + static_cast<int64_t>(t) * 6;
      const int word = t >> 5;
      const uint32_t bit = 1u << (t & 31);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int local = ld_relaxed_gpu_i32(row + s) - first;
        const int at = t * 3 + s;
        if (static_cast<unsigned>(local) < static_cast<unsigned>(held)) {
          al.route_local[at] = static_cast<uint16_t>(local);
          atomicOr(&al.mask[word][local], bit);
        } else {
          al.route_local[at] = 0xFFFFu;
        }
      }
    }
  }
  __syncthreads();

  align_from_bitmask_coop<kTop, 16, kThreads, kMaxWords, false>(
      al.mask, al.route_local, al.start, al.wsum, &al.total_padded,
      aligned_ptr, tokens, capacity, block_count, held);
  __syncthreads();
  ROUTER_PDL_RELEASE();
}

#define DEFINE_GATE_GEMV(NAME, KM, KROWS)                                     \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME(                  \
      const __nv_bfloat16* __restrict__ input,                                \
      const __nv_bfloat16* __restrict__ weight,                               \
      float* __restrict__ logits,                                             \
      int32_t m,                                                              \
      int32_t n,                                                              \
      int32_t k) {                                                            \
    HLSE_PDL_CONSTANT(weight);                                            \
    router_gate_gemv_impl<KM, KROWS>(input, weight, logits, m, n, k);         \
  }

DEFINE_GATE_GEMV(router_gate_gemv_m1_r1, 1, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m1_r2, 1, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m1_r4, 1, 4)
DEFINE_GATE_GEMV(router_gate_gemv_m3_r1, 3, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m3_r2, 3, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m3_r4, 3, 4)
DEFINE_GATE_GEMV(router_gate_gemv_m4_r1, 4, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m4_r2, 4, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m4_r4, 4, 4)
DEFINE_GATE_GEMV(router_gate_gemv_m6_r1, 6, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m6_r2, 6, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m6_r4, 6, 4)
DEFINE_GATE_GEMV(router_gate_gemv_m8_r1, 8, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m8_r2, 8, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m8_r4, 8, 4)
DEFINE_GATE_GEMV(router_gate_gemv_m0_r1, 0, 1)
DEFINE_GATE_GEMV(router_gate_gemv_m0_r2, 0, 2)
DEFINE_GATE_GEMV(router_gate_gemv_m0_r4, 0, 4)
#undef DEFINE_GATE_GEMV

extern "C" __global__ void __launch_bounds__(128, 4) router_gate_mma_m16n8_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int32_t m,
    int32_t n,
    int32_t k) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_splitk_impl<16, 8>(input, weight, logits, m, n, k);
}

extern "C" __global__ void __launch_bounds__(128, 4) router_gate_mma_m16n16_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int32_t m,
    int32_t n,
    int32_t k) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_splitk_impl<16, 16>(input, weight, logits, m, n, k);
}

#define DEFINE_ROUTE_ALIGN(NAME, KTOP, KBM, KPL, KTH, KMW)                     \
  extern "C" __global__ void __launch_bounds__(KTH, 1) NAME(                   \
      const float* __restrict__ logits_ptr,                                    \
      const float* __restrict__ bias_ptr,                                      \
      int32_t* __restrict__ routes_ptr,                                        \
      int32_t* __restrict__ aligned_ptr,                                       \
      int32_t tokens,                                                          \
      int32_t experts,                                                         \
      int32_t first,                                                           \
      int32_t held,                                                            \
      int32_t capacity,                                                        \
      int32_t block_count,                                                     \
      float scale) {                                                           \
    HLSE_PDL_CONSTANT(bias_ptr);                                           \
    router_route_align_impl<KTOP, KBM, KPL, KTH, KMW>(                         \
        logits_ptr, bias_ptr, routes_ptr, aligned_ptr, tokens, experts, first, \
        held, capacity, block_count, scale);                                   \
  }

// Fused 1-CTA `route_align` for narrow E<=128 (1 warp/token, <=16 tokens) and
// wide 128 < E <= 512 (4 warps/token, <=8 tokens).
DEFINE_ROUTE_ALIGN(router_route_align_t6_e128_w1, 6, 16, 4, 512, 1)
DEFINE_ROUTE_ALIGN(router_route_align_t3_e128_w1, 3, 16, 4, 512, 1)
#undef DEFINE_ROUTE_ALIGN

#define DEFINE_ROUTE_ALIGN_4W(NAME, KTOP, KBM, KPT)                            \
  extern "C" __global__ void __launch_bounds__(512, 1) NAME(                   \
      const float* __restrict__ logits_ptr,                                    \
      const float* __restrict__ bias_ptr,                                      \
      int32_t* __restrict__ routes_ptr,                                        \
      int32_t* __restrict__ aligned_ptr,                                       \
      int32_t tokens,                                                          \
      int32_t experts,                                                         \
      int32_t first,                                                           \
      int32_t held,                                                            \
      int32_t capacity,                                                        \
      int32_t block_count,                                                     \
      float scale) {                                                           \
    HLSE_PDL_CONSTANT(bias_ptr);                                           \
    router_route_align_4warp_impl<KTOP, KBM, KPT>(                             \
        logits_ptr, bias_ptr, routes_ptr, aligned_ptr, tokens, experts, first, \
        held, capacity, block_count, scale);                                   \
  }

DEFINE_ROUTE_ALIGN_4W(router_route_align_4w_t6_e384, 6, 16, 3)
DEFINE_ROUTE_ALIGN_4W(router_route_align_4w_t6_e512, 6, 16, 4)
DEFINE_ROUTE_ALIGN_4W(router_route_align_4w_t3_e384, 3, 16, 3)
DEFINE_ROUTE_ALIGN_4W(router_route_align_4w_t3_e512, 3, 16, 4)
#undef DEFINE_ROUTE_ALIGN_4W

#define DEFINE_ROUTE(NAME, KTOP, KPL)                               \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME(        \
      const float* __restrict__ logits_ptr,                         \
      const float* __restrict__ bias_ptr,                           \
      int32_t* __restrict__ routes_ptr,                             \
      int32_t tokens,                                               \
      int32_t experts,                                              \
      float scale) {                                                \
    HLSE_PDL_CONSTANT(bias_ptr);                                \
    router_route_impl<KTOP, KPL>(                                   \
        logits_ptr, bias_ptr, routes_ptr, tokens, experts, scale);  \
  }

DEFINE_ROUTE(router_route_t6_e128, 6, 4)
DEFINE_ROUTE(router_route_t3_e128, 3, 4)
#undef DEFINE_ROUTE

#define DEFINE_ROUTE_4W(NAME, KTOP, KPT)                            \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME(        \
      const float* __restrict__ logits_ptr,                         \
      const float* __restrict__ bias_ptr,                           \
      int32_t* __restrict__ routes_ptr,                             \
      int32_t tokens,                                               \
      int32_t experts,                                              \
      float scale) {                                                \
    HLSE_PDL_CONSTANT(bias_ptr);                                \
    router_route_4warp_impl<KTOP, KPT>(                             \
        logits_ptr, bias_ptr, routes_ptr, tokens, experts, scale);  \
  }

DEFINE_ROUTE_4W(router_route_t6_e384, 6, 3)
DEFINE_ROUTE_4W(router_route_t6_e512, 6, 4)
DEFINE_ROUTE_4W(router_route_t3_e384, 3, 3)
DEFINE_ROUTE_4W(router_route_t3_e512, 3, 4)
#undef DEFINE_ROUTE_4W

extern "C" __global__ void __launch_bounds__(512, 1) router_align_t6_bm16(
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count) {
  router_align_impl<6, 16>(routes_ptr, aligned_ptr, tokens, first, held, capacity, block_count);
}

extern "C" __global__ void __launch_bounds__(512, 1) router_align_t3_bm16(
    const int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ aligned_ptr,
    int32_t tokens,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count) {
  router_align_impl<3, 16>(routes_ptr, aligned_ptr, tokens, first, held, capacity, block_count);
}

#define DEFINE_GATE_ROUTE_ALIGN_M16N64(NAME, KTOP, KMAXVECS)                                      \
  extern "C" __global__ void __launch_bounds__(256, 3) NAME(                                      \
      const __nv_bfloat16* __restrict__ input,                                                    \
      const __nv_bfloat16* __restrict__ weight,                                                   \
      const float* __restrict__ bias_ptr,                                                         \
      float* __restrict__ partials,                                                               \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t m,                                                                                  \
      int32_t experts,                                                                            \
      int32_t k,                                                                                  \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      int32_t n_pad,                                                                              \
      int32_t slabs_per_split,                                                                    \
      int32_t splits,                                                                             \
      float scale) {                                                                              \
    HLSE_PDL_CONSTANT(weight);                                                                \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_gate_route_align_m16n64_impl<KTOP, KMAXVECS>(                                          \
        input, weight, bias_ptr, partials, done_cnt, routes_ptr, aligned_ptr, m, experts, k,      \
        first, held, capacity, block_count, n_pad, slabs_per_split, splits, scale);               \
  }

DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t6_e128, 6, 1)
DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t6_e384, 6, 3)
DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t6_e512, 6, 4)
DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t3_e128, 3, 1)
DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t3_e384, 3, 3)
DEFINE_GATE_ROUTE_ALIGN_M16N64(router_gate_route_align_m16n64_t3_e512, 3, 4)
#undef DEFINE_GATE_ROUTE_ALIGN_M16N64

extern "C" __global__ void __launch_bounds__(128, 4) router_gate_mma_m16n32_sk_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_sk_impl<16, 32>(input, weight, partials, counters, m, n, k, n_pad, slabs_per_split);
}

extern "C" __global__ void __launch_bounds__(128, 4) router_gate_mma_m32n32_sk_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_sk_impl<32, 32>(input, weight, partials, counters, m, n, k, n_pad, slabs_per_split);
}

extern "C" __global__ void __launch_bounds__(256, 3) router_gate_mma_m64n32_sk_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_sk_impl<64, 32>(input, weight, partials, counters, m, n, k, n_pad, slabs_per_split);
}

extern "C" __global__ void __launch_bounds__(256, 2) router_gate_mma_m64n64_sk_f32(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
  HLSE_PDL_CONSTANT(weight);
  router_gate_mma_sk_impl<64, 64>(input, weight, partials, counters, m, n, k, n_pad, slabs_per_split);
}

#define DEFINE_ROUTE_ALIGN_MULTI_SK_4W(NAME, KTOP, KPT, KMW)                                      \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME(                                      \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale) {                                                                              \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_route_align_multi_sk_4w_impl<KTOP, KPT, KMW>(                                          \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale);                                               \
  }

DEFINE_ROUTE_ALIGN_MULTI_SK_4W(router_route_align_sk_4w_t6_e384_mw2, 6, 3, 2)
DEFINE_ROUTE_ALIGN_MULTI_SK_4W(router_route_align_sk_4w_t6_e512_mw2, 6, 4, 2)
DEFINE_ROUTE_ALIGN_MULTI_SK_4W(router_route_align_sk_4w_t3_e384_mw2, 3, 3, 2)
DEFINE_ROUTE_ALIGN_MULTI_SK_4W(router_route_align_sk_4w_t3_e512_mw2, 3, 4, 2)
#undef DEFINE_ROUTE_ALIGN_MULTI_SK_4W

#define DEFINE_ROUTE_ALIGN_MULTI_SK_1W(NAME, KTOP, KMW)                                           \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME(                                      \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale) {                                                                              \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_route_align_multi_sk_1w_impl<KTOP, KMW>(                                               \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale);                                               \
  }

DEFINE_ROUTE_ALIGN_MULTI_SK_1W(router_route_align_sk_1w_t6_e128_mw2, 6, 2)
DEFINE_ROUTE_ALIGN_MULTI_SK_1W(router_route_align_sk_1w_t3_e128_mw2, 3, 2)
#undef DEFINE_ROUTE_ALIGN_MULTI_SK_1W

#define DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W(NAME, KTOP, KPT)                                       \
  extern "C" __global__ void __launch_bounds__(512, 2) NAME(                                      \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale) {                                                                              \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_route_align_multi_sk_16w_4w_impl<KTOP, KPT, kMaxAlignWords>(                           \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale);                                               \
  }

DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W(router_route_align_sk_16w_t6_e384_mw10, 6, 3)
DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W(router_route_align_sk_16w_t6_e512_mw10, 6, 4)
DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W(router_route_align_sk_16w_t3_e384_mw10, 3, 3)
DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W(router_route_align_sk_16w_t3_e512_mw10, 3, 4)
#undef DEFINE_ROUTE_ALIGN_MULTI_SK_16W_4W

#define DEFINE_ROUTE_ALIGN_MULTI_SK_16W_1W(NAME, KTOP)                                            \
  extern "C" __global__ void __launch_bounds__(512, 2) NAME(                                      \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale) {                                                                              \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_route_align_multi_sk_16w_1w_impl<KTOP, kMaxAlignWords>(                                \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale);                                               \
  }

DEFINE_ROUTE_ALIGN_MULTI_SK_16W_1W(router_route_align_sk_16w_t6_e128_mw10, 6)
DEFINE_ROUTE_ALIGN_MULTI_SK_16W_1W(router_route_align_sk_16w_t3_e128_mw10, 3)
#undef DEFINE_ROUTE_ALIGN_MULTI_SK_16W_1W

#define DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8(NAME, KTOP, KE384)                                       \
  extern "C" __global__ void __launch_bounds__(512, 1) NAME(                                      \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale,                                                                                \
      const uint32_t* __restrict__ /*live_ptr*/,                                                  \
      const uint32_t* __restrict__ /*slots_ptr*/,                                                 \
      int64_t* __restrict__ /*load_ptr*/) {                                                       \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    router_route_align_redux_1cta_m8_impl<KTOP, KE384>(                                           \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale);                                               \
  }

DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8(router_route_align_sk_redux_1cta_t6_e384, 6, true)
DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8(router_route_align_sk_redux_1cta_t6_e512, 6, false)
DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8(router_route_align_sk_redux_1cta_t3_e384, 3, true)
DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8(router_route_align_sk_redux_1cta_t3_e512, 3, false)
#undef DEFINE_ROUTE_ALIGN_REDUX_1CTA_M8

#define DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(NAME, KTOP, KTPC, KMW, KE384)                            \
  extern "C" __global__ void __launch_bounds__((KTPC) * 128, ((KTPC) == 1 ? 4 : 1)) NAME(         \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale,                                                                                \
      const uint32_t* __restrict__ live_ptr,                                                      \
      const uint32_t* __restrict__ slots_ptr,                                                     \
      int64_t* __restrict__ load_ptr) {                                                           \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    HLSE_PDL_CONSTANT(slots_ptr);                                                             \
    router_route_align_redux_4w_coop_impl<KTOP, KTPC, KMW, KE384>(                                \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale, live_ptr, slots_ptr, load_ptr);                \
  }

DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t6_e384_mw2, 6, 1, 2, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t6_e512_mw2, 6, 1, 2, false)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t3_e384_mw2, 3, 1, 2, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t3_e512_mw2, 3, 1, 2, false)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t6_e384_mw10, 6, 1, kMaxAlignWords, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t6_e512_mw10, 6, 1, kMaxAlignWords, false)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t3_e384_mw10, 3, 1, kMaxAlignWords, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_1t_t3_e512_mw10, 3, 1, kMaxAlignWords, false)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_4t_t6_e384_mw10, 6, 4, kMaxAlignWords, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_4t_t6_e512_mw10, 6, 4, kMaxAlignWords, false)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_4t_t3_e384_mw10, 3, 4, kMaxAlignWords, true)
DEFINE_ROUTE_ALIGN_REDUX_4W_COOP(router_route_align_sk_redux_4w_4t_t3_e512_mw10, 3, 4, kMaxAlignWords, false)
#undef DEFINE_ROUTE_ALIGN_REDUX_4W_COOP

#define DEFINE_ROUTE_ALIGN_REDUX_1W_E128(NAME, KTOP, KTPC, KMW)                                   \
  extern "C" __global__ void __launch_bounds__((KTPC) * 32, ((KTPC) == 4 ? 4 : 1)) NAME(          \
      const float* __restrict__ data_ptr,                                                         \
      const float* __restrict__ bias_ptr,                                                         \
      uint32_t* __restrict__ done_cnt,                                                            \
      int32_t* __restrict__ routes_ptr,                                                           \
      int32_t* __restrict__ aligned_ptr,                                                          \
      int32_t tokens,                                                                             \
      int32_t experts,                                                                            \
      int32_t stride_n,                                                                           \
      int32_t splits,                                                                             \
      int32_t first,                                                                              \
      int32_t held,                                                                               \
      int32_t capacity,                                                                           \
      int32_t block_count,                                                                        \
      float scale,                                                                                \
      const uint32_t* __restrict__ live_ptr,                                                      \
      const uint32_t* __restrict__ slots_ptr,                                                     \
      int64_t* __restrict__ load_ptr) {                                                           \
    HLSE_PDL_CONSTANT(bias_ptr);                                                              \
    HLSE_PDL_CONSTANT(slots_ptr);                                                             \
    router_route_align_redux_1w_e128_coop_impl<KTOP, KTPC, KMW>(                                  \
        data_ptr, bias_ptr, done_cnt, routes_ptr, aligned_ptr, tokens, experts, stride_n, splits, \
        first, held, capacity, block_count, scale, live_ptr, slots_ptr, load_ptr);                \
  }

DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_4t_t6_mw2, 6, 4, 2)
DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_4t_t3_mw2, 3, 4, 2)
DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_4t_t6_mw10, 6, 4, kMaxAlignWords)
DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_4t_t3_mw10, 3, 4, kMaxAlignWords)
DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_16t_t6_mw10, 6, 16, kMaxAlignWords)
DEFINE_ROUTE_ALIGN_REDUX_1W_E128(router_route_align_sk_redux_1w_e128_16t_t3_mw10, 3, 16, kMaxAlignWords)
#undef DEFINE_ROUTE_ALIGN_REDUX_1W_E128

// Compact (< 1 KiB SMEM, zero alignment bitmask) split-K reduce + top-k direct staging into
// DeepGEMM MegaMoE's `input_topk_idx_buffer` (i64) and `input_topk_weights_buffer` (f32) with
// `live_ptr` padding-row masking (`-1, 0.0f`), supporting arbitrary `tokens` up to
// `kMaxPartialFloats / n_pad` (eliminating the `320`-token cliff and `mega_moe_stage_inputs`).
template <int kTop, int kTokPerCta, bool kE384>
__device__ __forceinline__ void router_route_mega_sk_4w_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    const uint32_t* __restrict__ live_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr,
    int64_t* __restrict__ dst_idx_ptr,
    float* __restrict__ dst_weights_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t tok_base,
    int32_t total_tokens,
    float scale) {
  constexpr int kCand = (kE384 ? 3 : 4) * kTop;
  __shared__ uint32_t s_cand_val[kTokPerCta][kCand];
  __shared__ int32_t s_cand_e[kTokPerCta][kCand];
  __shared__ float s_cand_sc[kTokPerCta][kCand];

  const int tid = threadIdx.x;
  const int sub_tok = tid >> 7;
  const int sub_tid = tid & 127;
  const int sub_warp = sub_tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * kTokPerCta + sub_tok;
  const int e0 = sub_tid * 4;

  const float4 bv = (e0 < experts)
                        ? __ldg(reinterpret_cast<const float4*>(bias_ptr) + sub_tid)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  ROUTER_PDL_WAIT();

  if (tok < tokens && (!kE384 || sub_warp < 3)) {
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t val[4] = {0u, 0u, 0u, 0u};
    if (e0 < experts) {
      const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
      const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n + e0;
      const float4 sum = router_reduce_splits_f4(row_base, sp_stride, splits);
      sc[0] = router_softplus_sqrt(sum.x);
      sc[1] = router_softplus_sqrt(sum.y);
      sc[2] = router_softplus_sqrt(sum.z);
      sc[3] = router_softplus_sqrt(sum.w);
      val[0] = f32_to_ordered_u32_nz(sc[0] + bv.x);
      val[1] = f32_to_ordered_u32_nz(sc[1] + bv.y);
      val[2] = f32_to_ordered_u32_nz(sc[2] + bv.z);
      val[3] = f32_to_ordered_u32_nz(sc[3] + bv.w);
    }
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t lmax = max(max(val[0], val[1]), max(val[2], val[3]));
      const uint32_t best = router_redux_max_u32(lmax);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, lmax == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      int32_t win_e = 0;
      float win_sc = 0.0f;
      if (lane == wl) {
        if (val[0] == best)      { win_e = e0 + 0; win_sc = sc[0]; val[0] = 0u; }
        else if (val[1] == best) { win_e = e0 + 1; win_sc = sc[1]; val[1] = 0u; }
        else if (val[2] == best) { win_e = e0 + 2; win_sc = sc[2]; val[2] = 0u; }
        else                     { win_e = e0 + 3; win_sc = sc[3]; val[3] = 0u; }
      }
      win_e = __shfl_sync(0xFFFFFFFFu, win_e, wl);
      win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, wl);
      if (lane == s) {
        s_cand_val[sub_tok][sub_warp * kTop + s] = best;
        s_cand_e[sub_tok][sub_warp * kTop + s] = win_e;
        s_cand_sc[sub_tok][sub_warp * kTop + s] = win_sc;
      }
    }
  }
  __syncthreads();

  if (tok < tokens && sub_warp == 0) {
    uint32_t my_val = (lane < kCand) ? s_cand_val[sub_tok][lane] : 0u;
    int32_t my_ce = (lane < kCand) ? s_cand_e[sub_tok][lane] : 0;
    float my_csc = (lane < kCand) ? s_cand_sc[sub_tok][lane] : 0.0f;
    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t best = router_redux_max_u32(my_val);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, my_val == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      const int32_t we = __shfl_sync(0xFFFFFFFFu, my_ce, wl);
      const float ws = __shfl_sync(0xFFFFFFFFu, my_csc, wl);
      if (lane == wl) my_val = 0u;
      if (lane == s) { my_chosen = we; my_sc = ws; }
      wsum += ws;
    }
    if (lane < kTop) {
      const bool is_live = router_is_live_tok(live_ptr, tok_base + tok, total_tokens);
      const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
      const float inv_scale = scale / (wsum + 1e-20f);
      const int64_t off = static_cast<int64_t>(tok) * kTop + lane;
      dst_idx_ptr[off] = is_live ? static_cast<int64_t>(phys) : -1ll;
      dst_weights_ptr[off] = is_live ? (my_sc * inv_scale) : 0.0f;
    }
  }

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

template <int kTop, int kTokPerCta>
__device__ __forceinline__ void router_route_mega_sk_1w_e128_impl(
    const float* __restrict__ data_ptr,
    const float* __restrict__ bias_ptr,
    const uint32_t* __restrict__ live_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr,
    int64_t* __restrict__ dst_idx_ptr,
    float* __restrict__ dst_weights_ptr,
    int32_t tokens,
    int32_t experts,
    int32_t stride_n,
    int32_t splits,
    int32_t tok_base,
    int32_t total_tokens,
    float scale) {
  const int tid = threadIdx.x;
  const int sub_tok = tid >> 5;
  const int lane = tid & 31;
  const int tok = static_cast<int>(blockIdx.x) * kTokPerCta + sub_tok;
  const int e0 = lane * 4;

  const float4 bv = (e0 < experts)
                        ? __ldg(reinterpret_cast<const float4*>(bias_ptr) + lane)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  ROUTER_PDL_WAIT();

  if (tok < tokens) {
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t val[4] = {0u, 0u, 0u, 0u};
    if (e0 < experts) {
      const int64_t sp_stride = static_cast<int64_t>(tokens) * stride_n;
      const float* row_base = data_ptr + static_cast<int64_t>(tok) * stride_n + e0;
      const float4 sum = router_reduce_splits_f4(row_base, sp_stride, splits);
      sc[0] = router_softplus_sqrt(sum.x);
      sc[1] = router_softplus_sqrt(sum.y);
      sc[2] = router_softplus_sqrt(sum.z);
      sc[3] = router_softplus_sqrt(sum.w);
      val[0] = f32_to_ordered_u32_nz(sc[0] + bv.x);
      val[1] = f32_to_ordered_u32_nz(sc[1] + bv.y);
      val[2] = f32_to_ordered_u32_nz(sc[2] + bv.z);
      val[3] = f32_to_ordered_u32_nz(sc[3] + bv.w);
    }
    int32_t my_chosen = 0;
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      const uint32_t lmax = max(max(val[0], val[1]), max(val[2], val[3]));
      const uint32_t best = router_redux_max_u32(lmax);
      const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, lmax == best);
      const int wl = __ffs(static_cast<int>(wmask)) - 1;
      int32_t win_e = 0;
      float win_sc = 0.0f;
      if (lane == wl) {
        if (val[0] == best)      { win_e = e0 + 0; win_sc = sc[0]; val[0] = 0u; }
        else if (val[1] == best) { win_e = e0 + 1; win_sc = sc[1]; val[1] = 0u; }
        else if (val[2] == best) { win_e = e0 + 2; win_sc = sc[2]; val[2] = 0u; }
        else                     { win_e = e0 + 3; win_sc = sc[3]; val[3] = 0u; }
      }
      win_e = __shfl_sync(0xFFFFFFFFu, win_e, wl);
      win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, wl);
      if (lane == s) {
        my_chosen = win_e;
        my_sc = win_sc;
      }
      wsum += win_sc;
    }
    if (lane < kTop) {
      const bool is_live = router_is_live_tok(live_ptr, tok_base + tok, total_tokens);
      const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
      const float inv_scale = scale / (wsum + 1e-20f);
      const int64_t off = static_cast<int64_t>(tok) * kTop + lane;
      dst_idx_ptr[off] = is_live ? static_cast<int64_t>(phys) : -1ll;
      dst_weights_ptr[off] = is_live ? (my_sc * inv_scale) : 0.0f;
    }
  }

  __syncthreads();
  ROUTER_PDL_RELEASE();
}

#define DEFINE_ROUTE_MEGA_4W(NAME, KTOP, KTPC, KE384)                                            \
  extern "C" __global__ void __launch_bounds__((KTPC) * 128, ((KTPC) == 1 ? 4 : 1)) NAME(        \
      const float* __restrict__ data_ptr,                                                        \
      const float* __restrict__ bias_ptr,                                                        \
      const uint32_t* __restrict__ live_ptr,                                                     \
      const uint32_t* __restrict__ slots_ptr,                                                    \
      int64_t* __restrict__ load_ptr,                                                            \
      int64_t* __restrict__ dst_idx_ptr,                                                         \
      float* __restrict__ dst_weights_ptr,                                                       \
      int32_t tokens,                                                                            \
      int32_t experts,                                                                           \
      int32_t stride_n,                                                                          \
      int32_t splits,                                                                            \
      int32_t tok_base,                                                                          \
      int32_t total_tokens,                                                                      \
      float scale) {                                                                             \
    HLSE_PDL_CONSTANT(bias_ptr);                                                                 \
    HLSE_PDL_CONSTANT(slots_ptr);                                                                \
    router_route_mega_sk_4w_impl<KTOP, KTPC, KE384>(                                             \
        data_ptr, bias_ptr, live_ptr, slots_ptr, load_ptr, dst_idx_ptr, dst_weights_ptr, tokens, \
        experts, stride_n, splits, tok_base, total_tokens, scale);                               \
  }

DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_1t_t6_e384, 6, 1, true)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_1t_t6_e512, 6, 1, false)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_1t_t3_e384, 3, 1, true)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_1t_t3_e512, 3, 1, false)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_4t_t6_e384, 6, 4, true)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_4t_t6_e512, 6, 4, false)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_4t_t3_e384, 3, 4, true)
DEFINE_ROUTE_MEGA_4W(router_route_mega_sk_4w_4t_t3_e512, 3, 4, false)
#undef DEFINE_ROUTE_MEGA_4W

#define DEFINE_ROUTE_MEGA_1W_E128(NAME, KTOP, KTPC)                                              \
  extern "C" __global__ void __launch_bounds__((KTPC) * 32, 4) NAME(                             \
      const float* __restrict__ data_ptr,                                                        \
      const float* __restrict__ bias_ptr,                                                        \
      const uint32_t* __restrict__ live_ptr,                                                     \
      const uint32_t* __restrict__ slots_ptr,                                                    \
      int64_t* __restrict__ load_ptr,                                                            \
      int64_t* __restrict__ dst_idx_ptr,                                                         \
      float* __restrict__ dst_weights_ptr,                                                       \
      int32_t tokens,                                                                            \
      int32_t experts,                                                                           \
      int32_t stride_n,                                                                          \
      int32_t splits,                                                                            \
      int32_t tok_base,                                                                          \
      int32_t total_tokens,                                                                      \
      float scale) {                                                                             \
    HLSE_PDL_CONSTANT(bias_ptr);                                                                 \
    HLSE_PDL_CONSTANT(slots_ptr);                                                                \
    router_route_mega_sk_1w_e128_impl<KTOP, KTPC>(                                               \
        data_ptr, bias_ptr, live_ptr, slots_ptr, load_ptr, dst_idx_ptr, dst_weights_ptr, tokens, \
        experts, stride_n, splits, tok_base, total_tokens, scale);                               \
  }

DEFINE_ROUTE_MEGA_1W_E128(router_route_mega_sk_1w_e128_4t_t6, 6, 4)
DEFINE_ROUTE_MEGA_1W_E128(router_route_mega_sk_1w_e128_4t_t3, 3, 4)
#undef DEFINE_ROUTE_MEGA_1W_E128

// ============================================================================
// 7b. Low-Batch (`1 <= M <= 8`) Early-Release Cluster Split-K Router MMA +
//     One-Cluster Fused Gate-Route (`sgl-nvidia-mega` `gate_route` + `gate_route_early`)
// ============================================================================
//
// Zero TMEM and small SMEM (`36 KiB` target MMA with its staged weight slice, a few KiB for
// the draft MMA and the route), safe on both the main stream
// (`phase = 2` alongside started `SharedOverlap`) and the branch stream (`phase = 0`):
// 1. `router_mma_cluster_early_impl`: `TILE_N=16 x TILE_M=8`, `m16n8k16` directly from
//    register-resident weights preloaded before `griddepcontrol.wait`, early PDL release right
//    after issuing static weight loads, per-chunk FP32 accumulation (exact `m=1..8` slice
//    invariance), DSMEM `st.async` cluster reduce-scatter into final `[M, N]` logits (no global
//    split-K partials), and in-kernel zeroing of `counters[0..kCounters)` (no `cudaMemsetAsync`).
//    The target's form (`kBlockWarps = 8` over `kWarps = 2` MMA warps) takes sgl-nvidia-mega's
//    launch shape (120 CTAs x 256 threads, clusters of 5): all 8 warps copy the CTA's whole
//    weight slice into shared memory with `cp.async` before the release, so no weight load is
//    left after the wait, and the 2 MMA warps then run the same 8-slab accumulation chains
//    from shared memory. The splits, the slab order of each chain and the reduction tree are
//    those of the register form, so the logits are the same bits.
// 2. `router_gate_route_cluster_impl`: `grid = cluster = M` (`1-8` CTAs), `block = kExperts`
//    (`1` expert/thread), preloads static `bias` and initializes CTA 0's `mbarrier` + split
//    relaxed `barrier.cluster.arrive` before `griddepcontrol.wait`; selects top-k via hardware
//    `redux.sync.max/min.u32` (exact `router_softplus_sqrt` + lowest-index tie-break), releases
//    downstream `ExpertUp` right after row top-k (avoiding SM contention ahead of `SharedOverlap`
//    while still hiding `aligned` build latency), sends remote row IDs to CTA 0 via DSMEM
//    `st.async`, overlaps `order`/`blocks` `-1` fills on warps `1..`, and emits exact `Grouping`
//    (`tile = 16`) via presence/row bitmasks with zero prefix-sum scans.

struct RouterWords8 {
  uint32_t w[8];
};

__device__ __forceinline__ uint32_t router_smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t router_mapa_cluster(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

__device__ __forceinline__ uint32_t router_cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void router_load_weight_k64_direct(
    RouterWords8& r, const __nv_bfloat16* ptr) {
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    asm volatile("ld.global.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(r.w[2 * s + 0])
                 : "l"(ptr + s * 16));
    asm volatile("ld.global.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(r.w[2 * s + 1])
                 : "l"(ptr + s * 16 + 8));
  }
}

__device__ __forceinline__ void router_load_input_k64_direct(
    RouterWords8& r, const __nv_bfloat16* ptr) {
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(r.w[2 * s + 0]) : "l"(ptr + s * 16));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(r.w[2 * s + 1]) : "l"(ptr + s * 16 + 8));
  }
}

__device__ __forceinline__ void router_mma_slab_accum(
    float (&acc)[4], const RouterWords8 (&w)[2], const RouterWords8& x) {
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(w[0].w[2 * s]),
          "r"(w[1].w[2 * s]),
          "r"(w[0].w[2 * s + 1]),
          "r"(w[1].w[2 * s + 1]),
          "r"(x.w[2 * s]),
          "r"(x.w[2 * s + 1]));
  }
}

// 0-bit exact match to `router_gate_mma_m16n32_sk_f32` (`splits = 10`, `slabs = 8`, 4-way
// `router_reduce_splits_f4` reduction order) for `N = 384` and `router_gate_route_align_m16n64`
// (`splits = 20`, `slabs = 4`, sequential `0..19` reduction order) for `N = 128`.
// The 32-bit words of one 64-element slab of a weight row staged in shared memory, in the
// register form's order (`router_load_weight_k64_direct`).
__device__ __forceinline__ void router_load_weight_k64_shared(
    RouterWords8& r, const __nv_bfloat16* ptr) {
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    r.w[2 * s + 0] = *reinterpret_cast<const uint32_t*>(ptr + s * 16);
    r.w[2 * s + 1] = *reinterpret_cast<const uint32_t*>(ptr + s * 16 + 8);
  }
}

// `kWarps` MMA warps per CTA, each one split of `kSlabs` slabs accumulated in slab order;
// `kBlockWarps > kWarps` stages the CTA's weight slice in shared memory with every warp (the
// staged form), else the MMA warps preload `kPreload` slabs into registers (the register form).
template <int kN, int kK, int kWarps, int kCluster, int kPreload, bool kFourWaySum,
          int kBlockWarps = kWarps>
__device__ __forceinline__ void router_mma_cluster_early_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    uint32_t* __restrict__ counters,
    int32_t num_tokens) {
  constexpr int kTileN = 16;
  constexpr int kTileM = 8;
  constexpr int kNumOutputs = kTileM * kTileN;      // 128
  constexpr int kNumSplits = kWarps * kCluster;     // 10 (target) or 20 (draft)
  constexpr int kSlabs = (kK / 64) / kNumSplits;    // 8 (target) or 4 (draft)
  constexpr int kBlockSize = kBlockWarps * 32;
  constexpr int kSlice = (kNumOutputs + kCluster - 1) / kCluster;
  constexpr bool kStaged = kBlockWarps > kWarps;
  static_assert(kBlockWarps >= kWarps, "the MMA warps are the block's first warps");
  // Staged weight rows: one split's `kSlabs * 64` elements of a row, padded by 8 elements
  // (16 B) so a warp's fragment loads (row g, word t + 8 s) fall in 32 distinct banks.
  constexpr int kStagePitch = kSlabs * 64 + 8;
  constexpr int kStageChunks = kSlabs * 64 * 2 / 16;  // 16-byte copies per staged row

  __shared__ __align__(16) float s_inbox[kCluster][kWarps][kSlice];
  __shared__ __align__(16) float s_local[kWarps][kNumOutputs];
  __shared__ __align__(8) uint64_t s_bar;
  __shared__ __align__(16) __nv_bfloat16 s_w[kStaged ? kWarps : 1][kStaged ? kTileN : 1]
                                            [kStaged ? kStagePitch : 1];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane_id = tid & 31u;
  const uint32_t g = lane_id >> 2;
  const uint32_t t = lane_id & 3u;
  const uint32_t rank = blockIdx.x % kCluster;
  const uint32_t tile = blockIdx.x / kCluster;
  const uint32_t split = rank * kWarps + warp_id;
  const uint32_t k_begin = split * kSlabs * 64u;

  // Preload static weights before `griddepcontrol.wait`: the staged form copies the CTA's
  // whole slice into shared memory with every thread; the register form loads `kPreload` slabs
  // into registers and warms any remaining slabs into L2.
  const __nv_bfloat16* w_row =
      weight + static_cast<int64_t>(tile * kTileN + g) * kK + k_begin + t * 2u;
  RouterWords8 w_reg[kStaged ? 1 : kPreload][2];
  if constexpr (kStaged) {
    for (uint32_t i = tid; i < static_cast<uint32_t>(kWarps * kTileN * kStageChunks);
         i += kBlockSize) {
      const uint32_t w = i / (kTileN * kStageChunks);
      const uint32_t r = i / kStageChunks % kTileN;
      const uint32_t c16 = i % kStageChunks;
      const uint32_t w_split = rank * kWarps + w;
      cp_async_cg_16(&s_w[w][r][c16 * 8u],
                     weight + static_cast<int64_t>(tile * kTileN + r) * kK +
                         w_split * kSlabs * 64u + c16 * 8u);
    }
    cp_async_commit();
  } else {
#pragma unroll
    for (int c = 0; c < kPreload; ++c) {
      router_load_weight_k64_direct(w_reg[c][0], w_row + c * 64u);
      router_load_weight_k64_direct(w_reg[c][1], w_row + 8 * kK + c * 64u);
    }
    if constexpr (kSlabs > kPreload) {
      if (t == 0u) {
#pragma unroll
        for (int c = kPreload; c < kSlabs; ++c) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"(w_row + c * 64u));
          asm volatile("prefetch.global.L2 [%0];" :: "l"(w_row + 8 * kK + c * 64u));
        }
      }
    }
  }

  // Early PDL release: launch `gate_route` immediately so its pre-wait prologue overlaps this GEMM.
  ROUTER_PDL_RELEASE();

  if (tid == 0u) {
    const uint32_t bar = router_smem_addr(&s_bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint32_t slice =
        min(static_cast<uint32_t>(kSlice), static_cast<uint32_t>(kNumOutputs) - rank * kSlice);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(static_cast<uint32_t>(kCluster * kWarps) * slice * 4u)
                 : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  ROUTER_PDL_WAIT();

  if (counters != nullptr && blockIdx.x == 0 && tid < static_cast<uint32_t>(kCounters)) {
    st_relaxed_gpu_u32(counters + tid, 0u);
  }

  const uint32_t tok_idx = min(g, static_cast<uint32_t>(num_tokens - 1));
  const __nv_bfloat16* x_row = input + static_cast<int64_t>(tok_idx) * kK + k_begin + t * 2u;

  if constexpr (kStaged) {
    // The staged slice is complete and visible to the block; the MMA warps then accumulate
    // their split's slabs in order, the input slab after next loading beside each MMA slab.
    cp_async_wait<0>();
    __syncthreads();
    if (warp_id < static_cast<uint32_t>(kWarps)) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      RouterWords8 x_cur;
      router_load_input_k64_direct(x_cur, x_row);
#pragma unroll
      for (int c = 0; c < kSlabs; ++c) {
        RouterWords8 x_nxt;
        if (c + 1 < kSlabs) {
          router_load_input_k64_direct(x_nxt, x_row + (c + 1) * 64u);
        }
        RouterWords8 w_cur[2];
        router_load_weight_k64_shared(w_cur[0], &s_w[warp_id][g][c * 64 + t * 2]);
        router_load_weight_k64_shared(w_cur[1], &s_w[warp_id][g + 8][c * 64 + t * 2]);
        router_mma_slab_accum(acc, w_cur, x_cur);
        x_cur = x_nxt;
      }
      *reinterpret_cast<float4*>(&s_local[warp_id][lane_id * 4u]) =
          make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
  } else {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    RouterWords8 x_cur;
    router_load_input_k64_direct(x_cur, x_row);
#pragma unroll
    for (int c = 0; c < kPreload; ++c) {
      RouterWords8 x_nxt;
      if (c + 1 < kSlabs) {
        router_load_input_k64_direct(x_nxt, x_row + (c + 1) * 64u);
      }
      router_mma_slab_accum(acc, w_reg[c], x_cur);
      x_cur = x_nxt;
    }
    if constexpr (kSlabs > kPreload) {
      RouterWords8 w_cur[2];
      router_load_weight_k64_direct(w_cur[0], w_row + kPreload * 64u);
      router_load_weight_k64_direct(w_cur[1], w_row + 8 * kK + kPreload * 64u);
#pragma unroll
      for (int c = kPreload; c < kSlabs; ++c) {
        RouterWords8 w_nxt[2];
        RouterWords8 x_nxt;
        if (c + 1 < kSlabs) {
          router_load_weight_k64_direct(w_nxt[0], w_row + (c + 1) * 64u);
          router_load_weight_k64_direct(w_nxt[1], w_row + 8 * kK + (c + 1) * 64u);
          router_load_input_k64_direct(x_nxt, x_row + (c + 1) * 64u);
        }
        router_mma_slab_accum(acc, w_cur, x_cur);
        w_cur[0] = w_nxt[0];
        w_cur[1] = w_nxt[1];
        x_cur = x_nxt;
      }
    }

    *reinterpret_cast<float4*>(&s_local[warp_id][lane_id * 4u]) =
        make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

  const uint32_t bar = router_smem_addr(&s_bar);
  for (uint32_t o = tid; o < kNumOutputs; o += kBlockSize) {
    const uint32_t dst = o / kSlice;
    const uint32_t off = o % kSlice;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const uint32_t addr = router_smem_addr(&s_inbox[rank][w][off]);
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
          :: "r"(router_mapa_cluster(addr, dst)),
             "f"(s_local[w][o]),
             "r"(router_mapa_cluster(bar, dst))
          : "memory");
    }
  }
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" :: "r"(bar)
      : "memory");

  float* const out_tile = logits + tile * kTileN;
  const uint32_t slice =
      min(static_cast<uint32_t>(kSlice), static_cast<uint32_t>(kNumOutputs) - rank * kSlice);
  for (uint32_t o = tid; o < slice; o += kBlockSize) {
    float p[kNumSplits];
#pragma unroll
    for (int r = 0; r < kCluster; ++r) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        p[r * kWarps + w] = s_inbox[r][w][o];
      }
    }
    float sum = 0.0f;
    if constexpr (kFourWaySum) {
      // Exact 4-way split reduction order of `router_reduce_splits_f4` (`splits = 10`).
      float s0 = 0.0f;
      float s1 = 0.0f;
      float s2 = 0.0f;
      float s3 = 0.0f;
      s0 += p[0];
      s1 += p[1];
      s2 += p[2];
      s3 += p[3];
      s0 += p[4];
      s1 += p[5];
      s2 += p[6];
      s3 += p[7];
      sum = (s0 + s1) + (s2 + s3);
      sum += p[8];
      sum += p[9];
    } else {
      // Exact sequential split reduction order of `router_gate_route_align_m16n64` (`splits = 20`).
#pragma unroll
      for (int sp = 0; sp < kNumSplits; ++sp) {
        sum += p[sp];
      }
    }
    const uint32_t go = rank * kSlice + o;
    const uint32_t lane = (go >> 2) & 31u;
    const uint32_t token = (lane & 3u) * 2u + (go & 1u);
    const uint32_t row = (lane >> 2) + ((go & 2u) << 2);
    if (static_cast<int32_t>(token) < num_tokens) {
      out_tile[token * kN + row] = sum;
    }
  }
}

template <int kExperts, int kTop>
__device__ __forceinline__ void router_gate_route_cluster_impl(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const uint32_t* __restrict__ live_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t* __restrict__ load_ptr,
    int32_t* __restrict__ routes,
    int32_t* __restrict__ aligned,
    int32_t tokens,
    int32_t first,
    int32_t held,
    int32_t capacity,
    int32_t block_count,
    float scale,
    int32_t record) {
  constexpr int kWarps = kExperts / 32;
  constexpr int kWords = kExperts / 32;
  constexpr int kCand = kWarps * kTop;
  constexpr int kSlots = (kCand + 31) / 32;

  __shared__ uint32_t s_cand_key[kCand];
  __shared__ int32_t s_cand_e[kCand];
  __shared__ float s_cand_sc[kCand];
  __shared__ uint32_t s_present[kWords];
  __shared__ uint32_t s_rows_of[kExperts];
  __shared__ int32_t s_row_ids[8 * kTop];
  __shared__ __align__(8) uint64_t s_received;
  __shared__ route::Scratch s_route;

  const int e = static_cast<int>(threadIdx.x);
  const int lane = e & 31;
  const int warp = e >> 5;
  const int row = static_cast<int>(blockIdx.x);
  const uint32_t rank = (tokens > 1) ? router_cluster_rank() : 0u;
  const uint32_t recv_addr = router_smem_addr(&s_received);
  // A route-only call (no `aligned`) writes `routes` alone: no gather onto rank 0, no tile
  // layout, and so no cluster barrier. Uniform across the cluster. A record call (`record != 0`,
  // phase 7) gathers the rows' ids like the tile layout does, but CTA 0 writes the 8-row routed
  // chain's route record (routed_route.cuh) into `aligned` instead: upstream's gate_route slot,
  // the same Build over the same ids as the chain's own route kernel, which it then skips.
  const bool unpack_out = (block_count < 0);
  const bool align = (aligned != nullptr) && !unpack_out;

  // Pre-wait setup overlapped with `router_mma` via early PDL release.
  if (align && rank == 0u) {
    s_rows_of[e] = 0u;
    if (e < kWords) {
      s_present[e] = 0u;
    }
    if (record != 0) {
      route::Clear(s_route, e, kExperts);
    }
    if (tokens > 1 && e == 0) {
      const uint32_t bytes = static_cast<uint32_t>((tokens - 1) * kTop * 4);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(recv_addr) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(recv_addr), "r"(bytes)
                   : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (align && tokens > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

  const float b = __ldg(bias + e);
  ROUTER_PDL_WAIT();

  const float lg = load_coherent_f32(logits + static_cast<int64_t>(row) * kExperts + e);
  const float sc = router_softplus_sqrt(lg);
  uint32_t key = f32_to_ordered_u32_nz(sc + b);

#pragma unroll
  for (int s = 0; s < kTop; ++s) {
    const uint32_t best = router_redux_max_u32(key);
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, key == best);
    const int wl = __ffs(static_cast<int>(wmask)) - 1;
    if (lane == wl) {
      s_cand_key[warp * kTop + s] = best;
      s_cand_e[warp * kTop + s] = e;
      s_cand_sc[warp * kTop + s] = sc;
      key = 0u;
    }
  }
  __syncthreads();

  int32_t my_chosen = 0;
  if (warp == 0) {
    uint32_t ck[kSlots];
    int32_t ce[kSlots];
    float csc[kSlots];
#pragma unroll
    for (int j = 0; j < kSlots; ++j) {
      const int idx = lane + 32 * j;
      ck[j] = (idx < kCand) ? s_cand_key[idx] : 0u;
      ce[j] = (idx < kCand) ? s_cand_e[idx] : kExperts;
      csc[j] = (idx < kCand) ? s_cand_sc[idx] : 0.0f;
    }
    float my_sc = 0.0f;
    float wsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kTop; ++s) {
      uint32_t best_l = ck[0];
#pragma unroll
      for (int j = 1; j < kSlots; ++j) {
        best_l = max(best_l, ck[j]);
      }
      const uint32_t best = router_redux_max_u32(best_l);
      uint32_t mine = 0xFFFFFFFFu;
#pragma unroll
      for (int j = 0; j < kSlots; ++j) {
        if (ck[j] == best) {
          mine = min(mine, static_cast<uint32_t>(ce[j]));
        }
      }
      uint32_t win_e;
      asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(win_e) : "r"(mine));
      float win_sc = 0.0f;
      uint32_t owner_flag = 0u;
#pragma unroll
      for (int j = 0; j < kSlots; ++j) {
        if (ck[j] == best && static_cast<uint32_t>(ce[j]) == win_e) {
          win_sc = csc[j];
          ck[j] = 0u;
          owner_flag = 1u;
        }
      }
      const int owner_lane = __ffs(static_cast<int>(__ballot_sync(0xFFFFFFFFu, owner_flag))) - 1;
      win_sc = __shfl_sync(0xFFFFFFFFu, win_sc, owner_lane);
      if (lane == s) {
        my_chosen = static_cast<int32_t>(win_e);
        my_sc = win_sc;
      }
      wsum += win_sc;
    }
    if (lane < kTop) {
      const float inv_scale = scale / (wsum + 1e-20f);
      if (block_count == -2) {
        const bool is_live = router_is_live_tok(live_ptr, row, tokens);
        const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
        const int64_t off = static_cast<int64_t>(row) * kTop + lane;
        reinterpret_cast<int64_t*>(routes)[off] = is_live ? static_cast<int64_t>(phys) : -1ll;
        reinterpret_cast<float*>(aligned)[off] = is_live ? (my_sc * inv_scale) : 0.0f;
      } else if (unpack_out) {
        const bool is_live = router_is_live_tok(live_ptr, row, tokens);
        const int32_t phys = router_map_slot_and_count(slots_ptr, load_ptr, my_chosen, is_live);
        st_relaxed_gpu_i32(routes + static_cast<int64_t>(row) * kTop + lane, phys);
        st_relaxed_gpu_i32(aligned + static_cast<int64_t>(row) * kTop + lane,
                           __float_as_int(my_sc * inv_scale));
      } else {
        st_relaxed_gpu_i32(routes + static_cast<int64_t>(row) * (2 * kTop) + lane, my_chosen);
        st_relaxed_gpu_i32(routes + static_cast<int64_t>(row) * (2 * kTop) + kTop + lane,
                           __float_as_int(my_sc * inv_scale));
        if (rank == 0u) {
          s_row_ids[lane] = my_chosen;
        }
      }
    }
  } else if (align && rank == 0u && record != 0) {
    // Warps `1..` zero the route record beside warp 0's merge; `route::Build` synchronizes the
    // block before its stores.
    route::Zero(aligned, tokens, kTop, held, e - 32, kExperts - 32);
  } else if (align && rank == 0u) {
    // Warps `1..` overlap `-1` initialization of `order` and `blocks` with warp 0's merge.
    int32_t* order_ptr = aligned + held;
    int32_t* blocks_ptr = aligned + held + capacity;
    const int aux_tid = e - 32;
    const int aux_threads = kExperts - 32;
    if ((reinterpret_cast<uintptr_t>(order_ptr) & 15u) == 0u && (capacity & 3) == 0) {
      int4* order4 = reinterpret_cast<int4*>(order_ptr);
      const int cap4 = capacity >> 2;
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int i = aux_tid; i < cap4; i += aux_threads) {
        st_relaxed_gpu_i4(order4 + i, neg1);
      }
    } else {
      for (int i = aux_tid; i < capacity; i += aux_threads) {
        st_relaxed_gpu_i32(order_ptr + i, -1);
      }
    }
    for (int b_idx = aux_tid; b_idx < block_count; b_idx += aux_threads) {
      st_relaxed_gpu_i32(blocks_ptr + b_idx, -1);
    }
  }

  // Release `ExpertUp` right after row top-k (`GATE_ROUTE_RELEASE = 3`): hides `aligned` build
  // latency while keeping `ExpertUp` from preempting `SharedOverlap` during the router GEMM.
  ROUTER_PDL_RELEASE();

  if (!align) {
    return;
  }

  if (rank != 0u) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == 0 && lane < kTop) {
      const uint32_t remote = router_mapa_cluster(router_smem_addr(&s_row_ids[row * kTop + lane]), 0u);
      const uint32_t remote_bar = router_mapa_cluster(recv_addr, 0u);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                   :: "r"(remote), "r"(my_chosen), "r"(remote_bar)
                   : "memory");
    }
    return;
  }

  if (tokens > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (e == 0) {
      asm volatile(
          "{\n\t.reg .pred p;\n\t"
          "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t"
          "@!p bra WAIT_%=;\n\t}\n" :: "r"(recv_addr)
          : "memory");
    }
  }
  __syncthreads();

  if (record != 0) {
    // The record words, then the slot -> row map (`permuted`, which the chain does not read).
    const int max_ctas = route::MaxCtas(tokens, kTop, held);
    int32_t* permuted = aligned + 4 + 2 * route::CtaWords(max_ctas) + route::kTile * max_ctas;
    route::Build(s_route, s_row_ids, kTop, permuted, aligned, nullptr, tokens, kTop, held, first, e);
    return;
  }

  // At `tokens <= 8` and `block_m == 16`, every active expert has `count <= 8 <= 16` and owns
  // exactly one 16-row block: popcounts over `s_present` and `s_rows_of` replace prefix scans.
  const int slots = tokens * kTop;
  int local = -1;
  if (e < slots) {
    const int id = s_row_ids[e];
    const int l = id - first;
    if (static_cast<unsigned>(l) < static_cast<unsigned>(held)) {
      local = l;
      const int tok = e / kTop;
      atomicOr(&s_present[l >> 5], 1u << (l & 31));
      atomicOr(&s_rows_of[l], 1u << tok);
    }
  }
  __syncthreads();

  if (e < held) {
    st_relaxed_gpu_i32(aligned + e, __popc(s_rows_of[e]));
  }
  if (local >= 0) {
    int base_cta = 0;
    const int w_idx = local >> 5;
#pragma unroll
    for (int w = 0; w < kWords; ++w) {
      if (w < w_idx) {
        base_cta += __popc(s_present[w]);
      }
    }
    base_cta += __popc(s_present[w_idx] & ((1u << (local & 31)) - 1u));
    const int tok = e / kTop;
    const int rank_in_exp = __popc(s_rows_of[local] & ((1u << tok) - 1u));
    int32_t* order_ptr = aligned + held;
    int32_t* blocks_ptr = aligned + held + capacity;
    st_relaxed_gpu_i32(order_ptr + base_cta * 16 + rank_in_exp, e);
    if (rank_in_exp == 0) {
      st_relaxed_gpu_i32(blocks_ptr + base_cta, local);
    }
  }
}

// The target router: 10 splits of 8 slabs (2 MMA warps x clusters of 5) in a block of 8 warps
// that stages the weight slice (120 CTAs x 256 threads).
extern "C" __global__ void __launch_bounds__(256, 1) router_mma_cluster_e384_k5120_w2_b8_c5(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    uint32_t* __restrict__ counters,
    int32_t num_tokens) {
  HLSE_PDL_CONSTANT(weight);
  router_mma_cluster_early_impl<384, 5120, 2, 5, 4, true, 8>(
      input, weight, logits, counters, num_tokens);
}

extern "C" __global__ void __launch_bounds__(128, 4) router_mma_cluster_e128_k5120_w4_c5(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    uint32_t* __restrict__ counters,
    int32_t num_tokens) {
  HLSE_PDL_CONSTANT(weight);
  router_mma_cluster_early_impl<128, 5120, 4, 5, 4, false>(
      input, weight, logits, counters, num_tokens);
}

#define DEFINE_GATE_ROUTE_CLUSTER(NAME, KEXP, KTOP)                                      \
  extern "C" __global__ void __launch_bounds__((KEXP), 1) NAME(                          \
      const float* __restrict__ logits,                                                  \
      const float* __restrict__ bias,                                                    \
      const uint32_t* __restrict__ live_ptr,                                             \
      const uint32_t* __restrict__ slots_ptr,                                            \
      int64_t* __restrict__ load_ptr,                                                    \
      int32_t* __restrict__ routes,                                                      \
      int32_t* __restrict__ aligned,                                                     \
      int32_t tokens,                                                                    \
      int32_t first,                                                                     \
      int32_t held,                                                                      \
      int32_t capacity,                                                                  \
      int32_t block_count,                                                               \
      float scale,                                                                       \
      int32_t record) {                                                                  \
    HLSE_PDL_CONSTANT(bias);                                                             \
    HLSE_PDL_CONSTANT(slots_ptr);                                                        \
    router_gate_route_cluster_impl<KEXP, KTOP>(                                          \
        logits, bias, live_ptr, slots_ptr, load_ptr, routes, aligned, tokens, first,     \
        held, capacity, block_count, scale, record);                                     \
  }

DEFINE_GATE_ROUTE_CLUSTER(router_gate_route_cluster_e384_t6, 384, 6)
DEFINE_GATE_ROUTE_CLUSTER(router_gate_route_cluster_e384_t3, 384, 3)
DEFINE_GATE_ROUTE_CLUSTER(router_gate_route_cluster_e128_t6, 128, 6)
DEFINE_GATE_ROUTE_CLUSTER(router_gate_route_cluster_e128_t3, 128, 3)
#undef DEFINE_GATE_ROUTE_CLUSTER

// ============================================================================
// 8. Main-Stream 2D-TMA `tcgen05` BF16->FP32 Split-K Gate (`65 <= M <= 256`)
// ============================================================================
//
// Strictly main-stream ONLY (NEVER started beside the forward, preserving zero concurrent
// TMEM across streams). Uses `tcgen05.mma.cta_group::1.kind::f16` with `A = W [128, 64]`
// (`M = 128`) and `B = X [32, 64]` (`N = 32`, `100%` active TMEM datapaths, half the `X` L2
// traffic vs `M = 64`), 4-stage `SWIZZLE_128B` 2D TMA (`82,176 B` dynamic SMEM, `0 B` static
// SMEM, `32` TMEM cols -> `2 CTAs/SM`, `192` threads = 4 epilogue + 1 TMA + 1 MMA). Pre-`ACQBULK`
// preloads `s_w[0..min(4,n_slabs)-1]` directly into SMEM via immutable `w_tmap` TMA (zero dynamic
// reads) while `warp == 0` spreads L2 prefetches for slabs `4..n_slabs-1` across `m_tiles`,
// warming 100% of `W` behind upstream `AllReduceHc` `PREEXIT`. After `acc_full`, warps 0..3
// transpose `[128, 32]` -> `[32, 128]` inside dead `s_w[0]` (`16 KiB`, zero bank conflicts, zero
// extra SMEM) and emit coalesced 16B `st.relaxed.gpu.global.v4.f32` into L2-resident
// `partials[splits, M, n_pad]`.

constexpr int kTcgen05Stages = 4;
constexpr size_t kTcgen05WBytes = 128u * 128u;  // 128 expert rows x 64 BF16 (128 B SW128) = 16 KiB
constexpr size_t kTcgen05XBytes = 32u * 128u;   // 32 token rows x 64 BF16 (128 B SW128) = 4 KiB
constexpr size_t kTcgen05SmemBytes =
    ((kTcgen05Stages * (kTcgen05WBytes + kTcgen05XBytes) +
      (3u * kTcgen05Stages + 2u) * 8u + 16u + 255u) &
     ~size_t(255u));  // 82,176 B dynamic SMEM (`2 * 83,200 = 166.4 KiB <= 227 KiB`)

// Raises the `tcgen05` gate's dynamic shared memory and carveout on `device` once.
template <typename KernelFn>
cudaError_t ensure_tcgen05_smem(int device, int slot, KernelFn kernel, size_t smem) {
  static hlse_device::KernelSmemCache<2> cache;
  // Match `MaxShared` (`228 KiB` SMEM partition) across `hc_spread_lite -> router_gate_tcgen05
  // -> route_align_sk_16w -> SharedOverlap + ExpertUp` to eliminate per-SM carveout drains.
  return cache.ensure(device, slot, kernel, smem, /*max_shared=*/true);
}

// Per-device once-init setting `cudaSharedmemCarveoutMaxShared` on the split-K route-align kernels
// so they stay on the same `228 KiB` SMEM partition as `router_gate_tcgen05`, `SharedOverlapFork`,
// and `ExpertUp`.
void ensure_route_align_max_shared(int device) {
  static hlse_device::DeviceOnce once;
  (void)once.run_on(device, []() -> cudaError_t {
    const void* kFns[] = {
        reinterpret_cast<const void*>(router_route_align_sk_16w_t6_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_16w_t6_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_16w_t3_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_16w_t3_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_16w_t6_e128_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_16w_t3_e128_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1cta_t6_e384),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1cta_t6_e512),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1cta_t3_e384),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1cta_t3_e512),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t6_e384_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t6_e512_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t3_e384_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t3_e512_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t6_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t6_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t3_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_1t_t3_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_4t_t6_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_4t_t6_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_4t_t3_e384_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_4w_4t_t3_e512_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_4t_t6_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_4t_t3_mw2),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_4t_t6_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_4t_t3_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_16t_t6_mw10),
        reinterpret_cast<const void*>(router_route_align_sk_redux_1w_e128_16t_t3_mw10),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_1t_t6_e384),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_1t_t6_e512),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_1t_t3_e384),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_1t_t3_e512),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_4t_t6_e384),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_4t_t6_e512),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_4t_t3_e384),
        reinterpret_cast<const void*>(router_route_mega_sk_4w_4t_t3_e512),
        reinterpret_cast<const void*>(router_route_mega_sk_1w_e128_4t_t6),
        reinterpret_cast<const void*>(router_route_mega_sk_1w_e128_4t_t3),
    };
    bool all_ok = true;
    for (const void* fn : kFns) {
      if (cudaFuncSetAttribute(
              fn,
              cudaFuncAttributePreferredSharedMemoryCarveout,
              cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        all_ok = false;
        (void)cudaGetLastError();
      }
    }
    return all_ok ? cudaSuccess : cudaErrorUnknown;
  });
}

bool encode_router_tmap_u8_2d(CUtensorMap* map,
                              const void* base,
                              uint64_t dim0_bytes,
                              uint64_t dim1_rows,
                              uint64_t row_stride_bytes,
                              uint32_t box0_bytes,
                              uint32_t box1_rows) {
  const cuuint64_t global_dim[2] = {dim0_bytes, dim1_rows};
  const cuuint64_t global_strides[1] = {row_stride_bytes};
  const cuuint32_t box_dim[2] = {box0_bytes, box1_rows};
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

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
constexpr uint64_t kRouterL2EvictFirst = 0x12F0000000000000ULL;
constexpr uint64_t kRouterL2EvictLast = 0x14F0000000000000ULL;

__device__ __forceinline__ uint32_t router_smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool router_elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void router_mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :
               : "r"(addr), "r"(count)
               : "memory");
}

__device__ __forceinline__ void router_mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :
               : "r"(addr), "r"(tx_bytes)
               : "memory");
}

__device__ __forceinline__ void router_mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      :
      : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ uint64_t router_l2_evict_normal() {
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  return static_cast<uint64_t>(policy);
}

__device__ __forceinline__ void router_tma_prefetch_2d(
    const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%0, {%1, %2}], %3;"
      :
      : "l"(tmap), "r"(c0), "r"(c1), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void router_tma_load_2d_hint(
    uint32_t dst_smem,
    const CUtensorMap* tmap,
    int32_t c0,
    int32_t c1,
    uint32_t mbar_smem,
    uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;"
      :
      : "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_smem), "l"(hint)
      : "memory");
}

__device__ __forceinline__ uint64_t router_make_desc_sw128(uint32_t smem_addr) {
  return static_cast<uint64_t>((smem_addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void router_tcgen05_mma_bf16(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      :
      : "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(acc)
      : "memory");
}

__device__ __forceinline__ void router_tcgen05_commit(uint32_t mbar_smem) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :
               : "r"(mbar_smem)
               : "memory");
}

__device__ __forceinline__ void router_tcgen05_ld_32x32b_x32(float v[32], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
        "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
        "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]),
        "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]),
        "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
      : "r"(addr)
      : "memory");
}
#endif  // __CUDA_ARCH_FEAT_SM100_ALL

extern "C" __global__ void __launch_bounds__(192, 2) router_gate_tcgen05_w128x32_sk_f32(
    const __grid_constant__ CUtensorMap w_tmap,
    const __grid_constant__ CUtensorMap x_tmap,
    float* __restrict__ partials,
    uint32_t* __restrict__ counters,
    int32_t m,
    int32_t k,
    int32_t n_pad,
    int32_t slabs_per_split) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static constexpr int kBN_W = 128;  // MMA M = 128 expert rows (all 128 TMEM lanes active)
  static constexpr int kBM_X = 32;   // MMA N = 32 token rows (32 TMEM cols)
  static constexpr int kBK = 64;     // 64 BF16 = 128 B SW128 per K-slab
  static constexpr int kStages = kTcgen05Stages;
  static_assert((kStages & (kStages - 1)) == 0, "kStages must be a power of 2");
  // M_mma = 128 (8 << 24), N_mma = 32 (4 << 17), B = BF16 (1 << 10), A = BF16 (1 << 7), D = F32.
  static constexpr uint32_t kIdesc =
      (static_cast<uint32_t>(kBN_W / 16) << 24) |
      (static_cast<uint32_t>(kBM_X / 8) << 17) |
      (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[kTcgen05WBytes] =
      reinterpret_cast<uint8_t (*)[kTcgen05WBytes]>(smem_raw);
  uint8_t (*s_x)[kTcgen05XBytes] =
      reinterpret_cast<uint8_t (*)[kTcgen05XBytes]>(smem_raw + kStages * kTcgen05WBytes);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_x + kStages);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 3 * kStages + 2);

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN_W;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM_X;
  const int32_t sp = static_cast<int32_t>(blockIdx.z);

  const int32_t k_start = sp * slabs_per_split * kBK;
  const int32_t k_end = min(k_start + slabs_per_split * kBK, k);
  const int32_t n_slabs = (k_end > k_start) ? ((k_end - k_start) / kBK) : 0;
  const int32_t pre_n = (n_slabs < kStages) ? n_slabs : kStages;

  const uint32_t mb_wfull = router_smem_u32(&s_mbars[0]);
  const uint32_t mb_xfull = router_smem_u32(&s_mbars[kStages]);
  const uint32_t mb_emp = router_smem_u32(&s_mbars[2 * kStages]);
  const uint32_t acc_full = router_smem_u32(&s_mbars[3 * kStages]);

  const uint64_t pf_policy = router_l2_evict_normal();
  const uint64_t w_hint = (gridDim.y > 1u) ? pf_policy : kRouterL2EvictFirst;

  // Strictly before `griddepcontrol.wait` (zero dynamic reads, zero TMEM, zero `__syncthreads`):
  // - `tid == 128` initializes all mbarriers and immediately preloads `s_w[0..pre_n-1]` via 2D TMA
  //   from immutable checkpoint `w_tmap` (100% of DSpark `n_slabs=4`, 50% of BS=32 `n_slabs=8`);
  // - `warp == 0` spreads 2D L2 prefetches for remaining slabs `kStages..n_slabs-1` across
  //   `m_tiles` (`blockIdx.y`), warming 100% of `W` behind upstream `AllReduceHc` `PREEXIT`.
  if (tid == 128) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      router_mbar_init(mb_wfull + static_cast<uint32_t>(s) * 8u, 1u);
      router_mbar_init(mb_xfull + static_cast<uint32_t>(s) * 8u, 1u);
      router_mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1u);
    }
    router_mbar_init(acc_full, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    if (pre_n > 0) {
#pragma unroll
      for (int32_t p = 0; p < kStages; ++p) {
        if (p < pre_n) {
          const uint32_t wf = mb_wfull + static_cast<uint32_t>(p) * 8u;
          router_mbar_expect_tx(wf, static_cast<uint32_t>(kTcgen05WBytes));
          router_tma_load_2d_hint(
              router_smem_u32(s_w[p]), &w_tmap, (k_start + p * kBK) * 2, n_base, wf, w_hint);
        }
      }
    }
  } else if (warp == 0) {
    if (n_slabs > kStages && router_elect_one()) {
      const int32_t m_tile = static_cast<int32_t>(blockIdx.y);
      const int32_t m_tiles = static_cast<int32_t>(gridDim.y);
      for (int32_t p = kStages + m_tile; p < n_slabs; p += m_tiles) {
        router_tma_prefetch_2d(&w_tmap, (k_start + p * kBK) * 2, n_base, pf_policy);
      }
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // `tcgen05.alloc` and every `x_tmap` load also stay below it.
  ROUTER_PDL_WAIT();

  if (counters != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      tid < static_cast<int32_t>(kCounters)) {
    st_relaxed_gpu_u32(counters + tid, 0u);
  }

  if (n_slabs <= 0) {
    ROUTER_PDL_RELEASE();
    return;
  }

  if (warp == 0) {
    const uint32_t a = router_smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"
                 :
                 : "r"(a)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];

  if (warp == 4) {
    if (router_elect_one()) {
      const uint64_t x_hint = kRouterL2EvictLast;
      // Slabs `0..pre_n-1`: `s_w[si]` is already in flight from pre-`ACQBULK`; issue dynamic
      // `s_x[si]` immediately onto `mb_xfull[si]` with zero `mb_emp` wait.
      for (int32_t si = 0; si < pre_n; ++si) {
        const int32_t k_byte = (k_start + si * kBK) * 2;
        const uint32_t xf = mb_xfull + static_cast<uint32_t>(si) * 8u;
        router_mbar_expect_tx(xf, static_cast<uint32_t>(kTcgen05XBytes));
        router_tma_load_2d_hint(router_smem_u32(s_x[si]), &x_tmap, k_byte, m_base, xf, x_hint);
      }
      // Remaining slabs `kStages..n_slabs-1`: reuse each ring slot once Warp 5 signals `mb_emp`.
      for (int32_t si = kStages; si < n_slabs; ++si) {
        const uint32_t stage = static_cast<uint32_t>(si & (kStages - 1));
        const uint32_t empty_ph = static_cast<uint32_t>(((si >> 2) - 1) & 1);
        router_mbar_wait(mb_emp + stage * 8u, empty_ph);
        const int32_t k_byte = (k_start + si * kBK) * 2;
        const uint32_t wf = mb_wfull + stage * 8u;
        const uint32_t xf = mb_xfull + stage * 8u;
        router_mbar_expect_tx(wf, static_cast<uint32_t>(kTcgen05WBytes));
        router_tma_load_2d_hint(router_smem_u32(s_w[stage]), &w_tmap, k_byte, n_base, wf, w_hint);
        router_mbar_expect_tx(xf, static_cast<uint32_t>(kTcgen05XBytes));
        router_tma_load_2d_hint(router_smem_u32(s_x[stage]), &x_tmap, k_byte, m_base, xf, x_hint);
      }
    }
  } else if (warp == 5) {
    if (router_elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      for (int32_t si = 0; si < n_slabs; ++si) {
        const uint32_t stage = static_cast<uint32_t>(si & (kStages - 1));
        const uint32_t full_ph = static_cast<uint32_t>((si >> 2) & 1);
        router_mbar_wait(mb_wfull + stage * 8u, full_ph);
        router_mbar_wait(mb_xfull + stage * 8u, full_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint64_t da = router_make_desc_sw128(router_smem_u32(s_w[stage]));
        const uint64_t db = router_make_desc_sw128(router_smem_u32(s_x[stage]));
        router_tcgen05_mma_bf16(tmem, da + 0u, db + 0u, kIdesc, (si > 0) ? 1 : 0);
        router_tcgen05_mma_bf16(tmem, da + 2u, db + 2u, kIdesc, 1);
        router_tcgen05_mma_bf16(tmem, da + 4u, db + 4u, kIdesc, 1);
        router_tcgen05_mma_bf16(tmem, da + 6u, db + 6u, kIdesc, 1);
        router_tcgen05_commit(mb_emp + stage * 8u);
      }
      router_tcgen05_commit(acc_full);
    }
  } else {
    router_mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    const uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp) << 21);
    float v[32];
    router_tcgen05_ld_32x32b_x32(v, row_tmem);
    asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");

    // All TMA loads and MMAs completed before `acc_full`, so `s_w[0]` (`16 KiB`) is free to
    // transpose `[128 experts, 32 tokens]` -> `[32 tokens, 128 experts]` with zero bank
    // conflicts (`STS.32` stride-1 across 32 lanes; `LDS.128` 16B-aligned across 32 lanes).
    float (*s_epi)[128] = reinterpret_cast<float (*)[128]>(smem_raw);
    const int32_t e_loc = warp * 32 + lane;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      s_epi[t][e_loc] = v[t];
    }
    asm volatile("bar.sync 1, 128;" : : : "memory");

    const int64_t sp_base = static_cast<int64_t>(sp) * m * n_pad;
    const int32_t col_base = n_base + lane * 4;
    const int32_t t0 = warp * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int32_t row = m_base + t0 + r;
      if (row < m) {
        const float4 f4 = *reinterpret_cast<const float4*>(&s_epi[t0 + r][lane * 4]);
        st_relaxed_gpu_f4(
            partials + sp_base + static_cast<int64_t>(row) * n_pad + col_base,
            f4.x, f4.y, f4.z, f4.w);
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;"
                 :
                 : "r"(tmem)
                 : "memory");
    ROUTER_PDL_RELEASE();
  }
#else
  (void)w_tmap;
  (void)x_tmap;
  (void)partials;
  (void)counters;
  (void)m;
  (void)k;
  (void)n_pad;
  (void)slabs_per_split;
#endif
}

// 8-CTA cluster split-K variant of `router_gate_tcgen05_w128x32_sk_f32`:
// `grid = (splits, n_tiles, m_tiles)` with `__cluster_dims__(8, 1, 1)` reduces each 8-CTA
// K-split cluster in DSMEM (`st.async.weak.shared::cluster.v4.f32`, 2 KiB/peer, zero extra SMEM)
// and writes `splits / 8` reduced partial slices (10x less global traffic at `m = 33..128`).
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(192, 2)
    router_gate_tcgen05_w128x32_sk_c8_f32(
        const __grid_constant__ CUtensorMap w_tmap,
        const __grid_constant__ CUtensorMap x_tmap,
        float* __restrict__ partials,
        uint32_t* __restrict__ counters,
        int32_t m,
        int32_t k,
        int32_t n_pad,
        int32_t slabs_per_split) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  static constexpr int kBN_W = 128;
  static constexpr int kBM_X = 32;
  static constexpr int kBK = 64;
  static constexpr int kStages = kTcgen05Stages;
  static constexpr uint32_t kIdesc =
      (static_cast<uint32_t>(kBN_W / 16) << 24) |
      (static_cast<uint32_t>(kBM_X / 8) << 17) |
      (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_w)[kTcgen05WBytes] =
      reinterpret_cast<uint8_t (*)[kTcgen05WBytes]>(smem_raw);
  uint8_t (*s_x)[kTcgen05XBytes] =
      reinterpret_cast<uint8_t (*)[kTcgen05XBytes]>(smem_raw + kStages * kTcgen05WBytes);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_x + kStages);
  uint32_t* s_tmem_ptr = reinterpret_cast<uint32_t*>(s_mbars + 3 * kStages + 2);

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * kBN_W;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * kBM_X;
  const uint32_t c_rank = static_cast<uint32_t>(sp & 7);
  const int32_t cluster_z = sp >> 3;

  const int32_t k_start = sp * slabs_per_split * kBK;
  const int32_t k_end = min(k_start + slabs_per_split * kBK, k);
  const int32_t n_slabs = (k_end > k_start) ? ((k_end - k_start) / kBK) : 0;
  const int32_t pre_n = (n_slabs < kStages) ? n_slabs : kStages;

  const uint32_t mb_wfull = router_smem_u32(&s_mbars[0]);
  const uint32_t mb_xfull = router_smem_u32(&s_mbars[kStages]);
  const uint32_t mb_emp = router_smem_u32(&s_mbars[2 * kStages]);
  const uint32_t acc_full = router_smem_u32(&s_mbars[3 * kStages]);
  const uint32_t mb_dsmem = router_smem_u32(&s_mbars[3 * kStages + 1]);

  const uint64_t pf_policy = router_l2_evict_normal();
  const uint64_t w_hint = (gridDim.z > 1u) ? pf_policy : kRouterL2EvictFirst;

  if (tid == 128) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      router_mbar_init(mb_wfull + static_cast<uint32_t>(s) * 8u, 1u);
      router_mbar_init(mb_xfull + static_cast<uint32_t>(s) * 8u, 1u);
      router_mbar_init(mb_emp + static_cast<uint32_t>(s) * 8u, 1u);
    }
    router_mbar_init(acc_full, 1u);
    router_mbar_init(mb_dsmem, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    if (pre_n > 0) {
#pragma unroll
      for (int32_t p = 0; p < kStages; ++p) {
        if (p < pre_n) {
          const uint32_t wf = mb_wfull + static_cast<uint32_t>(p) * 8u;
          router_mbar_expect_tx(wf, static_cast<uint32_t>(kTcgen05WBytes));
          router_tma_load_2d_hint(
              router_smem_u32(s_w[p]), &w_tmap, (k_start + p * kBK) * 2, n_base, wf, w_hint);
        }
      }
    }
  } else if (warp == 0) {
    if (n_slabs > kStages && router_elect_one()) {
      const int32_t m_tile = static_cast<int32_t>(blockIdx.z);
      const int32_t m_tiles = static_cast<int32_t>(gridDim.z);
      for (int32_t p = kStages + m_tile; p < n_slabs; p += m_tiles) {
        router_tma_prefetch_2d(&w_tmap, (k_start + p * kBK) * 2, n_base, pf_policy);
      }
    }
  }

  ROUTER_PDL_WAIT();

  if (counters != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      tid < static_cast<int32_t>(kCounters)) {
    st_relaxed_gpu_u32(counters + tid, 0u);
  }

  if (warp == 0) {
    const uint32_t a = router_smem_u32(s_tmem_ptr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;"
                 :
                 : "r"(a)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
  }
  __syncthreads();

  const uint32_t tmem = s_tmem_ptr[0];
  float (*s_epi)[128] = reinterpret_cast<float (*)[128]>(smem_raw);
  float (*s_recv)[4][128] = reinterpret_cast<float (*)[4][128]>(smem_raw + 16384);

  if (warp == 4) {
    if (router_elect_one()) {
      const uint64_t x_hint = kRouterL2EvictLast;
      for (int32_t si = 0; si < pre_n; ++si) {
        const int32_t k_byte = (k_start + si * kBK) * 2;
        const uint32_t xf = mb_xfull + static_cast<uint32_t>(si) * 8u;
        router_mbar_expect_tx(xf, static_cast<uint32_t>(kTcgen05XBytes));
        router_tma_load_2d_hint(router_smem_u32(s_x[si]), &x_tmap, k_byte, m_base, xf, x_hint);
      }
      for (int32_t si = kStages; si < n_slabs; ++si) {
        const uint32_t stage = static_cast<uint32_t>(si & (kStages - 1));
        const uint32_t empty_ph = static_cast<uint32_t>(((si >> 2) - 1) & 1);
        router_mbar_wait(mb_emp + stage * 8u, empty_ph);
        const int32_t k_byte = (k_start + si * kBK) * 2;
        const uint32_t wf = mb_wfull + stage * 8u;
        const uint32_t xf = mb_xfull + stage * 8u;
        router_mbar_expect_tx(wf, static_cast<uint32_t>(kTcgen05WBytes));
        router_tma_load_2d_hint(router_smem_u32(s_w[stage]), &w_tmap, k_byte, n_base, wf, w_hint);
        router_mbar_expect_tx(xf, static_cast<uint32_t>(kTcgen05XBytes));
        router_tma_load_2d_hint(router_smem_u32(s_x[stage]), &x_tmap, k_byte, m_base, xf, x_hint);
      }
    }
  } else if (warp == 5) {
    if (router_elect_one()) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      for (int32_t si = 0; si < n_slabs; ++si) {
        const uint32_t stage = static_cast<uint32_t>(si & (kStages - 1));
        const uint32_t full_ph = static_cast<uint32_t>((si >> 2) & 1);
        router_mbar_wait(mb_wfull + stage * 8u, full_ph);
        router_mbar_wait(mb_xfull + stage * 8u, full_ph);
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const uint64_t da = router_make_desc_sw128(router_smem_u32(s_w[stage]));
        const uint64_t db = router_make_desc_sw128(router_smem_u32(s_x[stage]));
        router_tcgen05_mma_bf16(tmem, da + 0u, db + 0u, kIdesc, (si > 0) ? 1 : 0);
        router_tcgen05_mma_bf16(tmem, da + 2u, db + 2u, kIdesc, 1);
        router_tcgen05_mma_bf16(tmem, da + 4u, db + 4u, kIdesc, 1);
        router_tcgen05_mma_bf16(tmem, da + 6u, db + 6u, kIdesc, 1);
        router_tcgen05_commit(mb_emp + stage * 8u);
      }
      router_tcgen05_commit(acc_full);
    }
  } else {
    router_mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    const uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp) << 21);
    float v[32];
    router_tcgen05_ld_32x32b_x32(v, row_tmem);
    asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");

    const int32_t e_loc = warp * 32 + lane;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      s_epi[t][e_loc] = v[t];
    }
  }

  if (tid == 0) {
    router_mbar_expect_tx(mb_dsmem, 7u * 2048u);
  }
  __syncthreads();
  asm volatile(
      "barrier.cluster.arrive.relaxed.aligned;\n"
      "barrier.cluster.wait.aligned;\n"
      :
      :
      : "memory");

  if (warp < 4) {
    const int32_t t0 = warp * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int32_t t = t0 + r;
      const uint32_t dst_rank = static_cast<uint32_t>(t >> 2);
      const int32_t loc_t = t & 3;
      const float4 f4 = *reinterpret_cast<const float4*>(&s_epi[t][lane * 4]);
      if (dst_rank == c_rank) {
        *reinterpret_cast<float4*>(&s_recv[c_rank][loc_t][lane * 4]) = f4;
      } else {
        const uint32_t rem_dst =
            router_mapa_cluster(router_smem_u32(&s_recv[c_rank][loc_t][lane * 4]), dst_rank);
        const uint32_t rem_mb = router_mapa_cluster(mb_dsmem, dst_rank);
        asm volatile(
            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
            "[%0], {%1, %2, %3, %4}, [%5];"
            :
            : "r"(rem_dst), "f"(f4.x), "f"(f4.y), "f"(f4.z), "f"(f4.w), "r"(rem_mb)
            : "memory");
      }
    }
  }
  if (tid == 0) {
    router_mbar_wait(mb_dsmem, 0u);
  }
  __syncthreads();

  if (warp < 4) {
    const int32_t row = m_base + static_cast<int32_t>(c_rank) * 4 + warp;
    if (row < m) {
      const float4 p0 = *reinterpret_cast<const float4*>(&s_recv[0][warp][lane * 4]);
      const float4 p1 = *reinterpret_cast<const float4*>(&s_recv[1][warp][lane * 4]);
      const float4 p2 = *reinterpret_cast<const float4*>(&s_recv[2][warp][lane * 4]);
      const float4 p3 = *reinterpret_cast<const float4*>(&s_recv[3][warp][lane * 4]);
      const float4 p4 = *reinterpret_cast<const float4*>(&s_recv[4][warp][lane * 4]);
      const float4 p5 = *reinterpret_cast<const float4*>(&s_recv[5][warp][lane * 4]);
      const float4 p6 = *reinterpret_cast<const float4*>(&s_recv[6][warp][lane * 4]);
      const float4 p7 = *reinterpret_cast<const float4*>(&s_recv[7][warp][lane * 4]);
      const float sx = ((p0.x + p1.x) + (p2.x + p3.x)) + ((p4.x + p5.x) + (p6.x + p7.x));
      const float sy = ((p0.y + p1.y) + (p2.y + p3.y)) + ((p4.y + p5.y) + (p6.y + p7.y));
      const float sz = ((p0.z + p1.z) + (p2.z + p3.z)) + ((p4.z + p5.z) + (p6.z + p7.z));
      const float sw = ((p0.w + p1.w) + (p2.w + p3.w)) + ((p4.w + p5.w) + (p6.w + p7.w));
      const int64_t sp_base = static_cast<int64_t>(cluster_z) * m * n_pad;
      st_relaxed_gpu_f4(
          partials + sp_base + static_cast<int64_t>(row) * n_pad + n_base + lane * 4,
          sx, sy, sz, sw);
    }
  }

  asm volatile(
      "barrier.cluster.arrive.relaxed.aligned;\n"
      "barrier.cluster.wait.aligned;\n"
      :
      :
      : "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;"
                 :
                 : "r"(tmem)
                 : "memory");
    ROUTER_PDL_RELEASE();
  }
#else
  (void)w_tmap;
  (void)x_tmap;
  (void)partials;
  (void)counters;
  (void)m;
  (void)k;
  (void)n_pad;
  (void)slabs_per_split;
#endif
}

// The split of the 2D-TMA `tcgen05` split-K `gate` over `[tokens, experts]` (`m`, `n`) and
// `hidden` (`k`): `splits` partial products of `slabs_per_split` 64-wide K slabs each, each
// `[m, n_pad]` FP32 in the partials. False when the shape takes no split-K gate. A function of
// the call's shape alone, so the gate (`phase = 4`) and the reduce started after it
// (`phase = 5`) read the same split.
bool gate_sk_split(const hlse_router_overlap_call* call,
                   int32_t* out_splits,
                   int32_t* out_n_pad,
                   int32_t* out_slabs_per_split) {
  const int32_t m = static_cast<int32_t>(call->tokens);
  const int32_t n = static_cast<int32_t>(call->experts);
  const int32_t k = static_cast<int32_t>(call->hidden);
  if (m <= 0 || n <= 0 || k < 64 || (k % 64) != 0 || (n & 7) != 0) {
    return false;
  }

  const int32_t k_slabs = k / 64;
  const int32_t n_tiles = (n + 127) / 128;
  const int32_t m_tiles = (m + 31) / 32;
  const int32_t n_pad = n_tiles * 128;
  const int32_t base_ctas = m_tiles * n_tiles;
  const int32_t max_splits_mem =
      static_cast<int32_t>(kMaxPartialFloats / static_cast<size_t>(m * n_pad));
  if (max_splits_mem < 1) {
    return false;
  }

  // Choose split-K so every decode BS fills the optimal single-wave or low-slab regime for
  // `k_slabs = 80` (`K = 5120`):
  // - `m <= 64` (BS=1/8/16): `splits = 20` (`4` slabs/CTA = 100% of `W` preloaded into SMEM
  //   before `ACQBULK`, `60` CTAs BS=1/8 & `120` CTAs BS=16 -> ample SM headroom for `shared_aux`);
  // - `65 <= m <= 128` (BS=32): `splits = 16` (`5` slabs/CTA, `192` CTAs) for wide `n > 128`
  //   and `splits = 20` (`4` slabs/CTA, `60-80` CTAs) for narrow `n <= 128` (DSpark);
  // - `m > 128` (BS=64): 1-wave `120` CTAs (`splits = 5` Target, `splits = 20` DSpark).
  int32_t splits = 0;
  if (m <= 32) {
    splits = 20;
  } else if (m <= 128) {
    splits = (k_slabs >= 16 && (k_slabs % 16) == 0) ? 16 : ((n <= 128) ? 20 : 16);
  } else {
    splits = (120 + base_ctas - 1) / base_ctas;
    if (splits > 20) splits = 20;
  }
  if (splits > k_slabs) splits = k_slabs;
  if (splits > max_splits_mem) splits = max_splits_mem;
  if (splits < 1) splits = 1;
  const int32_t slabs_per_split = (k_slabs + splits - 1) / splits;
  splits = (k_slabs + slabs_per_split - 1) / slabs_per_split;
  *out_splits = splits;
  *out_n_pad = n_pad;
  *out_slabs_per_split = slabs_per_split;
  return true;
}

bool gate_sk_uses_cluster8(const hlse_router_overlap_call* call,
                           int32_t splits,
                           int32_t slabs_per_split) {
  const int32_t k_slabs = static_cast<int32_t>(call->hidden) / 64;
  return call->tokens > 32 && splits == 16 && slabs_per_split > 0 &&
         splits * slabs_per_split == k_slabs;
}

// Launches main-stream 2D-TMA `tcgen05` (`W128xX32`) split-K BF16->FP32 `gate` into
// `scratch->partials`. Returns true on launch (`*out_splits`, `*out_n_pad` populated), or false
// if TMA encoding or smem attribute setup is unavailable (caller falls back to non-TMEM MMA).
bool launch_gate_tcgen05_sk(const hlse_router_overlap_call* call,
                            const RouterDeviceScratch* scratch,
                            int device,
                            cudaStream_t stream,
                            int32_t* out_splits,
                            int32_t* out_n_pad,
                            cudaError_t* out_err) {
  if (!hlse_device::valid_device(device) || scratch == nullptr ||
      scratch->partials == nullptr) {
    return false;
  }
  const int32_t m = static_cast<int32_t>(call->tokens);
  const int32_t n = static_cast<int32_t>(call->experts);
  const int32_t k = static_cast<int32_t>(call->hidden);
  int32_t splits = 0;
  int32_t n_pad = 0;
  int32_t slabs_per_split = 0;
  if (!gate_sk_split(call, &splits, &n_pad, &slabs_per_split)) {
    return false;
  }
  const int32_t n_tiles = n_pad / 128;
  const int32_t m_tiles = (m + 31) / 32;

  CUtensorMap w_tmap{};
  CUtensorMap x_tmap{};
  const uint64_t k_bytes = static_cast<uint64_t>(k) * 2u;
  if (!encode_router_tmap_u8_2d(&w_tmap, call->weight, k_bytes, static_cast<uint64_t>(n), k_bytes,
                                128u, 128u) ||
      !encode_router_tmap_u8_2d(&x_tmap, call->x, k_bytes, static_cast<uint64_t>(m), k_bytes, 128u,
                                32u)) {
    return false;
  }

  if (gate_sk_uses_cluster8(call, splits, slabs_per_split)) {
    const cudaError_t smem_err =
        ensure_tcgen05_smem(device, 1, router_gate_tcgen05_w128x32_sk_c8_f32, kTcgen05SmemBytes);
    if (smem_err == cudaSuccess) {
      const dim3 grid(
          static_cast<unsigned>(splits),
          static_cast<unsigned>(n_tiles),
          static_cast<unsigned>(m_tiles));
      *out_splits = splits / 8;
      *out_n_pad = n_pad;
      *out_err = launch_pdl_cluster_smem(
          router_gate_tcgen05_w128x32_sk_c8_f32,
          grid,
          192,
          8,
          kTcgen05SmemBytes,
          stream,
          w_tmap,
          x_tmap,
          scratch->partials,
          scratch->done_cnt,
          m,
          k,
          n_pad,
          slabs_per_split);
      return true;
    }
    (void)cudaGetLastError();
  }

  const cudaError_t smem_err =
      ensure_tcgen05_smem(device, 0, router_gate_tcgen05_w128x32_sk_f32, kTcgen05SmemBytes);
  if (smem_err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }

  const dim3 grid(
      static_cast<unsigned>(n_tiles),
      static_cast<unsigned>(m_tiles),
      static_cast<unsigned>(splits));
  *out_splits = splits;
  *out_n_pad = n_pad;
  *out_err = launch_pdl(
      router_gate_tcgen05_w128x32_sk_f32,
      grid,
      192,
      kTcgen05SmemBytes,
      stream,
      w_tmap,
      x_tmap,
      scratch->partials,
      scratch->done_cnt,
      m,
      k,
      n_pad,
      slabs_per_split);
  return true;
}

// ============================================================================
// Physical-quantity host dispatch for gate + route + align
// ============================================================================

// `route_only` drops the tile layout from the `redux` kernels that can skip it (they take a null
// `aligned`); the other kernels still build it into `call->aligned`, which its caller allocates.
cudaError_t launch_route_align_multi_sk(const hlse_router_overlap_call* call,
                                        const float* data_ptr,
                                        int32_t stride_n,
                                        int32_t splits,
                                        uint32_t* done_cnt,
                                        int device,
                                        cudaStream_t stream,
                                        bool route_only,
                                        bool unpack_out = false) {
  const auto* bias = static_cast<const float*>(call->bias);
  int32_t* routes = call->routes;
  int32_t* aligned = call->aligned;
  const int32_t tokens = static_cast<int32_t>(call->tokens);
  const int32_t experts = static_cast<int32_t>(call->experts);
  const int32_t top = static_cast<int32_t>(call->top);
  const int32_t first = static_cast<int32_t>(call->first);
  const int32_t held = static_cast<int32_t>(call->held);
  const int32_t capacity = static_cast<int32_t>(call->capacity);
  const int32_t block_count = static_cast<int32_t>(call->block_count);
  const float scale = call->scale;
  const bool mw2 = (tokens <= 64);
  const bool aligned_f4 =
      ((stride_n & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(data_ptr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

  using MultiSkFn = void (*)(const float*, const float*, uint32_t*, int32_t*, int32_t*,
                             int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                             int32_t, int32_t, float);
  using ReduxMultiSkFn = void (*)(const float*, const float*, uint32_t*, int32_t*, int32_t*,
                                  int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                  int32_t, int32_t, float, const uint32_t*, const uint32_t*,
                                  int64_t*);
  MultiSkFn fn = nullptr;
  dim3 grid(1, 1, 1);
  int threads = 128;

  if (aligned_f4) {
    ReduxMultiSkFn rfn = nullptr;
    // Hardware `redux.sync.max.u32` + ILP-4 `float4` + register-preloaded bias + cooperative
    // `order_ptr = -1` on uniform `MaxShared` (`228 KiB`) carveout (zero SM carveout drain across
    // `SharedOverlapFork -> router_gate_tcgen05 -> route_align_sk -> ExpertUp`).
    ensure_route_align_max_shared(device);
    if (experts <= 128) {
      if (mw2) {
        threads = 128;
        grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
        rfn = (top == 6) ? router_route_align_sk_redux_1w_e128_4t_t6_mw2
                         : router_route_align_sk_redux_1w_e128_4t_t3_mw2;
      } else if (tokens <= 128) {
        threads = 128;
        grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
        rfn = (top == 6) ? router_route_align_sk_redux_1w_e128_4t_t6_mw10
                         : router_route_align_sk_redux_1w_e128_4t_t3_mw10;
      } else {
        // BS=64..80 DSpark (`tokens > 128`): 16 tokens/CTA (`12..20` CTAs, `512T`) avoids stealing
        // SMs from concurrent main-stream `SharedUpSwigluQuant` during `phase = 4`.
        threads = 512;
        grid = dim3(static_cast<unsigned>((tokens + 15) / 16), 1, 1);
        rfn = (top == 6) ? router_route_align_sk_redux_1w_e128_16t_t6_mw10
                         : router_route_align_sk_redux_1w_e128_16t_t3_mw10;
      }
    } else if (tokens <= 8) {
      threads = 512;
      grid = dim3(1, 1, 1);
      if (top == 6) {
        rfn = (experts <= 384) ? router_route_align_sk_redux_1cta_t6_e384
                               : router_route_align_sk_redux_1cta_t6_e512;
      } else {
        rfn = (experts <= 384) ? router_route_align_sk_redux_1cta_t3_e384
                               : router_route_align_sk_redux_1cta_t3_e512;
      }
    } else if (tokens <= 64) {
      threads = 128;
      grid = dim3(static_cast<unsigned>(tokens), 1, 1);
      if (top == 6) {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_1t_t6_e384_mw2
                               : router_route_align_sk_redux_4w_1t_t6_e512_mw2;
      } else {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_1t_t3_e384_mw2
                               : router_route_align_sk_redux_4w_1t_t3_e512_mw2;
      }
    } else if (tokens <= 128) {
      threads = 128;
      grid = dim3(static_cast<unsigned>(tokens), 1, 1);
      if (top == 6) {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_1t_t6_e384_mw10
                               : router_route_align_sk_redux_4w_1t_t6_e512_mw10;
      } else {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_1t_t3_e384_mw10
                               : router_route_align_sk_redux_4w_1t_t3_e512_mw10;
      }
    } else {
      // BS=64..80 Target (`tokens > 128`): 4 tokens/CTA (`64..80` CTAs, `512T`) keeps `router_aux`
      // lightweight alongside concurrent main-stream `SharedUpSwigluQuant`.
      threads = 512;
      grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
      if (top == 6) {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_4t_t6_e384_mw10
                               : router_route_align_sk_redux_4w_4t_t6_e512_mw10;
      } else {
        rfn = (experts <= 384) ? router_route_align_sk_redux_4w_4t_t3_e384_mw10
                               : router_route_align_sk_redux_4w_4t_t3_e512_mw10;
      }
    }
    // Every `redux` kernel here but the 1-CTA `tokens <= 8` wide-expert one skips the layout
    // when `aligned` is null (`phase = 6`) or writes `(ids, weights)` directly (`phase = 8`).
    int32_t eff_block_count = block_count;
    if (unpack_out && (experts <= 128 || tokens > 8)) {
      eff_block_count = -1;
    } else if (route_only && (experts <= 128 || tokens > 8)) {
      aligned = nullptr;
    }
    return launch_pdl(
        rfn, grid, threads, 0, stream,
        data_ptr, bias, done_cnt, routes, aligned,
        tokens, experts, stride_n, splits, first, held, capacity, eff_block_count, scale,
        call->live_ptr, call->slots_ptr, call->load_ptr);
  }

  if (mw2) {
    // BS=1..16 (`tokens <= 64`): unchanged 128-thread multi-CTA route + align.
    if (experts <= 128) {
      fn = (top == 6) ? router_route_align_sk_1w_t6_e128_mw2
                      : router_route_align_sk_1w_t3_e128_mw2;
      grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
    } else {
      if (top == 6) {
        fn = (experts <= 384) ? router_route_align_sk_4w_t6_e384_mw2
                              : router_route_align_sk_4w_t6_e512_mw2;
      } else {
        fn = (experts <= 384) ? router_route_align_sk_4w_t3_e384_mw2
                              : router_route_align_sk_4w_t3_e512_mw2;
      }
      grid = dim3(static_cast<unsigned>(tokens), 1, 1);
    }
  } else {
    // BS=32..80 (`65 <= tokens <= 320`): 512-thread 16-warp kernels with `MaxShared` carveout
    // (`64..80` CTAs Target / `12..20` CTAs DSpark, 4x faster single-CTA deterministic align, and
    // zero SMEM carveout drain between `router_gate_tcgen05` and `SharedOverlap` + `ExpertUp`).
    ensure_route_align_max_shared(device);
    threads = 512;
    if (experts <= 128) {
      fn = (top == 6) ? router_route_align_sk_16w_t6_e128_mw10
                      : router_route_align_sk_16w_t3_e128_mw10;
      grid = dim3(static_cast<unsigned>((tokens + 15) / 16), 1, 1);
    } else {
      if (top == 6) {
        fn = (experts <= 384) ? router_route_align_sk_16w_t6_e384_mw10
                              : router_route_align_sk_16w_t6_e512_mw10;
      } else {
        fn = (experts <= 384) ? router_route_align_sk_16w_t3_e384_mw10
                              : router_route_align_sk_16w_t3_e512_mw10;
      }
      grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
    }
  }

  return launch_pdl(
      fn, grid, threads, 0, stream,
      data_ptr, bias, done_cnt, routes, aligned,
      tokens, experts, stride_n, splits, first, held, capacity, block_count, scale);
}

cudaError_t launch_gate(const hlse_router_overlap_call* call, int device, cudaStream_t stream) {
  const auto* x = static_cast<const __nv_bfloat16*>(call->x);
  const auto* w = static_cast<const __nv_bfloat16*>(call->weight);
  float* logits = call->logits;
  const int32_t m = static_cast<int32_t>(call->tokens);
  const int32_t n = static_cast<int32_t>(call->experts);
  const int32_t k = static_cast<int32_t>(call->hidden);

  // Small M (1..8): 4-warp-per-row (r1) register-prefetched GEMV (`1024` BF16/iter, only 5 iters
  // at K=5120) saturates SM occupancy and cuts latency 2x-4x vs r4/MMA on `N <= 512`.
  if (m <= 8) {
    const int rows_per_cta = (k >= 1024) ? 1 : ((k >= 512) ? 2 : 4);
    const dim3 grid(static_cast<unsigned>((n + rows_per_cta - 1) / rows_per_cta), 1, 1);
    using GemvFn = void (*)(const __nv_bfloat16*, const __nv_bfloat16*, float*,
                            int32_t, int32_t, int32_t);
    GemvFn fn = nullptr;
    if (rows_per_cta == 1) {
      switch (m) {
        case 1: fn = router_gate_gemv_m1_r1; break;
        case 3: fn = router_gate_gemv_m3_r1; break;
        case 4: fn = router_gate_gemv_m4_r1; break;
        case 6: fn = router_gate_gemv_m6_r1; break;
        case 8: fn = router_gate_gemv_m8_r1; break;
        default: fn = router_gate_gemv_m0_r1; break;
      }
    } else if (rows_per_cta == 2) {
      switch (m) {
        case 1: fn = router_gate_gemv_m1_r2; break;
        case 3: fn = router_gate_gemv_m3_r2; break;
        case 4: fn = router_gate_gemv_m4_r2; break;
        case 6: fn = router_gate_gemv_m6_r2; break;
        case 8: fn = router_gate_gemv_m8_r2; break;
        default: fn = router_gate_gemv_m0_r2; break;
      }
    } else {
      switch (m) {
        case 1: fn = router_gate_gemv_m1_r4; break;
        case 3: fn = router_gate_gemv_m3_r4; break;
        case 4: fn = router_gate_gemv_m4_r4; break;
        case 6: fn = router_gate_gemv_m6_r4; break;
        case 8: fn = router_gate_gemv_m8_r4; break;
        default: fn = router_gate_gemv_m0_r4; break;
      }
    }
    return launch_pdl(fn, grid, 128, 0, stream, x, w, logits, m, n, k);
  }

  const int sms = hlse_device::sm_count(device);
  if (sms <= 0) {
    return cudaErrorInvalidDevice;
  }

  // All three MMA kernels declare `__launch_bounds__(128, 4)` (up to 4 CTAs/SM).
  // Large M & wide N: switch to 32x32x64 cooperative XOR-swizzled MMA once 16x16 tiles exceed
  // `2 * sms` CTAs (`m32n32` produces 1/4 as many CTAs, so this guarantees `> sms / 2` CTAs on
  // `m32n32`; below that—such as `M=256, N=256` on 148 SMs—`m16n16` keeps all SMs busy instead of
  // starving half the device with 64 CTAs).
  const int64_t sms64 = static_cast<int64_t>(sms);
  const int64_t tiles_m32 = (static_cast<int64_t>(m) + 31) / 32;
  const int64_t tiles_n32 = (static_cast<int64_t>(n) + 31) / 32;
  const int64_t tiles_m16 = (static_cast<int64_t>(m) + 15) / 16;
  const int64_t tiles_n16 = (static_cast<int64_t>(n) + 15) / 16;
  if ((k % 64) == 0 && tiles_m16 * tiles_n16 > 2LL * sms64) {
    const dim3 grid(static_cast<unsigned>(tiles_n32), static_cast<unsigned>(tiles_m32), 1);
    return launch_pdl(router_gate_mma_m32n32_f32, grid, 128, 0, stream, x, w, logits, m, n, k);
  }

  // Medium M: switch from 16x8 to 16x16 zero-mainloop-barrier split-K MMA once 16x8 tiles exceed
  // `sms` CTAs (1 CTA/SM); below that, 16x8 doubles SM occupancy.
  const int64_t tiles_n8 = (static_cast<int64_t>(n) + 7) / 8;
  if (tiles_m16 * tiles_n8 > sms64) {
    const dim3 grid(static_cast<unsigned>(tiles_n16), static_cast<unsigned>(tiles_m16), 1);
    return launch_pdl(router_gate_mma_m16n16_f32, grid, 128, 0, stream, x, w, logits, m, n, k);
  }

  const dim3 grid(static_cast<unsigned>(tiles_n8), static_cast<unsigned>(tiles_m16), 1);
  return launch_pdl(router_gate_mma_m16n8_f32, grid, 128, 0, stream, x, w, logits, m, n, k);
}

cudaError_t launch_route_and_align(const hlse_router_overlap_call* call,
                                   const RouterDeviceScratch* scratch,
                                   int device,
                                   cudaStream_t stream) {
  const float* logits = call->logits;
  const auto* bias = static_cast<const float*>(call->bias);
  int32_t* routes = call->routes;
  int32_t* aligned = call->aligned;
  const int32_t tokens = static_cast<int32_t>(call->tokens);
  const int32_t experts = static_cast<int32_t>(call->experts);
  const int32_t top = static_cast<int32_t>(call->top);
  const int32_t first = static_cast<int32_t>(call->first);
  const int32_t held = static_cast<int32_t>(call->held);
  const int32_t capacity = static_cast<int32_t>(call->capacity);
  const int32_t block_count = static_cast<int32_t>(call->block_count);
  const float scale = call->scale;

  // Single-CTA fused `route_align` when the whole batch fits in 1-2 ultra-short passes on 1 SM:
  // - `experts <= 128`: 1 warp/token (`16` warps -> 1 pass for `tokens <= 16`)
  // - `experts > 128`: 4 warps/token (`4` groups -> 1-2 passes for `tokens <= 8`)
  if ((experts <= 128 && tokens <= 16) || (experts > 128 && tokens <= 8)) {
    using FusedFn = void (*)(const float*, const float*, int32_t*, int32_t*,
                             int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float);
    FusedFn fn = nullptr;
    if (top == 6) {
      if (experts <= 128) {
        fn = router_route_align_t6_e128_w1;
      } else if (experts <= 384) {
        fn = router_route_align_4w_t6_e384;
      } else {
        fn = router_route_align_4w_t6_e512;
      }
    } else {
      if (experts <= 128) {
        fn = router_route_align_t3_e128_w1;
      } else if (experts <= 384) {
        fn = router_route_align_4w_t3_e384;
      } else {
        fn = router_route_align_4w_t3_e512;
      }
    }
    return launch_pdl(
        fn, dim3(1, 1, 1), 512, 0, stream,
        logits, bias, routes, aligned, tokens, experts, first, held, capacity, block_count, scale);
  }

  // Fused 1-launch multi-CTA `route` + last-CTA deterministic `align` (`phase == 3` BS=32/64).
  if (scratch != nullptr && scratch->done_cnt != nullptr) {
    return launch_route_align_multi_sk(
        call, logits, experts, 1, scratch->done_cnt + 1, device, stream, false);
  }

  using RouteFn = void (*)(const float*, const float*, int32_t*, int32_t, int32_t, float);
  RouteFn route_fn = nullptr;
  dim3 route_grid(1, 1, 1);
  if (experts <= 128) {
    route_fn = (top == 6) ? router_route_t6_e128 : router_route_t3_e128;
    route_grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
  } else {
    if (top == 6) {
      route_fn = (experts <= 384) ? router_route_t6_e384 : router_route_t6_e512;
    } else {
      route_fn = (experts <= 384) ? router_route_t3_e384 : router_route_t3_e512;
    }
    route_grid = dim3(static_cast<unsigned>(tokens), 1, 1);
  }
  cudaError_t status =
      launch_pdl(route_fn, route_grid, 128, 0, stream, logits, bias, routes, tokens, experts, scale);
  if (status != cudaSuccess) {
    return status;
  }

  auto align_fn = (top == 6) ? router_align_t6_bm16 : router_align_t3_bm16;
  return launch_pdl(
      align_fn, dim3(1, 1, 1), 512, 0, stream,
      static_cast<const int32_t*>(routes), aligned, tokens, first, held, capacity, block_count);
}

// Compact split-K reduce + top-k direct staging into DeepGEMM MegaMoE's symmetric input slots
// (`phase == 9`). Supports arbitrary `tokens` fitting in `kMaxPartialFloats`.
cudaError_t launch_route_mega_sk(const hlse_router_overlap_call* call,
                                 const float* data_ptr,
                                 int32_t stride_n,
                                 int32_t splits,
                                 int32_t tok_base,
                                 int32_t total_tokens,
                                 int device,
                                 cudaStream_t stream) {
  const auto* bias = static_cast<const float*>(call->bias);
  auto* sym_base = static_cast<uint8_t*>(call->sym_unicast);
  auto* dst_idx = reinterpret_cast<int64_t*>(sym_base + call->topk_idx_bytes);
  auto* dst_weights = reinterpret_cast<float*>(sym_base + call->topk_weights_bytes);
  const int32_t tokens = static_cast<int32_t>(call->tokens);
  const int32_t experts = static_cast<int32_t>(call->experts);
  const int32_t top = static_cast<int32_t>(call->top);
  const float scale = call->scale;

  ensure_route_align_max_shared(device);

  using MegaSkFn = void (*)(const float*, const float*, const uint32_t*, const uint32_t*, int64_t*,
                            int64_t*, float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                            float);
  MegaSkFn fn = nullptr;
  dim3 grid(1, 1, 1);
  int threads = 128;

  if (experts <= 128) {
    threads = 128;
    grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
    fn = (top == 6) ? router_route_mega_sk_1w_e128_4t_t6
                    : router_route_mega_sk_1w_e128_4t_t3;
  } else if (tokens <= 128) {
    threads = 128;
    grid = dim3(static_cast<unsigned>(tokens), 1, 1);
    if (top == 6) {
      fn = (experts <= 384) ? router_route_mega_sk_4w_1t_t6_e384
                            : router_route_mega_sk_4w_1t_t6_e512;
    } else {
      fn = (experts <= 384) ? router_route_mega_sk_4w_1t_t3_e384
                            : router_route_mega_sk_4w_1t_t3_e512;
    }
  } else {
    threads = 512;
    grid = dim3(static_cast<unsigned>((tokens + 3) / 4), 1, 1);
    if (top == 6) {
      fn = (experts <= 384) ? router_route_mega_sk_4w_4t_t6_e384
                            : router_route_mega_sk_4w_4t_t6_e512;
    } else {
      fn = (experts <= 384) ? router_route_mega_sk_4w_4t_t3_e384
                            : router_route_mega_sk_4w_4t_t3_e512;
    }
  }
  return launch_pdl(
      fn, grid, threads, 0, stream,
      data_ptr, bias, call->live_ptr, call->slots_ptr, call->load_ptr, dst_idx, dst_weights,
      tokens, experts, stride_n, splits, tok_base, total_tokens, scale);
}

// `route_only` (phase 6) writes `routes` without the `Grouping` tile layout wherever the selected
// kernel can skip it. `record` (phase 7) writes the 8-row routed chain's route record into
// `aligned` from the one-cluster gate_route; only the `m <= 8` cluster path takes it (the caller
// checks `record_fits` first). `mega_stage` (phase 9) writes `(i64 topk_idx, f32 topk_weights)`
// directly into `sym_unicast` (`call->routes + {topk_idx_bytes, topk_weights_bytes}`) with
// `live_ptr` padding-row masking.
cudaError_t launch_router_pipeline(const hlse_router_overlap_call* call,
                                   const RouterDeviceScratch* scratch,
                                   cudaStream_t stream,
                                   int device,
                                   bool allow_tcgen05,
                                   bool route_only,
                                   bool record = false,
                                   bool unpack_out = false,
                                   bool mega_stage = false,
                                   int32_t tok_base = 0,
                                   int32_t total_tokens = 0) {
  const auto* x = static_cast<const __nv_bfloat16*>(call->x);
  const auto* w = static_cast<const __nv_bfloat16*>(call->weight);
  const auto* bias = static_cast<const float*>(call->bias);
  int32_t* routes = call->routes;
  int32_t* aligned = call->aligned;
  const int32_t m = static_cast<int32_t>(call->tokens);
  const int32_t n = static_cast<int32_t>(call->experts);
  const int32_t k = static_cast<int32_t>(call->hidden);
  const int32_t top = static_cast<int32_t>(call->top);
  const int32_t first = static_cast<int32_t>(call->first);
  const int32_t held = static_cast<int32_t>(call->held);
  const int32_t capacity = static_cast<int32_t>(call->capacity);
  const int32_t block_count = static_cast<int32_t>(call->block_count);
  const float scale = call->scale;

  // 0) Low-batch (`1 <= m <= 8`, `k == 5120`, `n == 384` target or `n == 128` DSpark draft)
  //    early-release cluster split-K `router_mma` (`2.6 KiB` SMEM, zero TMEM, zero global
  //    split-K partials, zero `cudaMemsetAsync`) + one-cluster fused `gate_route` (`1` CTA/token,
  //    `st.async` DSMEM gather, bitmap `aligned` build, post-top-k PDL release).
  if (m <= 8 && tok_base == 0 && k == 5120 && (n == 384 || n == 128) && (top == 6 || top == 3)) {
    float* logit_buf = (call->logits != nullptr) ? call->logits : scratch->partials;
    if (logit_buf != nullptr) {
      cudaError_t err = cudaSuccess;
      if (n == 384) {
        err = launch_pdl_cluster(
            router_mma_cluster_e384_k5120_w2_b8_c5,
            dim3(24u * 5u, 1u, 1u), 256, 5, stream,
            x, w, logit_buf, scratch->done_cnt, m);
        if (err != cudaSuccess) {
          return err;
        }
        auto route_fn = (top == 6) ? router_gate_route_cluster_e384_t6
                                   : router_gate_route_cluster_e384_t3;
        int32_t* eff_routes = mega_stage
            ? reinterpret_cast<int32_t*>(
                  static_cast<uint8_t*>(call->sym_unicast) + call->topk_idx_bytes)
            : routes;
        int32_t* eff_aligned = mega_stage
            ? reinterpret_cast<int32_t*>(
                  static_cast<uint8_t*>(call->sym_unicast) + call->topk_weights_bytes)
            : ((route_only && !unpack_out) ? nullptr : aligned);
        const int32_t eff_bc = mega_stage ? -2 : (unpack_out ? -1 : block_count);
        return launch_pdl_cluster(
            route_fn, dim3(static_cast<unsigned>(m), 1u, 1u), 384, m, stream,
            static_cast<const float*>(logit_buf), bias, call->live_ptr, call->slots_ptr,
            call->load_ptr, eff_routes, eff_aligned, m, first, held, capacity, eff_bc, scale,
            record ? 1 : 0);
      } else {
        err = launch_pdl_cluster(
            router_mma_cluster_e128_k5120_w4_c5,
            dim3(8u * 5u, 1u, 1u), 128, 5, stream,
            x, w, logit_buf, scratch->done_cnt, m);
        if (err != cudaSuccess) {
          return err;
        }
        auto route_fn = (top == 6) ? router_gate_route_cluster_e128_t6
                                   : router_gate_route_cluster_e128_t3;
        int32_t* eff_routes = mega_stage
            ? reinterpret_cast<int32_t*>(
                  static_cast<uint8_t*>(call->sym_unicast) + call->topk_idx_bytes)
            : routes;
        int32_t* eff_aligned = mega_stage
            ? reinterpret_cast<int32_t*>(
                  static_cast<uint8_t*>(call->sym_unicast) + call->topk_weights_bytes)
            : ((route_only && !unpack_out) ? nullptr : aligned);
        const int32_t eff_bc = mega_stage ? -2 : (unpack_out ? -1 : block_count);
        return launch_pdl_cluster(
            route_fn, dim3(static_cast<unsigned>(m), 1u, 1u), 128, m, stream,
            static_cast<const float*>(logit_buf), bias, call->live_ptr, call->slots_ptr,
            call->load_ptr, eff_routes, eff_aligned, m, first, held, capacity, eff_bc, scale,
            record ? 1 : 0);
      }
    }
  }

  // Fast split-K cooperative MMA / main-stream `tcgen05` + deterministic route/align path
  // (`K % 64 == 0`, `E % 8 == 0`, L2-resident device scratch available). Zero TMEM and low SMEM
  // (`24-36 KiB`) at `m <= 64` avoid SMEM contention with the started shared expert.
  if (scratch != nullptr && scratch->partials != nullptr && scratch->done_cnt != nullptr &&
      (k % 64) == 0 && k >= 64 && (n & 7) == 0) {
    const int32_t k_slabs = k / 64;

    // 1) Small-token single-launch deterministic `gate + route + align` (`m <= 8`):
    //    keep on non-TMEM auxiliary stream (`!allow_tcgen05`) and tiny narrow-expert DSpark
    //    (`n <= 128`, already `~8.1 us`); main-stream wide-expert BS=1 (`n > 128`, `m <= 8`)
    //    routes to main-stream 2D-TMA `tcgen05` `W128xX32` (`60` CTAs) + 1-CTA `redux` below.
    if (m <= 8 && (!allow_tcgen05 || n <= 128) &&
        ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u)) {
      const int32_t n_tiles = (n + 63) / 64;
      const int32_t n_pad = n_tiles * 64;
      const int32_t max_splits_mem =
          static_cast<int32_t>(kMaxPartialFloats / static_cast<size_t>(m * n_pad));
      int32_t splits = (120 + n_tiles - 1) / n_tiles;
      if (splits > 20) splits = 20;
      if (splits > k_slabs) splits = k_slabs;
      if (splits > max_splits_mem) splits = max_splits_mem;
      if (splits < 1) splits = 1;
      const int32_t slabs_per_split = (k_slabs + splits - 1) / splits;
      splits = (k_slabs + slabs_per_split - 1) / slabs_per_split;

      using GateRouteAlignFn = void (*)(
          const __nv_bfloat16*, const __nv_bfloat16*, const float*, float*, uint32_t*,
          int32_t*, int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
          int32_t, int32_t, int32_t, int32_t, float);
      GateRouteAlignFn fn = nullptr;
      if (top == 6) {
        if (n <= 128) {
          fn = router_gate_route_align_m16n64_t6_e128;
        } else if (n <= 384) {
          fn = router_gate_route_align_m16n64_t6_e384;
        } else {
          fn = router_gate_route_align_m16n64_t6_e512;
        }
      } else {
        if (n <= 128) {
          fn = router_gate_route_align_m16n64_t3_e128;
        } else if (n <= 384) {
          fn = router_gate_route_align_m16n64_t3_e384;
        } else {
          fn = router_gate_route_align_m16n64_t3_e512;
        }
      }
      const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(splits), 1);
      const cudaError_t zero_err =
          cudaMemsetAsync(scratch->done_cnt, 0, kCounters * sizeof(uint32_t), stream);
      if (zero_err != cudaSuccess) {
        return zero_err;
      }
      return launch_pdl(
          fn, grid, 256, 0, stream,
          x, w, bias, scratch->partials, scratch->done_cnt, routes, aligned,
          m, n, k, first, held, capacity, block_count, n_pad, slabs_per_split, splits, scale);
    }

    // 2) Above 32 tokens: main-stream 2D-TMA `tcgen05` (`W128xX32`) split-K `gate` ->
    //    same-stream PDL -> hardware `redux` `route_align_sk` on the forward's stream
    //    (`phase = 2`). At 32 tokens and fewer (8 requests' verification and their drafts) the
    //    split-K tcgen05 gate measured faster per call but slowed the fused all-reduce before
    //    it and the step as a whole, so those batches keep the paths below. The bound (32 tokens)
    //    is fitted on the 128K Pareto points (two fresh-server samples at 8 and 16 requests); no
    //    general rule is derived.
    if (allow_tcgen05 && m > 32) {
      int32_t splits = 0;
      int32_t n_pad = 0;
      cudaError_t tc_err = cudaSuccess;
      if (launch_gate_tcgen05_sk(call, scratch, device, stream, &splits, &n_pad, &tc_err)) {
        if (tc_err != cudaSuccess) {
          return tc_err;
        }
        if (mega_stage) {
          return launch_route_mega_sk(
              call, scratch->partials, n_pad, splits, tok_base,
              total_tokens > 0 ? total_tokens : m, device, stream);
        }
        return launch_route_align_multi_sk(
            call, scratch->partials, n_pad, splits, scratch->done_cnt + 1, device, stream,
            route_only, unpack_out);
      }
    }

    // 3) Lightweight non-TMEM cooperative split-K `gate` -> PDL -> multi-CTA `route_align_sk`
    //    (BS=4..16 `phase = 2` with `splits = 10` and `24-36 KiB` SMEM, plus `phase = 0` / TMA
    //    fallback).
    using GateSkFn = void (*)(const __nv_bfloat16*, const __nv_bfloat16*, float*, uint32_t*,
                              int32_t, int32_t, int32_t, int32_t, int32_t);
    GateSkFn gate_fn = nullptr;
    int32_t bm = 32;
    int32_t bn = 32;
    int32_t threads = 128;
    int32_t target_ctas = 120;
    int32_t max_splits_cap = 16;

    if (m <= 16) {
      gate_fn = router_gate_mma_m16n32_sk_f32;
      bm = 16;
      bn = 32;
      threads = 128;
      target_ctas = 120;
      max_splits_cap = 16;
    } else if (m <= 32) {
      gate_fn = router_gate_mma_m32n32_sk_f32;
      bm = 32;
      bn = 32;
      threads = 128;
      target_ctas = 120;
      max_splits_cap = 16;
    } else if (m <= 128) {
      gate_fn = router_gate_mma_m64n32_sk_f32;
      bm = 64;
      bn = 32;
      threads = 256;
      target_ctas = (m <= 64) ? 120 : 96;
      max_splits_cap = (m <= 64) ? 16 : 8;
    } else {
      gate_fn = router_gate_mma_m64n64_sk_f32;
      bm = 64;
      bn = 64;
      threads = 256;
      target_ctas = 96;
      max_splits_cap = 8;
    }

    const int32_t m_tiles = (m + bm - 1) / bm;
    const int32_t n_tiles = (n + bn - 1) / bn;
    const int32_t n_pad = n_tiles * bn;
    const int32_t base_ctas = m_tiles * n_tiles;
    const int32_t max_splits_mem =
        static_cast<int32_t>(kMaxPartialFloats / static_cast<size_t>(m * n_pad));
    int32_t splits = target_ctas / base_ctas;
    if (splits > max_splits_cap) splits = max_splits_cap;
    if (splits > k_slabs) splits = k_slabs;
    if (splits > max_splits_mem) splits = max_splits_mem;
    if (splits < 1) splits = 1;
    const int32_t slabs_per_split = (k_slabs + splits - 1) / splits;
    splits = (k_slabs + slabs_per_split - 1) / slabs_per_split;

    const dim3 gate_grid(
        static_cast<unsigned>(n_tiles),
        static_cast<unsigned>(m_tiles),
        static_cast<unsigned>(splits));
    cudaError_t status = launch_pdl(
        gate_fn, gate_grid, threads, 0, stream,
        x, w, scratch->partials, scratch->done_cnt, m, n, k, n_pad, slabs_per_split);
    if (status != cudaSuccess) {
      return status;
    }
    if (mega_stage) {
      return launch_route_mega_sk(
          call, scratch->partials, n_pad, splits, tok_base,
          total_tokens > 0 ? total_tokens : m, device, stream);
    }
    return launch_route_align_multi_sk(
        call, scratch->partials, n_pad, splits, scratch->done_cnt + 1, device, stream,
        route_only, unpack_out);
  }

  cudaError_t status =
      cudaMemsetAsync(scratch->done_cnt, 0, kCounters * sizeof(uint32_t), stream);
  if (status != cudaSuccess) {
    return status;
  }
  status = launch_gate(call, device, stream);
  if (status != cudaSuccess) {
    return status;
  }
  return launch_route_and_align(call, scratch, device, stream);
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_router_overlap_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  if (call->tokens <= 0 || call->held <= 0) {
    return 0;
  }
  const int64_t max_tokens_for_phase =
      (call->phase == 9) ? 8192 : static_cast<int64_t>(kMaxAlignTokens);
  if (call->experts <= 0 || call->experts > 512 || call->tokens > max_tokens_for_phase ||
      (call->hidden % 32) != 0 || call->held > 512 ||
      call->first < 0 ||
      (call->phase != 8 && call->phase != 9 && call->first + call->held > call->experts) ||
      (call->top != 3 && call->top != 6) || call->experts < call->top ||
      call->block_m != 16 ||
      (call->phase != 3 && (((reinterpret_cast<uintptr_t>(call->x) & 15u) != 0u) ||
                            ((reinterpret_cast<uintptr_t>(call->weight) & 15u) != 0u)))) {
    return fail(call->error, sizeof(call->error),
                "router_overlap_sm100 shape or alignment outside supported bounds");
  }

  // The forward's stream for phases 2, 4 and 6, the forward's branch stream for a started phase
  // 0, 3 or 5.
  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail(call->error, sizeof(call->error), "router_overlap_sm100 cannot read CUDA device");
  }
  if (call->partials == nullptr || call->counters == nullptr) {
    return fail(call->error, sizeof(call->error), "router_overlap_sm100 takes no split-K scratch");
  }
  RouterDeviceScratch scratch{call->partials, call->counters};
  const RouterDeviceScratch* scratch_ptr = &scratch;
  // Only `phase == 3` (standalone route+align after a cuBLAS gate) lacks an in-module split-K
  // gate kernel to zero `counters`; phases 0, 2 and 4 zero `counters` inside the gate kernel
  // (or via memset in the `m <= 8` 1-kernel / fallback paths), keeping the PDL chain unbroken.
  if (call->phase == 3 &&
      cudaMemsetAsync(call->counters, 0, kCounters * sizeof(uint32_t), stream) != cudaSuccess) {
    return fail(call->error, sizeof(call->error), "router_overlap_sm100 cannot zero its counters");
  }

  if (call->phase == 0 || call->phase == 3) {
    const cudaError_t status =
        (call->phase == 0)
            ? launch_router_pipeline(call, scratch_ptr, stream, device, false, false)
            : launch_route_and_align(call, scratch_ptr, device, stream);
    return status == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }

  if (call->phase == 4) {
    // The split-K gate alone, into the partials the reduce started after it (`phase = 5`) reads.
    int32_t splits = 0;
    int32_t n_pad = 0;
    cudaError_t tc_err = cudaSuccess;
    if (!launch_gate_tcgen05_sk(call, scratch_ptr, device, stream, &splits, &n_pad, &tc_err)) {
      return fail(call->error, sizeof(call->error),
                  "router_overlap_sm100 phase=4 cannot launch its split-K gate");
    }
    return tc_err == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(tc_err));
  }

  if (call->phase == 5) {
    // The split-K reduce + route + align of the gate `phase = 4` launched, started after it.
    int32_t splits = 0;
    int32_t n_pad = 0;
    int32_t slabs_per_split = 0;
    if (!gate_sk_split(call, &splits, &n_pad, &slabs_per_split)) {
      return fail(call->error, sizeof(call->error),
                  "router_overlap_sm100 phase=5 follows no split-K gate");
    }
    const int32_t eff_splits =
        gate_sk_uses_cluster8(call, splits, slabs_per_split) ? (splits / 8) : splits;
    const cudaError_t status = launch_route_align_multi_sk(
        call, scratch.partials, n_pad, eff_splits, scratch.done_cnt + 1, device, stream, false);
    return status == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }

  if (call->phase == 7) {
    // Phase 7 is phase 2 at 1-8 rows whose gate_route writes the 8-row routed chain's route
    // record into `aligned` (sized by the caller: record words, then one word per slot).
    const bool record_fits = call->tokens <= 8 && call->hidden == 5120 &&
                             (call->experts == 384 || call->experts == 128) &&
                             call->held % 32 == 0 && call->held <= 384 &&
                             call->aligned != nullptr &&
                             (call->logits != nullptr || scratch.partials != nullptr);
    if (!record_fits) {
      return fail(call->error, sizeof(call->error),
                  "router_overlap_sm100 phase=7 takes 1-8 rows of hidden 5120 over 128 or 384 "
                  "experts with a record buffer");
    }
    const cudaError_t status =
        launch_router_pipeline(call, scratch_ptr, stream, device, true, false, true);
    return status == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }

  if (call->phase == 2 || call->phase == 6 || call->phase == 8 || call->phase == 9) {
    // Phase 6 writes packed `routes` without `aligned`; phase 8 writes unpacked `(ids, weights)`
    // directly into `(call->routes, call->aligned)` for `DEP` (`collective::dispatch`); phase 9
    // writes `(i64 topk_idx, f32 topk_weights)` directly into `sym_unicast` (`call->routes +
    // {topk_idx_bytes, topk_weights_bytes}`) with `live_ptr` masking for DeepGEMM MegaMoE.
    if (call->phase == 8 || call->phase == 9) {
      const bool bias_aligned = (reinterpret_cast<uintptr_t>(call->bias) & 15u) == 0u;
      const bool low_batch_ok = call->tokens <= 8 && call->hidden == 5120 &&
                                (call->experts == 384 || call->experts == 128);
      const bool mid_batch_ok = call->tokens > 8 && (call->hidden % 64) == 0 &&
                                (call->experts & 7) == 0 && bias_aligned;
      const bool ptr_ok = (call->phase == 9)
                              ? (call->sym_unicast != nullptr)
                              : (call->routes != nullptr && call->aligned != nullptr);
      if (!ptr_ok || (!low_batch_ok && !mid_batch_ok)) {
        return fail(call->error, sizeof(call->error),
                    "router_overlap_sm100 phase=8/9 shape or alignment unsupported");
      }
    }
    if (call->phase == 9) {
      const int64_t n_pad_128 = ((call->experts + 127) / 128) * 128;
      int64_t max_chunk =
          static_cast<int64_t>(kMaxPartialFloats / static_cast<size_t>(n_pad_128));
      if (max_chunk > 64) {
        max_chunk = (max_chunk / 64) * 64;
      }
      if (call->tokens <= max_chunk) {
        const cudaError_t status = launch_router_pipeline(
            call, scratch_ptr, stream, device, true, false, false, false, true, 0,
            static_cast<int32_t>(call->tokens));
        return status == cudaSuccess
                   ? 0
                   : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
      }
      const int32_t total_tok = static_cast<int32_t>(call->tokens);
      const auto* x_base = static_cast<const uint8_t*>(call->x);
      for (int64_t off = 0; off < call->tokens; off += max_chunk) {
        const int64_t chunk = (call->tokens - off < max_chunk) ? (call->tokens - off) : max_chunk;
        hlse_router_overlap_call sub = *call;
        sub.x = x_base + off * call->hidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
        sub.tokens = chunk;
        sub.topk_idx_bytes = call->topk_idx_bytes + off * call->top * static_cast<int64_t>(sizeof(int64_t));
        sub.topk_weights_bytes =
            call->topk_weights_bytes + off * call->top * static_cast<int64_t>(sizeof(float));
        const cudaError_t status = launch_router_pipeline(
            &sub, scratch_ptr, stream, device, true, false, false, false, true,
            static_cast<int32_t>(off), total_tok);
        if (status != cudaSuccess) {
          return fail(call->error, sizeof(call->error), cudaGetErrorString(status));
        }
      }
      return 0;
    }
    const cudaError_t status = launch_router_pipeline(
        call, scratch_ptr, stream, device, true, call->phase == 6, false, call->phase == 8,
        false);
    return status == cudaSuccess
               ? 0
               : fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }

  return fail(call->error, sizeof(call->error),
              "router_overlap_sm100 takes phase 0, 2, 3, 4, 5, 6, 7, 8 or 9");
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. It raises the `tcgen05` gate's shared memory
/// (`ensure_tcgen05_smem`) and the route-align kernels' carveout (`ensure_route_align_max_shared`)
/// once per device: both are constants of the kernels, set here for every phase and shape, a
/// superset of what any one call's path sets. A launch falls back to the gate without tensor
/// memory when the gate's attributes cannot be set, so the plan refuses nothing for them either.
/// It runs nothing on the device (`plan->runs` stays 0): a phase-3 launch's counter clear is the
/// launch's own work on the call's memory.
extern "C" int32_t hlse_plan(
    const hlse_router_overlap_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_router_overlap_call*>(call);
  reported->error[0] = '\0';
  if (call->tokens <= 0 || call->held <= 0) {
    return 0;
  }
  int device = 0;
  if (hlse_device::current_device(&device) != cudaSuccess) {
    return fail(reported->error, sizeof(reported->error),
                "router_overlap_sm100 cannot read CUDA device");
  }
  if (ensure_tcgen05_smem(device, 0, router_gate_tcgen05_w128x32_sk_f32, kTcgen05SmemBytes) !=
      cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (ensure_tcgen05_smem(device, 1, router_gate_tcgen05_w128x32_sk_c8_f32, kTcgen05SmemBytes) !=
      cudaSuccess) {
    (void)cudaGetLastError();
  }
  ensure_route_align_max_shared(device);
  return 0;
}
