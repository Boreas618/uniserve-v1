// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a native CUDA library (`cuda.native`) for zero-TMEM attention
// overlap beside the forward in DeepSeek-V4.1-Flash:
// - `indexer_weights_proj_sm100` (`op=0`): non-TMEM BF16 warp-MMA (`m16n8k16`, FP32 accum -> BF16)
//   replacing non-PDL cuBLASLt `Gemm(indexer.weights_proj)` (`[M, 32] = [M, 5120] @ [32, 5120]^T`),
//   callable on the forward's stream with PDL or started beside the forward.
// - `compress_aux_sm100` (`op=1`): bit-exact non-TMEM `compress_sm100` (NVFP4 entry + MXFP4 index
//   key) started beside the forward behind `SliceSwizzledScales + indexer.wq_b + RopeHeadsIndex`.
// - `select_topk_full_blkmax_aux_sm100` (`op=2`) & `select_topk_candidates_reg512_aux_sm100`
//   (`op=3`): bit-exact non-TMEM 512-thread radix top-k kernels started beside the forward behind
//   main-stream `tcgen05` `Attention::wq_b`.
// - `select_candidate_blocks_blkmax_aux_sm100` (`op=4`): bit-exact non-TMEM layer-20 candidate
//   block selector started beside the forward behind main-stream `lamport_all_gather_i32`.
//
// Every op launches on the stream it is given: the forward's stream, or the forward's branch
// stream where the model starts it beside the forward (`hlse::compute::start`) and waits for
// it before reading its output (`Started::wait`). The module keeps no stream or event.
//
// Zero TMEM (`tcgen05`) instructions exist in this module, guaranteeing 0 concurrent TMEM
// allocations with main-stream `tcgen05` kernels and 0 B extra persistent GPU VRAM.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "device_state.cuh"
#include "overlap_launch.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_attn_overlap_call {
  const void* p0;
  const void* p1;
  const void* p2;
  const void* p3;
  const void* p4;
  const void* p5;
  const void* p6;
  const void* p7;
  const void* p8;
  const void* p9;
  const void* p10;
  void* out0;
  int64_t i0;
  int64_t i1;
  int64_t i2;
  int64_t i3;
  int64_t i4;
  int64_t i5;
  int64_t i6;
  int64_t i7;
  int64_t i8;
  float f0;
  float f1;
  float f2;
  float f3;
  int64_t op;
  char error[512];
} hlse_attn_overlap_call;

static_assert(sizeof(hlse_attn_overlap_call) == 704,
              "hlse_attn_overlap_call size must match attn_overlap_sm100_build.py");
static_assert(offsetof(hlse_attn_overlap_call, error) == 192,
              "hlse_attn_overlap_call::error offset must match metadata.json");

namespace {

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
#define ATTN_OVL_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define ATTN_OVL_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define ATTN_OVL_PDL_WAIT()
#define ATTN_OVL_PDL_RELEASE()
#endif

// ---------------------------------------------------------------------------
// Shared coherent/read-only device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t ovl_ld_i32(const void* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int64_t ovl_ld_i64(const void* p) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ovl_ld_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ovl_ld_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ovl_ld_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float4 ovl_ld_f32x4(const void* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ovl_ld_nc_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

template <typename T>
__device__ __forceinline__ const T* ovl_launder_after_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

// `cp.async` of 16 bytes (zero-filled past `src_bytes`) into shared memory, its groups, and
// shared-memory loads: the operand rings of the warp-MMA projections below.
__device__ __forceinline__ void ovl_cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void ovl_cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void ovl_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ uint4 ovl_ld_shared_u4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr));
  return v;
}

// ---------------------------------------------------------------------------
// 1. Non-TMEM warp-MMA BF16->BF16 `indexer_weights_proj_sm100` (`op=0`)
// ---------------------------------------------------------------------------
// Computes `out[M, N] = bf16(x[M, K] @ w[N, K]^T)` with FP32 accumulation using
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
// Grid: `(N / 8, ceil(M / 16), 1)`, Block: 256 threads (8 K-split warps): warp `w` accumulates
// the 32-deep blocks `w, w + 8, w + 16, ...` in that order from zero, and the warps' sums are
// added in warp order. A thread's three 16-byte pieces of a block (its weight row and its two
// rows of `x`) are `cp.async`ed into a shared-memory ring kProjStages blocks ahead and read back
// by the same thread, so the MMA chain never waits for a load it could have issued: the weight
// pieces of the first blocks before the dependency wait, the rows of `x` after it.
// Zero TMEM, 96 KiB dynamic + 4.5 KiB static SMEM, zero split-K scratch, full PDL.
constexpr int kProjWarps = 8;
constexpr int kProjThreads = 32 * kProjWarps;
constexpr int kProjStages = 8;
// A ring slot: every thread's weight piece, then its `x` row-`g` piece, then its row-`g + 8`
// piece, thread-major so a warp's accesses to one operand of a slot are 512 contiguous bytes.
constexpr int kProjSlotBytes = 3 * kProjThreads * 16;
constexpr size_t kProjSmemBytes = static_cast<size_t>(kProjStages) * kProjSlotBytes;

__global__ void __launch_bounds__(kProjThreads, 1) indexer_weights_proj_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols,
    int64_t depth) {
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(w_ptr);
  HLSE_PDL_CONSTANT(depth);
  constexpr int kWarps = kProjWarps;
  extern __shared__ __align__(16) uint8_t proj_smem[];
  const int tid = threadIdx.x;
  const int k_warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int n0 = static_cast<int>(blockIdx.x) * 8;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  const int k32_total = static_cast<int>(depth >> 5);
  // The blocks this warp accumulates: k_warp + j * kWarps for j < blocks.
  const int blocks = k_warp < k32_total ? (k32_total - k_warp + kWarps - 1) / kWarps : 0;

  constexpr uint32_t kOperand = kProjThreads * 16;
  const uint32_t ring =
      static_cast<uint32_t>(__cvta_generic_to_shared(proj_smem)) + static_cast<uint32_t>(tid) * 16u;
  auto slot = [&](int j) { return ring + static_cast<uint32_t>(j % kProjStages) * kProjSlotBytes; };
  auto column = [&](int j) {
    return static_cast<size_t>(k_warp + j * kWarps) * 32u + static_cast<size_t>(tid4) * 8u;
  };

  const __nv_bfloat16* w_row = w_ptr + static_cast<size_t>(n0 + gid) * static_cast<size_t>(depth);
  auto issue_w = [&](int j) { ovl_cp_async_16(slot(j), w_row + column(j), 16u); };

  // The weight pieces of the first kProjStages - 1 blocks, before the dependency wait.
#pragma unroll
  for (int j = 0; j < kProjStages - 1; ++j) {
    if (j < blocks) issue_w(j);
  }
  ovl_cp_async_commit();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();
  x_ptr = ovl_launder_after_wait(x_ptr);

  // Rows of `x` past `rows` are zero-filled (`src_bytes` 0 at a valid address).
  const bool r0_ok = (m0 + gid) < rows;
  const bool r1_ok = (m0 + gid + 8) < rows;
  const __nv_bfloat16* x_row0 =
      x_ptr + (r0_ok ? static_cast<size_t>(m0 + gid) * static_cast<size_t>(depth) : 0u);
  const __nv_bfloat16* x_row1 =
      x_ptr + (r1_ok ? static_cast<size_t>(m0 + gid + 8) * static_cast<size_t>(depth) : 0u);
  auto issue_x = [&](int j) {
    const size_t col = column(j);
    ovl_cp_async_16(slot(j) + kOperand, x_row0 + (r0_ok ? col : 0u), r0_ok ? 16u : 0u);
    ovl_cp_async_16(slot(j) + 2u * kOperand, x_row1 + (r1_ok ? col : 0u), r1_ok ? 16u : 0u);
  };
#pragma unroll
  for (int j = 0; j < kProjStages - 1; ++j) {
    if (j < blocks) issue_x(j);
    ovl_cp_async_commit();
  }

  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;

  auto transpose4 = [&](uint4 v, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    const uint32_t a = v.x;
    const uint32_t b = v.y;
    const uint32_t c = v.z;
    const uint32_t d = v.w;
    const uint32_t r1_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? a : b, 1);
    const uint32_t r1_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? c : d, 1);
    const uint32_t p0 = (tid4 & 1) ? r1_0 : a;
    const uint32_t p1 = (tid4 & 1) ? b : r1_0;
    const uint32_t p2 = (tid4 & 1) ? r1_1 : c;
    const uint32_t p3 = (tid4 & 1) ? d : r1_1;
    const uint32_t r2_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p0 : p2, 2);
    const uint32_t r2_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p1 : p3, 2);
    o0 = (tid4 & 2) ? r2_0 : p0;
    o1 = (tid4 & 2) ? r2_1 : p1;
    o2 = (tid4 & 2) ? p2 : r2_0;
    o3 = (tid4 & 2) ? p3 : r2_1;
  };

  for (int j = 0; j < blocks; ++j) {
    // Keep kProjStages - 1 blocks in flight: the slot refilled here was read at block j - 1. The
    // prologue's x groups are the most recent kProjStages - 1 at j = 0, and its weight group
    // precedes them, so waiting for all but kProjStages - 1 groups completes block j's pieces.
    if (j + kProjStages - 1 < blocks) {
      issue_w(j + kProjStages - 1);
      issue_x(j + kProjStages - 1);
    }
    ovl_cp_async_commit();
    ovl_cp_async_wait<kProjStages - 1>();

    const uint32_t s = slot(j);
    const uint4 w_raw = ovl_ld_shared_u4(s);
    const uint4 a0_raw = ovl_ld_shared_u4(s + kOperand);
    const uint4 a1_raw = ovl_ld_shared_u4(s + 2u * kOperand);

    uint32_t a0s0, a0s1, a0s2, a0s3;
    uint32_t a1s0, a1s1, a1s2, a1s3;
    uint32_t ws0, ws1, ws2, ws3;
    transpose4(a0_raw, a0s0, a0s1, a0s2, a0s3);
    transpose4(a1_raw, a1s0, a1s1, a1s2, a1s3);
    transpose4(w_raw, ws0, ws1, ws2, ws3);

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0s0), "r"(a1s0), "r"(a0s1), "r"(a1s1), "r"(ws0), "r"(ws1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0s2), "r"(a1s2), "r"(a0s3), "r"(a1s3), "r"(ws2), "r"(ws3));
  }
  ovl_cp_async_wait<0>();

  __shared__ float s_red[kWarps][16][9];
  const int nc0 = tid4 * 2;
  s_red[k_warp][gid][nc0] = d0;
  s_red[k_warp][gid][nc0 + 1] = d1;
  s_red[k_warp][gid + 8][nc0] = d2;
  s_red[k_warp][gid + 8][nc0 + 1] = d3;
  __syncthreads();

  if (tid < 64) {
    const int mr = tid >> 2;
    const int c2 = (tid & 3) << 1;
    if (m0 + mr < rows) {
      float s0 = 0.0f;
      float s1 = 0.0f;
#pragma unroll
      for (int kw = 0; kw < kWarps; ++kw) {
        s0 += s_red[kw][mr][c2];
        s1 += s_red[kw][mr][c2 + 1];
      }
      *reinterpret_cast<__nv_bfloat162*>(
          out_ptr + static_cast<size_t>(m0 + mr) * static_cast<size_t>(cols) + n0 + c2) =
          __floats2bfloat162_rn(s0, s1);
    }
  }
  __syncthreads();
  ATTN_OVL_PDL_RELEASE();
}

constexpr int kProjN16Stages = 3;
constexpr size_t kProjN16SmemBytes = static_cast<size_t>(kProjN16Stages) * kProjSlotBytes;

// Transposed N=16, M=8 warp-MMA `out[M, N] = bf16(x[M, K] @ w[N, K]^T)` (`cols % 16 == 0`):
// computes `out^T[16, 8] = w[16, K] @ x[8, K]^T` via `m16n8k16.row.col` with 2x fewer `x` reads
// and 36 KiB SMEM (vs 96 KiB -> 2+ CTAs/SM, eliminating SM contention with `deep_gemm` `wq_kv`).
__global__ void __launch_bounds__(kProjThreads, 2) indexer_weights_proj_n16_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t cols,
    int64_t depth) {
  HLSE_PDL_CONSTANT(w_ptr);
  HLSE_PDL_CONSTANT(depth);
  constexpr int kWarps = kProjWarps;
  extern __shared__ __align__(16) uint8_t proj_smem[];
  const int tid = threadIdx.x;
  const int k_warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int n0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int k32_total = static_cast<int>(depth >> 5);
  const int blocks = k_warp < k32_total ? (k32_total - k_warp + kWarps - 1) / kWarps : 0;

  constexpr uint32_t kOperand = kProjThreads * 16;
  const uint32_t ring =
      static_cast<uint32_t>(__cvta_generic_to_shared(proj_smem)) + static_cast<uint32_t>(tid) * 16u;
  auto slot = [&](int j) { return ring + static_cast<uint32_t>(j % kProjN16Stages) * kProjSlotBytes; };
  auto column = [&](int j) {
    return static_cast<size_t>(k_warp + j * kWarps) * 32u + static_cast<size_t>(tid4) * 8u;
  };

  const __nv_bfloat16* w_row0 = w_ptr + static_cast<size_t>(n0 + gid) * static_cast<size_t>(depth);
  const __nv_bfloat16* w_row1 =
      w_ptr + static_cast<size_t>(n0 + gid + 8) * static_cast<size_t>(depth);
  auto issue_w = [&](int j) {
    const size_t col = column(j);
    ovl_cp_async_16(slot(j), w_row0 + col, 16u);
    ovl_cp_async_16(slot(j) + kOperand, w_row1 + col, 16u);
  };

#pragma unroll
  for (int j = 0; j < kProjN16Stages - 1; ++j) {
    if (j < blocks) issue_w(j);
  }
  ovl_cp_async_commit();

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();
  x_ptr = ovl_launder_after_wait(x_ptr);

  const bool r_ok = (m0 + gid) < rows;
  const __nv_bfloat16* x_row =
      x_ptr + (r_ok ? static_cast<size_t>(m0 + gid) * static_cast<size_t>(depth) : 0u);
  auto issue_x = [&](int j) {
    const size_t col = column(j);
    ovl_cp_async_16(slot(j) + 2u * kOperand, x_row + (r_ok ? col : 0u), r_ok ? 16u : 0u);
  };
#pragma unroll
  for (int j = 0; j < kProjN16Stages - 1; ++j) {
    if (j < blocks) issue_x(j);
    ovl_cp_async_commit();
  }

  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;

  auto transpose4 = [&](uint4 v, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    const uint32_t a = v.x;
    const uint32_t b = v.y;
    const uint32_t c = v.z;
    const uint32_t d = v.w;
    const uint32_t r1_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? a : b, 1);
    const uint32_t r1_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 1) ? c : d, 1);
    const uint32_t p0 = (tid4 & 1) ? r1_0 : a;
    const uint32_t p1 = (tid4 & 1) ? b : r1_0;
    const uint32_t p2 = (tid4 & 1) ? r1_1 : c;
    const uint32_t p3 = (tid4 & 1) ? d : r1_1;
    const uint32_t r2_0 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p0 : p2, 2);
    const uint32_t r2_1 = __shfl_xor_sync(0xFFFFFFFFu, (tid4 & 2) ? p1 : p3, 2);
    o0 = (tid4 & 2) ? r2_0 : p0;
    o1 = (tid4 & 2) ? r2_1 : p1;
    o2 = (tid4 & 2) ? p2 : r2_0;
    o3 = (tid4 & 2) ? p3 : r2_1;
  };

  for (int j = 0; j < blocks; ++j) {
    if (j + kProjN16Stages - 1 < blocks) {
      issue_w(j + kProjN16Stages - 1);
      issue_x(j + kProjN16Stages - 1);
    }
    ovl_cp_async_commit();
    ovl_cp_async_wait<kProjN16Stages - 1>();

    const uint32_t s = slot(j);
    const uint4 w0_raw = ovl_ld_shared_u4(s);
    const uint4 w1_raw = ovl_ld_shared_u4(s + kOperand);
    const uint4 x_raw = ovl_ld_shared_u4(s + 2u * kOperand);

    uint32_t w0s0, w0s1, w0s2, w0s3;
    uint32_t w1s0, w1s1, w1s2, w1s3;
    uint32_t xs0, xs1, xs2, xs3;
    transpose4(w0_raw, w0s0, w0s1, w0s2, w0s3);
    transpose4(w1_raw, w1s0, w1s1, w1s2, w1s3);
    transpose4(x_raw, xs0, xs1, xs2, xs3);

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(w0s0), "r"(w1s0), "r"(w0s1), "r"(w1s1), "r"(xs0), "r"(xs1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(w0s2), "r"(w1s2), "r"(w0s3), "r"(w1s3), "r"(xs2), "r"(xs3));
  }
  ovl_cp_async_wait<0>();

  __shared__ float s_red[kWarps][8][17];
  const int mr0 = tid4 * 2;
  s_red[k_warp][mr0][gid] = d0;
  s_red[k_warp][mr0 + 1][gid] = d1;
  s_red[k_warp][mr0][gid + 8] = d2;
  s_red[k_warp][mr0 + 1][gid + 8] = d3;
  __syncthreads();

  if (tid < 64) {
    const int mr = tid >> 3;
    const int c2 = (tid & 7) << 1;
    if (m0 + mr < rows) {
      float s0 = 0.0f;
      float s1 = 0.0f;
#pragma unroll
      for (int kw = 0; kw < kWarps; ++kw) {
        s0 += s_red[kw][mr][c2];
        s1 += s_red[kw][mr][c2 + 1];
      }
      *reinterpret_cast<__nv_bfloat162*>(
          out_ptr + static_cast<size_t>(m0 + mr) * static_cast<size_t>(cols) + n0 + c2) =
          __floats2bfloat162_rn(s0, s1);
    }
  }
  __syncthreads();
  ATTN_OVL_PDL_RELEASE();
}

// ---------------------------------------------------------------------------
// 2. Non-TMEM `compress_aux_sm100` (`op=1`, bit-exact with `compress_sm100`)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t ovl_e8m0_pow2_ceil(float x) {
  const uint32_t bits = __float_as_uint(x);
  return static_cast<uint8_t>(((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u));
}

__device__ __forceinline__ uint16_t ovl_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float2 ovl_e4m3x2_to_f32x2(uint16_t bits) {
  uint32_t h2;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(bits));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ uint32_t ovl_e2m1_nibble(float v) {
  const uint32_t sign = (v < 0.0f) ? 8u : 0u;
  const float m = fabsf(v);
  uint32_t code = (m <= 0.25f) ? 0u : 1u;
  if (m >= 0.75f) code = 2u;
  if (m > 1.25f) code = 3u;
  if (m >= 1.75f) code = 4u;
  if (m > 2.5f) code = 5u;
  if (m >= 3.5f) code = 6u;
  if (m > 5.0f) code = 7u;
  return sign | code;
}

__device__ __forceinline__ float ovl_yarn_freq(
    float freq, int pair, float factor, float low, float high) {
  const float ramp = fminf(
      fmaxf(__fdiv_rn(__fsub_rn(static_cast<float>(pair), low), __fsub_rn(high, low)), 0.0f), 1.0f);
  const float smooth = __fsub_rn(1.0f, ramp);
  return __fadd_rn(
      __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)), __fmul_rn(freq, smooth));
}

__device__ __forceinline__ void ovl_sincosf(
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

__device__ __forceinline__ int32_t ovl_find_request_i32(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  if (requests <= 1) return 0;
  if (ovl_ld_i32(offsets) > token) return 0;
  int32_t lo = 0;
  int32_t hi = requests - 1;
  while (lo < hi) {
    const int32_t mid = (lo + hi + 1) >> 1;
    if (ovl_ld_i32(offsets + mid) <= token) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

template <int RATIO, int PROJ, bool YARN>
__global__ void __launch_bounds__(256) compress_aux_sm100(
    const float* __restrict__ proj_ptr,
    const __nv_bfloat16* __restrict__ norm_ptr,
    const __nv_bfloat16* __restrict__ wk_ptr,
    const __nv_bfloat16* __restrict__ k_norm_ptr,
    const float* __restrict__ freq_ptr,
    __nv_bfloat16* __restrict__ src_plane_ptr,
    const __nv_bfloat16* __restrict__ pool_kv_plane_ptr,
    const __nv_bfloat16* __restrict__ pool_sc_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_size,
    int64_t page_stride,
    int64_t entry_off,
    int64_t key_off,
    float eps,
    float factor,
    float low,
    float high) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(norm_ptr);
  HLSE_PDL_CONSTANT(wk_ptr);
  HLSE_PDL_CONSTANT(k_norm_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  const int32_t tok_i32 = static_cast<int32_t>(blockIdx.x);
  const int64_t tok = tok_i32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ __align__(16) __nv_bfloat16 s_latent[512];
  __shared__ __align__(16) float s_ikey[128];
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
  __shared__ float s_red[4];
  __shared__ int64_t s_own_idx;
  __shared__ int64_t s_m0_idx;

  // Preload only immutable weights (`norm`, `k_norm`, `freq`) and warm L2 with static `wk`.
  uint2 rg_norm = make_uint2(0u, 0u);
  float fk_norm = 0.0f;
  float freq_pre = 0.0f;
  if (warp < 4) {
    rg_norm = ovl_ld_nc_u2(norm_ptr + tid * 4);
    fk_norm = __bfloat162float(__ldg(k_norm_ptr + tid));
    if (tid < 32) {
      freq_pre = __ldg(freq_ptr + tid);
      if constexpr (YARN) {
        freq_pre = ovl_yarn_freq(freq_pre, tid, factor, low, high);
      }
    }
  }
  if (blockIdx.x == 0u) {
#pragma unroll
    for (int cl = 0; cl < 4; ++cl) {
      asm volatile("prefetch.global.L2 [%0];"
                   : : "l"(wk_ptr + static_cast<int64_t>(cl * 256 + tid) * 64));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();

  const int64_t slot = ovl_ld_i64(slots_ptr + tok_i32);
  const bool writes = (slot >= 0);
  const int32_t position = max(ovl_ld_i32(positions_ptr + tok_i32), 0);
  const bool active = writes && (((position + 1) % RATIO) == 0);
  if (!active) {
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  if (warp < 4) {
    if (tid == 0) {
      const int32_t req_i32 = static_cast<int32_t>(requests);
      const int32_t req = (req_i32 == static_cast<int32_t>(tokens) &&
                           ovl_ld_i32(offsets_ptr + tok_i32) == tok_i32 &&
                           ovl_ld_i32(offsets_ptr + tok_i32 + 1) == tok_i32 + 1)
                              ? tok_i32
                              : ovl_find_request_i32(offsets_ptr, req_i32, tok_i32);
      const int32_t pg_sz = static_cast<int32_t>(page_size);
      // Element offsets of the rows in each plane: the planes are fields of the context's pages
      // in the device arena, whose pages lie `page_stride` elements apart, a page's rows `width`.
      // The group's entry is written at its last position's cache slot (`page · page_size +
      // offset`), the base's slot of that position where its block is writable; only the group's
      // earlier member is read through the table.
      s_own_idx = (slot / page_size) * page_stride + (slot % page_size) * width;
      if constexpr (RATIO == 2) {
        const int32_t pos0 = position - 1;
        const int32_t pg0_idx = (pg_sz == 64) ? (pos0 >> 6) : (pos0 / pg_sz);
        const int32_t pg0_off = (pg_sz == 64) ? (pos0 & 63) : (pos0 % pg_sz);
        const int32_t pg0 = ovl_ld_i32(tables_ptr + static_cast<int64_t>(req) * pitch + pg0_idx);
        // As `compress_sm100`: an entry naming no page (`NO_PAGE`) reads page 0 rather than before
        // the arena.
        s_m0_idx = static_cast<int64_t>(max(pg0, 0)) * page_stride +
                   static_cast<int64_t>(pg0_off) * width;
      }
    }
    if (tid < 32) {
      const float start = static_cast<float>((position / RATIO) * RATIO);
      float s, c;
      ovl_sincosf(start * freq_pre, &s, &c);
      s_cos[tid] = c;
      s_sin[tid] = s;
    }
    if constexpr (RATIO == 2) {
      asm volatile("bar.sync 1, 128;" ::: "memory");
    }

    const int c4 = tid * 4;
    float lf[4];
    if constexpr (RATIO == 1) {
      const float4 p = ovl_ld_f32x4(proj_ptr + tok * PROJ + c4);
      lf[0] = p.x;
      lf[1] = p.y;
      lf[2] = p.z;
      lf[3] = p.w;
    } else {
      const int64_t own_idx = s_own_idx;
      const int64_t m0_idx = s_m0_idx;
      const float* kv0_p = reinterpret_cast<const float*>(pool_kv_plane_ptr + m0_idx);
      const float* kv1_p = reinterpret_cast<const float*>(pool_kv_plane_ptr + own_idx);
      const float* sc0_p = reinterpret_cast<const float*>(pool_sc_plane_ptr + m0_idx);
      const float* sc1_p = reinterpret_cast<const float*>(pool_sc_plane_ptr + own_idx);
      const float4 kv0 = ovl_ld_f32x4(kv0_p + c4);
      const float4 kv1 = ovl_ld_f32x4(kv1_p + c4);
      const float4 sc0 = ovl_ld_f32x4(sc0_p + c4);
      const float4 sc1 = ovl_ld_f32x4(sc1_p + c4);
      const float k0[4] = {kv0.x, kv0.y, kv0.z, kv0.w};
      const float k1[4] = {kv1.x, kv1.y, kv1.z, kv1.w};
      const float s0[4] = {sc0.x, sc0.y, sc0.z, sc0.w};
      const float s1[4] = {sc1.x, sc1.y, sc1.z, sc1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float m = fmaxf(s0[j], s1[j]);
        const float e0 = expf(s0[j] - m);
        const float e1 = expf(s1[j] - m);
        const float inv_e = 1.0f / (e0 + e1);
        lf[j] = (e0 * inv_e) * k0[j] + (e1 * inv_e) * k1[j];
      }
    }

    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      lf[j] = __bfloat162float(__float2bfloat16(lf[j]));
      sq = fmaf(lf[j], lf[j], sq);
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_red[warp] = sq;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const float l_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 512.0f) + eps);

    {
      const __nv_bfloat162* bn = reinterpret_cast<const __nv_bfloat162*>(&rg_norm);
      const float2 fn0 = __bfloat1622float2(bn[0]);
      const float2 fn1 = __bfloat1622float2(bn[1]);
      const __nv_bfloat162 b0 =
          __floats2bfloat162_rn(lf[0] * l_rms * fn0.x, lf[1] * l_rms * fn0.y);
      const __nv_bfloat162 b1 =
          __floats2bfloat162_rn(lf[2] * l_rms * fn1.x, lf[3] * l_rms * fn1.y);
      __nv_bfloat162 out2[2] = {b0, b1};
      *reinterpret_cast<uint2*>(s_latent + c4) = *reinterpret_cast<const uint2*>(out2);
      const float2 r0 = __bfloat1622float2(b0);
      const float2 r1 = __bfloat1622float2(b1);
      lf[0] = r0.x;
      lf[1] = r0.y;
      lf[2] = r1.x;
      lf[3] = r1.y;
    }

    {
      float v[4] = {lf[0], lf[1], lf[2], lf[3]};
      if (tid >= 112) {
        const int p0 = (tid - 112) * 2;
        const float c0 = s_cos[p0 + 0], s0 = s_sin[p0 + 0];
        const float c1 = s_cos[p0 + 1], s1 = s_sin[p0 + 1];
        v[0] = __bfloat162float(__float2bfloat16(lf[0] * c0 - lf[1] * s0));
        v[1] = __bfloat162float(__float2bfloat16(lf[0] * s0 + lf[1] * c0));
        v[2] = __bfloat162float(__float2bfloat16(lf[2] * c1 - lf[3] * s1));
        v[3] = __bfloat162float(__float2bfloat16(lf[2] * s1 + lf[3] * c1));
      }
      float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
      amax = fmaxf(amax, 6.0f * 0.001953125f);
      const uint16_t sc_pair = ovl_pack_e4m3x2(amax / 6.0f, 0.0f);
      const uint8_t sc_f8 = static_cast<uint8_t>(sc_pair & 0xFFu);
      const float sc_f32 = ovl_e4m3x2_to_f32x2(sc_pair).x;
      const uint32_t n0 = ovl_e2m1_nibble(fminf(fmaxf(v[0] / sc_f32, -6.0f), 6.0f));
      const uint32_t n1 = ovl_e2m1_nibble(fminf(fmaxf(v[1] / sc_f32, -6.0f), 6.0f));
      const uint32_t n2 = ovl_e2m1_nibble(fminf(fmaxf(v[2] / sc_f32, -6.0f), 6.0f));
      const uint32_t n3 = ovl_e2m1_nibble(fminf(fmaxf(v[3] / sc_f32, -6.0f), 6.0f));
      const uint16_t packed2 = static_cast<uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));
      uint8_t* ent_u8 = reinterpret_cast<uint8_t*>(src_plane_ptr + s_own_idx + entry_off);
      *reinterpret_cast<uint16_t*>(ent_u8 + tid * 2) = packed2;
      if ((tid & 3) == 0) {
        ent_u8[256 + (tid >> 2)] = sc_f8;
      }
    }
  }

  __syncthreads();
  {
    const int k16 = lane * 16;
    const uint4 sl0 = *reinterpret_cast<const uint4*>(s_latent + k16 + 0);
    const uint4 sl1 = *reinterpret_cast<const uint4*>(s_latent + k16 + 8);
    const __nv_bfloat162* bl0 = reinterpret_cast<const __nv_bfloat162*>(&sl0);
    const __nv_bfloat162* bl1 = reinterpret_cast<const __nv_bfloat162*>(&sl1);
    float xl[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __bfloat1622float2(bl0[j]);
      const float2 f1 = __bfloat1622float2(bl1[j]);
      xl[2 * j + 0] = f0.x;
      xl[2 * j + 1] = f0.y;
      xl[8 + 2 * j + 0] = f1.x;
      xl[8 + 2 * j + 1] = f1.y;
    }

    const int row_base = warp * 16;
    for (int i = 0; i < 16; i += 4) {
      const int r0 = row_base + i;
      const uint4 wa0 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 0) * 512 + k16));
      const uint4 wa1 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 1) * 512 + k16));
      const uint4 wa2 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 2) * 512 + k16));
      const uint4 wa3 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 3) * 512 + k16));
      const __nv_bfloat162* bwa0 = reinterpret_cast<const __nv_bfloat162*>(&wa0);
      const __nv_bfloat162* bwa1 = reinterpret_cast<const __nv_bfloat162*>(&wa1);
      const __nv_bfloat162* bwa2 = reinterpret_cast<const __nv_bfloat162*>(&wa2);
      const __nv_bfloat162* bwa3 = reinterpret_cast<const __nv_bfloat162*>(&wa3);
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = xl[2 * j + 0];
        const float x1 = xl[2 * j + 1];
        const float2 f0 = __bfloat1622float2(bwa0[j]);
        const float2 f1 = __bfloat1622float2(bwa1[j]);
        const float2 f2 = __bfloat1622float2(bwa2[j]);
        const float2 f3 = __bfloat1622float2(bwa3[j]);
        acc0 = fmaf(f0.x, x0, fmaf(f0.y, x1, acc0));
        acc1 = fmaf(f1.x, x0, fmaf(f1.y, x1, acc1));
        acc2 = fmaf(f2.x, x0, fmaf(f2.y, x1, acc2));
        acc3 = fmaf(f3.x, x0, fmaf(f3.y, x1, acc3));
      }
      const uint4 wb0 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 0) * 512 + k16 + 8));
      const uint4 wb1 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 1) * 512 + k16 + 8));
      const uint4 wb2 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 2) * 512 + k16 + 8));
      const uint4 wb3 = __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 3) * 512 + k16 + 8));
      const __nv_bfloat162* bwb0 = reinterpret_cast<const __nv_bfloat162*>(&wb0);
      const __nv_bfloat162* bwb1 = reinterpret_cast<const __nv_bfloat162*>(&wb1);
      const __nv_bfloat162* bwb2 = reinterpret_cast<const __nv_bfloat162*>(&wb2);
      const __nv_bfloat162* bwb3 = reinterpret_cast<const __nv_bfloat162*>(&wb3);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = xl[8 + 2 * j + 0];
        const float x1 = xl[8 + 2 * j + 1];
        const float2 f0 = __bfloat1622float2(bwb0[j]);
        const float2 f1 = __bfloat1622float2(bwb1[j]);
        const float2 f2 = __bfloat1622float2(bwb2[j]);
        const float2 f3 = __bfloat1622float2(bwb3[j]);
        acc0 = fmaf(f0.x, x0, fmaf(f0.y, x1, acc0));
        acc1 = fmaf(f1.x, x0, fmaf(f1.y, x1, acc1));
        acc2 = fmaf(f2.x, x0, fmaf(f2.y, x1, acc2));
        acc3 = fmaf(f3.x, x0, fmaf(f3.y, x1, acc3));
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, d);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, d);
        acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, d);
        acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, d);
      }
      if (lane == 0) {
        s_ikey[r0 + 0] = acc0;
        s_ikey[r0 + 1] = acc1;
        s_ikey[r0 + 2] = acc2;
        s_ikey[r0 + 3] = acc3;
      }
    }
  }
  __syncthreads();

  if (warp < 4) {
    float x = __bfloat162float(__float2bfloat16(s_ikey[tid]));
    float ksq = x * x;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, d);
    }
    if (lane == 0) s_red[warp] = ksq;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const float k_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    x = __bfloat162float(__float2bfloat16(x * k_rms * fk_norm));

    if (tid >= 64) {
      const float partner = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
      const int pair = (tid - 64) >> 1;
      const float c = s_cos[pair];
      const float s = s_sin[pair];
      const float rot = ((tid & 1) == 0) ? (x * c - partner * s) : (partner * s + x * c);
      x = __bfloat162float(__float2bfloat16(rot));
    }

    float kamax = fabsf(x);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, d));
    }
    kamax = fmaxf(kamax, 6.0f * 1.1754943508222875e-38f);
    const uint8_t kec = ovl_e8m0_pow2_ceil(kamax * (1.0f / 6.0f));
    const float kinv = __uint_as_float(static_cast<uint32_t>(254u - kec) << 23);
    const uint32_t knib = ovl_e2m1_nibble(fminf(fmaxf(x * kinv, -6.0f), 6.0f));
    const uint32_t khi = __shfl_xor_sync(0xFFFFFFFFu, knib, 1);

    uint8_t* key_u8 = reinterpret_cast<uint8_t*>(src_plane_ptr + s_own_idx + key_off);
    if ((tid & 1) == 0) {
      key_u8[tid >> 1] = static_cast<uint8_t>(knib | (khi << 4));
    }
    if (lane == 0) {
      key_u8[64 + warp] = kec;
    }
  }
  __syncthreads();
  ATTN_OVL_PDL_RELEASE();
}

// ---------------------------------------------------------------------------
// 3. Non-TMEM 512-thread radix top-k / block-max kernels (`op=2, 3, 4`)
//    Bit-exact with `radix_topk.cu` (0 TMEM, 0 spills, PDL-coherent).
// ---------------------------------------------------------------------------

constexpr int kBins11 = 2048;
constexpr int kBins10 = 1024;
constexpr int kThr512 = 512;
constexpr int kWarps16 = 16;

struct SplitResult {
  uint32_t bin;
  uint32_t gt;
  uint32_t cnt;
};

struct ThrCut {
  uint32_t thr;
  int32_t cutoff;
};

__device__ __forceinline__ void hist_add_warp(uint32_t* s_hist, uint32_t bin, bool valid) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, valid);
  if (!valid) return;
  const uint32_t same = __match_any_sync(mask, bin);
  const int leader = __ffs(same) - 1;
  if ((threadIdx.x & 31) == leader) {
    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(same)));
  }
}

__device__ __forceinline__ uint32_t warp_alloc(uint32_t* s_counter, bool pred) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
  const int lane = threadIdx.x & 31;
  uint32_t base = 0u;
  if (mask != 0u) {
    const int leader = __ffs(mask) - 1;
    if (lane == leader) base = atomicAdd(s_counter, static_cast<uint32_t>(__popc(mask)));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
  }
  return base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
}

template <int kBins>
__device__ __forceinline__ SplitResult find_pivot_desc_512(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  static constexpr int PER = kBins / kThr512;
  uint32_t sum_loc = 0u;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    sum_loc += s_hist[(kBins - 1) - (tid * PER + i)];
  }
  uint32_t inc = sum_loc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wv = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += v;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wv;
  }
  __syncthreads();
  const uint32_t base = s_warp_tot[warp] + (inc - sum_loc);
  if (base < target && base + sum_loc >= target) {
    uint32_t acc = base;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int idx = (kBins - 1) - (tid * PER + i);
      const uint32_t ci = s_hist[idx];
      if (acc + ci >= target) {
        s_res[0] = static_cast<uint32_t>(idx);
        s_res[1] = acc;
        s_res[2] = ci;
        break;
      }
      acc += ci;
    }
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    s_hist[(kBins - 1) - (tid * PER + i)] = 0u;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

template <int kBins>
__device__ __forceinline__ SplitResult find_pivot_asc_512(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  static constexpr int PER = kBins / kThr512;
  uint32_t sum_loc = 0u;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    sum_loc += s_hist[tid * PER + i];
  }
  uint32_t inc = sum_loc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wv = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += v;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wv;
  }
  __syncthreads();
  const uint32_t base = s_warp_tot[warp] + (inc - sum_loc);
  if (base < target && base + sum_loc >= target) {
    uint32_t acc = base;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int idx = tid * PER + i;
      const uint32_t ci = s_hist[idx];
      if (acc + ci >= target) {
        s_res[0] = static_cast<uint32_t>(idx);
        s_res[1] = acc;
        s_res[2] = ci;
        break;
      }
      acc += ci;
    }
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    s_hist[tid * PER + i] = 0u;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

template <int kN>
__device__ __forceinline__ void bitonic_sort_asc_512(int32_t* arr) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kN; i += kThr512) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = arr[i];
          const int32_t b = arr[ixj];
          const bool asc = (i & k) == 0;
          if ((asc && a > b) || (!asc && a < b)) {
            arr[i] = b;
            arr[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int kTopK, int kMaxWpt = 8>
__device__ __forceinline__ void bitmap_scan_emit_512(
    const uint32_t* __restrict__ s_bitmap,
    int32_t* __restrict__ s_sorted,
    uint32_t* __restrict__ s_warp_tot,
    int32_t* __restrict__ out_row,
    int32_t max_val_excl) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_words = (max_val_excl + 31) >> 5;
  const int wpt = (kMaxWpt == 1) ? 1 : ((n_words + kThr512 - 1) / kThr512);
  const int w0 = tid * wpt;
  uint32_t my_cnt = 0u;
  uint32_t wv[kMaxWpt];
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    if (j < wpt && (w0 + j) < n_words) {
      wv[j] = s_bitmap[w0 + j];
      my_cnt += __popc(wv[j]);
    } else {
      wv[j] = 0u;
    }
  }

  uint32_t w_inc = my_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    const uint32_t wt = (lane < kWarps16) ? s_warp_tot[lane] : 0u;
    uint32_t wi = wt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, d);
      if (lane >= d) wi += up;
    }
    if (lane < kWarps16) s_warp_tot[lane] = wi - wt;
  }
  __syncthreads();

  uint32_t pos = s_warp_tot[warp] + (w_inc - my_cnt);
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    uint32_t m = wv[j];
    const int32_t base = (w0 + j) << 5;
    while (m) {
      const int b = __ffs(m) - 1;
      s_sorted[pos++] = base + b;
      m &= (m - 1u);
    }
  }
  __syncthreads();

  int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
  const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
  for (int i = tid; i < kTopK / 4; i += kThr512) out4[i] = src4[i];
}

template <int kMaxVec, int kTopK>
__device__ __forceinline__ ThrCut reg_radix_select_512(
    const uint4 rv[kMaxVec],
    uint32_t vmask,
    int active_vecs,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      hist_add_warp(s_hist, rv[j].x >> 21, (vmask & (1u << (b + 0u))) != 0u);
      hist_add_warp(s_hist, rv[j].y >> 21, (vmask & (1u << (b + 1u))) != 0u);
      hist_add_warp(s_hist, rv[j].z >> 21, (vmask & (1u << (b + 2u))) != 0u);
      hist_add_warp(s_hist, rv[j].w >> 21, (vmask & (1u << (b + 3u))) != 0u);
    }
  }
  __syncthreads();
  const SplitResult r1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, kTopK);
  const uint32_t b1 = r1.bin;
  const uint32_t rem1 = kTopK - r1.gt;
  if (r1.cnt == rem1) {
    return ThrCut{b1 << 21, 0x7FFFFFFF};
  }

  uint32_t m1 = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if ((vmask & (1u << (b + 0u))) && ((rv[j].x >> 21) == b1)) m1 |= (1u << (b + 0u));
      if ((vmask & (1u << (b + 1u))) && ((rv[j].y >> 21) == b1)) m1 |= (1u << (b + 1u));
      if ((vmask & (1u << (b + 2u))) && ((rv[j].z >> 21) == b1)) m1 |= (1u << (b + 2u));
      if ((vmask & (1u << (b + 3u))) && ((rv[j].w >> 21) == b1)) m1 |= (1u << (b + 3u));
    }
  }
  if (__any_sync(0xFFFFFFFFu, m1 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m1 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, (rv[j].x >> 10) & 0x7FFu, (m1 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, (rv[j].y >> 10) & 0x7FFu, (m1 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, (rv[j].z >> 10) & 0x7FFu, (m1 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, (rv[j].w >> 10) & 0x7FFu, (m1 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  const SplitResult r2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, rem1);
  const uint32_t top22 = (b1 << 11) | r2.bin;
  const uint32_t rem2 = rem1 - r2.gt;
  if (r2.cnt == rem2) {
    return ThrCut{top22 << 10, 0x7FFFFFFF};
  }

  uint32_t m2 = 0u;
  if (m1 != 0u) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if ((m1 & (1u << (b + 0u))) && ((rv[j].x >> 10) == top22)) m2 |= (1u << (b + 0u));
        if ((m1 & (1u << (b + 1u))) && ((rv[j].y >> 10) == top22)) m2 |= (1u << (b + 1u));
        if ((m1 & (1u << (b + 2u))) && ((rv[j].z >> 10) == top22)) m2 |= (1u << (b + 2u));
        if ((m1 & (1u << (b + 3u))) && ((rv[j].w >> 10) == top22)) m2 |= (1u << (b + 3u));
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, m2 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m2 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, rv[j].x & 0x3FFu, (m2 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, rv[j].y & 0x3FFu, (m2 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, rv[j].z & 0x3FFu, (m2 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, rv[j].w & 0x3FFu, (m2 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  const SplitResult r3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, rem2);
  const uint32_t thr = (top22 << 10) | r3.bin;
  const uint32_t ties = rem2 - r3.gt;
  int32_t cutoff = 0x7FFFFFFF;
  if (r3.cnt > ties && ties > 0u) {
    uint32_t m3 = 0u;
    if (m2 != 0u) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if ((m2 & (1u << (b + 0u))) && (rv[j].x == thr)) m3 |= (1u << (b + 0u));
          if ((m2 & (1u << (b + 1u))) && (rv[j].y == thr)) m3 |= (1u << (b + 1u));
          if ((m2 & (1u << (b + 2u))) && (rv[j].z == thr)) m3 |= (1u << (b + 2u));
          if ((m2 & (1u << (b + 3u))) && (rv[j].w == thr)) m3 |= (1u << (b + 3u));
        }
      }
    }
    if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m3 & (0xFu << b)) != 0u)) {
            const uint32_t base = static_cast<uint32_t>((j * kThr512 + tid) << 2);
            hist_add_warp(s_hist, (base + 0u) >> 10, (m3 & (1u << (b + 0u))) != 0u);
            hist_add_warp(s_hist, (base + 1u) >> 10, (m3 & (1u << (b + 1u))) != 0u);
            hist_add_warp(s_hist, (base + 2u) >> 10, (m3 & (1u << (b + 2u))) != 0u);
            hist_add_warp(s_hist, (base + 3u) >> 10, (m3 & (1u << (b + 3u))) != 0u);
          }
        }
      }
    }
    __syncthreads();
    const SplitResult th = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ties);
    const uint32_t hb = th.bin;
    const uint32_t ln = ties - th.gt;
    if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m3 & (0xFu << b)) != 0u)) {
            const uint32_t base = static_cast<uint32_t>((j * kThr512 + tid) << 2);
            hist_add_warp(
                s_hist, (base + 0u) & 0x3FFu,
                ((m3 & (1u << (b + 0u))) != 0u) && (((base + 0u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 1u) & 0x3FFu,
                ((m3 & (1u << (b + 1u))) != 0u) && (((base + 1u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 2u) & 0x3FFu,
                ((m3 & (1u << (b + 2u))) != 0u) && (((base + 2u) >> 10) == hb));
            hist_add_warp(
                s_hist, (base + 3u) & 0x3FFu,
                ((m3 & (1u << (b + 3u))) != 0u) && (((base + 3u) >> 10) == hb));
          }
        }
      }
    }
    __syncthreads();
    const SplitResult tl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ln);
    cutoff = static_cast<int32_t>((hb << 10) | tl.bin);
  } else if (ties == 0u) {
    cutoff = -1;
  }
  return ThrCut{thr, cutoff};
}

template <int kMaxVec, bool kSkipZero>
__device__ __forceinline__ uint32_t load_vec_row_512(
    const uint32_t* __restrict__ row,
    int32_t n,
    int32_t force_max_idx,
    int active_vecs,
    uint4 rv[kMaxVec]) {
  const int tid = threadIdx.x;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t vec_n = n >> 2;
  uint32_t vmask = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    rv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (j < active_vecs) {
      const int32_t vi = j * kThr512 + tid;
      const int32_t base = vi << 2;
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if (vi < vec_n) {
        uint4 v = (n <= 16384) ? ovl_ld_u4(row4 + vi) : ovl_ld_cs_u4(row4 + vi);
        if (force_max_idx >= base && force_max_idx < base + 4) {
          const int lane4 = force_max_idx - base;
          if (lane4 == 0) v.x = 0xFFFFFFFFu;
          else if (lane4 == 1) v.y = 0xFFFFFFFFu;
          else if (lane4 == 2) v.z = 0xFFFFFFFFu;
          else v.w = 0xFFFFFFFFu;
        }
        rv[j] = v;
        if (!kSkipZero || v.x != 0u) vmask |= (1u << (b + 0u));
        if (!kSkipZero || v.y != 0u) vmask |= (1u << (b + 1u));
        if (!kSkipZero || v.z != 0u) vmask |= (1u << (b + 2u));
        if (!kSkipZero || v.w != 0u) vmask |= (1u << (b + 3u));
      } else if (base < n) {
        auto ld_one = [&](int k) -> uint32_t {
          const int32_t idx = base + k;
          if (idx >= n) return 0u;
          const uint32_t val = (idx == force_max_idx) ? 0xFFFFFFFFu : ovl_ld_u32(row + idx);
          if (!kSkipZero || val != 0u) vmask |= (1u << (b + static_cast<uint32_t>(k)));
          return val;
        };
        rv[j].x = ld_one(0);
        rv[j].y = ld_one(1);
        rv[j].z = ld_one(2);
        rv[j].w = ld_one(3);
      }
    }
  }
  return vmask;
}

constexpr int kBins256 = 256;
constexpr int kThr256 = 256;
constexpr int kWarps8 = 8;

__device__ __forceinline__ SplitResult find_pivot_desc_256(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int idx = 255 - tid;
  const uint32_t c = s_hist[idx];
  s_hist[idx] = 0u;
  uint32_t inc = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  uint32_t wbase = 0u;
#pragma unroll
  for (int w = 0; w < kWarps8; ++w) {
    if (w < warp) wbase += s_warp_tot[w];
  }
  const uint32_t gt = wbase + (inc - c);
  if (gt < target && gt + c >= target) {
    s_res[0] = static_cast<uint32_t>(idx);
    s_res[1] = gt;
    s_res[2] = c;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

__device__ __forceinline__ SplitResult find_pivot_asc_256(
    uint32_t* s_hist, uint32_t* s_warp_tot, uint32_t* s_res, uint32_t target) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint32_t c = s_hist[tid];
  s_hist[tid] = 0u;
  uint32_t inc = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, inc, d);
    if (lane >= d) inc += v;
  }
  if (lane == 31) s_warp_tot[warp] = inc;
  __syncthreads();
  uint32_t wbase = 0u;
#pragma unroll
  for (int w = 0; w < kWarps8; ++w) {
    if (w < warp) wbase += s_warp_tot[w];
  }
  const uint32_t gt = wbase + (inc - c);
  if (gt < target && gt + c >= target) {
    s_res[0] = static_cast<uint32_t>(tid);
    s_res[1] = gt;
    s_res[2] = c;
  }
  __syncthreads();
  return SplitResult{s_res[0], s_res[1], s_res[2]};
}

template <int kN>
__device__ __forceinline__ void bitonic_sort_asc_256(int32_t* arr) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kN; i += kThr256) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const int32_t a = arr[i];
          const int32_t b = arr[ixj];
          const bool asc = (i & k) == 0;
          if ((asc && a > b) || (!asc && a < b)) {
            arr[i] = b;
            arr[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int kTopK, int kMaxWpt = 1>
__device__ __forceinline__ void bitmap_scan_emit_256(
    const uint32_t* __restrict__ s_bitmap,
    int32_t* __restrict__ s_sorted,
    uint32_t* __restrict__ s_warp_tot,
    int32_t* __restrict__ out_row,
    int32_t max_val_excl) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_words = (max_val_excl + 31) >> 5;
  const int wpt = (kMaxWpt == 1) ? 1 : ((n_words + kThr256 - 1) / kThr256);
  const int w0 = tid * wpt;
  uint32_t my_cnt = 0u;
  uint32_t wv[kMaxWpt];
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    if (j < wpt && (w0 + j) < n_words) {
      wv[j] = s_bitmap[w0 + j];
      my_cnt += __popc(wv[j]);
    } else {
      wv[j] = 0u;
    }
  }

  uint32_t w_inc = my_cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_inc, d);
    if (lane >= d) w_inc += up;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();
  uint32_t wbase = 0u;
#pragma unroll
  for (int w = 0; w < kWarps8; ++w) {
    if (w < warp) wbase += s_warp_tot[w];
  }
  uint32_t pos = wbase + (w_inc - my_cnt);
#pragma unroll
  for (int j = 0; j < kMaxWpt; ++j) {
    uint32_t m = wv[j];
    const int32_t base = (w0 + j) << 5;
    while (m) {
      const int b = __ffs(m) - 1;
      s_sorted[pos++] = base + b;
      m &= (m - 1u);
    }
  }
  __syncthreads();

  int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
  const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
  if (tid < kTopK / 4) out4[tid] = src4[tid];
}

template <int kMaxVec, bool kSkipZero>
__device__ __forceinline__ uint32_t load_vec_row_256(
    const uint32_t* __restrict__ row,
    int32_t n,
    int active_vecs,
    uint4 rv[kMaxVec]) {
  const int tid = threadIdx.x;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t vec_n = n >> 2;
  uint32_t vmask = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    rv[j] = make_uint4(0u, 0u, 0u, 0u);
    if (j < active_vecs) {
      const int32_t vi = j * kThr256 + tid;
      const int32_t base = vi << 2;
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if (vi < vec_n) {
        const uint4 v = ovl_ld_u4(row4 + vi);
        rv[j] = v;
        if (!kSkipZero || v.x != 0u) vmask |= (1u << (b + 0u));
        if (!kSkipZero || v.y != 0u) vmask |= (1u << (b + 1u));
        if (!kSkipZero || v.z != 0u) vmask |= (1u << (b + 2u));
        if (!kSkipZero || v.w != 0u) vmask |= (1u << (b + 3u));
      } else if (base < n) {
        auto ld_one = [&](int k) -> uint32_t {
          const int32_t idx = base + k;
          if (idx >= n) return 0u;
          const uint32_t val = ovl_ld_u32(row + idx);
          if (!kSkipZero || val != 0u) vmask |= (1u << (b + static_cast<uint32_t>(k)));
          return val;
        };
        rv[j].x = ld_one(0);
        rv[j].y = ld_one(1);
        rv[j].z = ld_one(2);
        rv[j].w = ld_one(3);
      }
    }
  }
  return vmask;
}

template <int kMaxVec, int kTopK>
__device__ __forceinline__ ThrCut reg_radix_select_256(
    const uint4 rv[kMaxVec],
    uint32_t vmask,
    int active_vecs,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      hist_add_warp(s_hist, rv[j].x >> 24, (vmask & (1u << (b + 0u))) != 0u);
      hist_add_warp(s_hist, rv[j].y >> 24, (vmask & (1u << (b + 1u))) != 0u);
      hist_add_warp(s_hist, rv[j].z >> 24, (vmask & (1u << (b + 2u))) != 0u);
      hist_add_warp(s_hist, rv[j].w >> 24, (vmask & (1u << (b + 3u))) != 0u);
    }
  }
  __syncthreads();
  const SplitResult r1 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, kTopK);
  const uint32_t b1 = r1.bin;
  const uint32_t rem1 = kTopK - r1.gt;
  if (r1.cnt == rem1) {
    return ThrCut{b1 << 24, 0x7FFFFFFF};
  }

  uint32_t m1 = 0u;
#pragma unroll
  for (int j = 0; j < kMaxVec; ++j) {
    if (j < active_vecs) {
      const uint32_t b = static_cast<uint32_t>(j << 2);
      if ((vmask & (1u << (b + 0u))) && ((rv[j].x >> 24) == b1)) m1 |= (1u << (b + 0u));
      if ((vmask & (1u << (b + 1u))) && ((rv[j].y >> 24) == b1)) m1 |= (1u << (b + 1u));
      if ((vmask & (1u << (b + 2u))) && ((rv[j].z >> 24) == b1)) m1 |= (1u << (b + 2u));
      if ((vmask & (1u << (b + 3u))) && ((rv[j].w >> 24) == b1)) m1 |= (1u << (b + 3u));
    }
  }
  if (__any_sync(0xFFFFFFFFu, m1 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m1 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, (rv[j].x >> 16) & 0xFFu, (m1 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, (rv[j].y >> 16) & 0xFFu, (m1 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, (rv[j].z >> 16) & 0xFFu, (m1 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, (rv[j].w >> 16) & 0xFFu, (m1 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  const SplitResult r2 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem1);
  const uint32_t top16 = (b1 << 8) | r2.bin;
  const uint32_t rem2 = rem1 - r2.gt;
  if (r2.cnt == rem2) {
    return ThrCut{top16 << 16, 0x7FFFFFFF};
  }

  uint32_t m2 = 0u;
  if (m1 != 0u) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if ((m1 & (1u << (b + 0u))) && ((rv[j].x >> 16) == top16)) m2 |= (1u << (b + 0u));
        if ((m1 & (1u << (b + 1u))) && ((rv[j].y >> 16) == top16)) m2 |= (1u << (b + 1u));
        if ((m1 & (1u << (b + 2u))) && ((rv[j].z >> 16) == top16)) m2 |= (1u << (b + 2u));
        if ((m1 & (1u << (b + 3u))) && ((rv[j].w >> 16) == top16)) m2 |= (1u << (b + 3u));
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, m2 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m2 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, (rv[j].x >> 8) & 0xFFu, (m2 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, (rv[j].y >> 8) & 0xFFu, (m2 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, (rv[j].z >> 8) & 0xFFu, (m2 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, (rv[j].w >> 8) & 0xFFu, (m2 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  const SplitResult r3 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem2);
  const uint32_t top24 = (top16 << 8) | r3.bin;
  const uint32_t rem3 = rem2 - r3.gt;
  if (r3.cnt == rem3) {
    return ThrCut{top24 << 8, 0x7FFFFFFF};
  }

  uint32_t m3 = 0u;
  if (m2 != 0u) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if ((m2 & (1u << (b + 0u))) && ((rv[j].x >> 8) == top24)) m3 |= (1u << (b + 0u));
        if ((m2 & (1u << (b + 1u))) && ((rv[j].y >> 8) == top24)) m3 |= (1u << (b + 1u));
        if ((m2 & (1u << (b + 2u))) && ((rv[j].z >> 8) == top24)) m3 |= (1u << (b + 2u));
        if ((m2 & (1u << (b + 3u))) && ((rv[j].w >> 8) == top24)) m3 |= (1u << (b + 3u));
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, m3 != 0u)) {
#pragma unroll
    for (int j = 0; j < kMaxVec; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        if (__any_sync(0xFFFFFFFFu, (m3 & (0xFu << b)) != 0u)) {
          hist_add_warp(s_hist, rv[j].x & 0xFFu, (m3 & (1u << (b + 0u))) != 0u);
          hist_add_warp(s_hist, rv[j].y & 0xFFu, (m3 & (1u << (b + 1u))) != 0u);
          hist_add_warp(s_hist, rv[j].z & 0xFFu, (m3 & (1u << (b + 2u))) != 0u);
          hist_add_warp(s_hist, rv[j].w & 0xFFu, (m3 & (1u << (b + 3u))) != 0u);
        }
      }
    }
  }
  __syncthreads();
  const SplitResult r4 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem3);
  const uint32_t thr = (top24 << 8) | r4.bin;
  const uint32_t ties = rem3 - r4.gt;
  int32_t cutoff = 0x7FFFFFFF;
  if (r4.cnt > ties && ties > 0u) {
    uint32_t m4 = 0u;
    if (m3 != 0u) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if ((m3 & (1u << (b + 0u))) && (rv[j].x == thr)) m4 |= (1u << (b + 0u));
          if ((m3 & (1u << (b + 1u))) && (rv[j].y == thr)) m4 |= (1u << (b + 1u));
          if ((m3 & (1u << (b + 2u))) && (rv[j].z == thr)) m4 |= (1u << (b + 2u));
          if ((m3 & (1u << (b + 3u))) && (rv[j].w == thr)) m4 |= (1u << (b + 3u));
        }
      }
    }
    if (__any_sync(0xFFFFFFFFu, m4 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m4 & (0xFu << b)) != 0u)) {
            const uint32_t base = static_cast<uint32_t>((j * kThr256 + tid) << 2);
            hist_add_warp(s_hist, (base + 0u) >> 8, (m4 & (1u << (b + 0u))) != 0u);
            hist_add_warp(s_hist, (base + 1u) >> 8, (m4 & (1u << (b + 1u))) != 0u);
            hist_add_warp(s_hist, (base + 2u) >> 8, (m4 & (1u << (b + 2u))) != 0u);
            hist_add_warp(s_hist, (base + 3u) >> 8, (m4 & (1u << (b + 3u))) != 0u);
          }
        }
      }
    }
    __syncthreads();
    const SplitResult th = find_pivot_asc_256(s_hist, s_warp_tot, s_res, ties);
    const uint32_t hb = th.bin;
    const uint32_t ln = ties - th.gt;
    if (__any_sync(0xFFFFFFFFu, m4 != 0u)) {
#pragma unroll
      for (int j = 0; j < kMaxVec; ++j) {
        if (j < active_vecs) {
          const uint32_t b = static_cast<uint32_t>(j << 2);
          if (__any_sync(0xFFFFFFFFu, (m4 & (0xFu << b)) != 0u)) {
            const uint32_t base = static_cast<uint32_t>((j * kThr256 + tid) << 2);
            hist_add_warp(s_hist, (base + 0u) & 0xFFu,
                          ((m4 & (1u << (b + 0u))) != 0u) && (((base + 0u) >> 8) == hb));
            hist_add_warp(s_hist, (base + 1u) & 0xFFu,
                          ((m4 & (1u << (b + 1u))) != 0u) && (((base + 1u) >> 8) == hb));
            hist_add_warp(s_hist, (base + 2u) & 0xFFu,
                          ((m4 & (1u << (b + 2u))) != 0u) && (((base + 2u) >> 8) == hb));
            hist_add_warp(s_hist, (base + 3u) & 0xFFu,
                          ((m4 & (1u << (b + 3u))) != 0u) && (((base + 3u) >> 8) == hb));
          }
        }
      }
    }
    __syncthreads();
    const SplitResult tl = find_pivot_asc_256(s_hist, s_warp_tot, s_res, ln);
    cutoff = static_cast<int32_t>((hb << 8) | tl.bin);
  } else if (ties == 0u) {
    cutoff = -1;
  }
  return ThrCut{thr, cutoff};
}

// Streaming 8-bit 256-bin radix top-k over contiguous `row[0..n)` (`n <= 131072`) on 256 threads.
template <int kTopK, bool kSkipZero>
__device__ __forceinline__ ThrCut stream_radix_select_256(
    const uint32_t* __restrict__ row,
    int32_t n,
    uint32_t* s_hist,
    uint32_t* s_warp_tot,
    uint32_t* s_res) {
  const int tid = threadIdx.x;
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t vec_n = n >> 2;
  const int32_t tail0 = vec_n << 2;
  const int32_t full_vn = (vec_n + kThr256 - 1) & ~(kThr256 - 1);

  for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
    const bool iv = vi < vec_n;
    const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    hist_add_warp(s_hist, v.x >> 24, iv && (!kSkipZero || v.x != 0u));
    hist_add_warp(s_hist, v.y >> 24, iv && (!kSkipZero || v.y != 0u));
    hist_add_warp(s_hist, v.z >> 24, iv && (!kSkipZero || v.z != 0u));
    hist_add_warp(s_hist, v.w >> 24, iv && (!kSkipZero || v.w != 0u));
  }
  if (tid < (n - tail0)) {
    const uint32_t v = ovl_ld_u32(row + tail0 + tid);
    if (!kSkipZero || v != 0u) atomicAdd(&s_hist[v >> 24], 1u);
  }
  __syncthreads();
  const SplitResult r1 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, kTopK);
  const uint32_t b1 = r1.bin;
  const uint32_t rem1 = kTopK - r1.gt;
  if (r1.cnt == rem1) return ThrCut{b1 << 24, 0x7FFFFFFF};

  for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
    const bool iv = vi < vec_n;
    const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    hist_add_warp(s_hist, (v.x >> 16) & 0xFFu, iv && (!kSkipZero || v.x != 0u) && ((v.x >> 24) == b1));
    hist_add_warp(s_hist, (v.y >> 16) & 0xFFu, iv && (!kSkipZero || v.y != 0u) && ((v.y >> 24) == b1));
    hist_add_warp(s_hist, (v.z >> 16) & 0xFFu, iv && (!kSkipZero || v.z != 0u) && ((v.z >> 24) == b1));
    hist_add_warp(s_hist, (v.w >> 16) & 0xFFu, iv && (!kSkipZero || v.w != 0u) && ((v.w >> 24) == b1));
  }
  if (tid < (n - tail0)) {
    const uint32_t v = ovl_ld_u32(row + tail0 + tid);
    if ((!kSkipZero || v != 0u) && ((v >> 24) == b1)) atomicAdd(&s_hist[(v >> 16) & 0xFFu], 1u);
  }
  __syncthreads();
  const SplitResult r2 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem1);
  const uint32_t top16 = (b1 << 8) | r2.bin;
  const uint32_t rem2 = rem1 - r2.gt;
  if (r2.cnt == rem2) return ThrCut{top16 << 16, 0x7FFFFFFF};

  for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
    const bool iv = vi < vec_n;
    const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    hist_add_warp(s_hist, (v.x >> 8) & 0xFFu, iv && (!kSkipZero || v.x != 0u) && ((v.x >> 16) == top16));
    hist_add_warp(s_hist, (v.y >> 8) & 0xFFu, iv && (!kSkipZero || v.y != 0u) && ((v.y >> 16) == top16));
    hist_add_warp(s_hist, (v.z >> 8) & 0xFFu, iv && (!kSkipZero || v.z != 0u) && ((v.z >> 16) == top16));
    hist_add_warp(s_hist, (v.w >> 8) & 0xFFu, iv && (!kSkipZero || v.w != 0u) && ((v.w >> 16) == top16));
  }
  if (tid < (n - tail0)) {
    const uint32_t v = ovl_ld_u32(row + tail0 + tid);
    if ((!kSkipZero || v != 0u) && ((v >> 16) == top16)) atomicAdd(&s_hist[(v >> 8) & 0xFFu], 1u);
  }
  __syncthreads();
  const SplitResult r3 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem2);
  const uint32_t top24 = (top16 << 8) | r3.bin;
  const uint32_t rem3 = rem2 - r3.gt;
  if (r3.cnt == rem3) return ThrCut{top24 << 8, 0x7FFFFFFF};

  for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
    const bool iv = vi < vec_n;
    const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    hist_add_warp(s_hist, v.x & 0xFFu, iv && (!kSkipZero || v.x != 0u) && ((v.x >> 8) == top24));
    hist_add_warp(s_hist, v.y & 0xFFu, iv && (!kSkipZero || v.y != 0u) && ((v.y >> 8) == top24));
    hist_add_warp(s_hist, v.z & 0xFFu, iv && (!kSkipZero || v.z != 0u) && ((v.z >> 8) == top24));
    hist_add_warp(s_hist, v.w & 0xFFu, iv && (!kSkipZero || v.w != 0u) && ((v.w >> 8) == top24));
  }
  if (tid < (n - tail0)) {
    const uint32_t v = ovl_ld_u32(row + tail0 + tid);
    if ((!kSkipZero || v != 0u) && ((v >> 8) == top24)) atomicAdd(&s_hist[v & 0xFFu], 1u);
  }
  __syncthreads();
  const SplitResult r4 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, rem3);
  const uint32_t thr = (top24 << 8) | r4.bin;
  const uint32_t ties = rem3 - r4.gt;
  int32_t cutoff = 0x7FFFFFFF;
  if (r4.cnt > ties && ties > 0u) {
    // 3x 8-bit index tie-break handles indices up to 16M (`1M` capacity / `131K` blocks).
    uint32_t prefix = 0u;
    uint32_t rem_t = ties;
    if (n > 65536) {
      for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
        const bool iv = vi < vec_n;
        const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t b0 = static_cast<uint32_t>(vi << 2);
        hist_add_warp(s_hist, (b0 + 0u) >> 16, iv && v.x == thr);
        hist_add_warp(s_hist, (b0 + 1u) >> 16, iv && v.y == thr);
        hist_add_warp(s_hist, (b0 + 2u) >> 16, iv && v.z == thr);
        hist_add_warp(s_hist, (b0 + 3u) >> 16, iv && v.w == thr);
      }
      if (tid < (n - tail0)) {
        const uint32_t idx = static_cast<uint32_t>(tail0 + tid);
        if (ovl_ld_u32(row + idx) == thr) atomicAdd(&s_hist[idx >> 16], 1u);
      }
      __syncthreads();
      const SplitResult t0 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
      prefix = t0.bin;
      rem_t -= t0.gt;
    }
    for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
      const bool iv = vi < vec_n;
      const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t b0 = static_cast<uint32_t>(vi << 2);
      hist_add_warp(s_hist, ((b0 + 0u) >> 8) & 0xFFu, iv && v.x == thr && (((b0 + 0u) >> 16) == prefix));
      hist_add_warp(s_hist, ((b0 + 1u) >> 8) & 0xFFu, iv && v.y == thr && (((b0 + 1u) >> 16) == prefix));
      hist_add_warp(s_hist, ((b0 + 2u) >> 8) & 0xFFu, iv && v.z == thr && (((b0 + 2u) >> 16) == prefix));
      hist_add_warp(s_hist, ((b0 + 3u) >> 8) & 0xFFu, iv && v.w == thr && (((b0 + 3u) >> 16) == prefix));
    }
    if (tid < (n - tail0)) {
      const uint32_t idx = static_cast<uint32_t>(tail0 + tid);
      if (ovl_ld_u32(row + idx) == thr && (idx >> 16) == prefix) atomicAdd(&s_hist[(idx >> 8) & 0xFFu], 1u);
    }
    __syncthreads();
    const SplitResult t1 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
    const uint32_t top16_idx = (prefix << 8) | t1.bin;
    rem_t -= t1.gt;
    for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
      const bool iv = vi < vec_n;
      const uint4 v = iv ? ovl_ld_u4(row4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t b0 = static_cast<uint32_t>(vi << 2);
      hist_add_warp(s_hist, (b0 + 0u) & 0xFFu, iv && v.x == thr && (((b0 + 0u) >> 8) == top16_idx));
      hist_add_warp(s_hist, (b0 + 1u) & 0xFFu, iv && v.y == thr && (((b0 + 1u) >> 8) == top16_idx));
      hist_add_warp(s_hist, (b0 + 2u) & 0xFFu, iv && v.z == thr && (((b0 + 2u) >> 8) == top16_idx));
      hist_add_warp(s_hist, (b0 + 3u) & 0xFFu, iv && v.w == thr && (((b0 + 3u) >> 8) == top16_idx));
    }
    if (tid < (n - tail0)) {
      const uint32_t idx = static_cast<uint32_t>(tail0 + tid);
      if (ovl_ld_u32(row + idx) == thr && (idx >> 8) == top16_idx) atomicAdd(&s_hist[idx & 0xFFu], 1u);
    }
    __syncthreads();
    const SplitResult t2 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
    cutoff = static_cast<int32_t>((top16_idx << 8) | t2.bin);
  } else if (ties == 0u) {
    cutoff = -1;
  }
  return ThrCut{thr, cutoff};
}

template <int kRatio, int kTopK>
__global__ void __launch_bounds__(256, 3) select_topk_full_blkmax_aux_sm100(
    const uint32_t* __restrict__ scores,
    const uint32_t* __restrict__ blk_max,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t out_offset,
    int64_t capacity,
    int64_t max_blocks) {
  static_assert(kTopK <= 512, "blkmax requires kTopK <= 512");
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  __shared__ __align__(16) uint32_t s_bitmap[4096];
  __shared__ __align__(16) int32_t s_sorted[kTopK];
  __shared__ uint32_t s_hist[kBins256];
  __shared__ int32_t s_blks[kTopK];
  __shared__ uint32_t s_warp_tot[kWarps8];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  s_hist[tid] = 0u;
  s_bitmap[tid] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();

  int32_t pos = ovl_ld_i32(positions + token);
  if (pos < 0) pos = 0;
  const bool writes = ovl_ld_i64(slots + token) >= 0;
  const int32_t visible = writes ? min((pos + 1) / kRatio, static_cast<int32_t>(capacity)) : 0;
  int32_t* __restrict__ out_row = out + (out_offset + local_q) * kTopK;
  if (visible <= kTopK) {
    for (int i = tid; i < kTopK; i += kThr256) out_row[i] = (i < visible) ? i : -1;
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  const uint32_t* __restrict__ row = scores + local_q * capacity;

  // Fast 1-stage direct 8-bit radix paths for `visible <= 4096` (4 vecs/thr) and `<= 8192`
  // (8 vecs/thr): zero `blk_max` stage, 1-word/thread bitmap emit (`s_bitmap[0..256)` already
  // zeroed in the PDL prologue!).
  if (visible <= 4096) {
    const int active_vecs = (((visible + 3) >> 2) + kThr256 - 1) >> 8;
    uint4 rv[4];
    const uint32_t vmask = load_vec_row_256<4, false>(row, visible, active_vecs, rv);
    const ThrCut tc = reg_radix_select_256<4, kTopK>(rv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr256 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (b + 0u))) && ((rv[j].x > tc.thr) || (rv[j].x == tc.thr && (base + 0) <= tc.cutoff))) take |= 1u;
        if ((vmask & (1u << (b + 1u))) && ((rv[j].y > tc.thr) || (rv[j].y == tc.thr && (base + 1) <= tc.cutoff))) take |= 2u;
        if ((vmask & (1u << (b + 2u))) && ((rv[j].z > tc.thr) || (rv[j].z == tc.thr && (base + 2) <= tc.cutoff))) take |= 4u;
        if ((vmask & (1u << (b + 3u))) && ((rv[j].w > tc.thr) || (rv[j].w == tc.thr && (base + 3) <= tc.cutoff))) take |= 8u;
        if (take != 0u) atomicOr(&s_bitmap[base >> 5], take << (base & 31));
      }
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 1>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
    ATTN_OVL_PDL_RELEASE();
    return;
  }
  if (visible <= 8192) {
    const int active_vecs = (((visible + 3) >> 2) + kThr256 - 1) >> 8;
    uint4 rv[8];
    const uint32_t vmask = load_vec_row_256<8, false>(row, visible, active_vecs, rv);
    const ThrCut tc = reg_radix_select_256<8, kTopK>(rv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr256 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (b + 0u))) && ((rv[j].x > tc.thr) || (rv[j].x == tc.thr && (base + 0) <= tc.cutoff))) take |= 1u;
        if ((vmask & (1u << (b + 1u))) && ((rv[j].y > tc.thr) || (rv[j].y == tc.thr && (base + 1) <= tc.cutoff))) take |= 2u;
        if ((vmask & (1u << (b + 2u))) && ((rv[j].z > tc.thr) || (rv[j].z == tc.thr && (base + 2) <= tc.cutoff))) take |= 4u;
        if ((vmask & (1u << (b + 3u))) && ((rv[j].w > tc.thr) || (rv[j].w == tc.thr && (base + 3) <= tc.cutoff))) take |= 8u;
        if (take != 0u) atomicOr(&s_bitmap[base >> 5], take << (base & 31));
      }
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 1>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  // `visible > 8192` (up to 1M): 2-stage `blk_max` on 256 threads with 8-bit 256-bin radix.
  if (visible <= 131072) {
    const int n_bm_words = (visible + 31) >> 5;
    for (int i = kThr256 + tid; i < n_bm_words; i += kThr256) s_bitmap[i] = 0u;
  }

  const uint32_t* __restrict__ bm = blk_max + local_q * max_blocks;
  const int32_t full_blks = visible >> 3;
  const ThrCut btc = stream_radix_select_256<kTopK, false>(bm, full_blks, s_hist, s_warp_tot, s_res);
  const uint4* bm4 = reinterpret_cast<const uint4*>(bm);
  const int32_t vec_b = full_blks >> 2;
  const int32_t tail_b0 = vec_b << 2;
  const int32_t full_vb = (vec_b + kThr256 - 1) & ~(kThr256 - 1);
  for (int32_t vi = tid; vi < full_vb; vi += kThr256) {
    const bool iv = vi < vec_b;
    const uint4 v = iv ? ovl_ld_u4(bm4 + vi) : make_uint4(0u, 0u, 0u, 0u);
    const int32_t b0 = vi << 2;
    auto pb = [&](uint32_t val, int32_t b) {
      const bool tk = iv && ((val > btc.thr) || (val == btc.thr && b <= btc.cutoff));
      if (__any_sync(0xFFFFFFFFu, tk)) {
        const uint32_t p = warp_alloc(&s_out_cnt, tk);
        if (tk) s_blks[p] = b;
      }
    };
    pb(v.x, b0);
    pb(v.y, b0 + 1);
    pb(v.z, b0 + 2);
    pb(v.w, b0 + 3);
  }
  if (tid < 32) {
    const int32_t b = tail_b0 + tid;
    const bool ok = b < full_blks;
    const uint32_t v = ok ? ovl_ld_u32(bm + b) : 0u;
    const bool tk = ok && ((v > btc.thr) || (v == btc.thr && b <= btc.cutoff));
    const uint32_t p = warp_alloc(&s_out_cnt, tk);
    if (tk) s_blks[p] = b;
  }
  __syncthreads();

  // Stage 2: 256 threads x 2 selected blocks = 512 blocks = 4,096 elements + <= 7 tail elements.
  const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
  const int32_t blk0 = s_blks[tid];
  const int32_t blk1 = s_blks[tid + kThr256];
  const int32_t e0 = blk0 << 3;
  const int32_t e1 = blk1 << 3;
  const uint4 a0 = ovl_ld_u4(row4 + blk0 * 2 + 0);
  const uint4 c0 = ovl_ld_u4(row4 + blk0 * 2 + 1);
  const uint4 a1 = ovl_ld_u4(row4 + blk1 * 2 + 0);
  const uint4 c1 = ovl_ld_u4(row4 + blk1 * 2 + 1);
  const int32_t rem = visible & 7;
  const bool has_tail = (tid < rem);
  const int32_t ti = (full_blks << 3) + tid;
  const uint32_t tv = has_tail ? ovl_ld_u32(row + ti) : 0u;

  auto hist_17 = [&](uint32_t mask, int shift, uint32_t bitmask) {
    if (__any_sync(0xFFFFFFFFu, mask != 0u)) {
      hist_add_warp(s_hist, (a0.x >> shift) & bitmask, (mask & (1u << 0)) != 0u);
      hist_add_warp(s_hist, (a0.y >> shift) & bitmask, (mask & (1u << 1)) != 0u);
      hist_add_warp(s_hist, (a0.z >> shift) & bitmask, (mask & (1u << 2)) != 0u);
      hist_add_warp(s_hist, (a0.w >> shift) & bitmask, (mask & (1u << 3)) != 0u);
      hist_add_warp(s_hist, (c0.x >> shift) & bitmask, (mask & (1u << 4)) != 0u);
      hist_add_warp(s_hist, (c0.y >> shift) & bitmask, (mask & (1u << 5)) != 0u);
      hist_add_warp(s_hist, (c0.z >> shift) & bitmask, (mask & (1u << 6)) != 0u);
      hist_add_warp(s_hist, (c0.w >> shift) & bitmask, (mask & (1u << 7)) != 0u);
      hist_add_warp(s_hist, (a1.x >> shift) & bitmask, (mask & (1u << 8)) != 0u);
      hist_add_warp(s_hist, (a1.y >> shift) & bitmask, (mask & (1u << 9)) != 0u);
      hist_add_warp(s_hist, (a1.z >> shift) & bitmask, (mask & (1u << 10)) != 0u);
      hist_add_warp(s_hist, (a1.w >> shift) & bitmask, (mask & (1u << 11)) != 0u);
      hist_add_warp(s_hist, (c1.x >> shift) & bitmask, (mask & (1u << 12)) != 0u);
      hist_add_warp(s_hist, (c1.y >> shift) & bitmask, (mask & (1u << 13)) != 0u);
      hist_add_warp(s_hist, (c1.z >> shift) & bitmask, (mask & (1u << 14)) != 0u);
      hist_add_warp(s_hist, (c1.w >> shift) & bitmask, (mask & (1u << 15)) != 0u);
      if (__any_sync(0xFFFFFFFFu, (mask & (1u << 16)) != 0u)) {
        hist_add_warp(s_hist, (tv >> shift) & bitmask, (mask & (1u << 16)) != 0u);
      }
    }
  };
  auto filter_17 = [&](uint32_t prev_m, int shift, uint32_t want) -> uint32_t {
    uint32_t out_m = 0u;
    if (prev_m != 0u) {
      if ((prev_m & (1u << 0)) && ((a0.x >> shift) == want)) out_m |= 1u << 0;
      if ((prev_m & (1u << 1)) && ((a0.y >> shift) == want)) out_m |= 1u << 1;
      if ((prev_m & (1u << 2)) && ((a0.z >> shift) == want)) out_m |= 1u << 2;
      if ((prev_m & (1u << 3)) && ((a0.w >> shift) == want)) out_m |= 1u << 3;
      if ((prev_m & (1u << 4)) && ((c0.x >> shift) == want)) out_m |= 1u << 4;
      if ((prev_m & (1u << 5)) && ((c0.y >> shift) == want)) out_m |= 1u << 5;
      if ((prev_m & (1u << 6)) && ((c0.z >> shift) == want)) out_m |= 1u << 6;
      if ((prev_m & (1u << 7)) && ((c0.w >> shift) == want)) out_m |= 1u << 7;
      if ((prev_m & (1u << 8)) && ((a1.x >> shift) == want)) out_m |= 1u << 8;
      if ((prev_m & (1u << 9)) && ((a1.y >> shift) == want)) out_m |= 1u << 9;
      if ((prev_m & (1u << 10)) && ((a1.z >> shift) == want)) out_m |= 1u << 10;
      if ((prev_m & (1u << 11)) && ((a1.w >> shift) == want)) out_m |= 1u << 11;
      if ((prev_m & (1u << 12)) && ((c1.x >> shift) == want)) out_m |= 1u << 12;
      if ((prev_m & (1u << 13)) && ((c1.y >> shift) == want)) out_m |= 1u << 13;
      if ((prev_m & (1u << 14)) && ((c1.z >> shift) == want)) out_m |= 1u << 14;
      if ((prev_m & (1u << 15)) && ((c1.w >> shift) == want)) out_m |= 1u << 15;
      if ((prev_m & (1u << 16)) && ((tv >> shift) == want)) out_m |= 1u << 16;
    }
    return out_m;
  };

  const uint32_t m0 = 0xFFFFu | (has_tail ? (1u << 16) : 0u);
  hist_17(m0, 24, 0xFFu);
  __syncthreads();
  const SplitResult er1 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, kTopK);
  const uint32_t eb1 = er1.bin;
  const uint32_t erem1 = kTopK - er1.gt;
  uint32_t ethr;
  int32_t ecut = 0x7FFFFFFF;
  if (er1.cnt == erem1) {
    ethr = eb1 << 24;
  } else {
    const uint32_t m1 = filter_17(m0, 24, eb1);
    hist_17(m1, 16, 0xFFu);
    __syncthreads();
    const SplitResult er2 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, erem1);
    const uint32_t etop16 = (eb1 << 8) | er2.bin;
    const uint32_t erem2 = erem1 - er2.gt;
    if (er2.cnt == erem2) {
      ethr = etop16 << 16;
    } else {
      const uint32_t m2 = filter_17(m1, 16, etop16);
      hist_17(m2, 8, 0xFFu);
      __syncthreads();
      const SplitResult er3 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, erem2);
      const uint32_t etop24 = (etop16 << 8) | er3.bin;
      const uint32_t erem3 = erem2 - er3.gt;
      if (er3.cnt == erem3) {
        ethr = etop24 << 8;
      } else {
        const uint32_t m3 = filter_17(m2, 8, etop24);
        hist_17(m3, 0, 0xFFu);
        __syncthreads();
        const SplitResult er4 = find_pivot_desc_256(s_hist, s_warp_tot, s_res, erem3);
        ethr = (etop24 << 8) | er4.bin;
        const uint32_t eties = erem3 - er4.gt;
        if (er4.cnt > eties && eties > 0u) {
          const uint32_t m4 = filter_17(m3, 0, ethr);
          uint32_t pref = 0u;
          uint32_t rem_t = eties;
          if (visible > 65536) {
            if (__any_sync(0xFFFFFFFFu, m4 != 0u)) {
              const uint32_t h0 = static_cast<uint32_t>(e0) >> 16;
              const uint32_t h1 = static_cast<uint32_t>(e1) >> 16;
              for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, h0, (m4 & (1u << k)) != 0u);
              for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, h1, (m4 & (1u << (8 + k))) != 0u);
              if (__any_sync(0xFFFFFFFFu, (m4 & (1u << 16)) != 0u))
                hist_add_warp(s_hist, static_cast<uint32_t>(ti) >> 16, (m4 & (1u << 16)) != 0u);
            }
            __syncthreads();
            const SplitResult t0 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
            pref = t0.bin;
            rem_t -= t0.gt;
          }
          if (__any_sync(0xFFFFFFFFu, m4 != 0u)) {
            const bool ok0 = (static_cast<uint32_t>(e0) >> 16) == pref;
            const bool ok1 = (static_cast<uint32_t>(e1) >> 16) == pref;
            const uint32_t mid0 = (static_cast<uint32_t>(e0) >> 8) & 0xFFu;
            const uint32_t mid1 = (static_cast<uint32_t>(e1) >> 8) & 0xFFu;
            for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, mid0, ok0 && ((m4 & (1u << k)) != 0u));
            for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, mid1, ok1 && ((m4 & (1u << (8 + k))) != 0u));
            if (__any_sync(0xFFFFFFFFu, (m4 & (1u << 16)) != 0u)) {
              hist_add_warp(s_hist, (static_cast<uint32_t>(ti) >> 8) & 0xFFu,
                            ((m4 & (1u << 16)) != 0u) && ((static_cast<uint32_t>(ti) >> 16) == pref));
            }
          }
          __syncthreads();
          const SplitResult t1 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
          const uint32_t top16_i = (pref << 8) | t1.bin;
          rem_t -= t1.gt;
          if (__any_sync(0xFFFFFFFFu, m4 != 0u)) {
            const bool ok0 = (static_cast<uint32_t>(e0) >> 8) == top16_i;
            const bool ok1 = (static_cast<uint32_t>(e1) >> 8) == top16_i;
            const uint32_t lo0 = static_cast<uint32_t>(e0) & 0xFFu;
            const uint32_t lo1 = static_cast<uint32_t>(e1) & 0xFFu;
            for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, lo0 + k, ok0 && ((m4 & (1u << k)) != 0u));
            for (int k = 0; k < 8; ++k) hist_add_warp(s_hist, lo1 + k, ok1 && ((m4 & (1u << (8 + k))) != 0u));
            if (__any_sync(0xFFFFFFFFu, (m4 & (1u << 16)) != 0u)) {
              hist_add_warp(s_hist, static_cast<uint32_t>(ti) & 0xFFu,
                            ((m4 & (1u << 16)) != 0u) && ((static_cast<uint32_t>(ti) >> 8) == top16_i));
            }
          }
          __syncthreads();
          const SplitResult t2 = find_pivot_asc_256(s_hist, s_warp_tot, s_res, rem_t);
          ecut = static_cast<int32_t>((top16_i << 8) | t2.bin);
        } else if (eties == 0u) {
          ecut = -1;
        }
      }
    }
  }

  if (visible <= 131072) {
    auto emit_blk8 = [&](uint4 a, uint4 c, int32_t eb) {
      uint32_t m8 = 0u;
      if ((a.x > ethr) || (a.x == ethr && (eb + 0) <= ecut)) m8 |= 1u << 0;
      if ((a.y > ethr) || (a.y == ethr && (eb + 1) <= ecut)) m8 |= 1u << 1;
      if ((a.z > ethr) || (a.z == ethr && (eb + 2) <= ecut)) m8 |= 1u << 2;
      if ((a.w > ethr) || (a.w == ethr && (eb + 3) <= ecut)) m8 |= 1u << 3;
      if ((c.x > ethr) || (c.x == ethr && (eb + 4) <= ecut)) m8 |= 1u << 4;
      if ((c.y > ethr) || (c.y == ethr && (eb + 5) <= ecut)) m8 |= 1u << 5;
      if ((c.z > ethr) || (c.z == ethr && (eb + 6) <= ecut)) m8 |= 1u << 6;
      if ((c.w > ethr) || (c.w == ethr && (eb + 7) <= ecut)) m8 |= 1u << 7;
      if (m8 != 0u) atomicOr(&s_bitmap[eb >> 5], m8 << (eb & 31));
    };
    emit_blk8(a0, c0, e0);
    emit_blk8(a1, c1, e1);
    if (has_tail && ((tv > ethr) || (tv == ethr && ti <= ecut))) {
      atomicOr(&s_bitmap[ti >> 5], 1u << (ti & 31));
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 16>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
  } else {
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();
    auto emit_arr = [&](uint32_t v, int32_t idx, bool valid) {
      const bool tk = valid && ((v > ethr) || (v == ethr && idx <= ecut));
      if (__any_sync(0xFFFFFFFFu, tk)) {
        const uint32_t p = warp_alloc(&s_out_cnt, tk);
        if (tk) s_sorted[p] = idx;
      }
    };
    emit_arr(a0.x, e0 + 0, true);
    emit_arr(a0.y, e0 + 1, true);
    emit_arr(a0.z, e0 + 2, true);
    emit_arr(a0.w, e0 + 3, true);
    emit_arr(c0.x, e0 + 4, true);
    emit_arr(c0.y, e0 + 5, true);
    emit_arr(c0.z, e0 + 6, true);
    emit_arr(c0.w, e0 + 7, true);
    emit_arr(a1.x, e1 + 0, true);
    emit_arr(a1.y, e1 + 1, true);
    emit_arr(a1.z, e1 + 2, true);
    emit_arr(a1.w, e1 + 3, true);
    emit_arr(c1.x, e1 + 4, true);
    emit_arr(c1.y, e1 + 5, true);
    emit_arr(c1.z, e1 + 6, true);
    emit_arr(c1.w, e1 + 7, true);
    emit_arr(tv, ti, has_tail);
    __syncthreads();
    bitonic_sort_asc_256<kTopK>(s_sorted);
    int4* out4 = reinterpret_cast<int4*>(out_row);
    const int4* sout4 = reinterpret_cast<const int4*>(s_sorted);
    if (tid < kTopK / 4) out4[tid] = sout4[tid];
  }
  ATTN_OVL_PDL_RELEASE();
}

template <int kRatio, int kTopK, int kCblock, int kTopkBlocks>
__global__ void __launch_bounds__(256, 3) select_topk_candidates_reg512_aux_sm100(
    const uint32_t* __restrict__ scores,
    const int32_t* __restrict__ candidates,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t capacity) {
  static_assert(
      kTopK <= 512 && kCblock == 8 && kTopkBlocks * kCblock <= 16384,
      "REG512 requires kTopK<=512, kCblock==8, kTopkBlocks*kCblock<=16384");
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  __shared__ __align__(16) uint32_t s_bitmap[4096];
  __shared__ __align__(16) int32_t s_sorted[kTopK];
  __shared__ uint32_t s_hist[kBins256];
  __shared__ uint32_t s_warp_tot[kWarps8];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  s_hist[tid] = 0u;
  s_bitmap[tid] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();

  const int32_t pos = max(ovl_ld_i32(positions + token), 0);
  const int32_t visible =
      (ovl_ld_i64(slots + token) >= 0) ? min((pos + 1) / kRatio, static_cast<int32_t>(capacity)) : 0;
  int32_t* __restrict__ out_row = out + local_q * kTopK;

  if (visible <= kTopK) {
    for (int i = tid; i < kTopK; i += kThr256) out_row[i] = (i < visible) ? i : -1;
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  constexpr int32_t kCandCap = kTopkBlocks * kCblock;
  const int32_t num_blks = (visible + kCblock - 1) / kCblock;
  const bool identity_cand = (num_blks <= kTopkBlocks);
  const int32_t eff_cap = identity_cand ? (num_blks * kCblock) : kCandCap;
  const uint32_t* __restrict__ score_row = scores + local_q * kCandCap;

  // Register-resident 256-thread 8-bit radix fast paths for `eff_cap <= 4096` (4 vecs/thr) and
  // `<= 8192` (8 vecs/thr): zero `candidates` gathers, `s_bitmap[0..256)` already zeroed in PDL
  // prologue, 1-word/thread bitmap emit.
  if (eff_cap <= 4096) {
    const int active_vecs = ((eff_cap >> 2) + kThr256 - 1) >> 8;
    uint4 rv[4];
    const uint32_t vmask = load_vec_row_256<4, true>(score_row, eff_cap, active_vecs, rv);
    const ThrCut tc = reg_radix_select_256<4, kTopK>(rv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr256 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (b + 0u))) && ((rv[j].x > tc.thr) || (rv[j].x == tc.thr && (base + 0) <= tc.cutoff))) take |= 1u;
        if ((vmask & (1u << (b + 1u))) && ((rv[j].y > tc.thr) || (rv[j].y == tc.thr && (base + 1) <= tc.cutoff))) take |= 2u;
        if ((vmask & (1u << (b + 2u))) && ((rv[j].z > tc.thr) || (rv[j].z == tc.thr && (base + 2) <= tc.cutoff))) take |= 4u;
        if ((vmask & (1u << (b + 3u))) && ((rv[j].w > tc.thr) || (rv[j].w == tc.thr && (base + 3) <= tc.cutoff))) take |= 8u;
        if (take != 0u) atomicOr(&s_bitmap[base >> 5], take << (base & 31));
      }
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 1>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
    ATTN_OVL_PDL_RELEASE();
    return;
  }
  if (eff_cap <= 8192) {
    const int active_vecs = ((eff_cap >> 2) + kThr256 - 1) >> 8;
    uint4 rv[8];
    const uint32_t vmask = load_vec_row_256<8, true>(score_row, eff_cap, active_vecs, rv);
    const ThrCut tc = reg_radix_select_256<8, kTopK>(rv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr256 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (b + 0u))) && ((rv[j].x > tc.thr) || (rv[j].x == tc.thr && (base + 0) <= tc.cutoff))) take |= 1u;
        if ((vmask & (1u << (b + 1u))) && ((rv[j].y > tc.thr) || (rv[j].y == tc.thr && (base + 1) <= tc.cutoff))) take |= 2u;
        if ((vmask & (1u << (b + 2u))) && ((rv[j].z > tc.thr) || (rv[j].z == tc.thr && (base + 2) <= tc.cutoff))) take |= 4u;
        if ((vmask & (1u << (b + 3u))) && ((rv[j].w > tc.thr) || (rv[j].w == tc.thr && (base + 3) <= tc.cutoff))) take |= 8u;
        if (take != 0u) atomicOr(&s_bitmap[base >> 5], take << (base & 31));
      }
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 1>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  // `eff_cap > 8192` (`8K..16K` unfiltered or `> 16K` candidate-filtered `16,384` entries):
  // streaming 256-thread 8-bit radix from L2-cached 64 KB `score_row` (0 register spills).
  if (visible <= 131072) {
    const int n_bm_words = (visible + 31) >> 5;
    for (int i = kThr256 + tid; i < n_bm_words; i += kThr256) s_bitmap[i] = 0u;
  }
  const ThrCut tc =
      stream_radix_select_256<kTopK, true>(score_row, eff_cap, s_hist, s_warp_tot, s_res);
  const uint4* __restrict__ score4 = reinterpret_cast<const uint4*>(score_row);
  const int32_t vec_n = eff_cap >> 2;
  const int32_t* __restrict__ cand_row = candidates + local_q * kTopkBlocks;

  if (visible <= 131072) {
    for (int32_t vi = tid; vi < vec_n; vi += kThr256) {
      const uint4 v = ovl_ld_u4(score4 + vi);
      const int32_t base = vi << 2;
      uint32_t take = 0u;
      if (v.x != 0u && ((v.x > tc.thr) || (v.x == tc.thr && (base + 0) <= tc.cutoff))) take |= 1u;
      if (v.y != 0u && ((v.y > tc.thr) || (v.y == tc.thr && (base + 1) <= tc.cutoff))) take |= 2u;
      if (v.z != 0u && ((v.z > tc.thr) || (v.z == tc.thr && (base + 2) <= tc.cutoff))) take |= 4u;
      if (v.w != 0u && ((v.w > tc.thr) || (v.w == tc.thr && (base + 3) <= tc.cutoff))) take |= 8u;
      if (take != 0u) {
        const int32_t m0 =
            identity_cand ? base : ((ovl_ld_i32(cand_row + (base >> 3)) << 3) | (base & 7));
        atomicOr(&s_bitmap[m0 >> 5], take << (m0 & 31));
      }
    }
    __syncthreads();
    bitmap_scan_emit_256<kTopK, 16>(s_bitmap, s_sorted, s_warp_tot, out_row, visible);
  } else {
    const int32_t full_vn = (vec_n + kThr256 - 1) & ~(kThr256 - 1);
    for (int32_t vi = tid; vi < full_vn; vi += kThr256) {
      const bool iv = vi < vec_n;
      const uint4 v = iv ? ovl_ld_u4(score4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      const int32_t base = vi << 2;
      auto emit_arr = [&](uint32_t val, int32_t raw_idx) {
        const bool tk = iv && val != 0u && ((val > tc.thr) || (val == tc.thr && raw_idx <= tc.cutoff));
        if (__any_sync(0xFFFFFFFFu, tk)) {
          const uint32_t p = warp_alloc(&s_out_cnt, tk);
          if (tk) {
            const int32_t blk = ovl_ld_i32(cand_row + (raw_idx >> 3));
            s_sorted[p] = (blk << 3) | (raw_idx & 7);
          }
        }
      };
      emit_arr(v.x, base + 0);
      emit_arr(v.y, base + 1);
      emit_arr(v.z, base + 2);
      emit_arr(v.w, base + 3);
    }
    __syncthreads();
    bitonic_sort_asc_256<kTopK>(s_sorted);
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    const int4* __restrict__ src4 = reinterpret_cast<const int4*>(s_sorted);
    if (tid < kTopK / 4) out4[tid] = src4[tid];
  }
  ATTN_OVL_PDL_RELEASE();
}

template <int kRatio, int kCblock, int kTopkBlocks>
__global__ void __launch_bounds__(512, 2) select_candidate_blocks_blkmax_aux_sm100(
    const uint32_t* __restrict__ blk_max,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t out_offset,
    int64_t capacity,
    int64_t max_blocks) {
  static_assert(kCblock == 8 && kTopkBlocks <= 3840, "requires kCblock=8, kTopkBlocks<=3840");
  const int64_t local_q = blockIdx.x;
  const int64_t token = q_offset + local_q;
  const int tid = threadIdx.x;

  __shared__ __align__(16) uint32_t s_bitmap[512];
  __shared__ __align__(16) int32_t s_sorted[kTopkBlocks];
  __shared__ uint32_t s_hist[kBins11];
  __shared__ uint32_t s_warp_tot[kWarps16];
  __shared__ uint32_t s_res[4];
  __shared__ uint32_t s_out_cnt;

  for (int i = tid; i < kBins11; i += kThr512) s_hist[i] = 0u;
  s_bitmap[tid] = 0u;
  if (tid == 0) s_out_cnt = 0u;
  __syncthreads();
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();

  int32_t pos = ovl_ld_i32(positions + token);
  if (pos < 0) pos = 0;
  const bool writes = ovl_ld_i64(slots + token) >= 0;
  const int32_t visible = writes ? min((pos + 1) / kRatio, static_cast<int32_t>(capacity)) : 0;
  const int32_t num_blks = (visible + kCblock - 1) / kCblock;
  if (num_blks <= kTopkBlocks) {
    int32_t* __restrict__ out_row = out + (out_offset + local_q) * kTopkBlocks;
    for (int i = tid; i < kTopkBlocks; i += kThr512) out_row[i] = (i < num_blks) ? i : -1;
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  if (num_blks <= 16384) {
    const int active_vecs = (((num_blks + 3) >> 2) + kThr512 - 1) >> 9;
    uint4 bv[8];
    const uint32_t vmask = load_vec_row_512<8, false>(
        blk_max + local_q * max_blocks, num_blks, num_blks - 1, active_vecs, bv);
    const ThrCut tc =
        reg_radix_select_512<8, kTopkBlocks>(bv, vmask, active_vecs, s_hist, s_warp_tot, s_res);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < active_vecs) {
        const uint32_t bm_b = static_cast<uint32_t>(j << 2);
        const int32_t base = (j * kThr512 + tid) << 2;
        uint32_t take = 0u;
        if ((vmask & (1u << (bm_b + 0u))) &&
            ((bv[j].x > tc.thr) || (bv[j].x == tc.thr && (base + 0) <= tc.cutoff)))
          take |= 1u;
        if ((vmask & (1u << (bm_b + 1u))) &&
            ((bv[j].y > tc.thr) || (bv[j].y == tc.thr && (base + 1) <= tc.cutoff)))
          take |= 2u;
        if ((vmask & (1u << (bm_b + 2u))) &&
            ((bv[j].z > tc.thr) || (bv[j].z == tc.thr && (base + 2) <= tc.cutoff)))
          take |= 4u;
        if ((vmask & (1u << (bm_b + 3u))) &&
            ((bv[j].w > tc.thr) || (bv[j].w == tc.thr && (base + 3) <= tc.cutoff)))
          take |= 8u;
        if (take != 0u) {
          atomicOr(&s_bitmap[base >> 5], take << (base & 31));
        }
      }
    }
    __syncthreads();
    bitmap_scan_emit_512<kTopkBlocks, 1>(
        s_bitmap, s_sorted, s_warp_tot, out + (out_offset + local_q) * kTopkBlocks, num_blks);
  } else {
    const uint32_t* __restrict__ bm = blk_max + local_q * max_blocks;
    const int32_t last_blk = num_blks - 1;
    auto load_b = [&](int32_t b) -> uint32_t {
      return (b == last_blk) ? 0xFFFFFFFFu : ovl_ld_u32(bm + b);
    };
    const int32_t full_b = (num_blks + kThr512 - 1) & ~(kThr512 - 1);
    for (int32_t b = tid; b < full_b; b += kThr512) {
      const bool ok = b < num_blks;
      hist_add_warp(s_hist, ok ? (load_b(b) >> 21) : 0u, ok);
    }
    __syncthreads();
    const SplitResult r1 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, kTopkBlocks);
    const uint32_t b1 = r1.bin;
    const uint32_t rem1 = kTopkBlocks - r1.gt;

    for (int32_t b = tid; b < full_b; b += kThr512) {
      const bool ok = b < num_blks;
      const uint32_t v = ok ? load_b(b) : 0u;
      hist_add_warp(s_hist, (v >> 10) & 0x7FFu, ok && ((v >> 21) == b1));
    }
    __syncthreads();
    const SplitResult r2 = find_pivot_desc_512<kBins11>(s_hist, s_warp_tot, s_res, rem1);
    const uint32_t top22 = (b1 << 11) | r2.bin;
    const uint32_t rem2 = rem1 - r2.gt;

    for (int32_t b = tid; b < full_b; b += kThr512) {
      const bool ok = b < num_blks;
      const uint32_t v = ok ? load_b(b) : 0u;
      hist_add_warp(s_hist, v & 0x3FFu, ok && ((v >> 10) == top22));
    }
    __syncthreads();
    const SplitResult r3 = find_pivot_desc_512<kBins10>(s_hist, s_warp_tot, s_res, rem2);
    const uint32_t thr = (top22 << 10) | r3.bin;
    const uint32_t ties = rem2 - r3.gt;

    int32_t cutoff = num_blks;
    if (r3.cnt > ties && ties > 0u) {
      for (int32_t b = tid; b < full_b; b += kThr512) {
        const bool ok = (b < num_blks) && (load_b(b) == thr);
        hist_add_warp(s_hist, static_cast<uint32_t>(b) >> 10, ok);
      }
      __syncthreads();
      const SplitResult bh = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, ties);
      const uint32_t hb = bh.bin;
      const uint32_t rem_b = ties - bh.gt;
      for (int i = tid; i < kBins10; i += kThr512) {
        const int32_t b = static_cast<int32_t>((hb << 10) | static_cast<uint32_t>(i));
        s_hist[i] = (b < num_blks && load_b(b) == thr) ? 1u : 0u;
      }
      __syncthreads();
      const SplitResult bl = find_pivot_asc_512<kBins10>(s_hist, s_warp_tot, s_res, rem_b);
      cutoff = static_cast<int32_t>((hb << 10) | bl.bin);
    } else if (ties == 0u) {
      cutoff = -1;
    }

    for (int32_t b = tid; b < full_b; b += kThr512) {
      const bool ok = b < num_blks;
      const uint32_t v = ok ? load_b(b) : 0u;
      const bool tk = ok && ((v > thr) || (v == thr && b <= cutoff));
      const uint32_t p = warp_alloc(&s_out_cnt, tk);
      if (tk) s_sorted[p] = b;
    }
    __syncthreads();
    bitonic_sort_asc_512<kTopkBlocks>(s_sorted);
    int4* out4 = reinterpret_cast<int4*>(out + (out_offset + local_q) * kTopkBlocks);
    const int4* sout4 = reinterpret_cast<const int4*>(s_sorted);
    for (int i = tid; i < kTopkBlocks / 4; i += kThr512) out4[i] = sout4[i];
  }
  ATTN_OVL_PDL_RELEASE();
}

// ---------------------------------------------------------------------------
// 4. Cluster full top-k `select_topk_full_cluster_sm100` (`op=2` at 1-8 query rows)
// ---------------------------------------------------------------------------
//
// The full top-k's selection, computed by a 16-CTA cluster per query row instead of one CTA:
// every key above the k-th largest score and, of the keys equal to it, the lowest columns, written
// as the row's ascending columns; a row with at most k visible keys gets its identity row (-1 past
// the keys). That is exactly what `select_topk_full_blkmax_aux_sm100` selects through its block
// maxima (a block holding a selected key always ranks among the k best blocks, since blocks are
// contiguous columns and block ties go to the lowest block), so the two are equal bit for bit.
//
// The select is the radix select of sgl-nvidia-mega's fused candidate consumer
// (`sm103/attention/src/reindex_select.cu` @c77ff2e, ported as `reindex_select_sm100.cu`), applied
// to the scores the full indexer wrote: the row's visible keys are cut into 16 equal contiguous
// slices, CTA r reading slice r (contiguous columns a thread) from L2 once per pass. Each radix
// round (8 bits, from the top) histograms
// the keys matching the earlier rounds' pivots, and every CTA sends its histogram into its slot of
// every CTA's round buffer with st.async; each CTA then sums the 16 sources and finds the bin
// holding the k-th largest key, so all CTAs agree on the pivot without a leader. The rounds stop
// at the first pivot bin taken whole (at most four for 32-bit keys). Because each CTA keeps every
// source CTA's counts, it knows the keys above the pivot and equal to it in every CTA before it,
// and writes its selected columns at their final ascending positions with no further exchange.
// Histogram adds are warp-aggregated: round 0 sees nearly every key in one or two bins.
//
// PDL: the scores, positions and slots are written by the step, so all of them are read after the
// grid-dependency wait; the round barriers and the cluster arrival come before it.

constexpr uint32_t kFtCluster = 16;
constexpr uint32_t kFtThreads = 512;
constexpr uint32_t kFtWarps = kFtThreads / 32;
constexpr uint32_t kFtBins = 256;
constexpr uint32_t kFtRounds = 4;
constexpr uint32_t kFtGroups = kFtBins / 4;  // 16-byte words of a histogram message
constexpr uint32_t kFtTopK = 512;
constexpr uint32_t kFtMaxRows = 8;  // rows * kFtCluster CTAs within one wave
constexpr uint32_t kFtNoPivot = 0xFFFFFFFFu;
static_assert(kFtThreads >= kFtCluster * 16, "16 lanes per source CTA");
static_assert(kFtThreads >= kFtBins, "one bin per thread");

struct FtSmem {
  alignas(16) uint32_t hist_local[kFtRounds][kFtBins];
  alignas(16) uint32_t hist[kFtRounds][kFtCluster][kFtBins];  // [round][source CTA], st.async
  uint32_t above[kFtCluster];  // per source CTA: keys above the pivot
  uint32_t equal[kFtCluster];  // and equal to it
  uint32_t scan[kFtWarps];
  uint32_t pivot[kFtRounds];  // bin | keys of it to take << 8
  uint32_t whole[kFtRounds];  // the pivot bin is taken whole
  alignas(8) uint64_t round_full[kFtRounds];
};

__device__ __forceinline__ uint32_t ft_smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t ft_cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void ft_cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void ft_cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// The address of `local`'s counterpart in cluster CTA `rank`'s shared memory
__device__ __forceinline__ uint32_t ft_remote_addr(const void* local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(ft_smem_addr(local)), "r"(rank));
  return r;
}

__device__ __forceinline__ void ft_st_async4(uint32_t addr, uint4 v, uint32_t bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
      "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void ft_mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(ft_smem_addr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void ft_mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ft_smem_addr(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void ft_mbar_wait_cluster(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(ft_smem_addr(bar)),
      "r"(phase)
      : "memory");
}

// Exclusive prefix over the CTA in thread order; *total gets the sum
__device__ __forceinline__ uint32_t ft_block_exclusive_scan(uint32_t v, uint32_t* scratch, uint32_t* total) {
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  uint32_t inc = v;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) scratch[warp] = inc;
  __syncthreads();
  uint32_t before = 0, sum = 0;
#pragma unroll
  for (uint32_t w = 0; w < kFtWarps; ++w) {
    const uint32_t s = scratch[w];
    before += w < warp ? s : 0;
    sum += s;
  }
  __syncthreads();
  *total = sum;
  return before + inc - v;
}

// One radix round over the cluster: every CTA sends its whole local histogram into its slot of
// every CTA's `round` histograms (st.async, counted by round_full[round]); thread b then sums bin
// b over the sources, and the bin holding the k-th largest key is stored as
// pivot[round] = bin | (keys of it to take) << 8, with whole[round] when they are all of it.
__device__ __forceinline__ void ft_radix_round(FtSmem& s, uint32_t round, uint32_t me, uint32_t k) {
  const uint32_t tid = threadIdx.x;
  if (tid == 0) s.pivot[round] = kFtNoPivot;
  __syncthreads();  // hist_local[round]
  for (uint32_t i = tid; i < kFtCluster * kFtGroups; i += kFtThreads) {
    const uint32_t r = i / kFtGroups, g = i % kFtGroups;
    ft_st_async4(ft_remote_addr(&s.hist[round][me][4 * g], r),
                 reinterpret_cast<const uint4*>(s.hist_local[round])[g], ft_remote_addr(&s.round_full[round], r));
  }
  ft_mbar_wait_cluster(&s.round_full[round], 0);
  uint32_t count = 0;
  if (tid < kFtBins) {
#pragma unroll
    for (uint32_t r = 0; r < kFtCluster; ++r) count += s.hist[round][r][tid];
  }
  uint32_t total;
  const uint32_t below = ft_block_exclusive_scan(count, s.scan, &total);
  // keys in bins >= b, and in bins > b
  const uint32_t at_or_above = total - below;
  const uint32_t above = at_or_above - count;
  if (tid < kFtBins && at_or_above >= k && above < k) {
    s.pivot[round] = tid | ((k - above) << 8);
    s.whole[round] = count == k - above;
  }
  __syncthreads();
}

// Calls fn(key, column, live) for this thread's `per` contiguous columns from `first`, in column
// order, one 16-byte load per four; `live` is false past the visible keys. Every lane of a warp
// makes the same number of calls (`per` is uniform), so fn may use warp collectives.
template <typename Fn>
__device__ __forceinline__ void ft_for_columns(const uint32_t* __restrict__ row, uint32_t first, uint32_t per,
                                               uint32_t live, Fn&& fn) {
  for (uint32_t j = 0; j < per; j += 4) {
    const uint32_t c = first + j;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (c + 4 <= live) {
      v = ovl_ld_u4(row + c);
    } else if (c < live) {
      v.x = ovl_ld_u32(row + c);
      if (c + 1 < live) v.y = ovl_ld_u32(row + c + 1);
      if (c + 2 < live) v.z = ovl_ld_u32(row + c + 2);
    }
    fn(v.x, c + 0, c + 0 < live);
    fn(v.y, c + 1, c + 1 < live);
    fn(v.z, c + 2, c + 2 < live);
    fn(v.w, c + 3, c + 3 < live);
  }
}

__global__ void __launch_bounds__(kFtThreads, 1) select_topk_full_cluster_sm100(
    const uint32_t* __restrict__ scores,
    const int64_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t q_offset,
    int64_t out_offset,
    int64_t capacity,
    int32_t ratio) {
  constexpr uint32_t k = kFtTopK;
  extern __shared__ __align__(16) uint8_t ft_smem_raw[];
  FtSmem& s = *reinterpret_cast<FtSmem*>(ft_smem_raw);
  const uint32_t tid = threadIdx.x;
  const uint32_t me = ft_cluster_rank();
  const int64_t local_q = blockIdx.y;
  const int64_t token = q_offset + local_q;

  if (tid == 0) {
    // each round: every CTA's message
#pragma unroll
    for (uint32_t r = 0; r < kFtRounds; ++r) {
      ft_mbar_init(&s.round_full[r], 1);
      ft_mbar_arrive_expect_tx(&s.round_full[r], kFtCluster * kFtGroups * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (uint32_t i = tid; i < kFtRounds * kFtBins; i += kFtThreads) (&s.hist_local[0][0])[i] = 0;
  // no CTA sends into another before that one's round barriers are initialized
  ft_cluster_arrive();
  __syncthreads();

  // Dependency wait: read only constants above; touch step-written buffers only below.
  ATTN_OVL_PDL_WAIT();

  int32_t pos = ovl_ld_i32(positions + token);
  if (pos < 0) pos = 0;
  const bool writes = ovl_ld_i64(slots + token) >= 0;
  const int32_t visible = writes ? min((pos + 1) / ratio, static_cast<int32_t>(capacity)) : 0;
  int32_t* __restrict__ row_out = out + (out_offset + local_q) * k;
  if (visible <= static_cast<int32_t>(k)) {
    if (me == 0) {
      for (uint32_t i = tid; i < k; i += kFtThreads) {
        row_out[i] = (static_cast<int32_t>(i) < visible) ? static_cast<int32_t>(i) : -1;
      }
    }
    ft_cluster_wait();
    __threadfence();
    ATTN_OVL_PDL_RELEASE();
    return;
  }

  // The row's visible keys split into equal contiguous slices: `per` columns a thread (a multiple
  // of 4), the CTA's threads in order, the cluster's CTAs in order. The slice is read from L2 once
  // per pass; the scores were written by the step's previous kernel.
  const uint32_t live = static_cast<uint32_t>(visible);
  const uint32_t per = ((live + kFtCluster * kFtThreads - 1) / (kFtCluster * kFtThreads) + 3) & ~3u;
  const uint32_t first = (me * kFtThreads + tid) * per;
  const uint32_t* __restrict__ row = scores + local_q * capacity;

  ft_for_columns(row, first, per, live, [&](uint32_t key, uint32_t, bool valid) {
    hist_add_warp(s.hist_local[0], key >> 24, valid);
  });

  // ---- radix rounds over the cluster ----
  ft_cluster_wait();  // every CTA's round barriers are initialized
  ft_radix_round(s, 0, me, k);
  // visible > k keys, so round 0 always finds a pivot. The pivot prefix: the top 8 (last + 1)
  // bits of the k-th largest key.
  uint32_t last = 0, prefix = s.pivot[0] & 0xFF;
  while (!s.whole[last] && last + 1 < kFtRounds) {
    const uint32_t shift = 24 - 8 * last;
    ft_for_columns(row, first, per, live, [&](uint32_t key, uint32_t, bool valid) {
      hist_add_warp(s.hist_local[last + 1], (key >> (shift - 8)) & 0xFF, valid && (key >> shift) == prefix);
    });
    ft_radix_round(s, last + 1, me, s.pivot[last] >> 8);
    ++last;
    prefix = (prefix << 8) | (s.pivot[last] & 0xFF);
  }
  const uint32_t shift = 24 - 8 * last;
  const uint32_t eq_take = s.pivot[last] >> 8;

  // Per source CTA: keys above the pivot prefix and equal to it; thread (r, j) sums bins j,
  // j + 16, ... of source r over the rounds (a round's histogram holds the keys matching the
  // earlier rounds' pivots).
  if (tid < kFtCluster * 16) {
    const uint32_t r = tid / 16, j = tid % 16;
    uint32_t above = 0;
    for (uint32_t round = 0; round <= last; ++round) {
      const uint32_t* hist = s.hist[round][r];
      const uint32_t pivot = s.pivot[round] & 0xFF;
#pragma unroll
      for (uint32_t b = j; b < kFtBins; b += 16) above += b > pivot ? hist[b] : 0u;
    }
#pragma unroll
    for (uint32_t o = 8; o > 0; o >>= 1) above += __shfl_xor_sync(0xFFFFFFFFu, above, o);
    if (j == 0) {
      s.above[r] = above;
      s.equal[r] = s.hist[last][r][s.pivot[last] & 0xFF];
    }
  }
  // the census of this thread's columns: keys above the pivot prefix and equal to it
  uint32_t gt = 0, eq = 0;
  ft_for_columns(row, first, per, live, [&](uint32_t key, uint32_t, bool valid) {
    gt += (valid && (key >> shift) > prefix) ? 1u : 0u;
    eq += (valid && (key >> shift) == prefix) ? 1u : 0u;
  });
  // their exclusive prefixes over the CTA (each up to the CTA's columns, so two scans)
  uint32_t gt_total, eq_total;
  const uint32_t gt_before_cta = ft_block_exclusive_scan(gt, s.scan, &gt_total);
  const uint32_t eq_before_cta = ft_block_exclusive_scan(eq, s.scan, &eq_total);
  uint32_t above_before = 0, eq_before = 0;
#pragma unroll
  for (uint32_t r = 0; r < kFtCluster; ++r) {
    above_before += r < me ? s.above[r] : 0;
    eq_before += r < me ? s.equal[r] : 0;
  }
  // the equal keys taken are the eq_take lowest columns of the row; written in column order
  uint32_t eq_rank = eq_before + eq_before_cta;
  uint32_t out_pos = above_before + gt_before_cta + min(eq_rank, eq_take);
  if (gt != 0u || (eq != 0u && eq_rank < eq_take)) {
    ft_for_columns(row, first, per, live, [&](uint32_t key, uint32_t col, bool valid) {
      if (!valid) return;
      const uint32_t top = key >> shift;
      if (top > prefix) {
        row_out[out_pos++] = static_cast<int32_t>(col);
      } else if (top == prefix) {
        if (eq_rank < eq_take) row_out[out_pos++] = static_cast<int32_t>(col);
        ++eq_rank;
      }
    });
  }
  // a dependent that reads the selection before its own wait sees it
  __threadfence();
  ATTN_OVL_PDL_RELEASE();
}

/// Raises the dynamic shared memory of `indexer_weights_proj_sm100` (op 0) on the current device,
/// once per device (`hlse_device::DeviceOnce`).
cudaError_t raise_projection_attributes() {
  static hlse_device::DeviceOnce once;
  return once.run_current([]() -> cudaError_t {
    cudaError_t status = cudaFuncSetAttribute(
        indexer_weights_proj_sm100, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kProjSmemBytes));
    if (status == cudaSuccess) {
      status = cudaFuncSetAttribute(
          indexer_weights_proj_n16_sm100, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(kProjN16SmemBytes));
    }
    return status;
  });
}

/// Raises the dynamic shared memory of `select_topk_full_cluster_sm100` (op 2 at up to
/// `kFtMaxRows` rows) and allows its 16-CTA clusters on the current device, once per device.
cudaError_t raise_select_cluster_attributes() {
  static hlse_device::DeviceOnce once;
  return once.run_current([]() -> cudaError_t {
    auto kernel = select_topk_full_cluster_sm100;
    cudaError_t status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(FtSmem)));
    if (status == cudaSuccess) {
      status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    return status;
  });
}

/// Launches `select_topk_full_cluster_sm100`: grid (16, rows) of 16-CTA clusters with
/// programmatic dependent launch.
cudaError_t launch_select_topk_full_cluster(cudaStream_t stream, const uint32_t* scores, const int64_t* slots,
                                            const int32_t* positions, int32_t* out, int64_t rows,
                                            int64_t q_offset, int64_t out_offset, int64_t capacity,
                                            int32_t ratio) {
  auto kernel = select_topk_full_cluster_sm100;
  const cudaError_t status = raise_select_cluster_attributes();
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kFtCluster, static_cast<unsigned>(rows), 1);
  config.blockDim = dim3(kFtThreads, 1, 1);
  config.dynamicSmemBytes = sizeof(FtSmem);
  config.stream = stream;
  cudaLaunchAttribute attributes[2] = {};
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = kFtCluster;
  attributes[0].val.clusterDim.y = 1;
  attributes[0].val.clusterDim.z = 1;
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, kernel, scores, slots, positions, out, q_offset, out_offset, capacity, ratio);
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_attn_overlap_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  // The forward's stream, or its branch stream for an op started beside the forward.
  const cudaStream_t target_stream = static_cast<cudaStream_t>(raw_stream);

  cudaError_t status = cudaSuccess;

  if (call->op == 0) {
    const int64_t rows = call->i0;
    const int64_t cols = call->i1;
    const int64_t depth = call->i2;
    if (rows <= 0 || cols <= 0) {
      status = cudaSuccess;
    } else if ((cols & 7) != 0 || (depth & 31) != 0 || depth <= 0) {
      return hlse_overlap::fail(
          call->error, sizeof(call->error),
          "attn_overlap_sm100: op=0 requires cols%8==0 and depth%32==0");
    } else if (call->p0 == nullptr || call->p1 == nullptr || call->out0 == nullptr) {
      return hlse_overlap::fail(call->error, sizeof(call->error),
                                    "attn_overlap_sm100: null pointer for op=0");
    } else if ((reinterpret_cast<uintptr_t>(call->p0) & 15u) != 0 ||
               (reinterpret_cast<uintptr_t>(call->p1) & 15u) != 0 ||
               (reinterpret_cast<uintptr_t>(call->out0) & 3u) != 0) {
      return hlse_overlap::fail(call->error, sizeof(call->error),
                                    "attn_overlap_sm100: unaligned pointer for op=0");
    } else {
      status = raise_projection_attributes();
      if (status == cudaSuccess) {
        if ((cols & 15) == 0) {
          const dim3 grid(static_cast<unsigned>(cols >> 4),
                          static_cast<unsigned>((rows + 7) >> 3), 1);
          status = hlse_overlap::launch_pdl(
              indexer_weights_proj_n16_sm100, grid, kProjThreads, kProjN16SmemBytes, target_stream,
              static_cast<const __nv_bfloat16*>(call->p0),
              static_cast<const __nv_bfloat16*>(call->p1),
              static_cast<__nv_bfloat16*>(call->out0), rows, cols, depth);
        } else {
          const dim3 grid(static_cast<unsigned>(cols >> 3),
                          static_cast<unsigned>((rows + 15) >> 4), 1);
          status = hlse_overlap::launch_pdl(
              indexer_weights_proj_sm100, grid, kProjThreads, kProjSmemBytes, target_stream,
              static_cast<const __nv_bfloat16*>(call->p0),
              static_cast<const __nv_bfloat16*>(call->p1),
              static_cast<__nv_bfloat16*>(call->out0), rows, cols, depth);
        }
      }
    }
  } else if (call->op == 1) {
    const int64_t requests = call->i0;
    const int64_t tokens = call->i1;
    const int64_t width = call->i2;
    const int64_t pitch = call->i3;
    const int64_t page_size = call->i4;
    const int64_t entry_off = call->i5;
    const int64_t key_off = call->i6;
    const int64_t mode = call->i7;
    const int64_t page_stride = call->i8;
    if (tokens > 0) {
      if (call->p0 == nullptr || call->p1 == nullptr || call->p2 == nullptr ||
          call->p3 == nullptr || call->p4 == nullptr || call->p5 == nullptr ||
          call->p6 == nullptr || call->p7 == nullptr || call->p8 == nullptr ||
          call->p9 == nullptr || call->p10 == nullptr || call->out0 == nullptr) {
        return hlse_overlap::fail(call->error, sizeof(call->error),
                                      "attn_overlap_sm100: null pointer for op=1");
      }
      const bool ratio2 = (mode & 1) != 0;
      const bool yarn = (mode & 2) != 0;
      auto kernel = ratio2 ? (yarn ? compress_aux_sm100<2, 1024, true>
                                   : compress_aux_sm100<2, 1024, false>)
                           : (yarn ? compress_aux_sm100<1, 512, true>
                                   : compress_aux_sm100<1, 512, false>);
      status = hlse_overlap::launch_pdl(
          kernel, dim3(static_cast<unsigned>(tokens), 1, 1), 256, 0, target_stream,
          static_cast<const float*>(call->p0),
          static_cast<const __nv_bfloat16*>(call->p1),
          static_cast<const __nv_bfloat16*>(call->p2),
          static_cast<const __nv_bfloat16*>(call->p3),
          static_cast<const float*>(call->p4),
          static_cast<__nv_bfloat16*>(call->out0),
          static_cast<const __nv_bfloat16*>(call->p5),
          static_cast<const __nv_bfloat16*>(call->p6),
          static_cast<const int32_t*>(call->p7),
          static_cast<const int64_t*>(call->p8),
          static_cast<const int32_t*>(call->p9),
          static_cast<const int32_t*>(call->p10),
          requests, tokens, width, pitch, page_size, page_stride, entry_off, key_off,
          call->f0, call->f1, call->f2, call->f3);
    }
  } else if (call->op == 2) {
    const int64_t q_count = call->i0;
    const int64_t q_offset = call->i1;
    const int64_t out_offset = call->i2;
    const int64_t capacity = call->i3;
    const int64_t max_blocks = call->i4;
    const int64_t ratio = call->i5;
    const int64_t topk = call->i6;
    if (q_count > 0) {
      if ((ratio != 1 && ratio != 2) || topk != 512) {
        return hlse_overlap::fail(
            call->error, sizeof(call->error),
            "attn_overlap_sm100: op=2 requires ratio in {1,2} and topk==512");
      }
      if (call->p0 == nullptr || call->p1 == nullptr || call->p2 == nullptr ||
          call->p3 == nullptr || call->out0 == nullptr) {
        return hlse_overlap::fail(call->error, sizeof(call->error),
                                      "attn_overlap_sm100: null pointer for op=2");
      }
      // At 1-8 rows a 16-CTA cluster selects each row (equal bit for bit); wider batches keep the
      // one-CTA block-maximum select.
      if (q_count <= static_cast<int64_t>(kFtMaxRows)) {
        status = launch_select_topk_full_cluster(
            target_stream, static_cast<const uint32_t*>(call->p0), static_cast<const int64_t*>(call->p2),
            static_cast<const int32_t*>(call->p3), static_cast<int32_t*>(call->out0), q_count, q_offset,
            out_offset, capacity, static_cast<int32_t>(ratio));
        if (status != cudaSuccess) {
          return hlse_overlap::fail(call->error, sizeof(call->error), cudaGetErrorString(status));
        }
        return 0;
      }
      auto kernel = (ratio == 2) ? select_topk_full_blkmax_aux_sm100<2, 512>
                                 : select_topk_full_blkmax_aux_sm100<1, 512>;
      status = hlse_overlap::launch_pdl(
          kernel, dim3(static_cast<unsigned>(q_count), 1, 1), kThr256, 0, target_stream,
          static_cast<const uint32_t*>(call->p0),
          static_cast<const uint32_t*>(call->p1),
          static_cast<const int64_t*>(call->p2),
          static_cast<const int32_t*>(call->p3),
          static_cast<int32_t*>(call->out0),
          q_offset, out_offset, capacity, max_blocks);
    }
  } else if (call->op == 3) {
    const int64_t q_count = call->i0;
    const int64_t q_offset = call->i1;
    const int64_t capacity = call->i2;
    const int64_t ratio = call->i3;
    const int64_t topk = call->i4;
    const int64_t cblock = call->i5;
    const int64_t topk_blocks = call->i6;
    if (q_count > 0) {
      if ((ratio != 1 && ratio != 2) || topk != 512 || cblock != 8 || topk_blocks != 2048) {
        return hlse_overlap::fail(
            call->error, sizeof(call->error),
            "attn_overlap_sm100: op=3 requires ratio in {1,2}, topk==512, cblock==8, blocks==2048");
      }
      if (call->p0 == nullptr || call->p1 == nullptr || call->p2 == nullptr ||
          call->p3 == nullptr || call->out0 == nullptr) {
        return hlse_overlap::fail(call->error, sizeof(call->error),
                                      "attn_overlap_sm100: null pointer for op=3");
      }
      auto kernel = (ratio == 2) ? select_topk_candidates_reg512_aux_sm100<2, 512, 8, 2048>
                                 : select_topk_candidates_reg512_aux_sm100<1, 512, 8, 2048>;
      status = hlse_overlap::launch_pdl(
          kernel, dim3(static_cast<unsigned>(q_count), 1, 1), kThr256, 0, target_stream,
          static_cast<const uint32_t*>(call->p0),
          static_cast<const int32_t*>(call->p1),
          static_cast<const int64_t*>(call->p2),
          static_cast<const int32_t*>(call->p3),
          static_cast<int32_t*>(call->out0),
          q_offset, capacity);
    }
  } else if (call->op == 4) {
    const int64_t q_count = call->i0;
    const int64_t q_offset = call->i1;
    const int64_t out_offset = call->i2;
    const int64_t capacity = call->i3;
    const int64_t max_blocks = call->i4;
    const int64_t ratio = call->i5;
    const int64_t cblock = call->i6;
    const int64_t topk_blocks = call->i7;
    if (q_count > 0) {
      if ((ratio != 1 && ratio != 2) || cblock != 8 || topk_blocks != 2048) {
        return hlse_overlap::fail(
            call->error, sizeof(call->error),
            "attn_overlap_sm100: op=4 requires ratio in {1,2}, cblock==8, topk_blocks==2048");
      }
      if (call->p0 == nullptr || call->p1 == nullptr || call->p2 == nullptr ||
          call->out0 == nullptr) {
        return hlse_overlap::fail(call->error, sizeof(call->error),
                                      "attn_overlap_sm100: null pointer for op=4");
      }
      auto kernel = (ratio == 2) ? select_candidate_blocks_blkmax_aux_sm100<2, 8, 2048>
                                 : select_candidate_blocks_blkmax_aux_sm100<1, 8, 2048>;
      status = hlse_overlap::launch_pdl(
          kernel, dim3(static_cast<unsigned>(q_count), 1, 1), 512, 0, target_stream,
          static_cast<const uint32_t*>(call->p0),
          static_cast<const int64_t*>(call->p1),
          static_cast<const int32_t*>(call->p2),
          static_cast<int32_t*>(call->out0),
          q_offset, out_offset, capacity, max_blocks);
    }
  } else {
    return hlse_overlap::fail(call->error, sizeof(call->error),
                                  "attn_overlap_sm100: op must be 0..4");
  }

  if (status != cudaSuccess) {
    return hlse_overlap::fail(call->error, sizeof(call->error), cudaGetErrorString(status));
  }
  return 0;
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. The function attributes of the two kernels
/// that take them, raised once per device: the projection's (op 0) and the clustered selection's
/// (op 2 at up to `kFtMaxRows` rows). The entry runs nothing on the device (`plan->runs` stays 0);
/// a call the launch refuses is refused by the launch.
extern "C" int32_t hlse_plan(const hlse_attn_overlap_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  cudaError_t status = cudaSuccess;
  if (call->op == 0 && call->i0 > 0 && call->i1 > 0) {
    status = raise_projection_attributes();
  } else if (call->op == 2 && call->i0 > 0 && call->i0 <= static_cast<int64_t>(kFtMaxRows)) {
    status = raise_select_cluster_attributes();
  }
  if (status != cudaSuccess) {
    // The call structure is the caller's writable one; only its message is written.
    auto* reported = const_cast<hlse_attn_overlap_call*>(call);
    return hlse_overlap::fail(reported->error, sizeof(reported->error), cudaGetErrorString(status));
  }
  return 0;
}
