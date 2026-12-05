// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek-V4.1's hyper-connection spread beside the main stream: the width-split exact-FP32 mix
// projection and the Sinkhorn weights it feeds. The model starts phase 0 beside the forward
// (`hlse::compute::start`), so a decode's spread runs on the forward's branch stream and
// overlaps the attention or MoE block that does not read it; phase 2 computes the weights on the
// forward's stream.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "overlap_launch.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"































typedef struct hlse_hc_spread_overlap_call {
  const void* x;
  const void* weight;
  const void* scale;
  const void* base;
  float* partial;
  float* out;
  int64_t tokens;
  int64_t width;
  int64_t chunk;
  int64_t runs;
  int64_t iterations;
  float norm_eps;
  float eps;
  int64_t phase;
  char error[512];
} hlse_hc_spread_overlap_call;

static_assert(sizeof(hlse_hc_spread_overlap_call) == 616,
              "hlse_hc_spread_overlap_call size must match hc_spread_overlap_build.py");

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
// The kernels release their successor after their last global store.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DSV41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define DSV41_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define DSV41_PDL_WAIT()
#define DSV41_PDL_RELEASE()
#endif











__device__ __forceinline__ float dsv41_fast_rcp(float x) {
  float r;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float dsv41_fast_exp2(float x) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Pin pre-`ACQBULK` immutable weight loads strictly above `griddepcontrol.wait` via a never-taken
// predicated trap (`non_null_ptr == 0 && dep == 1`) so `ptxas` cannot sink weight LDGs past wait.
__device__ __forceinline__ void dsv41_pin_before_wait(uint32_t dep, const void* non_null_ptr) {
  const uint64_t never = reinterpret_cast<uint64_t>(non_null_ptr);
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :
      : "r"(dep), "l"(never)
      : "memory");
}

// Launder a step-written pointer strictly after `griddepcontrol.wait` so downstream non-volatile
// `ld.global.*` instructions stay below `ACQBULK` without per-load `"memory"` serialization.
template <typename T>
__device__ __forceinline__ const T* dsv41_launder_after_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ float4 dsv41_ld_nc_noalloc_f4(const void* ptr) {
  float4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

// Coherent weak non-`.nc` global loads for laundered upstream-produced tensors (`x_ptr`,
// `partial_ptr`): emits weak `LDG.E` (never `.CONSTANT` or `.STRONG.SM`) with full LDG MLP.
__device__ __forceinline__ uint4 dsv41_ld_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float dsv41_ld_f32(const float* ptr) {
  float v;
  asm("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

// 16 B global -> shared copy that bypasses L1 (`cp.async.cg`), for the activation ring.
__device__ __forceinline__ void dsv41_cp_async_16(void* smem, const void* gmem) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(gmem) : "memory");
}

__device__ __forceinline__ void dsv41_cp_async_commit() {
  asm volatile("cp.async.commit_group;" : : : "memory");
}

template <int N>
__device__ __forceinline__ void dsv41_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" : : "n"(N) : "memory");
}

// Output channels of the mix projection: `(2 + hc) * hc` for hc = 4.
constexpr int kMixChannels = 24;

constexpr int kPartialColumns = 33;

// Depth of the mix projection's raw activation ring: slabs in flight per CTA.
constexpr int kRawStages = 6;

constexpr int kMixThreads = 256;

// `hc_mix_bt16_sm100`: 2 token halves x 6 groups of 4 output channels.
constexpr int kMix16TokenGroups = 2;
constexpr int kMix16Threads = (kMixChannels / 4) * kMix16TokenGroups * 32;

// Select token tile size BT matching `narrow_spread_split` in `src/kernels/hyper.rs`:
// amortizes FP32 weight `[24, 20480]` reads across 8–16 tokens for larger batches while
// keeping zero wasted padding on DSpark verify (4, 8, 16, 32, 64, 128, 256) and compact
// register/SMEM footprints for co-residency with main-stream `tcgen05` kernels.
inline int select_block_tokens(int tokens) {
  if (tokens <= 4) {
    return 4;
  }
  if (tokens <= 8) {
    return 8;
  }
  return 16;
}

// Work split of one CTA: warp `w` owns output channels `[(w % CG) * CH_PER_WARP, +CH_PER_WARP)`
// for tokens `[(w / CG) * (BT / TOKEN_GROUPS), +BT / TOKEN_GROUPS)` of the tile, where
// `CG = kMixChannels / CH_PER_WARP`. Lane `l` always accumulates columns `l * 4 .. l * 4 + 3` of
// every 128-column slab, so the split only decides which warp holds a `(token, channel)` sum, not
// the order of its terms. More tokens per warp means fewer shared-memory reads of the activations
// per weight vector, fewer channels means fewer weight registers. `WEIGHT_STAGES` slabs of weights
// sit in registers per warp. The CTA has `kChannelGroups * TOKEN_GROUPS` warps.
template <int BT, int CH_PER_WARP, int TOKEN_GROUPS, int WEIGHT_STAGES>
__device__ __forceinline__ void hc_mix_body(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  static_assert(BT == 4 || BT == 8 || BT == 16, "BT must be 4, 8, or 16");
  static_assert(kMixChannels % CH_PER_WARP == 0, "CH_PER_WARP must divide the 24 mix channels");
  static_assert(BT % TOKEN_GROUPS == 0, "TOKEN_GROUPS must divide BT");
  constexpr int kChannelGroups = kMixChannels / CH_PER_WARP;
  constexpr int TPW = BT / TOKEN_GROUPS;
  static_assert(TPW % 2 == 0, "token pairs feed the packed FP32 FMA");
  constexpr int PPW = TPW / 2;
  const int tile_t = blockIdx.x;
  const int run = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int t0 = tile_t * BT;
  const int64_t k_start = static_cast<int64_t>(run) * chunk;
  const int64_t k_end = min(k_start + chunk, width);

  // Double-buffered FP32 activation staging (1 `__syncthreads()` per 128-K slab). Tokens are
  // staged in pairs so one `FFMA2` updates the same channel of two tokens: slab column `c` of
  // tokens `(2p, 2p + 1)` sits at `s_x[buf][p][(c >> 1) & 1][c >> 2][(c & 1) * 2 + (token & 1)]`,
  // which gives lane `l` its columns `l * 4 .. l * 4 + 3` as two conflict-free 16 B reads.
  __shared__ __align__(16) float s_x[2][BT / 2][2][32][4];
  // Raw BF16 activation slabs in flight (`kRawStages` deep ring of `cp.async` copies): a loader
  // thread copies and later converts its own 16 B of each slab, so the ring needs no barrier.
  __shared__ __align__(16) __nv_bfloat16 s_raw[kRawStages][BT][128];

  // `acc[m][p]` holds channel `m0 + m` of tokens `(tt0 + 2p, tt0 + 2p + 1)`.
  float2 acc[CH_PER_WARP][PPW];
#pragma unroll
  for (int m = 0; m < CH_PER_WARP; ++m) {
#pragma unroll
    for (int p = 0; p < PPW; ++p) {
      acc[m][p] = make_float2(0.0f, 0.0f);
    }
  }
  // Each loader thread (`tid < BT * 16`) permanently owns one `(tt, c8)` slice across all slabs,
  // reducing `sq_local` from `BT` registers per thread to a single scalar register.
  float sq_local = 0.0f;

  const int m0 = (warp % kChannelGroups) * CH_PER_WARP;
  const int tt0 = (warp / kChannelGroups) * TPW;
  const float* fn_base = fn_ptr + static_cast<int64_t>(m0) * width;

  // This lane's 4 weight columns of every owned channel for one slab, zero past `k_end`.
  auto load_weights = [&](int64_t k, float4 (&dst)[CH_PER_WARP]) {
#pragma unroll
    for (int m = 0; m < CH_PER_WARP; ++m) {
      dst[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (k < k_end) {
      const int64_t kl = k + lane * 4;
#pragma unroll
      for (int m = 0; m < CH_PER_WARP; ++m) {
        dst[m] = dsv41_ld_nc_noalloc_f4(fn_base + static_cast<int64_t>(m) * width + kl);
      }
    }
  };

  // `w[st]` holds the weights of the slabs `st (mod WEIGHT_STAGES)`: the L2 latency of a weight
  // load is hidden behind `WEIGHT_STAGES - 1` slabs of FMAs. `fn` is a static weight, so the first
  // stages load before waiting on upstream `x`; slab 0 is pinned there.
  float4 w[WEIGHT_STAGES][CH_PER_WARP];
#pragma unroll
  for (int st = 0; st < WEIGHT_STAGES; ++st) {
    load_weights(k_start + st * 128, w[st]);
  }
  if (k_start < k_end) {
    uint32_t w_dep = 0u;
#pragma unroll
    for (int m = 0; m < CH_PER_WARP; ++m) {
      w_dep ^= __float_as_uint(w[0][m].x) ^ __float_as_uint(w[0][m].y) ^
               __float_as_uint(w[0][m].z) ^ __float_as_uint(w[0][m].w);
    }
    dsv41_pin_before_wait(w_dep, fn_ptr);
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();
  x_ptr = dsv41_launder_after_wait(x_ptr);

  // Software pipeline: the activations stream through a `kRawStages`-deep `cp.async` ring of raw
  // BF16 slabs, the loaders stage slab `i + 1` into FP32 while every warp multiplies slab `i`, and
  // each warp holds `WEIGHT_STAGES` slabs of weights in registers, so one barrier per slab
  // separates the stages. Every accumulator (`acc`, `sq_local`) still sums its terms in increasing
  // column order through the same FMA chains, and each loader stages the same 8 columns of the
  // same token in every slab: the partials do not depend on the pipeline.
  const bool loader = tid < BT * 16;
  const int tt_l = tid >> 4;
  const int c8 = tid & 15;
  const bool loads_x = loader && (t0 + tt_l) < tokens;
  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(t0 + tt_l) * width + k_start + c8 * 8;
  const int slabs = k_start < k_end ? static_cast<int>((k_end - k_start + 127) / 128) : 0;

  // Commits one `cp.async` group per slab on every thread (empty for non-loaders and past the
  // chunk) so `cp.async.wait_group` counts slabs uniformly.
  auto issue_raw = [&](int slab) {
    if (loads_x && slab < slabs) {
      dsv41_cp_async_16(
          &s_raw[slab % kRawStages][tt_l][c8 * 8], x_row + static_cast<int64_t>(slab) * 128);
    }
    dsv41_cp_async_commit();
  };

  // Converts this loader's 16 B of `slab` into `s_x[dst]`, folds its squares into `sq_local`, and
  // refills the ring slot. The caller has committed exactly `kRawStages + slab - 1` groups, so
  // waiting until `kRawStages - 2` are pending lands `slab`; the slot refilled here held
  // `slab - 1`, which this thread converted before.
  auto stage_x = [&](int slab, int dst) {
    dsv41_cp_async_wait<kRawStages - 2>();
    if (loader) {
      // `f[j]` is column `c8 * 8 + j` of token `tt_l` (zero past `tokens`).
      float f[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        f[j] = 0.0f;
      }
      if (loads_x) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_raw[slab % kRawStages][tt_l][c8 * 8]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 v = __bfloat1622float2(b2[j]);
          f[2 * j] = v.x;
          f[2 * j + 1] = v.y;
        }
        sq_local = fmaf(f[0], f[0], fmaf(f[1], f[1], fmaf(f[2], f[2], fmaf(f[3], f[3], sq_local))));
        sq_local = fmaf(f[4], f[4], fmaf(f[5], f[5], fmaf(f[6], f[6], fmaf(f[7], f[7], sq_local))));
      }

      // Lanes `l` and `l ^ 16` hold the same 8 columns of the token pair `(2 * warp, 2 * warp + 1)`:
      // the even token's lane stores the pair's columns 0..3, the odd token's lane columns 4..7.
      const bool odd = (tt_l & 1) != 0;
      float r[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        r[j] = __shfl_xor_sync(0xFFFFFFFFu, odd ? f[j] : f[4 + j], 16);
      }
      float* pair_x = &s_x[dst][tt_l >> 1][0][c8 * 2 + (odd ? 1 : 0)][0];
      float4 lo;
      float4 hi;
      if (odd) {
        lo = make_float4(r[0], f[4], r[1], f[5]);
        hi = make_float4(r[2], f[6], r[3], f[7]);
      } else {
        lo = make_float4(f[0], r[0], f[1], r[1]);
        hi = make_float4(f[2], r[2], f[3], r[3]);
      }
      *reinterpret_cast<float4*>(pair_x) = lo;
      *reinterpret_cast<float4*>(pair_x + 32 * 4) = hi;
    }
    issue_raw(slab + kRawStages - 1);
  };

#pragma unroll
  for (int slab = 0; slab < kRawStages - 1; ++slab) {
    issue_raw(slab);
  }
  if (slabs > 0) {
    stage_x(0, 0);
  }
  __syncthreads();

  // The loop is unrolled by `WEIGHT_STAGES` so `w[st]` is a fixed register set: its refill for
  // slab `slab + WEIGHT_STAGES` issues right after its last use and lands without a register copy
  // that would wait on the load.
  int buf = 0;
  for (int base = 0; base < slabs; base += WEIGHT_STAGES) {
#pragma unroll
    for (int st = 0; st < WEIGHT_STAGES; ++st) {
      const int slab = base + st;
      if (slab >= slabs) {
        break;
      }

      // `s_x[buf ^ 1]` was last read before the previous barrier.
      if (slab + 1 < slabs) {
        stage_x(slab + 1, buf ^ 1);
      }

      // Per channel and token the chain is
      // `fma(x0, w0, fma(x1, w1, fma(x2, w2, fma(x3, w3, acc))))` over this lane's 4 columns;
      // `__ffma2_rn` is two independent round-to-nearest FP32 FMAs.
#pragma unroll
      for (int p = 0; p < PPW; ++p) {
        const float4 x01 = *reinterpret_cast<const float4*>(&s_x[buf][(tt0 >> 1) + p][0][lane][0]);
        const float4 x23 = *reinterpret_cast<const float4*>(&s_x[buf][(tt0 >> 1) + p][1][lane][0]);
        const float2 x0 = make_float2(x01.x, x01.y);
        const float2 x1 = make_float2(x01.z, x01.w);
        const float2 x2 = make_float2(x23.x, x23.y);
        const float2 x3 = make_float2(x23.z, x23.w);
#pragma unroll
        for (int m = 0; m < CH_PER_WARP; ++m) {
          const float4 wm = w[st][m];
          acc[m][p] = __ffma2_rn(
              x0, make_float2(wm.x, wm.x),
              __ffma2_rn(
                  x1, make_float2(wm.y, wm.y),
                  __ffma2_rn(
                      x2, make_float2(wm.z, wm.z),
                      __ffma2_rn(x3, make_float2(wm.w, wm.w), acc[m][p]))));
        }
      }

      load_weights(k_start + static_cast<int64_t>(slab + WEIGHT_STAGES) * 128, w[st]);
      buf ^= 1;
      __syncthreads();
    }
  }
  dsv41_cp_async_wait<0>();

  // Reduce per-token `sq_local` across its 16 contiguous half-warp lanes (`tid < BT * 16` is
  // warp-uniform for BT in {4, 8, 16}).
  if (tid < BT * 16) {
    float s = sq_local;
#pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, d, 16);
    }
    const int tt = tid >> 4;
    const int tok = t0 + tt;
    if ((tid & 15) == 0 && tok < tokens) {
      partial_ptr[(static_cast<int64_t>(run) * tokens + tok) * kPartialColumns + 32] = s;
    }
  }

#pragma unroll
  for (int tt = 0; tt < TPW; ++tt) {
    const int tok = t0 + tt0 + tt;
    if (tok < tokens) {
      float* out_row =
          partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * kPartialColumns;
#pragma unroll
      for (int m = 0; m < CH_PER_WARP; ++m) {
        float v = (tt & 1) ? acc[m][tt >> 1].y : acc[m][tt >> 1].x;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        }
        if (lane == 0) out_row[m0 + m] = v;
      }
    }
  }

  DSV41_PDL_RELEASE();
}

// 2 weight stages of 3 channels take up to 80 registers (3 CTAs/SM).
extern "C" __global__ void __launch_bounds__(kMixThreads, 3) hc_mix_bt4_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(fn_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(chunk);
  hc_mix_body<4, 3, 1, 2>(x_ptr, fn_ptr, partial_ptr, tokens, width, chunk);
}

extern "C" __global__ void __launch_bounds__(kMixThreads, 3) hc_mix_bt8_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(fn_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(chunk);
  hc_mix_body<8, 3, 1, 1>(x_ptr, fn_ptr, partial_ptr, tokens, width, chunk);
}

// One CTA per SM: `narrow_spread_split` launches at most half the SMs' worth of tiles x runs, and
// 2 weight stages of 4 channels (32 registers) plus `acc[4][4]` pairs need more than 80 registers.
extern "C" __global__ void __launch_bounds__(kMix16Threads, 1) hc_mix_bt16_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  // Model parameters and the launch scalars that address them, read before the dependency wait:
  // no kernel of a step writes them.
  HLSE_PDL_CONSTANT(fn_ptr);
  HLSE_PDL_CONSTANT(width);
  HLSE_PDL_CONSTANT(chunk);
  hc_mix_body<16, 4, kMix16TokenGroups, 2>(x_ptr, fn_ptr, partial_ptr, tokens, width, chunk);
}

__device__ __forceinline__ void hc_sinkhorn_warp(
    float val,
    float s0,
    float s1,
    float s2,
    float b,
    float* __restrict__ out_ptr,
    int64_t tok,
    int64_t width,
    int64_t iterations,
    float norm_eps,
    float eps,
    int lane) {
  constexpr float LOG2E = 1.44269504088896340736f;

  const float total_sq = __shfl_sync(0xFFFFFFFFu, val, 24);
  const float rsqrt_v = rsqrtf(total_sq / static_cast<float>(width) + norm_eps);
  const float mix = val * rsqrt_v;

  float out_v = 0.0f;
  if (lane < 4) {
    out_v = dsv41_fast_rcp(1.0f + dsv41_fast_exp2(-(mix * s0 + b) * LOG2E)) + eps;
  } else if (lane < 8) {
    out_v = 2.0f * dsv41_fast_rcp(1.0f + dsv41_fast_exp2(-(mix * s1 + b) * LOG2E));
  }

  const float cval = (lane >= 8 && lane < 24) ? (mix * s2 + b) : -1e30f;
  float rmax = cval;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  float ce = (lane >= 8 && lane < 24) ? dsv41_fast_exp2((cval - rmax) * LOG2E) : 0.0f;
  float rsum = ce;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  ce = (lane >= 8 && lane < 24) ? (ce * dsv41_fast_rcp(rsum) + eps) : 0.0f;

  float c16 = __shfl_sync(0xFFFFFFFFu, ce, (lane < 16) ? (lane + 8) : 0);
  float csum = c16;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  c16 = c16 * dsv41_fast_rcp(csum + eps);

#pragma unroll 4
  for (int it = 1; it < static_cast<int>(iterations); ++it) {
    float rs = c16;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    c16 = c16 * dsv41_fast_rcp(rs + eps);

    float cs = c16;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    c16 = c16 * dsv41_fast_rcp(cs + eps);
  }

  const float comb_out = __shfl_sync(0xFFFFFFFFu, c16, (lane >= 8 && lane < 24) ? (lane - 8) : 0);
  if (lane >= 8 && lane < 24) {
    out_v = comb_out;
  }
  if (lane < 24) {
    out_ptr[tok * 24 + lane] = out_v;
  }
}

// 8-warp-per-token reduction for few tokens and many width-split runs (`tokens <= 16, runs > 16`).
extern "C" __global__ void __launch_bounds__(256) hc_mix_weights_sm100(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ out_ptr,
    int64_t tokens,
    int64_t width,
    int64_t runs,
    int64_t iterations,
    float norm_eps,
    float eps) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(scale_ptr);
  HLSE_PDL_CONSTANT(base_ptr);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = (lane < 24) ? lane : ((lane == 24) ? 32 : -1);
  const int64_t tok = blockIdx.x;

  // Preload static `scale` and `base` weights before waiting on `partial`.
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float b = 0.0f;
  if (warp == 0) {
    s0 = __ldg(scale_ptr + 0);
    s1 = __ldg(scale_ptr + 1);
    s2 = __ldg(scale_ptr + 2);
    b = (lane < 24) ? __ldg(base_ptr + lane) : 0.0f;
    dsv41_pin_before_wait(
        __float_as_uint(s0) ^ __float_as_uint(s1) ^ __float_as_uint(s2) ^ __float_as_uint(b),
        scale_ptr);
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();
  partial_ptr = dsv41_launder_after_wait(partial_ptr);

  float acc = 0.0f;
  if (col >= 0) {
    const int64_t stride = tokens * kPartialColumns;
    const float* p = partial_ptr + tok * kPartialColumns + col;
    for (int r = warp; r < static_cast<int>(runs); r += 8) {
      acc += dsv41_ld_f32(p + static_cast<int64_t>(r) * stride);
    }
  }

  __shared__ float s_part[8][32];
  s_part[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    const float val = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]) +
                      (s_part[4][lane] + s_part[5][lane]) + (s_part[6][lane] + s_part[7][lane]);
    hc_sinkhorn_warp(val, s0, s1, s2, b, out_ptr, tok, width, iterations, norm_eps, eps, lane);
  }
  DSV41_PDL_RELEASE();
}

// 1-warp-per-token (8 tokens/CTA, zero-SMEM, zero-barrier) Sinkhorn reduction for `tokens > 16`
// or `runs <= 16`, shrinking the started and prefill grid footprint 8x with 100% warp utilization.
extern "C" __global__ void __launch_bounds__(256) hc_mix_weights_warp_sm100(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ out_ptr,
    int64_t tokens,
    int64_t width,
    int64_t runs,
    int64_t iterations,
    float norm_eps,
    float eps) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(scale_ptr);
  HLSE_PDL_CONSTANT(base_ptr);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t tok = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  // Preload static `scale` and `base` weights before waiting on `partial`.
  const float s0 = __ldg(scale_ptr + 0);
  const float s1 = __ldg(scale_ptr + 1);
  const float s2 = __ldg(scale_ptr + 2);
  const float b = (lane < 24) ? __ldg(base_ptr + lane) : 0.0f;
  dsv41_pin_before_wait(
      __float_as_uint(s0) ^ __float_as_uint(s1) ^ __float_as_uint(s2) ^ __float_as_uint(b),
      scale_ptr);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();
  partial_ptr = dsv41_launder_after_wait(partial_ptr);

  if (tok < tokens) {
    const int col = (lane < 24) ? lane : ((lane == 24) ? 32 : -1);
    float val = 0.0f;
    if (col >= 0) {
      const int n_runs = static_cast<int>(runs);
      const int64_t stride = tokens * kPartialColumns;
      const float* p = partial_ptr + tok * kPartialColumns + col;
      // Accumulate 8 strided lanes in exact `hc_mix_weights_sm100` tree order: 0-ULP bit-exact
      // across all `runs` (including `phase == 2` prefill 512/2048) with 8-way LDG MLP.
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      int r = 0;
      for (; r + 8 <= n_runs; r += 8) {
        const float* pr = p + static_cast<int64_t>(r) * stride;
        a0 += dsv41_ld_f32(pr + 0 * stride);
        a1 += dsv41_ld_f32(pr + 1 * stride);
        a2 += dsv41_ld_f32(pr + 2 * stride);
        a3 += dsv41_ld_f32(pr + 3 * stride);
        a4 += dsv41_ld_f32(pr + 4 * stride);
        a5 += dsv41_ld_f32(pr + 5 * stride);
        a6 += dsv41_ld_f32(pr + 6 * stride);
        a7 += dsv41_ld_f32(pr + 7 * stride);
      }
      const float* pr = p + static_cast<int64_t>(r) * stride;
      if (r + 0 < n_runs) a0 += dsv41_ld_f32(pr + 0 * stride);
      if (r + 1 < n_runs) a1 += dsv41_ld_f32(pr + 1 * stride);
      if (r + 2 < n_runs) a2 += dsv41_ld_f32(pr + 2 * stride);
      if (r + 3 < n_runs) a3 += dsv41_ld_f32(pr + 3 * stride);
      if (r + 4 < n_runs) a4 += dsv41_ld_f32(pr + 4 * stride);
      if (r + 5 < n_runs) a5 += dsv41_ld_f32(pr + 5 * stride);
      if (r + 6 < n_runs) a6 += dsv41_ld_f32(pr + 6 * stride);
      val = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    }
    hc_sinkhorn_warp(val, s0, s1, s2, b, out_ptr, tok, width, iterations, norm_eps, eps, lane);
  }

  DSV41_PDL_RELEASE();
}

// Configure `cudaSharedmemCarveoutMaxShared` once per device (`hlse_overlap::once_per_device`)
// so started spread kernels never force a 32 KiB SMEM carveout eviction barrier against
// main-stream `RouterOverlap`, `ExpertUp`, `shared_overlap`, or `BlockLinear` on Blackwell SMs.
// The plan entry sets it before any capture of a launch; a launch without a plan before it sets
// it under `cudaStreamCaptureModeRelaxed`, so a capture open elsewhere does not refuse the call.
cudaError_t ensure_max_shared_carveout() {
  static std::atomic<bool> done[hlse_overlap::kMaxDevices]{};
  return hlse_overlap::once_per_device(done, [] {
    cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
    const void* const kernels[5] = {
        reinterpret_cast<const void*>(hc_mix_bt4_sm100),
        reinterpret_cast<const void*>(hc_mix_bt8_sm100),
        reinterpret_cast<const void*>(hc_mix_bt16_sm100),
        reinterpret_cast<const void*>(hc_mix_weights_sm100),
        reinterpret_cast<const void*>(hc_mix_weights_warp_sm100),
    };
    cudaError_t err = cudaSuccess;
    for (int i = 0; i < 5; ++i) {
      err = cudaFuncSetAttribute(
          kernels[i],
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      if (err != cudaSuccess) {
        break;
      }
    }
    if (swapped) {
      cudaStreamCaptureMode restore_mode = prev_mode;
      (void)cudaThreadExchangeStreamCaptureMode(&restore_mode);
    }
    return err;
  });
}

cudaError_t launch_mix(hlse_hc_spread_overlap_call* call, cudaStream_t stream) {
  const int tokens = static_cast<int>(call->tokens);
  const int bt = select_block_tokens(tokens);
  const int tiles = (tokens + bt - 1) / bt;
  const int runs = static_cast<int>(call->runs);
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(runs), 1);
  const int threads = (bt == 16) ? kMix16Threads : kMixThreads;
  auto kernel = (bt == 4) ? hc_mix_bt4_sm100 : ((bt == 8) ? hc_mix_bt8_sm100 : hc_mix_bt16_sm100);
  return hlse_overlap::launch_pdl(
      kernel,
      grid,
      threads,
      0,
      stream,
      static_cast<const __nv_bfloat16*>(call->x),
      static_cast<const float*>(call->weight),
      static_cast<float*>(call->partial),
      call->tokens,
      call->width,
      call->chunk);
}

cudaError_t launch_weights(hlse_hc_spread_overlap_call* call, cudaStream_t stream) {
  const int tokens = static_cast<int>(call->tokens);
  const int runs = static_cast<int>(call->runs);
  if (runs <= 16 || tokens > 16) {
    const int blocks = (tokens + 7) / 8;
    return hlse_overlap::launch_pdl(
        hc_mix_weights_warp_sm100,
        dim3(static_cast<unsigned>(blocks), 1, 1),
        256,
        0,
        stream,
        static_cast<const float*>(call->partial),
        static_cast<const float*>(call->scale),
        static_cast<const float*>(call->base),
        static_cast<float*>(call->out),
        call->tokens,
        call->width,
        call->runs,
        call->iterations,
        call->norm_eps,
        call->eps);
  }
  return hlse_overlap::launch_pdl(
      hc_mix_weights_sm100,
      dim3(static_cast<unsigned>(tokens), 1, 1),
      256,
      0,
      stream,
      static_cast<const float*>(call->partial),
      static_cast<const float*>(call->scale),
      static_cast<const float*>(call->base),
      static_cast<float*>(call->out),
      call->tokens,
      call->width,
      call->runs,
      call->iterations,
      call->norm_eps,
      call->eps);
}

}

extern "C" int32_t hlse_launch(hlse_hc_spread_overlap_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';

  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);

  if (call->phase == 0) {
    // Started beside the forward: `raw_stream` is the forward's branch stream, and the forward
    // waits for it before it reads the weights (`Started::wait`).
    const cudaError_t carve_err = ensure_max_shared_carveout();
    if (carve_err != cudaSuccess) {
      return hlse_overlap::fail(call->error, sizeof(call->error),
                                    cudaGetErrorString(carve_err));
    }
    cudaError_t status = launch_mix(call, stream);
    if (status == cudaSuccess) {
      status = launch_weights(call, stream);
    }
    if (status != cudaSuccess) {
      return hlse_overlap::fail(call->error, sizeof(call->error), cudaGetErrorString(status));
    }
    return 0;
  }

  if (call->phase == 2) {
    const cudaError_t carve_err = ensure_max_shared_carveout();
    if (carve_err != cudaSuccess) {
      return hlse_overlap::fail(call->error, sizeof(call->error),
                                    cudaGetErrorString(carve_err));
    }
    const cudaError_t status = launch_weights(call, stream);
    return status == cudaSuccess
               ? 0
               : hlse_overlap::fail(call->error, sizeof(call->error),
                                        cudaGetErrorString(status));
  }

  return hlse_overlap::fail(call->error, sizeof(call->error),
                                "hc_spread_overlap takes phase 0 or 2");
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch: the carveout of the spread's kernels,
/// which both phases share, set once per device (`ensure_max_shared_carveout`). The entry runs
/// nothing on the device (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(const hlse_hc_spread_overlap_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  if (call->phase != 0 && call->phase != 2) {
    return 0;
  }
  const cudaError_t err = ensure_max_shared_carveout();
  if (err != cudaSuccess) {
    // The call structure is the caller's writable one; only its message is written.
    auto* reported = const_cast<hlse_hc_spread_overlap_call*>(call);
    return hlse_overlap::fail(reported->error, sizeof(reported->error), cudaGetErrorString(err));
  }
  return 0;
}
