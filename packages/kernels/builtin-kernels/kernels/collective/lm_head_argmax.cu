// SPDX-License-Identifier: Apache-2.0
//
// Fused Blackwell PDL BF16 `lm_head` projection + greedy argmax (`lm_head_argmax.cu`):
// eliminates materializing `[rows, shard]` BF16 logits in HBM and the separate non-PDL cuBLASLt
// GEMM + `AllReduceArgmax` boundary for decode and speculative-draft batches (`1 <= rows <= 8`).
//
// Each CTA streams 256-bit (`ld.global.L1::no_allocate.L2::256B.L2::cache_hint` `evict_first`)
// BF16 weight tiles, `kAhead` K chunks in flight a warp across its tiles, into
// `mma.sync.aligned.m16n8k16`, keeping
// `hidden` resident in L1 cache, rounds each tile's FP32 dot products once to BF16 (matching
// `Linear::forward` + `AllReduceArgmax` tie-breaking), and maintains per-lane running
// `(max_val, min_global_idx)`:
// - Multi-rank (`ranks in {2, 4, 8}`): 2-warp (64-thread) non-cooperative CTAs dynamically load-
//   balanced across all SMs (`1` 16-row tile per warp, `grid = ceil(total_tiles / 2)`). Each CTA
//   folds its per-row packed `uint64_t` argmax keys directly into `lstate[10..25]` via hardware L2
//   `atom.relaxed.gpu.global.max.u64`, then arrives on `lstate[8]` (`atom.acq_rel.gpu`). Only the
//   single last arriving CTA publishes `rows` keys over NVSwitch `multimem.st` into
//   `builtin-kernels/all_reduce_argmax`'s shared 3-ring Lamport buffer, clears `(seq + 2) % 3`
//   during flight time, polls all ranks in parallel, resets `lstate[8]` and `lstate[10..10+rows)`,
//   advances `lstate[2]` by `kArrivalStride` (keeping `AllReduceArgmax` interleaving seamless),
//   and writes `out_tok[rows]`.
// - Single-rank (`ranks == 1`): 4-warp (128-thread) cooperative PDL grid (`grid <= sms * 4`)
//   writing per-CTA keys to `cta_keys`, then `grid.sync()` and CTA 0 reduces `cta_keys` into
//   `out_tok[rows]`.
//
// Step-produced `hidden` carries no `__restrict__` and is read strictly after `griddepcontrol.wait`
// so `ptxas` never hoists or routes activation loads through the non-coherent read-only path.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "lm_head_argmax.h"
#include "hlse_plan.h"
#include "hlse_pdl.h"

namespace {

constexpr int kLocalWarps = 4;
constexpr int kLocalThreads = kLocalWarps * 32;  // 128
constexpr int kLamportWarps = 4;
constexpr int kLamportThreads = kLamportWarps * 32;  // 128
constexpr int kArrivalStride = 256;
constexpr int kMaxLocalCtas = 1024;
constexpr int kMaxLamportCtas = 608;

// Must match `all_reduce_argmax.cu` byte-for-byte so both modules share the same 3-ring Lamport
// buffer (`ALL_REDUCE_ARGMAX_BUFFER` in `core.rs`).
// `lstate` (`local + 256`, 256 B = 32 `uint64_t` slots, zero-initialized):
//   [0]      init_done (shared with `all_reduce_argmax.cu`)
//   [1]      seq       (shared)
//   [2]      arrivals  (shared, incremented by `kArrivalStride` per call)
//   [3..4]   all_reduce_argmax init barrier (unused after `init_done == 1`)
//   [5..7]   slot_n_keys[3] (shared)
//   [8]      lm_head_argmax per-launch CTA arrival counter (reset to 0 by last CTA)
//   [10..25] lm_head_argmax per-row `atomicMax` keys for `rows <= 16` (reset to 0 by last CTA)
constexpr size_t kSlotBytes = 512u * 1024u;
constexpr size_t kLamportOffset = 2u * kSlotBytes;  // 1 MiB
constexpr size_t kLamportSlotBytes = 512u * 1024u;
constexpr size_t kFlagOffset = kLamportOffset + 3u * kLamportSlotBytes;
constexpr size_t kLamportInitFlagOffset = kFlagOffset + 128u;
constexpr size_t kMinRegionBytes = kFlagOffset + 256u;
constexpr size_t kLamportLocalOffset = 256u;
constexpr size_t kMinLocalBytes = kLamportLocalOffset + 256u;
constexpr uint64_t kNotReady = 0xFFFFFFFFFFFFFFFFULL;
constexpr int kLmArriveSlot = 8;
constexpr int kLmRowKeysSlot = 10;

struct alignas(32) u64x4 {
  uint64_t a;
  uint64_t b;
  uint64_t c;
  uint64_t d;
};

__device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ u64x4 load_w256_ef(const void* ptr, uint64_t policy) {
  u64x4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.u64 {%0,%1,%2,%3}, [%4], %5;"
      : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
      : "l"(ptr), "l"(policy));
#else
  (void)policy;
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 q0 = __ldg(p);
  const uint4 q1 = __ldg(p + 1);
  v.a = (static_cast<uint64_t>(q0.y) << 32) | q0.x;
  v.b = (static_cast<uint64_t>(q0.w) << 32) | q0.z;
  v.c = (static_cast<uint64_t>(q1.y) << 32) | q1.x;
  v.d = (static_cast<uint64_t>(q1.w) << 32) | q1.z;
#endif
  return v;
}

__device__ __forceinline__ u64x4 load_x256(const void* ptr) {
  u64x4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(ptr));
#else
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 q0 = p[0];
  const uint4 q1 = p[1];
  v.a = (static_cast<uint64_t>(q0.y) << 32) | q0.x;
  v.b = (static_cast<uint64_t>(q0.w) << 32) | q0.z;
  v.c = (static_cast<uint64_t>(q1.y) << 32) | q1.x;
  v.d = (static_cast<uint64_t>(q1.w) << 32) | q1.z;
#endif
  return v;
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&c)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

// Identical key encoding to `all_reduce_argmax.cu`: larger `uint64_t` wins strictly by
// `(v_a > v_b) || (v_a == v_b && idx_a < idx_b)` with `-0.0f` canonicalized to `+0.0f`.
__device__ __forceinline__ uint64_t pack_argmax_key(float best_v, uint32_t best_i) {
  if (best_i == 0xFFFFFFFFu || isnan(best_v)) {
    return 0ULL;
  }
  const float canon = best_v + 0.0f;
  const uint32_t bits = __float_as_uint(canon);
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(~best_i);
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t val) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val), d);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val >> 32), d);
    const uint64_t other = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    if (other > val) {
      val = other;
    }
  }
  return val;
}

// Persistent/multi-wave `LDG.256` projection + per-CTA argmax key reduction into
// `cta_best[tid]` (`tid < rows`). A warp streams the K chunks (64 columns) of its 16-row weight
// tiles, one tile after the other, with `kAhead` chunks in flight while it multiplies the
// current one; the stream runs on into the warp's next tile, and its first `kAhead` chunks are
// loaded strictly before `griddepcontrol.wait`.
//
// The depth sets the warp's bytes in flight (`kAhead x 2 KB`). The vocabulary shard's tiles are
// spread over every warp of the grid, so after the first tile of each warp only part of the warps
// have a second one: they alone keep the device's bandwidth busy, which two chunks in flight a
// warp do not. Each tile still accumulates its chunks in order `0 .. chunks - 1`, four MMAs a
// chunk, so the depth changes no sum.
constexpr int kAhead = 4;

template <int kWarps, int kRowGroups>
__device__ __forceinline__ void compute_cta_best(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    int32_t rows,
    int32_t valid_cols,
    int32_t hidden,
    uint32_t rank_base,
    uint64_t (&warp_keys)[kWarps][kRowGroups * 8],
    uint64_t& cta_best_for_tid) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int col_lane = t * 16;
  const int chunks = hidden >> 6;
  const int total_tiles = (valid_cols + 15) >> 4;
  const int tile_stride = gridDim.x * kWarps;
  const uint64_t policy = make_evict_first_policy();
  const int tile0 = bid * kWarps + warp;

  // Chunk `q` of the warp's stream counted from tile `tile`'s first chunk (`q` may pass into the
  // warp's later tiles): this lane's 32 bytes of rows `g` and `g + 8`, zeros past the last tile.
  auto fetch = [&](int tile, int q, u64x4& w0, u64x4& w1) {
    while (q >= chunks) {
      q -= chunks;
      tile += tile_stride;
    }
    w0 = {0ULL, 0ULL, 0ULL, 0ULL};
    w1 = {0ULL, 0ULL, 0ULL, 0ULL};
    if (tile < total_tiles) {
      const int r0 = min(tile * 16 + g, valid_cols - 1);
      const int r1 = min(tile * 16 + g + 8, valid_cols - 1);
      w0 = load_w256_ef(weight + static_cast<int64_t>(r0) * hidden + q * 64 + col_lane, policy);
      w1 = load_w256_ef(weight + static_cast<int64_t>(r1) * hidden + q * 64 + col_lane, policy);
    }
  };

  // `w*[k]` holds the stream's chunk `k` after the current one; the first `kAhead` chunks of the
  // warp's first tile are loaded BEFORE PDL wait.
  u64x4 w0[kAhead + 1];
  u64x4 w1[kAhead + 1];
#pragma unroll
  for (int k = 0; k < kAhead; ++k) {
    fetch(tile0, k, w0[k], w1[k]);
  }
  // Pin preloaded weight chunks above `griddepcontrol.wait`.
#pragma unroll
  for (int k = 0; k < kAhead; ++k) {
    asm volatile("" : "+l"(w0[k].a), "+l"(w1[k].a));
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  float best_v[kRowGroups][2];
  uint32_t best_i[kRowGroups][2];
#pragma unroll
  for (int rg = 0; rg < kRowGroups; ++rg) {
    best_v[rg][0] = -__int_as_float(0x7F800000);
    best_v[rg][1] = -__int_as_float(0x7F800000);
    best_i[rg][0] = 0xFFFFFFFFu;
    best_i[rg][1] = 0xFFFFFFFFu;
  }

  for (int tile = tile0; tile < total_tiles; tile += tile_stride) {
    const int r0 = tile * 16 + g;
    const int r1 = tile * 16 + g + 8;

    float acc[kRowGroups][4];
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
      acc[rg][0] = 0.0f;
      acc[rg][1] = 0.0f;
      acc[rg][2] = 0.0f;
      acc[rg][3] = 0.0f;
    }

    for (int c = 0; c < chunks; ++c) {
      fetch(tile, c + kAhead, w0[kAhead], w1[kAhead]);
      const int col = c * 64 + col_lane;
      const uint32_t a0_0 = static_cast<uint32_t>(w0[0].a);
      const uint32_t a0_1 = static_cast<uint32_t>(w0[0].a >> 32);
      const uint32_t a0_2 = static_cast<uint32_t>(w0[0].b);
      const uint32_t a0_3 = static_cast<uint32_t>(w0[0].b >> 32);
      const uint32_t a0_4 = static_cast<uint32_t>(w0[0].c);
      const uint32_t a0_5 = static_cast<uint32_t>(w0[0].c >> 32);
      const uint32_t a0_6 = static_cast<uint32_t>(w0[0].d);
      const uint32_t a0_7 = static_cast<uint32_t>(w0[0].d >> 32);
      const uint32_t a1_0 = static_cast<uint32_t>(w1[0].a);
      const uint32_t a1_1 = static_cast<uint32_t>(w1[0].a >> 32);
      const uint32_t a1_2 = static_cast<uint32_t>(w1[0].b);
      const uint32_t a1_3 = static_cast<uint32_t>(w1[0].b >> 32);
      const uint32_t a1_4 = static_cast<uint32_t>(w1[0].c);
      const uint32_t a1_5 = static_cast<uint32_t>(w1[0].c >> 32);
      const uint32_t a1_6 = static_cast<uint32_t>(w1[0].d);
      const uint32_t a1_7 = static_cast<uint32_t>(w1[0].d >> 32);

#pragma unroll
      for (int rg = 0; rg < kRowGroups; ++rg) {
        const int xr = rg * 8 + g;
        u64x4 xv = {0ULL, 0ULL, 0ULL, 0ULL};
        if (xr < rows) {
          xv = load_x256(x + static_cast<int64_t>(xr) * hidden + col);
        }
        mma_m16n8k16(acc[rg], a0_0, a1_0, a0_1, a1_1, static_cast<uint32_t>(xv.a),
                     static_cast<uint32_t>(xv.a >> 32));
        mma_m16n8k16(acc[rg], a0_2, a1_2, a0_3, a1_3, static_cast<uint32_t>(xv.b),
                     static_cast<uint32_t>(xv.b >> 32));
        mma_m16n8k16(acc[rg], a0_4, a1_4, a0_5, a1_5, static_cast<uint32_t>(xv.c),
                     static_cast<uint32_t>(xv.c >> 32));
        mma_m16n8k16(acc[rg], a0_6, a1_6, a0_7, a1_7, static_cast<uint32_t>(xv.d),
                     static_cast<uint32_t>(xv.d >> 32));
      }
#pragma unroll
      for (int k = 0; k < kAhead; ++k) {
        w0[k] = w0[k + 1];
        w1[k] = w1[k + 1];
      }
    }

    const uint32_t g0 = rank_base + static_cast<uint32_t>(r0);
    const uint32_t g1 = rank_base + static_cast<uint32_t>(r1);
    const bool v0 = (r0 < valid_cols);
    const bool v1 = (r1 < valid_cols);
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
      if (v0) {
        const float x0 = __bfloat162float(__float2bfloat16_rn(acc[rg][0]));
        if (better_pair(x0, g0, best_v[rg][0], best_i[rg][0])) {
          best_v[rg][0] = x0;
          best_i[rg][0] = g0;
        }
        const float x1 = __bfloat162float(__float2bfloat16_rn(acc[rg][1]));
        if (better_pair(x1, g0, best_v[rg][1], best_i[rg][1])) {
          best_v[rg][1] = x1;
          best_i[rg][1] = g0;
        }
      }
      if (v1) {
        const float x2 = __bfloat162float(__float2bfloat16_rn(acc[rg][2]));
        if (better_pair(x2, g1, best_v[rg][0], best_i[rg][0])) {
          best_v[rg][0] = x2;
          best_i[rg][0] = g1;
        }
        const float x3 = __bfloat162float(__float2bfloat16_rn(acc[rg][3]));
        if (better_pair(x3, g1, best_v[rg][1], best_i[rg][1])) {
          best_v[rg][1] = x3;
          best_i[rg][1] = g1;
        }
      }
    }
  }

  // Intra-warp reduction across g = 0..7 (keeping t fixed so rows 2t, 2t+1 remain distinct).
#pragma unroll
  for (int rg = 0; rg < kRowGroups; ++rg) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      float bv = best_v[rg][s];
      uint32_t bi = best_i[rg][s];
#pragma unroll
      for (int delta = 16; delta >= 4; delta >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, delta);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, delta);
        if (better_pair(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (g == 0) {
        warp_keys[warp][rg * 8 + 2 * t + s] = pack_argmax_key(bv, bi);
      }
    }
  }
  __syncthreads();

  cta_best_for_tid = 0ULL;
  if (tid < rows) {
    uint64_t best = 0ULL;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const uint64_t k = warp_keys[w][tid];
      if (k > best) {
        best = k;
      }
    }
    cta_best_for_tid = best;
  }
}

// Single-rank cooperative PDL `lm_head` + argmax (`ranks == 1`, `1 <= rows <= 8`).
__global__ void __launch_bounds__(kLocalThreads, 3) hlse_lm_head_argmax_local_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    uint64_t* __restrict__ cta_keys,
    uint32_t* __restrict__ out_tok,
    int32_t rows,
    int32_t valid_cols,
    int32_t hidden,
    uint32_t rank_base,
    uint32_t vocab) {
  // The LM head weight, a model parameter: its first tile is read before the dependency wait.
  HLSE_PDL_CONSTANT(weight);
  __shared__ uint64_t warp_keys[kLocalWarps][8];
  uint64_t cta_best = 0ULL;
  compute_cta_best<kLocalWarps, 1>(
      x, weight, rows, valid_cols, hidden, rank_base, warp_keys, cta_best);

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < rows) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(cta_keys + static_cast<int64_t>(bid) * rows + tid), "l"(cta_best)
                 : "memory");
  }

  auto grid = cooperative_groups::this_grid();
  grid.sync();

  if (bid == 0) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nctas = gridDim.x;
    for (int r_base = 0; r_base < rows; r_base += kLocalWarps) {
      const int r = r_base + warp;
      if (r < rows) {
        uint64_t best = 0ULL;
        for (int c = lane; c < nctas; c += 32) {
          uint64_t k;
          asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                       : "=l"(k)
                       : "l"(cta_keys + static_cast<int64_t>(c) * rows + r));
          if (k > best) {
            best = k;
          }
        }
        best = warp_max_u64(best);
        if (lane == 0) {
          const uint32_t winner = (best == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(best);
          out_tok[r] = (winner < vocab) ? winner : 0u;
        }
      }
    }
  }
}

// Multi-rank fused PDL `lm_head` + L2 `atomicMax` + 3-ring NVSwitch Lamport argmax.
// Non-cooperative: safe for any grid size (`grid = ceil(total_tiles / 2)` gives 1 tile/warp
// and dynamic work balancing across all SMs).
template <int NRanks>
__global__ void __launch_bounds__(kLamportThreads, 4) hlse_lm_head_argmax_lamport_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    uint32_t* __restrict__ out_tok,
    uint64_t* __restrict__ uc_lamport_base,
    uint64_t* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int32_t rank,
    int32_t rows,
    int32_t valid_cols,
    int32_t hidden,
    uint32_t rank_base,
    uint32_t vocab) {
  // The LM head weight, a model parameter: its first tile is read before the dependency wait.
  HLSE_PDL_CONSTANT(weight);
  constexpr int64_t kSlotKeys = static_cast<int64_t>(kLamportSlotBytes / sizeof(uint64_t));
  constexpr int64_t kLaneKeys = kSlotKeys / NRanks;

  __shared__ uint64_t warp_keys[kLamportWarps][8];
  uint64_t cta_best = 0ULL;
  compute_cta_best<kLamportWarps, 1>(
      x, weight, rows, valid_cols, hidden, rank_base, warp_keys, cta_best);

  const int tid = threadIdx.x;
  const uint64_t nctas = static_cast<uint64_t>(gridDim.x);

  // Fold this CTA's per-row keys directly into `lstate[10..10+rows)` via L2 hardware atomicMax.
  if (tid < rows && cta_best != 0ULL) {
    asm volatile("atom.relaxed.gpu.global.max.u64 _, [%0], %1;"
                 :: "l"(lstate + kLmRowKeysSlot + tid), "l"(cta_best)
                 : "memory");
  }
  __syncthreads();

  // Last-CTA arrival establishes `.gpu` happens-before for every CTA's `atomicMax` above.
  __shared__ int s_is_last;
  if (tid == 0) {
    uint64_t arrive_prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + kLmArriveSlot)
                 : "memory");
    s_is_last = (arrive_prev + 1ULL == nctas) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  // Only the single last arriving CTA executes the epilogue (zero grid-wide spin!).
  uint64_t init_done;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(init_done) : "l"(lstate + 0));
  if (init_done == 0ULL) {
    const int64_t total_keys = 3LL * kSlotKeys;
    for (int64_t v = tid; v < total_keys; v += kLamportThreads) {
      uint64_t* p = uc_lamport_base + v;
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   :: "l"(mc_init_flag)
                   : "memory");
      uint64_t count = 0ULL;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(count)
                     : "l"(uc_init_flag)
                     : "memory");
      } while (count < static_cast<uint64_t>(NRanks));
#else
      __threadfence_system();
#endif
      asm volatile("st.relaxed.gpu.global.u64 [%0], 1;" :: "l"(lstate + 0) : "memory");
    }
    __syncthreads();
  }

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = static_cast<int>((seq + 2ULL) % 3ULL);
  uint64_t* uc_slot = uc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* mc_slot = mc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* uc_clear = uc_lamport_base + static_cast<int64_t>(clear_slot) * kSlotKeys;

  // Step 1: read each row's reduced key from `lstate[10 + tid]`, reset it to 0 for the next
  // launch, and publish all `rows` keys in parallel over NVSwitch `multimem.st`.
  if (tid < rows) {
    uint64_t best;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(best)
                 : "l"(lstate + kLmRowKeysSlot + tid));
    asm volatile("st.relaxed.gpu.global.u64 [%0], 0;"
                 :: "l"(lstate + kLmRowKeysSlot + tid)
                 : "memory");
    uint64_t* dst_mc = mc_slot + static_cast<int64_t>(rank) * kLaneKeys + tid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
                 :: "l"(dst_mc), "l"(best)
                 : "memory");
#else
    *dst_mc = best;
#endif
  }

  // Step 2: clear `(seq + 2) % 3` across all `NRanks` lanes during NVSwitch flight time.
  uint64_t clear_n_keys_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_keys_raw)
               : "l"(lstate + 5 + clear_slot));
  const int64_t clear_n_keys = static_cast<int64_t>(clear_n_keys_raw);
  for (int64_t v = tid; v < clear_n_keys; v += kLamportThreads) {
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      uint64_t* p = uc_clear + static_cast<int64_t>(r) * kLaneKeys + v;
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
    }
  }

  // Step 3: poll all `NRanks` lanes in parallel (`tid < rows`), reduce max, and write `out_tok`.
  if (tid < rows) {
    const uint64_t* poll_p[NRanks];
    uint64_t vals[NRanks];
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      poll_p[r] = uc_slot + static_cast<int64_t>(r) * kLaneKeys + tid;
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] == kNotReady) {
        pending |= (1u << r);
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if (pending & (1u << r)) {
          asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
        }
      }
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if ((pending & (1u << r)) && vals[r] != kNotReady) {
          pending &= ~(1u << r);
        }
      }
    }
    uint64_t best = 0ULL;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] > best) {
        best = vals[r];
      }
    }
    const uint32_t winner = (best == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(best);
    out_tok[tid] = (winner < vocab) ? winner : 0u;
  }

  __syncthreads();
  if (tid == 0) {
    // Reset `lm_head_argmax` arrival counter, advance `all_reduce_argmax`'s shared arrival
    // counter by `kArrivalStride`, record `rows` for slot clear, and advance `seq`.
    asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" :: "l"(lstate + kLmArriveSlot) : "memory");
    asm volatile("atom.relaxed.gpu.global.add.u64 _, [%0], %1;"
                 :: "l"(lstate + 2), "l"(static_cast<uint64_t>(kArrivalStride))
                 : "memory");
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(rows))
                 : "memory");
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 1), "l"(seq + 1ULL)
                 : "memory");
  }
}

int refuse(hlse_lm_head_argmax_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

// The current device's multiprocessor count, read once per device; `0` when it cannot be read,
// which the launch refuses: the grid is sized to keep every CTA co-resident, which only the
// device's own count guarantees. The plan entry fills it before any capture of a launch.
int cached_sm_count() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int count = counts[device].load(std::memory_order_relaxed);
  if (count > 0) {
    return count;
  }
  if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      count <= 0) {
    return 0;
  }
  counts[device].store(count, std::memory_order_relaxed);
  return count;
}

// The CTAs of the single-rank kernel the current device holds resident at once: its
// multiprocessors times the kernel's occupancy at `kLocalThreads` threads, at most
// `kMaxLocalCtas`, which bounds a cooperative launch. A pure function of the kernel and the
// device, read once per device (the plan entry reads it before any capture of a launch); `0`
// when the multiprocessor count or the occupancy cannot be read, which the caller refuses.
int resident_local_ctas() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int cached = counts[device].load(std::memory_order_relaxed);
  if (cached > 0) {
    return cached;
  }
  const int sms = cached_sm_count();
  int blocks_per_sm = 0;
  if (sms <= 0 ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, hlse_lm_head_argmax_local_kernel, kLocalThreads, 0) != cudaSuccess ||
      blocks_per_sm < 1) {
    return 0;
  }
  cached = sms * blocks_per_sm;
  if (cached > kMaxLocalCtas) {
    cached = kMaxLocalCtas;
  }
  counts[device].store(cached, std::memory_order_relaxed);
  return cached;
}

// The grid of the cooperative single-rank launch over `valid_cols` columns: as many CTAs as its
// tiles need, at most as many as the device holds resident at once (`resident_local_ctas`), which
// a cooperative launch requires. `0` when the resident CTAs cannot be read.
int cooperative_local_grid(int valid_cols) {
  const int cap = resident_local_ctas();
  if (cap <= 0) {
    return 0;
  }
  const int total_tiles = (valid_cols + 15) >> 4;
  const int needed = (total_tiles + kLocalWarps - 1) / kLocalWarps;
  const int grid = (needed < cap) ? needed : cap;
  return (grid > 0) ? grid : 1;
}

// Launches the single-rank kernel cooperatively on `grid` CTAs (`cooperative_local_grid`).
cudaError_t launch_local(const hlse_lm_head_argmax_call* call, int grid, cudaStream_t stream) {
  auto kernel = hlse_lm_head_argmax_local_kernel;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid));
  config.blockDim = dim3(kLocalThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = 2;

  return cudaLaunchKernelEx(
      &config,
      kernel,
      static_cast<const __nv_bfloat16*>(call->hidden),
      static_cast<const __nv_bfloat16*>(call->weight),
      static_cast<uint64_t*>(call->cta_keys),
      static_cast<uint32_t*>(call->out_tok),
      static_cast<int32_t>(call->rows),
      static_cast<int32_t>(call->valid_cols),
      static_cast<int32_t>(call->hidden_size),
      static_cast<uint32_t>(call->rank_base),
      static_cast<uint32_t>(call->vocab));
}

template <int NRanks>
cudaError_t launch_lamport(const hlse_lm_head_argmax_call* call, cudaStream_t stream) {
  auto kernel = hlse_lm_head_argmax_lamport_kernel<NRanks>;
  const int total_tiles = static_cast<int>((call->valid_cols + 15) >> 4);
  int grid = (total_tiles + kLamportWarps - 1) / kLamportWarps;
  if (grid > kMaxLamportCtas) {
    grid = kMaxLamportCtas;
  }
  if (grid < 1) {
    grid = 1;
  }
  auto* uc_bytes = static_cast<uint8_t*>(call->unicast);
  auto* mc_bytes = static_cast<uint8_t*>(call->multicast);
  auto* local_bytes = static_cast<uint8_t*>(call->local);

  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid));
  config.blockDim = dim3(kLamportThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = attr;
  config.numAttrs = 1;

  return cudaLaunchKernelEx(
      &config,
      kernel,
      static_cast<const __nv_bfloat16*>(call->hidden),
      static_cast<const __nv_bfloat16*>(call->weight),
      static_cast<uint32_t*>(call->out_tok),
      reinterpret_cast<uint64_t*>(uc_bytes + kLamportOffset),
      reinterpret_cast<uint64_t*>(mc_bytes + kLamportOffset),
      reinterpret_cast<uint64_t*>(mc_bytes + kLamportInitFlagOffset),
      reinterpret_cast<uint64_t*>(uc_bytes + kLamportInitFlagOffset),
      reinterpret_cast<uint64_t*>(local_bytes + kLamportLocalOffset),
      static_cast<int32_t>(call->rank),
      static_cast<int32_t>(call->rows),
      static_cast<int32_t>(call->valid_cols),
      static_cast<int32_t>(call->hidden_size),
      static_cast<uint32_t>(call->rank_base),
      static_cast<uint32_t>(call->vocab));
}

int launch_impl(hlse_lm_head_argmax_call* call, void* stream) {
  call->error[0] = '\0';
  if (call->rows <= 0) {
    return 0;
  }
  if (call->hidden == nullptr || call->weight == nullptr || call->out_tok == nullptr) {
    return refuse(call, "lm_head_argmax received a null tensor pointer");
  }
  if (call->rows > 8) {
    return refuse(call, "lm_head_argmax supports at most 8 rows");
  }
  if (call->hidden_size < 64 || (call->hidden_size & 63) != 0) {
    return refuse(call, "lm_head_argmax requires hidden_size to be a positive multiple of 64");
  }
  if ((reinterpret_cast<uintptr_t>(call->hidden) & 31u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->weight) & 31u) != 0u) {
    return refuse(call, "lm_head_argmax requires 32-byte aligned hidden and weight");
  }
  if (call->valid_cols <= 0) {
    return refuse(call, "lm_head_argmax requires positive valid_cols");
  }

  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  cudaError_t err = cudaSuccess;

  if (call->ranks == 1) {
    if (call->cta_keys == nullptr) {
      return refuse(call, "lm_head_argmax requires cta_keys for single-rank launch");
    }
    const int grid = cooperative_local_grid(static_cast<int>(call->valid_cols));
    if (grid <= 0) {
      return refuse(call,
                    "lm_head_argmax cannot read the device's multiprocessor count or the local "
                    "kernel's occupancy");
    }
    err = launch_local(call, grid, cs);
  } else {
    if (call->unicast == nullptr || call->multicast == nullptr || call->local == nullptr) {
      return refuse(call, "lm_head_argmax requires symmetric buffer pointers for multi-rank");
    }
    if (static_cast<size_t>(call->region_bytes) < kMinRegionBytes ||
        static_cast<size_t>(call->local_bytes) < kMinLocalBytes) {
      return refuse(
          call,
          "lm_head_argmax requires the 2.5 MiB + 256 byte symmetric buffer and 512 byte local state");
    }
    switch (call->ranks) {
      case 2:
        err = launch_lamport<2>(call, cs);
        break;
      case 4:
        err = launch_lamport<4>(call, cs);
        break;
      case 8:
        err = launch_lamport<8>(call, cs);
        break;
      default:
        return refuse(call, "lm_head_argmax supports 1, 2, 4, or 8 ranks");
    }
  }

  if (err != cudaSuccess) {
    return refuse(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int hlse_launch(hlse_lm_head_argmax_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch_impl(call, stream);
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "lm_head_argmax threw an unknown exception");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. A single-rank call's launch sizes its cooperative
/// grid by the device's resident CTAs of the local kernel, which the entry reads into their
/// per-device cache. A multi-rank call is issued as a collective and its launch does no host work
/// of its own. The entry runs nothing on the device either way (`plan->runs` stays 0).
extern "C" int hlse_plan(
    const hlse_lm_head_argmax_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_lm_head_argmax_call*>(call);
  if (call->ranks == 1 && resident_local_ctas() <= 0) {
    return refuse(reported,
                  "lm_head_argmax cannot read the device's multiprocessor count or the local "
                  "kernel's occupancy");
  }
  return 0;
}
