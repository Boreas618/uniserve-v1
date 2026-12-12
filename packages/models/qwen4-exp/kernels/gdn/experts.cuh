// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.cuh"
#include "swiglu.cuh"
#include <type_traits>

namespace gdn {

// Prefill rounds NVFP4 input ties to even. Fused decode rounds ties toward zero.
template <bool Prefill = false>
__device__ __forceinline__ void route_quant_block(const uint4 v0, const uint4 v1, float a13, uint8_t* dst, uint8_t* scales, int blk) {
  float amax = 0.f;
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.x)), fabsf(bf_hi(v0.x))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.y)), fabsf(bf_hi(v0.y))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.z)), fabsf(bf_hi(v0.z))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.w)), fabsf(bf_hi(v0.w))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.x)), fabsf(bf_hi(v1.x))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.y)), fabsf(bf_hi(v1.y))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.z)), fabsf(bf_hi(v1.z))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.w)), fabsf(bf_hi(v1.w))));
  const float block = Prefill ? __fdiv_rn(__fdiv_rn(amax, 6.f), a13) : amax / 6.0f / a13;
  const uint32_t sb = e4m3_byte(fminf(block, 448.0f));
  const float scale = e4m3_float((uint8_t)sb);
  const float inv = Prefill ? scale * a13 : q_inv(fmaxf(scale, 1e-20f) * a13);
  auto encode = [&](uint32_t pair) {
    if constexpr (Prefill) {
      if (sb == 0) return 0u;
      return e2m1x2(__fdiv_rn(bf_lo(pair), inv), __fdiv_rn(bf_hi(pair), inv));
    }
    return q_code2(bf_lo(pair), bf_hi(pair), inv);
  };
  uint32_t q0 = 0u, q1 = 0u;
#pragma unroll 1
  for (int p = 0; p < 4; p++) {
    const uint32_t wa = (p == 0) ? v0.x : (p == 1) ? v0.y : (p == 2) ? v0.z : v0.w;
    const uint32_t wb = (p == 0) ? v1.x : (p == 1) ? v1.y : (p == 2) ? v1.z : v1.w;
    q0 |= encode(wa) << (8 * p);
    q1 |= encode(wb) << (8 * p);
  }
  *reinterpret_cast<uint2*>(dst + blk * 8) = make_uint2(q0, q1);
  scales[blk] = (uint8_t)sb;
}

// Choice `k` of token `t` going to expert `e` at routing weight `weight` (its softmax over the token's ten
// choices), as the routed experts (`k_expert`) read it: by expert, the token and its slot `t * TOPK + k` at the
// next place of `lists[e]` (`counts[e]` counts them, zero at the step's start), and by pair, the expert, its
// weight times the expert's output scale and the expert's GEMM1 output scales. Every routing kernel that hands
// the step to `k_expert` writes its choices through this.
__device__ __forceinline__ void route_choice(uint32_t* counts, uint2* lists, int32_t* sel, float* selw, float2* sela,
                                             const float2* alpha1, const float* alpha2, int t, int k, int e,
                                             float weight) {
  const uint32_t pos = atomicAdd(counts + e, 1u);
  lists[(size_t)e * T_MAX + pos] = make_uint2((uint32_t)t | ((uint32_t)(t * TOPK + k) << 16), __float_as_uint(weight));
  sel[t * TOPK + k] = e;
  selw[t * TOPK + k] = weight * alpha2[e];
  sela[t * TOPK + k] = alpha1[e];
}

// =============================================================================================
// Routed experts. A group is one expert on a chunk of up to 16 of its tokens; its work is NPART parts
// (`weights.cuh`: NFULL of 64 intermediate channels, then a tail of 32 when ED is no multiple of 64; at four
// ranks channels 0..63, 64..127, 128..159), each
//   GEMM1 (NVFP4 x NVFP4): the part's gate + up rows x K = 2560 on the chunk's tokens;
//   epilogue 1: silu(gate) * up quantized to NVFP4: the part's operand of GEMM2;
//   GEMM2: 2560 output rows (20 tiles) x the part's channels, accumulated over the parts in tensor memory;
// and one epilogue 2 for the group: scaled by the routing weight and added to the token's accumulator.
// The tail part holds 32 channels: GEMM1 runs its 64 gate and up rows (an M of 128 whose other half epilogue 1
// ignores), GEMM2 its one K column of 32 channels beside a column of zeros, and its channels past ED (none at
// four ranks, 16 at eight) are zero rows, columns and scales whose quantized intermediate epilogue 1
// writes as zero codes under zero scales, so they add exactly zero.
// The (group, part) pairs are spread evenly over the CTAs in order, so a CTA holds a run of parts and adds
// each of its experts once.
// Roles: one thread streams the weights of every stage, in order, through a ring of shared-memory slots,
// as far ahead as the ring allows; two threads issue the tensor-core work, alternate K-steps (GEMM1, into
// two partial accumulators) or row tiles (GEMM2) of every slot: one thread issues about 16 M operations a
// second, the tensor cores take three times that; 256 compute threads assemble the token operands and run
// the epilogues, which overlap the GEMMs of the next part or group.
// Small batches (every (token, choice) pair its own CTAs) skip the per-expert lists: a group is one pair.
// The shared expert's down projection runs beside this kernel and adds to the same accumulators.
// =============================================================================================
struct ExpertP {
  // Each part retains the same tile order in both matrices. Only the value tiles
  // shrink for a partial part. A scale tile always covers 128 rows by 4 blocks.
  const uint8_t* w13;
  const uint8_t* sf13;
  const uint8_t* w2;
  const uint8_t* sf2;
  const float2* alpha1;      // [512] GEMM1 output scales of an expert's gate and up rows
  const float* alpha2;       // [512] GEMM2 output scale
  const uint32_t* cnt;
  uint32_t* next_job;        // dynamic work-stealing counter (zeroed by router() at kL.cnt + NE * 4)
  // 1 when S_SHARED follows: each CTA releases its dependents only after its own dependency wait, so S_SHARED
  // (which skips its wait) launches once every CTA here has seen S_ROUTE complete, and backfills the SMs
  // this kernel's finished CTAs leave idle instead of waiting for the whole grid to drain.
  int late_launch;
  const uint2* list_pack;    // [512][T_MAX]: {.x = tok | (slot << 16), .y = float_bits(w)}
  const int32_t* sel;        // [T][10] the experts of each token
  const float* selw;         // [T][10] their routing weights times the experts' output scales
  const float2* sela;        // [T][10] the experts' GEMM1 output scales
  const uint8_t* xq;         // [T][XQ_ROW]
  float* routed;             // out: deterministic FP32 routed slots [T * (split_parts ? NPART * 10 : 10)][HIDDEN]
  int T;
  int pairs;                 // a group per (token, choice, part) triple (T <= 16) instead of per expert chunk
  int split_parts;           // 1: each (expert, chunk) splits into its NPART parts (T <= 16); 0: whole experts
  int touch;                 // prefetch expert blockIdx.x's w13 before pdl_wait and stream wave-0 directly (T >= 128)
  const float* scales;       // the experts' activation scales: [1] their intermediate's
  Sync sy;
  Trace tr;
};
constexpr int X_NS = 3, X_SLOT = 46080, X_Q = 4;
constexpr int X_COMPUTE = 256, X_ISSUER = 256, X_PRODUCER = 320, X_THREADS = 352;
constexpr int X_OPC = 40 * 512, X_OPS = 40 * 256 + 256;        // a group's token operand: codes [40][2][16 rows][16 B], scales [40][16 rows][16 B]
constexpr int X_STG = EXP_N * XQ_ROW;                            // the group's tokens' quantized rows as copied
constexpr int X_B2 = 1024;                                       // a part's GEMM2 operand: [2 K columns][16 tokens][16 B], then [16 tokens][16 B] scales
constexpr int X_DYN = X_NS * X_SLOT + X_OPC + X_OPS + X_STG + NPART * X_B2 + 2048;
struct XGroup { int e, c, n, pa, pb; float2 alpha1; int tok[EXP_N]; int slot[EXP_N]; float sc[EXP_N]; };
template<class Count>
struct XSmem {
  uint64_t full[X_NS], empty[X_NS], d1bar[NPART], b2bar[NPART], d2bar, d2free, opbar, stgbar, job_ready[X_Q];
  uint32_t tmem;
  XGroup grp[X_Q];
  Count cnt_s[NE], pre_h[NE], rem_h[NE], pre_l[NE], rem_l[NE];
  int gsum_h[16], gsum_l[16];
};
__device__ __forceinline__ void compute_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__host__ __device__ constexpr int x_kg(int j) { return j < NFULL ? 10 : 14; }     // K-steps per GEMM1 chunk
__host__ __device__ constexpr int x_n1(int j) { return j < NFULL ? 4 : 3; }       // GEMM1 chunks
__host__ __device__ constexpr int x_tg(int j) { return j < NFULL ? 10 : 14; }     // row tiles per GEMM2 chunk
__host__ __device__ constexpr int x_n2(int j) { return j < NFULL ? 2 : 2; }       // GEMM2 chunks

// Each issuer owns a disjoint scale range for both products. An NVFP4 MMA reads four
// TMEM columns per operand. The two issuers alternate K steps in decode and output
// tiles in the down projection, independently of how many tokens an expert receives.
constexpr int X_SF_STEP = 2 * 4;
constexpr int X_SF_COLS = ((x_kg(NFULL) + 1) / 2) * X_SF_STEP;
constexpr int X_SF_BEGIN = 4 * EXP_N;
constexpr int X_D2_BEGIN = 512 - (HIDDEN / 128) * EXP_N;
constexpr int X_SFB2_BEGIN = X_SF_BEGIN + 2 * X_SF_COLS;
static_assert(x_kg(0) <= x_kg(NFULL) && x_tg(0) <= x_kg(NFULL) && x_tg(NFULL) <= x_kg(NFULL));
static_assert(X_SFB2_BEGIN + 4 * NPART <= X_D2_BEGIN);

// Prefill route slots can exceed 16 bits, so recover the token row from the full slot index.
template<bool Prefill>
__global__ void __launch_bounds__(X_THREADS, 1) k_expert(const __grid_constant__ ExpertP p) {
#if GDN_TARGET
  extern __shared__ __align__(1024) uint8_t dyn[];
  using Count = std::conditional_t<Prefill, uint32_t, uint16_t>;
  __shared__ XSmem<Count> sm;
  uint8_t* ring = dyn;
  uint8_t* opc = dyn + X_NS * X_SLOT;         // GEMM1's token operand: codes
  uint8_t* ops = opc + X_OPC;                 // and block scales
  uint8_t* stg = ops + X_OPS;                 // the tokens' rows as they arrive
  uint8_t* b2 = stg + X_STG;                  // GEMM2's operands, one per part
  uint8_t* zero = b2 + NPART * X_B2;          // a K column of zeros
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  trace_start(p.tr);
  if (!p.late_launch) pdl_launch();
  if (tid == 0) {
    for (int i = 0; i < X_NS; i++) { mbar_init(&sm.full[i], 1); mbar_init(&sm.empty[i], 2); }
    for (int i = 0; i < NPART; i++) { mbar_init(&sm.d1bar[i], 2); mbar_init(&sm.b2bar[i], 1); }
    for (int i = 0; i < X_Q; i++) mbar_init(&sm.job_ready[i], 1);
    mbar_init(&sm.d2bar, 2); mbar_init(&sm.d2free, 1); mbar_init(&sm.opbar, 1); mbar_init(&sm.stgbar, 1);
    fence_mbar_init();
  }
  if (warp == 8) tmem_alloc_keep(&sm.tmem, 512);
  for (int i = tid; i < 2048 / 4; i += X_THREADS) reinterpret_cast<uint32_t*>(zero)[i] = 0;
  fence_proxy_async_smem();
  // Skip pre-wait L2 prefetch of w13 (wave0_direct streams straight into SMEM at 7+ TB/s during
  // assemble(0) without evicting xq/list_pack/src.matrices or stealing HBM BW from k_route/k_snap).
  pdl_wait();   // routing is complete; __syncthreads() inside pdl_wait also publishes sm.tmem
  if (p.late_launch) pdl_launch();
  trace_wait(p.tr);
  probe(p.tr, 0);
  fence_after();
  const uint32_t tm = sm.tmem;
  const uint32_t SF = tm + X_SF_BEGIN, SFB2 = tm + X_SFB2_BEGIN, D2 = tm + X_D2_BEGIN;

  // the quantized rows of group in ring slot `slot`, from thread 0
  auto issue_rows = [&](int slot) {
    const XGroup& g = sm.grp[slot];
    mbar_expect_tx(&sm.stgbar, g.n * XQ_ROW);
    for (int i = 0; i < g.n; i++) bulk_g2s(stg + i * XQ_ROW, p.xq + (size_t)g.tok[i] * XQ_ROW, XQ_ROW, &sm.stgbar);
  };

  const bool wave0_direct = (!p.pairs && p.touch && (int)blockIdx.x < NE && p.cnt[blockIdx.x] > 0u);

  if (tid < X_COMPUTE) {
    auto assemble = [&](int gi) {
      const int n = sm.grp[gi & (X_Q - 1)].n;
      mbar_wait(&sm.stgbar, gi & 1);
      for (int i = tid; i < n * 120; i += X_COMPUTE) {
        const int r = i / 120, v = i - r * 120;
        if (v < 80) {
          *reinterpret_cast<uint4*>(opc + (v >> 1) * 512 + (v & 1) * 256 + r * 16) = *reinterpret_cast<const uint4*>(stg + r * XQ_ROW + v * 16);
        } else {
          const int k = v - 80;
          *reinterpret_cast<uint32_t*>(ops + k * 256 + r * 16) = *reinterpret_cast<const uint32_t*>(stg + r * XQ_ROW + HIDDEN / 2 + k * 4);
        }
      }
      fence_proxy_async_smem();
      compute_sync();
      if (tid == 0) mbar_arrive(&sm.opbar);
    };

    // When wave0_direct is true, fill grp[0], fire issue_rows(0), and immediately assemble(0) so
    // X_ISSUER begins wave-0 GEMM1 right away; the 512-expert prefix sum and e_split scan then run
    // completely hidden in the shadow of wave-0 GEMM1.
    if (wave0_direct) {
      if (warp == 0) {
        XGroup& g = sm.grp[0];
        const int ge = (int)blockIdx.x;
        const int gn = min(EXP_N, (int)p.cnt[ge]);
        if (lane == 0) {
          g.e = ge; g.c = 0; g.n = gn;
          g.pa = 0; g.pb = p.split_parts ? 0 : NPART - 1;
          g.alpha1 = p.alpha1[ge];
        }
        if (lane < EXP_N) {
          const bool v = lane < gn;
          const uint2 lp = v ? p.list_pack[(size_t)ge * T_MAX + lane] : make_uint2(0, 0);
          g.tok[lane] = (int)(lp.x & 0xFFFFu);
          g.slot[lane] = p.split_parts ? ((int)(lp.x >> 16) * NPART) : (int)(lp.x >> 16);
          g.sc[lane] = v ? __uint_as_float(lp.y) * p.alpha2[ge] : 0.f;
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(&sm.job_ready[0]);
          issue_rows(0);
        }
      }
      compute_sync();
      probe(p.tr, 1);
      assemble(0);
    }

    int total_h = 0, total_l = 0, total = 0;
    if (p.pairs) {
      total = NPART * p.T * TOPK;
    } else {
      // Load all 512 counts once into SMEM and build two-bucket LPT prefix sums:
      // Bucket 1 (rem_h) = heavy experts (cnt >= 6, drained first); Bucket 2 (rem_l) = light experts (cnt < 6, drained last).
      int exh[2], exl[2];
#pragma unroll
      for (int g = 0; g < 2; g++) {
        const int idx = tid + 256 * g;
        const int c = (int)p.cnt[idx];
        sm.cnt_s[idx] = (Count)c;
        const int nch = (c + EXP_N - 1) / EXP_N;
        const int skip0 = (p.touch && idx < (int)gridDim.x && nch > 0) ? 1 : 0;
        const int rem = (p.split_parts ? (NPART * nch) : nch) - skip0;
        const int hthr = max(2, (p.T * TOPK + NE - 1) / NE);
        const bool heavy = (c >= hthr);
        const int rh = heavy ? rem : 0;
        const int rl = heavy ? 0 : rem;
        sm.rem_h[idx] = (Count)rh;
        sm.rem_l[idx] = (Count)rl;
        int xh = rh, xl = rl;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int yh = __shfl_up_sync(0xffffffffu, xh, o);
          const int yl = __shfl_up_sync(0xffffffffu, xl, o);
          if (lane >= o) { xh += yh; xl += yl; }
        }
        exh[g] = xh - rh;
        exl[g] = xl - rl;
        if (lane == 31) { sm.gsum_h[warp + 8 * g] = xh; sm.gsum_l[warp + 8 * g] = xl; }
      }
      compute_sync();
#pragma unroll
      for (int g = 0; g < 16; g++) { total_h += sm.gsum_h[g]; total_l += sm.gsum_l[g]; }
#pragma unroll
      for (int g = 0; g < 2; g++) {
        int bh = 0, bl = 0;
#pragma unroll
        for (int k = 0; k < 16; k++) {
          if (k < warp + 8 * g) { bh += sm.gsum_h[k]; bl += sm.gsum_l[k]; }
        }
        sm.pre_h[tid + 256 * g] = (Count)(bh + exh[g]);
        sm.pre_l[tid + 256 * g] = (Count)(bl + exl[g]);
      }
      compute_sync();
      total = total_h + total_l;
    }

    // Warp 0 claims the next dynamic job into ring slot `gi & (X_Q - 1)` and signals job_ready[slot].
    auto claim_fill = [&](int gi) -> bool {
      const int slot = gi & (X_Q - 1);
      int m = 0;
      if (lane == 0) {
        if (p.pairs) m = (int)blockIdx.x + gi * (int)gridDim.x;
        else if (p.touch) m = (int)atomicAdd(p.next_job, 1u);
        else if (gi == 0) m = (int)blockIdx.x;
        else m = (int)gridDim.x + (int)atomicAdd(p.next_job, 1u);
      }
      m = __shfl_sync(0xffffffffu, m, 0);
      if (m >= total) {
        if (lane == 0) { sm.grp[slot].e = -1; mbar_arrive(&sm.job_ready[slot]); }
        return false;
      }
      XGroup& g = sm.grp[slot];
      if (p.pairs) {
        if (lane == 0) {
          const int pair = m / NPART, j = m - NPART * pair;
          g.e = p.sel[pair];
          g.c = 0; g.n = 1; g.pa = j; g.pb = j;
          g.alpha1 = p.sela[pair];
          g.tok[0] = pair / TOPK;
          g.slot[0] = m;
          g.sc[0] = p.selw[pair];
        }
      } else {
        int ge = 0, gc = 0, gn = 0, gpa = 0;
        if (lane == 0) {
          const bool in_h = m < total_h;
          const int target = in_h ? m : (m - total_h);
          const Count* pre_arr = in_h ? sm.pre_h : sm.pre_l;
          const Count* rem_arr = in_h ? sm.rem_h : sm.rem_l;
          int lo = 0, hi = NE - 1;
          while (lo < hi) { const int mid = (lo + hi) >> 1; if ((int)pre_arr[mid] + (int)rem_arr[mid] > target) hi = mid; else lo = mid + 1; }
          ge = lo;
          const int local_id = target - (int)pre_arr[lo] + ((p.touch && lo < (int)gridDim.x) ? 1 : 0);
          if (p.split_parts) {
            gc = local_id / NPART;
            gpa = local_id - NPART * gc;
          } else {
            gc = local_id;
            gpa = 0;
          }
          gn = min(EXP_N, (int)sm.cnt_s[lo] - EXP_N * gc);
          g.e = ge; g.c = gc; g.n = gn;
          g.pa = gpa; g.pb = p.split_parts ? gpa : NPART - 1;
          g.alpha1 = p.alpha1[ge];
        }
        ge = __shfl_sync(0xffffffffu, ge, 0);
        gc = __shfl_sync(0xffffffffu, gc, 0);
        gn = __shfl_sync(0xffffffffu, gn, 0);
        gpa = __shfl_sync(0xffffffffu, gpa, 0);
        if (lane < EXP_N) {
          const bool v = lane < gn;
          const uint2 lp = v ? p.list_pack[(size_t)ge * (Prefill ? p.T : T_MAX) + gc * EXP_N + lane] : make_uint2(0, 0);
          if constexpr (Prefill) {
            g.tok[lane] = int(lp.x / TOPK);
            g.slot[lane] = int(lp.x);
            g.sc[lane] = p.alpha2[ge];
          } else {
            g.tok[lane] = int(lp.x & 0xFFFFu);
            g.slot[lane] = p.split_parts ? (int(lp.x >> 16) * NPART + gpa) : int(lp.x >> 16);
            g.sc[lane] = v ? __uint_as_float(lp.y) * p.alpha2[ge] : 0.f;
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.job_ready[slot]);
      return true;
    };

    if (!wave0_direct) {
      if (warp == 0) {
        if (claim_fill(0) && lane == 0) issue_rows(0);
      }
      compute_sync();
      probe(p.tr, 1);
    }

    if (sm.grp[0].e >= 0) {
      const int q = warp & 3, grp8 = warp >> 2;
      const uint32_t lane_base = (uint32_t)q << 21;
      uint32_t pc_mask = 0u;
      if (!wave0_direct) assemble(0);
      if (warp == 0) claim_fill(1);
      compute_sync();
#pragma unroll 1
      for (int gi = 0; ; gi++) {
        const int slot = gi & (X_Q - 1), nslot = (gi + 1) & (X_Q - 1);
        const XGroup& gr = sm.grp[slot];
        if (gr.e < 0) break;
        const int n = gr.n;
        const bool has_next = sm.grp[nslot].e >= 0;
        const float alpha1 = lane < 16 ? gr.alpha1.x : gr.alpha1.y;
        const float a2 = p.scales[1];
        if (tid == 0 && has_next) issue_rows(nslot);   // the staging rows are free again
#pragma unroll 1
        for (int j = gr.pa; j <= gr.pb; j++) {
          // ---- epilogue 1: lanes 0..15 of a quadrant hold gate rows, 16..31 the matching up rows; a quadrant is 16
          // channels, and the tail part's quadrants past its TAIL_Q of them hold no channel (zero codes and scales)
          mbar_wait(&sm.d1bar[j], (pc_mask >> j) & 1u);
          pc_mask ^= 1u << j;
          fence_after();
          if (gi == 0 && j == gr.pa) probe(p.tr, 2);
          uint8_t* bj = b2 + j * X_B2;
          if (grp8 * 8 < n) {
            uint32_t u[8], u2[8];
            tmem_ld8u(tm + ((j & 1) * 2) * 16 + grp8 * 8 + lane_base, u);
            if constexpr (!Prefill) tmem_ld8u(tm + ((j & 1) * 2 + 1) * 16 + grp8 * 8 + lane_base, u2);
            tmem_wait_ld();
            const bool gvalid = q < (j < NFULL ? 4 : TAIL_Q);
            const int nv = min(8, n - grp8 * 8);
            for (int i = 0; i < nv; i++) {
              const float dot = Prefill ? __uint_as_float(u[i])
                                        : __uint_as_float(u[i]) + __uint_as_float(u2[i]);
              const float x = Prefill ? dot : dot * alpha1;
              const float up = __shfl_xor_sync(0xffffffffu, x, 16);
              const float h = Prefill ? swiglu::product(x, up, gr.alpha1.x) : siluf_(x) * up;
              float a = fabsf(h);
#pragma unroll
              for (int o = 8; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
              const float block = Prefill ? swiglu::block_scale(a, gr.alpha1.y) : a * (1.0f / (6.0f * a2));
              const uint32_t sbv = gvalid ? e4m3_byte(fminf(block, 448.0f)) : 0u;
              const float scale = e4m3_float((uint8_t)sbv);
              const float inv = q_inv_fast(fmaxf(scale, 1e-20f) * a2);
              const float h_odd = __shfl_xor_sync(0xffffffffu, h, 1);
              if (lane < 16 && (lane & 1) == 0) {
                const uint32_t code = Prefill
                    ? e2m1x2(swiglu::normalize(h, scale, gr.alpha1.y),
                             swiglu::normalize(h_odd, scale, gr.alpha1.y))
                    : (gvalid ? q_code2_fast(h, h_odd, inv) : 0u);
                bj[((q >> 1) * EXP_N + grp8 * 8 + i) * 16 + (q & 1) * 8 + (lane >> 1)] = (uint8_t)code;
              }
              if (lane == 0) bj[512 + (grp8 * 8 + i) * 16 + q] = (uint8_t)sbv;
            }
          }
          fence_proxy_async_smem();
          compute_sync();
          if (warp < 4) {   // the operand's block scales: lane = token, one column
            tmem_st1u(SFB2 + 4 * j + lane_base, *reinterpret_cast<const uint32_t*>(bj + 512 + (lane & 15) * 16));
            tmem_wait_st();
          }
          compute_sync();
          if (gi == 0 && j == gr.pa) probe(p.tr, 3);
          if (tid == 0) mbar_arrive(&sm.b2bar[j]);
        }
        // the next group's operand: this group's GEMM1s are complete; also claim gi+2 into free slot (gi+2)&3
        if (has_next) {
          assemble(gi + 1);
          if (warp == 0) claim_fill(gi + 2);
        }
        // ---- epilogue 2: up to 8 tokens the two warps of a quadrant take alternate row tiles, else 8 tokens each
        mbar_wait(&sm.d2bar, gi & 1);
        fence_after();
        if (gi < 4) probe(p.tr, 4 + 2 * gi);
        {
          const bool split = n <= 8;
          const int r0 = split ? 0 : grp8 * 8;
          const int nv = min(8, n - r0);
          for (int tile = split ? grp8 : 0; tile < 20; tile += split ? 2 : 1) {
            uint32_t u[8];
            tmem_ld8u(D2 + tile * EXP_N + r0 + lane_base, u);
            tmem_wait_ld();
            const int rowi = tile * 128 + q * 32 + lane;
            for (int i = 0; i < nv; i++)
              p.routed[(size_t)gr.slot[r0 + i] * HIDDEN + rowi] = __uint_as_float(u[i]) * gr.sc[r0 + i];
          }
        }
        if (gi < 4) probe(p.tr, 5 + 2 * gi);
        compute_sync();
        if (tid == 0) mbar_arrive(&sm.d2free);
      }
    }
  } else if (tid == X_PRODUCER) {
    // ---- the weights of every stage, in order, each into the next ring slot as soon as it is free
    // Evict-first keeps single-use streaming expert weights (up to 353 MB) from thrashing L2.
    const uint64_t pol = policy_evict_first();
    uint32_t C = 0;
    auto put = [&](int e, int j, int first, int count, bool gate) {
      const int steps = gate ? HIDDEN / 64 : HIDDEN / 128;
      const uint32_t vb = PB(j) - 512;
      const size_t part = size_t(e) * (NFULL * 4096 + (TAIL ? 2048 : 0)) + j * 4096;
      const auto values = (gate ? p.w13 : p.w2) + part * steps + first * vb;
      const auto scales = (gate ? p.sf13 : p.sf2) + ((size_t(e) * NPART + j) * steps + first) * 512;
      const int slot = C % X_NS;
      if (C >= X_NS) mbar_wait(&sm.empty[slot], ((C / X_NS) - 1) & 1);
      auto dst = ring + slot * X_SLOT;
      mbar_expect_tx(&sm.full[slot], count * PB(j));
      bulk_g2s_hint(dst, values, count * vb, &sm.full[slot], pol);
      bulk_g2s_hint(dst + count * vb, scales, count * 512, &sm.full[slot], pol);
      C++;
    };
    auto stream_job = [&](int e, int pa, int pb) {
#pragma unroll 1
      for (int j = pa; j <= pb; j++)
#pragma unroll 1
        for (int cs = 0; cs < x_n1(j); cs++) {
          const int first = cs * x_kg(j), nk = min(x_kg(j), 40 - first);
          put(e, j, first, nk, true);
        }
#pragma unroll 1
      for (int j = pa; j <= pb; j++)
#pragma unroll 1
        for (int cs = 0; cs < x_n2(j); cs++) {
          const int first = cs * x_tg(j), nt = min(x_tg(j), 20 - first);
          put(e, j, first, nt, false);
        }
    };
    if (p.pairs) {
      const int total = NPART * p.T * TOPK;
#pragma unroll 1
      for (int m = (int)blockIdx.x; m < total; m += (int)gridDim.x) {
        const int pair = m / NPART, j = m - NPART * pair;
        stream_job(p.sel[pair], j, j);
      }
    } else {
#pragma unroll 1
      for (int gi = 0; ; gi++) {
        int e, pa, pb;
        if (gi == 0 && wave0_direct) {
          e = (int)blockIdx.x; pa = 0; pb = p.split_parts ? 0 : NPART - 1;
        } else {
          const int slot = gi & (X_Q - 1);
          mbar_wait(&sm.job_ready[slot], (gi / X_Q) & 1);
          e = sm.grp[slot].e;
          if (e < 0) break;
          pa = sm.grp[slot].pa; pb = sm.grp[slot].pb;
        }
        stream_job(e, pa, pb);
      }
    }
  } else if (tid == X_ISSUER || tid == X_ISSUER + 32) {
    // ---- tensor-core work: this issuer's half of every slot, in the producer's order
    const int me = (tid - X_ISSUER) >> 5;
    const uint32_t id1 = idesc_nvf4(128, EXP_N);
    const uint32_t sfa = SF + me * X_SF_COLS;
    uint32_t G = 0, pc_mask = 0u;
#pragma unroll 1
    for (int gi = 0; ; gi++) {
      const int slot = gi & (X_Q - 1);
      mbar_wait(&sm.job_ready[slot], (gi / X_Q) & 1);
      if (sm.grp[slot].e < 0) break;
      const int pa = sm.grp[slot].pa, pb = sm.grp[slot].pb;
      mbar_wait(&sm.opbar, gi & 1);   // the group's token operand is assembled
      fence_after();
#pragma unroll 1
      for (int j = pa; j <= pb; j++) {
        const int n1 = x_n1(j), kg = x_kg(j);
        const uint32_t vb = PB(j) - 512, rg = j < NFULL ? 16 : 8;
        // Decode splits a part's K steps over both issuers into two partial accumulators. Prefill keeps one
        // accumulator per part, summed in K order, and gives whole parts to the issuers in turn instead.
        const uint32_t d1 = tm + ((j & 1) * 2 + (Prefill ? 0 : me)) * 16;
        // part 2 (there is one when NPART is 3) reuses part 0's accumulators: epilogue 1 has read them
        if (j == 2 && pa == 0) { mbar_wait(&sm.b2bar[0], pc_mask & 1u); fence_after(); }
#pragma unroll 1
        for (int ms = 0; ms < n1; ms++, G++) {
          const int rslot = G % X_NS;
          mbar_wait(&sm.full[rslot], (G / X_NS) & 1);
          const uint32_t st = smem_u32(ring + rslot * X_SLOT);
          const int first = ms * kg, nk = min(kg, 40 - first);
          // Prefill accumulates each part in K order on the issuer of the part's parity, so the two issuers
          // run the products of adjacent parts at once. The other issuer still releases the ring slot.
          if constexpr (Prefill) {
            if ((j & 1) != me) {
              mma_commit(&sm.empty[rslot]);
              continue;
            }
          }
          const int kk0 = Prefill ? 0 : (first ^ me) & 1, k0 = first + kk0;
          uint32_t alo = dlo(st + kk0 * vb, rg * 128), slo = (st + nk * vb + kk0 * 512) >> 4;
          uint32_t blo = dlo(smem_u32(opc) + k0 * 512, EXP_N * 16), tlo = (smem_u32(ops) + k0 * 256) >> 4;
          uint32_t sf = sfa, accum = k0 >= (Prefill ? 1 : 2);
          constexpr int stride = Prefill ? 1 : 2;
          for (int kk = kk0; kk < nk; kk += stride) {
            tmem_cp_lo(sf, slo);
            tmem_cp_lo(sf + 4, tlo);
            mma_nvf4_lo(d1, alo, blo, id1, sf, sf + 4, accum);
            alo += stride * (vb >> 4);
            slo += stride * (512 >> 4);
            blo += stride * 32;
            tlo += stride * 16;
            // Prefill issues every K step of a part on one thread. Reuse its scale columns in
            // issue order, even while the other issuer is working on another part.
            sf += X_SF_STEP;
            if constexpr (Prefill) {
              if (sf == sfa + X_SF_COLS) sf = sfa;
            }
            accum = 1;
          }
          mma_commit(&sm.empty[rslot]);
        }
        mma_commit(&sm.d1bar[j]);
      }
#pragma unroll 1
      for (int j = pa; j <= pb; j++) {
        mbar_wait(&sm.b2bar[j], (pc_mask >> j) & 1u);   // epilogue 1 wrote the part's operand
        pc_mask ^= 1u << j;
        if (j == pa && gi > 0) mbar_wait(&sm.d2free, (gi - 1) & 1);   // and epilogue 2 has read the previous group
        fence_after();
        const int n2 = x_n2(j), tg = x_tg(j);
        const uint32_t vb = PB(j) - 512;
#pragma unroll 1
        for (int ms = 0; ms < n2; ms++, G++) {
          const int rslot = G % X_NS;
          mbar_wait(&sm.full[rslot], (G / X_NS) & 1);
          const uint32_t st = smem_u32(ring + rslot * X_SLOT);
          const int first = ms * tg, nt = min(tg, 20 - first);
          const int tt0 = (first ^ me) & 1;
          const uint32_t a00 = st + tt0 * vb;
          // the tail part's second K column is the zero column: its leading byte offset shrinks as its start advances
          uint32_t alo = dlo(a00, j < NFULL ? 2048 : smem_u32(zero) - a00), slo = (st + nt * vb + tt0 * 512) >> 4;
          const uint32_t ainc = j < NFULL ? (vb >> 3) : (vb >> 3) - ((vb >> 3) << 16);
          uint32_t sf = sfa, d2 = D2 + (first + tt0) * EXP_N;
          const uint32_t blo2 = dlo(smem_u32(b2 + j * X_B2), EXP_N * 16), sfb2 = SFB2 + 4 * j, accum = j != pa;
          for (int tt = tt0; tt < nt; tt += 2) {
            tmem_cp_lo(sf, slo);
            mma_nvf4_lo(d2, alo, blo2, id1, sf, sfb2, accum);
            alo += ainc; slo += 512 >> 3; sf += X_SF_STEP; d2 += 2 * EXP_N;
          }
          mma_commit(&sm.empty[rslot]);
        }
      }
      mma_commit(&sm.d2bar);
    }
  }
  __syncthreads();
  probe(p.tr, 14);
  stage_done(p.sy);
  if (warp == 8) tmem_dealloc(tm, 512);
  trace_end(p.tr);
#endif
}

}  // namespace gdn
