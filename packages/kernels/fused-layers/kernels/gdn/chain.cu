// SPDX-License-Identifier: Apache-2.0
//
// One gated delta + routed experts layer on one rank of a tensor split (`weights.cuh`'s rank shape) as a chain of small kernels
// linked by programmatic dependent launch: each kernel stages its weights before it waits for its
// predecessor. The module's entry (`hlse_launch`) launches the chain on the stream it is given;
// its call structure is `gdn_layer.h`'s, the packed weights `weights.cuh`'s.
#include "common.cuh"
#include "gdn_layer.h"
#include <hlse_device.h>
#include "hlse_plan.h"
#include <cstdio>
#include <cstring>

namespace gdn {

// =============================================================================================
// Combine + RMS norm: h = bf16(hidden + block_output * 2 sigmoid(inj / 4)), x = bf16(h * rms * (1 + w)).
// One CTA handles whole (token, stream) rows, so the sum of squares stays inside the CTA.
// x goes out in the tensor cores' operand layout [window][K / 8][NW tokens][8 elements].
// =============================================================================================
struct CombineP {
  const uint16_t* hid;     // [T][4][2560]
  const uint16_t* bo;      // [T][2560]
  const uint16_t* inj;     // element (t, s) at inj[t * inj_stride + s]
  const float* normw;      // [4][2560], 1 + weight
  uint16_t* hout;          // [T][4][2560]
  uint8_t* xop;            // [window][1280][NW][16 B]
  Zero z[2];               // accumulator slices of later kernels to clear
  uint8_t* zero;           // a plain byte range to clear, or null
  uint64_t zero_bytes;
  int T, NW, inj_stride;
  Sync sy;
  Trace tr;
};
constexpr int COMBINE_THREADS = 320;

// Templated on G (consecutive tokens of the same stream processed per CTA):
// - G=1 (T<=64): direct write, 0 dynamic SMEM, ~63 regs/thr, 2 CTAs/SM -> up to 256 CTAs at T=64.
// - G=4 (T>=128): load normw[s] once, stage PACK8(x) into bank-conflict-free SMEM [4][322],
//   and flush p.xop in coalesced 64B stores at 2 CTAs/SM (20 warps/SM -> 2x HBM occupancy).
// - First: the call's first kernel, launched without programmatic dependence (`Runner::go`): everything before it on
//   the stream is complete when it starts, so it has no dependency wait and loads its first token pair at once.
template <int G, bool First>
__global__ void __launch_bounds__(COMBINE_THREADS, 2) k_combine(const __grid_constant__ CombineP p) {
#if GDN_TARGET
  HLSE_PDL_CONSTANT(p, normw);  // a weight, read before the wait
  extern __shared__ __align__(128) uint4 xbuf[];
  __shared__ float wsum[COMBINE_THREADS / 32][2];
  const int v = threadIdx.x, lane = v & 31, warp = v >> 5;
  constexpr int STRIDE = (G == 4) ? 322 : 321;
  trace_start(p.tr);
  pdl_launch();

  const int ntok_grp = (p.T + G - 1) / G;
  const int ngroups = ntok_grp * HC;
  const int u0 = blockIdx.x;
  float4 n0{}, n1{};
  uint4 hv0{}, bv0{}, hv1{}, bv1{};
  float gain0 = 0.f, gain1 = 0.f;
  if (u0 < ngroups) {
    const int s0 = u0 & 3;
    // Immutable weights: always safe to load before pdl_wait.
    n0 = *reinterpret_cast<const float4*>(p.normw + s0 * HIDDEN + v * 8);
    n1 = *reinterpret_cast<const float4*>(p.normw + s0 * HIDDEN + v * 8 + 4);
    if constexpr (First) {
      // Call's first kernel (no programmatic predecessor): pre-load first token pair before no-op wait.
      const int t0 = (u0 >> 2) * G;
      if (t0 < p.T) {
        hv0 = *reinterpret_cast<const uint4*>(p.hid + (size_t)(t0 * HC + s0) * HIDDEN + v * 8);
        bv0 = *reinterpret_cast<const uint4*>(p.bo + (size_t)t0 * HIDDEN + v * 8);
        gain0 = 2.0f * sigmoidf_(bf2f(p.inj[(size_t)t0 * p.inj_stride + s0]) * 0.25f);
      }
      if constexpr (G >= 2) {
        if (t0 + 1 < p.T) {
          hv1 = *reinterpret_cast<const uint4*>(p.hid + (size_t)((t0 + 1) * HC + s0) * HIDDEN + v * 8);
          bv1 = *reinterpret_cast<const uint4*>(p.bo + (size_t)(t0 + 1) * HIDDEN + v * 8);
          gain1 = 2.0f * sigmoidf_(bf2f(p.inj[(size_t)(t0 + 1) * p.inj_stride + s0]) * 0.25f);
        }
      }
    }
  }

  pdl_wait<!First>();
  trace_wait(p.tr);
  if (p.zero) {
    const uint64_t nvec = (p.zero_bytes + 15) / 16;
    const uint64_t a = blockIdx.x * nvec / gridDim.x, b = (blockIdx.x + 1) * nvec / gridDim.x;
    for (uint64_t o = a + v; o < b; o += COMBINE_THREADS) *reinterpret_cast<uint4*>(p.zero + o * 16) = make_uint4(0, 0, 0, 0);
  }
  zero_slice(p.z[0]); zero_slice(p.z[1]);

#pragma unroll 1
  for (int u = u0; u < ngroups; u += gridDim.x) {
    const int s = u & 3, t0 = (u >> 2) * G;
    if (u != u0) {
      n0 = *reinterpret_cast<const float4*>(p.normw + s * HIDDEN + v * 8);
      n1 = *reinterpret_cast<const float4*>(p.normw + s * HIDDEN + v * 8 + 4);
    }
    const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    if constexpr (G == 1) {
      const bool pre = First && u == u0;
      if (!pre) {
        hv0 = *reinterpret_cast<const uint4*>(p.hid + (size_t)(t0 * HC + s) * HIDDEN + v * 8);
        bv0 = *reinterpret_cast<const uint4*>(p.bo + (size_t)t0 * HIDDEN + v * 8);
        gain0 = 2.0f * sigmoidf_(bf2f(p.inj[(size_t)t0 * p.inj_stride + s]) * 0.25f);
      }
      probe(p.tr, 0);
      float h[8], b[8], ss = 0.f;
      UNPACK8(hv0, h); UNPACK8(bv0, b);
#pragma unroll
      for (int j = 0; j < 8; j++) { h[j] = bfr(h[j] + b[j] * gain0); ss += h[j] * h[j]; }
      *reinterpret_cast<uint4*>(p.hout + (size_t)(t0 * HC + s) * HIDDEN + v * 8) = PACK8(h);
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) wsum[warp][0] = ss;
      probe(p.tr, 1);
      __syncthreads();
      probe(p.tr, 2);
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < COMBINE_THREADS / 32; k++) tot += wsum[k][0];
      const float rms = rsqrtf(tot * (1.0f / HIDDEN) + RMS_EPS);
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; j++) x[j] = (h[j] * rms) * nw[j];
      const int w = t0 / p.NW, nn = t0 - w * p.NW;
      *reinterpret_cast<uint4*>(p.xop + (((size_t)w * (HC * HIDDEN / 8) + s * (HIDDEN / 8) + v) * p.NW + nn) * 16) = PACK8(x);
      probe(p.tr, 3);
      if (u + (int)gridDim.x < ngroups) __syncthreads();
    } else {
#pragma unroll 1
      for (int k0 = 0; k0 < G; k0 += 2) {
        const bool pre = First && u == u0 && k0 == 0;
        const int ta = t0 + k0, tb = t0 + k0 + 1;
        uint4 ha, ba, hb, bb;
        float ga = 0.f, gb = 0.f;
        if (pre) {
          ha = hv0; ba = bv0; ga = gain0;
          hb = hv1; bb = bv1; gb = gain1;
        } else {
          if (ta < p.T) {
            ha = *reinterpret_cast<const uint4*>(p.hid + (size_t)(ta * HC + s) * HIDDEN + v * 8);
            ba = *reinterpret_cast<const uint4*>(p.bo + (size_t)ta * HIDDEN + v * 8);
            ga = 2.0f * sigmoidf_(bf2f(p.inj[(size_t)ta * p.inj_stride + s]) * 0.25f);
          }
          if (tb < p.T) {
            hb = *reinterpret_cast<const uint4*>(p.hid + (size_t)(tb * HC + s) * HIDDEN + v * 8);
            bb = *reinterpret_cast<const uint4*>(p.bo + (size_t)tb * HIDDEN + v * 8);
            gb = 2.0f * sigmoidf_(bf2f(p.inj[(size_t)tb * p.inj_stride + s]) * 0.25f);
          }
        }
        if (k0 == 0) probe(p.tr, 0);
        uint4 ph0{}, ph1{};
        float ss0 = 0.f, ss1 = 0.f;
        if (ta < p.T) {
          float h0[8], b0[8];
          UNPACK8(ha, h0); UNPACK8(ba, b0);
#pragma unroll
          for (int j = 0; j < 8; j++) { h0[j] = bfr(h0[j] + b0[j] * ga); ss0 += h0[j] * h0[j]; }
          ph0 = PACK8(h0);
          *reinterpret_cast<uint4*>(p.hout + (size_t)(ta * HC + s) * HIDDEN + v * 8) = ph0;
        }
        if (tb < p.T) {
          float h1[8], b1[8];
          UNPACK8(hb, h1); UNPACK8(bb, b1);
#pragma unroll
          for (int j = 0; j < 8; j++) { h1[j] = bfr(h1[j] + b1[j] * gb); ss1 += h1[j] * h1[j]; }
          ph1 = PACK8(h1);
          *reinterpret_cast<uint4*>(p.hout + (size_t)(tb * HC + s) * HIDDEN + v * 8) = ph1;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
          ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
          ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
        }
        if (lane == 0) { wsum[warp][0] = ss0; wsum[warp][1] = ss1; }
        if (k0 == 0) probe(p.tr, 1);
        __syncthreads();
        if (k0 == 0) probe(p.tr, 2);
        float tot0 = 0.f, tot1 = 0.f;
#pragma unroll
        for (int k = 0; k < COMBINE_THREADS / 32; k++) { tot0 += wsum[k][0]; tot1 += wsum[k][1]; }
        if (ta < p.T) {
          const float rms = rsqrtf(tot0 * (1.0f / HIDDEN) + RMS_EPS);
          float h0[8], x[8];
          UNPACK8(ph0, h0);
#pragma unroll
          for (int j = 0; j < 8; j++) x[j] = (h0[j] * rms) * nw[j];
          xbuf[k0 * STRIDE + v] = PACK8(x);
        }
        if (tb < p.T) {
          const float rms = rsqrtf(tot1 * (1.0f / HIDDEN) + RMS_EPS);
          float h1[8], x[8];
          UNPACK8(ph1, h1);
#pragma unroll
          for (int j = 0; j < 8; j++) x[j] = (h1[j] * rms) * nw[j];
          xbuf[(k0 + 1) * STRIDE + v] = PACK8(x);
        }
        __syncthreads();
      }
      // Coalesced transposed flush: G consecutive threads write G consecutive token slots (64B or 128B line).
      const int kv = v & (G - 1), dv = v / G, v_step = COMBINE_THREADS / G;
      const int w = t0 / p.NW, nn0 = t0 - w * p.NW;
      if (t0 + kv < p.T) {
        const size_t base_col = (size_t)w * (HC * HIDDEN / 8) + s * (HIDDEN / 8);
#pragma unroll
        for (int pass = 0; pass < G; pass++) {
          const int v_out = pass * v_step + dv;
          *reinterpret_cast<uint4*>(p.xop + ((base_col + v_out) * p.NW + nn0 + kv) * 16) = xbuf[kv * STRIDE + v_out];
        }
      }
      probe(p.tr, 3);
      if (u + (int)gridDim.x < ngroups) __syncthreads();
    }
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

// =============================================================================================
// Split-K GEMM into token-major fp32 accumulators.
//   D[rows, tokens] = W[rows, K] x X[tokens, K]^T, W in 128-row tiles (the tensor cores' A operand),
//   X in the operand layout (B operand). A unit is (tile group, token window, K range); when a
//   cell splits K across multiple CTAs, each CTA writes its partial slice into `part_buf` and
//   `k_gemm_reduce` sums the slices in fixed part order for bit-exact determinism.
// =============================================================================================
struct GemmP {
  const uint8_t* A;        // [group][KS][a_step]: per K-step the group's tiles, each [2 columns][row groups][8 rows][8]
  const uint8_t* B;        // [window][kb_total][NW][16 B]
  float* acc;              // acc[token * acc_stride + row]
  float* part_buf;         // split-K partials: [cta][tok][TG * 128]
  uint32_t a_step;         // bytes per K-step of a full group
  uint32_t a_step_last;    // of the last group
  const float* tokscale;   // optional: the sums of token t are multiplied by tokscale[t]
  Zero z;                  // accumulator slice of a later kernel to clear
  uint8_t* zero;           // a plain byte range to clear, or null
  uint32_t zero_bytes;
  int acc_stride;
  int T, NW, nwin;
  int ngroup, TG, KS, rows, kb_total, sps, tmem_cols;
  int touch;               // bring the weights beyond the staged chunks into L2 before the wait
  int skip_pdl_wait;       // 1: predecessor (k_expert) already waited for our inputs before pdl_launch
  Sync sy;
  Trace tr;
};
constexpr int G_NSLOT = 3;
constexpr int G_PAD = 2048;   // a partial tile's MMA reads 16 row groups whatever it holds
constexpr int G_THREADS = 256;

__device__ __forceinline__ int tile_rows(int rows, int tile) { return min(128, rows - 128 * tile); }

__global__ void __launch_bounds__(G_THREADS, 1) k_gemm(const __grid_constant__ GemmP p) {
#if GDN_TARGET
  HLSE_PDL_CONSTANT(p, A);  // a weight, read before the wait
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm);
  uint64_t* empty = full + G_NSLOT;
  uint64_t* done = empty + G_NSLOT;
  uint32_t* tmaddr = reinterpret_cast<uint32_t*>(sm + 64);
  uint8_t* ring = sm + 128;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  trace_start(p.tr);
  pdl_launch();
  // this CTA's unit
  const int nsm = gridDim.x, ncell = p.ngroup * p.nwin;
  int cell, part, parts;
  {
    const int base = nsm / ncell, extra = nsm % ncell, c = blockIdx.x;
    if (c < extra * (base + 1)) { cell = c / (base + 1); part = c % (base + 1); parts = base + 1; }
    else { const int c2 = c - extra * (base + 1); cell = extra + c2 / base; part = c2 % base; parts = base; }
  }
  const int g = cell / p.nwin, w = cell % p.nwin;
  const int k0 = p.KS * part / parts, k1 = p.KS * (part + 1) / parts, nk = k1 - k0;
  const int ntile = (p.rows + 127) / 128;
  const int tile0 = g * p.TG, tgc = min(p.TG, ntile - tile0);
  const uint32_t a_step = (g == p.ngroup - 1) ? p.a_step_last : p.a_step;
  const uint32_t b_step = p.NW * 32, step = a_step + b_step;
  const int sps = p.sps;
  const uint32_t slot_bytes = sps * step + G_PAD;
  const int nchunk = (nk + sps - 1) / sps;
  const uint8_t* Asrc = p.A + (size_t)g * p.KS * p.a_step + (size_t)k0 * a_step;
  const uint8_t* Bsrc = p.B + ((size_t)w * p.kb_total + 2 * k0) * p.NW * 16;

  if (threadIdx.x == 0) {
    for (int i = 0; i < G_NSLOT; i++) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(done, 1);
    fence_mbar_init();
    // Weights never depend on the previous kernel: stage initial chunks (evict-first so single-use
    // BF16 weights do not displace hot activations/states in L2) and prefetch the rest into L2.
    const uint64_t wpol = policy_evict_first();
    for (int ci = 0; ci < min(nchunk, G_NSLOT); ci++) {
      const int n = min(sps, nk - ci * sps);
      mbar_expect_tx(&full[ci], n * step);
      bulk_g2s_hint(ring + ci * slot_bytes, Asrc + (size_t)ci * sps * a_step, n * a_step, &full[ci], wpol);
    }
    if (p.touch) {
      const uint32_t staged = (uint32_t)min(nk, G_NSLOT * sps) * a_step, total = (uint32_t)nk * a_step;
      if (total > staged) bulk_prefetch_l2(Asrc + staged, total - staged);
    }
  }
  probe(p.tr, 0);
  if (warp == 0) tmem_alloc_keep(tmaddr, p.tmem_cols);
  probe(p.tr, 1);
  if (p.skip_pdl_wait) {
    if (threadIdx.x < 32) asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    __syncthreads();
  } else {
    pdl_wait();
  }
  trace_wait(p.tr);

  // Warps 2-7 clear scratch slices while warp 1 streams TMA chunks and warp 0 issues MMAs.
  if (warp >= 2) {
    const uint32_t worker = threadIdx.x - 64, workers = blockDim.x - 64;
    zero_slice(p.z, (int)worker, (int)workers);
    if (p.zero) for (uint32_t o = worker * 16; o < p.zero_bytes; o += workers * 16) *reinterpret_cast<uint4*>(p.zero + o) = make_uint4(0, 0, 0, 0);
  }
  if (threadIdx.x == 32) {
    const uint64_t wpol = policy_evict_first();
    for (int ci = 0; ci < min(nchunk, G_NSLOT); ci++) {
      const int n = min(sps, nk - ci * sps);
      bulk_g2s(ring + ci * slot_bytes + sps * a_step, Bsrc + (size_t)ci * sps * b_step, n * b_step, &full[ci]);
    }
    for (int nx = G_NSLOT; nx < nchunk; nx++) {
      const int ps = nx % G_NSLOT;
      mbar_wait(&empty[ps], ((nx / G_NSLOT) - 1) & 1);
      uint8_t* pl = ring + ps * slot_bytes;
      const int n2 = min(sps, nk - nx * sps);
      mbar_expect_tx(&full[ps], n2 * step);
      bulk_g2s_hint(pl, Asrc + (size_t)nx * sps * a_step, n2 * a_step, &full[ps], wpol);
      bulk_g2s(pl + sps * a_step, Bsrc + (size_t)nx * sps * b_step, n2 * b_step, &full[ps]);
    }
  }
  if (threadIdx.x == 0) {
    fence_after();
    const uint32_t tm0 = *tmaddr;
    const uint32_t idesc = idesc_bf16(128, p.NW);
    // per tile of the group: offset in a K-step and leading byte offset (its row groups x 128 B)
    uint32_t t_off[4], t_lbo[4];
    {
      uint32_t aoff = 0;
      for (int ti = 0; ti < 4; ti++) {
        const int rg = ti < tgc ? (tile_rows(p.rows, tile0 + ti) + 7) / 8 : 0;
        t_off[ti] = aoff; t_lbo[ti] = rg * 128; aoff += rg * 256;
      }
    }
    const uint32_t a_inc = a_step >> 4, b_inc = b_step >> 4;
    uint32_t accum = 0;
    for (int ci = 0; ci < nchunk; ci++) {
      const int s = ci % G_NSLOT;
      mbar_wait(&full[s], (ci / G_NSLOT) & 1);
      if (ci == 0) probe(p.tr, 3);
      uint8_t* sl = ring + s * slot_bytes;
      const int n = min(sps, nk - ci * sps);
      uint32_t blo = dlo(smem_u32(sl + sps * a_step), p.NW * 16);
      if (tgc == 1) {
        uint32_t alo = dlo(smem_u32(sl), t_lbo[0]);
        for (int i = 0; i < n; i++) { mma_bf16_lo(tm0, alo, blo, idesc, accum); alo += a_inc; blo += b_inc; accum = 1; }
      } else {
        uint32_t alo[4];
#pragma unroll
        for (int ti = 0; ti < 4; ti++) alo[ti] = dlo(smem_u32(sl + t_off[ti]), t_lbo[ti]);
        for (int i = 0; i < n; i++) {
#pragma unroll
          for (int ti = 0; ti < 4; ti++) if (ti < tgc) { mma_bf16_lo(tm0 + ti * p.NW, alo[ti], blo, idesc, accum); alo[ti] += a_inc; }
          blo += b_inc; accum = 1;
        }
      }
      mma_commit(&empty[s]);
    }
    mma_commit(done);
    probe(p.tr, 4);
    mbar_wait(done, 0);
    probe(p.tr, 5);
  }
  __syncthreads();   // the other threads block here until the accumulators are complete
  fence_after();
  const uint32_t tm = *tmaddr;

  // epilogue: thread = row of the tile; two warps per TMEM quadrant take alternate (tile, 8-token) items;
  // one accumulator line per warp instruction
  const int q = warp & 3, half = warp >> 2;
  const int r = q * 32 + lane;
  const int tok0 = w * p.NW, ntok = min(p.NW, p.T - tok0);
  const int ngrp = (ntok + 7) / 8;
  const int row_stride = p.TG * 128;
  const size_t cta_stride = (size_t)p.NW * row_stride;
  for (int it = half; it < tgc * ngrp; it += 2) {
    const int ti = it / ngrp, c = (it - ti * ngrp) * 8;
    const int tile = tile0 + ti;
    const bool rowok = r < tile_rows(p.rows, tile);
    uint32_t u[8];
    tmem_ld8u(tm + ti * p.NW + c + ((uint32_t)q << 21), u);
    tmem_wait_ld();
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; j++) f[j] = __uint_as_float(u[j]);
    const int nv = min(8, ntok - c);
    if ((int)gridDim.x <= ncell) {
      float* dst = p.acc + (size_t)(tok0 + c) * p.acc_stride + tile * 128 + r;
      if (p.tokscale) {
        const float4 s0 = *reinterpret_cast<const float4*>(p.tokscale + tok0 + c), s1 = *reinterpret_cast<const float4*>(p.tokscale + tok0 + c + 4);
        f[0] *= s0.x; f[1] *= s0.y; f[2] *= s0.z; f[3] *= s0.w; f[4] *= s1.x; f[5] *= s1.y; f[6] *= s1.z; f[7] *= s1.w;
      }
      if (rowok) {
        for (int j = 0; j < nv; j++) dst[(size_t)j * p.acc_stride] = f[j];
      }
    } else {
      float* pb = p.part_buf + (size_t)blockIdx.x * cta_stride + (size_t)c * row_stride + ti * 128 + r;
      for (int j = 0; j < nv; j++) pb[(size_t)j * row_stride] = rowok ? f[j] : 0.f;
    }
  }
  probe(p.tr, 6);
  stage_done(p.sy);
  if (warp == 0) tmem_dealloc(tm, p.tmem_cols);
  probe(p.tr, 7);
  trace_end(p.tr);
#endif
}

// Deterministic split-K reduction for `k_gemm` when `grid > ncell`.
// Two specializations keep occupancy high and latency hidden across all batch sizes:
// - `Coop=false` (0 SMEM, multi-CTA/SM): 1 thread per aligned `float4` output, 4-way unrolled loads
//   combined in fixed tree order; consecutive lanes load consecutive `float4`s (100% coalesced).
// - `Coop=true` (small `T` with large `parts`): whole CTA (32 sub-warps of 8 lanes) cooperates on
//   each 32-float (128-byte cache-line) chunk, reducing 32 parts in parallel with 0 bank conflicts.
struct GemmRedP {
  const float* part_buf;   // [nsm_gemm][NW][TG * 128]
  float* acc;              // [T][acc_stride]
  const float* tokscale;   // optional [T]
  int acc_stride;
  int T, NW, nwin;
  int ngroup, TG, rows, nsm_gemm;
  int two_way;             // 1: exact 2-way accumulation order (even/odd parts) matching route_reduce_group
  Sync sy;
  Trace tr;
};
constexpr int GR_THREADS = 256;

__global__ void __launch_bounds__(GR_THREADS, 4) k_gemm_reduce_v4(const __grid_constant__ GemmRedP p) {
#if GDN_TARGET
  trace_start(p.tr);
  pdl_launch();
  pdl_wait();
  trace_wait(p.tr);

  const int ncell = p.ngroup * p.nwin;
  const int base = p.nsm_gemm / ncell, extra = p.nsm_gemm % ncell;
  const int row_stride = p.TG * 128;
  const size_t cta_stride = (size_t)p.NW * row_stride;
  const int nv4 = (p.rows + 3) / 4;
  const int total_v4 = p.T * nv4;
  const int tid_global = (int)blockIdx.x * GR_THREADS + threadIdx.x;
  const int stride_global = (int)gridDim.x * GR_THREADS;

  for (int idx = tid_global; idx < total_v4; idx += stride_global) {
    const int t = idx / nv4, r4 = idx - t * nv4;
    const int w = t / p.NW, tok = t - w * p.NW;
    const int r0 = r4 * 4;
    const int g = r0 / row_stride, rr_in_g = r0 - g * row_stride;
    const int cell = g * p.nwin + w;
    const int parts = cell < extra ? (base + 1) : base;
    const int cta0 = cell < extra ? cell * (base + 1) : extra * (base + 1) + (cell - extra) * base;
    const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tok * row_stride + rr_in_g;

    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s3 = make_float4(0.f, 0.f, 0.f, 0.f);
    int k = 0;
    for (; k + 3 < parts; k += 4) {
      const float4 v0 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 0) * cta_stride);
      const float4 v1 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride);
      const float4 v2 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 2) * cta_stride);
      const float4 v3 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 3) * cta_stride);
      s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
      s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
      s2.x += v2.x; s2.y += v2.y; s2.z += v2.z; s2.w += v2.w;
      s3.x += v3.x; s3.y += v3.y; s3.z += v3.z; s3.w += v3.w;
    }
    if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s0.x += v.x; s0.y += v.y; s0.z += v.z; s0.w += v.w; k++; }
    if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s1.x += v.x; s1.y += v.y; s1.z += v.z; s1.w += v.w; k++; }
    if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s2.x += v.x; s2.y += v.y; s2.z += v.z; s2.w += v.w; }

    float4 s;
    s.x = (s0.x + s1.x) + (s2.x + s3.x);
    s.y = (s0.y + s1.y) + (s2.y + s3.y);
    s.z = (s0.z + s1.z) + (s2.z + s3.z);
    s.w = (s0.w + s1.w) + (s2.w + s3.w);
    if (p.tokscale) {
      const float ts = p.tokscale[t];
      s.x *= ts; s.y *= ts; s.z *= ts; s.w *= ts;
    }
    float* dst = p.acc + (size_t)t * p.acc_stride + r0;
    if (r0 + 4 <= p.rows) {
      *reinterpret_cast<float4*>(dst) = s;
    } else {
      dst[0] = s.x;
      if (r0 + 1 < p.rows) dst[1] = s.y;
      if (r0 + 2 < p.rows) dst[2] = s.z;
    }
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

__global__ void __launch_bounds__(GR_THREADS, 2) k_gemm_reduce_coop(const __grid_constant__ GemmRedP p) {
#if GDN_TARGET
  __shared__ float red_sm[32][33];   // padded stride 33: 0-way bank conflict on write and warp-0 read
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  trace_start(p.tr);
  pdl_launch();
  pdl_wait();
  trace_wait(p.tr);

  const int ncell = p.ngroup * p.nwin;
  const int base = p.nsm_gemm / ncell, extra = p.nsm_gemm % ncell;
  const int row_stride = p.TG * 128;
  const size_t cta_stride = (size_t)p.NW * row_stride;
  const int nv32 = (p.rows + 31) / 32;
  const int total_chunks = p.T * nv32;

  const int sw = tid >> 3, l8 = tid & 7;
  for (int cid = blockIdx.x; cid < total_chunks; cid += gridDim.x) {
    const int t = cid / nv32, r32 = cid - t * nv32;
    const int w = t / p.NW, tok = t - w * p.NW;
    const int row_base = r32 * 32;
    const int g = row_base / row_stride, rr_in_g = row_base - g * row_stride;
    const int cell = g * p.nwin + w;
    const int parts = cell < extra ? (base + 1) : base;
    const int cta0 = cell < extra ? cell * (base + 1) : extra * (base + 1) + (cell - extra) * base;
    const size_t off = (size_t)tok * row_stride + rr_in_g + l8 * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = sw; k < parts; k += 32) {
      const float4 v = *reinterpret_cast<const float4*>(p.part_buf + (size_t)(cta0 + k) * cta_stride + off);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    red_sm[sw][l8 * 4 + 0] = s.x;
    red_sm[sw][l8 * 4 + 1] = s.y;
    red_sm[sw][l8 * 4 + 2] = s.z;
    red_sm[sw][l8 * 4 + 3] = s.w;
    __syncthreads();
    if (warp == 0) {
      const int nsw = min(32, parts);
      float sum = 0.f;
      if (p.two_way) {
        float s0 = 0.f, s1 = 0.f;
        int k = 0;
        for (; k + 1 < nsw; k += 2) { s0 += red_sm[k][lane]; s1 += red_sm[k + 1][lane]; }
        if (k < nsw) s0 += red_sm[k][lane];
        sum = s0 + s1;
      } else {
        for (int k = 0; k < nsw; k++) sum += red_sm[k][lane];
      }
      if (p.tokscale) sum *= p.tokscale[t];
      if (row_base + lane < p.rows) p.acc[(size_t)t * p.acc_stride + row_base + lane] = sum;
    }
    __syncthreads();
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

// Split-K partial slice parameters for `k_gemm` cell `(g, w)`.
__device__ __forceinline__ void splitk_cell(
    int nsm_gemm, int ngroup, int nwin, int g, int w, int& cta0, int& parts) {
  const int ncell = ngroup * nwin;
  const int base = nsm_gemm / ncell, extra = nsm_gemm % ncell;
  const int cell = g * nwin + w;
  parts = cell < extra ? (base + 1) : base;
  cta0 = cell < extra ? cell * (base + 1) : extra * (base + 1) + (cell - extra) * base;
}

// =============================================================================================
// The stream gate's low-rank activations: silu(low / 4) in bf16, in the up projection's operand
// layout, and the injection logits (rows 320..323 of the down projection).
// When `split_nsm > 0`, 8-lane sub-warps reduce `down`'s split-K partials directly in fixed order,
// eliminating the intermediate `k_gemm_reduce` launch and HBM roundtrip.
// =============================================================================================
struct LowP {
  const float* acc;        // down-projection sums when split_nsm == 0: acc[token * acc_stride + row]
  const float* part_buf;   // down-projection split-K partials when split_nsm > 0
  uint8_t* lowop;          // out: [token tile][40][M][16 B]
  uint16_t* inj;           // out: inj[t * inj_stride + j]
  Zero z;                  // accumulator slice of a later kernel to clear
  int acc_stride, inj_stride, T, M;
  int split_nsm, split_nw, split_nwin, split_ngroup, split_tg, wpitem;
  Sync sy;
  Trace tr;
};
constexpr int LOW_THREADS = 256;

// Templated on Coop: Coop=false keeps 0 SMEM and 86 regs (1 warp per 128-row tile);
// Coop=true puts `p.wpitem` (4 or 8) warps per tile via 4 KB SMEM to saturate SMs on large split-K.
template <bool Coop>
__global__ void __launch_bounds__(LOW_THREADS, 1) k_lowop(const __grid_constant__ LowP p) {
#if GDN_TARGET
  trace_start(p.tr);
  pdl_launch();
  pdl_wait();
  trace_wait(p.tr);
  zero_slice(p.z);   // a write: after the wait

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nwarps_cta = LOW_THREADS >> 5;
  const int row_stride = p.split_tg * 128;
  const size_t cta_stride = (size_t)p.split_nw * row_stride;
  const int nitem = p.T * 3;

  auto emit_item = [&](int t, int r0, const float4& s) {
    float f[4] = {s.x * 0.25f, s.y * 0.25f, s.z * 0.25f, s.w * 0.25f};
#pragma unroll
    for (int j = 0; j < 4; j++) f[j] = f[j] * sigmoid_fast(f[j]);
    const uint32_t pk0 = pack_bf2(f[0], f[1]), pk1 = pack_bf2(f[2], f[3]);
    const uint32_t hi0 = __shfl_xor_sync(0xffffffffu, pk0, 1);
    const uint32_t hi1 = __shfl_xor_sync(0xffffffffu, pk1, 1);
    if (r0 < HC_RANK && (lane & 1) == 0) {
      const int kb = r0 >> 3;
      const int w = t / p.M, n = t - w * p.M;
      *reinterpret_cast<uint4*>(p.lowop + (((size_t)w * (HC_RANK / 8) + kb) * p.M + n) * 16) = make_uint4(pk0, pk1, hi0, hi1);
    } else if (r0 == HC_RANK) {
      uint16_t* dst = p.inj + (size_t)t * p.inj_stride;
      dst[0] = f2bf(s.x);
      dst[1] = f2bf(s.y);
      dst[2] = f2bf(s.z);
      dst[3] = f2bf(s.w);
    }
  };
  auto add4 = [](float4 u, float4 v) { return make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w); };

  if constexpr (!Coop) {
    const int wid_global = (int)blockIdx.x * nwarps_cta + warp;
    const int stride_warps = (int)gridDim.x * nwarps_cta;
    for (int item = wid_global; item < nitem; item += stride_warps) {
      const int t = item / 3, tile = item - t * 3;
      const int r0 = tile * 128 + lane * 4;
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
      if (r0 < DOWN_ROWS) {
        if (p.split_nsm > 0) {
          const int w = t / p.split_nw, tok = t - w * p.split_nw;
          const int g = r0 / row_stride, rr = r0 - g * row_stride;
          int cta0, parts;
          splitk_cell(p.split_nsm, p.split_ngroup, p.split_nwin, g, w, cta0, parts);
          const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tok * row_stride + rr;
          float4 a[8];
#pragma unroll
          for (int j = 0; j < 8; j++) a[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          int k = 0;
          for (; k + 7 < parts; k += 8) {
#pragma unroll
            for (int j = 0; j < 8; j++) a[j] = add4(a[j], *reinterpret_cast<const float4*>(pb + (size_t)(k + j) * cta_stride));
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            if (k + j < parts) a[j] = add4(a[j], *reinterpret_cast<const float4*>(pb + (size_t)(k + j) * cta_stride));
          }
          s = add4(add4(add4(a[0], a[4]), add4(a[2], a[6])), add4(add4(a[1], a[5]), add4(a[3], a[7])));
        } else {
          s = *reinterpret_cast<const float4*>(p.acc + (size_t)t * p.acc_stride + r0);
        }
      }
      emit_item(t, r0, s);
    }
  } else {
    __shared__ float4 lsm[8][32];
    const int wpitem = p.wpitem;
    const int ipc = nwarps_cta / wpitem;
    const int local_item = warp / wpitem;
    const int sub = warp - local_item * wpitem;
    for (int item0 = (int)blockIdx.x * ipc; item0 < nitem; item0 += (int)gridDim.x * ipc) {
      const int item = item0 + local_item;
      const int t = item < nitem ? item / 3 : 0;
      const int tile = item < nitem ? (item - t * 3) : 0;
      const int r0 = tile * 128 + lane * 4;
      float4 partial = make_float4(0.f, 0.f, 0.f, 0.f);
      if (item < nitem && r0 < DOWN_ROWS) {
        const int w = t / p.split_nw, tok = t - w * p.split_nw;
        const int g = r0 / row_stride, rr = r0 - g * row_stride;
        int cta0, parts;
        splitk_cell(p.split_nsm, p.split_ngroup, p.split_nwin, g, w, cta0, parts);
        const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tok * row_stride + rr;
        if (wpitem == 8) {
          for (int k = sub; k < parts; k += 8) partial = add4(partial, *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride));
        } else {
          float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int k = sub; k < parts; k += 8) a0 = add4(a0, *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride));
          for (int k = sub + 4; k < parts; k += 8) a1 = add4(a1, *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride));
          partial = add4(a0, a1);
        }
      }
      lsm[warp][lane] = partial;
      __syncthreads();
      if (sub == 0 && item < nitem) {
        const int base = local_item * wpitem;
        float4 s;
        if (wpitem == 8) {
          s = add4(add4(add4(lsm[0][lane], lsm[4][lane]), add4(lsm[2][lane], lsm[6][lane])),
                   add4(add4(lsm[1][lane], lsm[5][lane]), add4(lsm[3][lane], lsm[7][lane])));
        } else {
          s = add4(add4(lsm[base + 0][lane], lsm[base + 2][lane]), add4(lsm[base + 1][lane], lsm[base + 3][lane]));
        }
        emit_item(t, r0, s);
      }
      __syncthreads();
    }
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

// =============================================================================================
// Stream-gate up projection + gated mean of the streams:
//   gate = bf16(low' @ up^T), block_in = bf16(mean_s(sigmoid(gate_s) * x_s)).
// The tokens are the tensor cores' M side and 128 weight rows the N side, so an epilogue thread is a
// token: it reads its accumulators 32 at a time (8 hidden positions x 4 streams, rows are ordered
// row = 4 dd + s), the four matching 16-byte x vectors, and stores one 16-byte vector; a warp's stores
// are consecutive tokens of one K column, whole cache lines. A unit is (row tile, token tile); no
// split-K, so nothing to reduce. Weights and activations stream through a ring like k_gemm's.
// =============================================================================================
struct UpP {
  const uint8_t* W;        // [tile][20 K-steps][nkb * 1024] (the N operand)
  const uint8_t* lowop;    // [token tile][40][M][16 B] (the M operand)
  const uint8_t* xop;      // normed streams [window][1280][NWx][16 B]
  uint8_t* binop;          // out: [window][320][NWb][16 B]
  int NWb;                 // its token window
  int T, N, M, NWx;
  int sps, nslot;          // K-steps per ring slot, slots
  int nkb;                 // K columns of the output per row tile: 4 (128 rows) or 5 (160)
  int touch;               // bring the weights beyond the staged chunks into L2 before the wait
  // Small batches (`fuse`): there is no k_lowop; every CTA works out its token tile's M operand itself from the down
  // projection's sums, straight into its ring slot (a few hundred values; a kernel boundary costs more)
  int fuse;
  const float* acc;        // down-projection sums: acc[token * acc_stride + row]
  uint16_t* inj;           // out: inj[t * inj_stride + j]
  Zero z;                  // accumulator slice of a later kernel to clear
  int acc_stride, inj_stride;
  Sync sy;
  Trace tr;
};
constexpr int UP_KS = 20, UP_MAXSLOT = 4;
constexpr int UP_THREADS = 256;
constexpr int UP_FR = 5;   // fused: items of the M operand a thread works out (32 tokens x 40 K columns over 256 threads)

// Templated on Fuse so T > 8 drops the 64-byte stack frame; cap Fuse=false to 112 regs/thr
// (28.7K regs/CTA) so S_UP2 + concurrent S_SNAP (<=19.2K) + PDL S_ROUTER (16.4K) all fit within
// SM100's 65.5K register file simultaneously.
template <bool Fuse>
__device__ __forceinline__ void k_up_body(const UpP& p) {
#if GDN_TARGET
  HLSE_PDL_CONSTANT(p, W);  // a weight, read before the wait
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm);        // [UP_MAXSLOT]
  uint64_t* empty = full + UP_MAXSLOT;                       // [UP_MAXSLOT]
  uint64_t* done = empty + UP_MAXSLOT;
  uint64_t* xbar = done + 1;
  uint32_t* tmaddr = reinterpret_cast<uint32_t*>(sm + 96);
  uint8_t* ring = sm + 128;
  // a row tile is `nkb` K columns of the output (8 hidden positions each) x 4 streams: 128 rows, or 160 when
  // 128-row tiles would make more units than CTAs
  const int nkb = p.nkb, UP_TILES = (HIDDEN / 8) / nkb;
  const int M = p.M, w_step = nkb * 1024, a_step = M * 32, step = w_step + a_step;
  const uint32_t slot_bytes = p.sps * step;
  uint8_t* xs = ring + p.nslot * slot_bytes;                 // [4 streams][4 K columns][NWt][16 B]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  trace_start(p.tr);
  pdl_launch();
  const int ntt = (p.T + M - 1) / M, nunit = UP_TILES * ntt;
  const int nchunk = UP_KS / p.sps;
  const int u0 = blockIdx.x;
  auto issue_w = [&](int tile, int ci, int s) {
    mbar_expect_tx(&full[s], Fuse ? p.sps * w_step : slot_bytes);
    const uint8_t* wsrc = p.W + ((size_t)tile * UP_KS + ci * p.sps) * w_step;
    if (ntt == 1) bulk_g2s_hint(ring + s * slot_bytes, wsrc, p.sps * w_step, &full[s], policy_evict_first());
    else bulk_g2s(ring + s * slot_bytes, wsrc, p.sps * w_step, &full[s]);
  };
  auto issue_a = [&](int tt, int ci, int s) {
    bulk_g2s(ring + s * slot_bytes + p.sps * w_step, p.lowop + (((size_t)tt * (HC_RANK / 8) + 2 * ci * p.sps) * M) * 16, p.sps * a_step, &full[s]);
  };
  if (threadIdx.x == 0) {
    for (int i = 0; i < UP_MAXSLOT; i++) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(done, 1); mbar_init(xbar, 1);
    fence_mbar_init();
    // weights never depend on the previous kernel: stage initial chunks and prefetch the rest into L2 via TMA
    if (u0 < nunit) {
#pragma unroll 1
      for (int ci = 0; ci < min(nchunk, p.nslot); ci++) issue_w(u0 % UP_TILES, ci, ci);
      if (p.touch) {
        const uint8_t* wsrc = p.W + (size_t)(u0 % UP_TILES) * UP_KS * w_step;
        const uint32_t staged = (uint32_t)min(nchunk, p.nslot) * p.sps * w_step, total = UP_KS * w_step;
        if (total > staged) bulk_prefetch_l2(wsrc + staged, total - staged);
      }
    }
  }
  probe(p.tr, 0);
  if (warp == 0) tmem_alloc_keep(tmaddr, 256);
  probe(p.tr, 1);
  pdl_wait();
  trace_wait(p.tr);
  if constexpr (Fuse) zero_slice(p.z);   // a write: after the wait
  fence_after();
  const uint32_t tm = *tmaddr;
  const int q = warp & 3, half = warp >> 2;
  uint32_t uidx = 0, G = 0;   // units and ring uses so far (barrier phases)
  for (int u = u0; u < nunit; u += gridDim.x, uidx++) {
    const int tile = u % UP_TILES, tt = u / UP_TILES;
    const int tok0 = tt * M, ntok = min(M, p.T - tok0);
    if constexpr (Fuse) {
      // Read down's reduced acc directly into SMEM aop [40 K cols][M][16 B].
      uint8_t* aop = ring + p.sps * w_step;
      const int nitem = ntok * 3;
      for (int item = warp; item < nitem; item += UP_THREADS >> 5) {
        const int n = item / 3, rt = item - n * 3;
        const int r0 = rt * 128 + lane * 4;
        const int tok = tok0 + n;
        if (r0 < DOWN_ROWS) {
          const float4 s = *reinterpret_cast<const float4*>(p.acc + (size_t)tok * p.acc_stride + r0);
          if (r0 < HC_RANK) {
            float f[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
            for (int j = 0; j < 4; j++) { const float x = f[j] * 0.25f; f[j] = x * sigmoid_fast(x); }
            const int kb = r0 >> 3, half_kb = (r0 >> 2) & 1;
            *reinterpret_cast<uint2*>(aop + (kb * M + n) * 16 + half_kb * 8) = make_uint2(pack_bf2(f[0], f[1]), pack_bf2(f[2], f[3]));
          } else if (u == 0 && rt == 2 && lane == 16) {
            p.inj[(size_t)tok * p.inj_stride + 0] = f2bf(s.x);
            p.inj[(size_t)tok * p.inj_stride + 1] = f2bf(s.y);
            p.inj[(size_t)tok * p.inj_stride + 2] = f2bf(s.z);
            p.inj[(size_t)tok * p.inj_stride + 3] = f2bf(s.w);
          }
        }
      }
      fence_proxy_async_smem();
      __syncthreads();
    }
    if (threadIdx.x == 32) {
      // this tile's x: 4 streams x nkb K columns, covering the token tile's tokens across 1 or more NWx windows
      const int wx = tok0 / p.NWx, nx0 = tok0 - wx * p.NWx;
      if (p.NWx < M) {
        const int nw_tile = (ntok + p.NWx - 1) / p.NWx;
        mbar_expect_tx(xbar, 4 * nw_tile * nkb * p.NWx * 16);
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
#pragma unroll 1
          for (int dw = 0; dw < nw_tile; dw++) {
            bulk_g2s(xs + ((s * nw_tile + dw) * nkb * p.NWx) * 16,
                     p.xop + (((size_t)(wx + dw) * 1280 + s * 320 + nkb * tile) * p.NWx) * 16,
                     nkb * p.NWx * 16, xbar);
          }
        }
      } else {
        const int nwt = M;
        mbar_expect_tx(xbar, 4 * nkb * nwt * 16);
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
          if (nwt == p.NWx) {
            bulk_g2s(xs + (s * nkb * nwt) * 16, p.xop + (((size_t)wx * 1280 + s * 320 + nkb * tile) * p.NWx) * 16, nkb * nwt * 16, xbar);
          } else {
#pragma unroll 1
            for (int kb = 0; kb < nkb; kb++)
              bulk_g2s(xs + ((s * nkb + kb) * nwt) * 16, p.xop + (((size_t)wx * 1280 + s * 320 + nkb * tile + kb) * p.NWx + nx0) * 16, nwt * 16, xbar);
          }
        }
      }
    }
    // Warp 2 (tid==64) streams weight/activation TMA chunks while warp 1 (tid==32) streams xop
    // and warp 0 (tid==0) issues tcgen05 MMAs, overlapping TMA refills cleanly with MMA issue.
    if (threadIdx.x == 64) {
      if (uidx) {
#pragma unroll 1
        for (int ci = 0; ci < min(nchunk, p.nslot); ci++) issue_w(tile, ci, (G + ci) % p.nslot);
      }
      if constexpr (!Fuse) {
#pragma unroll 1
        for (int ci = 0; ci < min(nchunk, p.nslot); ci++) issue_a(tt, ci, (G + ci) % p.nslot);
      }
#pragma unroll 1
      for (int nx = p.nslot; nx < nchunk; nx++) {
        const uint32_t pg = G + (uint32_t)(nx - p.nslot);
        const int ps = pg % p.nslot;
        mbar_wait(&empty[ps], (pg / p.nslot) & 1);
        issue_w(tile, nx, ps);
        if constexpr (!Fuse) issue_a(tt, nx, ps);
      }
      G += (uint32_t)nchunk;
    } else if (threadIdx.x == 0) {
      const uint32_t idesc = idesc_bf16(M, nkb * 32);
      for (int ci = 0; ci < nchunk; ci++, G++) {
        const int s = G % p.nslot;
        mbar_wait(&full[s], (G / p.nslot) & 1);
        if (uidx == 0 && ci == 0) probe(p.tr, 3);
        uint8_t* sl = ring + s * slot_bytes;
        uint32_t alo = dlo(smem_u32(sl + p.sps * w_step), M * 16), blo = dlo(smem_u32(sl), nkb * 512);
        for (int i = 0; i < p.sps; i++) { mma_bf16_lo(tm, alo, blo, idesc, (ci | i) != 0); alo += a_step >> 4; blo += w_step >> 4; }
        mma_commit(&empty[s]);
      }
      mma_commit(done);
      if (uidx == 0) probe(p.tr, 4);
      mbar_wait(done, uidx & 1);
      if (uidx == 0) probe(p.tr, 5);
      mbar_wait(xbar, uidx & 1);
      if (uidx == 0) probe(p.tr, 6);
    }
    __syncthreads();
    fence_after();
    // epilogue: a thread is a token; the two warps of a TMEM quadrant take alternate K columns
    // with M = 64 a TMEM quadrant holds 16 accumulator rows (its lanes 0..15), with M = 128 it holds 32
    const int rpq = M / 4;
    const int n = lane < rpq ? q * rpq + lane : M;
    if (q * rpq < ntok) {   // whole warps only: the TMEM loads are warp-wide instructions
      const int nw_tile = p.NWx < M ? (ntok + p.NWx - 1) / p.NWx : 1;
      const int nc = min(n, ntok - 1);
      const int dw = p.NWx < M ? (nc / p.NWx) : 0;
      const int rn = p.NWx < M ? (nc - dw * p.NWx) : min(n, M - 1);
#pragma unroll 1
      for (int kbi = half; kbi < nkb; kbi += 2) {
        uint32_t g[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) tmem_ld8u(tm + kbi * 32 + j * 8 + ((uint32_t)q << 21), g[j]);
        tmem_wait_ld();
        float acc8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const size_t xidx = p.NWx < M
              ? (((size_t)(s * nw_tile + dw) * nkb + kbi) * p.NWx + rn)
              : (((size_t)(s * nkb + kbi) * M + rn));
          const uint4 xv = *reinterpret_cast<const uint4*>(xs + xidx * 16);
          float x[8];
          UNPACK8(xv, x);
#pragma unroll
          for (int e = 0; e < 8; e++) acc8[e] += sigmoid_fast(bfr(__uint_as_float(g[e >> 1][(e & 1) * 4 + s]))) * x[e];
        }
#pragma unroll
        for (int e = 0; e < 8; e++) acc8[e] *= 0.25f;
        if (n < ntok) {
          const int tok = tok0 + n, wb = tok / p.NWb, nb = tok - wb * p.NWb;
          *reinterpret_cast<uint4*>(p.binop + (((size_t)wb * (HIDDEN / 8) + tile * nkb + kbi) * p.NWb + nb) * 16) = PACK8(acc8);
        }
      }
    }
    if (uidx == 0) probe(p.tr, 7);
    __syncthreads();
  }
  stage_done(p.sy);
  if (warp == 0) tmem_dealloc(tm, 256);
  trace_end(p.tr);
#endif
}

__global__ void __maxnreg__(112) k_up_unfused(const __grid_constant__ UpP p) {
  k_up_body<false>(p);
}
__global__ void __launch_bounds__(UP_THREADS, 1) k_up_fused(const __grid_constant__ UpP p) {
  k_up_body<true>(p);
}

__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// =============================================================================================
// Conv + gated delta rule + gated RMS norm in one kernel, a (request, value head) unit per CTA pass.
// A request advances by `span` positions (1 in a decode, up to 4 in a verification); the closed form
// below is written for four, and a unit of a shorter span runs it with the absent positions' vectors
// zero, their decays one and their betas zero, which leaves the present positions' results exact.
// The delta rule is independent per state row, and what a row needs of its 128 state elements are eight
// dot products: with the four keys and the four queries of the unit. The warp-level tensor-core product
// (mma.sync m16n8k8, tf32 operands, fp32 accumulation) gives a warp the products of 16 state rows with
// the eight raw conv vectors in 16 instructions, and their 8x8 Gram matrix in 16 more (the key and query
// norms are its diagonal, so the normalizations become scalars applied afterwards). The four tokens then
// follow per row in closed form: with G(t) the product of the decays up to token t and S0 the source row,
//   delta(t) = beta(t) (v(t) - G(t) S0.k(t) - sum_{j<t} G(t)/G(j) (k(j).k(t)) delta(j))
//   out(t)   = G(t) S0.q(t) + sum_{j<=t} G(t)/G(j) (k(j).q(t)) delta(j)
// which is the recurrence S(t) = decay(t) S(t-1) + delta(t) k(t)^T unrolled. No state element is touched
// by ordinary arithmetic and nothing is stored to the state here: the per-token snapshots and the conv
// state are written by k_snap from the source state, the normalized keys, the decays and the deltas.
// Warp w owns rows [16w, 16w + 16); lane (g, c4) = (lane / 4, lane % 4) holds the columns 16m + 4c4 .. + 3
// (m < 8) of rows g and g + 8 in the tensor cores' fragment order.
// A unit's inputs are contiguous segments, bulk-copied into shared memory by warp 0, a copy per lane, after the
// dependency wait: the states, their pages and the requests' lengths are data of the step, which a chain kernel reads
// only after its wait (the stage hand-over, `common.cuh`); only the taps, parameters, go into L2 before it.
// =============================================================================================
// The requests' recurrent states: the window and matrices fields of the layer's overwritten context, each a view
// of the device arena with the byte offsets of every request's pages (`gdn_layer.h`).
struct States {
  const void* window;            // bf16 view: a page is [3 rows][CONV_DIM channels], the oldest row first
  const void* matrices;          // f32 view: a page is [VH heads][128 value rows][128 key columns]
  const int64_t* window_pages;   // [B] live pages
  const int64_t* window_checkpoint_pages;   // [B]
  const int64_t* window_token_pages;        // [T] when per_token
  const int64_t* matrix_pages;
  const int64_t* matrix_checkpoint_pages;
  const int64_t* matrix_token_pages;
  const uint32_t* lengths;       // [B] tokens seen with this step's
  const uint32_t* queries;       // [B] tokens of this step
  const uint32_t* checkpoints;   // [B] position a checkpoint is kept at, 0 for none
  int per_token;
};

// What a request starts from: its live pages of the window and matrices fields, or none (a zero state)
// when it starts at position 0 or names no page (a padding request).
struct Source { const uint8_t* window; const uint8_t* matrices; };
__device__ __forceinline__ Source request_source(const States& st, int b) {
  const int64_t wp = st.window_pages[b], mp = st.matrix_pages[b];
  const bool fresh = wp < 0 || mp < 0 || st.lengths[b] == st.queries[b];
  if (fresh) return Source{nullptr, nullptr};
  return Source{reinterpret_cast<const uint8_t*>(st.window) + wp, reinterpret_cast<const uint8_t*>(st.matrices) + mp};
}

// Where request b's states after its positions go, as byte offsets into a field's arena view: n the request's
// own positions of the step, tok[t] the page after position t (or -1), check the checkpoint page and the position
// it follows (or -1), live the live page (or -1: written already as the last position's token page, or a request
// of no page). A request of fewer queries than the span leaves the rest of its span as padding (the step's strided
// layout), whose positions are no request's: the live state is the state after its last own position n - 1, the
// position the step's token pages alias to the live page (`alias_last_token_pages`), and no state after a padding
// position is kept anywhere.
struct Dests { int64_t tok[SPAN_MAX]; int64_t check; int check_t; int64_t live; int n; };
__device__ __forceinline__ Dests request_dests(const States& st, const int64_t* pages, const int64_t* check_pages, const int64_t* token_pages,
                                               int b, int span) {
  Dests d;
  const int64_t live = pages[b];
  d.n = min((int)st.queries[b], span);
#pragma unroll
  for (int t = 0; t < SPAN_MAX; t++) d.tok[t] = st.per_token && t < d.n ? token_pages[(size_t)b * span + t] : -1;
  // a checkpoint at position c keeps the state after the position c - start - 1 of the step
  const int start = (int)(st.lengths[b] - st.queries[b]), c = (int)st.checkpoints[b];
  d.check_t = c > start && c <= start + d.n ? c - start - 1 : -1;
  d.check = d.check_t >= 0 ? check_pages[b] : -1;
  if (d.check < 0) d.check_t = -1;
  const int64_t last_tok = d.n == 1 ? d.tok[0] : d.n == 2 ? d.tok[1] : d.n == 3 ? d.tok[2] : d.tok[3];
  d.live = live >= 0 && d.n > 0 && last_tok != live ? live : -1;
  return d;
}

struct GdnP {
  const float* acc;              // in-projection sums (used only when split_nsm == 0)
  const float* part_buf;         // in-projection split-K partials when split_nsm > 0
  uint16_t* snap_conv;           // out: [T][CONV_DIM] bf16 conv inputs for k_snap (when split_nsm > 0)
  States st;                     // the requests' states
  const float* conv1d;           // [CONV_DIM][4]
  const float* A;                // exp(A_log) [VH]
  const float* dt_bias;          // [VH]
  const float* gnorm;            // [128]
  float* dscal;                  // out: [B * VH][8]: decay[4], beta[4]
  float* ddl;                    // out: the update of every row and position, [B * VH units][128 rows][4]
  float* snk;                    // out: the normalized keys, [B * VH units][4 positions][128]
  uint8_t* oop;                  // out: the out-projection's operand [window][Z_DIM / 8][NWo][16 B]
  uint32_t* snap_next;           // k_snap's claim counter, cleared here
  Zero z;                        // accumulator slice of a later kernel to clear
  int NWo, acc_stride, B, span;
  int split_nsm, split_nw, split_nw_log2, split_nwin, split_base, split_extra;
  // A step of one position a request: this kernel writes each unit's new matrix itself, from the source rows it holds
  // (only the unit reads its head's matrix, so in place is safe), and k_snap writes the windows alone.
  int write_matrices;
  Sync sy;
  Trace tr;
};
constexpr int GD_THREADS = 256;
constexpr int GD_STATE = HD * HD * 4;
// Unit inputs in SMEM: conv window [3][384] bf16, taps [384][4] fp32, in-proj conv [4][384] bf16, z [4][128] bf16.
constexpr int GD_CS = 0, GD_W = 2304, GD_XBF = 8448, GD_ZBF = 11520, GD_IN = 12544;
// work area (floats): vec [8][128] raw keys of tokens 0-3, then queries; xv [4][128] values; os [4][128] outputs;
// scal: decay[4], beta[4]; part [8 warps][4]; tile [8 warps][192]: a warp's 16 x 8 products, then the Gram matrix
constexpr int GD_VEC = 0, GD_XV = 1024, GD_OS = 1536, GD_SCAL = 2048, GD_PART = 2064, GD_TILE = 2096, GD_WORK = (2096 + 8 * 192) * 4;
constexpr int GD_SMEM = GD_STATE + GD_IN + GD_WORK;   // 92,608 B: 2 CTAs/SM = 185 KB <= 228 KB!

__device__ __forceinline__ void mma_tf32(float (&d)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
        "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}

// Exact 4-way split-K reduction for one 128-row inproj group `g` (0..G_BA) matching k_gemm_reduce_v4.
__device__ __forceinline__ float4 gdn_reduce_f4(const GdnP& p, int tok, int g, int lane) {
  if (p.split_nsm <= 0) {
    return *reinterpret_cast<const float4*>(p.acc + (size_t)tok * p.acc_stride + g * 128 + lane * 4);
  }
  const int w = tok >> p.split_nw_log2, tn = tok & (p.split_nw - 1);
  const int cell = g * p.split_nwin + w;
  const int parts = cell < p.split_extra ? (p.split_base + 1) : p.split_base;
  const int cta0 = cell < p.split_extra ? cell * (p.split_base + 1)
                                        : p.split_extra * (p.split_base + 1) + (cell - p.split_extra) * p.split_base;
  const size_t cta_stride = (size_t)p.split_nw * 128;
  const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tn * 128 + lane * 4;
  float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0, s2 = s0, s3 = s0;
  int k = 0;
#pragma unroll 1
  for (; k + 3 < parts; k += 4) {
    const float4 v0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
    const float4 v1 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride);
    const float4 v2 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 2) * cta_stride);
    const float4 v3 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 3) * cta_stride);
    s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
    s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
    s2.x += v2.x; s2.y += v2.y; s2.z += v2.z; s2.w += v2.w;
    s3.x += v3.x; s3.y += v3.y; s3.z += v3.z; s3.w += v3.w;
  }
  if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s0.x += v.x; s0.y += v.y; s0.z += v.z; s0.w += v.w; k++; }
  if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s1.x += v.x; s1.y += v.y; s1.z += v.z; s1.w += v.w; k++; }
  if (k < parts) { const float4 v = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride); s2.x += v.x; s2.y += v.y; s2.z += v.z; s2.w += v.w; }
  return make_float4((s0.x + s1.x) + (s2.x + s3.x), (s0.y + s1.y) + (s2.y + s3.y),
                     (s0.z + s1.z) + (s2.z + s3.z), (s0.w + s1.w) + (s2.w + s3.w));
}

__device__ __forceinline__ float gdn_reduce_f1(const GdnP& p, int tok, int g, int rr) {
  if (p.split_nsm <= 0) return p.acc[(size_t)tok * p.acc_stride + g * 128 + rr];
  const int w = tok >> p.split_nw_log2, tn = tok & (p.split_nw - 1);
  const int cell = g * p.split_nwin + w;
  const int parts = cell < p.split_extra ? (p.split_base + 1) : p.split_base;
  const int cta0 = cell < p.split_extra ? cell * (p.split_base + 1)
                                        : p.split_extra * (p.split_base + 1) + (cell - p.split_extra) * p.split_base;
  const size_t cta_stride = (size_t)p.split_nw * 128;
  const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tn * 128 + rr;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  int k = 0;
#pragma unroll 1
  for (; k + 3 < parts; k += 4) {
    s0 += pb[(size_t)k * cta_stride];
    s1 += pb[(size_t)(k + 1) * cta_stride];
    s2 += pb[(size_t)(k + 2) * cta_stride];
    s3 += pb[(size_t)(k + 3) * cta_stride];
  }
  if (k < parts) { s0 += pb[(size_t)k * cta_stride]; k++; }
  if (k < parts) { s1 += pb[(size_t)k * cta_stride]; k++; }
  if (k < parts) { s2 += pb[(size_t)k * cta_stride]; }
  return (s0 + s1) + (s2 + s3);
}

// Templated on WriteMatrices:
// - WriteMatrices=false (span > 1 verification) releases R0/R1 after MMA so 2 CTAs/SM fit in
//   both SMEM (2 x 92.6 KB <= 228 KB) and registers (<= 128/thr).
// - Both paths fuse S_RED_INPROJ directly into the 64 KB TMA state-load shadow and emit compact
//   BF16 conv inputs into snap_conv, deleting the S_RED_INPROJ kernel across all batch sizes.
template <bool WriteMatrices>
__global__ void __launch_bounds__(GD_THREADS, WriteMatrices ? 1 : 2) k_gdn(const __grid_constant__ GdnP p) {
#if GDN_TARGET
  HLSE_PDL_CONSTANT(p, gnorm);  // a weight, read before the wait
  extern __shared__ __align__(128) uint8_t gsm[];
  __shared__ uint64_t bar0;   // state (64 KB), conv window (2.3 KB), taps (6 KB)
  uint8_t* sst = gsm;
  uint8_t* sin = gsm + GD_STATE;
  float* wk = reinterpret_cast<float*>(sin + GD_IN);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c4 = lane & 3;
  const int rl = g + 8 * (c4 & 1);          // the row of the warp's 16 this lane finishes (lanes c4 = 2, 3 repeat 0, 1)
  const int myrow = 16 * warp + rl;
  trace_start(p.tr);
  pdl_launch();
  const int nunit = p.B * VH;
  // channel segment s (0 q, 1 k, 2 v) of unit u starts at channel: value head hv reads key head hv / GQA
  auto seg0 = [&](int u, int s) { const int hv = u % VH; return s == 0 ? (hv / GQA) * HD : s == 1 ? KH * HD + (hv / GQA) * HD : 2 * KH * HD + hv * HD; };
  // warp 0, a copy per lane: 64 KB source state bulk TMA, conv window (3 rows x 3 segments), taps (3 segments).
  auto issue_a = [&](int u) {
    const int b = u / VH, hv = u - b * VH;
    const Source src = request_source(p.st, b);
    if (!src.matrices) {
      for (int i = lane; i < GD_STATE / 16; i += 32) reinterpret_cast<uint4*>(sst)[i] = make_uint4(0, 0, 0, 0);
      for (int i = lane; i < 9 * 256 / 16; i += 32) reinterpret_cast<uint4*>(sin + GD_CS)[i] = make_uint4(0, 0, 0, 0);
      fence_proxy_async_smem();
    }
    __syncwarp();
    if (lane == 0) mbar_expect_tx(&bar0, (src.matrices ? GD_STATE + 9 * 256 : 0) + 3 * 2048);
    __syncwarp();
    if (lane == 0) {
      if (src.matrices) bulk_g2s(sst, src.matrices + (size_t)hv * GD_STATE, GD_STATE, &bar0);
    } else if (lane >= 1 && lane < 10) {
      const int j = (lane - 1) / 3, s3 = (lane - 1) % 3;
      if (src.window) bulk_g2s(sin + GD_CS + (j * 384 + s3 * 128) * 2, src.window + ((size_t)j * CONV_DIM + seg0(u, s3)) * 2, 256, &bar0);
    } else if (lane >= 10 && lane < 13) {
      const int s3 = lane - 10;
      bulk_g2s(sin + GD_W + s3 * 2048, p.conv1d + (size_t)seg0(u, s3) * 4, 2048, &bar0);
    }
  };
  // Interleave even/odd CTAs across the grid when nunit > gridDim.x (2 CTAs/SM) so both CTAs
  // resident on the same SM do not both draw an extra wave unit.
  const int u0 = (!WriteMatrices && (int)gridDim.x > 1 && ((int)gridDim.x & 1) == 0 && nunit > (int)gridDim.x)
                     ? (((int)blockIdx.x & 1) * ((int)gridDim.x >> 1) + ((int)blockIdx.x >> 1))
                     : (int)blockIdx.x;
  if (tid == 0) { mbar_init(&bar0, 1); fence_mbar_init(); }
  __syncthreads();
  // Before the wait only parameters: the first unit's taps on their way into L2 and the gated norm's weight.
  if (warp == 0 && u0 < nunit && lane < 3) bulk_prefetch_l2(p.conv1d + (size_t)seg0(u0, lane) * 4, 2048);
  const float gw = p.gnorm[tid & 127];
  pdl_wait();
  trace_wait(p.tr);
  if (warp == 0 && u0 < nunit) issue_a(u0);
  if (tid == 0 && blockIdx.x == 0) *p.snap_next = 0;
  zero_slice(p.z);
  uint16_t* xbf = reinterpret_cast<uint16_t*>(sin + GD_XBF);
  uint16_t* zbf = reinterpret_cast<uint16_t*>(sin + GD_ZBF);
  float* vec = wk + GD_VEC; float* xv = wk + GD_XV; float* os = wk + GD_OS; float* scal = wk + GD_SCAL; float* part = wk + GD_PART;
  float* tl = wk + GD_TILE + warp * 192;
  int k = 0;
#pragma unroll 1
  for (int u = u0; u < nunit; u += gridDim.x, k++) {
    const int b = u / VH, hv = u - b * VH;
    // Fused S_RED_INPROJ: runs completely hidden inside the 64 KB TMA state transfer shadow!
    {
      const int ntiles = 4 * p.span;
      const int hk = hv / GQA;
      const bool write_qk = (hv - GQA * hk) == 0;   // the first value head of its key head writes q and k
#pragma unroll 1
      for (int ti = warp; ti < ntiles; ti += 8) {
        const int t = ti >> 2, kind = ti & 3;
        const int gr = kind == 0 ? (G_Q + hk) : kind == 1 ? (G_K + hk) : kind == 2 ? (G_V + hv) : (G_Z + hv);
        const int tok = b * p.span + t;
        const float4 v = gdn_reduce_f4(p, tok, gr, lane);
        const uint2 vb = make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
        if (kind < 3) {
          *reinterpret_cast<uint2*>(xbf + t * 384 + kind * 128 + lane * 4) = vb;
          if (p.split_nsm > 0 && (kind == 2 || write_qk)) {
            *reinterpret_cast<uint2*>(p.snap_conv + (size_t)tok * CONV_DIM + gr * 128 + lane * 4) = vb;
          }
        } else {
          *reinterpret_cast<uint2*>(zbf + t * 128 + lane * 4) = vb;
        }
      }
    }
    // Decays & betas directly from inproj's group G_BA, b then a of each value head (no SMEM buffer needed).
    if (tid < 4) {
      float dec = 1.f, beta = 0.f;
      if (tid < p.span) {
        const int tok = b * p.span + tid;
        const float rb = gdn_reduce_f1(p, tok, G_BA, hv);
        const float ra = gdn_reduce_f1(p, tok, G_BA, VH + hv);
        dec = __expf(-p.A[hv] * softplusf_(bfr(ra) + p.dt_bias[hv]));
        beta = sigmoidf_(bfr(rb));
      }
      scal[tid] = dec; scal[4 + tid] = beta;
      p.dscal[(size_t)u * 8 + tid] = dec;
    }
    mbar_wait(&bar0, k & 1);
    __syncthreads();
    if (k == 0) probe(p.tr, 0);

    // Load the warp's 16 source state rows from SMEM in fragment order.
    float4 R0[8], R1[8];
    {
      const float* sb = reinterpret_cast<const float*>(sst) + (size_t)(16 * warp + g) * HD + 4 * c4;
#pragma unroll
      for (int m = 0; m < 8; m++) { R0[m] = *reinterpret_cast<const float4*>(sb + 16 * m); R1[m] = *reinterpret_cast<const float4*>(sb + 8 * HD + 16 * m); }
    }
    // conv: channel i of the unit's 384 (q 0..127, k 128..255, v 256..383), its positions (zero past the span)
    {
      const uint16_t* cs = reinterpret_cast<const uint16_t*>(sin + GD_CS);
      const float4* w4 = reinterpret_cast<const float4*>(sin + GD_W);
      const int span = p.span;
#pragma unroll
      for (int kq = 0; kq < 2; kq++) {
        const int ch = tid + kq * GD_THREADS;
        if (ch < 384) {
          float* cdst = ch < 128 ? vec + 4 * HD + ch : ch < 256 ? vec + (ch - 128) : xv + (ch - 256);
          float win[7] = {bf2f(cs[ch]), bf2f(cs[384 + ch]), bf2f(cs[768 + ch]), 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int t = 0; t < 4; t++) if (t < span) win[3 + t] = bf2f(xbf[t * 384 + ch]);
          const float4 w = w4[ch];
#pragma unroll
          for (int t = 0; t < 4; t++) cdst[t * HD] = t < span ? bfr(siluf_(win[t] * w.x + win[t + 1] * w.y + win[t + 2] * w.z + win[t + 3] * w.w)) : 0.f;
        }
      }
    }
    const float zc0 = bf2f(zbf[tid]), zc1 = bf2f(zbf[tid + GD_THREADS]);
    __syncthreads();   // conv outputs published; sst, GD_CS, GD_W, xbf, zbf are free for next unit's issue_a
    if (k == 0) probe(p.tr, 1);
    if (warp == 0 && u + (int)gridDim.x < nunit) issue_a(u + gridDim.x);

    float acc[4] = {0.f, 0.f, 0.f, 0.f}, gacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 8; m++) {
      const float4 bv = *reinterpret_cast<const float4*>(vec + g * HD + 16 * m + 4 * c4);
      mma_tf32(acc, R0[m].x, R1[m].x, R0[m].y, R1[m].y, bv.x, bv.y);
      mma_tf32(acc, R0[m].z, R1[m].z, R0[m].w, R1[m].w, bv.z, bv.w);
      mma_tf32(gacc, bv.x, 0.f, bv.y, 0.f, bv.x, bv.y);
      mma_tf32(gacc, bv.z, 0.f, bv.w, 0.f, bv.z, bv.w);
    }
    *reinterpret_cast<float2*>(tl + g * 8 + 2 * c4) = make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(tl + (g + 8) * 8 + 2 * c4) = make_float2(acc[2], acc[3]);
    *reinterpret_cast<float2*>(tl + 128 + g * 8 + 2 * c4) = make_float2(gacc[0], gacc[1]);
    __syncwarp();
    if (k == 0) probe(p.tr, 2);
    float o4[4];
    {
      const float4 kd = *reinterpret_cast<const float4*>(tl + rl * 8), qd = *reinterpret_cast<const float4*>(tl + rl * 8 + 4);
      const float* Gm = tl + 128;   // read 4x8 Gram entries directly from SMEM (saves 32 registers)
      float sk[4], sq[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        sk[t] = rsqrtf(Gm[t * 9] + 1e-6f);
        sq[t] = rsqrtf(Gm[(4 + t) * 9] + 1e-6f) * 0.088388347648318447f;   // 128^-0.5
      }
      const float a_[4] = {kd.x * sk[0], kd.y * sk[1], kd.z * sk[2], kd.w * sk[3]};
      const float b_[4] = {qd.x * sq[0], qd.y * sq[1], qd.z * sq[2], qd.w * sq[3]};
      // the normalized keys for k_snap: warp w writes token w % 4, columns 64 (w / 4) + 2 lane, + 1: whole lines
      if constexpr (!WriteMatrices) {
        const int t = warp & 3, col = 64 * (warp >> 2) + 2 * lane;
        const float sk_t = (t == 0) ? sk[0] : (t == 1) ? sk[1] : (t == 2) ? sk[2] : sk[3];
        const float2 kr = *reinterpret_cast<const float2*>(vec + t * HD + col);
        *reinterpret_cast<float2*>(p.snk + ((size_t)u * 4 + t) * HD + col) = make_float2(kr.x * sk_t, kr.y * sk_t);
      }
      const float4 gd4 = *reinterpret_cast<const float4*>(scal), be4 = *reinterpret_cast<const float4*>(scal + 4);
      const float gd[4] = {gd4.x, gd4.y, gd4.z, gd4.w}, be[4] = {be4.x, be4.y, be4.z, be4.w};
      float d[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        float Gt = 1.f;
#pragma unroll
        for (int i = 0; i <= t; i++) Gt *= gd[i];
        float s_ = xv[t * HD + myrow] - Gt * a_[t];
#pragma unroll
        for (int j = 0; j < t; j++) {
          float r = 1.f;
#pragma unroll
          for (int i = j + 1; i <= t; i++) r *= gd[i];
          s_ -= r * (Gm[j * 8 + t] * sk[j] * sk[t]) * d[j];
        }
        d[t] = be[t] * s_;
        float o = Gt * b_[t];
#pragma unroll
        for (int j = 0; j <= t; j++) {
          float r = 1.f;
#pragma unroll
          for (int i = j + 1; i <= t; i++) r *= gd[i];
          o += r * (Gm[j * 8 + 4 + t] * sk[j] * sq[t]) * d[j];
        }
        o4[t] = bfr(o);
        if (c4 < 2) os[t * HD + myrow] = o4[t];
      }
      if constexpr (!WriteMatrices) {
        // the rows' updates for k_snap: 16 lanes, 16 rows, two whole lines
        if (c4 < 2) *reinterpret_cast<float4*>(p.ddl + ((size_t)u * HD + myrow) * 4) = make_float4(d[0], d[1], d[2], d[3]);
      } else {
        if (p.st.matrix_pages[b] >= 0) {   // a padding request keeps nothing
          const Dests ds = request_dests(p.st, p.st.matrix_pages, p.st.matrix_checkpoint_pages, p.st.matrix_token_pages, b, 1);
          const float d_g = __shfl_sync(0xffffffffu, d[0], 4 * g), d_g8 = __shfl_sync(0xffffffffu, d[0], 4 * g + 1);
          uint8_t* const mbase = reinterpret_cast<uint8_t*>(const_cast<void*>(p.st.matrices));
          const int64_t pages[3] = {ds.tok[0], ds.check_t == 0 ? ds.check : -1, ds.live};
#pragma unroll
          for (int m = 0; m < 8; m++) {
            const float4 kn = *reinterpret_cast<const float4*>(vec + 16 * m + 4 * c4);
            const float4 r0 = make_float4(gd[0] * R0[m].x + d_g * kn.x * sk[0], gd[0] * R0[m].y + d_g * kn.y * sk[0],
                                          gd[0] * R0[m].z + d_g * kn.z * sk[0], gd[0] * R0[m].w + d_g * kn.w * sk[0]);
            const float4 r1 = make_float4(gd[0] * R1[m].x + d_g8 * kn.x * sk[0], gd[0] * R1[m].y + d_g8 * kn.y * sk[0],
                                          gd[0] * R1[m].z + d_g8 * kn.z * sk[0], gd[0] * R1[m].w + d_g8 * kn.w * sk[0]);
            const size_t col = ((size_t)hv * HD * HD + (size_t)(16 * warp + g) * HD + 16 * m + 4 * c4) * 4;
#pragma unroll
            for (int i = 0; i < 3; i++) {
              if (pages[i] < 0) continue;
              float* dst = reinterpret_cast<float*>(mbase + pages[i] + col);
              asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(r0.x), "f"(r0.y), "f"(r0.z), "f"(r0.w) : "memory");
              asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst + 8 * HD), "f"(r1.x), "f"(r1.y), "f"(r1.z), "f"(r1.w) : "memory");
            }
          }
        }
      }
    }
    // the warp's sums of squares of the outputs per token
#pragma unroll
    for (int t = 0; t < 4; t++) { const float sq = hlse::warp_reduce_sum(c4 < 2 ? o4[t] * o4[t] : 0.f); if (lane == 0) part[warp * 4 + t] = sq; }
    __syncthreads();
    if (k == 0) probe(p.tr, 3);
    // Gated RMS norm into the out-projection's operand: pack 8 consecutive channels via warp shuffles
    // so one thread per 8 writes a single coalesced 16-byte uint4 (8x fewer store transactions).
#pragma unroll
    for (int kq = 0; kq < 2; kq++) {
      const int i = tid + kq * GD_THREADS, t = i >> 7, v = i & 127;
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) tot += part[w * 4 + t];
      const float y = t < p.span ? (os[t * HD + v] * rsqrtf(tot * (1.0f / HD) + RMS_EPS) * gw * sigmoidf_(kq ? zc1 : zc0)) : 0.f;
      const float y_hi = __shfl_xor_sync(0xffffffffu, y, 1);
      const uint32_t p0 = pack_bf2(y, y_hi);
      const uint32_t p1 = __shfl_xor_sync(0xffffffffu, p0, 2);
      const uint32_t p2 = __shfl_xor_sync(0xffffffffu, p0, 4);
      const uint32_t p3 = __shfl_xor_sync(0xffffffffu, p1, 4);
      if (t < p.span && (lane & 7) == 0) {
        const int tok = b * p.span + t, wo = tok / p.NWo, no = tok - wo * p.NWo, kb = hv * 16 + (v >> 3);
        *reinterpret_cast<uint4*>(p.oop + (((size_t)wo * (Z_DIM / 8) + kb) * p.NWo + no) * 16) = make_uint4(p0, p1, p2, p3);
      }
    }
    __syncthreads();   // the work area is free for the next unit
  }
  probe(p.tr, 7);
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

// =============================================================================================
// What k_gdn leaves to do, beside the stages that follow or after them (none of them reads the states):
// each request's convolution windows and state matrices after its positions. Position t's state is
// decay_t * (position t-1's state) + update_t k_t^T, row by row from the request's live state: what the
// closed form in k_gdn stands for. The state after position t goes to the request's token page when the
// step keeps one (a verification), to its checkpoint page when t ends at the checkpoint's position, and
// the state after its last position to its live page. A few warps per SM, each on chunks of 16 rows; a
// lane owns four columns, so a warp's store is one whole row (four cache lines, no read of the lines
// first), with the cache-streaming hint: faster, and it displaces less of L2.
// A chunk's 16 source rows are loaded before any of its stores, so the live page, source and destination
// at once, is safe; a thread reads a channel's window before it overwrites it.
// =============================================================================================
struct SnapP {
  const float* acc;              // in-projection sums (fp32 when !inproj_bf16; bf16 [T][CONV_DIM] when inproj_bf16)
  States st;                     // the requests' states
  const float* snk;              // normalized keys, [B * VH units][4 positions][128]
  const float* dscal;            // [B * VH][8]: decay[4]
  const float* ddl;              // [B * VH units][128 rows][4 positions]
  uint32_t* next;                // the next unclaimed 16-row chunk (cleared by k_gdn)
  int B, span, acc_stride;
  int matrices;                  // write the matrices too (else k_gdn wrote them)
  int inproj_bf16;               // 1: p.acc holds compact bf16 [T][CONV_DIM] written by k_gdn
  Trace tr;
};
constexpr int SNAP_MAXW = 8, SNAP_CLAIM = 2;   // chunks a warp claims at a time (finer tail balance)
#ifndef SNAP_RB
#define SNAP_RB 4   // rows loaded together (2 KB contiguous burst per warp)
#endif
__device__ __forceinline__ void st_cs_f4(float* p, const float4& v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// Per-warp uniform chunk metadata kept in shared memory.
struct SnapWarpMeta {
  const float* src;
  float* dtok[SPAN_MAX];
  float* dcheck;
  float* dlive;
  float dec[SPAN_MAX];
  int check_t;
  int n;                         // the request's own positions of the step (`Dests::n`)
  int fast4;
  int skip;
};

__global__ void __maxnreg__(96) k_snap(const __grid_constant__ SnapP p) {
#if GDN_TARGET
  __shared__ SnapWarpMeta wmeta[SNAP_MAXW];
  trace_start(p.tr);
  // In the chain the next stage stages its weights beside this kernel; what this kernel reads is complete once its
  // predecessor is (a no-op when it is launched without programmatic dependence).
  pdl_launch();
  asm volatile("" ::: "memory");
  hlse::pdl_wait();
  asm volatile("" ::: "memory");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, span = p.span;
  trace_wait(p.tr);
  // the windows: an item is 4 channels of a request
  {
    const int nitem = p.B * (CONV_DIM / 4);
    const int i0 = (int)((long long)blockIdx.x * nitem / gridDim.x), i1 = (int)((long long)(blockIdx.x + 1) * nitem / gridDim.x);
    uint8_t* const wbase = reinterpret_cast<uint8_t*>(const_cast<void*>(p.st.window));
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
      const int b = i / (CONV_DIM / 4), c = (i - b * (CONV_DIM / 4)) * 4;
      if (p.st.window_pages[b] < 0) continue;   // a padding request keeps nothing
      const Source src = request_source(p.st, b);
      const Dests d = request_dests(p.st, p.st.window_pages, p.st.window_checkpoint_pages, p.st.window_token_pages, b, span);
      // Keep the 6 needed window words (w1..w6; row 0 is evicted after position 0) in scalar registers
      // so there is no runtime-indexed array and 0 B stack frame.
      const uint2 w1 = src.window ? *reinterpret_cast<const uint2*>(src.window + ((size_t)CONV_DIM + c) * 2) : make_uint2(0, 0);
      const uint2 w2 = src.window ? *reinterpret_cast<const uint2*>(src.window + ((size_t)2 * CONV_DIM + c) * 2) : make_uint2(0, 0);
      auto load_in = [&](int t) -> uint2 {
        if (t >= span) return make_uint2(0, 0);
        if (p.inproj_bf16) {
          const uint16_t* bp = reinterpret_cast<const uint16_t*>(p.acc);
          return *reinterpret_cast<const uint2*>(bp + (size_t)(b * span + t) * CONV_DIM + c);
        }
        const float4 a = *reinterpret_cast<const float4*>(p.acc + (size_t)(b * span + t) * p.acc_stride + c);
        return make_uint2(pack_bf2(a.x, a.y), pack_bf2(a.z, a.w));
      };
      const uint2 w3 = load_in(0), w4 = load_in(1), w5 = load_in(2), w6 = load_in(3);
      auto put3 = [&](int64_t page, uint2 r0, uint2 r1, uint2 r2) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(wbase + page) + c;
        *reinterpret_cast<uint2*>(dst) = r0;
        *reinterpret_cast<uint2*>(dst + CONV_DIM) = r1;
        *reinterpret_cast<uint2*>(dst + 2 * CONV_DIM) = r2;
      };
      if (d.tok[0] >= 0) put3(d.tok[0], w1, w2, w3);
      if (d.check_t == 0) put3(d.check, w1, w2, w3);
      if (span > 1) {
        if (d.tok[1] >= 0) put3(d.tok[1], w2, w3, w4);
        if (d.check_t == 1) put3(d.check, w2, w3, w4);
      }
      if (span > 2) {
        if (d.tok[2] >= 0) put3(d.tok[2], w3, w4, w5);
        if (d.check_t == 2) put3(d.check, w3, w4, w5);
      }
      if (span > 3) {
        if (d.tok[3] >= 0) put3(d.tok[3], w4, w5, w6);
        if (d.check_t == 3) put3(d.check, w4, w5, w6);
      }
      // the live window is the one after the request's last own position, never one a padding position entered
      if (d.live >= 0) {
        if (d.n == 1) put3(d.live, w1, w2, w3);
        else if (d.n == 2) put3(d.live, w2, w3, w4);
        else if (d.n == 3) put3(d.live, w3, w4, w5);
        else put3(d.live, w4, w5, w6);
      }
    }
  }
  // The matrices. Chunks of 16 rows are claimed dynamically per warp from a shared counter.
  uint8_t* const mbase = reinterpret_cast<uint8_t*>(const_cast<void*>(p.st.matrices));
  const int nchunk = p.matrices ? p.B * VH * (HD / 16) : 0;
  SnapWarpMeta& wm = wmeta[warp];
  int cu = -1;
  float4 kk[SPAN_MAX];
  // the source rows of chunk c, or null for a zero state or a padding request
  auto chunk_src = [&](int c) -> const char* {
    const int u = c / (HD / 16), r = (c - u * (HD / 16)) * 16, b = u / VH, hv = u - b * VH;
    if (p.st.matrix_pages[b] < 0) return nullptr;
    const Source s = request_source(p.st, b);
    return s.matrices ? reinterpret_cast<const char*>(s.matrices) + ((size_t)hv * HD * HD + (size_t)r * HD) * 4 : nullptr;
  };
#pragma unroll 1
  for (;;) {
    uint32_t cl = 0;
    if (lane == 0) cl = atomicAdd(p.next, (uint32_t)SNAP_CLAIM);
    cl = __shfl_sync(0xffffffffu, cl, 0);
    if (cl >= (uint32_t)nchunk) break;
    const int c1 = min((int)cl + SNAP_CLAIM, nchunk);
#pragma unroll 1
    for (int c = (int)cl; c < c1; c++) {
      const int u = c / (HD / 16), r0 = (c - u * (HD / 16)) * 16;
      if (u != cu) {
        cu = u;
        const int b = u / VH, hv = u - b * VH;
        if (lane == 0) {
          const bool skip = p.st.matrix_pages[b] < 0;
          wm.skip = skip ? 1 : 0;
          if (!skip) {
            const Source s = request_source(p.st, b);
            const Dests d = request_dests(p.st, p.st.matrix_pages, p.st.matrix_checkpoint_pages, p.st.matrix_token_pages, b, span);
            const float4 d4 = *reinterpret_cast<const float4*>(p.dscal + (size_t)u * 8);
            wm.dec[0] = d4.x; wm.dec[1] = d4.y; wm.dec[2] = d4.z; wm.dec[3] = d4.w;
            const size_t head_off = (size_t)hv * HD * HD * 4;
            wm.src = s.matrices ? reinterpret_cast<const float*>(s.matrices + head_off) : nullptr;
#pragma unroll
            for (int t = 0; t < SPAN_MAX; t++) wm.dtok[t] = d.tok[t] >= 0 ? reinterpret_cast<float*>(mbase + d.tok[t] + head_off) : nullptr;
            wm.check_t = d.check_t;
            wm.n = d.n;
            wm.dcheck = d.check >= 0 ? reinterpret_cast<float*>(mbase + d.check + head_off) : nullptr;
            wm.dlive = d.live >= 0 ? reinterpret_cast<float*>(mbase + d.live + head_off) : nullptr;
            wm.fast4 = (span == 4 && wm.n == 4 && wm.dtok[0] && wm.dtok[1] && wm.dtok[2] && wm.dtok[3] && !wm.dcheck && !wm.dlive) ? 1 : 0;
          }
        }
        __syncwarp();
        if (!wm.skip) {
#pragma unroll
          for (int t = 0; t < SPAN_MAX; t++) kk[t] = *reinterpret_cast<const float4*>(p.snk + ((size_t)u * SPAN_MAX + t) * HD + 4 * lane);
        }
      }
      if (wm.skip) continue;
      if (c + 1 < c1) {
        const char* s2 = chunk_src(c + 1);
        if (s2) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"(s2 + lane * 256) : "memory");
          asm volatile("prefetch.global.L2 [%0];" :: "l"(s2 + lane * 256 + 128) : "memory");
        }
      }
      const float4 d = *reinterpret_cast<const float4*>(p.ddl + ((size_t)u * HD + r0 + (lane & 15)) * 4);
      const float* const src_l = wm.src ? wm.src + 4 * lane : nullptr;
      if (wm.fast4) {
        // Common verification path (span=4, live_last, no checkpoint): load 4 source rows up front, then
        // stream 4 consecutive rows (2 KB contiguous burst) to each position's page in order t=0..3.
#pragma unroll 1
        for (int j0 = 0; j0 < 16; j0 += SNAP_RB) {
          float4 st[SNAP_RB];
#pragma unroll
          for (int j = 0; j < SNAP_RB; j++)
            st[j] = src_l ? *reinterpret_cast<const float4*>(src_l + (size_t)(r0 + j0 + j) * HD) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int t = 0; t < 4; t++) {
            const float dec_t = wm.dec[t];
            float* const dst_t = wm.dtok[t] + 4 * lane;
            const float dt_src = t == 0 ? d.x : t == 1 ? d.y : t == 2 ? d.z : d.w;
#pragma unroll
            for (int j = 0; j < SNAP_RB; j++) {
              const float dt = __shfl_sync(0xffffffffu, dt_src, j0 + j);
              st[j].x = fmaf(dt, kk[t].x, dec_t * st[j].x);
              st[j].y = fmaf(dt, kk[t].y, dec_t * st[j].y);
              st[j].z = fmaf(dt, kk[t].z, dec_t * st[j].z);
              st[j].w = fmaf(dt, kk[t].w, dec_t * st[j].w);
              st_cs_f4(dst_t + (size_t)(r0 + j0 + j) * HD, st[j]);
            }
          }
        }
      } else {
#pragma unroll 1
        for (int j0 = 0; j0 < 16; j0 += SNAP_RB) {
          float4 st[SNAP_RB];
#pragma unroll
          for (int j = 0; j < SNAP_RB; j++)
            st[j] = src_l ? *reinterpret_cast<const float4*>(src_l + (size_t)(r0 + j0 + j) * HD) : make_float4(0.f, 0.f, 0.f, 0.f);
          // advance through the request's own positions only, so `st` ends as the state after position n - 1,
          // the live state
#pragma unroll
          for (int t = 0; t < SPAN_MAX; t++) {
            if (t < wm.n) {
              const float dec_t = wm.dec[t];
              float* const dtok_t = wm.dtok[t] ? wm.dtok[t] + 4 * lane : nullptr;
              float* const dchk_t = (t == wm.check_t && wm.dcheck) ? wm.dcheck + 4 * lane : nullptr;
              const float dt_src = t == 0 ? d.x : t == 1 ? d.y : t == 2 ? d.z : d.w;
#pragma unroll
              for (int j = 0; j < SNAP_RB; j++) {
                const float dt = __shfl_sync(0xffffffffu, dt_src, j0 + j);
                const size_t row = (size_t)(r0 + j0 + j) * HD;
                st[j].x = fmaf(dt, kk[t].x, dec_t * st[j].x);
                st[j].y = fmaf(dt, kk[t].y, dec_t * st[j].y);
                st[j].z = fmaf(dt, kk[t].z, dec_t * st[j].z);
                st[j].w = fmaf(dt, kk[t].w, dec_t * st[j].w);
                if (dtok_t) st_cs_f4(dtok_t + row, st[j]);
                if (dchk_t) st_cs_f4(dchk_t + row, st[j]);
              }
            }
          }
          if (wm.dlive) {
            float* const dlive_l = wm.dlive + 4 * lane;
#pragma unroll
            for (int j = 0; j < SNAP_RB; j++) st_cs_f4(dlive_l + (size_t)(r0 + j0 + j) * HD, st[j]);
          }
        }
      }
    }
  }
  trace_end(p.tr);
#endif
}

// =============================================================================================
// All-reduce over the GPUs: this rank's partial (fp32 sums) is rounded to bf16 and stored through the
// multicast address into slot[rank] of every GPU; each thread then waits for its item in all RANKS
// slots, sums them in rank order (the same order, and so the same bits, on every rank) and re-arms
// the slots (-0.0 means "not arrived").
// An item is (token, 8 consecutive elements); a thread sends and receives the same items.
// =============================================================================================
struct ArP {
  const float* acc;        // acc[token * acc_stride + d] (attention output if !split_nsm, or shared expert output)
  const float* routed;     // routed_k > 0: FP32 [T][routed_k][HIDDEN]; split_nsm > 0: FP32 outproj split-K partials
  int routed_k;            // 0 for attention; NPART * 10 (split parts) or 10 (whole experts) for MoE
  int split_nsm, split_nw, split_nwin;   // > 0: reduce outproj split-K partials directly in k_allreduce(0)
  uint8_t* mc;             // multicast base of this all-reduce's area: [RANKS][T_MAX][2560] bf16
  uint8_t* uc;             // this rank's copy of the area
  uint16_t* out;           // [T][2560] bf16
  int acc_stride, T, rank, live;
  const uint32_t* exp_done;   // non-null when S_SHARED overlapped S_EXPERT: wait until *exp_done == exp_grid
  uint32_t exp_grid;
  Sync sy;
  Trace tr;
};
constexpr int AR_THREADS = 640;
constexpr size_t AR_SLOT = (size_t)T_MAX * HIDDEN * 2;

__device__ __forceinline__ uint32_t canon_bf16x2(uint32_t w) {   // -0.0 is the sentinel: send +0.0 instead
  if ((w & 0xFFFF) == 0x8000) w &= 0xFFFF0000u;
  if ((w >> 16) == 0x8000) w &= 0x0000FFFFu;
  return w;
}
// Exact SWAR 16-bit sentinel (-0.0bf16 = 0x8000) detector across all 8 lanes of a uint4.
__device__ __forceinline__ bool has_sentinel(uint4 v) {
  const uint32_t y0 = v.x ^ 0x80008000u, y1 = v.y ^ 0x80008000u, y2 = v.z ^ 0x80008000u, y3 = v.w ^ 0x80008000u;
  const uint32_t m = ((y0 - 0x00010001u) & ~y0) | ((y1 - 0x00010001u) & ~y1) |
                     ((y2 - 0x00010001u) & ~y2) | ((y3 - 0x00010001u) & ~y3);
  return (m & 0x80008000u) != 0u;
}
__device__ __forceinline__ void mc_st_v4(void* a, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
               :: "l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_sys_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_gpu_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// The ranks' shares of one bf16 pair summed in rank order, ((w[0] + w[1]) + w[2]) + ..., in fp32.
__device__ __forceinline__ uint32_t sum_bf16x2(const uint32_t (&w)[RANKS]) {
  float lo = bf_lo(w[0]), hi = bf_hi(w[0]);
#pragma unroll
  for (int r = 1; r < RANKS; r++) { lo += bf_lo(w[r]); hi += bf_hi(w[r]); }
  return pack_bf2(lo, hi);
}

__device__ __forceinline__ void allreduce_body(const ArP& p) {
#if GDN_TARGET
  trace_start(p.tr);
  pdl_launch();
  pdl_wait();
  if (p.exp_done) {
    if (threadIdx.x == 0) {
      uint32_t v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.exp_done) : "memory");
      } while (v != p.exp_grid);
    }
    __syncthreads();
  }
  trace_wait(p.tr);
  const int nitem = p.T * (HIDDEN / 8);
  const int i0 = (int)((long long)blockIdx.x * nitem / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nitem / gridDim.x);
  const uint4 arm = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
  for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
    const int t = i / (HIDDEN / 8), v = i - t * (HIDDEN / 8);
    float4 a, b;
    if (p.split_nsm > 0) {
      const int ncell = (HIDDEN / 128) * p.split_nwin;
      const int base = p.split_nsm / ncell, extra = p.split_nsm % ncell;
      const int g = v >> 4, rr = (v & 15) * 8;
      const int w = t / p.split_nw, tok = t - w * p.split_nw;
      const int cell = g * p.split_nwin + w;
      const int parts = cell < extra ? (base + 1) : base;
      const int cta0 = cell < extra ? cell * (base + 1) : extra * (base + 1) + (cell - extra) * base;
      const size_t cta_stride = (size_t)p.split_nw * 128;
      const float* pb = p.routed + (size_t)cta0 * cta_stride + (size_t)tok * 128 + rr;
      float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = make_float4(0.f, 0.f, 0.f, 0.f);
      int k = 0;
      for (; k + 1 < parts; k += 2) {
        const float4 r0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
        const float4 r1 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride + 4);
        const float4 r2 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride);
        const float4 r3 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride + 4);
        a0.x += r0.x; a0.y += r0.y; a0.z += r0.z; a0.w += r0.w;
        b0.x += r1.x; b0.y += r1.y; b0.z += r1.z; b0.w += r1.w;
        a1.x += r2.x; a1.y += r2.y; a1.z += r2.z; a1.w += r2.w;
        b1.x += r3.x; b1.y += r3.y; b1.z += r3.z; b1.w += r3.w;
      }
      if (k < parts) {
        const float4 r0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
        const float4 r1 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride + 4);
        a0.x += r0.x; a0.y += r0.y; a0.z += r0.z; a0.w += r0.w;
        b0.x += r1.x; b0.y += r1.y; b0.z += r1.z; b0.w += r1.w;
      }
      a.x = a0.x + a1.x; a.y = a0.y + a1.y; a.z = a0.z + a1.z; a.w = a0.w + a1.w;
      b.x = b0.x + b1.x; b.y = b0.y + b1.y; b.z = b0.z + b1.z; b.w = b0.w + b1.w;
    } else {
      const float* src = p.acc + (size_t)t * p.acc_stride + v * 8;
      a = *reinterpret_cast<const float4*>(src); b = *reinterpret_cast<const float4*>(src + 4);
      if (p.routed_k > 0) {
        const float* rb = p.routed + (size_t)t * p.routed_k * HIDDEN + v * 8;
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = make_float4(0.f, 0.f, 0.f, 0.f);
        int k = 0;
        for (; k + 1 < p.routed_k; k += 2) {
          const float4 r0 = *reinterpret_cast<const float4*>(rb + (size_t)k * HIDDEN);
          const float4 r1 = *reinterpret_cast<const float4*>(rb + (size_t)k * HIDDEN + 4);
          const float4 r2 = *reinterpret_cast<const float4*>(rb + (size_t)(k + 1) * HIDDEN);
          const float4 r3 = *reinterpret_cast<const float4*>(rb + (size_t)(k + 1) * HIDDEN + 4);
          a0.x += r0.x; a0.y += r0.y; a0.z += r0.z; a0.w += r0.w;
          b0.x += r1.x; b0.y += r1.y; b0.z += r1.z; b0.w += r1.w;
          a1.x += r2.x; a1.y += r2.y; a1.z += r2.z; a1.w += r2.w;
          b1.x += r3.x; b1.y += r3.y; b1.z += r3.z; b1.w += r3.w;
        }
        if (k < p.routed_k) {
          const float4 r0 = *reinterpret_cast<const float4*>(rb + (size_t)k * HIDDEN);
          const float4 r1 = *reinterpret_cast<const float4*>(rb + (size_t)k * HIDDEN + 4);
          a0.x += r0.x; a0.y += r0.y; a0.z += r0.z; a0.w += r0.w;
          b0.x += r1.x; b0.y += r1.y; b0.z += r1.z; b0.w += r1.w;
        }
        a.x += (a0.x + a1.x); a.y += (a0.y + a1.y); a.z += (a0.z + a1.z); a.w += (a0.w + a1.w);
        b.x += (b0.x + b1.x); b.y += (b0.y + b1.y); b.z += (b0.z + b1.z); b.w += (b0.w + b1.w);
      }
    }
    uint4 mine = make_uint4(canon_bf16x2(pack_bf2(a.x, a.y)), canon_bf16x2(pack_bf2(a.z, a.w)), canon_bf16x2(pack_bf2(b.x, b.y)), canon_bf16x2(pack_bf2(b.z, b.w)));
    if (p.live) {
      mc_st_v4(p.mc + (size_t)p.rank * AR_SLOT + (size_t)i * 16, mine);
      uint8_t* const ubase = p.uc + (size_t)i * 16;
      // Every slot read once, then only the slots still armed (bit r of `pend`) until each arrived.
      uint4 w[RANKS];
      uint32_t pend = 0u;
#pragma unroll
      for (int r = 0; r < RANKS; r++) {
        w[r] = ld_sys_v4(ubase + r * AR_SLOT);
        pend |= has_sentinel(w[r]) ? 1u << r : 0u;
      }
      while (pend != 0u) {
#pragma unroll
        for (int r = 0; r < RANKS; r++) {
          if (pend & (1u << r)) { w[r] = ld_sys_v4(ubase + r * AR_SLOT); if (!has_sentinel(w[r])) pend &= ~(1u << r); }
        }
      }
      uint32_t x[RANKS], y[RANKS], z[RANKS], v[RANKS];
#pragma unroll
      for (int r = 0; r < RANKS; r++) { x[r] = w[r].x; y[r] = w[r].y; z[r] = w[r].z; v[r] = w[r].w; }
      const uint4 res = make_uint4(sum_bf16x2(x), sum_bf16x2(y), sum_bf16x2(z), sum_bf16x2(v));
      *reinterpret_cast<uint4*>(p.out + (size_t)i * 8) = res;
#pragma unroll
      for (int r = 0; r < RANKS; r++) st_gpu_v4(ubase + r * AR_SLOT, arm);
    } else {
      *reinterpret_cast<uint4*>(p.out + (size_t)i * 8) = mine;
    }
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
}

__global__ void __launch_bounds__(320, 1) k_allreduce(const __grid_constant__ ArP p) { allreduce_body(p); }
__global__ void __maxnreg__(64) k_allreduce_wide(const __grid_constant__ ArP p) { allreduce_body(p); }

// =============================================================================================
// Routing: top 10 of 512 router logits, softmax, the per-expert token lists, the MoE input quantized
// to NVFP4 (one compact row per token), and the shared expert's intermediate.
// Two tokens per CTA pass: a warp routes each, 160 threads quantize a 16-element block each, and threads take
// the shared expert's ED channels.
// =============================================================================================
struct RouteP {
  const float* acc;          // router sums when split_nsm == 0: acc[token * acc_stride + row]
  const float* part_buf;     // router split-K partials when split_nsm > 0
  const uint8_t* binop;      // MoE input [window][320][NWb][16 B]
  int NWb;                   // its token window
  uint32_t* cnt;             // [512] tokens per expert, zero at entry
  uint2* list_pack;          // [512][T_MAX]: {.x = tok | (slot << 16), .y = float_bits(w)} in kL.list_tok+list_w
  int32_t* sel;              // out: [T][10] the token's experts
  float* selw;               // out: [T][10] their routing weights times the experts' output scales
  float2* sela;              // out: [T][10] the experts' GEMM1 output scales of their gate and up rows
  const float2* alpha1;      // [512] per expert: GEMM1 output scales of its gate and up rows
  const float* alpha2;       // [512] per expert: GEMM2 output scale
  const float* scales;       // the experts' activation scales: [0] their input's, [1] their intermediate's
  uint8_t* xq;               // out: [T][XQ_ROW] quantized MoE input
  uint8_t* shop;             // out: shared intermediate, operand layout [window][ED / 8][NWs][16 B]
  float* gsh;                // out: sigmoid(shared-expert gate) per token
  Zero z;                    // accumulator slice of the kernels after this one to clear
  int acc_stride, T, N, NWs;
  int split_nsm, split_nw, split_nw_log2, split_nwin, split_base, split_extra;
  // Up to 4 tokens (`fsh`) the shared expert's down projection is done here, without tensor cores, and there is no
  // kernel for it: every CTA takes its share of the 2560 output rows for all tokens, a warp per token whose lanes
  // hold the token's ED intermediate values (8 a lane), and adds the gated result to the experts' accumulators.
  int fsh;
  const uint16_t* shrows;    // shared down projection, [2560][ED] bf16
  float* accx;               // the experts' accumulators: accx[token * acc_stride + row]
  Sync sy;
  Trace tr;
};
constexpr int R_THREADS = 256;

// One warp (32 lanes) reduces one 128-row group `g` (0..ROUTER_GROUPS - 1) of token `t` across router's split-K
// partials into 4 consecutive floats per lane (exact 2-way order, #pragma unroll 1 keeps SASS tiny).
__device__ __forceinline__ float4 route_reduce_group(const RouteP& p, int t, int g, int lane) {
  if (p.split_nsm <= 0) {
    const int r0 = g * 128 + lane * 4;
    if (r0 + 3 < ROUTER_ROWS) return *reinterpret_cast<const float4*>(p.acc + (size_t)t * p.acc_stride + r0);
    if (r0 < ROUTER_ROWS) return make_float4(p.acc[(size_t)t * p.acc_stride + r0], 0.f, 0.f, 0.f);
    return make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int w = t >> p.split_nw_log2, tok = t & (p.split_nw - 1);
  const int cell = g * p.split_nwin + w;
  const int parts = cell < p.split_extra ? (p.split_base + 1) : p.split_base;
  const int cta0 = cell < p.split_extra ? cell * (p.split_base + 1)
                                        : p.split_extra * (p.split_base + 1) + (cell - p.split_extra) * p.split_base;
  const size_t cta_stride = (size_t)p.split_nw * 128;
  const float* pb = p.part_buf + (size_t)cta0 * cta_stride + (size_t)tok * 128 + lane * 4;
  float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = make_float4(0.f, 0.f, 0.f, 0.f);
  int k = 0;
#pragma unroll 1
  for (; k + 3 < parts; k += 4) {
    const float4 r0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
    const float4 r1 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride);
    const float4 r2 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 2) * cta_stride);
    const float4 r3 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 3) * cta_stride);
    s0.x += r0.x; s0.y += r0.y; s0.z += r0.z; s0.w += r0.w;
    s1.x += r1.x; s1.y += r1.y; s1.z += r1.z; s1.w += r1.w;
    s0.x += r2.x; s0.y += r2.y; s0.z += r2.z; s0.w += r2.w;
    s1.x += r3.x; s1.y += r3.y; s1.z += r3.z; s1.w += r3.w;
  }
  for (; k + 1 < parts; k += 2) {
    const float4 r0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
    const float4 r1 = *reinterpret_cast<const float4*>(pb + (size_t)(k + 1) * cta_stride);
    s0.x += r0.x; s0.y += r0.y; s0.z += r0.z; s0.w += r0.w;
    s1.x += r1.x; s1.y += r1.y; s1.z += r1.z; s1.w += r1.w;
  }
  if (k < parts) {
    const float4 r0 = *reinterpret_cast<const float4*>(pb + (size_t)k * cta_stride);
    s0.x += r0.x; s0.y += r0.y; s0.z += r0.z; s0.w += r0.w;
  }
  return make_float4(s0.x + s1.x, s0.y + s1.y, s0.z + s1.z, s0.w + s1.w);
}

// Quantize one 16-element BF16 block (v0, v1) into 8 B of exact IEEE E2M1 codes + 1 E4M3 scale byte.
// Uses a rolled 4-pair loop over scalar uint32_t lanes (0 B stack, 1 copy of IEEE div.rn.f32 instead of 16).
__device__ __forceinline__ void route_quant_block(const uint4 v0, const uint4 v1, float a13, uint8_t* dst, int blk) {
  float amax = 0.f;
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.x)), fabsf(bf_hi(v0.x))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.y)), fabsf(bf_hi(v0.y))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.z)), fabsf(bf_hi(v0.z))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v0.w)), fabsf(bf_hi(v0.w))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.x)), fabsf(bf_hi(v1.x))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.y)), fabsf(bf_hi(v1.y))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.z)), fabsf(bf_hi(v1.z))));
  amax = fmaxf(amax, fmaxf(fabsf(bf_lo(v1.w)), fabsf(bf_hi(v1.w))));
  const uint32_t sb = e4m3_byte(fminf(amax / 6.0f / a13, 448.0f));
  const float inv = q_inv(fmaxf(e4m3_float((uint8_t)sb), 1e-20f) * a13);
  uint32_t q0 = 0u, q1 = 0u;
#pragma unroll 1
  for (int p = 0; p < 4; p++) {
    const uint32_t wa = (p == 0) ? v0.x : (p == 1) ? v0.y : (p == 2) ? v0.z : v0.w;
    const uint32_t wb = (p == 0) ? v1.x : (p == 1) ? v1.y : (p == 2) ? v1.z : v1.w;
    q0 |= q_code2(bf_lo(wa), bf_hi(wa), inv) << (8 * p);
    q1 |= q_code2(bf_lo(wb), bf_hi(wb), inv) << (8 * p);
  }
  *reinterpret_cast<uint2*>(dst + blk * 8) = make_uint2(q0, q1);
  dst[HIDDEN / 2 + blk] = (uint8_t)sb;
}

// Templated on FuseSh:
// - FuseSh=false (T > 4): 256 threads, <= 68 regs/thr, 2 CTAs/SM -> BS=64 runs 256 CTAs (1 token/CTA!)
//   and co-locates cleanly with k_snap + k_expert.
// - FuseSh=true (T <= 4): S_ROUTER is reduced once into p.acc (split_nsm == 0) so all CTAs read p.acc
//   directly without redundant split-K re-reductions; warps 4..7 run shw in parallel with warp 0 + warps 1..3.
template <bool FuseSh>
__global__ void __launch_bounds__(R_THREADS, FuseSh ? 1 : 2) k_route(const __grid_constant__ RouteP p) {
#if GDN_TARGET
  HLSE_PDL_CONSTANT(p, scales);  // a weight, read before the wait
  __shared__ float rbuf[ROUTER_GROUPS * 128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  trace_start(p.tr);
  pdl_launch();
  // Pre-wait: immutable weights only (quantization scale and, for FuseSh, this CTA's shrows slice).
  const float a13 = p.scales[0];
  const int sr0 = FuseSh ? (int)((uint32_t)blockIdx.x * (uint32_t)HIDDEN / (uint32_t)gridDim.x) : 0;
  const int sr1 = FuseSh ? (int)((uint32_t)(blockIdx.x + 1) * (uint32_t)HIDDEN / (uint32_t)gridDim.x) : 0;
  if constexpr (FuseSh) {
    if (tid == 0 && sr1 > sr0) bulk_prefetch_l2(p.shrows + (size_t)sr0 * ED, (uint32_t)(sr1 - sr0) * ED * 2);
  }
  pdl_wait();
  trace_wait(p.tr);
  zero_slice(p.z);   // a write: after the wait

  if constexpr (FuseSh) {
    // Warps 4..7 run fused shared expert down-proj for tokens 0..T-1 in parallel with warp 0 (routing)
    // and warps 1..3 (xq quantize) on CTAs 0..T-1. Zero __syncthreads() needed because p.acc is already reduced.
    if (warp >= 4 && warp - 4 < p.T) {
      const int tt = warp - 4;
      const float* acc_t = p.acc + (size_t)tt * p.acc_stride;
      float h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const float gs = sigmoidf_(acc_t[NE + 2 * ED]);
      if (lane < ED / 8) {
        const float4 g0 = *reinterpret_cast<const float4*>(acc_t + NE + 8 * lane);
        const float4 g1 = *reinterpret_cast<const float4*>(acc_t + NE + 8 * lane + 4);
        const float4 u0 = *reinterpret_cast<const float4*>(acc_t + NE + ED + 8 * lane);
        const float4 u1 = *reinterpret_cast<const float4*>(acc_t + NE + ED + 8 * lane + 4);
        const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        const float uv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = bfr(siluf_(gv[j]) * uv[j]);
      }
#pragma unroll 1
      for (int r = sr0; r < sr1; r += 4) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; i++) w[i] = lane < ED / 8 ? *reinterpret_cast<const uint4*>(p.shrows + (size_t)min(r + i, sr1 - 1) * ED + 8 * lane) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float wf[8], sacc = 0.f;
          UNPACK8(w[i], wf);
#pragma unroll
          for (int j = 0; j < 8; j++) sacc += h[j] * wf[j];
          sacc = hlse::warp_reduce_sum(sacc);
          if (lane == 0 && r + i < sr1) p.accx[(size_t)tt * p.acc_stride + r + i] = sacc * gs;
        }
      }
    } else if ((int)blockIdx.x < 2 * p.T) {
      const int bid = (int)blockIdx.x;
      const int t = bid < p.T ? bid : (bid - p.T);
      if (bid < p.T && warp == 0) {
        const float* acc_t = p.acc + (size_t)t * p.acc_stride;
        float lv[16];
#pragma unroll
        for (int tile = 0; tile < 4; tile++) {
          const float4 v = *reinterpret_cast<const float4*>(acc_t + tile * 128 + lane * 4);
          lv[4 * tile + 0] = v.x; lv[4 * tile + 1] = v.y; lv[4 * tile + 2] = v.z; lv[4 * tile + 3] = v.w;
        }
        probe(p.tr, 1);
        float my_v = -INFINITY;
        int my_e = 0;
        uint32_t taken = 0u;
        float m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY; int i1 = 0, i2 = 0, i3 = 0;
        bool need_top3 = true;
#pragma unroll 1
        for (int r = 0; r < TOPK; r++) {
          if (__any_sync(0xffffffffu, need_top3)) {
            if (need_top3) {
              m1 = m2 = m3 = -INFINITY; i1 = i2 = i3 = 0;
#pragma unroll
              for (int j = 0; j < 16; j++) {
                const float x = ((taken >> j) & 1u) ? -INFINITY : lv[j];
                const bool c1 = x > m1, c2 = x > m2, c3 = x > m3;
                m3 = c2 ? m2 : c3 ? x : m3; i3 = c2 ? i2 : c3 ? j : i3;
                m2 = c1 ? m1 : c2 ? x : m2; i2 = c1 ? i1 : c2 ? j : i2;
                m1 = c1 ? x : m1; i1 = c1 ? j : i1;
              }
              need_top3 = false;
            }
          }
          float bm = m1;
#pragma unroll
          for (int o = 16; o; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
          const uint32_t mask = __ballot_sync(0xffffffffu, m1 == bm);
          int wl = __ffs(mask) - 1;
          int best_e = ((i1 >> 2) << 7) | (lane << 2) | (i1 & 3);
          if (__popc(mask) > 1) {
            int me = (m1 == bm) ? best_e : 1024;
#pragma unroll
            for (int o = 16; o; o >>= 1) me = min(me, __shfl_xor_sync(0xffffffffu, me, o));
            wl = __ffs(__ballot_sync(0xffffffffu, best_e == me)) - 1;
            best_e = me;
          } else {
            best_e = __shfl_sync(0xffffffffu, best_e, wl);
          }
          if (lane == r) { my_v = bm; my_e = best_e; }
          if (r + 1 < TOPK && lane == wl) {
            taken |= 1u << i1; m1 = m2; i1 = i2; m2 = m3; i2 = i3; m3 = -INFINITY;
            need_top3 = (m1 == -INFINITY && taken != 0xFFFFu);
          }
        }
        probe(p.tr, 3);
        const float top0_v = __shfl_sync(0xffffffffu, my_v, 0);
        const float w = lane < TOPK ? __expf(my_v - top0_v) : 0.f;
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < TOPK; r++) sum += __shfl_sync(0xffffffffu, w, r);
        if (lane < TOPK) {
          const int e = my_e;
          const float2 a1 = p.alpha1[e];
          const float a2 = p.alpha2[e];
          const uint32_t pos = atomicAdd(p.cnt + e, 1u);
          p.list_pack[(size_t)e * T_MAX + pos] = make_uint2((uint32_t)t | ((uint32_t)(t * TOPK + lane) << 16), __float_as_uint(w / sum));
          p.sel[t * TOPK + lane] = e;
          p.selw[t * TOPK + lane] = w / sum * a2;
          p.sela[t * TOPK + lane] = a1;
        }
        probe(p.tr, 4);
      } else if (warp >= 1 && warp < 4) {
        // Spread each token's 160 xq blocks across 2 CTAs (80 blocks/CTA -> single pass).
        const int blk = (bid < p.T ? 0 : 80) + (tid - 32);
        if (blk < (bid < p.T ? 80 : HIDDEN / 16)) {
          const int wb = t >> p.split_nw_log2, nb = t & (p.NWb - 1);
          const uint4 v0 = *reinterpret_cast<const uint4*>(p.binop + (((size_t)wb * (HIDDEN / 8) + 2 * blk) * p.NWb + nb) * 16);
          const uint4 v1 = *reinterpret_cast<const uint4*>(p.binop + (((size_t)wb * (HIDDEN / 8) + 2 * blk + 1) * p.NWb + nb) * 16);
          route_quant_block(v0, v1, a13, p.xq + (size_t)t * XQ_ROW, blk);
        }
      }
    }
  } else {
  // Per-token loop (!FuseSh, T > 4): a warp a 128-row group cooperatively reduces router split-K partials into SMEM
  // rbuf[0, ROUTER_ROWS), then warp 0 routes top-10, warps 1..5 quantize xq, and warps 6..7 write the shared-expert
  // intermediate in parallel.
#pragma unroll 1
  for (int t = (int)blockIdx.x; t < p.T; t += (int)gridDim.x) {
    if (warp < ROUTER_GROUPS) {
      *reinterpret_cast<float4*>(rbuf + warp * 128 + lane * 4) = route_reduce_group(p, t, warp, lane);
    }
    __syncthreads();
    if (t == (int)blockIdx.x) probe(p.tr, 1);

    if (warp == 0) {
      // Exact 32-bit FP32 top-10 with lowest-index tie-breaking (half the registers and shuffles of 64-bit).
      float lv[16];
#pragma unroll
      for (int tile = 0; tile < 4; tile++) {
        const float4 v = *reinterpret_cast<const float4*>(rbuf + tile * 128 + lane * 4);
        lv[4 * tile + 0] = v.x; lv[4 * tile + 1] = v.y; lv[4 * tile + 2] = v.z; lv[4 * tile + 3] = v.w;
      }
      float my_v = -INFINITY;
      int my_e = 0;
      uint32_t taken = 0u;
      float m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY; int i1 = 0, i2 = 0, i3 = 0;
      bool need_top3 = true;
#pragma unroll 1
      for (int r = 0; r < TOPK; r++) {
        if (__any_sync(0xffffffffu, need_top3)) {
          if (need_top3) {
            m1 = m2 = m3 = -INFINITY; i1 = i2 = i3 = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
              const float x = ((taken >> j) & 1u) ? -INFINITY : lv[j];
              const bool c1 = x > m1, c2 = x > m2, c3 = x > m3;
              m3 = c2 ? m2 : c3 ? x : m3; i3 = c2 ? i2 : c3 ? j : i3;
              m2 = c1 ? m1 : c2 ? x : m2; i2 = c1 ? i1 : c2 ? j : i2;
              m1 = c1 ? x : m1; i1 = c1 ? j : i1;
            }
            need_top3 = false;
          }
        }
        float bm = m1;
#pragma unroll
        for (int o = 16; o; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        const uint32_t mask = __ballot_sync(0xffffffffu, m1 == bm);
        int wl = __ffs(mask) - 1;
        int best_e = ((i1 >> 2) << 7) | (lane << 2) | (i1 & 3);
        if (__popc(mask) > 1) {
          int me = (m1 == bm) ? best_e : 1024;
#pragma unroll
          for (int o = 16; o; o >>= 1) me = min(me, __shfl_xor_sync(0xffffffffu, me, o));
          wl = __ffs(__ballot_sync(0xffffffffu, best_e == me)) - 1;
          best_e = me;
        } else {
          best_e = __shfl_sync(0xffffffffu, best_e, wl);
        }
        if (lane == r) { my_v = bm; my_e = best_e; }
        if (r + 1 < TOPK && lane == wl) {
          taken |= 1u << i1;
          m1 = m2; i1 = i2;
          m2 = m3; i2 = i3;
          m3 = -INFINITY;
          need_top3 = (m1 == -INFINITY && taken != 0xFFFFu);
        }
      }
      if (t == (int)blockIdx.x) probe(p.tr, 3);
      const float top0_v = __shfl_sync(0xffffffffu, my_v, 0);
      const float w = lane < TOPK ? __expf(my_v - top0_v) : 0.f;
      float sum = 0.f;
#pragma unroll
      for (int r = 0; r < TOPK; r++) sum += __shfl_sync(0xffffffffu, w, r);
      if (lane < TOPK) {
        const int e = my_e;
        const float2 a1 = p.alpha1[e];
        const float a2 = p.alpha2[e];
        const uint32_t pos = atomicAdd(p.cnt + e, 1u);
        p.list_pack[(size_t)e * T_MAX + pos] = make_uint2((uint32_t)t | ((uint32_t)(t * TOPK + lane) << 16), __float_as_uint(w / sum));
        p.sel[t * TOPK + lane] = e;
        p.selw[t * TOPK + lane] = w / sum * a2;
        p.sela[t * TOPK + lane] = a1;
      }
      if (t == (int)blockIdx.x) probe(p.tr, 4);
    } else if (tid < 192) {
      // Warps 1..5 (160 threads): a 16-element block's E4M3 scale and exact reference E2M1 codes.
      const int blk = tid - 32;
      const int wb = t >> p.split_nw_log2, nb = t & (p.NWb - 1);
      const uint4 v0 = *reinterpret_cast<const uint4*>(p.binop + (((size_t)wb * (HIDDEN / 8) + 2 * blk) * p.NWb + nb) * 16);
      const uint4 v1 = *reinterpret_cast<const uint4*>(p.binop + (((size_t)wb * (HIDDEN / 8) + 2 * blk + 1) * p.NWb + nb) * 16);
      route_quant_block(v0, v1, a13, p.xq + (size_t)t * XQ_ROW, blk);
    } else if constexpr (!FuseSh) {
      // Warps 6..7 (64 threads): shared-expert gate/up straight from SMEM rbuf[NE, ROUTER_ROWS).
      const int w = t / p.NWs, n = t - w * p.NWs;
      const size_t shop_base = (size_t)w * (ED / 8);
      for (int ch = tid - 192; ch < ED; ch += 64) {
        const float h = siluf_(rbuf[NE + ch]) * rbuf[NE + ED + ch];
        reinterpret_cast<uint16_t*>(p.shop + ((shop_base + (ch >> 3)) * p.NWs + n) * 16)[ch & 7] = f2bf(h);
      }
      if (tid == 192) p.gsh[t] = sigmoidf_(rbuf[NE + 2 * ED]);
    }
    if (t + (int)gridDim.x < p.T) __syncthreads();
  }
  }
  stage_done(p.sy);
  trace_end(p.tr);
#endif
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
// four ranks, 16 at eight) are zero rows, columns and scales (`pack.cu`) whose quantized intermediate epilogue 1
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
  const uint8_t* w13;        // per expert W13_E bytes: [part][40 K-steps][tile data + 512 B scales]
  const uint8_t* w2;         // per expert W2_E bytes: [part][20 row tiles][tile data + 512 B scales]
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
struct XSmem {
  uint64_t full[X_NS], empty[X_NS], d1bar[NPART], b2bar[NPART], d2bar, d2free, opbar, stgbar, job_ready[X_Q];
  uint32_t tmem;
  XGroup grp[X_Q];
  uint16_t cnt_s[NE], pre_h[NE], rem_h[NE], pre_l[NE], rem_l[NE];
  int gsum_h[16], gsum_l[16];
};
__device__ __forceinline__ void compute_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__host__ __device__ constexpr int x_kg(int j) { return j < NFULL ? 10 : 14; }     // K-steps per GEMM1 chunk (<= 14 -> 56 TMEM cols/issuer)
__host__ __device__ constexpr int x_n1(int j) { return j < NFULL ? 4 : 3; }       // GEMM1 chunks
__host__ __device__ constexpr int x_tg(int j) { return j < NFULL ? 10 : 14; }     // row tiles per GEMM2 chunk
__host__ __device__ constexpr int x_n2(int j) { return j < NFULL ? 2 : 2; }       // GEMM2 chunks

__global__ void __launch_bounds__(X_THREADS, 1) k_expert(const __grid_constant__ ExpertP p) {
#if GDN_TARGET
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ XSmem sm;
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
  const uint32_t SF = tm + 64, SFB2 = tm + 176, D2 = tm + 192;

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
        sm.cnt_s[idx] = (uint16_t)c;
        const int nch = (c + EXP_N - 1) / EXP_N;
        const int skip0 = (p.touch && idx < (int)gridDim.x && nch > 0) ? 1 : 0;
        const int rem = (p.split_parts ? (NPART * nch) : nch) - skip0;
        const int hthr = max(2, (p.T * TOPK + NE - 1) / NE);
        const bool heavy = (c >= hthr);
        const int rh = heavy ? rem : 0;
        const int rl = heavy ? 0 : rem;
        sm.rem_h[idx] = (uint16_t)rh;
        sm.rem_l[idx] = (uint16_t)rl;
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
        sm.pre_h[tid + 256 * g] = (uint16_t)(bh + exh[g]);
        sm.pre_l[tid + 256 * g] = (uint16_t)(bl + exl[g]);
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
          const uint16_t* pre_arr = in_h ? sm.pre_h : sm.pre_l;
          const uint16_t* rem_arr = in_h ? sm.rem_h : sm.rem_l;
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
          const uint2 lp = v ? p.list_pack[(size_t)ge * T_MAX + gc * EXP_N + lane] : make_uint2(0, 0);
          g.tok[lane] = (int)(lp.x & 0xFFFFu);
          g.slot[lane] = p.split_parts ? ((int)(lp.x >> 16) * NPART + gpa) : (int)(lp.x >> 16);
          g.sc[lane] = v ? __uint_as_float(lp.y) * p.alpha2[ge] : 0.f;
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
            tmem_ld8u(tm + ((j & 1) * 2 + 1) * 16 + grp8 * 8 + lane_base, u2);
            tmem_wait_ld();
            const bool gvalid = q < (j < NFULL ? 4 : TAIL_Q);
            const int nv = min(8, n - grp8 * 8);
            for (int i = 0; i < nv; i++) {
              const float x = (__uint_as_float(u[i]) + __uint_as_float(u2[i])) * alpha1;
              const float up = __shfl_xor_sync(0xffffffffu, x, 16);
              const float h = siluf_(x) * up;
              float a = fabsf(h);
#pragma unroll
              for (int o = 8; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
              const uint32_t sbv = gvalid ? e4m3_byte(fminf(a * (1.0f / (6.0f * a2)), 448.0f)) : 0u;
              const float inv = q_inv_fast(fmaxf(e4m3_float((uint8_t)sbv), 1e-20f) * a2);
              const float h_odd = __shfl_xor_sync(0xffffffffu, h, 1);
              if (lane < 16 && (lane & 1) == 0) {
                const uint32_t code = gvalid ? q_code2_fast(h, h_odd, inv) : 0u;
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
    auto put = [&](const uint8_t* src, uint32_t bytes) {
      const int slot = C % X_NS;
      if (C >= X_NS) mbar_wait(&sm.empty[slot], ((C / X_NS) - 1) & 1);
      mbar_expect_tx(&sm.full[slot], bytes);
      bulk_g2s_hint(ring + slot * X_SLOT, src, bytes, &sm.full[slot], pol);
      C++;
    };
    auto stream_job = [&](int e, int pa, int pb) {
#pragma unroll 1
      for (int j = pa; j <= pb; j++)
#pragma unroll 1
        for (int cs = 0; cs < x_n1(j); cs++) {
          const int first = cs * x_kg(j), nk = min(x_kg(j), 40 - first);
          put(p.w13 + (size_t)e * W13_E + W13_OFF(j) + (size_t)first * PB(j), nk * PB(j));
        }
#pragma unroll 1
      for (int j = pa; j <= pb; j++)
#pragma unroll 1
        for (int cs = 0; cs < x_n2(j); cs++) {
          const int first = cs * x_tg(j), nt = min(x_tg(j), 20 - first);
          put(p.w2 + (size_t)e * W2_E + W2_OFF(j) + (size_t)first * PB(j), nt * PB(j));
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
    const uint32_t sfa = SF + me * 56;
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
        const uint32_t pbj = PB(j), rg = j < NFULL ? 16 : 8;
        const uint32_t d1 = tm + ((j & 1) * 2 + me) * 16;
        // part 2 (there is one when NPART is 3) reuses part 0's accumulators: epilogue 1 has read them
        if (j == 2 && pa == 0) { mbar_wait(&sm.b2bar[0], pc_mask & 1u); fence_after(); }
#pragma unroll 1
        for (int ms = 0; ms < n1; ms++, G++) {
          const int rslot = G % X_NS;
          mbar_wait(&sm.full[rslot], (G / X_NS) & 1);
          const uint32_t st = smem_u32(ring + rslot * X_SLOT);
          const int first = ms * kg, nk = min(kg, 40 - first);
          const int kk0 = (first ^ me) & 1, k0 = first + kk0;
          uint32_t alo = dlo(st + kk0 * pbj, rg * 128), slo = (st + kk0 * pbj + 2 * rg * 128) >> 4;
          uint32_t blo = dlo(smem_u32(opc) + k0 * 512, EXP_N * 16), tlo = (smem_u32(ops) + k0 * 256) >> 4;
          uint32_t sf = sfa, accum = k0 >= 2;
          for (int kk = kk0; kk < nk; kk += 2) {
            tmem_cp_lo(sf, slo);
            tmem_cp_lo(sf + 4, tlo);
            mma_nvf4_lo(d1, alo, blo, id1, sf, sf + 4, accum);
            alo += pbj >> 3; slo += pbj >> 3; blo += 64; tlo += 32; sf += 8; accum = 1;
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
        const uint32_t pbj = PB(j);
#pragma unroll 1
        for (int ms = 0; ms < n2; ms++, G++) {
          const int rslot = G % X_NS;
          mbar_wait(&sm.full[rslot], (G / X_NS) & 1);
          const uint32_t st = smem_u32(ring + rslot * X_SLOT);
          const int first = ms * tg, nt = min(tg, 20 - first);
          const int tt0 = (first ^ me) & 1;
          const uint32_t a00 = st + tt0 * pbj;
          // the tail part's second K column is the zero column: its leading byte offset shrinks as its start advances
          uint32_t alo = dlo(a00, j < NFULL ? 2048 : smem_u32(zero) - a00), slo = (a00 + (j < NFULL ? 4096 : 2048)) >> 4;
          const uint32_t ainc = j < NFULL ? (pbj >> 3) : (pbj >> 3) - ((pbj >> 3) << 16);
          uint32_t sf = sfa, d2 = D2 + (first + tt0) * EXP_N;
          const uint32_t blo2 = dlo(smem_u32(b2 + j * X_B2), EXP_N * 16), sfb2 = SFB2 + 4 * j, accum = j != pa;
          for (int tt = tt0; tt < nt; tt += 2) {
            tmem_cp_lo(sf, slo);
            mma_nvf4_lo(d2, alo, blo2, id1, sf, sfb2, accum);
            alo += ainc; slo += pbj >> 3; sf += 8; d2 += 2 * EXP_N;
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

// =============================================================================================
// Host side: the module's entry launches the chain's kernels on the stream it is given. It keeps no
// state of its own: everything a launch reads is in its call (the step's tensors, the packed weights,
// the scratch, the layer's symmetric buffer), and its function attributes are set at the start of every
// call, before any of its kernels is launched (see `set_attributes`).
// =============================================================================================
using namespace gdn;

namespace {

// Stages in launch order.
enum { S_COMBINE1, S_DOWN1, S_LOW1, S_UP1, S_INPROJ, S_DELTA, S_OUTPROJ, S_AR1, S_COMBINE2, S_DOWN2, S_LOW2, S_UP2, S_ROUTER,
       S_ROUTE, S_EXPERT, S_SHARED, S_AR2, S_SNAP };

// Consecutive kernels share an SM, 224 KB between them: inproj/router use 92 KB beside k_up (132 KB),
// outproj uses 128 KB beside k_gdn (92.6 KB), and down1/2 use up to 192 KB beside k_combine (<= 21 KB).
constexpr int CHAIN_SMEM_MAX = 192 * 1024, CHAIN_SMEM_DEF = 92 * 1024, UP_SMEM_MAX = 132 * 1024;
// The chain's two all-reduces each take [RANKS][T_MAX][2560] bf16 of the symmetric buffer.
constexpr int64_t AR_BYTES = 2 * RANKS * (int64_t)AR_SLOT;

// A refusal: the message into the call's error buffer, a nonzero status.
int32_t refuse(hlse_gdn_layer_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

template <class P>
cudaError_t launch(void (*kernel)(P), const P& p, int grid, int threads, int smem, cudaStream_t s, bool pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = s;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
  void* args[] = {(void*)&p};
  return cudaLaunchKernelExC(&cfg, (const void*)kernel, args);
}

// The kernels' function attributes on the calling thread's device. One shared-memory configuration for every kernel:
// an SM runs CTAs of two kernels together only if their carveouts agree, and the chain relies on a kernel staging its
// weights beside its predecessor. An attribute is set only where it differs: setting one waits for the device to
// drain, and a call issued while an earlier launch of this layer waits in its all-reduce for another rank would wait
// on that rank's thread; it also takes a driver lock that a stream capture open in the process meanwhile can deadlock
// against. So they are set once per device before any capture of a launch (`attributes_on_device`, which the plan
// entry calls).
cudaError_t set_attributes() {
  const std::pair<const void*, int> kernels[] = {{(const void*)k_combine<1, false>, 0},
                                                 {(const void*)k_combine<1, true>, 0},
                                                 {(const void*)k_combine<2, false>, 2 * 321 * 16},
                                                 {(const void*)k_combine<2, true>, 2 * 321 * 16},
                                                 {(const void*)k_combine<4, false>, 4 * 322 * 16},
                                                 {(const void*)k_combine<4, true>, 4 * 322 * 16},
                                                 {(const void*)k_gemm, CHAIN_SMEM_MAX},
                                                 {(const void*)k_gemm_reduce_v4, 0}, {(const void*)k_gemm_reduce_coop, 0},
                                                 {(const void*)k_lowop<false>, 0}, {(const void*)k_lowop<true>, 0},
                                                 {(const void*)k_up_unfused, UP_SMEM_MAX}, {(const void*)k_up_fused, UP_SMEM_MAX},
                                                 {(const void*)k_gdn<false>, GD_SMEM}, {(const void*)k_gdn<true>, GD_SMEM},
                                                 {(const void*)k_snap, 0}, {(const void*)k_allreduce, 0}, {(const void*)k_allreduce_wide, 0},
                                                 {(const void*)k_route<false>, 0}, {(const void*)k_route<true>, 0},
                                                 {(const void*)k_expert, X_DYN}};
  for (const auto& [kernel, bytes] : kernels) {
    cudaFuncAttributes now{};
    if (cudaError_t e = cudaFuncGetAttributes(&now, kernel)) return e;
    if (bytes && now.maxDynamicSharedSizeBytes != bytes) {
      if (cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return e;
    }
    if (now.preferredShmemCarveout != cudaSharedmemCarveoutMaxShared) {
      if (cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)) return e;
    }
  }
  return cudaSuccess;
}

// Sets the kernels' attributes on the current device once (`set_attributes`). The attributes are constants of the
// kernels, which nothing else in the process changes, so a device whose attributes are set keeps them and a launch on
// it sets and reads none. The record is atomic per device: plan entries for different devices run on different
// threads at once.
cudaError_t attributes_on_device() {
  static hlse::OncePerDevice done;
  int device = 0;
  if (cudaError_t e = cudaGetDevice(&device)) return e;
  if (done.is_set(device)) return cudaSuccess;
  if (cudaError_t e = set_attributes()) return e;
  done.mark_set(device);
  return cudaSuccess;
}

int pow2_cols(int n) { int c = 32; while (c < n) c *= 2; return c; }

struct Runner {
  hlse_gdn_layer_call* call;
  cudaStream_t s;
  const uint8_t* W;      // packed weights (weights.cuh)
  uint8_t* scr;          // main-chain scratch (common.cuh's kL)
  uint8_t* snap_scr;     // snapshot handoff scratch (common.cuh's kS)
  States st;
  int T, B, span, N, nsm, NWd, Mu, NWs, NW2;
  bool fuse_low;   // no k_lowop: the up projection works out its own operand
  bool fuse_sh;    // no kernel for the shared expert: the routing kernel does it
  bool first;      // the next launch is the first of this call: launched without programmatic dependence
  const char* failed = nullptr;

  template <class T_> const T_* w(uint64_t off) const { return reinterpret_cast<const T_*>(W + off); }
  float* acc(int off) const { return reinterpret_cast<float*>(scr + kL.acc) + off; }
  float* snap_inproj() const { return reinterpret_cast<float*>(snap_scr + kS.inproj); }
  // The first kernel of a call waits for everything before it on the stream: what precedes it is no stage of this
  // layer, and its pre-wait part (the first combine's loads, the clearing of scratch) must not run beside it. Every
  // later kernel overlaps its predecessor and waits for it with griddepcontrol.wait.
  template <class P> int go(void (*kernel)(P), const P& p, int grid, int threads, int smem, cudaStream_t stream, bool pdl = true) {
    const cudaError_t e = launch(kernel, p, grid, threads, smem, stream, pdl && !first);
    first = false;
    if (e != cudaSuccess) { failed = cudaGetErrorString(e); return 1; }
    return 0;
  }
  int fail(const char* message) { failed = message; return 1; }
  int gemm(const uint8_t* A, const uint8_t* Bop, float* acc_dst, int acc_stride, int rows, int TG, int KS, int NW, int nwin, int id, const float* tokscale = nullptr, int smem_cap = 0, bool split_k = true, bool run_reduce = true, bool skip_pdl_wait = false) {
    GemmP p{};
    p.tokscale = tokscale;
    p.skip_pdl_wait = skip_pdl_wait ? 1 : 0;
    if (id == S_ROUTER) { p.zero = scr + kL.cnt; p.zero_bytes = NE * 4 + 16; }   // routing counts + k_expert dynamic counter
    const int ntile = (rows + 127) / 128;
    p.A = A; p.B = Bop;
    p.acc = acc_dst;
    p.part_buf = reinterpret_cast<float*>(scr + kL.part);
    p.acc_stride = acc_stride;
    p.T = T; p.NW = NW; p.nwin = nwin;
    p.ngroup = (ntile + TG - 1) / TG; p.TG = TG; p.KS = KS; p.rows = rows; p.kb_total = KS * 2;
    const int ncell = p.ngroup * nwin;
    const int grid = split_k ? nsm : min(nsm, ncell);
    if (grid > ncell && (uint64_t)grid * TG * 128 * NW * 4 > PART_BYTES)
      return fail("a GEMM stage exceeds the split-K partial buffer");
    p.a_step = TG * 4096;
    uint32_t last = 0;
    for (int t = (p.ngroup - 1) * TG; t < ntile; t++) last += ((min(128, rows - 128 * t) + 7) / 8) * 256;
    p.a_step_last = last;
    const uint32_t step = max(p.a_step, p.a_step_last) + NW * 32;
    const int cap = smem_cap ? smem_cap : CHAIN_SMEM_DEF;
    const int nk_max = (KS + grid / ncell - 1) / max(1, grid / ncell);   // K-steps of the largest unit
    // the whole unit in one chunk if it fits (a chunk's setup is scalar code on one thread), else a ring of three
    const bool whole = 128 + nk_max * (int)step + G_PAD <= cap;
    p.sps = whole ? nk_max : max(1, min((int)(((cap - 128) / G_NSLOT - G_PAD) / step), nk_max));
    p.tmem_cols = pow2_cols(TG * NW);
    p.touch = 1;
    p.tr = Trace{nullptr, id};
    const int smem = 128 + (whole ? 1 : G_NSLOT) * (p.sps * step + G_PAD);
    if (smem > CHAIN_SMEM_MAX || ncell > grid) return fail("a GEMM stage of the layer does not fit the device's multiprocessors");
    if (go(k_gemm, p, grid, G_THREADS, smem, s)) return 1;
    if (grid > ncell && run_reduce) {
      GemmRedP rp{};
      rp.part_buf = p.part_buf;
      rp.acc = p.acc;
      rp.tokscale = tokscale;
      rp.acc_stride = acc_stride;
      rp.T = T; rp.NW = NW; rp.nwin = nwin;
      rp.ngroup = p.ngroup; rp.TG = TG; rp.rows = rows; rp.nsm_gemm = grid;
      rp.two_way = (id == S_ROUTER) ? 1 : 0;
      const int total_v4 = T * ((rows + 3) / 4);
      const int total_chunks = T * ((rows + 31) / 32);
      const bool use_coop = (total_v4 < nsm * GR_THREADS) && (grid / ncell >= 8) && (id != S_ROUTER || (grid + ncell - 1) / ncell <= 32);
      rp.tr = Trace{nullptr, id};
      if (use_coop) {
        const int rgrid = max(1, min(nsm * 2, total_chunks));
        if (go(k_gemm_reduce_coop, rp, rgrid, GR_THREADS, 0, s)) return 1;
      } else {
        const int rgrid = max(1, min(nsm * 4, (total_v4 + GR_THREADS - 1) / GR_THREADS));
        if (go(k_gemm_reduce_v4, rp, rgrid, GR_THREADS, 0, s)) return 1;
      }
    }
    return 0;
  }
  int combine(int which) {
    CombineP p{};
    p.hid = reinterpret_cast<const uint16_t*>(which ? scr + kL.h1 : static_cast<const uint8_t*>(call->streams));
    p.bo = reinterpret_cast<const uint16_t*>(which ? scr + kL.attn : static_cast<const uint8_t*>(call->output));
    p.inj = reinterpret_cast<const uint16_t*>(which ? scr + kL.inj1 : static_cast<const uint8_t*>(call->logits));
    p.inj_stride = 4;
    p.normw = w<float>(kW.norm[which]);
    p.hout = reinterpret_cast<uint16_t*>(which ? call->streams_out : scr + kL.h1);
    p.xop = scr + (which ? kL.x2op : kL.x1op);
    p.T = T; p.NW = NWd;
    p.tr = Trace{nullptr, which ? S_COMBINE2 : S_COMBINE1};
    // The call's first kernel loads the layer's inputs at once: `go` launches it without programmatic dependence,
    // so they are complete when it starts (`k_combine<G, true>`).
    if (T > 128 && (NWd & 3) == 0) {
      const int cgrid = min(2 * nsm, ((T + 3) / 4) * HC);
      return go(first ? k_combine<4, true> : k_combine<4, false>, p, cgrid, COMBINE_THREADS, 4 * 322 * 16, s);
    }
    if (T >= 128 && (NWd & 1) == 0) {
      const int cgrid = min(2 * nsm, ((T + 1) / 2) * HC);
      return go(first ? k_combine<2, true> : k_combine<2, false>, p, cgrid, COMBINE_THREADS, 2 * 321 * 16, s);
    }
    const int cgrid = min(2 * nsm, T * HC);
    return go(first ? k_combine<1, true> : k_combine<1, false>, p, cgrid, COMBINE_THREADS, 0, s);
  }
  // `down_k` (TG=3) merges all 3 row tiles of `DOWN_ROWS` (324) into one group for maximum
  // split-K parallelism whenever the split-K partial buffer fits within `PART_BYTES`; otherwise
  // `down_t` (TG=1) cuts the per-CTA partial footprint by 3x so `gemm()` never exceeds `PART_BYTES`.
  int down_tg() const {
    const uint64_t tg3_part_bytes =
        static_cast<uint64_t>(nsm) * 3ULL * 128ULL * static_cast<uint64_t>(NWd) * 4ULL;
    return tg3_part_bytes <= PART_BYTES ? 3 : 1;
  }
  int down(int which) {
    // At T <= 8 (`fuse_low`), run the small cooperative reducer so `k_up<true>` CTAs do not each
    // re-read all `nsm` split-K parts.
    const uint8_t* xop = scr + (which ? kL.x2op : kL.x1op);
    const int id = which ? S_DOWN2 : S_DOWN1, a = which ? A_DOWN2 : A_DOWN1;
    const int tg = down_tg();
    return gemm(
        w<uint8_t>(tg == 1 ? kW.down_t[which] : kW.down_k[which]),
        xop, acc(a), ACC_STRIDE, DOWN_ROWS, tg, HC * HIDDEN / 16, NWd, N / NWd, id, nullptr,
        192 * 1024, true, fuse_low);
  }
  int lowop(int which) {
    LowP p{};
    p.acc = acc(which ? A_DOWN2 : A_DOWN1);
    p.part_buf = reinterpret_cast<const float*>(scr + kL.part);
    p.acc_stride = ACC_STRIDE;
    p.lowop = scr + kL.lowop;
    p.inj = reinterpret_cast<uint16_t*>(which ? static_cast<uint8_t*>(call->logits_out) : scr + kL.inj1);
    p.inj_stride = 4;
    p.T = T; p.M = Mu;
    const int tg = down_tg();
    const int ngroup = ((DOWN_ROWS + 127) / 128 + tg - 1) / tg;
    const int nwin = N / NWd;
    const int ncell = ngroup * nwin;
    p.split_nsm = nsm > ncell ? nsm : 0;
    p.split_nw = NWd;
    p.split_nwin = nwin;
    p.split_ngroup = ngroup;
    p.split_tg = tg;
    p.tr = Trace{nullptr, which ? S_LOW2 : S_LOW1};
    // Cooperative reduction (`k_lowop<true>`, bit-exact with `k_lowop<false>` across all `T` when
    // `split_nsm > 0`) spawns `T * 3 * wpitem` warps (`LOW_THREADS / 32 = 8` warps/CTA): use 8
    // warps/item while that fits in one SM wave (`T * 3 <= nsm`), 4 warps/item while that fits in
    // one SM wave (`T * 3 <= 2 * nsm`), and single-warp reduction beyond.
    const int items = T * 3;
    const bool use_coop = p.split_nsm > 0 && items <= 2 * nsm;
    const int wpitem = use_coop ? ((items <= nsm) ? 8 : 4) : 1;
    p.wpitem = wpitem;
    const int nwarps = items * wpitem;
    const int lgrid = max(1, min(nsm, (nwarps + (LOW_THREADS / 32) - 1) / (LOW_THREADS / 32)));
    if (use_coop) return go(k_lowop<true>, p, lgrid, LOW_THREADS, 0, s);
    return go(k_lowop<false>, p, lgrid, LOW_THREADS, 0, s);
  }
  int up(int which) {
    UpP p{};
    // 128-row tiles; when they make more units than CTAs (256 tokens: 80 tiles x 2 token tiles) some CTAs would run two
    // units one after the other, so 160-row tiles then (64 x 2 units)
    const int ntt = (T + Mu - 1) / Mu;
    p.nkb = 80 * ntt > nsm ? 5 : 4;
    const int nunit = (HIDDEN / 8 / p.nkb) * ntt;
    if (nunit > nsm) return fail("too few multiprocessors for the stream gate's up projection");
    p.W = w<uint8_t>(p.nkb == 5 ? kW.up160[which] : kW.up[which]);
    p.lowop = scr + kL.lowop;
    p.xop = scr + (which ? kL.x2op : kL.x1op);
    p.binop = scr + (which ? kL.bin2op : kL.bin1op);
    p.T = T; p.N = N; p.M = Mu; p.NWx = NWd;
    p.NWb = NW2;
    p.tr = Trace{nullptr, which ? S_UP2 : S_UP1};
    const int xtok = NWd < Mu ? ((min(T, Mu) + NWd - 1) / NWd) * NWd : min(Mu, NWd);
    const int xbytes = 4 * p.nkb * xtok * 16, step = p.nkb * 1024 + Mu * 32;
    // as many K-steps per slot as fit, the whole tile in one slot if possible
    int sps = UP_KS, nslot = 1;
    while (128 + nslot * sps * step + xbytes > UP_SMEM_MAX && sps > 1) {
      sps = sps == 20 ? 10 : sps == 10 ? 5 : sps == 5 ? 4 : sps == 4 ? 2 : 1;
      nslot = min(UP_MAXSLOT, UP_KS / sps);
      while (nslot > 2 && 128 + nslot * sps * step + xbytes > UP_SMEM_MAX) nslot--;
    }
    p.sps = sps; p.nslot = nslot;
    p.touch = 1;
    const int smem = 128 + nslot * sps * step + xbytes;
    if (fuse_low) {
      if (sps != UP_KS || nslot != 1 || nunit > nsm)
        return fail("the fused up projection needs a unit per CTA with its tile in one slot");
      p.fuse = 1;
      p.acc = acc(which ? A_DOWN2 : A_DOWN1);
      p.acc_stride = ACC_STRIDE;
      p.inj = reinterpret_cast<uint16_t*>(which ? static_cast<uint8_t*>(call->logits_out) : scr + kL.inj1);
      p.inj_stride = 4;
      return go(k_up_fused, p, nunit, UP_THREADS, smem, s);
    }
    return go(k_up_unfused, p, nunit, UP_THREADS, smem, s);
  }
  bool inproj_uses_split() const { return nsm > ((INPROJ_ROWS + 127) / 128) * (N / NW2); }
  int inproj() {
    // k_gdn reduces inproj's split-K partials directly (run_reduce=false) when nsm > ncell,
    // deleting S_RED_INPROJ across all batch sizes and emitting compact BF16 conv inputs for k_snap.
    return gemm(w<uint8_t>(kW.inproj), scr + kL.bin1op, snap_inproj(), INPROJ_STRIDE, INPROJ_ROWS, 1, HIDDEN / 16, NW2, N / NW2, S_INPROJ, nullptr, 0, true, false);
  }
  // conv + delta rule + gated norm, a unit per CTA pass
  int gdn() {
    GdnP p{};
    p.acc = snap_inproj();
    p.part_buf = reinterpret_cast<const float*>(scr + kL.part);
    p.snap_conv = reinterpret_cast<uint16_t*>(snap_scr + kS.inproj);
    p.acc_stride = INPROJ_STRIDE;
    const int inproj_ncell = ((INPROJ_ROWS + 127) / 128) * (N / NW2);
    p.split_nsm = nsm > inproj_ncell ? nsm : 0;
    p.split_nw = NW2;
    p.split_nw_log2 = __builtin_ctz(NW2);
    p.split_nwin = N / NW2;
    p.split_base = p.split_nsm > 0 ? (p.split_nsm / inproj_ncell) : 0;
    p.split_extra = p.split_nsm > 0 ? (p.split_nsm % inproj_ncell) : 0;
    p.st = st;
    p.conv1d = w<float>(kW.conv);
    p.A = w<float>(kW.a);
    p.dt_bias = w<float>(kW.dt_bias);
    p.gnorm = w<float>(kW.gnorm);
    p.dscal = reinterpret_cast<float*>(snap_scr + kS.dscal);
    p.ddl = reinterpret_cast<float*>(snap_scr + kS.ddl);
    p.snk = reinterpret_cast<float*>(snap_scr + kS.snk);
    p.oop = scr + kL.oop;
    p.snap_next = reinterpret_cast<uint32_t*>(snap_scr + kS.flags) + 2;
    p.NWo = NW2;
    p.B = B; p.span = span;
    p.write_matrices = span == 1;
    p.tr = Trace{nullptr, S_DELTA};
    if (span == 1) return go(k_gdn<true>, p, nsm, GD_THREADS, GD_SMEM, s);
    // Verification (span > 1): k_gdn<false> fits 2 CTAs/SM in both SMEM (185 KB <= 228 KB) and regs (<= 128/thr).
    // Launch one CTA per (request, head) unit so the SM scheduler drains partial tail waves
    // dynamically (eliminating BS=32 384/304 1.76x stragglers and BS=64 3-vs-2 wave imbalance)
    // and frees SMs early for S_OUTPROJ pre-wait weight staging.
    const int nunit = B * VH;
    const int ggrid = max(1, min(2 * nsm, nunit));
    return go(k_gdn<false>, p, ggrid, GD_THREADS, GD_SMEM, s);
  }
  // The windows and the states after each position. It reads only what k_gdn wrote in `snap_scr`
  // and the step's states, and no later stage reads what it writes, so it may run beside `tail`
  // with disjoint scratch buffers.
  int snap() {
    SnapP q{};
    q.acc = snap_inproj();
    q.acc_stride = INPROJ_STRIDE;
    q.st = st;
    q.snk = reinterpret_cast<const float*>(snap_scr + kS.snk);
    q.dscal = reinterpret_cast<const float*>(snap_scr + kS.dscal);
    q.ddl = reinterpret_cast<const float*>(snap_scr + kS.ddl);
    q.next = reinterpret_cast<uint32_t*>(snap_scr + kS.flags) + 2;
    q.B = B; q.span = span;
    q.matrices = span > 1;
    q.inproj_bf16 = inproj_uses_split() ? 1 : 0;
    q.tr = Trace{nullptr, S_SNAP};
    const bool alone = call->part == 0;
    const int warps = (B == 1) ? 2 : (alone ? SNAP_MAXW : (B >= 64 ? 6 : (B >= 32 ? 4 : 2)));
    const int w_ctas = (B * (CONV_DIM / 4) + 32 * warps - 1) / (32 * warps);
    const int m_ctas = span > 1 ? ((B * VH * (HD / 16) + warps - 1) / warps) : 0;
    const int sgrid = max(1, min(nsm, max(w_ctas, m_ctas)));
    return go(k_snap, q, sgrid, 32 * warps, 0, s, alone);
  }
  int outproj() {
    // When 2 * ncell > nsm (e.g. T=256, NW2=64 -> 80 cells), run 1 CTA/cell directly into A_OUT
    // (avoiding split-K partials); otherwise k_allreduce(0) reduces split-K partials directly.
    const bool split_k = (HIDDEN / 128) * (N / NW2) * 2 <= nsm;
    return gemm(w<uint8_t>(kW.outproj), scr + kL.oop, acc(A_OUT), ACC_STRIDE, HIDDEN, 1, Z_DIM / 16, NW2, N / NW2, S_OUTPROJ, nullptr, 128 * 1024, split_k, false);
  }
  int router() {
    // At T <= 4 (`fuse_sh`), all CTAs of `k_route<true>` read the shared-expert rows, so reduce once
    // via `k_gemm_reduce_coop` instead of redundant per-CTA split-K reads; for T > 4,
    // `k_route<false>` reduces directly.
    return gemm(w<uint8_t>(kW.router), scr + kL.bin2op, acc(A_ROUTER), ACC_STRIDE, ROUTER_ROWS, 1, HIDDEN / 16, NW2, N / NW2, S_ROUTER, nullptr, 0, true, fuse_sh);
  }
  int route() {
    RouteP p{};
    p.acc = acc(A_ROUTER);
    p.part_buf = reinterpret_cast<const float*>(scr + kL.part);
    p.acc_stride = ACC_STRIDE;
    const int router_ncell = ((ROUTER_ROWS + 127) / 128) * (N / NW2);
    p.split_nsm = (!fuse_sh && nsm > router_ncell) ? nsm : 0;
    p.split_nw = NW2;
    p.split_nw_log2 = __builtin_ctz(NW2);
    p.split_nwin = N / NW2;
    p.split_base = p.split_nsm > 0 ? (p.split_nsm / router_ncell) : 0;
    p.split_extra = p.split_nsm > 0 ? (p.split_nsm % router_ncell) : 0;
    p.binop = scr + kL.bin2op;
    p.NWb = NW2;
    p.cnt = reinterpret_cast<uint32_t*>(scr + kL.cnt);
    p.list_pack = reinterpret_cast<uint2*>(scr + kL.list_tok);
    p.sel = reinterpret_cast<int32_t*>(scr + kL.sel);
    p.selw = reinterpret_cast<float*>(scr + kL.selw);
    p.sela = reinterpret_cast<float2*>(scr + kL.sela);
    p.alpha1 = w<float2>(kW.alpha1); p.alpha2 = w<float>(kW.alpha2);
    p.scales = w<float>(kW.scales);
    p.xq = scr + kL.xq;
    p.shop = scr + kL.shop;
    p.gsh = reinterpret_cast<float*>(scr + kL.gsh);
    p.T = T; p.N = N; p.NWs = NWs;
    p.tr = Trace{nullptr, S_ROUTE};
    if (fuse_sh) {
      p.fsh = 1;
      p.shrows = w<uint16_t>(kW.shrows);
      p.accx = acc(A_EXP);
      return go(k_route<true>, p, nsm, R_THREADS, 0, s);
    }
    const int rgrid = max(1, min(2 * nsm, T));
    return go(k_route<false>, p, rgrid, R_THREADS, 0, s);
  }
  bool use_pairs() const { return T <= 16; }
  bool use_split_parts() const { return T <= 16; }
  int shared() {
    // K = ED (ED / 16 K-steps): 1 CTA per cell (split_k=false) writing A_EXP (disjoint from k_expert's
    // kL.part). k_expert only calls pdl_launch after S_ROUTE finishes AND all k_expert CTAs are
    // resident, so S_SHARED backfills k_expert's idle tail without waiting for k_expert to drain.
    return gemm(w<uint8_t>(kW.shdown), scr + kL.shop, acc(A_EXP), ACC_STRIDE, HIDDEN, 1, ED / 16, NWs, N / NWs, S_SHARED,
                reinterpret_cast<const float*>(scr + kL.gsh), 40 * 1024, false, true, true);
  }
  int expert() {
    ExpertP p{};
    p.w13 = w<uint8_t>(kW.w13);
    p.w2 = w<uint8_t>(kW.w2);
    p.alpha1 = w<float2>(kW.alpha1);
    p.alpha2 = w<float>(kW.alpha2);
    p.scales = w<float>(kW.scales);
    p.cnt = reinterpret_cast<const uint32_t*>(scr + kL.cnt);
    p.next_job = reinterpret_cast<uint32_t*>(scr + kL.cnt) + NE;
    if (!fuse_sh) {
      // S_AR2 no longer waits for this kernel through S_SHARED's griddepcontrol.wait: it polls this counter
      // (cleared by S_ROUTER with the routing counts) for every CTA's stage_done instead.
      p.sy.mine = reinterpret_cast<uint32_t*>(scr + kL.cnt) + NE + 1;
      p.late_launch = 1;
    }
    p.list_pack = reinterpret_cast<const uint2*>(scr + kL.list_tok);
    p.sel = reinterpret_cast<const int32_t*>(scr + kL.sel);
    p.selw = reinterpret_cast<const float*>(scr + kL.selw);
    p.sela = reinterpret_cast<const float2*>(scr + kL.sela);
    p.pairs = use_pairs();
    p.split_parts = use_split_parts();
    p.touch = (!p.pairs && !p.split_parts) ? 1 : 0;
    p.xq = scr + kL.xq;
    p.routed = reinterpret_cast<float*>(scr + kL.part);
    p.T = T;
    p.tr = Trace{nullptr, S_EXPERT};
    return go(k_expert, p, nsm, X_THREADS, X_DYN, s);
  }
  int allreduce(int which) {
    ArP p{};
    p.acc = acc(which ? A_EXP : A_OUT);
    const bool out_split = !which && (HIDDEN / 128) * (N / NW2) * 2 <= nsm;
    p.routed = (which || out_split) ? reinterpret_cast<const float*>(scr + kL.part) : nullptr;
    p.routed_k = which ? (use_split_parts() ? NPART * TOPK : TOPK) : 0;
    p.split_nsm = out_split ? nsm : 0;
    p.split_nw = NW2;
    p.split_nwin = N / NW2;
    p.acc_stride = ACC_STRIDE;
    p.mc = static_cast<uint8_t*>(call->multicast) + (size_t)which * RANKS * AR_SLOT;
    p.uc = static_cast<uint8_t*>(call->unicast) + (size_t)which * RANKS * AR_SLOT;
    p.out = reinterpret_cast<uint16_t*>(which ? static_cast<uint8_t*>(call->output_out) : scr + kL.attn);
    p.T = T; p.rank = (int)call->rank; p.live = 1;
    if (which && !fuse_sh) {
      p.exp_done = reinterpret_cast<const uint32_t*>(scr + kL.cnt) + NE + 1;
      p.exp_grid = (uint32_t)nsm;
    }
    p.tr = Trace{nullptr, which ? S_AR2 : S_AR1};
    // an item per thread in one pass where the CTA's share allows: the transfer is bound by the links, the passes are not free
    const int per = (T * (HIDDEN / 8) + nsm - 1) / nsm;
    if (per > 320) return go(k_allreduce_wide, p, nsm, AR_THREADS, 0, s);
    return go(k_allreduce, p, nsm, 320, 0, s);
  }

  // The stages up to the routed block's combine: the token mixer, its all-reduce and the second combine. The state
  // writes (k_snap) may start once these are done: started beside them right after the delta rule, k_snap's CTAs,
  // long-lived and several to an SM, keep the combine's (320 threads of some 160 registers each) off their SMs until
  // they finish, and the whole chain waits for those.
  int head() {
    if (combine(0) || down(0) || (!fuse_low && lowop(0)) || up(0) || inproj() || gdn() || outproj() || allreduce(0) || combine(1)) return 1;
    return 0;
  }
  // The routed block after its combine, and its all-reduce.
  int tail() {
    if (down(1) || (!fuse_low && lowop(1)) || up(1) || router() || route() || expert()) return 1;
    if (!fuse_sh && shared()) return 1;
    return allreduce(1);
  }
};

int32_t run(hlse_gdn_layer_call* call, cudaStream_t stream) {
  if (call->tokens < 1 || call->tokens > T_MAX) return refuse(call, "the layer chain takes 1 to 256 tokens a step");
  if (call->span < 1 || call->span > SPAN_MAX || call->requests * call->span != call->tokens)
    return refuse(call, "the layer chain takes requests of 1 to 4 positions each, every request the same");
  if (call->ranks != RANKS || call->rank < 0 || call->rank >= RANKS) return refuse(call, "the axis's ranks are not the rank shape the module is built for");
  if (call->multiprocessors < 1 || call->part < 0 || call->part > 3) return refuse(call, "a call of no multiprocessors or no part");
  if (call->part != 2) {
    if (call->weights == nullptr || call->weight_bytes != (int64_t)kW.total)
      return refuse(call, "the packed weights are not the layout this module reads");
    if (call->scratch == nullptr || call->scratch_bytes < (int64_t)kL.total)
      return refuse(call, "the scratch is smaller than the layer chain lays out");
    if (call->unicast == nullptr || call->multicast == nullptr || call->region_bytes < AR_BYTES)
      return refuse(call, "the symmetric buffer is smaller than the layer's two all-reduces take");
  }
  if (call->part != 3) {
    if (call->snap_scratch == nullptr || call->snap_scratch_bytes < (int64_t)kS.total)
      return refuse(call, "the snap scratch is smaller than the layer chain lays out");
    if (call->window == nullptr || call->matrices == nullptr)
      return refuse(call, "the recurrent state arenas are null");
  }
  if ((call->part == 0 || call->part == 1)
      && (call->streams == nullptr || call->output == nullptr || call->logits == nullptr
          || call->streams_out == nullptr))
    return refuse(call, "the head inputs or streams_out are null");
  if ((call->part == 0 || call->part == 3)
      && (call->output_out == nullptr || call->logits_out == nullptr))
    return refuse(call, "the tail outputs are null");
  if (cudaError_t e = attributes_on_device()) return refuse(call, cudaGetErrorString(e));

  Runner r{};
  r.call = call; r.s = stream;
  r.W = static_cast<const uint8_t*>(call->weights);
  r.scr = static_cast<uint8_t*>(call->scratch);
  r.snap_scr = static_cast<uint8_t*>(call->snap_scratch);
  r.st = States{call->window, call->matrices,
                static_cast<const int64_t*>(call->window_pages), static_cast<const int64_t*>(call->window_checkpoint_pages),
                static_cast<const int64_t*>(call->window_token_pages), static_cast<const int64_t*>(call->matrix_pages),
                static_cast<const int64_t*>(call->matrix_checkpoint_pages), static_cast<const int64_t*>(call->matrix_token_pages),
                static_cast<const uint32_t*>(call->lengths), static_cast<const uint32_t*>(call->queries),
                static_cast<const uint32_t*>(call->checkpoints), (int)call->per_token};
  r.T = (int)call->tokens; r.span = (int)call->span; r.B = (int)call->requests;
  r.N = max(16, (r.T + 15) / 16 * 16);
  r.nsm = (int)call->multiprocessors;
  r.NWd = min(r.N, 128);   // full N=128 window for optimal tcgen05 width in down()
  // Window of inproj, outproj, and router token operands (keep 128 at T=256 for full N=128 MMA utilization).
  r.NW2 = min(r.N, 128);
  r.Mu = r.N <= 64 ? 64 : 128;   // token tile of the up projections (the tensor cores' M)
  // The shared expert's down projection has K = ED only: token windows small enough that its 20 row tiles times
  // the windows cover the CTAs, so no unit splits K and every accumulator is added once.
  r.NWs = r.N;
  while (r.NWs > 16 && 20 * (r.N / r.NWs) * 2 <= r.nsm) r.NWs /= 2;
  // Up to 8 tokens the low-rank activation is part of the up projection's kernel: every CTA then repeats it for its
  // token tile, and an SM does only about 0.1 G tanh a second.
  r.fuse_low = r.T <= 8;
  // Up to 4 tokens the shared expert is part of the routing kernel.
  r.fuse_sh = r.T <= 4;
  // Part 3 (`tail`) starts with `down(1)` (k_gemm), whose pre-wait phase reads only immutable
  // weights and uses zero writes; enabling PDL lets `down(1)` overlap `combine(1)` on the main
  // stream (griddepcontrol.wait is a safe no-op if called standalone without a predecessor).
  r.first = (call->part != 3);

  int failed = 0;
  switch (call->part) {
    case 0: failed = r.head() || r.snap() || r.tail(); break;
    case 1: failed = r.head(); break;
    case 2: failed = r.snap(); break;
    default: failed = r.tail(); break;
  }
  if (failed) return refuse(call, r.failed ? r.failed : "the layer chain failed to launch");
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_gdn_layer_call* call, void* stream) {
  if (call == nullptr) return 1;
  try {
    return run(call, static_cast<cudaStream_t>(stream));
  } catch (...) {
    return refuse(call, "the layer chain's launch failed without stating why");
  }
}

// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current device, done before any
// capture of a launch. Under a tensor split the chain is issued as a collective, so the entry runs nothing on the
// device (`plan->runs` stays 0): it sets the kernels' function attributes (`attributes_on_device`), which every call
// shape shares, so a launch after it changes no attribute.
extern "C" int32_t hlse_plan(const hlse_gdn_layer_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) return 1;

  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_gdn_layer_call*>(call);
  try {
    if (cudaError_t e = attributes_on_device()) return refuse(reported, cudaGetErrorString(e));
    return 0;
  } catch (...) {
    return refuse(reported, "the layer chain's plan failed without stating why");
  }
}
