// SPDX-License-Identifier: Apache-2.0
//
// Request-grouped Blackwell `sm_100a` `tcgen05.mma.cta_group::1.kind::f16` DSpark Non-Causal
// Block Attention + Fused Forward/Inverse Partial-RoPE + per-32 MXFP8 Quantization.
//
// In DSpark speculative decoding (`D = drafts` in `2..=5`), all `D` block tokens of a request
// attend non-causally to the exact same `window` context keys and `D` block keys with identical
// validity masks. Grouping `8 heads x D drafts` (`N_Q = 8 * D`, `40` queries/CTA for `D = 5`)
// into one CTA loads and MXFP8-dequantizes each request's KV cache `2.5x` fewer times than the
// 1-token x 16-head kernel while fitting 2 CTAs/SM (`<= 112.5 KB` dynamic SMEM, `<= 256` TMEM
// cols, 0 static SMEM, 0 register spills).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "hlse_pdl.h"

#ifndef DSPARK_DRAFTS
#define DSPARK_DRAFTS 5
#endif

namespace {

constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;

__device__ __forceinline__ uint8_t ld_g_u8(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ int32_t ld_g_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_g_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_g_kv_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xFFu;
  exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float dsv41_inv_e8m0(uint8_t exp_code) {
  uint32_t bits = (exp_code < 254u) ? ((254u - static_cast<uint32_t>(exp_code)) << 23)
                                    : ((exp_code == 254u) ? 0x00400000u : 0u);
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ void dsv41_sincosf(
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

__device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t u) {
  __nv_bfloat162 b;
  asm("mov.b32 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&b)) : "r"(u));
  return __bfloat1622float2(b);
}

__device__ __forceinline__ uint32_t f2_to_half2_u32(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float dsv41_fast_exp2(float x) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ int64_t plane_row(
    int64_t row, int64_t page, int64_t page_stride, int64_t width) {
  return (row / page) * page_stride + (row % page) * width;
}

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
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void bar_sync_c() {
  asm volatile("bar.sync 1, 128;" : : : "memory");
}

__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void tcgen05_mma_f16(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc));
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

__device__ __forceinline__ void tcgen05_ld_x8(uint32_t r[8], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7])
      : "r"(addr));
}

__device__ __forceinline__ void tcgen05_st_x8(const uint32_t r[8], uint32_t addr) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : : "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
          "r"(addr));
}

__device__ __forceinline__ __half2 dequant_e4m3x2_h2(uint16_t two_bytes) {
  __half2_raw h2 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_bytes), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ __half e8m0_to_h(uint8_t code) {
  return __float2half(__uint_as_float(static_cast<uint32_t>(code) << 23));
}

__device__ __forceinline__ int sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint4 pick_sub(const uint4 (&o)[4], int sub) {
  const bool odd = (sub & 1) != 0;
  const uint4 lo = odd ? o[1] : o[0];
  const uint4 hi = odd ? o[3] : o[2];
  return (sub & 2) ? hi : lo;
}

__device__ __forceinline__ void epilogue_inv_rope_quant_chunk(
    uint4 raw,
    int c8_idx,
    const float* s_cos,
    const float* s_sin,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int64_t head_g) {
  float2 f0 = bf16x2_u32_to_f2(raw.x);
  float2 f1 = bf16x2_u32_to_f2(raw.y);
  float2 f2 = bf16x2_u32_to_f2(raw.z);
  float2 f3 = bf16x2_u32_to_f2(raw.w);
  if (c8_idx >= 56) {
    int pb = (c8_idx - 56) * 4;
    auto rot = [&](float2 f, int j) -> float2 {
      float c = s_cos[pb + j];
      float ns = s_sin[pb + j];
      __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * ns, f.x * ns + f.y * c);
      return __bfloat1622float2(r2);
    };
    f0 = rot(f0, 0);
    f1 = rot(f1, 1);
    f2 = rot(f2, 2);
    f3 = rot(f3, 3);
  }
  float amax = fmaxf(
      fmaxf(1e-4f, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)))),
      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = dsv41_inv_e8m0(exp_code);
  uint32_t p01 = static_cast<uint32_t>(dsv41_pack_e4m3x2(f0.x * inv_scale, f0.y * inv_scale)) |
                 (static_cast<uint32_t>(dsv41_pack_e4m3x2(f1.x * inv_scale, f1.y * inv_scale)) << 16);
  uint32_t p23 = static_cast<uint32_t>(dsv41_pack_e4m3x2(f2.x * inv_scale, f2.y * inv_scale)) |
                 (static_cast<uint32_t>(dsv41_pack_e4m3x2(f3.x * inv_scale, f3.y * inv_scale)) << 16);
  reinterpret_cast<uint2*>(out_codes)[head_g * 64 + c8_idx] = make_uint2(p01, p23);
  if ((c8_idx & 3) == 0) {
    out_scales[head_g * 16 + (c8_idx >> 2)] = exp_code;
  }
}

}  // namespace

// Grid: (requests, heads / 8, 1), Block: (256, 1, 1) (8 warps, 2 CTAs/SM, PDL).
// Processes all `D = DSPARK_DRAFTS` (`2..=5`) draft tokens x `8` heads (`N_Q = 8 * D`) of one
// request per CTA, sharing each MXFP8 context/block KV load and dequant across all `D` tokens.
extern "C" __global__ void __launch_bounds__(256, 2) dspark_attend_grouped_sm100(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ bk_codes_ptr,
    const uint8_t* __restrict__ bk_scales_ptr,
    const __nv_bfloat16* __restrict__ draft_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ anchor_pos_ptr,
    const int32_t* __restrict__ block_pos_ptr,
    const float* __restrict__ sink_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    int64_t requests,
    int64_t heads,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t stage_off,
    int64_t page_size,
    int64_t window,
    float scale) {
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);

  static_assert(DSPARK_DRAFTS >= 2 && DSPARK_DRAFTS <= 5, "DSPARK_DRAFTS must be in 2..=5");
  constexpr int D = DSPARK_DRAFTS;
  constexpr int N_Q = D * 8;                          // 16, 24, 32, or 40
  constexpr int Q_TILE_BYTES = N_Q * 128;             // 2048..5120 B (1024 B aligned)
  constexpr int STRIDE = (N_Q + 15) & ~15;            // 16, 32, 32, or 48
  constexpr int TMEM_COLS = (STRIDE * 5 <= 128) ? 128 : 256;

  // Zero static SMEM: every buffer lives in `extern __shared__` so host launch sizing is exact.
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                              // 65,536 B
  uint8_t* s_q = s_k + 65536;                                           // 8 * Q_TILE_BYTES
  uint8_t* s_p = s_q + 8 * Q_TILE_BYTES;                                // Q_TILE_BYTES (reused for cos/sin)
  float (*s_sc)[68] = reinterpret_cast<float (*)[68]>(s_p + Q_TILE_BYTES);  // 2,176 B
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 8);            // 32 B
  float* s_m = reinterpret_cast<float*>(s_mbars + 4);                   // N_Q * 4 B
  float* s_l = s_m + N_Q;                                               // N_Q * 4 B
  float* s_alpha = s_l + N_Q;                                           // N_Q * 4 B (reused for s_inv)
  int32_t (*s_held)[64] = reinterpret_cast<int32_t (*)[64]>(s_alpha + N_Q);  // 512 B
  uint8_t (*s_valid)[64] = reinterpret_cast<uint8_t (*)[64]>(s_held + 2);    // 128 B
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_valid + 2);          // 4 B
  // 8-byte aligned 64-bit rescale mask for up to 40 queries.
  uint64_t* s_rescale_mask = reinterpret_cast<uint64_t*>(s_tmem + 2);   // 8 B

  // Alias `s_p` (dead during Q load and during epilogue) for `s_cos[D][32]` and `s_sin[D][32]`.
  float (*s_cos)[32] = reinterpret_cast<float (*)[32]>(s_p);
  float (*s_sin)[32] = reinterpret_cast<float (*)[32]>(s_p + D * 32 * sizeof(float));

  const int req = static_cast<int>(blockIdx.x);
  const int h0 = static_cast<int>(blockIdx.y) * 8;
  const bool oob = (req >= requests || h0 >= heads);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);
  const uint32_t p_ready = smem_u32(&s_mbars[2]);

  // Pre-PDL-wait setup: SMEM init + immutable `sink`/`freq` preload overlap predecessor tail.
  float sink_pre = 0.0f;
  if (!oob && tid < N_Q) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    sink_pre = __ldg(sink_ptr + h0 + (tid & 7));
  }
  if (!oob && tid == 32) {
    mbar_init(qk_done, 1);
    mbar_init(pv_done, 1);
    mbar_init(p_ready, 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  // Every warp `>= 1` preloads `freq_ptr[lane]` so both Q-load (`warps 1..D`) and epilogue
  // (`warps 4..7`) compute RoPE `sincosf` with zero post-wait weight loads.
  const float freq_pre = (!oob && warp >= 1) ? __ldg(freq_ptr + lane) : 0.0f;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (oob) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 : : "r"(a), "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (warp >= 1 && warp <= D) {
    const int d = warp - 1;
    float s, c;
    dsv41_sincosf(
        static_cast<float>(ld_g_i32(block_pos_ptr + static_cast<int64_t>(req) * D + d)) * freq_pre,
        &s,
        &c);
    s_cos[d][lane] = c;
    s_sin[d][lane] = -s;
  }

  const int32_t anchor = ld_g_i32(anchor_pos_ptr + req);
  const int32_t ctx_len = max(0, min(anchor, static_cast<int32_t>(window)));
  const int32_t ctx_start = anchor - ctx_len;
  const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;
  const int ctx_blks = (ctx_len + 63) >> 6;
  const int tot_blks = ctx_blks + 1;

  auto resolve_dspark_blk = [&](int blk, int buf, int rtid) {
    if (rtid < 64) {
      if (blk < ctx_blks) {
        int32_t off = blk * 64 + rtid;
        if (off < ctx_len) {
          int32_t src = ctx_start + off;
          int32_t pg = ld_g_i32(req_table + (src / static_cast<int32_t>(page_size)));
          s_held[buf][rtid] = (pg < 0) ? 0
                                       : pg * static_cast<int32_t>(page_size) +
                                             (src % static_cast<int32_t>(page_size));
          s_valid[buf][rtid] = (pg < 0) ? 0u : 1u;
        } else {
          s_valid[buf][rtid] = 0u;
          s_held[buf][rtid] = 0;
        }
      } else {
        s_valid[buf][rtid] = (rtid < D) ? 1u : 0u;
        s_held[buf][rtid] = req * D + rtid;
      }
    }
  };

  if (warp == 6 || warp == 7) {
    resolve_dspark_blk(0, 0, tid - 192);
  }
  __syncthreads();

  // Load `Q[N_Q, 512]` BF16 -> `s_q[8][N_Q, 64]` FP16 (`SWIZZLE_128B`) with fused forward partial
  // RoPE (`c8_q >= 56`). `N_Q` is a multiple of 8, so 4 row-lanes stride cleanly with zero tail.
  const int c8_q = tid & 63;
  const int tile_q = c8_q >> 3;
  const int c16_q = c8_q & 7;
#pragma unroll 1
  for (int r = (tid >> 6); r < N_Q; r += 4) {
    const int d = r >> 3;
    const int hl = r & 7;
    const int64_t tok = static_cast<int64_t>(req) * D + d;
    const __nv_bfloat16* qrow = q_ptr + (tok * heads + (h0 + hl)) * 512;
    uint4 b8 = ld_g_u4(reinterpret_cast<const uint4*>(qrow + c8_q * 8));
    uint32_t u[4] = {b8.x, b8.y, b8.z, b8.w};
    uint32_t h[4];
    if (c8_q >= 56) {
      int pb = (c8_q - 56) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = bf16x2_u32_to_f2(u[j]);
        float c = s_cos[d][pb + j];
        float s = -s_sin[d][pb + j];
        __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
        float2 rf = __bfloat1622float2(r2);
        h[j] = f2_to_half2_u32(rf.x, rf.y);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = bf16x2_u32_to_f2(u[j]);
        h[j] = f2_to_half2_u32(f.x, f.y);
      }
    }
    *reinterpret_cast<uint4*>(s_q + tile_q * Q_TILE_BYTES + sw128_off(r, c16_q)) =
        make_uint4(h[0], h[1], h[2], h[3]);
  }
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  constexpr uint32_t IDESC_QK =
      (4u << 24) | (static_cast<uint32_t>(N_Q >> 3) << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV =
      (4u << 24) | (static_cast<uint32_t>(N_Q >> 3) << 17) | (1u << 15) | (1u << 4);
  const float scale_log2 = scale * kLog2e;

  const int hw = tid >> 4;
  const int hl = tid & 15;
  const int k_tile = hl >> 1;
  const int k_c16_base = (hl & 1) << 2;
  const int k_rot = (hl >> 1) & 3;
  uint8_t* const dst_tile = s_k + k_tile * 8192;
  const uint32_t warp_row = static_cast<uint32_t>(warp & 3) << 21;

  uint32_t ph = 0u;
  int cur_buf = 0;

  for (int blk = 0; blk < tot_blks; ++blk) {
    const int next_buf = cur_buf ^ 1;
    const bool is_ctx = (blk < ctx_blks);

    // All 8 warps load & dequant 64 MXFP8 keys ONCE for all `N_Q` queries.
#pragma unroll 1
    for (int grp = 0; grp < 2; ++grp) {
      uint4 p0[2], p1[2];
      uint8_t eb[2], va[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int row = (grp * 2 + j) * 16 + hw;
        uint8_t v = s_valid[cur_buf][row];
        va[j] = v;
        if (v) {
          const int64_t held = static_cast<int64_t>(s_held[cur_buf][row]);
          const uint8_t* c_ptr;
          const uint8_t* s_ptr;
          if (is_ctx) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                draft_plane_ptr + plane_row(held, page_size, page_stride, width) + stage_off);
            c_ptr = base + hl * 32;
            s_ptr = base + 512 + hl;
          } else {
            c_ptr = bk_codes_ptr + held * 512 + hl * 32;
            s_ptr = bk_scales_ptr + held * 16 + hl;
          }
          const uint4* c4 = reinterpret_cast<const uint4*>(c_ptr);
          p0[j] = ld_g_kv_u4(c4 + 0);
          p1[j] = ld_g_kv_u4(c4 + 1);
          eb[j] = ld_g_u8(s_ptr);
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int row = (grp * 2 + j) * 16 + hw;
        if (!va[j]) {
          uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            int sub = (s + k_rot) & 3;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16_base + sub)) = z;
          }
        } else {
          __half2 sh = __half2half2(e8m0_to_h(eb[j]));
          const uint32_t w[8] = {p0[j].x, p0[j].y, p0[j].z, p0[j].w,
                                 p1[j].x, p1[j].y, p1[j].z, p1[j].w};
          uint4 o[4];
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const uint32_t w0 = w[2 * sub];
            const uint32_t w1 = w[2 * sub + 1];
            o[sub] = make_uint4(
                half2_to_u32(__hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w0 & 0xFFFFu)), sh)),
                half2_to_u32(__hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w0 >> 16)), sh)),
                half2_to_u32(__hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w1 & 0xFFFFu)), sh)),
                half2_to_u32(__hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w1 >> 16)), sh)));
          }
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int sub = (s + k_rot) & 3;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16_base + sub)) =
                pick_sub(o, sub);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp < 4) {
      if (tid == 0) *s_rescale_mask = 0ULL;
      mbar_wait(qk_done, ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");

      // Stream softmax one draft (`8` heads) at a time through `s_sc[8][68]` (`2,176 B`), keeping
      // all 128 threads active (`16` threads/head x `4` keys/thread -> coalesced `float4` loads &
      // `uint2` `SWIZZLE_128B` `s_p` stores).
#pragma unroll 1
      for (int d = 0; d < D; ++d) {
        {
          uint32_t r[8];
          tcgen05_ld_x8(r, tmem + static_cast<uint32_t>(d * 8) + warp_row);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
          if (lane < 16) {
            const int key = warp * 16 + lane;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
              s_sc[h][key] = __uint_as_float(r[h]);
            }
          }
        }
        bar_sync_c();

        {
          const int h = tid >> 4;     // 0..7
          const int sl = tid & 15;    // 0..15 (4 keys/thread)
          const int q = d * 8 + h;
          float4 s0 = *reinterpret_cast<const float4*>(&s_sc[h][sl * 4]);
          float sv[4] = {s0.x, s0.y, s0.z, s0.w};
          uint8_t vm[4];
          float mx = -1e38f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint8_t v = s_valid[cur_buf][sl * 4 + i];
            vm[i] = v;
            if (v) {
              sv[i] *= scale_log2;
              mx = fmaxf(mx, sv[i]);
            } else {
              sv[i] = -1e38f;
            }
          }
#pragma unroll
          for (int step = 8; step >= 1; step >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, step, 16));
          }
          const float m_old = s_m[q];
          const float m_new = fmaxf(m_old, mx);
          float psum = 0.0f;
          uint32_t p2[2];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            float p0 = vm[2 * i + 0] ? dsv41_fast_exp2(sv[2 * i + 0] - m_new) : 0.0f;
            float p1 = vm[2 * i + 1] ? dsv41_fast_exp2(sv[2 * i + 1] - m_new) : 0.0f;
            p2[i] = f2_to_half2_u32(p0, p1);
            psum += p0 + p1;
          }
          *reinterpret_cast<uint2*>(s_p + sw128_off(q, sl >> 1) + ((sl & 1) << 3)) =
              make_uint2(p2[0], p2[1]);
#pragma unroll
          for (int step = 8; step >= 1; step >>= 1) {
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, step, 16);
          }
          if (sl == 0) {
            const float alpha = dsv41_fast_exp2(m_old - m_new);
            s_alpha[q] = alpha;
            s_m[q] = m_new;
            s_l[q] = s_l[q] * alpha + psum;
            if (alpha != 1.0f) {
              atomicOr(reinterpret_cast<unsigned long long*>(s_rescale_mask), 1ULL << q);
            }
          }
        }
        bar_sync_c();
      }

      const uint64_t rmask = *s_rescale_mask;
      if (blk > 0 && rmask != 0ULL) {
#pragma unroll 1
        for (int d = 0; d < D; ++d) {
          if (((rmask >> (d * 8)) & 0xFFULL) == 0ULL) continue;
#pragma unroll 1
          for (int p = 0; p < 4; ++p) {
            uint32_t r[8];
            const uint32_t addr =
                (tmem + static_cast<uint32_t>(STRIDE + p * STRIDE + d * 8)) + warp_row;
            tcgen05_ld_x8(r, addr);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
            for (int h = 0; h < 8; ++h) {
              r[h] = __float_as_uint(__uint_as_float(r[h]) * s_alpha[d * 8 + h]);
            }
            tcgen05_st_x8(r, addr);
          }
        }
        asm volatile("tcgen05.wait::st.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(p_ready);
    } else if (warp == 4) {
      if (elect_one()) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          uint64_t da = make_desc_sw128(smem_u32(s_k + t * 8192));
          uint64_t db = make_desc_sw128(smem_u32(s_q + t * Q_TILE_BYTES));
          tcgen05_mma_f16(tmem, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
          tcgen05_mma_f16(tmem, da + 2, db + 2, IDESC_QK, 1);
          tcgen05_mma_f16(tmem, da + 4, db + 4, IDESC_QK, 1);
          tcgen05_mma_f16(tmem, da + 6, db + 6, IDESC_QK, 1);
        }
        tcgen05_commit(qk_done);
      }
      if (lane == 0) mbar_wait(p_ready, ph);
      __syncwarp();
      if (elect_one()) {
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const int first_acc = (blk == 0) ? 0 : 1;
        uint64_t dp = make_desc_sw128(smem_u32(s_p));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t col = tmem + static_cast<uint32_t>(STRIDE + p * STRIDE);
          uint64_t dk0 = make_desc_sw128(smem_u32(s_k + (2 * p) * 8192));
          uint64_t dk1 = make_desc_sw128(smem_u32(s_k + (2 * p + 1) * 8192));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            tcgen05_mma_f16(col, dk0 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : first_acc);
            tcgen05_mma_f16(
                col + (16u << 16), dk1 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : first_acc);
          }
        }
        tcgen05_commit(pv_done);
      }
      if (lane == 0) mbar_wait(pv_done, ph);
      __syncwarp();
    } else if (blk + 1 < tot_blks && (warp == 5 || warp == 6)) {
      resolve_dspark_blk(blk + 1, next_buf, tid - 160);
    }

    __syncthreads();
    cur_buf = next_buf;
    ph ^= 1u;
  }

  // Epilogue: warps 0..3 drain `O_acc` into dead `s_k` (`s_epi[N_Q][512]` <= `40,960 B`),
  // while warps 4..7 recompute `s_cos/s_sin` into dead `s_p` in parallel at zero latency cost.
  const int ss = lane >> 4;
  const int sr = lane & 15;
  if (tid < N_Q) {
    s_alpha[tid] =
        (s_l[tid] > 0.0f) ? (1.0f / (s_l[tid] + __expf(sink_pre - s_m[tid] * kLn2))) : 0.0f;
  }
  if (warp < 4) {
    bar_sync_c();
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll 1
    for (int d = 0; d < D; ++d) {
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        uint32_t r[8];
        tcgen05_ld_x8(
            r, (tmem + static_cast<uint32_t>(STRIDE + p * STRIDE + d * 8)) + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        const int col = (p * 2 + ss) * 64 + warp * 16 + sr;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          const int q = d * 8 + h;
          s_epi[q][col] = __float2bfloat16(__uint_as_float(r[h]) * s_alpha[q]);
        }
      }
    }
  } else {
    const int d0 = warp - 4;
    for (int d = d0; d < D; d += 4) {
      float s, c;
      dsv41_sincosf(
          static_cast<float>(ld_g_i32(block_pos_ptr + static_cast<int64_t>(req) * D + d)) *
              freq_pre,
          &s,
          &c);
      s_cos[d][lane] = c;
      s_sin[d][lane] = -s;
    }
  }
  __syncthreads();

  __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
  constexpr int TOTAL_CHUNKS = N_Q * 64;
#pragma unroll 1
  for (int idx = tid; idx < TOTAL_CHUNKS; idx += 256) {
    const int q = idx >> 6;
    const int c8 = idx & 63;
    const int d = q >> 3;
    const int hl = q & 7;
    const int64_t tok = static_cast<int64_t>(req) * D + d;
    const int64_t hg_idx = tok * heads + (h0 + hl);
    uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[q][c8 * 8]);
    epilogue_inv_rope_quant_chunk(
        raw, c8, s_cos[d], s_sin[d], out_codes_ptr, out_scales_ptr, hg_idx);
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 : : "r"(tmem), "n"(TMEM_COLS));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
