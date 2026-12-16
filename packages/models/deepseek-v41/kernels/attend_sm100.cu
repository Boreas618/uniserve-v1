// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a `tcgen05.mma.cta_group::1.kind::f16` Sparse MXFP8 + NVFP4
// Attention with fused forward Q-RoPE (`DSV41_ROPE_Q=1`) and inverse partial-RoPE + per-32
// MXFP8 quantization (`DSV41_FUSE_QUANT=1`):
//   - dsv41_attend_cuda (16 heads/CTA, 4 warps, 128 TMEM cols, 2 CTAs/SM): unrolled low-BS path
//     with fused Q-RoPE, 1-pass `s_k` epilogue, coherent PDL loads, and strict TMEM dealloc order.
//   - dsv41_attend_h16_8w_cuda (16 heads/CTA, 8 warps, 128 TMEM cols, 2 CTAs/SM): coalesced
//     16-lane/row KV loads (4 rows/half-warp), zero-bank-conflict rotated `STS.128`, persistent
//     TMEM `O_acc` with conditional in-place rescale (`PV` `acc=1` directly, zero post-PV drain),
//     overlapped next-block prefetch across softmax + PV, fused Q-RoPE, 1-pass `s_k` epilogue,
//     and zero-HBM `PARTS in {2, 4}` Blackwell cluster DSMEM split-K reduction + inv-RoPE + MXFP8
//     quantization (`DSV41_CLUSTER_REDUCE=1`, `num_ctas = PARTS`).
//   - dsv41_attend_h32_cuda: retained 32-head/CTA persistent variant for TP1/TP2 shapes.
//   - dsv41_attend_g4_k64_cuda (12 warps = 384 th, 1 CTA/SM, 213 KB dyn SMEM, 512 TMEM cols):
//     4-token request-grouped double-buffered Producer/Consumer `Q[64, 512]` pipeline
//     (`M=64, N=64` QK MMA + wide `M=64, N=256` B-transposed PV MMA, 1D TMA `Q`/`dedup_upack`
//     load + all-12-warp power-of-2 Q convert, coherent `L1::evict_first.L2::256B` KV loads,
//     32-lane `fma.rn.f32x2`/`mul.rn.f32x2` Softmax + double-buffered TMEM O-rescale, coalesced
//     12-warp `STG.E.128` 2-CTA cluster DSMEM split-K reduction + inv-RoPE + MXFP8 quantization
//     (`DSV41_CLUSTER_REDUCE=1`, `num_ctas = 2`) & direct `PARTS=1` MXFP8 epilogues, zero-stack
//     FP64 `dsv41_sincosf`) consuming once-per-indexer pre-deduped KV slot tables
//     (`dsv41_dedup_selection_g4_cuda`) for ~4x lower sparse KV bandwidth at high-BS verify
//     (`tokens >= 256`).
//   - dsv41_dedup_selection_g4_cuda (16 warps = 512 th, 2 CTAs/SM, 32 KB SMEM): runs once per
//     indexer group (8x/step) with warp-ballot bitmasks, hit short-circuiting, coalesced
//     `LDG.E.128` SMEM page-table staging, and `STG.E.128` bursts to deterministically deduplicate
//     4-token top-512 lists and pre-resolve physical KV slots with coherent PDL loads.
//   - dsv41_attend_reduce_cuda / dsv41_attend_reduce_inv_quant_cuda /
//     dsv41_attend_reduce_inv_quant_tok_cuda: 16B-aligned (`kPartialStride = 516`) `LDG.E.128`
//     split-K reduction with a 16-warp 1-CTA/token `STG.E.128` path for high-BS `HEADS=16`
//     overlapping single-warp `dsv41_sincosf` against all-head accumulation.
//   - dspark_attend_inv_quant_sm100: 8-warp 2-CTA/SM persistent-TMEM coalesced MXFP8 block
//     attention with Blackwell PDL, zero-stack `dsv41_sincosf`, and 1-pass `s_k` epilogue.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "hlse_pdl.h"

#ifndef DSV41_HEADS
#define DSV41_HEADS 32
#endif
#ifndef DSV41_DIM
#define DSV41_DIM 512
#endif
#ifndef DSV41_WINDOW
#define DSV41_WINDOW 128
#endif
#ifndef DSV41_TOPK
#define DSV41_TOPK 512
#endif
#ifndef DSV41_RATIO
#define DSV41_RATIO 1
#endif
#ifndef DSV41_PARTS
#define DSV41_PARTS 1
#endif
#ifndef DSV41_PAGE
#define DSV41_PAGE 64
#endif
#ifndef DSV41_YARN
#define DSV41_YARN 0
#endif
#ifndef DSV41_FUSE_QUANT
#define DSV41_FUSE_QUANT 0
#endif
#ifndef DSV41_ROPE_Q
#define DSV41_ROPE_Q 0
#endif
#ifndef DSV41_Q_ROW_STRIDE
#define DSV41_Q_ROW_STRIDE (DSV41_HEADS * DSV41_DIM)
#endif
#ifndef DSV41_PREDEDUP
#define DSV41_PREDEDUP 0
#endif
#ifndef DSV41_CLUSTER_REDUCE
#define DSV41_CLUSTER_REDUCE 0
#endif
#ifndef DSV41_SPLITKV
#define DSV41_SPLITKV 0
#endif
#ifndef DSV41_O_SCALE_MN_U32
#define DSV41_O_SCALE_MN_U32 0
#endif
#ifndef DSV41_H64_INTERLEAVED
#define DSV41_H64_INTERLEAVED 0
#endif

namespace {

[[maybe_unused]] constexpr int kBlockN = 64;
// 16-byte aligned split-K partial stride (`516` floats = 2,064 B; channels 0..511 + (m, l) at 512..513).
[[maybe_unused]] constexpr int kPartialStride = DSV41_DIM + 4;

// Coherent global loads (never `LDG.E.CONSTANT`, never hoisted above `griddepcontrol.wait`).
[[maybe_unused]] __device__ __forceinline__ uint8_t ld_g_u8(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}

[[maybe_unused]] __device__ __forceinline__ uint16_t ld_g_u16(const uint16_t* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ int32_t ld_g_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ int64_t ld_g_i64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint2 ld_g_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float2 ld_g_f2(const float2* p) {
  float2 v;
  asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ float4 ld_g_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

[[maybe_unused]] __device__ __forceinline__ uint4 ld_g_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// Coherent streaming KV cache load (NO `.nc` — safe with same-step `write_kv`/`compress`):
// evicts streaming KV rows first in L1 so `Q`/`s_upack`/`partial_ptr` stay hot, while prefetching
// full 256 B cache lines into L2 on the first sector miss.
[[maybe_unused]] __device__ __forceinline__ uint4 ld_g_kv_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// L2 prefetch of a step-written KV row's line (issued only after `griddepcontrol.wait`). It moves no
// data into registers and changes no value: a later coherent load of the line hits L2 instead of
// waiting on HBM.
[[maybe_unused]] __device__ __forceinline__ void prefetch_kv_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
}

[[maybe_unused]] __device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xFFu;
  exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
  return static_cast<uint8_t>(exp);
}

// Exact bit-shift reciprocal of power-of-two UE8M0 scale `2^(exp_code - 127)` -> `2^(127 - exp_code)`.
[[maybe_unused]] __device__ __forceinline__ float dsv41_inv_e8m0(uint8_t exp_code) {
  uint32_t bits = (exp_code < 254u) ? ((254u - static_cast<uint32_t>(exp_code)) << 23)
                                    : ((exp_code == 254u) ? 0x00400000u : 0u);
  return __uint_as_float(bits);
}

[[maybe_unused]] __device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

[[maybe_unused]] __device__ __forceinline__ float dsv41_yarn_freq(
    float freq, int pair, float factor, float low, float high) {
  float ramp = fminf(
      fmaxf(__fdiv_rn(__fsub_rn(static_cast<float>(pair), low), __fsub_rn(high, low)), 0.0f),
      1.0f);
  float smooth = __fsub_rn(1.0f, ramp);
  return __fadd_rn(
      __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)), __fmul_rn(freq, smooth));
}

// Branchless 0-stack exact FP64-reduced sincosf for IEEE-754 FP32 RoPE angles up to 1M+ context
// (`max_abs <= 5.96e-8` / `<= 0.5 ULP_f32` around 1.0). Eliminates libdevice `sincosf`'s 32 B
// local-memory stack frame, 5 LDL/STL spills, Payne-Hanek constant-table LDG, and
// `|theta| > 48039` warp divergence at 128K context across all attention & reduce launches.
[[maybe_unused]] __device__ __forceinline__ void dsv41_sincosf(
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

[[maybe_unused]] __device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t u) {
  __nv_bfloat162 b;
  asm("mov.b32 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&b)) : "r"(u));
  return __bfloat1622float2(b);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t f2_to_half2_u32(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(HLSE_KERNEL_ATTEND) || defined(HLSE_KERNEL_ATTEND_H16_8W) || \
    defined(HLSE_KERNEL_ATTEND_H16_LEAN) || defined(HLSE_KERNEL_ATTEND_H32) || \
    defined(HLSE_KERNEL_ATTEND_G4_K64) || defined(HLSE_KERNEL_ATTEND_H64_K64) || \
    defined(HLSE_KERNEL_DSPARK_ATTEND_H64_K64) || defined(HLSE_KERNEL_DEDUP_G4) || \
    defined(HLSE_KERNEL_DSPARK_ATTEND_INV_QUANT)

[[maybe_unused]] constexpr float kLog2e = 1.44269504088896340736f;
[[maybe_unused]] constexpr float kLn2 = 0.69314718055994530942f;

[[maybe_unused]] __device__ __forceinline__ float dsv41_fast_exp2(float x) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

[[maybe_unused]] __device__ __forceinline__ float g4_fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

[[maybe_unused]] __device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void bar_sync_c() {
  asm volatile("bar.sync 1, 128;" : : : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void bar_sync_p() {
  asm volatile("bar.sync 2, 128;" : : : "memory");
}

// The element offset of row `row` of a plane, `row` naming the page `row / page` of the
// request's table and the position `row % page` in it. The planes are fields of the context's
// pages in the device arena: a plane's pages lie `page_stride` elements apart, a page's rows
// `width` apart. Row indices stay page-relative (`page * page + position`) so the packed `u32`
// selections (`held << 4 | mask`) keep their range; only the address multiplies out the stride.
[[maybe_unused]] __device__ __forceinline__ int64_t plane_row(
    int64_t row, int64_t page, int64_t page_stride, int64_t width) {
  return (row / page) * page_stride + (row % page) * width;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

[[maybe_unused]] __device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

[[maybe_unused]] __device__ __forceinline__ void mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

[[maybe_unused]] __device__ __forceinline__ void mbar_inval(uint32_t addr) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(addr) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ uint64_t make_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

[[maybe_unused]] __device__ __forceinline__ uint64_t make_desc_sw128_lbo8k(uint32_t addr) {
  // SWIZZLE_128B descriptor with LBO = 8192 B (512 << 16) spanning adjacent 64-col SMEM tiles.
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | (512ULL << 16) | 0x4000404000000000ULL;
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_f16(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_mma_ts_f16(
    uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p; }"
      : : "r"(d), "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_ld_x16(uint32_t r[16], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15])
      : "r"(addr));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_st_x16(
    const uint32_t r[16], uint32_t addr) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 "
      "[%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n"
      : : "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
          "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]),
          "r"(r[15]), "r"(addr));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_ld_x32(uint32_t r[32], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]),
        "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),
        "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(addr));
}

[[maybe_unused]] __device__ __forceinline__ void tcgen05_st_x32(
    const uint32_t r[32], uint32_t addr) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};\n"
      : : "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
          "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]),
          "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]),
          "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]),
          "r"(r[29]), "r"(r[30]), "r"(r[31]), "r"(addr));
}

[[maybe_unused]] __device__ __forceinline__ __half2 dequant_e2m1x2_h2(uint8_t byte) {
  __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  return *reinterpret_cast<const __half2*>(&h2);
}

[[maybe_unused]] __device__ __forceinline__ __half2 dequant_e4m3x2_h2(uint16_t two_bytes) {
  __half2_raw h2 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_bytes), __NV_E4M3);
  return *reinterpret_cast<const __half2*>(&h2);
}

[[maybe_unused]] __device__ __forceinline__ __half e8m0_to_h(uint8_t code) {
  return __float2half(__uint_as_float(static_cast<uint32_t>(code) << 23));
}

[[maybe_unused]] __device__ __forceinline__ int sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

// The converted 16-byte chunk `sub` (a lane-dependent rotation index, 0..3) of `o`, selected
// without branches: the rotation only spreads a quarter-warp's `STS.128` over distinct banks.
[[maybe_unused]] __device__ __forceinline__ uint4 pick_sub(const uint4 (&o)[4], int sub) {
  const bool odd = (sub & 1) != 0;
  const uint4 lo = odd ? o[1] : o[0];
  const uint4 hi = odd ? o[3] : o[2];
  return (sub & 2) ? hi : lo;
}

// Convert 8 BF16 query values (`uint4`) to 8 FP16 values (`uint4`), optionally applying bit-exact
// forward partial-RoPE on channels `448..511` (`c8 >= 56`). `s_sin` holds `-sin(theta)`.
[[maybe_unused]] __device__ __forceinline__ uint4 q_bf16x8_to_fp16x8(
    uint4 b8, int c8, const float* s_cos, const float* s_sin) {
  uint32_t u[4] = {b8.x, b8.y, b8.z, b8.w};
  uint32_t h[4];
#if DSV41_ROPE_Q
  if (c8 >= 56) {
    int pb = (c8 - 56) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = bf16x2_u32_to_f2(u[j]);
      float c = s_cos[pb + j];
      float s = -s_sin[pb + j];
      __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
      float2 rf = __bfloat1622float2(r2);
      h[j] = f2_to_half2_u32(rf.x, rf.y);
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
  }
#endif
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f = bf16x2_u32_to_f2(u[j]);
    h[j] = f2_to_half2_u32(f.x, f.y);
  }
  return make_uint4(h[0], h[1], h[2], h[3]);
}

[[maybe_unused]] __device__ __forceinline__ int32_t find_request(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  int32_t lo = 0;
  int32_t hi = requests - 1;
  while (lo < hi) {
    int32_t mid = (lo + hi + 1) >> 1;
    if (ld_g_i32(offsets + mid) <= token) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Note: `out_valid` and `out_held` point to CTA shared memory; omit `__restrict__`
// so barriers across loop iterations cannot be misordered.
[[maybe_unused]] __device__ __forceinline__ void resolve_block_keys(
    int32_t block,
    int32_t win_blocks,
    int32_t win_len,
    int32_t win_start,
    int32_t n_entries,
    bool writes,
    const int32_t* __restrict__ listed,
    const int32_t* __restrict__ req_table,
    uint8_t* out_valid,
    int64_t* out_held,
    int tid) {
  if (tid < kBlockN) {
    bool v = false;
    int64_t h = 0;
    if (block < win_blocks) {
      int32_t off = block * kBlockN + tid;
      if (off < win_len) {
        int32_t src = win_start + off;
        int32_t pg = ld_g_i32(req_table + (src / DSV41_PAGE));
        // A table entry naming no page (`NO_PAGE`, -1 as I32: an unheld entry, an idle row's
        // padding) is no key.
        v = (pg >= 0);
        h = v ? static_cast<int64_t>(pg) * DSV41_PAGE + (src % DSV41_PAGE) : 0;
      }
    } else if constexpr (DSV41_TOPK > 0) {
      int32_t off = (block - win_blocks) * kBlockN + tid;
      if (off < n_entries && writes) {
        int32_t grp = ld_g_i32(listed + off);
        if (grp >= 0) {
          int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
          int32_t pg = ld_g_i32(req_table + (src / DSV41_PAGE));
          v = (pg >= 0);
          h = v ? static_cast<int64_t>(pg) * DSV41_PAGE + (src % DSV41_PAGE) : 0;
        }
      }
    }
    out_valid[tid] = v ? 1 : 0;
    out_held[tid] = h;
  }
}

// Stack-free inverse partial-RoPE + per-32 MXFP8 quantization of 8 BF16 outputs (`uint4`).
[[maybe_unused]] __device__ __forceinline__ void epilogue_inv_rope_quant_chunk(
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

#if DSV41_CLUSTER_REDUCE
// Blackwell sm_100a thread-block cluster DSMEM helpers for fused zero-HBM split-K reduction:
//   - `dsv41_cluster_sync_relaxed` emits `UCGABAR_ARV` + `UCGABAR_WAIT` with zero `MEMBAR.ALL.GPU`
//     or `ERRBAR`/`CGAERRBAR` stalls.
//   - `dsv41_stas_cluster_f4` / `_f2` emit native async DSMEM `STAS.128` / `STAS.64` directly into
//     the peer CTA's SMEM with hardware TX-byte completion into the peer's local `mb_dsmem`.
__device__ __forceinline__ void dsv41_cluster_sync_relaxed() {
  asm volatile(
      "barrier.cluster.arrive.relaxed.aligned;\n"
      "barrier.cluster.wait.aligned;\n"
      :
      :
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void dsv41_stas_cluster_f4(
    void* local_smem_ptr, uint32_t local_mbar_addr, uint32_t peer_rank, float4 v) {
  uint32_t local_addr = smem_u32(local_smem_ptr);
  asm volatile(
      "{ .reg .u32 rem, rmb;\n"
      "  mapa.shared::cluster.u32 rem, %0, %2;\n"
      "  mapa.shared::cluster.u32 rmb, %1, %2;\n"
      "  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[rem], {%3, %4, %5, %6}, [rmb]; }\n"
      :
      : "r"(local_addr), "r"(local_mbar_addr), "r"(peer_rank), "f"(v.x), "f"(v.y), "f"(v.z),
        "f"(v.w)
      : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void dsv41_stas_cluster_f2(
    void* local_smem_ptr, uint32_t local_mbar_addr, uint32_t peer_rank, float2 v) {
  uint32_t local_addr = smem_u32(local_smem_ptr);
  asm volatile(
      "{ .reg .u32 rem, rmb;\n"
      "  mapa.shared::cluster.u32 rem, %0, %2;\n"
      "  mapa.shared::cluster.u32 rmb, %1, %2;\n"
      "  st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 "
      "[rem], {%3, %4}, [rmb]; }\n"
      :
      : "r"(local_addr), "r"(local_mbar_addr), "r"(peer_rank), "f"(v.x), "f"(v.y)
      : "memory");
}

// Involutive bank-conflict-free `float4` column swizzles for cluster DSMEM reduction staging:
// - `PARTS == 2` (`64` float4/row = 256 ch): zero conflicts for both row-varying Consumer stores
//   and 16-ch/thread (`c4 = 4*tl + q`) epilogue `LDS.128` reads.
// - `PARTS == 4` (`32` float4/row = 128 ch): zero conflicts for 8-ch/thread (`c4 = 2*tl + q`) reads.
__device__ __forceinline__ int dsv41_sw_f4(int r, int c4) {
  if constexpr (DSV41_PARTS == 2) {
    return c4 ^ ((c4 >> 3) & 7) ^ (r & 7);
  } else {
    return c4 ^ ((c4 >> 3) & 1) ^ (r & 7);
  }
}
#endif

#endif  // HLSE_KERNEL_ATTEND || HLSE_KERNEL_ATTEND_H16_8W || ...

}  // namespace

// ============================================================================
// 1. 16-head/CTA 4-warp `dsv41_attend_cuda` (unrolled low-BS path, 2 CTAs/SM)
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_attend_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    const float* __restrict__ freq_ptr,
#endif
#if DSV41_FUSE_QUANT
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
#else
    __nv_bfloat16* __restrict__ out_ptr,
#endif
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    ,
    float factor,
    float low,
    float high
#endif
) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  HLSE_PDL_CONSTANT(freq_ptr);
#endif
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  const int64_t token = blockIdx.x;
  const int head_grp = blockIdx.y;
  const int part = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                                   // 65,536 B
  uint8_t* s_q = s_k + 65536;                                                // 16,384 B
  uint8_t* s_p = s_q + 16384;                                                //  2,048 B
  float (*s_sc)[kBlockN] = reinterpret_cast<float (*)[kBlockN]>(s_p + 2048); //  4,096 B
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 16);                //     32 B
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 4);               //      4 B

  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];
  __shared__ float s_inv[16];
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
#endif
  __shared__ int64_t s_held[2][kBlockN];
  __shared__ uint8_t s_valid[2][kBlockN];
  __shared__ int32_t s_meta[4];

  // Pre-PDL-wait setup: SMEM init + immutable freq preload overlap predecessor tail.
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }
  if (tid == 32) {
    mbar_init(smem_u32(&s_mbars[0]), 1);
    mbar_init(smem_u32(&s_mbars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  float freq_pre = 0.0f;
  if constexpr (DSV41_ROPE_Q != 0 || (DSV41_FUSE_QUANT != 0 && DSV41_PARTS == 1)) {
    if (warp == 1) {
      freq_pre = __ldg(freq_ptr + lane);
      if constexpr (DSV41_YARN != 0) {
        freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
      }
    }
  }
#endif

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    int32_t req =
        find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(token));
    int64_t slot = ld_g_i64(slots_ptr + token);
    int32_t writes = (slot >= 0) ? 1 : 0;
    int32_t pos = ld_g_i32(positions_ptr + token);
    if (pos < 0 || !writes) pos = 0;
    s_meta[0] = req;
    s_meta[1] = pos;
    s_meta[2] = writes;
  }
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  if constexpr (DSV41_ROPE_Q != 0 || (DSV41_FUSE_QUANT != 0 && DSV41_PARTS == 1)) {
    if (warp == 1) {
      float pos_f = static_cast<float>(ld_g_i32(positions_ptr + token));
      float s, c;
      dsv41_sincosf(pos_f * freq_pre, &s, &c);
      s_cos[lane] = c;
      s_sin[lane] = -s;
    }
  }
#endif
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  const int32_t req = s_meta[0];
  const int32_t pos = s_meta[1];
  const bool writes = (s_meta[2] != 0);

  const int32_t win_len = min(pos + 1, static_cast<int32_t>(DSV41_WINDOW));
  const int32_t win_start = pos + 1 - win_len;
  const int32_t win_blocks = (win_len + kBlockN - 1) / kBlockN;

  const int32_t n_entries =
      (DSV41_TOPK > 0 && writes) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK))
                                 : 0;
  const int32_t entry_blocks = (DSV41_TOPK > 0) ? ((n_entries + kBlockN - 1) / kBlockN) : 0;

  const int32_t total_blocks = win_blocks + entry_blocks;
  const int32_t per_part = (total_blocks + DSV41_PARTS - 1) / DSV41_PARTS;
  const int32_t b_start = part * per_part;
  const int32_t b_end = min(b_start + per_part, total_blocks);
  const bool has_work = (b_start < b_end);

  if constexpr (DSV41_PARTS > 1) {
    if (!has_work) {
      if (tid < 16) {
        float* p_h = partial_ptr +
                     ((token * DSV41_HEADS + head_grp * 16 + tid) * DSV41_PARTS + part) *
                         kPartialStride;
        p_h[DSV41_DIM] = -1e30f;
        p_h[DSV41_DIM + 1] = 0.0f;
      }
      __syncthreads();
      if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
      }
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
      return;
    }
  }

  const int32_t* __restrict__ listed = list_ptr + token * DSV41_TOPK;
  const int32_t* __restrict__ req_table = tables_ptr + static_cast<int64_t>(req) * pitch;

  // Overlap first block's key-table resolution with query load (+ optional forward Q-RoPE).
  if (has_work) {
    resolve_block_keys(
        b_start, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, s_valid[0],
        s_held[0], tid);
    const __nv_bfloat16* q_base = q_ptr + (token * DSV41_HEADS + head_grp * 16) * DSV41_DIM;
    for (int i = tid; i < 16 * 64; i += 128) {
      int r = i >> 6;
      int c8 = i & 63;
      int tile = c8 >> 3;
      int c16 = c8 & 7;
      uint4 b8 = ld_g_u4(reinterpret_cast<const uint4*>(q_base + r * 512 + c8 * 8));
#if DSV41_ROPE_Q
      uint4 h4 = q_bf16x8_to_fp16x8(b8, c8, s_cos, s_sin);
#else
      uint4 h4 = q_bf16x8_to_fp16x8(b8, c8, nullptr, nullptr);
#endif
      *reinterpret_cast<uint4*>(s_q + tile * 2048 + sw128_off(r, c16)) = h4;
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();
  }

  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);

  constexpr uint32_t IDESC_QK = (4u << 24) | (2u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (2u << 17) | (1u << 15) | (1u << 4);

  float o_acc[4][16];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
#pragma unroll
    for (int h = 0; h < 16; ++h) o_acc[p][h] = 0.0f;
  }

  const int k_pair = tid >> 1;
  const int k_half = tid & 1;
  const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
  uint32_t ph = 0u;
  int cur_buf = 0;

  uint4 pref_pks[8];
  uint4 pref_sc16;
  bool has_pref = false;

  for (int32_t block = b_start; block < b_end; ++block) {
    const bool is_win = (block < win_blocks);
    const bool kv = (s_valid[cur_buf][k_pair] != 0);

    if (!kv) {
      uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int t2 = 0; t2 < 4; ++t2) {
        uint8_t* dst_tile = s_k + (k_half * 4 + t2) * 8192;
#pragma unroll
        for (int c16 = 0; c16 < 8; ++c16) {
          *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16)) = z;
        }
      }
    } else if (is_win) {
      const uint8_t* base = reinterpret_cast<const uint8_t*>(
          win_plane_ptr + plane_row(s_held[cur_buf][k_pair], DSV41_PAGE, page_stride, width) + window_off);
      const uint4* c4 = reinterpret_cast<const uint4*>(base + k_half * 256);
      uint2 sc8 = ld_g_u2(reinterpret_cast<const uint2*>(base + 512 + k_half * 8));
      uint4 pks[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) pks[i] = ld_g_u4(c4 + i);
      uint32_t scw[2] = {sc8.x, sc8.y};
#pragma unroll
      for (int t2 = 0; t2 < 4; ++t2) {
        uint8_t* dst_tile = s_k + (k_half * 4 + t2) * 8192;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          int gi = t2 * 2 + g;
          uint8_t eb = static_cast<uint8_t>((scw[gi >> 2] >> ((gi & 3) * 8)) & 0xFFu);
          __half2 sh = __half2half2(e8m0_to_h(eb));
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            uint4 pk = pks[gi * 2 + sub];
            uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
            uint32_t o2[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o2[2 * j + 0] = half2_to_u32(
                  __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 0xFFFFu)), sh));
              o2[2 * j + 1] =
                  half2_to_u32(__hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh));
            }
            int c16 = g * 4 + sub * 2;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 0)) =
                make_uint4(o2[0], o2[1], o2[2], o2[3]);
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 1)) =
                make_uint4(o2[4], o2[5], o2[6], o2[7]);
          }
        }
      }
    } else {
      uint4 pks[8];
      uint4 sc16;
      if (has_pref) {
#pragma unroll
        for (int i = 0; i < 8; ++i) pks[i] = pref_pks[i];
        sc16 = pref_sc16;
      } else {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(
            src_plane_ptr + plane_row(s_held[cur_buf][k_pair], DSV41_PAGE, page_stride, width) + entry_off);
        const uint4* p4 = reinterpret_cast<const uint4*>(base + k_half * 128);
        sc16 = ld_g_u4(reinterpret_cast<const uint4*>(base + 256 + k_half * 16));
#pragma unroll
        for (int i = 0; i < 8; ++i) pks[i] = ld_g_u4(p4 + i);
      }
      uint32_t scw[4] = {sc16.x, sc16.y, sc16.z, sc16.w};
#pragma unroll
      for (int t2 = 0; t2 < 4; ++t2) {
        uint8_t* dst_tile = s_k + (k_half * 4 + t2) * 8192;
        __half2 s01 = dequant_e4m3x2_h2(static_cast<uint16_t>(scw[t2] & 0xFFFFu));
        __half2 s23 = dequant_e4m3x2_h2(static_cast<uint16_t>(scw[t2] >> 16));
        __half2 sc_h[4] = {
            __low2half2(s01), __high2half2(s01), __low2half2(s23), __high2half2(s23)};
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          uint4 pk = pks[t2 * 2 + q];
          uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
          for (int pr = 0; pr < 2; ++pr) {
            __half2 sh = sc_h[q * 2 + pr];
            uint32_t o2[8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              uint32_t ww = ws[pr * 2 + j];
              o2[4 * j + 0] =
                  half2_to_u32(__hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh));
              o2[4 * j + 1] = half2_to_u32(
                  __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh));
              o2[4 * j + 2] = half2_to_u32(
                  __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh));
              o2[4 * j + 3] =
                  half2_to_u32(__hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh));
            }
            int c16 = q * 4 + pr * 2;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 0)) =
                make_uint4(o2[0], o2[1], o2[2], o2[3]);
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 1)) =
                make_uint4(o2[4], o2[5], o2[6], o2[7]);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && elect_one()) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        uint64_t da = make_desc_sw128(smem_u32(s_k + t * 8192));
        uint64_t db = make_desc_sw128(smem_u32(s_q + t * 2048));
        tcgen05_mma_f16(tmem + 0, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
        tcgen05_mma_f16(tmem + 0, da + 2, db + 2, IDESC_QK, 1);
        tcgen05_mma_f16(tmem + 0, da + 4, db + 4, IDESC_QK, 1);
        tcgen05_mma_f16(tmem + 0, da + 6, db + 6, IDESC_QK, 1);
      }
      tcgen05_commit(qk_done);
    }

    const int next_buf = cur_buf ^ 1;
    const bool has_next = (block + 1 < b_end);
    if (has_next) {
      resolve_block_keys(
          block + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table,
          s_valid[next_buf], s_held[next_buf], tid);
    }

    mbar_wait(qk_done, ph);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    {
      uint32_t r[16];
      tcgen05_ld_x16(r, tmem + warp_row);
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      if (lane < 16) {
        int key = warp * 16 + lane;
#pragma unroll
        for (int h = 0; h < 16; ++h) s_sc[h][key] = __uint_as_float(r[h]);
      }
    }
    __syncthreads();

    {
      int h = tid >> 3;
      int hl = tid & 7;
      float sv[8];
      float mx = -1e38f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int n = hl * 8 + i;
        if (s_valid[cur_buf][n]) {
          sv[i] = s_sc[h][n] * scale;
          mx = fmaxf(mx, sv[i]);
        } else {
          sv[i] = -1e38f;
        }
      }
#pragma unroll
      for (int d = 4; d >= 1; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d, 8));
      }
      float m_old = s_m[h];
      float m_new = fmaxf(m_old, mx);
      float psum = 0.0f;
      uint32_t p2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int n0 = hl * 8 + 2 * i + 0;
        int n1 = hl * 8 + 2 * i + 1;
        float p0 = s_valid[cur_buf][n0] ? __expf(sv[2 * i + 0] - m_new) : 0.0f;
        float p1 = s_valid[cur_buf][n1] ? __expf(sv[2 * i + 1] - m_new) : 0.0f;
        p2[i] = f2_to_half2_u32(p0, p1);
        psum += p0 + p1;
      }
      *reinterpret_cast<uint4*>(s_p + sw128_off(h, hl)) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
#pragma unroll
      for (int d = 4; d >= 1; d >>= 1) {
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, d, 8);
      }
      if (hl == 0) {
        float alpha = __expf(m_old - m_new);
        s_alpha[h] = alpha;
        s_m[h] = m_new;
        s_l[h] = s_l[h] * alpha + psum;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && elect_one()) {
      uint64_t dp = make_desc_sw128(smem_u32(s_p));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t col = tmem + 16u + static_cast<uint32_t>(p * 16);
        uint64_t dk0 = make_desc_sw128(smem_u32(s_k + (2 * p + 0) * 8192));
        uint64_t dk1 = make_desc_sw128(smem_u32(s_k + (2 * p + 1) * 8192));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          tcgen05_mma_f16(col, dk0 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
          tcgen05_mma_f16(col + (16u << 16), dk1 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
        }
      }
      tcgen05_commit(pv_done);
    }

    has_pref = has_next && (block + 1 >= win_blocks);
    if (has_pref && s_valid[next_buf][k_pair]) {
      const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
          src_plane_ptr + plane_row(s_held[next_buf][k_pair], DSV41_PAGE, page_stride, width) + entry_off);
      const uint4* np4 = reinterpret_cast<const uint4*>(nbase + k_half * 128);
      pref_sc16 = ld_g_u4(reinterpret_cast<const uint4*>(nbase + 256 + k_half * 16));
#pragma unroll
      for (int i = 0; i < 8; ++i) pref_pks[i] = ld_g_u4(np4 + i);
    }

    mbar_wait(pv_done, ph);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t r[16];
      tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
      asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        o_acc[p][h] = o_acc[p][h] * s_alpha[h] + __uint_as_float(r[h]);
      }
    }
    __syncthreads();
    cur_buf = next_buf;
    ph ^= 1u;
  }

  // Single-pass epilogue reusing dead `s_k` (65,536 B >= 16 KB BF16 / 32 KB FP32).
  const int sub_strip = lane >> 4;
  const int sub_row = lane & 15;
  if constexpr (DSV41_PARTS == 1) {
    if (tid < 16) {
      float sink = __ldg(sink_ptr + head_grp * 16 + tid);
      s_inv[tid] = (s_l[tid] > 0.0f) ? (1.0f / (s_l[tid] + __expf(sink - s_m[tid]))) : 0.0f;
    }
    __syncthreads();
    __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      float inv = s_inv[h];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
        s_epi[h][col] = __float2bfloat16(o_acc[p][h] * inv);
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      int idx = i * 128 + tid;
      int h = idx >> 6;
      int c8_idx = idx & 63;
      int64_t head_g = token * DSV41_HEADS + head_grp * 16 + h;
#if DSV41_FUSE_QUANT
      uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[h][c8_idx << 3]);
      epilogue_inv_rope_quant_chunk(
          raw, c8_idx, s_cos, s_sin, out_codes_ptr, out_scales_ptr, head_g);
#else
      *reinterpret_cast<uint4*>(out_ptr + head_g * DSV41_DIM + (c8_idx << 3)) =
          *reinterpret_cast<const uint4*>(&s_epi[h][c8_idx << 3]);
#endif
    }
  } else {
    float (*s_epi_f)[512] = reinterpret_cast<float (*)[512]>(s_k);
#pragma unroll
    for (int h = 0; h < 16; ++h) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
        s_epi_f[h][col] = o_acc[p][h];
      }
    }
    if (tid < 16) {
      float* p_h = partial_ptr +
                   ((token * DSV41_HEADS + head_grp * 16 + tid) * DSV41_PARTS + part) *
                       kPartialStride;
      p_h[DSV41_DIM] = s_m[tid];
      p_h[DSV41_DIM + 1] = s_l[tid];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 128) {
      int h = idx >> 7;
      int c4 = (idx & 127) << 2;
      float* p_dst = partial_ptr +
                     ((token * DSV41_HEADS + head_grp * 16 + h) * DSV41_PARTS + part) *
                         kPartialStride;
      *reinterpret_cast<float4*>(p_dst + c4) = *reinterpret_cast<const float4*>(&s_epi_f[h][c4]);
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND

// ============================================================================
// 1b. 16-head/CTA 8-warp 2-CTA/SM Persistent-TMEM Coalesced Attention
//     `dsv41_attend_h16_8w_cuda` (256 threads, 128 TMEM cols, 88,576 B SMEM):
//     - 16 half-warps x 16 lanes/row = 4 rows/half-warp 100% coalesced KV loads
//       and zero-bank-conflict rotated `STS.128` writes into `s_k`.
//     - Persistent TMEM `O_acc` in `tmem + 16..80` (disjoint from `QK` in
//       `tmem + 0..16`): eliminates 64-reg `o_acc` spills, skips TMEM rescale
//       completely when `s_rescale_mask == 0`, and accumulates `PV` (`acc=1`)
//       directly into TMEM with zero post-PV TMEM drain loop.
//     - Overlaps `warps 5..7` next-block NVFP4 prefetch with `warps 0..3`
//       softmax + conditional `O_acc` rescale, and `warps 0..4` prefetch with
//       `PV` MMA.
//     - Single-pass dead-`s_k` epilogue across all 256 threads + fused Q-RoPE.
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_H16_8W
#if DSV41_CLUSTER_REDUCE
extern "C" __global__ void __cluster_dims__(DSV41_PARTS, 1, 1)
    __launch_bounds__(256, 2) dsv41_attend_h16_8w_cuda(
#else
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attend_h16_8w_cuda(
#endif
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    const float* __restrict__ freq_ptr,
#endif
#if DSV41_FUSE_QUANT
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
#else
    __nv_bfloat16* __restrict__ out_ptr,
#endif
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    ,
    float factor,
    float low,
    float high
#endif
) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  HLSE_PDL_CONSTANT(freq_ptr);
#endif
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
#if DSV41_CLUSTER_REDUCE
  static_assert(
      DSV41_HEADS == 16 && DSV41_FUSE_QUANT == 1 &&
          (DSV41_PARTS == 2 || DSV41_PARTS == 4 || DSV41_PARTS == 8),
      "dsv41_attend_h16_8w_cuda CLUSTER_REDUCE requires HEADS=16, FUSE_QUANT=1, PARTS in {2,4,8}");
  const int64_t token = static_cast<int64_t>(blockIdx.x / DSV41_PARTS);
  const int head_grp = 0;
  const int part = static_cast<int>(blockIdx.x % DSV41_PARTS);
#else
  const int64_t token = blockIdx.x;
  const int head_grp = blockIdx.y;
  const int part = blockIdx.z;
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Dynamic SMEM: 88,576 B (2 CTAs/SM on sm_100a: 2 x ~90 KB <= 227 KB).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                          // 65,536 B
  uint8_t* s_q = s_k + 65536;                                       // 16,384 B
  uint8_t* s_p = s_q + 16384;                                       //  2,048 B
  float (*s_sc)[68] = reinterpret_cast<float (*)[68]>(s_p + 2048);  //  4,352 B (padded, 0-BC)
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 16);       //     40 B (4+1 mbarriers)
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 5);      //      4 B

  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];
#if DSV41_CLUSTER_REDUCE
  __shared__ float s_sink[16];
#else
  __shared__ float s_inv[16];
#endif
  __shared__ uint32_t s_rescale_mask;
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
#endif
  __shared__ int64_t s_held[2][kBlockN];
  __shared__ uint8_t s_valid[2][kBlockN];
  __shared__ int32_t s_meta[4];

  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);
  const uint32_t p_ready = smem_u32(&s_mbars[2]);
  const uint32_t keys_ready = smem_u32(&s_mbars[3]);
#if DSV41_CLUSTER_REDUCE
  const uint32_t mb_dsmem = smem_u32(&s_mbars[4]);
#endif

  // Pre-PDL-wait setup: SMEM init + immutable weight/freq preloads overlap predecessor tail.
#if !DSV41_CLUSTER_REDUCE
  float sink_pre = 0.0f;
#endif
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
#if DSV41_CLUSTER_REDUCE
    s_sink[tid] = __ldg(sink_ptr + tid);
#else
    if constexpr (DSV41_PARTS == 1) {
      sink_pre = __ldg(sink_ptr + head_grp * 16 + tid);
    }
#endif
  }
  if (tid == 32) {
    mbar_init(qk_done, 1);
    mbar_init(pv_done, 1);
    mbar_init(p_ready, 4);
    mbar_init(keys_ready, 2);
#if DSV41_CLUSTER_REDUCE
    mbar_init(mb_dsmem, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  float freq_pre = 0.0f;
  if constexpr (
      DSV41_ROPE_Q != 0 || (DSV41_FUSE_QUANT != 0 && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE))) {
    if (warp == 1) {
      freq_pre = __ldg(freq_ptr + lane);
      if constexpr (DSV41_YARN != 0) {
        freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
      }
    }
  }
#endif

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  // Issue this CTA's Q loads (16 heads x 512 BF16, 4 x 16 B per thread) right after the wait,
  // so their latency overlaps the placement lookup and key resolution below; they depend only on
  // the token and head group. They are converted (and RoPE'd) once the part is known to have work.
  const __nv_bfloat16* q_base = q_ptr + (token * DSV41_HEADS + head_grp * 16) * DSV41_DIM;
  const int q_c8 = tid & 63;
  uint4 q_raw[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = (it << 2) + (tid >> 6);
    q_raw[it] = ld_g_u4(reinterpret_cast<const uint4*>(q_base + r * 512 + q_c8 * 8));
  }

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    int32_t req =
        find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(token));
    int64_t slot = ld_g_i64(slots_ptr + token);
    int32_t writes = (slot >= 0) ? 1 : 0;
    int32_t pos = ld_g_i32(positions_ptr + token);
    if (pos < 0 || !writes) pos = 0;
    s_meta[0] = req;
    s_meta[1] = pos;
    s_meta[2] = writes;
  }
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  if constexpr (
      DSV41_ROPE_Q != 0 || (DSV41_FUSE_QUANT != 0 && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE))) {
    if (warp == 1) {
      float pos_f = static_cast<float>(ld_g_i32(positions_ptr + token));
      float s, c;
      dsv41_sincosf(pos_f * freq_pre, &s, &c);
      s_cos[lane] = c;
      s_sin[lane] = -s;
    }
  }
#endif
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  const int32_t req = s_meta[0];
  const int32_t pos = s_meta[1];
  const bool writes = (s_meta[2] != 0);

  const int32_t win_len = min(pos + 1, static_cast<int32_t>(DSV41_WINDOW));
  const int32_t win_start = pos + 1 - win_len;
  const int32_t win_blocks = (win_len + kBlockN - 1) / kBlockN;

  const int32_t n_entries =
      (DSV41_TOPK > 0 && writes) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK))
                                 : 0;
  const int32_t entry_blocks = (DSV41_TOPK > 0) ? ((n_entries + kBlockN - 1) / kBlockN) : 0;

  const int32_t total_blocks = win_blocks + entry_blocks;
  const int32_t per_part = (total_blocks + DSV41_PARTS - 1) / DSV41_PARTS;
  const int32_t b_start = part * per_part;
  const int32_t b_end = min(b_start + per_part, total_blocks);
  const bool has_work = (b_start < b_end);

#if !DSV41_CLUSTER_REDUCE
  if constexpr (DSV41_PARTS > 1) {
    if (!has_work) {
      if (tid < 16) {
        float* p_h = partial_ptr +
                     ((token * DSV41_HEADS + head_grp * 16 + tid) * DSV41_PARTS + part) *
                         kPartialStride;
        p_h[DSV41_DIM] = -1e30f;
        p_h[DSV41_DIM + 1] = 0.0f;
      }
      __syncthreads();
      if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
      }
      asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
      return;
    }
  }
#endif

  const int32_t* __restrict__ listed = list_ptr + token * DSV41_TOPK;
  const int32_t* __restrict__ req_table = tables_ptr + static_cast<int64_t>(req) * pitch;

  // Overlap Block 0 key resolution (warps 0..1) and, when the part has a second block, its key
  // resolution (warps 2..3, into the next buffer) with the 256-thread Q load (+ optional forward
  // Q-RoPE). Block 1's rows are then known before block 0's KV loads are issued, so phase 1 can
  // start their L2 prefetch and block 1's own loads no longer wait on two dependent table reads
  // plus HBM behind block 0's compute.
  const bool early_next = has_work && (b_start + 1 < b_end);
  if (has_work) {
    resolve_block_keys(
        b_start, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, s_valid[0],
        s_held[0], tid);
    if (early_next && (warp == 2 || warp == 3)) {
      resolve_block_keys(
          b_start + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table,
          s_valid[1], s_held[1], tid - 64);
    }
    const int tile = q_c8 >> 3;
    const int c16 = q_c8 & 7;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = (it << 2) + (tid >> 6);
#if DSV41_ROPE_Q
      uint4 h4 = q_bf16x8_to_fp16x8(q_raw[it], q_c8, s_cos, s_sin);
#else
      uint4 h4 = q_bf16x8_to_fp16x8(q_raw[it], q_c8, nullptr, nullptr);
#endif
      *reinterpret_cast<uint4*>(s_q + tile * 2048 + sw128_off(r, c16)) = h4;
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();
  }

  constexpr uint32_t IDESC_QK = (4u << 24) | (2u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (2u << 17) | (1u << 15) | (1u << 4);
  const float scale_log2 = scale * kLog2e;

  // 16 half-warps x 16 lanes/row -> 4 rows/half-warp (`row = ri * 16 + hw`), 32 channels/lane.
  const int hw = tid >> 4;
  const int hl = tid & 15;
  const int k_tile = hl >> 1;
  const int k_c16_base = (hl & 1) << 2;
  const int k_rot = (hl >> 1) & 3;
  uint8_t* const dst_tile = s_k + k_tile * 8192;
  const uint32_t warp_row = static_cast<uint32_t>(warp & 3) << 21;

  uint4 pref_pk[4];
  uint16_t pref_sc[4];
  bool has_pref = false;
  uint32_t ph = 0u;
  int cur_buf = 0;

  for (int32_t block = b_start; block < b_end; ++block) {
    const bool is_win = (block < win_blocks);
    const int next_buf = cur_buf ^ 1;
    const bool has_next = (block + 1 < b_end);
    const bool has_pref_next = has_next && (block + 1 >= win_blocks);

    // Phase 1: All 8 warps load/dequant KV into `s_k` with zero-bank-conflict rotated `STS.128`.
    // On the part's first block, first start the L2 prefetch of the second block's rows (keys
    // resolved in the prologue), so their HBM latency overlaps this block's loads and compute.
    if (block == b_start && early_next) {
      const bool next_win = (block + 1 < win_blocks);
#pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        int row = ri * 16 + hw;
        if (s_valid[1][row]) {
          if (next_win) {
            const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
                win_plane_ptr + plane_row(s_held[1][row], DSV41_PAGE, page_stride, width) + window_off);
            prefetch_kv_l2(nbase + hl * 32);
            if (hl == 0) prefetch_kv_l2(nbase + 512);
          } else if constexpr (DSV41_TOPK > 0) {
            const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
                src_plane_ptr + plane_row(s_held[1][row], DSV41_PAGE, page_stride, width) + entry_off);
            prefetch_kv_l2(nbase + hl * 16);
            if (hl == 0) prefetch_kv_l2(nbase + 256);
          }
        }
      }
    }
    if (is_win) {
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
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                win_plane_ptr + plane_row(s_held[cur_buf][row], DSV41_PAGE, page_stride, width) + window_off);
            const uint4* c4 = reinterpret_cast<const uint4*>(base + hl * 32);
            p0[j] = ld_g_kv_u4(c4 + 0);
            p1[j] = ld_g_kv_u4(c4 + 1);
            eb[j] = ld_g_u8(base + 512 + hl);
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
            // Convert the four 16-byte chunks in their own order (static register operands),
            // then store them in the lane's rotated order.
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
    } else if constexpr (DSV41_TOPK > 0) {
      if (!has_pref) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
          int row = ri * 16 + hw;
          if (s_valid[cur_buf][row]) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                src_plane_ptr + plane_row(s_held[cur_buf][row], DSV41_PAGE, page_stride, width) + entry_off);
            pref_pk[ri] = ld_g_kv_u4(reinterpret_cast<const uint4*>(base + hl * 16));
            pref_sc[ri] = ld_g_u16(reinterpret_cast<const uint16_t*>(base + 256 + hl * 2));
          }
        }
      }
#pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        int row = ri * 16 + hw;
        if (!s_valid[cur_buf][row]) {
          uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            int sub = (s + k_rot) & 3;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16_base + sub)) = z;
          }
        } else {
          __half2 s01 = dequant_e4m3x2_h2(pref_sc[ri]);
          __half2 sh0 = __low2half2(s01);
          __half2 sh1 = __high2half2(s01);
          // Convert the four chunks in their own order, then store them in the rotated order.
          const uint32_t w[4] = {pref_pk[ri].x, pref_pk[ri].y, pref_pk[ri].z, pref_pk[ri].w};
          uint4 o[4];
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const uint32_t ww = w[sub];
            const __half2 sh = (sub < 2) ? sh0 : sh1;
            o[sub] = make_uint4(
                half2_to_u32(__hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh)),
                half2_to_u32(
                    __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh)),
                half2_to_u32(
                    __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh)),
                half2_to_u32(__hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh)));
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

    // Phase 2: Split warps — warps 0..3 consume QK + softmax + conditional TMEM O_acc rescale;
    // warp 4 issues QK & PV MMA; warps 5..6 resolve next keys; warps 5..7 prefetch next NVFP4
    // during softmax+rescale while warps 0..4 prefetch next NVFP4 during PV MMA.
    if (warp < 4) {
      if (tid == 0) s_rescale_mask = 0u;
      mbar_wait(qk_done, ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      {
        uint32_t r[16];
        tcgen05_ld_x16(r, tmem + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (lane < 16) {
          int key = warp * 16 + lane;
#pragma unroll
          for (int h = 0; h < 16; ++h) s_sc[h][key] = __uint_as_float(r[h]);
        }
      }
      bar_sync_c();

      {
        int h = tid >> 3;
        int sl = tid & 7;
        float4 s0 = *reinterpret_cast<const float4*>(&s_sc[h][sl * 8 + 0]);
        float4 s1 = *reinterpret_cast<const float4*>(&s_sc[h][sl * 8 + 4]);
        float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        uint8_t vm[8];
        float mx_raw = -1e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint8_t v = s_valid[cur_buf][sl * 8 + i];
          vm[i] = v;
          if (v) {
            mx_raw = fmaxf(mx_raw, sv[i]);
          }
        }
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xFFFFFFFFu, mx_raw, d, 8));
        }
        float mx = (mx_raw > -1e37f) ? (mx_raw * scale_log2) : -1e38f;
        float m_old = s_m[h];
        float m_new = fmaxf(m_old, mx);
        float neg_m_new = -m_new;
        float psum = 0.0f;
        uint32_t p2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float p0 = vm[2 * i + 0] ? dsv41_fast_exp2(fmaf(sv[2 * i + 0], scale_log2, neg_m_new))
                                   : 0.0f;
          float p1 = vm[2 * i + 1] ? dsv41_fast_exp2(fmaf(sv[2 * i + 1], scale_log2, neg_m_new))
                                   : 0.0f;
          p2[i] = f2_to_half2_u32(p0, p1);
          psum += p0 + p1;
        }
        *reinterpret_cast<uint4*>(s_p + sw128_off(h, sl)) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, d, 8);
        }
        if (sl == 0) {
          float alpha = (m_new == m_old) ? 1.0f : dsv41_fast_exp2(m_old + neg_m_new);
          s_alpha[h] = alpha;
          s_m[h] = m_new;
          s_l[h] = fmaf(s_l[h], alpha, psum);
          if (alpha != 1.0f) atomicOr(&s_rescale_mask, 1u << h);
        }
      }
      bar_sync_c();

      // In-place persistent TMEM `O_acc` rescale using Blackwell dual-issue `mul.rn.f32x2` —
      // skipped completely when `s_rescale_mask == 0`.
      if (block > b_start && s_rescale_mask != 0u) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          uint32_t r[16];
          uint32_t addr = (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row;
          tcgen05_ld_x16(r, addr);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
          for (int h = 0; h < 16; h += 2) {
            uint64_t pair = (static_cast<uint64_t>(r[h + 1]) << 32) | r[h];
            uint64_t al2 = (static_cast<uint64_t>(__float_as_uint(s_alpha[h + 1])) << 32) |
                           static_cast<uint64_t>(__float_as_uint(s_alpha[h]));
            asm volatile("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
            r[h] = static_cast<uint32_t>(pair);
            r[h + 1] = static_cast<uint32_t>(pair >> 32);
          }
          tcgen05_st_x16(r, addr);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(p_ready);

      // Overlap warps 0..3 next-block NVFP4 prefetch with PV MMA!
      if constexpr (DSV41_TOPK > 0) {
        if (has_pref_next) {
          if (lane == 0) mbar_wait(keys_ready, ph);
          __syncwarp();
#pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            int row = ri * 16 + hw;
            if (s_valid[next_buf][row]) {
              const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
                  src_plane_ptr + plane_row(s_held[next_buf][row], DSV41_PAGE, page_stride, width) + entry_off);
              pref_pk[ri] = ld_g_kv_u4(reinterpret_cast<const uint4*>(nbase + hl * 16));
              pref_sc[ri] = ld_g_u16(reinterpret_cast<const uint16_t*>(nbase + 256 + hl * 2));
            }
          }
        }
      }
    } else if (warp == 4) {
      if (elect_one()) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          uint64_t da = make_desc_sw128(smem_u32(s_k + t * 8192));
          uint64_t db = make_desc_sw128(smem_u32(s_q + t * 2048));
          tcgen05_mma_f16(tmem + 0, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
          tcgen05_mma_f16(tmem + 0, da + 2, db + 2, IDESC_QK, 1);
          tcgen05_mma_f16(tmem + 0, da + 4, db + 4, IDESC_QK, 1);
          tcgen05_mma_f16(tmem + 0, da + 6, db + 6, IDESC_QK, 1);
        }
        tcgen05_commit(qk_done);
      }
      if (lane == 0) mbar_wait(p_ready, ph);
      __syncwarp();
      if (elect_one()) {
        asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
        const int first_acc = (block == b_start) ? 0 : 1;
        uint64_t dp = make_desc_sw128(smem_u32(s_p));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t col = tmem + 16u + static_cast<uint32_t>(p * 16);
          uint64_t dk0 = make_desc_sw128(smem_u32(s_k + (2 * p + 0) * 8192));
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
      __syncwarp();
      if constexpr (DSV41_TOPK > 0) {
        if (has_pref_next) {
          if (lane == 0) mbar_wait(keys_ready, ph);
          __syncwarp();
#pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            int row = ri * 16 + hw;
            if (s_valid[next_buf][row]) {
              const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
                  src_plane_ptr + plane_row(s_held[next_buf][row], DSV41_PAGE, page_stride, width) + entry_off);
              pref_pk[ri] = ld_g_kv_u4(reinterpret_cast<const uint4*>(nbase + hl * 16));
              pref_sc[ri] = ld_g_u16(reinterpret_cast<const uint16_t*>(nbase + 256 + hl * 2));
            }
          }
        }
      }
      if (lane == 0) mbar_wait(pv_done, ph);
      __syncwarp();
    } else {
      // Warps 5..7: resolve next block keys (warps 5..6) then immediately prefetch next NVFP4
      // rows while warps 0..3 execute QK drain + softmax + conditional O_acc rescale!
      if (has_next && (warp == 5 || warp == 6)) {
        // The part's second block was resolved in the prologue.
        if (block != b_start) {
          resolve_block_keys(
              block + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table,
              s_valid[next_buf], s_held[next_buf], tid - 160);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(keys_ready);
      }
      if constexpr (DSV41_TOPK > 0) {
        if (has_pref_next) {
          if (lane == 0) mbar_wait(keys_ready, ph);
          __syncwarp();
#pragma unroll
          for (int ri = 0; ri < 4; ++ri) {
            int row = ri * 16 + hw;
            if (s_valid[next_buf][row]) {
              const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
                  src_plane_ptr + plane_row(s_held[next_buf][row], DSV41_PAGE, page_stride, width) + entry_off);
              pref_pk[ri] = ld_g_kv_u4(reinterpret_cast<const uint4*>(nbase + hl * 16));
              pref_sc[ri] = ld_g_u16(reinterpret_cast<const uint16_t*>(nbase + 256 + hl * 2));
            }
          }
        }
      }
    }

    __syncthreads();
    has_pref = has_pref_next;
    cur_buf = next_buf;
    ph ^= 1u;
  }

  // Single-pass epilogue reusing dead `s_k` (65,536 B) across all 256 threads.
  const int sub_strip = lane >> 4;
  const int sub_row = lane & 15;
#if DSV41_CLUSTER_REDUCE
  // Zero-HBM `PARTS`-CTA cluster DSMEM split-K reduction (`PARTS in {2, 4}`):
  //   - CTA `p` owns output channels `[p*kChPerPart .. (p+1)*kChPerPart - 1]` (`kChPerPart` =
  //     256 for PARTS=2, 128 for PARTS=4).
  //   - `s_epi_tmp` (`s_k + 0..32767`) holds this CTA's TMEM O drain; `s_recv` (`s_k + 32768..65535`)
  //     receives all `PARTS` contributions for this CTA's owned channels (`PARTS * 16 * kChPerPart * 4
  //     = 32,768 B` constant for both PARTS=2 and PARTS=4); `s_ml` (`s_sc`) holds `(m_ln2, l)`.
  //   - 100% warp-uniform DSMEM scatter (`0`-BC `LDS.128` + `dsv41_sw_f4` `st.shared::cluster.v4.f32`)
  //     followed by single-pass 256-thread (`16 heads x 16 th/head`) exact FP32 online-softmax
  //     merge + BF16 round + inv-RoPE (last part only) + per-32 MXFP8 quant + coalesced STG.
  {
    constexpr int kChPerPart = DSV41_DIM / DSV41_PARTS;
    constexpr int kF4PerPart = kChPerPart / 4;
    float (*s_epi_tmp)[512] = reinterpret_cast<float (*)[512]>(s_k);
    float4 (*s_recv)[16][kF4PerPart] =
        reinterpret_cast<float4 (*)[16][kF4PerPart]>(s_k + 32768);
    float2 (*s_ml)[16] = reinterpret_cast<float2 (*)[16]>(s_sc);

    // Stage 0: Drain local TMEM O into local `s_epi_tmp` and arm local `mb_dsmem` TX-byte count
    // before Cluster Barrier #1, overlapping with peer CTAs finishing their last main-loop block.
    if (has_work && warp < 4) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        uint32_t r[16];
        tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          s_epi_tmp[h][col] = __uint_as_float(r[h]);
        }
      }
    }
    if (tid == 0) {
      uint32_t active_peers = 0u;
#pragma unroll
      for (int sp = 0; sp < DSV41_PARTS; ++sp) {
        if (sp != part && sp * per_part < total_blocks) {
          active_peers += 1u;
        }
      }
      const uint32_t exp_tx = static_cast<uint32_t>((DSV41_PARTS - 1) * 128) +
                              active_peers * static_cast<uint32_t>(16 * kChPerPart * 4);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :
                   : "r"(mb_dsmem), "r"(exp_tx)
                   : "memory");
    }
    __syncthreads();

    // Cluster Barrier #1 (relaxed): all CTAs have armed `mb_dsmem` and finished main-loop `s_k`/`s_sc`.
    dsv41_cluster_sync_relaxed();

    // Stage 1: Broadcast `(m_ln2, l)` and scatter `s_epi_tmp` -> peers' `s_recv[part]` via async
    // `STAS.64` / `STAS.128` completing directly on each peer's `mb_dsmem` (zero `MEMBAR.ALL.GPU`).
    if (tid < 16) {
      const float2 ml_v = make_float2(
          (has_work && s_l[tid] > 0.0f) ? (s_m[tid] * kLn2) : -1e30f, has_work ? s_l[tid] : 0.0f);
      s_ml[part][tid] = ml_v;
#pragma unroll
      for (int dp = 0; dp < DSV41_PARTS; ++dp) {
        if (dp != part) {
          dsv41_stas_cluster_f2(&s_ml[part][tid], mb_dsmem, static_cast<uint32_t>(dp), ml_v);
        }
      }
    }
    if (has_work) {
      for (int idx = tid; idx < 16 * 128; idx += 256) {
        const int h = idx >> 7;
        const int c4 = idx & 127;
        const int dp = c4 / kF4PerPart;
        const int loc_c4 = c4 & (kF4PerPart - 1);
        const int sw_c4 = dsv41_sw_f4(h, loc_c4);
        const float4 v = reinterpret_cast<const float4*>(s_epi_tmp[h])[c4];
        if (dp == part) {
          s_recv[part][h][sw_c4] = v;
        } else {
          dsv41_stas_cluster_f4(&s_recv[part][h][sw_c4], mb_dsmem, static_cast<uint32_t>(dp), v);
        }
      }
    }

    // Wait on local `mb_dsmem` TX-byte completion + CTA-local barrier for local `s_recv[part]`/`s_ml[part]`.
    if (tid == 0) {
      mbar_wait(mb_dsmem, 0u);
    }
    __syncthreads();

    // Stage 2: Single-pass 256-thread (`16 heads x 16 th/head`) exact FP32 merge + inv-RoPE + quant.
    const int h = tid >> 4;
    const int tl = tid & 15;
    const int64_t head_g = token * DSV41_HEADS + h;
    float2 ml[DSV41_PARTS];
    float mp[DSV41_PARTS];
    const float sink = s_sink[h];
    float mx = sink;
#pragma unroll
    for (int p = 0; p < DSV41_PARTS; ++p) {
      ml[p] = s_ml[p][h];
      mp[p] = (ml[p].y > 0.0f) ? ml[p].x : -1e30f;
      mx = fmaxf(mx, mp[p]);
    }
    float w[DSV41_PARTS];
#pragma unroll
    for (int p = 0; p < DSV41_PARTS; ++p) {
      w[p] = (ml[p].y > 0.0f) ? __expf(mp[p] - mx) : 0.0f;
    }
    float denom;
    if constexpr (DSV41_PARTS == 2) {
      denom = (ml[0].y * w[0] + __expf(sink - mx)) + ml[1].y * w[1];
    } else if constexpr (DSV41_PARTS == 4) {
      // Match `dsv41_attend_reduce_inv_quant_cuda` `shfl_xor(16,8,4,2,1)` exact tree order.
      const float d0 = __fadd_rn(__fmul_rn(ml[0].y, w[0]), __expf(sink - mx));
      denom = __fadd_rn(
          __fadd_rn(d0, __fmul_rn(ml[2].y, w[2])),
          __fadd_rn(__fmul_rn(ml[1].y, w[1]), __fmul_rn(ml[3].y, w[3])));
    } else {
      // Match `dsv41_attend_reduce_inv_quant_cuda` `shfl_xor(16,8,4,2,1)` exact tree order.
      const float d0 = __fadd_rn(__fmul_rn(ml[0].y, w[0]), __expf(sink - mx));
      const float d04 = __fadd_rn(d0, __fmul_rn(ml[4].y, w[4]));
      const float d26 = __fadd_rn(__fmul_rn(ml[2].y, w[2]), __fmul_rn(ml[6].y, w[6]));
      const float d15 = __fadd_rn(__fmul_rn(ml[1].y, w[1]), __fmul_rn(ml[5].y, w[5]));
      const float d37 = __fadd_rn(__fmul_rn(ml[3].y, w[3]), __fmul_rn(ml[7].y, w[7]));
      denom = __fadd_rn(__fadd_rn(d04, d26), __fadd_rn(d15, d37));
    }
    const float inv = 1.0f / denom;

    if constexpr (DSV41_PARTS == 2) {
      float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const int c4_base = tl * 4;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        if (w[p] != 0.0f) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = s_recv[p][h][dsv41_sw_f4(h, c4_base + q)];
            a[4 * q + 0] += v.x * w[p];
            a[4 * q + 1] += v.y * w[p];
            a[4 * q + 2] += v.z * w[p];
            a[4 * q + 3] += v.w * w[p];
          }
        }
      }
      float2 f[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j] * inv, a[2 * j + 1] * inv));
      }
      if (part == 1 && tl >= 12) {
        const int pb = (tl - 12) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float c = s_cos[pb + j];
          const float ns = s_sin[pb + j];
          f[j] = __bfloat1622float2(
              __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
        }
      }
      float amax = 1e-4f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
      const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
      const float inv_sc = dsv41_inv_e8m0(ec);
      uint32_t pk[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        pk[q] =
            static_cast<uint32_t>(dsv41_pack_e4m3x2(f[2 * q].x * inv_sc, f[2 * q].y * inv_sc)) |
            (static_cast<uint32_t>(
                 dsv41_pack_e4m3x2(f[2 * q + 1].x * inv_sc, f[2 * q + 1].y * inv_sc))
             << 16);
      }
      *reinterpret_cast<uint4*>(out_codes_ptr + head_g * 512 + part * 256 + tl * 16) =
          make_uint4(pk[0], pk[1], pk[2], pk[3]);
      if ((tl & 1) == 0) {
        out_scales_ptr[head_g * 16 + part * 8 + (tl >> 1)] = ec;
      }
    } else if constexpr (DSV41_PARTS == 4) {
      float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const int c4_base = tl * 2;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (w[p] != 0.0f) {
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float4 v = s_recv[p][h][dsv41_sw_f4(h, c4_base + q)];
            a[4 * q + 0] += v.x * w[p];
            a[4 * q + 1] += v.y * w[p];
            a[4 * q + 2] += v.z * w[p];
            a[4 * q + 3] += v.w * w[p];
          }
        }
      }
      float2 f[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j] * inv, a[2 * j + 1] * inv));
      }
      if (part == 3 && tl >= 8) {
        const int pb = (tl - 8) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float c = s_cos[pb + j];
          const float ns = s_sin[pb + j];
          f[j] = __bfloat1622float2(
              __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
        }
      }
      float amax = 1e-4f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
      const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
      const float inv_sc = dsv41_inv_e8m0(ec);
      const uint32_t p01 =
          static_cast<uint32_t>(dsv41_pack_e4m3x2(f[0].x * inv_sc, f[0].y * inv_sc)) |
          (static_cast<uint32_t>(dsv41_pack_e4m3x2(f[1].x * inv_sc, f[1].y * inv_sc)) << 16);
      const uint32_t p23 =
          static_cast<uint32_t>(dsv41_pack_e4m3x2(f[2].x * inv_sc, f[2].y * inv_sc)) |
          (static_cast<uint32_t>(dsv41_pack_e4m3x2(f[3].x * inv_sc, f[3].y * inv_sc)) << 16);
      *reinterpret_cast<uint2*>(out_codes_ptr + head_g * 512 + part * 128 + tl * 8) =
          make_uint2(p01, p23);
      if ((tl & 3) == 0) {
        out_scales_ptr[head_g * 16 + part * 4 + (tl >> 2)] = ec;
      }
    } else {
      // `PARTS == 8`: each CTA owns 64 channels (16 `float4`), 1 `float4` = 4 channels per thread.
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      const int sw_c4 = dsv41_sw_f4(h, tl);
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        if (w[p] != 0.0f) {
          const float4 v = s_recv[p][h][sw_c4];
          a0 += v.x * w[p];
          a1 += v.y * w[p];
          a2 += v.z * w[p];
          a3 += v.w * w[p];
        }
      }
      float2 f[2];
      f[0] = __bfloat1622float2(__floats2bfloat162_rn(a0 * inv, a1 * inv));
      f[1] = __bfloat1622float2(__floats2bfloat162_rn(a2 * inv, a3 * inv));
      if (part == 7) {
        const int pb = tl * 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float c = s_cos[pb + j];
          const float ns = s_sin[pb + j];
          f[j] = __bfloat1622float2(
              __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
        }
      }
      float amax = fmaxf(
          1e-4f, fmaxf(fmaxf(fabsf(f[0].x), fabsf(f[0].y)), fmaxf(fabsf(f[1].x), fabsf(f[1].y))));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
      const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
      const float inv_sc = dsv41_inv_e8m0(ec);
      const uint32_t p01 =
          static_cast<uint32_t>(dsv41_pack_e4m3x2(f[0].x * inv_sc, f[0].y * inv_sc)) |
          (static_cast<uint32_t>(dsv41_pack_e4m3x2(f[1].x * inv_sc, f[1].y * inv_sc)) << 16);
      *reinterpret_cast<uint32_t*>(out_codes_ptr + head_g * 512 + part * 64 + tl * 4) = p01;
      if ((tl & 7) == 0) {
        out_scales_ptr[head_g * 16 + part * 2 + (tl >> 3)] = ec;
      }
    }
  }

  // Cluster Barrier #2 (relaxed): preserve DSMEM lifetime across all cluster peers before TMEM dealloc/exit.
  dsv41_cluster_sync_relaxed();
#else
  if constexpr (DSV41_PARTS == 1) {
    if (tid < 16) {
      s_inv[tid] =
          (s_l[tid] > 0.0f) ? (1.0f / (s_l[tid] + __expf(sink_pre - s_m[tid] * kLn2))) : 0.0f;
    }
    if (warp < 4) {
      bar_sync_c();
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        uint32_t r[16];
        if (has_work) {
          tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
        }
        int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          s_epi[h][col] = __float2bfloat16(has_work ? (__uint_as_float(r[h]) * s_inv[h]) : 0.0f);
        }
      }
    }
    __syncthreads();
    __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      int idx = i * 256 + tid;
      int h = idx >> 6;
      int c8_idx = idx & 63;
      int64_t head_g = token * DSV41_HEADS + head_grp * 16 + h;
#if DSV41_FUSE_QUANT
      uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[h][c8_idx << 3]);
      epilogue_inv_rope_quant_chunk(
          raw, c8_idx, s_cos, s_sin, out_codes_ptr, out_scales_ptr, head_g);
#else
      *reinterpret_cast<uint4*>(out_ptr + head_g * DSV41_DIM + (c8_idx << 3)) =
          *reinterpret_cast<const uint4*>(&s_epi[h][c8_idx << 3]);
#endif
    }
  } else {
    float (*s_epi_f)[512] = reinterpret_cast<float (*)[512]>(s_k);
    if (warp < 4) {
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        uint32_t r[16];
        tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          s_epi_f[h][col] = __uint_as_float(r[h]);
        }
      }
    } else if (warp == 4 && lane < 16) {
      float* p_h = partial_ptr +
                   ((token * DSV41_HEADS + head_grp * 16 + lane) * DSV41_PARTS + part) *
                       kPartialStride;
      p_h[DSV41_DIM] = (s_l[lane] > 0.0f) ? (s_m[lane] * kLn2) : -1e30f;
      p_h[DSV41_DIM + 1] = s_l[lane];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      int h = idx >> 7;
      int c4 = (idx & 127) << 2;
      float* p_dst = partial_ptr +
                     ((token * DSV41_HEADS + head_grp * 16 + h) * DSV41_PARTS + part) *
                         kPartialStride;
      *reinterpret_cast<float4*>(p_dst + c4) = *reinterpret_cast<const float4*>(&s_epi_f[h][c4]);
    }
  }

  __syncthreads();
#endif
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND_H16_8W

// ============================================================================
// 1c. 16-head/CTA 16-warp Zero-TMEM Single-Block-Per-CTA Lean Sparse Attention
//     (`dsv41_attend_h16_lean_cuda`, 512 th, 2 CTAs/SM, 95 KiB SMEM, 0 TMEM, PDL):
//     Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly in warp
//     registers (eliminating `tcgen05.alloc`/`dealloc` and mbarrier init latency),
//     all-16-warp split-K QK + all-16-warp 32-col/warp PV with direct `STG.E.64`
//     partial writes, 64-thread/row coalesced `L1::evict_first.L2::256B` KV loads,
//     and early `griddepcontrol.launch_dependents` so the fused reducer overlaps.
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_H16_LEAN
namespace {

constexpr int kLeanStride = DSV41_DIM + 8;  // 520 halfs = 1,040 B (bank-conflict-free ldmatrix)
constexpr int kLeanScoreStride = kBlockN + 4;
constexpr int kLeanProbStride = kBlockN + 8;

struct alignas(128) LeanSmem {
  __half q[16][kLeanStride];           // 16,640 B
  __half k[kBlockN][kLeanStride];      // 66,560 B
  float s[32][kLeanScoreStride];       //  8,704 B (0..15: K[0..255], 16..31: K[256..511])
  __half p[16][kLeanProbStride];       //  2,304 B
  float s_cos[32];                     //    128 B
  float s_sin[32];                     //    128 B
  int64_t s_held[kBlockN];             //    512 B
  uint8_t s_valid[kBlockN];            //     64 B
};

__device__ __forceinline__ uint32_t lean_ld_g_kv_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 lean_ld_g_kv_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.L1::evict_first.L2::256B.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void lean_ldmatrix_x4(uint32_t (&r)[4], const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void lean_ldmatrix_x2(uint32_t (&r)[2], const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void lean_ldmatrix_x4_trans(uint32_t (&r)[4], const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void lean_mma_f16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(512, 2) dsv41_attend_h16_lean_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    const float* __restrict__ freq_ptr,
#endif
#if DSV41_FUSE_QUANT
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
#else
    __nv_bfloat16* __restrict__ out_ptr,
#endif
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    ,
    float factor,
    float low,
    float high
#endif
) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  HLSE_PDL_CONSTANT(freq_ptr);
#endif
  static_assert(DSV41_HEADS == 16, "dsv41_attend_h16_lean_cuda requires HEADS=16");
  static_assert(DSV41_DIM == 512, "dsv41_attend_h16_lean_cuda requires DIM=512");
  static_assert(!DSV41_FUSE_QUANT, "dsv41_attend_h16_lean_cuda emits split-K partials only");
  static_assert(
      DSV41_PARTS * kBlockN >= DSV41_WINDOW + DSV41_TOPK,
      "dsv41_attend_h16_lean_cuda requires at most 1 block per CTA");
  (void)sink_ptr;
  (void)out_ptr;

  const int64_t token = blockIdx.x;
  const int part = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Preload immutable `freq` + YaRN on warp 2 (disjoint from warps 0..1 key resolution)
  // before PDL wait; zero TMEM allows early `launch_dependents` so the reducer preloads in shadow.
#if DSV41_ROPE_Q
  float freq_pre = 0.0f;
  if (warp == 2) {
    freq_pre = __ldg(freq_ptr + lane);
    if constexpr (DSV41_YARN != 0) {
      freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
    }
  }
#endif
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  if (token >= tokens) return;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  LeanSmem& smem = *reinterpret_cast<LeanSmem*>(smem_raw);

  const int32_t pos_raw = ld_g_i32(positions_ptr + token);
  const int64_t sl = ld_g_i64(slots_ptr + token);
  const bool writes = (sl >= 0);
  const int32_t pos = (pos_raw < 0 || !writes) ? 0 : pos_raw;
  const int32_t req =
      find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(token));
  const int32_t win_len = min(pos + 1, static_cast<int32_t>(DSV41_WINDOW));
  const int32_t win_start = pos + 1 - win_len;
  const int32_t win_blocks = (win_len + kBlockN - 1) / kBlockN;
  const int32_t n_entries =
      (DSV41_TOPK > 0 && writes) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK))
                                 : 0;
  const int32_t sp_blocks = (n_entries + kBlockN - 1) / kBlockN;
  const int32_t total_blocks = win_blocks + sp_blocks;

  if (part >= total_blocks) {
    if (tid < 16) {
      float* p_dst = partial_ptr +
                     ((token * 16 + tid) * DSV41_PARTS + part) * kPartialStride + DSV41_DIM;
      *reinterpret_cast<float2*>(p_dst) = make_float2(-1e30f, 0.0f);
    }
    return;
  }

  const bool is_win = (part < win_blocks);
  const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;

  // Stage 1a: Overlap Q global load (all 512 threads, 2x uint4) + warp-2 RoPE trig + warps 0..1 key resolve.
  const __nv_bfloat16* q_row = q_ptr + (token * 16) * 512;
  uint4 q_raw[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int item = tid + i * 512;
    const int h = item >> 6;
    const int c8 = item & 63;
    q_raw[i] = ld_g_u4(reinterpret_cast<const uint4*>(q_row + h * 512 + c8 * 8));
  }
#if DSV41_ROPE_Q
  if (warp == 2) {
    float s, c;
    dsv41_sincosf(static_cast<float>(pos_raw) * freq_pre, &s, &c);
    smem.s_cos[lane] = c;
    smem.s_sin[lane] = -s;
  }
#endif
  if (tid < kBlockN) {
    bool v = false;
    int64_t h_off = 0;
    if (is_win) {
      int32_t off = part * kBlockN + tid;
      if (off < win_len) {
        int32_t src = win_start + off;
        int32_t pg = ld_g_i32(req_table + (src / DSV41_PAGE));
        if (pg >= 0) {
          v = true;
          h_off = static_cast<int64_t>(pg) * page_stride +
                  static_cast<int64_t>(src % DSV41_PAGE) * width;
        }
      }
    } else if constexpr (DSV41_TOPK > 0) {
      int32_t off = (part - win_blocks) * kBlockN + tid;
      if (off < n_entries) {
        const int32_t* listed = list_ptr + token * DSV41_TOPK;
        int32_t grp = ld_g_i32(listed + off);
        if (grp >= 0) {
          int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
          int32_t pg = ld_g_i32(req_table + (src / DSV41_PAGE));
          if (pg >= 0) {
            v = true;
            h_off = static_cast<int64_t>(pg) * page_stride +
                    static_cast<int64_t>(src % DSV41_PAGE) * width;
          }
        }
      }
    }
    smem.s_valid[tid] = v ? 1u : 0u;
    smem.s_held[tid] = h_off;
  }
  __syncthreads();

  // Stage 1b: Issue all 8 coalesced KV loads per thread (64 threads/row), overlapping Q convert+RoPE.
  const int chunk = tid & 63;     // 0..63 -> 8 channels
  const int key_base = tid >> 6;  // 0..7
  uint2 win_d[8];
#if DSV41_TOPK > 0
  uint32_t sp_d[8];
#endif
  uint8_t kv_sc[8];
  uint8_t kv_v[8];
  if (is_win) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = key_base + i * 8;
      const uint8_t v = smem.s_valid[key];
      kv_v[i] = v;
      if (v) {
        const uint8_t* b =
            reinterpret_cast<const uint8_t*>(win_plane_ptr + smem.s_held[key] + window_off);
        win_d[i] = lean_ld_g_kv_u2(reinterpret_cast<const uint2*>(b + chunk * 8));
        kv_sc[i] = ld_g_u8(b + 512 + (chunk >> 2));
      }
    }
  }
#if DSV41_TOPK > 0
  else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = key_base + i * 8;
      const uint8_t v = smem.s_valid[key];
      kv_v[i] = v;
      if (v) {
        const uint8_t* b =
            reinterpret_cast<const uint8_t*>(src_plane_ptr + smem.s_held[key] + entry_off);
        sp_d[i] = lean_ld_g_kv_u32(reinterpret_cast<const uint32_t*>(b + chunk * 4));
        kv_sc[i] = ld_g_u8(b + 256 + (chunk >> 1));
      }
    }
  }
#endif

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int item = tid + i * 512;
    const int h = item >> 6;
    const int c8 = item & 63;
    *reinterpret_cast<uint4*>(&smem.q[h][c8 * 8]) =
        q_bf16x8_to_fp16x8(q_raw[i], c8, smem.s_cos, smem.s_sin);
  }

  if (is_win) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = key_base + i * 8;
      uint4 out = make_uint4(0u, 0u, 0u, 0u);
      if (kv_v[i]) {
        __half2 sh = __half2half2(e8m0_to_h(kv_sc[i]));
        __half2 h0 = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(win_d[i].x & 0xFFFFu)), sh);
        __half2 h1 = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(win_d[i].x >> 16)), sh);
        __half2 h2 = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(win_d[i].y & 0xFFFFu)), sh);
        __half2 h3 = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(win_d[i].y >> 16)), sh);
        out = make_uint4(
            half2_to_u32(h0), half2_to_u32(h1), half2_to_u32(h2), half2_to_u32(h3));
      }
      *reinterpret_cast<uint4*>(&smem.k[key][chunk * 8]) = out;
    }
  }
#if DSV41_TOPK > 0
  else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = key_base + i * 8;
      uint4 out = make_uint4(0u, 0u, 0u, 0u);
      if (kv_v[i]) {
        __half sh_s(
            __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(kv_sc[i]), __NV_E4M3));
        __half2 sh = __half2half2(sh_s);
        uint32_t ww = sp_d[i];
        __half2 h0 = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh);
        __half2 h1 = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh);
        __half2 h2 = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh);
        __half2 h3 = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh);
        out = make_uint4(
            half2_to_u32(h0), half2_to_u32(h1), half2_to_u32(h2), half2_to_u32(h3));
      }
      *reinterpret_cast<uint4*>(&smem.k[key][chunk * 8]) = out;
    }
  }
#endif
  __syncthreads();

  // Stage 2: All-16-warp split-K QK MMA (`warps 0..7` K[0..255], `warps 8..15` K[256..511]).
  {
    const int k_tile = warp & 7;
    const int k_half = warp >> 3;
    const int k_start = k_half * 256;
    const int k_end = k_start + 256;
    float p0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float p2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float p3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int matrix = lane >> 3;
    const int r = lane & 7;
#pragma unroll
    for (int k0 = k_start; k0 < k_end; k0 += 64) {
      uint32_t a[4], b[2];
      lean_ldmatrix_x4(a, &smem.q[(matrix & 1) * 8 + r][k0 + 0 + (matrix >> 1) * 8]);
      lean_ldmatrix_x2(b, &smem.k[k_tile * 8 + r][k0 + 0 + ((lane >> 3) & 1) * 8]);
      lean_mma_f16(p0, a[0], a[1], a[2], a[3], b[0], b[1]);
      lean_ldmatrix_x4(a, &smem.q[(matrix & 1) * 8 + r][k0 + 16 + (matrix >> 1) * 8]);
      lean_ldmatrix_x2(b, &smem.k[k_tile * 8 + r][k0 + 16 + ((lane >> 3) & 1) * 8]);
      lean_mma_f16(p1, a[0], a[1], a[2], a[3], b[0], b[1]);
      lean_ldmatrix_x4(a, &smem.q[(matrix & 1) * 8 + r][k0 + 32 + (matrix >> 1) * 8]);
      lean_ldmatrix_x2(b, &smem.k[k_tile * 8 + r][k0 + 32 + ((lane >> 3) & 1) * 8]);
      lean_mma_f16(p2, a[0], a[1], a[2], a[3], b[0], b[1]);
      lean_ldmatrix_x4(a, &smem.q[(matrix & 1) * 8 + r][k0 + 48 + (matrix >> 1) * 8]);
      lean_ldmatrix_x2(b, &smem.k[k_tile * 8 + r][k0 + 48 + ((lane >> 3) & 1) * 8]);
      lean_mma_f16(p3, a[0], a[1], a[2], a[3], b[0], b[1]);
    }
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h_off = k_half * 16;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      const float acc = (p0[idx] + p1[idx]) + (p2[idx] + p3[idx]);
      const int head = g + (idx >> 1) * 8;
      const int key = k_tile * 8 + 2 * t + (idx & 1);
      smem.s[h_off + head][key] = acc;
    }
  }
  __syncthreads();

  // Stage 3: Softmax (1 warp/head, matching `h16_8w` `scale_log2` + `ex2.approx` arithmetic)
  // + immediate `(m, l)` store to `partial_ptr` overlapping with PV MMA.
  {
    const float scale_log2 = scale * kLog2e;
    const int head = warp;
    const bool v0 = (smem.s_valid[lane] != 0u);
    const bool v1 = (smem.s_valid[lane + 32] != 0u);
    const float s0 = v0 ? ((smem.s[head][lane] + smem.s[head + 16][lane]) * scale_log2) : -1e38f;
    const float s1 =
        v1 ? ((smem.s[head][lane + 32] + smem.s[head + 16][lane + 32]) * scale_log2) : -1e38f;
    float top = fmaxf(s0, s1);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, d));
    }
    const bool any_valid = (top > -1e37f);
    const float shift = any_valid ? top : 0.0f;
    const float pr0 = v0 ? dsv41_fast_exp2(s0 - shift) : 0.0f;
    const float pr1 = v1 ? dsv41_fast_exp2(s1 - shift) : 0.0f;
    smem.p[head][lane] = __float2half_rn(pr0);
    smem.p[head][lane + 32] = __float2half_rn(pr1);
    float sum = pr0 + pr1;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
    }
    if (lane == 0) {
      float* p_dst = partial_ptr +
                     ((token * 16 + head) * DSV41_PARTS + part) * kPartialStride + DSV41_DIM;
      *reinterpret_cast<float2*>(p_dst) =
          make_float2(any_valid ? (top * kLn2) : -1e30f, any_valid ? sum : 0.0f);
    }
  }
  __syncthreads();

  // Stage 4: All-16-warp PV MMA (32 cols/warp = 4 m16n8 tiles) -> direct `STG.E.64` to partials.
  float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int matrix = lane >> 3;
  const int r = lane & 7;
#pragma unroll
  for (int k0 = 0; k0 < kBlockN; k0 += 16) {
    uint32_t a[4], b[4];
    lean_ldmatrix_x4(a, &smem.p[(matrix & 1) * 8 + r][k0 + (matrix >> 1) * 8]);
    lean_ldmatrix_x4_trans(
        b, &smem.k[k0 + (matrix & 1) * 8 + r][warp * 32 + 0 + (matrix >> 1) * 8]);
    lean_mma_f16(o0, a[0], a[1], a[2], a[3], b[0], b[1]);
    lean_mma_f16(o1, a[0], a[1], a[2], a[3], b[2], b[3]);
    lean_ldmatrix_x4_trans(
        b, &smem.k[k0 + (matrix & 1) * 8 + r][warp * 32 + 16 + (matrix >> 1) * 8]);
    lean_mma_f16(o2, a[0], a[1], a[2], a[3], b[0], b[1]);
    lean_mma_f16(o3, a[0], a[1], a[2], a[3], b[2], b[3]);
  }
  const int g = lane >> 2;
  const int t = lane & 3;
  float* row_lo =
      partial_ptr + ((token * 16 + g) * DSV41_PARTS + part) * kPartialStride + warp * 32;
  float* row_hi =
      partial_ptr + ((token * 16 + g + 8) * DSV41_PARTS + part) * kPartialStride + warp * 32;
  *reinterpret_cast<float2*>(row_lo + 0 + 2 * t) = make_float2(o0[0], o0[1]);
  *reinterpret_cast<float2*>(row_hi + 0 + 2 * t) = make_float2(o0[2], o0[3]);
  *reinterpret_cast<float2*>(row_lo + 8 + 2 * t) = make_float2(o1[0], o1[1]);
  *reinterpret_cast<float2*>(row_hi + 8 + 2 * t) = make_float2(o1[2], o1[3]);
  *reinterpret_cast<float2*>(row_lo + 16 + 2 * t) = make_float2(o2[0], o2[1]);
  *reinterpret_cast<float2*>(row_hi + 16 + 2 * t) = make_float2(o2[2], o2[3]);
  *reinterpret_cast<float2*>(row_lo + 24 + 2 * t) = make_float2(o3[0], o3[1]);
  *reinterpret_cast<float2*>(row_hi + 24 + 2 * t) = make_float2(o3[2], o3[3]);
}
#endif  // HLSE_KERNEL_ATTEND_H16_LEAN

// ============================================================================
// 2. 32-head/CTA persistent `dsv41_attend_h32_cuda` (8-warp, 2 CTAs/SM,
//    single-shot 32-head P@V + persistent TMEM O_acc + fused inv_rope + quant)
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_H32
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attend_h32_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
#if DSV41_FUSE_QUANT
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
#else
    __nv_bfloat16* __restrict__ out_ptr,
#endif
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale
#if DSV41_FUSE_QUANT
    ,
    float factor,
    float low,
    float high
#endif
) {
  static_assert(DSV41_HEADS == 32 && DSV41_DIM == 512, "attend_h32 requires HEADS=32, DIM=512");
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Dynamic shared memory: 110,656 B (+ 1,808 B static = 112,464 B -> 2 CTAs/SM on Blackwell).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                                   // 65,536 B
  uint8_t* s_q = s_k + 65536;                                                // 32,768 B
  uint8_t* s_p = s_q + 32768;                                                //  4,096 B
  float (*s_sc)[kBlockN] = reinterpret_cast<float (*)[kBlockN]>(s_p + 4096); //  8,192 B
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 32);                //     32 B
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 4);               //      4 B

  __shared__ float s_m[32];
  __shared__ float s_l[32];
  __shared__ float s_alpha[32];
#if DSV41_FUSE_QUANT
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
#endif
  __shared__ int64_t s_held[2][kBlockN];
  __shared__ uint8_t s_valid[2][kBlockN];
  __shared__ int32_t s_meta[4];

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    mbar_init(smem_u32(&s_mbars[0]), 1);
    mbar_init(smem_u32(&s_mbars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);
  constexpr uint32_t IDESC_QK = (4u << 24) | (4u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (4u << 17) | (1u << 15) | (1u << 4);
  const int k_row = tid >> 2;
  const int k_q = tid & 3;
  const uint32_t warp_row = static_cast<uint32_t>(warp & 3) << 21;
  uint32_t ph = 0u;
  const int64_t total_work = tokens * DSV41_PARTS;

  for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int64_t token = (DSV41_PARTS == 1) ? work : (work / DSV41_PARTS);
    const int part = (DSV41_PARTS == 1) ? 0 : static_cast<int>(work % DSV41_PARTS);

    if (tid == 0) {
      int32_t req =
          find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(token));
      int64_t slot = slots_ptr[token];
      int32_t writes = (slot >= 0) ? 1 : 0;
      int32_t pos = positions_ptr[token];
      if (pos < 0 || !writes) pos = 0;
      s_meta[0] = req;
      s_meta[1] = pos;
      s_meta[2] = writes;
    }
    if (tid < 32) {
      s_m[tid] = -1e30f;
      s_l[tid] = 0.0f;
    }
#if DSV41_FUSE_QUANT
    if constexpr (DSV41_PARTS == 1) {
      if (warp == 1) {
        float pos_f = static_cast<float>(__ldg(positions_ptr + token));
        float freq = __ldg(freq_ptr + lane);
        if constexpr (DSV41_YARN != 0) {
          freq = dsv41_yarn_freq(freq, lane, factor, low, high);
        }
        float s, c;
        dsv41_sincosf(pos_f * freq, &s, &c);
        s_cos[lane] = c;
        s_sin[lane] = -s;
      }
    }
#endif

    const __nv_bfloat16* q_base = q_ptr + (token * DSV41_HEADS) * DSV41_DIM;
    for (int i = tid; i < 32 * 64; i += 256) {
      int r = i >> 6;
      int c8 = i & 63;
      int tile = c8 >> 3;
      int c16 = c8 & 7;
      uint4 b8 = __ldg(reinterpret_cast<const uint4*>(q_base + r * 512 + c8 * 8));
      const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&b8);
      __half2 h2[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(bf2[j]);
        h2[j] = __floats2half2_rn(f.x, f.y);
      }
      *reinterpret_cast<uint4*>(s_q + tile * 4096 + sw128_off(r, c16)) =
          *reinterpret_cast<const uint4*>(h2);
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    const int32_t req = s_meta[0];
    const int32_t pos = s_meta[1];
    const bool writes = (s_meta[2] != 0);
    const int32_t win_len = min(pos + 1, static_cast<int32_t>(DSV41_WINDOW));
    const int32_t win_start = pos + 1 - win_len;
    const int32_t win_blocks = (win_len + kBlockN - 1) / kBlockN;
    const int32_t n_entries =
        (DSV41_TOPK > 0 && writes) ? min((pos + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK))
                                   : 0;
    const int32_t entry_blocks = (DSV41_TOPK > 0) ? ((n_entries + kBlockN - 1) / kBlockN) : 0;
    const int32_t total_blocks = win_blocks + entry_blocks;
    const int32_t per_part = (total_blocks + DSV41_PARTS - 1) / DSV41_PARTS;
    const int32_t b_start = part * per_part;
    const int32_t b_end = min(b_start + per_part, total_blocks);
    const bool has_work = (b_start < b_end);
    const int32_t* listed = list_ptr + token * DSV41_TOPK;
    const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;

    int cur_buf = 0;
    if (has_work) {
      resolve_block_keys(
          b_start, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, s_valid[0],
          s_held[0], tid);
      __syncthreads();
    }

    uint4 pref_pks[4];
    uint2 pref_sc8;
    bool has_pref = false;

    for (int32_t block = b_start; block < b_end; ++block) {
      const bool is_win = (block < win_blocks);
      const bool kv = (s_valid[cur_buf][k_row] != 0);

      if (!kv) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int t2 = 0; t2 < 2; ++t2) {
          uint8_t* dst = s_k + (k_q * 2 + t2) * 8192;
#pragma unroll
          for (int c16 = 0; c16 < 8; ++c16) {
            *reinterpret_cast<uint4*>(dst + sw128_off(k_row, c16)) = z;
          }
        }
      } else if (is_win) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(
            win_plane_ptr + plane_row(s_held[cur_buf][k_row], DSV41_PAGE, page_stride, width) + window_off);
        const uint4* c4 = reinterpret_cast<const uint4*>(base + k_q * 128);
        uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(base + 512 + k_q * 4));
        uint4 pks[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) pks[i] = __ldg(c4 + i);
#pragma unroll
        for (int t2 = 0; t2 < 2; ++t2) {
          uint8_t* dst = s_k + (k_q * 2 + t2) * 8192;
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            int gi = t2 * 2 + g;
            __half2 sh = __half2half2(e8m0_to_h(static_cast<uint8_t>((sc4 >> (gi * 8)) & 255u)));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              uint4 pk = pks[gi * 2 + sub];
              uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
              __half2 o2[8];
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                o2[2 * j + 0] =
                    __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 65535u)), sh);
                o2[2 * j + 1] =
                    __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
              }
              *reinterpret_cast<uint4*>(dst + sw128_off(k_row, g * 4 + sub * 2 + 0)) =
                  *reinterpret_cast<const uint4*>(&o2[0]);
              *reinterpret_cast<uint4*>(dst + sw128_off(k_row, g * 4 + sub * 2 + 1)) =
                  *reinterpret_cast<const uint4*>(&o2[4]);
            }
          }
        }
      } else {
        uint4 pks[4];
        uint2 sc8;
        if (has_pref) {
#pragma unroll
          for (int i = 0; i < 4; ++i) pks[i] = pref_pks[i];
          sc8 = pref_sc8;
        } else {
          const uint8_t* base = reinterpret_cast<const uint8_t*>(
              src_plane_ptr + plane_row(s_held[cur_buf][k_row], DSV41_PAGE, page_stride, width) + entry_off);
          const uint4* p4 = reinterpret_cast<const uint4*>(base + k_q * 64);
          sc8 = __ldg(reinterpret_cast<const uint2*>(base + 256 + k_q * 8));
#pragma unroll
          for (int i = 0; i < 4; ++i) pks[i] = __ldg(p4 + i);
        }
        uint32_t scw[2] = {sc8.x, sc8.y};
#pragma unroll
        for (int t2 = 0; t2 < 2; ++t2) {
          uint8_t* dst = s_k + (k_q * 2 + t2) * 8192;
          __half2 s01 = dequant_e4m3x2_h2(static_cast<uint16_t>(scw[t2] & 65535u));
          __half2 s23 = dequant_e4m3x2_h2(static_cast<uint16_t>(scw[t2] >> 16));
          __half2 sc_h[4] = {
              __low2half2(s01), __high2half2(s01), __low2half2(s23), __high2half2(s23)};
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            uint4 pk = pks[t2 * 2 + q];
            uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
              __half2 sh = sc_h[q * 2 + pr];
              __half2 o2[8];
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                uint32_t ww = ws[pr * 2 + j];
                o2[4 * j + 0] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh);
                o2[4 * j + 1] =
                    __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh);
                o2[4 * j + 2] =
                    __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh);
                o2[4 * j + 3] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh);
              }
              *reinterpret_cast<uint4*>(dst + sw128_off(k_row, q * 4 + pr * 2 + 0)) =
                  *reinterpret_cast<const uint4*>(&o2[0]);
              *reinterpret_cast<uint4*>(dst + sw128_off(k_row, q * 4 + pr * 2 + 1)) =
                  *reinterpret_cast<const uint4*>(&o2[4]);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      if (warp == 4 && elect_one()) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          uint64_t da = make_desc_sw128(smem_u32(s_k + t * 8192));
          uint64_t db = make_desc_sw128(smem_u32(s_q + t * 4096));
          tcgen05_mma_f16(tmem, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
          tcgen05_mma_f16(tmem, da + 2, db + 2, IDESC_QK, 1);
          tcgen05_mma_f16(tmem, da + 4, db + 4, IDESC_QK, 1);
          tcgen05_mma_f16(tmem, da + 6, db + 6, IDESC_QK, 1);
        }
        tcgen05_commit(qk_done);
      }

      const int next_buf = cur_buf ^ 1;
      const bool has_next = (block + 1 < b_end);
      if (has_next && warp >= 5) {
        resolve_block_keys(
            block + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table,
            s_valid[next_buf], s_held[next_buf], tid - 160);
      }
      if (warp < 4) {
        mbar_wait(qk_done, ph);
        uint32_t r[32];
        tcgen05_ld_x32(r, tmem + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (lane < 16) {
          int key = warp * 16 + lane;
#pragma unroll
          for (int h = 0; h < 32; ++h) s_sc[h][key] = __uint_as_float(r[h]);
        }
      }
      __syncthreads();

      {
        int h = tid >> 3;
        int hl = tid & 7;
        float sv[8];
        float mx = -1e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          int n = hl * 8 + i;
          if (s_valid[cur_buf][n]) {
            sv[i] = s_sc[h][n] * scale;
            mx = fmaxf(mx, sv[i]);
          } else {
            sv[i] = -1e38f;
          }
        }
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d, 8));
        }
        float m_old = s_m[h];
        float m_new = fmaxf(m_old, mx);
        float psum = 0.0f;
        __half2 p2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int n0 = hl * 8 + 2 * i;
          float p0 = s_valid[cur_buf][n0] ? __expf(sv[2 * i] - m_new) : 0.0f;
          float p1 = s_valid[cur_buf][n0 + 1] ? __expf(sv[2 * i + 1] - m_new) : 0.0f;
          p2[i] = __floats2half2_rn(p0, p1);
          psum += p0 + p1;
        }
        *reinterpret_cast<uint4*>(s_p + sw128_off(h, hl)) = *reinterpret_cast<const uint4*>(p2);
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, d, 8);
        }
        if (hl == 0) {
          float alpha = __expf(m_old - m_new);
          s_alpha[h] = alpha;
          s_m[h] = m_new;
          s_l[h] = s_l[h] * alpha + psum;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncthreads();

      const bool is_first = (block == b_start);
      if (warp == 4 && elect_one()) {
        uint64_t dp = make_desc_sw128(smem_u32(s_p));
        uint32_t base_col = is_first ? (tmem + 128u) : (tmem + 0u);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t col = base_col + static_cast<uint32_t>(p * 32);
          uint64_t dk0 = make_desc_sw128(smem_u32(s_k + (2 * p + 0) * 8192));
          uint64_t dk1 = make_desc_sw128(smem_u32(s_k + (2 * p + 1) * 8192));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            tcgen05_mma_f16(col, dk0 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
            tcgen05_mma_f16(
                col + (16u << 16), dk1 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
          }
        }
        tcgen05_commit(pv_done);
      }

      has_pref = has_next && (block + 1 >= win_blocks);
      if (has_pref && s_valid[next_buf][k_row]) {
        const uint8_t* nbase = reinterpret_cast<const uint8_t*>(
            src_plane_ptr + plane_row(s_held[next_buf][k_row], DSV41_PAGE, page_stride, width) + entry_off);
        const uint4* np4 = reinterpret_cast<const uint4*>(nbase + k_q * 64);
        pref_sc8 = __ldg(reinterpret_cast<const uint2*>(nbase + 256 + k_q * 8));
#pragma unroll
        for (int i = 0; i < 4; ++i) pref_pks[i] = __ldg(np4 + i);
      }

      if (is_first) {
        if (warp < 4) mbar_wait(pv_done, ph);
      } else if (warp < 4) {
        mbar_wait(pv_done, ph);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            uint32_t old_r[16];
            uint32_t new_r[16];
            uint32_t o_addr = (tmem + 128u + static_cast<uint32_t>(p * 32 + half * 16)) + warp_row;
            uint32_t n_addr = (tmem + 0u + static_cast<uint32_t>(p * 32 + half * 16)) + warp_row;
            tcgen05_ld_x16(old_r, o_addr);
            tcgen05_ld_x16(new_r, n_addr);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
            for (int h = 0; h < 16; ++h) {
              old_r[h] = __float_as_uint(
                  __uint_as_float(old_r[h]) * s_alpha[half * 16 + h] + __uint_as_float(new_r[h]));
            }
            tcgen05_st_x16(old_r, o_addr);
          }
        }
        asm volatile("tcgen05.wait::st.sync.aligned;");
      }
      __syncthreads();
      cur_buf = next_buf;
      ph ^= 1u;
    }

    const int sub_strip = lane >> 4;
    const int sub_row = lane & 15;
    if constexpr (DSV41_PARTS == 1) {
      __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_sc);
      for (int half = 0; half < 2; ++half) {
        float inv16[16];
        for (int h = 0; h < 16; ++h) {
          inv16[h] = 1.0f / (s_l[half * 16 + h] + __expf(sink_ptr[half * 16 + h] - s_m[half * 16 + h]));
        }
        for (int sub8 = 0; sub8 < 2; ++sub8) {
          if (warp < 4) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t r[16];
              if (has_work) {
                tcgen05_ld_x16(
                    r, (tmem + 128u + static_cast<uint32_t>(p * 32 + half * 16)) + warp_row);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
              }
              int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
              for (int dh = 0; dh < 8; ++dh) {
                int lh = sub8 * 8 + dh;
                float ov = has_work ? (__uint_as_float(r[lh]) * inv16[lh]) : 0.0f;
                s_epi[dh][col] = __float2bfloat16(ov);
              }
            }
          }
          __syncthreads();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            int idx = i * 256 + tid;
            int dh = idx >> 6;
            int c8_idx = idx & 63;
            int64_t head_g = token * DSV41_HEADS + half * 16 + sub8 * 8 + dh;
#if DSV41_FUSE_QUANT
            uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[dh][c8_idx << 3]);
            epilogue_inv_rope_quant_chunk(
                raw, c8_idx, s_cos, s_sin, out_codes_ptr, out_scales_ptr, head_g);
#else
            *reinterpret_cast<uint4*>(out_ptr + head_g * DSV41_DIM + (c8_idx << 3)) =
                *reinterpret_cast<const uint4*>(&s_epi[dh][c8_idx << 3]);
#endif
          }
          __syncthreads();
        }
      }
    } else {
      // `s_sc` is 8,192 B = 4 heads x 512 FP32; stage 4 heads at a time into `partial_ptr`.
      float (*s_epi_f)[512] = reinterpret_cast<float (*)[512]>(s_sc);
      for (int half = 0; half < 2; ++half) {
        for (int sub4 = 0; sub4 < 4; ++sub4) {
          if (warp < 4) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t r[16];
              if (has_work) {
                tcgen05_ld_x16(
                    r, (tmem + 128u + static_cast<uint32_t>(p * 32 + half * 16)) + warp_row);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
              }
              int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
              for (int dh = 0; dh < 4; ++dh) {
                s_epi_f[dh][col] = has_work ? __uint_as_float(r[sub4 * 4 + dh]) : 0.0f;
              }
            }
          }
          __syncthreads();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            int idx = i * 256 + tid;
            int dh = idx >> 8;
            int c2 = (idx & 255) << 1;
            int64_t head_g = token * DSV41_HEADS + half * 16 + sub4 * 4 + dh;
            float* p_dst = partial_ptr + (head_g * DSV41_PARTS + part) * kPartialStride;
            *reinterpret_cast<float2*>(p_dst + c2) =
                *reinterpret_cast<const float2*>(&s_epi_f[dh][c2]);
          }
          __syncthreads();
        }
      }
      if (tid < 32) {
        float* p_h =
            partial_ptr + ((token * DSV41_HEADS + tid) * DSV41_PARTS + part) * kPartialStride;
        p_h[DSV41_DIM] = s_m[tid];
        p_h[DSV41_DIM + 1] = s_l[tid];
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" : : "r"(tmem));
  }
}
#endif  // HLSE_KERNEL_ATTEND_H32

// ============================================================================
// 2b. 4-Token Request-Grouped 3-Stage Q-in-TMEM 12-Warp Sparse & SWA Attention
//     `dsv41_attend_g4_k64_cuda` (`HEADS=16`, `DIM=512`, `TOPK in {0, 512}`, 384 th, 1 CTA/SM):
//     - Packs up to 4 consecutive tokens of one request (`Q[64, 512]`, `kBN=64`, full-rate
//       `N=64` FP16 UMMA) for up to 4x less KV HBM bandwidth at `tokens >= 256` (BS=64 verify
//       with 2-CTA Cluster DSMEM `PARTS=2`, and large prefill `>296` with `PARTS=1`).
//     - Stores `Q[0..383]` (`48 KiB`, 192 TMEM cols `256..447`, `row_off=0` `NonInterleaved`)
//       resident in Blackwell TMEM (`24x TS-MMA` + `8x SS-MMA` over `16 KiB` `s_q_tail` for
//       `Q[384..511]` including RoPE dims), alongside `O` (`cols 0..255`, interleaved `row_off`
//       `0/16`) and `S` (`cols 448..511`), utilizing all 512/512 TMEM columns.
//     - The freed 48 KiB SMEM unlocks 3 full `64 KiB` `s_k[0..2]` pipeline stages inside
//       `231,936 B` dynamic SMEM (`0 B` static SMEM, `512 B` below GB200's `232,448 B` opt-in
//       cap), overlapping Producer `block+2` loads+dequant with Consumer `QK+Softmax+O_rescale+PV`.
// ============================================================================
#if defined(HLSE_KERNEL_ATTEND_G4_K64) || defined(HLSE_KERNEL_ATTEND_H64_K64) || \
    defined(HLSE_KERNEL_DSPARK_ATTEND_H64_K64)
namespace {

struct alignas(16) G4Meta {
  float s_cos[4][32];        //   512 B (off    0)
  float s_sin[4][32];        //   512 B (off  512)
  // `s_upack` stores logical `(grp << 4) | vmask` rather than physical `(held_slot << 4) | vmask`:
  // in the unified byte-aligned arena (`align = 4096 B` for DeepSeek-V4.1's 2,494,464 B blocks),
  // `pg = byte_offset / 4096`, so `held_slot = pg * 64 + off` exceeds 28 bits (`2^28`) at 16 GiB
  // (`held_slot << 4` silently wraps modulo 16 GiB). Logical `grp` fits 268M+ tokens in 28 bits;
  // each Producer half-warp resolves its 4 rows via L1-cached `req_table` and broadcasts
  // `(vm, pg, off)` with `__shfl_sync` (zero barriers, 64-bit `pg * page_stride` address math).
  uint64_t s_gmask[3][4];    //    96 B (off 1024)
  uint64_t s_mbars[14];      //   112 B (off 1120): kfull[0..2], kemp[0..2], qk, pv, q, l, dsmem, semp, pfull
  float s_sink[16];          //    64 B (off 1232)
  int32_t s_dmeta[16];       //    64 B (off 1296)
  uint32_t s_miss[16];       //    64 B (off 1360)
  int32_t s_miss_off[16];    //    64 B (off 1424)
  int32_t s_win_pg[4];       //    16 B (off 1488)
  int32_t s_pos[4];          //    16 B (off 1504)
  int32_t s_wstart[4];       //    16 B (off 1520)
  int32_t s_nent[4];         //    16 B (off 1536)
  int32_t s_req0;            //     4 B (off 1552)
  int32_t s_gcnt;            //     4 B (off 1556)
  int32_t s_ucnt;            //     4 B (off 1560)
  uint32_t s_tmem;           //     4 B (off 1564)
};
static_assert(sizeof(G4Meta) == 1568, "G4Meta size mismatch");
static_assert(229376 + sizeof(G4Meta) <= 231936, "g4_k64 SMEM exceeds 231,936 B budget");

__device__ __forceinline__ void g4_tcgen05_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
}

__device__ __forceinline__ void g4_tcgen05_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void g4_bar_sync_p256() {
  asm volatile("bar.sync 2, 256;" : : : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void g4_bar_sync_d128() {
  asm volatile("bar.sync 3, 128;" : : : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void g4_bar_sync_q256() {
  asm volatile("bar.sync 4, 256;" : : : "memory");
}

// Launch 32x QK MMA (`24x TS-MMA` from TMEM `Q[0..383]` + `8x SS-MMA` from `s_q_tail` `Q[384..511]`)
// into `S` (`tmem + 448..511`) and commit `mb_qkdone`. Caller must be `warp == 0 && elect_one()`.
__device__ __forceinline__ void g4_issue_qk(
    uint32_t tmem, const uint8_t* sk, const uint8_t* s_q_tail, uint32_t idesc_qk, uint32_t mb_qkdone) {
  g4_tcgen05_fence_after();
#pragma unroll
  for (int t = 0; t < 6; ++t) {
    uint32_t ta = tmem + 256u + static_cast<uint32_t>(t * 32);
    uint64_t db = make_desc_sw128(smem_u32(sk + t * 8192));
    tcgen05_mma_ts_f16(tmem + 448u, ta + 0u, db + 0, idesc_qk, (t > 0) ? 1 : 0);
    tcgen05_mma_ts_f16(tmem + 448u, ta + 8u, db + 2, idesc_qk, 1);
    tcgen05_mma_ts_f16(tmem + 448u, ta + 16u, db + 4, idesc_qk, 1);
    tcgen05_mma_ts_f16(tmem + 448u, ta + 24u, db + 6, idesc_qk, 1);
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    uint64_t da = make_desc_sw128(smem_u32(s_q_tail + t * 8192));
    uint64_t db = make_desc_sw128(smem_u32(sk + (6 + t) * 8192));
    tcgen05_mma_f16(tmem + 448u, da + 0, db + 0, idesc_qk, 1);
    tcgen05_mma_f16(tmem + 448u, da + 2, db + 2, idesc_qk, 1);
    tcgen05_mma_f16(tmem + 448u, da + 4, db + 4, idesc_qk, 1);
    tcgen05_mma_f16(tmem + 448u, da + 6, db + 6, idesc_qk, 1);
  }
  tcgen05_commit(mb_qkdone);
}

// Fast 4-warp bank-free Q staging for pre-deduped `g4_k64` (runs concurrently with Producer
// Warps 4..11 loading Block 0 into `s_k0`):
//   1. Coalesced 128-thread bit-shift conversion of TMA-loaded `s_k1` (`64 x 512` BF16):
//      - `Q[0..383]` -> `s_k2` (`6` x 8 KiB XOR-swizzled tiles, zero bank conflicts)
//      - `Q[384..511]` (+ optional forward Q-RoPE on `448..511`) -> `s_q_tail` (`2` x 8 KiB)
//   2. `bar.sync 1, 128` (warps 0..3 only)
//   3. Warps 0..3 stream already-FP16 `s_k2` -> TMEM cols `256..447` via `sw128_off(gh, q)`
//      (replaces 16-way `s_k1` bank conflicts with minimal 2-way reads and zero conversion math).
[[maybe_unused]] __device__ __forceinline__ void g4_stage_q_4w(
    const uint8_t* s_k1,
    uint8_t* s_k2,
    uint8_t* s_q_tail,
    uint32_t tmem,
    int tid,
    int warp,
    int lane,
    int32_t gcnt,
    const float (*s_cos)[32],
    const float (*s_sin)[32]) {
  const uint4* sq_raw = reinterpret_cast<const uint4*>(s_k1);
  const int r_lim = gcnt * 16;
  const int r_sub = tid >> 3;
  const int c16 = tid & 7;
#pragma unroll 1
  for (int tile = 0; tile < 6; ++tile) {
    const int c8 = tile * 8 + c16;
    uint8_t* dst_t = s_k2 + tile * 8192;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = j * 16 + r_sub;
      uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
      if (r < r_lim) {
        out_v = q_bf16x8_to_fp16x8(sq_raw[r * 64 + c8], 0, nullptr, nullptr);
      }
      *reinterpret_cast<uint4*>(dst_t + sw128_off(r, c16)) = out_v;
    }
  }
#pragma unroll 4
  for (int i = tid; i < 64 * 16; i += 128) {
    const int r = i >> 4;
    const int c8_rel = i & 15;
    const int c8 = 48 + c8_rel;
    const int tile = c8_rel >> 3;
    const int c16_t = c8_rel & 7;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (r < r_lim) {
      uint4 b8 = sq_raw[r * 64 + c8];
#if DSV41_ROPE_Q
      out_v = q_bf16x8_to_fp16x8(b8, c8, s_cos[r >> 4], s_sin[r >> 4]);
#else
      out_v = q_bf16x8_to_fp16x8(b8, c8, nullptr, nullptr);
#endif
    }
    *reinterpret_cast<uint4*>(s_q_tail + tile * 8192 + sw128_off(r, c16_t)) = out_v;
  }
  bar_sync_c();

  const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
  const int gh = warp * 16 + lane;
  const bool active = (warp < gcnt) && (lane < 16);
  g4_tcgen05_fence_after();
#pragma unroll 1
  for (int cg = 0; cg < 6; ++cg) {
    uint32_t qv[32];
    if (active) {
      const uint8_t* tile_ptr = s_k2 + cg * 8192;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        uint4 h4 = *reinterpret_cast<const uint4*>(tile_ptr + sw128_off(gh, q));
        qv[4 * q + 0] = h4.x;
        qv[4 * q + 1] = h4.y;
        qv[4 * q + 2] = h4.z;
        qv[4 * q + 3] = h4.w;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 32; ++j) qv[j] = 0u;
    }
    tcgen05_st_x32(qv, tmem + 256u + static_cast<uint32_t>(cg * 32) + warp_row);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;");
  g4_tcgen05_fence_before();
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
}

// Convert TMA-staged `Q` in `s_k1` (raw BF16 `[gcnt, 16, 512]`) into:
//   - Warps 0..3: `Q[0..383]` FP16 directly in TMEM cols `256..447` (`row_off=0`, `NonInterleaved`)
//   - Warps 4..11: `Q[384..511]` FP16 (with optional forward RoPE on `448..511`) in `s_q_tail`
[[maybe_unused]] __device__ __forceinline__ void g4_stage_q_from_smem(
    const uint8_t* s_k1,
    uint8_t* s_q_tail,
    uint32_t tmem,
    int tid,
    int warp,
    int lane,
    int32_t gcnt,
    const float (*s_cos)[32],
    const float (*s_sin)[32]) {
  const uint4* sq_raw = reinterpret_cast<const uint4*>(s_k1);
  if (warp < 4) {
    const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
    const int gh = warp * 16 + lane;
    const bool active = (warp < gcnt) && (lane < 16);
    g4_tcgen05_fence_after();
#pragma unroll 1
    for (int cg = 0; cg < 6; ++cg) {
      uint32_t qv[32];
      if (active) {
        const uint4* row_ptr = sq_raw + gh * 64 + cg * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          uint4 h4 = q_bf16x8_to_fp16x8(row_ptr[q], 0, nullptr, nullptr);
          qv[4 * q + 0] = h4.x;
          qv[4 * q + 1] = h4.y;
          qv[4 * q + 2] = h4.z;
          qv[4 * q + 3] = h4.w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) qv[j] = 0u;
      }
      tcgen05_st_x32(qv, tmem + 256u + static_cast<uint32_t>(cg * 32) + warp_row);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;");
    g4_tcgen05_fence_before();
  } else if (warp < 12) {
    const int qtid = tid - 128;
#pragma unroll 4
    for (int i = qtid; i < 64 * 16; i += 256) {
      int r = i >> 4;
      int c8_rel = i & 15;
      int c8 = 48 + c8_rel;
      int tile = c8_rel >> 3;
      int c16 = c8_rel & 7;
      uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
      if (r < gcnt * 16) {
        uint4 b8 = sq_raw[r * 64 + c8];
#if DSV41_ROPE_Q
        out_v = q_bf16x8_to_fp16x8(b8, c8, s_cos[r >> 4], s_sin[r >> 4]);
#else
        out_v = q_bf16x8_to_fp16x8(b8, c8, nullptr, nullptr);
#endif
      }
      *reinterpret_cast<uint4*>(s_q_tail + tile * 8192 + sw128_off(r, c16)) = out_v;
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  }
}

}  // namespace

#ifdef HLSE_KERNEL_ATTEND_G4_K64
#if DSV41_CLUSTER_REDUCE
extern "C" __global__ void __cluster_dims__(DSV41_PARTS, 1, 1)
    __launch_bounds__(416, 1) dsv41_attend_g4_k64_cuda(
#else
extern "C" __global__ void __launch_bounds__(416, 1) dsv41_attend_g4_k64_cuda(
#endif
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
#if DSV41_PREDEDUP
    const int32_t* __restrict__ dedup_meta_ptr,
    const uint32_t* __restrict__ dedup_upack_ptr,
#endif
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    const float* __restrict__ freq_ptr,
#endif
#if DSV41_FUSE_QUANT
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
#else
    __nv_bfloat16* __restrict__ out_ptr,
#endif
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
    ,
    float factor,
    float low,
    float high
#endif
) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
#if DSV41_FUSE_QUANT || DSV41_ROPE_Q
  HLSE_PDL_CONSTANT(freq_ptr);
#endif
  constexpr int kHeadGroups = DSV41_HEADS / 16;
  static_assert(
      DSV41_HEADS >= 16 && (DSV41_HEADS % 16) == 0 && DSV41_DIM == 512 &&
          (DSV41_TOPK == 0 || DSV41_TOPK == 512),
      "dsv41_attend_g4_k64_cuda requires HEADS % 16 == 0, DIM=512, TOPK in {0, 512}");
#if DSV41_TOPK == 0
  static_assert(
      DSV41_PREDEDUP == 0,
      "dsv41_attend_g4_k64_cuda TOPK=0 does not accept PREDEDUP");
#endif
#if DSV41_CLUSTER_REDUCE
  static_assert(
      (DSV41_PARTS == 2 || DSV41_PARTS == 4 || DSV41_PARTS == 8) && DSV41_FUSE_QUANT == 1,
      "dsv41_attend_g4_k64_cuda CLUSTER_REDUCE requires PARTS in {2,4,8} and FUSE_QUANT=1");
#endif
  constexpr int kBN = 64;
#if DSV41_TOPK != 0
  constexpr int kHashCap = 4096;
  constexpr int kHashMask = kHashCap - 1;
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Dynamic SMEM: 231,936 B (0 B static SMEM, 1 CTA/SM, 512/512 TMEM cols).
  //   - `s_k0..s_k2` (3 x 64 KiB = 192 KiB): 3-stage KV pipeline (`kBN = 64`).
  //   - `s_q_tail` (16 KiB): `Q[384..511]` (dims 0..383 live in TMEM cols 256..447).
  //   - `s_p` (8 KiB) + `s_upack` (8 KiB) + `G4Meta` (2,512 B).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k0 = smem_raw;                                                        // 65,536 B
  uint8_t* s_k1 = s_k0 + 65536;                                                    // 65,536 B
  [[maybe_unused]] uint8_t* s_k2 = s_k1 + 65536;                                   // 65,536 B
  uint8_t* s_q_tail = s_k2 + 65536;                                                // 16,384 B
  uint8_t* s_p = s_q_tail + 16384;                                                 //  8,192 B
  [[maybe_unused]] uint32_t* s_upack = reinterpret_cast<uint32_t*>(s_p + 8192);    //  8,192 B
  G4Meta* meta = reinterpret_cast<G4Meta*>(smem_raw + 229376);                     //  2,512 B
  [[maybe_unused]] auto& s_cos = meta->s_cos;
  [[maybe_unused]] auto& s_sin = meta->s_sin;
  auto& s_gmask = meta->s_gmask;
  uint64_t* s_mbars = meta->s_mbars;
  uint32_t* s_tmem = &meta->s_tmem;
  [[maybe_unused]] auto& s_sink = meta->s_sink;
  [[maybe_unused]] auto& s_dmeta = meta->s_dmeta;
  [[maybe_unused]] auto& s_miss = meta->s_miss;
  [[maybe_unused]] auto& s_miss_off = meta->s_miss_off;
  auto& s_win_pg = meta->s_win_pg;
  auto& s_pos = meta->s_pos;
  auto& s_wstart = meta->s_wstart;
  [[maybe_unused]] auto& s_nent = meta->s_nent;
  auto& s_req0 = meta->s_req0;
  auto& s_gcnt = meta->s_gcnt;
  [[maybe_unused]] auto& s_ucnt = meta->s_ucnt;

  const uint32_t mb_kfull_base = smem_u32(&s_mbars[0]);  // [0..2]: 3-stage KV full mbarriers
  const uint32_t mb_kemp_base = smem_u32(&s_mbars[3]);   // [3..5]: 3-stage KV empty mbarriers
  const uint32_t mb_qkdone = smem_u32(&s_mbars[6]);
  const uint32_t mb_pvdone = smem_u32(&s_mbars[7]);
  const uint32_t mb_qdone = smem_u32(&s_mbars[8]);
#if DSV41_TOPK != 0
  const uint32_t mb_ldone = smem_u32(&s_mbars[9]);
#endif
#if DSV41_CLUSTER_REDUCE
  const uint32_t mb_dsmem = smem_u32(&s_mbars[10]);
#endif
  const uint32_t mb_semp = smem_u32(&s_mbars[11]);
  const uint32_t mb_pfull = smem_u32(&s_mbars[12]);
  const uint32_t mb_qstaged = smem_u32(&s_mbars[13]);

  const int64_t num_groups = (tokens + 3) / 4;
  const int64_t total_work = num_groups * kHeadGroups * DSV41_PARTS;

  // PDL prologue: preload ONLY immutable checkpoint constants (`freq_ptr` + YaRN, `sink_ptr`)
  // and initialize CTA-local mbarriers behind predecessor tail; keep `tcgen05.alloc` and ALL
  // dynamic GPU inputs strictly below `griddepcontrol.wait`.
  const int64_t gh0_init = (DSV41_PARTS == 1)
                               ? static_cast<int64_t>(blockIdx.x)
                               : (static_cast<int64_t>(blockIdx.x) / DSV41_PARTS);
  const int head_base0_init =
      (kHeadGroups == 1) ? 0 : (static_cast<int>(gh0_init % kHeadGroups) * 16);
#if (DSV41_FUSE_QUANT && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE)) || DSV41_ROPE_Q
  float freq_reg = 0.0f;
  if (warp < 4) {
    freq_reg = __ldg(freq_ptr + lane);
    if constexpr (DSV41_YARN != 0) {
      freq_reg = dsv41_yarn_freq(freq_reg, lane, factor, low, high);
    }
  }
#endif
#if DSV41_CLUSTER_REDUCE
  if (blockIdx.x < total_work && tid < 16) {
    s_sink[tid] = __ldg(sink_ptr + head_base0_init + tid);
  }
#elif DSV41_PARTS == 1
  float sink_pre = 0.0f;
  if (blockIdx.x < total_work && warp < 4) {
    sink_pre = __ldg(sink_ptr + head_base0_init + (lane & 15));
  }
#endif
  if (blockIdx.x < total_work && tid == 32) {
    mbar_init(mb_kfull_base + 0u, 8);
    mbar_init(mb_kfull_base + 8u, 8);
    mbar_init(mb_kfull_base + 16u, 8);
    mbar_init(mb_kemp_base + 0u, 1);
    mbar_init(mb_kemp_base + 8u, 1);
    mbar_init(mb_kemp_base + 16u, 1);
    mbar_init(mb_qkdone, 1);
    mbar_init(mb_pvdone, 1);
    mbar_init(mb_qdone, 1);
#if DSV41_TOPK != 0
    mbar_init(mb_ldone, 1);
#endif
#if DSV41_CLUSTER_REDUCE
    mbar_init(mb_dsmem, 1);
#endif
    mbar_init(mb_semp, 4);
    mbar_init(mb_pfull, 4);
    mbar_init(mb_qstaged, 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  // Overlap TMEM alloc (warp 0) with first group's 128-bit `s_dmeta` preload (warp 1).
  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
#if DSV41_TOPK != 0 && DSV41_PREDEDUP
  if (blockIdx.x < total_work && warp == 1 && lane < 4) {
    const int64_t g0 = (kHeadGroups == 1) ? gh0_init : (gh0_init / kHeadGroups);
    reinterpret_cast<uint4*>(s_dmeta)[lane] =
        ld_g_u4(reinterpret_cast<const uint4*>(dedup_meta_ptr + g0 * 16) + lane);
  }
#endif
  __syncthreads();

  const uint32_t tmem = *s_tmem;

  // QK: M=64 (4<<24), N=64 (8<<17), A=K-major (Q), B=K-major (K), F16->F32 (1<<4).
  constexpr uint32_t IDESC_QK = (4u << 24) | (8u << 17) | (1u << 4);
  // Wide PV: M=64 (4<<24), N=256 (32<<17), A=K-major (P), B=MN-major (V, 1<<16), F16->F32.
  constexpr uint32_t IDESC_PV_W = (4u << 24) | (32u << 17) | (1u << 16) | (1u << 4);
  const float scale_log2 = scale * kLog2e;

  bool mbars_ready = (blockIdx.x < total_work);

  for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int64_t gh_id = (DSV41_PARTS == 1) ? work : (work / DSV41_PARTS);
    const int part = (DSV41_PARTS == 1) ? 0 : static_cast<int>(work % DSV41_PARTS);
    const int64_t g_id = (kHeadGroups == 1) ? gh_id : (gh_id / kHeadGroups);
    const int head_base = (kHeadGroups == 1) ? 0 : (static_cast<int>(gh_id % kHeadGroups) * 16);
    const int32_t t_base = static_cast<int32_t>(g_id * 4);
    const int32_t t_lim = min(t_base + 4, static_cast<int32_t>(tokens));
    if constexpr (kHeadGroups > 1) {
      if (work > blockIdx.x) {
#if DSV41_CLUSTER_REDUCE
        if (tid < 16) {
          s_sink[tid] = __ldg(sink_ptr + head_base + tid);
        }
#elif DSV41_PARTS == 1
        if (warp < 4) {
          sink_pre = __ldg(sink_ptr + head_base + (lane & 15));
        }
#endif
      }
    }

#if DSV41_TOPK != 0
#if DSV41_PREDEDUP
    if (work > blockIdx.x) {
      if (warp == 1 && lane < 4) {
        reinterpret_cast<uint4*>(s_dmeta)[lane] =
            ld_g_u4(reinterpret_cast<const uint4*>(dedup_meta_ptr + g_id * 16) + lane);
      }
      if (!mbars_ready && tid == 32) {
        mbar_init(mb_kfull_base + 0u, 8);
        mbar_init(mb_kfull_base + 8u, 8);
        mbar_init(mb_kfull_base + 16u, 8);
        mbar_init(mb_kemp_base + 0u, 1);
        mbar_init(mb_kemp_base + 8u, 1);
        mbar_init(mb_kemp_base + 16u, 1);
        mbar_init(mb_qkdone, 1);
        mbar_init(mb_pvdone, 1);
        mbar_init(mb_qdone, 1);
        mbar_init(mb_ldone, 1);
#if DSV41_CLUSTER_REDUCE
        mbar_init(mb_dsmem, 1);
#endif
        mbar_init(mb_semp, 4);
        mbar_init(mb_pfull, 4);
        mbar_init(mb_qstaged, 4);
        asm volatile("fence.mbarrier_init.release.cluster;");
      }
      __syncthreads();
      mbars_ready = true;
    }
    const int32_t pre_gcnt = s_dmeta[1];
#else
    [[maybe_unused]] constexpr int32_t pre_gcnt = 0;
#endif
#endif

    int32_t sub_t0 = t_base;
    while (sub_t0 < t_lim) {
#if DSV41_TOPK == 0
      int32_t gcnt = 0;
      const int32_t* req_table = nullptr;
      if (tid == 0) {
        int32_t r0 = find_request(offsets_ptr, static_cast<int32_t>(requests), sub_t0);
        const int32_t* tbl0 = tables_ptr + static_cast<int64_t>(r0) * pitch;
        int64_t sl0 = ld_g_i64(slots_ptr + sub_t0);
        bool w0 = (sl0 >= 0);
        int32_t p0 = ld_g_i32(positions_ptr + sub_t0);
        int32_t gc = 1;
        s_req0 = r0;
        if (!w0 || p0 < 0) {
          s_pos[0] = -1;
          s_wstart[0] = 0;
        } else {
          int32_t ws0 = max(0, p0 + 1 - static_cast<int32_t>(DSV41_WINDOW));
          s_pos[0] = p0;
          s_wstart[0] = ws0;
          for (int k = 1; k < 4 && (sub_t0 + k) < t_lim; ++k) {
            int32_t tk = sub_t0 + k;
            int64_t slk = ld_g_i64(slots_ptr + tk);
            int32_t pk = ld_g_i32(positions_ptr + tk);
            if (slk >= 0 && pk == p0 + k) {
              int32_t rk = find_request(offsets_ptr, static_cast<int32_t>(requests), tk);
              // A group holds consecutive tokens of one request (one row of `offsets`); tokens of
              // two requests never share a group, even where their tables name the same pages.
              if (rk == r0) {
                s_pos[k] = pk;
                s_wstart[k] = max(0, pk + 1 - static_cast<int32_t>(DSV41_WINDOW));
                gc = k + 1;
              } else {
                break;
              }
            } else {
              break;
            }
          }
        }
        s_gcnt = gc;
      }
      if (!mbars_ready && tid == 32) {
        mbar_init(mb_kfull_base + 0u, 8);
        mbar_init(mb_kfull_base + 8u, 8);
        mbar_init(mb_kfull_base + 16u, 8);
        mbar_init(mb_kemp_base + 0u, 1);
        mbar_init(mb_kemp_base + 8u, 1);
        mbar_init(mb_kemp_base + 16u, 1);
        mbar_init(mb_qkdone, 1);
        mbar_init(mb_pvdone, 1);
        mbar_init(mb_qdone, 1);
#if DSV41_CLUSTER_REDUCE
        mbar_init(mb_dsmem, 1);
#endif
        mbar_init(mb_semp, 4);
        mbar_init(mb_pfull, 4);
        mbar_init(mb_qstaged, 4);
        asm volatile("fence.mbarrier_init.release.cluster;");
      }
      __syncthreads();
      mbars_ready = false;
      constexpr bool pre_overlapped = false;

      gcnt = s_gcnt;
      req_table = tables_ptr + static_cast<int64_t>(s_req0) * pitch;
      // 1D TMA bulk-loads `Q` (`gcnt * 16 KB -> s_k1`), overlapping 100% with
      // `s_win_pg[0..3]` page-table staging and warps 0..3 `dsv41_sincosf`.
      if (tid == 0) {
        const uint32_t q_bytes = static_cast<uint32_t>(gcnt) * 16384u;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :
                     : "r"(mb_qdone), "r"(q_bytes));
        if constexpr (kHeadGroups == 1) {
          asm volatile(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
              "[%0], [%1], %2, [%3];"
              :
              : "r"(smem_u32(s_k1)),
                "l"(q_ptr + static_cast<int64_t>(sub_t0) * 16 * 512),
                "r"(q_bytes),
                "r"(mb_qdone)
              : "memory");
        } else {
          for (int gt = 0; gt < gcnt; ++gt) {
            asm volatile(
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                "[%0], [%1], %2, [%3];"
                :
                : "r"(smem_u32(s_k1 + gt * 16384)),
                  "l"(q_ptr + (static_cast<int64_t>(sub_t0 + gt) * DSV41_HEADS + head_base) * 512),
                  "r"(16384u),
                  "r"(mb_qdone)
                : "memory");
          }
        }
      }
      if (tid < 4) {
        int32_t pgi = (s_wstart[0] / DSV41_PAGE) + tid;
        s_win_pg[tid] = (s_pos[0] >= 0 && pgi < pitch) ? ld_g_i32(req_table + pgi) : 0;
      }
#if (DSV41_FUSE_QUANT && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE)) || DSV41_ROPE_Q
      if (warp < 4 && warp < gcnt) {
        float pos_f = static_cast<float>(max(0, s_pos[warp]));
        float s, c;
        dsv41_sincosf(pos_f * freq_reg, &s, &c);
        s_cos[warp][lane] = c;
        s_sin[warp][lane] = -s;
      }
#endif
      if (tid == 0) {
        mbar_wait(mb_qdone, 0u);
      }
      __syncthreads();

      // Stage TMA-loaded `s_k1`: warps 0..3 -> Q[0..383] TMEM, warps 4..11 -> Q[384..511] `s_q_tail`.
      g4_stage_q_from_smem(s_k1, s_q_tail, tmem, tid, warp, lane, gcnt, s_cos, s_sin);
      __syncthreads();
#else
#if DSV41_PREDEDUP
      const bool use_pre = (pre_gcnt > 0) && (sub_t0 == t_base);
#else
      constexpr bool use_pre = false;
#endif
      int32_t gcnt = 0;
      const int32_t* req_table = nullptr;
      const bool pre_overlapped = use_pre;
      if (use_pre) {
#if DSV41_PREDEDUP
        // Warp 12 fires 1D TMA bulk-loads for `Q` (`gcnt * 16 KB -> s_k1`) and `dedup_upack`
        // (`<= 8 KB -> s_upack`) with ZERO CTA barrier: Warps 0..3 immediately run `dsv41_sincosf`
        // + bank-free `g4_stage_q_4w` (`s_k1 -> s_k2 -> TMEM`, signaling `mb_qstaged`) while
        // Producer Warps 4..11 immediately load Block 0 into `s_k0` in parallel.
        gcnt = pre_gcnt;
        const int32_t r0 = s_dmeta[0];
        const int32_t uc = s_dmeta[2];
        req_table = tables_ptr + static_cast<int64_t>(r0) * pitch;
        if (tid == 384) {
          const uint32_t q_bytes = static_cast<uint32_t>(gcnt) * 16384u;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                       : : "r"(mb_qdone), "r"(q_bytes));
          if constexpr (kHeadGroups == 1) {
            asm volatile(
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                "[%0], [%1], %2, [%3];"
                : : "r"(smem_u32(s_k1)),
                    "l"(q_ptr + static_cast<int64_t>(sub_t0) * 16 * 512),
                    "r"(q_bytes),
                    "r"(mb_qdone)
                : "memory");
          } else {
            for (int gt = 0; gt < gcnt; ++gt) {
              asm volatile(
                  "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                  "[%0], [%1], %2, [%3];"
                  : : "r"(smem_u32(s_k1 + gt * 16384)),
                      "l"(q_ptr + (static_cast<int64_t>(sub_t0 + gt) * DSV41_HEADS + head_base) * 512),
                      "r"(16384u),
                      "r"(mb_qdone)
                  : "memory");
            }
          }
          const uint32_t u_bytes = static_cast<uint32_t>((uc + 3) & ~3) * 4u;
          if (u_bytes > 0u) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         : : "r"(mb_ldone), "r"(u_bytes));
            asm volatile(
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                "[%0], [%1], %2, [%3];"
                : : "r"(smem_u32(s_upack)),
                    "l"(dedup_upack_ptr + g_id * 2048),
                    "r"(u_bytes),
                    "r"(mb_ldone)
                : "memory");
          } else {
            mbar_arrive(mb_ldone);
          }
        }
#endif
      } else {
        if (tid == 0) {
          int32_t r0 = find_request(offsets_ptr, static_cast<int32_t>(requests), sub_t0);
          const int32_t* tbl0 = tables_ptr + static_cast<int64_t>(r0) * pitch;
          int64_t sl0 = ld_g_i64(slots_ptr + sub_t0);
          bool w0 = (sl0 >= 0);
          int32_t p0 = ld_g_i32(positions_ptr + sub_t0);
          int32_t gc = 1;
          s_req0 = r0;
          if (!w0 || p0 < 0) {
            s_pos[0] = -1;
            s_wstart[0] = 0;
            s_nent[0] = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) s_win_pg[k] = 0;
          } else {
            int32_t ws0 = max(0, p0 + 1 - static_cast<int32_t>(DSV41_WINDOW));
            s_pos[0] = p0;
            s_wstart[0] = ws0;
            s_nent[0] = min((p0 + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK));
            int32_t p0_pg = ws0 / DSV41_PAGE;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int32_t pgi = p0_pg + k;
              s_win_pg[k] = (pgi < pitch) ? ld_g_i32(tbl0 + pgi) : 0;
            }
            for (int k = 1; k < 4 && (sub_t0 + k) < t_lim; ++k) {
              int32_t tk = sub_t0 + k;
              int64_t slk = ld_g_i64(slots_ptr + tk);
              int32_t pk = ld_g_i32(positions_ptr + tk);
              if (slk >= 0 && pk == p0 + k) {
                int32_t rk = find_request(offsets_ptr, static_cast<int32_t>(requests), tk);
                // A group holds consecutive tokens of one request (one row of `offsets`); tokens of
                // two requests never share a group, even where their tables name the same pages.
                if (rk == r0) {
                  s_pos[k] = pk;
                  s_wstart[k] = max(0, pk + 1 - static_cast<int32_t>(DSV41_WINDOW));
                  s_nent[k] = min((pk + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK));
                  gc = k + 1;
                } else {
                  break;
                }
              } else {
                break;
              }
            }
          }
          s_gcnt = gc;
          s_ucnt = 0;
        }
        if (!mbars_ready && tid == 32) {
          mbar_init(mb_kfull_base + 0u, 8);
          mbar_init(mb_kfull_base + 8u, 8);
          mbar_init(mb_kfull_base + 16u, 8);
          mbar_init(mb_kemp_base + 0u, 1);
          mbar_init(mb_kemp_base + 8u, 1);
          mbar_init(mb_kemp_base + 16u, 1);
          mbar_init(mb_qkdone, 1);
          mbar_init(mb_pvdone, 1);
          mbar_init(mb_qdone, 1);
          mbar_init(mb_ldone, 1);
#if DSV41_CLUSTER_REDUCE
          mbar_init(mb_dsmem, 1);
#endif
          mbar_init(mb_semp, 4);
          mbar_init(mb_pfull, 4);
          mbar_init(mb_qstaged, 4);
          asm volatile("fence.mbarrier_init.release.cluster;");
        }
        if (warp < 12) {
          uint4* ht_key4 = reinterpret_cast<uint4*>(s_k0);
          uint4 neg1_4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
          for (int i = tid; i < kHashCap / 4; i += 384) {
            ht_key4[i] = neg1_4;
          }
        }
        __syncthreads();

        gcnt = s_gcnt;
        req_table = tables_ptr + static_cast<int64_t>(s_req0) * pitch;

        // Overlap Warps 0..7 (zero-stack RoPE trig + direct Q load -> TMEM Q[0..383] & SMEM
        // `s_q_tail` Q[384..511]) with Warps 8..11 (fallback deterministic dedup using `s_k0`).
        if (warp < 8) {
#if (DSV41_FUSE_QUANT && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE)) || DSV41_ROPE_Q
          if (warp < gcnt) {
            float pos_f = static_cast<float>(max(0, s_pos[warp]));
            float s, c;
            dsv41_sincosf(pos_f * freq_reg, &s, &c);
            s_cos[warp][lane] = c;
            s_sin[warp][lane] = -s;
          }
#if DSV41_ROPE_Q
          g4_bar_sync_q256();
#endif
#endif
          if (warp < 4) {
            const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
            const bool active = (warp < gcnt) && (lane < 16);
            const __nv_bfloat16* q_row =
                q_ptr +
                (static_cast<int64_t>(sub_t0 + warp) * DSV41_HEADS + head_base + (lane & 15)) * 512;
            g4_tcgen05_fence_after();
#pragma unroll 1
            for (int cg = 0; cg < 6; ++cg) {
              uint32_t qv[32];
              if (active) {
                const uint4* qp4 = reinterpret_cast<const uint4*>(q_row + cg * 64);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                  uint4 h4 = q_bf16x8_to_fp16x8(ld_g_u4(qp4 + q), 0, nullptr, nullptr);
                  qv[4 * q + 0] = h4.x;
                  qv[4 * q + 1] = h4.y;
                  qv[4 * q + 2] = h4.z;
                  qv[4 * q + 3] = h4.w;
                }
              } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) qv[j] = 0u;
              }
              tcgen05_st_x32(qv, tmem + 256u + static_cast<uint32_t>(cg * 32) + warp_row);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;");
            g4_tcgen05_fence_before();
          } else {
            const int qtid = tid - 128;
#pragma unroll 4
            for (int i = qtid; i < 64 * 16; i += 128) {
              int r = i >> 4;
              int c8_rel = i & 15;
              int c8 = 48 + c8_rel;
              int tile = c8_rel >> 3;
              int c16 = c8_rel & 7;
              uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
              if (r < gcnt * 16) {
                const __nv_bfloat16* qp =
                    q_ptr +
                    ((static_cast<int64_t>(sub_t0 + (r >> 4)) * DSV41_HEADS + head_base +
                      (r & 15)) *
                     512) +
                    c8 * 8;
                uint4 b8 = ld_g_u4(reinterpret_cast<const uint4*>(qp));
#if DSV41_ROPE_Q
                out_v = q_bf16x8_to_fp16x8(b8, c8, s_cos[r >> 4], s_sin[r >> 4]);
#else
                out_v = q_bf16x8_to_fp16x8(b8, c8, nullptr, nullptr);
#endif
              }
              *reinterpret_cast<uint4*>(s_q_tail + tile * 8192 + sw128_off(r, c16)) = out_v;
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          }
        } else if (warp < 12) {
          const int dtid = tid - 256;  // 0..127 (4 warps)
          int32_t* ht_key = reinterpret_cast<int32_t*>(s_k0);
          uint16_t* ht_idx = reinterpret_cast<uint16_t*>(s_k0 + kHashCap * sizeof(int32_t));
          for (int g = 0; g < gcnt; ++g) {
            if (dtid < 16) s_miss[dtid] = 0u;
            g4_bar_sync_d128();
            const int32_t* lst = list_ptr + static_cast<int64_t>(sub_t0 + g) * DSV41_TOPK;
            const int32_t ng = s_nent[g];
            int32_t mg[4] = {-1, -1, -1, -1};
            uint32_t ms[4] = {0u, 0u, 0u, 0u};
            uint8_t mn = 0u;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              int off = it * 128 + dtid;
              if (off < ng) {
                int32_t grp = ld_g_i32(lst + off);
                if (grp >= 0) {
                  uint32_t slot = (static_cast<uint32_t>(grp) * 2654435761u) & kHashMask;
                  while (true) {
                    int32_t cur = ht_key[slot];
                    if (cur == grp) {
                      mg[it] = grp;
                      ms[it] = slot;
                      break;
                    }
                    if (cur == -1) {
                      int32_t prev = atomicCAS(&ht_key[slot], -1, grp);
                      if (prev == -1) {
                        mg[it] = grp;
                        ms[it] = slot;
                        mn |= static_cast<uint8_t>(1u << it);
                        atomicOr(&s_miss[off >> 5], 1u << (off & 31));
                        break;
                      }
                      if (prev == grp) {
                        mg[it] = grp;
                        ms[it] = slot;
                        break;
                      }
                    }
                    slot = (slot + 1u) & kHashMask;
                  }
                }
              }
            }
            g4_bar_sync_d128();
            if (dtid < 16) {
              int32_t cnt = __popc(s_miss[dtid]);
              int32_t inc = cnt;
#pragma unroll
              for (int d = 1; d < 16; d <<= 1) {
                int32_t up = __shfl_up_sync(0x0000FFFFu, inc, d, 16);
                if (dtid >= d) inc += up;
              }
              int32_t base = s_ucnt;
              s_miss_off[dtid] = base + (inc - cnt);
              if (dtid == 15) s_ucnt = base + inc;
            }
            g4_bar_sync_d128();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              int off = it * 128 + dtid;
              if (mn & (1u << it)) {
                int32_t dst =
                    s_miss_off[off >> 5] + __popc(s_miss[off >> 5] & ((1u << (off & 31)) - 1u));
                ht_idx[ms[it]] = static_cast<uint16_t>(dst);
                s_upack[dst] = (static_cast<uint32_t>(mg[it]) << 4) | (1u << g);
              }
            }
            g4_bar_sync_d128();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              if (mg[it] >= 0 && !(mn & (1u << it))) {
                atomicOr(&s_upack[ht_idx[ms[it]]], 1u << g);
              }
            }
            if (g + 1 < gcnt) g4_bar_sync_d128();
          }
          g4_bar_sync_d128();
        }
        __syncthreads();
      }
      mbars_ready = false;
#endif

      const int32_t u_wstart = pre_overlapped ? s_dmeta[8] : s_wstart[0];
      const int32_t u_wend = pre_overlapped ? s_dmeta[4 + gcnt - 1] : s_pos[gcnt - 1];
      const int32_t u_wlen = (u_wend >= u_wstart) ? (u_wend - u_wstart + 1) : 0;
      const int32_t win_blocks = (u_wlen + kBN - 1) / kBN;
#if DSV41_TOPK != 0
      const int32_t u_sparse = pre_overlapped ? s_dmeta[2] : s_ucnt;
      const int32_t sp_blocks = (u_sparse + kBN - 1) / kBN;
#else
      constexpr int32_t sp_blocks = 0;
#endif
      const int32_t total_blocks = win_blocks + sp_blocks;
      // Stride-interleave window and sparse blocks across split-K parts so all cluster CTAs share
      // MXFP8 window blocks evenly (eliminating part-0 vs part-1 barrier skew and giving every
      // part high-logit local keys on iteration 0 to minimize online Softmax O-rescales).
      const int32_t nb_my =
          (part < total_blocks) ? ((total_blocks - 1 - part) / DSV41_PARTS + 1) : 0;
      const bool has_work = (nb_my > 0);
      const int32_t win_base_pg = u_wstart / DSV41_PAGE;
#if DSV41_CLUSTER_REDUCE
      float c_m_ln2 = -1e30f;
      float c_l = 0.0f;
#endif

      if (warp >= 4 && warp < 12) {
        // 8 Producer warps (warps 4..11): rotated 4-row bank-conflict-free mapping
        // (`r = hw * 4 + ((k_tile + k) & 3)`) with coherent streaming `L1::evict_first.L2::256B`
        // KV loads. When `pre_overlapped`, immediately load Block 0 -> `s_k0` in parallel with
        // Warps 0..3 staging `Q` from `s_k1` -> `s_k2` -> TMEM & `s_q_tail`.
        if (pre_overlapped) {
          if (warp == 4 && lane < 4) {
            s_pos[lane] = s_dmeta[4 + lane];
            s_wstart[lane] = s_dmeta[8 + lane];
            int32_t pgi = win_base_pg + lane;
            s_win_pg[lane] = (pgi < pitch) ? ld_g_i32(req_table + pgi) : 0;
          }
          g4_bar_sync_p256();
        }
        const int ptid = tid - 128;
        const int pw = ptid >> 5;
        const int hw = ptid >> 4;
        const int hl = ptid & 15;
        const int k_tile = hl >> 1;
        const int k_c16 = (hl & 1) << 2;
        const int r_base = hw * 4;
        const int rot = k_tile & 3;
        int buf = 0;
        uint32_t emp_ph_mask = 0u;
#if DSV41_TOPK != 0
        bool ldone_waited = !pre_overlapped;
#endif
        bool qstaged_waited = !pre_overlapped;

        for (int32_t bi = 0; bi < nb_my; ++bi) {
          const int32_t block = part + bi * DSV41_PARTS;
#if DSV41_TOPK != 0
          const bool is_win = (block < win_blocks);
          if (is_win) {
#endif
            // Each half-warp (`hl < 4`) resolves its 4 window rows once via L1-cached `req_table`
            // and broadcasts `(vm, pg, off)` with `__shfl_sync` (zero CTA barrier, zero SMEM).
            uint8_t row_vm = 0u;
            int32_t row_pg = 0;
            int32_t row_off = 0;
            if (hl < 4) {
              const int32_t src = u_wstart + block * kBN + r_base + hl;
              if (src <= u_wend) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                  if (g < gcnt && src >= s_wstart[g] && src <= s_pos[g]) {
                    row_vm |= static_cast<uint8_t>(1u << g);
                  }
                }
                if (row_vm != 0u) {
                  const int32_t pgi = src / DSV41_PAGE;
                  const int32_t rel = pgi - win_base_pg;
                  const int32_t pg =
                      (static_cast<uint32_t>(rel) < 4u)
                          ? s_win_pg[rel]
                          : ((static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                                 ? ld_g_i32(req_table + pgi)
                                 : -1);
                  // A row in no page (`NO_PAGE`) is no key of any token of the group.
                  if (pg < 0) {
                    row_vm = 0u;
                  } else {
                    row_pg = pg;
                    row_off = src % DSV41_PAGE;
                  }
                }
              }
            }

            uint4 pa[4], pb[4];
            uint8_t sc[4];
            bool vv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int src_lane = (lane & 16) + ((rot + k) & 3);
              const uint32_t vm_k =
                  __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_vm), src_lane);
              const int32_t pg_k = __shfl_sync(0xFFFFFFFFu, row_pg, src_lane);
              const int32_t off_k = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
              vv[k] = (vm_k != 0u);
              pa[k] = make_uint4(0u, 0u, 0u, 0u);
              pb[k] = make_uint4(0u, 0u, 0u, 0u);
              sc[k] = 0;
              if (vv[k]) {
                const int64_t prow = static_cast<int64_t>(pg_k) * page_stride +
                                     static_cast<int64_t>(off_k) * width;
                const uint8_t* b =
                    reinterpret_cast<const uint8_t*>(win_plane_ptr + prow + window_off);
                pa[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32));
                pb[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32 + 16));
                sc[k] = ld_g_u8(b + 512 + hl);
              }
            }
            if (bi >= 1 && !qstaged_waited) {
              if (lane == 0) mbar_wait(mb_qstaged, 0u);
              __syncwarp();
              qstaged_waited = true;
            }
            if (bi >= 3) {
              if (lane == 0) {
                mbar_wait(
                    mb_kemp_base + static_cast<uint32_t>(buf) * 8u, (emp_ph_mask >> buf) & 1u);
              }
              __syncwarp();
              emp_ph_mask ^= (1u << buf);
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const uint32_t b =
                  __ballot_sync(0xFFFFFFFFu, (hl < 4) && ((row_vm & (1u << g)) != 0u));
              if (lane == 0) {
                reinterpret_cast<uint8_t*>(&s_gmask[buf][g])[pw] =
                    static_cast<uint8_t>((b & 0xFu) | ((b >> 12) & 0xF0u));
              }
            }
            uint8_t* dst_tile = smem_raw + (static_cast<uint32_t>(buf) << 16) + k_tile * 8192;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int row = r_base + ((rot + k) & 3);
              if (!vv[k]) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + s)) = z;
                }
              } else {
                __half2 sh = __half2half2(e8m0_to_h(sc[k]));
                uint4 pks[2] = {pa[k], pb[k]};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                  uint32_t w[4] = {pks[sub].x, pks[sub].y, pks[sub].z, pks[sub].w};
                  __half2 o2[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    o2[2 * j] =
                        __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 65535u)), sh);
                    o2[2 * j + 1] =
                        __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
                  }
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2)) =
                      *reinterpret_cast<const uint4*>(&o2[0]);
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2 + 1)) =
                      *reinterpret_cast<const uint4*>(&o2[4]);
                }
              }
            }
#if DSV41_TOPK != 0
          } else {
            if (!ldone_waited) {
              if (lane == 0) mbar_wait(mb_ldone, 0u);
              __syncwarp();
              ldone_waited = true;
            }
            const int32_t uo_base = (block - win_blocks) * kBN;
            // Each half-warp (`hl < 4`) resolves its 4 sparse rows once via L1-cached `req_table`
            // and broadcasts `(vm, pg, off)` with `__shfl_sync` (zero CTA barrier, zero SMEM).
            uint8_t row_vm = 0u;
            int32_t row_pg = 0;
            int32_t row_off = 0;
            if (hl < 4) {
              const int32_t uo = uo_base + r_base + hl;
              const uint32_t up = (uo < u_sparse) ? s_upack[uo] : 0u;
              row_vm = static_cast<uint8_t>(up & 15u);
              if (row_vm != 0u) {
                const int32_t grp = static_cast<int32_t>(up >> 4);
                const int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
                const int32_t pgi = src / DSV41_PAGE;
                const int32_t pg = (static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                                       ? ld_g_i32(req_table + pgi)
                                       : -1;
                if (pg < 0) {
                  row_vm = 0u;
                } else {
                  row_pg = pg;
                  row_off = src % DSV41_PAGE;
                }
              }
            }

            uint4 pk[4];
            uint16_t sc[4];
            bool vv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int src_lane = (lane & 16) + ((rot + k) & 3);
              const uint32_t vm_k =
                  __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_vm), src_lane);
              const int32_t pg_k = __shfl_sync(0xFFFFFFFFu, row_pg, src_lane);
              const int32_t off_k = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
              pk[k] = make_uint4(0u, 0u, 0u, 0u);
              sc[k] = 0;
              vv[k] = (vm_k != 0u);
              if (vv[k]) {
                const int64_t prow = static_cast<int64_t>(pg_k) * page_stride +
                                     static_cast<int64_t>(off_k) * width;
                const uint8_t* b =
                    reinterpret_cast<const uint8_t*>(src_plane_ptr + prow + entry_off);
                pk[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 16));
                sc[k] = ld_g_u16(reinterpret_cast<const uint16_t*>(b + 256 + hl * 2));
              }
            }
            if (bi >= 1 && !qstaged_waited) {
              if (lane == 0) mbar_wait(mb_qstaged, 0u);
              __syncwarp();
              qstaged_waited = true;
            }
            if (bi >= 3) {
              if (lane == 0) {
                mbar_wait(
                    mb_kemp_base + static_cast<uint32_t>(buf) * 8u, (emp_ph_mask >> buf) & 1u);
              }
              __syncwarp();
              emp_ph_mask ^= (1u << buf);
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const uint32_t b =
                  __ballot_sync(0xFFFFFFFFu, (hl < 4) && ((row_vm & (1u << g)) != 0u));
              if (lane == 0) {
                reinterpret_cast<uint8_t*>(&s_gmask[buf][g])[pw] =
                    static_cast<uint8_t>((b & 0xFu) | ((b >> 12) & 0xF0u));
              }
            }
            uint8_t* dst_tile = smem_raw + (static_cast<uint32_t>(buf) << 16) + k_tile * 8192;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int row = r_base + ((rot + k) & 3);
              if (!vv[k]) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + s)) = z;
                }
              } else {
                __half2 s01 = dequant_e4m3x2_h2(sc[k]);
                __half2 sc_h[2] = {__low2half2(s01), __high2half2(s01)};
                uint32_t ws[4] = {pk[k].x, pk[k].y, pk[k].z, pk[k].w};
#pragma unroll
                for (int pr = 0; pr < 2; ++pr) {
                  __half2 sh = sc_h[pr];
                  __half2 o2[8];
#pragma unroll
                  for (int j = 0; j < 2; ++j) {
                    uint32_t ww = ws[pr * 2 + j];
                    o2[4 * j + 0] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh);
                    o2[4 * j + 1] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh);
                    o2[4 * j + 2] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh);
                    o2[4 * j + 3] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh);
                  }
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + pr * 2)) =
                      *reinterpret_cast<const uint4*>(&o2[0]);
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + pr * 2 + 1)) =
                      *reinterpret_cast<const uint4*>(&o2[4]);
                }
              }
            }
          }
#endif
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_kfull_base + static_cast<uint32_t>(buf) * 8u);
          }
          buf = (buf == 2) ? 0 : (buf + 1);
        }
#if DSV41_TOPK != 0
        if (!ldone_waited) {
          if (lane == 0) mbar_wait(mb_ldone, 0u);
          __syncwarp();
        }
#endif
      } else if (warp == 12) {
        // Dedicated MMA Warp (warp 12): asynchronously issues `QK(bi+1)` and `PV_W(bi)` onto
        // Blackwell `tcgen05` while Consumer warps 0..3 run `LDTM S`, `Softmax`, and `O_rescale`
        // without serializing `warp 0` behind 40 `tcgen05.mma` issue cycles per block.
        if (has_work) {
          int buf = 0;
          uint32_t kf_ph_mask = 0u;
          uint32_t semp_ph = 0u;
          uint32_t pfull_ph = 0u;

          if (lane == 0) {
            if (pre_overlapped) mbar_wait(mb_qstaged, 0u);
            mbar_wait(mb_kfull_base + 0u, 0u);
          }
          __syncwarp();
          kf_ph_mask ^= 1u;
          if (elect_one()) {
            g4_issue_qk(tmem, smem_raw, s_q_tail, IDESC_QK, mb_qkdone);
          }

          for (int32_t bi = 0; bi < nb_my; ++bi) {
            const int next_buf = (buf == 2) ? 0 : (buf + 1);
            uint8_t* cur_sk = smem_raw + (static_cast<uint32_t>(buf) << 16);
            bool qk_next_issued = false;

            if (bi + 1 < nb_my) {
              if (lane == 0) mbar_wait(mb_semp, semp_ph);
              __syncwarp();
              semp_ph ^= 1u;
              uint32_t ready = 0u;
              if (lane == 0) {
                uint32_t fb = mb_kfull_base + static_cast<uint32_t>(next_buf) * 8u;
                uint32_t fph = (kf_ph_mask >> next_buf) & 1u;
                asm volatile(
                    "{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; "
                    "selp.b32 %0, 1, 0, q; }"
                    : "=r"(ready)
                    : "r"(fb), "r"(fph)
                    : "memory");
              }
              ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
              if (ready != 0u) {
                kf_ph_mask ^= (1u << next_buf);
                if (elect_one()) {
                  g4_issue_qk(
                      tmem, smem_raw + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
                      mb_qkdone);
                }
                qk_next_issued = true;
              }
            }

            if (lane == 0) mbar_wait(mb_pfull, pfull_ph);
            __syncwarp();
            pfull_ph ^= 1u;
            if (elect_one()) {
              g4_tcgen05_fence_after();
              uint64_t dp = make_desc_sw128(smem_u32(s_p));
              int acc_o = (bi > 0) ? 1 : 0;
              uint64_t dv0 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 0 * 8192));
              uint64_t dv1 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 4 * 8192));
              uint32_t col0 = tmem + 0u;
              uint32_t col1 = col0 + (16u << 16);
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                int af = (k > 0) ? 1 : acc_o;
                tcgen05_mma_f16(col0, dp + k * 2, dv0 + k * 128, IDESC_PV_W, af);
                tcgen05_mma_f16(col1, dp + k * 2, dv1 + k * 128, IDESC_PV_W, af);
              }
              tcgen05_commit(mb_kemp_base + static_cast<uint32_t>(buf) * 8u);
              tcgen05_commit(mb_pvdone);
            }

            if (bi + 1 < nb_my && !qk_next_issued) {
              if (lane == 0) {
                mbar_wait(
                    mb_kfull_base + static_cast<uint32_t>(next_buf) * 8u,
                    (kf_ph_mask >> next_buf) & 1u);
              }
              __syncwarp();
              kf_ph_mask ^= (1u << next_buf);
              if (elect_one()) {
                g4_issue_qk(
                    tmem, smem_raw + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
                    mb_qkdone);
              }
            }
            buf = next_buf;
          }

          if (elect_one()) {
            int32_t drain = min(nb_my, 3);
            for (int32_t d = 0; d < drain; ++d) {
              int32_t b_idx = nb_my - 1 - d;
              uint32_t mb = mb_kemp_base + static_cast<uint32_t>(b_idx % 3) * 8u;
              uint32_t ph = static_cast<uint32_t>((b_idx / 3) & 1);
              mbar_wait(mb, ph);
            }
          }
        }
      } else {
        // 4 Consumer warps (warps 0..3): when `pre_overlapped`, compute `dsv41_sincosf` + bank-free
        // `g4_stage_q_4w` (`s_k1 -> s_k2 -> TMEM`, signaling `mb_qstaged`) concurrently with
        // Producer Block 0, then run `LDTM S` + `Softmax` + `O_rescale` pipelined against Warp 12.
        if (pre_overlapped) {
#if (DSV41_FUSE_QUANT && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE)) || DSV41_ROPE_Q
          if (warp < gcnt) {
            float pos_f = static_cast<float>(max(0, s_dmeta[4 + warp]));
            float s, c;
            dsv41_sincosf(pos_f * freq_reg, &s, &c);
            s_cos[warp][lane] = c;
            s_sin[warp][lane] = -s;
          }
#endif
          if (lane == 0) mbar_wait(mb_qdone, 0u);
          bar_sync_c();
          g4_stage_q_4w(s_k1, s_k2, s_q_tail, tmem, tid, warp, lane, gcnt, s_cos, s_sin);
          if (lane == 0) mbar_arrive(mb_qstaged);
        }
        const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
        const int h = lane & 15;
        const int half = lane >> 4;
        const int gh = warp * 16 + h;
        float my_m = -1e30f;
        float my_l = 0.0f;
        int buf = 0;
        uint32_t qk_ph = 0u;
        uint32_t pv_ph = 0u;

        for (int32_t bi = 0; bi < nb_my; ++bi) {
          const int next_buf = (buf == 2) ? 0 : (buf + 1);

          // 1. Drain `S(bi)` (`cols 448..511`) concurrently with `PV_W(bi-1)` on `O` (`0..255`),
          //    then signal `mb_semp` so Warp 12 launches `QK(bi+1)` during `Softmax(bi)`.
          if (lane == 0) mbar_wait(mb_qkdone, qk_ph);
          __syncwarp();
          qk_ph ^= 1u;
          g4_tcgen05_fence_after();

          uint32_t s_my[32];
          {
            uint32_t s_hi[32];
            tcgen05_ld_x32(s_my, tmem + 448u + warp_row);
            tcgen05_ld_x32(s_hi, tmem + 480u + warp_row);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            g4_tcgen05_fence_before();
            if (bi + 1 < nb_my && lane == 0) {
              mbar_arrive(mb_semp);
            }
#pragma unroll
            for (int n = 0; n < 32; ++n) {
              uint32_t xfer = __shfl_xor_sync(0xFFFFFFFFu, s_hi[n], 16);
              if (half == 1) s_my[n] = xfer;
            }
          }

          // 2. Softmax(bi) in registers — 4-way parallel `fmaxf`/`psum` trees + branchless `-inf`
          //    masking (`ex2.approx.ftz.f32(-inf) == 0.0f`), packing `P` FP16x2 in-place into
          //    `s_my[0..15]` without touching `s_p` while `PV_W(bi-1)` reads `s_p` race-free.
          uint32_t gm32 = reinterpret_cast<const uint32_t*>(&s_gmask[buf][warp])[half];
          float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
          if (__all_sync(0xFFFFFFFFu, gm32 == 0xFFFFFFFFu)) {
#pragma unroll
            for (int n = 0; n < 32; n += 4) {
              m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
              m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
              m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
              m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
            }
          } else {
#pragma unroll
            for (int n = 0; n < 32; n += 4) {
              if (!(gm32 & (1u << (n + 0)))) s_my[n + 0] = 0xFF800000u;
              if (!(gm32 & (1u << (n + 1)))) s_my[n + 1] = 0xFF800000u;
              if (!(gm32 & (1u << (n + 2)))) s_my[n + 2] = 0xFF800000u;
              if (!(gm32 & (1u << (n + 3)))) s_my[n + 3] = 0xFF800000u;
              m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
              m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
              m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
              m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
            }
          }
          float mx_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
          mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xFFFFFFFFu, mx_raw, 16));
          float mx = (mx_raw > -1e37f) ? (mx_raw * scale_log2) : -1e38f;
          float m_new = fmaxf(my_m, mx);
          float neg_m_new = -m_new;
          float my_al =
              (bi == 0) ? 0.0f : ((m_new == my_m) ? 1.0f : g4_fast_exp2(my_m + neg_m_new));
          const bool do_res = __any_sync(0xFFFFFFFFu, (bi > 0 && my_al != 1.0f));
          const uint64_t al2 = (static_cast<uint64_t>(__float_as_uint(my_al)) << 32) |
                               static_cast<uint64_t>(__float_as_uint(my_al));
          const uint64_t sc2 = (static_cast<uint64_t>(__float_as_uint(scale_log2)) << 32) |
                               static_cast<uint64_t>(__float_as_uint(scale_log2));
          const uint64_t nm2 = (static_cast<uint64_t>(__float_as_uint(neg_m_new)) << 32) |
                               static_cast<uint64_t>(__float_as_uint(neg_m_new));

          float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f, ps3 = 0.0f;
#pragma unroll
          for (int c16 = 0; c16 < 4; ++c16) {
            __half2 p2[4];
            const int b0 = c16 * 8;
            uint64_t s2_0 = (static_cast<uint64_t>(s_my[b0 + 1]) << 32) | s_my[b0 + 0];
            uint64_t s2_1 = (static_cast<uint64_t>(s_my[b0 + 3]) << 32) | s_my[b0 + 2];
            uint64_t s2_2 = (static_cast<uint64_t>(s_my[b0 + 5]) << 32) | s_my[b0 + 4];
            uint64_t s2_3 = (static_cast<uint64_t>(s_my[b0 + 7]) << 32) | s_my[b0 + 6];
            asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_0) : "l"(sc2), "l"(nm2));
            asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_1) : "l"(sc2), "l"(nm2));
            asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_2) : "l"(sc2), "l"(nm2));
            asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_3) : "l"(sc2), "l"(nm2));
            float q0 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0)));
            float q1 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0 >> 32)));
            float q2 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1)));
            float q3 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1 >> 32)));
            float q4 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2)));
            float q5 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2 >> 32)));
            float q6 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3)));
            float q7 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3 >> 32)));
            p2[0] = __floats2half2_rn(q0, q1);
            p2[1] = __floats2half2_rn(q2, q3);
            p2[2] = __floats2half2_rn(q4, q5);
            p2[3] = __floats2half2_rn(q6, q7);
            ps0 += q0 + q1;
            ps1 += q2 + q3;
            ps2 += q4 + q5;
            ps3 += q6 + q7;
            const uint32_t* p2u = reinterpret_cast<const uint32_t*>(p2);
            s_my[c16 * 4 + 0] = p2u[0];
            s_my[c16 * 4 + 1] = p2u[1];
            s_my[c16 * 4 + 2] = p2u[2];
            s_my[c16 * 4 + 3] = p2u[3];
          }
          float psum = (ps0 + ps1) + (ps2 + ps3);
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 16);
          my_m = m_new;
          my_l = fmaf(my_l, my_al, psum);

          // 3. Wait `PV_W(bi-1)` before writing `s_p` and rescaling `O` (`cols 0..255`).
          if (bi > 0) {
            if (lane == 0) mbar_wait(mb_pvdone, pv_ph);
            __syncwarp();
            pv_ph ^= 1u;
            g4_tcgen05_fence_after();
          }

          // 4. Flush packed `P` (`s_my[0..15]`) -> `s_p`, ending `s_my` live range before `O_rescale`.
          const int c16_base = half * 4;
#pragma unroll
          for (int c16 = 0; c16 < 4; ++c16) {
            *reinterpret_cast<uint4*>(s_p + sw128_off(gh, c16_base + c16)) = make_uint4(
                s_my[c16 * 4 + 0], s_my[c16 * 4 + 1], s_my[c16 * 4 + 2], s_my[c16 * 4 + 3]);
          }

          // 5. Double-buffered TMEM `O_rescale` (`O` cols 0..255), concurrent with `QK(bi+1)`.
          if (do_res) {
            uint32_t rv0[32], rv1[32];
            tcgen05_ld_x32(rv0, tmem + 0u + warp_row);
#pragma unroll 1
            for (int c = 0; c < 256; c += 64) {
              const uint32_t col0 = tmem + 0u + static_cast<uint32_t>(c) + warp_row;
              const uint32_t col1 = col0 + 32u;
              tcgen05_ld_x32(rv1, col1);
              asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
              for (int j = 0; j < 32; j += 2) {
                uint64_t pair = (static_cast<uint64_t>(rv0[j + 1]) << 32) | rv0[j];
                asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
                rv0[j] = static_cast<uint32_t>(pair);
                rv0[j + 1] = static_cast<uint32_t>(pair >> 32);
              }
              tcgen05_st_x32(rv0, col0);
              if (c + 64 < 256) {
                tcgen05_ld_x32(rv0, col0 + 64u);
              }
#pragma unroll
              for (int j = 0; j < 32; j += 2) {
                uint64_t pair = (static_cast<uint64_t>(rv1[j + 1]) << 32) | rv1[j];
                asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
                rv1[j] = static_cast<uint32_t>(pair);
                rv1[j + 1] = static_cast<uint32_t>(pair >> 32);
              }
              tcgen05_st_x32(rv1, col1);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;");
          }
          g4_tcgen05_fence_before();

          // 6. Release `s_p` and `O` to Warp 12 for `PV_W(bi)`.
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_pfull);
          }

          buf = next_buf;
        }

        if (has_work) {
          if (lane == 0) mbar_wait(mb_pvdone, pv_ph);
          __syncwarp();
          g4_tcgen05_fence_after();
        }

#if DSV41_CLUSTER_REDUCE
        c_m_ln2 = (has_work && my_l > 0.0f) ? (my_m * kLn2) : -1e30f;
        c_l = has_work ? my_l : 0.0f;
#elif DSV41_PARTS == 1 && DSV41_FUSE_QUANT
        // Direct-in-register epilogue: each consumer thread already owns all 32 channels of one
        // MXFP8 quant block per `tcgen05_ld_x32`, eliminating any SMEM epilogue round-trip.
        if (warp < gcnt) {
          const float inv_l = (has_work && my_l > 0.0f)
                                  ? (1.0f / (my_l + __expf(sink_pre - my_m * kLn2)))
                                  : 0.0f;
          const int64_t head_g =
              static_cast<int64_t>(sub_t0 + warp) * DSV41_HEADS + head_base + h;
          const int sc_base = half * 8;
#pragma unroll 1
          for (int cg = 0; cg < 8; ++cg) {
            uint32_t rv[32];
            if (has_work) {
              tcgen05_ld_x32(rv, tmem + 0u + static_cast<uint32_t>(cg * 32) + warp_row);
              asm volatile("tcgen05.wait::ld.sync.aligned;");
            }
            const int sc_idx = sc_base + cg;
            float fv[32];
            float amax = 1e-4f;
            if (sc_idx >= 14) {
              const int pb = (sc_idx - 14) * 16;
#pragma unroll
              for (int p = 0; p < 16; ++p) {
                float x0 = has_work ? (__uint_as_float(rv[2 * p + 0]) * inv_l) : 0.0f;
                float x1 = has_work ? (__uint_as_float(rv[2 * p + 1]) * inv_l) : 0.0f;
                __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
                float2 f = __bfloat1622float2(b2);
                float c = s_cos[warp][pb + p];
                float neg_s = s_sin[warp][pb + p];
                __nv_bfloat162 r2 =
                    __floats2bfloat162_rn(f.x * c - f.y * neg_s, f.x * neg_s + f.y * c);
                float2 rf = __bfloat1622float2(r2);
                fv[2 * p + 0] = rf.x;
                fv[2 * p + 1] = rf.y;
                amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
              }
            } else {
#pragma unroll
              for (int p = 0; p < 16; ++p) {
                float x0 = has_work ? (__uint_as_float(rv[2 * p + 0]) * inv_l) : 0.0f;
                float x1 = has_work ? (__uint_as_float(rv[2 * p + 1]) * inv_l) : 0.0f;
                __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
                float2 f = __bfloat1622float2(b2);
                fv[2 * p + 0] = f.x;
                fv[2 * p + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
              }
            }
            const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
            const float inv = dsv41_inv_e8m0(ec);
            uint16_t pk[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) {
              pk[p] = dsv41_pack_e4m3x2(fv[2 * p + 0] * inv, fv[2 * p + 1] * inv);
            }
            uint4* oc4 = reinterpret_cast<uint4*>(out_codes_ptr + head_g * 512 + sc_idx * 32);
            oc4[0] = *reinterpret_cast<const uint4*>(&pk[0]);
            oc4[1] = *reinterpret_cast<const uint4*>(&pk[8]);
            out_scales_ptr[head_g * 16 + sc_idx] = ec;
          }
          if (has_work) g4_tcgen05_fence_before();
        }
#elif DSV41_PARTS == 1
        __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k0);
        if (warp < gcnt) {
          const float inv_l = (has_work && my_l > 0.0f)
                                  ? (1.0f / (my_l + __expf(sink_pre - my_m * kLn2)))
                                  : 0.0f;
#pragma unroll 1
          for (int cg = 0; cg < 8; ++cg) {
            uint32_t rv[32];
            if (has_work) {
              tcgen05_ld_x32(rv, tmem + 0u + static_cast<uint32_t>(cg * 32) + warp_row);
              asm volatile("tcgen05.wait::ld.sync.aligned;");
            }
            __nv_bfloat162 b2[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) {
              float x0 = has_work ? (__uint_as_float(rv[2 * p + 0]) * inv_l) : 0.0f;
              float x1 = has_work ? (__uint_as_float(rv[2 * p + 1]) * inv_l) : 0.0f;
              b2[p] = __floats2bfloat162_rn(x0, x1);
            }
            uint4* dst4 = reinterpret_cast<uint4*>(&s_epi[gh][half * 256 + cg * 32]);
            dst4[0] = *reinterpret_cast<const uint4*>(&b2[0]);
            dst4[1] = *reinterpret_cast<const uint4*>(&b2[4]);
            dst4[2] = *reinterpret_cast<const uint4*>(&b2[8]);
            dst4[3] = *reinterpret_cast<const uint4*>(&b2[12]);
          }
          if (has_work) g4_tcgen05_fence_before();
        }
#else
        // Split-K (`PARTS > 1`) epilogue: bank-conflict-free XOR-swizzled `float4` staging in
        // `s_k0..s_k1` (128 KB), followed by 100%-coalesced 12-warp `STG.E.128` (`512 B` / warp
        // full cache-line bursts into 16B-aligned `kPartialStride = 516`, zero LSU store replay).
        float4 (*s_epi_f4)[128] = reinterpret_cast<float4 (*)[128]>(s_k0);
        if (warp < gcnt) {
          if (has_work) {
            const int sw = gh & 7;
#pragma unroll 1
            for (int cg = 0; cg < 8; ++cg) {
              uint32_t rv[32];
              tcgen05_ld_x32(rv, tmem + 0u + static_cast<uint32_t>(cg * 32) + warp_row);
              asm volatile("tcgen05.wait::ld.sync.aligned;");
              const int col4_base = half * 64 + cg * 8;
#pragma unroll
              for (int q4 = 0; q4 < 8; ++q4) {
                s_epi_f4[gh][(col4_base + q4) ^ sw] = make_float4(
                    __uint_as_float(rv[4 * q4 + 0]), __uint_as_float(rv[4 * q4 + 1]),
                    __uint_as_float(rv[4 * q4 + 2]), __uint_as_float(rv[4 * q4 + 3]));
              }
            }
            g4_tcgen05_fence_before();
          }
          if (lane < 16) {
            float* p_dst =
                partial_ptr +
                ((static_cast<int64_t>(sub_t0 + warp) * DSV41_HEADS + head_base + h) * DSV41_PARTS +
                 part) *
                    kPartialStride;
            *reinterpret_cast<float2*>(p_dst + DSV41_DIM) =
                make_float2((has_work && my_l > 0.0f) ? (my_m * kLn2) : -1e30f,
                            has_work ? my_l : 0.0f);
          }
        }
#endif
      }

#if DSV41_CLUSTER_REDUCE
      // Zero-HBM `PARTS`-CTA Cluster DSMEM Split-K Reduction (`PARTS in {2, 4, 8}`, `FUSE_QUANT == 1`):
      //   - `PARTS == 2`: exact FP32 `s_recv[2][64][64]` (`s_k0..s_k1`, 128 KiB) + `s_send[1][64][64]`
      //     (`s_k2`, 64 KiB) via 1 hardware TMA bulk DSMEM copy (`0` spills, bit-exact FP32 merge).
      //   - `PARTS in {4, 8}`: normalized FP16 (`O_p / l_p`) `s_recv[PARTS][64][kU4PerPart]` (`s_k0`,
      //     64 KiB) + `s_send[PARTS-1][64][kU4PerPart]` (`s_k2`, `48/56 KiB <= 64 KiB`), fitting ALL
      //     peers in hardware TMA bulk DSMEM (`0` `STAS.128` loops, single post-drain cluster sync).
      //   - Pipelined `rv0`/`rv1` TMEM O drain overlaps TMEM reads with `STS.128`, while Warp 12
      //     invalidates dead main-loop mbarriers concurrently.
      {
        constexpr int kChPerPart = DSV41_DIM / DSV41_PARTS;
        constexpr int kCgPerPart = kChPerPart / 32;
        constexpr int kCh16PerPart = kChPerPart / 16;
        constexpr int kCh16Shift = (DSV41_PARTS == 2) ? 4 : ((DSV41_PARTS == 4) ? 3 : 2);
        constexpr int kRopeStartC16 = kCh16PerPart - 4;
        constexpr bool kUseFp16Dsmem = (DSV41_PARTS > 2);
        float2 (*s_ml)[64] = reinterpret_cast<float2 (*)[64]>(s_p);

        if (tid == 0) {
          uint32_t active_peers = 0u;
#pragma unroll
          for (int sp = 0; sp < DSV41_PARTS; ++sp) {
            if (sp != part && sp < total_blocks) {
              active_peers += 1u;
            }
          }
          const uint32_t elem_bytes = kUseFp16Dsmem ? 2u : 4u;
          const uint32_t exp_tx = static_cast<uint32_t>(gcnt) *
                                  (static_cast<uint32_t>((DSV41_PARTS - 1) * 128) +
                                   active_peers * static_cast<uint32_t>(16 * kChPerPart) * elem_bytes);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                       :
                       : "r"(mb_dsmem), "r"(exp_tx)
                       : "memory");
        }
        // Guarantee all warps (Producer + MMA + Consumer) have finished reading `s_k0..s_k2`/`s_p`
        // before overwriting them with reduction staging.
        __syncthreads();

        // Warp 12 invalidates dead main-loop mbarriers concurrently with Warps 0..3 TMEM O drain.
        if (tid == 384) {
          mbar_inval(mb_kfull_base + 0u);
          mbar_inval(mb_kfull_base + 8u);
          mbar_inval(mb_kfull_base + 16u);
          mbar_inval(mb_kemp_base + 0u);
          mbar_inval(mb_kemp_base + 8u);
          mbar_inval(mb_kemp_base + 16u);
          mbar_inval(mb_qkdone);
          mbar_inval(mb_pvdone);
          mbar_inval(mb_qdone);
#if DSV41_TOPK != 0
          mbar_inval(mb_ldone);
#endif
          mbar_inval(mb_semp);
          mbar_inval(mb_pfull);
          mbar_inval(mb_qstaged);
        }

        if constexpr (kUseFp16Dsmem) {
          constexpr int kU4PerPart = kChPerPart / 8;
          uint4 (*s_recv)[64][kU4PerPart] = reinterpret_cast<uint4 (*)[64][kU4PerPart]>(s_k0);
          uint4 (*s_send)[64][kU4PerPart] = reinterpret_cast<uint4 (*)[64][kU4PerPart]>(s_k2);

          if (warp < 4 && warp < gcnt) {
            const int h = lane & 15;
            const int half = lane >> 4;
            const int gh = warp * 16 + h;
            const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
            if (lane < 16) {
              s_ml[part][gh] = make_float2(c_m_ln2, c_l);
            }
            if (has_work) {
              const float inv_l = (c_l > 0.0f) ? (1.0f / c_l) : 0.0f;
              auto store_cg_fp16 = [&](const uint32_t (&rv)[32], int cg_idx) {
                const int blk32 = half * 8 + cg_idx;
                const int dp = blk32 / kCgPerPart;
                const int loc_u4_base = (blk32 - dp * kCgPerPart) * 4;
                uint4 packed[4];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                  __half2 h0 = __floats2half2_rn(
                      __uint_as_float(rv[8 * q4 + 0]) * inv_l,
                      __uint_as_float(rv[8 * q4 + 1]) * inv_l);
                  __half2 h1 = __floats2half2_rn(
                      __uint_as_float(rv[8 * q4 + 2]) * inv_l,
                      __uint_as_float(rv[8 * q4 + 3]) * inv_l);
                  __half2 h2 = __floats2half2_rn(
                      __uint_as_float(rv[8 * q4 + 4]) * inv_l,
                      __uint_as_float(rv[8 * q4 + 5]) * inv_l);
                  __half2 h3 = __floats2half2_rn(
                      __uint_as_float(rv[8 * q4 + 6]) * inv_l,
                      __uint_as_float(rv[8 * q4 + 7]) * inv_l);
                  packed[q4] = make_uint4(
                      half2_to_u32(h0), half2_to_u32(h1), half2_to_u32(h2), half2_to_u32(h3));
                }
                if (dp == part) {
#pragma unroll
                  for (int q4 = 0; q4 < 4; ++q4) {
                    s_recv[part][gh][dsv41_sw_f4(gh, loc_u4_base + q4)] = packed[q4];
                  }
                } else {
                  const int sidx = (dp < part) ? dp : (dp - 1);
#pragma unroll
                  for (int q4 = 0; q4 < 4; ++q4) {
                    s_send[sidx][gh][dsv41_sw_f4(gh, loc_u4_base + q4)] = packed[q4];
                  }
                }
              };
              g4_tcgen05_fence_after();
#pragma unroll 1
              for (int cg = 0; cg < 8; ++cg) {
                uint32_t rv[32];
                tcgen05_ld_x32(rv, tmem + static_cast<uint32_t>(cg * 32) + warp_row);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                store_cg_fp16(rv, cg);
              }
              g4_tcgen05_fence_before();
            }
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncthreads();
          dsv41_cluster_sync_relaxed();

          if (tid == 0) {
            const uint32_t ml_bytes = static_cast<uint32_t>(gcnt) * 128u;
            const uint32_t o_bytes =
                static_cast<uint32_t>(gcnt) * static_cast<uint32_t>(16 * kChPerPart * 2);
#pragma unroll
            for (int dp = 0; dp < DSV41_PARTS; ++dp) {
              if (dp != part) {
                uint32_t dst_ml, rem_mb;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                             : "=r"(dst_ml)
                             : "r"(smem_u32(&s_ml[part][0])), "r"(dp));
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                             : "=r"(rem_mb)
                             : "r"(mb_dsmem), "r"(dp));
                asm volatile(
                    "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                    "[%0], [%1], %2, [%3];"
                    :
                    : "r"(dst_ml), "r"(smem_u32(&s_ml[part][0])), "r"(ml_bytes), "r"(rem_mb)
                    : "memory");
                if (has_work) {
                  const int sidx = (dp < part) ? dp : (dp - 1);
                  uint32_t dst_o;
                  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                               : "=r"(dst_o)
                               : "r"(smem_u32(&s_recv[part][0][0])), "r"(dp));
                  asm volatile(
                      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                      "[%0], [%1], %2, [%3];"
                      :
                      : "r"(dst_o), "r"(smem_u32(&s_send[sidx][0][0])), "r"(o_bytes), "r"(rem_mb)
                      : "memory");
                }
              }
            }
            mbar_wait(mb_dsmem, 0u);
          }
          __syncthreads();

          // Precompute normalized per-part weights once per `(g, h)` in dead `s_p + 4096`
          // to eliminate `kCh16PerPart`x redundant `expf`/`1/denom` SFU stalls and keep
          // `ml[]`/`mp[]`/`w[]` off the epilogue register budget (`0 B` spills at `PARTS=4`).
          float (*s_w)[64] = reinterpret_cast<float (*)[64]>(s_p + 4096);
          if (tid < gcnt * 16) {
            const int gh = tid;
            const float sink = s_sink[gh & 15];
            float mx = sink;
            float2 ml_loc[DSV41_PARTS];
            float mp_loc[DSV41_PARTS];
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              ml_loc[p] = s_ml[p][gh];
              mp_loc[p] = (ml_loc[p].y > 0.0f) ? ml_loc[p].x : -1e30f;
              mx = fmaxf(mx, mp_loc[p]);
            }
            float w_loc[DSV41_PARTS];
            float denom = __expf(sink - mx);
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              w_loc[p] = (ml_loc[p].y > 0.0f) ? (ml_loc[p].y * __expf(mp_loc[p] - mx)) : 0.0f;
              denom += w_loc[p];
            }
            const float inv = 1.0f / denom;
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              s_w[p][gh] = w_loc[p] * inv;
            }
          }
          __syncthreads();

          const int total_chunks = gcnt * 16 * kCh16PerPart;
          const int ch_off = part * kChPerPart;
          const int sc_off = part * (kChPerPart / 32);
          if (warp < 12) for (int idx = tid; idx < total_chunks; idx += 384) {
            const int gh = idx >> kCh16Shift;
            const int c16 = idx & (kCh16PerPart - 1);
            const int g = gh >> 4;
            const int h = gh & 15;
            float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int u4_base = c16 * 2;
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              const float wp = s_w[p][gh];
              if (wp != 0.0f) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                  const uint4 v = s_recv[p][gh][dsv41_sw_f4(gh, u4_base + q)];
                  const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    __half2 hh;
                    asm("mov.b32 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&hh)) : "r"(u[j]));
                    float2 fv = __half22float2(hh);
                    a[q * 8 + j * 2 + 0] = fmaf(fv.x, wp, a[q * 8 + j * 2 + 0]);
                    a[q * 8 + j * 2 + 1] = fmaf(fv.y, wp, a[q * 8 + j * 2 + 1]);
                  }
                }
              }
            }
            float2 f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j], a[2 * j + 1]));
            }
            if (part == (DSV41_PARTS - 1) && c16 >= kRopeStartC16) {
              const int pb = (c16 - kRopeStartC16) * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const float c = s_cos[g][pb + j];
                const float ns = s_sin[g][pb + j];
                f[j] = __bfloat1622float2(
                    __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
              }
            }
            float amax = 1e-4f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
            const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
            const float inv_sc = dsv41_inv_e8m0(ec);
            uint32_t pk[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              pk[q] =
                  static_cast<uint32_t>(
                      dsv41_pack_e4m3x2(f[2 * q].x * inv_sc, f[2 * q].y * inv_sc)) |
                  (static_cast<uint32_t>(
                       dsv41_pack_e4m3x2(f[2 * q + 1].x * inv_sc, f[2 * q + 1].y * inv_sc))
                   << 16);
            }
            const int64_t head_g =
                static_cast<int64_t>(sub_t0 + g) * DSV41_HEADS + head_base + h;
            *reinterpret_cast<uint4*>(out_codes_ptr + head_g * 512 + ch_off + c16 * 16) =
                make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if ((c16 & 1) == 0) {
              out_scales_ptr[head_g * 16 + sc_off + (c16 >> 1)] = ec;
            }
          }
        } else {
          // Exact FP32 TMA DSMEM (`PARTS == 2`)
          constexpr int kF4PerPart = kChPerPart / 4;
          float4 (*s_recv)[64][kF4PerPart] = reinterpret_cast<float4 (*)[64][kF4PerPart]>(s_k0);
          float4 (*s_send)[64][kF4PerPart] = reinterpret_cast<float4 (*)[64][kF4PerPart]>(s_k2);

          if (warp < 4 && warp < gcnt) {
            const int h = lane & 15;
            const int half = lane >> 4;
            const int gh = warp * 16 + h;
            const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
            if (lane < 16) {
              s_ml[part][gh] = make_float2(c_m_ln2, c_l);
            }
            if (has_work) {
              auto store_cg_fp32 = [&](const uint32_t (&rv)[32], int cg_idx) {
                const int blk32 = half * 8 + cg_idx;
                const int dp = blk32 / kCgPerPart;
                const int loc_c4_base = (blk32 - dp * kCgPerPart) * 8;
                if (dp == part) {
#pragma unroll
                  for (int q4 = 0; q4 < 8; ++q4) {
                    s_recv[part][gh][dsv41_sw_f4(gh, loc_c4_base + q4)] = make_float4(
                        __uint_as_float(rv[4 * q4 + 0]), __uint_as_float(rv[4 * q4 + 1]),
                        __uint_as_float(rv[4 * q4 + 2]), __uint_as_float(rv[4 * q4 + 3]));
                  }
                } else {
#pragma unroll
                  for (int q4 = 0; q4 < 8; ++q4) {
                    s_send[0][gh][dsv41_sw_f4(gh, loc_c4_base + q4)] = make_float4(
                        __uint_as_float(rv[4 * q4 + 0]), __uint_as_float(rv[4 * q4 + 1]),
                        __uint_as_float(rv[4 * q4 + 2]), __uint_as_float(rv[4 * q4 + 3]));
                  }
                }
              };
              g4_tcgen05_fence_after();
              uint32_t rv0[32], rv1[32];
              tcgen05_ld_x32(rv0, tmem + 0u + warp_row);
#pragma unroll 1
              for (int cg = 0; cg < 8; cg += 2) {
                tcgen05_ld_x32(
                    rv1, tmem + static_cast<uint32_t>((cg + 1) * 32) + warp_row);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                store_cg_fp32(rv0, cg);
                if (cg + 2 < 8) {
                  tcgen05_ld_x32(
                      rv0, tmem + static_cast<uint32_t>((cg + 2) * 32) + warp_row);
                }
                store_cg_fp32(rv1, cg + 1);
              }
              g4_tcgen05_fence_before();
            }
          }
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncthreads();
          dsv41_cluster_sync_relaxed();

          if (tid == 0) {
            const uint32_t ml_bytes = static_cast<uint32_t>(gcnt) * 128u;
            const uint32_t o_bytes =
                static_cast<uint32_t>(gcnt) * static_cast<uint32_t>(16 * kChPerPart * 4);
            const int dp = part ^ 1;
            uint32_t dst_ml, rem_mb;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(dst_ml)
                         : "r"(smem_u32(&s_ml[part][0])), "r"(dp));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(rem_mb)
                         : "r"(mb_dsmem), "r"(dp));
            asm volatile(
                "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                "[%0], [%1], %2, [%3];"
                :
                : "r"(dst_ml), "r"(smem_u32(&s_ml[part][0])), "r"(ml_bytes), "r"(rem_mb)
                : "memory");
            if (has_work) {
              uint32_t dst_o;
              asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                           : "=r"(dst_o)
                           : "r"(smem_u32(&s_recv[part][0][0])), "r"(dp));
              asm volatile(
                  "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                  "[%0], [%1], %2, [%3];"
                  :
                  : "r"(dst_o), "r"(smem_u32(&s_send[0][0][0])), "r"(o_bytes), "r"(rem_mb)
                  : "memory");
            }
            mbar_wait(mb_dsmem, 0u);
          }
          __syncthreads();

          const int total_chunks = gcnt * 16 * kCh16PerPart;
          const int ch_off = part * kChPerPart;
          const int sc_off = part * (kChPerPart / 32);
          if (warp < 12) for (int idx = tid; idx < total_chunks; idx += 384) {
            const int gh = idx >> kCh16Shift;
            const int c16 = idx & (kCh16PerPart - 1);
            const int g = gh >> 4;
            const int h = gh & 15;
            float2 ml[DSV41_PARTS];
            float mp[DSV41_PARTS];
            const float sink = s_sink[h];
            float mx = sink;
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              ml[p] = s_ml[p][gh];
              mp[p] = (ml[p].y > 0.0f) ? ml[p].x : -1e30f;
              mx = fmaxf(mx, mp[p]);
            }
            float w[DSV41_PARTS];
            float denom = __expf(sink - mx);
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              w[p] = (ml[p].y > 0.0f) ? __expf(mp[p] - mx) : 0.0f;
              denom += ml[p].y * w[p];
            }
            const float inv = 1.0f / denom;
            float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int c4_base = c16 * 4;
#pragma unroll
            for (int p = 0; p < DSV41_PARTS; ++p) {
              if (w[p] != 0.0f) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float4 v = s_recv[p][gh][dsv41_sw_f4(gh, c4_base + q)];
                  a[4 * q + 0] += v.x * w[p];
                  a[4 * q + 1] += v.y * w[p];
                  a[4 * q + 2] += v.z * w[p];
                  a[4 * q + 3] += v.w * w[p];
                }
              }
            }
            float2 f[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j] * inv, a[2 * j + 1] * inv));
            }
            if (part == (DSV41_PARTS - 1) && c16 >= kRopeStartC16) {
              const int pb = (c16 - kRopeStartC16) * 8;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const float c = s_cos[g][pb + j];
                const float ns = s_sin[g][pb + j];
                f[j] = __bfloat1622float2(
                    __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
              }
            }
            float amax = 1e-4f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
            const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
            const float inv_sc = dsv41_inv_e8m0(ec);
            uint32_t pk[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              pk[q] =
                  static_cast<uint32_t>(
                      dsv41_pack_e4m3x2(f[2 * q].x * inv_sc, f[2 * q].y * inv_sc)) |
                  (static_cast<uint32_t>(
                       dsv41_pack_e4m3x2(f[2 * q + 1].x * inv_sc, f[2 * q + 1].y * inv_sc))
                   << 16);
            }
            const int64_t head_g =
                static_cast<int64_t>(sub_t0 + g) * DSV41_HEADS + head_base + h;
            *reinterpret_cast<uint4*>(out_codes_ptr + head_g * 512 + ch_off + c16 * 16) =
                make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if ((c16 & 1) == 0) {
              out_scales_ptr[head_g * 16 + sc_off + (c16 >> 1)] = ec;
            }
          }
        }
      }
      // Cluster Barrier #2 (relaxed): ensure all CTAs finish reading local DSMEM & writing outputs
      // before invalidating `mb_dsmem`, starting any next sub-group iteration, or exiting.
      dsv41_cluster_sync_relaxed();
      if (tid == 32) {
        mbar_inval(mb_dsmem);
      }
      __syncthreads();
#elif DSV41_PARTS == 1 && !DSV41_FUSE_QUANT
      __syncthreads();
      if (warp < 12) {
        __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k0);
        for (int idx = tid; idx < gcnt * 16 * 64; idx += 384) {
          int gh = idx >> 6;
          int c8_idx = idx & 63;
          int g = gh >> 4;
          int h = gh & 15;
          __nv_bfloat16* dst =
              out_ptr +
              (static_cast<int64_t>(sub_t0 + g) * DSV41_HEADS + head_base + h) * 512 + c8_idx * 8;
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&s_epi[gh][c8_idx << 3]);
        }
      }
      __syncthreads();
#elif DSV41_PARTS > 1
      __syncthreads();
      if (has_work && warp < 12) {
        const float4 (*s_epi_f4)[128] = reinterpret_cast<const float4 (*)[128]>(s_k0);
        for (int idx = tid; idx < gcnt * 16 * 128; idx += 384) {
          int gh = idx >> 7;
          int c4 = idx & 127;
          int g = gh >> 4;
          int h = gh & 15;
          float* p_dst =
              partial_ptr +
              ((static_cast<int64_t>(sub_t0 + g) * DSV41_HEADS + head_base + h) * DSV41_PARTS +
               part) *
                  kPartialStride;
          *reinterpret_cast<float4*>(p_dst + (c4 << 2)) = s_epi_f4[gh][c4 ^ (gh & 7)];
        }
      }
      __syncthreads();
#else
      __syncthreads();
#endif
#if !DSV41_CLUSTER_REDUCE
      if (tid == 32) {
        mbar_inval(mb_kfull_base + 0u);
        mbar_inval(mb_kfull_base + 8u);
        mbar_inval(mb_kfull_base + 16u);
        mbar_inval(mb_kemp_base + 0u);
        mbar_inval(mb_kemp_base + 8u);
        mbar_inval(mb_kemp_base + 16u);
        mbar_inval(mb_qkdone);
        mbar_inval(mb_pvdone);
        mbar_inval(mb_qdone);
#if DSV41_TOPK != 0
        mbar_inval(mb_ldone);
#endif
        mbar_inval(mb_semp);
        mbar_inval(mb_pfull);
        mbar_inval(mb_qstaged);
      }
      __syncthreads();
#endif
      sub_t0 += gcnt;
    }
  }

  // Deallocate TMEM strictly before releasing dependent PDL grids.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND_G4_K64

// ============================================================================
// 2b'. 1-Token x 64-Head Native MQA 3-Stage Q-in-TMEM Sparse & SWA Attention
//      `dsv41_attend_h64_k64_cuda` (`HEADS=64`, `DIM=512`, `TOPK in {0, 512}`,
//      `PARTS in {1, 2, 4}`, `FUSE_QUANT=1`, 416 th, 1 CTA/SM, 225,280 B SMEM):
//      - Under unsharded heads (`TP=1` / `DEP`), all 64 query heads of one token
//        already fill Blackwell's `M=64` UMMA tile (`4 warps x 16 heads`) and
//        share a single KV head (MQA), eliminating `g4_k64`'s 4x redundant KV
//        loads/dequantization across `head_groups=4`, 1.7x 4-token union bloat,
//        and standalone `dedup_selection_g4` launches.
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_H64_K64
namespace {

struct alignas(16) H64Meta {
  float s_cos[4][32];    //   512 B (off    0; replicated across 4 rows for `g4_stage_q_4w`)
  float s_sin[4][32];    //   512 B (off  512)
  float s_sink[64];      //   256 B (off 1024)
  float s_freq[32];      //   128 B (off 1280; YaRN-adjusted RoPE frequencies, frees 1 reg/thr)
  uint64_t s_gmask[3];   //    24 B (off 1408)
  uint64_t s_pad0;       //     8 B (off 1432)
  uint64_t s_mbars[14];  //   112 B (off 1440)
  int64_t s_u_cta_lo;    //     8 B (off 1552; SPLITKV CTA block range, avoids 64-bit reg spills)
  int64_t s_u_cta_hi;    //     8 B (off 1560)
  int32_t s_win_pg[4];   //    16 B (off 1568)
  int32_t s_req;         //     4 B (off 1584)
  int32_t s_pos;         //     4 B (off 1588)
  int32_t s_wstart;      //     4 B (off 1592)
  int32_t s_nent;        //     4 B (off 1596)
  uint32_t s_tmem;       //     4 B (off 1600)
  uint32_t s_pad1[3];    //    12 B (off 1604)
};
static_assert(sizeof(H64Meta) == 1616, "H64Meta size mismatch");
static_assert(223232 + sizeof(H64Meta) <= 225280, "h64_k64 SMEM exceeds 225,280 B budget");

}  // namespace

#if DSV41_CLUSTER_REDUCE
extern "C" __global__ void __cluster_dims__(DSV41_PARTS, 1, 1)
    __launch_bounds__(416, 1) dsv41_attend_h64_k64_cuda(
#else
extern "C" __global__ void __launch_bounds__(416, 1) dsv41_attend_h64_k64_cuda(
#endif
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ out_codes_ptr,
    uint8_t* __restrict__ out_scales_ptr,
    float* __restrict__ partial_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t window_off,
    int64_t entry_off,
    float scale,
    float factor,
    float low,
    float high,
    int64_t tok_offset) {
#if !DSV41_SPLITKV
  (void)partial_ptr;
#endif
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  static_assert(
      DSV41_HEADS == 64 && DSV41_DIM == 512 && (DSV41_TOPK == 0 || DSV41_TOPK == 512) &&
          DSV41_FUSE_QUANT == 1 && (DSV41_PARTS == 1 || DSV41_CLUSTER_REDUCE == 1),
      "dsv41_attend_h64_k64_cuda requires HEADS=64, DIM=512, TOPK in {0,512}, FUSE_QUANT=1");
#if DSV41_CLUSTER_REDUCE
  static_assert(
      DSV41_PARTS == 2 || DSV41_PARTS == 4,
      "dsv41_attend_h64_k64_cuda CLUSTER_REDUCE requires PARTS in {2, 4}");
#endif
#if DSV41_SPLITKV
  static_assert(
      DSV41_PARTS == 1 && DSV41_CLUSTER_REDUCE == 0 && DSV41_TOPK == 512,
      "dsv41_attend_h64_k64_cuda SPLITKV requires PARTS=1, CLUSTER_REDUCE=0, TOPK=512");
#endif
  constexpr int kBN = 64;
#if DSV41_SPLITKV
  constexpr int64_t kBpt = ((DSV41_WINDOW + kBN - 1) / kBN) + ((DSV41_TOPK + kBN - 1) / kBN);
#endif
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k0 = smem_raw;                                                       // 65,536 B
  uint8_t* s_k1 = s_k0 + 65536;                                                   // 65,536 B
  uint8_t* s_k2 = s_k1 + 65536;                                                   // 65,536 B
  uint8_t* s_q_tail = s_k2 + 65536;                                               // 16,384 B
  uint8_t* s_p = s_q_tail + 16384;                                                //  8,192 B
  [[maybe_unused]] int32_t* s_list = reinterpret_cast<int32_t*>(s_p + 8192);      //  2,048 B
  H64Meta* meta = reinterpret_cast<H64Meta*>(smem_raw + 223232);                  //  1,472 B
  auto& s_cos = meta->s_cos;
  auto& s_sin = meta->s_sin;
  auto& s_sink = meta->s_sink;
  auto& s_gmask = meta->s_gmask;
  uint64_t* s_mbars = meta->s_mbars;
  auto& s_win_pg = meta->s_win_pg;
  uint32_t* s_tmem = &meta->s_tmem;

  // Keep a single live SMEM base register for all 14 mbarriers (indices 0..13) instead of 10
  // separate live address registers to eliminate stack spills in PARTS=1 and SPLITKV=1.
  const uint32_t mb_base = smem_u32(s_mbars);
  auto mb_addr = [&](uint32_t idx) __attribute__((always_inline)) -> uint32_t {
    return mb_base + idx * 8u;
  };
  constexpr uint32_t kMbKfull = 0u;
  constexpr uint32_t kMbKemp = 3u;
  constexpr uint32_t kMbQkdone = 6u;
  constexpr uint32_t kMbPvdone = 7u;
  constexpr uint32_t kMbQdone = 8u;
  [[maybe_unused]] constexpr uint32_t kMbLdone = 9u;
  [[maybe_unused]] constexpr uint32_t kMbDsmem = 10u;
  constexpr uint32_t kMbSemp = 11u;
  constexpr uint32_t kMbPfull = 12u;
  constexpr uint32_t kMbQstaged = 13u;

  auto init_all_mbars = [&]() __attribute__((always_inline)) {
    mbar_init(mb_addr(kMbKfull + 0u), 8);
    mbar_init(mb_addr(kMbKfull + 1u), 8);
    mbar_init(mb_addr(kMbKfull + 2u), 8);
    mbar_init(mb_addr(kMbKemp + 0u), 1);
    mbar_init(mb_addr(kMbKemp + 1u), 1);
    mbar_init(mb_addr(kMbKemp + 2u), 1);
    mbar_init(mb_addr(kMbQkdone), 1);
    mbar_init(mb_addr(kMbPvdone), 1);
    mbar_init(mb_addr(kMbQdone), 1);
#if DSV41_TOPK != 0
    mbar_init(mb_addr(kMbLdone), 1);
#endif
#if DSV41_CLUSTER_REDUCE
    mbar_init(mb_addr(kMbDsmem), 1);
#endif
    mbar_init(mb_addr(kMbSemp), 4);
    mbar_init(mb_addr(kMbPfull), 4);
    mbar_init(mb_addr(kMbQstaged), 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  };

  auto inval_loop_mbars = [&]() __attribute__((always_inline)) {
    mbar_inval(mb_addr(kMbKfull + 0u));
    mbar_inval(mb_addr(kMbKfull + 1u));
    mbar_inval(mb_addr(kMbKfull + 2u));
    mbar_inval(mb_addr(kMbKemp + 0u));
    mbar_inval(mb_addr(kMbKemp + 1u));
    mbar_inval(mb_addr(kMbKemp + 2u));
    mbar_inval(mb_addr(kMbQkdone));
    mbar_inval(mb_addr(kMbPvdone));
    mbar_inval(mb_addr(kMbQdone));
#if DSV41_TOPK != 0
    mbar_inval(mb_addr(kMbLdone));
#endif
    mbar_inval(mb_addr(kMbSemp));
    mbar_inval(mb_addr(kMbPfull));
    mbar_inval(mb_addr(kMbQstaged));
  };

  auto load_tok_meta = [&](int32_t g_tok) __attribute__((always_inline)) {
    const int32_t r0 = find_request(offsets_ptr, static_cast<int32_t>(requests), g_tok);
    const int64_t sl0 = ld_g_i64(slots_ptr + g_tok);
    const int32_t p0 = ld_g_i32(positions_ptr + g_tok);
    meta->s_req = r0;
    if (sl0 < 0 || p0 < 0) {
      meta->s_pos = -1;
      meta->s_wstart = 0;
      meta->s_nent = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) s_win_pg[k] = -1;
    } else {
      const int32_t ws0 = max(0, p0 + 1 - static_cast<int32_t>(DSV41_WINDOW));
      meta->s_pos = p0;
      meta->s_wstart = ws0;
#if DSV41_TOPK != 0
      meta->s_nent = min((p0 + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK));
#else
      meta->s_nent = 0;
#endif
      const int32_t* tbl0 = tables_ptr + static_cast<int64_t>(r0) * pitch;
      const int32_t p0_pg = ws0 / DSV41_PAGE;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int32_t pgi = p0_pg + k;
        s_win_pg[k] = (pgi < pitch) ? ld_g_i32(tbl0 + pgi) : -1;
      }
    }
  };

#if DSV41_SPLITKV
  const int64_t split_ctas = static_cast<int64_t>(gridDim.x);
  const int64_t total_units = tokens * kBpt;
  const int64_t cta_id = static_cast<int64_t>(blockIdx.x);
  const int64_t u_cta_lo0 = (cta_id * total_units) / split_ctas;
  const int64_t u_cta_hi0 = ((cta_id + 1) * total_units) / split_ctas;
  const int64_t max_parts = (((kBpt - 1) * split_ctas + total_units - 1) / total_units) + 1;
  const bool has_cta_work = (u_cta_lo0 < u_cta_hi0);
  const int32_t tok_lo = has_cta_work ? static_cast<int32_t>(u_cta_lo0 / kBpt) : 0;
  const int32_t tok_hi = has_cta_work ? static_cast<int32_t>((u_cta_hi0 - 1) / kBpt) : -1;
  if (tid == 0) {
    meta->s_u_cta_lo = u_cta_lo0;
    meta->s_u_cta_hi = u_cta_hi0;
  }
#else
  const int32_t total_work = static_cast<int32_t>(tokens * DSV41_PARTS);
  const bool has_cta_work = (static_cast<int32_t>(blockIdx.x) < total_work);
#endif

  // PDL prologue: preload immutable checkpoint constants (`freq_ptr` + YaRN, `sink_ptr[0..63]`)
  // and initialize CTA-local mbarriers before `griddepcontrol.wait`.
  if (tid < 32) {
    float freq_v = __ldg(freq_ptr + tid);
    if constexpr (DSV41_YARN != 0) {
      freq_v = dsv41_yarn_freq(freq_v, tid, factor, low, high);
    }
    meta->s_freq[tid] = freq_v;
  }
  if (tid < 64) {
    s_sink[tid] = __ldg(sink_ptr + tid);
  }
  if (has_cta_work && tid == 32) {
    init_all_mbars();
  }

  // Dependency wait: touch step-written buffers and TMEM strictly below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (has_cta_work && tid == 32) {
#if DSV41_SPLITKV
    const int32_t tok0 = static_cast<int32_t>(tok_offset + tok_lo);
#else
    const int32_t tok0 = static_cast<int32_t>(
        tok_offset + ((DSV41_PARTS == 1) ? static_cast<int64_t>(blockIdx.x)
                                         : (static_cast<int64_t>(blockIdx.x) / DSV41_PARTS)));
#endif
    load_tok_meta(tok0);
  }
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  constexpr uint32_t IDESC_QK = (4u << 24) | (8u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV_W = (4u << 24) | (32u << 17) | (1u << 16) | (1u << 4);

#if DSV41_SPLITKV
  for (int32_t local_tok = tok_lo; local_tok <= tok_hi; ++local_tok) {
    const int64_t u_cta_lo = meta->s_u_cta_lo;
    const int64_t u_cta_hi = meta->s_u_cta_hi;
    const int32_t tok = static_cast<int32_t>(tok_offset + local_tok);
    const int64_t tok_u0 = static_cast<int64_t>(local_tok) * kBpt;
    const int32_t b_lo = static_cast<int32_t>(max(u_cta_lo, tok_u0) - tok_u0);
    const int32_t b_hi = static_cast<int32_t>(min(u_cta_hi, tok_u0 + kBpt) - tok_u0);
    const int64_t c_first = ((tok_u0 + 1) * split_ctas - 1) / total_units;
    const int64_t c_last = ((tok_u0 + kBpt) * split_ctas - 1) / total_units;
    const int32_t n_parts = static_cast<int32_t>(c_last - c_first + 1);
    const int32_t p_idx = static_cast<int32_t>(cta_id - c_first);
#else
  for (int32_t work = static_cast<int32_t>(blockIdx.x); work < total_work;
       work += static_cast<int32_t>(gridDim.x)) {
    const int32_t local_tok = (DSV41_PARTS == 1) ? work : (work / DSV41_PARTS);
    const int32_t tok = static_cast<int32_t>(tok_offset) + local_tok;
    const int part = (DSV41_PARTS == 1) ? 0 : static_cast<int>(work % DSV41_PARTS);
#if DSV41_CLUSTER_REDUCE
    const bool need_reinit = (work > static_cast<int32_t>(blockIdx.x));
    if (need_reinit) {
      if (tid == 0) {
        load_tok_meta(tok);
      }
      if (tid == 32) {
        init_all_mbars();
      }
      __syncthreads();
    }
#endif
#endif

    const int32_t pos = meta->s_pos;
    const int32_t wstart = meta->s_wstart;
    [[maybe_unused]] const int32_t nent = meta->s_nent;
    const int32_t* req_table = tables_ptr + static_cast<int64_t>(meta->s_req) * pitch;
    const int32_t wlen = (pos >= wstart && pos >= 0) ? (pos - wstart + 1) : 0;
    const int32_t win_blocks = (wlen + kBN - 1) / kBN;
#if DSV41_TOPK != 0
    const int32_t sp_blocks = (pos >= 0 && nent > 0) ? ((nent + kBN - 1) / kBN) : 0;
#else
    constexpr int32_t sp_blocks = 0;
#endif
    const int32_t total_blocks = win_blocks + sp_blocks;
#if DSV41_SPLITKV
    const int32_t act_hi = min(b_hi, total_blocks);
    const int32_t nb_my = (act_hi > b_lo) ? (act_hi - b_lo) : 0;
    const bool has_work = (nb_my > 0);
    const bool has_sparse_tma = has_work && (nent > 0) && (act_hi > win_blocks);
#else
    const int32_t nb_my =
        (part < total_blocks) ? ((total_blocks - 1 - part) / DSV41_PARTS + 1) : 0;
    const bool has_work = (nb_my > 0);
#if DSV41_TOPK != 0
    const bool has_sparse_tma = has_work && (nent > 0);
#endif
#endif
    const int32_t win_base_pg = wstart / DSV41_PAGE;

#if DSV41_CLUSTER_REDUCE
    float c_m_ln2 = -1e30f;
    float c_l = 0.0f;
#endif

    if (warp >= 4 && warp < 12) {
      if (has_work) {
        const int ptid = tid - 128;
        const int pw = ptid >> 5;
        const int hw = ptid >> 4;
        const int hl = ptid & 15;
        const int k_tile = hl >> 1;
        const int k_c16 = (hl & 1) << 2;
        const int r_base = hw * 4;
        const int rot = k_tile & 3;
        int buf = 0;
        uint32_t emp_ph_mask = 0u;
#if DSV41_TOPK != 0
        bool ldone_waited = false;
        bool pref_ready = false;
        uint8_t pref_v = 0u;
        int32_t pref_pg = 0;
        int32_t pref_off = 0;

        auto prefetch_sparse_block = [&](int32_t target_block) __attribute__((always_inline)) {
          pref_v = 0u;
          pref_pg = 0;
          pref_off = 0;
          if (hl < 4) {
            const int32_t idx = (target_block - win_blocks) * kBN + r_base + hl;
            const int32_t grp = (idx < nent) ? s_list[idx] : -1;
            if (grp >= 0) {
              const int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
              const int32_t pgi = src / DSV41_PAGE;
              const int32_t pg = (static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                                     ? ld_g_i32(req_table + pgi)
                                     : -1;
              if (pg >= 0) {
                pref_v = 1u;
                pref_pg = pg;
                pref_off = src % DSV41_PAGE;
                const int64_t prow = static_cast<int64_t>(pg) * page_stride +
                                     static_cast<int64_t>(pref_off) * width;
                const uint8_t* b =
                    reinterpret_cast<const uint8_t*>(src_plane_ptr + prow + entry_off);
                // Prefetch all 288 B of the NVFP4 row (256 B codes + 32 B E4M3 scales) into L2
                // while the current block's dequantization and SMEM staging run.
                prefetch_kv_l2(b);
                prefetch_kv_l2(b + 128);
                prefetch_kv_l2(b + 272);
              }
            }
          }
          pref_ready = true;
        };
#endif
        bool qstaged_waited = false;

        for (int32_t bi = 0; bi < nb_my; ++bi) {
#if DSV41_SPLITKV
          const int32_t block = b_lo + bi;
          [[maybe_unused]] const int32_t next_block = b_lo + bi + 1;
#else
          const int32_t block = part + bi * DSV41_PARTS;
          [[maybe_unused]] const int32_t next_block = part + (bi + 1) * DSV41_PARTS;
#endif
#if DSV41_TOPK != 0
          const bool is_win = (block < win_blocks);
          if (is_win) {
#endif
            uint8_t row_v = 0u;
            int32_t row_pg = 0;
            int32_t row_off = 0;
            if (hl < 4) {
              const int32_t src = wstart + block * kBN + r_base + hl;
              if (src <= pos) {
                const int32_t pgi = src / DSV41_PAGE;
                const int32_t rel = pgi - win_base_pg;
                const int32_t pg =
                    (static_cast<uint32_t>(rel) < 4u)
                        ? s_win_pg[rel]
                        : ((static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                               ? ld_g_i32(req_table + pgi)
                               : -1);
                if (pg >= 0) {
                  row_v = 1u;
                  row_pg = pg;
                  row_off = src % DSV41_PAGE;
                }
              }
            }

            uint4 pa[4], pb[4];
            uint8_t sc[4];
            bool vv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int src_lane = (lane & 16) + ((rot + k) & 3);
              const uint32_t v_k =
                  __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_v), src_lane);
              const int32_t pg_k = __shfl_sync(0xFFFFFFFFu, row_pg, src_lane);
              const int32_t off_k = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
              vv[k] = (v_k != 0u);
              pa[k] = make_uint4(0u, 0u, 0u, 0u);
              pb[k] = make_uint4(0u, 0u, 0u, 0u);
              sc[k] = 0;
              if (vv[k]) {
                const int64_t prow = static_cast<int64_t>(pg_k) * page_stride +
                                     static_cast<int64_t>(off_k) * width;
                const uint8_t* b =
                    reinterpret_cast<const uint8_t*>(win_plane_ptr + prow + window_off);
                pa[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32));
                pb[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32 + 16));
                sc[k] = ld_g_u8(b + 512 + hl);
              }
            }
            // Prefetch next window block's 528 B MXFP8 rows into L2 using SMEM-resident `s_win_pg`.
            if (bi + 1 < nb_my && next_block < win_blocks) {
              if (hl < 4) {
                const int32_t nsrc = wstart + next_block * kBN + r_base + hl;
                if (nsrc <= pos) {
                  const int32_t npgi = nsrc / DSV41_PAGE;
                  const int32_t nrel = npgi - win_base_pg;
                  const int32_t npg =
                      (static_cast<uint32_t>(nrel) < 4u)
                          ? s_win_pg[nrel]
                          : ((static_cast<uint32_t>(npgi) < static_cast<uint32_t>(pitch))
                                 ? ld_g_i32(req_table + npgi)
                                 : -1);
                  if (npg >= 0) {
                    const int64_t nprow = static_cast<int64_t>(npg) * page_stride +
                                          static_cast<int64_t>(nsrc % DSV41_PAGE) * width;
                    const uint8_t* nb =
                        reinterpret_cast<const uint8_t*>(win_plane_ptr + nprow + window_off);
                    prefetch_kv_l2(nb);
                    prefetch_kv_l2(nb + 128);
                    prefetch_kv_l2(nb + 256);
                    prefetch_kv_l2(nb + 384);
                    prefetch_kv_l2(nb + 512);
                  }
                }
              }
            }
#if DSV41_TOPK != 0
            // When transitioning from the final window block to the first sparse block, resolve
            // page tables and launch L2 prefetches for the first sparse block during window load.
            if (bi + 1 < nb_my && next_block >= win_blocks) {
              if (!ldone_waited) {
                if (lane == 0) mbar_wait(mb_addr(kMbLdone), 0u);
                __syncwarp();
                ldone_waited = true;
              }
              prefetch_sparse_block(next_block);
            }
#endif
            if (bi >= 1 && !qstaged_waited) {
              if (lane == 0) mbar_wait(mb_addr(kMbQstaged), 0u);
              __syncwarp();
              qstaged_waited = true;
            }
            if (bi >= 3) {
              if (lane == 0) {
                mbar_wait(
                    mb_addr(kMbKemp + static_cast<uint32_t>(buf)), (emp_ph_mask >> buf) & 1u);
              }
              __syncwarp();
              emp_ph_mask ^= (1u << buf);
            }
            {
              const uint32_t b = __ballot_sync(0xFFFFFFFFu, (hl < 4) && (row_v != 0u));
              if (lane == 0) {
                reinterpret_cast<uint8_t*>(&s_gmask[buf])[pw] =
                    static_cast<uint8_t>((b & 0xFu) | ((b >> 12) & 0xF0u));
              }
            }
            uint8_t* dst_tile = smem_raw + (static_cast<uint32_t>(buf) << 16) + k_tile * 8192;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int row = r_base + ((rot + k) & 3);
              if (!vv[k]) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + s)) = z;
                }
              } else {
                __half2 sh = __half2half2(e8m0_to_h(sc[k]));
                uint4 pks[2] = {pa[k], pb[k]};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                  uint32_t w[4] = {pks[sub].x, pks[sub].y, pks[sub].z, pks[sub].w};
                  __half2 o2[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    o2[2 * j] =
                        __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 65535u)), sh);
                    o2[2 * j + 1] =
                        __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
                  }
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2)) =
                      *reinterpret_cast<const uint4*>(&o2[0]);
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2 + 1)) =
                      *reinterpret_cast<const uint4*>(&o2[4]);
                }
              }
            }
#if DSV41_TOPK != 0
          } else {
            uint8_t row_v = 0u;
            int32_t row_pg = 0;
            int32_t row_off = 0;
            if (pref_ready) {
              row_v = pref_v;
              row_pg = pref_pg;
              row_off = pref_off;
              pref_ready = false;
            } else {
              if (!ldone_waited) {
                if (lane == 0) mbar_wait(mb_addr(kMbLdone), 0u);
                __syncwarp();
                ldone_waited = true;
              }
              const int32_t idx_base = (block - win_blocks) * kBN;
              if (hl < 4) {
                const int32_t idx = idx_base + r_base + hl;
                const int32_t grp = (idx < nent) ? s_list[idx] : -1;
                if (grp >= 0) {
                  const int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
                  const int32_t pgi = src / DSV41_PAGE;
                  const int32_t pg = (static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                                         ? ld_g_i32(req_table + pgi)
                                         : -1;
                  if (pg >= 0) {
                    row_v = 1u;
                    row_pg = pg;
                    row_off = src % DSV41_PAGE;
                  }
                }
              }
            }

            uint4 pk[4];
            uint16_t sc[4];
            bool vv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int src_lane = (lane & 16) + ((rot + k) & 3);
              const uint32_t v_k =
                  __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_v), src_lane);
              const int32_t pg_k = __shfl_sync(0xFFFFFFFFu, row_pg, src_lane);
              const int32_t off_k = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
              pk[k] = make_uint4(0u, 0u, 0u, 0u);
              sc[k] = 0;
              vv[k] = (v_k != 0u);
              if (vv[k]) {
                const int64_t prow = static_cast<int64_t>(pg_k) * page_stride +
                                     static_cast<int64_t>(off_k) * width;
                const uint8_t* b =
                    reinterpret_cast<const uint8_t*>(src_plane_ptr + prow + entry_off);
                pk[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 16));
                sc[k] = ld_g_u16(reinterpret_cast<const uint16_t*>(b + 256 + hl * 2));
              }
            }
            // Overlap next sparse block's page-table lookup and L2 prefetches with current block's
            // HBM flight, `mb_kemp` wait, and NVFP4 dequantization.
            if (bi + 1 < nb_my) {
              prefetch_sparse_block(next_block);
            }
            if (bi >= 1 && !qstaged_waited) {
              if (lane == 0) mbar_wait(mb_addr(kMbQstaged), 0u);
              __syncwarp();
              qstaged_waited = true;
            }
            if (bi >= 3) {
              if (lane == 0) {
                mbar_wait(
                    mb_addr(kMbKemp + static_cast<uint32_t>(buf)), (emp_ph_mask >> buf) & 1u);
              }
              __syncwarp();
              emp_ph_mask ^= (1u << buf);
            }
            {
              const uint32_t b = __ballot_sync(0xFFFFFFFFu, (hl < 4) && (row_v != 0u));
              if (lane == 0) {
                reinterpret_cast<uint8_t*>(&s_gmask[buf])[pw] =
                    static_cast<uint8_t>((b & 0xFu) | ((b >> 12) & 0xF0u));
              }
            }
            uint8_t* dst_tile = smem_raw + (static_cast<uint32_t>(buf) << 16) + k_tile * 8192;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int row = r_base + ((rot + k) & 3);
              if (!vv[k]) {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + s)) = z;
                }
              } else {
                __half2 s01 = dequant_e4m3x2_h2(sc[k]);
                __half2 sc_h[2] = {__low2half2(s01), __high2half2(s01)};
                uint32_t ws[4] = {pk[k].x, pk[k].y, pk[k].z, pk[k].w};
#pragma unroll
                for (int pr = 0; pr < 2; ++pr) {
                  __half2 sh = sc_h[pr];
                  __half2 o2[8];
#pragma unroll
                  for (int j = 0; j < 2; ++j) {
                    uint32_t ww = ws[pr * 2 + j];
                    o2[4 * j + 0] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh);
                    o2[4 * j + 1] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh);
                    o2[4 * j + 2] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh);
                    o2[4 * j + 3] =
                        __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh);
                  }
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + pr * 2)) =
                      *reinterpret_cast<const uint4*>(&o2[0]);
                  *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + pr * 2 + 1)) =
                      *reinterpret_cast<const uint4*>(&o2[4]);
                }
              }
            }
          }
#endif
          asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(mb_addr(kMbKfull + static_cast<uint32_t>(buf)));
          }
          buf = (buf == 2) ? 0 : (buf + 1);
        }
#if DSV41_TOPK != 0
        if (has_sparse_tma && !ldone_waited) {
          if (lane == 0) mbar_wait(mb_addr(kMbLdone), 0u);
          __syncwarp();
        }
#endif
      }
    } else if (warp == 12) {
      if (has_work) {
        if (tid == 384) {
          // Single contiguous 64 KiB 1D TMA load for all 64 heads of token `tok` (`Q -> s_k1`)
          // using L2 `evict_first` so single-use `Q` (18+ MB/layer) does not evict shared KV
          // planes from L2, plus compact `<= 2 KiB` L2-cached 1D TMA load for `list -> s_list`.
          uint64_t q_l2_policy;
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q_l2_policy));
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                       :
                       : "r"(mb_addr(kMbQdone)), "r"(65536u));
          asm volatile(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
              "[%0], [%1], %2, [%3], %4;"
              :
              : "r"(smem_u32(s_k1)),
                "l"(q_ptr + static_cast<int64_t>(tok) * DSV41_Q_ROW_STRIDE),
                "r"(65536u),
                "r"(mb_addr(kMbQdone)),
                "l"(q_l2_policy)
              : "memory");
#if DSV41_TOPK != 0
          if (has_sparse_tma) {
            const uint32_t l_bytes = static_cast<uint32_t>((nent + 3) & ~3) * 4u;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :
                         : "r"(mb_addr(kMbLdone)), "r"(l_bytes));
            asm volatile(
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                "[%0], [%1], %2, [%3];"
                :
                : "r"(smem_u32(s_list)),
                  "l"(list_ptr + static_cast<int64_t>(tok) * DSV41_TOPK),
                  "r"(l_bytes),
                  "r"(mb_addr(kMbLdone))
                : "memory");
          }
#endif
        }

        int buf = 0;
        uint32_t kf_ph_mask = 0u;
        uint32_t semp_ph = 0u;
        uint32_t pfull_ph = 0u;

        if (lane == 0) {
          mbar_wait(mb_addr(kMbQstaged), 0u);
          mbar_wait(mb_addr(kMbKfull + 0u), 0u);
        }
        __syncwarp();
        kf_ph_mask ^= 1u;
        if (elect_one()) {
          g4_issue_qk(tmem, smem_raw, s_q_tail, IDESC_QK, mb_addr(kMbQkdone));
        }

        for (int32_t bi = 0; bi < nb_my; ++bi) {
          const int next_buf = (buf == 2) ? 0 : (buf + 1);
          uint8_t* cur_sk = smem_raw + (static_cast<uint32_t>(buf) << 16);
          bool qk_next_issued = false;

          if (bi + 1 < nb_my) {
            if (lane == 0) mbar_wait(mb_addr(kMbSemp), semp_ph);
            __syncwarp();
            semp_ph ^= 1u;
            uint32_t ready = 0u;
            if (lane == 0) {
              uint32_t fb = mb_addr(kMbKfull + static_cast<uint32_t>(next_buf));
              uint32_t fph = (kf_ph_mask >> next_buf) & 1u;
              asm volatile(
                  "{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; "
                  "selp.b32 %0, 1, 0, q; }"
                  : "=r"(ready)
                  : "r"(fb), "r"(fph)
                  : "memory");
            }
            ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
            if (ready != 0u) {
              kf_ph_mask ^= (1u << next_buf);
              if (elect_one()) {
                g4_issue_qk(
                    tmem, smem_raw + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
                    mb_addr(kMbQkdone));
              }
              qk_next_issued = true;
            }
          }

          if (lane == 0) mbar_wait(mb_addr(kMbPfull), pfull_ph);
          __syncwarp();
          pfull_ph ^= 1u;
          if (elect_one()) {
            g4_tcgen05_fence_after();
            uint64_t dp = make_desc_sw128(smem_u32(s_p));
            int acc_o = (bi > 0) ? 1 : 0;
            uint64_t dv0 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 0 * 8192));
            uint64_t dv1 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 4 * 8192));
            uint32_t col0 = tmem + 0u;
            uint32_t col1 = col0 + (16u << 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int af = (k > 0) ? 1 : acc_o;
              tcgen05_mma_f16(col0, dp + k * 2, dv0 + k * 128, IDESC_PV_W, af);
              tcgen05_mma_f16(col1, dp + k * 2, dv1 + k * 128, IDESC_PV_W, af);
            }
            tcgen05_commit(mb_addr(kMbKemp + static_cast<uint32_t>(buf)));
            tcgen05_commit(mb_addr(kMbPvdone));
          }

          if (bi + 1 < nb_my && !qk_next_issued) {
            if (lane == 0) {
              mbar_wait(
                  mb_addr(kMbKfull + static_cast<uint32_t>(next_buf)),
                  (kf_ph_mask >> next_buf) & 1u);
            }
            __syncwarp();
            kf_ph_mask ^= (1u << next_buf);
            if (elect_one()) {
              g4_issue_qk(
                  tmem, smem_raw + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
                  mb_addr(kMbQkdone));
            }
          }
          buf = next_buf;
        }

        if (elect_one()) {
          int32_t drain = min(nb_my, 3);
          for (int32_t d = 0; d < drain; ++d) {
            int32_t b_idx = nb_my - 1 - d;
            uint32_t mb = mb_addr(kMbKemp + static_cast<uint32_t>(b_idx % 3));
            uint32_t ph = static_cast<uint32_t>((b_idx / 3) & 1);
            mbar_wait(mb, ph);
          }
        }
      }
    } else {
      // 4 Consumer warps (warps 0..3): always populate `s_cos`/`s_sin` for this token so
      // `CLUSTER_REDUCE` inverse RoPE on the final part always sees valid trig even if `!has_work`.
      {
        float pos_f = static_cast<float>(max(0, pos));
        float s, c;
        dsv41_sincosf(pos_f * meta->s_freq[lane], &s, &c);
        s_cos[warp][lane] = c;
        s_sin[warp][lane] = -s;
      }
      if (has_work) {
        if (lane == 0) mbar_wait(mb_addr(kMbQdone), 0u);
        bar_sync_c();
        g4_stage_q_4w(s_k1, s_k2, s_q_tail, tmem, tid, warp, lane, 4, s_cos, s_sin);
        if (lane == 0) mbar_arrive(mb_addr(kMbQstaged));
      }

      const float scale_log2 = scale * kLog2e;
      const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
      const int h = lane & 15;
      const int half = lane >> 4;
      const int gh = warp * 16 + h;
      float my_m = -1e30f;
      float my_l = 0.0f;
      int buf = 0;
      uint32_t qk_ph = 0u;
      uint32_t pv_ph = 0u;

      for (int32_t bi = 0; bi < nb_my; ++bi) {
        const int next_buf = (buf == 2) ? 0 : (buf + 1);
        if (lane == 0) mbar_wait(mb_addr(kMbQkdone), qk_ph);
        __syncwarp();
        qk_ph ^= 1u;
        g4_tcgen05_fence_after();

        uint32_t s_my[32];
        {
          uint32_t s_hi[32];
          tcgen05_ld_x32(s_my, tmem + 448u + warp_row);
          tcgen05_ld_x32(s_hi, tmem + 480u + warp_row);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
          g4_tcgen05_fence_before();
          if (bi + 1 < nb_my && lane == 0) {
            mbar_arrive(mb_addr(kMbSemp));
          }
#pragma unroll
          for (int n = 0; n < 32; ++n) {
            uint32_t xfer = __shfl_xor_sync(0xFFFFFFFFu, s_hi[n], 16);
            if (half == 1) s_my[n] = xfer;
          }
        }

        uint32_t gm32 = reinterpret_cast<const uint32_t*>(&s_gmask[buf])[half];
        float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
        if (__all_sync(0xFFFFFFFFu, gm32 == 0xFFFFFFFFu)) {
#pragma unroll
          for (int n = 0; n < 32; n += 4) {
            m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
            m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
            m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
            m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
          }
        } else {
#pragma unroll
          for (int n = 0; n < 32; n += 4) {
            if (!(gm32 & (1u << (n + 0)))) s_my[n + 0] = 0xFF800000u;
            if (!(gm32 & (1u << (n + 1)))) s_my[n + 1] = 0xFF800000u;
            if (!(gm32 & (1u << (n + 2)))) s_my[n + 2] = 0xFF800000u;
            if (!(gm32 & (1u << (n + 3)))) s_my[n + 3] = 0xFF800000u;
            m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
            m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
            m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
            m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
          }
        }
        float mx_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xFFFFFFFFu, mx_raw, 16));
        float mx = (mx_raw > -1e37f) ? (mx_raw * scale_log2) : -1e38f;
        float m_new = fmaxf(my_m, mx);
        float neg_m_new = -m_new;
        float my_al =
            (bi == 0) ? 0.0f : ((m_new == my_m) ? 1.0f : g4_fast_exp2(my_m + neg_m_new));
        const bool do_res = __any_sync(0xFFFFFFFFu, (bi > 0 && my_al != 1.0f));
        const uint64_t al2 = (static_cast<uint64_t>(__float_as_uint(my_al)) << 32) |
                             static_cast<uint64_t>(__float_as_uint(my_al));
        const uint64_t sc2 = (static_cast<uint64_t>(__float_as_uint(scale_log2)) << 32) |
                             static_cast<uint64_t>(__float_as_uint(scale_log2));
        const uint64_t nm2 = (static_cast<uint64_t>(__float_as_uint(neg_m_new)) << 32) |
                             static_cast<uint64_t>(__float_as_uint(neg_m_new));

        float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f, ps3 = 0.0f;
#pragma unroll
        for (int c16 = 0; c16 < 4; ++c16) {
          __half2 p2[4];
          const int b0 = c16 * 8;
          uint64_t s2_0 = (static_cast<uint64_t>(s_my[b0 + 1]) << 32) | s_my[b0 + 0];
          uint64_t s2_1 = (static_cast<uint64_t>(s_my[b0 + 3]) << 32) | s_my[b0 + 2];
          uint64_t s2_2 = (static_cast<uint64_t>(s_my[b0 + 5]) << 32) | s_my[b0 + 4];
          uint64_t s2_3 = (static_cast<uint64_t>(s_my[b0 + 7]) << 32) | s_my[b0 + 6];
          asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_0) : "l"(sc2), "l"(nm2));
          asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_1) : "l"(sc2), "l"(nm2));
          asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_2) : "l"(sc2), "l"(nm2));
          asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_3) : "l"(sc2), "l"(nm2));
          float q0 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0)));
          float q1 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0 >> 32)));
          float q2 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1)));
          float q3 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1 >> 32)));
          float q4 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2)));
          float q5 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2 >> 32)));
          float q6 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3)));
          float q7 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3 >> 32)));
          p2[0] = __floats2half2_rn(q0, q1);
          p2[1] = __floats2half2_rn(q2, q3);
          p2[2] = __floats2half2_rn(q4, q5);
          p2[3] = __floats2half2_rn(q6, q7);
          ps0 += q0 + q1;
          ps1 += q2 + q3;
          ps2 += q4 + q5;
          ps3 += q6 + q7;
          const uint32_t* p2u = reinterpret_cast<const uint32_t*>(p2);
          s_my[c16 * 4 + 0] = p2u[0];
          s_my[c16 * 4 + 1] = p2u[1];
          s_my[c16 * 4 + 2] = p2u[2];
          s_my[c16 * 4 + 3] = p2u[3];
        }
        float psum = (ps0 + ps1) + (ps2 + ps3);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 16);
        my_m = m_new;
        my_l = fmaf(my_l, my_al, psum);

        if (bi > 0) {
          if (lane == 0) mbar_wait(mb_addr(kMbPvdone), pv_ph);
          __syncwarp();
          pv_ph ^= 1u;
          g4_tcgen05_fence_after();
        }

        const int c16_base = half * 4;
#pragma unroll
        for (int c16 = 0; c16 < 4; ++c16) {
          *reinterpret_cast<uint4*>(s_p + sw128_off(gh, c16_base + c16)) = make_uint4(
              s_my[c16 * 4 + 0], s_my[c16 * 4 + 1], s_my[c16 * 4 + 2], s_my[c16 * 4 + 3]);
        }

        if (do_res) {
          uint32_t rv0[32], rv1[32];
          tcgen05_ld_x32(rv0, tmem + 0u + warp_row);
#pragma unroll 1
          for (int c = 0; c < 256; c += 64) {
            const uint32_t col0 = tmem + 0u + static_cast<uint32_t>(c) + warp_row;
            const uint32_t col1 = col0 + 32u;
            tcgen05_ld_x32(rv1, col1);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
            for (int j = 0; j < 32; j += 2) {
              uint64_t pair = (static_cast<uint64_t>(rv0[j + 1]) << 32) | rv0[j];
              asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
              rv0[j] = static_cast<uint32_t>(pair);
              rv0[j + 1] = static_cast<uint32_t>(pair >> 32);
            }
            tcgen05_st_x32(rv0, col0);
            if (c + 64 < 256) {
              tcgen05_ld_x32(rv0, col0 + 64u);
            }
#pragma unroll
            for (int j = 0; j < 32; j += 2) {
              uint64_t pair = (static_cast<uint64_t>(rv1[j + 1]) << 32) | rv1[j];
              asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
              rv1[j] = static_cast<uint32_t>(pair);
              rv1[j + 1] = static_cast<uint32_t>(pair >> 32);
            }
            tcgen05_st_x32(rv1, col1);
          }
          asm volatile("tcgen05.wait::st.sync.aligned;");
        }
        g4_tcgen05_fence_before();

        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(mb_addr(kMbPfull));
        }
        buf = next_buf;
      }

      if (has_work) {
        if (lane == 0) mbar_wait(mb_addr(kMbPvdone), pv_ph);
        __syncwarp();
        g4_tcgen05_fence_after();
      }

#if DSV41_CLUSTER_REDUCE
      c_m_ln2 = (has_work && my_l > 0.0f) ? (my_m * kLn2) : -1e30f;
      c_l = has_work ? my_l : 0.0f;
#else
#if DSV41_SPLITKV
      if (n_parts > 1) {
        if (has_work) {
          float4 (*s_part)[128] = reinterpret_cast<float4 (*)[128]>(s_k0);
          float2* s_part_ml = reinterpret_cast<float2*>(s_p);
          if (lane < 16) {
            s_part_ml[gh] = make_float2((my_l > 0.0f) ? (my_m * kLn2) : -1e30f, my_l);
          }
          const int sc_base = half * 8;
#pragma unroll 1
          for (int cg = 0; cg < 8; ++cg) {
            uint32_t rv[32];
            tcgen05_ld_x32(rv, tmem + 0u + static_cast<uint32_t>(cg * 32) + warp_row);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            const int c4_base = (sc_base + cg) * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              s_part[gh][(c4_base + q) ^ (gh & 7)] = make_float4(
                  __uint_as_float(rv[4 * q + 0]), __uint_as_float(rv[4 * q + 1]),
                  __uint_as_float(rv[4 * q + 2]), __uint_as_float(rv[4 * q + 3]));
            }
          }
          g4_tcgen05_fence_before();
        }
      } else
#endif
      {
        // Stage quantized MXFP8 codes + scales into dead `s_k0` for 12-warp coalesced
        // `STG.E.128` flush (eliminates 512 B/1 B strided 4-warp stores and register spills).
        uint4 (*s_epi_codes)[32] = reinterpret_cast<uint4 (*)[32]>(s_k0);
        uint64_t (*s_epi_scales)[2] = reinterpret_cast<uint64_t (*)[2]>(s_k0 + 32768);
        const float sink_val = s_sink[gh];
        const float inv_l = (has_work && my_l > 0.0f)
                                ? (1.0f / (my_l + __expf(sink_val - my_m * kLn2)))
                                : 0.0f;
        const int sc_base = half * 8;
        uint64_t ec_pack = 0ull;
#pragma unroll 1
        for (int cg = 0; cg < 8; ++cg) {
          uint32_t rv[32];
          if (has_work) {
            tcgen05_ld_x32(rv, tmem + 0u + static_cast<uint32_t>(cg * 32) + warp_row);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
          }
          const int sc_idx = sc_base + cg;
          float* fv = reinterpret_cast<float*>(rv);
          float amax = 1e-4f;
          if (sc_idx >= 14) {
            const int pb = (sc_idx - 14) * 16;
#pragma unroll
            for (int p = 0; p < 16; ++p) {
              float x0 = has_work ? (fv[2 * p + 0] * inv_l) : 0.0f;
              float x1 = has_work ? (fv[2 * p + 1] * inv_l) : 0.0f;
              __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
              float2 f = __bfloat1622float2(b2);
              float c = s_cos[0][pb + p];
              float neg_s = s_sin[0][pb + p];
              __nv_bfloat162 r2 =
                  __floats2bfloat162_rn(f.x * c - f.y * neg_s, f.x * neg_s + f.y * c);
              float2 rf = __bfloat1622float2(r2);
              fv[2 * p + 0] = rf.x;
              fv[2 * p + 1] = rf.y;
              amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
            }
          } else {
#pragma unroll
            for (int p = 0; p < 16; ++p) {
              float x0 = has_work ? (fv[2 * p + 0] * inv_l) : 0.0f;
              float x1 = has_work ? (fv[2 * p + 1] * inv_l) : 0.0f;
              __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
              float2 f = __bfloat1622float2(b2);
              fv[2 * p + 0] = f.x;
              fv[2 * p + 1] = f.y;
              amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
          }
          const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
          const float inv = dsv41_inv_e8m0(ec);
          ec_pack |= static_cast<uint64_t>(ec) << (cg * 8);
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const uint16_t lo = dsv41_pack_e4m3x2(fv[4 * p + 0] * inv, fv[4 * p + 1] * inv);
            const uint16_t hi = dsv41_pack_e4m3x2(fv[4 * p + 2] * inv, fv[4 * p + 3] * inv);
            rv[p] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
          }
          const int c16_0 = sc_idx * 2;
          s_epi_codes[gh][c16_0 ^ (gh & 15)] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
          s_epi_codes[gh][(c16_0 + 1) ^ (gh & 15)] = make_uint4(rv[4], rv[5], rv[6], rv[7]);
        }
        s_epi_scales[gh][half] = ec_pack;
        if (has_work) g4_tcgen05_fence_before();
      }
#endif
    }

#if DSV41_CLUSTER_REDUCE
    {
      constexpr int kChPerPart = DSV41_DIM / DSV41_PARTS;
      constexpr int kCgPerPart = kChPerPart / 32;
      constexpr int kF4PerPart = kChPerPart / 4;
      constexpr int kCh16PerPart = kChPerPart / 16;
      constexpr int kCh16Shift = (DSV41_PARTS == 2) ? 4 : 3;
      constexpr int kRopeStartC16 = kCh16PerPart - 4;
      // Unified exact FP32 cluster DSMEM reduce for `PARTS in {2, 4}`:
      // `s_recv[PARTS][64][kF4PerPart]` occupies exactly 128 KiB (`s_k0 + s_k1`), and Warps 0..3
      // stream peer slices directly out of TMEM via `dsv41_stas_cluster_f4` (zero `s_send` SMEM
      // roundtrip, zero FP16 rounding).
      float2 (*s_ml)[64] = reinterpret_cast<float2 (*)[64]>(s_p);
      float (*s_w)[64] = reinterpret_cast<float (*)[64]>(s_p + 4096);
      float4 (*s_recv)[64][kF4PerPart] = reinterpret_cast<float4 (*)[64][kF4PerPart]>(s_k0);

      if (tid == 0) {
        uint32_t active_peers = 0u;
#pragma unroll
        for (int sp = 0; sp < DSV41_PARTS; ++sp) {
          if (sp != part && sp < total_blocks) {
            active_peers += 1u;
          }
        }
        const uint32_t exp_tx =
            static_cast<uint32_t>((DSV41_PARTS - 1) * 512) +
            active_peers * static_cast<uint32_t>(64 * kChPerPart * 4);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :
                     : "r"(mb_addr(kMbDsmem)), "r"(exp_tx)
                     : "memory");
      }
      if (tid == 384) {
        inval_loop_mbars();
      }
      __syncthreads();
      // Cluster barrier #1: all CTAs have finished main-loop `s_k0..s_k1`/`s_p` and armed `mb_dsmem`.
      dsv41_cluster_sync_relaxed();

      if (warp < 4) {
        const int h = lane & 15;
        const int half = lane >> 4;
        const int gh = warp * 16 + h;
        const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
        if (lane < 16) {
          const float2 ml_v = make_float2(c_m_ln2, c_l);
          s_ml[part][gh] = ml_v;
#pragma unroll
          for (int dp = 0; dp < DSV41_PARTS; ++dp) {
            if (dp != part) {
              dsv41_stas_cluster_f2(
                  &s_ml[part][gh], mb_addr(kMbDsmem), static_cast<uint32_t>(dp), ml_v);
            }
          }
        }
        if (has_work) {
          auto scatter_cg_fp32 = [&](const uint32_t (&rv)[32], int cg_idx) {
            const int blk32 = half * 8 + cg_idx;
            const int dp = blk32 / kCgPerPart;
            const int loc_c4_base = (blk32 - dp * kCgPerPart) * 8;
            if (dp == part) {
#pragma unroll
              for (int q4 = 0; q4 < 8; ++q4) {
                s_recv[part][gh][dsv41_sw_f4(gh, loc_c4_base + q4)] = make_float4(
                    __uint_as_float(rv[4 * q4 + 0]), __uint_as_float(rv[4 * q4 + 1]),
                    __uint_as_float(rv[4 * q4 + 2]), __uint_as_float(rv[4 * q4 + 3]));
              }
            } else {
#pragma unroll
              for (int q4 = 0; q4 < 8; ++q4) {
                const float4 v = make_float4(
                    __uint_as_float(rv[4 * q4 + 0]), __uint_as_float(rv[4 * q4 + 1]),
                    __uint_as_float(rv[4 * q4 + 2]), __uint_as_float(rv[4 * q4 + 3]));
                dsv41_stas_cluster_f4(
                    &s_recv[part][gh][dsv41_sw_f4(gh, loc_c4_base + q4)], mb_addr(kMbDsmem),
                    static_cast<uint32_t>(dp), v);
              }
            }
          };
          g4_tcgen05_fence_after();
          uint32_t rv0[32], rv1[32];
          tcgen05_ld_x32(rv0, tmem + 0u + warp_row);
#pragma unroll 1
          for (int cg = 0; cg < 8; cg += 2) {
            tcgen05_ld_x32(rv1, tmem + static_cast<uint32_t>((cg + 1) * 32) + warp_row);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            scatter_cg_fp32(rv0, cg);
            if (cg + 2 < 8) {
              tcgen05_ld_x32(rv0, tmem + static_cast<uint32_t>((cg + 2) * 32) + warp_row);
            }
            scatter_cg_fp32(rv1, cg + 1);
          }
          g4_tcgen05_fence_before();
        }
      }
      if (tid == 0) {
        mbar_wait(mb_addr(kMbDsmem), 0u);
      }
      __syncthreads();

      // Precompute normalized per-part softmax weights once per head (`64` threads) rather than
      // recomputing `__expf` in every output-chunk iteration.
      if (tid < 64) {
        const int gh = tid;
        const float sink = s_sink[gh];
        float mx = sink;
        float2 ml_loc[DSV41_PARTS];
        float mp_loc[DSV41_PARTS];
#pragma unroll
        for (int p = 0; p < DSV41_PARTS; ++p) {
          ml_loc[p] = s_ml[p][gh];
          mp_loc[p] = (ml_loc[p].y > 0.0f) ? ml_loc[p].x : -1e30f;
          mx = fmaxf(mx, mp_loc[p]);
        }
        float e_loc[DSV41_PARTS];
        float denom = __expf(sink - mx);
#pragma unroll
        for (int p = 0; p < DSV41_PARTS; ++p) {
          e_loc[p] = (ml_loc[p].y > 0.0f) ? __expf(mp_loc[p] - mx) : 0.0f;
          denom += ml_loc[p].y * e_loc[p];
        }
        const float inv = 1.0f / denom;
#pragma unroll
        for (int p = 0; p < DSV41_PARTS; ++p) {
          s_w[p][gh] = e_loc[p] * inv;
        }
      }
      __syncthreads();

      constexpr int total_chunks = 64 * kCh16PerPart;
      const int ch_off = part * kChPerPart;
      const int sc_off = part * (kChPerPart / 32);
      if (warp < 12) {
        for (int idx = tid; idx < total_chunks; idx += 384) {
          const int gh = idx >> kCh16Shift;
          const int c16 = idx & (kCh16PerPart - 1);
          float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                         0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          const int c4_base = c16 * 4;
#pragma unroll
          for (int p = 0; p < DSV41_PARTS; ++p) {
            const float wp = s_w[p][gh];
            if (wp != 0.0f) {
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float4 v = s_recv[p][gh][dsv41_sw_f4(gh, c4_base + q)];
                a[4 * q + 0] = fmaf(v.x, wp, a[4 * q + 0]);
                a[4 * q + 1] = fmaf(v.y, wp, a[4 * q + 1]);
                a[4 * q + 2] = fmaf(v.z, wp, a[4 * q + 2]);
                a[4 * q + 3] = fmaf(v.w, wp, a[4 * q + 3]);
              }
            }
          }
          float2 f[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j], a[2 * j + 1]));
          }
          if (part == (DSV41_PARTS - 1) && c16 >= kRopeStartC16) {
            const int pb = (c16 - kRopeStartC16) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float c = s_cos[0][pb + j];
              const float ns = s_sin[0][pb + j];
              f[j] = __bfloat1622float2(
                  __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
            }
          }
          float amax = 1e-4f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
          }
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
          const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
          const float inv_sc = dsv41_inv_e8m0(ec);
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            pk[q] =
                static_cast<uint32_t>(
                    dsv41_pack_e4m3x2(f[2 * q].x * inv_sc, f[2 * q].y * inv_sc)) |
                (static_cast<uint32_t>(
                     dsv41_pack_e4m3x2(f[2 * q + 1].x * inv_sc, f[2 * q + 1].y * inv_sc))
                 << 16);
          }
          const int64_t head_g = static_cast<int64_t>(tok) * 64 + gh;
          *reinterpret_cast<uint4*>(out_codes_ptr + head_g * 512 + ch_off + c16 * 16) =
              make_uint4(pk[0], pk[1], pk[2], pk[3]);
          if ((c16 & 1) == 0) {
            out_scales_ptr[head_g * 16 + sc_off + (c16 >> 1)] = ec;
          }
        }
      }
    }
    dsv41_cluster_sync_relaxed();
    if (tid == 32) {
      mbar_inval(mb_addr(kMbDsmem));
    }
    __syncthreads();
#else
    __syncthreads();
#if DSV41_SPLITKV
    if (n_parts > 1) {
      float* part_base =
          partial_ptr + (static_cast<int64_t>(local_tok) * max_parts + p_idx) * 64 * kPartialStride;
      if (has_work) {
        const float4 (*s_part)[128] = reinterpret_cast<const float4 (*)[128]>(s_k0);
        const float2* s_part_ml = reinterpret_cast<const float2*>(s_p);
        if (warp < 12) {
          for (int idx = tid; idx < 8192; idx += 384) {
            const int gh = idx >> 7;
            const int c4 = idx & 127;
            *reinterpret_cast<float4*>(part_base + gh * kPartialStride + c4 * 4) =
                s_part[gh][c4 ^ (gh & 7)];
          }
        }
        if (tid < 64) {
          *reinterpret_cast<float2*>(part_base + tid * kPartialStride + DSV41_DIM) =
              s_part_ml[tid];
        }
      } else if (tid < 64) {
        *reinterpret_cast<float2*>(part_base + tid * kPartialStride + DSV41_DIM) =
            make_float2(-1e30f, 0.0f);
      }
    } else
#endif
    {
      const uint4 (*s_epi_codes)[32] = reinterpret_cast<const uint4 (*)[32]>(s_k0);
      const uint4* s_epi_scales_u4 = reinterpret_cast<const uint4*>(s_k0 + 32768);
      if (warp < 12) {
        const int64_t tok_base = static_cast<int64_t>(tok) * 64;
        for (int idx = tid; idx < 2048; idx += 384) {
          const int gh = idx >> 5;
          const int c16 = idx & 31;
          *reinterpret_cast<uint4*>(out_codes_ptr + (tok_base + gh) * 512 + c16 * 16) =
              s_epi_codes[gh][c16 ^ (gh & 15)];
        }
      }
      if (tid < 64) {
        *reinterpret_cast<uint4*>(out_scales_ptr + (static_cast<int64_t>(tok) * 64 + tid) * 16) =
            s_epi_scales_u4[tid];
      }
    }
    // Overlap next-token metadata loading (`tid == 385`) and mbarrier invalidate+reinit
    // (`tid == 384`) inside idle warp 12 during the 12-warp `s_epi` / `s_part` global flush.
#if DSV41_SPLITKV
    const bool has_next = (local_tok < tok_hi);
    const int32_t next_tok = static_cast<int32_t>(tok_offset) + local_tok + 1;
#else
    const int32_t next_work = work + static_cast<int32_t>(gridDim.x);
    const bool has_next = (next_work < total_work);
    const int32_t next_tok = static_cast<int32_t>(tok_offset) + next_work;
#endif
    if (tid == 384) {
      inval_loop_mbars();
      if (has_next) {
        init_all_mbars();
      }
    }
    if (tid == 385 && has_next) {
      load_tok_meta(next_tok);
    }
    __syncthreads();
#endif
  }

  // Deallocate TMEM strictly before releasing dependent PDL grids.
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND_H64_K64
#endif  // defined(HLSE_KERNEL_ATTEND_G4_K64) || defined(HLSE_KERNEL_ATTEND_H64_K64)

// ============================================================================
// 2c. Standalone Once-Per-Indexer 4-Token Selection Dedup
//     (`dsv41_dedup_selection_g4_cuda`, 16 warps = 512 th, 2 CTAs/SM, 32 KB SMEM, PDL):
//     Runs ONCE per indexer group (8x/step instead of 38x..40x across sharing
//     layers). Zero-loop 512-thread `list_ptr` probe with 1-cycle `__ballot_sync`
//     bitmasks (0 `s_miss` atomics), hit short-circuiting, coalesced `LDG.E.128`
//     page-table staging into dead 16 KB `ht_key` (up to 4,096 pages = 256K ctx),
//     and 512-thread `STG.E.128` output burst.
// ============================================================================
#ifdef HLSE_KERNEL_DEDUP_G4
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_dedup_selection_g4_cuda(
    const int32_t* __restrict__ list_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    int32_t* __restrict__ dedup_meta_ptr,
    uint32_t* __restrict__ dedup_upack_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t pitch) {
  static_assert(DSV41_TOPK == 512, "dsv41_dedup_selection_g4_cuda requires TOPK=512");
  constexpr int kHashCap = 4096;
  constexpr int kHashMask = kHashCap - 1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t g_id = blockIdx.x;
  const int32_t t_base = static_cast<int32_t>(g_id * 4);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  int32_t* ht_key = reinterpret_cast<int32_t*>(smem_raw);             // 16,384 B (reused as s_pg)
  uint16_t* ht_idx = reinterpret_cast<uint16_t*>(smem_raw + 16384);   //  8,192 B
  uint32_t* s_upack = reinterpret_cast<uint32_t*>(smem_raw + 24576);  //  8,192 B
  __shared__ int32_t s_req0;
  __shared__ int32_t s_gcnt;
  __shared__ int32_t s_ucnt;
  __shared__ int32_t s_pos[4];
  __shared__ int32_t s_wstart[4];
  __shared__ int32_t s_nent[4];
  __shared__ uint32_t s_miss[16];
  __shared__ int32_t s_miss_off[16];

  // PDL prologue: clear CTA-local SMEM hash table via 2x `STS.128`/thread behind indexer tail.
  uint4* ht_key4 = reinterpret_cast<uint4*>(ht_key);
  uint4 neg1_4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  ht_key4[tid] = neg1_4;
  ht_key4[tid + 512] = neg1_4;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  if (t_base >= tokens) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }
  const int32_t t_lim = min(t_base + 4, static_cast<int32_t>(tokens));
  const int32_t want_gcnt = t_lim - t_base;

  if (tid == 0) {
    int32_t r0 = find_request(offsets_ptr, static_cast<int32_t>(requests), t_base);
    (void)tables_ptr;
    (void)pitch;
    int64_t sl0 = ld_g_i64(slots_ptr + t_base);
    bool w0 = (sl0 >= 0);
    int32_t p0 = ld_g_i32(positions_ptr + t_base);
    bool valid0 = w0 && (p0 >= 0);
    int32_t p0_clamped = valid0 ? p0 : 0;
    int32_t gcnt = 1;
    s_req0 = r0;
    s_pos[0] = p0_clamped;
    s_wstart[0] = max(0, p0_clamped + 1 - static_cast<int32_t>(DSV41_WINDOW));
    s_nent[0] = valid0 ? min((p0_clamped + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK)) : 0;
    for (int k = 1; k < 4; ++k) {
      s_pos[k] = 0;
      s_wstart[k] = 0;
      s_nent[k] = 0;
    }
    if (valid0) {
      for (int k = 1; k < want_gcnt; ++k) {
        int32_t tk = t_base + k;
        int64_t slk = ld_g_i64(slots_ptr + tk);
        int32_t pk = ld_g_i32(positions_ptr + tk);
        if (slk >= 0 && pk == p0 + k) {
          int32_t rk = find_request(offsets_ptr, static_cast<int32_t>(requests), tk);
          // A group holds consecutive tokens of one request (one row of `offsets`); tokens of
          // two requests never share a group, even where their tables name the same pages.
          if (rk == r0) {
            s_pos[k] = pk;
            s_wstart[k] = max(0, pk + 1 - static_cast<int32_t>(DSV41_WINDOW));
            s_nent[k] = min((pk + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK));
            gcnt = k + 1;
          } else {
            break;
          }
        } else {
          break;
        }
      }
    }
    // Only publish pre-dedup when all tokens in this 4-slot group are valid and form one group.
    s_gcnt = (valid0 && gcnt == want_gcnt) ? gcnt : 0;
    s_ucnt = 0;
  }
  __syncthreads();

  int32_t* m_dst = dedup_meta_ptr + g_id * 16;
  const int32_t gcnt = s_gcnt;
  if (gcnt == 0) {
    if (tid == 0) m_dst[1] = 0;
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  // Deterministic order-preserving dedup matching `attend_g4_k64_cuda` inline fallback:
  // 1 thread per `TOPK=512` slot, 1-cycle `__ballot_sync` bitmasks, zero `s_miss` atomics.
  for (int g = 0; g < gcnt; ++g) {
    const int32_t* lst = list_ptr + static_cast<int64_t>(t_base + g) * DSV41_TOPK;
    const int32_t ng = s_nent[g];
    int32_t mg = -1;
    uint32_t ms = 0u;
    bool is_new = false;
    if (tid < ng) {
      int32_t grp = ld_g_i32(lst + tid);
      if (grp >= 0) {
        uint32_t slot = (static_cast<uint32_t>(grp) * 2654435761u) & kHashMask;
        while (true) {
          int32_t cur = ht_key[slot];
          if (cur == grp) {
            mg = grp;
            ms = slot;
            break;
          }
          if (cur == -1) {
            int32_t prev = atomicCAS(&ht_key[slot], -1, grp);
            if (prev == -1) {
              mg = grp;
              ms = slot;
              is_new = true;
              break;
            }
            if (prev == grp) {
              mg = grp;
              ms = slot;
              break;
            }
          }
          slot = (slot + 1u) & kHashMask;
        }
      }
    }
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_new);
    if (lane == 0) s_miss[warp] = mask;
    __syncthreads();

    if (tid < 16) {
      int32_t base = s_ucnt;
      int32_t cnt = __popc(s_miss[tid]);
      int32_t inc = cnt;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        int32_t up = __shfl_up_sync(0x0000FFFFu, inc, d, 16);
        if (tid >= d) inc += up;
      }
      s_miss_off[tid] = base + (inc - cnt);
      if (tid == 15) s_ucnt = base + inc;
    }
    __syncthreads();

    if (is_new) {
      int32_t dst = s_miss_off[warp] + __popc(mask & ((1u << lane) - 1u));
      ht_idx[ms] = static_cast<uint16_t>(dst);
      s_upack[dst] = (static_cast<uint32_t>(mg) << 4) | (1u << g);
    }
    // Single barrier synchronizes `ht_idx`/`s_upack` writes and short-circuits hit-free passes
    // (always true on `g == 0` for unique top-512 lists).
    if (__syncthreads_or(mg >= 0 && !is_new)) {
      if (mg >= 0 && !is_new) {
        atomicOr(&s_upack[ht_idx[ms]], 1u << g);
      }
    }
  }

  // Keep `s_upack` as logical `(grp << 4) | vmask` rather than physical `(held_slot << 4) | vmask`
  // so 28 bits always fit any context length without wrapping at 16 GiB in the 4 KiB-aligned
  // unified KV arena; zero only the 0..3 tail words up to the 16 B `STG.E.128` boundary before
  // synchronizing final-pass `atomicOr`s and bursting out `dedup_upack`.
  const int32_t ucnt = s_ucnt;
  const int32_t u_pad4 = (ucnt + 3) & ~3;
  if (tid < 3 && (ucnt + tid) < u_pad4) {
    s_upack[ucnt + tid] = 0u;
  }
  __syncthreads();

  const int32_t u_q4 = u_pad4 >> 2;
  uint4* u_dst4 = reinterpret_cast<uint4*>(dedup_upack_ptr + g_id * 2048);
  const uint4* u_src4 = reinterpret_cast<const uint4*>(s_upack);
  if (tid < u_q4) {
    u_dst4[tid] = u_src4[tid];
  }
  if (tid < 16) {
    int32_t v = 0;
    if (tid == 0) v = s_req0;
    else if (tid == 1) v = gcnt;
    else if (tid == 2) v = ucnt;
    else if (tid >= 4 && tid < 8) v = s_pos[tid - 4];
    else if (tid >= 8 && tid < 12) v = s_wstart[tid - 8];
    else if (tid >= 12) v = s_nent[tid - 12];
    m_dst[tid] = v;
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_DEDUP_G4

// ============================================================================
// 3. Split-K Attention Reduction -> BF16 (`dsv41_attend_reduce_cuda`)
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_REDUCE
extern "C" __global__ void __launch_bounds__(256) dsv41_attend_reduce_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    __nv_bfloat16* __restrict__ out_ptr) {
  // The attention sinks, model parameters no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  static_assert(DSV41_PARTS <= 32, "DSV41_PARTS must be <= 32");
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const float* base = partial_ptr + (token * DSV41_HEADS + head) * DSV41_PARTS * kPartialStride;

  // Preload immutable `sink` before PDL wait.
  float sink_pre = (tid == 0) ? __ldg(sink_ptr + head) : 0.0f;
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  __shared__ float s_w[DSV41_PARTS];
  __shared__ float s_inv;

  // Warp-0 parallel `(m, l)` float2 load + warp-shuffle reduction (1 barrier total).
  if (tid < 32) {
    float mp = -1e30f;
    float lp = 0.0f;
    if (tid < DSV41_PARTS) {
      float2 ml =
          ld_g_f2(reinterpret_cast<const float2*>(base + tid * kPartialStride + DSV41_DIM));
      lp = ml.y;
      mp = (lp > 0.0f) ? ml.x : -1e30f;
    }
    float mx = (tid == 0) ? fmaxf(sink_pre, mp) : mp;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
    }
    float w = (tid < DSV41_PARTS && lp > 0.0f) ? __expf(mp - mx) : 0.0f;
    if (tid < DSV41_PARTS) s_w[tid] = w;
    float denom = (tid < DSV41_PARTS) ? (lp * w) : 0.0f;
    if (tid == 0) denom += __expf(sink_pre - mx);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      denom += __shfl_xor_sync(0xFFFFFFFFu, denom, d);
    }
    if (tid == 0) s_inv = 1.0f / denom;
  }
  __syncthreads();

  const int c0 = tid * 2;
  float v0 = 0.0f;
  float v1 = 0.0f;
#pragma unroll
  for (int p = 0; p < DSV41_PARTS; ++p) {
    float w = s_w[p];
    if (w != 0.0f) {
      float2 f = ld_g_f2(reinterpret_cast<const float2*>(base + p * kPartialStride + c0));
      v0 += f.x * w;
      v1 += f.y * w;
    }
  }
  float inv = s_inv;
  __nv_bfloat16* out = out_ptr + (token * DSV41_HEADS + head) * DSV41_DIM;
  *reinterpret_cast<__nv_bfloat162*>(&out[c0]) = __floats2bfloat162_rn(v0 * inv, v1 * inv);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND_REDUCE

// ============================================================================
// 4. Fused Split-K Attention Reduction + Inverse RoPE + Per-32 MXFP8 Quant
//    4a. Low-BS 2-warp per-head (`dsv41_attend_reduce_inv_quant_cuda`):
//        Grid: [tokens, HEADS, 1], Block: 64 threads (8 ch/th, 2x `LDG.E.128`)
//    4b. High-BS 16-warp 1-CTA/token (`dsv41_attend_reduce_inv_quant_tok_cuda`):
//        Grid: [tokens, 1, 1], Block: 512 threads (1 warp/head, 16 ch/lane,
//        4x `LDG.E.128`, 1x `STG.E.128`, single-warp `dsv41_sincosf`, 1 barrier)
// ============================================================================
#ifdef HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT
extern "C" __global__ void __launch_bounds__(128) dsv41_attend_reduce_inv_quant_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    float factor,
    float low,
    float high) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  static_assert(DSV41_PARTS <= 32, "DSV41_PARTS must be <= 32");
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127 -> 4 channels/thread = 512 channels
  const int lane = tid & 31;
  const int64_t head_g = token * DSV41_HEADS + head;
  const float* base = partial_ptr + head_g * DSV41_PARTS * kPartialStride;

  // Preload immutable `sink` (warp 0) and `freq` + YaRN (warp 1) before PDL wait;
  // early `launch_dependents` lets `wo_a` stream its weights while this reducer completes.
  float sink_pre = (tid == 0) ? __ldg(sink_ptr + head) : 0.0f;
  float freq_pre = 0.0f;
  if (tid >= 32 && tid < 64) {
    freq_pre = __ldg(freq_ptr + lane);
    if constexpr (DSV41_YARN != 0) {
      freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  __shared__ float s_w[DSV41_PARTS];
  __shared__ float s_inv;
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  // Warp 0 reduces `(m, l)` in parallel while Warp 1 computes all 32 `sincosf` pairs in parallel.
  if (tid < 32) {
    float mp = -1e30f;
    float lp = 0.0f;
    if (tid < DSV41_PARTS) {
      float2 ml =
          ld_g_f2(reinterpret_cast<const float2*>(base + tid * kPartialStride + DSV41_DIM));
      lp = ml.y;
      mp = (lp > 0.0f) ? ml.x : -1e30f;
    }
    float mx = (tid == 0) ? fmaxf(sink_pre, mp) : mp;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
    }
    float w = (tid < DSV41_PARTS && lp > 0.0f) ? __expf(mp - mx) : 0.0f;
    if (tid < DSV41_PARTS) s_w[tid] = w;
    float denom = (tid < DSV41_PARTS) ? (lp * w) : 0.0f;
    if (tid == 0) denom += __expf(sink_pre - mx);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      denom += __shfl_xor_sync(0xFFFFFFFFu, denom, d);
    }
    if (tid == 0) s_inv = 1.0f / denom;
  } else if (tid < 64) {
    float pos = static_cast<float>(ld_g_i32(positions_ptr + token));
    float s, c;
    dsv41_sincosf(pos * freq_pre, &s, &c);
    s_cos[lane] = c;
    s_sin[lane] = -s;
  }
  __syncthreads();

  const int c4 = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
  for (int p = 0; p < DSV41_PARTS; ++p) {
    float w = s_w[p];
    if (w != 0.0f) {
      float4 q0 = ld_g_f4(reinterpret_cast<const float4*>(base + p * kPartialStride + c4));
      a0 += q0.x * w;
      a1 += q0.y * w;
      a2 += q0.z * w;
      a3 += q0.w * w;
    }
  }

  float inv = s_inv;
  float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(a0 * inv, a1 * inv));
  float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(a2 * inv, a3 * inv));

  if (tid >= 112) {
    int pb = (tid - 112) * 2;
    auto rot = [&](float2 f, int j) -> float2 {
      float c = s_cos[pb + j];
      float ns = s_sin[pb + j];
      return __bfloat1622float2(__floats2bfloat162_rn(f.x * c - f.y * ns, f.x * ns + f.y * c));
    };
    f0 = rot(f0, 0);
    f1 = rot(f1, 1);
  }

  float amax =
      fmaxf(1e-4f, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = dsv41_inv_e8m0(exp_code);

  uint32_t p01 = static_cast<uint32_t>(dsv41_pack_e4m3x2(f0.x * inv_scale, f0.y * inv_scale)) |
                 (static_cast<uint32_t>(dsv41_pack_e4m3x2(f1.x * inv_scale, f1.y * inv_scale)) << 16);
  reinterpret_cast<uint32_t*>(codes_ptr)[head_g * 128 + tid] = p01;
  if ((tid & 7) == 0) {
    scales_ptr[head_g * 16 + (tid >> 3)] = exp_code;
  }
}
#endif  // HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT

#ifdef HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT_TOK
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_attend_reduce_inv_quant_tok_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    float factor,
    float low,
    float high) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  static_assert(DSV41_HEADS == 16, "dsv41_attend_reduce_inv_quant_tok_cuda requires HEADS=16");
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  static_assert(DSV41_PARTS <= 32, "DSV41_PARTS must be <= 32");
  const int64_t token = blockIdx.x;
  const int tid = threadIdx.x;
  const int head = tid >> 5;   // 16 warps = 1 warp per head
  const int lane = tid & 31;   // 32 lanes * 16 ch = 512 ch
  const int64_t head_g = token * DSV41_HEADS + head;
  const float* base = partial_ptr + head_g * DSV41_PARTS * kPartialStride;

  // Preload immutable `sink` (all 16 heads) and `freq` + YaRN (warp 0 only) before PDL wait.
  float sink_pre = (lane == 0) ? __ldg(sink_ptr + head) : 0.0f;
  float freq_pre = 0.0f;
  if (head == 0) {
    freq_pre = __ldg(freq_ptr + lane);
    if constexpr (DSV41_YARN != 0) {
      freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");

  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  // Issue `(m, l)` loads across all 16 heads immediately, overlapping with warp-0 `dsv41_sincosf`.
  float mp = -1e30f;
  float lp = 0.0f;
  if (lane < DSV41_PARTS) {
    float2 ml =
        ld_g_f2(reinterpret_cast<const float2*>(base + lane * kPartialStride + DSV41_DIM));
    lp = ml.y;
    mp = (lp > 0.0f) ? ml.x : -1e30f;
  }
  if (head == 0) {
    float pos = static_cast<float>(ld_g_i32(positions_ptr + token));
    float s, c;
    dsv41_sincosf(pos * freq_pre, &s, &c);
    s_cos[lane] = c;
    s_sin[lane] = -s;
  }

  // Register-only warp-shuffle `(m, l)` reduction (zero SMEM for `w` / `inv`).
  float mx = (lane == 0) ? fmaxf(sink_pre, mp) : mp;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
  }
  float w_lane = (lane < DSV41_PARTS && lp > 0.0f) ? __expf(mp - mx) : 0.0f;
  float denom = (lane < DSV41_PARTS) ? (lp * w_lane) : 0.0f;
  if (lane == 0) denom += __expf(sink_pre - mx);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    denom += __shfl_xor_sync(0xFFFFFFFFu, denom, d);
  }
  float inv = __shfl_sync(0xFFFFFFFFu, (lane == 0) ? (1.0f / denom) : 0.0f, 0);

  const int c16 = lane * 16;
  float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int p = 0; p < DSV41_PARTS; ++p) {
    float w = __shfl_sync(0xFFFFFFFFu, w_lane, p);
    if (w != 0.0f) {
      const float* row = base + p * kPartialStride + c16;
      float4 q0 = ld_g_f4(reinterpret_cast<const float4*>(row + 0));
      float4 q1 = ld_g_f4(reinterpret_cast<const float4*>(row + 4));
      float4 q2 = ld_g_f4(reinterpret_cast<const float4*>(row + 8));
      float4 q3 = ld_g_f4(reinterpret_cast<const float4*>(row + 12));
      a[0] += q0.x * w;
      a[1] += q0.y * w;
      a[2] += q0.z * w;
      a[3] += q0.w * w;
      a[4] += q1.x * w;
      a[5] += q1.y * w;
      a[6] += q1.z * w;
      a[7] += q1.w * w;
      a[8] += q2.x * w;
      a[9] += q2.y * w;
      a[10] += q2.z * w;
      a[11] += q2.w * w;
      a[12] += q3.x * w;
      a[13] += q3.y * w;
      a[14] += q3.z * w;
      a[15] += q3.w * w;
    }
  }

  float2 f[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j] * inv, a[2 * j + 1] * inv));
  }

  // Single CTA barrier makes warp-0 `s_cos`/`s_sin` visible to all 16 heads before inv-RoPE.
  __syncthreads();

  if (lane >= 28) {
    const int pb = (lane - 28) * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float c = s_cos[pb + j];
      float ns = s_sin[pb + j];
      f[j] = __bfloat1622float2(
          __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
    }
  }

  float amax = 1e-4f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = dsv41_inv_e8m0(exp_code);

  uint16_t pk[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pk[j] = dsv41_pack_e4m3x2(f[j].x * inv_scale, f[j].y * inv_scale);
  }
  reinterpret_cast<uint4*>(codes_ptr)[head_g * 32 + lane] = *reinterpret_cast<const uint4*>(pk);
  if ((lane & 1) == 0) {
    scales_ptr[head_g * 16 + (lane >> 1)] = exp_code;
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_ATTEND_REDUCE_INV_QUANT_TOK

#ifdef HLSE_KERNEL_ATTEND_H64_SPLITKV_REDUCE
// Exact FP32 reduction + inverse partial-RoPE + MXFP8 quant for static-even-split-KV
// `dsv41_attend_h64_k64_cuda` (`DSV41_SPLITKV=1`). Grid `[tokens, 4, 1]` = 16 heads/CTA,
// 1 warp/head, 16 channels/lane. Unsplit tokens (`n_parts <= 1`) early-exit immediately.
extern "C" __global__ void __launch_bounds__(512, 2) dsv41_attend_h64_splitkv_reduce_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t tokens,
    int64_t split_ctas,
    float factor,
    float low,
    float high) {
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  static_assert(DSV41_HEADS == 64 && DSV41_DIM == 512, "requires HEADS=64, DIM=512");
  constexpr int64_t kBpt = ((DSV41_WINDOW + 63) / 64) + ((DSV41_TOPK + 63) / 64);

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t total_units = tokens * kBpt;
  const int64_t tok_u0 = tok * kBpt;
  const int64_t c_first = ((tok_u0 + 1) * split_ctas - 1) / total_units;
  const int64_t c_last = ((tok_u0 + kBpt) * split_ctas - 1) / total_units;
  const int32_t n_parts = static_cast<int32_t>(c_last - c_first + 1);
  if (n_parts <= 1) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  const int64_t max_parts = (((kBpt - 1) * split_ctas + total_units - 1) / total_units) + 1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int head = static_cast<int>(blockIdx.y) * 16 + warp;

  // Preload immutable `sink` (all 16 heads) and `freq` + YaRN (warp 0) before PDL wait.
  float sink_pre = (lane == 0) ? __ldg(sink_ptr + head) : 0.0f;
  float freq_pre = 0.0f;
  if (warp == 0) {
    freq_pre = __ldg(freq_ptr + lane);
    if constexpr (DSV41_YARN != 0) {
      freq_pre = dsv41_yarn_freq(freq_pre, lane, factor, low, high);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
  asm volatile("griddepcontrol.wait;" : : : "memory");

  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  const int64_t part_stride = 64 * static_cast<int64_t>(kPartialStride);
  const float* base =
      partial_ptr + (tok * max_parts) * part_stride + static_cast<int64_t>(head) * kPartialStride;

  float mp = -1e30f;
  float lp = 0.0f;
  if (lane < n_parts) {
    float2 ml = ld_g_f2(reinterpret_cast<const float2*>(base + lane * part_stride + DSV41_DIM));
    lp = ml.y;
    mp = (lp > 0.0f) ? ml.x : -1e30f;
  }
  if (warp == 0) {
    float pos = static_cast<float>(max(0, ld_g_i32(positions_ptr + tok)));
    float s, c;
    dsv41_sincosf(pos * freq_pre, &s, &c);
    s_cos[lane] = c;
    s_sin[lane] = -s;
  }

  float mx = (lane == 0) ? fmaxf(sink_pre, mp) : mp;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
  }
  float w_lane = (lane < n_parts && lp > 0.0f) ? __expf(mp - mx) : 0.0f;
  float denom = (lane < n_parts) ? (lp * w_lane) : 0.0f;
  if (lane == 0) denom += __expf(sink_pre - mx);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    denom += __shfl_xor_sync(0xFFFFFFFFu, denom, d);
  }
  float inv = __shfl_sync(0xFFFFFFFFu, (lane == 0) ? (1.0f / denom) : 0.0f, 0);
  w_lane *= inv;

  const int c16 = lane * 16;
  float a[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int p = 0; p < n_parts; ++p) {
    float w = __shfl_sync(0xFFFFFFFFu, w_lane, p);
    if (w != 0.0f) {
      const float* row = base + static_cast<int64_t>(p) * part_stride + c16;
      float4 q0 = ld_g_f4(reinterpret_cast<const float4*>(row + 0));
      float4 q1 = ld_g_f4(reinterpret_cast<const float4*>(row + 4));
      float4 q2 = ld_g_f4(reinterpret_cast<const float4*>(row + 8));
      float4 q3 = ld_g_f4(reinterpret_cast<const float4*>(row + 12));
      a[0] = fmaf(q0.x, w, a[0]);
      a[1] = fmaf(q0.y, w, a[1]);
      a[2] = fmaf(q0.z, w, a[2]);
      a[3] = fmaf(q0.w, w, a[3]);
      a[4] = fmaf(q1.x, w, a[4]);
      a[5] = fmaf(q1.y, w, a[5]);
      a[6] = fmaf(q1.z, w, a[6]);
      a[7] = fmaf(q1.w, w, a[7]);
      a[8] = fmaf(q2.x, w, a[8]);
      a[9] = fmaf(q2.y, w, a[9]);
      a[10] = fmaf(q2.z, w, a[10]);
      a[11] = fmaf(q2.w, w, a[11]);
      a[12] = fmaf(q3.x, w, a[12]);
      a[13] = fmaf(q3.y, w, a[13]);
      a[14] = fmaf(q3.z, w, a[14]);
      a[15] = fmaf(q3.w, w, a[15]);
    }
  }

  float2 f[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    f[j] = __bfloat1622float2(__floats2bfloat162_rn(a[2 * j], a[2 * j + 1]));
  }

  __syncthreads();

  if (lane >= 28) {
    const int pb = (lane - 28) * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float c = s_cos[pb + j];
      float ns = s_sin[pb + j];
      f[j] = __bfloat1622float2(
          __floats2bfloat162_rn(f[j].x * c - f[j].y * ns, f[j].x * ns + f[j].y * c));
    }
  }

  float amax = 1e-4f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = dsv41_inv_e8m0(exp_code);

  uint16_t pk[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pk[j] = dsv41_pack_e4m3x2(f[j].x * inv_scale, f[j].y * inv_scale);
  }
#if DSV41_H64_INTERLEAVED
  const int g = head >> 3;
  const int h_in_g = head & 7;
  const int blk32 = lane >> 1;
  const int64_t code_u4_idx =
      ((((tok * 8 + g) * 16 + blk32) * 8 + h_in_g) * 2) + (lane & 1);
  reinterpret_cast<uint4*>(codes_ptr)[code_u4_idx] = *reinterpret_cast<const uint4*>(pk);
  if ((lane & 1) == 0) {
    scales_ptr[tok * 1024 + (g * 16 + blk32) * 8 + h_in_g] = exp_code;
  }
#else
  const int64_t head_g = tok * 64 + head;
  reinterpret_cast<uint4*>(codes_ptr)[head_g * 32 + lane] = *reinterpret_cast<const uint4*>(pk);

  uint32_t b0 = exp_code;
  uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
  uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
  uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
  uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, w4, 8);
  uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, w4, 16);
  uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, w4, 24);
  if (lane == 0) {
    *reinterpret_cast<uint4*>(scales_ptr + head_g * 16) = make_uint4(w4, q1, q2, q3);
  }
#endif
}
#endif  // HLSE_KERNEL_ATTEND_H64_SPLITKV_REDUCE

// ============================================================================
// 5. DSpark Non-Causal Block Attention + Fused Inverse-RoPE + MXFP8 Quant
//    (`dspark_attend_inv_quant_sm100`, 8 warps, 128 TMEM cols, 2 CTAs/SM, PDL)
// ============================================================================
#ifdef HLSE_KERNEL_DSPARK_ATTEND_INV_QUANT
extern "C" __global__ void __launch_bounds__(256, 2) dspark_attend_inv_quant_sm100(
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
    int64_t drafts,
    float scale) {
  // The attention sinks and RoPE inverse frequencies, model parameters no kernel of a step
  // writes: read before the wait.
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                          // 65,536 B
  uint8_t* s_q = s_k + 65536;                                       // 16,384 B
  uint8_t* s_p = s_q + 16384;                                       //  2,048 B
  float (*s_sc)[68] = reinterpret_cast<float (*)[68]>(s_p + 2048);  //  4,352 B (padded, 0-BC)
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 16);       //     32 B
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 4);      //      4 B

  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];
  __shared__ float s_inv[16];
  __shared__ uint32_t s_rescale_mask;
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
  __shared__ int64_t s_held[2][64];
  __shared__ uint8_t s_valid[2][64];

  const int tok = blockIdx.x;
  const int h0 = blockIdx.y * 16;
  const bool oob = (tok >= requests * drafts || h0 >= heads);
  const int req = tok / static_cast<int>(drafts);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);
  const uint32_t p_ready = smem_u32(&s_mbars[2]);

  // Pre-PDL-wait setup: SMEM init + immutable `sink`/`freq` preload overlap predecessor tail.
  float sink_pre = 0.0f;
  if (!oob && tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    sink_pre = __ldg(sink_ptr + h0 + tid);
  }
  if (!oob && tid == 32) {
    mbar_init(qk_done, 1);
    mbar_init(pv_done, 1);
    mbar_init(p_ready, 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  float freq_pre = (!oob && warp == 1) ? __ldg(freq_ptr + lane) : 0.0f;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (oob) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                 : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (warp == 1) {
    float s, c;
    dsv41_sincosf(static_cast<float>(ld_g_i32(block_pos_ptr + tok)) * freq_pre, &s, &c);
    s_cos[lane] = c;
    s_sin[lane] = -s;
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
          // A context row in no page (`NO_PAGE`) is no key.
          s_held[buf][rtid] = (pg < 0) ? 0
                                       : static_cast<int64_t>(pg) * page_size +
                                             (src % static_cast<int32_t>(page_size));
          s_valid[buf][rtid] = (pg < 0) ? 0u : 1u;
        } else {
          s_valid[buf][rtid] = 0u;
          s_held[buf][rtid] = 0;
        }
      } else {
        s_valid[buf][rtid] = (rtid < static_cast<int>(drafts)) ? 1u : 0u;
        s_held[buf][rtid] = static_cast<int64_t>(req) * drafts + rtid;
      }
    }
  };

  // Overlap warp 0 `tcgen05.alloc`, warp 1 `sincosf`, and warps 2..3 Block-0 key resolution,
  // then synchronize once before all 8 warps load Q with fused forward partial RoPE (`c8_q >= 56`).
  if (warp == 2 || warp == 3) {
    resolve_dspark_blk(0, 0, tid - 64);
  }
  __syncthreads();

  const __nv_bfloat16* qb = q_ptr + (static_cast<int64_t>(tok) * heads + h0) * 512;
  const int c8_q = tid & 63;
  const int tile_q = c8_q >> 3;
  const int c16_q = c8_q & 7;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int r = (it << 2) + (tid >> 6);
    uint4 b8 = ld_g_u4(reinterpret_cast<const uint4*>(qb + r * 512 + c8_q * 8));
    uint32_t u[4] = {b8.x, b8.y, b8.z, b8.w};
    uint32_t h[4];
    if (c8_q >= 56) {
      int pb = (c8_q - 56) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = bf16x2_u32_to_f2(u[j]);
        float c = s_cos[pb + j];
        float s = -s_sin[pb + j];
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
    *reinterpret_cast<uint4*>(s_q + tile_q * 2048 + sw128_off(r, c16_q)) =
        make_uint4(h[0], h[1], h[2], h[3]);
  }
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  constexpr uint32_t IDESC_QK = (4u << 24) | (2u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (2u << 17) | (1u << 15) | (1u << 4);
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

    // All 8 warps load & dequant MXFP8 keys (16 lanes/row coalesced, zero-BC rotated STS.128).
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
          const uint8_t* c_ptr;
          const uint8_t* s_ptr;
          if (is_ctx) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(
                draft_plane_ptr + plane_row(s_held[cur_buf][row], page_size, page_stride, width) + stage_off);
            c_ptr = base + hl * 32;
            s_ptr = base + 512 + hl;
          } else {
            c_ptr = bk_codes_ptr + s_held[cur_buf][row] * 512 + hl * 32;
            s_ptr = bk_scales_ptr + s_held[cur_buf][row] * 16 + hl;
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
          // Convert the four 16-byte chunks in their own order (static register operands), then
          // store them in the lane's rotated order.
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
      if (tid == 0) s_rescale_mask = 0u;
      mbar_wait(qk_done, ph);
      asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
      {
        uint32_t r[16];
        tcgen05_ld_x16(r, tmem + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (lane < 16) {
          int key = warp * 16 + lane;
#pragma unroll
          for (int h = 0; h < 16; ++h) s_sc[h][key] = __uint_as_float(r[h]);
        }
      }
      bar_sync_c();

      {
        int h = tid >> 3;
        int sl = tid & 7;
        float4 s0 = *reinterpret_cast<const float4*>(&s_sc[h][sl * 8 + 0]);
        float4 s1 = *reinterpret_cast<const float4*>(&s_sc[h][sl * 8 + 4]);
        float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        uint8_t vm[8];
        float mx = -1e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint8_t v = s_valid[cur_buf][sl * 8 + i];
          vm[i] = v;
          if (v) {
            sv[i] *= scale_log2;
            mx = fmaxf(mx, sv[i]);
          } else {
            sv[i] = -1e38f;
          }
        }
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d, 8));
        }
        float m_old = s_m[h];
        float m_new = fmaxf(m_old, mx);
        float psum = 0.0f;
        uint32_t p2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float p0 = vm[2 * i + 0] ? dsv41_fast_exp2(sv[2 * i + 0] - m_new) : 0.0f;
          float p1 = vm[2 * i + 1] ? dsv41_fast_exp2(sv[2 * i + 1] - m_new) : 0.0f;
          p2[i] = f2_to_half2_u32(p0, p1);
          psum += p0 + p1;
        }
        *reinterpret_cast<uint4*>(s_p + sw128_off(h, sl)) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, d, 8);
        }
        if (sl == 0) {
          float alpha = dsv41_fast_exp2(m_old - m_new);
          s_alpha[h] = alpha;
          s_m[h] = m_new;
          s_l[h] = s_l[h] * alpha + psum;
          if (alpha != 1.0f) atomicOr(&s_rescale_mask, 1u << h);
        }
      }
      bar_sync_c();

      if (blk > 0 && s_rescale_mask != 0u) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          uint32_t r[16];
          uint32_t addr = (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row;
          tcgen05_ld_x16(r, addr);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
          for (int h = 0; h < 16; ++h) {
            r[h] = __float_as_uint(__uint_as_float(r[h]) * s_alpha[h]);
          }
          tcgen05_st_x16(r, addr);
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
          uint64_t db = make_desc_sw128(smem_u32(s_q + t * 2048));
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
          uint32_t col = tmem + 16u + static_cast<uint32_t>(p * 16);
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

  // Single-pass epilogue reusing dead `s_k` (65,536 B) across all 256 threads.
  const int ss = lane >> 4;
  const int sr = lane & 15;
  if (tid < 16) {
    s_inv[tid] =
        (s_l[tid] > 0.0f) ? (1.0f / (s_l[tid] + __expf(sink_pre - s_m[tid] * kLn2))) : 0.0f;
  }
  if (warp < 4) {
    bar_sync_c();
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      uint32_t r[16];
      tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      int col = (p * 2 + ss) * 64 + warp * 16 + sr;
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        s_epi[h][col] = __float2bfloat16(__uint_as_float(r[h]) * s_inv[h]);
      }
    }
  }
  __syncthreads();
  __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k);
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    int idx = i * 256 + tid;
    int h = idx >> 6;
    int c8 = idx & 63;
    int64_t hg_idx = static_cast<int64_t>(tok) * heads + (h0 + h);
    uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[h][c8 * 8]);
    epilogue_inv_rope_quant_chunk(
        raw, c8, s_cos, s_sin, out_codes_ptr, out_scales_ptr, hg_idx);
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_DSPARK_ATTEND_INV_QUANT

// ============================================================================
// 6. 1-Token x 64-Head Native MQA 3-Stage DSpark Attention
//    (`dspark_attend_h64_k64_cuda`, 416 th, 1 CTA/SM, 225,280 B SMEM, 512 TMEM):
//    - Non-persistent `grid = [tokens, 1, 1]` (1 CTA per draft token across all 64
//      heads, eliminating `dspark_attend_grouped_sm100`'s 8x redundant KV reads).
//    - Overlaps 64 KiB coalesced 1D TMA `Q -> s_k1` (`L2::evict_first`) with TMEM
//      alloc, page-table metadata load, and Warps 0..3 `dsv41_sincosf`.
//    - Warps 4..11 load context window (`draft_plane_ptr`) + block-K (`bk_codes_ptr`)
//      into 3-stage `s_k[0..2]` with L2 prefetching of the next window block.
//    - Double-buffered `tcgen05_ld_x32` epilogue into dead `s_k0` + 12-warp coalesced
//      `STG.E.128` global flush.
// ============================================================================
#ifdef HLSE_KERNEL_DSPARK_ATTEND_H64_K64
namespace {

struct alignas(16) DsparkH64Meta {
  float s_cos[4][32];       // 512 B (replicated across 4 rows for `g4_stage_q_4w`)
  float s_sin[4][32];       // 512 B
  float s_sink[64];         // 256 B
  float s_freq[32];         // 128 B
  uint64_t s_gmask[3];      //  24 B
  uint64_t _pad0;           //   8 B
  uint64_t s_mbars[12];     //  96 B
  int32_t s_win_pg[4];      //  16 B
  int32_t s_req;            //   4 B
  int32_t s_pos;            //   4 B
  int32_t s_wstart;         //   4 B
  int32_t s_ctx_len;        //   4 B
  int32_t s_win_blocks;     //   4 B
  int32_t s_total_blocks;   //   4 B
  uint32_t s_tmem;          //   4 B
  uint32_t _pad1;           //   4 B
};
static_assert(sizeof(DsparkH64Meta) <= 2048, "DsparkH64Meta exceeds 2048 B");
static_assert(221184 + sizeof(DsparkH64Meta) <= 225280, "dspark_h64 SMEM exceeds 225,280 B");

constexpr uint32_t kDspMbKfull = 0u;     // 0..2 (count=8)
constexpr uint32_t kDspMbKemp = 3u;      // 3..5 (count=1, tcgen05_commit)
constexpr uint32_t kDspMbQkdone = 6u;    // 6    (count=1)
constexpr uint32_t kDspMbPvdone = 7u;    // 7    (count=1)
constexpr uint32_t kDspMbQdone = 8u;     // 8    (count=1, expect_tx)
constexpr uint32_t kDspMbSemp = 9u;      // 9    (count=4)
constexpr uint32_t kDspMbPfull = 10u;    // 10   (count=4)
constexpr uint32_t kDspMbQstaged = 11u;  // 11   (count=4)

}  // namespace

extern "C" __global__ void __launch_bounds__(416, 1) dspark_attend_h64_k64_cuda(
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
    int64_t tokens,
    int64_t width,
    int64_t pitch,
    int64_t page_stride,
    int64_t stage_off,
    int64_t drafts,
    float scale) {
  (void)requests;
  HLSE_PDL_CONSTANT(sink_ptr);
  HLSE_PDL_CONSTANT(freq_ptr);
  static_assert(
      DSV41_HEADS == 64 && DSV41_DIM == 512 && DSV41_TOPK == 0 && DSV41_ROPE_Q == 1,
      "dspark_attend_h64_k64_cuda requires HEADS=64, DIM=512, TOPK=0, ROPE_Q=1");

  constexpr int kBN = 64;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const bool in_bounds = (tok < static_cast<int32_t>(tokens));

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* const s_k0 = smem_raw;                                             // 65,536 B
  uint8_t* const s_k1 = s_k0 + 65536;                                         // 65,536 B
  uint8_t* const s_k2 = s_k1 + 65536;                                         // 65,536 B
  uint8_t* const s_q_tail = s_k2 + 65536;                                     // 16,384 B
  uint8_t* const s_p = s_q_tail + 16384;                                      //  8,192 B
  DsparkH64Meta* const meta = reinterpret_cast<DsparkH64Meta*>(smem_raw + 221184);

  const uint32_t mb_base = smem_u32(meta->s_mbars);
  auto mb_addr = [&](uint32_t idx) __attribute__((always_inline)) -> uint32_t {
    return mb_base + idx * 8u;
  };

  // Pre-PDL-wait prologue: preload immutable checkpoint constants and initialize mbarriers
  // on `tid == 384` so Warp 12 can launch the 64 KiB Q TMA immediately after the wait.
  float freq_pre = 0.0f;
  if (in_bounds && warp < 4) {
    freq_pre = __ldg(freq_ptr + lane);
  }
  if (in_bounds && tid < 64) {
    meta->s_sink[tid] = __ldg(sink_ptr + tid);
  }
  if (in_bounds && tid == 384) {
    mbar_init(mb_addr(kDspMbKfull + 0u), 8);
    mbar_init(mb_addr(kDspMbKfull + 1u), 8);
    mbar_init(mb_addr(kDspMbKfull + 2u), 8);
    mbar_init(mb_addr(kDspMbKemp + 0u), 1);
    mbar_init(mb_addr(kDspMbKemp + 1u), 1);
    mbar_init(mb_addr(kDspMbKemp + 2u), 1);
    mbar_init(mb_addr(kDspMbQkdone), 1);
    mbar_init(mb_addr(kDspMbPvdone), 1);
    mbar_init(mb_addr(kDspMbQdone), 1);
    mbar_init(mb_addr(kDspMbSemp), 4);
    mbar_init(mb_addr(kDspMbPfull), 4);
    mbar_init(mb_addr(kDspMbQstaged), 4);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }

  // Dependency wait: read step-written buffers & allocate TMEM strictly below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  if (!in_bounds) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  // Launch 64 KiB 1D TMA `Q -> s_k1` (`L2::evict_first`) immediately on `tid == 384`,
  // overlapping HBM flight with TMEM alloc (warp 0), metadata load (tid 32), and trig (warps 0..3).
  if (tid == 384) {
    uint64_t q_l2_policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q_l2_policy));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(mb_addr(kDspMbQdone)), "r"(65536u));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;"
        :
        : "r"(smem_u32(s_k1)),
          "l"(q_ptr + static_cast<int64_t>(tok) * 64 * 512),
          "r"(65536u),
          "r"(mb_addr(kDspMbQdone)),
          "l"(q_l2_policy)
        : "memory");
  }
  if (warp == 0) {
    uint32_t a = smem_u32(&meta->s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    const int32_t r0 = tok / static_cast<int32_t>(drafts);
    const int32_t p0 = ld_g_i32(block_pos_ptr + tok);
    const int32_t anchor = ld_g_i32(anchor_pos_ptr + r0);
    const int32_t ctx_len = max(0, min(anchor, static_cast<int32_t>(DSV41_WINDOW)));
    const int32_t ctx_start = anchor - ctx_len;
    const int32_t ctx_blks = (ctx_len + kBN - 1) / kBN;
    meta->s_req = r0;
    meta->s_pos = p0;
    meta->s_wstart = ctx_start;
    meta->s_ctx_len = ctx_len;
    meta->s_win_blocks = ctx_blks;
    meta->s_total_blocks = ctx_blks + 1;
    const int32_t* tbl0 = tables_ptr + static_cast<int64_t>(r0) * pitch;
    const int32_t p0_pg = ctx_start / DSV41_PAGE;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t pgi = p0_pg + k;
      meta->s_win_pg[k] = (pgi < pitch) ? ld_g_i32(tbl0 + pgi) : -1;
    }
  }
  if (warp < 4) {
    const int32_t p0 = ld_g_i32(block_pos_ptr + tok);
    float pos_f = static_cast<float>(max(0, p0));
    float s, c;
    dsv41_sincosf(pos_f * freq_pre, &s, &c);
    meta->s_cos[warp][lane] = c;
    meta->s_sin[warp][lane] = -s;
  }
  __syncthreads();

  const uint32_t tmem = meta->s_tmem;
  const int32_t wstart = meta->s_wstart;
  const int32_t ctx_len = meta->s_ctx_len;
  const int32_t win_blocks = meta->s_win_blocks;
  const int32_t nb = meta->s_total_blocks;
  const int32_t* const req_table = tables_ptr + static_cast<int64_t>(meta->s_req) * pitch;
  const int32_t win_base_pg = wstart / DSV41_PAGE;
  constexpr uint32_t IDESC_QK = (4u << 24) | (8u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV_W = (4u << 24) | (32u << 17) | (1u << 16) | (1u << 4);

  if (warp >= 4 && warp < 12) {
    const int ptid = tid - 128;
    const int pw = ptid >> 5;
    const int hw = ptid >> 4;
    const int hl = ptid & 15;
    const int k_tile = hl >> 1;
    const int k_c16 = (hl & 1) << 2;
    const int r_base = hw * 4;
    const int rot = k_tile & 3;
    int buf = 0;
    uint32_t kemp_ph_mask = 0u;
    bool qstaged_waited = false;

    for (int32_t bi = 0; bi < nb; ++bi) {
      uint8_t row_v = 0u;
      int32_t row_pg = 0;
      int32_t row_off = 0;
      const bool is_dspark_bk = (bi >= win_blocks);
      if (is_dspark_bk) {
        if (hl < 4 && (r_base + hl) < static_cast<int32_t>(drafts)) {
          row_v = 1u;
        }
      } else if (hl < 4) {
        const int32_t off = bi * kBN + r_base + hl;
        if (off < ctx_len) {
          const int32_t src = wstart + off;
          const int32_t pgi = src / DSV41_PAGE;
          const int32_t rel = pgi - win_base_pg;
          const int32_t pg =
              (static_cast<uint32_t>(rel) < 4u)
                  ? meta->s_win_pg[rel]
                  : ((static_cast<uint32_t>(pgi) < static_cast<uint32_t>(pitch))
                         ? ld_g_i32(req_table + pgi)
                         : -1);
          if (pg >= 0) {
            row_v = 1u;
            row_pg = pg;
            row_off = src % DSV41_PAGE;
          }
        }
      }

      uint4 pa[4], pb[4];
      uint8_t sc[4];
      bool vv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rk = (rot + k) & 3;
        const int src_lane = (lane & 16) + rk;
        const uint32_t v_k = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_v), src_lane);
        const int32_t pg_k = __shfl_sync(0xFFFFFFFFu, row_pg, src_lane);
        const int32_t off_k = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
        vv[k] = (v_k != 0u);
        pa[k] = make_uint4(0u, 0u, 0u, 0u);
        pb[k] = make_uint4(0u, 0u, 0u, 0u);
        sc[k] = 0;
        if (vv[k]) {
          if (is_dspark_bk) {
            const int64_t bk_row = static_cast<int64_t>(meta->s_req) * drafts + (r_base + rk);
            const uint8_t* c_ptr = bk_codes_ptr + bk_row * 512 + hl * 32;
            pa[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(c_ptr));
            pb[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(c_ptr + 16));
            sc[k] = ld_g_u8(bk_scales_ptr + bk_row * 16 + hl);
          } else {
            const int64_t prow =
                static_cast<int64_t>(pg_k) * page_stride + static_cast<int64_t>(off_k) * width;
            const uint8_t* b =
                reinterpret_cast<const uint8_t*>(draft_plane_ptr + prow + stage_off);
            pa[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32));
            pb[k] = ld_g_kv_u4(reinterpret_cast<const uint4*>(b + hl * 32 + 16));
            sc[k] = ld_g_u8(b + 512 + hl);
          }
        }
      }
      // Prefetch next context window block's 528 B MXFP8 rows into L2.
      if (bi + 1 < win_blocks && hl < 4) {
        const int32_t noff = (bi + 1) * kBN + r_base + hl;
        if (noff < ctx_len) {
          const int32_t nsrc = wstart + noff;
          const int32_t npgi = nsrc / DSV41_PAGE;
          const int32_t nrel = npgi - win_base_pg;
          const int32_t npg =
              (static_cast<uint32_t>(nrel) < 4u)
                  ? meta->s_win_pg[nrel]
                  : ((static_cast<uint32_t>(npgi) < static_cast<uint32_t>(pitch))
                         ? ld_g_i32(req_table + npgi)
                         : -1);
          if (npg >= 0) {
            const int64_t nprow = static_cast<int64_t>(npg) * page_stride +
                                  static_cast<int64_t>(nsrc % DSV41_PAGE) * width;
            const uint8_t* nb_ptr =
                reinterpret_cast<const uint8_t*>(draft_plane_ptr + nprow + stage_off);
            prefetch_kv_l2(nb_ptr);
            prefetch_kv_l2(nb_ptr + 128);
            prefetch_kv_l2(nb_ptr + 256);
            prefetch_kv_l2(nb_ptr + 384);
            prefetch_kv_l2(nb_ptr + 512);
          }
        }
      }
      if (bi >= 1 && !qstaged_waited) {
        if (lane == 0) mbar_wait(mb_addr(kDspMbQstaged), 0u);
        __syncwarp();
        qstaged_waited = true;
      }
      if (bi >= 3) {
        if (lane == 0) {
          mbar_wait(
              mb_addr(kDspMbKemp + static_cast<uint32_t>(buf)), (kemp_ph_mask >> buf) & 1u);
        }
        __syncwarp();
        kemp_ph_mask ^= (1u << buf);
      }
      {
        const uint32_t b = __ballot_sync(0xFFFFFFFFu, (hl < 4) && (row_v != 0u));
        if (lane == 0) {
          reinterpret_cast<uint8_t*>(&meta->s_gmask[buf])[pw] =
              static_cast<uint8_t>((b & 0xFu) | ((b >> 12) & 0xF0u));
        }
      }
      uint8_t* const dst_tile = s_k0 + (static_cast<uint32_t>(buf) << 16) + k_tile * 8192;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int row = r_base + ((rot + k) & 3);
        if (!vv[k]) {
          uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + s)) = z;
          }
        } else {
          __half2 sh = __half2half2(e8m0_to_h(sc[k]));
          uint4 pks[2] = {pa[k], pb[k]};
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            uint32_t w[4] = {pks[sub].x, pks[sub].y, pks[sub].z, pks[sub].w};
            __half2 o2[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o2[2 * j] = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 65535u)), sh);
              o2[2 * j + 1] = __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
            }
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2)) =
                *reinterpret_cast<const uint4*>(&o2[0]);
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16 + sub * 2 + 1)) =
                *reinterpret_cast<const uint4*>(&o2[4]);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(mb_addr(kDspMbKfull + static_cast<uint32_t>(buf)));
      }
      buf = (buf == 2) ? 0 : (buf + 1);
    }
  } else if (warp == 12) {
    int buf = 0;
    uint32_t kf_ph_mask = 0u;
    uint32_t semp_ph = 0u;
    uint32_t pfull_ph = 0u;

    if (lane == 0) {
      mbar_wait(mb_addr(kDspMbQstaged), 0u);
      mbar_wait(mb_addr(kDspMbKfull + 0u), 0u);
    }
    __syncwarp();
    kf_ph_mask ^= 1u;
    if (elect_one()) {
      g4_issue_qk(tmem, s_k0, s_q_tail, IDESC_QK, mb_addr(kDspMbQkdone));
    }

    for (int32_t bi = 0; bi < nb; ++bi) {
      const int next_buf = (buf == 2) ? 0 : (buf + 1);
      uint8_t* const cur_sk = s_k0 + (static_cast<uint32_t>(buf) << 16);
      bool qk_next_issued = false;

      if (bi + 1 < nb) {
        if (lane == 0) mbar_wait(mb_addr(kDspMbSemp), semp_ph);
        __syncwarp();
        semp_ph ^= 1u;
        uint32_t ready = 0u;
        if (lane == 0) {
          uint32_t fb = mb_addr(kDspMbKfull + static_cast<uint32_t>(next_buf));
          uint32_t fph = (kf_ph_mask >> next_buf) & 1u;
          asm volatile(
              "{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; "
              "selp.b32 %0, 1, 0, q; }"
              : "=r"(ready)
              : "r"(fb), "r"(fph)
              : "memory");
        }
        ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
        if (ready != 0u) {
          kf_ph_mask ^= (1u << next_buf);
          if (elect_one()) {
            g4_issue_qk(
                tmem, s_k0 + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
                mb_addr(kDspMbQkdone));
          }
          qk_next_issued = true;
        }
      }

      if (lane == 0) mbar_wait(mb_addr(kDspMbPfull), pfull_ph);
      __syncwarp();
      pfull_ph ^= 1u;
      if (elect_one()) {
        g4_tcgen05_fence_after();
        uint64_t dp = make_desc_sw128(smem_u32(s_p));
        int acc_o = (bi > 0) ? 1 : 0;
        uint64_t dv0 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 0 * 8192));
        uint64_t dv1 = make_desc_sw128_lbo8k(smem_u32(cur_sk + 4 * 8192));
        uint32_t col0 = tmem + 0u;
        uint32_t col1 = col0 + (16u << 16);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          int af = (k > 0) ? 1 : acc_o;
          tcgen05_mma_f16(col0, dp + k * 2, dv0 + k * 128, IDESC_PV_W, af);
          tcgen05_mma_f16(col1, dp + k * 2, dv1 + k * 128, IDESC_PV_W, af);
        }
        tcgen05_commit(mb_addr(kDspMbKemp + static_cast<uint32_t>(buf)));
        tcgen05_commit(mb_addr(kDspMbPvdone));
      }

      if (bi + 1 < nb && !qk_next_issued) {
        if (lane == 0) {
          mbar_wait(
              mb_addr(kDspMbKfull + static_cast<uint32_t>(next_buf)),
              (kf_ph_mask >> next_buf) & 1u);
        }
        __syncwarp();
        kf_ph_mask ^= (1u << next_buf);
        if (elect_one()) {
          g4_issue_qk(
              tmem, s_k0 + (static_cast<uint32_t>(next_buf) << 16), s_q_tail, IDESC_QK,
              mb_addr(kDspMbQkdone));
        }
      }
      buf = next_buf;
    }
  } else {
    // 4 Consumer warps: stage coalesced TMA `Q` (`s_k1 -> s_k2 -> TMEM + s_q_tail`),
    // run exact FP32 online softmax + `O` rescale, and double-buffer `tcgen05_ld_x32`
    // into dead `s_k0` for 12-warp coalesced `STG.E.128` global flush.
    if (lane == 0) mbar_wait(mb_addr(kDspMbQdone), 0u);
    bar_sync_c();
    g4_stage_q_4w(s_k1, s_k2, s_q_tail, tmem, tid, warp, lane, 4, meta->s_cos, meta->s_sin);
    if (lane == 0) mbar_arrive(mb_addr(kDspMbQstaged));

    const float scale_log2 = scale * kLog2e;
    const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
    const int h = lane & 15;
    const int half = lane >> 4;
    const int gh = warp * 16 + h;
    float my_m = -1e30f;
    float my_l = 0.0f;
    int buf = 0;
    uint32_t qk_ph = 0u;
    uint32_t pv_ph = 0u;

    for (int32_t bi = 0; bi < nb; ++bi) {
      if (lane == 0) mbar_wait(mb_addr(kDspMbQkdone), qk_ph);
      __syncwarp();
      qk_ph ^= 1u;
      g4_tcgen05_fence_after();

      uint32_t s_my[32];
      {
        uint32_t s_hi[32];
        tcgen05_ld_x32(s_my, tmem + 448u + warp_row);
        tcgen05_ld_x32(s_hi, tmem + 480u + warp_row);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        g4_tcgen05_fence_before();
        if (bi + 1 < nb && lane == 0) {
          mbar_arrive(mb_addr(kDspMbSemp));
        }
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          uint32_t xfer = __shfl_xor_sync(0xFFFFFFFFu, s_hi[n], 16);
          if (half == 1) s_my[n] = xfer;
        }
      }

      uint32_t gm32 = reinterpret_cast<const uint32_t*>(&meta->s_gmask[buf])[half];
      float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
      if (__all_sync(0xFFFFFFFFu, gm32 == 0xFFFFFFFFu)) {
#pragma unroll
        for (int n = 0; n < 32; n += 4) {
          m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
          m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
          m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
          m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
        }
      } else {
#pragma unroll
        for (int n = 0; n < 32; n += 4) {
          if (!(gm32 & (1u << (n + 0)))) s_my[n + 0] = 0xFF800000u;
          if (!(gm32 & (1u << (n + 1)))) s_my[n + 1] = 0xFF800000u;
          if (!(gm32 & (1u << (n + 2)))) s_my[n + 2] = 0xFF800000u;
          if (!(gm32 & (1u << (n + 3)))) s_my[n + 3] = 0xFF800000u;
          m0 = fmaxf(m0, __uint_as_float(s_my[n + 0]));
          m1 = fmaxf(m1, __uint_as_float(s_my[n + 1]));
          m2 = fmaxf(m2, __uint_as_float(s_my[n + 2]));
          m3 = fmaxf(m3, __uint_as_float(s_my[n + 3]));
        }
      }
      float mx_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
      mx_raw = fmaxf(mx_raw, __shfl_xor_sync(0xFFFFFFFFu, mx_raw, 16));
      float mx = (mx_raw > -1e37f) ? (mx_raw * scale_log2) : -1e38f;
      float m_new = fmaxf(my_m, mx);
      float neg_m_new = -m_new;
      float my_al =
          (bi == 0) ? 0.0f : ((m_new == my_m) ? 1.0f : g4_fast_exp2(my_m + neg_m_new));
      const bool do_res = __any_sync(0xFFFFFFFFu, (bi > 0 && my_al != 1.0f));
      const uint64_t al2 = (static_cast<uint64_t>(__float_as_uint(my_al)) << 32) |
                           static_cast<uint64_t>(__float_as_uint(my_al));
      const uint64_t sc2 = (static_cast<uint64_t>(__float_as_uint(scale_log2)) << 32) |
                           static_cast<uint64_t>(__float_as_uint(scale_log2));
      const uint64_t nm2 = (static_cast<uint64_t>(__float_as_uint(neg_m_new)) << 32) |
                           static_cast<uint64_t>(__float_as_uint(neg_m_new));

      float ps0 = 0.0f, ps1 = 0.0f, ps2 = 0.0f, ps3 = 0.0f;
#pragma unroll
      for (int c16 = 0; c16 < 4; ++c16) {
        __half2 p2[4];
        const int b0 = c16 * 8;
        uint64_t s2_0 = (static_cast<uint64_t>(s_my[b0 + 1]) << 32) | s_my[b0 + 0];
        uint64_t s2_1 = (static_cast<uint64_t>(s_my[b0 + 3]) << 32) | s_my[b0 + 2];
        uint64_t s2_2 = (static_cast<uint64_t>(s_my[b0 + 5]) << 32) | s_my[b0 + 4];
        uint64_t s2_3 = (static_cast<uint64_t>(s_my[b0 + 7]) << 32) | s_my[b0 + 6];
        asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_0) : "l"(sc2), "l"(nm2));
        asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_1) : "l"(sc2), "l"(nm2));
        asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_2) : "l"(sc2), "l"(nm2));
        asm("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s2_3) : "l"(sc2), "l"(nm2));
        float q0 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0)));
        float q1 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_0 >> 32)));
        float q2 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1)));
        float q3 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_1 >> 32)));
        float q4 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2)));
        float q5 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_2 >> 32)));
        float q6 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3)));
        float q7 = g4_fast_exp2(__uint_as_float(static_cast<uint32_t>(s2_3 >> 32)));
        p2[0] = __floats2half2_rn(q0, q1);
        p2[1] = __floats2half2_rn(q2, q3);
        p2[2] = __floats2half2_rn(q4, q5);
        p2[3] = __floats2half2_rn(q6, q7);
        ps0 += q0 + q1;
        ps1 += q2 + q3;
        ps2 += q4 + q5;
        ps3 += q6 + q7;
        const uint32_t* p2u = reinterpret_cast<const uint32_t*>(p2);
        s_my[c16 * 4 + 0] = p2u[0];
        s_my[c16 * 4 + 1] = p2u[1];
        s_my[c16 * 4 + 2] = p2u[2];
        s_my[c16 * 4 + 3] = p2u[3];
      }
      float psum = (ps0 + ps1) + (ps2 + ps3);
      psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 16);
      my_m = m_new;
      my_l = fmaf(my_l, my_al, psum);

      if (bi > 0) {
        if (lane == 0) mbar_wait(mb_addr(kDspMbPvdone), pv_ph);
        __syncwarp();
        pv_ph ^= 1u;
        g4_tcgen05_fence_after();
      }

      const int c16_base = half * 4;
#pragma unroll
      for (int c16 = 0; c16 < 4; ++c16) {
        *reinterpret_cast<uint4*>(s_p + sw128_off(gh, c16_base + c16)) = make_uint4(
            s_my[c16 * 4 + 0], s_my[c16 * 4 + 1], s_my[c16 * 4 + 2], s_my[c16 * 4 + 3]);
      }

      if (do_res) {
        uint32_t rv0[32], rv1[32];
        tcgen05_ld_x32(rv0, tmem + 0u + warp_row);
#pragma unroll 1
        for (int c = 0; c < 256; c += 64) {
          const uint32_t col0 = tmem + 0u + static_cast<uint32_t>(c) + warp_row;
          const uint32_t col1 = col0 + 32u;
          tcgen05_ld_x32(rv1, col1);
          asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
          for (int j = 0; j < 32; j += 2) {
            uint64_t pair = (static_cast<uint64_t>(rv0[j + 1]) << 32) | rv0[j];
            asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
            rv0[j] = static_cast<uint32_t>(pair);
            rv0[j + 1] = static_cast<uint32_t>(pair >> 32);
          }
          tcgen05_st_x32(rv0, col0);
          if (c + 64 < 256) {
            tcgen05_ld_x32(rv0, col0 + 64u);
          }
#pragma unroll
          for (int j = 0; j < 32; j += 2) {
            uint64_t pair = (static_cast<uint64_t>(rv1[j + 1]) << 32) | rv1[j];
            asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(pair) : "l"(al2));
            rv1[j] = static_cast<uint32_t>(pair);
            rv1[j + 1] = static_cast<uint32_t>(pair >> 32);
          }
          tcgen05_st_x32(rv1, col1);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;");
      }
      g4_tcgen05_fence_before();

      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(mb_addr(kDspMbPfull));
      }
      buf = (buf == 2) ? 0 : (buf + 1);
    }

    if (lane == 0) mbar_wait(mb_addr(kDspMbPvdone), pv_ph);
    __syncwarp();
    g4_tcgen05_fence_after();

    uint4 (*s_epi_codes)[32] = reinterpret_cast<uint4 (*)[32]>(s_k0);
    uint64_t (*s_epi_scales)[2] = reinterpret_cast<uint64_t (*)[2]>(s_k0 + 32768);
    const float sink_val = meta->s_sink[gh];
    const float inv_l =
        (my_l > 0.0f) ? (1.0f / (my_l + __expf(sink_val - my_m * kLn2))) : 0.0f;
    const int sc_base = half * 8;
    uint64_t ec_pack = 0ull;

    uint32_t rv_cur[32], rv_nxt[32];
    tcgen05_ld_x32(rv_cur, tmem + 0u + warp_row);
    auto quant_stage_cg = [&](uint32_t (&rv)[32], int cg) __attribute__((always_inline)) {
      const int sc_idx = sc_base + cg;
      float* fv = reinterpret_cast<float*>(rv);
      float amax = 1e-4f;
      if (sc_idx >= 14) {
        const int pb = (sc_idx - 14) * 16;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
          float x0 = fv[2 * p + 0] * inv_l;
          float x1 = fv[2 * p + 1] * inv_l;
          __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
          float2 f = __bfloat1622float2(b2);
          float c = meta->s_cos[0][pb + p];
          float neg_s = meta->s_sin[0][pb + p];
          __nv_bfloat162 r2 =
              __floats2bfloat162_rn(f.x * c - f.y * neg_s, f.x * neg_s + f.y * c);
          float2 rf = __bfloat1622float2(r2);
          fv[2 * p + 0] = rf.x;
          fv[2 * p + 1] = rf.y;
          amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
        }
      } else {
#pragma unroll
        for (int p = 0; p < 16; ++p) {
          float x0 = fv[2 * p + 0] * inv_l;
          float x1 = fv[2 * p + 1] * inv_l;
          __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
          float2 f = __bfloat1622float2(b2);
          fv[2 * p + 0] = f.x;
          fv[2 * p + 1] = f.y;
          amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
      const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
      const float inv = dsv41_inv_e8m0(ec);
      ec_pack |= static_cast<uint64_t>(ec) << (cg * 8);
      uint32_t pk[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const uint16_t lo = dsv41_pack_e4m3x2(fv[4 * p + 0] * inv, fv[4 * p + 1] * inv);
        const uint16_t hi = dsv41_pack_e4m3x2(fv[4 * p + 2] * inv, fv[4 * p + 3] * inv);
        pk[p] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
      const int c16_0 = sc_idx * 2;
      s_epi_codes[gh][c16_0 ^ (gh & 15)] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      s_epi_codes[gh][(c16_0 + 1) ^ (gh & 15)] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    };

#pragma unroll 1
    for (int cg = 0; cg < 8; cg += 2) {
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      tcgen05_ld_x32(rv_nxt, tmem + static_cast<uint32_t>((cg + 1) * 32) + warp_row);
      quant_stage_cg(rv_cur, cg);
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      if (cg + 2 < 8) {
        tcgen05_ld_x32(rv_cur, tmem + static_cast<uint32_t>((cg + 2) * 32) + warp_row);
      }
      quant_stage_cg(rv_nxt, cg + 1);
    }
    s_epi_scales[gh][half] = ec_pack;
    g4_tcgen05_fence_before();
  }

  __syncthreads();
  {
    const uint4 (*s_epi_codes)[32] = reinterpret_cast<const uint4 (*)[32]>(s_k0);
    const uint4* s_epi_scales_u4 = reinterpret_cast<const uint4*>(s_k0 + 32768);
    if (warp < 12) {
      const int64_t tok_base = static_cast<int64_t>(tok) * 64;
      for (int idx = tid; idx < 2048; idx += 384) {
        const int gh = idx >> 5;
        const int c16 = idx & 31;
        *reinterpret_cast<uint4*>(out_codes_ptr + (tok_base + gh) * 512 + c16 * 16) =
            s_epi_codes[gh][c16 ^ (gh & 15)];
      }
    }
    if (tid < 64) {
#if DSV41_O_SCALE_MN_U32
      uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(out_scales_ptr);
      const int64_t aligned_m = (tokens + 127) & ~127LL;
      const uint4 w = s_epi_scales_u4[tid];
      const int64_t base_k = static_cast<int64_t>(tid) * 4;
      sc_u32[(base_k + 0) * aligned_m + tok] = w.x;
      sc_u32[(base_k + 1) * aligned_m + tok] = w.y;
      sc_u32[(base_k + 2) * aligned_m + tok] = w.z;
      sc_u32[(base_k + 3) * aligned_m + tok] = w.w;
      if (tok == 0) {
        for (int64_t p = tokens; p < aligned_m; ++p) {
          sc_u32[(base_k + 0) * aligned_m + p] = 0x7F7F7F7Fu;
          sc_u32[(base_k + 1) * aligned_m + p] = 0x7F7F7F7Fu;
          sc_u32[(base_k + 2) * aligned_m + p] = 0x7F7F7F7Fu;
          sc_u32[(base_k + 3) * aligned_m + p] = 0x7F7F7F7Fu;
        }
      }
#else
      *reinterpret_cast<uint4*>(out_scales_ptr + (static_cast<int64_t>(tok) * 64 + tid) * 16) =
          s_epi_scales_u4[tid];
#endif
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" : : "r"(tmem));
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}
#endif  // HLSE_KERNEL_DSPARK_ATTEND_H64_K64
