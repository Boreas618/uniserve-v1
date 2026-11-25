// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a `tcgen05.mma.cta_group::1.kind::f16` Sparse MXFP8 + NVFP4
// Attention with fused inverse partial-RoPE + per-32 MXFP8 quantization:
//   - dsv41_attend_cuda (16 heads/CTA, 4 warps, 128 TMEM cols): optimal for low-BS
//     (`tokens <= 8`) where 2 CTAs/token × 10 splits saturates SMs, and non-32-head geometry.
//   - dsv41_attend_h32_cuda (32 heads/CTA, 8 warps, 256 TMEM cols, persistent 2 CTAs/SM):
//     eliminates 2x redundant KV HBM loads/dequants across BS=8..128 and computes single-shot
//     32-head P@V into persistent TMEM `O_acc`.
//   - Both `PARTS == 1` epilogues support `DSV41_FUSE_QUANT=1`, fusing inverse RoPE + per-32
//     MXFP8 quantization directly out of shared memory (bit-exact with standalone
//     `rope_heads_inv_quant_sm100`, eliminating the `[M, 32, 512]` BF16 round-trip).
//   - dsv41_attend_reduce_inv_quant_cuda fuses split-K reduction + inverse RoPE + MXFP8 quant
//     when `DSV41_PARTS > 1` (bit-exact with `attend_reduce -> BF16 -> rope_heads_inv_quant`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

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

namespace {

constexpr int kBlockN = 64;

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xFFu;
  exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float dsv41_yarn_freq(
    float freq, int pair, float factor, float low, float high) {
  float ramp = fminf(
      fmaxf(__fdiv_rn(__fsub_rn(static_cast<float>(pair), low), __fsub_rn(high, low)), 0.0f),
      1.0f);
  float smooth = __fsub_rn(1.0f, ramp);
  return __fadd_rn(
      __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)), __fmul_rn(freq, smooth));
}

#if defined(EVOSERVE_KERNEL_ATTEND) || defined(EVOSERVE_KERNEL_ATTEND_H32) || \
    defined(EVOSERVE_KERNEL_ATTEND_G4) || defined(EVOSERVE_KERNEL_DSPARK_ATTEND_INV_QUANT)

constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;

__device__ __forceinline__ float dsv41_fast_exp2(float x) {
  float r;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void bar_sync_c() {
  asm volatile("bar.sync 1, 128;" : : : "memory");
}

__device__ __forceinline__ void bar_sync_p() {
  asm volatile("bar.sync 2, 128;" : : : "memory");
}

__device__ __forceinline__ bool same_req_table(
    const int32_t* __restrict__ t0,
    const int32_t* __restrict__ t1,
    int32_t max_pos,
    int64_t pitch) {
  int32_t last_pg = min(max_pos / DSV41_PAGE, static_cast<int32_t>(pitch) - 1);
  if (last_pg < 0) return true;
  if (__ldg(t0) != __ldg(t1)) return false;
  if (__ldg(t0 + last_pg) != __ldg(t1 + last_pg)) return false;
  if (last_pg > 0 && __ldg(t0 + last_pg - 1) != __ldg(t1 + last_pg - 1)) return false;
  if (last_pg > 2 && __ldg(t0 + (last_pg >> 1)) != __ldg(t1 + (last_pg >> 1))) return false;
  return true;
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

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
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

__device__ __forceinline__ void tcgen05_ld_x16(uint32_t r[16], uint32_t addr) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15])
      : "r"(addr));
}

__device__ __forceinline__ void tcgen05_st_x16(const uint32_t r[16], uint32_t addr) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 "
      "[%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n"
      : : "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
          "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]),
          "r"(r[15]), "r"(addr));
}

__device__ __forceinline__ void tcgen05_ld_x32(uint32_t r[32], uint32_t addr) {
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

__device__ __forceinline__ __half2 dequant_e2m1x2_h2(uint8_t byte) {
  __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  return *reinterpret_cast<const __half2*>(&h2);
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

__device__ __forceinline__ int32_t find_request(
    const int32_t* __restrict__ offsets, int32_t requests, int32_t token) {
  int32_t lo = 0;
  int32_t hi = requests - 1;
  while (lo < hi) {
    int32_t mid = (lo + hi + 1) >> 1;
    if (offsets[mid] <= token) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Note: `out_valid` and `out_held` point to CTA shared memory; omit `__restrict__`
// so barriers across loop iterations cannot be misordered.
__device__ __forceinline__ void resolve_block_keys(
    int32_t block,
    int32_t win_blocks,
    int32_t win_len,
    int32_t win_start,
    int32_t n_entries,
    bool writes,
    const int32_t* __restrict__ listed,
    const int32_t* __restrict__ req_table,
    int64_t page_stride,
    int64_t width,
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
        int32_t pg = __ldg(req_table + (src / DSV41_PAGE));
        h = static_cast<int64_t>(pg) * page_stride + static_cast<int64_t>(src % DSV41_PAGE) * width;
        v = true;
      }
    } else if constexpr (DSV41_TOPK > 0) {
      int32_t off = (block - win_blocks) * kBlockN + tid;
      if (off < n_entries && writes) {
        int32_t grp = __ldg(listed + off);
        if (grp >= 0) {
          int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
          int32_t pg = __ldg(req_table + (src / DSV41_PAGE));
          h = static_cast<int64_t>(pg) * page_stride + static_cast<int64_t>(src % DSV41_PAGE) * width;
          v = true;
        }
      }
    }
    out_valid[tid] = v ? 1 : 0;
    out_held[tid] = h;
  }
}

__device__ __forceinline__ void epilogue_inv_rope_quant_chunk(
    uint4 raw,
    int c8_idx,
    const float* s_cos,
    const float* s_sin,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    int64_t head_g) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 1e-4f;
  if (c8_idx >= 56) {
    int pb = (c8_idx - 56) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float c = s_cos[pb + j];
      float neg_s = s_sin[pb + j];
      float2 f = __bfloat1622float2(b2[j]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * neg_s, f.x * neg_s + f.y * c);
      float2 rf = __bfloat1622float2(r2);
      v[2 * j + 0] = rf.x;
      v[2 * j + 1] = rf.y;
      amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b2[j]);
      v[2 * j + 0] = f.x;
      v[2 * j + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = 1.0f / __uint_as_float(static_cast<uint32_t>(exp_code) << 23);
  uint16_t packed[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    packed[j] = dsv41_pack_e4m3x2(v[2 * j + 0] * inv_scale, v[2 * j + 1] * inv_scale);
  }
  reinterpret_cast<uint2*>(out_codes)[head_g * 64 + c8_idx] =
      *reinterpret_cast<const uint2*>(packed);
  if ((c8_idx & 3) == 0) {
    out_scales[head_g * 16 + (c8_idx >> 2)] = exp_code;
  }
}

#endif  // EVOSERVE_KERNEL_ATTEND || EVOSERVE_KERNEL_ATTEND_H32

}  // namespace

// ============================================================================
// 1. 16-head/CTA `dsv41_attend_cuda` (optimal at BS=1 and non-32-head shapes)
// ============================================================================
#ifdef EVOSERVE_KERNEL_ATTEND
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_attend_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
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
#if DSV41_FUSE_QUANT
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
#endif
  __shared__ int64_t s_held[2][kBlockN];
  __shared__ uint8_t s_valid[2][kBlockN];
  __shared__ int32_t s_meta[4];

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    int32_t req =
        find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(token));
    int32_t slot = slots_ptr[token];
    int32_t writes = (slot >= 0) ? 1 : 0;
    int32_t pos = positions_ptr[token];
    if (pos < 0 || !writes) pos = 0;
    s_meta[0] = req;
    s_meta[1] = pos;
    s_meta[2] = writes;
  }
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }
  if (tid == 32) {
    mbar_init(smem_u32(&s_mbars[0]), 1);
    mbar_init(smem_u32(&s_mbars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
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
      sincosf(pos_f * freq, &s, &c);
      s_cos[lane] = c;
      s_sin[lane] = -s;
    }
  }
#endif

  const __nv_bfloat16* q_base = q_ptr + (token * DSV41_HEADS + head_grp * 16) * DSV41_DIM;
  for (int i = tid; i < 16 * 64; i += 128) {
    int r = i >> 6;
    int c8 = i & 63;
    int tile = c8 >> 3;
    int c16 = c8 & 7;
    uint4 b8 = *reinterpret_cast<const uint4*>(q_base + r * 512 + c8 * 8);
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&b8);
    __half2 h2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(bf2[j]);
      h2[j] = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(s_q + tile * 2048 + sw128_off(r, c16)) =
        *reinterpret_cast<const uint4*>(h2);
  }
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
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

  const int32_t* __restrict__ listed = list_ptr + token * DSV41_TOPK;
  const int32_t* __restrict__ req_table = tables_ptr + static_cast<int64_t>(req) * pitch;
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
  if (b_start < b_end) {
    resolve_block_keys(
        b_start, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, page_stride, width, s_valid[0],
        s_held[0], tid);
    __syncthreads();
  }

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
          win_plane_ptr + s_held[cur_buf][k_pair] + window_off);
      const uint4* c4 = reinterpret_cast<const uint4*>(base + k_half * 256);
      uint2 sc8 = __ldg(reinterpret_cast<const uint2*>(base + 512 + k_half * 8));
      uint4 pks[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) pks[i] = __ldg(c4 + i);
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
            __half2 o2[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o2[2 * j + 0] =
                  __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 0xFFFFu)), sh);
              o2[2 * j + 1] =
                  __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
            }
            int c16 = g * 4 + sub * 2;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 0)) =
                *reinterpret_cast<const uint4*>(&o2[0]);
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 1)) =
                *reinterpret_cast<const uint4*>(&o2[4]);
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
            src_plane_ptr + s_held[cur_buf][k_pair] + entry_off);
        const uint4* p4 = reinterpret_cast<const uint4*>(base + k_half * 128);
        sc16 = __ldg(reinterpret_cast<const uint4*>(base + 256 + k_half * 16));
#pragma unroll
        for (int i = 0; i < 8; ++i) pks[i] = __ldg(p4 + i);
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
            int c16 = q * 4 + pr * 2;
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 0)) =
                *reinterpret_cast<const uint4*>(&o2[0]);
            *reinterpret_cast<uint4*>(dst_tile + sw128_off(k_pair, c16 + 1)) =
                *reinterpret_cast<const uint4*>(&o2[4]);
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
          block + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, page_stride, width,
          s_valid[next_buf], s_held[next_buf], tid);
    }

    mbar_wait(qk_done, ph);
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
      __half2 p2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int n0 = hl * 8 + 2 * i + 0;
        int n1 = hl * 8 + 2 * i + 1;
        float p0 = s_valid[cur_buf][n0] ? __expf(sv[2 * i + 0] - m_new) : 0.0f;
        float p1 = s_valid[cur_buf][n1] ? __expf(sv[2 * i + 1] - m_new) : 0.0f;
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
          src_plane_ptr + s_held[next_buf][k_pair] + entry_off);
      const uint4* np4 = reinterpret_cast<const uint4*>(nbase + k_half * 128);
      pref_sc16 = __ldg(reinterpret_cast<const uint4*>(nbase + 256 + k_half * 16));
#pragma unroll
      for (int i = 0; i < 8; ++i) pref_pks[i] = __ldg(np4 + i);
    }

    mbar_wait(pv_done, ph);
    float al[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) al[h] = s_alpha[h];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t r[16];
      tcgen05_ld_x16(r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + warp_row);
      asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        o_acc[p][h] = o_acc[p][h] * al[h] + __uint_as_float(r[h]);
      }
    }
    __syncthreads();
    cur_buf = next_buf;
    ph ^= 1u;
  }

  const int sub_strip = lane >> 4;
  const int sub_row = lane & 15;
  if constexpr (DSV41_PARTS == 1) {
    __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_sc);
    for (int hg = 0; hg < 16; hg += 4) {
#pragma unroll
      for (int dh = 0; dh < 4; ++dh) {
        int h = hg + dh;
        float inv = 1.0f / (s_l[h] + __expf(sink_ptr[head_grp * 16 + h] - s_m[h]));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
          s_epi[dh][col] = __float2bfloat16(o_acc[p][h] * inv);
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = i * 128 + tid;
        int dh = idx >> 6;
        int c8_idx = idx & 63;
        int64_t head_g = token * DSV41_HEADS + head_grp * 16 + hg + dh;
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
  } else {
    float (*s_epi_f)[512] = reinterpret_cast<float (*)[512]>(s_sc);
    for (int hg = 0; hg < 16; hg += 2) {
#pragma unroll
      for (int dh = 0; dh < 2; ++dh) {
        int h = hg + dh;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
          s_epi_f[dh][col] = o_acc[p][h];
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int idx = i * 128 + tid;
        int dh = idx >> 8;
        int c2 = (idx & 255) << 1;
        float* p_dst = partial_ptr +
                       ((token * DSV41_HEADS + head_grp * 16 + hg + dh) * DSV41_PARTS + part) *
                           (DSV41_DIM + 2);
        *reinterpret_cast<float2*>(p_dst + c2) = *reinterpret_cast<const float2*>(&s_epi_f[dh][c2]);
      }
      __syncthreads();
    }
    if (tid < 16) {
      float* p_h = partial_ptr +
                   ((token * DSV41_HEADS + head_grp * 16 + tid) * DSV41_PARTS + part) *
                       (DSV41_DIM + 2);
      p_h[DSV41_DIM] = s_m[tid];
      p_h[DSV41_DIM + 1] = s_l[tid];
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
  }
}
#endif  // EVOSERVE_KERNEL_ATTEND

// ============================================================================
// 2. 32-head/CTA persistent `dsv41_attend_h32_cuda` (8-warp, 2 CTAs/SM,
//    single-shot 32-head P@V + persistent TMEM O_acc + fused inv_rope + quant)
// ============================================================================
#ifdef EVOSERVE_KERNEL_ATTEND_H32
extern "C" __global__ void __launch_bounds__(256, 2) dsv41_attend_h32_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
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
      int32_t slot = slots_ptr[token];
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
        sincosf(pos_f * freq, &s, &c);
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
          b_start, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, page_stride, width, s_valid[0],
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
            win_plane_ptr + s_held[cur_buf][k_row] + window_off);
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
              src_plane_ptr + s_held[cur_buf][k_row] + entry_off);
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
            block + 1, win_blocks, win_len, win_start, n_entries, writes, listed, req_table, page_stride, width,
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
            src_plane_ptr + s_held[next_buf][k_row] + entry_off);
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
            float* p_dst = partial_ptr + (head_g * DSV41_PARTS + part) * (DSV41_DIM + 2);
            *reinterpret_cast<float2*>(p_dst + c2) =
                *reinterpret_cast<const float2*>(&s_epi_f[dh][c2]);
          }
          __syncthreads();
        }
      }
      if (tid < 32) {
        float* p_h =
            partial_ptr + ((token * DSV41_HEADS + tid) * DSV41_PARTS + part) * (DSV41_DIM + 2);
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
#endif  // EVOSERVE_KERNEL_ATTEND_H32

// ============================================================================
// 2b. 4-Token Request-Grouped Warp-Specialized Coalesced Sparse Attention
//     `dsv41_attend_g4_cuda` (`HEADS=16`, `DIM=512`, `TOPK=512`, 9 warps = 288 th):
//     - Groups up to 4 consecutive verification tokens of the same request
//       (`Q[64, 512]`, full `M=64, N=64` `tcgen05.mma.f16`, persistent 512-col TMEM)
//       using O(1) 4-point page-table matching (handles `requests == tokens` AND
//       `requests < tokens`, arbitrary uneven lengths, and `slot < 0`).
//     - Deduplicates overlapping window (`<= 131` keys) and sparse top-512 lists
//       in SMEM (deterministic bitmap compaction when `DSV41_PARTS > 1`).
//     - 4 producer warps (`8` half-warps × `16` lanes/row) perform 100% coalesced
//       MXFP8/NVFP4 HBM loads & dequant into double-buffered `s_k[2]` overlapped
//       with MMA (`warp 4`) and 4 consumer warps (`warps 0..3`, padded `s_sc[32][68]`,
//       `ex2.approx`, direct `O_acc` accumulation when `alpha == 1`).
// ============================================================================
#ifdef EVOSERVE_KERNEL_ATTEND_G4
extern "C" __global__ void __launch_bounds__(288, 1) dsv41_attend_g4_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const int32_t* __restrict__ list_ptr,
    const __nv_bfloat16* __restrict__ win_plane_ptr,
    const __nv_bfloat16* __restrict__ src_plane_ptr,
    const int32_t* __restrict__ tables_ptr,
    const int32_t* __restrict__ slots_ptr,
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
  static_assert(
      DSV41_HEADS == 16 && DSV41_DIM == 512 && DSV41_TOPK == 512,
      "dsv41_attend_g4_cuda requires HEADS=16, DIM=512, TOPK=512");
  constexpr int kHashCap = 4096;
  constexpr int kHashMask = kHashCap - 1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Dynamic SMEM: 221,824 B (1 CTA/SM, 512 TMEM cols).
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k0 = smem_raw;                                             // 65,536 B
  uint8_t* s_k1 = s_k0 + 65536;                                         // 65,536 B
  uint8_t* s_q = s_k1 + 65536;                                          // 65,536 B
  uint8_t* s_p = s_q + 65536;                                           //  8,192 B
  float (*s_sc)[68] = reinterpret_cast<float (*)[68]>(s_p + 8192);      //  8,704 B
  uint32_t* s_u_packed = reinterpret_cast<uint32_t*>(s_sc + 32);        //  8,192 B
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_u_packed + 2048);   //     64 B
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 8);          //      4 B

  __shared__ float s_m[64];
  __shared__ float s_l[64];
  __shared__ float s_alpha[64];
#if DSV41_FUSE_QUANT
  __shared__ float s_cos[4][32];
  __shared__ float s_sin[4][32];
#endif
  __shared__ uint8_t s_vmask[2][kBlockN];
  __shared__ int32_t s_pos[4];
  __shared__ int32_t s_wstart[4];
  __shared__ int32_t s_nent[4];
  __shared__ int32_t s_req0;
  __shared__ int32_t s_gcnt;
  __shared__ int32_t s_ucnt;
  __shared__ uint32_t s_alpha_changed;
  __shared__ uint32_t s_miss[16];
  __shared__ int32_t s_miss_off[16];

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  const uint32_t k_full[2] = {smem_u32(&s_mbars[0]), smem_u32(&s_mbars[1])};
  const uint32_t k_empty[2] = {smem_u32(&s_mbars[2]), smem_u32(&s_mbars[3])};
  const uint32_t qk_done = smem_u32(&s_mbars[4]);
  const uint32_t p_ready = smem_u32(&s_mbars[5]);
  const uint32_t pv_done = smem_u32(&s_mbars[6]);
  const uint32_t o_ready = smem_u32(&s_mbars[7]);
  constexpr uint32_t IDESC_QK = (4u << 24) | (8u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (8u << 17) | (1u << 15) | (1u << 4);
  const float scale_log2 = scale * kLog2e;

  const int64_t num_groups = (tokens + 3) / 4;
  const int64_t total_work = num_groups * DSV41_PARTS;

  for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int64_t g_id = (DSV41_PARTS == 1) ? work : (work / DSV41_PARTS);
    const int part = (DSV41_PARTS == 1) ? 0 : static_cast<int>(work % DSV41_PARTS);
    const int32_t t_base = static_cast<int32_t>(g_id * 4);
    const int32_t t_lim = min(t_base + 4, static_cast<int32_t>(tokens));

    int32_t sub_t0 = t_base;
    while (sub_t0 < t_lim) {
      if (tid == 0) {
        int32_t r0 = (requests == tokens)
                         ? sub_t0
                         : find_request(offsets_ptr, static_cast<int32_t>(requests), sub_t0);
        const int32_t* tbl0 = tables_ptr + static_cast<int64_t>(r0) * pitch;
        int32_t sl0 = slots_ptr[sub_t0];
        bool w0 = (sl0 >= 0);
        int32_t p0 = positions_ptr[sub_t0];
        if (p0 < 0 || !w0) p0 = 0;
        int32_t gcnt = 1;
        s_req0 = r0;
        s_pos[0] = p0;
        s_wstart[0] = max(0, p0 + 1 - static_cast<int32_t>(DSV41_WINDOW));
        s_nent[0] = w0 ? min((p0 + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK)) : 0;
        if (w0) {
          for (int g = 1; g < t_lim - sub_t0; ++g) {
            int32_t tg = sub_t0 + g;
            int32_t slg = slots_ptr[tg];
            if (slg < 0) break;
            int32_t pg = positions_ptr[tg];
            if (pg != s_pos[g - 1] + 1) break;
            int32_t rg = (requests == tokens)
                             ? tg
                             : find_request(offsets_ptr, static_cast<int32_t>(requests), tg);
            if (rg != r0 &&
                !same_req_table(
                    tbl0, tables_ptr + static_cast<int64_t>(rg) * pitch, pg, pitch)) {
              break;
            }
            s_pos[g] = pg;
            s_wstart[g] = max(0, pg + 1 - static_cast<int32_t>(DSV41_WINDOW));
            s_nent[g] = min((pg + 1) / DSV41_RATIO, static_cast<int32_t>(DSV41_TOPK));
            gcnt = g + 1;
          }
        }
        s_gcnt = gcnt;
        s_ucnt = 0;
      }
      if (tid == 32) {
        mbar_init(k_full[0], 4);
        mbar_init(k_full[1], 4);
        mbar_init(k_empty[0], 1);
        mbar_init(k_empty[1], 1);
        mbar_init(qk_done, 1);
        mbar_init(p_ready, 4);
        mbar_init(pv_done, 1);
        mbar_init(o_ready, 4);
        asm volatile("fence.mbarrier_init.release.cluster;");
      }
      if (tid < 64) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
      }
      int32_t* ht_key = reinterpret_cast<int32_t*>(s_k1);
      uint16_t* ht_idx = reinterpret_cast<uint16_t*>(s_k1 + kHashCap * sizeof(int32_t));
      for (int i = tid; i < kHashCap; i += 288) {
        ht_key[i] = -1;
      }
      __syncthreads();

      const int32_t gcnt = s_gcnt;
      const int32_t* req_table = tables_ptr + static_cast<int64_t>(s_req0) * pitch;

      // Overlap Q load (warps 0..4) + SMEM union dedup (warps 5..8).
      if (warp < 5) {
        for (int i = tid; i < 64 * 64; i += 160) {
          int r = i >> 6;
          int c8 = i & 63;
          int tile = c8 >> 3;
          int c16 = c8 & 7;
          uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
          if (r < gcnt * 16) {
            const __nv_bfloat16* qp =
                q_ptr + ((static_cast<int64_t>(sub_t0 + (r >> 4)) * 16 + (r & 15)) * 512) + c8 * 8;
            uint4 b8 = __ldg(reinterpret_cast<const uint4*>(qp));
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&b8);
            __half2 h2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __bfloat1622float2(bf2[j]);
              h2[j] = __floats2half2_rn(f.x, f.y);
            }
            out_v = *reinterpret_cast<const uint4*>(h2);
          }
          *reinterpret_cast<uint4*>(s_q + tile * 8192 + sw128_off(r, c16)) = out_v;
        }
        asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      } else {
        const int ptid = tid - 160;  // 0..127 (4 warps)
        // Always use deterministic 512-bit miss bitmap compaction so union order is identical
        // across every run and across all `PARTS` CTAs (overlapped with warps 0..4 Q load).
        for (int g = 0; g < gcnt; ++g) {
          if (ptid < 16) s_miss[ptid] = 0u;
          bar_sync_p();
          const int32_t* lst = list_ptr + static_cast<int64_t>(sub_t0 + g) * DSV41_TOPK;
          const int32_t ng = s_nent[g];
          int32_t mg[4] = {-1, -1, -1, -1};
          uint32_t ms[4] = {0u, 0u, 0u, 0u};
          bool mn[4] = {false, false, false, false};
          for (int it = 0; it < 4; ++it) {
            int off = it * 128 + ptid;
            if (off < ng) {
              int32_t grp = __ldg(lst + off);
              if (grp >= 0) {
                uint32_t slot = (static_cast<uint32_t>(grp) * 2654435761u) & kHashMask;
                while (true) {
                  int32_t prev = atomicCAS(&ht_key[slot], -1, grp);
                  if (prev == -1) {
                    mg[it] = grp;
                    ms[it] = slot;
                    mn[it] = true;
                    atomicOr(&s_miss[off >> 5], 1u << (off & 31));
                    break;
                  }
                  if (prev == grp) {
                    mg[it] = grp;
                    ms[it] = slot;
                    break;
                  }
                  slot = (slot + 1u) & kHashMask;
                }
              }
            }
          }
          bar_sync_p();
          if (ptid == 0) {
            int32_t base = s_ucnt;
            for (int w = 0; w < 16; ++w) {
              s_miss_off[w] = base;
              base += __popc(s_miss[w]);
            }
            s_ucnt = base;
          }
          bar_sync_p();
          for (int it = 0; it < 4; ++it) {
            int off = it * 128 + ptid;
            if (mn[it]) {
              uint32_t bits = s_miss[off >> 5] & ((1u << (off & 31)) - 1u);
              int32_t dst = s_miss_off[off >> 5] + __popc(bits);
              ht_idx[ms[it]] = static_cast<uint16_t>(dst);
              s_u_packed[dst] = (static_cast<uint32_t>(mg[it]) << 4) | (1u << g);
            }
          }
          bar_sync_p();
          for (int it = 0; it < 4; ++it) {
            if (mg[it] >= 0 && !mn[it]) {
              atomicOr(&s_u_packed[ht_idx[ms[it]]], 1u << g);
            }
          }
          bar_sync_p();
        }
      }
      __syncthreads();

      const int32_t u_wstart = s_wstart[0];
      const int32_t u_wend = s_pos[gcnt - 1];
      const int32_t u_wlen = (u_wend >= u_wstart) ? (u_wend - u_wstart + 1) : 0;
      const int32_t my_win_blocks = (u_wlen + kBlockN - 1) / kBlockN;
      const int32_t u_sparse = s_ucnt;
      const int32_t sp_blocks = (u_sparse + kBlockN - 1) / kBlockN;
      const int32_t total_blocks = my_win_blocks + sp_blocks;
      const int32_t per_part = (total_blocks + DSV41_PARTS - 1) / DSV41_PARTS;
      const int32_t b_start = part * per_part;
      const int32_t b_end = min(b_start + per_part, total_blocks);
      const bool has_work = (b_start < b_end);

      if (has_work) {
        if (warp >= 5) {
          // 4 PRODUCER WARPS (128 threads = 8 half-warps × 16 lanes/row, coalesced loads).
          const int ptid = tid - 160;
          const int hw = ptid >> 4;   // 0..7
          const int hl = ptid & 15;   // 0..15 (32 channels/lane)
          const int k_tile = hl >> 1;
          const int k_c16_base = (hl & 1) << 2;
          uint32_t ep = 0u;

          for (int32_t b = b_start; b < b_end; ++b) {
            const int32_t bi = b - b_start;
            const int st = bi & 1;
            if (bi >= 2) {
              if (lane == 0) mbar_wait(k_empty[st], ep);
              __syncwarp();
              if (st == 1) ep ^= 1u;
            }
            uint8_t* sk = (st == 0) ? s_k0 : s_k1;
            uint8_t* dst_tile = sk + k_tile * 8192;

            if (b < my_win_blocks) {
              for (int grp4 = 0; grp4 < 4; ++grp4) {
                uint4 p0[2], p1[2];
                uint8_t eb[2], vm_a[2];
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                  int row = (grp4 * 2 + ri) * 8 + hw;
                  int32_t src = u_wstart + b * kBlockN + row;
                  uint8_t vm = 0;
                  if (src <= u_wend) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                      if (g < gcnt && src >= s_wstart[g] && src <= s_pos[g]) vm |= (1u << g);
                    }
                  }
                  vm_a[ri] = vm;
                  if (hl == 0) s_vmask[st][row] = vm;
                  if (vm) {
                    int32_t pg = __ldg(req_table + (src / DSV41_PAGE));
                    int64_t h = static_cast<int64_t>(pg) * page_stride +
                                static_cast<int64_t>(src % DSV41_PAGE) * width;
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(
                        win_plane_ptr + h + window_off);
                    const uint4* c4 = reinterpret_cast<const uint4*>(base + hl * 32);
                    p0[ri] = __ldg(c4 + 0);
                    p1[ri] = __ldg(c4 + 1);
                    eb[ri] = __ldg(base + 512 + hl);
                  }
                }
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                  int row = (grp4 * 2 + ri) * 8 + hw;
                  if (!vm_a[ri]) {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                      *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16_base + s)) = z;
                    }
                  } else {
                    __half2 sh = __half2half2(e8m0_to_h(eb[ri]));
                    uint4 pks[2] = {p0[ri], p1[ri]};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                      uint32_t w[4] = {pks[sub].x, pks[sub].y, pks[sub].z, pks[sub].w};
                      __half2 o2[8];
#pragma unroll
                      for (int j = 0; j < 4; ++j) {
                        o2[2 * j + 0] =
                            __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] & 65535u)), sh);
                        o2[2 * j + 1] =
                            __hmul2(dequant_e4m3x2_h2(static_cast<uint16_t>(w[j] >> 16)), sh);
                      }
                      *reinterpret_cast<uint4*>(
                          dst_tile + sw128_off(row, k_c16_base + sub * 2 + 0)) =
                          *reinterpret_cast<const uint4*>(&o2[0]);
                      *reinterpret_cast<uint4*>(
                          dst_tile + sw128_off(row, k_c16_base + sub * 2 + 1)) =
                          *reinterpret_cast<const uint4*>(&o2[4]);
                    }
                  }
                }
              }
            } else {
              for (int grp4 = 0; grp4 < 2; ++grp4) {
                uint4 pk[4];
                uint16_t sc[4];
                uint8_t vm_a[4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                  int row = (grp4 * 4 + ri) * 8 + hw;
                  int32_t idx = (b - my_win_blocks) * kBlockN + row;
                  uint8_t vm = 0;
                  if (idx < u_sparse) {
                    uint32_t pku = s_u_packed[idx];
                    int32_t grp = static_cast<int32_t>(pku >> 4);
                    int32_t src = grp * DSV41_RATIO + (DSV41_RATIO - 1);
                    vm = static_cast<uint8_t>(pku & 15u);
                    if (hl == 0) s_vmask[st][row] = vm;
                    int32_t pg = __ldg(req_table + (src / DSV41_PAGE));
                    int64_t h = static_cast<int64_t>(pg) * page_stride +
                                static_cast<int64_t>(src % DSV41_PAGE) * width;
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(
                        src_plane_ptr + h + entry_off);
                    pk[ri] = __ldg(reinterpret_cast<const uint4*>(base + hl * 16));
                    sc[ri] = __ldg(reinterpret_cast<const uint16_t*>(base + 256 + hl * 2));
                  } else if (hl == 0) {
                    s_vmask[st][row] = 0;
                  }
                  vm_a[ri] = vm;
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                  int row = (grp4 * 4 + ri) * 8 + hw;
                  if (!vm_a[ri]) {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                      *reinterpret_cast<uint4*>(dst_tile + sw128_off(row, k_c16_base + s)) = z;
                    }
                  } else {
                    __half2 s01 = dequant_e4m3x2_h2(sc[ri]);
                    __half2 sh0 = __low2half2(s01);
                    __half2 sh1 = __high2half2(s01);
                    uint32_t ws[4] = {pk[ri].x, pk[ri].y, pk[ri].z, pk[ri].w};
#pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                      __half2 sh = (pr == 0) ? sh0 : sh1;
#pragma unroll
                      for (int j = 0; j < 2; ++j) {
                        uint32_t ww = ws[pr * 2 + j];
                        __half2 o4[4];
                        o4[0] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww & 255u)), sh);
                        o4[1] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 8) & 255u)), sh);
                        o4[2] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>((ww >> 16) & 255u)), sh);
                        o4[3] = __hmul2(dequant_e2m1x2_h2(static_cast<uint8_t>(ww >> 24)), sh);
                        *reinterpret_cast<uint4*>(
                            dst_tile + sw128_off(row, k_c16_base + pr * 2 + j)) =
                            *reinterpret_cast<const uint4*>(&o4[0]);
                      }
                    }
                  }
                }
              }
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(k_full[st]);
          }
        } else if (warp == 4) {
          if (elect_one()) {
            uint32_t kf_ph[2] = {0u, 0u};
            uint32_t pr_ph = 0u;
            uint32_t or_ph = 0u;
            for (int32_t b = b_start; b < b_end; ++b) {
              const int32_t bi = b - b_start;
              const int st = bi & 1;
              mbar_wait(k_full[st], kf_ph[st]);
              kf_ph[st] ^= 1u;
              if (bi > 0) {
                mbar_wait(o_ready, or_ph);
                or_ph ^= 1u;
              }
              uint8_t* sk = (st == 0) ? s_k0 : s_k1;
#pragma unroll
              for (int t = 0; t < 8; ++t) {
                uint64_t da = make_desc_sw128(smem_u32(sk + t * 8192));
                uint64_t db = make_desc_sw128(smem_u32(s_q + t * 8192));
                tcgen05_mma_f16(tmem, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
                tcgen05_mma_f16(tmem, da + 2, db + 2, IDESC_QK, 1);
                tcgen05_mma_f16(tmem, da + 4, db + 4, IDESC_QK, 1);
                tcgen05_mma_f16(tmem, da + 6, db + 6, IDESC_QK, 1);
              }
              tcgen05_commit(qk_done);

              mbar_wait(p_ready, pr_ph);
              pr_ph ^= 1u;
              const bool is_first = (bi == 0);
              const bool direct_acc = (!is_first && s_alpha_changed == 0u);
              uint32_t base_col = (is_first || direct_acc) ? (tmem + 256u) : (tmem + 0u);
              int first_acc = direct_acc ? 1 : 0;
              uint64_t dp = make_desc_sw128(smem_u32(s_p));
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                uint32_t col = base_col + static_cast<uint32_t>(p * 64);
                uint64_t dk0 = make_desc_sw128(smem_u32(sk + (2 * p + 0) * 8192));
                uint64_t dk1 = make_desc_sw128(smem_u32(sk + (2 * p + 1) * 8192));
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  tcgen05_mma_f16(col, dk0 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : first_acc);
                  tcgen05_mma_f16(
                      col + (16u << 16), dk1 + k * 128, dp + k * 2, IDESC_PV,
                      (k > 0) ? 1 : first_acc);
                }
              }
              tcgen05_commit(k_empty[st]);
              tcgen05_commit(pv_done);
            }
          }
        } else {
          // 4 CONSUMER WARPS (warps 0..3): QK drain + Softmax + O_acc rescale.
          const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
          uint32_t qk_ph = 0u;
          uint32_t pv_ph = 0u;
          for (int32_t b = b_start; b < b_end; ++b) {
            const int32_t bi = b - b_start;
            const int st = bi & 1;
            if (tid == 0) s_alpha_changed = 0u;
            mbar_wait(qk_done, qk_ph);
            qk_ph ^= 1u;

            for (int half = 0; half < 2; ++half) {
#pragma unroll
              for (int sub = 0; sub < 2; ++sub) {
                uint32_t r[16];
                tcgen05_ld_x16(r, tmem + warp_row + static_cast<uint32_t>(half * 32 + sub * 16));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (lane < 16) {
                  int key = warp * 16 + lane;
#pragma unroll
                  for (int h = 0; h < 16; ++h) s_sc[sub * 16 + h][key] = __uint_as_float(r[h]);
                }
              }
              bar_sync_c();

              int lh = tid >> 2;
              int sl = tid & 3;
              int gh = half * 32 + lh;
              uint8_t gbit = static_cast<uint8_t>(1u << (gh >> 4));
              float sv[16];
              float mx = -1e38f;
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                int n = sl * 16 + i;
                if (s_vmask[st][n] & gbit) {
                  sv[i] = s_sc[lh][n] * scale_log2;
                  mx = fmaxf(mx, sv[i]);
                } else {
                  sv[i] = -1e38f;
                }
              }
              mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2, 4));
              mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1, 4));
              float m_old = s_m[gh];
              float m_new = fmaxf(m_old, mx);
              float psum = 0.0f;
              __half2 p2[8];
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                int n0 = sl * 16 + 2 * i;
                float p0 = (s_vmask[st][n0] & gbit) ? dsv41_fast_exp2(sv[2 * i] - m_new) : 0.0f;
                float p1 =
                    (s_vmask[st][n0 + 1] & gbit) ? dsv41_fast_exp2(sv[2 * i + 1] - m_new) : 0.0f;
                p2[i] = __floats2half2_rn(p0, p1);
                psum += p0 + p1;
              }
              *reinterpret_cast<uint4*>(s_p + sw128_off(gh, sl * 2 + 0)) =
                  *reinterpret_cast<const uint4*>(&p2[0]);
              *reinterpret_cast<uint4*>(s_p + sw128_off(gh, sl * 2 + 1)) =
                  *reinterpret_cast<const uint4*>(&p2[4]);
              psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
              psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
              if (sl == 0) {
                float alpha = dsv41_fast_exp2(m_old - m_new);
                s_alpha[gh] = alpha;
                s_m[gh] = m_new;
                s_l[gh] = s_l[gh] * alpha + psum;
                if (alpha != 1.0f) atomicOr(&s_alpha_changed, 1u << (gh >> 4));
              }
              bar_sync_c();
            }
            asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(p_ready);

            mbar_wait(pv_done, pv_ph);
            pv_ph ^= 1u;
            if (bi > 0 && s_alpha_changed != 0u) {
              for (int q = 0; q < gcnt; ++q) {
                const bool ch = (s_alpha_changed & (1u << q)) != 0u;
                float al[16];
                if (ch) {
#pragma unroll
                  for (int h = 0; h < 16; ++h) al[h] = s_alpha[q * 16 + h];
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  uint32_t old_r[16], new_r[16];
                  uint32_t o_addr =
                      (tmem + 256u + static_cast<uint32_t>(p * 64 + q * 16)) + warp_row;
                  uint32_t n_addr = (tmem + 0u + static_cast<uint32_t>(p * 64 + q * 16)) + warp_row;
                  tcgen05_ld_x16(old_r, o_addr);
                  tcgen05_ld_x16(new_r, n_addr);
                  asm volatile("tcgen05.wait::ld.sync.aligned;");
                  if (ch) {
#pragma unroll
                    for (int h = 0; h < 16; ++h) {
                      old_r[h] = __float_as_uint(
                          __uint_as_float(old_r[h]) * al[h] + __uint_as_float(new_r[h]));
                    }
                  } else {
#pragma unroll
                    for (int h = 0; h < 16; ++h) {
                      old_r[h] = __float_as_uint(
                          __uint_as_float(old_r[h]) + __uint_as_float(new_r[h]));
                    }
                  }
                  tcgen05_st_x16(old_r, o_addr);
                }
              }
              asm volatile("tcgen05.wait::st.sync.aligned;");
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(o_ready);
          }
        }
      }
      __syncthreads();

      // Epilogue: reuse `s_k0` (65,536 B).
      const int sub_strip = lane >> 4;
      const int sub_row = lane & 15;
      if constexpr (DSV41_PARTS == 1) {
#if DSV41_FUSE_QUANT
        if (warp >= 5) {
          int g = warp - 5;
          if (g < gcnt) {
            float pos_f = static_cast<float>(__ldg(positions_ptr + sub_t0 + g));
            float freq = __ldg(freq_ptr + lane);
            if constexpr (DSV41_YARN != 0) {
              freq = dsv41_yarn_freq(freq, lane, factor, low, high);
            }
            float s, c;
            sincosf(pos_f * freq, &s, &c);
            s_cos[g][lane] = c;
            s_sin[g][lane] = -s;
          }
        }
#endif
        __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_k0);
        if (warp < 4) {
          const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
          for (int g = 0; g < gcnt; ++g) {
            float inv16[16];
            for (int h = 0; h < 16; ++h) {
              int gh = g * 16 + h;
              inv16[h] = 1.0f / (s_l[gh] + __expf(sink_ptr[h] - s_m[gh] * kLn2));
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t r[16];
              if (has_work) {
                tcgen05_ld_x16(
                    r, (tmem + 256u + static_cast<uint32_t>(p * 64 + g * 16)) + warp_row);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
              }
              int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
              for (int h = 0; h < 16; ++h) {
                s_epi[g * 16 + h][col] =
                    __float2bfloat16(has_work ? (__uint_as_float(r[h]) * inv16[h]) : 0.0f);
              }
            }
          }
        }
        __syncthreads();
        const int total_u4 = gcnt * 16 * 64;
        for (int idx = tid; idx < total_u4; idx += 288) {
          int gh = idx >> 6;
          int c8_idx = idx & 63;
          int64_t head_g = static_cast<int64_t>(sub_t0) * 16 + gh;
#if DSV41_FUSE_QUANT
          int g = gh >> 4;
          uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[gh][c8_idx << 3]);
          epilogue_inv_rope_quant_chunk(
              raw, c8_idx, s_cos[g], s_sin[g], out_codes_ptr, out_scales_ptr, head_g);
#else
          *reinterpret_cast<uint4*>(out_ptr + head_g * DSV41_DIM + (c8_idx << 3)) =
              *reinterpret_cast<const uint4*>(&s_epi[gh][c8_idx << 3]);
#endif
        }
        __syncthreads();
      } else {
        // `s_k0` holds 32 heads × 512 FP32 (65,536 B); stage up to 2 tokens (32 heads) per pass.
        float (*s_epi_f)[512] = reinterpret_cast<float (*)[512]>(s_k0);
        for (int half = 0; half < 2; ++half) {
          int g_lo = half * 2;
          if (g_lo >= gcnt) break;
          int g_hi = min(g_lo + 2, gcnt);
          int n_tok = g_hi - g_lo;
          if (warp < 4) {
            const uint32_t warp_row = static_cast<uint32_t>(warp) << 21;
            for (int dg = 0; dg < n_tok; ++dg) {
              int g = g_lo + dg;
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                uint32_t r[16];
                if (has_work) {
                  tcgen05_ld_x16(
                      r, (tmem + 256u + static_cast<uint32_t>(p * 64 + g * 16)) + warp_row);
                  asm volatile("tcgen05.wait::ld.sync.aligned;");
                }
                int col = (2 * p + sub_strip) * 64 + warp * 16 + sub_row;
#pragma unroll
                for (int h = 0; h < 16; ++h) {
                  s_epi_f[dg * 16 + h][col] = has_work ? __uint_as_float(r[h]) : 0.0f;
                }
              }
            }
          }
          __syncthreads();
          const int total_f2 = n_tok * 16 * 256;
          for (int idx = tid; idx < total_f2; idx += 288) {
            int lh = idx >> 8;
            int c2 = (idx & 255) << 1;
            int64_t head_g = static_cast<int64_t>(sub_t0 + g_lo) * 16 + lh;
            float* p_dst = partial_ptr + (head_g * DSV41_PARTS + part) * (DSV41_DIM + 2);
            *reinterpret_cast<float2*>(p_dst + c2) =
                *reinterpret_cast<const float2*>(&s_epi_f[lh][c2]);
          }
          __syncthreads();
        }
        if (tid < gcnt * 16) {
          int64_t head_g = static_cast<int64_t>(sub_t0) * 16 + tid;
          float* p_h = partial_ptr + (head_g * DSV41_PARTS + part) * (DSV41_DIM + 2);
          p_h[DSV41_DIM] = has_work ? (s_m[tid] * kLn2) : -1e30f;
          p_h[DSV41_DIM + 1] = has_work ? s_l[tid] : 0.0f;
        }
        __syncthreads();
      }
      sub_t0 += gcnt;
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" : : "r"(tmem));
  }
}
#endif  // EVOSERVE_KERNEL_ATTEND_G4

// ============================================================================
// 3. Split-K Attention Reduction -> BF16 (`dsv41_attend_reduce_cuda`)
// ============================================================================
#ifdef EVOSERVE_KERNEL_ATTEND_REDUCE
extern "C" __global__ void __launch_bounds__(256) dsv41_attend_reduce_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    __nv_bfloat16* __restrict__ out_ptr) {
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const float* base = partial_ptr + (token * DSV41_HEADS + head) * DSV41_PARTS * (DSV41_DIM + 2);

  __shared__ float s_m[DSV41_PARTS];
  __shared__ float s_w[DSV41_PARTS];
  __shared__ float s_inv;

  if (tid < DSV41_PARTS) {
    s_m[tid] = base[tid * (DSV41_DIM + 2) + DSV41_DIM];
  }
  __syncthreads();
  if (tid == 0) {
    float sink = sink_ptr[head];
    float mx = sink;
    for (int p = 0; p < DSV41_PARTS; ++p) {
      float mp = s_m[p];
      if (mp > mx) mx = mp;
    }
    float denom = __expf(sink - mx);
    for (int p = 0; p < DSV41_PARTS; ++p) {
      float mp = s_m[p];
      float lp = base[p * (DSV41_DIM + 2) + DSV41_DIM + 1];
      float w = (lp > 0.0f) ? __expf(mp - mx) : 0.0f;
      s_w[p] = w;
      denom += lp * w;
    }
    s_inv = 1.0f / denom;
  }
  __syncthreads();

  const int c0 = tid * 2;
  float v0 = 0.0f;
  float v1 = 0.0f;
#pragma unroll
  for (int p = 0; p < DSV41_PARTS; ++p) {
    float w = s_w[p];
    if (w != 0.0f) {
      const float* row = base + p * (DSV41_DIM + 2);
      v0 += row[c0 + 0] * w;
      v1 += row[c0 + 1] * w;
    }
  }
  float inv = s_inv;
  __nv_bfloat16* out = out_ptr + (token * DSV41_HEADS + head) * DSV41_DIM;
  *reinterpret_cast<__nv_bfloat162*>(&out[c0]) = __floats2bfloat162_rn(v0 * inv, v1 * inv);
}
#endif  // EVOSERVE_KERNEL_ATTEND_REDUCE

// ============================================================================
// 4. Fused Split-K Attention Reduction + Inverse RoPE + Per-32 MXFP8 Quant
//    Grid: [tokens, HEADS, 1], Block: 64 threads (8 channels/thread -> 4 threads = 32 ch)
// ============================================================================
#ifdef EVOSERVE_KERNEL_ATTEND_REDUCE_INV_QUANT
extern "C" __global__ void __launch_bounds__(64) dsv41_attend_reduce_inv_quant_cuda(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ sink_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    float factor,
    float low,
    float high) {
  static_assert(DSV41_DIM == 512, "DSV41_DIM must be 512");
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63 -> 8 channels/thread = 512 channels
  const int64_t head_g = token * DSV41_HEADS + head;
  const float* base = partial_ptr + head_g * DSV41_PARTS * (DSV41_DIM + 2);

  __shared__ float s_m[DSV41_PARTS];
  __shared__ float s_w[DSV41_PARTS];
  __shared__ float s_inv;

  if (tid < DSV41_PARTS) {
    s_m[tid] = base[tid * (DSV41_DIM + 2) + DSV41_DIM];
  }
  __syncthreads();
  if (tid == 0) {
    float sink = sink_ptr[head];
    float mx = sink;
    for (int p = 0; p < DSV41_PARTS; ++p) {
      float mp = s_m[p];
      if (mp > mx) mx = mp;
    }
    float denom = __expf(sink - mx);
    for (int p = 0; p < DSV41_PARTS; ++p) {
      float mp = s_m[p];
      float lp = base[p * (DSV41_DIM + 2) + DSV41_DIM + 1];
      float w = (lp > 0.0f) ? __expf(mp - mx) : 0.0f;
      s_w[p] = w;
      denom += lp * w;
    }
    s_inv = 1.0f / denom;
  }
  __syncthreads();

  const int c8 = tid * 8;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int p = 0; p < DSV41_PARTS; ++p) {
    float w = s_w[p];
    if (w != 0.0f) {
      const float* row = base + p * (DSV41_DIM + 2) + c8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = *reinterpret_cast<const float2*>(row + 2 * j);
        acc[2 * j + 0] += f.x * w;
        acc[2 * j + 1] += f.y * w;
      }
    }
  }

  float inv = s_inv;
  __nv_bfloat162 b2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    b2[j] = __floats2bfloat162_rn(acc[2 * j + 0] * inv, acc[2 * j + 1] * inv);
  }

  float v[8];
  float amax = 1e-4f;
  if (tid >= 56) {
    float pos = static_cast<float>(__ldg(positions_ptr + token));
    int pair_base = (tid - 56) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int pair = pair_base + j;
      float freq = __ldg(freq_ptr + pair);
      if constexpr (DSV41_YARN != 0) {
        freq = dsv41_yarn_freq(freq, pair, factor, low, high);
      }
      float s, c;
      sincosf(pos * freq, &s, &c);
      float neg_s = -s;
      float2 f = __bfloat1622float2(b2[j]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * neg_s, f.x * neg_s + f.y * c);
      float2 rf = __bfloat1622float2(r2);
      v[2 * j + 0] = rf.x;
      v[2 * j + 1] = rf.y;
      amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b2[j]);
      v[2 * j + 0] = f.x;
      v[2 * j + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }

  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
  uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
  float inv_scale = 1.0f / __uint_as_float(static_cast<uint32_t>(exp_code) << 23);

  uint16_t packed[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    packed[j] = dsv41_pack_e4m3x2(v[2 * j + 0] * inv_scale, v[2 * j + 1] * inv_scale);
  }
  reinterpret_cast<uint2*>(codes_ptr)[head_g * 64 + tid] = *reinterpret_cast<const uint2*>(packed);
  if ((tid & 3) == 0) {
    scales_ptr[head_g * 16 + (tid >> 2)] = exp_code;
  }
}
#endif  // EVOSERVE_KERNEL_ATTEND_REDUCE_INV_QUANT

// ============================================================================
// 5. DSpark Non-Causal Block Attention + Fused Inverse-RoPE + MXFP8 Quant
//    (`dspark_attend_inv_quant_sm100`, 4 warps, 128 TMEM cols, 2 CTAs/SM)
// ============================================================================
#ifdef EVOSERVE_KERNEL_DSPARK_ATTEND_INV_QUANT
extern "C" __global__ void __launch_bounds__(128, 2) dspark_attend_inv_quant_sm100(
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
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;                                          // 65,536 B
  uint8_t* s_q = s_k + 65536;                                       // 16,384 B
  uint8_t* s_p = s_q + 16384;                                       //  2,048 B
  float (*s_sc)[64] = reinterpret_cast<float (*)[64]>(s_p + 2048);  //  4,096 B
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_sc + 16);
  uint32_t* s_tmem = reinterpret_cast<uint32_t*>(s_mbars + 4);
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];
  __shared__ int64_t s_held[64];
  __shared__ uint8_t s_valid[64];

  const int tok = blockIdx.x;
  const int h0 = blockIdx.y * 16;
  if (tok >= requests * drafts || h0 >= heads) {
    return;
  }
  const int req = tok / static_cast<int>(drafts);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp == 0) {
    uint32_t a = smem_u32(s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                 : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }
  if (tid == 32) {
    mbar_init(smem_u32(&s_mbars[0]), 1);
    mbar_init(smem_u32(&s_mbars[1]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  if (warp == 1) {
    float s, c;
    sincosf(static_cast<float>(__ldg(block_pos_ptr + tok)) * __ldg(freq_ptr + lane), &s, &c);
    s_cos[lane] = c;
    s_sin[lane] = -s;
  }
  const __nv_bfloat16* qb = q_ptr + (static_cast<int64_t>(tok) * heads + h0) * 512;
  for (int i = tid; i < 16 * 64; i += 128) {
    int r = i >> 6;
    int c8 = i & 63;
    int tile = c8 >> 3;
    int c16 = c8 & 7;
    uint4 b8 = *reinterpret_cast<const uint4*>(qb + r * 512 + c8 * 8);
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&b8);
    __half2 h2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(bf2[j]);
      h2[j] = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(s_q + tile * 2048 + sw128_off(r, c16)) =
        *reinterpret_cast<const uint4*>(h2);
  }
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  __syncthreads();

  const uint32_t tmem = *s_tmem;
  const uint32_t qk_done = smem_u32(&s_mbars[0]);
  const uint32_t pv_done = smem_u32(&s_mbars[1]);
  constexpr uint32_t IDESC_QK = (4u << 24) | (2u << 17) | (1u << 4);
  constexpr uint32_t IDESC_PV = (4u << 24) | (2u << 17) | (1u << 15) | (1u << 4);

  const int32_t anchor = __ldg(anchor_pos_ptr + req);
  const int32_t ctx_len = max(0, min(anchor, static_cast<int32_t>(window)));
  const int32_t ctx_start = anchor - ctx_len;
  const int32_t* req_table = tables_ptr + static_cast<int64_t>(req) * pitch;
  const int k_pair = tid >> 1;
  const int k_half = tid & 1;
  const int ctx_blks = (ctx_len + 63) >> 6;
  const int tot_blks = ctx_blks + 1;

  float o_acc[4][16];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      o_acc[p][h] = 0.0f;
    }
  }

  uint32_t ph = 0u;
  for (int blk = 0; blk < tot_blks; ++blk) {
    if (tid < 64) {
      if (blk < ctx_blks) {
        int32_t off = blk * 64 + tid;
        if (off < ctx_len) {
          int32_t src = ctx_start + off;
          int32_t pg = __ldg(req_table + (src / static_cast<int32_t>(page_size)));
          s_held[tid] = static_cast<int64_t>(pg) * page_stride +
                        static_cast<int64_t>(src % static_cast<int32_t>(page_size)) * width;
          s_valid[tid] = 1u;
        } else {
          s_valid[tid] = 0u;
          s_held[tid] = 0;
        }
      } else {
        s_valid[tid] = (tid < static_cast<int>(drafts)) ? 1u : 0u;
        s_held[tid] = static_cast<int64_t>(req) * drafts + tid;
      }
    }
    __syncthreads();

    if (!s_valid[k_pair]) {
      uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int t2 = 0; t2 < 4; ++t2) {
        uint8_t* dst = s_k + (k_half * 4 + t2) * 8192;
#pragma unroll
        for (int c16 = 0; c16 < 8; ++c16) {
          *reinterpret_cast<uint4*>(dst + sw128_off(k_pair, c16)) = z;
        }
      }
    } else {
      const uint8_t* c_ptr;
      const uint8_t* s_ptr;
      if (blk < ctx_blks) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(
            draft_plane_ptr + s_held[k_pair] + stage_off);
        c_ptr = base + k_half * 256;
        s_ptr = base + 512 + k_half * 8;
      } else {
        c_ptr = bk_codes_ptr + s_held[k_pair] * 512 + k_half * 256;
        s_ptr = bk_scales_ptr + s_held[k_pair] * 16 + k_half * 8;
      }
      const uint4* c4 = reinterpret_cast<const uint4*>(c_ptr);
      uint2 sc8 = __ldg(reinterpret_cast<const uint2*>(s_ptr));
      uint4 pks[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pks[i] = __ldg(c4 + i);
      }
      uint32_t scw[2] = {sc8.x, sc8.y};
#pragma unroll
      for (int t2 = 0; t2 < 4; ++t2) {
        uint8_t* dst = s_k + (k_half * 4 + t2) * 8192;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          int gi = t2 * 2 + g;
          __half2 sh = __half2half2(e8m0_to_h((scw[gi >> 2] >> ((gi & 3) * 8)) & 0xFFu));
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            uint4 pk = pks[gi * 2 + sub];
            uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
            __half2 o2[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o2[2 * j] = __hmul2(dequant_e4m3x2_h2(w[j] & 0xFFFFu), sh);
              o2[2 * j + 1] = __hmul2(dequant_e4m3x2_h2(w[j] >> 16), sh);
            }
            int c16 = g * 4 + sub * 2;
            *reinterpret_cast<uint4*>(dst + sw128_off(k_pair, c16)) =
                *reinterpret_cast<const uint4*>(&o2[0]);
            *reinterpret_cast<uint4*>(dst + sw128_off(k_pair, c16 + 1)) =
                *reinterpret_cast<const uint4*>(&o2[4]);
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
        tcgen05_mma_f16(tmem, da + 0, db + 0, IDESC_QK, (t > 0) ? 1 : 0);
        tcgen05_mma_f16(tmem, da + 2, db + 2, IDESC_QK, 1);
        tcgen05_mma_f16(tmem, da + 4, db + 4, IDESC_QK, 1);
        tcgen05_mma_f16(tmem, da + 6, db + 6, IDESC_QK, 1);
      }
      tcgen05_commit(qk_done);
    }
    mbar_wait(qk_done, ph);
    {
      uint32_t r[16];
      tcgen05_ld_x16(r, tmem + (static_cast<uint32_t>(warp) << 21));
      asm volatile("tcgen05.wait::ld.sync.aligned;");
      if (lane < 16) {
        int key = warp * 16 + lane;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
          s_sc[h][key] = __uint_as_float(r[h]);
        }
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
        sv[i] = s_valid[n] ? (s_sc[h][n] * scale) : -1e38f;
        mx = fmaxf(mx, sv[i]);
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
        float p0 = s_valid[hl * 8 + 2 * i] ? __expf(sv[2 * i] - m_new) : 0.0f;
        float p1 = s_valid[hl * 8 + 2 * i + 1] ? __expf(sv[2 * i + 1] - m_new) : 0.0f;
        p2[i] = __floats2half2_rn(p0, p1);
        psum += p0 + p1;
      }
      *reinterpret_cast<uint4*>(s_p + sw128_off(h, hl)) = *reinterpret_cast<const uint4*>(p2);
#pragma unroll
      for (int d = 4; d >= 1; d >>= 1) {
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, d, 8);
      }
      if (hl == 0) {
        float al = __expf(m_old - m_new);
        s_alpha[h] = al;
        s_m[h] = m_new;
        s_l[h] = s_l[h] * al + psum;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && elect_one()) {
      uint64_t dp = make_desc_sw128(smem_u32(s_p));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t col = tmem + 16u + static_cast<uint32_t>(p * 16);
        uint64_t dk0 = make_desc_sw128(smem_u32(s_k + (2 * p) * 8192));
        uint64_t dk1 = make_desc_sw128(smem_u32(s_k + (2 * p + 1) * 8192));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          tcgen05_mma_f16(col, dk0 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
          tcgen05_mma_f16(col + (16u << 16), dk1 + k * 128, dp + k * 2, IDESC_PV, (k > 0) ? 1 : 0);
        }
      }
      tcgen05_commit(pv_done);
    }
    mbar_wait(pv_done, ph);
    float al[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      al[h] = s_alpha[h];
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t r[16];
      tcgen05_ld_x16(
          r, (tmem + 16u + static_cast<uint32_t>(p * 16)) + (static_cast<uint32_t>(warp) << 21));
      asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        o_acc[p][h] = o_acc[p][h] * al[h] + __uint_as_float(r[h]);
      }
    }
    __syncthreads();
    ph ^= 1u;
  }

  __nv_bfloat16 (*s_epi)[512] = reinterpret_cast<__nv_bfloat16 (*)[512]>(s_sc);
  const int ss = lane >> 4;
  const int sr = lane & 15;
  for (int hg = 0; hg < 16; hg += 4) {
#pragma unroll
    for (int dh = 0; dh < 4; ++dh) {
      int h = hg + dh;
      float inv = 1.0f / (s_l[h] + __expf(sink_ptr[h0 + h] - s_m[h]));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        s_epi[dh][(p * 2 + ss) * 64 + warp * 16 + sr] = __float2bfloat16(o_acc[p][h] * inv);
      }
    }
    __syncthreads();
    for (int i = tid; i < 4 * 64; i += 128) {
      int dh = i >> 6;
      int c8 = i & 63;
      uint4 raw = *reinterpret_cast<const uint4*>(&s_epi[dh][c8 * 8]);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      float v[8];
      float amax = 1e-4f;
      if (c8 >= 56) {
        int pb = (c8 - 56) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __bfloat1622float2(b2[j]);
          float c = s_cos[pb + j];
          float ns = s_sin[pb + j];
          __nv_bfloat162 r2 = __floats2bfloat162_rn(f.x * c - f.y * ns, f.x * ns + f.y * c);
          float2 rf = __bfloat1622float2(r2);
          v[2 * j] = rf.x;
          v[2 * j + 1] = rf.y;
          amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __bfloat1622float2(b2[j]);
          v[2 * j] = f.x;
          v[2 * j + 1] = f.y;
          amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
      uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
      float isc = 1.0f / __uint_as_float(static_cast<uint32_t>(ec) << 23);
      uint16_t pk[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        pk[j] = dsv41_pack_e4m3x2(v[2 * j] * isc, v[2 * j + 1] * isc);
      }
      int64_t hg_idx = static_cast<int64_t>(tok) * heads + (h0 + hg + dh);
      reinterpret_cast<uint2*>(out_codes_ptr)[hg_idx * 64 + c8] =
          *reinterpret_cast<const uint2*>(pk);
      if ((c8 & 3) == 0) {
        out_scales_ptr[hg_idx * 16 + (c8 >> 2)] = ec;
      }
    }
    __syncthreads();
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;" : : "r"(tmem));
  }
}
#endif  // EVOSERVE_KERNEL_DSPARK_ATTEND_INV_QUANT
