// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX kernels for
// DeepSeek-V4.1's hyper-connection pipeline, partial rotary embeddings,
// and MXFP8 activation quantization.
//
// Kernels:
//   - hc_mix_tcgen05_sm100: Blackwell `tcgen05` two-split exact-FP32 hyper-connection mix
//     projection for batches above sixteen rows (`x[M, 20480] BF16 x fn[24, 20480]^T FP32 ->
//     partial[runs, M, 33]`). The decode spread's mix and Sinkhorn weights live in
//     `hc_spread_overlap_sm100.cu`, where they run beside the main stream.
//   - hc_reduce_rmsnorm_quant_sm100: Single-kernel fused `hc_reduce + rms_norm + quantize`
//     (`640` threads/token = 8 BF16s/thread vectorized `uint4`, 2-shuffle 4-thread quant group),
//     eliminating 172 CUDA graph nodes and 2x `[M, 5120]` HBM round-trips per step.
//   - hc_post_from_f32_sm100: Single-kernel fused `cast(F32 -> BF16) + hc_post` consuming
//     FP32 `all_reduce` outputs directly, eliminating 86 `cast` graph nodes per step.
//   - rope_heads_sm100: In-place partial rotary embedding touching ONLY the
//     trailing ROPE=64 channels of each `[tokens, heads, DIM]` BF16 head (8x
//     less memory traffic for DIM=512; up to 10.8x faster at M=512).
//   - quantize_sm100: Vectorized 128-bit BF16 -> per-32 UE8M0 + E4M3 quantization
//     using 4-thread sub-warp amax reduction and `cvt.rn.satfinite.e4m3x2.f32`
//     (bit-exact 0.000e+00 parity with Triton `quantize`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "hlse_pdl.h"

#ifndef HLSE_SWIZZLE_SCALES
#define HLSE_SWIZZLE_SCALES 0
#endif
#ifndef HLSE_SCALE_LAYOUT
#define HLSE_SCALE_LAYOUT HLSE_SWIZZLE_SCALES
#endif
#ifndef HLSE_SKIP_X_OUT
#define HLSE_SKIP_X_OUT 0
#endif
#ifndef HLSE_CLUSTER
#define HLSE_CLUSTER 2
#endif
#ifndef HLSE_MEGA_STAGE
#define HLSE_MEGA_STAGE 0
#endif
#ifndef HLSE_SPLIT_WEIGHTS
#define HLSE_SPLIT_WEIGHTS 0
#endif
#ifndef HLSE_SKIP_H_OUT
#define HLSE_SKIP_H_OUT 0
#endif
#ifndef HLSE_SKIP_QUANT
#define HLSE_SKIP_QUANT 0
#endif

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
// Each kernel releases its successor after its last global store, so adjacent decode kernels
// overlap launch ramp and tails instead of draining fully between launches.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DSV41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define DSV41_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define DSV41_PDL_WAIT()
#define DSV41_PDL_RELEASE()
#endif

namespace {

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xFFu;
    exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
                 : "=h"(out)
                 : "f"(a), "f"(b));
    return out;
}

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index within one [ceil128(m), ceil4(k_sf)] group.
[[maybe_unused]] __device__ __forceinline__ size_t dsv41_sf_swizzle_idx(
    int r, int c, int k_sf_tiles) {
    const int r_tile = r >> 7;
    const int c_tile = c >> 2;
    const int r_in_32 = r & 31;
    const int r_sub = (r >> 5) & 3;
    const int c_in_4 = c & 3;
    return (static_cast<size_t>(r_tile) * k_sf_tiles + c_tile) * 512ULL +
           (static_cast<size_t>(r_in_32) * 16ULL + r_sub * 4ULL + c_in_4);
}

// Writes one UE8M0 scale byte in 128x4 swizzled layout and distributes mandatory 127u (`1.0`)
// padding across all rows in [n_rows, ceil128(n_rows)) and all cols in [k_sf, ceil4(k_sf)).
[[maybe_unused]] __device__ __forceinline__ void dsv41_store_sf_swizzled(
    uint8_t* __restrict__ scales_ptr,
    int r,
    int c,
    int n_rows,
    int k_sf,
    uint8_t exp_code) {
    const int k_sf_tiles = (k_sf + 3) >> 2;
    const int k_sf_pad = k_sf_tiles << 2;
    scales_ptr[dsv41_sf_swizzle_idx(r, c, k_sf_tiles)] = exp_code;
    if (c == k_sf - 1) {
        for (int pc = k_sf; pc < k_sf_pad; ++pc) {
            scales_ptr[dsv41_sf_swizzle_idx(r, pc, k_sf_tiles)] = 127u;
        }
    }
    if (n_rows & 127) {
        const int m_pad = (n_rows + 127) & ~127;
        for (int pr = n_rows + r; pr < m_pad; pr += n_rows) {
            scales_ptr[dsv41_sf_swizzle_idx(pr, c, k_sf_tiles)] = 127u;
            if (c == k_sf - 1) {
                for (int pc = k_sf; pc < k_sf_pad; ++pc) {
                    scales_ptr[dsv41_sf_swizzle_idx(pr, pc, k_sf_tiles)] = 127u;
                }
            }
        }
    }
}

__device__ __forceinline__ float dsv41_yarn_freq(
    float freq, int pair, float factor, float low, float high) {
    const float ramp = fminf(
        fmaxf(
            __fdiv_rn(
                __fsub_rn(static_cast<float>(pair), low),
                __fsub_rn(high, low)),
            0.0f),
        1.0f);
    const float smooth = __fsub_rn(1.0f, ramp);
    return __fadd_rn(
        __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)),
        __fmul_rn(freq, smooth));
}

// Branchless 0-stack exact FP64-reduced sincosf for IEEE-754 FP32 RoPE angles up to 1M+ context
// (`max_abs <= 5.96e-8` / `<= 0.5 ULP_f32` around 1.0). Eliminates libdevice `sincosf`'s 32 B
// local-memory stack frame, 5 LDL/STL spills, ~900 SASS lines, Payne-Hanek constant-table LDG,
// and `|theta| > 48039` warp divergence across all 99 RoPE kernel launches/step at 128K context.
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

__device__ __forceinline__ float2 dsv41_e4m3x2_to_f32x2(uint16_t bits) {
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(bits));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Coherent global `asm volatile` loads: `asm volatile` cannot be reordered past
// `griddepcontrol.wait` (`ACQBULK`) by `ptxas`, while omitting a per-load `"memory"` clobber
// lets `nvcc` keep local register arrays (`h`, `fv`, `xa`) completely spill-free.
__device__ __forceinline__ float dsv41_ld_f32(const void* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int32_t dsv41_ld_i32(const void* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int64_t dsv41_ld_i64(const void* p) {
    int64_t v;
    asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t dsv41_ld_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 dsv41_ld_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float4 dsv41_ld_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 dsv41_ld_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float4 dsv41_ld_f32x4(const void* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

[[maybe_unused]] __device__ __forceinline__ float4 dsv41_ld_cs_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

[[maybe_unused]] __device__ __forceinline__ uint4 dsv41_ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

[[maybe_unused]] __device__ __forceinline__ void dsv41_st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint32_t dsv41_e2m1_nibble(float v) {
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

__device__ __forceinline__ int32_t dsv41_find_request_i32(
    const int32_t* __restrict__ offsets,
    int32_t requests,
    int32_t token) {
    if (requests <= 1) return 0;
    if (dsv41_ld_i32(offsets) > token) return 0;
    int32_t lo = 0;
    int32_t hi = requests - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi + 1) >> 1;
        if (dsv41_ld_i32(offsets + mid) <= token) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Pin pre-`ACQBULK` immutable weight loads strictly above `griddepcontrol.wait` via a never-taken
// predicated trap (`non_null_ptr == 0 && dep == 1`) so `ptxas` cannot sink weight LDGs past wait.
[[maybe_unused]] __device__ __forceinline__ void dsv41_pin_before_wait(
    uint32_t dep, const void* non_null_ptr) {
    const uint64_t never = reinterpret_cast<uint64_t>(non_null_ptr);
    asm volatile(
        "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
        "and.pred a, a, b; @a trap; }"
        :
        : "r"(dep), "l"(never)
        : "memory");
}

[[maybe_unused]] __device__ __forceinline__ uint4 dsv41_ld_nc_pin_u4(const void* p) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 dsv41_ld_nc_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 dsv41_ld_nc_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

}  // namespace

#ifdef HLSE_KERNEL_HC_MIX_TCGEN05
// Blackwell sm_100a `tcgen05` BF16 2-split (`hi + lo` exact-FP32) `hc_mix` + fused `sq_sum`.
// K_SLAB = 128 BF16 (2 x 64-BF16 SW128 tiles per stage), BM = 128 (100% TMEM 128-lane utilization,
// halving FP32 `fn` reads/conversions vs BM = 64), STAGES = 2, 2 CTAs/SM, 256-bit streaming
// `ld.global.cs.v4.u64` on `x_ptr` (preventing 160 MiB activation streams from evicting `fn` in
// L2) hoisted before `mbar_wait` to overlap HBM latency with `tcgen05.mma`.
// Writes `partial[runs, tokens, 33]` FP32 with mixes in `0..23` and `sq_sum` in `32`
// (drop-in compatible with `hc_mix_weights_sm100`).
namespace {

struct hc_u4x2_t {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ const __nv_bfloat16* hc_launder_after_wait(const __nv_bfloat16* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ hc_u4x2_t hc_ld_global_cs_v4u64(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
      : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
      : "l"(p));
  hc_u4x2_t r;
  r.lo = make_uint4(
      static_cast<uint32_t>(q0),
      static_cast<uint32_t>(q0 >> 32),
      static_cast<uint32_t>(q1),
      static_cast<uint32_t>(q1 >> 32));
  r.hi = make_uint4(
      static_cast<uint32_t>(q2),
      static_cast<uint32_t>(q2 >> 32),
      static_cast<uint32_t>(q3),
      static_cast<uint32_t>(q3 >> 32));
  return r;
#else
  const uint4* q = reinterpret_cast<const uint4*>(p);
  uint4 a, b;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
      : "l"(q));
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(q + 1));
  return hc_u4x2_t{a, b};
#endif
}

__device__ __forceinline__ uint32_t hc_smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool hc_elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void hc_mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

__device__ __forceinline__ void hc_mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ int hc_sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint64_t hc_make_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void hc_tcgen05_mma_bf16(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc));
}

__device__ __forceinline__ void hc_tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 2) hc_mix_tcgen05_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  // The hyper-connection mixing weights: model parameters, which no kernel of a step writes, read
  // before the wait.
  HLSE_PDL_CONSTANT(fn_ptr);
  static constexpr int BM = 128;
  static constexpr int STAGES = 2;
  static constexpr int XT_BYTES = BM * 128;
  static constexpr int WT_BYTES = 64 * 128;
  static constexpr uint32_t IDESC =
      (static_cast<uint32_t>(BM / 16) << 24) | (8u << 17) | (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_x)[2][XT_BYTES] = reinterpret_cast<uint8_t (*)[2][XT_BYTES]>(smem_raw);
  uint8_t (*s_w)[2][WT_BYTES] =
      reinterpret_cast<uint8_t (*)[2][WT_BYTES]>(smem_raw + STAGES * 2 * XT_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + STAGES);
  __shared__ uint32_t s_tmem;
  __shared__ float s_sq[BM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile_m = blockIdx.x;
  const int run = blockIdx.y;
  const int m0 = tile_m * BM;
  const int64_t k_start = static_cast<int64_t>(run) * chunk;
  const int64_t k_end = min(k_start + chunk, width);
  const int n_slabs = static_cast<int>((k_end - k_start) >> 7);

  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      hc_mbar_init(hc_smem_u32(&s_mbars[s]), 1);
    }
    hc_mbar_init(hc_smem_u32(&s_mbars[STAGES]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  for (int s = 0; s < STAGES; ++s) {
    for (int sub = 0; sub < 2; ++sub) {
      for (int i = tid; i < 16 * 8; i += 256) {
        int r = 48 + (i >> 3);
        int c16 = i & 7;
        *reinterpret_cast<uint4*>(s_w[s][sub] + hc_sw128_off(r, c16)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  uint32_t empty_bar[STAGES];
  for (int s = 0; s < STAGES; ++s) {
    empty_bar[s] = hc_smem_u32(&s_mbars[s]);
  }
  const uint32_t acc_full = hc_smem_u32(&s_mbars[STAGES]);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  // It precedes the empty-run zero fill, which writes the step's `partial` buffer, and
  // `tcgen05.alloc`, so this grid never holds TMEM a co-resident predecessor `tcgen05` grid needs.
  DSV41_PDL_WAIT();
  x_ptr = hc_launder_after_wait(x_ptr);

  if (n_slabs <= 0) {
    if (warp < 4) {
      int tok = m0 + warp * 32 + lane;
      if (tok < tokens) {
        float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
        for (int m = 0; m < 24; ++m) dst[m] = 0.0f;
        dst[32] = 0.0f;
      }
    }
    DSV41_PDL_RELEASE();
    return;
  }

  if (warp == 0) {
    uint32_t a = hc_smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  const uint32_t tmem = s_tmem;

  constexpr int X_ITERS = BM / 32;  // 4 iterations of 32 rows x 16 BF16 (256-bit) per thread
  float sq_acc[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) sq_acc[it] = 0.0f;

  // 256 threads = 32 rows x 8 32-byte (16 BF16) chunks across each 128-BF16 K-slab.
  const int xr_base = tid >> 3;           // 0..31
  const int xc32 = tid & 7;               // 0..7
  const int x_sub = xc32 >> 2;            // 0..1
  const int x_c8_lo = (xc32 & 3) << 1;    // 0, 2, 4, 6
  const int x_c8_hi = x_c8_lo + 1;        // 1, 3, 5, 7

  int stage = 0;
  uint32_t eph = 1u;
  for (int si = 0; si < n_slabs; ++si) {
    const int64_t k0 = k_start + static_cast<int64_t>(si) * 128;

    // Issue all 4 x 256-bit streaming activation loads and FP32 weight loads into registers
    // BEFORE waiting on `empty_bar[stage]`, overlapping HBM/L2 fetch latency with `tcgen05.mma`.
    hc_u4x2_t rx[X_ITERS];
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      const int r = it * 32 + xr_base;
      const int tok = m0 + r;
      if (tok < tokens) {
        rx[it] = hc_ld_global_cs_v4u64(x_ptr + static_cast<int64_t>(tok) * width + k0 + xc32 * 16);
      } else {
        rx[it].lo = make_uint4(0u, 0u, 0u, 0u);
        rx[it].hi = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    uint4 w_hi[2];
    uint4 w_lo[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      if (idx < 24 * 16) {
        const int r = idx >> 4;
        const int c16 = idx & 15;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(
            fn_ptr + static_cast<int64_t>(r) * width + k0 + c16 * 8));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(
            fn_ptr + static_cast<int64_t>(r) * width + k0 + c16 * 8 + 4));
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(f0.z, f0.w);
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(f1.x, f1.y);
        const __nv_bfloat162 h3 = __floats2bfloat162_rn(f1.z, f1.w);
        const float2 fh0 = __bfloat1622float2(h0);
        const float2 fh1 = __bfloat1622float2(h1);
        const float2 fh2 = __bfloat1622float2(h2);
        const float2 fh3 = __bfloat1622float2(h3);
        const __nv_bfloat162 l0 = __floats2bfloat162_rn(f0.x - fh0.x, f0.y - fh0.y);
        const __nv_bfloat162 l1 = __floats2bfloat162_rn(f0.z - fh1.x, f0.w - fh1.y);
        const __nv_bfloat162 l2 = __floats2bfloat162_rn(f1.x - fh2.x, f1.y - fh2.y);
        const __nv_bfloat162 l3 = __floats2bfloat162_rn(f1.z - fh3.x, f1.w - fh3.y);
        const __nv_bfloat162 hi[4] = {h0, h1, h2, h3};
        const __nv_bfloat162 lo[4] = {l0, l1, l2, l3};
        w_hi[it] = *reinterpret_cast<const uint4*>(hi);
        w_lo[it] = *reinterpret_cast<const uint4*>(lo);
      }
    }

    if (si >= STAGES) {
      if (tid == 0) hc_mbar_wait(empty_bar[stage], eph);
      __syncthreads();
    }

#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      const int r = it * 32 + xr_base;
      *reinterpret_cast<uint4*>(s_x[stage][x_sub] + hc_sw128_off(r, x_c8_lo)) = rx[it].lo;
      *reinterpret_cast<uint4*>(s_x[stage][x_sub] + hc_sw128_off(r, x_c8_hi)) = rx[it].hi;
    }

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      if (idx < 24 * 16) {
        const int r = idx >> 4;
        const int c16 = idx & 15;
        const int sub = c16 >> 3;
        const int c8 = c16 & 7;
        *reinterpret_cast<uint4*>(s_w[stage][sub] + hc_sw128_off(r, c8)) = w_hi[it];
        *reinterpret_cast<uint4*>(s_w[stage][sub] + hc_sw128_off(24 + r, c8)) = w_lo[it];
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && hc_elect_one()) {
      int acc = (si > 0) ? 1 : 0;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint64_t da = hc_make_desc_sw128(hc_smem_u32(s_x[stage][sub]));
        uint64_t db = hc_make_desc_sw128(hc_smem_u32(s_w[stage][sub]));
        hc_tcgen05_mma_bf16(tmem, da + 0, db + 0, IDESC, (sub > 0) ? 1 : acc);
        hc_tcgen05_mma_bf16(tmem, da + 2, db + 2, IDESC, 1);
        hc_tcgen05_mma_bf16(tmem, da + 4, db + 4, IDESC, 1);
        hc_tcgen05_mma_bf16(tmem, da + 6, db + 6, IDESC, 1);
      }
      hc_tcgen05_commit(empty_bar[stage]);
    }
    // Overlap `sq_acc` FP32 norm accumulation with the asynchronous `tcgen05.mma` above.
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      const __nv_bfloat162* b_lo = reinterpret_cast<const __nv_bfloat162*>(&rx[it].lo);
      const __nv_bfloat162* b_hi = reinterpret_cast<const __nv_bfloat162*>(&rx[it].hi);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(b_lo[j]);
        const float2 f1 = __bfloat1622float2(b_hi[j]);
        sq_acc[it] = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq_acc[it]));
        sq_acc[it] = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq_acc[it]));
      }
    }
    if (++stage == STAGES) {
      stage = 0;
      eph ^= 1u;
    }
  }
  if (warp == 0 && hc_elect_one()) {
    hc_tcgen05_commit(acc_full);
  }

#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    float v = sq_acc[it];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);
    if (xc32 == 0) s_sq[it * 32 + xr_base] = v;
  }
  __syncthreads();

  if (warp < 4) {
    hc_mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp) << 21);
    float v_hi[32];
    float v_lo[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(v_hi[0]), "=f"(v_hi[1]), "=f"(v_hi[2]), "=f"(v_hi[3]), "=f"(v_hi[4]), "=f"(v_hi[5]),
          "=f"(v_hi[6]), "=f"(v_hi[7]), "=f"(v_hi[8]), "=f"(v_hi[9]), "=f"(v_hi[10]),
          "=f"(v_hi[11]), "=f"(v_hi[12]), "=f"(v_hi[13]), "=f"(v_hi[14]), "=f"(v_hi[15]),
          "=f"(v_hi[16]), "=f"(v_hi[17]), "=f"(v_hi[18]), "=f"(v_hi[19]), "=f"(v_hi[20]),
          "=f"(v_hi[21]), "=f"(v_hi[22]), "=f"(v_hi[23]), "=f"(v_hi[24]), "=f"(v_hi[25]),
          "=f"(v_hi[26]), "=f"(v_hi[27]), "=f"(v_hi[28]), "=f"(v_hi[29]), "=f"(v_hi[30]),
          "=f"(v_hi[31])
        : "r"(row_tmem));
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v_lo[0]), "=f"(v_lo[1]), "=f"(v_lo[2]), "=f"(v_lo[3]), "=f"(v_lo[4]), "=f"(v_lo[5]),
          "=f"(v_lo[6]), "=f"(v_lo[7]), "=f"(v_lo[8]), "=f"(v_lo[9]), "=f"(v_lo[10]),
          "=f"(v_lo[11]), "=f"(v_lo[12]), "=f"(v_lo[13]), "=f"(v_lo[14]), "=f"(v_lo[15])
        : "r"(row_tmem + 32u));
    const int r = warp * 32 + lane;
    const int tok = m0 + r;
    if (tok < tokens) {
      float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
#pragma unroll
      for (int m = 0; m < 8; ++m) dst[m] = v_hi[m] + v_hi[24 + m];
#pragma unroll
      for (int m = 8; m < 24; ++m) dst[m] = v_hi[m] + v_lo[m - 8];
      dst[32] = s_sq[r];
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" : : "r"(tmem));
  }
  DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_REDUCE_NORM_QUANT
// 320 threads (10 warps, MIN_CTAS=4) for `dim = 5120`, `hc = 4`:
// Each thread processes 2 contiguous 8-ch halves (`c = tid * 16 + p * 8`, `p = 0, 1`), so
// 2 adjacent threads form one 32-ch MXFP8 block (1 warp-shuffle) and emit a single coalesced
// 128-bit (`uint4`) E4M3 store with exact power-of-2 reciprocal `(254u - exp_code) << 23`.
// Preserves exact BF16 rounding boundaries (`hc_reduce -> BF16 -> rms_norm -> BF16 -> quantize`).
extern "C" __global__ void __launch_bounds__(320, 4) hc_reduce_rmsnorm_quant_sm100(
    const __nv_bfloat16* __restrict__ h_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t first,
    float eps) {
    // The RMSNorm gain: a model parameter, which no kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(gamma_ptr);
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..319
    const int warp = tid >> 5;    // 0..9
    const int lane = tid & 31;    // 0..31

    // Preload static RMSNorm gains before the PDL wait; `v` and `y` stay packed as BF16
    // `uint4` values (matching exact BF16 rounding boundaries) to eliminate register spills.
    uint4 rg_pre[2];
    rg_pre[0] = dsv41_ld_nc_pin_u4(gamma_ptr + tid * 16 + 0);
    rg_pre[1] = dsv41_ld_nc_pin_u4(gamma_ptr + tid * 16 + 8);
    dsv41_pin_before_wait(
        rg_pre[0].x ^ rg_pre[0].y ^ rg_pre[0].z ^ rg_pre[0].w ^
            rg_pre[1].x ^ rg_pre[1].y ^ rg_pre[1].z ^ rg_pre[1].w,
        gamma_ptr);

    uint4 v_bf16[2];
    float sq = 0.0f;

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    if (first != 0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c8 = tid * 16 + p * 8;
            uint4 r0 = dsv41_ld_u4(h_ptr + (tok * 4 + 0) * 5120 + c8);
            v_bf16[p] = r0;
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
            }
        }
    } else {
        const float* wp = weights_ptr + tok * ((HLSE_SPLIT_WEIGHTS != 0) ? 4 : 24);
        float w0 = dsv41_ld_f32(wp + 0);
        float w1 = dsv41_ld_f32(wp + 1);
        float w2 = dsv41_ld_f32(wp + 2);
        float w3 = dsv41_ld_f32(wp + 3);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c8 = tid * 16 + p * 8;
            uint4 r0 = dsv41_ld_u4(h_ptr + (tok * 4 + 0) * 5120 + c8);
            uint4 r1 = dsv41_ld_u4(h_ptr + (tok * 4 + 1) * 5120 + c8);
            uint4 r2 = dsv41_ld_u4(h_ptr + (tok * 4 + 2) * 5120 + c8);
            uint4 r3 = dsv41_ld_u4(h_ptr + (tok * 4 + 3) * 5120 + c8);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
            __nv_bfloat162 vb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                float2 f1 = __bfloat1622float2(b1[j]);
                float2 f2 = __bfloat1622float2(b2[j]);
                float2 f3 = __bfloat1622float2(b3[j]);
                vb[j] = __floats2bfloat162_rn(
                    w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x,
                    w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y);
                float2 xf = __bfloat1622float2(vb[j]);
                sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
            }
            v_bf16[p] = *reinterpret_cast<const uint4*>(vb);
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[10];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 10) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

    uint4 y_bf16[2];
    float amax = 1e-4f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = tid * 16 + p * 8;
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre[p]);
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v_bf16[p]);
        __nv_bfloat162 x2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(bg[j]);
            float2 fv = __bfloat1622float2(bv[j]);
            x2[j] = __floats2bfloat162_rn(fv.x * rstd * fg.x, fv.y * rstd * fg.y);
            float2 fy = __bfloat1622float2(x2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
        }
        y_bf16[p] = *reinterpret_cast<const uint4*>(x2);
        if constexpr (HLSE_SKIP_X_OUT == 0) {
            *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) = y_bf16[p];
        }
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[8];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const __nv_bfloat162* by = reinterpret_cast<const __nv_bfloat162*>(&y_bf16[p]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fy = __bfloat1622float2(by[j]);
            packed[p * 4 + j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
        }
    }
    *reinterpret_cast<uint4*>(codes_ptr + tok * 5120 + tid * 16) =
        *reinterpret_cast<const uint4*>(packed);
    if constexpr (HLSE_SCALE_LAYOUT == 2) {
        const uint32_t e0 = exp_code;
        const uint32_t e1 = __shfl_down_sync(0xFFFFFFFFu, e0, 2);
        const uint32_t e2 = __shfl_down_sync(0xFFFFFFFFu, e0, 4);
        const uint32_t e3 = __shfl_down_sync(0xFFFFFFFFu, e0, 6);
        if ((lane & 7) == 0) {
            const int64_t sf_k = static_cast<int64_t>(warp * 4 + (lane >> 3));
            const int64_t aligned_m = (static_cast<int64_t>(gridDim.x) + 127) & ~127LL;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(scales_ptr);
            dst_u32[sf_k * aligned_m + tok] =
                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            if (tok == 0) {
                for (int64_t p = static_cast<int64_t>(gridDim.x); p < aligned_m; ++p) {
                    dst_u32[sf_k * aligned_m + p] = 0x7F7F7F7Fu;
                }
            }
        }
    } else if ((tid & 1) == 0) {
        const int c = tid >> 1;
        if constexpr (HLSE_SCALE_LAYOUT == 1) {
            dsv41_store_sf_swizzled(
                scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), 160, exp_code);
        } else {
            scales_ptr[tok * 160 + c] = exp_code;
        }
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_POST_F32
// Fused `cast(F32 -> BF16) + hc_post` directly consuming FP32 `all_reduce` outputs.
// Grid: [tokens, dim / 1024, 1], Block: 256 threads (4 cols/thread -> 1024 cols/block).
extern "C" __global__ void __launch_bounds__(256) hc_post_from_f32_sm100(
    const float* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
#if HLSE_SPLIT_WEIGHTS
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
#else
    const float* __restrict__ weights_ptr,
#endif
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim) {
    const int64_t tok = blockIdx.x;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 1024 + threadIdx.x * 4;
    if (c0 >= dim) return;

    // L2-prefetch prior-sublayer residual streams behind the upstream tail. The prefetch returns
    // no data and L2 is the coherence point, so it may name these step-written buffers before
    // the wait; their values are read only after it, with ordinary loads.
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(residual_ptr + (tok * 4 + s) * dim + c0));
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

#if HLSE_SPLIT_WEIGHTS
    const float* wp_post = post_ptr + tok * 4;
    const float* wp_comb = comb_ptr + tok * 16;
    float p0 = dsv41_ld_f32(wp_post + 0);
    float p1 = dsv41_ld_f32(wp_post + 1);
    float p2 = dsv41_ld_f32(wp_post + 2);
    float p3 = dsv41_ld_f32(wp_post + 3);
#else
    const float* w = weights_ptr + tok * 24;
    const float* wp_comb = w + 8;
    float p0 = dsv41_ld_f32(w + 4);
    float p1 = dsv41_ld_f32(w + 5);
    float p2 = dsv41_ld_f32(w + 6);
    float p3 = dsv41_ld_f32(w + 7);
#endif

    float4 fv = dsv41_ld_f32x4(f_ptr + tok * dim + c0);
    // Match exact BF16 cast rounding of `f` before `hc_post`.
    float f0 = __bfloat162float(__float2bfloat16(fv.x));
    float f1 = __bfloat162float(__float2bfloat16(fv.y));
    float f2 = __bfloat162float(__float2bfloat16(fv.z));
    float f3 = __bfloat162float(__float2bfloat16(fv.w));

    float h[4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint2 raw = dsv41_ld_u2(residual_ptr + (tok * 4 + s) * dim + c0);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 a = __bfloat1622float2(b2[0]);
        float2 b = __bfloat1622float2(b2[1]);
        h[s][0] = a.x;
        h[s][1] = a.y;
        h[s][2] = b.x;
        h[s][3] = b.y;
    }

    float ps[4] = {p0, p1, p2, p3};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        // Note: Triton `hc_post` uses `comb[i, j]` where `i` is source stream and `j` is
        // destination stream `d` (`weights[8 + i * 4 + d]`)!
        float c0w = dsv41_ld_f32(wp_comb + 0 * 4 + d);
        float c1w = dsv41_ld_f32(wp_comb + 1 * 4 + d);
        float c2w = dsv41_ld_f32(wp_comb + 2 * 4 + d);
        float c3w = dsv41_ld_f32(wp_comb + 3 * 4 + d);
        float o0 = c0w * h[0][0] + c1w * h[1][0] + c2w * h[2][0] + c3w * h[3][0] + ps[d] * f0;
        float o1 = c0w * h[0][1] + c1w * h[1][1] + c2w * h[2][1] + c3w * h[3][1] + ps[d] * f1;
        float o2 = c0w * h[0][2] + c1w * h[1][2] + c2w * h[2][2] + c3w * h[3][2] + ps[d] * f2;
        float o3 = c0w * h[0][3] + c1w * h[1][3] + c2w * h[2][3] + c3w * h[3][3] + ps[d] * f3;
        __nv_bfloat162 out2[2] = {
            __floats2bfloat162_rn(o0, o1),
            __floats2bfloat162_rn(o2, o3),
        };
        *reinterpret_cast<uint2*>(out_ptr + (tok * 4 + d) * dim + c0) =
            *reinterpret_cast<const uint2*>(out2);
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_ROPE_HEADS
extern "C" __global__ void __launch_bounds__(256) rope_heads_sm100(
    __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    int64_t heads,
    float factor,
    float low,
    float high) {
    // The RoPE inverse frequencies: model parameters, which no kernel of a step writes, read before
    // the wait.
    HLSE_PDL_CONSTANT(freq_ptr);
    static constexpr int DIM = HLSE_DIM;
    static constexpr int ROPE = HLSE_ROPE;
    static constexpr int PAIRS = ROPE / 2;  // 32
    static constexpr int FIRST_CH = DIM - ROPE;
    static constexpr bool INVERSE = (HLSE_INVERSE != 0);
    static constexpr bool YARN = (HLSE_YARN != 0);

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_cos[PAIRS];
    __shared__ float s_sin[PAIRS];

    // Preload immutable inverse frequencies (plus YaRN interpolation) before the PDL wait;
    // read mutable per-step `positions_ptr` strictly coherently after `DSV41_PDL_WAIT()`.
    float freq_pre = 0.0f;
    if (tid < PAIRS) {
        freq_pre = __ldg(freq_ptr + tid);
        if constexpr (YARN) {
            freq_pre = dsv41_yarn_freq(freq_pre, tid, factor, low, high);
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    const int n_heads = static_cast<int>(heads);
    const int64_t tok_base = static_cast<int64_t>(tok) * heads;
    // Issue the first 2 heads' global loads (exact full pass for TP4 `heads == 16`)
    // immediately after `DSV41_PDL_WAIT()` so read latency overlaps warp-0's `sincosf`.
    __nv_bfloat162* p0_first = reinterpret_cast<__nv_bfloat162*>(
        x_ptr + (tok_base + warp) * DIM + FIRST_CH);
    __nv_bfloat162* p1_first = reinterpret_cast<__nv_bfloat162*>(
        x_ptr + (tok_base + (warp + 8)) * DIM + FIRST_CH);
    uint32_t raw0_first = (warp < n_heads) ? dsv41_ld_u32(p0_first + lane) : 0u;
    uint32_t raw1_first = (warp + 8 < n_heads) ? dsv41_ld_u32(p1_first + lane) : 0u;

    if (tid < PAIRS) {
        const float pos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
        float s, c;
        dsv41_sincosf(pos * freq_pre, &s, &c);
        s_cos[tid] = c;
        s_sin[tid] = INVERSE ? -s : s;
    }
    __syncthreads();

    const float c = s_cos[lane];
    const float s = s_sin[lane];

    if (warp < n_heads) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0_first));
        p0_first[lane] = __floats2bfloat162_rn(f0.x * c - f0.y * s, f0.x * s + f0.y * c);
    }
    if (warp + 8 < n_heads) {
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1_first));
        p1_first[lane] = __floats2bfloat162_rn(f1.x * c - f1.y * s, f1.x * s + f1.y * c);
    }

    int h = warp + 16;
    for (; h + 8 < n_heads; h += 16) {
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(
            x_ptr + (tok_base + h) * DIM + FIRST_CH);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(
            x_ptr + (tok_base + (h + 8)) * DIM + FIRST_CH);
        uint32_t raw0 = dsv41_ld_u32(p0 + lane);
        uint32_t raw1 = dsv41_ld_u32(p1 + lane);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1));
        p0[lane] = __floats2bfloat162_rn(f0.x * c - f0.y * s, f0.x * s + f0.y * c);
        p1[lane] = __floats2bfloat162_rn(f1.x * c - f1.y * s, f1.x * s + f1.y * c);
    }
    if (h < n_heads) {
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(
            x_ptr + (tok_base + h) * DIM + FIRST_CH);
        uint32_t raw = dsv41_ld_u32(p + lane);
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        p[lane] = __floats2bfloat162_rn(f.x * c - f.y * s, f.x * s + f.y * c);
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_POST_BF16
// Vectorized BF16 `hc_post`: 8 BF16s/thread (`uint4` coalesced loads/stores).
// Grid: [tokens, dim / 2048? -> dim / 1024 with 128 threads, or dim / 512 with 64 threads]
// Using Grid: [tokens, dim / 1024, 1], Block: 128 threads (8 cols/thread -> 1024 cols/block).
extern "C" __global__ void __launch_bounds__(128) hc_post_bf16_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
#if HLSE_SPLIT_WEIGHTS
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
#else
    const float* __restrict__ weights_ptr,
#endif
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim) {
    const int64_t tok = blockIdx.x;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 1024 + threadIdx.x * 8;
    if (c0 >= dim) return;

    // L2-prefetch prior-sublayer residual streams behind the upstream tail. The prefetch returns
    // no data and L2 is the coherence point, so it may name these step-written buffers before
    // the wait; their values are read only after it, with ordinary loads.
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(residual_ptr + (tok * 4 + s) * dim + c0));
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

#if HLSE_SPLIT_WEIGHTS
    const float* wp_post = post_ptr + tok * 4;
    const float* wp_comb = comb_ptr + tok * 16;
    float ps[4] = {
        dsv41_ld_f32(wp_post + 0), dsv41_ld_f32(wp_post + 1),
        dsv41_ld_f32(wp_post + 2), dsv41_ld_f32(wp_post + 3)
    };
#else
    const float* w = weights_ptr + tok * 24;
    const float* wp_comb = w + 8;
    float ps[4] = {
        dsv41_ld_f32(w + 4), dsv41_ld_f32(w + 5),
        dsv41_ld_f32(w + 6), dsv41_ld_f32(w + 7)
    };
#endif

    uint4 rf = dsv41_ld_u4(f_ptr + tok * dim + c0);
    const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(bf[j]);
        fv[2 * j + 0] = a.x;
        fv[2 * j + 1] = a.y;
    }

    float h[4][8];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 rh = dsv41_ld_u4(residual_ptr + (tok * 4 + s) * dim + c0);
        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(bh[j]);
            h[s][2 * j + 0] = a.x;
            h[s][2 * j + 1] = a.y;
        }
    }

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        float c0w = dsv41_ld_f32(wp_comb + 0 * 4 + d);
        float c1w = dsv41_ld_f32(wp_comb + 1 * 4 + d);
        float c2w = dsv41_ld_f32(wp_comb + 2 * 4 + d);
        float c3w = dsv41_ld_f32(wp_comb + 3 * 4 + d);
        float pd = ps[d];
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o0 = c0w * h[0][2 * j + 0] + c1w * h[1][2 * j + 0]
                     + c2w * h[2][2 * j + 0] + c3w * h[3][2 * j + 0] + pd * fv[2 * j + 0];
            float o1 = c0w * h[0][2 * j + 1] + c1w * h[1][2 * j + 1]
                     + c2w * h[2][2 * j + 1] + c3w * h[3][2 * j + 1] + pd * fv[2 * j + 1];
            out2[j] = __floats2bfloat162_rn(o0, o1);
        }
        *reinterpret_cast<uint4*>(out_ptr + (tok * 4 + d) * dim + c0) =
            *reinterpret_cast<const uint4*>(out2);
    }
    DSV41_PDL_RELEASE();
}
#endif

#if HLSE_MEGA_STAGE
// Reads the live token count strictly after `DSV41_PDL_WAIT()` via L2-coherent `ld.global.cg.u32`
// so CUDA-graph padded rows (`tok >= live`) mask their staged MegaMoE inputs identically to
// `mega_moe_stage_inputs_kernel`.
[[maybe_unused]] __device__ __forceinline__ bool dsv41_is_live_tok(
    const uint32_t* __restrict__ live_ptr, int64_t tok) {
    if (live_ptr == nullptr) return true;
    uint32_t raw_live = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(raw_live) : "l"(live_ptr) : "memory");
    return static_cast<uint32_t>(tok) < raw_live;
}

// UTCCP-swizzled row index in DeepGEMM's `shared_l1_sf_buffer` (`[hidden/128, shared_sf_tokens]`
// u32), matching `MegaMoeInputOffsets` (`block_m in {64, 128, 192}`, `sf_block_m = align128`).
[[maybe_unused]] __device__ __forceinline__ uint32_t dsv41_mega_sf_row(
    int64_t tok, int64_t block_m, int64_t sf_block_m) {
    const uint32_t utok = static_cast<uint32_t>(tok);
    const uint32_t bm = static_cast<uint32_t>(block_m);
    const uint32_t sfbm = static_cast<uint32_t>(sf_block_m);
    const uint32_t blk = utok / bm;
    const uint32_t m = utok - blk * bm;
    return blk * sfbm + (m & ~127u) + (m & 31u) * 4u + ((m >> 5) & 3u);
}

// Writes one 8-channel FP8 activation slice directly into DeepGEMM's symmetric `input_token_buffer`,
// packs 4 adjacent 32-channel UE8M0 scales across 16 warp lanes (`lane & 15 == 0`) into a single
// `uint32_t` written to both `input_sf_buffer` and UTCCP-swizzled `shared_l1_sf_buffer`, and masks
// padded rows (`!is_live`) to `codes = 0` and `scales = 0x7F7F7F7F`.
[[maybe_unused]] __device__ __forceinline__ void dsv41_store_mega_stage_q8(
    uint8_t* __restrict__ sym_unicast,
    int64_t input_token_bytes,
    int64_t input_sf_bytes,
    int64_t shared_l1_sf_bytes,
    int64_t shared_sf_tokens,
    uint32_t sf_row,
    int64_t tok,
    int c8,
    int lane,
    bool is_live,
    const uint16_t (&packed)[4],
    uint8_t exp_code) {
    uint8_t* const dst_codes = sym_unicast + input_token_bytes;
    const uint2 code_val =
        is_live ? *reinterpret_cast<const uint2*>(packed) : make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(dst_codes + tok * 5120 + c8) = code_val;

    const uint32_t e0 = is_live ? static_cast<uint32_t>(exp_code) : 0x7Fu;
    const uint32_t e1 = __shfl_down_sync(0xFFFFFFFFu, e0, 4);
    const uint32_t e2 = __shfl_down_sync(0xFFFFFFFFu, e0, 8);
    const uint32_t e3 = __shfl_down_sync(0xFFFFFFFFu, e0, 12);
    if ((lane & 15) == 0) {
        const uint32_t s4 = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
        const uint32_t sf_k = static_cast<uint32_t>(c8 >> 7);
        uint32_t* const dst_scales_u32 =
            reinterpret_cast<uint32_t*>(sym_unicast + input_sf_bytes);
        dst_scales_u32[tok * 40 + sf_k] = s4;
        uint32_t* const dst_shared_sf =
            reinterpret_cast<uint32_t*>(sym_unicast + shared_l1_sf_bytes);
        dst_shared_sf[static_cast<size_t>(sf_k) * static_cast<size_t>(shared_sf_tokens) + sf_row] =
            s4;
    }
}
#endif

#ifdef HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT
// Mega-fused `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`.
// Grid: [tokens, 1, 1], Block: 320 threads (10 warps, 3 CTAs/SM = 444 resident CTAs on GB200,
// 2 contiguous 512B/warp passes with zero stride holes, 4-thread 32-ch quant and coalesced 64-bit
// `uint2` FP8 stores, 0 spills). Uses streaming `.cs` loads/stores on dead `f`/`add_f32`/`residual`
// and write-once `h_out` while keeping `x_out`/`codes`/`scales` (or staged MegaMoE symmetric
// inputs) L2-allocating for the next GEMM/MoE.
extern "C" __global__ void __launch_bounds__(320, 3) hc_post_reduce_norm_quant_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
#if HLSE_ADD_F32
    const float* __restrict__ add_f32_ptr,
#endif
    const __nv_bfloat16* __restrict__ residual_ptr,
#if HLSE_SPLIT_WEIGHTS
    const float* __restrict__ pre_ptr,
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
#else
    const float* __restrict__ weights_ptr,
#endif
    const __nv_bfloat16* __restrict__ gamma_ptr,
#if !HLSE_SKIP_H_OUT
    __nv_bfloat16* __restrict__ h_out_ptr,
#endif
    __nv_bfloat16* __restrict__ x_out_ptr,
#if HLSE_MEGA_STAGE
    uint8_t* __restrict__ sym_unicast,
    const uint32_t* __restrict__ live_ptr,
    int64_t input_token_bytes,
    int64_t input_sf_bytes,
    int64_t shared_l1_sf_bytes,
    int64_t shared_sf_tokens,
    int64_t block_m,
    int64_t sf_block_m,
#elif !HLSE_SKIP_QUANT
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
#endif
    float eps) {
    // The RMSNorm gain: a model parameter, which no kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(gamma_ptr);
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..319
    const int warp = tid >> 5;    // 0..9
    const int lane = tid & 31;    // 0..31

    // Preload contiguous RMSNorm gains into SMEM (`10 KiB`) and L2-prefetch pass-0 branch +
    // residual streams before `ACQBULK`.
    __shared__ uint4 s_gamma[2][320];
    {
        const int64_t branch = tok * 5120 + tid * 8;
        asm volatile("prefetch.global.L2 [%0];" : : "l"(f_ptr + branch));
#if HLSE_ADD_F32
        asm volatile("prefetch.global.L2 [%0];" : : "l"(add_f32_ptr + branch));
#endif
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            asm volatile("prefetch.global.L2 [%0];"
                         : : "l"(residual_ptr + (tok * 4 + s) * 5120 + tid * 8));
        }
        const uint4 rg0 = dsv41_ld_nc_pin_u4(gamma_ptr + tid * 8);
        const uint4 rg1 = dsv41_ld_nc_pin_u4(gamma_ptr + 2560 + tid * 8);
        s_gamma[0][tid] = rg0;
        s_gamma[1][tid] = rg1;
        dsv41_pin_before_wait(
            rg0.x ^ rg0.y ^ rg0.z ^ rg0.w ^ rg1.x ^ rg1.y ^ rg1.z ^ rg1.w,
            gamma_ptr);
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

#if HLSE_MEGA_STAGE
    const bool is_live = dsv41_is_live_tok(live_ptr, tok);
    const uint32_t sf_row = dsv41_mega_sf_row(tok, block_m, sf_block_m);
#endif

    __shared__ float s_w[24];
    if (tid < 24) {
#if HLSE_SPLIT_WEIGHTS
        s_w[tid] = (tid < 4) ? dsv41_ld_f32(pre_ptr + tok * 4 + tid)
                 : (tid < 8) ? dsv41_ld_f32(post_ptr + tok * 4 + (tid - 4))
                             : dsv41_ld_f32(comb_ptr + tok * 16 + (tid - 8));
#else
        s_w[tid] = dsv41_ld_f32(weights_ptr + tok * 24 + tid);
#endif
    }
    __syncthreads();

    __shared__ uint4 s_x_bf16[2][320];
    float sq = 0.0f;

    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int c8 = (p * 320 + tid) * 8;
        uint4 rf = dsv41_ld_cs_u4(f_ptr + tok * 5120 + c8);
#if HLSE_ADD_F32
        {
            const float4 s0 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8);
            const float4 s1 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8 + 4);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rf);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 sum2[4] = {
                __floats2bfloat162_rn(f0.x + s0.x, f0.y + s0.y),
                __floats2bfloat162_rn(f1.x + s0.z, f1.y + s0.w),
                __floats2bfloat162_rn(f2.x + s1.x, f2.y + s1.y),
                __floats2bfloat162_rn(f3.x + s1.z, f3.y + s1.w),
            };
            rf = *reinterpret_cast<const uint4*>(sum2);
        }
#endif
        const uint4 rh0 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 0) * 5120 + c8);
        const uint4 rh1 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 1) * 5120 + c8);
        const uint4 rh2 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 2) * 5120 + c8);
        const uint4 rh3 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 3) * 5120 + c8);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&rh0);
        const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&rh1);
        const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&rh2);
        const __nv_bfloat162* bh3 = reinterpret_cast<const __nv_bfloat162*>(&rh3);

        float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float c0w = s_w[8 + 0 * 4 + d];
            const float c1w = s_w[8 + 1 * 4 + d];
            const float c2w = s_w[8 + 2 * 4 + d];
            const float c3w = s_w[8 + 3 * 4 + d];
            const float pd = s_w[4 + d];
            const float rd = s_w[d];
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(bf[j]);
                float2 a0 = __bfloat1622float2(bh0[j]);
                float2 a1 = __bfloat1622float2(bh1[j]);
                float2 a2 = __bfloat1622float2(bh2[j]);
                float2 a3 = __bfloat1622float2(bh3[j]);
                float o0 = c0w * a0.x + c1w * a1.x + c2w * a2.x + c3w * a3.x + pd * af.x;
                float o1 = c0w * a0.y + c1w * a1.y + c2w * a2.y + c3w * a3.y + pd * af.y;
                out2[j] = __floats2bfloat162_rn(o0, o1);
                float2 r2 = __bfloat1622float2(out2[j]);
                xa[2 * j + 0] += rd * r2.x;
                xa[2 * j + 1] += rd * r2.y;
            }
#if !HLSE_SKIP_H_OUT
            dsv41_st_cs_u4(
                h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out2));
#endif
        }

        __nv_bfloat162 xb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xb[j] = __floats2bfloat162_rn(xa[2 * j + 0], xa[2 * j + 1]);
            float2 xf = __bfloat1622float2(xb[j]);
            sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
        }
        s_x_bf16[p][tid] = *reinterpret_cast<const uint4*>(xb);
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[10];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 10) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int c8 = (p * 320 + tid) * 8;
        const uint4 rg = s_gamma[p][tid];
        const uint4 xv = s_x_bf16[p][tid];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
        __nv_bfloat162 x2[4];
#if !HLSE_SKIP_QUANT
        float y[8];
        float amax = 1e-4f;
#endif
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(bg[j]);
            const float2 fx = __bfloat1622float2(bx[j]);
            x2[j] = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
#if !HLSE_SKIP_QUANT
            const float2 fy = __bfloat1622float2(x2[j]);
            y[2 * j + 0] = fy.x;
            y[2 * j + 1] = fy.y;
            amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
#endif
        }
        if constexpr (HLSE_SKIP_X_OUT == 0) {
            *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) =
                *reinterpret_cast<const uint4*>(x2);
        }

#if !HLSE_SKIP_QUANT
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);
        uint16_t packed[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[j] = dsv41_pack_e4m3x2(y[2 * j + 0] * inv_scale, y[2 * j + 1] * inv_scale);
        }
#if HLSE_MEGA_STAGE
        dsv41_store_mega_stage_q8(
            sym_unicast, input_token_bytes, input_sf_bytes, shared_l1_sf_bytes, shared_sf_tokens,
            sf_row, tok, c8, lane, is_live, packed, exp_code);
#else
        *reinterpret_cast<uint2*>(codes_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint2*>(packed);
        if ((tid & 3) == 0) {
            const int c = c8 >> 5;
            if constexpr (HLSE_SWIZZLE_SCALES != 0) {
                dsv41_store_sf_swizzled(
                    scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), 160,
                    exp_code);
            } else {
                scales_ptr[tok * 160 + c] = exp_code;
            }
        }
#endif
#endif
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT_CLUSTER
// Cluster-split contiguous `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`,
// `dim = 5120`, `HLSE_CLUSTER in {2, 4}`:
// - `CLUSTER = 4`: 160 threads/CTA (5 warps), 1,280 ch/CTA x 4 CTAs = 5,120 ch.
// - `CLUSTER = 2`: 320 threads/CTA (10 warps), 2,560 ch/CTA x 2 CTAs = 5,120 ch.
// Every warp reads/writes 512 contiguous bytes (`uint4` per thread, zero 16B stride holes),
// executes a single pass with zero `s_gamma`/`s_x_bf16` SMEM staging, exchanges one FP32 `sq`
// partial across the cluster via hardware DSMEM (`ld.shared::cluster.f32`), and keeps `h_out`
// L2-allocating so the immediately following `hc_spread` hits GB200's 126 MB L2 cache.
extern "C" __global__ void __cluster_dims__(HLSE_CLUSTER, 1, 1)
    __launch_bounds__(640 / HLSE_CLUSTER, (HLSE_CLUSTER == 4) ? 6 : 3)
        hc_post_reduce_norm_quant_cluster_sm100(
            const __nv_bfloat16* __restrict__ f_ptr,
#if HLSE_ADD_F32
            const float* __restrict__ add_f32_ptr,
#endif
            const __nv_bfloat16* __restrict__ residual_ptr,
#if HLSE_SPLIT_WEIGHTS
            const float* __restrict__ pre_ptr,
            const float* __restrict__ post_ptr,
            const float* __restrict__ comb_ptr,
#else
            const float* __restrict__ weights_ptr,
#endif
            const __nv_bfloat16* __restrict__ gamma_ptr,
#if !HLSE_SKIP_H_OUT
            __nv_bfloat16* __restrict__ h_out_ptr,
#endif
            __nv_bfloat16* __restrict__ x_out_ptr,
#if HLSE_MEGA_STAGE
            uint8_t* __restrict__ sym_unicast,
            const uint32_t* __restrict__ live_ptr,
            int64_t input_token_bytes,
            int64_t input_sf_bytes,
            int64_t shared_l1_sf_bytes,
            int64_t shared_sf_tokens,
            int64_t block_m,
            int64_t sf_block_m,
#elif !HLSE_SKIP_QUANT
            uint8_t* __restrict__ codes_ptr,
            uint8_t* __restrict__ scales_ptr,
#endif
            float eps) {
    HLSE_PDL_CONSTANT(gamma_ptr);
    static_assert(HLSE_CLUSTER == 2 || HLSE_CLUSTER == 4, "HLSE_CLUSTER must be 2 or 4");
    static constexpr int CLUSTER = HLSE_CLUSTER;
    static constexpr int THR = 640 / CLUSTER;
    static constexpr int WARPS = THR / 32;
    static constexpr int CH_PER_CTA = 5120 / CLUSTER;
    static constexpr int SC_PER_CTA = 160 / CLUSTER;

    const int64_t tok = static_cast<int64_t>(blockIdx.x / CLUSTER);
    const int cta_rank = static_cast<int>(blockIdx.x % CLUSTER);
    const int n_rows = static_cast<int>(gridDim.x / CLUSTER);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = cta_rank * CH_PER_CTA + tid * 8;

    // Preload immutable RMSNorm gain directly into registers and L2-prefetch branch + residual
    // rows behind the predecessor kernel's tail before `ACQBULK`.
    const uint4 rg_pre = dsv41_ld_nc_pin_u4(gamma_ptr + c8);
    dsv41_pin_before_wait(rg_pre.x ^ rg_pre.y ^ rg_pre.z ^ rg_pre.w, gamma_ptr);
    {
        const int64_t branch = tok * 5120 + c8;
        asm volatile("prefetch.global.L2 [%0];" : : "l"(f_ptr + branch));
#if HLSE_ADD_F32
        asm volatile("prefetch.global.L2 [%0];" : : "l"(add_f32_ptr + branch));
#endif
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            asm volatile("prefetch.global.L2 [%0];"
                         : : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8));
        }
    }

    DSV41_PDL_WAIT();

#if HLSE_MEGA_STAGE
    const bool is_live = dsv41_is_live_tok(live_ptr, tok);
    const uint32_t sf_row = dsv41_mega_sf_row(tok, block_m, sf_block_m);
#endif

    __shared__ float s_w[24];
    __shared__ float s_sq[WARPS];
    __shared__ float s_cta_sq;
    __shared__ float s_rstd;

    if (tid < 24) {
#if HLSE_SPLIT_WEIGHTS
        s_w[tid] = (tid < 4) ? dsv41_ld_f32(pre_ptr + tok * 4 + tid)
                 : (tid < 8) ? dsv41_ld_f32(post_ptr + tok * 4 + (tid - 4))
                             : dsv41_ld_f32(comb_ptr + tok * 16 + (tid - 8));
#else
        s_w[tid] = dsv41_ld_f32(weights_ptr + tok * 24 + tid);
#endif
    }
    __syncthreads();

    uint4 rf = dsv41_ld_cs_u4(f_ptr + tok * 5120 + c8);
#if HLSE_ADD_F32
    {
        const float4 s0 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8);
        const float4 s1 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8 + 4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rf);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        __nv_bfloat162 sum2[4] = {
            __floats2bfloat162_rn(f0.x + s0.x, f0.y + s0.y),
            __floats2bfloat162_rn(f1.x + s0.z, f1.y + s0.w),
            __floats2bfloat162_rn(f2.x + s1.x, f2.y + s1.y),
            __floats2bfloat162_rn(f3.x + s1.z, f3.y + s1.w),
        };
        rf = *reinterpret_cast<const uint4*>(sum2);
    }
#endif
    const uint4 rh0 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 0) * 5120 + c8);
    const uint4 rh1 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 1) * 5120 + c8);
    const uint4 rh2 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 2) * 5120 + c8);
    const uint4 rh3 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 3) * 5120 + c8);
    const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
    const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&rh0);
    const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&rh1);
    const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&rh2);
    const __nv_bfloat162* bh3 = reinterpret_cast<const __nv_bfloat162*>(&rh3);

    float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const float c0w = s_w[8 + 0 * 4 + d];
        const float c1w = s_w[8 + 1 * 4 + d];
        const float c2w = s_w[8 + 2 * 4 + d];
        const float c3w = s_w[8 + 3 * 4 + d];
        const float pd = s_w[4 + d];
        const float rd = s_w[d];
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(bf[j]);
            const float2 a0 = __bfloat1622float2(bh0[j]);
            const float2 a1 = __bfloat1622float2(bh1[j]);
            const float2 a2 = __bfloat1622float2(bh2[j]);
            const float2 a3 = __bfloat1622float2(bh3[j]);
            const float o0 = c0w * a0.x + c1w * a1.x + c2w * a2.x + c3w * a3.x + pd * af.x;
            const float o1 = c0w * a0.y + c1w * a1.y + c2w * a2.y + c3w * a3.y + pd * af.y;
            out2[j] = __floats2bfloat162_rn(o0, o1);
            const float2 r2 = __bfloat1622float2(out2[j]);
            xa[2 * j + 0] += rd * r2.x;
            xa[2 * j + 1] += rd * r2.y;
        }
#if !HLSE_SKIP_H_OUT
        dsv41_st_cs_u4(
            h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out2));
#endif
    }

    __nv_bfloat162 xb[4];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        xb[j] = __floats2bfloat162_rn(xa[2 * j + 0], xa[2 * j + 1]);
        const float2 xf = __bfloat1622float2(xb[j]);
        sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < WARPS) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = (WARPS > 8 ? 8 : 4); d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_cta_sq = sv;
    }
    asm volatile(
        "barrier.cluster.arrive.aligned;\n"
        "barrier.cluster.wait.aligned;\n"
        : : : "memory");
    if (warp == 0) {
        float cv = 0.0f;
        if (lane < CLUSTER) {
            uint32_t local_addr, rem_addr;
            asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
                         : "=r"(local_addr)
                         : "l"(&s_cta_sq));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(rem_addr)
                         : "r"(local_addr), "r"(lane));
            asm volatile("ld.shared::cluster.f32 %0, [%1];"
                         : "=f"(cv)
                         : "r"(rem_addr));
        }
        if constexpr (CLUSTER >= 4) {
            cv += __shfl_xor_sync(0xFFFFFFFFu, cv, 2);
        }
        cv += __shfl_xor_sync(0xFFFFFFFFu, cv, 1);
        if (lane == 0) {
            s_rstd = rsqrtf(cv * (1.0f / 5120.0f) + eps);
        }
    }
    __syncthreads();
    const float rstd = s_rstd;

    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
    __nv_bfloat162 y2[4];
#if !HLSE_SKIP_QUANT
    float amax = 1e-4f;
#endif
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float2 fx = __bfloat1622float2(xb[j]);
        y2[j] = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
#if !HLSE_SKIP_QUANT
        const float2 fy = __bfloat1622float2(y2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
#endif
    }
    if constexpr (HLSE_SKIP_X_OUT == 0) {
        *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint4*>(y2);
    }

#if !HLSE_SKIP_QUANT
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fy = __bfloat1622float2(y2[j]);
        packed[j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
    }
#if HLSE_MEGA_STAGE
    dsv41_store_mega_stage_q8(
        sym_unicast, input_token_bytes, input_sf_bytes, shared_l1_sf_bytes, shared_sf_tokens,
        sf_row, tok, c8, lane, is_live, packed, exp_code);
#else
    *reinterpret_cast<uint2*>(codes_ptr + tok * 5120 + c8) =
        *reinterpret_cast<const uint2*>(packed);
    if ((tid & 3) == 0) {
        const int c = cta_rank * SC_PER_CTA + (tid >> 2);
        if constexpr (HLSE_SWIZZLE_SCALES != 0) {
            dsv41_store_sf_swizzled(scales_ptr, static_cast<int>(tok), c, n_rows, 160, exp_code);
        } else {
            scales_ptr[tok * 160 + c] = exp_code;
        }
    }
#endif
#endif
    asm volatile(
        "barrier.cluster.arrive.aligned;\n"
        "barrier.cluster.wait.aligned;\n"
        : : : "memory");
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_POST_REDUCE_NORM_QUANT_STREAM
// HBM-roofline `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`,
// large batches: 160 threads (5 warps, 4 vectorized uint4 passes/thread) fits 6-8 CTAs/SM and
// uses `ld/st.global.cs` on dead `f`/`residual` and write-once `h_out` while keeping `x_out` and
// `codes` L2-allocating for the immediate next GEMM.
extern "C" __global__ void __launch_bounds__(160, 6) hc_post_reduce_norm_quant_stream_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
#if HLSE_ADD_F32
    const float* __restrict__ add_f32_ptr,
#endif
    const __nv_bfloat16* __restrict__ residual_ptr,
#if HLSE_SPLIT_WEIGHTS
    const float* __restrict__ pre_ptr,
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
#else
    const float* __restrict__ weights_ptr,
#endif
    const __nv_bfloat16* __restrict__ gamma_ptr,
#if !HLSE_SKIP_H_OUT
    __nv_bfloat16* __restrict__ h_out_ptr,
#endif
    __nv_bfloat16* __restrict__ x_out_ptr,
#if HLSE_MEGA_STAGE
    uint8_t* __restrict__ sym_unicast,
    const uint32_t* __restrict__ live_ptr,
    int64_t input_token_bytes,
    int64_t input_sf_bytes,
    int64_t shared_l1_sf_bytes,
    int64_t shared_sf_tokens,
    int64_t block_m,
    int64_t sf_block_m,
#elif !HLSE_SKIP_QUANT
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
#endif
    float eps) {
    // The RMSNorm gain: a model parameter, which no kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(gamma_ptr);
    static constexpr int THR = 160;
    static constexpr int VECS = 5120 / (THR * 8);  // 4
    static constexpr int WARPS = THR / 32;         // 5

    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Prefetch first pass of branch/residuals and static norm gains before the PDL wait.
    // Mix weights come from `hc_spread` and MUST be read strictly after `DSV41_PDL_WAIT()`.
    {
        const int c8_0 = tid * 8;
        asm volatile("prefetch.global.L2 [%0];" : : "l"(f_ptr + tok * 5120 + c8_0));
#if HLSE_ADD_F32
        asm volatile("prefetch.global.L2 [%0];" : : "l"(add_f32_ptr + tok * 5120 + c8_0));
#endif
        asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c8_0));
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            asm volatile("prefetch.global.L2 [%0];"
                         : : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8_0));
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

#if HLSE_MEGA_STAGE
    const bool is_live = dsv41_is_live_tok(live_ptr, tok);
    const uint32_t sf_row = dsv41_mega_sf_row(tok, block_m, sf_block_m);
#endif

    __shared__ float s_w[24];
    if (tid < 24) {
#if HLSE_SPLIT_WEIGHTS
        s_w[tid] = (tid < 4) ? dsv41_ld_f32(pre_ptr + tok * 4 + tid)
                 : (tid < 8) ? dsv41_ld_f32(post_ptr + tok * 4 + (tid - 4))
                             : dsv41_ld_f32(comb_ptr + tok * 16 + (tid - 8));
#else
        s_w[tid] = dsv41_ld_f32(weights_ptr + tok * 24 + tid);
#endif
    }
    __syncthreads();

    // Stage BF16-rounded `x_acc` in static SMEM (`160 * 4 * 16 B = 10 KB`, 80 KB/SM at 8 CTAs/SM
    // << 228 KB) and keep the outer `v` loop rolled so `__launch_bounds__(160, 8)` has 0 spills.
    __shared__ uint4 s_x_bf16[VECS][THR];
    float sq = 0.0f;

#pragma unroll 1
    for (int v = 0; v < VECS; ++v) {
        const int c8 = (v * THR + tid) * 8;
        uint4 rf = dsv41_ld_cs_u4(f_ptr + tok * 5120 + c8);
#if HLSE_ADD_F32
        {
            const float4 s0 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8);
            const float4 s1 = dsv41_ld_cs_f4(add_f32_ptr + tok * 5120 + c8 + 4);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rf);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float2 f2 = __bfloat1622float2(b2[2]);
            const float2 f3 = __bfloat1622float2(b2[3]);
            __nv_bfloat162 sum2[4] = {
                __floats2bfloat162_rn(f0.x + s0.x, f0.y + s0.y),
                __floats2bfloat162_rn(f1.x + s0.z, f1.y + s0.w),
                __floats2bfloat162_rn(f2.x + s1.x, f2.y + s1.y),
                __floats2bfloat162_rn(f3.x + s1.z, f3.y + s1.w),
            };
            rf = *reinterpret_cast<const uint4*>(sum2);
        }
#endif
        const uint4 rh0 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 0) * 5120 + c8);
        const uint4 rh1 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 1) * 5120 + c8);
        const uint4 rh2 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 2) * 5120 + c8);
        const uint4 rh3 = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + 3) * 5120 + c8);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&rh0);
        const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&rh1);
        const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&rh2);
        const __nv_bfloat162* bh3 = reinterpret_cast<const __nv_bfloat162*>(&rh3);

        float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            __nv_bfloat162 out2[4];
            const float pd = s_w[4 + d];
            const float rd = s_w[d];
            const float c0 = s_w[8 + 0 * 4 + d];
            const float c1 = s_w[8 + 1 * 4 + d];
            const float c2 = s_w[8 + 2 * 4 + d];
            const float c3 = s_w[8 + 3 * 4 + d];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 af = __bfloat1622float2(bf[j]);
                float2 a0 = __bfloat1622float2(bh0[j]);
                float2 a1 = __bfloat1622float2(bh1[j]);
                float2 a2 = __bfloat1622float2(bh2[j]);
                float2 a3 = __bfloat1622float2(bh3[j]);
                float o0 = c0 * a0.x + c1 * a1.x + c2 * a2.x + c3 * a3.x + pd * af.x;
                float o1 = c0 * a0.y + c1 * a1.y + c2 * a2.y + c3 * a3.y + pd * af.y;
                out2[j] = __floats2bfloat162_rn(o0, o1);
                float2 r2 = __bfloat1622float2(out2[j]);
                xa[2 * j + 0] += rd * r2.x;
                xa[2 * j + 1] += rd * r2.y;
            }
#if !HLSE_SKIP_H_OUT
            dsv41_st_cs_u4(
                h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out2));
#endif
        }

        __nv_bfloat162 xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xb[j] = __floats2bfloat162_rn(xa[2 * j + 0], xa[2 * j + 1]);
            float2 xf = __bfloat1622float2(xb[j]);
            sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
        }
        s_x_bf16[v][tid] = *reinterpret_cast<const uint4*>(xb);
    }

#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[WARPS];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < WARPS) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

#pragma unroll 1
    for (int v = 0; v < VECS; ++v) {
        const int c8 = (v * THR + tid) * 8;
        uint4 rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
        uint4 xv = s_x_bf16[v][tid];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
        __nv_bfloat162 x2[4];
#if !HLSE_SKIP_QUANT
        float y[8];
        float amax = 1e-4f;
#endif
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(bg[j]);
            float2 fx = __bfloat1622float2(bx[j]);
            x2[j] = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
#if !HLSE_SKIP_QUANT
            float2 fy = __bfloat1622float2(x2[j]);
            y[2 * j + 0] = fy.x;
            y[2 * j + 1] = fy.y;
            amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
#endif
        }
        if constexpr (HLSE_SKIP_X_OUT == 0) {
            *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) =
                *reinterpret_cast<const uint4*>(x2);
        }

#if !HLSE_SKIP_QUANT
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);
        uint16_t packed[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[j] = dsv41_pack_e4m3x2(
                y[2 * j + 0] * inv_scale, y[2 * j + 1] * inv_scale);
        }
#if HLSE_MEGA_STAGE
        dsv41_store_mega_stage_q8(
            sym_unicast, input_token_bytes, input_sf_bytes, shared_l1_sf_bytes, shared_sf_tokens,
            sf_row, tok, c8, lane, is_live, packed, exp_code);
#else
        *reinterpret_cast<uint2*>(codes_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint2*>(packed);
        if ((tid & 3) == 0) {
            const int c = c8 >> 5;
            if constexpr (HLSE_SWIZZLE_SCALES != 0) {
                dsv41_store_sf_swizzled(
                    scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), 160, exp_code);
            } else {
                scales_ptr[tok * 160 + c] = exp_code;
            }
        }
#endif
#endif
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_ROPE_HEADS_INV_QUANT
// Zero-SMEM fused `rope_heads(inverse=true) + quantize` for `DIM = 512`, `ROPE = 64`.
// Grid: [tokens * heads, 1, 1], Block: 64 threads (2 warps, 8 channels/thread -> 512 ch/head).
extern "C" __global__ void __launch_bounds__(64) rope_heads_inv_quant_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t heads,
    float factor,
    float low,
    float high) {
    // The RoPE inverse frequencies: model parameters, which no kernel of a step writes, read before
    // the wait.
    HLSE_PDL_CONSTANT(freq_ptr);
    static constexpr bool YARN = (HLSE_YARN != 0);
    const int64_t blk = blockIdx.x;  // tok * heads + head
    const int64_t tok = blk / heads;
    const int tid = threadIdx.x;     // 0..63 -> 8 channels each = 512
    const int64_t vec_idx = blk * 64 + tid;

    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    // Preload immutable inverse frequencies (plus YaRN interpolation) before the PDL wait;
    // read mutable `positions_ptr` strictly coherently after `DSV41_PDL_WAIT()`.
    float freq_pre = 0.0f;
    if (tid < 32) {
        freq_pre = __ldg(freq_ptr + tid);
        if constexpr (YARN) {
            freq_pre = dsv41_yarn_freq(freq_pre, tid, factor, low, high);
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    if (tid < 32) {
        const float pos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
        float s, c;
        dsv41_sincosf(pos * freq_pre, &s, &c);
        s_cos[tid] = c;
        s_sin[tid] = -s;
    }
    __syncthreads();

    uint4 raw = dsv41_ld_u4(x_ptr + vec_idx * 8);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float amax = 1e-4f;
    if (tid >= 56) {
        const int pair_base = (tid - 56) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c = s_cos[pair_base + j];
            const float neg_s = s_sin[pair_base + j];
            float2 f = __bfloat1622float2(b2[j]);
            float y0 = f.x * c - f.y * neg_s;
            float y1 = f.x * neg_s + f.y * c;
            __nv_bfloat162 r2 = __floats2bfloat162_rn(y0, y1);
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
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        packed[j] = dsv41_pack_e4m3x2(
            v[2 * j + 0] * inv_scale, v[2 * j + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[vec_idx] =
        *reinterpret_cast<const uint2*>(packed);
    if ((tid & 3) == 0) {
        scales_ptr[vec_idx >> 2] = exp_code;
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_QUANTIZE
extern "C" __global__ void __launch_bounds__(256) quantize_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t rows,
    int64_t width) {
    // 1 thread = 8 BF16 (1 uint4 = 16 B); 4 consecutive lanes = 32 channels (1 scale block).
    const int64_t n_u4 = rows * (width >> 3);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n_u4) {
        return;
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    uint4 raw = dsv41_ld_u4(x_ptr + idx * 8);
    uint32_t* p = reinterpret_cast<uint32_t*>(&raw);
    float v[8];
    float amax = 1e-4f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f =
            __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&p[k]));
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        packed[k] = dsv41_pack_e4m3x2(
            v[2 * k] * inv_scale, v[2 * k + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] =
        *reinterpret_cast<uint2*>(packed);
    if ((threadIdx.x & 3) == 0) {
        if constexpr (HLSE_SWIZZLE_SCALES != 0) {
            const int k_sf = static_cast<int>(width >> 5);
            const int64_t g_idx = idx >> 2;
            const int r = (g_idx <= 0x7FFFFFFFLL)
                ? (static_cast<int32_t>(g_idx) / k_sf)
                : static_cast<int>(g_idx / k_sf);
            const int c = static_cast<int>(g_idx - static_cast<int64_t>(r) * k_sf);
            dsv41_store_sf_swizzled(
                scales_ptr, r, c, static_cast<int>(rows), k_sf, exp_code);
        } else {
            scales_ptr[idx >> 2] = exp_code;
        }
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_SPLIT_Q_KV_NORM_COMMIT
// Fused `split_q_kv_norm` + `commit` (Q_DIM = 1280, KV_DIM = 512, ROPE = 64).
// Grid: [tokens, 1, 1], Block: 224 threads (warps 0..4 = Q norm+quant, warps 5..6 = KV norm+RoPE+commit).
//
// A token writes its row of each plane at its cache slot `slots[tok]` (`page · page_size +
// offset`, -1 for none), the base's slot of the token's own position, which the base computed
// from the row's table where its block is writable: the kernel derives no row of its own from
// the tables, so it writes no block the base did not give the token.
//
// `HLSE_AFTER_QUERY` builds the variant launched directly after the fused q-norm `wq_b`
// (`block_linear_sm100.cu`, op 14), which releases its dependents only after its own wait, so
// `wq_kv`'s `q_kv` and the step's positions and slots are complete when this kernel starts. It
// reads them and computes both rows before its wait, while `wq_b` multiplies; only its stores
// follow the wait.
extern "C" __global__ void __launch_bounds__(224) split_q_kv_norm_commit_sm100(
    const __nv_bfloat16* __restrict__ q_kv_ptr,
    const __nv_bfloat16* __restrict__ q_norm_ptr,
    const __nv_bfloat16* __restrict__ kv_norm_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int64_t* __restrict__ slots_ptr,
    const float* __restrict__ freq_ptr,
    const float* __restrict__ proj_ptr,
    uint8_t* __restrict__ qr_codes_ptr,
#if HLSE_SCALE_LAYOUT == 2
    uint32_t* __restrict__ qr_scales_ptr,
#else
    uint8_t* __restrict__ qr_scales_ptr,
#endif
    __nv_bfloat16* __restrict__ win_plane_ptr,
    __nv_bfloat16* __restrict__ pool_kv_plane_ptr,
    __nv_bfloat16* __restrict__ pool_sc_plane_ptr,
    int64_t width,
    int64_t page_size,
    int64_t page_stride,
    int64_t window_off,
    float eps,
    float factor,
    float low,
    float high) {
    // The query and KV RMSNorm gains and the RoPE inverse frequencies: model parameters, which no
    // kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(q_norm_ptr);
    HLSE_PDL_CONSTANT(kv_norm_ptr);
    HLSE_PDL_CONSTANT(freq_ptr);
    // Every thread releases the dependents right after its wait, before any work, so the
    // attention launched after it becomes resident while it runs; a dependent may read before
    // its own wait what the launches before this one produced.
    HLSE_PDL_TRIGGER_AFTER_WAIT();
    static constexpr bool YARN = (HLSE_YARN != 0);
    static constexpr int RATIO = HLSE_RATIO;
    static constexpr bool AFTER_QUERY = (HLSE_AFTER_QUERY != 0);
#if HLSE_AFTER_QUERY
    // Complete when this kernel starts: written before `wq_b`, whose wait precedes its release.
    HLSE_PDL_UPSTREAM(mxfp8_warp_splitk_sm100, q_kv_ptr);
    HLSE_PDL_UPSTREAM(mxfp8_warp_splitk_sm100, positions_ptr);
    HLSE_PDL_UPSTREAM(mxfp8_warp_splitk_sm100, slots_ptr);
#endif
    // The pools' projections are step data read only after the wait: the variant that reads
    // before it serves the layers without a compressor.
    static_assert(!AFTER_QUERY || RATIO <= 1, "HLSE_AFTER_QUERY serves layers without pools");
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = q_kv_ptr + tok * 1792;

    __shared__ float s_qsq[5];
    __shared__ float s_ksq[2];
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];

    // Preload ONLY truly immutable checkpoint weights (`q_norm`, `kv_norm`, `freq` + YaRN) before
    // `DSV41_PDL_WAIT()`; every mutable per-step metadata buffer (`slots`, `positions`) and
    // dynamic input (`q_kv`, `proj`) is loaded strictly coherently after `ACQBULK`.
    uint4 rg_pre;
    float freq_pre = 0.0f;
    if (warp < 5) {
        rg_pre = dsv41_ld_nc_u4(q_norm_ptr + tid * 8);
    } else {
        const int ktid = tid - 160;
        rg_pre = dsv41_ld_nc_u4(kv_norm_ptr + ktid * 8);
        if (ktid < 32) {
            freq_pre = __ldg(freq_ptr + ktid);
            if constexpr (YARN) {
                freq_pre = dsv41_yarn_freq(freq_pre, ktid, factor, low, high);
            }
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    // The release follows at once, so the dependent's launch and its pre-wait work overlap this
    // kernel's whole body; the dependent's own wait still waits for this grid to complete. After
    // the fused `wq_b` the inputs are complete already, and each thread waits (and releases)
    // directly before its first store instead.
    if constexpr (!AFTER_QUERY) {
        DSV41_PDL_WAIT();
        DSV41_PDL_RELEASE();
    }

    if (warp < 5) {
        const int c8 = tid * 8;
        const uint4 rx = dsv41_ld_u4(row + c8);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bx[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
        }
        if (lane == 0) s_qsq[warp] = sq;
        asm volatile("bar.sync 1, 160;" ::: "memory");
        const float tot = s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3] + s_qsq[4];
        const float rms = rsqrtf(tot * (1.0f / 1280.0f) + eps);

        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
        float y[8];
        float amax = 1e-4f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(bg[j]);
            const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
            const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
            y[2 * j] = y0;
            y[2 * j + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
        uint16_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
        }
        if constexpr (AFTER_QUERY) {
            DSV41_PDL_WAIT();
            DSV41_PDL_RELEASE();
        }
        *reinterpret_cast<uint2*>(qr_codes_ptr + tok * 1280 + c8) =
            *reinterpret_cast<const uint2*>(pk);
#if HLSE_SCALE_LAYOUT == 2
        // Pack 4 consecutive 32-channel E8M0 scales held at lanes `base+{0,4,8,12}` of the same
        // warp into one DeepGEMM MN-major `[1280 / 128, align128(tokens)]` u32, with distributed
        // `0x7F7F7F7Fu` padding across `tokens..align128(tokens)`.
        {
            const uint32_t b0 = static_cast<uint32_t>(ec);
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 8);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 12);
            if ((tid & 15) == 0) {
                const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                const int64_t rows = static_cast<int64_t>(gridDim.x);
                const int64_t aligned_m = (rows + 127) & ~127LL;
                const int64_t base = static_cast<int64_t>(tid >> 4) * aligned_m;
                qr_scales_ptr[base + tok] = packed;
                if (rows & 127) {
#pragma unroll 1
                    for (int64_t pr = rows + tok; pr < aligned_m; pr += rows) {
                        qr_scales_ptr[base + pr] = 0x7F7F7F7Fu;
                    }
                }
            }
        }
#else
        if ((tid & 3) == 0) {
            const int c = tid >> 2;
            if constexpr (HLSE_SCALE_LAYOUT == 1) {
                dsv41_store_sf_swizzled(
                    qr_scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), 40, ec);
            } else {
                qr_scales_ptr[tok * 40 + c] = ec;
            }
        }
#endif
    } else {
        const int64_t slot = dsv41_ld_i64(slots_ptr + tok);
        if (slot >= 0) {
            const int ktid = tid - 160;
            const int kw = ktid >> 5;
            const int c8 = ktid * 8;

            // Issue global KV row load before `sincosf` so HBM/L2 latency overlaps with warp-5 SFU
            // trig.
            const uint4 rx = dsv41_ld_u4(row + 1280 + c8);
            if (ktid < 32) {
                const int32_t raw_pos = dsv41_ld_i32(positions_ptr + tok);
                float s, c;
                dsv41_sincosf(static_cast<float>(raw_pos) * freq_pre, &s, &c);
                s_cos[ktid] = c;
                s_sin[ktid] = s;
            }

            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
            float v[8];
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(bx[j]);
                v[2 * j] = f.x;
                v[2 * j + 1] = f.y;
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
#pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
            }
            if (lane == 0) s_ksq[kw] = sq;
            // Synchronizes `s_ksq` and warp-5's `s_cos`/`s_sin` with memory clobber.
            asm volatile("bar.sync 2, 64;" ::: "memory");
            const float rms = rsqrtf((s_ksq[0] + s_ksq[1]) * (1.0f / 512.0f) + eps);

            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
            float y[8];
            float amax = 1e-4f;
            if (ktid >= 56) {
                const int pair_base = (ktid - 56) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fg = __bfloat1622float2(bg[j]);
                    const float x0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                    const float x1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                    const float c = s_cos[pair_base + j];
                    const float s = s_sin[pair_base + j];
                    const float r0 = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                    const float r1 = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
                    y[2 * j] = r0;
                    y[2 * j + 1] = r1;
                    amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fg = __bfloat1622float2(bg[j]);
                    const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                    const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                    y[2 * j] = y0;
                    y[2 * j + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
            const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
            const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
            uint16_t pk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
            }

            // The row's element in each plane, at the token's cache slot (`page · page_size +
            // offset`): pages lie `page_stride` apart (a field of the context's pages in the device
            // arena), a page's rows `width` apart.
            const int64_t pg = slot / page_size;
            const int64_t pg_off = slot % page_size;
            const int64_t row_idx = pg * page_stride + pg_off * width;

            if constexpr (AFTER_QUERY) {
                DSV41_PDL_WAIT();
                DSV41_PDL_RELEASE();
            }
            uint8_t* win_base = reinterpret_cast<uint8_t*>(win_plane_ptr + row_idx + window_off);
            *reinterpret_cast<uint2*>(win_base + c8) = *reinterpret_cast<const uint2*>(pk);
            if ((ktid & 3) == 0) {
                win_base[512 + (ktid >> 2)] = ec;
            }

            if constexpr (RATIO > 1) {
                float* kv_dst = reinterpret_cast<float*>(pool_kv_plane_ptr + row_idx);
                float* sc_dst = reinterpret_cast<float*>(pool_sc_plane_ptr + row_idx);
                const float* pbase = proj_ptr + tok * 1024;
                *reinterpret_cast<float4*>(kv_dst + c8 + 0) = dsv41_ld_f32x4(pbase + c8 + 0);
                *reinterpret_cast<float4*>(kv_dst + c8 + 4) = dsv41_ld_f32x4(pbase + c8 + 4);
                *reinterpret_cast<float4*>(sc_dst + c8 + 0) = dsv41_ld_f32x4(pbase + 512 + c8 + 0);
                *reinterpret_cast<float4*>(sc_dst + c8 + 4) = dsv41_ld_f32x4(pbase + 512 + c8 + 4);
            }
        }
    }
}
#endif

#ifdef HLSE_KERNEL_ROPE_HEADS_INDEX
__device__ __forceinline__ float dsv41_fp4_round(float x) {
    const float a = fabsf(x);
    const float m = (a <= 0.25f) ? 0.0f
                    : (a < 0.75f) ? 0.5f
                    : (a <= 1.25f) ? 1.0f
                    : (a < 1.75f) ? 1.5f
                    : (a <= 2.5f) ? 2.0f
                    : (a < 3.5f) ? 3.0f
                    : (a <= 5.0f) ? 4.0f
                    : 6.0f;
    return (m == 0.0f) ? 0.0f : copysignf(m, x);
}

// Zero-SMEM vectorized `rope_heads_index` (heads=32, dim=128, rope=64 -> E2M1-in-E4M3 + UE8M0).
// Supports reading indexer query columns in place from a merged `[tokens, HLSE_X_STRIDE]` buffer
// at column offset `HLSE_X_OFFSET` (defaults to contiguous 4096 / 0).
// Grid: [ceil(tokens * 512 / 256), 1, 1], Block: 256 threads.
#ifndef HLSE_X_STRIDE
#define HLSE_X_STRIDE 4096
#endif
#ifndef HLSE_X_OFFSET
#define HLSE_X_OFFSET 0
#endif
extern "C" __global__ void __launch_bounds__(256) rope_heads_index_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t tokens,
    float factor,
    float low,
    float high) {
    // The RoPE inverse frequencies: model parameters, which no kernel of a step writes, read before
    // the wait.
    HLSE_PDL_CONSTANT(freq_ptr);
    static constexpr bool YARN = (HLSE_YARN != 0);
    const int64_t tok = static_cast<int64_t>(blockIdx.x >> 1);
    if (tok >= tokens) return;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int h_t = static_cast<int>(idx & 15);

    // Every thread in this 256-thread CTA shares `tok = blockIdx.x >> 1`. Preload immutable
    // `freq_ptr` (+ YaRN) before the PDL wait; read mutable `positions_ptr` coherently after.
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    float freq_pre = 0.0f;
    if (threadIdx.x < 32) {
        freq_pre = __ldg(freq_ptr + threadIdx.x);
        if constexpr (YARN) {
            freq_pre = dsv41_yarn_freq(freq_pre, threadIdx.x, factor, low, high);
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    // Overlap 128-bit query load latency with warp-0's `positions_ptr` load + `sincosf`.
    const int64_t in_tok = static_cast<int64_t>(idx & 511) * 8;
    const uint4 raw = dsv41_ld_u4(x_ptr + tok * HLSE_X_STRIDE + HLSE_X_OFFSET + in_tok);
    if (threadIdx.x < 32) {
        const float fpos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
        float s, c;
        dsv41_sincosf(fpos * freq_pre, &s, &c);
        s_cos[threadIdx.x] = c;
        s_sin[threadIdx.x] = s;
    }
    __syncthreads();

    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float amax = 6.0f * 1.1754943508222875e-38f;
    if (h_t >= 8) {
        const int pair_base = (h_t - 8) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            const float c = s_cos[pair_base + j];
            const float s = s_sin[pair_base + j];
            const float r0 = __bfloat162float(__float2bfloat16(f.x * c - f.y * s));
            const float r1 = __bfloat162float(__float2bfloat16(f.x * s + f.y * c));
            v[2 * j] = r0;
            v[2 * j + 1] = r1;
            amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 6.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
#if defined(HLSE_PACK_FP4) && (HLSE_PACK_FP4 != 0)
    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nib = dsv41_e2m1_nibble(fminf(fmaxf(v[j] * inv, -6.0f), 6.0f));
        packed |= nib << (j * 4);
    }
    reinterpret_cast<uint32_t*>(codes_ptr)[idx] = packed;
#else
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pk[j] = dsv41_pack_e4m3x2(
            dsv41_fp4_round(v[2 * j] * inv), dsv41_fp4_round(v[2 * j + 1] * inv));
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] = *reinterpret_cast<const uint2*>(pk);
#endif
    if ((threadIdx.x & 3) == 0) {
        scales_ptr[idx >> 2] = ec;
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_SWIGLU_QUANT
__device__ __forceinline__ float dsv41_silu_fast(float x) {
    float neg_e;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(neg_e) : "f"(-x * 1.4426950408889634f));
    float inv;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + neg_e));
    return x * inv;
}

// Zero-SMEM vectorized `swiglu_quant` (1 thread = 8 elements; 4 lanes = 32-ch scale block).
// Grid: [ceil(tokens * (width / 8) / 256), 1, 1], Block: 256 threads. Requires `width % 32 == 0`.
extern "C" __global__ void __launch_bounds__(256) swiglu_quant_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t tokens,
    int64_t width,
    float limit) {
    const int64_t g_vec = width >> 3;
    const int64_t total_u4 = tokens * g_vec;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_u4) return;

    const int64_t tok = (total_u4 <= 0x7FFFFFFFLL)
        ? static_cast<int64_t>(static_cast<int32_t>(idx) / static_cast<int32_t>(g_vec))
        : (idx / g_vec);
    const int64_t c8 = (idx - tok * g_vec) << 3;

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    const __nv_bfloat16* row = x_ptr + tok * (2 * width);
    const uint4 rg = dsv41_ld_u4(row + c8);
    const uint4 ru = dsv41_ld_u4(row + width + c8);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);

    float h[8];
    float amax = 1e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float2 fu = __bfloat1622float2(bu[j]);
        const float g0 = fminf(fg.x, limit);
        const float g1 = fminf(fg.y, limit);
        const float u0 = fminf(fmaxf(fu.x, -limit), limit);
        const float u1 = fminf(fmaxf(fu.y, -limit), limit);
        const float h0 = __bfloat162float(__float2bfloat16(dsv41_silu_fast(g0) * u0));
        const float h1 = __bfloat162float(__float2bfloat16(dsv41_silu_fast(g1) * u1));
        h[2 * j] = h0;
        h[2 * j + 1] = h1;
        amax = fmaxf(amax, fmaxf(fabsf(h0), fabsf(h1)));
    }
    const unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pk[j] = dsv41_pack_e4m3x2(h[2 * j] * inv, h[2 * j + 1] * inv);
    }
    *reinterpret_cast<uint2*>(codes_ptr + tok * width + c8) = *reinterpret_cast<const uint2*>(pk);
    if ((threadIdx.x & 3) == 0) {
        if constexpr (HLSE_SWIZZLE_SCALES != 0) {
            dsv41_store_sf_swizzled(
                scales_ptr,
                static_cast<int>(tok),
                static_cast<int>(c8 >> 5),
                static_cast<int>(tokens),
                static_cast<int>(width >> 5),
                ec);
        } else {
            scales_ptr[idx >> 2] = ec;
        }
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_ENGRAM_HASH
// PDL CUDA Engram n-gram hashing on the main stream: 1 warp per token (4 tokens per 128-thread
// CTA), the body shared with the forked hash + lookup launch (`engram_hash.cuh`).
#include "engram_hash.cuh"

extern "C" __global__ void __launch_bounds__(128) engram_hash_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const uint32_t* __restrict__ offsets_ptr,
    const uint32_t* __restrict__ history_ptr,
    const int32_t* __restrict__ map_ptr,
    const uint32_t* __restrict__ multipliers_ptr,
    const int32_t* __restrict__ primes_ptr,
    const int32_t* __restrict__ starts_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t vocabulary) {
    // The engram's vocabulary map and hash tables: model parameters, which no kernel of a step
    // writes.
    HLSE_PDL_CONSTANT(map_ptr);
    HLSE_PDL_CONSTANT(multipliers_ptr);
    HLSE_PDL_CONSTANT(primes_ptr);
    HLSE_PDL_CONSTANT(starts_ptr);
    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();
    dsv41_engram_hash<HLSE_LAYERS, HLSE_NGRAM, HLSE_HEADS,
                      HLSE_PER_TOKEN_HISTORY != 0>(
        ids_ptr, positions_ptr, offsets_ptr, history_ptr, map_ptr, multipliers_ptr, primes_ptr,
        starts_ptr, out_ptr, requests, tokens, vocabulary);
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_ENGRAM_LOOKUP
// PDL CUDA Engram MXFP8 table lookup: 1 warp per `(token, col)`, exact `e4m3x2 -> f16x2 -> f32`
// scaled by UE8M0 power-of-two into coalesced BF16 stores.
// Grid: [tokens, COLS, 1], Block: 32 threads. Requires `DIM % 32 == 0`.
extern "C" __global__ void __launch_bounds__(32) engram_lookup_sm100(
    const int32_t* __restrict__ hashes_ptr,
    const uint8_t* __restrict__ table_ptr,
    const uint8_t* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t layer,
    int64_t first,
    int64_t rows) {
    // The engram's embedding table and its scales: model parameters, which no kernel of a step
    // writes, read before the wait.
    HLSE_PDL_CONSTANT(table_ptr);
    HLSE_PDL_CONSTANT(scale_ptr);
    static constexpr int LAYERS = HLSE_LAYERS;
    static constexpr int COLS = HLSE_COLS;
    static constexpr int DIM = HLSE_DIM;

    const int64_t tok = blockIdx.x;
    const int64_t col = blockIdx.y;
    const int lane = threadIdx.x;

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    const int64_t row = static_cast<int64_t>(dsv41_ld_i32(hashes_ptr + (tok * LAYERS + layer) * COLS + col)) - first;
    const bool mine = (row >= 0) && (row < rows);
    __nv_bfloat16* dst = out_ptr + (tok * COLS + col) * DIM;

    if (!mine) {
        if constexpr ((DIM % 128) == 0) {
#pragma unroll
            for (int c4 = lane * 4; c4 < DIM; c4 += 128) {
                *reinterpret_cast<uint2*>(dst + c4) = make_uint2(0u, 0u);
            }
        } else if constexpr ((DIM % 64) == 0) {
#pragma unroll
            for (int c2 = lane * 2; c2 < DIM; c2 += 64) {
                *reinterpret_cast<uint32_t*>(dst + c2) = 0u;
            }
        } else {
#pragma unroll
            for (int c = lane; c < DIM; c += 32) {
                *reinterpret_cast<uint16_t*>(dst + c) = 0u;
            }
        }
    } else {
        const uint8_t* t_row = table_ptr + row * DIM;
        const uint8_t* s_row = scale_ptr + row * (DIM >> 5);
        if constexpr ((DIM % 128) == 0) {
#pragma unroll
            for (int c4 = lane * 4; c4 < DIM; c4 += 128) {
                const uint32_t packed4 = __ldg(reinterpret_cast<const uint32_t*>(t_row + c4));
                const uint8_t sc_byte = __ldg(s_row + (c4 >> 5));
                const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
                const float2 f0 = dsv41_e4m3x2_to_f32x2(static_cast<uint16_t>(packed4 & 0xFFFFu));
                const float2 f1 = dsv41_e4m3x2_to_f32x2(static_cast<uint16_t>(packed4 >> 16));
                __nv_bfloat162 out2[2] = {
                    __floats2bfloat162_rn(f0.x * scale, f0.y * scale),
                    __floats2bfloat162_rn(f1.x * scale, f1.y * scale),
                };
                *reinterpret_cast<uint2*>(dst + c4) = *reinterpret_cast<const uint2*>(out2);
            }
        } else if constexpr ((DIM % 64) == 0) {
#pragma unroll
            for (int c2 = lane * 2; c2 < DIM; c2 += 64) {
                const uint16_t packed2 = __ldg(reinterpret_cast<const uint16_t*>(t_row + c2));
                const uint8_t sc_byte = __ldg(s_row + (c2 >> 5));
                const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
                const float2 f0 = dsv41_e4m3x2_to_f32x2(packed2);
                *reinterpret_cast<__nv_bfloat162*>(dst + c2) =
                    __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
            }
        } else {
#pragma unroll
            for (int c = lane; c < DIM; c += 32) {
                const uint16_t packed1 = static_cast<uint16_t>(__ldg(t_row + c));
                const uint8_t sc_byte = __ldg(s_row + (c >> 5));
                const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
                const float2 f0 = dsv41_e4m3x2_to_f32x2(packed1);
                dst[c] = __float2bfloat16_rn(f0.x * scale);
            }
        }
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_ENGRAM_GATE
// Single-pass PDL CUDA Engram signed-sqrt stream gate for `DIM = 5120`, `HC = 4`.
// Grid: [tokens, HC, 1], Block: 320 threads (10 warps, 16 BF16s/thread = 2 x uint4).
// Preloads `h`, `q_weight`, and `k_weight` before `DSV41_PDL_WAIT()` behind the `wkv` GEMM tail
// and keeps `h` register-resident, eliminating Triton's second full HBM pass over `h`.
extern "C" __global__ void __launch_bounds__(320, 4) engram_gate_sm100(
    const __nv_bfloat16* __restrict__ h_ptr,
    const __nv_bfloat16* __restrict__ kv_ptr,
    const __nv_bfloat16* __restrict__ q_weight_ptr,
    const __nv_bfloat16* __restrict__ k_weight_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float eps) {
    // The gate's query and key RMSNorm gains: model parameters, which no kernel of a step writes,
    // read before the wait.
    HLSE_PDL_CONSTANT(q_weight_ptr);
    HLSE_PDL_CONSTANT(k_weight_ptr);
    static constexpr int HC = HLSE_HC;
    static constexpr int DIM = 5120;

    const int64_t tok = blockIdx.x;
    const int64_t stream = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // L2-prefetch dynamic `h` and preload ONLY immutable checkpoint weights (`q_weight`, `k_weight`)
    // before `DSV41_PDL_WAIT()`. Dynamic `h_ptr` is read strictly coherently after `ACQBULK` so
    // `ptxas` never hoists or routes recycled `Tensor::temporary` reads through `LDG.E.CONSTANT`.
    const int64_t h_off = (tok * HC + stream) * DIM;
    const int64_t w_off = stream * DIM;
    asm volatile("prefetch.global.L2 [%0];" : : "l"(h_ptr + h_off + tid * 16));
    const uint4 q0 = dsv41_ld_nc_u4(q_weight_ptr + w_off + tid * 16 + 0);
    const uint4 q1 = dsv41_ld_nc_u4(q_weight_ptr + w_off + tid * 16 + 8);
    const uint4 k0 = dsv41_ld_nc_u4(k_weight_ptr + w_off + tid * 16 + 0);
    const uint4 k1 = dsv41_ld_nc_u4(k_weight_ptr + w_off + tid * 16 + 8);

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    const uint4 h0 = dsv41_ld_u4(h_ptr + h_off + tid * 16 + 0);
    const uint4 h1 = dsv41_ld_u4(h_ptr + h_off + tid * 16 + 8);

    float hs = 0.0f;
    {
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(bh0[j]);
            float2 b = __bfloat1622float2(bh1[j]);
            hs = fmaf(a.x, a.x, fmaf(a.y, a.y, hs));
            hs = fmaf(b.x, b.x, fmaf(b.y, b.y, hs));
        }
    }

    // `kv_ptr` is the immediately preceding `wkv` GEMM output; use coherent `dsv41_ld_u4` so
    // `ptxas` cannot hoist `key` or `value` reads above `ACQBULK`.
    const int64_t kv_base = tok * (HC + 1) * DIM;
    const uint4 key0 = dsv41_ld_u4(kv_ptr + kv_base + stream * DIM + tid * 16 + 0);
    const uint4 key1 = dsv41_ld_u4(kv_ptr + kv_base + stream * DIM + tid * 16 + 8);

    float ks = 0.0f;
    float dot = 0.0f;
    {
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* bq0 = reinterpret_cast<const __nv_bfloat162*>(&q0);
        const __nv_bfloat162* bk0 = reinterpret_cast<const __nv_bfloat162*>(&k0);
        const __nv_bfloat162* bkey0 = reinterpret_cast<const __nv_bfloat162*>(&key0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(bh0[j]);
            float2 fq = __bfloat1622float2(bq0[j]);
            float2 fk = __bfloat1622float2(bk0[j]);
            float2 fkey = __bfloat1622float2(bkey0[j]);
            ks = fmaf(fkey.x, fkey.x, fmaf(fkey.y, fkey.y, ks));
            dot = fmaf(fh.x * (fq.x * fk.x), fkey.x, fmaf(fh.y * (fq.y * fk.y), fkey.y, dot));
        }
        const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const __nv_bfloat162* bq1 = reinterpret_cast<const __nv_bfloat162*>(&q1);
        const __nv_bfloat162* bk1 = reinterpret_cast<const __nv_bfloat162*>(&k1);
        const __nv_bfloat162* bkey1 = reinterpret_cast<const __nv_bfloat162*>(&key1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(bh1[j]);
            float2 fq = __bfloat1622float2(bq1[j]);
            float2 fk = __bfloat1622float2(bk1[j]);
            float2 fkey = __bfloat1622float2(bkey1[j]);
            ks = fmaf(fkey.x, fkey.x, fmaf(fkey.y, fkey.y, ks));
            dot = fmaf(fh.x * (fq.x * fk.x), fkey.x, fmaf(fh.y * (fq.y * fk.y), fkey.y, dot));
        }
    }

#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        hs += __shfl_xor_sync(0xFFFFFFFFu, hs, d);
        ks += __shfl_xor_sync(0xFFFFFFFFu, ks, d);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
    }
    __shared__ float s_red[3][10];
    if (lane == 0) {
        s_red[0][warp] = hs;
        s_red[1][warp] = ks;
        s_red[2][warp] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 10) ? s_red[0][lane] : 0.0f;
        float tk = (lane < 10) ? s_red[1][lane] : 0.0f;
        float td = (lane < 10) ? s_red[2][lane] : 0.0f;
#pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            th += __shfl_xor_sync(0xFFFFFFFFu, th, d);
            tk += __shfl_xor_sync(0xFFFFFFFFu, tk, d);
            td += __shfl_xor_sync(0xFFFFFFFFu, td, d);
        }
        if (lane == 0) {
            const float rstd = rsqrtf(th * (1.0f / static_cast<float>(DIM)) + eps) *
                               rsqrtf(tk * (1.0f / static_cast<float>(DIM)) + eps);
            const float d_scaled = td * rstd * rsqrtf(static_cast<float>(DIM));
            const float root = sqrtf(fmaxf(fabsf(d_scaled), 1e-6f));
            const float signed_root = (d_scaled < 0.0f) ? -root : root;
            s_red[0][0] = 1.0f / (1.0f + expf(-signed_root));
        }
    }
    __syncthreads();
    const float gate = s_red[0][0];

    const uint4 val0 = dsv41_ld_u4(kv_ptr + kv_base + HC * DIM + tid * 16 + 0);
    const uint4 val1 = dsv41_ld_u4(kv_ptr + kv_base + HC * DIM + tid * 16 + 8);
    {
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* bv0 = reinterpret_cast<const __nv_bfloat162*>(&val0);
        __nv_bfloat162 o0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(bh0[j]);
            float2 fv = __bfloat1622float2(bv0[j]);
            o0[j] = __floats2bfloat162_rn(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y));
        }
        *reinterpret_cast<uint4*>(out_ptr + h_off + tid * 16 + 0) = *reinterpret_cast<const uint4*>(o0);

        const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const __nv_bfloat162* bv1 = reinterpret_cast<const __nv_bfloat162*>(&val1);
        __nv_bfloat162 o1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(bh1[j]);
            float2 fv = __bfloat1622float2(bv1[j]);
            o1[j] = __floats2bfloat162_rn(fmaf(gate, fv.x, fh.x), fmaf(gate, fv.y, fh.y));
        }
        *reinterpret_cast<uint4*>(out_ptr + h_off + tid * 16 + 8) = *reinterpret_cast<const uint4*>(o1);
    }
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_SPLIT_Q_KV_NORM
// Fused PDL CUDA `split_q_kv_norm` (Q_DIM = 1280, KV_DIM = 512, ROPE = 64) for DSpark blocks.
// Grid: [tokens, 1, 1], Block: 224 threads (warps 0..4 = Q norm+MXFP8, warps 5..6 = KV norm+RoPE+MXFP8).
// Preloads static norm weights + warp-5 32-lane `sincosf` before `DSV41_PDL_WAIT()`.
extern "C" __global__ void __launch_bounds__(224) split_q_kv_norm_sm100(
    const __nv_bfloat16* __restrict__ q_kv_ptr,
    const __nv_bfloat16* __restrict__ q_norm_ptr,
    const __nv_bfloat16* __restrict__ kv_norm_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ qr_codes_ptr,
#if HLSE_SCALE_LAYOUT == 2
    uint32_t* __restrict__ qr_scales_ptr,
#else
    uint8_t* __restrict__ qr_scales_ptr,
#endif
    uint8_t* __restrict__ key_codes_ptr,
    uint8_t* __restrict__ key_scales_ptr,
    float eps,
    float factor,
    float low,
    float high) {
    // The query and KV RMSNorm gains and the RoPE inverse frequencies: model parameters, which no
    // kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(q_norm_ptr);
    HLSE_PDL_CONSTANT(kv_norm_ptr);
    HLSE_PDL_CONSTANT(freq_ptr);
    static constexpr bool YARN = (HLSE_YARN != 0);
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_qsq[5];
    __shared__ float s_ksq[2];
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];

    const __nv_bfloat16* row = q_kv_ptr + tok * 1792;
    uint4 rg_pre;
    float freq_pre = 0.0f;
    if (warp < 5) {
        rg_pre = dsv41_ld_nc_u4(q_norm_ptr + tid * 8);
    } else {
        const int ktid = tid - 160;
        rg_pre = dsv41_ld_nc_u4(kv_norm_ptr + ktid * 8);
        if (ktid < 32) {
            freq_pre = __ldg(freq_ptr + ktid);
            if constexpr (YARN) {
                freq_pre = dsv41_yarn_freq(freq_pre, ktid, factor, low, high);
            }
        }
    }

    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    if (warp < 5) {
        const int c8 = tid * 8;
        const uint4 rx = dsv41_ld_u4(row + c8);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bx[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
        }
        if (lane == 0) s_qsq[warp] = sq;
        asm volatile("bar.sync 1, 160;" ::: "memory");
        const float tot = s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3] + s_qsq[4];
        const float rms = rsqrtf(tot * (1.0f / 1280.0f) + eps);

        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
        float y[8];
        float amax = 1e-4f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(bg[j]);
            const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
            const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
            y[2 * j] = y0;
            y[2 * j + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
        uint16_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
        }
        *reinterpret_cast<uint2*>(qr_codes_ptr + tok * 1280 + c8) =
            *reinterpret_cast<const uint2*>(pk);
#if HLSE_SCALE_LAYOUT == 2
        {
            const uint32_t b0 = static_cast<uint32_t>(ec);
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 8);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 12);
            if ((tid & 15) == 0) {
                const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                const int64_t rows = static_cast<int64_t>(gridDim.x);
                const int64_t aligned_m = (rows + 127) & ~127LL;
                const int64_t base = static_cast<int64_t>(tid >> 4) * aligned_m;
                qr_scales_ptr[base + tok] = packed;
                if (rows & 127) {
#pragma unroll 1
                    for (int64_t pr = rows + tok; pr < aligned_m; pr += rows) {
                        qr_scales_ptr[base + pr] = 0x7F7F7F7Fu;
                    }
                }
            }
        }
#else
        if ((tid & 3) == 0) {
            const int c = tid >> 2;
            if constexpr (HLSE_SCALE_LAYOUT == 1) {
                dsv41_store_sf_swizzled(
                    qr_scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), 40, ec);
            } else {
                qr_scales_ptr[tok * 40 + c] = ec;
            }
        }
#endif
        DSV41_PDL_RELEASE();
    } else {
        const int ktid = tid - 160;
        const int kw = ktid >> 5;
        const int c8 = ktid * 8;

        const uint4 rx = dsv41_ld_u4(row + 1280 + c8);
        if (ktid < 32) {
            const float fpos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
            float s, c;
            dsv41_sincosf(fpos * freq_pre, &s, &c);
            s_cos[ktid] = c;
            s_sin[ktid] = s;
        }

        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bx[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
        }
        if (lane == 0) s_ksq[kw] = sq;
        // Synchronizes both `s_ksq` and warp-5's `s_cos`/`s_sin` with memory clobber.
        asm volatile("bar.sync 2, 64;" ::: "memory");
        const float rms = rsqrtf((s_ksq[0] + s_ksq[1]) * (1.0f / 512.0f) + eps);

        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
        float y[8];
        float amax = 1e-4f;
        if (ktid >= 56) {
            const int pair_base = (ktid - 56) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fg = __bfloat1622float2(bg[j]);
                const float x0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                const float x1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                const float c = s_cos[pair_base + j];
                const float s = s_sin[pair_base + j];
                const float r0 = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                const float r1 = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
                y[2 * j] = r0;
                y[2 * j + 1] = r1;
                amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fg = __bfloat1622float2(bg[j]);
                const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                y[2 * j] = y0;
                y[2 * j + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
        uint16_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
        }
        *reinterpret_cast<uint2*>(key_codes_ptr + tok * 512 + c8) =
            *reinterpret_cast<const uint2*>(pk);
        if ((ktid & 3) == 0) {
            key_scales_ptr[tok * 16 + (ktid >> 2)] = ec;
        }
        DSV41_PDL_RELEASE();
    }
}
#endif

#ifdef HLSE_KERNEL_COMPRESS
// Fused PDL CUDA `compress` (DIM = 512, INDEX = 128, ROPE = 64, RATIO in {1, 2}):
// pools completed groups, computes `index_key = k_norm(wk @ latent)` with register-unpacked
// `s_latent` + 8-warp 4-row-unrolled `wk` GEMV (plus single-CTA full 128 KB pre-wait L2
// prefetch), applies RoPE, and writes packed NVFP4 entry (288 B) + MXFP4 index key (68 B).
// Grid: [tokens, 1, 1], Block: 256 threads (8 warps: warps 0..3 pool/pack, warps 0..7 GEMV).
extern "C" __global__ void __launch_bounds__(256) compress_sm100(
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
    // The compressor's RMSNorm gains and key projection and the RoPE inverse frequencies: model
    // parameters, which no kernel of a step writes, read before the wait.
    HLSE_PDL_CONSTANT(norm_ptr);
    HLSE_PDL_CONSTANT(wk_ptr);
    HLSE_PDL_CONSTANT(k_norm_ptr);
    HLSE_PDL_CONSTANT(freq_ptr);
    static constexpr int RATIO = HLSE_RATIO;
    static constexpr int PROJ = HLSE_PROJ;
    static constexpr bool YARN = (HLSE_YARN != 0);

    const int32_t tok_i32 = static_cast<int32_t>(blockIdx.x);
    const int64_t tok = tok_i32;
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) __nv_bfloat16 s_latent[512];
    __shared__ __align__(16) float s_ikey[128];
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    __shared__ float s_red[4];
    __shared__ int64_t s_own_idx;
    __shared__ int64_t s_m0_idx;

    // Preload ONLY truly immutable checkpoint weights (`norm`, `k_norm`, `freq` + YaRN, and
    // single-CTA full 128 KB L2 prefetch of `wk`) before `DSV41_PDL_WAIT()`. Mutable per-step
    // metadata (`slots`, `positions`, `offsets`, `tables`) is read strictly coherently after.
    uint2 rg_norm = make_uint2(0u, 0u);
    float fk_norm = 0.0f;
    float freq_pre = 0.0f;
    if (warp < 4) {
        rg_norm = dsv41_ld_nc_u2(norm_ptr + tid * 4);
        fk_norm = __bfloat162float(__ldg(k_norm_ptr + tid));
        if (tid < 32) {
            freq_pre = __ldg(freq_ptr + tid);
            if constexpr (YARN) {
                freq_pre = dsv41_yarn_freq(freq_pre, tid, factor, low, high);
            }
        }
    }
    if (blockIdx.x == 0u) {
        // Warm all 128 KB (1024 x 128 B lines) of immutable `wk[128, 512]` into L2 once behind
        // the preceding `RopeHeads` tail without spamming redundant prefetches at high BS.
#pragma unroll
        for (int cl = 0; cl < 4; ++cl) {
            asm volatile("prefetch.global.L2 [%0];"
                         : : "l"(wk_ptr + static_cast<int64_t>(cl * 256 + tid) * 64));
        }
    }

    // Acquire upstream dependency BEFORE early exit so transitive stream ordering across PDL
    // (e.g. `split_q_kv_norm_commit -> compress -> indexer`) holds even when all CTAs skip.
    // Dependency wait: read only weights/constants above; touch step-written buffers only below.
    DSV41_PDL_WAIT();

    const int64_t slot = dsv41_ld_i64(slots_ptr + tok_i32);
    const bool writes = (slot >= 0);
    const int32_t position = max(dsv41_ld_i32(positions_ptr + tok_i32), 0);
    const bool active = writes && (((position + 1) % RATIO) == 0);
    if (!active) {
        DSV41_PDL_RELEASE();
        return;
    }

    if (warp < 4) {
        // Single-lane page-table resolution overlapped with warp-0 `sincosf`.
        if (tid == 0) {
            const int32_t req_i32 = static_cast<int32_t>(requests);
            const int32_t req = (req_i32 == static_cast<int32_t>(tokens) &&
                                 dsv41_ld_i32(offsets_ptr + tok_i32) == tok_i32 &&
                                 dsv41_ld_i32(offsets_ptr + tok_i32 + 1) == tok_i32 + 1)
                ? tok_i32
                : dsv41_find_request_i32(offsets_ptr, req_i32, tok_i32);
            const int32_t pg_sz = static_cast<int32_t>(page_size);
            // The group's entry is written at its last position's cache slot (`page · page_size
            // + offset`), the base's slot of that position where its block is writable; only the
            // group's earlier member is read through the table. Element offsets: a plane's pages
            // lie `page_stride` apart (a field of the context's pages in the device arena), a
            // page's rows `width` apart.
            s_own_idx = (slot / page_size) * page_stride + (slot % page_size) * width;
            if constexpr (RATIO == 2) {
                const int32_t pos0 = position - 1;
                const int32_t pg0_idx = (pg_sz == 64) ? (pos0 >> 6) : (pos0 / pg_sz);
                const int32_t pg0_off = (pg_sz == 64) ? (pos0 & 63) : (pos0 % pg_sz);
                const int32_t pg0 =
                    dsv41_ld_i32(tables_ptr + static_cast<int64_t>(req) * pitch + pg0_idx);
                // The group's earlier member lies in a page the request holds (the group ends at
                // a written position); an entry naming no page (`NO_PAGE`) reads page 0 rather than
                // before the arena.
                s_m0_idx = static_cast<int64_t>(max(pg0, 0)) * page_stride +
                           static_cast<int64_t>(pg0_off) * width;
            }
        }
        if (tid < 32) {
            const float start = static_cast<float>((position / RATIO) * RATIO);
            float s, c;
            dsv41_sincosf(start * freq_pre, &s, &c);
            s_cos[tid] = c;
            s_sin[tid] = s;
        }
        if constexpr (RATIO == 2) {
            asm volatile("bar.sync 1, 128;" ::: "memory");
        }

        // 1. Pool / load FP32 `latent[512]` (4 ch/thread), round BF16->FP32, RMSNorm -> `s_latent`.
        const int c4 = tid * 4;
        float lf[4];
        if constexpr (RATIO == 1) {
            const float4 p = dsv41_ld_f32x4(proj_ptr + tok * PROJ + c4);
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
            const float4 kv0 = dsv41_ld_f32x4(kv0_p + c4);
            const float4 kv1 = dsv41_ld_f32x4(kv1_p + c4);
            const float4 sc0 = dsv41_ld_f32x4(sc0_p + c4);
            const float4 sc1 = dsv41_ld_f32x4(sc1_p + c4);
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
        const float l_rms =
            rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 512.0f) + eps);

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

        // 2. Pack NVFP4 entry (`256 B` E2M1 + `32 B` E4M3 scales) while `lf[4]` is register-resident.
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
            float amax =
                fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
            amax = fmaxf(amax, 6.0f * 0.001953125f);
            const uint16_t sc_pair = dsv41_pack_e4m3x2(amax / 6.0f, 0.0f);
            const uint8_t sc_f8 = static_cast<uint8_t>(sc_pair & 0xFFu);
            const float sc_f32 = dsv41_e4m3x2_to_f32x2(sc_pair).x;
            const uint32_t n0 = dsv41_e2m1_nibble(fminf(fmaxf(v[0] / sc_f32, -6.0f), 6.0f));
            const uint32_t n1 = dsv41_e2m1_nibble(fminf(fmaxf(v[1] / sc_f32, -6.0f), 6.0f));
            const uint32_t n2 = dsv41_e2m1_nibble(fminf(fmaxf(v[2] / sc_f32, -6.0f), 6.0f));
            const uint32_t n3 = dsv41_e2m1_nibble(fminf(fmaxf(v[3] / sc_f32, -6.0f), 6.0f));
            const uint16_t packed2 =
                static_cast<uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));
            uint8_t* ent_u8 =
                reinterpret_cast<uint8_t*>(src_plane_ptr + s_own_idx + entry_off);
            *reinterpret_cast<uint16_t*>(ent_u8 + tid * 2) = packed2;
            if ((tid & 3) == 0) {
                ent_u8[256 + (tid >> 2)] = sc_f8;
            }
        }
    }

    // 3. Coalesced 8-warp 4-row-unrolled GEMV `index_key[128] = wk[128, 512] @ s_latent[512]`.
    //    Each lane unpacks its 16 `s_latent` BF16 values to FP32 registers ONCE across all 16
    //    rows owned by its warp (`4` iterations x `4` rows/iter, bit-exact reduction tree).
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
            const uint4 wb0 =
                __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 0) * 512 + k16 + 8));
            const uint4 wb1 =
                __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 1) * 512 + k16 + 8));
            const uint4 wb2 =
                __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 2) * 512 + k16 + 8));
            const uint4 wb3 =
                __ldg(reinterpret_cast<const uint4*>(wk_ptr + (r0 + 3) * 512 + k16 + 8));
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

    // 4. RMSNorm + `k_norm` + RoPE(64) + MXFP4 pack (`64 B` nibbles + `4 B` UE8M0 scales).
    if (warp < 4) {
        float x = __bfloat162float(__float2bfloat16(s_ikey[tid]));
        float ksq = x * x;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, d);
        }
        if (lane == 0) s_red[warp] = ksq;
        asm volatile("bar.sync 1, 128;" ::: "memory");
        const float k_rms =
            rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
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
        const uint8_t kec = dsv41_e8m0_pow2_ceil(kamax * (1.0f / 6.0f));
        const float kinv = __uint_as_float(static_cast<uint32_t>(254u - kec) << 23);
        const uint32_t knib = dsv41_e2m1_nibble(fminf(fmaxf(x * kinv, -6.0f), 6.0f));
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
    DSV41_PDL_RELEASE();
}
#endif

#ifdef HLSE_KERNEL_HC_EMBED
// Vectorized coherent PDL `out[t, s] = table[ids[t]]` for `hc = 4`, `dim % 8 == 0`: the
// embedding row of each token written straight into its 4 hyper-connection streams, one 16-byte
// load and 4 stores per thread. An id outside `[0, rows)` writes zero rows, as the shared
// embedding gather does, so the streams are bit-identical to an embedding followed by a copy
// into each stream.
// Grid: [tokens, ceil(dim / 2048), 1], Block: 256 threads (8 BF16/thread).
extern "C" __global__ void __launch_bounds__(256) hc_embed_sm100(
    const uint32_t* ids_ptr,
    const __nv_bfloat16* __restrict__ table_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim,
    int64_t rows) {
    const int64_t tok = blockIdx.x;
    const int64_t c8 = (static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x) * 8;
    // Dependency wait: `ids` is written within the step, and `out` may still be read by a
    // predecessor, so no memory is touched above it.
    DSV41_PDL_WAIT();
    if (c8 < dim) {
        // `ids` is step data written before the dependency wait resolves, so it is read through
        // the coherent path; `__restrict__` const would let the compiler pick `ld.global.nc`.
        const int64_t id = static_cast<int64_t>(dsv41_ld_u32(ids_ptr + tok));
        const uint4 v = id < rows ? dsv41_ld_u4(table_ptr + id * dim + c8)
                                  : make_uint4(0u, 0u, 0u, 0u);
        __nv_bfloat16* base = out_ptr + tok * 4 * dim + c8;
        *reinterpret_cast<uint4*>(base + 0 * dim) = v;
        *reinterpret_cast<uint4*>(base + 1 * dim) = v;
        *reinterpret_cast<uint4*>(base + 2 * dim) = v;
        *reinterpret_cast<uint4*>(base + 3 * dim) = v;
    }
    DSV41_PDL_RELEASE();
}
#endif
