// SPDX-License-Identifier: Apache-2.0
//
// Zero-barrier 3-ring NVSwitch Multimem Lamport & single-launch fused 2-shot collectives for
// DeepSeek-V4.1-Flash on Blackwell (`sm_100a`):
//   op 0: Fused `AllReduce(BF16 [rows, 5120]) + hc_post(hc=4) + hc_reduce(hc=4) + rms_norm + MXFP8 quant`
//   op 1: Standalone in-place `AllReduce(BF16 [count])` (for Engram and unfused fallbacks)
//   op 2: Distributed `ReduceArgmax` over `[rows, 2]` I32 `(f32_bits_val, global_idx)` -> `[rows]` U32
//   op 3: Fused `AllReduce(BF16 [rows, 5120]) + hc_post(hc=4) + hc_reduce(hc=4) + rms_norm` (final norm, dead `h_out`)
//   op 4: Fused `AllReduce(BF16 [rows, 5120]) + hc_post(hc=4)` (pre-Engram layers 0 & 13)
//
// Protocol selection for the fused HC collectives (`op 0, 3, 4` + optional flags):
//   - Upper bit flags in `call->op` (`base_op = call->op & 0xFF`):
//       `0x100` (`kFlagSwizzleScales`): write MXFP8 scales in NVIDIA `128x4 VEC32_UE8M0` layout
//         (`ceil128(rows) * 160` bytes, padding rows `rows..m_pad` filled with `127u`).
//       `0x200` (`kFlagInputF32`): read FP32 `f` `[rows, 5120]` and round-to-nearest-even BF16
//         in registers right at the input load (eliminating a standalone `cast_f32_to_bf16`).
//         With `call->routes` set, `f` is an MoE's shared-expert accumulator and each element
//         first adds the token's `call->top` routed rows in route order (`ld_f32x8_as_bf16_u4`).
//       `0x400` (`kFlagSkipPublish`): the producer (`wo_b`, BlockLinear `op=6`) already stored
//         this rank's rows into the data ring slot `seq % 3` and recorded `lstate[8] = seq`.
//     Passing `call->x_out == nullptr` on `base_op == 0` elides dead BF16 `x_out` stores.
//   - `rows <= 24` (BS=1..4 and the BS=8 draft): one-shot Lamport through the data ring's peer
//     lanes, consumed by a 5-CTA cluster `(1, 5, 1)` whose CTAs share the RMSNorm through DSMEM;
//     the consumer publishes its own rows unless `kFlagSkipPublish` says the producer did.
//   - `rows <= 102`: single-kernel one-shot Lamport (`dsv41_ar_hc_lamport_1k`).
//   - `rows <= 408`: peer-unicast two-shot: `dsv41_bt_pub_reduce` stores each row's shard into
//     its owner rank's lane through `peers`, the owner reduces it and broadcasts the sum by
//     `multimem.st`, and the consumer (`dsv41_bt_consumer_320` or the 5-CTA cluster) applies
//     hc_post, hc_reduce, RMSNorm and the quantization; no NVSwitch barrier.
//   - Larger (`bytes <= 24 MiB`, prefill): single-launch fused two-shot NVSwitch
//     `multimem.ld_reduce` + `multimem.st` (`<= 148` CTAs x `640` threads) through the two-shot
//     buffer, behind one barrier.
//
// The module owns two symmetric buffers of the TP axis, both reserved by `src/kernels/hyper.rs`:
//   - The Lamport ring buffer (`LAMPORT_RINGS` in `hyper.rs`, layout in `lamport_rings.cuh`),
//     filled with `0x8000` in every BF16 word when the communicator makes it, the rings' empty
//     value, so the rings need no initialization launch. Every kernel returns each entry it
//     consumed to that value before it exits, except the argmax ring, which clears the slot it
//     used two calls earlier.
//   - The two-shot buffer (`LAMPORT_TWO_SHOT` in `hyper.rs`), zero-filled:
//       [0, 24 MiB)                    two-shot window (exit-barrier synchronized)
//       [24 MiB, +128)                 the two-shot barrier flag
//       local [0, 256)                 two-shot state ([0] sequence, [1] gpu_done, [2] arrivals)
// A ring buffer's name is its protocol: a kernel generation whose ring protocol differs from
// this one names another buffer, so the two never read each other's entries.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>

#include "device_state.cuh"
#include "lamport_rings.cuh"
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_dsv41_lamport_call {
  const void* f;          // op0/3/4: BF16 or F32 (kFlagInputF32) [rows, 5120]; op1: unused; op2: I32 [rows, 2]
  const void* residual;   // op0/3/4: BF16 [rows, 4, 5120]
  const void* weights;    // op0/3/4: F32 [rows, 24]
  const void* gamma;      // op0/3: BF16 [5120]
  void* h_out;            // op0/4: BF16 [rows, 4, 5120]; op1: BF16 [count] (in-place); op2: U32 [rows]
  void* x_out;            // op0: BF16 [rows, 5120] or nullptr (skip_x_out); op3: BF16 [rows, 5120]
  void* codes;            // op0: FP8 [rows, 5120]
  void* scales;           // op0: U8 [rows, 160] or 1D [ceil128(rows) * 160] (kFlagSwizzleScales)
  // The Lamport ring buffer: this rank's memory, the multicast range, every rank's memory
  // side by side (rank `r`'s at `r * region_bytes`), and this rank's own state.
  void* unicast;
  void* multicast;
  void* peers;
  void* local;
  int64_t region_bytes;
  int64_t local_bytes;
  // The two-shot buffer: this rank's memory, the multicast range and this rank's own state.
  void* two_shot_unicast;
  void* two_shot_multicast;
  void* two_shot_local;
  int64_t two_shot_bytes;
  int64_t two_shot_local_bytes;
  int64_t rank;
  int64_t ranks;
  int64_t rows_or_count;  // op0/3/4: rows; op1: count (BF16 elems); op2: rows
  int64_t vocab;          // op2: vocab size clamp
  float eps;              // op0/3: rms_norm eps
  int64_t op;             // low byte: 0..4; 0x100 = swizzle_scales; 0x200 = input_f32
  // op0/3/4 with kFlagInputF32: FP32 [rows * top, 5120], route `row * top + k`'s down-projected
  // row, added to `f` in route order before the BF16 rounding; nullptr (and `top == 0`) for a
  // plain FP32 `f`. Every other op passes nullptr and 0.
  const void* routes;
  int64_t top;
  char error[512];
} hlse_dsv41_lamport_call;

static_assert(offsetof(hlse_dsv41_lamport_call, f) == 0,
              "hlse_dsv41_lamport_call::f offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, unicast) == 64,
              "hlse_dsv41_lamport_call::unicast offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, peers) == 80,
              "hlse_dsv41_lamport_call::peers offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, local) == 88,
              "hlse_dsv41_lamport_call::local offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, two_shot_unicast) == 112,
              "hlse_dsv41_lamport_call::two_shot_unicast offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, eps) == 184,
              "hlse_dsv41_lamport_call::eps offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, op) == 192,
              "hlse_dsv41_lamport_call::op offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, routes) == 200,
              "hlse_dsv41_lamport_call::routes offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, top) == 208,
              "hlse_dsv41_lamport_call::top offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(hlse_dsv41_lamport_call, error) == 216,
              "hlse_dsv41_lamport_call::error offset must match hc_allreduce_lamport_build.py");
static_assert(sizeof(hlse_dsv41_lamport_call) == 728,
              "hlse_dsv41_lamport_call size must match hc_allreduce_lamport_build.py");

namespace {

// The Lamport ring and two-shot buffer layouts, shared with BlockLinear's `op=6` producer.
using lamport_rings::kArgmaxLamportOffset;
using lamport_rings::kArgmaxLocalOffset;
using lamport_rings::kArgmaxSlotBytes;
using lamport_rings::kBtInBytes;
using lamport_rings::kDataLamportOffset;
using lamport_rings::kDataLocalOffset;
using lamport_rings::kDataSlotBytes;
using lamport_rings::kNegZero2;
using lamport_rings::kRingsBytes;
using lamport_rings::kRingsLocalBytes;
using lamport_rings::kTwoShotBytes;
using lamport_rings::kTwoShotFlagOffset;
using lamport_rings::kTwoShotLocalBytes;
using lamport_rings::kTwoShotLocalOffset;
using lamport_rings::kTwoShotOffset;
using lamport_rings::kTwoShotRegionBytes;

// Max CTAs and arrival-counter stride for fused two-shot (`256`). Kept invariant across live
// `generation` hot-updates because `state[2]` (`local_arrive`) persists in the symmetric
// `lamport_two_shot` buffer; `256 <= 2 * sms` stays single-wave resident at 2 CTAs/SM.
constexpr int kTwoShotMaxCtas = 256;
constexpr int32_t kTwoShotArrivalStride = 256;

// Optional upper-bit flags packed into `call->op` (low byte stays `0..5`).
constexpr int64_t kOpMask = 0xFFLL;
constexpr int64_t kFlagSwizzleScales = 1LL << 8;  // 0x100: 128x4 VEC32_UE8M0 swizzled scales
constexpr int64_t kFlagInputF32 = 1LL << 9;       // 0x200: FP32 `f` input fused F32->BF16 cast
constexpr int64_t kFlagSkipPublish = 1LL << 10;   // 0x400: producer (`wo_b`) already published via multimem.st
constexpr int64_t kAllFlagsMask = kFlagSwizzleScales | kFlagInputF32 | kFlagSkipPublish;

// The most routed rows a token adds to an FP32 input (`call->top`): DeepSeek-V4.1's target layers
// route each token to 6 experts, its DSpark draft layers to 3.
constexpr int kMaxRoutes = 6;

constexpr int32_t kArrivalStride = 256;

int32_t fail_msg(char* buf, size_t cap, const char* msg) {
  if (buf != nullptr && cap > 0) {
    std::snprintf(buf, cap, "%s", msg != nullptr ? msg : "dsv41_lamport error");
  }
  return 1;
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

bool is_aligned_32(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u;
}

int cached_sm_count() { return hlse_device::current_sm_count(); }

template <auto Fn>
bool ensure_kernel_attrs(bool non_portable_cluster = false) {
  return hlse_device::ensure_carveout_and_cluster<Fn>(non_portable_cluster);
}

// Prevent `ptxas` from sinking a static pre-`ACQBULK` weight load (e.g. `gamma_ptr`) past
// `griddepcontrol.wait` when register pressure would otherwise delay it. The predicate is always
// false for any non-null weight pointer (`never != 0`).
__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :
      : "r"(dep), "l"(never)
      : "memory");
#else
  (void)dep;
  (void)never;
#endif
}

__device__ __forceinline__ float ld_global_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float ld_global_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_global_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_global_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint2 ld_global_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

// Branchless SWAR detection of BF16 `-0.0` (`0x8000`) in each 16-bit halfword of `v`:
// `(h & 0x7FFF) + 0x7FFF` leaves bit 15 clear iff `(h & 0x7FFF) == 0` and never carries across
// bit 15 into bit 16 (`0x7FFF + 0x7FFF = 0xFFFE < 0x10000`).
__device__ __forceinline__ uint32_t neg_zero_bf16x2_mask(uint32_t v) {
  const uint32_t t = (v & 0x7FFF7FFFu) + 0x7FFF7FFFu;
  return (~t) & v & 0x80008000u;
}

__device__ __forceinline__ uint32_t scrub_neg_zero_bf16x2(uint32_t v) {
  return v ^ neg_zero_bf16x2_mask(v);
}

__device__ __forceinline__ uint4 scrub_neg_zero_u4(uint4 v) {
  return make_uint4(
      scrub_neg_zero_bf16x2(v.x),
      scrub_neg_zero_bf16x2(v.y),
      scrub_neg_zero_bf16x2(v.z),
      scrub_neg_zero_bf16x2(v.w));
}

__device__ __forceinline__ bool has_neg_zero_u4(uint4 v) {
  const uint32_t m0 = (~((v.x & 0x7FFF7FFFu) + 0x7FFF7FFFu)) & v.x;
  const uint32_t m1 = (~((v.y & 0x7FFF7FFFu) + 0x7FFF7FFFu)) & v.y;
  const uint32_t m2 = (~((v.z & 0x7FFF7FFFu) + 0x7FFF7FFFu)) & v.z;
  const uint32_t m3 = (~((v.w & 0x7FFF7FFFu) + 0x7FFF7FFFu)) & v.w;
  return (((m0 | m1) | (m2 | m3)) & 0x80008000u) != 0u;
}

struct u4x2_t {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ u4x2_t ld_global_v4u64_cs(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(p)
               : "memory");
  u4x2_t r;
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
  return u4x2_t{ld_global_cs_u4(q), ld_global_cs_u4(q + 1)};
#endif
}

__device__ __forceinline__ u4x2_t ld_global_v4u64(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(p)
               : "memory");
  u4x2_t r;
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
  return u4x2_t{ld_global_u4(q), ld_global_u4(q + 1)};
#endif
}

__device__ __forceinline__ void st_global_v4u64_cs(void* p, uint4 lo, uint4 hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t q0 = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
  const uint64_t q1 = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
  const uint64_t q2 = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
  const uint64_t q3 = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
  asm volatile("st.global.cs.v4.u64 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
               : "memory");
#else
  uint4* q = reinterpret_cast<uint4*>(p);
  st_global_cs_u4(q, lo);
  st_global_cs_u4(q + 1, hi);
#endif
}

__device__ __forceinline__ u4x2_t ld_global_v4u64_nc(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.nc.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(p));
  u4x2_t r;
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
  return u4x2_t{__ldg(q), __ldg(q + 1)};
#endif
}

__device__ __forceinline__ u4x2_t ld_relaxed_sys_v4u64(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.relaxed.sys.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(p));
  u4x2_t r;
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
  uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
               : "l"(q));
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
               : "l"(q + 1));
  return u4x2_t{make_uint4(a0, b0, c0, d0), make_uint4(a1, b1, c1, d1)};
#endif
}

__device__ __forceinline__ void st_relaxed_sys_v4u64(void* p, u4x2_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t q0 = static_cast<uint64_t>(v.lo.x) | (static_cast<uint64_t>(v.lo.y) << 32);
  const uint64_t q1 = static_cast<uint64_t>(v.lo.z) | (static_cast<uint64_t>(v.lo.w) << 32);
  const uint64_t q2 = static_cast<uint64_t>(v.hi.x) | (static_cast<uint64_t>(v.hi.y) << 32);
  const uint64_t q3 = static_cast<uint64_t>(v.hi.z) | (static_cast<uint64_t>(v.hi.w) << 32);
  asm volatile("st.relaxed.sys.global.v4.u64 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
               : "memory");
#else
  uint4* q = reinterpret_cast<uint4*>(p);
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(q), "r"(v.lo.x), "r"(v.lo.y), "r"(v.lo.z), "r"(v.lo.w)
               : "memory");
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(q + 1), "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z), "r"(v.hi.w)
               : "memory");
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_negzero_v4u64(void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t s64 = 0x8000800080008000ULL;
  asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
               :
               : "l"(p), "l"(s64)
               : "memory");
#else
  uint4* q = reinterpret_cast<uint4*>(p);
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(q), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(q + 1), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
#endif
}

__device__ __forceinline__ bool has_neg_zero_u4x2(u4x2_t v) {
  return has_neg_zero_u4(v.lo) || has_neg_zero_u4(v.hi);
}

__device__ __forceinline__ bool has_sentinel_word_u4(uint4 v) {
  return v.x == kNegZero2 || v.y == kNegZero2 || v.z == kNegZero2 || v.w == kNegZero2;
}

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

struct f32x8_t {
  float v[8];
};

// Streaming 256-bit FP32x8 global load (32-byte aligned). On Blackwell (`sm_100a`) this emits a
// single `LDG.E.EF.ENL2.256` instruction, halving LSU issue pressure across routed-sum reads while
// preserving L2 hits with evict-first policy so single-use MoE scratch does not evict weights or
// residuals.
__device__ __forceinline__ f32x8_t ld_global_cs_f32x8(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(p)
               : "memory");
  f32x8_t out;
  out.v[0] = __uint_as_float(static_cast<uint32_t>(q0));
  out.v[1] = __uint_as_float(static_cast<uint32_t>(q0 >> 32));
  out.v[2] = __uint_as_float(static_cast<uint32_t>(q1));
  out.v[3] = __uint_as_float(static_cast<uint32_t>(q1 >> 32));
  out.v[4] = __uint_as_float(static_cast<uint32_t>(q2));
  out.v[5] = __uint_as_float(static_cast<uint32_t>(q2 >> 32));
  out.v[6] = __uint_as_float(static_cast<uint32_t>(q3));
  out.v[7] = __uint_as_float(static_cast<uint32_t>(q3 >> 32));
  return out;
#else
  const uint4 r0 = ld_global_cs_u4(p);
  const uint4 r1 = ld_global_cs_u4(p + 4);
  const float4 a = *reinterpret_cast<const float4*>(&r0);
  const float4 b = *reinterpret_cast<const float4*>(&r1);
  return f32x8_t{{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
#endif
}

// Loads 8 contiguous FP32 columns (`col * 8 .. col * 8 + 7`, `col in 0..639`) of `f[row, :]`,
// optionally adds `routes[row * top + 0 .. row * top + top - 1, :]` in exact route order when
// `HasRoutes` is true, and rounds each sum once to BF16 (round-to-nearest-even) packed as a
// `uint4`. Passing `(row, col)` directly avoids a 64-bit integer division by 640.
//
// Invariant: each element is `((f + r_0) + r_1) + ... + r_{top-1}`, FP32 adds rounded to nearest
// in exactly this order, then a single RN rounding to BF16. That is bit-for-bit what
// `combine_routes_kernel` (`moe_dn_sm100.cu`) followed by the BF16 cast computes, so this fused
// read and the materialized combine give the same bits (`0 ULP`).
//
// `Batch` routes' 256-bit loads are issued before their ordered adds to overlap L2/HBM latency;
// the adds alone fix the reduction order.
template <bool HasRoutes, int Batch>
__device__ __forceinline__ uint4 ld_f32x8_as_bf16_u4_rc(
    const float* f32_ptr, const float* routes_ptr, int32_t top, int64_t row, int col) {
  static_assert(Batch >= 1 && Batch <= kMaxRoutes, "a batch holds 1 to kMaxRoutes routes");
  constexpr int64_t kRowF32 = 5120;

  f32x8_t acc = ld_global_cs_f32x8(f32_ptr + row * kRowF32 + static_cast<int64_t>(col) * 8);

  if constexpr (HasRoutes) {
    const float* q =
        routes_ptr + row * static_cast<int64_t>(top) * kRowF32 + static_cast<int64_t>(col) * 8;
    if constexpr (Batch >= 6) {
      if (top == 6) {
        const f32x8_t r0 = ld_global_cs_f32x8(q + 0 * kRowF32);
        const f32x8_t r1 = ld_global_cs_f32x8(q + 1 * kRowF32);
        const f32x8_t r2 = ld_global_cs_f32x8(q + 2 * kRowF32);
        const f32x8_t r3 = ld_global_cs_f32x8(q + 3 * kRowF32);
        const f32x8_t r4 = ld_global_cs_f32x8(q + 4 * kRowF32);
        const f32x8_t r5 = ld_global_cs_f32x8(q + 5 * kRowF32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = acc.v[i];
          s += r0.v[i];
          s += r1.v[i];
          s += r2.v[i];
          s += r3.v[i];
          s += r4.v[i];
          s += r5.v[i];
          acc.v[i] = s;
        }
      } else if (top == 3) {
        const f32x8_t r0 = ld_global_cs_f32x8(q + 0 * kRowF32);
        const f32x8_t r1 = ld_global_cs_f32x8(q + 1 * kRowF32);
        const f32x8_t r2 = ld_global_cs_f32x8(q + 2 * kRowF32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = acc.v[i];
          s += r0.v[i];
          s += r1.v[i];
          s += r2.v[i];
          acc.v[i] = s;
        }
      } else {
#pragma unroll 1
        for (int k = 0; k < top; ++k) {
          const f32x8_t rk = ld_global_cs_f32x8(q + static_cast<int64_t>(k) * kRowF32);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc.v[i] += rk.v[i];
          }
        }
      }
    } else if constexpr (Batch == 3) {
      if (top == 6) {
        const f32x8_t r0 = ld_global_cs_f32x8(q + 0 * kRowF32);
        const f32x8_t r1 = ld_global_cs_f32x8(q + 1 * kRowF32);
        const f32x8_t r2 = ld_global_cs_f32x8(q + 2 * kRowF32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = acc.v[i];
          s += r0.v[i];
          s += r1.v[i];
          s += r2.v[i];
          acc.v[i] = s;
        }
        const f32x8_t r3 = ld_global_cs_f32x8(q + 3 * kRowF32);
        const f32x8_t r4 = ld_global_cs_f32x8(q + 4 * kRowF32);
        const f32x8_t r5 = ld_global_cs_f32x8(q + 5 * kRowF32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = acc.v[i];
          s += r3.v[i];
          s += r4.v[i];
          s += r5.v[i];
          acc.v[i] = s;
        }
      } else if (top == 3) {
        const f32x8_t r0 = ld_global_cs_f32x8(q + 0 * kRowF32);
        const f32x8_t r1 = ld_global_cs_f32x8(q + 1 * kRowF32);
        const f32x8_t r2 = ld_global_cs_f32x8(q + 2 * kRowF32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = acc.v[i];
          s += r0.v[i];
          s += r1.v[i];
          s += r2.v[i];
          acc.v[i] = s;
        }
      } else {
#pragma unroll 1
        for (int k = 0; k < top; ++k) {
          const f32x8_t rk = ld_global_cs_f32x8(q + static_cast<int64_t>(k) * kRowF32);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc.v[i] += rk.v[i];
          }
        }
      }
    } else {
#pragma unroll 1
      for (int k0 = 0; k0 < top; k0 += Batch) {
        f32x8_t s[Batch];
#pragma unroll
        for (int j = 0; j < Batch; ++j) {
          if (k0 + j < top) {
            s[j] = ld_global_cs_f32x8(q + static_cast<int64_t>(k0 + j) * kRowF32);
          }
        }
#pragma unroll
        for (int j = 0; j < Batch; ++j) {
          if (k0 + j < top) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              acc.v[i] += s[j].v[i];
            }
          }
        }
      }
    }
  } else {
    (void)routes_ptr;
    (void)top;
  }

  __nv_bfloat162 out2[4];
  out2[0] = __floats2bfloat162_rn(acc.v[0], acc.v[1]);
  out2[1] = __floats2bfloat162_rn(acc.v[2], acc.v[3]);
  out2[2] = __floats2bfloat162_rn(acc.v[4], acc.v[5]);
  out2[3] = __floats2bfloat162_rn(acc.v[6], acc.v[7]);
  return *reinterpret_cast<const uint4*>(out2);
}

// Coalesced 64-byte (16 contiguous FP32) routed sum -> BF16x16 (`u4x2_t`). Loads both halves of
// each 64-byte slice per route so every 128B cache line is consumed once without 2x strided `ld.cs`
// re-fetches, while preserving exact `((f + r_0) + r_1) + ... + r_{top-1}` FP32 addition order
// (`0 ULP` bit-identical to `ld_f32x8_as_bf16_u4_rc`).
template <bool HasRoutes>
__device__ __forceinline__ u4x2_t ld_f32x16_as_bf16_u4x2_rc(
    const float* f32_ptr, const float* routes_ptr, int32_t top, int64_t row, int c16) {
  constexpr int64_t kRowF32 = 5120;
  const float* fp = f32_ptr + row * kRowF32 + c16;
  f32x8_t a0 = ld_global_cs_f32x8(fp);
  f32x8_t a1 = ld_global_cs_f32x8(fp + 8);
  if constexpr (HasRoutes) {
    const float* q = routes_ptr + row * static_cast<int64_t>(top) * kRowF32 + c16;
    if (top == 6) {
#pragma unroll
      for (int b = 0; b < 6; b += 2) {
        const f32x8_t r0_0 = ld_global_cs_f32x8(q + static_cast<int64_t>(b + 0) * kRowF32);
        const f32x8_t r0_1 = ld_global_cs_f32x8(q + static_cast<int64_t>(b + 0) * kRowF32 + 8);
        const f32x8_t r1_0 = ld_global_cs_f32x8(q + static_cast<int64_t>(b + 1) * kRowF32);
        const f32x8_t r1_1 = ld_global_cs_f32x8(q + static_cast<int64_t>(b + 1) * kRowF32 + 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a0.v[i] = (a0.v[i] + r0_0.v[i]) + r1_0.v[i];
          a1.v[i] = (a1.v[i] + r0_1.v[i]) + r1_1.v[i];
        }
      }
    } else if (top == 3) {
      const f32x8_t r0_0 = ld_global_cs_f32x8(q + 0 * kRowF32);
      const f32x8_t r0_1 = ld_global_cs_f32x8(q + 0 * kRowF32 + 8);
      const f32x8_t r1_0 = ld_global_cs_f32x8(q + 1 * kRowF32);
      const f32x8_t r1_1 = ld_global_cs_f32x8(q + 1 * kRowF32 + 8);
      const f32x8_t r2_0 = ld_global_cs_f32x8(q + 2 * kRowF32);
      const f32x8_t r2_1 = ld_global_cs_f32x8(q + 2 * kRowF32 + 8);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a0.v[i] = ((a0.v[i] + r0_0.v[i]) + r1_0.v[i]) + r2_0.v[i];
        a1.v[i] = ((a1.v[i] + r0_1.v[i]) + r1_1.v[i]) + r2_1.v[i];
      }
    } else {
#pragma unroll 1
      for (int k = 0; k < top; ++k) {
        const f32x8_t rk0 = ld_global_cs_f32x8(q + static_cast<int64_t>(k) * kRowF32);
        const f32x8_t rk1 = ld_global_cs_f32x8(q + static_cast<int64_t>(k) * kRowF32 + 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a0.v[i] += rk0.v[i];
          a1.v[i] += rk1.v[i];
        }
      }
    }
  } else {
    (void)routes_ptr;
    (void)top;
  }
  __nv_bfloat162 o0[4], o1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o0[i] = __floats2bfloat162_rn(a0.v[2 * i], a0.v[2 * i + 1]);
    o1[i] = __floats2bfloat162_rn(a1.v[2 * i], a1.v[2 * i + 1]);
  }
  u4x2_t res;
  res.lo = *reinterpret_cast<const uint4*>(o0);
  res.hi = *reinterpret_cast<const uint4*>(o1);
  return res;
}

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle byte index for `hidden = 5120` (`k_sf = 160`,
// `k_sf_tiles = 40`, matching `mxfp8_gemm.cu::sf_swizzle_idx`).
__device__ __forceinline__ size_t dsv41_sf_swizzle_idx_5120(int64_t r, int c) {
  constexpr size_t kSfTiles = 40ULL;
  const size_t r_tile = static_cast<size_t>(r >> 7);
  const size_t c_tile = static_cast<size_t>(c >> 2);
  const size_t r_in_32 = static_cast<size_t>(r & 31);
  const size_t r_sub = static_cast<size_t>((r >> 5) & 3);
  const size_t c_in_4 = static_cast<size_t>(c & 3);
  return (r_tile * kSfTiles + c_tile) * 512ULL +
         (r_in_32 * 16ULL + r_sub * 4ULL + c_in_4);
}

// Canonical rank-invariant FP32 reduction of 8 BF16 values across NRanks, rounded once to BF16x2.
// Ensures bit-identical output across all TP ranks regardless of rank index or arrival order.
template <int NRanks>
__device__ __forceinline__ uint4 reduce_canonical_bf16x8_to_u4(
    uint4 xs, const uint4 (&peers)[NRanks - 1], int rank);

template <>
__device__ __forceinline__ uint4 reduce_canonical_bf16x8_to_u4<2>(
    uint4 xs, const uint4 (&peers)[1], int rank) {
  const uint4 r0 = (rank == 0) ? xs : peers[0];
  const uint4 r1 = (rank == 1) ? xs : peers[0];
  const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r1);
  __nv_bfloat162 out2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fa = __bfloat1622float2(a[j]);
    float2 fb = __bfloat1622float2(b[j]);
    out2[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return *reinterpret_cast<const uint4*>(out2);
}

template <>
__device__ __forceinline__ uint4 reduce_canonical_bf16x8_to_u4<4>(
    uint4 xs, const uint4 (&peers)[3], int rank) {
  // peers[i] holds rank (rank + 1 + i) & 3. Because IEEE 754 FP32 addition is bit-exact
  // commutative, forming the two canonical pairs {r0, r1} and {r2, r3} depends only on `rank & 1`:
  //   even rank (0, 2): (xs + peers[0]) + (peers[1] + peers[2])
  //   odd  rank (1, 3): (xs + peers[2]) + (peers[0] + peers[1])
  const bool odd = (rank & 1) != 0;
  const uint4 p0 = xs;
  const uint4 p1 = odd ? peers[2] : peers[0];
  const uint4 q0 = odd ? peers[0] : peers[1];
  const uint4 q1 = odd ? peers[1] : peers[2];
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&q0);
  const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&q1);
  __nv_bfloat162 out2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 f0 = __bfloat1622float2(b0[j]);
    float2 f1 = __bfloat1622float2(b1[j]);
    float2 f2 = __bfloat1622float2(b2[j]);
    float2 f3 = __bfloat1622float2(b3[j]);
    float s0 = (f0.x + f1.x) + (f2.x + f3.x);
    float s1 = (f0.y + f1.y) + (f2.y + f3.y);
    out2[j] = __floats2bfloat162_rn(s0, s1);
  }
  return *reinterpret_cast<const uint4*>(out2);
}

template <>
__device__ __forceinline__ uint4 reduce_canonical_bf16x8_to_u4<8>(
    uint4 xs, const uint4 (&peers)[7], int rank) {
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    uint4 cur = xs;
    if (r != rank) {
      int idx = (r - rank - 1) & 7;
      cur = peers[idx];
    }
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&cur);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(b[j]);
      sum[2 * j + 0] += f.x;
      sum[2 * j + 1] += f.y;
    }
  }
  __nv_bfloat162 out2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out2[j] = __floats2bfloat162_rn(sum[2 * j + 0], sum[2 * j + 1]);
  }
  return *reinterpret_cast<const uint4*>(out2);
}

// Computes 4-stream `hc_post` + optional `hc_reduce` + partial squared norm over 8 contiguous
// BF16 channels (`1 uint4`). Outer loop over `j = 0..3` unpacks each `bh0..bh3` pair once (4x
// fewer BF16->FP32 PRMTs) and keeps only 2 live `xa` accumulators instead of 8 while preserving
// bit-identical FP32/BF16 arithmetic order (`0 ULP`).
template <bool WriteHOut, bool DoNorm>
__device__ __forceinline__ void dsv41_hc_post_reduce_u4(
    uint4 rf,
    const uint4 (&rh)[4],
    const float* s_w_row,
    __nv_bfloat16* h_out_ptr,
    int64_t tok,
    int c8,
    uint4& x_acc_u4,
    float& sq_out) {
  const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
  const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&rh[0]);
  const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&rh[1]);
  const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&rh[2]);
  const __nv_bfloat162* bh3 = reinterpret_cast<const __nv_bfloat162*>(&rh[3]);

  __nv_bfloat162 out_h[4][4];
  __nv_bfloat162 xb[4];
  float sq = 0.0f;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f2 = __bfloat1622float2(bf[j]);
    const float2 a0 = __bfloat1622float2(bh0[j]);
    const float2 a1 = __bfloat1622float2(bh1[j]);
    const float2 a2 = __bfloat1622float2(bh2[j]);
    const float2 a3 = __bfloat1622float2(bh3[j]);
    float xa0 = 0.0f;
    float xa1 = 0.0f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float c0w = s_w_row[8 + 0 * 4 + d];
      const float c1w = s_w_row[8 + 1 * 4 + d];
      const float c2w = s_w_row[8 + 2 * 4 + d];
      const float c3w = s_w_row[8 + 3 * 4 + d];
      const float pd = s_w_row[4 + d];
      const float o0 = c0w * a0.x + c1w * a1.x + c2w * a2.x + c3w * a3.x + pd * f2.x;
      const float o1 = c0w * a0.y + c1w * a1.y + c2w * a2.y + c3w * a3.y + pd * f2.y;
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(o0, o1);
      if constexpr (WriteHOut) {
        out_h[d][j] = o2;
      }
      if constexpr (DoNorm) {
        const float rd = s_w_row[0 + d];
        const float2 r2 = __bfloat1622float2(o2);
        xa0 += rd * r2.x;
        xa1 += rd * r2.y;
      }
    }
    if constexpr (DoNorm) {
      xb[j] = __floats2bfloat162_rn(xa0, xa1);
      const float2 xf = __bfloat1622float2(xb[j]);
      sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
    }
  }

  if constexpr (WriteHOut) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      st_global_cs_u4(
          h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out_h[d]));
    }
  }
  if constexpr (DoNorm) {
    x_acc_u4 = *reinterpret_cast<const uint4*>(xb);
    sq_out = sq;
  }
}

// Streaming `d`-outer variant of `hc_post + hc_reduce + partial squared norm` over 8 contiguous
// BF16 channels (`1 uint4`). Emits each `h_out` stream immediately while computing the next to
// overlap HBM writes with ALU and keep peak register pressure strictly <= 96 regs for 2 CTAs/SM.
// Arithmetic order matches `dsv41_hc_post_reduce_u4` bit-for-bit (`0 ULP`).
template <bool WriteHOut, bool DoNorm>
__device__ __forceinline__ void dsv41_hc_post_reduce_streaming_u4(
    uint4 rf,
    const uint4 (&rh)[4],
    const float* s_w_row,
    __nv_bfloat16* h_out_ptr,
    int64_t tok,
    int c8,
    uint4& x_acc_u4,
    float& sq_out) {
  const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
  float fv[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a = __bfloat1622float2(bf[j]);
    fv[2 * j + 0] = a.x;
    fv[2 * j + 1] = a.y;
  }
  const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&rh[0]);
  const __nv_bfloat162* bh1 = reinterpret_cast<const __nv_bfloat162*>(&rh[1]);
  const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&rh[2]);
  const __nv_bfloat162* bh3 = reinterpret_cast<const __nv_bfloat162*>(&rh[3]);
  float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const float c0w = s_w_row[8 + 0 * 4 + d];
    const float c1w = s_w_row[8 + 1 * 4 + d];
    const float c2w = s_w_row[8 + 2 * 4 + d];
    const float c3w = s_w_row[8 + 3 * 4 + d];
    const float pd = s_w_row[4 + d];
    const float rd = DoNorm ? s_w_row[0 + d] : 0.0f;
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a0 = __bfloat1622float2(bh0[j]);
      const float2 a1 = __bfloat1622float2(bh1[j]);
      const float2 a2 = __bfloat1622float2(bh2[j]);
      const float2 a3 = __bfloat1622float2(bh3[j]);
      const float o0 = c0w * a0.x + c1w * a1.x + c2w * a2.x + c3w * a3.x + pd * fv[2 * j + 0];
      const float o1 = c0w * a0.y + c1w * a1.y + c2w * a2.y + c3w * a3.y + pd * fv[2 * j + 1];
      out2[j] = __floats2bfloat162_rn(o0, o1);
      if constexpr (DoNorm) {
        const float2 r2 = __bfloat1622float2(out2[j]);
        xa[2 * j + 0] += rd * r2.x;
        xa[2 * j + 1] += rd * r2.y;
      }
    }
    if constexpr (WriteHOut) {
      st_global_cs_u4(
          h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out2));
    }
  }
  if constexpr (DoNorm) {
    __nv_bfloat162 xb[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xb[j] = __floats2bfloat162_rn(xa[2 * j + 0], xa[2 * j + 1]);
      const float2 xf = __bfloat1622float2(xb[j]);
      sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
    }
    x_acc_u4 = *reinterpret_cast<const uint4*>(xb);
    sq_out = sq;
  }
}

// Applies RMSNorm scaling (`rstd * gamma`) and optional 32-element MXFP8 quantization (4-lane
// warp shuffle) over 8 contiguous BF16 channels (`1 uint4`).
template <bool DoQuant>
__device__ __forceinline__ void dsv41_norm_quant_u4(
    uint4 x_acc_u4,
    uint4 rg,
    float rstd,
    __nv_bfloat16* x_out_ptr,
    uint8_t* codes_ptr,
    uint8_t* scales_ptr,
    int64_t tok,
    int c8,
    int tid,
    int scale_col,
    bool swizzle_scales) {
  const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
  const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&x_acc_u4);
  __nv_bfloat162 x2[4];
  float amax = 1e-4f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fg = __bfloat1622float2(bg[j]);
    const float2 fx = __bfloat1622float2(bx[j]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
    x2[j] = b2;
    if constexpr (DoQuant) {
      const float2 fy = __bfloat1622float2(b2);
      amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
    }
  }
  const uint4 x2_u4 = *reinterpret_cast<const uint4*>(x2);
  if (!DoQuant || x_out_ptr != nullptr) {
    *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) = x2_u4;
  }
  if constexpr (DoQuant) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
    const __nv_bfloat162* by = reinterpret_cast<const __nv_bfloat162*>(&x2_u4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(by[j]);
      packed[j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
    }
    *reinterpret_cast<uint2*>(codes_ptr + tok * 5120 + c8) =
        *reinterpret_cast<const uint2*>(packed);
    if ((tid & 3) == 0) {
      if (swizzle_scales) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(tok, scale_col)] = exp_code;
      } else {
        scales_ptr[tok * 160 + scale_col] = exp_code;
      }
    }
  }
}

// Applies RMSNorm scaling (`rstd * gamma`) and optional 32-element MXFP8 quantization (2-lane
// warp shuffle, 16 BF16 channels/thread -> 1 coalesced `STG.128` FP8 store) over 2 adjacent
// `uint4`s (`c16 = tid * 16`, `scale_col = tid >> 1`). Bit-identical (`0 ULP`) to
// `dsv41_norm_quant_u4`.
template <bool DoQuant>
__device__ __forceinline__ void dsv41_norm_quant_u4x2(
    uint4 x0_u4,
    uint4 x1_u4,
    uint4 rg0,
    uint4 rg1,
    float rstd,
    __nv_bfloat16* x_out_ptr,
    uint8_t* codes_ptr,
    uint8_t* scales_ptr,
    int64_t tok,
    int c16,
    int tid,
    int scale_col,
    bool swizzle_scales) {
  const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&rg0);
  const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
  const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&rg1);
  const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x1_u4);
  __nv_bfloat162 x2_0[4];
  __nv_bfloat162 x2_1[4];
  float amax = 1e-4f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fg = __bfloat1622float2(bg0[j]);
    const float2 fx = __bfloat1622float2(bx0[j]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
    x2_0[j] = b2;
    if constexpr (DoQuant) {
      const float2 fy = __bfloat1622float2(b2);
      amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fg = __bfloat1622float2(bg1[j]);
    const float2 fx = __bfloat1622float2(bx1[j]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
    x2_1[j] = b2;
    if constexpr (DoQuant) {
      const float2 fy = __bfloat1622float2(b2);
      amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
    }
  }
  const uint4 out0_u4 = *reinterpret_cast<const uint4*>(x2_0);
  const uint4 out1_u4 = *reinterpret_cast<const uint4*>(x2_1);
  if (!DoQuant || x_out_ptr != nullptr) {
    *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c16) = out0_u4;
    *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c16 + 8) = out1_u4;
  }
  if constexpr (DoQuant) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[8];
    const __nv_bfloat162* by0 = reinterpret_cast<const __nv_bfloat162*>(&out0_u4);
    const __nv_bfloat162* by1 = reinterpret_cast<const __nv_bfloat162*>(&out1_u4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(by0[j]);
      packed[j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(by1[j]);
      packed[4 + j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
    }
    *reinterpret_cast<uint4*>(codes_ptr + tok * 5120 + c16) =
        *reinterpret_cast<const uint4*>(packed);
    if ((tid & 1) == 0) {
      if (swizzle_scales) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(tok, scale_col)] = exp_code;
      } else {
        scales_ptr[tok * 160 + scale_col] = exp_code;
      }
    }
  }
}

// Bijective step -> (tok, owner, local_row) mapping for round-robin row ownership
// (`owner = tok & (NRanks - 1)`, `local_row = tok >> log2(NRanks)`):
//   - `step in [0, r_row_len)`: this rank's own rows (`tok = (step << shift) | rank`), visited
//     strictly on iter 0 by `bid < r_row_len`.
//   - `step in [r_row_len, rows)`: all peer rows in ascending `tok` order using compile-time
//     constant division by `(NRanks - 1)` (1 unsigned magic multiply, zero `MUFU.RCP`).
template <int NRanks>
__device__ __forceinline__ void dsv41_tsl_step_to_row(
    int32_t step,
    int32_t r_row_len,
    int32_t rank_i32,
    int32_t& tok_out,
    int32_t& owner_out,
    int32_t& local_row_out) {
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  if (step < r_row_len) {
    owner_out = rank_i32;
    local_row_out = step;
    tok_out = (step << kRankShift) | rank_i32;
  } else {
    const uint32_t peer_idx = static_cast<uint32_t>(step - r_row_len);
    const uint32_t q = peer_idx / static_cast<uint32_t>(NRanks - 1);
    const int32_t rem = static_cast<int32_t>(peer_idx - q * static_cast<uint32_t>(NRanks - 1));
    const int32_t lane_r = (rem < rank_i32) ? rem : (rem + 1);
    owner_out = lane_r;
    local_row_out = static_cast<int32_t>(q);
    tok_out = (static_cast<int32_t>(q) << kRankShift) | lane_r;
  }
}

// Split-phase single-packet GPU-aggregated NVSwitch barrier with 1-leader `.sys` poll and
// GPU-local L2 wake-up:
//   - Arrive: `atom.release.gpu` (0 `CCTL.IVALL` on non-last CTAs); only the single final CTA
//     acquires sibling stores via `ld.acquire.gpu` and emits `multimem.red.release.sys` directly
//     without an intervening `st.release.gpu` (`MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR`), advancing
//     `seq_update_ptr` via `st.relaxed.gpu` afterward while the NVSwitch RTT is in flight.
//   - Wait: only 1 leader CTA polls `ld.relaxed.sys [local_flag]` (keeping the multicast fabric L2
//     line contention-free during multi-us TP4 rank skew), then wakes all follower CTAs via
//     `st.relaxed.gpu [gpu_done]`. Followers spin on GPU-local `ld.relaxed.gpu [gpu_done]` (zero
//     `CCTL.IVALL`, zero `.sys` traffic in the spin loop) before performing their single exit
//     `ld.acquire.sys [local_flag]` establishing full `.sys`-scope visibility of peer writes.
__device__ __forceinline__ void gpu_mc_barrier_direct_arrive(
    uint64_t* local_arrive,
    uint64_t* mc_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.release.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(prev)
                 : "l"(local_arrive), "l"(arrive_inc)
                 : "memory");
    if (prev + arrive_inc == target_arrive) {
      asm volatile("{ .reg .u64 tmp; ld.acquire.gpu.global.u64 tmp, [%0]; }"
                   :
                   : "l"(local_arrive)
                   : "memory");
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   :
                   : "l"(mc_flag)
                   : "memory");
      if (seq_update_ptr != nullptr) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(seq_update_ptr), "l"(new_seq)
                     : "memory");
      }
    }
  }
}

__device__ __forceinline__ void gpu_mc_barrier_leader_wait(
    bool is_leader,
    uint64_t* gpu_done,
    uint64_t* local_flag,
    uint64_t target_flag) {
  if (threadIdx.x == 0) {
    if (is_leader) {
      uint64_t v = 0;
      do {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag));
      } while (v < target_flag);
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(gpu_done), "l"(target_flag)
                   : "memory");
      asm volatile("{ .reg .u64 tmp; ld.acquire.sys.global.u64 tmp, [%0]; }"
                   :
                   : "l"(local_flag)
                   : "memory");
    } else {
      uint64_t d = 0;
      do {
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                     : "=l"(d)
                     : "l"(gpu_done));
      } while (d < target_flag);
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void gpu_mc_barrier_leader(
    bool is_leader,
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
  gpu_mc_barrier_direct_arrive(
      local_arrive, mc_flag, seq_update_ptr, new_seq, arrive_inc, target_arrive);
  gpu_mc_barrier_leader_wait(is_leader, gpu_done, local_flag, target_flag);
}

// ============================================================================
// Zero-barrier 3-generation Lamport LL (`rows < 64`) and Peer-Unicast BT 2-Shot (`rows = 64..408`)
// fused HC collectives with 5-CTA Cluster `(1, 5, 1)` DSMEM RMSNorm & pre-PDL residual preload:
//   - All kernels share the 3 x 8 MiB data ring (`lstate[1] = next_seq`,
//     `lstate[8] = active_seq`) and self-clean every consumed entry to `0x80008000` before exit.
//   - LL (`rows < 64`):
//       Publish (`grid=(rows,5,1)`, `block=128`, `multimem.st`) ->
//       Consumer (`grid=(rows,5,1)`, `cluster=(1,5,1)`, `block=128`, pre-PDL preload of
//       `residual[4,5120] + gamma + weights`, 1-trip poll, DSMEM cluster RMSNorm + MXFP8 quant).
//   - Peer-Unicast BT (`rows = 64..408`, 0 NVSwitch barriers, 0 `uc_ts` copy, 0 `multimem.ld_reduce`):
//       BT Publish (`grid=(rows,5,1)`, `block=128`, direct NVLink peer-unicast `st.relaxed.sys`
//       into `peers + owner * region_bytes` Stage-1 `[0, 4 MiB)` slot) ->
//       OwnerReduce (`grid=(owned_rows, 20 or 2, 1)`, `block=32` if `rows <= 192` else `320`,
//       polls local Stage-1 `[0, 4 MiB)`, canonical FP32 sum -> `multimem.st` into Stage-2
//       `[4 MiB, 8 MiB)` slot, advances `next_seq`, early `launch_dependents()`, cleans Stage-1) ->
//       Consumer (`ReducedInput=true`, pre-PDL preload of `residual + gamma + weights` overlapped
//       with OwnerReduce NVLink flight, 1-fragment poll from Stage-2, DSMEM RMSNorm + MXFP8 quant,
//       overlapped Stage-2 self-clean).
// ============================================================================

constexpr int64_t kBtMaxRows = 408LL;
constexpr int64_t kBtOutOffsetU4 = kBtInBytes >> 4;  // 262,144 uint4s = 4 MiB

// Single-kernel zero-barrier 1-shot LL + mHC + 0-ULP RMSNorm + MXFP8 quant for mid-size decode
// (`rows = 25..102`: BS=8 verify 32, BS=16 draft 48 / verify 64, BS=32 draft 96). Uses `[0, 4 MiB)`
// peer-only lanes (`kLlLaneU4`, 100% disjoint from BT Stage-2 `[4, 8) MiB`), reading local `f_ptr`
// directly (0 NVSwitch loopback wait), overlapping `residual` load with NVLink poll, and hiding
// 3-peer self-clean after `launch_dependents`.
template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant, bool HasRoutes = false>
__global__ void __launch_bounds__(640, 1) dsv41_ar_hc_lamport_1k(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t flags) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(gamma_ptr);
  constexpr int64_t kLlLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int bid = static_cast<int>(blockIdx.x);
  const int64_t tok = static_cast<int64_t>(bid);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c8 = tid * 8;
  const int64_t idx = tok * kRowU4 + tid;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  // Prologue BEFORE griddepcontrol.wait: warm L2 at 1 prefetch per 128B cache line (`(tid & 7) == 0`,
  // zero LDGs before ACQBULK so dynamic scratch buffers can never observe stale L1/RO lines). The
  // prefetch returns no data and L2 is the coherence point, so it may name the step-written
  // residual, weights, and already-completed shared_out (`f_ptr` when `HasRoutes`) before the wait.
  __shared__ float s_w[24];
  __shared__ float s_warp[20];

  uint4 rg = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (DoNorm) {
    rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
    pin_before_wait(rg.x ^ rg.w, reinterpret_cast<uint64_t>(gamma_ptr));
  }
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if constexpr (HasRoutes) {
    if ((tid & 3) == 0) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(reinterpret_cast<const float*>(f_ptr) + tok * 5120 + c8));
    }
  }
  if ((tid & 7) == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);
  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);

  uint4 val;
  if constexpr (HasRoutes) {
    (void)f_is_f32;
    val = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<true, kMaxRoutes>(
        reinterpret_cast<const float*>(f_ptr), routes_ptr, top, tok, tid));
  } else if (f_is_f32) {
    val = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
        reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, tid));
  } else {
    val = scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx));
  }
  uint4* dst = mc_slot + rank * kLlLaneU4 + idx;
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
               :
               : "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");

  // Overlap `residual` and `weights` loads with NVSwitch multicast transit.
  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
  }
  if (tid < 24) {
    s_w[tid] = ld_global_f32(weights_ptr + tok * 24 + tid);
  }

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }
  uint4* poll_p[NRanks - 1];
  uint4 peers[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLlLaneU4 + idx;
    uint32_t a, b, c, d;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(poll_p[i]));
    peers[i] = make_uint4(a, b, c, d);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    if (has_neg_zero_u4(peers[i])) pending |= (1u << i);
  }
  while (pending != 0u) {
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (pending & (1u << i)) {
        uint32_t a, b, c, d;
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(poll_p[i]));
        peers[i] = make_uint4(a, b, c, d);
      }
    }
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
        pending &= ~(1u << i);
      }
    }
  }
  const uint4 rf = reduce_canonical_bf16x8_to_u4<NRanks>(val, peers, static_cast<int>(rank));

  uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.0f;
  __syncthreads();
  dsv41_hc_post_reduce_u4<WriteHOut, DoNorm>(
      rf, rh, s_w, h_out_ptr, tok, c8, x_acc_u4, sq);

  if constexpr (DoNorm) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    float sv = (lane < 20) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
    }
    const float full_sq = __shfl_sync(0xFFFFFFFFu, sv, 0);
    const float rstd = rsqrtf(full_sq * (1.0f / 5120.0f) + eps);
    const int scale_col = tid >> 2;
    dsv41_norm_quant_u4<DoQuant>(
        x_acc_u4, rg, rstd, x_out_ptr, codes_ptr, scales_ptr,
        tok, c8, tid, scale_col, swizzle_scales);
    if constexpr (DoQuant) {
      if (swizzle_scales && (tid & 3) == 0) {
        const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
        for (int64_t pr = rows + tok; pr < m_pad; pr += rows) {
          scales_ptr[dsv41_sf_swizzle_idx_5120(pr, scale_col)] = static_cast<uint8_t>(127u);
        }
      }
    }
  } else {
    (void)gamma_ptr;
    (void)x_out_ptr;
    (void)codes_ptr;
    (void)scales_ptr;
    (void)eps;
    (void)swizzle_scales;
    (void)warp;
    (void)lane;
    (void)s_warp;
  }

  if constexpr (!DoNorm || DoQuant) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  // Self-clean only peer lanes AFTER `launch_dependents` (own rank lane is write-only across all
  // `[0, 4 MiB)` ops and never aliases BT Stage-2 `[4 MiB, 8 MiB)`).
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(poll_p[i]), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                 : "memory");
  }

  if (tid == 0) {
    uint64_t arrive_prev = 0ULL;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
    if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(kArrivalStride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(0ULL)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

// Fused 1-wave Peer-Unicast BT 2-Shot Stage-1 Publish + Owner Reduce + Stage-2 Broadcast:
//   - Grid `(ceil(rows / NRanks), 640 / BlockThreads, 1)` stays strictly `<= sms` (100% resident
//     at `t = 0` on all ranks -> deadlock-free, zero inter-kernel barrier between publish & reduce).
//   - With `HasRoutes`, each peer's 256-bit routed sum is pipelined with an immediate NVLink
//     `st.relaxed.sys` push in rotated owner order `(rank + 1 + i) & (NRanks - 1)` so peer 0's
//     NVLink TX overlaps with peers 1..N-2's HBM/L2 reads and peak registers stay low enough to
//     issue all 6 routes simultaneously with zero spills.
//   - Emits `griddepcontrol.launch_dependents` right after `griddepcontrol.wait` so
//     `dsv41_bt_consumer_320`'s pre-wait L2 prefetches overlap with Stage-1; the consumer executes
//     `griddepcontrol.wait` before reading `lstate[1]` or any step-written buffer, so no
//     `lstate[8]` handoff or GPU-scope fence is required.
template <int NRanks, int BlockThreads, bool HasRoutes = false>
__global__ void __launch_bounds__(BlockThreads, (BlockThreads <= 160) ? 4 : (BlockThreads <= 320) ? 2 : 1)
dsv41_bt_pub_reduce(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    void* __restrict__ peers_base,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t region_bytes,
    int64_t rank,
    int64_t rows,
    int32_t flags) {
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  constexpr int64_t kBtInLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640
  // With pipelined per-peer push, `NRanks <= 4` keeps only one peer's routed loads live at once,
  // allowing all 6 routes in flight simultaneously (`LDG.256`) with zero register spills.
  constexpr int kRouteBatch = (NRanks <= 4) ? kMaxRoutes : ((BlockThreads == 640) ? 2 : 3);

  const int64_t local_row = static_cast<int64_t>(blockIdx.x);
  const int frag = static_cast<int>(blockIdx.y) * BlockThreads + static_cast<int>(threadIdx.x);
  const int64_t tok_self = (local_row << kRankShift) | rank;
  const bool active_self = (tok_self < rows) && (frag < kRowU4);
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  // Pre-wait L2 prefetch for already-completed `shared_out` (`f_ptr`) when `HasRoutes`.
  if constexpr (HasRoutes) {
    if ((threadIdx.x & 3) == 0 && frag < kRowU4) {
      const float* f32 = reinterpret_cast<const float*>(f_ptr);
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        const int64_t tok_r = (local_row << kRankShift) | static_cast<int64_t>(r);
        if (tok_r < rows) {
          asm volatile("prefetch.global.L2 [%0];" : : "l"(f32 + tok_r * 5120 + frag * 8));
        }
      }
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  // Release `dsv41_bt_consumer_320` immediately so its pre-wait L2 prefetches overlap with our
  // Stage-1 work; the consumer blocks at its own `griddepcontrol.wait` until this grid exits.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  if (seq == ~0ULL) {
    return;
  }

  const int slot = static_cast<int>(seq % 3ULL);
  const int64_t slot_off = static_cast<int64_t>(slot) * kDataSlotBytes;

  // Phase 1: Push `NRanks - 1` non-owned peer tokens via NVLink unicast in rotated owner order.
  // For `HasRoutes`, pipeline each peer's 256-bit routed sum with an immediate `st.relaxed.sys`
  // push to overlap NVLink TX with subsequent peers' HBM/L2 reads; for plain BF16/F32, burst-load
  // all peers first to overlap the single-vector loads.
  if (frag < kRowU4) {
    if constexpr (HasRoutes) {
      (void)f_is_f32;
      const float* f32 = reinterpret_cast<const float*>(f_ptr);
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        const int64_t tok_p = (local_row << kRankShift) | static_cast<int64_t>(peer_ranks[i]);
        if (tok_p < rows) {
          const uint4 vp = scrub_neg_zero_u4(
              ld_f32x8_as_bf16_u4_rc<true, kRouteBatch>(f32, routes_ptr, top, tok_p, frag));
          uint4* owner_slot = reinterpret_cast<uint4*>(
              static_cast<char*>(peers_base) +
              static_cast<int64_t>(peer_ranks[i]) * region_bytes + kDataLamportOffset + slot_off);
          uint4* dst = owner_slot + rank * kBtInLaneU4 + local_row * kRowU4 + frag;
          asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(dst), "r"(vp.x), "r"(vp.y), "r"(vp.z), "r"(vp.w)
                       : "memory");
        }
      }
    } else {
      uint4 vp[NRanks - 1];
      bool valid_p[NRanks - 1];
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        const int64_t tok_p = (local_row << kRankShift) | static_cast<int64_t>(peer_ranks[i]);
        valid_p[i] = (tok_p < rows);
        if (valid_p[i]) {
          if (f_is_f32) {
            vp[i] = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
                reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok_p, frag));
          } else {
            const int64_t idx_p = tok_p * kRowU4 + frag;
            vp[i] =
                scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx_p));
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (valid_p[i]) {
          uint4* owner_slot = reinterpret_cast<uint4*>(
              static_cast<char*>(peers_base) +
              static_cast<int64_t>(peer_ranks[i]) * region_bytes + kDataLamportOffset + slot_off);
          uint4* dst = owner_slot + rank * kBtInLaneU4 + local_row * kRowU4 + frag;
          asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(dst), "r"(vp[i].x), "r"(vp[i].y), "r"(vp[i].z), "r"(vp[i].w)
                       : "memory");
        }
      }
    }
  }

  uint4* uc_slot =
      reinterpret_cast<uint4*>(static_cast<char*>(uc_lamport_base) + slot_off);
  uint4* mc_slot =
      reinterpret_cast<uint4*>(static_cast<char*>(mc_lamport_base) + slot_off);

  // Phase 2: Overlap own `x_self` read with peer TX, poll incoming peers, reduce & multicast.
  if (active_self) {
    uint4 x_self;
    if constexpr (HasRoutes) {
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<true, kRouteBatch>(
          reinterpret_cast<const float*>(f_ptr), routes_ptr, top, tok_self, frag));
    } else if (f_is_f32) {
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
          reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok_self, frag));
    } else {
      const int64_t idx_self = tok_self * kRowU4 + frag;
      x_self =
          scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx_self));
    }
    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] =
          uc_slot + static_cast<int64_t>(peer_ranks[i]) * kBtInLaneU4 + local_row * kRowU4 + frag;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_neg_zero_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    const uint4 rf =
        scrub_neg_zero_u4(reduce_canonical_bf16x8_to_u4<NRanks>(x_self, peers, static_cast<int>(rank)));
    uint4* dst = mc_slot + kBtOutOffsetU4 + tok_self * kRowU4 + frag;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(rf.x), "r"(rf.y), "r"(rf.z), "r"(rf.w)
                 : "memory");
  }

  // Stage-1 peer input lanes are self-cleaned in `dsv41_bt_consumer_320*` AFTER
  // `griddepcontrol.launch_dependents`, so `dsv41_bt_pub_reduce` exits immediately upon
  // `multimem.st` and lets Stage-2 consumer `residual` loads overlap with NVSwitch flight.
}

// Self-cleans the `NRanks - 1` Stage-1 peer input lanes for rows owned by `rank`, executed by
// `dsv41_bt_consumer_320*` after `griddepcontrol.launch_dependents` (off the critical path) and
// strictly before `__syncthreads()` + `bt_retire_sequence`.
template <int NRanks>
__device__ __forceinline__ void bt_clean_stage1_owned_row(
    uint4* uc_slot, int64_t tok, int64_t rank, int tid) {
  if ((tok & (NRanks - 1)) != rank) {
    return;
  }
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  constexpr int64_t kBtInLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640
  const int64_t local_row = tok >> kRankShift;
  const int64_t in_idx0 = local_row * kRowU4 + static_cast<int64_t>(tid) * 2;
#pragma unroll
  for (int i = 1; i < NRanks; ++i) {
    const int peer = (static_cast<int>(rank) + i) & (NRanks - 1);
    uint4* p0 = uc_slot + static_cast<int64_t>(peer) * kBtInLaneU4 + in_idx0;
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                 : "memory");
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0 + 1), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                 : "memory");
  }
}

// Retires a two-shot call at the end of its Stage-2 consumer once every CTA has consumed the
// call's sequence (`lstate[1]`): each CTA arrives on `lstate[3]` after a CTA barrier and Stage-2
// self-clean, and the last to arrive clears `lstate[3]`, retires `lstate[5 + slot]`, aligns
// `lstate[2]`, and advances `lstate[1] = seq + 1`. Relaxed GPU-scope atomics and stores suffice
// because every CTA's read of `lstate[1]` precedes its `__syncthreads()` and the next kernel in
// the stream waits at `griddepcontrol.wait` (`ACQBULK`) before touching `lstate`.
__device__ __forceinline__ void bt_retire_sequence(uint64_t* lstate, uint64_t seq, int slot) {
  const uint64_t ctas = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(gridDim.y);
  uint64_t arrived;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], 1;"
               : "=l"(arrived)
               : "l"(lstate + 3)
               : "memory");
  if (arrived + 1ULL != ctas) {
    return;
  }
  asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" : : "l"(lstate + 3) : "memory");
  asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" : : "l"(lstate + 5 + slot) : "memory");
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
               :
               : "l"(lstate + 2), "l"((seq + 1ULL) * static_cast<uint64_t>(kArrivalStride))
               : "memory");
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" : : "l"(lstate + 1), "l"(seq + 1ULL) : "memory");
}

// 1-wave 320-thread (`10` warps, `>= 2 CTAs/SM` = `>= 296` slots on 148 SMs -> single wave for
// `rows <= 296`) BT Stage-2 consumer:
//   - Each thread handles 2 adjacent `uint4`s (`16` BF16 channels = half of one 32-ch MXFP8 block)
//     for 1-shuffle MXFP8 amax and coalesced `STG.128` FP8 writes.
//   - Streams half-0 then half-1 through `dsv41_hc_post_reduce_streaming_u4` and defers `gamma`
//     loads until post-RMSNorm so peak register usage stays `<= 96` regs (`0` spills, `>= 2` CTAs/SM).
//   - Executes `griddepcontrol.wait` after pre-wait L2 prefetches, so every CTA of
//     `dsv41_bt_pub_reduce` has already read `lstate[1]` and exited before this kernel reads
//     `lstate[1]` via a single relaxed load; retires `lstate[1] = seq + 1` after `launch_dependents`.
template <int NRanks, bool WriteHOut, bool DoQuant>
__global__ void __launch_bounds__(320, 2) dsv41_bt_consumer_320(
    const __nv_bfloat16* residual_ptr,
    const float* weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ uc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t flags) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(gamma_ptr);
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c16 = tid * 16;
  const int64_t idx0 = tok * kRowU4 + static_cast<int64_t>(tid) * 2;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  __shared__ float s_w[24];
  __shared__ float s_warp[10];

  // Prologue BEFORE `griddepcontrol.wait`: address-only L2 prefetches return no data and only
  // warm the coherent L2. All step-written buffers (`lstate`, `weights_ptr`, `residual_ptr`,
  // `uc_lamport_base`) are read and written strictly after the wait.
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if ((tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c16));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c16));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  if (tid < 24) {
    s_w[tid] = ld_global_cg_f32(weights_ptr + tok * 24 + tid);
  }

  // Overlap half-0 L2-coherent residual load with NVSwitch Stage-2 flight.
  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16);
  }

  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);
  uint4* poll_p0 = uc_slot + kBtOutOffsetU4 + idx0;
  uint4* poll_p1 = poll_p0 + 1;

  uint4 rf0, rf1;
  {
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(poll_p0));
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(poll_p1));
    rf0 = make_uint4(a0, b0, c0, d0);
    rf1 = make_uint4(a1, b1, c1, d1);
    bool p0 = has_neg_zero_u4(rf0);
    bool p1 = has_neg_zero_u4(rf1);
    while (p0 || p1) {
      if (p0) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(poll_p0));
        rf0 = make_uint4(a0, b0, c0, d0);
        p0 = has_neg_zero_u4(rf0);
      }
      if (p1) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(poll_p1));
        rf1 = make_uint4(a1, b1, c1, d1);
        p1 = has_neg_zero_u4(rf1);
      }
    }
  }

  uint4 x0_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
  float sq0 = 0.0f;
  float sq1 = 0.0f;
  __syncthreads();
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, true>(
      rf0, rh, s_w, h_out_ptr, tok, c16, x0_u4, sq0);

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16 + 8);
  }
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, true>(
      rf1, rh, s_w, h_out_ptr, tok, c16 + 8, x1_u4, sq1);

  float sq = sq0 + sq1;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();

  float sv = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) {
    sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
  }
  const float full_sq = __shfl_sync(0xFFFFFFFFu, sv, 0);
  const float rstd = rsqrtf(full_sq * (1.0f / 5120.0f) + eps);
  const int scale_col = tid >> 1;

  const uint4 rg0 = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c16));
  const uint4 rg1 = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c16 + 8));
  dsv41_norm_quant_u4x2<DoQuant>(
      x0_u4, x1_u4, rg0, rg1, rstd, x_out_ptr, codes_ptr, scales_ptr,
      tok, c16, tid, scale_col, swizzle_scales);

  if constexpr (DoQuant) {
    if (swizzle_scales && (tid & 1) == 0) {
      const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
      for (int64_t pr = rows + tok; pr < m_pad; pr += rows) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(pr, scale_col)] = static_cast<uint8_t>(127u);
      }
    }
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(poll_p0), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(poll_p1), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
  bt_clean_stage1_owned_row<NRanks>(uc_slot, tok, rank, tid);

  __syncthreads();
  if (tid == 0) {
    bt_retire_sequence(lstate, seq, slot);
  }
}

// 1-wave 320-thread BT Stage-2 nonorm consumer (`op=4`, pre-Engram layers 0 & 13).
template <int NRanks>
__global__ void __launch_bounds__(320, 2) dsv41_bt_consumer_320_nonorm(
    const __nv_bfloat16* residual_ptr,
    const float* weights_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    void* __restrict__ uc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank) {
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int c16 = tid * 16;
  const int64_t idx0 = tok * kRowU4 + static_cast<int64_t>(tid) * 2;

  __shared__ float s_w[24];
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if ((tid & 3) == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c16));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  if (tid < 24) {
    s_w[tid] = ld_global_cg_f32(weights_ptr + tok * 24 + tid);
  }

  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16);
  }

  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);
  uint4* poll_p0 = uc_slot + kBtOutOffsetU4 + idx0;
  uint4* poll_p1 = poll_p0 + 1;

  uint4 rf0, rf1;
  {
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(poll_p0));
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(poll_p1));
    rf0 = make_uint4(a0, b0, c0, d0);
    rf1 = make_uint4(a1, b1, c1, d1);
    bool p0 = has_neg_zero_u4(rf0);
    bool p1 = has_neg_zero_u4(rf1);
    while (p0 || p1) {
      if (p0) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                     : "l"(poll_p0));
        rf0 = make_uint4(a0, b0, c0, d0);
        p0 = has_neg_zero_u4(rf0);
      }
      if (p1) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                     : "l"(poll_p1));
        rf1 = make_uint4(a1, b1, c1, d1);
        p1 = has_neg_zero_u4(rf1);
      }
    }
  }

  uint4 dummy_x = make_uint4(0u, 0u, 0u, 0u);
  float dummy_sq = 0.0f;
  __syncthreads();
  dsv41_hc_post_reduce_streaming_u4<true, false>(
      rf0, rh, s_w, h_out_ptr, tok, c16, dummy_x, dummy_sq);

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16 + 8);
  }
  dsv41_hc_post_reduce_streaming_u4<true, false>(
      rf1, rh, s_w, h_out_ptr, tok, c16 + 8, dummy_x, dummy_sq);

  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(poll_p0), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(poll_p1), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
               : "memory");
  bt_clean_stage1_owned_row<NRanks>(uc_slot, tok, rank, tid);

  __syncthreads();
  if (tid == 0) {
    bt_retire_sequence(lstate, seq, slot);
  }
}

// Single-kernel 1-wave 320-thread (`10` warps, `>= 2 CTAs/SM` = `296` co-resident CTAs on GB200)
// fused zero-barrier Peer-Unicast BT 2-Shot + mHC + RMSNorm + MXFP8 quant (`NRanks <= 4`):
//   - Eliminates the Stage-1 / Stage-2 kernel split and full-grid PDL drain between
//     `dsv41_bt_pub_reduce` and `dsv41_bt_consumer_320`.
//   - Uses 256-bit `v4.u64` peer push/poll/self-clean and coalesced 64-byte routed loads.
//   - Owner CTAs (`25%`) reduce and fire Stage-2 `multimem.st` FIRST (zero residual-load delay on
//     broadcast to peers), keeping `rf` directly in registers; non-owner CTAs (`75%`) overlap
//     `weights` + half-0 `residual` loads with NVLink round-trip.
//   - Emits early `griddepcontrol.launch_dependents` right after `griddepcontrol.wait` on `DoQuant`
//     so downstream `tcgen05` kernels overlap pre-`ACQBULK` weight loads while preserving full-grid
//     serialization before their `ACQBULK`. Bit-for-bit (`0 ULP`) identical to 2-kernel BT.
template <int NRanks, bool WriteHOut, bool DoQuant, bool HasRoutes>
__global__ void __launch_bounds__(320, 2) dsv41_bt_fused_320(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    const __nv_bfloat16* residual_ptr,
    const float* weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ peers_base,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t region_bytes,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t flags) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(gamma_ptr);
  static_assert(NRanks <= 4, "dsv41_bt_fused_320 targets NRanks in {2, 4} for <=96 regs / 2 CTA/SM");
  constexpr int kRankShift = (NRanks == 2) ? 1 : 2;
  constexpr int64_t kBtInLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c16 = tid * 16;
  const int frag0 = tid * 2;
  const int64_t idx0 = tok * kRowU4 + frag0;
  const int owner = static_cast<int>(tok & (NRanks - 1));
  const int64_t local_row = tok >> kRankShift;
  const bool is_owner = (owner == static_cast<int>(rank));
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  __shared__ float s_w[24];
  __shared__ float s_warp[10];

  // Pre-PDL prologue: pin static `gamma_ptr` load above `ACQBULK` (`LDG_pre = 1`) and warm L2 via
  // address-only prefetches; zero dynamic reads before `griddepcontrol.wait`.
  const uint32_t g_probe = __ldg(reinterpret_cast<const uint32_t*>(gamma_ptr + c16));
  pin_before_wait(g_probe, reinterpret_cast<uint64_t>(gamma_ptr));
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if ((tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c16));
    if constexpr (HasRoutes) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(reinterpret_cast<const float*>(f_ptr) + tok * 5120 + c16));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c16));
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (DoQuant) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  const int64_t slot_off = static_cast<int64_t>(slot) * kDataSlotBytes;

  u4x2_t x_self;
  if constexpr (HasRoutes) {
    (void)f_is_f32;
    x_self = ld_f32x16_as_bf16_u4x2_rc<true>(
        reinterpret_cast<const float*>(f_ptr), routes_ptr, top, tok, c16);
    x_self.lo = scrub_neg_zero_u4(x_self.lo);
    x_self.hi = scrub_neg_zero_u4(x_self.hi);
  } else if (f_is_f32) {
    x_self = ld_f32x16_as_bf16_u4x2_rc<false>(
        reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, c16);
    x_self.lo = scrub_neg_zero_u4(x_self.lo);
    x_self.hi = scrub_neg_zero_u4(x_self.hi);
  } else {
    x_self = ld_global_v4u64_cs(reinterpret_cast<const uint4*>(f_ptr) + idx0);
    x_self.lo = scrub_neg_zero_u4(x_self.lo);
    x_self.hi = scrub_neg_zero_u4(x_self.hi);
  }

  uint4* uc_slot = reinterpret_cast<uint4*>(static_cast<char*>(uc_lamport_base) + slot_off);
  uint4* mc_slot = reinterpret_cast<uint4*>(static_cast<char*>(mc_lamport_base) + slot_off);
  uint4* poll_out0 = uc_slot + kBtOutOffsetU4 + idx0;

  uint4 rh0[4];
  u4x2_t rf;
  if (is_owner) {
    int peer_ranks[NRanks - 1];
    uint4* poll_p[NRanks - 1];
    u4x2_t peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
      poll_p[i] =
          uc_slot + static_cast<int64_t>(peer_ranks[i]) * kBtInLaneU4 + local_row * kRowU4 + frag0;
      peers[i] = ld_relaxed_sys_v4u64(poll_p[i]);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_neg_zero_u4x2(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          peers[i] = ld_relaxed_sys_v4u64(poll_p[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4x2(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    uint4 plo[NRanks - 1], phi[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      plo[i] = peers[i].lo;
      phi[i] = peers[i].hi;
    }
    rf.lo = scrub_neg_zero_u4(
        reduce_canonical_bf16x8_to_u4<NRanks>(x_self.lo, plo, static_cast<int>(rank)));
    rf.hi = scrub_neg_zero_u4(
        reduce_canonical_bf16x8_to_u4<NRanks>(x_self.hi, phi, static_cast<int>(rank)));
    uint4* dst = mc_slot + kBtOutOffsetU4 + idx0;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(rf.lo.x), "r"(rf.lo.y), "r"(rf.lo.z), "r"(rf.lo.w)
                 : "memory");
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst + 1), "r"(rf.hi.x), "r"(rf.hi.y), "r"(rf.hi.z), "r"(rf.hi.w)
                 : "memory");
    if (tid < 24) {
      s_w[tid] = ld_global_cg_f32(weights_ptr + tok * 24 + tid);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      rh0[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16);
    }
  } else {
    uint4* owner_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(peers_base) +
        static_cast<int64_t>(owner) * region_bytes + kDataLamportOffset + slot_off);
    uint4* dst = owner_slot + rank * kBtInLaneU4 + local_row * kRowU4 + frag0;
    st_relaxed_sys_v4u64(dst, x_self);
    if (tid < 24) {
      s_w[tid] = ld_global_cg_f32(weights_ptr + tok * 24 + tid);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      rh0[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16);
    }
    do {
      rf = ld_relaxed_sys_v4u64(poll_out0);
    } while (has_neg_zero_u4x2(rf));
  }

  uint4 x0_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
  float sq0 = 0.0f;
  float sq1 = 0.0f;
  __syncthreads();
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, true>(
      rf.lo, rh0, s_w, h_out_ptr, tok, c16, x0_u4, sq0);

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh0[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c16 + 8);
  }
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, true>(
      rf.hi, rh0, s_w, h_out_ptr, tok, c16 + 8, x1_u4, sq1);

  float sq = sq0 + sq1;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();

  float sv = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) {
    sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
  }
  const float full_sq = __shfl_sync(0xFFFFFFFFu, sv, 0);
  const float rstd = rsqrtf(full_sq * (1.0f / 5120.0f) + eps);
  const int scale_col = tid >> 1;

  const u4x2_t rg = ld_global_v4u64_nc(gamma_ptr + c16);
  dsv41_norm_quant_u4x2<DoQuant>(
      x0_u4, x1_u4, rg.lo, rg.hi, rstd, x_out_ptr, codes_ptr, scales_ptr,
      tok, c16, tid, scale_col, swizzle_scales);

  if constexpr (DoQuant) {
    if (swizzle_scales && (tid & 1) == 0) {
      const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
      for (int64_t pr = rows + tok; pr < m_pad; pr += rows) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(pr, scale_col)] = static_cast<uint8_t>(127u);
      }
    }
  }

  // Self-clean Stage-2 output slot (waiting for own `multimem.st` loopback on `is_owner` so a
  // delayed local copy can never overwrite the sentinel after clear) and Stage-1 peer input lanes.
  if (is_owner) {
    u4x2_t self_chk;
    do {
      self_chk = ld_relaxed_sys_v4u64(poll_out0);
    } while (has_neg_zero_u4x2(self_chk));
  }
  st_relaxed_gpu_negzero_v4u64(poll_out0);
  if (is_owner) {
#pragma unroll
    for (int i = 1; i < NRanks; ++i) {
      const int peer = (static_cast<int>(rank) + i) & (NRanks - 1);
      uint4* p0 =
          uc_slot + static_cast<int64_t>(peer) * kBtInLaneU4 + local_row * kRowU4 + frag0;
      st_relaxed_gpu_negzero_v4u64(p0);
    }
  }

  __syncthreads();
  if (tid == 0) {
    bt_retire_sequence(lstate, seq, slot);
  }
}

// Streaming 128-bit FP32x4 global load (16-byte aligned), evict-first like `ld_global_cs_f32x8`.
__device__ __forceinline__ float4 ld_global_cs_f32x4(const float* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// Four-element form of `ld_f32x8_as_bf16_u4_rc<true, kMaxRoutes>`: element `col * 4 + i` of row
// `row` is `((f + r_0) + r_1) + ... + r_{top-1}` in FP32, in exactly that order, then one RN
// rounding to BF16, so each element has the same bits as the eight-element read gives it. Every
// route's load is issued before the ordered adds; the adds alone fix the order. Returns the four
// BF16 values packed low element first, as two `bf16x2` words.
__device__ __forceinline__ uint2 ld_f32x4_as_bf16_u2_routed(
    const float* f32_ptr, const float* routes_ptr, int32_t top, int64_t row, int col) {
  constexpr int64_t kRowF32 = 5120;
  const int64_t offset = static_cast<int64_t>(col) * 4;

  float4 acc = ld_global_cs_f32x4(f32_ptr + row * kRowF32 + offset);

  const float* q = routes_ptr + row * static_cast<int64_t>(top) * kRowF32 + offset;
  float4 r[kMaxRoutes];
#pragma unroll
  for (int k = 0; k < kMaxRoutes; ++k) {
    if (k < top) {
      r[k] = ld_global_cs_f32x4(q + static_cast<int64_t>(k) * kRowF32);
    }
  }
#pragma unroll
  for (int k = 0; k < kMaxRoutes; ++k) {
    if (k < top) {
      acc.x += r[k].x;
      acc.y += r[k].y;
      acc.z += r[k].z;
      acc.w += r[k].w;
    }
  }

  __nv_bfloat162 out2[2];
  out2[0] = __floats2bfloat162_rn(acc.x, acc.y);
  out2[1] = __floats2bfloat162_rn(acc.z, acc.w);
  return *reinterpret_cast<const uint2*>(out2);
}

// First kernel of the MoE post's two-kernel form at `rows <= 8`: the routed finalize and publish
// (sgl-nvidia-mega's `_QuadFinalizePublishDeviceKernel` shape: `rows * 10` CTAs of 128 threads,
// one four-element fragment per thread, 1280 fragments per row). Each thread sums the FP32 shared
// output `f` and the token's `top` FP32 routed rows in the order and with the single BF16 rounding
// of `ld_f32x8_as_bf16_u4_rc` (the one-kernel consumer's input load), scrubs `-0`, and stores the
// result into this rank's lane of the Lamport data ring twice:
//   - `multimem.st` through the multicast window, which reaches every peer's copy of the lane;
//   - a plain store into the rank's own copy of the lane, which `dsv41_lamport_mhc_consumer` in
//     its collecting form (`HasRoutes && !SelfPublish`) reads after its `griddepcontrol.wait`.
//     The multicast's loopback lands on the same bytes with the same bits, so the order of the two
//     writes cannot change the value; nothing polls a rank's own lane, so it carries no sentinel.
// Block 0 hands the ring sequence to the consumer through `lstate[8]`, as every separate publisher
// does. Dependents launch right after the wait so the consumer's prologue overlaps this grid; the
// consumer's own wait still waits for the whole grid.
template <int NRanks>
__global__ void __launch_bounds__(128)
dsv41_lamport_routed_publish(
    const float* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank) {
  constexpr int kThreads = 128;
  constexpr int kCtasPerRow = (5120 / 4) / kThreads;  // 10
  constexpr int64_t kLlLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int64_t kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x) / kCtasPerRow;
  const int quad = static_cast<int>(blockIdx.x % kCtasPerRow) * kThreads +
                   static_cast<int>(threadIdx.x);  // 0..1279

  // Address-only L2 prefetch of the shared output (one 128-byte line per eight threads).
  if ((threadIdx.x & 7) == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(f_ptr + tok * 5120 + quad * 4));
  }

  // Dependency wait: the shared output, the routed rows and `lstate` are written by this step.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" : : "l"(lstate + 8), "l"(seq) : "memory");
  }

  const uint2 raw = ld_f32x4_as_bf16_u2_routed(f_ptr, routes_ptr, top, tok, quad);
  const uint32_t w0 = scrub_neg_zero_bf16x2(raw.x);
  const uint32_t w1 = scrub_neg_zero_bf16x2(raw.y);

  // Byte offset of this fragment in the rank's lane: row `tok` (640 16-byte units), then 8 bytes
  // per four-element fragment, the layout the consumer reads as `lane + tok * 640 + frag`.
  const int64_t slot_bytes = static_cast<int64_t>(seq % 3ULL) * kDataSlotBytes;
  const int64_t lane_bytes = (rank * kLlLaneU4 + tok * kRowU4) * 16 + static_cast<int64_t>(quad) * 8;
  char* mc_dst = static_cast<char*>(mc_lamport_base) + slot_bytes + lane_bytes;
  char* uc_dst = static_cast<char*>(uc_lamport_base) + slot_bytes + lane_bytes;
  asm volatile("multimem.st.relaxed.sys.global.v2.bf16x2 [%0], {%1,%2};"
               :
               : "l"(mc_dst), "r"(w0), "r"(w1)
               : "memory");
  asm volatile("st.global.v2.b32 [%0], {%1,%2};" : : "l"(uc_dst), "r"(w0), "r"(w1) : "memory");
}

// `HasRoutes && SelfPublish`: the one-kernel MoE post sums the routed rows at its input load and
// publishes them itself. `HasRoutes && !SelfPublish`: the collecting consumer that follows
// `dsv41_lamport_routed_publish`, reading its own row from its own lane of the data ring; its
// values are those of the one-kernel form bit for bit (same `x_self`, same peers, same reduction,
// post, RMSNorm and quantization).
template <int NRanks, bool WriteHOut, bool DoQuant, bool ReducedInput, bool SelfPublish, int ClusterY = 5, bool HasRoutes = false>
__global__ void __cluster_dims__(1, ClusterY, 1)
    __launch_bounds__(640 / ClusterY, ((640 / ClusterY) <= 160) ? 4 : 1)
dsv41_lamport_mhc_consumer(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t flags) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(gamma_ptr);
  static_assert(!(ReducedInput && SelfPublish), "ReducedInput cannot self-publish");
  static_assert(!(HasRoutes && ReducedInput), "HasRoutes takes the routed rows, not a reduced input");
  // The collecting form: `dsv41_lamport_routed_publish` summed and published this rank's row.
  constexpr bool kCollect = HasRoutes && !SelfPublish;
  static_assert(ClusterY == 10 || ClusterY == 5 || ClusterY == 4 || ClusterY == 2,
                "ClusterY must divide 640 into warp-aligned blocks (10->64, 5->128, 4->160, 2->320)");
  constexpr int kBlockThreads = 640 / ClusterY;
  constexpr int kNumWarps = kBlockThreads / 32;
  constexpr int64_t kLlLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int cluster_rank = static_cast<int>(blockIdx.y);  // 0..ClusterY-1
  const int tid = static_cast<int>(threadIdx.x);          // 0..kBlockThreads-1
  const int warp = tid >> 5;                              // 0..kNumWarps-1
  const int lane = tid & 31;                              // 0..31
  const int frag = cluster_rank * kBlockThreads + tid;    // 0..639
  const int c8 = frag * 8;
  const int64_t idx = tok * kRowU4 + frag;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  // The MoE post (`HasRoutes`) releases its dependents as soon as it starts (sgl-nvidia-mega's
  // `hop_b_start_trigger`, `all_reduce_mhc.py` `trigger_at == "start"`), so the next layer's first
  // GEMM issues its weight loads while this grid still waits for the expert kernels and polls the
  // peers. A dependent may launch only once every CTA of this grid has executed the trigger, so the
  // cluster is already resident; its own `griddepcontrol.wait` still waits for this whole grid.
  if constexpr (DoQuant && HasRoutes) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  // Pre-PDL prologue: set up `hop_mbar` cluster mbarrier (hidden behind upstream kernel + NVSwitch
  // RTT), pin static `gamma_ptr` load above `ACQBULK` (`LDG_pre = 1`), and issue address-only L2
  // prefetches (zero dynamic `LDG`s before `ACQBULK`).
  __shared__ float s_w[24];
  __shared__ __align__(16) float s_warp[kNumWarps];
  __shared__ __align__(16) float s_cluster_sq[20];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __shared__ __align__(8) uint64_t s_mbar;
  if (tid == 0) {
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(mbar_addr) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // Expect 20 warp partial sums (`20 * 4 = 80` bytes) via async DSMEM stores.
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(mbar_addr), "r"(80u)
                 : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif

  const uint4 rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
  pin_before_wait(rg.x ^ rg.w, reinterpret_cast<uint64_t>(gamma_ptr));
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if constexpr (HasRoutes && SelfPublish) {
    if ((tid & 3) == 0) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(reinterpret_cast<const float*>(f_ptr) + tok * 5120 + c8));
    }
  }
  if ((tid & 7) == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8));
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Emit early `launch_dependents` on `op=0` (`DoQuant`) so downstream `tcgen05` kernels co-launch
  // pre-`ACQBULK` weight loads onto idle SMs; omit on `op=3` (`!DoQuant`, before non-PDL `lm_head`).
  // The MoE post released them at its start (above).
  if constexpr (DoQuant && !HasRoutes) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  uint64_t seq;
  if constexpr (SelfPublish) {
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  } else {
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 8));
  }
  const int slot = static_cast<int>(seq % 3ULL);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);

  uint4 x_self = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (SelfPublish) {
    // Publish local `f_ptr` immediately via NVSwitch multicast, then overlap `residual`/`weights`
    // loads with NVLink transit (eliminates separate `dsv41_ll_publish` launch and 2nd `f_ptr` read).
    if constexpr (HasRoutes) {
      (void)f_is_f32;
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<true, kMaxRoutes>(
          reinterpret_cast<const float*>(f_ptr), routes_ptr, top, tok, frag));
    } else if (f_is_f32) {
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
          reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, frag));
    } else {
      x_self = scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx));
    }
    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);
    uint4* dst = mc_slot + rank * kLlLaneU4 + idx;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(x_self.x), "r"(x_self.y), "r"(x_self.z), "r"(x_self.w)
                 : "memory");
  } else {
    (void)mc_lamport_base;
  }

  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cg_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
  }
  if (tid < 24) {
    s_w[tid] = ld_global_f32(weights_ptr + tok * 24 + tid);
  }

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  uint4 rf;
  if constexpr (ReducedInput) {
    (void)f_ptr;
    (void)f_is_f32;
    uint4* poll_p = uc_slot + kBtOutOffsetU4 + idx;
    uint32_t a, b, c, d;
    do {
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p));
      rf = make_uint4(a, b, c, d);
    } while (has_neg_zero_u4(rf));
  } else {
    // Poll ONLY peer lanes (`[0, 4 MiB)`) and read local `f_ptr` directly from L2 (zero NVSwitch
    // self-loopback wait, 25% less polling & cleaning, 100% disjoint from BT Stage-2 `[4, 8 MiB)`).
    if constexpr (kCollect) {
      // The publisher's plain store of this rank's row (already scrubbed), visible after the
      // dependency wait; `f_ptr` was consumed by the publisher.
      (void)f_is_f32;
      x_self = ld_global_cs_u4(uc_slot + rank * kLlLaneU4 + idx);
    } else if constexpr (!SelfPublish) {
      if (f_is_f32) {
        x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
            reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, frag));
      } else {
        x_self = scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx));
      }
    }
    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLlLaneU4 + idx;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_neg_zero_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    rf = reduce_canonical_bf16x8_to_u4<NRanks>(x_self, peers, static_cast<int>(rank));
  }

  uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.0f;
  __syncthreads();
  dsv41_hc_post_reduce_u4<WriteHOut, true>(
      rf, rh, s_w, h_out_ptr, tok, c8, x_acc_u4, sq);

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
  }
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Broadcast all 20 warp partial sums via `st.async.shared::cluster.mbarrier::complete_tx::bytes`
  // (`hop_mbar`) so every CTA reconstructs the exact `s_cluster_sq[0..19]` array (`0 ULP`
  // bit-exact with 640-thread RMSNorm) without a synchronous `barrier.cluster.arrive/wait` pair.
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const uint32_t local_mbar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar));
  if constexpr (ClusterY == 10) {
    if (tid < 10) {
      const float2 w2 = *reinterpret_cast<const float2*>(&s_warp[0]);
      const uint32_t local_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&s_cluster_sq[cluster_rank * 2]));
      uint32_t r_dst, r_bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_dst)
                   : "r"(local_addr), "r"(static_cast<uint32_t>(tid)));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_bar)
                   : "r"(local_mbar), "r"(static_cast<uint32_t>(tid)));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];"
          :
          : "r"(r_dst), "f"(w2.x), "f"(w2.y), "r"(r_bar)
          : "memory");
    }
  } else if constexpr (ClusterY == 5) {
    if (tid < 5) {
      const float4 w4 = *reinterpret_cast<const float4*>(&s_warp[0]);
      const uint32_t local_addr =
          static_cast<uint32_t>(__cvta_generic_to_shared(&s_cluster_sq[cluster_rank * 4]));
      uint32_t r_dst, r_bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_dst)
                   : "r"(local_addr), "r"(static_cast<uint32_t>(tid)));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_bar)
                   : "r"(local_mbar), "r"(static_cast<uint32_t>(tid)));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
          :
          : "r"(r_dst), "f"(w4.x), "f"(w4.y), "f"(w4.z), "f"(w4.w), "r"(r_bar)
          : "memory");
    }
  } else {
    // 20 threads in warp 0 each send one warp partial to one target CTA (`ClusterY * kNumWarps == 20`).
    if (tid < 20) {
      const int dst_rank = tid / kNumWarps;
      const int w_idx = tid - dst_rank * kNumWarps;
      const float wv = s_warp[w_idx];
      const uint32_t local_addr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_cluster_sq[cluster_rank * kNumWarps + w_idx]));
      uint32_t r_dst, r_bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_dst)
                   : "r"(local_addr), "r"(static_cast<uint32_t>(dst_rank)));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(r_bar)
                   : "r"(local_mbar), "r"(static_cast<uint32_t>(dst_rank)));
      asm volatile(
          "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
          :
          : "r"(r_dst), "f"(wv), "r"(r_bar)
          : "memory");
    }
  }
  uint32_t mbar_done = 0u;
  do {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(mbar_done)
        : "r"(local_mbar)
        : "memory");
  } while (mbar_done == 0u);
  float sv = 0.0f;
  if (lane < 20) {
    const uint32_t saddr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&s_cluster_sq[lane]));
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(sv) : "r"(saddr));
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
  }
  const float full_sq = __shfl_sync(0xFFFFFFFFu, sv, 0);
#else
  float full_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kNumWarps; ++w) {
    full_sq += s_warp[w];
  }
#endif
  const float rstd = rsqrtf(full_sq * (1.0f / 5120.0f) + eps);
  const int scale_col = cluster_rank * (kBlockThreads >> 2) + (tid >> 2);

  dsv41_norm_quant_u4<DoQuant>(
      x_acc_u4, rg, rstd, x_out_ptr, codes_ptr, scales_ptr,
      tok, c8, tid, scale_col, swizzle_scales);

  if constexpr (DoQuant) {
    if (swizzle_scales && (tid & 3) == 0) {
      const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
      for (int64_t pr = rows + tok; pr < m_pad; pr += rows) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(pr, scale_col)] = static_cast<uint8_t>(127u);
      }
    }
  }

  // Off-critical-path local Lamport peer-lane self-clean + sequence retirement (the dependent
  // kernel's `ACQBULK` still waits for full grid exit before reading `lstate` or any output).
  if constexpr (ReducedInput) {
    uint4* p = uc_slot + kBtOutOffsetU4 + idx;
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                 : "memory");
  } else {
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      uint4* p = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLlLaneU4 + idx;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                   : "memory");
    }
  }
  __syncthreads();
  if (tid == 0) {
    if constexpr (!SelfPublish) {
      if (tok == 0 && cluster_rank == 0) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + slot), "l"(0ULL)
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 2), "l"((seq + 1ULL) * static_cast<uint64_t>(kArrivalStride))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
      }
    } else {
      const uint64_t total_ctas =
          static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(gridDim.y);
      const uint64_t arrive_inc =
          (tok == 0 && cluster_rank == 0)
              ? (static_cast<uint64_t>(kArrivalStride) - total_ctas + 1ULL)
              : 1ULL;
      uint64_t arrive_prev = 0ULL;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
      if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(kArrivalStride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + slot), "l"(0ULL)
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
      }
    }
  }
}

template <int NRanks, bool ReducedInput, int BlockThreads, bool SelfPublish, bool HasRoutes = false>
__global__ void __launch_bounds__(BlockThreads, (BlockThreads <= 160) ? 4 : 2)
dsv41_lamport_mhc_consumer_nonorm(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int32_t flags) {
  static_assert(!(ReducedInput && SelfPublish), "ReducedInput cannot self-publish");
  static_assert(!(HasRoutes && !SelfPublish), "HasRoutes requires SelfPublish");
  constexpr int64_t kLlLaneU4 = (kBtInBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int cluster_rank = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int frag = cluster_rank * BlockThreads + tid;
  const int c8 = frag * 8;
  const int64_t idx = tok * kRowU4 + frag;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;

  __shared__ float s_w[24];
  if (tid == 0) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(weights_ptr + tok * 24));
  }
  if constexpr (HasRoutes) {
    if ((tid & 3) == 0) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(reinterpret_cast<const float*>(f_ptr) + tok * 5120 + c8));
    }
  }
  if ((tid & 7) == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8));
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t seq;
  if constexpr (SelfPublish) {
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  } else {
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 8));
  }
  const int slot = static_cast<int>(seq % 3ULL);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);

  uint4 x_self = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (SelfPublish) {
    if constexpr (HasRoutes) {
      (void)f_is_f32;
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<true, kMaxRoutes>(
          reinterpret_cast<const float*>(f_ptr), routes_ptr, top, tok, frag));
    } else if (f_is_f32) {
      x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
          reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, frag));
    } else {
      x_self = scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx));
    }
    uint4* mc_slot = reinterpret_cast<uint4*>(
        static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kDataSlotBytes);
    uint4* dst = mc_slot + rank * kLlLaneU4 + idx;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(x_self.x), "r"(x_self.y), "r"(x_self.z), "r"(x_self.w)
                 : "memory");
  } else {
    (void)mc_lamport_base;
  }

  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
  }
  if (tid < 24) {
    s_w[tid] = ld_global_f32(weights_ptr + tok * 24 + tid);
  }

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  uint4 rf;
  if constexpr (ReducedInput) {
    (void)f_ptr;
    (void)f_is_f32;
    uint4* poll_p = uc_slot + kBtOutOffsetU4 + idx;
    uint32_t a, b, c, d;
    do {
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p));
      rf = make_uint4(a, b, c, d);
    } while (has_neg_zero_u4(rf));
  } else {
    if constexpr (!SelfPublish) {
      if (f_is_f32) {
        x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4_rc<false, 1>(
            reinterpret_cast<const float*>(f_ptr), nullptr, 0, tok, frag));
      } else {
        x_self = scrub_neg_zero_u4(ld_global_cs_u4(reinterpret_cast<const uint4*>(f_ptr) + idx));
      }
    }
    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLlLaneU4 + idx;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_neg_zero_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    rf = reduce_canonical_bf16x8_to_u4<NRanks>(x_self, peers, static_cast<int>(rank));
  }
  if constexpr (!SelfPublish) {
    if (tok == 0 && cluster_rank == 0 && tid == 0) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(0ULL)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 2), "l"((seq + 1ULL) * static_cast<uint64_t>(kArrivalStride))
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  }

  uint4 dummy_x = make_uint4(0u, 0u, 0u, 0u);
  float dummy_sq = 0.0f;
  __syncthreads();
  if constexpr (SelfPublish) {
    if (tid == 0) {
      const uint64_t total_ctas =
          static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(gridDim.y);
      const uint64_t arrive_inc =
          (tok == 0 && cluster_rank == 0)
              ? (static_cast<uint64_t>(kArrivalStride) - total_ctas + 1ULL)
              : 1ULL;
      uint64_t arrive_prev = 0ULL;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
      if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(kArrivalStride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + slot), "l"(0ULL)
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
      }
    }
  }
  dsv41_hc_post_reduce_u4<true, false>(rf, rh, s_w, h_out_ptr, tok, c8, dummy_x, dummy_sq);

  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if constexpr (ReducedInput) {
    uint4* p = uc_slot + kBtOutOffsetU4 + idx;
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                 : "memory");
  } else {
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      uint4* p = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLlLaneU4 + idx;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                   : "memory");
    }
  }
}

// ============================================================================
// ============================================================================
// Unified single-launch fused 2-shot NVSwitch `multimem.ld_reduce` + HC collectives
// (BS=64 target & prefill 512/2048, up to 24 MiB / 2457 rows in 1 launch):
//   - 640 threads (20 warps, 1 `uint4` = 8 BF16/thread), `__launch_bounds__(640, 1)`.
//   - `grid = min(rows, min(128, sms))` guarantees 1 CTA/SM barrier co-residency, 81,920 active
//     threads (1.25x `all_reduce.cu`), direct 1-hop `local_flag` barriers, and 0% wave tail on
//     256/512/1024/2048-row buckets.
//   - Streaming `ld.global.cs` on dead `f`/`residual`, `st.global.cs` on bulk `h_out`;
//     L2-cached stores on immediately consumed `x_out`/`codes`/`scales`.
// ============================================================================
// Cached `cudaOccupancyMaxActiveBlocksPerMultiprocessor` per `(device, Fn)` so grid-barrier
// kernels never launch more CTAs than can reside simultaneously across the GPU's SMs.
template <auto Fn, int Threads>
int max_active_ctas_per_sm(int device) {
  static std::atomic<int> cache[hlse_device::kMaxDevices]{};
  if (!hlse_device::valid_device(device)) {
    return 1;
  }
  const int cached = cache[device].load(std::memory_order_acquire);
  if (cached > 0) {
    return cached;
  }
  hlse_device::RelaxedCaptureMode relaxed;
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, reinterpret_cast<const void*>(Fn), Threads, 0) != cudaSuccess ||
      blocks <= 0) {
    (void)cudaGetLastError();
    return 1;
  }
  cache[device].store(blocks, std::memory_order_release);
  return blocks;
}

template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant, bool HasRoutes = false>
__global__ void __launch_bounds__(640, 1) dsv41_ar_hc_twoshot(
    const void* __restrict__ f_ptr,
    const float* __restrict__ routes_ptr,
    int32_t top,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ uc_flag,
    uint64_t* __restrict__ state,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t arrival_stride,
    int32_t flags) {
  // Model parameters, read before the dependency wait: no kernel of a step writes them.
  HLSE_PDL_CONSTANT(gamma_ptr);
  constexpr int kThreads = 640;
  constexpr int kRowU4 = 5120 / 8;  // 640

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..639
  const int warp = tid >> 5;    // 0..19
  const int lane = tid & 31;    // 0..31
  const int64_t n_u4 = rows * kRowU4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  // Pre-wait: warm L2 for static gamma weight at 1 prefetch per 128B cache line (zero LDGs before ACQBULK).
  if constexpr (DoNorm) {
    if ((tid & 7) == 0) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + tid * 8));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t prev_seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(prev_seq) : "l"(state + 0));
  const uint64_t seq = prev_seq + 1ULL;

  // Phase 1: stream `f_ptr` (BF16 or F32->BF16) into local multicast-bound `uc_buf`.
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  if constexpr (HasRoutes) {
    (void)f_is_f32;
    (void)stride;
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    for (int64_t tok = bid; tok < rows; tok += gridDim.x) {
      u4[tok * kRowU4 + tid] =
          ld_f32x8_as_bf16_u4_rc<true, kMaxRoutes>(f32, routes_ptr, top, tok, tid);
    }
  } else if (f_is_f32) {
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    int64_t tok = bid;
    for (; tok + gridDim.x < rows; tok += 2 * static_cast<int64_t>(gridDim.x)) {
      const uint4 x0 = ld_f32x8_as_bf16_u4_rc<false, 1>(f32, nullptr, 0, tok, tid);
      const uint4 x1 = ld_f32x8_as_bf16_u4_rc<false, 1>(f32, nullptr, 0, tok + gridDim.x, tid);
      u4[tok * kRowU4 + tid] = x0;
      u4[(tok + gridDim.x) * kRowU4 + tid] = x1;
    }
    if (tok < rows) {
      u4[tok * kRowU4 + tid] = ld_f32x8_as_bf16_u4_rc<false, 1>(f32, nullptr, 0, tok, tid);
    }
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int64_t n_u8 = n_u4 >> 1;
    if (((reinterpret_cast<uintptr_t>(f_ptr) | reinterpret_cast<uintptr_t>(uc_buf)) & 31u) == 0u &&
        (n_u4 & 1LL) == 0LL) {
      int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
      const uint8_t* f_b = reinterpret_cast<const uint8_t*>(f_ptr);
      uint8_t* u_b = reinterpret_cast<uint8_t*>(uc_buf);
      for (; v + stride < n_u8; v += 2 * stride) {
        uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
        asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3)
                     : "l"(f_b + v * 32)
                     : "memory");
        asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(b0), "=l"(b1), "=l"(b2), "=l"(b3)
                     : "l"(f_b + (v + stride) * 32)
                     : "memory");
        asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(u_b + v * 32), "l"(a0), "l"(a1), "l"(a2), "l"(a3)
                     : "memory");
        asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(u_b + (v + stride) * 32), "l"(b0), "l"(b1), "l"(b2), "l"(b3)
                     : "memory");
      }
      if (v < n_u8) {
        uint64_t a0, a1, a2, a3;
        asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(a0), "=l"(a1), "=l"(a2), "=l"(a3)
                     : "l"(f_b + v * 32)
                     : "memory");
        asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(u_b + v * 32), "l"(a0), "l"(a1), "l"(a2), "l"(a3)
                     : "memory");
      }
    } else
#endif
    {
      int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
      const uint4* f_u4 = reinterpret_cast<const uint4*>(f_ptr);
      for (; v + stride < n_u4; v += 2 * stride) {
        const uint4 x0 = ld_global_cs_u4(f_u4 + v);
        const uint4 x1 = ld_global_cs_u4(f_u4 + v + stride);
        u4[v] = x0;
        u4[v + stride] = x1;
      }
      if (v < n_u4) {
        u4[v] = ld_global_cs_u4(f_u4 + v);
      }
    }
  }

  // Phase 2: Barrier 1 — all ranks finished populating `uc_buf`; advance `state[0] = seq`.
  gpu_mc_barrier_leader(
      bid == 0,
      state + 2,
      state + 1,
      mc_flag,
      uc_flag,
      state + 0,
      seq,
      arrive_inc,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(NRanks));

  // Phase 3: Reduce-scatter + broadcast on this rank's disjoint 1/NRanks slice (`1.25x` NVLink),
  // partitioned in warp-aligned contiguous slices across all `gridDim.x` CTAs with 4-way unrolled
  // NVSwitch `multimem.ld_reduce` + `multimem.st` (~6.2 MB in flight across 152 SMs).
  const int64_t r_base = (rank * n_u4) / NRanks;
  const int64_t r_end = ((rank + 1) * n_u4) / NRanks;
  const int64_t r_len = r_end - r_base;
  const int64_t cta_u4 = (((r_len + static_cast<int64_t>(gridDim.x) - 1) /
                           static_cast<int64_t>(gridDim.x)) +
                          31) &
                         ~31LL;
  const int64_t c_begin = r_base + static_cast<int64_t>(bid) * cta_u4;
  if (c_begin < r_end) {
    const int64_t c_end = (c_begin + cta_u4 < r_end) ? (c_begin + cta_u4) : r_end;
    uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
    int64_t v = c_begin + tid;
    for (; v + 3 * kThreads < c_end; v += 4 * kThreads) {
      uint32_t* p0 = m + v * 4;
      uint32_t* p1 = m + (v + kThreads) * 4;
      uint32_t* p2 = m + (v + 2 * kThreads) * 4;
      uint32_t* p3 = m + (v + 3 * kThreads) * 4;
      uint32_t a0, b0, c0, d0, a1, b1, c1, d1, a2, b2, c2, d2, a3, b3, c3, d3;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(p0));
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                   : "l"(p1));
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a2), "=r"(b2), "=r"(c2), "=r"(d2)
                   : "l"(p2));
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a3), "=r"(b3), "=r"(c3), "=r"(d3)
                   : "l"(p3));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0)
                   : "memory");
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1)
                   : "memory");
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p2), "r"(a2), "r"(b2), "r"(c2), "r"(d2)
                   : "memory");
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p3), "r"(a3), "r"(b3), "r"(c3), "r"(d3)
                   : "memory");
    }
    for (; v < c_end; v += kThreads) {
      uint32_t* p0 = m + v * 4;
      uint32_t a0, b0, c0, d0;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(p0));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0)
                   : "memory");
    }
  }

  // Phase 4a: Barrier 2 arrive — emit NVSwitch barrier packet immediately after Phase 3 `multimem.st`.
  gpu_mc_barrier_direct_arrive(
      state + 2,
      mc_flag,
      nullptr,
      0ULL,
      arrive_inc,
      (seq * 2ULL) * static_cast<uint64_t>(arrival_stride));

  // Overlap local HBM reads (`residual_ptr` row `bid`, `gamma_ptr`, and `weights_ptr` row `bid`)
  // with Barrier 2's NVSwitch RTT while `tid == 0` polls `uc_flag`. Using `warp == 1` for `s_w`
  // keeps Warp 0 (`tid == 0`) off the `weights_ptr -> STS` dependency before entering the wait.
  __shared__ float s_w[2][24];
  __shared__ float s_sq[2][20];
  const int c8 = tid * 8;
  if (warp == 1 && lane < 24) {
    s_w[0][lane] = ld_global_f32(weights_ptr + static_cast<int64_t>(bid) * 24 + lane);
  }
  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cs_u4(residual_ptr + (static_cast<int64_t>(bid) * 4 + s) * 5120 + c8);
  }
  uint4 rg_pre = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (DoNorm) {
    rg_pre = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
  }

  // Phase 4b: Barrier 2 wait — 1-leader `.sys` poll + GPU-local wake-up + single exit
  // `ld.acquire.sys` + `__syncthreads()`, publishing both peer `uc_buf` slices and `s_w[0]`.
  gpu_mc_barrier_leader_wait(
      bid == 0, state + 1, uc_flag, (seq * 2ULL) * static_cast<uint64_t>(NRanks));

  // Phase 5: Persistent fused `hc_post + hc_reduce + rms_norm + MXFP8 quant` directly from `uc_buf`
  // (1 `uint4` = 8 BF16 channels per thread, 20 warps/CTA, 0 spills, streaming `h_out` stores).
  int buf = 0;
  for (int64_t tok = bid; tok < rows; tok += gridDim.x) {
    const uint4 rf = ld_global_u4(u4 + tok * kRowU4 + tid);

    if (tok > bid) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
      }
    }

    const int next_buf = buf ^ 1;
    const int64_t next_tok = tok + gridDim.x;
    if (next_tok < rows) {
      if ((tid & 7) == 0) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(u4 + next_tok * kRowU4 + tid));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          asm volatile("prefetch.global.L2 [%0];"
                       :
                       : "l"(residual_ptr + (next_tok * 4 + s) * 5120 + c8));
        }
      }
      if (warp == 1 && lane < 24) {
        s_w[next_buf][lane] = ld_global_f32(weights_ptr + next_tok * 24 + lane);
      }
    }

    uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    dsv41_hc_post_reduce_u4<WriteHOut, DoNorm>(
        rf, rh, s_w[buf], h_out_ptr, tok, c8, x_acc_u4, sq);

    if constexpr (DoNorm) {
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
      }
      if (lane == 0) s_sq[buf][warp] = sq;
      __syncthreads();
      if (next_tok >= rows) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }

      float sv = (lane < 20) ? s_sq[buf][lane] : 0.0f;
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
      }
      const float rstd = rsqrtf(__shfl_sync(0xFFFFFFFFu, sv, 0) * (1.0f / 5120.0f) + eps);

      const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&x_acc_u4);
      __nv_bfloat162 x2[4];
      float amax = 1e-4f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 fg = __bfloat1622float2(bg[j]);
        float2 fx = __bfloat1622float2(bx[j]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
        x2[j] = b2;
        if constexpr (DoQuant) {
          float2 fy = __bfloat1622float2(b2);
          amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
        }
      }
      const uint4 x2_u4 = *reinterpret_cast<const uint4*>(x2);
      if (!DoQuant || x_out_ptr != nullptr) {
        *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) = x2_u4;
      }

      if constexpr (DoQuant) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

        uint16_t packed[4];
        const __nv_bfloat162* by = reinterpret_cast<const __nv_bfloat162*>(&x2_u4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 fy = __bfloat1622float2(by[j]);
          packed[j] = dsv41_pack_e4m3x2(fy.x * inv_scale, fy.y * inv_scale);
        }
        *reinterpret_cast<uint2*>(codes_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint2*>(packed);
        if ((tid & 3) == 0) {
          const int c = tid >> 2;
          if (swizzle_scales) {
            scales_ptr[dsv41_sf_swizzle_idx_5120(tok, c)] = exp_code;
          } else {
            scales_ptr[tok * 160 + c] = exp_code;
          }
        }
      }
    } else if (next_tok < rows) {
      __syncthreads();
    }
    buf = next_buf;
  }

  if constexpr (DoQuant) {
    if (swizzle_scales && (tid & 3) == 0) {
      const int c = tid >> 2;
      const int64_t m_pad = (rows + 127LL) & ~127LL;
      for (int64_t pr = rows + static_cast<int64_t>(bid); pr < m_pad;
           pr += static_cast<int64_t>(gridDim.x)) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(pr, c)] = static_cast<uint8_t>(127u);
      }
    }
  }

  if constexpr (!DoNorm) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
template <int NRanks>
__global__ void __launch_bounds__(256, 4) dsv41_ar_lamport_bf16(
    __nv_bfloat16* __restrict__ x_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t n_u4,
    int32_t arrival_stride) {
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kBtInBytes / NRanks) >> 4;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;


  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  uint4* x4 = reinterpret_cast<uint4*>(x_ptr);
  uint4* mc_my = mc_slot + rank * kLaneU4;
  for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < n_u4; v += stride) {
    uint4 s = scrub_neg_zero_u4(ld_global_u4(x4 + v));
    uint4* dst = mc_my + v;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(s.x), "r"(s.y), "r"(s.z), "r"(s.w)
                 : "memory");
  }

  // Poll and self-clean ONLY peer lanes in `[0, 4 MiB)` (reading local `x4[v]` directly; own lane
  // is write-only across every `[0, 4 MiB)` op and never aliases BT Stage-2 `[4 MiB, 8 MiB)`).
  for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < n_u4; v += stride) {
    const uint4 x_self = scrub_neg_zero_u4(ld_global_u4(x4 + v));
    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + v;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_neg_zero_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    x4[v] = reduce_canonical_bf16x8_to_u4<NRanks>(x_self, peers, static_cast<int>(rank));
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(poll_p[i]), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                   : "memory");
    }
  }

  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    uint64_t arrive_prev = 0ULL;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
    if (((arrive_prev + arrive_inc) & static_cast<uint64_t>(arrival_stride - 1)) == 0ULL) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(0ULL)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

template <int NRanks>
__global__ void __launch_bounds__(256, 4) dsv41_lamport_reduce_argmax(
    const int32_t* __restrict__ local_best_ptr,
    uint32_t* __restrict__ out_tok_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t vocab,
    int32_t arrival_stride) {
  constexpr int64_t kSlotBytes = kArgmaxSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;


  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = static_cast<int>((seq + 2ULL) % 3ULL);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
  uint4* uc_clear = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

  uint4* mc_my = mc_slot + rank * kLaneU4;
  for (int64_t r = static_cast<int64_t>(bid) * 256 + tid; r < rows; r += stride) {
    const uint2 pair = ld_global_u2(local_best_ptr + r * 2);
    uint32_t vb = pair.x;
    uint32_t idx = pair.y;
    if (vb == kNegZero2) vb = 0x80000000u;
    if (idx == kNegZero2) idx = 0xFFFFFFFFu;
    uint4* dst = mc_my + r;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(vb), "r"(idx), "r"(0u), "r"(0u)
                 : "memory");
  }

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  uint64_t clear_n_u4_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_u4_raw)
               : "l"(lstate + 5 + clear_slot));
  const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
  if (clear_n_u4 > 0) {
    uint4* clear_base[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      clear_base[i] = uc_clear + static_cast<int64_t>(peer_ranks[i]) * kLaneU4;
    }
    for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < clear_n_u4; v += stride) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        uint4* p = clear_base[i] + v;
        asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                     : "memory");
      }
    }
  }

  for (int64_t r = static_cast<int64_t>(bid) * 256 + tid; r < rows; r += stride) {
    const uint2 pair = ld_global_u2(local_best_ptr + r * 2);
    uint32_t self_vb = pair.x;
    uint32_t self_i = pair.y;
    if (self_vb == kNegZero2) self_vb = 0x80000000u;
    if (self_i == kNegZero2) self_i = 0xFFFFFFFFu;
    const float self_v = __uint_as_float(self_vb);

    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + r;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_sentinel_word_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_sentinel_word_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }

    float best_v = -__int_as_float(0x7F800000);
    uint32_t best_i = 0xFFFFFFFFu;
    if (self_i < vocab_u32 && !isnan(self_v)) {
      best_v = self_v;
      best_i = self_i;
    }
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      const float pv = __uint_as_float(peers[i].x);
      const uint32_t pi = peers[i].y;
      if (pi < vocab_u32 && !isnan(pv) &&
          (best_i == 0xFFFFFFFFu || pv > best_v || (pv == best_v && pi < best_i))) {
        best_v = pv;
        best_i = pi;
      }
    }
    out_tok_ptr[r] = (best_i < vocab_u32) ? best_i : 0u;
  }

  __syncthreads();
  if (tid == 0) {
    uint64_t arrive_prev = 0ULL;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
    if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(rows))
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  }
  // Omit `griddepcontrol.launch_dependents` (matching `all_reduce_argmax.cu:461,680`): downstream
  // `IndexSelect` / Triton `dspark_pack_proposal` read `out_tok_ptr` without a PDL wait.
}

// Zero-barrier 3-ring NVSwitch Multimem Lamport `AllGather` for `I32` index tensors (`op = 5`,
// sharing the 3 x 8 MiB data ring and its state words):
//   - Reuses the existing `kNegZero2 = 0x80008000u` (`-2,147,450,880` as signed I32) sentinel,
//     which is impossible for any valid top-k index (`>= -1`), so it needs no memory or state
//     beyond the data ring's.
//   - Writes this rank's shard directly into `out_ptr + rank * shard_i32` (zero own-lane poll,
//     interleaving with the data ring's other users, `dsv41_ar_hc_lamport_1k`, the
//     peer-unicast two-shot and `dsv41_ar_lamport_bf16`) and emits `griddepcontrol.launch_dependents` for unbroken PDL.
template <int NRanks>
__global__ void __launch_bounds__(256, 2) dsv41_lamport_allgather_i32(
    const int32_t* __restrict__ local_ptr,
    int32_t* __restrict__ out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t n_u4,
    int32_t arrival_stride) {
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kBtInBytes / NRanks) >> 4;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;


  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kSlotBytes);

  int peer_ranks[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    peer_ranks[i] = (static_cast<int>(rank) + 1 + i) & (NRanks - 1);
  }

  const uint4* in4 = reinterpret_cast<const uint4*>(local_ptr);
  uint4* out4 = reinterpret_cast<uint4*>(out_ptr);
  uint4* mc_my = mc_slot + rank * kLaneU4;
  uint4* out_my = out4 + rank * n_u4;
  for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < n_u4; v += stride) {
    uint4 x = ld_global_u4(in4 + v);
    if (x.x == kNegZero2) x.x = 0xFFFFFFFFu;
    if (x.y == kNegZero2) x.y = 0xFFFFFFFFu;
    if (x.z == kNegZero2) x.z = 0xFFFFFFFFu;
    if (x.w == kNegZero2) x.w = 0xFFFFFFFFu;
    uint4* dst = mc_my + v;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w)
                 : "memory");
    out_my[v] = x;
  }

  // Poll and self-clean ONLY peer lanes in `[0, 4 MiB)` (zero NVSwitch self-loopback wait,
  // 25% less polling/cleaning, 100% disjoint from BT Stage-2 `[4 MiB, 8 MiB)`).
  for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < n_u4; v += stride) {
    uint4* poll_p[NRanks - 1];
    uint4 peers[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + v;
      uint32_t a, b, c, d;
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(poll_p[i]));
      peers[i] = make_uint4(a, b, c, d);
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if (has_sentinel_word_u4(peers[i])) pending |= (1u << i);
    }
    while (pending != 0u) {
      asm volatile("nanosleep.u32 64;" ::: "memory");
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          uint32_t a, b, c, d;
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                       : "l"(poll_p[i]));
          peers[i] = make_uint4(a, b, c, d);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_sentinel_word_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      out4[static_cast<int64_t>(peer_ranks[i]) * n_u4 + v] = peers[i];
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(poll_p[i]), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                   : "memory");
    }
  }

  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    uint64_t arrive_prev = 0ULL;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
    if (((arrive_prev + arrive_inc) & static_cast<uint64_t>(arrival_stride - 1)) == 0ULL) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(0ULL)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

template <typename KernelFn, typename... Args>
cudaError_t launch_pdl(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, fn, args...);
}

template <int ClusterY, typename KernelFn, typename... Args>
cudaError_t launch_pdl_cluster(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 1;
  attrs[1].val.clusterDim.y = static_cast<unsigned>(ClusterY);
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  return cudaLaunchKernelEx(&cfg, fn, args...);
}

// What the dispatch over the call's kernel instances does with the instances it selects: the plan
// entry's host work alone (`ensure_kernel_attrs`), or that work and the launches.
enum class Use { kPlan, kLaunch };

template <Use U, int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant, bool HasRoutes>
cudaError_t dispatch_hc_mode(
    const hlse_dsv41_lamport_call* call,
    int sms,
    int32_t flags,
    cudaStream_t stream) {
  const void* f = call->f;
  // An MoE's routed rows, summed into FP32 `f` at its load (`ld_f32x8_as_bf16_u4_rc`); none for a
  // plain input (`launch_impl` admits `top` in `0..=kMaxRoutes`).
  const auto* routes = static_cast<const float*>(call->routes);
  const auto top = static_cast<int32_t>(call->top);
  const auto* res = static_cast<const __nv_bfloat16*>(call->residual);
  const auto* w = static_cast<const float*>(call->weights);
  const auto* g = static_cast<const __nv_bfloat16*>(call->gamma);
  auto* ho = static_cast<__nv_bfloat16*>(call->h_out);
  auto* xo = static_cast<__nv_bfloat16*>(call->x_out);
  auto* co = static_cast<uint8_t*>(call->codes);
  auto* so = static_cast<uint8_t*>(call->scales);

  void* uc_base = static_cast<char*>(call->unicast) + kDataLamportOffset;
  void* mc_base = static_cast<char*>(call->multicast) + kDataLamportOffset;
  auto* lstate =
      reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kDataLocalOffset);
  const unsigned rows_u = static_cast<unsigned>(call->rows_or_count);

  // 1) Small/mid decode (`rows <= 76`, BS=1..16): 1-kernel PDL zero-barrier 1-shot LL with
  //    multi-CTA Cluster `(1, ClusterY, 1)` `hop_mbar` async-DSMEM RMSNorm, early PDL trigger, and
  //    `MaxShared` carveout (peer-only lanes, 0 self-loopback wait):
  //      - `rows <= 14` (`rows * 10 <= sms`, BS=1..3): `ClusterY=10` (`64` thr, non-portable cluster;
  //        falls through to `ClusterY=5` if hardware rejects non-portable cluster size).
  //      - `rows <= 30` (`rows * 5 <= sms`, BS=4 + BS=8 draft 24): `ClusterY=5` (`128` thr).
  //      - `rows = 31..38` (`rows * 4 <= sms`, BS=8 verify 32 -> `128` CTAs): `ClusterY=4` (`160` thr).
  //      - `rows = 39..76` (`rows * 2 <= sms`, BS=16 draft 48 / verify 64): `ClusterY=2` (`320` thr).
  //    All four tiers support `kFlagSkipPublish` (`wo_b` `op=6` pre-published `lstate[8]`, `!HasRoutes`).
  constexpr int64_t kLlMaxRows = (kBtInBytes / NRanks) / (5120LL * 2LL);
  const bool skip_publish = (flags & static_cast<int32_t>(kFlagSkipPublish)) != 0;

  // 0) The MoE post at `rows <= 8` (one decode request is 4 rows) runs as two kernels:
  //    `dsv41_lamport_routed_publish` (`rows * 10` CTAs of 128 threads) sums the routed
  //    rows and publishes, then the collecting consumer (`(rows, 5)` clusters of 128 threads)
  //    reduces, posts, normalizes and quantizes. The consumer launches while the finalize runs,
  //    so its cluster setup and residual loads overlap it; every value matches the one-kernel
  //    form bit for bit.
  if constexpr (DoNorm && HasRoutes) {
    if (!skip_publish && call->rows_or_count <= 8LL && call->rows_or_count <= kLlMaxRows &&
        call->rows_or_count * 10LL <= static_cast<int64_t>(sms)) {
      constexpr auto publish = &dsv41_lamport_routed_publish<NRanks>;
      ensure_kernel_attrs<publish>(false);
      const cudaError_t st = (U == Use::kPlan) ? cudaSuccess : launch_pdl(
          publish, dim3(rows_u * 10u, 1u, 1u), dim3(128u, 1u, 1u), stream,
          static_cast<const float*>(f), routes, top, uc_base, mc_base, lstate, call->rank);
      if (st != cudaSuccess) {
        return st;
      }
      constexpr auto consume =
          &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, false, 5, true>;
      ensure_kernel_attrs<consume>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl_cluster<5>(
          consume, dim3(rows_u, 5u, 1u), dim3(128u, 1u, 1u), stream,
          f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
          call->rows_or_count, call->eps, flags);
    }
  }

  if (call->rows_or_count <= kLlMaxRows &&
      call->rows_or_count * 10LL <= static_cast<int64_t>(sms) &&
      call->rows_or_count * 10LL <= static_cast<int64_t>(kArrivalStride)) {
    if constexpr (DoNorm) {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn =
              &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, false, 10, false>;
          if (ensure_kernel_attrs<fn>(true)) {
            if (U == Use::kPlan) return cudaSuccess;
            return launch_pdl_cluster<10>(
                fn, dim3(rows_u, 10u, 1u), dim3(64u, 1u, 1u), stream,
                f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
                call->rows_or_count, call->eps, flags);
          }
        }
      } else {
        constexpr auto fn =
            &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, true, 10, HasRoutes>;
        if (ensure_kernel_attrs<fn>(true)) {
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl_cluster<10>(
              fn, dim3(rows_u, 10u, 1u), dim3(64u, 1u, 1u), stream,
              f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
              call->rows_or_count, call->eps, flags);
        }
      }
    }
  }
  if (call->rows_or_count <= kLlMaxRows &&
      call->rows_or_count * 5LL <= static_cast<int64_t>(sms) &&
      call->rows_or_count * 5LL <= static_cast<int64_t>(kArrivalStride)) {
    if constexpr (DoNorm) {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn =
              &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, false, 5, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl_cluster<5>(
              fn, dim3(rows_u, 5u, 1u), dim3(128u, 1u, 1u), stream,
              f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
              call->rows_or_count, call->eps, flags);
        }
      }
      constexpr auto fn =
          &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, true, 5, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl_cluster<5>(
          fn, dim3(rows_u, 5u, 1u), dim3(128u, 1u, 1u), stream,
          f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
          call->rows_or_count, call->eps, flags);
    } else {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 128, false, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl(
              fn, dim3(rows_u, 5u, 1u), dim3(128u, 1u, 1u), stream,
              f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
        }
      }
      constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 128, true, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn, dim3(rows_u, 5u, 1u), dim3(128u, 1u, 1u), stream,
          f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
    }
  }
  if (call->rows_or_count <= kLlMaxRows &&
      call->rows_or_count * 4LL <= static_cast<int64_t>(sms) &&
      call->rows_or_count * 4LL <= static_cast<int64_t>(kArrivalStride)) {
    if constexpr (DoNorm) {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn =
              &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, false, 4, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl_cluster<4>(
              fn, dim3(rows_u, 4u, 1u), dim3(160u, 1u, 1u), stream,
              f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
              call->rows_or_count, call->eps, flags);
        }
      }
      constexpr auto fn =
          &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, true, 4, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl_cluster<4>(
          fn, dim3(rows_u, 4u, 1u), dim3(160u, 1u, 1u), stream,
          f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
          call->rows_or_count, call->eps, flags);
    } else {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 160, false, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl(
              fn, dim3(rows_u, 4u, 1u), dim3(160u, 1u, 1u), stream,
              f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
        }
      }
      constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 160, true, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn, dim3(rows_u, 4u, 1u), dim3(160u, 1u, 1u), stream,
          f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
    }
  }

  if (call->rows_or_count <= kLlMaxRows &&
      call->rows_or_count * 2LL <= static_cast<int64_t>(sms) &&
      call->rows_or_count * 2LL <= static_cast<int64_t>(kArrivalStride)) {
    if constexpr (DoNorm) {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn =
              &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, false, 2, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl_cluster<2>(
              fn, dim3(rows_u, 2u, 1u), dim3(320u, 1u, 1u), stream,
              f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
              call->rows_or_count, call->eps, flags);
        }
      }
      constexpr auto fn =
          &dsv41_lamport_mhc_consumer<NRanks, WriteHOut, DoQuant, false, true, 2, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl_cluster<2>(
          fn, dim3(rows_u, 2u, 1u), dim3(320u, 1u, 1u), stream,
          f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
          call->rows_or_count, call->eps, flags);
    } else {
      if (skip_publish) {
        if constexpr (HasRoutes) {
          return cudaErrorInvalidValue;
        } else {
          constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 320, false, false>;
          ensure_kernel_attrs<fn>(false);
          if (U == Use::kPlan) return cudaSuccess;
          return launch_pdl(
              fn, dim3(rows_u, 2u, 1u), dim3(320u, 1u, 1u), stream,
              f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
        }
      }
      constexpr auto fn = &dsv41_lamport_mhc_consumer_nonorm<NRanks, false, 320, true, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn, dim3(rows_u, 2u, 1u), dim3(320u, 1u, 1u), stream,
          f, routes, top, res, w, ho, uc_base, mc_base, lstate, call->rank, flags);
    }
  }
  if (skip_publish) {
    return cudaErrorInvalidValue;
  }

  // 2a) Single-kernel 1-wave fused 256-bit Peer-Unicast BT 2-Shot (`NRanks <= 4`, `rows <= 2 * sms`,
  //     co-resident at 2 CTAs/SM <= 96 regs):
  //       - Plain BF16/F32 (`!HasRoutes`): runs across all rows up to `min(kBtMaxRows, 2 * sms)`.
  //       - MoE routed (`HasRoutes`): runs once `rows > sms`, entering the 2-CTAs/SM co-resident
  //         regime so fused CTAs saturate every SM instead of leaving `1 - 1/NRanks` of SMs idle
  //         behind the routed gather; at `rows <= sms`, 1-shot LL (`<= min(kLlMaxRows, sms)`) or
  //         width-split Stage-1 (`dsv41_bt_pub_reduce`) wins in a single SM wave.
  if constexpr (NRanks <= 4 && DoNorm) {
    const bool use_bt_fused = HasRoutes ? (call->rows_or_count > static_cast<int64_t>(sms)) : true;
    if (use_bt_fused && call->peers != nullptr && call->rows_or_count <= kBtMaxRows &&
        call->rows_or_count <= static_cast<int64_t>(2 * sms)) {
      constexpr auto fn = &dsv41_bt_fused_320<NRanks, WriteHOut, DoQuant, HasRoutes>;
      ensure_kernel_attrs<fn>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn,
          dim3(rows_u, 1u, 1u),
          dim3(320u, 1u, 1u),
          stream,
          f, routes, top, res, w, g, ho, xo, co, so, call->peers, uc_base, mc_base, lstate,
          call->region_bytes, call->rank, call->rows_or_count, call->eps, flags);
    }
  }

  // 2b) Mid-size decode (`rows = 77..102`, e.g. BS=32 draft 96 `HasRoutes` or `peers == nullptr`):
  //     single-kernel 1-shot LL (`640` thr, 1 NVLink hop, 0 Stage-2 launch overhead).
  if (call->rows_or_count <= kLlMaxRows &&
      call->rows_or_count <= std::min<int>(kArrivalStride, sms)) {
    constexpr auto fn = &dsv41_ar_hc_lamport_1k<NRanks, WriteHOut, DoNorm, DoQuant, HasRoutes>;
    ensure_kernel_attrs<fn>(false);
    if (U == Use::kPlan) return cudaSuccess;
    return launch_pdl(
        fn,
        dim3(rows_u, 1u, 1u),
        dim3(640u, 1u, 1u),
        stream,
        f, routes, top, res, w, g, ho, xo, co, so, uc_base, mc_base, lstate, call->rank,
        call->rows_or_count, call->eps, flags);
  }

  // 3) Large decode (`rows > kLlMaxRows` with `HasRoutes && rows <= sms`, `rows > 2 * sms`,
  //    `NRanks == 8`, or `!DoNorm`): 2-kernel PDL-overlapped zero-barrier NVLink Peer-Unicast
  //    BT 2-Shot with `MaxShared` carveout parity on both launches.
  const int64_t owned_rows_i64 = (call->rows_or_count + NRanks - 1LL) / NRanks;
  if (call->peers != nullptr && call->rows_or_count <= kBtMaxRows &&
      owned_rows_i64 <= static_cast<int64_t>(sms)) {
    cudaError_t st = cudaSuccess;
    const unsigned owned_rows = static_cast<unsigned>(owned_rows_i64);
    if (owned_rows_i64 * 5LL <= static_cast<int64_t>(sms)) {
      constexpr auto fn_pub = &dsv41_bt_pub_reduce<NRanks, 128, HasRoutes>;
      ensure_kernel_attrs<fn_pub>(false);
      st = (U == Use::kPlan) ? cudaSuccess : launch_pdl(
          fn_pub,
          dim3(owned_rows, 5u, 1u),
          dim3(128u, 1u, 1u),
          stream,
          f, routes, top, call->peers, uc_base, mc_base, lstate, call->region_bytes,
          call->rank, call->rows_or_count, flags);
    } else if (owned_rows_i64 * 4LL <= static_cast<int64_t>(sms)) {
      constexpr auto fn_pub = &dsv41_bt_pub_reduce<NRanks, 160, HasRoutes>;
      ensure_kernel_attrs<fn_pub>(false);
      st = (U == Use::kPlan) ? cudaSuccess : launch_pdl(
          fn_pub,
          dim3(owned_rows, 4u, 1u),
          dim3(160u, 1u, 1u),
          stream,
          f, routes, top, call->peers, uc_base, mc_base, lstate, call->region_bytes,
          call->rank, call->rows_or_count, flags);
    } else if (owned_rows_i64 * 2LL <= static_cast<int64_t>(sms)) {
      constexpr auto fn_pub = &dsv41_bt_pub_reduce<NRanks, 320, HasRoutes>;
      ensure_kernel_attrs<fn_pub>(false);
      st = (U == Use::kPlan) ? cudaSuccess : launch_pdl(
          fn_pub,
          dim3(owned_rows, 2u, 1u),
          dim3(320u, 1u, 1u),
          stream,
          f, routes, top, call->peers, uc_base, mc_base, lstate, call->region_bytes,
          call->rank, call->rows_or_count, flags);
    } else {
      constexpr auto fn_pub = &dsv41_bt_pub_reduce<NRanks, 640, HasRoutes>;
      ensure_kernel_attrs<fn_pub>(false);
      st = (U == Use::kPlan) ? cudaSuccess : launch_pdl(
          fn_pub,
          dim3(owned_rows, 1u, 1u),
          dim3(640u, 1u, 1u),
          stream,
          f, routes, top, call->peers, uc_base, mc_base, lstate, call->region_bytes,
          call->rank, call->rows_or_count, flags);
    }
    if (st != cudaSuccess) return st;
    if constexpr (DoNorm) {
      constexpr auto fn_con = &dsv41_bt_consumer_320<NRanks, WriteHOut, DoQuant>;
      ensure_kernel_attrs<fn_con>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn_con,
          dim3(rows_u, 1u, 1u),
          dim3(320u, 1u, 1u),
          stream,
          res, w, g, ho, xo, co, so, uc_base, lstate, call->rank, call->rows_or_count, call->eps,
          flags);
    } else {
      constexpr auto fn_con = &dsv41_bt_consumer_320_nonorm<NRanks>;
      ensure_kernel_attrs<fn_con>(false);
      if (U == Use::kPlan) return cudaSuccess;
      return launch_pdl(
          fn_con,
          dim3(rows_u, 1u, 1u),
          dim3(320u, 1u, 1u),
          stream,
          res, w, ho, uc_base, lstate, call->rank);
    }
  }

  // Prefill (`rows > 408`, e.g. 512 / 2048 / 4096+): the two-shot buffer, automatically chunked
  // on 128-row swizzle-tile boundaries whenever `rows` exceeds the 24 MiB two-shot window so
  // large prefills stay on fused NVSwitch `multimem.ld_reduce` + `multimem.st` instead of falling
  // back to unfused NCCL `all_reduce` + standalone `hc_post_reduce_norm_quant`.
  void* uc_ts = static_cast<char*>(call->two_shot_unicast) + kTwoShotOffset;
  void* mc_ts = static_cast<char*>(call->two_shot_multicast) + kTwoShotOffset;

  constexpr auto fn_ts = &dsv41_ar_hc_twoshot<NRanks, WriteHOut, DoNorm, DoQuant, HasRoutes>;
  ensure_kernel_attrs<fn_ts>(false);
  int dev = 0;
  (void)hlse_device::current_device(&dev);
  const int active_per_sm = max_active_ctas_per_sm<fn_ts, 640>(dev);
  const int max_ts_grid = std::min<int>(kTwoShotMaxCtas, active_per_sm * sms);
  if (U == Use::kPlan) return cudaSuccess;
  auto* mc_flag = reinterpret_cast<uint64_t*>(
      static_cast<char*>(call->two_shot_multicast) + kTwoShotFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(
      static_cast<char*>(call->two_shot_unicast) + kTwoShotFlagOffset);
  auto* state = reinterpret_cast<uint64_t*>(
      static_cast<char*>(call->two_shot_local) + kTwoShotLocalOffset);

  constexpr int64_t kRowElems = 5120LL;
  constexpr int64_t kTwoShotMaxRows = kTwoShotBytes / (kRowElems * 2LL);
  constexpr int64_t kSwizzleRowAlign = 128LL;
  constexpr int64_t kTwoShotChunkMaxRows = kTwoShotMaxRows & ~(kSwizzleRowAlign - 1LL);
  static_assert(kTwoShotChunkMaxRows >= kSwizzleRowAlign &&
                    kTwoShotChunkMaxRows * kRowElems * 2LL <= kTwoShotBytes,
                "two-shot chunk capacity must fit the two-shot window on 128-row boundaries");

  const int64_t total_rows = call->rows_or_count;
  int64_t chunk_cap = total_rows;
  if (total_rows > kTwoShotMaxRows) {
    const int64_t n_chunks = (total_rows + kTwoShotChunkMaxRows - 1LL) / kTwoShotChunkMaxRows;
    chunk_cap = (((total_rows + n_chunks - 1LL) / n_chunks) + (kSwizzleRowAlign - 1LL)) &
                ~(kSwizzleRowAlign - 1LL);
  }
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  for (int64_t row_off = 0; row_off < total_rows; row_off += chunk_cap) {
    const int64_t cur_rows = std::min<int64_t>(chunk_cap, total_rows - row_off);
    const int grid = static_cast<int>(
        std::min<int64_t>(cur_rows, static_cast<int64_t>(max_ts_grid)));
    const void* f_chunk =
        f_is_f32 ? static_cast<const void*>(static_cast<const float*>(f) + row_off * kRowElems)
                 : static_cast<const void*>(static_cast<const __nv_bfloat16*>(f) +
                                            row_off * kRowElems);
    const float* routes_chunk =
        HasRoutes ? (routes + row_off * static_cast<int64_t>(top) * kRowElems) : nullptr;
    const __nv_bfloat16* res_chunk = res + row_off * 4LL * kRowElems;
    const float* w_chunk = w + row_off * 24LL;
    __nv_bfloat16* ho_chunk = WriteHOut ? (ho + row_off * 4LL * kRowElems) : nullptr;
    __nv_bfloat16* xo_chunk = (xo != nullptr) ? (xo + row_off * kRowElems) : nullptr;
    uint8_t* co_chunk = DoQuant ? (co + row_off * kRowElems) : nullptr;
    // `row_off` is always a multiple of `kSwizzleRowAlign = 128`, so both row-major `[rows, 160]`
    // and 128x4 swizzled `[ceil128(rows) * 160]` scales advance contiguously by `row_off * 160`.
    uint8_t* so_chunk = DoQuant ? (so + row_off * (kRowElems / 32LL)) : nullptr;

    const cudaError_t st = launch_pdl(
        fn_ts,
        dim3(static_cast<unsigned>(grid), 1, 1),
        dim3(640, 1, 1),
        stream,
        f_chunk, routes_chunk, top, res_chunk, w_chunk, g, ho_chunk, xo_chunk, co_chunk, so_chunk,
        uc_ts, mc_ts, mc_flag, uc_flag, state,
        call->rank, cur_rows, call->eps, kTwoShotArrivalStride, flags);
    if (st != cudaSuccess) return st;
  }
  return cudaSuccess;
}

template <Use U, bool WriteHOut, bool DoNorm, bool DoQuant>
cudaError_t dispatch_hc_ranks(
    const hlse_dsv41_lamport_call* call,
    int sms,
    int32_t flags,
    cudaStream_t stream) {
  if (call->routes != nullptr) {
    if (call->ranks == 4) {
      return dispatch_hc_mode<U, 4, WriteHOut, DoNorm, DoQuant, true>(call, sms, flags, stream);
    }
    if (call->ranks == 2) {
      return dispatch_hc_mode<U, 2, WriteHOut, DoNorm, DoQuant, true>(call, sms, flags, stream);
    }
    return dispatch_hc_mode<U, 8, WriteHOut, DoNorm, DoQuant, true>(call, sms, flags, stream);
  }
  if (call->ranks == 4) {
    return dispatch_hc_mode<U, 4, WriteHOut, DoNorm, DoQuant, false>(call, sms, flags, stream);
  }
  if (call->ranks == 2) {
    return dispatch_hc_mode<U, 2, WriteHOut, DoNorm, DoQuant, false>(call, sms, flags, stream);
  }
  return dispatch_hc_mode<U, 8, WriteHOut, DoNorm, DoQuant, false>(call, sms, flags, stream);
}

template <int NRanks>
cudaError_t dispatch_ar_chunk(
    const hlse_dsv41_lamport_call* call,
    int64_t u4_off,
    int64_t chunk_u4,
    int max_grid,
    void* uc_base,
    void* mc_base,
    uint64_t* lstate,
    cudaStream_t stream) {
  auto* x = static_cast<__nv_bfloat16*>(call->h_out) + u4_off * 8;
  int grid = static_cast<int>((chunk_u4 + 255) / 256);
  if (grid < 1) grid = 1;
  if (grid > max_grid) grid = max_grid;
  return launch_pdl(
      dsv41_ar_lamport_bf16<NRanks>,
      dim3(static_cast<unsigned>(grid), 1, 1),
      dim3(256, 1, 1),
      stream,
      x, uc_base, mc_base, lstate,
      call->rank, chunk_u4, kArrivalStride);
}

template <int NRanks>
cudaError_t dispatch_argmax(
    const hlse_dsv41_lamport_call* call,
    int max_grid,
    void* uc_base,
    void* mc_base,
    uint64_t* lstate,
    cudaStream_t stream) {
  const auto* lb = static_cast<const int32_t*>(call->f);
  auto* out = static_cast<uint32_t*>(call->h_out);
  int grid = static_cast<int>((call->rows_or_count + 255) / 256);
  if (grid < 1) grid = 1;
  if (grid > max_grid) grid = max_grid;
  return launch_pdl(
      dsv41_lamport_reduce_argmax<NRanks>,
      dim3(static_cast<unsigned>(grid), 1, 1),
      dim3(256, 1, 1),
      stream,
      lb, out, uc_base, mc_base, lstate,
      call->rank, call->rows_or_count, call->vocab, kArrivalStride);
}

template <int NRanks>
cudaError_t dispatch_allgather_i32(
    const hlse_dsv41_lamport_call* call,
    int64_t n_u4,
    int sms,
    void* uc_base,
    void* mc_base,
    uint64_t* lstate,
    cudaStream_t stream) {
  const auto* local_in = static_cast<const int32_t*>(call->f);
  auto* out = static_cast<int32_t*>(call->h_out);
  const int max_grid = std::min<int>(kArrivalStride, sms);
  int grid = static_cast<int>((n_u4 + 255) / 256);
  if (grid < 1) grid = 1;
  if (grid > max_grid) grid = max_grid;
  return launch_pdl(
      dsv41_lamport_allgather_i32<NRanks>,
      dim3(static_cast<unsigned>(grid), 1, 1),
      dim3(256, 1, 1),
      stream,
      local_in, out, uc_base, mc_base, lstate,
      call->rank, n_u4, kArrivalStride);
}

// Checks the call and dispatches it to the kernel instances its op, ranks, rows and flags select,
// which `U` plans or launches. Only the fused HC ops (0, 3, 4) launch kernels with attributes of
// their own; a plan of any other op does its checks and the multiprocessor count alone.
template <Use U>
int32_t use_impl(hlse_dsv41_lamport_call* call, cudaStream_t stream) {
  call->error[0] = '\0';

  if (call->ranks != 2 && call->ranks != 4 && call->ranks != 8) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport supports ranks in {2, 4, 8}");
  }
  if (call->rank < 0 || call->rank >= call->ranks) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport invalid rank");
  }
  if (call->unicast == nullptr || call->multicast == nullptr || call->local == nullptr ||
      call->two_shot_unicast == nullptr || call->two_shot_multicast == nullptr ||
      call->two_shot_local == nullptr) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport null symmetric buffer pointer");
  }
  if (call->region_bytes < static_cast<int64_t>(kRingsBytes) ||
      call->local_bytes < static_cast<int64_t>(kRingsLocalBytes)) {
    return fail_msg(call->error, sizeof(call->error),
                    "dsv41_lamport lays out 24.375 MiB of its ring buffer and 512 bytes of the "
                    "rank's own");
  }
  if (call->two_shot_bytes < static_cast<int64_t>(kTwoShotRegionBytes) ||
      call->two_shot_local_bytes < static_cast<int64_t>(kTwoShotLocalBytes)) {
    return fail_msg(call->error, sizeof(call->error),
                    "dsv41_lamport lays out 24 MiB + 128 bytes of its two-shot buffer and 256 "
                    "bytes of the rank's own");
  }
  if (call->rows_or_count <= 0) return 0;

  const int sms = cached_sm_count();
  if (sms <= 0) {
    return fail_msg(call->error, sizeof(call->error),
                    "dsv41_lamport cannot read the device's multiprocessor count");
  }
  const int max_co_resident_2 = std::min<int>(kArrivalStride, 2 * sms);
  const int64_t base_op = call->op & kOpMask;
  const int64_t flags64 = call->op & ~kOpMask;
  if ((flags64 & ~kAllFlagsMask) != 0) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport unknown op flag");
  }
  const int32_t flags = static_cast<int32_t>(flags64);
  cudaError_t st = cudaSuccess;

  // Routed rows ride only on the FP32 input of a fused HC collective, where each element adds
  // them in route order before its BF16 rounding (`ld_f32x8_as_bf16_u4`).
  if ((call->routes != nullptr) != (call->top != 0)) {
    return fail_msg(call->error, sizeof(call->error),
                    "dsv41_lamport takes routed rows and their count together");
  }
  if (call->routes != nullptr) {
    if ((base_op != 0 && base_op != 3 && base_op != 4) || (flags64 & kFlagInputF32) == 0) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport adds routed rows only to the FP32 input of op 0, 3 or 4");
    }
    if (call->top < 1 || call->top > kMaxRoutes) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport adds 1 to 6 routed rows per row");
    }
    if (!is_aligned_32(call->routes)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport requires 32-byte aligned routed rows");
    }
  }

  if (U == Use::kPlan && base_op != 0 && base_op != 3 && base_op != 4) {
    return 0;
  }
  if (base_op == 0 || base_op == 3 || base_op == 4) {
    if (call->f == nullptr || call->residual == nullptr || call->weights == nullptr) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport fused HC null input pointer");
    }
    if (!is_aligned_16(call->f) || !is_aligned_16(call->residual)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport fused HC requires 16-byte aligned inputs");
    }
    if ((flags64 & kFlagInputF32) != 0 && !is_aligned_32(call->f)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport FP32 input requires 32-byte alignment");
    }

    if (base_op == 0) {
      if (call->gamma == nullptr || call->h_out == nullptr ||
          call->codes == nullptr || call->scales == nullptr) {
        return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=0 null operand pointer");
      }
      if (!is_aligned_16(call->gamma) || !is_aligned_16(call->h_out) ||
          (call->x_out != nullptr && !is_aligned_16(call->x_out)) || !is_aligned_16(call->codes)) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=0 requires 16-byte aligned outputs");
      }
      st = dispatch_hc_ranks<U, true, true, true>(call, sms, flags, stream);
    } else if (base_op == 3) {
      if ((flags64 & kFlagSwizzleScales) != 0) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=3 does not support swizzle_scales flag");
      }
      if (call->gamma == nullptr || call->x_out == nullptr) {
        return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=3 null operand pointer");
      }
      if (!is_aligned_16(call->gamma) || !is_aligned_16(call->x_out)) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=3 requires 16-byte aligned gamma/x_out");
      }
      st = dispatch_hc_ranks<U, false, true, false>(call, sms, flags, stream);
    } else {
      if ((flags64 & kFlagSwizzleScales) != 0) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=4 does not support swizzle_scales flag");
      }
      if (call->h_out == nullptr || !is_aligned_16(call->h_out)) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=4 requires non-null 16-byte aligned h_out");
      }
      st = dispatch_hc_ranks<U, true, false, false>(call, sms, flags, stream);
    }
  } else if (base_op == 1) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=1 rejects op flags");
    }
    if (call->h_out == nullptr || !is_aligned_16(call->h_out)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=1 requires non-null 16-byte aligned buffer");
    }
    if ((call->rows_or_count & 7) != 0) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=1 requires count % 8 == 0");
    }

    void* uc_base = static_cast<char*>(call->unicast) + kDataLamportOffset;
    void* mc_base = static_cast<char*>(call->multicast) + kDataLamportOffset;
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kDataLocalOffset);

    const int64_t total_u4 = call->rows_or_count >> 3;
    const int64_t max_u4 = (kBtInBytes / call->ranks) >> 4;
    const int64_t n_chunks = (total_u4 + max_u4 - 1) / max_u4;
    const int64_t chunk_cap = (total_u4 + n_chunks - 1) / n_chunks;
    for (int64_t off = 0; off < total_u4 && st == cudaSuccess; off += chunk_cap) {
      const int64_t cur = std::min<int64_t>(chunk_cap, total_u4 - off);
      if (call->ranks == 4) {
        st = dispatch_ar_chunk<4>(call, off, cur, max_co_resident_2, uc_base, mc_base, lstate, stream);
      } else if (call->ranks == 2) {
        st = dispatch_ar_chunk<2>(call, off, cur, max_co_resident_2, uc_base, mc_base, lstate, stream);
      } else {
        st = dispatch_ar_chunk<8>(call, off, cur, max_co_resident_2, uc_base, mc_base, lstate, stream);
      }
    }
  } else if (base_op == 2) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=2 rejects op flags");
    }
    if (call->f == nullptr || call->h_out == nullptr) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=2 null operand pointer");
    }
    const int64_t max_rows = (kArgmaxSlotBytes / call->ranks) >> 4;
    if (call->rows_or_count > max_rows) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=2 rows exceeds argmax slot capacity");
    }

    void* uc_base = static_cast<char*>(call->unicast) + kArgmaxLamportOffset;
    void* mc_base = static_cast<char*>(call->multicast) + kArgmaxLamportOffset;
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kArgmaxLocalOffset);

    if (call->ranks == 4) {
      st = dispatch_argmax<4>(call, max_co_resident_2, uc_base, mc_base, lstate, stream);
    } else if (call->ranks == 2) {
      st = dispatch_argmax<2>(call, max_co_resident_2, uc_base, mc_base, lstate, stream);
    } else {
      st = dispatch_argmax<8>(call, max_co_resident_2, uc_base, mc_base, lstate, stream);
    }
  } else if (base_op == 5) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=5 rejects op flags");
    }
    if (call->f == nullptr || call->h_out == nullptr ||
        !is_aligned_16(call->f) || !is_aligned_16(call->h_out)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=5 requires non-null 16-byte aligned local/out buffers");
    }
    if ((call->rows_or_count & 3) != 0) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=5 requires shard count % 4 == 0");
    }
    const int64_t n_u4 = call->rows_or_count >> 2;
    const int64_t max_u4 = (kBtInBytes / call->ranks) >> 4;
    if (n_u4 > max_u4) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=5 shard exceeds 4 MiB data-ring peer-lane capacity");
    }

    void* uc_base = static_cast<char*>(call->unicast) + kDataLamportOffset;
    void* mc_base = static_cast<char*>(call->multicast) + kDataLamportOffset;
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kDataLocalOffset);

    if (call->ranks == 4) {
      st = dispatch_allgather_i32<4>(call, n_u4, sms, uc_base, mc_base, lstate, stream);
    } else if (call->ranks == 2) {
      st = dispatch_allgather_i32<2>(call, n_u4, sms, uc_base, mc_base, lstate, stream);
    } else {
      st = dispatch_allgather_i32<8>(call, n_u4, sms, uc_base, mc_base, lstate, stream);
    }
  } else {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport unknown op");
  }

  if (st != cudaSuccess) {
    return fail_msg(call->error, sizeof(call->error), cudaGetErrorString(st));
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_dsv41_lamport_call* call, void* raw_stream) {
  if (call == nullptr) return 1;
  try {
    return use_impl<Use::kLaunch>(call, static_cast<cudaStream_t>(raw_stream));
  } catch (const std::exception& e) {
    return fail_msg(call->error, sizeof(call->error), e.what());
  } catch (...) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport threw an unknown exception");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It reads the multiprocessor count into
/// its per-device cache and sets the carveout (and, for the ten-CTA clusters, the non-portable
/// cluster size) of the kernel instances the call selects, once per device and instance
/// (`ensure_kernel_attrs`), refusing the calls the launch refuses. The module is issued as a
/// collective, so the entry runs nothing on the device (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(const hlse_dsv41_lamport_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) return 1;
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_dsv41_lamport_call*>(call);
  try {
    return use_impl<Use::kPlan>(reported, static_cast<cudaStream_t>(raw_stream));
  } catch (const std::exception& e) {
    return fail_msg(reported->error, sizeof(reported->error), e.what());
  } catch (...) {
    return fail_msg(reported->error, sizeof(reported->error), "dsv41_lamport's plan threw an unknown exception");
  }
}
