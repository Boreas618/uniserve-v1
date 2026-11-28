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
// Physical-byte protocol selection for fused HC collectives (`op 0, 3, 4` + optional flags):
//   - Upper bit flags in `call->op` (backwards-compatible with `base_op = call->op & 0xFF`):
//       `0x100` (`kFlagSwizzleScales`): write MXFP8 scales in NVIDIA `128x4 VEC32_UE8M0` layout
//         (`ceil128(rows) * 160` bytes, padding rows `rows..m_pad` filled with `127u`).
//       `0x200` (`kFlagInputF32`): read FP32 `f` `[rows, 5120]` and round-to-nearest-even BF16
//         in registers right at the input load (eliminating `cast_f32_to_bf16` after `REDG`).
//     Passing `call->x_out == nullptr` on `base_op == 0` elides dead BF16 `x_out` stores.
//   - Small/medium payloads (`ranks * bytes <= 8 MiB` and `rows <= min(256, sms)`, i.e.
//     `rows <= 148` at TP4 on GB200 covering BS=1..32 verify/draft): 640-thread (20 warps/SM,
//     1 `uint4`/thread) zero-barrier 3-ring Lamport with canonical rank-invariant FP32 reduction.
//   - Medium/large payloads (`max_r_rows <= min(256, sms)` and `max_r_u4 <= kLaneU4`, i.e.
//     `rows = 149..512` at TP4 covering BS=64 draft 192, BS=64 target 256, and prefill 512):
//     single-barrier TwoShot reduce-scatter + zero-barrier 3-ring Lamport broadcast + HC with
//     round-robin row ownership (`owner = tok & (NRanks - 1)`, `local_row = tok >> shift`):
//       * `rows <= min(256, 2 * sms)` (`149..256` on GB200): 1-row/CTA `320`-thread (`2 CTAs/SM`)
//         specialization with `2x LDGMC` ILP and pipelined half-0/half-1 HC overlap.
//       * `rows > 256` (`257..512`): persistent `640`-thread (`1 CTA/SM`) specialization.
//   - Very large prefill (`bytes <= 24 MiB`, i.e. `rows = 513..2457`, prefill 2048): single-launch
//     fused 2-shot NVSwitch `multimem.ld_reduce` + `multimem.st` (`<= 148` CTAs x `640` threads).
//
// Multicast window layout inside the 58 MiB lent multicast window and 4096 B local state:
//   [6 MiB, 30 MiB)                    shared 24 MiB two-shot window (exit-barrier synced)
//   [30 MiB + 1024, +1152)             one-time data-ring initialization barrier flag
//   [30 MiB + 1152, +1280)             one-time argmax-ring initialization barrier flag
//   [30 MiB + 1280, +1408)             fused two-shot barrier flag
//   [30 MiB + 1408, +1536)             fused 1-barrier two-shot Lamport barrier flag
//   [32 MiB, 56 MiB)                   3 x 8 MiB Lamport data rings, fixed per-rank lanes
//   [57.5 MiB, 57.875 MiB)             3 x 128 KiB Lamport argmax rings, fixed per-rank lanes
//   local [2048, 2304)                 data-ring state ([0] init, [1] seq, [2] arrivals,
//                                      [3..4] init barrier, [5..7] clear_n_u4[3])
//   local [2304, 2560)                 argmax-ring state
//   local [2560, 2816)                 fused two-shot state ([0] seq, [1] gpu_done, [2] arrivals)
//   local [2816, 3072)                 fused 1-barrier two-shot Lamport state
//                                      ([0] seq, [1] gpu_done, [2] arrivals)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>

typedef struct evoserve_dsv41_lamport_call {
  const void* f;          // op0/3/4: BF16 or F32 (kFlagInputF32) [rows, 5120]; op1: unused; op2: I32 [rows, 2]
  const void* residual;   // op0/3/4: BF16 [rows, 4, 5120]
  const void* weights;    // op0/3/4: F32 [rows, 24]
  const void* gamma;      // op0/3: BF16 [5120]
  void* h_out;            // op0/4: BF16 [rows, 4, 5120]; op1: BF16 [count] (in-place); op2: U32 [rows]
  void* x_out;            // op0: BF16 [rows, 5120] or nullptr (skip_x_out); op3: BF16 [rows, 5120]
  void* codes;            // op0: FP8 [rows, 5120]
  void* scales;           // op0: U8 [rows, 160] or 1D [ceil128(rows) * 160] (kFlagSwizzleScales)
  void* unicast;
  void* multicast;
  void* local;
  int64_t region_bytes;
  int64_t local_bytes;
  int64_t rank;
  int64_t ranks;
  int64_t rows_or_count;  // op0/3/4: rows; op1: count (BF16 elems); op2: rows
  int64_t vocab;          // op2: vocab size clamp
  float eps;              // op0/3: rms_norm eps
  int64_t op;             // low byte: 0..4; 0x100 = swizzle_scales; 0x200 = input_f32
  char error[512];
} evoserve_dsv41_lamport_call;

static_assert(offsetof(evoserve_dsv41_lamport_call, f) == 0,
              "evoserve_dsv41_lamport_call::f offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(evoserve_dsv41_lamport_call, unicast) == 64,
              "evoserve_dsv41_lamport_call::unicast offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(evoserve_dsv41_lamport_call, eps) == 136,
              "evoserve_dsv41_lamport_call::eps offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(evoserve_dsv41_lamport_call, op) == 144,
              "evoserve_dsv41_lamport_call::op offset must match hc_allreduce_lamport_build.py");
static_assert(offsetof(evoserve_dsv41_lamport_call, error) == 152,
              "evoserve_dsv41_lamport_call::error offset must match hc_allreduce_lamport_build.py");
static_assert(sizeof(evoserve_dsv41_lamport_call) == 664,
              "evoserve_dsv41_lamport_call size must match hc_allreduce_lamport_build.py");

namespace {

constexpr int64_t kKiB = 1024LL;
constexpr int64_t kMiB = 1024LL * 1024LL;

// Shared two-shot window `[6 MiB, 30 MiB)` (24 MiB, exit-barrier synchronized).
constexpr size_t kTwoShotOffset = 6u * 1024u * 1024u;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr size_t kTwoShotFlagOffset = 30u * 1024u * 1024u + 1280u;
constexpr size_t kTwoShotLocalOffset = 2560u;
constexpr size_t kTwoShotLocalEnd = kTwoShotLocalOffset + 256u;

// Dedicated barrier flag + local state for 1-barrier TwoShot + 3-ring Lamport broadcast
// (`rows <= 512` at TP4: draft `rows=192`, BS=64 `rows=256`, and prefill `512`). Disjoint from
// `kTwoShotFlagOffset` / `kTwoShotLocalOffset` so hot-update and paired Shadow comparison against
// older generations never collide on barrier sequence counters.
constexpr size_t kTwoShotLamportFlagOffset = 30u * 1024u * 1024u + 1408u;
constexpr size_t kTwoShotLamportLocalOffset = 2816u;
constexpr size_t kTwoShotLamportLocalEnd = kTwoShotLamportLocalOffset + 256u;

// Data ring (op 0, 1, 3, 4, 5 small payloads): [32 MiB, 56 MiB), 3 x 8 MiB slots.
constexpr size_t kDataLamportOffset = 32u * 1024u * 1024u;
constexpr int64_t kDataSlotBytes = 8 * kMiB;
constexpr size_t kDataLamportEnd = kDataLamportOffset + 3u * static_cast<size_t>(kDataSlotBytes);
constexpr size_t kDataInitFlagOffset = 30u * 1024u * 1024u + 1024u;
constexpr size_t kDataLocalOffset = 2048u;
constexpr size_t kDataLocalEnd = kDataLocalOffset + 256u;

// Max CTAs for fused two-shot (clamped by `sms`, e.g. all 148 SMs on GB200, bounded by
// `kArrivalStride = 256` for 1-wave barrier/ring arrivals).
constexpr int kTwoShotMaxCtas = 256;

// Argmax ring (op 2): [57.5 MiB, 57.875 MiB), 3 x 128 KiB slots.
constexpr size_t kArgmaxLamportOffset = 57u * 1024u * 1024u + 512u * 1024u;
constexpr int64_t kArgmaxSlotBytes = 128 * kKiB;
constexpr size_t kArgmaxLamportEnd =
    kArgmaxLamportOffset + 3u * static_cast<size_t>(kArgmaxSlotBytes);
constexpr size_t kArgmaxInitFlagOffset = 30u * 1024u * 1024u + 1152u;
constexpr size_t kArgmaxLocalOffset = 2304u;
constexpr size_t kArgmaxLocalEnd = kArgmaxLocalOffset + 256u;

// Optional upper-bit flags packed into `call->op` (low byte stays `0..4`).
constexpr int64_t kOpMask = 0xFFLL;
constexpr int64_t kFlagSwizzleScales = 1LL << 8;  // 0x100: 128x4 VEC32_UE8M0 swizzled scales
constexpr int64_t kFlagInputF32 = 1LL << 9;       // 0x200: FP32 `f` input fused F32->BF16 cast
constexpr int64_t kAllFlagsMask = kFlagSwizzleScales | kFlagInputF32;

constexpr int32_t kArrivalStride = 256;
constexpr uint32_t kNegZero2 = 0x80008000u;

int32_t fail_msg(char* buf, size_t cap, const char* msg) {
  if (buf != nullptr && cap > 0) {
    std::snprintf(buf, cap, "%s", msg != nullptr ? msg : "dsv41_lamport error");
  }
  return 1;
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

int cached_sm_count() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 64;
  }
  int cached = counts[device].load(std::memory_order_relaxed);
  if (cached > 0) {
    return cached;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
      sms > 0) {
    counts[device].store(sms, std::memory_order_relaxed);
    return sms;
  }
  return 64;
}

int cached_max_blocks_per_sm(const void* fn, int block_threads, int slot_id) {
  static std::atomic<int> cache[64 * 16]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64 ||
      slot_id < 0 || slot_id >= 16) {
    return 1;
  }
  const int idx = device * 16 + slot_id;
  int cached = cache[idx].load(std::memory_order_relaxed);
  if (cached > 0) {
    return cached;
  }
  int mb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, fn, block_threads, 0) == cudaSuccess &&
      mb > 0) {
    cache[idx].store(mb, std::memory_order_relaxed);
    return mb;
  }
  return 1;
}

// Match `cudaSharedmemCarveoutMaxShared` (`228 KiB` SMEM / `28 KiB` L1D on `sm_100a`) across
// surrounding `tcgen05` / cuBLASLt / `RouterOverlap` / `SharedOverlap` kernels so PDL entry from
// `wo_b`/`ExpertDown` and early `PREEXIT` into `wq_kv`/`RouterOverlap` never trigger a hardware
// SMEM/L1 carveout drain. Capture-safe via `cudaStreamCaptureModeRelaxed` and lock-free once-init.
void ensure_max_shared_carveout(const void* fn, int slot_id) {
  static std::atomic<uint8_t> ready[64 * 32]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64 ||
      slot_id < 0 || slot_id >= 32) {
    return;
  }
  const int idx = device * 32 + slot_id;
  if (ready[idx].load(std::memory_order_acquire) != 0) {
    return;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
  const cudaError_t err = cudaFuncSetAttribute(
      fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
  }
  if (swapped) {
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
  ready[idx].store(1, std::memory_order_release);
}

__device__ __forceinline__ float ld_global_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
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

__device__ __forceinline__ void st_global_cg_u4(void* p, uint4 v) {
  asm volatile("st.global.cg.v4.b32 [%0], {%1,%2,%3,%4};"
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

// Loads 8 contiguous FP32 values via streaming 128-bit loads and rounds-to-nearest-even to 8 BF16s
// packed in a `uint4` (bit-identical to standalone `cast_f32_to_bf16`).
__device__ __forceinline__ uint4 ld_f32x8_as_bf16_u4(const float* f32_ptr, int64_t u4_idx) {
  const float4* p = reinterpret_cast<const float4*>(f32_ptr) + u4_idx * 2;
  const uint4 r0 = ld_global_cs_u4(p);
  const uint4 r1 = ld_global_cs_u4(p + 1);
  const float4 a = *reinterpret_cast<const float4*>(&r0);
  const float4 b = *reinterpret_cast<const float4*>(&r1);
  __nv_bfloat162 out2[4];
  out2[0] = __floats2bfloat162_rn(a.x, a.y);
  out2[1] = __floats2bfloat162_rn(a.z, a.w);
  out2[2] = __floats2bfloat162_rn(b.x, b.y);
  out2[3] = __floats2bfloat162_rn(b.z, b.w);
  return *reinterpret_cast<const uint4*>(out2);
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

// Single-packet GPU-aggregated NVSwitch barrier with local L2 wake-up broadcast.
// Used once at Lamport cold-start initialization (up to 256 CTAs).
__device__ __forceinline__ void gpu_mc_barrier(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(prev)
                 : "l"(local_arrive), "l"(arrive_inc)
                 : "memory");
    if (prev + arrive_inc == target_arrive) {
      if (seq_update_ptr != nullptr) {
        asm volatile("st.release.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(seq_update_ptr), "l"(new_seq)
                     : "memory");
      }
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   :
                   : "l"(mc_flag)
                   : "memory");
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(gpu_done), "l"(target_flag)
                   : "memory");
    } else {
      uint64_t d = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                     : "=l"(d)
                     : "l"(gpu_done)
                     : "memory");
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

template <int NRanks, int64_t SlotBytes>
__device__ __forceinline__ void lamport_cold_init_if_needed(
    void* uc_lamport_base,
    uint64_t* mc_init_flag,
    uint64_t* uc_init_flag,
    uint64_t* lstate,
    uint64_t arrive_inc,
    int32_t arrival_stride) {
  uint64_t init_done;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(init_done) : "l"(lstate + 0));
  if (__builtin_expect(init_done == 0ULL, 0)) {
    const int64_t total_u4 = (3LL * SlotBytes) >> 4;
    const int64_t fstride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
    for (int64_t v = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         v < total_u4;
         v += fstride) {
      uint4* p = base4 + v;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                   : "memory");
    }
    gpu_mc_barrier(
        lstate + 3,
        lstate + 4,
        mc_init_flag,
        uc_init_flag,
        lstate + 0,
        1ULL,
        arrive_inc,
        static_cast<uint64_t>(arrival_stride),
        static_cast<uint64_t>(NRanks));
  }
}

// ============================================================================
// Unified zero-barrier 3-ring Lamport fused HC collectives (small/medium BS, `rows <= sms`):
//   - 640 threads (20 warps/CTA, 1 `uint4` = 8 BF16 channels/thread, `__launch_bounds__(640, 1)`),
//     doubling SM warp occupancy vs 320-thread 2-pass and eliminating `p=0/1` serialization.
//   - Preloads `residual_ptr` (`4 x LDG.E.EF.128`), `gamma_ptr`, and `s_w` (Warp 1) during
//     NVSwitch flight time alongside `(seq + 2) % 3` peer-lane clearing.
//   - op 0: <NRanks, WriteHOut=true,  DoNorm=true,  DoQuant=true>
//   - op 3: <NRanks, WriteHOut=false, DoNorm=true,  DoQuant=false> (final norm)
//   - op 4: <NRanks, WriteHOut=true,  DoNorm=false, DoQuant=false> (pre-Engram hc_post)
// ============================================================================
template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant>
__global__ void __launch_bounds__(640, 1) dsv41_ar_hc_lamport(
    const void* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ unicast_base,
    void* __restrict__ multicast_base,
    void* __restrict__ local_base,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t arrival_stride,
    int32_t flags) {
  constexpr int kThreads = 640;
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;
  constexpr int kRowU4 = 5120 / 8;  // 640

  char* const uc_root = static_cast<char*>(unicast_base);
  char* const mc_root = static_cast<char*>(multicast_base);
  char* const loc_root = static_cast<char*>(local_base);
  void* const uc_lamport_base = uc_root + kDataLamportOffset;
  void* const mc_lamport_base = mc_root + kDataLamportOffset;
  auto* const mc_init_flag = reinterpret_cast<uint64_t*>(mc_root + kDataInitFlagOffset);
  auto* const uc_init_flag = reinterpret_cast<uint64_t*>(uc_root + kDataInitFlagOffset);
  auto* const lstate = reinterpret_cast<uint64_t*>(loc_root + kDataLocalOffset);

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..639
  const int warp = tid >> 5;    // 0..19
  const int lane = tid & 31;    // 0..31
  const int c8 = tid * 8;
  const int64_t tok = bid;
  const int64_t idx = tok * kRowU4 + tid;
  const int64_t n_u4 = rows * kRowU4;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  // Prologue BEFORE griddepcontrol.wait: warm L2 at 1 prefetch per 128B cache line (`(tid & 7) == 0`,
  // zero LDGs before ACQBULK so dynamic scratch buffers can never observe stale L1/RO lines). The
  // prefetch returns no data and L2 is the coherence point, so it may name the step-written
  // residual before the wait.
  __shared__ float s_w[24];
  __shared__ float s_sq[20];
  if ((tid & 7) == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(residual_ptr + (tok * 4 + s) * 5120 + c8));
    }
    if constexpr (DoNorm) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c8));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  uint4 x_self;
  if (f_is_f32) {
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    x_self = scrub_neg_zero_u4(ld_f32x8_as_bf16_u4(f32, idx));
  } else {
    const uint4* f_u4 = reinterpret_cast<const uint4*>(f_ptr);
    x_self = scrub_neg_zero_u4(ld_global_cs_u4(f_u4 + idx));
  }

  lamport_cold_init_if_needed<NRanks, kDataSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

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

  {
    uint4* dst = mc_slot + rank * kLaneU4 + idx;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(x_self.x), "r"(x_self.y), "r"(x_self.z), "r"(x_self.w)
                 : "memory");
  }

  // Overlap local metadata, `(seq + 2) % 3` peer-lane clear, `residual_ptr`, and `gamma_ptr`
  // loads with NVSwitch flight time. Warp 1 stages `s_w` so Warp 0 stays off `weights -> STS`.
  if (warp == 1 && lane < 24) {
    s_w[lane] = ld_global_f32(weights_ptr + tok * 24 + lane);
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
    const int64_t cstride = static_cast<int64_t>(gridDim.x) * kThreads;
    uint4* clear_base[NRanks - 1];
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      clear_base[i] = uc_clear + static_cast<int64_t>(peer_ranks[i]) * kLaneU4;
    }
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < clear_n_u4; v += cstride) {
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

  uint4 rh[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
  }
  uint4 rg_pre = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (DoNorm) {
    rg_pre = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
  }

  uint4* poll_p[NRanks - 1];
  uint4 peers[NRanks - 1];
#pragma unroll
  for (int i = 0; i < NRanks - 1; ++i) {
    poll_p[i] = uc_slot + static_cast<int64_t>(peer_ranks[i]) * kLaneU4 + idx;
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

  const uint4 rf = reduce_canonical_bf16x8_to_u4<NRanks>(x_self, peers, static_cast<int>(rank));
  // Publish Warp 1's `s_w[0..23]` after peer polling + canonical reduction so `weights_ptr`
  // latency hides behind NVSwitch arrival rather than delaying `ld.relaxed.sys` peer polls.
  __syncthreads();

  uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.0f;
  dsv41_hc_post_reduce_u4<WriteHOut, DoNorm>(rf, rh, s_w, h_out_ptr, tok, c8, x_acc_u4, sq);

  if constexpr (DoNorm) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    // Every thread finished reading `lstate`, clearing `uc_clear`, polling peers, and writing
    // `h_out`. Emit `launch_dependents` early (matching vLLM `_LamportMHCDeviceKernel`) so the
    // dependent PDL kernel (`wq_kv` / `router_overlap` / `shared_overlap`) starts its pre-ACQBULK
    // mbarrier init + static weight TMA prefetch on free SMs while we finish `rstd`/quant/`lstate`.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint64_t arrive_prev = 0ULL;
    if (tid == 0) {
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
    }

    float sv = (lane < 20) ? s_sq[lane] : 0.0f;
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
          const int64_t m_pad = (rows + 127LL) & ~127LL;
          for (int64_t pr = rows + static_cast<int64_t>(bid); pr < m_pad;
               pr += static_cast<int64_t>(gridDim.x)) {
            scales_ptr[dsv41_sf_swizzle_idx_5120(pr, c)] = static_cast<uint8_t>(127u);
          }
        } else {
          scales_ptr[tok * 160 + c] = exp_code;
        }
      }
    }

    if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(seq + 1ULL)
                   : "memory");
    }
  } else {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid == 0) {
      uint64_t arrive_prev = 0ULL;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
      if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(seq + 1ULL)
                     : "memory");
      }
    }
  }
}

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
template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant>
__global__ void __launch_bounds__(640, 1) dsv41_ar_hc_twoshot(
    const void* __restrict__ f_ptr,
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
  int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
  if (f_is_f32) {
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    for (; v + stride < n_u4; v += 2 * stride) {
      const uint4 x0 = ld_f32x8_as_bf16_u4(f32, v);
      const uint4 x1 = ld_f32x8_as_bf16_u4(f32, v + stride);
      u4[v] = x0;
      u4[v + stride] = x1;
    }
    if (v < n_u4) {
      u4[v] = ld_f32x8_as_bf16_u4(f32, v);
    }
  } else {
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
  // partitioned in warp-aligned contiguous slices across all `gridDim.x` CTAs so all SMs issue
  // NVSwitch packets even when `r_len < gridDim.x * kThreads` (e.g. `rows = 256`).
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
    v = c_begin + tid;
    for (; v + kThreads < c_end; v += 2 * kThreads) {
      uint32_t* p0 = m + v * 4;
      uint32_t* p1 = m + (v + kThreads) * 4;
      uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(p0));
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                   : "l"(p1));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0)
                   : "memory");
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1)
                   : "memory");
    }
    if (v < c_end) {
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
  // (1 `uint4` = 8 BF16 channels per thread, 20 warps/CTA, zero register pressure). Double-buffered
  // `s_w[2][24]` + `s_sq[2][20]` remove both per-row weight-reload `__syncthreads()` barriers.
  int buf = 0;
  for (int64_t tok = bid; tok < rows; tok += gridDim.x) {
    const uint4 rf = ld_global_u4(u4 + tok * kRowU4 + tid);

    if (tok > bid) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
      }
    }

    uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    dsv41_hc_post_reduce_u4<WriteHOut, DoNorm>(rf, rh, s_w[buf], h_out_ptr, tok, c8, x_acc_u4, sq);

    const int next_buf = buf ^ 1;
    const int64_t next_tok = tok + gridDim.x;
    if (next_tok < rows && warp == 1 && lane < 24) {
      s_w[next_buf][lane] = ld_global_f32(weights_ptr + next_tok * 24 + lane);
    }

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

// ============================================================================
// Single-barrier TwoShot Reduce-Scatter + Zero-Barrier 3-Ring Lamport Broadcast + HC
// (persistent 640-thread 1-CTA/SM path for `rows = 257..512`, e.g. prefill `512` at TP4):
//   - Round-robin row ownership (`owner = tok & (NRanks - 1)`, `local_row = tok >> shift`)
//     replaces runtime division (`MUFU.RCP`) with compile-time constant division by `(NRanks - 1)`
//     and distributes peer polls evenly across all peer ranks.
//   - Barrier 1 uses 1-leader `.sys` poll + GPU-local wake-up (`tsl_state + 1`) with `st.relaxed.gpu`
//     moved after `multimem.red.release.sys` (no extra critical-path `MEMBAR.ALL.GPU`).
//   - When `grid - r_row_len >= 16`, `uc_clear` is deferred AFTER Barrier 1 wait onto non-owner
//     CTAs (`bid >= r_row_len`) concurrently with owner CTAs' `LDGMC + multimem.st`.
// ============================================================================
template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant>
__global__ void __launch_bounds__(640, 1) dsv41_ar_hc_twoshot_lamport(
    const void* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ unicast_base,
    void* __restrict__ multicast_base,
    void* __restrict__ local_base,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t arrival_stride,
    int32_t flags) {
  constexpr int kThreads = 640;
  constexpr int kRowU4 = 5120 / 8;  // 640
  constexpr int kRankMask = NRanks - 1;
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

  char* const uc_root = static_cast<char*>(unicast_base);
  char* const mc_root = static_cast<char*>(multicast_base);
  char* const loc_root = static_cast<char*>(local_base);
  void* const uc_ts = uc_root + kTwoShotOffset;
  void* const mc_ts = mc_root + kTwoShotOffset;
  auto* const mc_tsl_flag = reinterpret_cast<uint64_t*>(mc_root + kTwoShotLamportFlagOffset);
  auto* const uc_tsl_flag = reinterpret_cast<uint64_t*>(uc_root + kTwoShotLamportFlagOffset);
  auto* const tsl_state = reinterpret_cast<uint64_t*>(loc_root + kTwoShotLamportLocalOffset);
  void* const uc_lamport_base = uc_root + kDataLamportOffset;
  void* const mc_lamport_base = mc_root + kDataLamportOffset;
  auto* const mc_init_flag = reinterpret_cast<uint64_t*>(mc_root + kDataInitFlagOffset);
  auto* const uc_init_flag = reinterpret_cast<uint64_t*>(uc_root + kDataInitFlagOffset);
  auto* const lstate = reinterpret_cast<uint64_t*>(loc_root + kDataLocalOffset);

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;  // 0..639
  const int warp = tid >> 5;    // 0..19
  const int lane = tid & 31;    // 0..31
  const int c8 = tid * 8;
  const int64_t n_u4 = rows * kRowU4;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  // Pre-wait: warm L2 at 1 prefetch per 128B cache line for static `gamma_ptr` only (zero LDGs
  // before ACQBULK).
  if constexpr (DoNorm) {
    if ((tid & 7) == 0) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c8));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  lamport_cold_init_if_needed<NRanks, kDataSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

  uint64_t prev_b_seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(prev_b_seq) : "l"(tsl_state + 0));
  const uint64_t b_seq = prev_b_seq + 1ULL;

  uint64_t l_seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(l_seq) : "l"(lstate + 1));
  const int out_slot = static_cast<int>(l_seq % 3ULL);
  const int clear_slot = static_cast<int>((l_seq + 2ULL) % 3ULL);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(out_slot) * kSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(out_slot) * kSlotBytes);
  uint4* uc_clear = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

  // Phase 1a: stream `f_ptr` (BF16 or fused F32->BF16) into L2-hot, L1-bypassing `uc_ts`.
  uint4* u4 = reinterpret_cast<uint4*>(uc_ts);
  int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
  if (f_is_f32) {
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    for (; v + stride < n_u4; v += 2 * stride) {
      const uint4 x0 = ld_f32x8_as_bf16_u4(f32, v);
      const uint4 x1 = ld_f32x8_as_bf16_u4(f32, v + stride);
      st_global_cg_u4(u4 + v, x0);
      st_global_cg_u4(u4 + v + stride, x1);
    }
    if (v < n_u4) {
      st_global_cg_u4(u4 + v, ld_f32x8_as_bf16_u4(f32, v));
    }
  } else {
    const uint4* f_u4 = reinterpret_cast<const uint4*>(f_ptr);
    for (; v + stride < n_u4; v += 2 * stride) {
      const uint4 x0 = ld_global_cs_u4(f_u4 + v);
      const uint4 x1 = ld_global_cs_u4(f_u4 + v + stride);
      st_global_cg_u4(u4 + v, x0);
      st_global_cg_u4(u4 + v + stride, x1);
    }
    if (v < n_u4) {
      st_global_cg_u4(u4 + v, ld_global_cs_u4(f_u4 + v));
    }
  }

  // Round-robin row ownership across `NRanks` (`owner = tok & kRankMask`, `local_row = tok >> shift`).
  const int32_t rows_i32 = static_cast<int32_t>(rows);
  const int32_t rank_i32 = static_cast<int32_t>(rank);
  const int32_t r_row_len =
      (rows_i32 >> kRankShift) + (rank_i32 < (rows_i32 & kRankMask) ? 1 : 0);
  const int64_t max_r_u4 = static_cast<int64_t>((rows_i32 + kRankMask) >> kRankShift) * kRowU4;
  const int32_t clear_ctas = static_cast<int32_t>(gridDim.x) - r_row_len;
  const bool defer_clear = (clear_ctas >= 16);

  // Fallback Phase 1b when fewer than 16 non-owner CTAs exist: clear `(l_seq + 2) % 3` before
  // Barrier 1 across all CTAs.
  if (!defer_clear) {
    uint64_t clear_n_u4_raw = 0ULL;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
      uint4* clear_base[NRanks - 1];
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        const int pr = (rank_i32 + 1 + i) & kRankMask;
        clear_base[i] = uc_clear + static_cast<int64_t>(pr) * kLaneU4;
      }
      for (int64_t cv = static_cast<int64_t>(bid) * kThreads + tid; cv < clear_n_u4; cv += stride) {
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
          uint4* p = clear_base[i] + cv;
          asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                       : "memory");
        }
      }
    }
  }

  // Phase 2a: Barrier 1 arrive (the ONLY barrier in this kernel!).
  gpu_mc_barrier_direct_arrive(
      tsl_state + 2,
      mc_tsl_flag,
      tsl_state + 0,
      b_seq,
      arrive_inc,
      b_seq * static_cast<uint64_t>(arrival_stride));

  // Overlap only lightweight `s_w[0]` (Warp 1 for `tok0`) and `gamma_ptr` with Barrier 1 RTT so
  // no bulk HBM reads clog MSHRs or delay Phase 3 `LDGMC + multimem.st`.
  __shared__ float s_w[2][24];
  __shared__ float s_sq[2][20];
  int32_t tok0, owner0, local_row0;
  dsv41_tsl_step_to_row<NRanks>(bid, r_row_len, rank_i32, tok0, owner0, local_row0);
  if (warp == 1 && lane < 24) {
    s_w[0][lane] = ld_global_f32(weights_ptr + static_cast<int64_t>(tok0) * 24 + lane);
  }
  uint4 rg_pre = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (DoNorm) {
    rg_pre = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
  }

  // Phase 2b: Barrier 1 wait (1-leader `.sys` poll + GPU-local wake-up + single exit
  // `ld.acquire.sys` + `__syncthreads()`, publishing both peer `uc_ts` slices and `s_w[0]`).
  gpu_mc_barrier_leader_wait(
      bid == 0, tsl_state + 1, uc_tsl_flag, b_seq * static_cast<uint64_t>(NRanks));

  // Deferred Phase 3b clear on non-owner CTAs (`bid >= r_row_len`): runs concurrently with owner
  // CTAs' `LDGMC + multimem.st` so Barrier 1 fires sooner on the slowest GPU.
  if (defer_clear && bid >= r_row_len) {
    uint64_t clear_n_u4_raw = 0ULL;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
      const int64_t cstride = static_cast<int64_t>(clear_ctas) * kThreads;
      const int64_t cbid = static_cast<int64_t>(bid - r_row_len);
      const int64_t cv0 = cbid * kThreads + tid;
      if (cv0 < clear_n_u4) {
        uint4* clear_base[NRanks - 1];
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
          const int pr = (rank_i32 + 1 + i) & kRankMask;
          clear_base[i] = uc_clear + static_cast<int64_t>(pr) * kLaneU4;
        }
#pragma unroll 1
        for (int64_t cv = cv0; cv < clear_n_u4; cv += cstride) {
#pragma unroll
          for (int i = 0; i < NRanks - 1; ++i) {
            uint4* p = clear_base[i] + cv;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                         : "memory");
          }
        }
      }
    }
  }

  // Phase 3+5: Zero-Barrier-2 fused reduce-scatter -> Lamport broadcast + streaming HC.
  int buf = 0;
  for (int32_t step = bid; step < rows_i32; step += static_cast<int32_t>(gridDim.x)) {
    int32_t tok_i32, owner, local_row;
    dsv41_tsl_step_to_row<NRanks>(step, r_row_len, rank_i32, tok_i32, owner, local_row);
    const int64_t tok = static_cast<int64_t>(tok_i32);

    uint4 rf;
    uint4 rh[4];
    if (step < r_row_len) {
      // Own-rank row (iter 0 for `bid < r_row_len`): full-row 640-thread `LDGMC + multimem.st`,
      // keeping `rf` live in registers with zero cross-CTA handoff and zero `uc_slot` poll.
      uint32_t* p = reinterpret_cast<uint32_t*>(mc_ts) + (tok * kRowU4 + tid) * 4;
      uint32_t a0, b0, c0, d0;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(p));
      rf = scrub_neg_zero_u4(make_uint4(a0, b0, c0, d0));
      uint4* dst = mc_slot + rank * kLaneU4 + static_cast<int64_t>(local_row) * kRowU4 + tid;
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(dst), "r"(rf.x), "r"(rf.y), "r"(rf.z), "r"(rf.w)
                   : "memory");
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
      }
    } else {
      // Peer-rank row: preload `residual_ptr` first, then poll `uc_slot[out_slot]` directly.
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
      }
      uint4* poll_p =
          uc_slot + static_cast<int64_t>(owner) * kLaneU4 + static_cast<int64_t>(local_row) * kRowU4 + tid;
      {
        uint32_t a0, b0, c0, d0;
        do {
          asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                       : "l"(poll_p));
          rf = make_uint4(a0, b0, c0, d0);
        } while (has_neg_zero_u4(rf));
      }
    }

    uint4 x_acc_u4 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    dsv41_hc_post_reduce_streaming_u4<WriteHOut, DoNorm>(
        rf, rh, s_w[buf], h_out_ptr, tok, c8, x_acc_u4, sq);

    const int next_buf = buf ^ 1;
    const int32_t next_step = step + static_cast<int32_t>(gridDim.x);
    if (next_step < rows_i32 && warp == 1 && lane < 24) {
      int32_t next_tok, next_owner, next_lr;
      dsv41_tsl_step_to_row<NRanks>(
          next_step, r_row_len, rank_i32, next_tok, next_owner, next_lr);
      s_w[next_buf][lane] = ld_global_f32(weights_ptr + static_cast<int64_t>(next_tok) * 24 + lane);
    }

    if constexpr (DoNorm) {
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
      }
      if (lane == 0) s_sq[buf][warp] = sq;
      __syncthreads();

      uint64_t arrive_prev = 0ULL;
      if (next_step >= rows_i32) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if (tid == 0) {
          asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                       : "=l"(arrive_prev)
                       : "l"(lstate + 2), "l"(arrive_inc)
                       : "memory");
        }
      }

      float sv = (lane < 20) ? s_sq[buf][lane] : 0.0f;
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
      }
      const float rstd = rsqrtf(__shfl_sync(0xFFFFFFFFu, sv, 0) * (1.0f / 5120.0f) + eps);

      dsv41_norm_quant_u4<DoQuant>(
          x_acc_u4, rg_pre, rstd, x_out_ptr, codes_ptr, scales_ptr,
          tok, c8, tid, tid >> 2, swizzle_scales);

      if (next_step >= rows_i32 && tid == 0 &&
          arrive_prev + arrive_inc == (l_seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + out_slot), "l"(static_cast<uint64_t>(max_r_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(l_seq + 1ULL)
                     : "memory");
      }
    } else if (next_step < rows_i32) {
      __syncthreads();
    }
    buf = next_buf;
  }

  if constexpr (!DoNorm) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid == 0) {
      uint64_t arrive_prev = 0ULL;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
      if (arrive_prev + arrive_inc == (l_seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + out_slot), "l"(static_cast<uint64_t>(max_r_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(l_seq + 1ULL)
                     : "memory");
      }
    }
  }

  if constexpr (DoQuant) {
    if (swizzle_scales && (tid & 3) == 0) {
      const int c = tid >> 2;
      const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
      for (int64_t pr = rows + static_cast<int64_t>(bid); pr < m_pad;
           pr += static_cast<int64_t>(gridDim.x)) {
        scales_ptr[dsv41_sf_swizzle_idx_5120(pr, c)] = static_cast<uint8_t>(127u);
      }
    }
  }
}

// ============================================================================
// 1-row/CTA `2 CTAs/SM` specialization of 1-barrier TwoShot + 3-ring Lamport Broadcast + HC
// (`rows = 149..256` on 148-SM GB200: BS=64 DSpark draft `192` & target verify `256`):
//   - `grid = rows` (`<= 256 = kArrivalStride <= 2 * sms`), `block = 320` (10 warps/CTA, 2 CTAs/SM
//     = 20 warps/SM, `__launch_bounds__(320, 2)` <= 96 regs/thread).
//   - Eliminates the 2-row serial loop on the 64 owner CTAs (previously `LDGMC + STMC + 2 HC rows`
//     while 40 SMs exited after 1 row), spreads owner CTAs uniformly via round-robin `tok = bid`
//     (`owner = bid & (NRanks - 1)`, `local_row = bid >> shift`, zero `MUFU.RCP`), and keeps all
//     4 ranks' consumer CTAs live simultaneously on iter 0.
//   - Owner CTAs issue `2x LDGMC` back-to-back (`2x` NVSwitch read ILP) -> `2x STMC` (`half 0`
//     then `half 1`). Non-owner CTAs run deferred `uc_clear` concurrently (`<= 1` iter @ BS=64),
//     then pipeline `half 0` HC post + `h_out` while `half 1` `STMC` lands in L2.
//   - Stores both halves' warp sums into `s_sq[0..9]` and `s_sq[10..19]` for bit-identical (`0 ULP`)
//     20-warp `rstd` reduction vs `dsv41_ar_hc_twoshot_lamport`.
// ============================================================================
template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant>
__global__ void __launch_bounds__(320, 2) dsv41_ar_hc_twoshot_lamport_2cta(
    const void* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    void* __restrict__ unicast_base,
    void* __restrict__ multicast_base,
    void* __restrict__ local_base,
    int64_t rank,
    int64_t rows,
    float eps,
    int32_t arrival_stride,
    int32_t flags) {
  constexpr int kThreads = 320;
  constexpr int kRowU4 = 5120 / 8;  // 640 = 2 * kThreads
  constexpr int kRankMask = NRanks - 1;
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

  char* const uc_root = static_cast<char*>(unicast_base);
  char* const mc_root = static_cast<char*>(multicast_base);
  char* const loc_root = static_cast<char*>(local_base);
  void* const uc_ts = uc_root + kTwoShotOffset;
  void* const mc_ts = mc_root + kTwoShotOffset;
  auto* const mc_tsl_flag = reinterpret_cast<uint64_t*>(mc_root + kTwoShotLamportFlagOffset);
  auto* const uc_tsl_flag = reinterpret_cast<uint64_t*>(uc_root + kTwoShotLamportFlagOffset);
  auto* const tsl_state = reinterpret_cast<uint64_t*>(loc_root + kTwoShotLamportLocalOffset);
  void* const uc_lamport_base = uc_root + kDataLamportOffset;
  void* const mc_lamport_base = mc_root + kDataLamportOffset;
  auto* const mc_init_flag = reinterpret_cast<uint64_t*>(mc_root + kDataInitFlagOffset);
  auto* const uc_init_flag = reinterpret_cast<uint64_t*>(uc_root + kDataInitFlagOffset);
  auto* const lstate = reinterpret_cast<uint64_t*>(loc_root + kDataLocalOffset);

  const int bid = blockIdx.x;   // 0..rows-1 (1 CTA per row)
  const int tid = threadIdx.x;  // 0..319
  const int warp = tid >> 5;    // 0..9
  const int lane = tid & 31;    // 0..31
  const int64_t tok = bid;
  const int c8_0 = tid * 8;
  const int c8_1 = (tid + kThreads) * 8;
  const int32_t rows_i32 = static_cast<int32_t>(rows);
  const int32_t rank_i32 = static_cast<int32_t>(rank);
  const int32_t owner = bid & kRankMask;
  const int32_t local_row = bid >> kRankShift;
  const bool is_owner = (owner == rank_i32);
  const int32_t r_row_len =
      (rows_i32 >> kRankShift) + (rank_i32 < (rows_i32 & kRankMask) ? 1 : 0);
  const int64_t max_r_u4 = static_cast<int64_t>((rows_i32 + kRankMask) >> kRankShift) * kRowU4;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  const bool f_is_f32 = (flags & static_cast<int32_t>(kFlagInputF32)) != 0;
  const bool swizzle_scales = (flags & static_cast<int32_t>(kFlagSwizzleScales)) != 0;

  // Pre-wait: warm L2 at 1 prefetch per 128B cache line for static `gamma_ptr` only (zero LDGs
  // before ACQBULK).
  if constexpr (DoNorm) {
    if ((tid & 7) == 0) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c8_0));
      asm volatile("prefetch.global.L2 [%0];" : : "l"(gamma_ptr + c8_1));
    }
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  lamport_cold_init_if_needed<NRanks, kDataSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

  uint64_t prev_b_seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(prev_b_seq) : "l"(tsl_state + 0));
  const uint64_t b_seq = prev_b_seq + 1ULL;

  uint64_t l_seq = 0ULL;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(l_seq) : "l"(lstate + 1));
  const int out_slot = static_cast<int>(l_seq % 3ULL);
  const int clear_slot = static_cast<int>((l_seq + 2ULL) % 3ULL);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(out_slot) * kSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(out_slot) * kSlotBytes);
  uint4* uc_clear = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kSlotBytes);

  // Phase 1a: straight-line 2x ILP copy of row `tok = bid` from `f_ptr` into L2-hot, L1-bypassing
  // `uc_ts` (`v0 = tok * 640 + tid`, `v1 = v0 + 320`).
  uint4* u4 = reinterpret_cast<uint4*>(uc_ts);
  const int64_t v0 = tok * kRowU4 + tid;
  const int64_t v1 = v0 + kThreads;
  if (f_is_f32) {
    const float* f32 = reinterpret_cast<const float*>(f_ptr);
    const uint4 x0 = ld_f32x8_as_bf16_u4(f32, v0);
    const uint4 x1 = ld_f32x8_as_bf16_u4(f32, v1);
    st_global_cg_u4(u4 + v0, x0);
    st_global_cg_u4(u4 + v1, x1);
  } else {
    const uint4* f_u4 = reinterpret_cast<const uint4*>(f_ptr);
    const uint4 x0 = ld_global_cs_u4(f_u4 + v0);
    const uint4 x1 = ld_global_cs_u4(f_u4 + v1);
    st_global_cg_u4(u4 + v0, x0);
    st_global_cg_u4(u4 + v1, x1);
  }

  // Phase 2a: Barrier 1 arrive (the ONLY barrier in this kernel!).
  gpu_mc_barrier_direct_arrive(
      tsl_state + 2,
      mc_tsl_flag,
      tsl_state + 0,
      b_seq,
      arrive_inc,
      b_seq * static_cast<uint64_t>(arrival_stride));

  // Overlap lightweight `s_w` (Warp 1 for `tok = bid`) with Barrier 1 RTT.
  __shared__ float s_w[24];
  __shared__ float s_sq[20];
  if (warp == 1 && lane < 24) {
    s_w[lane] = ld_global_f32(weights_ptr + tok * 24 + lane);
  }

  // Phase 2b: Barrier 1 wait (1 owner-CTA leader `.sys` poll + GPU-local wake-up + single exit
  // `ld.acquire.sys` + `__syncthreads()`, publishing both peer `uc_ts` slices and `s_w`).
  const int32_t leader_bid = (rank_i32 < rows_i32) ? rank_i32 : 0;
  gpu_mc_barrier_leader_wait(
      bid == leader_bid, tsl_state + 1, uc_tsl_flag, b_seq * static_cast<uint64_t>(NRanks));

  // Phase 3+4: Owner CTAs run `2x LDGMC -> 2x STMC`; non-owner CTAs run deferred `uc_clear`
  // concurrently (`cbid` bijection onto `[0, rows - r_row_len)`) and pipeline half-0 HC post
  // while half-1 `STMC` arrives over NVSwitch.
  uint4 rf0;
  uint4 rf1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 rh[4];
  if (is_owner) {
    uint32_t* p0 = reinterpret_cast<uint32_t*>(mc_ts) + v0 * 4;
    uint32_t* p1 = p0 + kThreads * 4;
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(p0));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(p1));
    rf0 = scrub_neg_zero_u4(make_uint4(a0, b0, c0, d0));
    uint4* dst0 = mc_slot + rank * kLaneU4 + static_cast<int64_t>(local_row) * kRowU4 + tid;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst0), "r"(rf0.x), "r"(rf0.y), "r"(rf0.z), "r"(rf0.w)
                 : "memory");
    rf1 = scrub_neg_zero_u4(make_uint4(a1, b1, c1, d1));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst0 + kThreads), "r"(rf1.x), "r"(rf1.y), "r"(rf1.z), "r"(rf1.w)
                 : "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8_0);
    }
  } else {
    uint64_t clear_n_u4_raw = 0ULL;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(clear_n_u4_raw)
                 : "l"(lstate + 5 + clear_slot));
    const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
    if (clear_n_u4 > 0) {
      const int32_t clear_ctas = rows_i32 - r_row_len;
      const int32_t cbid = bid - ((bid + kRankMask - rank_i32) >> kRankShift);
      const int64_t cstride = static_cast<int64_t>(clear_ctas) * kThreads;
      const int64_t cv0 = static_cast<int64_t>(cbid) * kThreads + tid;
      if (cv0 < clear_n_u4) {
        uint4* clear_base[NRanks - 1];
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
          const int pr = (rank_i32 + 1 + i) & kRankMask;
          clear_base[i] = uc_clear + static_cast<int64_t>(pr) * kLaneU4;
        }
#pragma unroll 1
        for (int64_t cv = cv0; cv < clear_n_u4; cv += cstride) {
#pragma unroll
          for (int i = 0; i < NRanks - 1; ++i) {
            uint4* p = clear_base[i] + cv;
            asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(p), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2), "r"(kNegZero2)
                         : "memory");
          }
        }
      }
    }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8_0);
    }
    uint4* poll_p0 =
        uc_slot + static_cast<int64_t>(owner) * kLaneU4 + static_cast<int64_t>(local_row) * kRowU4 + tid;
    uint32_t a0, b0, c0, d0;
    do {
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(poll_p0));
      rf0 = make_uint4(a0, b0, c0, d0);
    } while (has_neg_zero_u4(rf0));
  }

  // Half 0 HC post + reduce (`c8_0 = tid * 8`).
  uint4 x_acc0 = make_uint4(0u, 0u, 0u, 0u);
  float sq0 = 0.0f;
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, DoNorm>(
      rf0, rh, s_w, h_out_ptr, tok, c8_0, x_acc0, sq0);
  if constexpr (DoNorm) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, d);
    }
    if (lane == 0) s_sq[warp] = sq0;
  }

  // Half 1: load `residual_ptr`, poll half 1 (non-owner only; already in L2 after half-0 HC),
  // and run HC post + reduce (`c8_1 = (tid + 320) * 8`).
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    rh[s] = ld_global_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8_1);
  }
  if (!is_owner) {
    uint4* poll_p1 = uc_slot + static_cast<int64_t>(owner) * kLaneU4 +
                     static_cast<int64_t>(local_row) * kRowU4 + tid + kThreads;
    uint32_t a1, b1, c1, d1;
    do {
      asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                   : "l"(poll_p1));
      rf1 = make_uint4(a1, b1, c1, d1);
    } while (has_neg_zero_u4(rf1));
  }

  uint4 x_acc1 = make_uint4(0u, 0u, 0u, 0u);
  float sq1 = 0.0f;
  dsv41_hc_post_reduce_streaming_u4<WriteHOut, DoNorm>(
      rf1, rh, s_w, h_out_ptr, tok, c8_1, x_acc1, sq1);

  if constexpr (DoNorm) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, d);
    }
    if (lane == 0) s_sq[warp + 10] = sq1;
    __syncthreads();

    // All threads finished `mc_ts`/`uc_clear`/`uc_slot`/`h_out` + `s_sq[0..19]`. Emit early
    // `launch_dependents` (same MaxShared carveout as downstream `wq_kv`/`RouterOverlap`) while
    // we finish `rstd`/RMSNorm/MXFP8 quant/`lstate`.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint64_t arrive_prev = 0ULL;
    if (tid == 0) {
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
    }

    float sv = (lane < 20) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
    }
    const float rstd = rsqrtf(__shfl_sync(0xFFFFFFFFu, sv, 0) * (1.0f / 5120.0f) + eps);

    const uint4 rg0 = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8_0));
    const uint4 rg1 = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8_1));
    const int c0 = tid >> 2;
    const int c1 = c0 + 80;
    dsv41_norm_quant_u4<DoQuant>(
        x_acc0, rg0, rstd, x_out_ptr, codes_ptr, scales_ptr,
        tok, c8_0, tid, c0, swizzle_scales);
    dsv41_norm_quant_u4<DoQuant>(
        x_acc1, rg1, rstd, x_out_ptr, codes_ptr, scales_ptr,
        tok, c8_1, tid, c1, swizzle_scales);

    if constexpr (DoQuant) {
      if (swizzle_scales && (tid & 3) == 0) {
        const int64_t m_pad = (rows + 127LL) & ~127LL;
#pragma unroll 1
        for (int64_t pr = rows + static_cast<int64_t>(bid); pr < m_pad;
             pr += static_cast<int64_t>(gridDim.x)) {
          scales_ptr[dsv41_sf_swizzle_idx_5120(pr, c0)] = static_cast<uint8_t>(127u);
          scales_ptr[dsv41_sf_swizzle_idx_5120(pr, c1)] = static_cast<uint8_t>(127u);
        }
      }
    }

    if (tid == 0 &&
        arrive_prev + arrive_inc == (l_seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + out_slot), "l"(static_cast<uint64_t>(max_r_u4))
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 1), "l"(l_seq + 1ULL)
                   : "memory");
    }
  } else {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid == 0) {
      uint64_t arrive_prev = 0ULL;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                   : "=l"(arrive_prev)
                   : "l"(lstate + 2), "l"(arrive_inc)
                   : "memory");
      if (arrive_prev + arrive_inc == (l_seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 5 + out_slot), "l"(static_cast<uint64_t>(max_r_u4))
                     : "memory");
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(lstate + 1), "l"(l_seq + 1ULL)
                     : "memory");
      }
    }
  }
}

template <int NRanks>
__global__ void __launch_bounds__(256, 4) dsv41_ar_lamport_bf16(
    __nv_bfloat16* __restrict__ x_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t n_u4,
    int32_t arrival_stride) {
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  lamport_cold_init_if_needed<NRanks, kDataSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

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

  for (int64_t v = static_cast<int64_t>(bid) * 256 + tid; v < n_u4; v += stride) {
    uint4 xs = scrub_neg_zero_u4(ld_global_u4(x4 + v));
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
    x4[v] = reduce_canonical_bf16x8_to_u4<NRanks>(xs, peers, static_cast<int>(rank));
  }

  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    uint64_t arrive_prev = 0ULL;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
    if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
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
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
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

  lamport_cold_init_if_needed<NRanks, kArgmaxSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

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
// sharing the `[32 MiB, 56 MiB)` 3 x 8 MiB data ring and `lstate[0..7]`):
//   - Reuses the existing `kNegZero2 = 0x80008000u` (`-2,147,450,880` as signed I32) sentinel,
//     which is impossible for any valid top-k index (`>= -1`), requiring 0 new multicast space,
//     0 new local state, 0 cold-init cost, and 0 B extra VRAM.
//   - Writes this rank's shard directly into `out_ptr + rank * shard_i32` (zero own-lane poll,
//     100% interoperable with `dsv41_ar_hc_lamport`, `dsv41_ar_hc_twoshot_lamport`, and
//     `dsv41_ar_lamport_bf16`) and emits `griddepcontrol.launch_dependents` for unbroken PDL.
template <int NRanks>
__global__ void __launch_bounds__(256, 2) dsv41_lamport_allgather_i32(
    const int32_t* __restrict__ local_ptr,
    int32_t* __restrict__ out_ptr,
    void* __restrict__ uc_lamport_base,
    void* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t n_u4,
    int32_t arrival_stride) {
  constexpr int64_t kSlotBytes = kDataSlotBytes;
  constexpr int64_t kLaneU4 = (kSlotBytes / NRanks) >> 4;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  lamport_cold_init_if_needed<NRanks, kDataSlotBytes>(
      uc_lamport_base, mc_init_flag, uc_init_flag, lstate, arrive_inc, arrival_stride);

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
    if (arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_u4))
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

template <int NRanks, bool WriteHOut, bool DoNorm, bool DoQuant>
cudaError_t dispatch_hc_mode(
    const evoserve_dsv41_lamport_call* call,
    int sms,
    int32_t flags,
    cudaStream_t stream) {
  const void* f = call->f;
  const auto* res = static_cast<const __nv_bfloat16*>(call->residual);
  const auto* w = static_cast<const float*>(call->weights);
  const auto* g = static_cast<const __nv_bfloat16*>(call->gamma);
  auto* ho = static_cast<__nv_bfloat16*>(call->h_out);
  auto* xo = static_cast<__nv_bfloat16*>(call->x_out);
  auto* co = static_cast<uint8_t*>(call->codes);
  auto* so = static_cast<uint8_t*>(call->scales);

  // Multicast payload is always BF16 (even when `f` input is FP32, fused F32->BF16 cast runs
  // before `multimem.st` / `uc_buf` store). 640-thread Lamport stays strictly 1 CTA/SM
  // (`rows <= min(kArrivalStride, sms)` = 148 on GB200, covering BS=1..32); `rows = 149..512`
  // (BS=64 draft 192, target 256, prefill 512) take 1-barrier `twoshot_lamport` (3x less RX).
  const int64_t bytes = call->rows_or_count * 5120 * 2;
  const int max_co_resident_1 = std::min<int>(kArrivalStride, sms);
  const bool use_lamport =
      (call->ranks * bytes <= kDataSlotBytes) && (call->rows_or_count <= max_co_resident_1);

  if (use_lamport) {
    return launch_pdl(
        dsv41_ar_hc_lamport<NRanks, WriteHOut, DoNorm, DoQuant>,
        dim3(static_cast<unsigned>(call->rows_or_count), 1, 1),
        dim3(640, 1, 1),
        stream,
        f, res, w, g, ho, xo, co, so,
        call->unicast, call->multicast, call->local,
        call->rank, call->rows_or_count, call->eps, kArrivalStride, flags);
  }

  void* uc_ts = static_cast<char*>(call->unicast) + kTwoShotOffset;
  void* mc_ts = static_cast<char*>(call->multicast) + kTwoShotOffset;
  constexpr int kRankSlot = (NRanks == 2) ? 0 : (NRanks == 4) ? 1 : 2;
  constexpr int kModeSlot = DoQuant ? 0 : (DoNorm ? 1 : 2);
  constexpr int kBaseSlot = kRankSlot * 3 + kModeSlot;

  const int64_t max_r_rows = (call->rows_or_count + NRanks - 1) / NRanks;
  const int64_t max_r_u4 = max_r_rows * (5120 / 8);
  constexpr int64_t kLaneU4 = (kDataSlotBytes / NRanks) >> 4;
  const bool tsl_fits_ring =
      (call->local_bytes >= static_cast<int64_t>(kTwoShotLamportLocalEnd)) &&
      (max_r_u4 <= kLaneU4);

  // 1-row/CTA `2 CTAs/SM` specialization (`rows = 149..256` on 148-SM GB200: BS=64 draft `192`
  // & target `256`). Queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor` once per device
  // after setting `MaxShared` carveout so Barrier 1 co-residency is strictly guaranteed.
  if (tsl_fits_ring && call->rows_or_count <= kArrivalStride &&
      call->rows_or_count >= NRanks) {
    auto* fn_2cta = &dsv41_ar_hc_twoshot_lamport_2cta<NRanks, WriteHOut, DoNorm, DoQuant>;
    ensure_max_shared_carveout(reinterpret_cast<const void*>(fn_2cta), kBaseSlot);
    const int max_blocks_per_sm =
        cached_max_blocks_per_sm(reinterpret_cast<const void*>(fn_2cta), 320, kBaseSlot);
    const int max_co_resident_2 = std::min<int>(kArrivalStride, max_blocks_per_sm * sms);
    if (call->rows_or_count <= max_co_resident_2) {
      return launch_pdl(
          fn_2cta,
          dim3(static_cast<unsigned>(call->rows_or_count), 1, 1),
          dim3(320, 1, 1),
          stream,
          f, res, w, g, ho, xo, co, so,
          call->unicast, call->multicast, call->local,
          call->rank, call->rows_or_count, call->eps, kArrivalStride, flags);
    }
  }

  const int max_ts_grid = std::min<int>(kTwoShotMaxCtas, sms);
  const int grid = static_cast<int>(
      std::min<int64_t>(call->rows_or_count, static_cast<int64_t>(max_ts_grid)));

  const bool use_twoshot_lamport = tsl_fits_ring && (max_r_rows <= grid);
  if (use_twoshot_lamport) {
    auto* fn_tsl = &dsv41_ar_hc_twoshot_lamport<NRanks, WriteHOut, DoNorm, DoQuant>;
    ensure_max_shared_carveout(reinterpret_cast<const void*>(fn_tsl), 9 + kBaseSlot);
    return launch_pdl(
        fn_tsl,
        dim3(static_cast<unsigned>(grid), 1, 1),
        dim3(640, 1, 1),
        stream,
        f, res, w, g, ho, xo, co, so,
        call->unicast, call->multicast, call->local,
        call->rank, call->rows_or_count, call->eps, kArrivalStride, flags);
  }

  auto* fn_ts = &dsv41_ar_hc_twoshot<NRanks, WriteHOut, DoNorm, DoQuant>;
  ensure_max_shared_carveout(reinterpret_cast<const void*>(fn_ts), 18 + kBaseSlot);
  auto* mc_flag =
      reinterpret_cast<uint64_t*>(static_cast<char*>(call->multicast) + kTwoShotFlagOffset);
  auto* uc_flag =
      reinterpret_cast<uint64_t*>(static_cast<char*>(call->unicast) + kTwoShotFlagOffset);
  auto* state =
      reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kTwoShotLocalOffset);
  return launch_pdl(
      fn_ts,
      dim3(static_cast<unsigned>(grid), 1, 1),
      dim3(640, 1, 1),
      stream,
      f, res, w, g, ho, xo, co, so,
      uc_ts, mc_ts, mc_flag, uc_flag, state,
      call->rank, call->rows_or_count, call->eps, kArrivalStride, flags);
}

template <bool WriteHOut, bool DoNorm, bool DoQuant>
cudaError_t dispatch_hc_ranks(
    const evoserve_dsv41_lamport_call* call,
    int sms,
    int32_t flags,
    cudaStream_t stream) {
  if (call->ranks == 4) {
    return dispatch_hc_mode<4, WriteHOut, DoNorm, DoQuant>(call, sms, flags, stream);
  }
  if (call->ranks == 2) {
    return dispatch_hc_mode<2, WriteHOut, DoNorm, DoQuant>(call, sms, flags, stream);
  }
  return dispatch_hc_mode<8, WriteHOut, DoNorm, DoQuant>(call, sms, flags, stream);
}

template <int NRanks>
cudaError_t dispatch_ar_chunk(
    const evoserve_dsv41_lamport_call* call,
    int64_t u4_off,
    int64_t chunk_u4,
    int max_grid,
    void* uc_base,
    void* mc_base,
    uint64_t* mc_flag,
    uint64_t* uc_flag,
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
      x, uc_base, mc_base, mc_flag, uc_flag, lstate,
      call->rank, chunk_u4, kArrivalStride);
}

template <int NRanks>
cudaError_t dispatch_argmax(
    const evoserve_dsv41_lamport_call* call,
    int max_grid,
    void* uc_base,
    void* mc_base,
    uint64_t* mc_flag,
    uint64_t* uc_flag,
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
      lb, out, uc_base, mc_base, mc_flag, uc_flag, lstate,
      call->rank, call->rows_or_count, call->vocab, kArrivalStride);
}

template <int NRanks>
cudaError_t dispatch_allgather_i32(
    const evoserve_dsv41_lamport_call* call,
    int64_t n_u4,
    int sms,
    void* uc_base,
    void* mc_base,
    uint64_t* mc_flag,
    uint64_t* uc_flag,
    uint64_t* lstate,
    cudaStream_t stream) {
  const auto* local_in = static_cast<const int32_t*>(call->f);
  auto* out = static_cast<int32_t*>(call->h_out);
  const int min_grid = std::min<int>(64, sms);
  const int max_grid = std::min<int>(kArrivalStride, sms);
  int grid = static_cast<int>((n_u4 + 255) / 256);
  if (grid < min_grid) grid = min_grid;
  if (grid > max_grid) grid = max_grid;
  return launch_pdl(
      dsv41_lamport_allgather_i32<NRanks>,
      dim3(static_cast<unsigned>(grid), 1, 1),
      dim3(256, 1, 1),
      stream,
      local_in, out, uc_base, mc_base, mc_flag, uc_flag, lstate,
      call->rank, n_u4, kArrivalStride);
}

int32_t launch_impl(evoserve_dsv41_lamport_call* call, cudaStream_t stream) {
  call->error[0] = '\0';

  if (call->ranks != 2 && call->ranks != 4 && call->ranks != 8) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport supports ranks in {2, 4, 8}");
  }
  if (call->rank < 0 || call->rank >= call->ranks) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport invalid rank");
  }
  if (call->unicast == nullptr || call->multicast == nullptr || call->local == nullptr) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport null multicast window pointer");
  }
  if (call->rows_or_count <= 0) return 0;

  const int sms = cached_sm_count();
  const int max_co_resident_2 = std::min<int>(kArrivalStride, 2 * sms);
  const int64_t base_op = call->op & kOpMask;
  const int64_t flags64 = call->op & ~kOpMask;
  if ((flags64 & ~kAllFlagsMask) != 0) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport unknown op flag");
  }
  const int32_t flags = static_cast<int32_t>(flags64);
  cudaError_t st = cudaSuccess;

  if (base_op == 0 || base_op == 3 || base_op == 4) {
    if (call->region_bytes < static_cast<int64_t>(kDataLamportEnd) ||
        call->local_bytes < static_cast<int64_t>(kTwoShotLocalEnd)) {
      return fail_msg(
          call->error, sizeof(call->error),
          "dsv41_lamport fused HC ops require >= 56 MiB multicast region and >= 2816 B local state");
    }
    const int64_t bytes = call->rows_or_count * 5120 * 2;
    if (bytes > kTwoShotBytes) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport fused HC payload exceeds 24 MiB two-shot capacity");
    }
    if (call->f == nullptr || call->residual == nullptr || call->weights == nullptr) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport fused HC null input pointer");
    }
    if (!is_aligned_16(call->f) || !is_aligned_16(call->residual)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport fused HC requires 16-byte aligned inputs");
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
      st = dispatch_hc_ranks<true, true, true>(call, sms, flags, stream);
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
      st = dispatch_hc_ranks<false, true, false>(call, sms, flags, stream);
    } else {
      if ((flags64 & kFlagSwizzleScales) != 0) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=4 does not support swizzle_scales flag");
      }
      if (call->h_out == nullptr || !is_aligned_16(call->h_out)) {
        return fail_msg(call->error, sizeof(call->error),
                        "dsv41_lamport op=4 requires non-null 16-byte aligned h_out");
      }
      st = dispatch_hc_ranks<true, false, false>(call, sms, flags, stream);
    }
  } else if (base_op == 1) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=1 rejects op flags");
    }
    if (call->region_bytes < static_cast<int64_t>(kDataLamportEnd) ||
        call->local_bytes < static_cast<int64_t>(kDataLocalEnd)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=1 requires >= 56 MiB multicast region and >= 2304 B local state");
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
    auto* mc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->multicast) + kDataInitFlagOffset);
    auto* uc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->unicast) + kDataInitFlagOffset);
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kDataLocalOffset);

    const int64_t total_u4 = call->rows_or_count >> 3;
    const int64_t max_u4 = (kDataSlotBytes / call->ranks) >> 4;
    const int64_t n_chunks = (total_u4 + max_u4 - 1) / max_u4;
    const int64_t chunk_cap = (total_u4 + n_chunks - 1) / n_chunks;
    for (int64_t off = 0; off < total_u4 && st == cudaSuccess; off += chunk_cap) {
      const int64_t cur = std::min<int64_t>(chunk_cap, total_u4 - off);
      if (call->ranks == 4) {
        st = dispatch_ar_chunk<4>(call, off, cur, max_co_resident_2, uc_base, mc_base, mc_flag,
                                  uc_flag, lstate, stream);
      } else if (call->ranks == 2) {
        st = dispatch_ar_chunk<2>(call, off, cur, max_co_resident_2, uc_base, mc_base, mc_flag,
                                  uc_flag, lstate, stream);
      } else {
        st = dispatch_ar_chunk<8>(call, off, cur, max_co_resident_2, uc_base, mc_base, mc_flag,
                                  uc_flag, lstate, stream);
      }
    }
  } else if (base_op == 2) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=2 rejects op flags");
    }
    if (call->region_bytes < static_cast<int64_t>(kArgmaxLamportEnd) ||
        call->local_bytes < static_cast<int64_t>(kArgmaxLocalEnd)) {
      return fail_msg(
          call->error, sizeof(call->error),
          "dsv41_lamport op=2 requires >= 57.875 MiB multicast region and >= 2560 B local state");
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
    auto* mc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->multicast) + kArgmaxInitFlagOffset);
    auto* uc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->unicast) + kArgmaxInitFlagOffset);
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kArgmaxLocalOffset);

    if (call->ranks == 4) {
      st = dispatch_argmax<4>(call, max_co_resident_2, uc_base, mc_base, mc_flag, uc_flag, lstate,
                              stream);
    } else if (call->ranks == 2) {
      st = dispatch_argmax<2>(call, max_co_resident_2, uc_base, mc_base, mc_flag, uc_flag, lstate,
                              stream);
    } else {
      st = dispatch_argmax<8>(call, max_co_resident_2, uc_base, mc_base, mc_flag, uc_flag, lstate,
                              stream);
    }
  } else if (base_op == 5) {
    if (flags != 0) {
      return fail_msg(call->error, sizeof(call->error), "dsv41_lamport op=5 rejects op flags");
    }
    if (call->region_bytes < static_cast<int64_t>(kDataLamportEnd) ||
        call->local_bytes < static_cast<int64_t>(kDataLocalEnd)) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=5 requires >= 56 MiB multicast region and >= 2304 B local state");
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
    const int64_t max_u4 = (kDataSlotBytes / call->ranks) >> 4;
    if (n_u4 > max_u4) {
      return fail_msg(call->error, sizeof(call->error),
                      "dsv41_lamport op=5 shard exceeds 8 MiB data-ring slot capacity");
    }

    void* uc_base = static_cast<char*>(call->unicast) + kDataLamportOffset;
    void* mc_base = static_cast<char*>(call->multicast) + kDataLamportOffset;
    auto* mc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->multicast) + kDataInitFlagOffset);
    auto* uc_flag =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->unicast) + kDataInitFlagOffset);
    auto* lstate =
        reinterpret_cast<uint64_t*>(static_cast<char*>(call->local) + kDataLocalOffset);

    if (call->ranks == 4) {
      st = dispatch_allgather_i32<4>(
          call, n_u4, sms, uc_base, mc_base, mc_flag, uc_flag, lstate, stream);
    } else if (call->ranks == 2) {
      st = dispatch_allgather_i32<2>(
          call, n_u4, sms, uc_base, mc_base, mc_flag, uc_flag, lstate, stream);
    } else {
      st = dispatch_allgather_i32<8>(
          call, n_u4, sms, uc_base, mc_base, mc_flag, uc_flag, lstate, stream);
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

extern "C" int32_t evoserve_launch(evoserve_dsv41_lamport_call* call, void* raw_stream) {
  if (call == nullptr) return 1;
  try {
    return launch_impl(call, static_cast<cudaStream_t>(raw_stream));
  } catch (const std::exception& e) {
    return fail_msg(call->error, sizeof(call->error), e.what());
  } catch (...) {
    return fail_msg(call->error, sizeof(call->error), "dsv41_lamport threw an unknown exception");
  }
}
