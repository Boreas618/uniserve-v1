// SPDX-License-Identifier: Apache-2.0
//
// The layer chain's scratch layout and small device helpers (`chain.cu`).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include "tc.cuh"
#include "weights.cuh"
#include <hlse_device_ops.cuh>
#include "hlse_pdl.h"

namespace gdn {
using namespace tc;

constexpr float RMS_EPS = 1e-6f;

// Token-major accumulator row for main-chain stages: acc[token * ACC_STRIDE + offset + row], each
// stage's rows from a multiple of 32 floats (the 324 rows of a down projection, the 2560 of the out
// projection, the router's ROUTER_ROWS, the experts' 2560). `inproj` writes into its own contiguous
// region of `snap_scratch` (`INPROJ_STRIDE`, its rows rounded up to 32 floats so a token's row is
// 128-byte aligned for `bulk_g2s` in `k_gdn`) so `k_snap` (part 2) and `tail` (part 3) touch
// completely disjoint scratch buffers.
constexpr int round32(int n) { return (n + 31) / 32 * 32; }
constexpr int A_DOWN1 = 0, A_OUT = 352, A_DOWN2 = 2912, A_ROUTER = 3264, A_EXP = A_ROUTER + round32(ROUTER_ROWS);
constexpr int ACC_STRIDE = A_EXP + HIDDEN;
constexpr int INPROJ_STRIDE = round32(INPROJ_ROWS);

// The MoE input of a token quantized to NVFP4: [1280 B of E2M1 codes][160 block scales].
constexpr int EXP_N = 16;              // tokens per expert job
constexpr int XQ_ROW = HIDDEN / 2 + HIDDEN / 16;

// Shared partial-reduction / routed-expert buffer: never live for both at once.
// - k_gemm split-K partials: <= NSM_MAX (256) * TG * 128 * NW * 4 B (max 24 MiB for down at T<64,
//   16 MiB for all other GEMMs with NW <= 128).
// - k_expert deterministic routed outputs: T <= 16 -> <= 16 * NPART * 10 * 2560 * 4 B (at most
//   4.7 MiB); T > 16 -> <= 256 * 10 * 2560 * 4 B (25.0 MiB).
constexpr uint64_t PART_BYTES = (uint64_t)T_MAX * TOPK * HIDDEN * 4;

// The main-chain scratch of one call (`call->scratch`), used by parts 0, 1, and 3.
struct Layout {
  uint64_t h1, x1op, x2op, inj1, lowop, bin1op, bin2op, oop, attn, shop, gsh;
  uint64_t list_tok, list_w, list_slot, sel, selw, sela, xq;
  uint64_t cnt, acc, part, total;
};
constexpr Layout make_layout() {
  Layout L{};
  uint64_t at = 0;
  auto take = [&](uint64_t bytes) constexpr { uint64_t r = at; at += (bytes + 4095) / 4096 * 4096; return r; };
  const uint64_t T = T_MAX;
  L.h1 = take(T * HC * HIDDEN * 2);
  L.x1op = take(T * HC * HIDDEN * 2);
  L.x2op = take(T * HC * HIDDEN * 2);
  L.inj1 = take(T * 4 * 2);
  L.lowop = take(T * HC_RANK * 2);                 // silu(low / 4) in bf16, operand layout [token tile][40][M][16 B]
  L.bin1op = take(T * HIDDEN * 2);
  L.bin2op = take(T * HIDDEN * 2);
  L.oop = take(T * Z_DIM * 2);
  L.attn = take(T * HIDDEN * 2);
  L.shop = take(T * ED * 2);                       // shared expert's intermediate, operand layout [ED / 8][N][16 B]
  L.gsh = take(T * 4);                             // shared expert's gate per token
  L.list_tok = take((uint64_t)NE * T * 4);         // per expert: its tokens
  L.list_w = take((uint64_t)NE * T * 4);           // and their routing weights
  L.list_slot = take((uint64_t)NE * T * 4);        // and each pick's deterministic (token * TOPK + slot) index
  L.sel = take(T * TOPK * 4);                      // per token: its experts
  L.selw = take(T * TOPK * 4);                     // their routing weights times the experts' output scales
  L.sela = take(T * TOPK * 8);                     // the experts' GEMM1 output scales (gate, up)
  L.xq = take(T * XQ_ROW);
  L.cnt = take(NE * 4);                            // tokens per expert; cleared with what follows it
  L.acc = take(T * ACC_STRIDE * 4);
  L.part = take(PART_BYTES);                       // deterministic split-K partials / routed-expert outputs
  L.total = at;
  return L;
}
constexpr Layout kL = make_layout();
static_assert(RANKS != 4 || kL.total == 55754752, "sync Layout::of in gdn.rs (and test_fused_gdn_layer_kernel.py)");
static_assert(RANKS != 8 || kL.total == 55156736, "sync Layout::of in gdn.rs");

// The snapshot handoff scratch (`call->snap_scratch`), written by part 1 (`inproj`, `k_gdn`) and
// consumed by part 2 (`k_snap`) concurrently with part 3 (`tail`).
struct SnapLayout {
  uint64_t inproj, dscal, ddl, snk, flags, total;
};
constexpr SnapLayout make_snap_layout() {
  SnapLayout S{};
  uint64_t at = 0;
  auto take = [&](uint64_t bytes) constexpr { uint64_t r = at; at += (bytes + 4095) / 4096 * 4096; return r; };
  const uint64_t T = T_MAX, U = (uint64_t)T_MAX * VH;
  S.inproj = take(T * INPROJ_STRIDE * 4);          // in-projection sums [T][INPROJ_STRIDE] fp32
  S.dscal = take(U * 8 * 4);                       // per unit: decay[4 positions], beta[4 positions]
  S.ddl = take(U * HD * 16);                       // per unit and state row: the delta-rule update of each position
  S.snk = take(U * SPAN_MAX * HD * 4);             // per unit: its positions' normalized keys
  S.flags = take(64);                              // [2]: the snapshot kernel's claim counter
  S.total = at;
  return S;
}
constexpr SnapLayout kS = make_snap_layout();
static_assert(RANKS != 4 || kS.total == 16912384, "sync Layout::of in gdn.rs (and test_fused_gdn_layer_kernel.py)");
static_assert(RANKS != 8 || kS.total == 8474624, "sync Layout::of in gdn.rs");

// ---------------------------------------------------------------------------------------------
// Tensor-memory allocation without giving up the allocation permit (warp-wide).
__device__ __forceinline__ void tmem_alloc_keep(uint32_t* dst_smem, uint32_t ncols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(dst_smem)), "r"(ncols) : "memory");
}
// Every chain kernel keeps the SM's tensor-memory allocation permit until its dependency wait returns and releases
// it then (warp 0, a warp-wide instruction). While a CTA holds the permit no other CTA of a kernel that uses tensor
// memory is placed on its SM, so each kernel of the chain gets exactly one CTA per SM, placed when its predecessor
// starts its main phase: it stages its weights beside it and never shares the SM with a second CTA of its own kernel.
// Stage hand-over. A kernel waits for its predecessor with griddepcontrol.wait: only warp 0 executes it, the other
// warps park on the CTA barrier and are released together; warp 0 then gives up the tensor-memory allocation permit
// (see above). Before its dependency wait a kernel reads only the packed weights, which it declares
// (`HLSE_PDL_CONSTANT`), and writes nothing to global memory: a kernel launched with programmatic dependence may
// start while its predecessor, and kernels before that one, still run, and their writes are visible only after the
// wait. Everything a kernel clears or reads of the step (the call's inputs, the states and their pages, the scratch)
// follows its wait, with ordinary coherent loads. The call's first kernel is launched without programmatic
// dependence (`Runner::go`): it starts only once everything before it on the stream is complete, so it has no wait
// (`Dependent = false`) and loads the call's inputs at once (`k_combine<G, true>`).
// `Sync::mine`: a counter the stage's CTAs add one to once each is done (`stage_done`), which a later stage polls
// after its own wait when it must also see a stage other than its predecessor complete (`ArP::exp_done`).
struct Sync { uint32_t* mine; };
__device__ __forceinline__ void pdl_launch() {
  asm volatile("" ::: "memory");
  hlse::pdl_trigger();
  asm volatile("" ::: "memory");
}
template <bool Dependent = true>
__device__ __forceinline__ void pdl_wait() {
  if (threadIdx.x < 32) {
    if constexpr (Dependent) {
      asm volatile("" ::: "memory");
      hlse::pdl_wait();
    }
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  __syncthreads();
}
// The stage's outputs are written (every thread is past its stores): tell the stage that polls `mine`.
// The fence makes this thread's writes visible to every SM first: without it the counter overtakes data, even
// data issued earlier by the same processing block of the SM. It takes about 0.3 us.
__device__ __forceinline__ void stage_done(const Sync& sy) {
  if (!sy.mine) return;
  asm volatile("fence.sc.gpu;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("red.global.add.u32 [%0], 1;" :: "l"(sy.mine) : "memory");
}
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

// Thread-block clusters. A cluster's CTAs are resident together by construction of the launch (no CTA of it waits for
// one that is not placed yet), so they may meet at a barrier and read each other's shared memory.
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// Every thread of the cluster: the shared-memory writes before it are visible to every CTA of the cluster after it,
// and no CTA leaves it before all have reached it (so a CTA's shared memory outlives the other CTAs' reads of it
// that precede their arrival).
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// The float at `local`'s offset in the shared memory of the cluster's CTA `rank`.
__device__ __forceinline__ float ld_cluster(const float* local, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
  return v;
}

// bf16 in registers
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
// two floats to bf16 (round to nearest even), a in the low half
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float bfr(float x) { return bf_lo(pack_bf2(x, x)); }  // round through bf16
__device__ __forceinline__ uint16_t f2bf(float x) { return (uint16_t)(pack_bf2(x, x) & 0xFFFF); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
#define UNPACK8(V_, F_) do { F_[0] = bf_lo((V_).x); F_[1] = bf_hi((V_).x); F_[2] = bf_lo((V_).y); F_[3] = bf_hi((V_).y); \
                              F_[4] = bf_lo((V_).z); F_[5] = bf_hi((V_).z); F_[6] = bf_lo((V_).w); F_[7] = bf_hi((V_).w); } while (0)
#define PACK8(F_) make_uint4(pack_bf2(F_[0], F_[1]), pack_bf2(F_[2], F_[3]), pack_bf2(F_[4], F_[5]), pack_bf2(F_[6], F_[7]))

__device__ __forceinline__ float sigmoidf_(float x) { return hlse::sigmoid_f32(x); }
// sigmoid(x) = 0.5 tanh(x / 2) + 0.5 with one approximate-tanh operation (relative error about 2^-11): for values
// that are rounded to bf16 right after
__device__ __forceinline__ float sigmoid_fast(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float siluf_(float x) { return hlse::silu_f32(x); }

__device__ __forceinline__ void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// E2M1 codes of two values (round to nearest even, saturating): lo in bits 0-3, hi in bits 4-7
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u32.u8 %0, t;\n}" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// E2M1 code exactly as the reference rounds: the count of strict bounds exceeded (ties go down in magnitude)
__device__ __forceinline__ uint32_t e2m1_ref(float x) {
  const float a = fabsf(x);
  const uint32_t m = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
  return m | ((x < 0.f) ? 8u : 0u);
}
// Exact reference E2M1 quantization (true IEEE division, ties toward zero) for bit-exact parity
// with the reference and prior live generation across both k_route and k_expert epilogue 1.
__device__ __forceinline__ float q_inv(float denom) { return denom; }
__device__ __forceinline__ uint32_t q_code1(float lo, float d) { return e2m1_ref(lo / d); }
__device__ __forceinline__ uint32_t q_code2(float lo, float hi, float d) { return e2m1_ref(lo / d) | (e2m1_ref(hi / d) << 4); }
__device__ __forceinline__ float q_inv_fast(float denom) { return denom; }
__device__ __forceinline__ uint32_t q_code2_fast(float lo, float hi, float d) { return e2m1_ref(lo / d) | (e2m1_ref(hi / d) << 4); }
// saturating round-to-nearest-even float -> E4M3 (x >= 0)
__device__ __forceinline__ uint8_t e4m3_byte(float x) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
  return (uint8_t)(r & 0xFF);
}
__device__ __forceinline__ float e4m3_float(uint8_t b) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)b));
  return __half2float(__ushort_as_half((unsigned short)(h2 & 0xFFFF)));
}
__device__ __forceinline__ void tmem_ld1u(uint32_t taddr, uint32_t& r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(r) : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld8u(uint32_t taddr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(taddr));
}

// An accumulator slice to clear: `rows` floats from `base` for each of T tokens, `stride` floats apart. A kernel
// clears the slices of kernels after it (their additions come after this kernel completes), each CTA its share,
// in whole 16-byte stores: the lines are then in L2 for the additions, whatever else evicted them since. It clears
// them after its dependency wait (see the stage hand-over).
// Issue-loop forms. A lone thread runs about one scalar instruction every 4 ns while the tensor cores take 21 to
// 35 ns for an MMA, so an issue loop must not rebuild descriptors: these take the low word of a no-swizzle
// descriptor (dlo(): start address and leading byte offset, each >> 4) and supply the constant high word
// (stride 128 between 8-row groups, version 1); advancing an operand is one add on the low word.
__device__ __forceinline__ void mma_bf16_lo(uint32_t d_tmem, uint32_t alo, uint32_t blo, uint32_t idesc, uint32_t accumulate) {
  asm volatile("{\n .reg .pred p;\n .reg .b64 a, b;\n setp.ne.b32 p, %4, 0;\n mov.b64 a, {%1, 16392};\n mov.b64 b, {%2, 16392};\n"
               " tcgen05.mma.cta_group::1.kind::f16 [%0], a, b, %3, p;\n}"
               :: "r"(d_tmem), "r"(alo), "r"(blo), "r"(idesc), "r"(accumulate) : "memory");
}
__device__ __forceinline__ void mma_nvf4_lo(uint32_t d_tmem, uint32_t alo, uint32_t blo, uint32_t idesc, uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate) {
  asm volatile("{\n .reg .pred p;\n .reg .b64 a, b;\n setp.ne.b32 p, %4, 0;\n mov.b64 a, {%1, 16392};\n mov.b64 b, {%2, 16392};\n"
               " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, b, %3, [%5], [%6], p;\n}"
               :: "r"(d_tmem), "r"(alo), "r"(blo), "r"(idesc), "r"(accumulate), "r"(sfa_tmem), "r"(sfb_tmem) : "memory");
}
__device__ __forceinline__ void tmem_cp_lo(uint32_t taddr, uint32_t lo) {   // 32 rows x 16 B from shared memory at lo << 4
  asm volatile("{\n .reg .b64 d;\n mov.b64 d, {%1, 16392};\n tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], d;\n}" :: "r"(taddr), "r"(lo) : "memory");
}

// registers -> TMEM: 32 lanes x 32 bit (whole warp)
__device__ __forceinline__ void tmem_st1u(uint32_t taddr, uint32_t r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(taddr), "r"(r) : "memory");
}
__device__ __forceinline__ void tmem_st8u(uint32_t taddr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(taddr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]) : "memory");
}
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

struct Zero { float* base; int rows, stride, T; };
// The CTA's share, by `workers` of its threads (`worker` this thread's index among them): a kernel whose thread 0
// issues the tensor-core work right after the wait leaves the clearing to its other warps.
__device__ __forceinline__ void zero_slice(const Zero& z, int worker = threadIdx.x, int workers = blockDim.x) {
  if (!z.base) return;
  const int nv = z.rows / 4, total = z.T * nv;
  const int i0 = (int)((long long)blockIdx.x * total / gridDim.x), i1 = (int)((long long)(blockIdx.x + 1) * total / gridDim.x);
  for (int i = i0 + worker; i < i1; i += workers) {
    const int t = i / nv, v = i - t * nv;
    *reinterpret_cast<float4*>(z.base + (size_t)t * z.stride + v * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

// Per-kernel time stamps for development. Layout per kernel id (TRACE_KSTRIDE uint64):
//   [cta][4] = {SM id + 1, start, past the dependency wait, end}, then 16 probes of CTA 0.
struct Trace { uint64_t* p; int id; };
constexpr int TRACE_CTAS = 256, TRACE_KSTRIDE = TRACE_CTAS * 4 + 16;
#ifdef GDN_TRACE
__device__ __forceinline__ uint64_t* trace_row(const Trace& t) { return t.p + (size_t)t.id * TRACE_KSTRIDE + blockIdx.x * 4; }
__device__ __forceinline__ void trace_start(const Trace& t) {
  if (t.p && threadIdx.x == 0) { uint32_t sm; asm volatile("mov.u32 %0, %smid;" : "=r"(sm)); uint64_t* r = trace_row(t); r[0] = sm + 1; r[1] = gtime(); }
}
__device__ __forceinline__ void trace_wait(const Trace& t) { if (t.p && threadIdx.x == 0) trace_row(t)[2] = gtime(); }
__device__ __forceinline__ void trace_end(const Trace& t) { if (t.p && threadIdx.x == 0) trace_row(t)[3] = gtime(); }
__device__ __forceinline__ void probe(const Trace& t, int k) {
  if (t.p && threadIdx.x == 0 && blockIdx.x == 0) t.p[(size_t)t.id * TRACE_KSTRIDE + TRACE_CTAS * 4 + k] = gtime();
}
#else
__device__ __forceinline__ void trace_start(const Trace&) {}
__device__ __forceinline__ void trace_wait(const Trace&) {}
__device__ __forceinline__ void trace_end(const Trace&) {}
__device__ __forceinline__ void probe(const Trace&, int) {}
#endif

}  // namespace gdn
