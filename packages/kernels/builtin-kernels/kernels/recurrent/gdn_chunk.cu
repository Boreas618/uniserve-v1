// SPDX-License-Identifier: Apache-2.0
//
// The gated delta rule of a packed step (a prompt chunk, any mix of rows), in one kernel: the
// chunked form whose WY factors, state update and output a CTA computes chunk after chunk with
// the head's state held on chip, the mechanism of FlashInfer's SM100 `chunk_gated_delta_rule`
// (`gdn_kernels/blackwell/gated_delta_net_chunked.py`), which vLLM selects on sm_100.
//
// Per value head `h` (key head `h / (VALUE_HEADS / KEY_HEADS)`) and token `t`:
//
//     g = −exp(A_log[h]) · softplus(a[t, h] + dt_bias[h]),   β = sigmoid(b[t, h])
//     q̂ = q · rsqrt(Σq² + 1e-6),   k̂ = k · rsqrt(Σk² + 1e-6)
//     S ← exp(g) · S;   S ← S + k̂ ⊗ β (v − k̂ᵀS);   o = scale · q̂ᵀS
//
// with `S` the head's `[key_dim, value_dim]` state, kept as it is (`VALUE_ROWS` 0) or
// transposed (`VALUE_ROWS` 1) in the state's element type. With `NORM` set the kernel also
// applies the gated output norm of `gated_rms_norm.py`:
// `y = o · rsqrt(mean(o²) + eps) · w · act(z)`, `act` sigmoid or `z · sigmoid(z)`.
//
// The page and row contract is `gated_delta_rule.py`'s: `state_ptr` is the field's view of the
// whole device arena, a page column holds byte offsets read as `int64_t` (negative: no page),
// row `r` advances by the first `queries[r]` tokens of its span `offsets[r] .. offsets[r + 1]`,
// at positions `start .. end` (`end = seq_lens[r]`), from a zero state at position zero and
// from its page's state otherwise; the page keeps the state after the last token, and the page
// `checkpoint_pages[r]` the state after position `checkpoints[r]` when `start < checkpoints[r]
// ≤ end`. A row of no page is padding: zero outputs, no state.
//
// Algorithm. A row's tokens are cut into segments at absolute multiples of `kChunk` and at its
// checkpoint, so every checkpoint ends a segment. A segment's 64 lanes are the positions of its
// aligned block; lanes outside the segment carry zero q, k, v, β and a zero log decay, so they
// pass the state through. With `Γ` the segment's cumulative log decay (`Γ_last` its last lane's)
// and `γ = exp(Γ)`:
//
//     M = strictly_lower(β_i · exp(Γ_i − Γ_j) · k̂_i·k̂_j),   T = (I + M)⁻¹
//     U = T diag(β) (V − γ ⊙ K̂S)
//     O = scale · γ ⊙ Q̂S + lower(scale · exp(Γ_i − Γ_j) · q̂_i·k̂_j) U
//     S ← exp(Γ_last) S + K̂ᵀ (exp(Γ_last − Γ) ⊙ U)
//
// A row of one new token runs the FP32 recurrence above instead, as every step that advances a
// request by one token does (the decode kernels), so a request's numbers depend on its own
// advance and not on the rows beside it.
//
// One CTA of four warps owns `kBlockV = 32` value columns of one value head of one row and
// carries its `[key_dim, 32]` FP32 state in registers across the row's segments: warp `w` holds
// key rows `32w .. 32w + 32` as the accumulator fragments of the state product. Q, K and V of
// the next segment are copied into shared memory (`cp.async`) while the current one computes.
// With `NORM` the `VALUE_DIM / 32` CTAs of a head and row form one thread-block cluster, which
// sums each token's squares over the head's value columns through distributed shared memory.
//
// Precision, product by product, as FlashInfer's SM100 kernel computes them on BF16 or FP16
// activations (the activation type is the operand type `elem_t`):
// - q̂ and k̂ are normalized in FP32 and rounded to `elem_t`; the gates, the cumulative log decay
//   and every decay factor are FP32.
// - K̂K̂ᵀ and Q̂K̂ᵀ: `elem_t` operands, FP32 accumulation. M and the scaled scores
//   `scale · exp(Γ_i − Γ_j) · Q̂K̂ᵀ` are formed in FP32 and rounded to `elem_t`.
// - T = (I + M)⁻¹: each 8 × 8 diagonal block by forward substitution in FP32, rounded to
//   `elem_t`; then the 8 → 16, 16 → 32 and 32 → 64 block merges X_10 = −(X_11 M_10) X_00 as
//   `elem_t` products with FP32 accumulation and `elem_t` intermediates; T diag(β) is formed in
//   FP32 and rounded to `elem_t`.
// - K̂S and Q̂S: the FP32 state rounded to `elem_t` as the operand, FP32 accumulation. γ ⊙ K̂S is
//   rounded to `elem_t` and subtracted from V, rounded to `elem_t`; γ · scale ⊙ Q̂S stays FP32.
// - U = T diag(β) (…): FP32 accumulation, rounded to `elem_t` for the output product, and
//   `exp(Γ_last − Γ) ⊙ U` rounded to `elem_t` for the state product.
// - O accumulates the intra-chunk product onto the FP32 γ · scale ⊙ Q̂S and is rounded to
//   `elem_t`; the norm reads the rounded output and sums its squares in FP32.
// - The state is FP32 throughout: decayed in FP32, the K̂ᵀ(…) product accumulated onto it in
//   FP32, converted to the state's element type only at the page.
// FlashInfer issues these products as tcgen05 MMAs with TMEM accumulators; here they are warp
// MMAs (`mma.sync` m16n8k16) of the same operand and accumulator types, so the values agree up
// to the order of FP32 summation.
//
// The activations, gates and row metadata are read only after `griddepcontrol.wait`, with ordinary
// coherent loads, so they are not `__restrict__`; the model parameters (`a_log`, `dt_bias`, the
// norm weight) are.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef HLSE_DTYPE
#define HLSE_DTYPE 1  // 1 = bf16, 2 = fp16
#endif
#ifndef HLSE_STATE_DTYPE
#define HLSE_STATE_DTYPE 0  // 0 = fp32, 1 = bf16
#endif
#ifndef HLSE_KEY_HEADS
#define HLSE_KEY_HEADS 4
#endif
#ifndef HLSE_VALUE_HEADS
#define HLSE_VALUE_HEADS 8
#endif
#ifndef HLSE_VALUE_DIM
#define HLSE_VALUE_DIM 128
#endif
#ifndef HLSE_VALUE_ROWS
#define HLSE_VALUE_ROWS 0
#endif
#ifndef HLSE_NORM
#define HLSE_NORM 0
#endif

namespace {

#if HLSE_DTYPE == 1
using elem_t = __nv_bfloat16;
using elem2_t = __nv_bfloat162;
__device__ __forceinline__ float to_f32(elem_t v) { return __bfloat162float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ elem2_t pack2(float lo, float hi) { return __floats2bfloat162_rn(lo, hi); }
__device__ __forceinline__ float2 unpack2(elem2_t v) { return __bfloat1622float2(v); }
#define GDN_MMA_TYPES "bf16.bf16"
#elif HLSE_DTYPE == 2
using elem_t = __half;
using elem2_t = __half2;
__device__ __forceinline__ float to_f32(elem_t v) { return __half2float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2half(v); }
__device__ __forceinline__ elem2_t pack2(float lo, float hi) { return __floats2half2_rn(lo, hi); }
__device__ __forceinline__ float2 unpack2(elem2_t v) { return __half22float2(v); }
#define GDN_MMA_TYPES "f16.f16"
#else
#error "the chunked gated delta rule multiplies BF16 or FP16 operands"
#endif

#if HLSE_STATE_DTYPE == 0
using state_t = float;
__device__ __forceinline__ float state_to_f32(state_t v) { return v; }
__device__ __forceinline__ state_t state_from_f32(float v) { return v; }
#elif HLSE_STATE_DTYPE == 1
using state_t = __nv_bfloat16;
__device__ __forceinline__ float state_to_f32(state_t v) { return __bfloat162float(v); }
__device__ __forceinline__ state_t state_from_f32(float v) { return __float2bfloat16(v); }
#endif

constexpr int kKeyHeads = HLSE_KEY_HEADS;
constexpr int kValueHeads = HLSE_VALUE_HEADS;
constexpr int kKeyDim = 128;
constexpr int kValueDim = HLSE_VALUE_DIM;
constexpr bool kValueRows = HLSE_VALUE_ROWS != 0;

// The tokens one segment solves at once, the value columns of one CTA, and its warps.
constexpr int kChunk = 64;
constexpr int kBlockV = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
// The CTAs of one head and row: one cluster when the norm sums across them.
constexpr int kBlocksV = kValueDim / kBlockV;

static_assert(kValueHeads % kKeyHeads == 0, "value heads group over key heads");
static_assert(kValueDim % kBlockV == 0 && kBlocksV <= 8, "32-column blocks in a portable cluster");

// Shared-memory row strides in elements: each row is padded by 16 bytes so the eight rows one
// `ldmatrix` reads fall in distinct banks.
constexpr int kKeyStride = kKeyDim + 8;
constexpr int kTokenStride = kChunk + 8;
constexpr int kValueStride = kBlockV + 8;

constexpr float kL2Epsilon = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

struct Shared {
  // The segment's normalized queries and keys and its values, `[token][column]`, double
  // buffered so the next segment's copies land while this one computes.
  alignas(16) elem_t query[2][kChunk][kKeyStride];
  alignas(16) elem_t key[2][kChunk][kKeyStride];
  alignas(16) elem_t value[2][kChunk][kValueStride];
  // The state rounded to the operand type, `[value column][key row]`.
  alignas(16) elem_t state[kBlockV][kKeyStride];
  // M, then T = (I + M)⁻¹ in place, then T diag(β), `[token][token]`.
  alignas(16) elem_t inverse[kChunk][kTokenStride];
  // The scaled, decayed scores `scale · exp(Γ_i − Γ_j) · q̂_i·k̂_j`, `[token][token]`.
  alignas(16) elem_t scores[kChunk][kTokenStride];
  // The 32 × 32 intermediate of the inverse's last merge.
  alignas(16) elem_t merge[32][40];
  // V − γ ⊙ K̂S, then U, then exp(Γ_last − Γ) ⊙ U, `[token][value column]`.
  alignas(16) elem_t fresh[kChunk][kValueStride];
  alignas(16) elem_t corrected[kChunk][kValueStride];
  alignas(16) elem_t carried[kChunk][kValueStride];
  // The segment's cumulative log decay Γ and β, per lane.
  float log_decay[kChunk];
  float beta[kChunk];
  // Per-warp partial column sums of the one-token recurrence.
  float sums[2][kWarps][kBlockV];
  // Per-token partial sums of squares of the CTA's columns, read by the cluster; double
  // buffered so one cluster barrier a segment orders every read before the next write.
  float squares[2][kChunk];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t as_u32(elem2_t v) { return *reinterpret_cast<uint32_t*>(&v); }

// `ldmatrix` of four 8 × 8 tiles of 16-bit elements, plain and transposed.
__device__ __forceinline__ void ldsm(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}
__device__ __forceinline__ void ldsm_t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}

// The A operand (16 × 16) of rows `row0 ..` and columns `k0 ..` of a row-major `[m][k]` tile.
__device__ __forceinline__ void load_a(uint32_t (&a)[4], const elem_t* base, int ld, int row0,
                                       int k0, int lane) {
  ldsm(a, base + (row0 + (lane & 15)) * ld + k0 + ((lane >> 4) << 3));
}

// The A operand (16 × 16) of rows `row0 ..` and columns `k0 ..` of a matrix stored transposed,
// `[k][m]`.
__device__ __forceinline__ void load_a_t(uint32_t (&a)[4], const elem_t* base, int ld, int row0,
                                         int k0, int lane) {
  const int k = k0 + (lane & 7) + ((lane >> 4) << 3);
  const int m = row0 + (((lane >> 3) & 1) << 3);
  ldsm_t(a, base + k * ld + m);
}

// The B operands of two adjacent 8-column tiles (`b[0..1]` columns `n0 ..`, `b[2..3]` columns
// `n0 + 8 ..`) over rows `k0 .. k0 + 16`, of a matrix stored `[n][k]`.
__device__ __forceinline__ void load_b(uint32_t (&b)[4], const elem_t* base, int ld, int k0,
                                       int n0, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  const int k = k0 + (((lane >> 3) & 1) << 3);
  ldsm(b, base + n * ld + k);
}

// The same two B operands of a matrix stored `[k][n]`.
__device__ __forceinline__ void load_b_t(uint32_t (&b)[4], const elem_t* base, int ld, int k0,
                                         int n0, int lane) {
  const int k = k0 + (lane & 7) + (((lane >> 3) & 1) << 3);
  const int n = n0 + ((lane >> 4) << 3);
  ldsm_t(b, base + k * ld + n);
}

// `c += a · b` of one 16 × 8 tile: `elem_t` operands, FP32 accumulation. The accumulator
// fragment of lane `(g, t) = (lane / 4, lane % 4)` is rows `g` and `g + 8`, columns `2t, 2t + 1`.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                    uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." GDN_MMA_TYPES
               ".f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The A operand a pair of 16 × 8 accumulators (columns 0..7 and 8..15) make, rounded to `elem_t`.
__device__ __forceinline__ void as_operand(uint32_t (&a)[4], const float (&lo)[4],
                                           const float (&hi)[4]) {
  a[0] = as_u32(pack2(lo[0], lo[1]));
  a[1] = as_u32(pack2(lo[2], lo[3]));
  a[2] = as_u32(pack2(hi[0], hi[1]));
  a[3] = as_u32(pack2(hi[2], hi[3]));
}

// Stores a 16 × 16 accumulator pair at rows `row0 ..`, columns `col0 ..` of a row-major tile,
// each value multiplied by `sign` and rounded to `elem_t`.
__device__ __forceinline__ void store_tile(elem_t* base, int ld, int row0, int col0,
                                           const float (&c)[2][4], float sign, int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      elem_t* p = base + (row0 + g + 8 * half) * ld + col0 + 8 * nt + 2 * t;
      *reinterpret_cast<elem2_t*>(p) =
          pack2(sign * c[nt][2 * half], sign * c[nt][2 * half + 1]);
    }
  }
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_previous() {
  asm volatile("cp.async.wait_group 1;" ::: "memory");
}

#if HLSE_NORM
// Waits until every CTA of the cluster has passed the same point, the shared-memory writes before
// it visible to the reads after it in every CTA.
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// The float at `local` in the shared memory of the cluster's CTA `rank`.
__device__ __forceinline__ float load_cluster(const float* local, uint32_t rank) {
  float value;
  asm volatile(
      "{ .reg .u32 remote; mapa.shared::cluster.u32 remote, %1, %2; "
      "ld.shared::cluster.f32 %0, [remote]; }"
      : "=f"(value)
      : "r"(smem_u32(local)), "r"(rank)
      : "memory");
  return value;
}
#endif

// The element of `state_ptr` at which the page at byte offset `page` starts: every page is
// 256-byte aligned, so the division is exact.
__device__ __forceinline__ int64_t page_elements(int64_t page) {
  return page / static_cast<int64_t>(sizeof(state_t));
}

// `(g, β)` of one token's gate projections for the head's `−exp(A_log)` and `dt_bias`.
__device__ __forceinline__ float2 decay_and_step(float a, float b, float neg_exp_a_log,
                                                 float dt_bias) {
  const float x = a + dt_bias;
  // `log(1 + exp(x))` without overflow; above the threshold torch returns `x` itself.
  const float softplus =
      x > kSoftplusThreshold ? x : fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
  return make_float2(neg_exp_a_log * softplus, 1.0f / (1.0f + expf(-b)));
}

#if HLSE_NORM
// The norm's gate: `sigmoid(z)`, or `z · sigmoid(z)`.
__device__ __forceinline__ float gate_of(float z, bool sigmoid_gate) {
  const float opened = 1.0f / (1.0f + expf(-z));
  return sigmoid_gate ? opened : z * opened;
}
#endif

// The offset of state element `(key row d, value column v)` in a head's matrix.
__device__ __forceinline__ int64_t state_index(int d, int v) {
  return kValueRows ? static_cast<int64_t>(v) * kKeyDim + d
                    : static_cast<int64_t>(d) * kValueDim + v;
}

// The thread's 32 state elements: `st[mt][nt][c]` is key row `32w + 16mt + g + 8(c / 2)`, value
// column `8nt + 2t + c % 2` of the CTA's block.
struct StateFragment {
  float st[2][4][4];
};

__device__ __forceinline__ int fragment_row(int warp, int mt, int c, int lane) {
  return 32 * warp + 16 * mt + (lane >> 2) + 8 * (c >> 1);
}
__device__ __forceinline__ int fragment_column(int nt, int c, int lane) {
  return 8 * nt + 2 * (lane & 3) + (c & 1);
}

__device__ __forceinline__ void load_state(StateFragment& s, const state_t* head_ptr, int v_base,
                                           int warp, int lane) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        s.st[mt][nt][c] = state_to_f32(head_ptr[state_index(
            fragment_row(warp, mt, c, lane), v_base + fragment_column(nt, c, lane))]);
}

__device__ __forceinline__ void store_state(const StateFragment& s, state_t* head_ptr, int v_base,
                                            int warp, int lane) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        head_ptr[state_index(fragment_row(warp, mt, c, lane),
                             v_base + fragment_column(nt, c, lane))] =
            state_from_f32(s.st[mt][nt][c]);
}

// Writes the state, rounded to the operand type, as the `[value column][key row]` B operand of
// the K̂S and Q̂S products.
__device__ __forceinline__ void stage_state(const StateFragment& s, Shared& sh, int warp,
                                            int lane) {
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        sh.state[fragment_column(nt, c, lane)][fragment_row(warp, mt, c, lane)] =
            from_f32(s.st[mt][nt][c]);
}

// A segment of a row: the aligned block `base .. base + kChunk` and its lanes `lo .. hi`.
struct Segment {
  int32_t base;
  int32_t lo;
  int32_t hi;
};

// The segment starting at position `pos` of a row ending at `end` with checkpoint `checkpoint`.
__device__ __forceinline__ Segment segment_at(int32_t pos, int32_t end, int32_t checkpoint) {
  const int32_t base = pos - pos % kChunk;
  int32_t hi = min(base + kChunk, end);
  // A checkpoint inside the block ends the segment there, so its state is a segment's.
  if (checkpoint > pos && checkpoint < hi) hi = checkpoint;
  return Segment{base, pos - base, hi - base};
}

}  // namespace

// Grid: (VALUE_DIM / 32, VALUE_HEADS, rows), Block: (128, 1, 1), dynamic shared memory
// `sizeof(Shared)`; with `NORM`, Cluster: (VALUE_DIM / 32, 1, 1).
extern "C" __global__ void __launch_bounds__(kThreads, 1) gdn_chunk_kernel(
    const elem_t* query_ptr,
    const elem_t* key_ptr,
    const elem_t* value_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    state_t* state_ptr,
    elem_t* out_ptr,
    int32_t row_stride,
    int32_t gate_stride,
    float scale,
    int32_t tokens
#if HLSE_NORM
    ,
    const elem_t* z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride,
    float norm_eps,
    int32_t sigmoid_gate
#endif
) {
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  Shared& sh = *reinterpret_cast<Shared*>(shared_bytes);

  const int block_v = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int v_base = block_v * kBlockV;
  const int key_head = head / (kValueHeads / kKeyHeads);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  // The gate constants are model parameters, read while the upstream grid drains.
  const float neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
  const float dt_bias = to_f32(dt_bias_ptr[head]);
#if HLSE_NORM
  // The norm weight of the thread's output columns `8nt + 2t, + 1`.
  float2 weight[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int column = v_base + 8 * nt + 2 * t;
    weight[nt] = make_float2(to_f32(norm_weight_ptr[column]), to_f32(norm_weight_ptr[column + 1]));
  }
#endif

  // Before the wait this grid reads only model parameters and writes nothing.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const elem_t zero = from_f32(0.0f);
  // The output row of token `token` of this CTA's head and columns.
  const auto out_row = [&](int64_t token) {
    return out_ptr + (token * kValueHeads + head) * kValueDim + v_base;
  };

  // Packed buckets pad `tokens` past `offsets[rows]`: those outputs are finite zeros.
  {
    const int32_t active = offsets_ptr[gridDim.z];
    if (tid < kBlockV) {
      for (int32_t token = active + row; token < tokens; token += static_cast<int32_t>(gridDim.z)) {
        out_row(token)[tid] = zero;
      }
    }
  }

  const int32_t first = offsets_ptr[row];
  const int32_t count = queries_ptr[row];
  const int32_t span = offsets_ptr[row + 1] - first;
  const int64_t page = pages_ptr[row];
  // The span's tokens past the row's queries, and every token of a padding row, are no row's:
  // their outputs are finite zeros.
  if (tid < kBlockV) {
    for (int32_t i = page < 0 ? 0 : count; i < span; ++i) {
      out_row(first + i)[tid] = zero;
    }
  }
  if (page < 0 || count == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }

  const int32_t end = seq_lens_ptr[row];
  const int32_t start = end - count;
  const int32_t checkpoint = checkpoints_ptr[row];
  const int64_t head_offset = static_cast<int64_t>(head) * kKeyDim * kValueDim;
  state_t* held_ptr = state_ptr + page_elements(page) + head_offset;
  StateFragment state;
  if (start > 0) {
    load_state(state, held_ptr, v_base, warp, lane);
  } else {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) state.st[mt][nt][c] = 0.0f;
  }

  if (count == 1) {
    // The FP32 recurrence of one token at position `start`, token `first` of the step.
    const int64_t token = first;
    const elem_t* q_row = query_ptr + token * row_stride + key_head * kKeyDim;
    const elem_t* k_row = key_ptr + token * row_stride + key_head * kKeyDim;
    const float q_raw = to_f32(q_row[tid]);
    const float k_raw = to_f32(k_row[tid]);
    // Both l2 norms: each warp's partial sums, then all four.
    float q_sq = q_raw * q_raw;
    float k_sq = k_raw * k_raw;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      q_sq += __shfl_xor_sync(0xffffffffu, q_sq, offset);
      k_sq += __shfl_xor_sync(0xffffffffu, k_sq, offset);
    }
    if (lane == 0) {
      sh.sums[0][warp][0] = q_sq;
      sh.sums[0][warp][1] = k_sq;
    }
    // The raw query and key rows, read back per key row below.
    reinterpret_cast<float*>(&sh.query[0][0][0])[tid] = q_raw;
    reinterpret_cast<float*>(&sh.key[0][0][0])[tid] = k_raw;
    __syncthreads();
    q_sq = sh.sums[0][0][0] + sh.sums[0][1][0] + sh.sums[0][2][0] + sh.sums[0][3][0];
    k_sq = sh.sums[0][0][1] + sh.sums[0][1][1] + sh.sums[0][2][1] + sh.sums[0][3][1];
    const float q_inverse = rsqrtf(q_sq + kL2Epsilon);
    const float k_inverse = rsqrtf(k_sq + kL2Epsilon);
    const float* q_values = reinterpret_cast<const float*>(&sh.query[0][0][0]);
    const float* k_values = reinterpret_cast<const float*>(&sh.key[0][0][0]);

    const float2 gates = decay_and_step(to_f32(a_ptr[token * gate_stride + head]),
                                        to_f32(b_ptr[token * gate_stride + head]),
                                        neg_exp_a_log, dt_bias);
    const float decay = expf(gates.x);

    // recalled[v] = Σ_d k̂[d] S[d][v] over the decayed state, reduced over the eight key rows of
    // a column group (`g`), then over the warps.
    float partial[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      partial[nt][0] = 0.0f;
      partial[nt][1] = 0.0f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float k = k_values[fragment_row(warp, mt, c, lane)] * k_inverse;
          state.st[mt][nt][c] *= decay;
          partial[nt][c & 1] += k * state.st[mt][nt][c];
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int offset = 4; offset < 32; offset <<= 1)
          partial[nt][e] += __shfl_xor_sync(0xffffffffu, partial[nt][e], offset);
        if (g == 0) sh.sums[1][warp][8 * nt + 2 * t + e] = partial[nt][e];
      }
    __syncthreads();

    const elem_t* v_row = value_ptr + token * row_stride + head * kValueDim + v_base;
    float out[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int column = 8 * nt + 2 * t + e;
        const float recalled = sh.sums[1][0][column] + sh.sums[1][1][column] +
                               sh.sums[1][2][column] + sh.sums[1][3][column];
        const float delta = (to_f32(v_row[column]) - recalled) * gates.y;
        out[nt][e] = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int c = 2 * half + e;
            const int d = fragment_row(warp, mt, c, lane);
            state.st[mt][nt][c] += k_values[d] * k_inverse * delta;
            out[nt][e] += q_values[d] * q_inverse * scale * state.st[mt][nt][c];
          }
#pragma unroll
        for (int offset = 4; offset < 32; offset <<= 1)
          out[nt][e] += __shfl_xor_sync(0xffffffffu, out[nt][e], offset);
      }
    // `sh.sums[1]` was read above; the output partials go to `sh.sums[0]`.
    if (g == 0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) sh.sums[0][warp][8 * nt + 2 * t + e] = out[nt][e];
    }
    __syncthreads();

    if (warp == 0) {
      // Lane `v` finishes value column `v`.
      const float o = to_f32(from_f32(sh.sums[0][0][lane] + sh.sums[0][1][lane] +
                                      sh.sums[0][2][lane] + sh.sums[0][3][lane]));
#if HLSE_NORM
      float squares = o * o;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        squares += __shfl_xor_sync(0xffffffffu, squares, offset);
      if (lane == 0) sh.squares[0][0] = squares;
#else
      out_row(token)[lane] = from_f32(o);
#endif
    }
#if HLSE_NORM
    cluster_sync();
    if (warp == 0) {
      float total = 0.0f;
#pragma unroll
      for (int rank = 0; rank < kBlocksV; ++rank) total += load_cluster(&sh.squares[0][0], rank);
      const float o = to_f32(from_f32(sh.sums[0][0][lane] + sh.sums[0][1][lane] +
                                      sh.sums[0][2][lane] + sh.sums[0][3][lane]));
      const float w = to_f32(norm_weight_ptr[v_base + lane]);
      const float z = to_f32(z_ptr[token * z_stride + head * kValueDim + v_base + lane]);
      const float normalized = o * rsqrtf(total / kValueDim + norm_eps) * w;
      out_row(token)[lane] = from_f32(normalized * gate_of(z, sigmoid_gate != 0));
    }
    // No CTA leaves while another may still read its squares.
    cluster_sync();
#endif
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (checkpoint == end) {
      store_state(state, state_ptr + page_elements(checkpoint_pages_ptr[row]) + head_offset,
                  v_base, warp, lane);
    }
    store_state(state, held_ptr, v_base, warp, lane);
    return;
  }

  // Issues the copies of a segment's queries, keys and values into buffer `buffer`, and loads
  // its gate projections for warp 0, lane `l` holding lanes `l` and `l + 32`.
  float2 next_a = make_float2(0.0f, 0.0f);
  float2 next_b = make_float2(0.0f, 0.0f);
  const auto issue = [&](const Segment& seg, int buffer) {
    const int64_t base_token = static_cast<int64_t>(first) + (seg.base - start);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int index = tid + i * kThreads;
      const int lane_row = index >> 4;
      const int part = index & 15;
      const bool valid = lane_row >= seg.lo && lane_row < seg.hi;
      // An invalid lane copies nothing (zero fill) from the row's first token.
      const int64_t token = valid ? base_token + lane_row : static_cast<int64_t>(first);
      cp_async16(&sh.query[buffer][lane_row][part * 8],
                 query_ptr + token * row_stride + key_head * kKeyDim + part * 8, valid);
      cp_async16(&sh.key[buffer][lane_row][part * 8],
                 key_ptr + token * row_stride + key_head * kKeyDim + part * 8, valid);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int index = tid + i * kThreads;
      const int lane_row = index >> 2;
      const int part = index & 3;
      const bool valid = lane_row >= seg.lo && lane_row < seg.hi;
      const int64_t token = valid ? base_token + lane_row : static_cast<int64_t>(first);
      cp_async16(&sh.value[buffer][lane_row][part * 8],
                 value_ptr + token * row_stride + head * kValueDim + v_base + part * 8, valid);
    }
    cp_async_commit();
    if (warp == 0) {
      const int lanes[2] = {lane, lane + 32};
      float a_values[2];
      float b_values[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const bool valid = lanes[i] >= seg.lo && lanes[i] < seg.hi;
        const int64_t token = base_token + lanes[i];
        a_values[i] = valid ? to_f32(a_ptr[token * gate_stride + head]) : 0.0f;
        b_values[i] = valid ? to_f32(b_ptr[token * gate_stride + head]) : 0.0f;
      }
      next_a = make_float2(a_values[0], a_values[1]);
      next_b = make_float2(b_values[0], b_values[1]);
    }
  };

  stage_state(state, sh, warp, lane);
  Segment seg = segment_at(start, end, checkpoint);
  issue(seg, 0);
  int buffer = 0;
  int parity = 0;

  for (;;) {
    const int32_t seg_end = seg.base + seg.hi;
    const bool last = seg_end >= end;
    const Segment upcoming = segment_at(seg_end, end, checkpoint);
    const float2 seg_a = next_a;
    const float2 seg_b = next_b;
    if (!last) {
      issue(upcoming, buffer ^ 1);
    } else {
      cp_async_commit();
    }
    cp_async_wait_previous();
    __syncthreads();

    elem_t (*q_tile)[kKeyStride] = sh.query[buffer];
    elem_t (*k_tile)[kKeyStride] = sh.key[buffer];
    elem_t (*v_tile)[kValueStride] = sh.value[buffer];

    // l2-normalize the segment's queries and keys in place: four lanes a row, eight rows a
    // warp, four passes over the 128 rows.
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int r = pass * 32 + warp * 8 + (lane >> 2);
      elem_t* row_ptr = r < kChunk ? &q_tile[r][0] : &k_tile[r - kChunk][0];
      const int part = lane & 3;
      float x[32];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + j * 32 + part * 8);
        const elem2_t* pairs = reinterpret_cast<const elem2_t*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = unpack2(pairs[e]);
          x[8 * j + 2 * e] = f.x;
          x[8 * j + 2 * e + 1] = f.y;
        }
      }
      float sum = 0.0f;
#pragma unroll
      for (int e = 0; e < 32; ++e) sum += x[e] * x[e];
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      const float inverse = rsqrtf(sum + kL2Epsilon);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 raw;
        elem2_t* pairs = reinterpret_cast<elem2_t*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          pairs[e] = pack2(x[8 * j + 2 * e] * inverse, x[8 * j + 2 * e + 1] * inverse);
        *reinterpret_cast<uint4*>(row_ptr + j * 32 + part * 8) = raw;
      }
    }

    // The segment's gates and their inclusive cumulative sum, lanes `l` and `l + 32` in lane `l`
    // of warp 0; lanes outside the segment carry zero decay and zero β.
    if (warp == 0) {
      const float2 low = decay_and_step(seg_a.x, seg_b.x, neg_exp_a_log, dt_bias);
      const float2 high = decay_and_step(seg_a.y, seg_b.y, neg_exp_a_log, dt_bias);
      const bool low_valid = lane >= seg.lo && lane < seg.hi;
      const bool high_valid = lane + 32 >= seg.lo && lane + 32 < seg.hi;
      float low_sum = low_valid ? low.x : 0.0f;
      float high_sum = high_valid ? high.x : 0.0f;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float low_up = __shfl_up_sync(0xffffffffu, low_sum, offset);
        const float high_up = __shfl_up_sync(0xffffffffu, high_sum, offset);
        if (lane >= offset) {
          low_sum += low_up;
          high_sum += high_up;
        }
      }
      high_sum += __shfl_sync(0xffffffffu, low_sum, 31);
      sh.log_decay[lane] = low_sum;
      sh.log_decay[lane + 32] = high_sum;
      sh.beta[lane] = low_valid ? low.y : 0.0f;
      sh.beta[lane + 32] = high_valid ? high.y : 0.0f;
    }
    __syncthreads();

    const float last_log_decay = sh.log_decay[kChunk - 1];
    // The thread's two token rows of the warp's 16: `16w + g` and `16w + g + 8`.
    const int rows[2] = {16 * warp + g, 16 * warp + g + 8};
    float row_log_decay[2];
    float row_beta[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      row_log_decay[half] = sh.log_decay[rows[half]];
      row_beta[half] = sh.beta[rows[half]];
    }

    // K̂K̂ᵀ and Q̂K̂ᵀ of the warp's 16 rows against the columns up to its last row.
    {
      float kk[8][4];
      float qk[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          kk[nt][c] = 0.0f;
          qk[nt][c] = 0.0f;
        }
#pragma unroll
      for (int ks = 0; ks < kKeyDim / 16; ++ks) {
        uint32_t ak[4];
        uint32_t aq[4];
        load_a(ak, &k_tile[0][0], kKeyStride, 16 * warp, 16 * ks, lane);
        load_a(aq, &q_tile[0][0], kKeyStride, 16 * warp, 16 * ks, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j <= warp) {
            uint32_t b[4];
            load_b(b, &k_tile[0][0], kKeyStride, 16 * ks, 16 * j, lane);
            mma(kk[2 * j], ak, b[0], b[1]);
            mma(kk[2 * j + 1], ak, b[2], b[3]);
            mma(qk[2 * j], aq, b[0], b[1]);
            mma(qk[2 * j + 1], aq, b[2], b[3]);
          }
        }
      }
      // M = strictly_lower(β_i exp(Γ_i − Γ_j) k̂_i·k̂_j) and the scaled scores
      // lower(scale exp(Γ_i − Γ_j) q̂_i·k̂_j), zero above.
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int i = rows[half];
          float m[2];
          float p[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int j = 8 * nt + 2 * t + e;
            const float decay = i >= j ? __expf(row_log_decay[half] - sh.log_decay[j]) : 0.0f;
            m[e] = i > j ? row_beta[half] * decay * kk[nt][2 * half + e] : 0.0f;
            p[e] = scale * decay * qk[nt][2 * half + e];
          }
          *reinterpret_cast<elem2_t*>(&sh.inverse[i][8 * nt + 2 * t]) = pack2(m[0], m[1]);
          *reinterpret_cast<elem2_t*>(&sh.scores[i][8 * nt + 2 * t]) = pack2(p[0], p[1]);
        }
    }

    // K̂S and Q̂S of the warp's rows; V − γ ⊙ K̂S goes to `fresh`, γ · scale ⊙ Q̂S starts the
    // output accumulator.
    float out[4][4];
    {
      float ks_acc[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          ks_acc[nt][c] = 0.0f;
          out[nt][c] = 0.0f;
        }
#pragma unroll
      for (int ks = 0; ks < kKeyDim / 16; ++ks) {
        uint32_t ak[4];
        uint32_t aq[4];
        load_a(ak, &k_tile[0][0], kKeyStride, 16 * warp, 16 * ks, lane);
        load_a(aq, &q_tile[0][0], kKeyStride, 16 * warp, 16 * ks, lane);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b[4];
          load_b(b, &sh.state[0][0], kKeyStride, 16 * ks, 16 * j, lane);
          mma(ks_acc[2 * j], ak, b[0], b[1]);
          mma(ks_acc[2 * j + 1], ak, b[2], b[3]);
          mma(out[2 * j], aq, b[0], b[1]);
          mma(out[2 * j + 1], aq, b[2], b[3]);
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float gamma = __expf(row_log_decay[half]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int column = 8 * nt + 2 * t;
          const float2 v = unpack2(*reinterpret_cast<const elem2_t*>(&v_tile[rows[half]][column]));
          const float2 recalled = unpack2(
              pack2(gamma * ks_acc[nt][2 * half], gamma * ks_acc[nt][2 * half + 1]));
          *reinterpret_cast<elem2_t*>(&sh.fresh[rows[half]][column]) =
              pack2(v.x - recalled.x, v.y - recalled.y);
          out[nt][2 * half] *= gamma * scale;
          out[nt][2 * half + 1] *= gamma * scale;
        }
      }
    }
    __syncwarp();

    // T = (I + M)⁻¹, block by block: X_00 = (I + M_00)⁻¹, X_11 = (I + M_11)⁻¹ and
    // X_10 = −(X_11 M_10) X_00 for the two halves of each diagonal block, from 8 × 8 up to 64.
    // First each 8 × 8 diagonal block of the warp's 16 rows by forward substitution in FP32, lane
    // `c` of the first 16 owning column `c % 8` of block `c / 8`:
    // X[i][c] = δ_ic − Σ_{j<i} M[i][j] X[j][c].
    {
      const int r0 = 16 * warp;
      const int b0 = r0 + (lane & 8);
      const int c = lane & 7;
      float x[8];
      if (lane < 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float acc = i == c ? 1.0f : 0.0f;
#pragma unroll
          for (int j = 0; j < i; ++j) acc -= to_f32(sh.inverse[b0 + i][b0 + j]) * x[j];
          x[i] = acc;
        }
      }
      // Every lane has read the block's M before any lane overwrites it.
      __syncwarp();
      if (lane < 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh.inverse[b0 + i][b0 + c] = from_f32(x[i]);
      }
      __syncwarp();

      // The 8 → 16 merge, lane `c` of the first 8 owning column `c`: Y = X_11 M_10 rounded to
      // `elem_t` in place of M_10, then X_10 = −Y X_00.
      float y[8];
      if (lane < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            acc += to_f32(sh.inverse[r0 + 8 + i][r0 + 8 + k]) * to_f32(sh.inverse[r0 + 8 + k][r0 + c]);
          y[i] = acc;
        }
      }
      __syncwarp();
      if (lane < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh.inverse[r0 + 8 + i][r0 + c] = from_f32(y[i]);
      }
      __syncwarp();
      if (lane < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            acc += to_f32(sh.inverse[r0 + 8 + i][r0 + k]) * to_f32(sh.inverse[r0 + k][r0 + c]);
          y[i] = acc;
        }
      }
      __syncwarp();
      if (lane < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sh.inverse[r0 + 8 + i][r0 + c] = from_f32(-y[i]);
      }
    }
    __syncthreads();

    // The 16 → 32 merges: X_10 = −(X_11 M_10) X_00 for the diagonal 32 × 32 blocks at 0 and 32,
    // warps 0 and 1.
    if (warp < 2) {
      const int c0 = 32 * warp;
      const int r0 = c0 + 16;
      float y[2][4] = {};
      uint32_t a[4];
      uint32_t b[4];
      load_a(a, &sh.inverse[0][0], kTokenStride, r0, r0, lane);
      load_b_t(b, &sh.inverse[0][0], kTokenStride, r0, c0, lane);
      mma(y[0], a, b[0], b[1]);
      mma(y[1], a, b[2], b[3]);
      uint32_t ay[4];
      as_operand(ay, y[0], y[1]);
      float z[2][4] = {};
      load_b_t(b, &sh.inverse[0][0], kTokenStride, c0, c0, lane);
      mma(z[0], ay, b[0], b[1]);
      mma(z[1], ay, b[2], b[3]);
      __syncwarp();
      store_tile(&sh.inverse[0][0], kTokenStride, r0, c0, z, -1.0f, lane);
    }
    __syncthreads();

    // The 32 → 64 merge: X_10 = −(X_11 M_10) X_00 of 32 × 32 blocks, X_11 = T[32..64][32..64],
    // M_10 = M[32..64][0..32], X_00 = T[0..32][0..32]. Warp `w` computes rows
    // `16 (w / 2) ..` and columns `16 (w % 2) ..` of each product.
    {
      const int mr = 16 * (warp >> 1);
      const int nc = 16 * (warp & 1);
      float y[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        uint32_t b[4];
        load_a(a, &sh.inverse[0][0], kTokenStride, 32 + mr, 32 + 16 * ks, lane);
        load_b_t(b, &sh.inverse[0][0], kTokenStride, 32 + 16 * ks, nc, lane);
        mma(y[0], a, b[0], b[1]);
        mma(y[1], a, b[2], b[3]);
      }
      store_tile(&sh.merge[0][0], 40, mr, nc, y, 1.0f, lane);
    }
    __syncthreads();
    {
      const int mr = 16 * (warp >> 1);
      const int nc = 16 * (warp & 1);
      float z[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[4];
        uint32_t b[4];
        load_a(a, &sh.merge[0][0], 40, mr, 16 * ks, lane);
        load_b_t(b, &sh.inverse[0][0], kTokenStride, 16 * ks, nc, lane);
        mma(z[0], a, b[0], b[1]);
        mma(z[1], a, b[2], b[3]);
      }
      store_tile(&sh.inverse[0][0], kTokenStride, 32 + mr, nc, z, -1.0f, lane);
    }
    __syncthreads();

    // T diag(β): column `j` scaled by β_j in FP32. Each thread scales 16 pairs of one row.
    {
      const int i = tid >> 1;
      const int j0 = (tid & 1) * 32;
#pragma unroll
      for (int e = 0; e < 32; e += 2) {
        const int j = j0 + e;
        if (j <= i) {
          elem2_t* p = reinterpret_cast<elem2_t*>(&sh.inverse[i][j]);
          const float2 f = unpack2(*p);
          *p = pack2(f.x * sh.beta[j], f.y * sh.beta[j + 1]);
        }
      }
    }
    __syncthreads();

    // U = T diag(β) (V − γ ⊙ K̂S) of the warp's rows: rounded for the output product
    // (`corrected`), and decayed to the segment's end for the state product (`carried`).
    {
      float u[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (ks <= warp) {
          uint32_t a[4];
          load_a(a, &sh.inverse[0][0], kTokenStride, 16 * warp, 16 * ks, lane);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            uint32_t b[4];
            load_b_t(b, &sh.fresh[0][0], kValueStride, 16 * ks, 16 * j, lane);
            mma(u[2 * j], a, b[0], b[1]);
            mma(u[2 * j + 1], a, b[2], b[3]);
          }
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float tail = __expf(last_log_decay - row_log_decay[half]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int column = 8 * nt + 2 * t;
          *reinterpret_cast<elem2_t*>(&sh.corrected[rows[half]][column]) =
              pack2(u[nt][2 * half], u[nt][2 * half + 1]);
          *reinterpret_cast<elem2_t*>(&sh.carried[rows[half]][column]) =
              pack2(u[nt][2 * half] * tail, u[nt][2 * half + 1] * tail);
        }
      }
    }
    __syncthreads();

    // O += scores · U over the columns up to the warp's last row.
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (ks <= warp) {
        uint32_t a[4];
        load_a(a, &sh.scores[0][0], kTokenStride, 16 * warp, 16 * ks, lane);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b[4];
          load_b_t(b, &sh.corrected[0][0], kValueStride, 16 * ks, 16 * j, lane);
          mma(out[2 * j], a, b[0], b[1]);
          mma(out[2 * j + 1], a, b[2], b[3]);
        }
      }
    }

    // S ← exp(Γ_last) S + K̂ᵀ (exp(Γ_last − Γ) ⊙ U): the warp's key rows `32w ..`.
    {
      const float total_decay = __expf(last_log_decay);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) state.st[mt][nt][c] *= total_decay;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t a[4];
          load_a_t(a, &k_tile[0][0], kKeyStride, 32 * warp + 16 * mt, 16 * ks, lane);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            uint32_t b[4];
            load_b_t(b, &sh.carried[0][0], kValueStride, 16 * ks, 16 * j, lane);
            mma(state.st[mt][2 * j], a, b[0], b[1]);
            mma(state.st[mt][2 * j + 1], a, b[2], b[3]);
          }
        }
      }
    }
    // Every warp has read the staged state (K̂S, Q̂S) before this segment's barriers.
    stage_state(state, sh, warp, lane);
    if (checkpoint == seg_end) {
      store_state(state, state_ptr + page_elements(checkpoint_pages_ptr[row]) + head_offset,
                  v_base, warp, lane);
    }

    // The segment's outputs, rows `16w + g (+ 8)`, columns `8nt + 2t (+ 1)`.
    {
      const int64_t base_token = static_cast<int64_t>(first) + (seg.base - start);
      float2 rounded[2][4];
#pragma unroll
      for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          rounded[half][nt] = unpack2(pack2(out[nt][2 * half], out[nt][2 * half + 1]));
#if HLSE_NORM
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float squares = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          squares += rounded[half][nt].x * rounded[half][nt].x +
                     rounded[half][nt].y * rounded[half][nt].y;
        squares += __shfl_xor_sync(0xffffffffu, squares, 1);
        squares += __shfl_xor_sync(0xffffffffu, squares, 2);
        if (t == 0) sh.squares[parity][rows[half]] = squares;
      }
      cluster_sync();
#endif
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int i = rows[half];
        if (i < seg.lo || i >= seg.hi) continue;
        const int64_t token = base_token + i;
        elem_t* destination = out_row(token);
#if HLSE_NORM
        float total = 0.0f;
#pragma unroll
        for (int rank = 0; rank < kBlocksV; ++rank)
          total += load_cluster(&sh.squares[parity][i], rank);
        const float inverse = rsqrtf(total / kValueDim + norm_eps);
        const elem_t* z_row = z_ptr + token * z_stride + head * kValueDim + v_base;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int column = 8 * nt + 2 * t;
          const float2 z = unpack2(*reinterpret_cast<const elem2_t*>(z_row + column));
          const float y0 = rounded[half][nt].x * inverse * weight[nt].x;
          const float y1 = rounded[half][nt].y * inverse * weight[nt].y;
          *reinterpret_cast<elem2_t*>(destination + column) =
              pack2(y0 * gate_of(z.x, sigmoid_gate != 0), y1 * gate_of(z.y, sigmoid_gate != 0));
        }
#else
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          *reinterpret_cast<elem2_t*>(destination + 8 * nt + 2 * t) =
              pack2(rounded[half][nt].x, rounded[half][nt].y);
#endif
      }
    }

    if (last) break;
    seg = upcoming;
    buffer ^= 1;
    parity ^= 1;
    // Every warp is done with this segment's buffers before the next copies into them.
    __syncthreads();
  }

#if HLSE_NORM
  // No CTA leaves while another may still read its squares.
  cluster_sync();
#endif
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  store_state(state, held_ptr, v_base, warp, lane);
}
