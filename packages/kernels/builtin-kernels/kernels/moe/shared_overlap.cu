// SPDX-License-Identifier: Apache-2.0
//
// The shared expert of a routed MoE layer computed beside the routed experts, and the combine
// that adds it to their products (`moe::tiles_combine_shared`).
//
// The routing sort occupies one SM while the routed products use every SM, so the shared expert
// computed after the routed products leaves the GPU idle during routing and lengthens every MoE
// layer. Its product depends on the layer's input alone, so the operator starts it beside the
// forward (`compute::start`), on the stream the base runs started launches on:
//
// - `hlse_shared_expert_write_f32_{32,64}` compute the shared expert's
//   `silu(gate) * up @ weight^T * sigmoid(router_gate)` with Tensor-Core MMAs into an unrounded
//   FP32 buffer `shared_out[tokens, n]`, while the routing sort and the first routed product run.
// - `hlse_combine_add_f32_bf16` runs after the second routed product, once the forward waited
//   for the started launch: a zero-smem, 1-token-per-CTA coalesced `uint4` PDL kernel that sums
//   the routed `products` into `shared_out` in FP32 and rounds once to BF16 (`out`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "hlse_device_ops.cuh"

namespace {

using hlse::sigmoid_f32;
using hlse::silu_f32;

__device__ __forceinline__ uint4 silu_mul_u4(uint4 gv, uint4 uv) {
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
  uint4 out;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 gf = __bfloat1622float2(g2[i]);
    float2 uf = __bfloat1622float2(u2[i]);
    o2[i] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
  }
  return out;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// `kWarpsM x kWarpsN`-warp double-buffered `cp.async` + `ldmatrix` + `mma.sync.m16n8k16`
// shared-expert writer: writes unrounded FP32
// `sigmoid(router_gate[m]) * ((silu(gate[m]) * up[m]) · weight[n])` into `shared_out[m, n]`
// so the subsequent routed combine matches fused FP32 precision bit-for-bit. When
// `kCoalescedEpilogue` is enabled (the 8-warp 64x64 tile), the FP32 epilogue reuses the mainloop
// shared memory buffer to emit 128-bit coalesced `float4` stores instead of strided `float2`.
template <int kBM, int kBN, int kWarpsM = 2, int kWarpsN = 2, bool kCoalescedEpilogue = false>
__device__ __forceinline__ void shared_expert_write_f32(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ router_gate,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ shared_out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
  constexpr int kBK = 64;
  constexpr int kSmemStride = kBK + 8;
  constexpr int kThreads = kWarpsM * kWarpsN * 32;
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kMmaM = kWarpM / 16;
  constexpr int kMmaN = kWarpN / 8;
  constexpr int kVecA = (kBM * (kBK / 8)) / kThreads;
  constexpr int kVecB = (kBN * (kBK / 8)) / kThreads;
  constexpr int kEpiStride = kBN + 4;

  union SmemUnion {
    struct {
      alignas(16) __nv_bfloat16 a[2][kBM][kSmemStride];
      alignas(16) __nv_bfloat16 b[2][kBN][kSmemStride];
    } main;
    alignas(16) float epi[kBM][kEpiStride];
  };
  __shared__ SmemUnion smem;
  auto& s_a = smem.main.a;
  auto& s_b = smem.main.b;
  __shared__ float s_sig[kBM];

  const int32_t tid = threadIdx.x;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

  if (tid < kBM) {
    const int32_t m = m_base + tid;
    s_sig[tid] = (m < tokens)
                     ? sigmoid_f32(__bfloat162float(router_gate[m * router_gate_stride]))
                     : 0.0f;
  }

  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = (warp_id / kWarpsN) * kWarpM;
  const int32_t warp_n = (warp_id % kWarpsN) * kWarpN;
  const int32_t group_id = lane >> 2;
  const int32_t tid4 = lane & 3;

  float d[kMmaM][kMmaN][4];
#pragma unroll
  for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kMmaN; ++ni) {
      d[mi][ni][0] = 0.0f;
      d[mi][ni][1] = 0.0f;
      d[mi][ni][2] = 0.0f;
      d[mi][ni][3] = 0.0f;
    }
  }

  const bool aligned_gu =
      ((gate_stride & 7) == 0) && ((up_stride & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
  const bool aligned_w =
      ((k & 7) == 0) && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  auto load_stage = [&](int stage, int32_t k0) {
#pragma unroll
    for (int u = 0; u < kVecB; ++u) {
      const int32_t idx = tid + u * kThreads;
      const int32_t row = idx >> 3;
      const int32_t col = (idx & 7) << 3;
      const int32_t k_idx = k0 + col;
      const int32_t col_n = n_base + row;
      if (col_n < n && k_idx + 8 <= k) {
        if (aligned_w) {
          cp_async_cg_16(&s_b[stage][row][col],
                         weight + static_cast<int64_t>(col_n) * k + k_idx);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s_b[stage][row][col + j] = weight[static_cast<int64_t>(col_n) * k + k_idx + j];
          }
        }
      } else {
        *reinterpret_cast<uint4*>(&s_b[stage][row][col]) = zero4;
      }
    }
    if (aligned_w) {
      cp_async_commit();
    }

#pragma unroll
    for (int u = 0; u < kVecA; ++u) {
      const int32_t idx = tid + u * kThreads;
      const int32_t row = idx >> 3;
      const int32_t col = (idx & 7) << 3;
      const int32_t k_idx = k0 + col;
      const int32_t m = m_base + row;
      if (m < tokens && k_idx + 8 <= k) {
        if (aligned_gu) {
          const uint4 gv =
              *reinterpret_cast<const uint4*>(gate + static_cast<int64_t>(m) * gate_stride + k_idx);
          const uint4 uv =
              *reinterpret_cast<const uint4*>(up + static_cast<int64_t>(m) * up_stride + k_idx);
          *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = silu_mul_u4(gv, uv);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float g =
                __bfloat162float(gate[static_cast<int64_t>(m) * gate_stride + k_idx + j]);
            const float upv =
                __bfloat162float(up[static_cast<int64_t>(m) * up_stride + k_idx + j]);
            s_a[stage][row][col + j] = __float2bfloat16(silu_f32(g) * upv);
          }
        }
      } else {
        *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = zero4;
      }
    }
  };

  int stage = 0;
  load_stage(0, 0);
  if (aligned_w) {
    cp_async_wait_all();
  }
  __syncthreads();

  for (int32_t k0 = 0; k0 < k; k0 += kBK) {
    const int cur = stage;
    const int nxt = stage ^ 1;
    const bool has_next = (k0 + kBK) < k;

    if (has_next) {
      load_stage(nxt, k0 + kBK);
    }

#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      uint32_t a_frag[kMmaM][4];
#pragma unroll
      for (int mi = 0; mi < kMmaM; ++mi) {
        const int32_t a_row = warp_m + mi * 16 + (lane & 15);
        const int32_t a_col = kk + ((lane >> 4) << 3);
        ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    &s_a[cur][a_row][a_col]);
      }

      if constexpr (kMmaN % 2 == 0) {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ni += 2) {
          const int32_t b_row = warp_n + (ni + (lane >> 4)) * 8 + (lane & 7);
          const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
          uint32_t b00, b01, b10, b11;
          ldmatrix_x4(b00, b01, b10, b11, &s_b[cur][b_row][b_col]);
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]), "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                  "r"(b00), "r"(b01));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d[mi][ni + 1][0]), "+f"(d[mi][ni + 1][1]), "+f"(d[mi][ni + 1][2]),
                  "+f"(d[mi][ni + 1][3])
                : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                  "r"(b10), "r"(b11));
          }
        }
      } else {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
          const int32_t b_row = warp_n + ni * 8 + (lane & 7);
          const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &s_b[cur][b_row][b_col]);
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]), "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                  "r"(b0), "r"(b1));
          }
        }
      }
    }

    if (has_next) {
      if (aligned_w) {
        cp_async_wait_all();
      }
      __syncthreads();
      stage = nxt;
    }
  }

  if constexpr (kCoalescedEpilogue) {
    // Stage scaled FP32 tile into reused mainloop smem and emit coalesced 128-bit `float4` stores.
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
      const int32_t row0 = warp_m + mi * 16 + group_id;
      const int32_t row1 = row0 + 8;
      const float sig0 = s_sig[row0];
      const float sig1 = s_sig[row1];
#pragma unroll
      for (int ni = 0; ni < kMmaN; ++ni) {
        const int32_t col = warp_n + ni * 8 + tid4 * 2;
        smem.epi[row0][col] = sig0 * d[mi][ni][0];
        smem.epi[row0][col + 1] = sig0 * d[mi][ni][1];
        smem.epi[row1][col] = sig1 * d[mi][ni][2];
        smem.epi[row1][col + 1] = sig1 * d[mi][ni][3];
      }
    }
    __syncthreads();

    constexpr int kVecPerRow = kBN / 4;
    constexpr int kTotalVecs = kBM * kVecPerRow;
#pragma unroll
    for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
      const int32_t r = idx / kVecPerRow;
      const int32_t c4 = (idx % kVecPerRow) * 4;
      const int32_t gm = m_base + r;
      const int32_t gn = n_base + c4;
      if (gm < tokens && gn + 3 < n) {
        *reinterpret_cast<float4*>(&shared_out[static_cast<int64_t>(gm) * n + gn]) =
            *reinterpret_cast<const float4*>(&smem.epi[r][c4]);
      } else if (gm < tokens) {
        for (int j = 0; j < 4; ++j) {
          if (gn + j < n) {
            shared_out[static_cast<int64_t>(gm) * n + gn + j] = smem.epi[r][c4 + j];
          }
        }
      }
    }
  } else {
    // Write scaled FP32 outputs directly with `float2` stores (zero smem epilogue or extra barrier).
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
      const int32_t row0 = warp_m + mi * 16 + group_id;
      const int32_t row1 = row0 + 8;
      const int32_t gm0 = m_base + row0;
      const int32_t gm1 = m_base + row1;
      const float sig0 = s_sig[row0];
      const float sig1 = s_sig[row1];
#pragma unroll
      for (int ni = 0; ni < kMmaN; ++ni) {
        const int32_t gn = n_base + warp_n + ni * 8 + tid4 * 2;
        if (gn + 1 < n) {
          if (gm0 < tokens) {
            *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(gm0) * n + gn]) =
                make_float2(sig0 * d[mi][ni][0], sig0 * d[mi][ni][1]);
          }
          if (gm1 < tokens) {
            *reinterpret_cast<float2*>(&shared_out[static_cast<int64_t>(gm1) * n + gn]) =
                make_float2(sig1 * d[mi][ni][2], sig1 * d[mi][ni][3]);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void accumulate_routed_vec8(uint4 v, float w, float (&acc)[8]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fv = __bfloat1622float2(pairs[i]);
    acc[2 * i + 0] = fmaf(w, fv.x, acc[2 * i + 0]);
    acc[2 * i + 1] = fmaf(w, fv.y, acc[2 * i + 1]);
  }
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16(const float (&acc)[8]) {
  uint4 out;
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pairs[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
  }
  return out;
}

}  // namespace

// The shared expert's FP32 product in `kBM x kBN` tiles of `shared_out`: 32 x 32 for steps of up
// to 128 tokens, 64 x 64 above. Grid: `(ceil(n / kBN), ceil(tokens / kBM), 1)`, Block: 128.
extern "C" __global__ void __launch_bounds__(128) hlse_shared_expert_write_f32_32(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ router_gate,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ shared_out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
  shared_expert_write_f32<32, 32>(gate, up, router_gate, weight, shared_out, tokens, k, n,
                                  gate_stride, up_stride, router_gate_stride);
}

extern "C" __global__ void __launch_bounds__(256) hlse_shared_expert_write_f32_64(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ router_gate,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ shared_out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
  shared_expert_write_f32<64, 64, 4, 2, true>(gate, up, router_gate, weight, shared_out, tokens,
                                              k, n, gate_stride, up_stride, router_gate_stride);
}

// Zero-smem, zero-barrier, 1-token-per-CTA Blackwell PDL routed-MoE combine + shared-expert add:
//
//   out[m, col] = bf16_rn(shared_out[m, col] + sum_{r=0..top-1} rw[m, r] * products[perm[m, r], col])
//
// All 64 threads (2 warps) of a CTA belong to the same token `m = blockIdx.y` and cover 512
// contiguous BF16 columns (`64` `uint4` vectors = 4 full 128-byte coalesced L2 cache lines per
// warp), so `perm[m, r]` and `rw[m, r]` are warp-uniform with zero divergent gathers. Every
// operand is produced in the step, so the kernel reads nothing before `griddepcontrol.wait`, and
// reads them after it with ordinary coherent loads. The operands are therefore not `__restrict__`:
// the compiler would otherwise turn their reads into read-only-path (`ld.global.nc`) loads, which
// may be served from a non-coherent line fetched before the predecessor's writes and which `ptxas`
// may move above the wait.
//
// Grid: `(ceil(n / 512), tokens, 1)`, Block: 64; `n` is a multiple of 8.
extern "C" __global__ void __launch_bounds__(64) hlse_combine_add_f32_bf16(
    const __nv_bfloat16* products,
    const int32_t* expanded_to_permuted,
    const float* route_weights,
    const float* shared_out,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t n,
    int32_t top) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t col_u4 = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  const int32_t n_u4 = n >> 3;
  if (m >= tokens || col_u4 >= n_u4) {
    return;
  }

  // A dependent launch may start while kernels of this step still run. `shared_out`, the routing
  // map and weights, and `products` are all produced in this step, so every read follows the wait,
  // which makes the writes of every preceding kernel of the step visible.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const float4* sh4 = reinterpret_cast<const float4*>(shared_out);
  const int64_t sh_base = static_cast<int64_t>(m) * (n_u4 << 1) + (col_u4 << 1);
  const float4 s_lo = sh4[sh_base + 0];
  const float4 s_hi = sh4[sh_base + 1];
  float acc[8] = {s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};

  const int64_t r_base = static_cast<int64_t>(m) * top;
  const uint4* prod_u4 = reinterpret_cast<const uint4*>(products);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  int32_t r = 0;
  for (; r + 7 < top; r += 8) {
    const int32_t p0 = expanded_to_permuted[r_base + r + 0];
    const int32_t p1 = expanded_to_permuted[r_base + r + 1];
    const int32_t p2 = expanded_to_permuted[r_base + r + 2];
    const int32_t p3 = expanded_to_permuted[r_base + r + 3];
    const int32_t p4 = expanded_to_permuted[r_base + r + 4];
    const int32_t p5 = expanded_to_permuted[r_base + r + 5];
    const int32_t p6 = expanded_to_permuted[r_base + r + 6];
    const int32_t p7 = expanded_to_permuted[r_base + r + 7];
    const float w0 = route_weights[r_base + r + 0];
    const float w1 = route_weights[r_base + r + 1];
    const float w2 = route_weights[r_base + r + 2];
    const float w3 = route_weights[r_base + r + 3];
    const float w4 = route_weights[r_base + r + 4];
    const float w5 = route_weights[r_base + r + 5];
    const float w6 = route_weights[r_base + r + 6];
    const float w7 = route_weights[r_base + r + 7];

    const uint4 v0 = (p0 >= 0) ? prod_u4[static_cast<int64_t>(p0) * n_u4 + col_u4] : zero4;
    const uint4 v1 = (p1 >= 0) ? prod_u4[static_cast<int64_t>(p1) * n_u4 + col_u4] : zero4;
    const uint4 v2 = (p2 >= 0) ? prod_u4[static_cast<int64_t>(p2) * n_u4 + col_u4] : zero4;
    const uint4 v3 = (p3 >= 0) ? prod_u4[static_cast<int64_t>(p3) * n_u4 + col_u4] : zero4;
    const uint4 v4 = (p4 >= 0) ? prod_u4[static_cast<int64_t>(p4) * n_u4 + col_u4] : zero4;
    const uint4 v5 = (p5 >= 0) ? prod_u4[static_cast<int64_t>(p5) * n_u4 + col_u4] : zero4;
    const uint4 v6 = (p6 >= 0) ? prod_u4[static_cast<int64_t>(p6) * n_u4 + col_u4] : zero4;
    const uint4 v7 = (p7 >= 0) ? prod_u4[static_cast<int64_t>(p7) * n_u4 + col_u4] : zero4;

    if (p0 >= 0) accumulate_routed_vec8(v0, w0, acc);
    if (p1 >= 0) accumulate_routed_vec8(v1, w1, acc);
    if (p2 >= 0) accumulate_routed_vec8(v2, w2, acc);
    if (p3 >= 0) accumulate_routed_vec8(v3, w3, acc);
    if (p4 >= 0) accumulate_routed_vec8(v4, w4, acc);
    if (p5 >= 0) accumulate_routed_vec8(v5, w5, acc);
    if (p6 >= 0) accumulate_routed_vec8(v6, w6, acc);
    if (p7 >= 0) accumulate_routed_vec8(v7, w7, acc);
  }
  for (; r + 3 < top; r += 4) {
    const int32_t p0 = expanded_to_permuted[r_base + r + 0];
    const int32_t p1 = expanded_to_permuted[r_base + r + 1];
    const int32_t p2 = expanded_to_permuted[r_base + r + 2];
    const int32_t p3 = expanded_to_permuted[r_base + r + 3];
    const float w0 = route_weights[r_base + r + 0];
    const float w1 = route_weights[r_base + r + 1];
    const float w2 = route_weights[r_base + r + 2];
    const float w3 = route_weights[r_base + r + 3];

    const uint4 v0 = (p0 >= 0) ? prod_u4[static_cast<int64_t>(p0) * n_u4 + col_u4] : zero4;
    const uint4 v1 = (p1 >= 0) ? prod_u4[static_cast<int64_t>(p1) * n_u4 + col_u4] : zero4;
    const uint4 v2 = (p2 >= 0) ? prod_u4[static_cast<int64_t>(p2) * n_u4 + col_u4] : zero4;
    const uint4 v3 = (p3 >= 0) ? prod_u4[static_cast<int64_t>(p3) * n_u4 + col_u4] : zero4;

    if (p0 >= 0) accumulate_routed_vec8(v0, w0, acc);
    if (p1 >= 0) accumulate_routed_vec8(v1, w1, acc);
    if (p2 >= 0) accumulate_routed_vec8(v2, w2, acc);
    if (p3 >= 0) accumulate_routed_vec8(v3, w3, acc);
  }
  for (; r < top; ++r) {
    const int32_t p = expanded_to_permuted[r_base + r];
    if (p >= 0) {
      const uint4 v = prod_u4[static_cast<int64_t>(p) * n_u4 + col_u4];
      accumulate_routed_vec8(v, route_weights[r_base + r], acc);
    }
  }

  out_u4[static_cast<int64_t>(m) * n_u4 + col_u4] = pack_f32x8_to_bf16(acc);
}
