// SPDX-License-Identifier: Apache-2.0
// Both prefill kernels share routing and quantization and borrow the registered weights.
#include "experts.cuh"
#include "fp4.h"
#include "hlse_abi.h"
#include <cstdio>

namespace prefill {
using namespace gdn;

struct Call {
  const uint4* hidden;
  const float* hidden_scale;
  const uint8_t* up_gate;
  const uint8_t* up_gate_scales;
  const float* up_gate_scale;
  const float* gated_scale;
  const uint8_t* down;
  const uint8_t* down_scales;
  const float* down_scale;
  const uint32_t* ids;
  const float* weights;
  const uint32_t* live;
  uint8_t* quantized;
  float* scales;
  int* counts;
  int* active;
  int* routes;
  float* routed;
  uint16_t* out;
  int64_t rows, sms, indexed;
  char error[HLSE_MESSAGE];
};

static_assert(offsetof(Call, error) == 22 * sizeof(uint64_t));
static_assert(NE == EXPERT_COUNT);

// The last counter tracks the next delta task or the number of active indexed experts.
// When the first projection uses two scales per expert, the gate precedes the up scale.
__global__ void prepare(const __grid_constant__ Call a) {
  int e = threadIdx.x;
  a.counts[e] = 0;
  if (e == 0) {
    a.counts[NE] = 0;
    a.scales[2 * NE] = a.hidden_scale[0];
    // The up multiplier already divides by the intermediate scale, so quantize at unit scale.
    a.scales[2 * NE + 1] = 1.f;
  }
  const float gate = a.up_gate_scale[NE + e] * a.hidden_scale[0];
  const float up = __fdiv_rn(a.up_gate_scale[e] * a.hidden_scale[0], a.gated_scale[0]);
  if (a.indexed) {
    a.scales[e] = gate;
    a.scales[NE + e] = up;
  } else {
    reinterpret_cast<float2*>(a.scales)[e] = make_float2(gate, up);
  }
  a.scales[2 * NE + 2 + e] = a.down_scale[e] * a.gated_scale[0];
}

template<bool Indexed>
__global__ void dispatch(const __grid_constant__ Call a) {
#if GDN_TARGET
  const int t = blockIdx.x, i = threadIdx.x;
  if (a.live && t >= *a.live) return;
  if (i < TOPK) {
    const int slot = t * TOPK + i;
    const int e = a.ids[slot];
    const int position = atomicAdd(a.counts + e, 1);
    const size_t offset = size_t(e) * a.rows + position;
    if constexpr (Indexed) {
      if (position == 0) a.active[atomicAdd(a.counts + NE, 1)] = e;
      a.routes[offset] = t;
      a.routes[NE * a.rows + offset] = slot;
    } else {
      reinterpret_cast<uint2*>(a.routes)[offset] = make_uint2(slot, 0);
    }
  }
  const auto src = a.hidden + size_t(t) * (HIDDEN / 8);
  auto values = a.quantized + size_t(t) * (Indexed ? HIDDEN / 2 : XQ_ROW);
  auto scales = Indexed ? a.quantized + a.rows * (HIDDEN / 2) + size_t(t) * (HIDDEN / 16)
                        : values + HIDDEN / 2;
  route_quant_block<true>(src[i * 2], src[i * 2 + 1], a.hidden_scale[0], values, scales, i);
#endif
}

// Accumulate each output in router order, independently of the expert execution order.
// Round the rescaled down projection to BF16 before weighting and accumulating in FP32.
template<bool Indexed>
__global__ void combine(const __grid_constant__ Call a) {
#if GDN_TARGET
  const int t = blockIdx.x;
  const int col = threadIdx.x;
  const auto base = a.routed + size_t(t) * TOPK * HIDDEN;
  float4 sum{};
  if (!a.live || t < *a.live) {
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int slot = t * TOPK + k;
      const float scale = Indexed ? a.scales[2 * NE + 2 + a.ids[slot]] : 1.f;
      const auto v = reinterpret_cast<const float4*>(base + k * HIDDEN)[col];
      sum.x += bfr(v.x * scale) * a.weights[slot];
      sum.y += bfr(v.y * scale) * a.weights[slot];
      sum.z += bfr(v.z * scale) * a.weights[slot];
      sum.w += bfr(v.w * scale) * a.weights[slot];
    }
  }
  reinterpret_cast<uint2*>(a.out + size_t(t) * HIDDEN)[col] =
      make_uint2(pack_bf2(sum.x, sum.y), pack_bf2(sum.z, sum.w));
#endif
}

cudaError_t run(const Call& a, cudaStream_t stream) {
  cudaError_t status;
  if (a.indexed) {
    status = qsa_expert_fused_attributes();
  } else {
    cudaFuncAttributes attrs{};
    status = cudaFuncGetAttributes(&attrs, k_expert<true>);
    if (status == cudaSuccess && attrs.maxDynamicSharedSizeBytes < X_DYN)
      status = cudaFuncSetAttribute(k_expert<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, X_DYN);
  }
  if (status != cudaSuccess) return status;
  prepare<<<1, NE, 0, stream>>>(a);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if (a.indexed) {
    dispatch<true><<<a.rows, HIDDEN / 16, 0, stream>>>(a);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    ExpertWeights w{a.up_gate, a.up_gate_scales, a.down, a.down_scales};
    status = qsa_expert_fused(a.quantized, a.quantized + a.rows * (HIDDEN / 2), w,
        a.counts, a.active, a.scales, NE, a.routes, a.routes + a.rows * NE,
        int(a.rows), a.routed, stream);
    if (status != cudaSuccess) return status;
    combine<true><<<a.rows, HIDDEN / 4, 0, stream>>>(a);
  } else {
    dispatch<false><<<a.rows, HIDDEN / 16, 0, stream>>>(a);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    ExpertP p{};
    p.w13 = a.up_gate;
    p.sf13 = a.up_gate_scales;
    p.w2 = a.down;
    p.sf2 = a.down_scales;
    p.alpha1 = reinterpret_cast<float2*>(a.scales);
    p.scales = a.scales + 2 * NE;
    p.alpha2 = p.scales + 2;
    p.cnt = reinterpret_cast<uint32_t*>(a.counts);
    p.next_job = reinterpret_cast<uint32_t*>(a.counts + NE);
    p.list_pack = reinterpret_cast<uint2*>(a.routes);
    p.xq = a.quantized;
    p.routed = a.routed;
    p.T = int(a.rows);
    k_expert<true><<<a.sms, X_THREADS, X_DYN, stream>>>(p);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    combine<false><<<a.rows, HIDDEN / 4, 0, stream>>>(a);
  }
  return cudaGetLastError();
}
}  // namespace prefill

extern "C" int32_t hlse_launch(prefill::Call* call, void* stream) {
  const auto status = prefill::run(*call, static_cast<cudaStream_t>(stream));
  if (status == cudaSuccess) return 0;
  std::snprintf(call->error, sizeof(call->error), "%s", cudaGetErrorString(status));
  return 1;
}
