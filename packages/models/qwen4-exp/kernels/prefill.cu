// SPDX-License-Identifier: Apache-2.0
// The routed experts of a prompt step, for a gated delta layer and a sparse attention layer
// alike: both store their experts in the layout the routed-expert kernel reads
// (`gdn/experts.cuh`), and this module borrows the registered weights in place. The step routes
// and quantizes each token once, runs `k_expert<true>` over the experts' token lists, then sums
// each token's routed outputs in router order.
#include "experts.cuh"
#include "hlse_abi.h"
#include <hlse_device.h>
#include "hlse_plan.h"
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
  int* routes;
  float* routed;
  uint16_t* out;
  int64_t rows, sms;
  char error[HLSE_MESSAGE];
};

static_assert(offsetof(Call, error) == 20 * sizeof(uint64_t));

// `scales` holds, in order: each expert's GEMM1 output scales as a (gate, up) pair, `[512]`
// float2; the two activation scales `k_expert` reads (`ExpertP::scales`); each expert's GEMM2
// output scale, `[512]`. `counts[e]` is expert `e`'s tokens so far and `counts[512]` the next
// task `k_expert` claims, so all of them start at zero.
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
  reinterpret_cast<float2*>(a.scales)[e] = make_float2(gate, up);
  a.scales[2 * NE + 2 + e] = a.down_scale[e] * a.gated_scale[0];
}

// One block a token: its ten routes appended to their experts' lists, each entry the route's slot
// `token · 10 + choice` (`k_expert<true>` recovers the token from it), and its row quantized to
// NVFP4 once for every expert it routes to.
__global__ void dispatch(const __grid_constant__ Call a) {
#if GDN_TARGET
  const int t = blockIdx.x, i = threadIdx.x;
  if (a.live && t >= *a.live) return;
  if (i < TOPK) {
    const int slot = t * TOPK + i;
    const int e = a.ids[slot];
    const int position = atomicAdd(a.counts + e, 1);
    reinterpret_cast<uint2*>(a.routes)[size_t(e) * a.rows + position] = make_uint2(slot, 0);
  }
  const auto src = a.hidden + size_t(t) * (HIDDEN / 8);
  auto values = a.quantized + size_t(t) * XQ_ROW;
  route_quant_block<true>(src[i * 2], src[i * 2 + 1], a.hidden_scale[0], values, values + HIDDEN / 2, i);
#endif
}

// Accumulate each output in router order, independently of the expert execution order.
// `k_expert<true>` has already applied each expert's GEMM2 output scale to its slot. Round the
// slot to BF16 before weighting and accumulating in FP32.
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
      const auto v = reinterpret_cast<const float4*>(base + k * HIDDEN)[col];
      sum.x += bfr(v.x) * a.weights[slot];
      sum.y += bfr(v.y) * a.weights[slot];
      sum.z += bfr(v.z) * a.weights[slot];
      sum.w += bfr(v.w) * a.weights[slot];
    }
  }
  reinterpret_cast<uint2*>(a.out + size_t(t) * HIDDEN)[col] =
      make_uint2(pack_bf2(sum.x, sum.y), pack_bf2(sum.z, sum.w));
#endif
}

// Sets `k_expert<true>`'s dynamic shared-memory attribute on the calling thread's device.
// Calling `cudaFuncSetAttribute` drains the device and acquires an internal driver lock that
// deadlocks against an open stream capture on another thread in the same process, so `hlse_plan`
// sets it once per device before any capture and `hlse_launch` skips the driver call once set.
cudaError_t set_attributes() {
  cudaFuncAttributes attrs{};
  cudaError_t status = cudaFuncGetAttributes(&attrs, k_expert<true>);
  if (status == cudaSuccess && attrs.maxDynamicSharedSizeBytes < X_DYN)
    status = cudaFuncSetAttribute(k_expert<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, X_DYN);
  return status;
}

cudaError_t attributes_on_device() {
  static hlse::OncePerDevice done;
  int device = 0;
  if (cudaError_t status = cudaGetDevice(&device)) return status;
  if (done.is_set(device)) return cudaSuccess;
  if (cudaError_t status = set_attributes()) return status;
  done.mark_set(device);
  return cudaSuccess;
}

cudaError_t run(const Call& a, cudaStream_t stream) {
  cudaError_t status = attributes_on_device();
  if (status != cudaSuccess) return status;
  prepare<<<1, NE, 0, stream>>>(a);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  dispatch<<<a.rows, HIDDEN / 16, 0, stream>>>(a);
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
  combine<<<a.rows, HIDDEN / 4, 0, stream>>>(a);
  return cudaGetLastError();
}
}  // namespace prefill

extern "C" int32_t hlse_launch(prefill::Call* call, void* stream) {
  const auto status = prefill::run(*call, static_cast<cudaStream_t>(stream));
  if (status == cudaSuccess) return 0;
  std::snprintf(call->error, sizeof(call->error), "%s", cudaGetErrorString(status));
  return 1;
}

// The module's plan entry (`hlse_plan.h`): runs the one-time per-device `cudaFuncSetAttribute`
// setup before any stream capture starts so a concurrent capture thread cannot deadlock on the
// driver lock. Launches nothing on the device (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(const prefill::Call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) return 1;
  const auto status = prefill::attributes_on_device();
  if (status == cudaSuccess) return 0;
  auto* reported = const_cast<prefill::Call*>(call);
  std::snprintf(reported->error, sizeof(reported->error), "%s", cudaGetErrorString(status));
  return 1;
}
