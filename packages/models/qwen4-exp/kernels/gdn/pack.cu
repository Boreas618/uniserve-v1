// SPDX-License-Identifier: Apache-2.0
//
// Packs one gated delta + routed experts layer's weights (`weights.cuh`) from the rank's checkpoint
// shards (`pack.h`), once at the model's open. Every kernel here is a gather: a thread writes one
// 16-byte piece of the packed buffer (or one element of a small region) from the bytes of the
// shard it comes from, so the packing is exactly the layouts the layer's kernels read and nothing
// is computed except the small f32 regions (1 + the norm gains, exp(A_log), the experts' output
// scales).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "pack.h"
#include "weights.cuh"

namespace gdn {
namespace {

constexpr int THREADS = 256;

// A BF16 matrix `src` [rows][k] into 16-byte pieces of the tensor cores' K-major operand layout (`weights.cuh`):
// tiles of `tile` rows, step-major or tile-major. `reorder` takes the stream gate's up projection's rows in the
// order its kernels read them: a 128-row block holds 32 hidden positions x 4 streams, row 4 dd + s of block u
// being stream s's row 32 u + dd. A piece is (padded row, K step, column of 8 elements); rows past `rows` in the
// last tile's row groups are zero.
__global__ void pack_matrix(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int rows, int k, int tile,
                            int step_major, int reorder) {
  const int ksteps = k / 16, ntile = (rows + tile - 1) / tile;
  const int last_groups = tile_groups(rows, tile, ntile - 1);
  const int64_t padded = (int64_t)(ntile - 1) * tile + last_groups * 8;
  const int64_t pieces = padded * ksteps * 2;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < pieces; i += (int64_t)gridDim.x * blockDim.x) {
    const int c = (int)(i & 1);
    const int64_t rest = i >> 1;
    const int ks = (int)(rest % ksteps);
    const int prow = (int)(rest / ksteps);
    const int m = prow / tile, within = prow - m * tile, g = within >> 3, r = within & 7;
    const int groups = m == ntile - 1 ? last_groups : tile / 8;
    // row groups of every tile before m (all of them whole), and of the whole matrix
    const uint64_t before = (uint64_t)m * (tile / 8), total = (uint64_t)(ntile - 1) * (tile / 8) + last_groups;
    const uint64_t inside = (uint64_t)c * groups * 128 + g * 128 + r * 16;
    const uint64_t at = step_major ? (uint64_t)ks * total * 256 + before * 256 + inside
                                   : before * 256 * ksteps + (uint64_t)ks * groups * 256 + inside;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (prow < rows) {
      int row = prow;
      if (reorder) {
        const int u = prow / 128, w = prow % 128, dd = w / 4, s = w % 4;
        row = s * HIDDEN + 32 * u + dd;
      }
      v = *reinterpret_cast<const uint4*>(src + (size_t)row * k + ks * 16 + c * 8);
    }
    *reinterpret_cast<uint4*>(dst + at) = v;
  }
}

// The router's rows as a CUDA-core router reads them: [80 K blocks of 32][4 K columns of 8][ROUTER_ROWS][8] bf16.
__global__ void pack_router_cc(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst) {
  const int pieces = (HIDDEN / 8) * ROUTER_ROWS;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pieces; i += gridDim.x * blockDim.x) {
    const int column = i / ROUTER_ROWS, row = i - column * ROUTER_ROWS;   // column = 4 a + b
    *reinterpret_cast<uint4*>(dst + (size_t)i * 8) = *reinterpret_cast<const uint4*>(src + (size_t)row * HIDDEN + column * 8);
  }
}

// 16-byte pieces copied as they are.
__global__ void copy_pieces(const uint4* __restrict__ src, uint4* __restrict__ dst, int64_t pieces) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < pieces; i += (int64_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

struct Small {
  const float* norm[2];      // [10240] each
  const float* conv;         // [CONV_DIM * 4]
  const float* a_log;        // [VH]
  const float* dt_bias;      // [VH]
  const float* gnorm;        // [128]
  const float* up_gate_scale;   // [2][512]
  const float* down_scale;      // [512]
  const float* hidden_scale;    // [1]
  const float* gated_scale;     // [1]
};

// The f32 regions: 1 + each hyper-connection's norm gain, the taps, exp(A_log), dt_bias, the gated norm's gain, the
// experts' activation scales, and per expert its products' output scales (tensor scale x activation scale).
__global__ void pack_small(Small s, WeightLayout L, uint8_t* __restrict__ packed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto out = [&](uint64_t off) { return reinterpret_cast<float*>(packed + off); };
  const float a13 = s.hidden_scale[0], a2 = s.gated_scale[0];
  if (i < HC * HIDDEN) {
    out(L.norm[0])[i] = 1.0f + s.norm[0][i];
    out(L.norm[1])[i] = 1.0f + s.norm[1][i];
  }
  if (i < CONV_DIM * CONV_WIDTH) out(L.conv)[i] = s.conv[i];
  if (i < VH) {
    out(L.a)[i] = expf(s.a_log[i]);
    out(L.dt_bias)[i] = s.dt_bias[i];
  }
  if (i < HD) out(L.gnorm)[i] = s.gnorm[i];
  if (i == 0) {
    out(L.scales)[0] = a13;
    out(L.scales)[1] = a2;
  }
  if (i < NE) {
    // up_gate_scale follows Nvfp4FusedMoe's [up_proj, gate_proj] order: row 0 is up, row 1 is gate.
    out(L.alpha1)[2 * i] = s.up_gate_scale[NE + i] * a13;
    out(L.alpha1)[2 * i + 1] = s.up_gate_scale[i] * a13;
    out(L.alpha2)[i] = s.down_scale[i] * a2;
  }
}

int32_t refuse(hlse_gdn_pack_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

int32_t run(hlse_gdn_pack_call* call, cudaStream_t stream) {
  if (call->packed_bytes != (int64_t)kW.total) return refuse(call, "the packed buffer is not the size of one layer's packed weights");
  uint8_t* packed = static_cast<uint8_t*>(call->packed);
  const int grid = 1024;
  auto matrix = [&](const void* src, uint64_t off, int rows, int k, int tile, int step_major, int reorder) {
    pack_matrix<<<grid, THREADS, 0, stream>>>(static_cast<const uint16_t*>(src), packed + off, rows, k, tile, step_major, reorder);
  };
  const void* downs[2] = {call->attn_down, call->mlp_down};
  const void* ups[2] = {call->attn_up, call->mlp_up};
  for (int i = 0; i < 2; i++) {
    matrix(downs[i], kW.down_k[i], DOWN_ROWS, HC * HIDDEN, 128, 1, 0);
    matrix(downs[i], kW.down_t[i], DOWN_ROWS, HC * HIDDEN, 128, 0, 0);
    matrix(ups[i], kW.up[i], HC * HIDDEN, HC_RANK, 128, 0, 1);
    matrix(ups[i], kW.up160[i], HC * HIDDEN, HC_RANK, 160, 0, 1);
  }
  matrix(call->in_proj, kW.inproj, INPROJ_ROWS, HIDDEN, 128, 0, 0);
  matrix(call->out_proj, kW.outproj, HIDDEN, Z_DIM, 128, 0, 0);
  matrix(call->router, kW.router, ROUTER_ROWS, HIDDEN, 128, 0, 0);
  matrix(call->shared_down, kW.shdown, HIDDEN, ED, 128, 0, 0);
  pack_router_cc<<<grid, THREADS, 0, stream>>>(static_cast<const uint16_t*>(call->router), reinterpret_cast<uint16_t*>(packed + kW.router_cc));
  copy_pieces<<<grid, THREADS, 0, stream>>>(static_cast<const uint4*>(call->shared_down), reinterpret_cast<uint4*>(packed + kW.shrows), (int64_t)HIDDEN * ED * 2 / 16);
  Small s{};
  s.norm[0] = static_cast<const float*>(call->attn_norm);
  s.norm[1] = static_cast<const float*>(call->mlp_norm);
  s.conv = static_cast<const float*>(call->conv);
  s.a_log = static_cast<const float*>(call->a_log);
  s.dt_bias = static_cast<const float*>(call->dt_bias);
  s.gnorm = static_cast<const float*>(call->norm);
  s.up_gate_scale = static_cast<const float*>(call->up_gate_scale);
  s.down_scale = static_cast<const float*>(call->down_scale);
  s.hidden_scale = static_cast<const float*>(call->hidden_scale);
  s.gated_scale = static_cast<const float*>(call->gated_scale);
  pack_small<<<(HC * HIDDEN + THREADS - 1) / THREADS, THREADS, 0, stream>>>(s, kW, packed);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(e));
}

}  // namespace
}  // namespace gdn

extern "C" int32_t hlse_launch(hlse_gdn_pack_call* call, void* stream) {
  if (call == nullptr) return 1;
  try {
    return gdn::run(call, static_cast<cudaStream_t>(stream));
  } catch (...) {
    std::snprintf(call->error, sizeof(call->error), "%s", "the layer's packing failed without stating why");
    return 1;
  }
}
