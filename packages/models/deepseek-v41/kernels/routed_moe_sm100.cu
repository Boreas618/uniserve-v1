// SPDX-License-Identifier: Apache-2.0
//
// Host launcher of the DeepSeek-V4.1 low-batch routed experts (1 to 48 rows) adapted from
// sgl-nvidia-mega deepseek_v41/sm103/moe@c77ff2e: the route kernel (`routed_route.cu` up to 8
// rows, `routed_route_wide.cu` above), GEMM1 (`routed_gemm1.cu`) and the pipelined GEMM2 at 96
// registers (`routed_gemm2_pipe.cu`), launched back to back on one stream with programmatic
// dependent launch, as upstream's `RoutedExpertGemm.__call__` launches them. The tensor maps are
// those of `routed_expert_gemm.py` bound to HLSE's weight layouts (each kernel's header
// states its layout).
//
// Operands (`hlse_routed_experts_call`):
// - `codes` `[tokens, 5120]` FP8 E4M3 and `scales` `[tokens, 160]` UE8M0: the MXFP8 input.
// - `routes` `[tokens, 2 * top]` I32: each token's experts, then its weights' FP32 bits.
// - `w13` `[held, 1152, 2560]` FP4 (w1 rows, then w3 rows) and `w13_scales` `[held, 9, 40, 512]`
//   packed slabs; `w2` `[held, 5120, 288]` FP4 and `w2_scales` `[held, 5120, 18]` UE8M0.
// - `record` (I32, `4 + 2 * cta_words + 8 * ctas`), `permuted` (`[tokens * top]` I32),
//   `h` (`[8 * ctas, 640]` FP8) and `h_scales` (`8 * ctas * 20` rounded up to 128 rows):
//   the chain's scratch, written before it is read. A null `permuted` means the route record
//   is already in `record`, written by the router's one-cluster gate_route (upstream's gate_route
//   slot: the same Build over the same ids at 1-8 rows), so the chain launches no route kernel
//   and GEMM1 follows the router directly.
// - `out` `[tokens * top, 5120]` FP32: route `token * top + k`'s row, `w * bf16(h W2^T)`.
// `ctas = filled + (slots - filled) / 8` with `slots = tokens * top`, `filled = min(held,
// slots)`: the most 8-row tiles any routing of the slots makes (upstream's `max_ctas`).

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "hlse_plan.h"

typedef struct hlse_routed_experts_call {
  const void* codes_ptr;
  const void* scales_ptr;
  const void* routes_ptr;
  const void* w13_ptr;
  const void* w13_scales_ptr;
  const void* w2_ptr;
  const void* w2_scales_ptr;
  void* record_ptr;
  void* permuted_ptr;
  void* h_ptr;
  void* h_scales_ptr;
  void* out_ptr;
  int64_t tokens;
  int64_t top;
  int64_t held;
  int64_t first;
  int64_t limit_bits;  // the SwiGLU limit's FP32 bits
  char error[512];
} hlse_routed_experts_call;

static_assert(sizeof(hlse_routed_experts_call) == 648,
              "hlse_routed_experts_call size must match routed_moe_build.py");
static_assert(offsetof(hlse_routed_experts_call, error) == 136,
              "hlse_routed_experts_call::error offset must match metadata.json");

// The kernels, defined in their own translation units (their parameter types as they declare
// them: CUtensorMap by value, byte pointers as `uint8_t`).
extern "C" __global__ void dsv41_routed_expert_route(
    const int* ids, int ids_stride, int* permuted, int* record, unsigned int* barrier, int rows,
    int top_k, int experts, int expert_offset);
extern "C" __global__ void dsv41_routed_expert_route_wide(
    const int* ids, int ids_stride, int* permuted, int* record, int rows, int top_k, int experts,
    int expert_offset);
extern "C" __global__ void dsv41_routed_expert_gemm1(
    const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap SFA, uint8_t* X,
    uint8_t* XS, int* route, float clamp_limit, uint16_t* H, uint8_t* HS, int cta_words,
    int top_k, int narrow);
extern "C" __global__ void dsv41_routed_expert_gemm2(
    const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap A_tail,
    const uint8_t* A_weights, const uint8_t* SFA, const __grid_constant__ CUtensorMap H,
    uint8_t* HS, int* route, float* Y, const int* routes, int top_k, int experts,
    int cta_words);

namespace {

constexpr int kHidden = 5120;
constexpr int kSlice = 576;   // the rank's intermediate columns of one expert
constexpr int kPadded = 640;  // the intermediate's row, padded to whole 128-K chunks
constexpr int kTile = 8;
constexpr int kGemm1Units = 9;   // 64-column units of the 576-wide slice (18 narrow ones)
constexpr int kGemm2Units = 40;  // 128-row units of the 5120 outputs
constexpr int kMaxRows = 48;     // upstream's SERVED_MAX_ROWS
constexpr int kRouteRows = 8;    // routed_route.cu's bound; routed_route_wide.cu above
constexpr int kMaxExperts = 384;
// launch.json: block 512, dynamic shared memory of gemm1 and gemm2_pipe
constexpr int kThreads = 512;
constexpr size_t kGemm1Smem = 216832;
constexpr size_t kGemm2Smem = 182912;
constexpr int kMaxDevices = 16;

int32_t fail(hlse_routed_experts_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "routed_experts: %s", message);
  return 1;
}

int max_ctas(int rows, int top, int experts) {
  const int slots = rows * top;
  const int filled = experts < slots ? experts : slots;
  return filled + (slots - filled) / kTile;
}

int cta_words(int ctas) { return (ctas + 3) / 4 * 4; }

// Each device's multiprocessor count, read once by ensure_smem.
int device_sms[kMaxDevices];

// The two GEMMs' dynamic shared memory opt-in and the device's multiprocessor count, once per
// device. The plan entry sets them before any capture of a launch; a launch no plan preceded sets
// them itself, possibly while a capture is open, so the thread's capture mode is relaxed meanwhile.
cudaError_t ensure_smem(int device) {
  static std::atomic<bool> ready[kMaxDevices];
  static std::mutex lock;
  if (ready[device].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> guard(lock);
  if (ready[device].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(dsv41_routed_expert_gemm1),
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kGemm1Smem));
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(dsv41_routed_expert_gemm2),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kGemm2Smem));
  }
  if (err == cudaSuccess) {
    err = cudaDeviceGetAttribute(&device_sms[device], cudaDevAttrMultiProcessorCount, device);
  }
  if (swapped) {
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
  if (err == cudaSuccess) {
    ready[device].store(true, std::memory_order_release);
  }
  return err;
}

template <typename... Params, typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Params...), dim3 grid, int threads, size_t smem, cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

bool encode(
    CUtensorMap* map, CUtensorMapDataType type, cuuint32_t rank, const void* base,
    const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
    CUtensorMapSwizzle swizzle) {
  const cuuint32_t elements[5] = {1u, 1u, 1u, 1u, 1u};
  return cuTensorMapEncodeTiled(
             map, type, rank, const_cast<void*>(base), dims, strides, box, elements,
             CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_routed_experts_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  const int rows = static_cast<int>(call->tokens);
  const int top = static_cast<int>(call->top);
  const int held = static_cast<int>(call->held);
  if (rows <= 0) {
    return 0;
  }
  if (rows > kMaxRows || top < 1 || top > 8 || held <= 0 || held > kMaxExperts ||
      held % 32 != 0 || call->first < 0) {
    return fail(call, "requires 1..48 rows, top 1..8 and a multiple of 32 up to 384 experts");
  }
  if (call->codes_ptr == nullptr || call->scales_ptr == nullptr || call->routes_ptr == nullptr ||
      call->w13_ptr == nullptr || call->w13_scales_ptr == nullptr || call->w2_ptr == nullptr ||
      call->w2_scales_ptr == nullptr || call->record_ptr == nullptr ||
      call->h_ptr == nullptr || call->h_scales_ptr == nullptr ||
      call->out_ptr == nullptr) {
    return fail(call, "null operand pointer");
  }
  if (((reinterpret_cast<uintptr_t>(call->w13_ptr) | reinterpret_cast<uintptr_t>(call->w2_ptr)) &
       31u) != 0u ||
      ((reinterpret_cast<uintptr_t>(call->w13_scales_ptr) |
        reinterpret_cast<uintptr_t>(call->h_ptr) | reinterpret_cast<uintptr_t>(call->codes_ptr) |
        reinterpret_cast<uintptr_t>(call->scales_ptr)) &
       15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->w2_scales_ptr) & 1u) != 0u) {
    return fail(call, "operand pointer alignment violation");
  }

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail(call, "invalid CUDA device");
  }
  cudaError_t err = ensure_smem(device);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  const int ctas = max_ctas(rows, top, held);
  const int words = cta_words(ctas);
  const uint64_t experts = static_cast<uint64_t>(held);
  // GEMM1 runs one CTA per SM. When its 64-column tiles fit in two waves or fewer, the second
  // wave leaves SMs idle while the rest stream their tiles; 32-column (narrow) tiles stream the
  // same bytes per output over twice the tiles, keeping more SMs reading. Wider batches already
  // fill every wave, where narrow tiles would only add per-tile pipeline fill.
  const int narrow = kGemm1Units * ctas <= 2 * device_sms[device] ? 1 : 0;

  // GEMM1's weights: w13 rows as TMEM lanes 32 w + 16 p + 8 h + j, columns 16 w + 2 j + p of w1
  // (h = 0) or w3 (h = 1, 576 rows on): {K, row pairs, h, p, w}.
  CUtensorMap w13_map{};
  {
    const uint64_t row = kHidden / 2;  // 2560 bytes
    const cuuint64_t dims[5] = {kHidden, experts * kSlice, 2, 2, 4};
    const cuuint64_t strides[4] = {2 * row, kSlice * row, row, 16 * row};
    // A narrow unit loads half the column groups (w < 2): its 64 rows.
    const cuuint32_t box[5] = {128, 8, 2, 2, narrow ? 2u : 4u};
    if (!encode(&w13_map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 5, call->w13_ptr, dims,
                strides, box, CU_TENSOR_MAP_SWIZZLE_128B)) {
      return fail(call, "cuTensorMapEncodeTiled failed for w13");
    }
  }
  // GEMM1's weight scales: the packed slabs as rows of 256 bytes, 8 rows (4 atoms) a load.
  CUtensorMap w13_scale_map{};
  {
    const cuuint64_t dims[2] = {256, experts * kGemm1Units * (kHidden / 128) * 2};
    const cuuint64_t strides[1] = {256};
    const cuuint32_t box[2] = {256, 8};
    if (!encode(&w13_scale_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, call->w13_scales_ptr, dims,
                strides, box, CU_TENSOR_MAP_SWIZZLE_NONE)) {
      return fail(call, "cuTensorMapEncodeTiled failed for the w13 scales");
    }
  }
  // GEMM2's weights: K [0, 512) of w2's 288-byte rows, and K [512, 640) from byte 256 on (the
  // tensor's last row excluded, the loader writes it).
  CUtensorMap w2_map{};
  CUtensorMap w2_tail_map{};
  {
    const cuuint64_t rows_total = experts * kHidden;
    const cuuint64_t strides[1] = {kSlice / 2};
    const cuuint32_t box[2] = {128, 128};
    const cuuint64_t dims[2] = {512, rows_total};
    const cuuint64_t tail_dims[2] = {128, rows_total - 1};
    const uint8_t* tail = static_cast<const uint8_t*>(call->w2_ptr) + 256;
    if (!encode(&w2_map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2, call->w2_ptr, dims, strides,
                box, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !encode(&w2_tail_map, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, 2, tail, tail_dims, strides,
                box, CU_TENSOR_MAP_SWIZZLE_128B)) {
      return fail(call, "cuTensorMapEncodeTiled failed for w2");
    }
  }
  // GEMM2's intermediate: [8 ctas, 640] bytes as {640, rows}, box {128, 8} (upstream's map).
  CUtensorMap h_map{};
  {
    const cuuint64_t dims[2] = {kPadded, static_cast<cuuint64_t>(kTile) * ctas};
    const cuuint64_t strides[1] = {kPadded};
    const cuuint32_t box[2] = {128, kTile};
    if (!encode(&h_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, call->h_ptr, dims, strides, box,
                CU_TENSOR_MAP_SWIZZLE_128B)) {
      return fail(call, "cuTensorMapEncodeTiled failed for the intermediate");
    }
  }

  const int* routes = static_cast<const int*>(call->routes_ptr);
  int* record = static_cast<int*>(call->record_ptr);
  int* permuted = static_cast<int*>(call->permuted_ptr);
  const int first = static_cast<int>(call->first);
  if (permuted == nullptr) {
    if (rows > kRouteRows) {
      return fail(call, "a route record built by the router covers at most 8 rows");
    }
  } else if (rows <= kRouteRows && rows * top <= 64) {
    err = launch_pdl(
        dsv41_routed_expert_route, dim3(1), 64, 0, stream, routes, 2 * top, permuted, record,
        static_cast<unsigned int*>(nullptr), rows, top, held, first);
  } else {
    err = launch_pdl(
        dsv41_routed_expert_route_wide, dim3(1), 512, 0, stream, routes, 2 * top, permuted,
        record, rows, top, held, first);
  }
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }

  float limit = 0.0f;
  const uint32_t limit_bits = static_cast<uint32_t>(call->limit_bits);
  std::memcpy(&limit, &limit_bits, sizeof(limit));
  err = launch_pdl(
      dsv41_routed_expert_gemm1, dim3(kGemm1Units << narrow, ctas), kThreads, kGemm1Smem, stream,
      w13_map,
      w13_scale_map, static_cast<uint8_t*>(const_cast<void*>(call->codes_ptr)),
      static_cast<uint8_t*>(const_cast<void*>(call->scales_ptr)), record, limit,
      static_cast<uint16_t*>(call->h_ptr), static_cast<uint8_t*>(call->h_scales_ptr), words, top,
      narrow);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  err = launch_pdl(
      dsv41_routed_expert_gemm2, dim3(kGemm2Units, ctas), kThreads, kGemm2Smem, stream, w2_map,
      w2_tail_map, static_cast<const uint8_t*>(call->w2_ptr),
      static_cast<const uint8_t*>(call->w2_scales_ptr), h_map,
      static_cast<uint8_t*>(call->h_scales_ptr), record, static_cast<float*>(call->out_ptr),
      routes, top, held, words);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  return 0;
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. It raises the two GEMMs' dynamic shared memory and
/// reads the device's multiprocessor count (`ensure_smem`), which every call shape shares, and
/// runs nothing on the device (`plan->runs` stays 0).
extern "C" int32_t hlse_plan(
    const hlse_routed_experts_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_routed_experts_call*>(call);
  reported->error[0] = '\0';
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    return fail(reported, "invalid CUDA device");
  }
  const cudaError_t err = ensure_smem(device);
  return err == cudaSuccess ? 0 : fail(reported, cudaGetErrorString(err));
}
