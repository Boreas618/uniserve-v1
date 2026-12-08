// Native CUDA 13 cuBLASLt MXFP8 (CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0)
// block-scaled dense GEMM module for `ops::mxfp8::Mxfp8Gemm`.
//
// Computes `out[:, g] = (codes[:, g] * a_scale[:, g]) * (weight[g] * w_scale[g])^T`
// for `g in 0..groups`, accumulating in FP32 and rounding once into `HLSE_OUTPUT_TYPE`
// (`CUDA_R_16BF` or `CUDA_R_32F`).
//
// Scale layout adaptation: cuBLASLt reads block scales in NVIDIA's 128x4 `VEC32_UE8M0`
// layout, so every call swizzles both operands' scales into that layout on the caller's stream:
//   - weight scales (`w_scale`, `[groups * (n / w_scale_block_n), k / 32]` U8 UE8M0), expanded
//     to one scale row per weight row, into `swizzled_w_scale`, unless the load already arranged
//     them so (`w_scale_block_n == 0`, `Mxfp8Gemm::WEIGHT_SCALES`): a weight's scales do not
//     change between calls, so a model that holds them arranged launches no swizzle for them;
//   - activation scales (`a_scale`, `[m, groups * k / 32]` U8 UE8M0) into `swizzled_a_scale`,
//     with programmatic dependent launch so the swizzle's launch overlaps its producer's tail.
//     When `a_scale_stride == 0` the producer already wrote the activation scales in the 128x4
//     layout as 1D `[groups * ceil128(m) * ceil4(k / 32)]` bytes: they go to cuBLASLt as they
//     are, with no swizzle launch and `swizzled_a_scale` unused.
//
// Device memory is the caller's: the swizzled scales and the cuBLASLt workspace are scratch of
// the forward that launches the product (`core.rs` sizes them), so they lie in the memory that
// forward's profile sizes and no two forwards share them. The module keeps only, for each device
// of the process, its cuBLASLt handle and its matmul plans per `(m, n, k, groups, strides,
// workspace)`, each built by the shape's first launch (`DeviceState`). No lock is held across
// device work: a plan is built with none and published under its device's lock.
//
// A plan's algorithm is agreed, not drawn: the module's selection table (`hlse_selections.h`,
// `ops::selection`), which the loader hands the module before any launch, keeps one algorithm per
// problem for every rank, thread, process and epoch of this module. A plan's build asks the table;
// only when nothing is recorded does it measure up to 8 cuBLASLt heuristics on the call's own
// data and propose the fastest, and the table answers with the first proposal recorded for the
// problem, which every other rank then reads instead of its own measurement.
//
// A plan is built outside any capture: building it runs cuBLASLt's first matmuls of its
// algorithms, which load the kernels they run and set their attributes, and those wait for the
// device under a lock of the whole process, where other ranks' threads of the process would
// queue behind it. The engine's planning walk hands every call of a bucket to the module's plan
// entry (`hlse_plan`, `hlse_planning.h`) before it captures any, and the entry builds the shape's
// plan and runs its algorithm once on a device whose cuBLASLt has not loaded that algorithm's
// kernels, on the plan's scratch, so a capture finds every plan of its shapes built and its
// kernels loaded. A capture that meets a shape with no plan fails, naming the shape, rather than
// build one there.
//
// A plan is immutable once built and shared by every thread that launches its shape on its
// device; the operation descriptor, which carries the call's scale pointers, is each call's own
// (`describe`).

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hlse_device.h"
#include "hlse_planning.h"
#include "hlse_selections.h"
#include "mxfp8_gemm.h"

#if !defined(HLSE_OUTPUT_TYPE) || !defined(HLSE_OUTPUT_BYTES)
#error "the kernel's constants define HLSE_OUTPUT_TYPE and HLSE_OUTPUT_BYTES"
#endif

namespace {

int fail(HlseMxfp8GemmCall* call, const char* format, ...) {
  va_list args;
  va_start(args, format);
  std::vsnprintf(call->error, sizeof(call->error), format, args);
  va_end(args);
  return 1;
}

const char* cublas_status(cublasStatus_t status) {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS:
      return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "cuBLASLt is not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "cuBLASLt allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "cuBLASLt refused an argument";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "cuBLASLt does not support this architecture";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "cuBLASLt does not support this combination";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "cuBLASLt execution failed";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "cuBLASLt internal error";
    default:
      return "cuBLASLt error";
  }
}

// Waits for the grid this launch depends on. A dependent launch may start while earlier kernels of
// the step still run, and the wait makes all their writes visible. The activation scales and the
// swizzled scale scratch belong to the step, so a swizzle reads and writes global memory only
// after this wait.
__device__ __forceinline__ void mxfp8_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" : : : "memory");
#endif
}

__device__ __forceinline__ void mxfp8_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#endif
}

// Coherent non-`.nc` global loads prevent `ptxas` from emitting `LDG.E.CONSTANT` or hoisting
// upstream dynamic activation-scale reads above `griddepcontrol.wait`.
__device__ __forceinline__ uint32_t mxfp8_ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint8_t mxfp8_ld_global_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return static_cast<uint8_t>(v);
}

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index within one group's [rows_pad, k_sf_pad] tile.
__device__ __forceinline__ size_t sf_swizzle_idx(int r, int c, int k_sf_tiles) {
  const int r_tile = r >> 7;
  const int c_tile = c >> 2;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  const int c_in_4 = c & 3;
  return (static_cast<size_t>(r_tile) * k_sf_tiles + c_tile) * 512ULL +
         (static_cast<size_t>(r_in_32) * 16ULL + r_sub * 4ULL + c_in_4);
}

__global__ void expand_swizzle_w_scale_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int groups,
    int n,
    int k_sf,
    int block_n,
    int n_pad,
    int k_sf_pad) {
  const int per_g = n_pad * k_sf_pad;
  const int total = groups * per_g;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int g = idx / per_g;
  const int rem = idx - g * per_g;
  const int r = rem / k_sf_pad;
  const int c = rem - r * k_sf_pad;

  uint8_t val = 127;
  if (r < n && c < k_sf) {
    const int src_row = g * (n / block_n) + (r / block_n);
    val = src[static_cast<size_t>(src_row) * k_sf + c];
  }
  const size_t out_off = static_cast<size_t>(g) * per_g + sf_swizzle_idx(r, c, k_sf_pad >> 2);
  dst[out_off] = val;
}

__global__ void swizzle_a_scale_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int groups,
    int m,
    int k_sf,
    int src_stride,
    int m_pad,
    int k_sf_pad) {
  const int per_g = m_pad * k_sf_pad;
  const int total = groups * per_g;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  mxfp8_pdl_wait();
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  mxfp8_pdl_trigger();
  if (idx < total) {
    const int g = idx / per_g;
    const int rem = idx - g * per_g;
    const int r = rem / k_sf_pad;
    const int c = rem - r * k_sf_pad;

    uint8_t val = 127;
    if (r < m && c < k_sf) {
      val = mxfp8_ld_global_u8(src + static_cast<size_t>(r) * src_stride + g * k_sf + c);
    }
    const size_t out_off = static_cast<size_t>(g) * per_g + sf_swizzle_idx(r, c, k_sf_pad >> 2);
    dst[out_off] = val;
  }
}

// Fast 4-byte vectorized UE8M0 activation scale swizzle when k_sf and src_stride are multiples of 4.
// In NVIDIA's 128x4 VEC32_UE8M0 layout, the 4 consecutive K-scale bytes (c_in_4 = 0..3) are
// contiguous in both source and swizzled destination, cutting grid size 4x with 32-bit coalescing.
__global__ void swizzle_a_scale_u32_kernel(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    int groups,
    int m,
    int k_sf4,
    int src_stride4,
    int m_pad) {
  const int per_g4 = m_pad * k_sf4;
  const int total4 = groups * per_g4;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  mxfp8_pdl_wait();
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  mxfp8_pdl_trigger();
  if (idx < total4) {
    const int g = idx / per_g4;
    const int rem = idx - g * per_g4;
    const int r = rem / k_sf4;
    const int c4 = rem - r * k_sf4;

    uint32_t val = 0x7f7f7f7fu;
    if (r < m) {
      val = mxfp8_ld_global_u32(src + static_cast<size_t>(r) * src_stride4 + g * k_sf4 + c4);
    }
    const int r_tile = r >> 7;
    const int r_in_32 = r & 31;
    const int r_sub = (r >> 5) & 3;
    const size_t out_off4 = static_cast<size_t>(g) * per_g4 +
                            (static_cast<size_t>(r_tile) * k_sf4 + c4) * 128ULL +
                            (static_cast<size_t>(r_in_32) * 4ULL + r_sub);
    dst[out_off4] = val;
  }
}

/// The call's scratch: the cuBLASLt workspace and its bytes.
struct Workspace {
  void* ptr;
  size_t bytes;
};

/// The table of this module's kernel selections, handed over by the loader through
/// `hlse_selections` before any launch; it lives as long as the process.
std::atomic<const hlse_selection_table*> selection_table{nullptr};

/// A problem as the selection table keys it, beside this module's key (which states the output
/// type): the cuBLASLt version, whose algorithms a recorded choice names, and the shape, strides
/// and workspace of the products. Eight 64-bit words, so it holds no padding.
struct Problem {
  int64_t library;
  int64_t groups;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t a_row_stride;
  int64_t out_row_stride;
  int64_t workspace_bytes;
};
static_assert(sizeof(Problem) == 8 * sizeof(int64_t), "a problem's bytes hold no padding");

/// One shape's identity among a device's plans.
struct PlanKey {
  int64_t groups;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t a_row_stride;
  int64_t out_row_stride;
  int64_t workspace_bytes;

  bool operator==(const PlanKey& o) const {
    return groups == o.groups && m == o.m && n == o.n && k == o.k &&
           a_row_stride == o.a_row_stride && out_row_stride == o.out_row_stride &&
           workspace_bytes == o.workspace_bytes;
  }
};

struct PlanKeyHash {
  size_t operator()(const PlanKey& k) const {
    size_t h = 0;
    const int64_t vals[] = {k.groups,         k.m, k.n, k.k, k.a_row_stride,
                            k.out_row_stride, k.workspace_bytes};
    for (int64_t v : vals) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

/// Initializes `operation`, host storage the caller owns, as the matmul operation of one call: an
/// FP32-accumulated product of the weight (A, transposed) and the activation codes (B), each
/// scaled by `VEC32_UE8M0` blocks in the 128x4 layout at `weight_scale` and `codes_scale`.
///
/// The scale pointers are per-call state, and cuBLASLt takes an operation's attributes when
/// `cublasLtMatmul` enqueues the product: it writes them into the launch's parameters, which a
/// captured graph keeps and replays without running host code. One descriptor shared by every
/// call of a shape would let two threads that enqueue that shape at once (the engine's
/// concurrent warm-up captures) interleave one call's attribute writes with the other's enqueue,
/// and one graph would keep the other capture's scales. So no call writes a descriptor another
/// call can read: each describes its own operation in host storage of its own, which costs a
/// few host writes and no allocation, needs no lock, and is free when cuBLASLt returns
/// (`cublasLtMatmulDescInit` leaves nothing to destroy).
cublasStatus_t describe(cublasLtMatmulDesc_t operation, const void* weight_scale,
                        const void* codes_scale) {
  cublasStatus_t status = cublasLtMatmulDescInit(operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t transpose = CUBLAS_OP_T;
  const cublasOperation_t keep = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                            sizeof(transpose));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status =
        cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &keep, sizeof(keep));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode,
                                            sizeof(mode));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode,
                                            sizeof(mode));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &weight_scale, sizeof(weight_scale));
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                            &codes_scale, sizeof(codes_scale));
  }
  return status;
}

/// One shape's matmul: the operand layouts and the algorithm chosen for them, with the bytes of
/// workspace it uses. Built with no lock held, published by its device's state and read-only
/// afterwards, so concurrent calls share it without synchronization; the operation is each call's
/// own (`describe`).
struct Plan {
  cublasLtMatrixLayout_t la = nullptr;
  cublasLtMatrixLayout_t lb = nullptr;
  cublasLtMatrixLayout_t ld = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace_bytes = 0;
  bool batched = false;

  ~Plan() {
    if (la != nullptr) cublasLtMatrixLayoutDestroy(la);
    if (lb != nullptr) cublasLtMatrixLayoutDestroy(lb);
    if (ld != nullptr) cublasLtMatrixLayoutDestroy(ld);
  }
};

constexpr int kMaxHeur = 8;
/// Timed samples of each candidate, each of `kReps` products; its time is their minimum, which
/// work beside the measurement (another epoch's replays on the same GPU) can only raise.
constexpr int kSamples = 5;
constexpr int kReps = 3;

/// Measures each candidate of `heur` that fits the workspace on the sample operands (a call's
/// own, or a plan entry's scratch) and returns the index of the fastest: the smallest of its
/// samples, the lower index on an exact tie; `first`, the first candidate that fits, when none
/// could be timed; -1 with `error` set when the device fails. The candidates write the sample's
/// output with `beta = 0`, which a launch then computes again. Each candidate timed adds one to
/// `timed`.
int fastest(cublasLtHandle_t handle, const Plan* plan, cublasLtMatmulDesc_t operation,
            const cublasLtMatmulHeuristicResult_t* heur, int returned, int first,
            Workspace workspace, const void* sample_w, const void* sample_a, void* sample_out,
            cudaStream_t stream, int* timed, std::string* error) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto enqueue = [&](const cublasLtMatmulHeuristicResult_t& candidate) {
    return cublasLtMatmul(handle, operation, &alpha, sample_w, plan->la, sample_a, plan->lb,
                          &beta, sample_out, plan->ld, sample_out, plan->ld, &candidate.algo,
                          workspace.ptr, candidate.workspaceSize,
                          stream) == CUBLAS_STATUS_SUCCESS;
  };

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    if (e0 != nullptr) cudaEventDestroy(e0);
    if (e1 != nullptr) cudaEventDestroy(e1);
    return first;
  }
  int best_idx = first;
  float best_ms = 1e30f;
  bool failed = false;
  for (int h = 0; h < returned && !failed; ++h) {
    if (heur[h].state != CUBLAS_STATUS_SUCCESS || heur[h].workspaceSize > workspace.bytes) {
      continue;
    }
    // The first run outside the samples finishes cuBLASLt's lazy loading of the kernel.
    if (!enqueue(heur[h])) continue;
    *timed += 1;
    float candidate_ms = 1e30f;
    for (int sample = 0; sample < kSamples; ++sample) {
      cudaEventRecord(e0, stream);
      bool ran = true;
      for (int it = 0; it < kReps && ran; ++it) {
        ran = enqueue(heur[h]);
      }
      cudaEventRecord(e1, stream);
      cudaError_t sync_err = cudaEventSynchronize(e1);
      if (sync_err != cudaSuccess) {
        *error = std::string("mxfp8_gemm heuristic timing failed: ") +
                 cudaGetErrorString(sync_err);
        failed = true;
        break;
      }
      float ms = 1e30f;
      if (ran && cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) {
        candidate_ms = std::min(candidate_ms, ms);
      }
    }
    if (candidate_ms < best_ms) {
      best_ms = candidate_ms;
      best_idx = h;
    }
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return failed ? -1 : best_idx;
}

/// Builds the plan of the shape `key` on the calling thread's device, outside any capture: its
/// operand layouts, strided-batched when cuBLASLt has an algorithm for them, and the algorithm the
/// selection table records for the problem, checked to run it. When the table records none, this
/// call measures the candidates cuBLASLt's heuristic offers on `stream` over the sample operands
/// (`sample_*`: a plan entry's scratch, or an eager launch's own operands), whose output it
/// overwrites, and proposes the fastest, adding the candidates it timed to `timed`; the table
/// answers with the first proposal recorded, which may be another rank's.
///
/// It takes no lock, so no other thread, of this device or another, waits for its device work.
/// The timing waits only for the work on `stream` before it: a plan entry's stream, which the
/// planning walk orders behind nothing else and on which it issues no collective, so the wait
/// meets no other rank. Returns null with `error` set when cuBLASLt offers no algorithm for the
/// shape, the timing fails, or the table fails.
/// Scratch operands zeroed lazily right before any GPU execution in `hlse_plan`, so returning
/// `plan->runs == 0` never leaves an async `cudaMemsetAsync` writing into `PlanningRegion`.
struct PlannedZero {
  void* codes = nullptr;
  size_t codes_bytes = 0;
  void* a_scale = nullptr;
  size_t a_scale_bytes = 0;
  void* w_scale = nullptr;
  size_t w_scale_bytes = 0;
  bool* zeroed = nullptr;
};

bool zero_planned_operands(const PlannedZero& targets, cudaStream_t stream, std::string* error) {
  if (targets.zeroed != nullptr && *targets.zeroed) {
    return true;
  }
  for (const auto& [zeroed, bytes] : {std::make_pair(targets.codes, targets.codes_bytes),
                                      std::make_pair(targets.a_scale, targets.a_scale_bytes),
                                      std::make_pair(targets.w_scale, targets.w_scale_bytes)}) {
    if (zeroed == nullptr || bytes == 0) {
      continue;
    }
    const cudaError_t err = cudaMemsetAsync(zeroed, 0, bytes, stream);
    if (err != cudaSuccess) {
      *error = std::string("zeroing the planned operands: ") + cudaGetErrorString(err);
      return false;
    }
  }
  if (targets.zeroed != nullptr) {
    *targets.zeroed = true;
  }
  return true;
}

std::unique_ptr<Plan> build_plan(
    const PlanKey& key,
    cublasLtHandle_t handle,
    Workspace workspace,
    const void* sample_w,
    const void* sample_a,
    void* sample_out,
    const void* sample_wsf,
    const void* sample_asf,
    cudaStream_t stream,
    int* timed,
    std::string* error,
    const PlannedZero* zero = nullptr) {
  auto plan = std::make_unique<Plan>();
  // The building call's own operation, over its sample scales, for the heuristic and the timing.
  cublasLtMatmulDescOpaque_t operation;
  cublasStatus_t status = describe(&operation, sample_wsf, sample_asf);
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(
        &plan->la, CUDA_R_8F_E4M3, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.n), key.k);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(
        &plan->lb, CUDA_R_8F_E4M3, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.m), key.a_row_stride);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(
        &plan->ld, HLSE_OUTPUT_TYPE, static_cast<uint64_t>(key.n), static_cast<uint64_t>(key.m),
        key.out_row_stride);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    *error = std::string("building mxfp8_gemm descriptors: ") + cublas_status(status);
    return nullptr;
  }

  // Use strided-batched cuBLASLt MXFP8 when `groups > 1` so grouped projections (`wo_a`) run in
  // one matmul launch instead of `groups` sequential launches.
  if (key.groups > 1) {
    int bc = static_cast<int>(key.groups);
    int64_t stride_w = key.n * key.k;
    int64_t stride_a = key.k;
    int64_t stride_d = key.n;
    cublasStatus_t bst = cublasLtMatrixLayoutSetAttribute(
        plan->la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    if (bst == CUBLAS_STATUS_SUCCESS) {
      bst = cublasLtMatrixLayoutSetAttribute(
          plan->lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    }
    if (bst == CUBLAS_STATUS_SUCCESS) {
      bst = cublasLtMatrixLayoutSetAttribute(
          plan->ld, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    }
    if (bst == CUBLAS_STATUS_SUCCESS) {
      bst = cublasLtMatrixLayoutSetAttribute(
          plan->la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_w, sizeof(stride_w));
    }
    if (bst == CUBLAS_STATUS_SUCCESS) {
      bst = cublasLtMatrixLayoutSetAttribute(
          plan->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
    }
    if (bst == CUBLAS_STATUS_SUCCESS) {
      bst = cublasLtMatrixLayoutSetAttribute(
          plan->ld, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d));
    }
    if (bst == CUBLAS_STATUS_SUCCESS) {
      plan->batched = true;
    }
  }

  cublasLtMatmulPreference_t pref = nullptr;
  status = cublasLtMatmulPreferenceCreate(&pref);
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace.bytes, sizeof(workspace.bytes));
  }
  cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
  int returned = 0;
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulAlgoGetHeuristic(
        handle, &operation, plan->la, plan->lb, plan->ld, plan->ld, pref, kMaxHeur, heur, &returned);
  }
  // If cuBLASLt has no strided-batched algorithm for this shape, fall back cleanly to per-group.
  if (plan->batched && (status != CUBLAS_STATUS_SUCCESS || returned < 1)) {
    plan->batched = false;
    int bc = 1;
    int64_t zero = 0;
    cublasLtMatrixLayoutSetAttribute(plan->la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(plan->lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(plan->ld, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(plan->la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &zero, sizeof(zero));
    cublasLtMatrixLayoutSetAttribute(plan->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &zero, sizeof(zero));
    cublasLtMatrixLayoutSetAttribute(plan->ld, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &zero, sizeof(zero));
    returned = 0;
    status = cublasLtMatmulAlgoGetHeuristic(
        handle, &operation, plan->la, plan->lb, plan->ld, plan->ld, pref, kMaxHeur, heur, &returned);
  }
  if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
  if (status != CUBLAS_STATUS_SUCCESS || returned < 1) {
    *error = std::string("asking cuBLASLt for MXFP8 algorithm: ") +
             (status == CUBLAS_STATUS_SUCCESS ? "no algorithm fits this shape" : cublas_status(status));
    return nullptr;
  }

  int first = -1;
  for (int h = 0; h < returned; ++h) {
    if (heur[h].state == CUBLAS_STATUS_SUCCESS && heur[h].workspaceSize <= workspace.bytes) {
      first = h;
      break;
    }
  }
  if (first < 0) {
    *error = "no valid cuBLASLt MXFP8 algorithm fits workspace";
    return nullptr;
  }

  // The algorithm is the one the selection table records for the problem. Only a problem it
  // records nothing for is measured here; the table answers with the first proposal recorded.
  const hlse_selection_table* table = selection_table.load(std::memory_order_acquire);
  if (table == nullptr) {
    *error = "no selection table is bound to the module (`hlse_selections`), which its "
             "loader hands it before any launch";
    return nullptr;
  }
  const Problem problem{static_cast<int64_t>(cublasLtGetVersion()),
                        key.groups,
                        key.m,
                        key.n,
                        key.k,
                        key.a_row_stride,
                        key.out_row_stride,
                        key.workspace_bytes};
  const auto* problem_bytes = reinterpret_cast<const uint8_t*>(&problem);
  char message[HLSE_MESSAGE] = {};
  cublasLtMatmulAlgo_t algorithm{};
  const int found = table->find(table->handle, problem_bytes, sizeof(problem),
                                reinterpret_cast<uint8_t*>(&algorithm), sizeof(algorithm),
                                message);
  if (found < 0) {
    *error = std::string("reading the selection of the MXFP8 product: ") + message;
    return nullptr;
  }
  if (found == 0) {
    int proposed = first;
    if (returned > 1 && sample_w != nullptr && sample_a != nullptr && sample_out != nullptr) {
      if (zero != nullptr && !zero_planned_operands(*zero, stream, error)) {
        return nullptr;
      }
      proposed = fastest(handle, plan.get(), &operation, heur, returned, first, workspace,
                         sample_w, sample_a, sample_out, stream, timed, error);
      if (proposed < 0) {
        return nullptr;
      }
    }
    algorithm = heur[proposed].algo;
    if (table->agree(table->handle, problem_bytes, sizeof(problem),
                     reinterpret_cast<uint8_t*>(&algorithm), sizeof(algorithm), message) != 0) {
      *error = std::string("agreeing on the selection of the MXFP8 product: ") + message;
      return nullptr;
    }
  }

  // A recorded algorithm is cuBLASLt's serialized description, which this cuBLASLt version (part
  // of the problem) restores; cuBLASLt checks that it runs these products and states the
  // workspace it takes.
  cublasLtMatmulHeuristicResult_t checked{};
  status = cublasLtMatmulAlgoCheck(handle, &operation, plan->la, plan->lb, plan->ld, plan->ld,
                                   &algorithm, &checked);
  if (status != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS ||
      checked.workspaceSize > workspace.bytes) {
    *error = std::string("the selected MXFP8 algorithm does not run this product: ") +
             cublas_status(status != CUBLAS_STATUS_SUCCESS ? status : checked.state);
    return nullptr;
  }
  plan->algo = algorithm;
  plan->workspace_bytes = checked.workspaceSize;
  return plan;
}

/// One device's cuBLASLt state: its handle and its plans by shape, which only threads launching
/// on that device read.
///
/// Its lock guards the two maps' contents and is never held across a CUDA or cuBLASLt call. The
/// ranks of a tensor group in one process are its devices' threads, which meet in collectives;
/// a thread that held a lock across its device's work while another rank's thread waited for
/// that lock to issue its own launches would let the first rank's device work wait on a rank
/// that cannot proceed. So the handle and each plan are made outside the lock and published
/// under it: when two threads of the device make the same one at once, the first published is
/// kept and the other discarded. Both carry the selection table's one algorithm for the problem,
/// as does every other device's plan of it.
class DeviceState {
 public:
  ~DeviceState() { clear(); }

  void clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    plans_.clear();
    if (handle_ != nullptr) {
      int device = 0;
      if (cudaGetDevice(&device) == cudaSuccess) {
        cublasLtDestroy(handle_);
      }
      handle_ = nullptr;
    }
  }

  /// The device's handle, created by its first use, outside a capture: creating it is host
  /// work a capture cannot record (the plan entry makes the first use).
  cublasLtHandle_t handle(bool capturing, std::string* error) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      if (handle_ != nullptr) {
        return handle_;
      }
    }
    if (capturing) {
      *error = "the cuBLASLt handle has not been created on this device yet; "
               "run this module once outside a capture first";
      return nullptr;
    }

    cublasLtHandle_t created = nullptr;
    cublasStatus_t status = cublasLtCreate(&created);
    if (status != CUBLAS_STATUS_SUCCESS || created == nullptr) {
      *error = std::string("creating the cuBLASLt handle: ") + cublas_status(status);
      return nullptr;
    }

    cublasLtHandle_t kept = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      if (handle_ == nullptr) {
        handle_ = created;
      }
      kept = handle_;
    }
    if (kept != created) {
      cublasLtDestroy(created);
    }
    return kept;
  }

  /// The plan of `key` when one was published, else null.
  Plan* find(const PlanKey& key) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = plans_.find(key);
    return found == plans_.end() ? nullptr : found->second.get();
  }

  /// Publishes `plan` as the plan of `key` unless another thread published one first, and
  /// returns the published plan; a plan not kept is destroyed. Published plans live as long
  /// as the process, so the pointer stays valid.
  Plan* publish(const PlanKey& key, std::unique_ptr<Plan> plan) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto placed = plans_.emplace(key, std::move(plan));
    return placed.first->second.get();
  }

 private:
  std::mutex mutex_;
  cublasLtHandle_t handle_ = nullptr;
  std::unordered_map<PlanKey, std::unique_ptr<Plan>, PlanKeyHash> plans_;
};

hlse::PerDevice<DeviceState>& device_states() {
  static hlse::PerDevice<DeviceState> states;
  return states;
}

/// The state of CUDA device `device` of this process; null for an index outside the devices the
/// process sees. The table is made once, on first use, with one entry per device, and never
/// changes after, so finding a device's entry takes no lock.
DeviceState* device_state(int device) {
  return device_states().of(device);
}

/// A cuBLASLt algorithm as a planning record's key: its serialized description, which names the
/// kernel cuBLASLt loads for it (the module's output type is its constant).
using AlgorithmKey = std::array<uint64_t, sizeof(cublasLtMatmulAlgo_t) / sizeof(uint64_t)>;
static_assert(sizeof(AlgorithmKey) == sizeof(cublasLtMatmulAlgo_t),
              "an algorithm's key holds its whole description");

/// The algorithms whose kernels a run of this module loaded on each device.
hlse::DeviceSet<AlgorithmKey>& loaded() {
  static hlse::DeviceSet<AlgorithmKey> instance;
  return instance;
}

/// The refusal of a call whose shape holds no product or whose scratch is missing, else 0.
int check(HlseMxfp8GemmCall* call) {
  if (call->m <= 0 || call->n <= 0 || call->k <= 0 || call->groups <= 0) {
    return fail(call, "invalid mxfp8_gemm dimensions m=%lld n=%lld k=%lld groups=%lld",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->groups));
  }
  // `a_scale_stride == 0`: the activation scales arrive in cuBLASLt's layout (`mxfp8_gemm.h`);
  // `w_scale_block_n == 0`: the weight scales arrive in that layout too, arranged at load.
  const bool pre_swizzled = (call->a_scale_stride == 0);
  const bool w_arranged = (call->w_scale_block_n == 0);
  if ((!pre_swizzled && call->swizzled_a_scale == nullptr) ||
      (!w_arranged && call->swizzled_w_scale == nullptr) ||
      call->workspace_bytes < 0 || (call->workspace_bytes > 0 && call->workspace == nullptr)) {
    return fail(call, "the call lends no swizzled scales or a workspace of %lld bytes at %p",
                static_cast<long long>(call->workspace_bytes), call->workspace);
  }
  return 0;
}

/// The bytes of one group's scales in cuBLASLt's 128x4 layout over `rows` rows: the rows padded
/// to tiles of 128 and the `k / 32` scale columns to groups of 4.
size_t swizzled_bytes(int64_t rows, int64_t k) {
  const int64_t k_sf_pad = ((k / 32 + 3) / 4) * 4;
  return static_cast<size_t>((rows + 127) / 128 * 128) * static_cast<size_t>(k_sf_pad);
}

}  // namespace

// The loader hands the module its selection table once per load, before any launch
// (`ops::selection`).
extern "C" int32_t hlse_selections(const hlse_selection_table* table, void* stream) {
  (void)stream;
  if (table == nullptr) {
    return 1;
  }
  selection_table.store(table, std::memory_order_release);
  return 0;
}

extern "C" int hlse_launch(HlseMxfp8GemmCall* call, void* stream_ptr) {
  if (call == nullptr) return 1;
  call->error[0] = '\0';
  if (const int refused = check(call); refused != 0) {
    return refused;
  }

  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    return fail(call, "reading current device: %s", cudaGetErrorString(err));
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture != cudaStreamCaptureStatusNone);

  // `a_scale_stride == 0`: the activation scales arrive in cuBLASLt's layout (`mxfp8_gemm.h`).
  const bool pre_swizzled = (call->a_scale_stride == 0);
  // `w_scale_block_n == 0`: the weight scales arrive in that layout too, arranged at load.
  const bool w_arranged = (call->w_scale_block_n == 0);

  // The swizzled layouts pad rows to tiles of 128 and scale columns to groups of 4; the caller's
  // `swizzled_a_scale` holds `groups * m_pad * k_sf_pad` bytes and `swizzled_w_scale`
  // `groups * n_pad * k_sf_pad`.
  const int k_sf = static_cast<int>(call->k / 32);
  const int m_pad = static_cast<int>(((call->m + 127) / 128) * 128);
  const int n_pad = static_cast<int>(((call->n + 127) / 128) * 128);
  const int k_sf_pad = ((k_sf + 3) / 4) * 4;
  const size_t a_sf_per_g = static_cast<size_t>(m_pad) * static_cast<size_t>(k_sf_pad);
  const size_t a_sf_total = static_cast<size_t>(call->groups) * a_sf_per_g;
  const size_t w_sf_per_g = static_cast<size_t>(n_pad) * static_cast<size_t>(k_sf_pad);
  const size_t w_sf_total = static_cast<size_t>(call->groups) * w_sf_per_g;

  DeviceState* state = device_state(device);
  if (state == nullptr) {
    return fail(call, "device %d is not one of the process's devices", device);
  }
  std::string error;
  cublasLtHandle_t handle = state->handle(capturing, &error);
  if (handle == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  // Swizzle activation scales [m, groups * k_sf] -> [groups, m_pad * k_sf_pad], unless the
  // producer already wrote them in that layout.
  const void* a_scale_swz = pre_swizzled ? call->a_scale : call->swizzled_a_scale;
  if (!pre_swizzled) {
    int cc_major = 0;
    err = cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) {
      return fail(call, "reading the compute capability: %s", cudaGetErrorString(err));
    }
    const bool aligned4 = (k_sf % 4 == 0) && (call->a_scale_stride % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(call->a_scale) & 3u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(call->swizzled_a_scale) & 3u) == 0);
    const int threads = 256;
    // Programmatic dependent launch (sm_90+): the swizzle waits on `griddepcontrol.wait` for
    // its producer's writes and releases the matmul's launch directly after that wait.
    const bool use_pdl = (cc_major >= 9);
    cudaLaunchAttribute pdl_attr{};
    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = use_pdl ? &pdl_attr : nullptr;
    cfg.numAttrs = use_pdl ? 1 : 0;
    if (aligned4) {
      const int k_sf4 = k_sf >> 2;
      const size_t total4 = static_cast<size_t>(call->groups) * static_cast<size_t>(m_pad) * k_sf4;
      const int blocks = static_cast<int>((total4 + threads - 1) / threads);
      cfg.gridDim = dim3(blocks, 1, 1);
      err = cudaLaunchKernelEx(
          &cfg, swizzle_a_scale_u32_kernel,
          reinterpret_cast<const uint32_t*>(call->a_scale),
          reinterpret_cast<uint32_t*>(call->swizzled_a_scale),
          static_cast<int>(call->groups),
          static_cast<int>(call->m),
          k_sf4,
          static_cast<int>(call->a_scale_stride >> 2),
          m_pad);
    } else {
      const int blocks = static_cast<int>((a_sf_total + threads - 1) / threads);
      cfg.gridDim = dim3(blocks, 1, 1);
      err = cudaLaunchKernelEx(
          &cfg, swizzle_a_scale_kernel,
          reinterpret_cast<const uint8_t*>(call->a_scale),
          reinterpret_cast<uint8_t*>(call->swizzled_a_scale),
          static_cast<int>(call->groups),
          static_cast<int>(call->m),
          k_sf,
          static_cast<int>(call->a_scale_stride),
          m_pad,
          k_sf_pad);
    }
    if (err != cudaSuccess) {
      return fail(call, "launching swizzle_a_scale_kernel: %s", cudaGetErrorString(err));
    }
  }

  // Expand and swizzle the weight scales [groups * (n / block_n), k_sf] ->
  // [groups, n_pad * k_sf_pad], one scale row per weight row, unless they arrive so.
  const void* w_scale_swz = w_arranged ? call->w_scale : call->swizzled_w_scale;
  if (!w_arranged) {
    const int threads = 256;
    const int blocks = static_cast<int>((w_sf_total + threads - 1) / threads);
    expand_swizzle_w_scale_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(call->w_scale),
        reinterpret_cast<uint8_t*>(call->swizzled_w_scale),
        static_cast<int>(call->groups),
        static_cast<int>(call->n),
        k_sf,
        static_cast<int>(call->w_scale_block_n),
        n_pad,
        k_sf_pad);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return fail(call, "launching expand_swizzle_w_scale_kernel: %s", cudaGetErrorString(err));
    }
  }

  const Workspace workspace{call->workspace, static_cast<size_t>(call->workspace_bytes)};
  const PlanKey pkey{call->groups,         call->m,          call->n,
                     call->k,              call->a_row_stride, call->out_row_stride,
                     call->workspace_bytes};
  Plan* plan = state->find(pkey);
  if (plan == nullptr && capturing) {
    return fail(call,
                "no MXFP8 GEMM plan was built for m=%lld n=%lld k=%lld groups=%lld "
                "a_row_stride=%lld out_row_stride=%lld workspace=%lld on device %d before this "
                "capture: a plan is built by the shape's first launch outside a capture",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->groups),
                static_cast<long long>(call->a_row_stride),
                static_cast<long long>(call->out_row_stride),
                static_cast<long long>(call->workspace_bytes), device);
  }
  if (plan == nullptr) {
    int timed = 0;
    std::unique_ptr<Plan> built = build_plan(pkey, handle, workspace, call->weight, call->codes,
                                             call->out, w_scale_swz, a_scale_swz, stream, &timed,
                                             &error);
    if (built != nullptr) {
      plan = state->publish(pkey, std::move(built));
    }
  }
  if (plan == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // This call's operation, over its own scales (`describe`).
  cublasLtMatmulDescOpaque_t operation;
  if (plan->batched) {
    cublasStatus_t status = describe(&operation, w_scale_swz, a_scale_swz);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmul(
          handle, &operation, &alpha, call->weight, plan->la, call->codes, plan->lb, &beta,
          call->out, plan->ld, call->out, plan->ld, &plan->algo, workspace.ptr,
          plan->workspace_bytes, stream);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      return fail(call, "batched cuBLASLt MXFP8 matmul failed for [%lld, %lld]x[%lld, %lld] groups=%lld: %s",
                  static_cast<long long>(call->m), static_cast<long long>(call->k),
                  static_cast<long long>(call->n), static_cast<long long>(call->k),
                  static_cast<long long>(call->groups), cublas_status(status));
    }
    return 0;
  }

  for (int64_t g = 0; g < call->groups; ++g) {
    const void* wp = reinterpret_cast<const uint8_t*>(call->weight) +
                     static_cast<size_t>(g) * static_cast<size_t>(call->n) * static_cast<size_t>(call->k);
    const void* wsp =
        reinterpret_cast<const uint8_t*>(w_scale_swz) + static_cast<size_t>(g) * w_sf_per_g;
    const void* ap = reinterpret_cast<const uint8_t*>(call->codes) + static_cast<size_t>(g) * static_cast<size_t>(call->k);
    const void* asp =
        reinterpret_cast<const uint8_t*>(a_scale_swz) + static_cast<size_t>(g) * a_sf_per_g;
    void* op = reinterpret_cast<uint8_t*>(call->out) +
               static_cast<size_t>(g) * static_cast<size_t>(call->n) * HLSE_OUTPUT_BYTES;

    cublasStatus_t status = describe(&operation, wsp, asp);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmul(
          handle, &operation, &alpha, wp, plan->la, ap, plan->lb, &beta, op, plan->ld, op, plan->ld,
          &plan->algo, workspace.ptr, plan->workspace_bytes, stream);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      return fail(call, "cuBLASLt MXFP8 matmul failed for [%lld, %lld]x[%lld, %lld] g=%lld/%lld: %s",
                  static_cast<long long>(call->m), static_cast<long long>(call->k),
                  static_cast<long long>(call->n), static_cast<long long>(call->k),
                  static_cast<long long>(g), static_cast<long long>(call->groups),
                  cublas_status(status));
    }
  }
  return 0;
}

/// Plans one call (`hlse_planning.h`): the device's handle, the shape's plan (its layouts, the
/// selection table's algorithm, and the measurement of the candidates when the table records
/// none), and one run of the plan's algorithm on a device that has not loaded its kernels.
///
/// The measurement and the run read the call's weight, and its weight scales when the load
/// arranged them, where they lie, and run on the plan's scratch, carved 256-byte aligned as the
/// activation codes (`m * a_row_stride` bytes), the activation scales in cuBLASLt's layout
/// (`groups * ceil128(m) * ceil4(k / 32)` bytes), the weight scales in that layout unless arranged
/// at load (`groups * ceil128(n) * ceil4(k / 32)` bytes), the output (`m * out_row_stride`
/// elements) and the workspace (`workspace_bytes`). The codes and both scale tables are zeroed:
/// the products read them. A grouped shape without a strided-batched plan runs group 0, whose
/// algorithm every group shares. Each timed candidate and the run count as a run in
/// `plan->runs`.
extern "C" int32_t hlse_plan(HlseMxfp8GemmCall* call, struct hlse_plan* plan, void* stream_ptr) {
  if (call == nullptr || plan == nullptr) return 1;
  call->error[0] = '\0';
  if (const int refused = check(call); refused != 0) {
    return refused;
  }

  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    return fail(call, "reading current device: %s", cudaGetErrorString(err));
  }
  DeviceState* state = device_state(device);
  if (state == nullptr) {
    return fail(call, "device %d is not one of the process's devices", device);
  }
  std::string error;
  cublasLtHandle_t handle = state->handle(/*capturing=*/false, &error);
  if (handle == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  const PlanKey pkey{call->groups,         call->m,          call->n,
                     call->k,              call->a_row_stride, call->out_row_stride,
                     call->workspace_bytes};
  Plan* matmul = state->find(pkey);
  if (matmul != nullptr) {
    AlgorithmKey cached_algorithm{};
    std::memcpy(cached_algorithm.data(), &matmul->algo, sizeof(matmul->algo));
    if (loaded().contains(device, cached_algorithm)) {
      return 0;
    }
  }

  const bool w_arranged = (call->w_scale_block_n == 0);
  const size_t codes_bytes =
      static_cast<size_t>(call->m) * static_cast<size_t>(call->a_row_stride);
  const size_t a_scale_bytes =
      static_cast<size_t>(call->groups) * swizzled_bytes(call->m, call->k);
  const size_t w_scale_bytes =
      w_arranged ? 0 : static_cast<size_t>(call->groups) * swizzled_bytes(call->n, call->k);
  hlse::Scratch scratch(*plan);
  void* codes = scratch.take(codes_bytes);
  void* a_scale = scratch.take(a_scale_bytes);
  void* w_scale = w_arranged ? const_cast<void*>(call->w_scale) : scratch.take(w_scale_bytes);
  void* out = scratch.take(static_cast<uint64_t>(call->m) *
                           static_cast<uint64_t>(call->out_row_stride) * HLSE_OUTPUT_BYTES);
  void* workspace_ptr = scratch.take(static_cast<uint64_t>(call->workspace_bytes));
  if (!scratch.fits()) {
    fail(call,
         "planning the MXFP8 GEMM m=%lld n=%lld k=%lld groups=%lld needs %llu bytes of "
         "scratch and the plan holds %llu",
         static_cast<long long>(call->m), static_cast<long long>(call->n),
         static_cast<long long>(call->k), static_cast<long long>(call->groups),
         static_cast<unsigned long long>(scratch.needed()),
         static_cast<unsigned long long>(scratch.held()));
    return scratch.request_more(plan);
  }

  // Zero codes and scales lazily right before any GPU execution (`fastest` or the one-time
  // algorithm load run) so returning `plan->runs == 0` never leaves async `cudaMemsetAsync`
  // writes in flight on `PlanningRegion`.
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  bool operands_zeroed = false;
  const PlannedZero zero{codes,
                         codes_bytes,
                         a_scale,
                         a_scale_bytes,
                         w_arranged ? nullptr : w_scale,
                         w_scale_bytes,
                         &operands_zeroed};
  const Workspace workspace{workspace_ptr, static_cast<size_t>(call->workspace_bytes)};
  if (matmul == nullptr) {
    int timed = 0;
    std::unique_ptr<Plan> built = build_plan(pkey, handle, workspace, call->weight, codes, out,
                                             w_scale, a_scale, stream, &timed, &error, &zero);
    plan->runs += timed;
    if (built == nullptr) {
      if (operands_zeroed) {
        cudaStreamSynchronize(stream);
      }
      return fail(call, "%s", error.c_str());
    }
    matmul = state->publish(pkey, std::move(built));
  }

  AlgorithmKey algorithm{};
  std::memcpy(algorithm.data(), &matmul->algo, sizeof(matmul->algo));
  if (loaded().contains(device, algorithm)) {
    return 0;
  }
  if (!zero_planned_operands(zero, stream, &error)) {
    return fail(call, "%s", error.c_str());
  }
  // One product of the plan's algorithm: the whole batch of a strided-batched plan, group 0 of a
  // per-group one, whose operands start at the bases.
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasLtMatmulDescOpaque_t operation;
  cublasStatus_t status = describe(&operation, w_scale, a_scale);
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmul(handle, &operation, &alpha, call->weight, matmul->la, codes,
                            matmul->lb, &beta, out, matmul->ld, out, matmul->ld, &matmul->algo,
                            workspace.ptr, matmul->workspace_bytes, stream);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    cudaStreamSynchronize(stream);
    return fail(call, "running the planned MXFP8 GEMM m=%lld n=%lld k=%lld groups=%lld: %s",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->groups),
                cublas_status(status));
  }
  plan->runs += 1;
  loaded().insert(device, algorithm);
  return 0;
}

extern "C" void hlse_unload() {
  auto& states = device_states();
  for (size_t device = 0; device < states.count(); ++device) {
    if (DeviceState* state = states.of(static_cast<int>(device))) {
      state->clear();
    }
  }
  loaded().clear();
  selection_table.store(nullptr, std::memory_order_release);
}
