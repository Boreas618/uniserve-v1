// Native CUDA 13 cuBLASLt MXFP8 (CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0)
// block-scaled dense GEMM module for `ops::mxfp8::Mxfp8Gemm`.
//
// Computes `out[:, g] = (codes[:, g] * a_scale[:, g]) * (weight[g] * w_scale[g])^T`
// for `g in 0..groups`, accumulating in FP32 and rounding once into `UNISERVE_OUTPUT_TYPE`
// (`CUDA_R_16BF` or `CUDA_R_32F`).
//
// Scale layout adaptation:
//   - Weight scales (`w_scale`, `[groups * (n / w_scale_block_n), k / 32]` U8 UE8M0) are
//     static checkpoint tensors. On first encounter outside graph capture, we expand and
//     swizzle them once into NVIDIA 128x4 `VEC32_UE8M0` layout and cache the device buffer
//     keyed by `(device, w_scale_ptr, groups, n, k, w_scale_block_n)`.
//   - Activation scales (`a_scale`, `[m, groups * k / 32]` U8 UE8M0) are swizzled per call
//     on the caller's stream into a pre-allocated per-device scratch buffer (`~1.5 us`).
//   - Matmul plans and workspace are cached per `(device, m, n, k, groups, strides)`, timing
//     up to 8 cuBLASLt heuristics once outside capture to pick the fastest Blackwell kernel.

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <uniserve_mxfp8_gemm.h>

#if !defined(UNISERVE_OUTPUT_TYPE) || !defined(UNISERVE_OUTPUT_BYTES)
#error "the kernel's constants define UNISERVE_OUTPUT_TYPE and UNISERVE_OUTPUT_BYTES"
#endif

namespace {

constexpr size_t kWorkspaceCap = 32u * 1024u * 1024u;
constexpr size_t kInitialAscaleScratch = 4u * 1024u * 1024u;

int fail(UniserveMxfp8GemmCall* call, const char* format, ...) {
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
  if (idx >= total) return;

  const int g = idx / per_g;
  const int rem = idx - g * per_g;
  const int r = rem / k_sf_pad;
  const int c = rem - r * k_sf_pad;

  uint8_t val = 127;
  if (r < m && c < k_sf) {
    val = src[static_cast<size_t>(r) * src_stride + g * k_sf + c];
  }
  const size_t out_off = static_cast<size_t>(g) * per_g + sf_swizzle_idx(r, c, k_sf_pad >> 2);
  dst[out_off] = val;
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
  if (idx >= total4) return;

  const int g = idx / per_g4;
  const int rem = idx - g * per_g4;
  const int r = rem / k_sf4;
  const int c4 = rem - r * k_sf4;

  uint32_t val = 0x7f7f7f7fu;
  if (r < m) {
    val = src[static_cast<size_t>(r) * src_stride4 + g * k_sf4 + c4];
  }
  const int r_tile = r >> 7;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  const size_t out_off4 = static_cast<size_t>(g) * per_g4 +
                          (static_cast<size_t>(r_tile) * k_sf4 + c4) * 128ULL +
                          (static_cast<size_t>(r_in_32) * 4ULL + r_sub);
  dst[out_off4] = val;
}

struct DeviceState {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  void* a_scale_buf = nullptr;
  size_t a_scale_bytes = 0;

  ~DeviceState() {
    if (a_scale_buf != nullptr) cudaFree(a_scale_buf);
    if (workspace != nullptr) cudaFree(workspace);
    if (handle != nullptr) cublasLtDestroy(handle);
  }
};

class Devices {
 public:
  DeviceState* ensure(int device, size_t needed_a_scale, cudaStream_t stream, bool capturing,
                      std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = states_.find(device);
    if (it != states_.end()) {
      DeviceState* st = it->second.get();
      if (needed_a_scale <= st->a_scale_bytes) {
        return st;
      }
      if (capturing) {
        *error = "mxfp8_gemm a_scale scratch needs growth during CUDA graph capture; run once eagerly first";
        return nullptr;
      }
      cudaError_t sync_err = cudaStreamSynchronize(stream);
      if (sync_err != cudaSuccess) {
        *error = std::string("synchronizing stream before growing mxfp8_gemm scratch: ") +
                 cudaGetErrorString(sync_err);
        return nullptr;
      }
      void* next = nullptr;
      size_t alloc = std::max(needed_a_scale, st->a_scale_bytes * 2);
      cudaError_t err = cudaMalloc(&next, alloc);
      if (err != cudaSuccess) {
        *error = std::string("allocating mxfp8_gemm a_scale scratch: ") + cudaGetErrorString(err);
        return nullptr;
      }
      if (st->a_scale_buf != nullptr) cudaFree(st->a_scale_buf);
      st->a_scale_buf = next;
      st->a_scale_bytes = alloc;
      return st;
    }

    if (capturing) {
      *error = "mxfp8_gemm device state has not been initialized before CUDA graph capture";
      return nullptr;
    }
    auto st = std::make_unique<DeviceState>();
    cublasStatus_t status = cublasLtCreate(&st->handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("creating cuBLASLt handle: ") + cublas_status(status);
      return nullptr;
    }
    cudaError_t err = cudaMalloc(&st->workspace, kWorkspaceCap);
    if (err != cudaSuccess) {
      *error = std::string("allocating cuBLASLt workspace: ") + cudaGetErrorString(err);
      return nullptr;
    }
    st->workspace_bytes = kWorkspaceCap;

    size_t alloc = std::max(kInitialAscaleScratch, needed_a_scale);
    err = cudaMalloc(&st->a_scale_buf, alloc);
    if (err != cudaSuccess) {
      *error = std::string("allocating mxfp8_gemm a_scale scratch: ") + cudaGetErrorString(err);
      return nullptr;
    }
    st->a_scale_bytes = alloc;
    DeviceState* ptr = st.get();
    states_[device] = std::move(st);
    return ptr;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<int, std::unique_ptr<DeviceState>> states_;
};

Devices& devices() {
  static Devices instance;
  return instance;
}

struct ScaleKey {
  int device;
  const void* w_scale;
  int64_t groups;
  int64_t n;
  int64_t k;
  int64_t block_n;

  bool operator==(const ScaleKey& o) const {
    return device == o.device && w_scale == o.w_scale && groups == o.groups &&
           n == o.n && k == o.k && block_n == o.block_n;
  }
};

struct ScaleKeyHash {
  size_t operator()(const ScaleKey& k) const {
    size_t h = static_cast<size_t>(k.device) ^ (reinterpret_cast<uintptr_t>(k.w_scale) * 11400714819323198485ULL);
    const int64_t vals[] = {k.groups, k.n, k.k, k.block_n};
    for (int64_t v : vals) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

struct CachedScale {
  void* ptr = nullptr;
  size_t per_group_bytes = 0;

  ~CachedScale() {
    if (ptr != nullptr) cudaFree(ptr);
  }
};

class ScaleCache {
 public:
  CachedScale* get_or_build(const ScaleKey& key, cudaStream_t stream, bool capturing, std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      return it->second.get();
    }
    if (capturing) {
      *error = "mxfp8_gemm weight scale swizzle cache miss during CUDA graph capture; run once eagerly first";
      return nullptr;
    }
    const int k_sf = static_cast<int>(key.k / 32);
    const int n_pad = static_cast<int>(((key.n + 127) / 128) * 128);
    const int k_sf_pad = ((k_sf + 3) / 4) * 4;
    const size_t per_g = static_cast<size_t>(n_pad) * static_cast<size_t>(k_sf_pad);
    const size_t total = static_cast<size_t>(key.groups) * per_g;

    auto entry = std::make_unique<CachedScale>();
    entry->per_group_bytes = per_g;
    cudaError_t err = cudaMalloc(&entry->ptr, total);
    if (err != cudaSuccess) {
      *error = std::string("allocating swizzled weight scales: ") + cudaGetErrorString(err);
      return nullptr;
    }

    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    expand_swizzle_w_scale_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(key.w_scale),
        reinterpret_cast<uint8_t*>(entry->ptr),
        static_cast<int>(key.groups),
        static_cast<int>(key.n),
        k_sf,
        static_cast<int>(key.block_n),
        n_pad,
        k_sf_pad);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      *error = std::string("launching expand_swizzle_w_scale_kernel: ") + cudaGetErrorString(err);
      return nullptr;
    }
    CachedScale* ptr = entry.get();
    entries_[key] = std::move(entry);
    return ptr;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<ScaleKey, std::unique_ptr<CachedScale>, ScaleKeyHash> entries_;
};

ScaleCache& scale_cache() {
  static ScaleCache instance;
  return instance;
}

struct PlanKey {
  int device;
  int64_t groups;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t a_row_stride;
  int64_t out_row_stride;

  bool operator==(const PlanKey& o) const {
    return device == o.device && groups == o.groups && m == o.m && n == o.n && k == o.k &&
           a_row_stride == o.a_row_stride && out_row_stride == o.out_row_stride;
  }
};

struct PlanKeyHash {
  size_t operator()(const PlanKey& k) const {
    size_t h = static_cast<size_t>(k.device);
    const int64_t vals[] = {k.groups, k.m, k.n, k.k, k.a_row_stride, k.out_row_stride};
    for (int64_t v : vals) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }
};

struct Plan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t la = nullptr;
  cublasLtMatrixLayout_t lb = nullptr;
  cublasLtMatrixLayout_t ld = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace_bytes = 0;
  bool batched = false;

  ~Plan() {
    if (desc != nullptr) cublasLtMatmulDescDestroy(desc);
    if (la != nullptr) cublasLtMatrixLayoutDestroy(la);
    if (lb != nullptr) cublasLtMatrixLayoutDestroy(lb);
    if (ld != nullptr) cublasLtMatrixLayoutDestroy(ld);
  }
};

class PlanCache {
 public:
  Plan* get_or_build(
      const PlanKey& key,
      DeviceState* dev,
      const void* sample_w,
      const void* sample_a,
      void* sample_out,
      const void* sample_wsf,
      const void* sample_asf,
      cudaStream_t stream,
      bool capturing,
      std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = plans_.find(key);
    if (it != plans_.end()) {
      return it->second.get();
    }
    if (capturing) {
      *error = "mxfp8_gemm plan cache miss during CUDA graph capture; run once eagerly first";
      return nullptr;
    }

    auto plan = std::make_unique<Plan>();
    cublasStatus_t status = cublasLtMatmulDescCreate(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status == CUBLAS_STATUS_SUCCESS) {
      cublasOperation_t opT = CUBLAS_OP_T;
      cublasOperation_t opN = CUBLAS_OP_N;
      status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
      }
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
      status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
      }
    }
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
          &plan->ld, UNISERVE_OUTPUT_TYPE, static_cast<uint64_t>(key.n), static_cast<uint64_t>(key.m),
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

    const void* wsf_p = sample_wsf;
    const void* asf_p = sample_asf;
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wsf_p, sizeof(wsf_p));
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &asf_p, sizeof(asf_p));

    cublasLtMatmulPreference_t pref = nullptr;
    status = cublasLtMatmulPreferenceCreate(&pref);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &dev->workspace_bytes, sizeof(dev->workspace_bytes));
    }
    constexpr int kMaxHeur = 8;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
    int returned = 0;
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulAlgoGetHeuristic(
          dev->handle, plan->desc, plan->la, plan->lb, plan->ld, plan->ld, pref, kMaxHeur, heur, &returned);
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
          dev->handle, plan->desc, plan->la, plan->lb, plan->ld, plan->ld, pref, kMaxHeur, heur, &returned);
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (status != CUBLAS_STATUS_SUCCESS || returned < 1) {
      *error = std::string("asking cuBLASLt for MXFP8 algorithm: ") +
               (status == CUBLAS_STATUS_SUCCESS ? "no algorithm fits this shape" : cublas_status(status));
      return nullptr;
    }

    // Time returned heuristics briefly once during warmup to select the fastest Blackwell kernel.
    int best_idx = -1;
    for (int h = 0; h < returned; ++h) {
      if (heur[h].state == CUBLAS_STATUS_SUCCESS && heur[h].workspaceSize <= dev->workspace_bytes) {
        best_idx = h;
        break;
      }
    }
    if (best_idx < 0) {
      *error = "no valid cuBLASLt MXFP8 algorithm fits workspace";
      return nullptr;
    }
    if (returned > 1 && sample_w != nullptr && sample_a != nullptr && sample_out != nullptr) {
      float best_ms = 1e30f;
      const float alpha = 1.0f;
      const float beta = 0.0f;
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      if (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess) {
        for (int h = 0; h < returned; ++h) {
          if (heur[h].state != CUBLAS_STATUS_SUCCESS ||
              heur[h].workspaceSize > dev->workspace_bytes) {
            continue;
          }
          cublasStatus_t ws_ok = cublasLtMatmul(
              dev->handle, plan->desc, &alpha, sample_w, plan->la, sample_a, plan->lb, &beta,
              sample_out, plan->ld, sample_out, plan->ld, &heur[h].algo, dev->workspace,
              heur[h].workspaceSize, stream);
          if (ws_ok != CUBLAS_STATUS_SUCCESS) continue;
          cudaEventRecord(e0, stream);
          cublasStatus_t run_ok = CUBLAS_STATUS_SUCCESS;
          for (int it = 0; it < 3; ++it) {
            run_ok = cublasLtMatmul(
                dev->handle, plan->desc, &alpha, sample_w, plan->la, sample_a, plan->lb, &beta,
                sample_out, plan->ld, sample_out, plan->ld, &heur[h].algo, dev->workspace,
                heur[h].workspaceSize, stream);
            if (run_ok != CUBLAS_STATUS_SUCCESS) break;
          }
          if (run_ok != CUBLAS_STATUS_SUCCESS) continue;
          cudaEventRecord(e1, stream);
          cudaError_t sync_err = cudaEventSynchronize(e1);
          if (sync_err != cudaSuccess) {
            if (e0 != nullptr) cudaEventDestroy(e0);
            if (e1 != nullptr) cudaEventDestroy(e1);
            *error = std::string("mxfp8_gemm heuristic timing failed: ") +
                     cudaGetErrorString(sync_err);
            return nullptr;
          }
          float ms = 1e30f;
          if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
            best_ms = ms;
            best_idx = h;
          }
        }
      }
      if (e0 != nullptr) cudaEventDestroy(e0);
      if (e1 != nullptr) cudaEventDestroy(e1);
    }

    plan->algo = heur[best_idx].algo;
    plan->workspace_bytes = heur[best_idx].workspaceSize;
    Plan* ptr = plan.get();
    plans_[key] = std::move(plan);
    return ptr;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<PlanKey, std::unique_ptr<Plan>, PlanKeyHash> plans_;
};

PlanCache& plan_cache() {
  static PlanCache instance;
  return instance;
}

}  // namespace

extern "C" int uniserve_launch(UniserveMxfp8GemmCall* call, void* stream_ptr) {
  if (call == nullptr) return 1;
  call->error[0] = '\0';
  if (call->m <= 0 || call->n <= 0 || call->k <= 0 || call->groups <= 0) {
    return fail(call, "invalid mxfp8_gemm dimensions m=%lld n=%lld k=%lld groups=%lld",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->groups));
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

  const int k_sf = static_cast<int>(call->k / 32);
  const int m_pad = static_cast<int>(((call->m + 127) / 128) * 128);
  const int k_sf_pad = ((k_sf + 3) / 4) * 4;
  const size_t a_sf_per_g = static_cast<size_t>(m_pad) * static_cast<size_t>(k_sf_pad);
  const size_t a_sf_total = static_cast<size_t>(call->groups) * a_sf_per_g;

  std::string error;
  DeviceState* dev = devices().ensure(device, a_sf_total, stream, capturing, &error);
  if (dev == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  // Swizzle activation scales [m, groups * k_sf] -> [groups, m_pad * k_sf_pad] into scratch.
  {
    const bool aligned4 = (k_sf % 4 == 0) && (call->a_scale_stride % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(call->a_scale) & 3u) == 0);
    const int threads = 256;
    if (aligned4) {
      const int k_sf4 = k_sf >> 2;
      const size_t total4 = static_cast<size_t>(call->groups) * static_cast<size_t>(m_pad) * k_sf4;
      const int blocks = static_cast<int>((total4 + threads - 1) / threads);
      swizzle_a_scale_u32_kernel<<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint32_t*>(call->a_scale),
          reinterpret_cast<uint32_t*>(dev->a_scale_buf),
          static_cast<int>(call->groups),
          static_cast<int>(call->m),
          k_sf4,
          static_cast<int>(call->a_scale_stride >> 2),
          m_pad);
    } else {
      const int blocks = static_cast<int>((a_sf_total + threads - 1) / threads);
      swizzle_a_scale_kernel<<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint8_t*>(call->a_scale),
          reinterpret_cast<uint8_t*>(dev->a_scale_buf),
          static_cast<int>(call->groups),
          static_cast<int>(call->m),
          k_sf,
          static_cast<int>(call->a_scale_stride),
          m_pad,
          k_sf_pad);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return fail(call, "launching swizzle_a_scale_kernel: %s", cudaGetErrorString(err));
    }
  }

  ScaleKey skey{device, call->w_scale, call->groups, call->n, call->k, call->w_scale_block_n};
  CachedScale* w_sf = scale_cache().get_or_build(skey, stream, capturing, &error);
  if (w_sf == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  PlanKey pkey{device, call->groups, call->m, call->n, call->k, call->a_row_stride, call->out_row_stride};
  Plan* plan = plan_cache().get_or_build(
      pkey, dev, call->weight, call->codes, call->out, w_sf->ptr, dev->a_scale_buf, stream, capturing, &error);
  if (plan == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (plan->batched) {
    const void* wsp = w_sf->ptr;
    const void* asp = dev->a_scale_buf;
    cublasStatus_t status =
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wsp, sizeof(wsp));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &asp, sizeof(asp));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmul(
          dev->handle, plan->desc, &alpha, call->weight, plan->la, call->codes, plan->lb, &beta,
          call->out, plan->ld, call->out, plan->ld, &plan->algo, dev->workspace,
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
    const void* wsp = reinterpret_cast<const uint8_t*>(w_sf->ptr) + static_cast<size_t>(g) * w_sf->per_group_bytes;
    const void* ap = reinterpret_cast<const uint8_t*>(call->codes) + static_cast<size_t>(g) * static_cast<size_t>(call->k);
    const void* asp = reinterpret_cast<const uint8_t*>(dev->a_scale_buf) + static_cast<size_t>(g) * a_sf_per_g;
    void* op = reinterpret_cast<uint8_t*>(call->out) +
               static_cast<size_t>(g) * static_cast<size_t>(call->n) * UNISERVE_OUTPUT_BYTES;

    cublasStatus_t status =
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wsp, sizeof(wsp));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &asp, sizeof(asp));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmul(
          dev->handle, plan->desc, &alpha, wp, plan->la, ap, plan->lb, &beta, op, plan->ld, op, plan->ld,
          &plan->algo, dev->workspace, plan->workspace_bytes, stream);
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
