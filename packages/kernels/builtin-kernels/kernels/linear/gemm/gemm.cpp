// The `gemm` operator's cuBLASLt kernel: a native module whose entry
// `uniserve_launch` runs one dense product through cuBLASLt.
//
// The module is compiled once per set of constants: the element types, the
// weight order and whether a bias is added are macros the kernel's launch
// computes from its arguments (`triton.rs`, passed to nvcc by `build.py`), so one
// module serves every shape of one such set.
//
// The operands are 16-bit, 32-bit or per-tensor FP8 (E4M3) elements. An FP8
// operand carries the factor that decodes its codes, a `[1]` F32 device value
// (`weight_scale`, `input_scale`), which cuBLASLt reads on the device as the
// operand's scale (`CUBLASLT_MATMUL_DESC_A_SCALE_POINTER`, `B_SCALE_POINTER`):
// the product is `alpha · weight_scale · input_scale · (weight · input)`,
// accumulated in FP32, the bias added and rounded once into the output.
//
// The product is row-major in the operator's terms and cuBLASLt computes column-major,
// so the launch computes `out^T = alpha * weight^T * input^T` (D = A · B, D is
// [n, m]). Each row-major buffer read as column-major is its transpose with the
// row stride as the leading dimension, which is why no copy or transpose
// kernel is needed:
//
//   A = the weight buffer:  [n, k] with ld = weight_row_stride for kxn,
//                           [k, n] with ld = weight_row_stride and OP_T for nxk;
//   B = the input buffer:   [k, m] with ld = input_row_stride;
//   C = D = the out buffer: [n, m] with ld = out_row_stride.
//
// Algorithm choice, workspace and the matmul descriptor are the module's own:
// each shape is asked from cuBLASLt's heuristic once, and its matmul is then
// reused for every launch of that shape. Serving never times anything; a
// recorded algorithm choice would arrive as another revision of this source.
//
// cuBLASLt is loaded when the module is loaded (the operator's device work
// runs where CUDA exists); the CUDA runtime provides the workspace allocator.

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "gemm.h"

// The module's compile-time choices, which the kernel's constants define: the
// cuBLASLt data types of the input, the weight and the output, the compute type
// of the accumulation, whether the weight is stored `[k, n]` (`UNISERVE_KXN` 1)
// or `[n, k]`, the checkpoint's own layout (0), and whether the epilogue adds a
// bias (`UNISERVE_BIAS` 1 or 0).
#if !defined(UNISERVE_INPUT_TYPE) || !defined(UNISERVE_WEIGHT_TYPE) ||       \
    !defined(UNISERVE_ACCUMULATE_TYPE) || !defined(UNISERVE_OUTPUT_TYPE) || \
    !defined(UNISERVE_KXN) || !defined(UNISERVE_BIAS)
#error "the kernel's constants define the module's compile-time choices"
#endif

namespace {

/// Shared cuBLASLt workspace per device. One 32 MiB allocation per device satisfies cuBLASLt's
/// heuristic for all shapes in this module, avoiding per-shape `cudaMalloc` calls so new bucket
/// shapes can build their host-only descriptors and heuristic plans directly during CUDA graph
/// capture once the device handle and workspace have been initialized outside capture.
constexpr size_t kWorkspaceCap = 32u * 1024u * 1024u;

/// Writes this entry's message into the call structure and returns the
/// failure code the operator reports.
int fail(UniserveGemmCall* call, const char* format, ...) {
  va_list arguments;
  va_start(arguments, format);
  std::vsnprintf(call->error, sizeof(call->error), format, arguments);
  va_end(arguments);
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

/// The matmul of one shape: the operation descriptor, the layouts, and the
/// algorithm cuBLASLt chose for it. Uses the device's shared workspace.
struct Matmul {
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algorithm{};
  size_t workspace_bytes = 0;

  ~Matmul() {
    if (operation != nullptr) {
      cublasLtMatmulDescDestroy(operation);
    }
    if (a != nullptr) {
      cublasLtMatrixLayoutDestroy(a);
    }
    if (b != nullptr) {
      cublasLtMatrixLayoutDestroy(b);
    }
    if (c != nullptr) {
      cublasLtMatrixLayoutDestroy(c);
    }
    if (d != nullptr) {
      cublasLtMatrixLayoutDestroy(d);
    }
  }
};

/// Per-device cuBLASLt handle and single shared workspace, initialized once outside capture.
struct DeviceContext {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
};

/// One cuBLASLt handle and shared workspace per device, created when the device is first used.
class Handles {
 public:
  DeviceContext* of(int device, bool capturing, std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = handles_.find(device);
    if (found != handles_.end()) {
      return &found->second;
    }
    if (capturing) {
      *error = "the cuBLASLt handle and workspace have not been initialized on this device yet; "
               "run this module once outside a capture first";
      return nullptr;
    }
    DeviceContext ctx{};
    cublasStatus_t status = cublasLtCreate(&ctx.handle);
    if (status != CUBLAS_STATUS_SUCCESS || ctx.handle == nullptr) {
      *error = std::string("creating the cuBLASLt handle: ") + cublas_status(status);
      return nullptr;
    }
    cudaError_t alloc = cudaMalloc(&ctx.workspace, kWorkspaceCap);
    if (alloc != cudaSuccess) {
      cublasLtDestroy(ctx.handle);
      *error = std::string("allocating the shared cuBLASLt workspace: ") + cudaGetErrorString(alloc);
      return nullptr;
    }
    ctx.workspace_bytes = kWorkspaceCap;
    auto [it, _] = handles_.emplace(device, ctx);
    return &it->second;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<int, DeviceContext> handles_;
};

Handles& handles() {
  static Handles instance;
  return instance;
}

/// The key of a matmul: everything about a launch that changes cuBLASLt's
/// choice. The rows `m` is part of it because the heuristic's result depends
/// on it; a deployment asks for a bounded set of buckets (design 4.5).
struct MatmulKey {
  int device;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t input_row_stride;
  int64_t weight_row_stride;
  int64_t out_row_stride;

  bool operator==(const MatmulKey& other) const {
    return device == other.device && m == other.m && n == other.n && k == other.k &&
           input_row_stride == other.input_row_stride &&
           weight_row_stride == other.weight_row_stride &&
           out_row_stride == other.out_row_stride;
  }
};

struct MatmulKeyHash {
  size_t operator()(const MatmulKey& key) const {
    size_t hash = static_cast<size_t>(key.device);
    const int64_t values[] = {key.m,          key.n,   key.k, key.input_row_stride,
                              key.weight_row_stride, key.out_row_stride};
    for (int64_t value : values) {
      hash ^= static_cast<size_t>(value) + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

/// The matmul cache. A matmul is built once per shape and device and then
/// reused; the bias and the operands' scales are the parts that change per
/// launch, so they are set on the operation each call.
class MatmulCache {
 public:
  /// Whether a matmul for this shape exists, without building one.
  bool contains(const MatmulKey& key) {
    std::lock_guard<std::mutex> guard(mutex_);
    return matmuls_.find(key) != matmuls_.end();
  }

  /// The matmul for one shape, built when it is first asked for.
  Matmul* of(const MatmulKey& key, cublasLtHandle_t handle, std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = matmuls_.find(key);
    if (found != matmuls_.end()) {
      return found->second.get();
    }
    auto matmul = std::make_unique<Matmul>();
    if (!build(key, handle, matmul.get(), error)) {
      return nullptr;
    }
    Matmul* built = matmul.get();
    matmuls_[key] = std::move(matmul);
    return built;
  }

 private:
  /// Builds one matmul: the operation, the four layouts and the heuristic's
  /// algorithm with the workspace it asks for.
  static bool build(const MatmulKey& key, cublasLtHandle_t handle, Matmul* matmul,
                    std::string* error) {
    const bool kxn = UNISERVE_KXN;
    // cuBLASLt's view: A is [n, k] (kxn, transposed by the layout) or [k, n]
    // (nxk, transposed by the operation), B is [k, m] and C, D are [n, m].
    const uint64_t a_rows = kxn ? static_cast<uint64_t>(key.n) : static_cast<uint64_t>(key.k);
    const uint64_t a_columns = kxn ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.n);
    const cublasOperation_t operation_a = kxn ? CUBLAS_OP_N : CUBLAS_OP_T;

    cublasStatus_t status = cublasLtMatmulDescCreate(&matmul->operation, UNISERVE_ACCUMULATE_TYPE,
                                                     CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("creating the matmul description: ") + cublas_status(status);
      return false;
    }
    status = cublasLtMatmulDescSetAttribute(matmul->operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                            &operation_a, sizeof(operation_a));
    if (status == CUBLAS_STATUS_SUCCESS) {
      const cublasOperation_t operation_b = CUBLAS_OP_N;
      status = cublasLtMatmulDescSetAttribute(matmul->operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                              &operation_b, sizeof(operation_b));
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("describing the transpose: ") + cublas_status(status);
      return false;
    }
    if (UNISERVE_BIAS) {
      const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
      const cudaDataType_t bias_type = UNISERVE_OUTPUT_TYPE;
      status = cublasLtMatmulDescSetAttribute(matmul->operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                              &epilogue, sizeof(epilogue));
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(matmul->operation,
                                                CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
                                                sizeof(bias_type));
      }
      if (status != CUBLAS_STATUS_SUCCESS) {
        *error = std::string("describing the bias epilogue: ") + cublas_status(status);
        return false;
      }
    }

    status = cublasLtMatrixLayoutCreate(&matmul->a, UNISERVE_WEIGHT_TYPE, a_rows, a_columns,
                                        key.weight_row_stride);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->b, UNISERVE_INPUT_TYPE,
                                          static_cast<uint64_t>(key.k),
                                          static_cast<uint64_t>(key.m), key.input_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->c, UNISERVE_OUTPUT_TYPE,
                                          static_cast<uint64_t>(key.n),
                                          static_cast<uint64_t>(key.m), key.out_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->d, UNISERVE_OUTPUT_TYPE,
                                          static_cast<uint64_t>(key.n),
                                          static_cast<uint64_t>(key.m), key.out_row_stride);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("creating a matrix layout: ") + cublas_status(status);
      return false;
    }

    cublasLtMatmulPreference_t preference = nullptr;
    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("creating the preference: ") + cublas_status(status);
      return false;
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWorkspaceCap,
          sizeof(kWorkspaceCap));
    }
    cublasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulAlgoGetHeuristic(handle, matmul->operation, matmul->a, matmul->b,
                                              matmul->c, matmul->d, preference, 1, &result,
                                              &returned);
    }
    cublasLtMatmulPreferenceDestroy(preference);
    if (status != CUBLAS_STATUS_SUCCESS || returned < 1) {
      *error = std::string("asking cuBLASLt for an algorithm: ") +
               (status == CUBLAS_STATUS_SUCCESS ? "no algorithm fits this shape"
                                                : cublas_status(status));
      return false;
    }
    matmul->algorithm = result.algo;
    matmul->workspace_bytes = result.workspaceSize;
    return true;
  }

  std::mutex mutex_;
  std::unordered_map<MatmulKey, std::unique_ptr<Matmul>, MatmulKeyHash> matmuls_;
};

MatmulCache& matmuls() {
  static MatmulCache instance;
  return instance;
}

}  // namespace

/// One dense product. Returns 0 when the product ran, 1 with this entry's
/// message in `call->error` otherwise: a module reports through the call
/// structure it was given.
extern "C" int uniserve_launch(UniserveGemmCall* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->m <= 0 || call->n <= 0 || call->k <= 0) {
    return fail(call, "the product is [%lld, %lld] over %lld, a shape with no work",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k));
  }

  int device = 0;
  cudaError_t current = cudaGetDevice(&device);
  if (current != cudaSuccess) {
    return fail(call, "reading the current device: %s", cudaGetErrorString(current));
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const bool capturing =
      cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture) == cudaSuccess &&
      capture != cudaStreamCaptureStatusNone;

  std::string error;
  DeviceContext* ctx = handles().of(device, capturing, &error);
  if (ctx == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  MatmulKey key{device,      call->m,
                call->n,     call->k,
                call->input_row_stride, call->weight_row_stride,
                call->out_row_stride};

  // Building a new matmul descriptor and querying cuBLASLt's heuristic are pure host operations
  // using the already-allocated per-device workspace, so new shapes build safely inside capture.
  Matmul* matmul = matmuls().of(key, ctx->handle, &error);
  if (matmul == nullptr) {
    return fail(call, "%s", error.c_str());
  }
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (UNISERVE_BIAS) {
    status = cublasLtMatmulDescSetAttribute(matmul->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                            &call->bias, sizeof(call->bias));
    if (status != CUBLAS_STATUS_SUCCESS) {
      return fail(call, "passing the bias to cuBLASLt: %s", cublas_status(status));
    }
  }
  // cuBLASLt's A is the weight and its B the input. A module's operand types are its constants,
  // so an FP8 module's calls carry both scales and every other module's carry none.
  if (call->weight_scale != nullptr || call->input_scale != nullptr) {
    status = cublasLtMatmulDescSetAttribute(matmul->operation,
                                            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &call->weight_scale, sizeof(call->weight_scale));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(matmul->operation,
                                              CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                              &call->input_scale, sizeof(call->input_scale));
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      return fail(call, "passing the operands' scales to cuBLASLt: %s", cublas_status(status));
    }
  }

  const float beta = 0.0f;
  void* workspace = matmul->workspace_bytes > 0 ? ctx->workspace : nullptr;
  status = cublasLtMatmul(ctx->handle, matmul->operation, &call->alpha, call->weight, matmul->a,
                          call->input, matmul->b, &beta, call->out, matmul->c, call->out, matmul->d,
                          &matmul->algorithm, workspace, matmul->workspace_bytes,
                          reinterpret_cast<cudaStream_t>(stream));
  if (status != CUBLAS_STATUS_SUCCESS) {
    return fail(call, "cuBLASLt refused [%lld, %lld] over %lld from [%lld, %lld] and [%lld, %lld]: %s",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->m),
                static_cast<long long>(call->k),
                UNISERVE_KXN
                    ? static_cast<long long>(call->k)
                    : static_cast<long long>(call->n),
                UNISERVE_KXN
                    ? static_cast<long long>(call->n)
                    : static_cast<long long>(call->k),
                cublas_status(status));
  }
  return 0;
}
