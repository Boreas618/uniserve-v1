// The `gemm` operator's cuBLASLt kernel: a native module whose entry
// `evoserve_launch` runs one dense product through cuBLASLt.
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
// Algorithm choice is the module's own: each shape queries cuBLASLt's top
// heuristic candidates once, and when first seen outside CUDA graph capture
// (rehearsal/warmup) times the valid candidates on the launch stream to pick
// the fastest algorithm (breaking near-ties within 3% by lowest heuristic
// rank for cross-rank determinism across TP groups). The chosen matmul (the
// layouts and the algorithm) is then reused, read-only, by every subsequent
// launch and captured graph of that shape. The operation descriptor, which
// carries a launch's bias and scale pointers, is each launch's own
// (`describe`).
//
// The workspace is the caller's: every call carries device scratch of
// `workspace_bytes` bytes, which the heuristic may use up to, taken from the
// memory of the forward that launches the product. It therefore lies in the
// region its graphs replay over and is never shared by forwards on other
// streams. cuBLASLt is loaded when the module is loaded (the operator's device
// work runs where CUDA exists).

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "gemm.h"

// The module's compile-time choices, which the kernel's constants define: the
// cuBLASLt data types of the input, the weight and the output, the compute type
// of the accumulation, whether the weight is stored `[k, n]` (`EVOSERVE_KXN` 1)
// or `[n, k]`, the checkpoint's own layout (0), and whether the epilogue adds a
// bias (`EVOSERVE_BIAS` 1 or 0).
#if !defined(EVOSERVE_INPUT_TYPE) || !defined(EVOSERVE_WEIGHT_TYPE) ||       \
    !defined(EVOSERVE_ACCUMULATE_TYPE) || !defined(EVOSERVE_OUTPUT_TYPE) || \
    !defined(EVOSERVE_KXN) || !defined(EVOSERVE_BIAS)
#error "the kernel's constants define the module's compile-time choices"
#endif

namespace {

/// Writes this entry's message into the call structure and returns the
/// failure code the operator reports.
int fail(EvoserveGemmCall* call, const char* format, ...) {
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

/// Initializes `operation`, host storage the caller owns, as the operation of
/// one launch: the weight (A) transposed for an `[n, k]` weight, the bias
/// epilogue of a biased module, and the launch's `bias`, `weight_scale` and
/// `input_scale` pointers (null: no bias, or a scale of one).
///
/// The pointers are per-launch state, and cuBLASLt takes an operation's
/// attributes when `cublasLtMatmul` enqueues the product: it writes them into
/// the launch's parameters, which a captured graph keeps and replays without
/// running host code. One descriptor shared by every launch of a shape would
/// let two threads that enqueue that shape at once (the engine's concurrent
/// warm-up captures) interleave one launch's attribute writes with the other's
/// enqueue, and one graph would keep the other capture's bias or scales. So no
/// launch writes a descriptor another launch can read: each describes its own
/// operation in host storage of its own, which costs a few host writes and no
/// allocation, needs no lock, and is free when cuBLASLt returns
/// (`cublasLtMatmulDescInit` leaves nothing to destroy).
cublasStatus_t describe(cublasLtMatmulDesc_t operation, const void* bias, const void* weight_scale,
                        const void* input_scale, std::string* error) {
  cublasStatus_t status = cublasLtMatmulDescInit(operation, EVOSERVE_ACCUMULATE_TYPE, CUDA_R_32F);
  if (status != CUBLAS_STATUS_SUCCESS) {
    *error = std::string("creating the matmul description: ") + cublas_status(status);
    return status;
  }
  const cublasOperation_t operation_a = EVOSERVE_KXN ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasOperation_t operation_b = CUBLAS_OP_N;
  status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &operation_a,
                                          sizeof(operation_a));
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &operation_b,
                                            sizeof(operation_b));
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    *error = std::string("describing the transpose: ") + cublas_status(status);
    return status;
  }
  if (EVOSERVE_BIAS) {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bias_type = EVOSERVE_OUTPUT_TYPE;
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                            sizeof(epilogue));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                              &bias_type, sizeof(bias_type));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                              sizeof(bias));
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("describing the bias epilogue: ") + cublas_status(status);
      return status;
    }
  }
  // cuBLASLt's A is the weight and its B the input. A module's operand types are its constants,
  // so an FP8 module's launches carry both scales and every other module's carry none.
  if (weight_scale != nullptr || input_scale != nullptr) {
    status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &weight_scale, sizeof(weight_scale));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                              &input_scale, sizeof(input_scale));
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      *error = std::string("passing the operands' scales to cuBLASLt: ") + cublas_status(status);
      return status;
    }
  }
  return CUBLAS_STATUS_SUCCESS;
}

/// The matmul of one shape: the layouts, the algorithm cuBLASLt chose for
/// them and the bytes of the call's workspace it uses. Built once under the
/// cache's lock and read-only afterwards, so concurrent launches share it
/// without synchronization; the operation is each launch's own (`describe`).
struct Matmul {
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algorithm{};
  size_t workspace_bytes = 0;

  ~Matmul() {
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

/// One cuBLASLt handle per device, created when the device is first used, outside a capture:
/// creating it is host work a capture cannot record (the base's rehearsal makes the first use).
class Handles {
 public:
  cublasLtHandle_t of(int device, bool capturing, std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = handles_.find(device);
    if (found != handles_.end()) {
      return found->second;
    }
    if (capturing) {
      *error = "the cuBLASLt handle has not been created on this device yet; "
               "run this module once outside a capture first";
      return nullptr;
    }
    cublasLtHandle_t handle = nullptr;
    cublasStatus_t status = cublasLtCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
      *error = std::string("creating the cuBLASLt handle: ") + cublas_status(status);
      return nullptr;
    }
    handles_.emplace(device, handle);
    return handle;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<int, cublasLtHandle_t> handles_;
};

Handles& handles() {
  static Handles instance;
  return instance;
}

/// The key of a matmul: everything about a launch that changes cuBLASLt's
/// choice. The rows `m` is part of it because the heuristic's result depends
/// on it, and so is the workspace the call offers, the most the chosen
/// algorithm may use; a deployment asks for a bounded set of buckets.
struct MatmulKey {
  int device;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t input_row_stride;
  int64_t weight_row_stride;
  int64_t out_row_stride;
  int64_t workspace_bytes;

  bool operator==(const MatmulKey& other) const {
    return device == other.device && m == other.m && n == other.n && k == other.k &&
           input_row_stride == other.input_row_stride &&
           weight_row_stride == other.weight_row_stride &&
           out_row_stride == other.out_row_stride && workspace_bytes == other.workspace_bytes;
  }
};

struct MatmulKeyHash {
  size_t operator()(const MatmulKey& key) const {
    size_t hash = static_cast<size_t>(key.device);
    const int64_t values[] = {key.m,
                              key.n,
                              key.k,
                              key.input_row_stride,
                              key.weight_row_stride,
                              key.out_row_stride,
                              key.workspace_bytes};
    for (int64_t value : values) {
      hash ^= static_cast<size_t>(value) + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

/// The matmul cache. A matmul is built once per shape and device and then
/// reused; the bias and the operands' scales are the parts that change per
/// launch, so they are in each launch's own operation (`describe`).
///
/// Building and (outside CUDA graph capture) timing cuBLASLt's top heuristic
/// candidates runs without holding `mutex_` so concurrent multi-GPU warmups
/// proceed in parallel.
class MatmulCache {
 public:
  /// The matmul for one shape, built when it is first asked for.
  Matmul* of(const MatmulKey& key, cublasLtHandle_t handle, const EvoserveGemmCall* call,
             cublasLtMatmulDesc_t live_operation, cudaStream_t stream, bool capturing,
             std::string* error) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      auto found = matmuls_.find(key);
      if (found != matmuls_.end()) {
        return found->second.get();
      }
    }
    auto matmul = std::make_unique<Matmul>();
    if (!build(key, handle, call, live_operation, stream, capturing, matmul.get(), error)) {
      return nullptr;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    auto [it, inserted] = matmuls_.emplace(key, std::move(matmul));
    return it->second.get();
  }

 private:
  static constexpr int kMaxHeuristics = 8;
  /// Near-tie margin when selecting among timed heuristic candidates: preferring
  /// the lowest heuristic index within 3% of the measured minimum keeps algorithm
  /// selection deterministic across identical TP ranks while capturing real 5-35%
  /// SM100 tile/split-K speedups.
  static constexpr float kTieMargin = 1.03f;

  static size_t dtype_bytes(cudaDataType_t type) {
    switch (type) {
      case CUDA_R_8F_E4M3:
      case CUDA_R_8F_E5M2:
      case CUDA_R_8I:
      case CUDA_R_8U:
        return 1;
      case CUDA_R_16F:
      case CUDA_R_16BF:
        return 2;
      case CUDA_R_32F:
      case CUDA_R_32I:
      case CUDA_R_32U:
        return 4;
      default:
        return 4;
    }
  }

  static bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
      return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
  }

  /// True when `call->out` is disjoint from every read operand and workspace, so
  /// candidate algorithms can safely write into `call->out` (with `beta = 0`)
  /// before the final launch overwrites it.
  static bool output_disjoint(const EvoserveGemmCall* call) {
    if (call == nullptr || call->out == nullptr || call->input == nullptr ||
        call->weight == nullptr) {
      return false;
    }
    const size_t out_bytes = static_cast<size_t>(call->m) *
                             static_cast<size_t>(call->out_row_stride) *
                             dtype_bytes(EVOSERVE_OUTPUT_TYPE);
    const size_t in_bytes = static_cast<size_t>(call->m) *
                            static_cast<size_t>(call->input_row_stride) *
                            dtype_bytes(EVOSERVE_INPUT_TYPE);
    const int64_t weight_rows = EVOSERVE_KXN ? call->k : call->n;
    const size_t w_bytes = static_cast<size_t>(weight_rows) *
                           static_cast<size_t>(call->weight_row_stride) *
                           dtype_bytes(EVOSERVE_WEIGHT_TYPE);
    const size_t bias_bytes =
        EVOSERVE_BIAS && call->bias != nullptr
            ? static_cast<size_t>(call->n) * dtype_bytes(EVOSERVE_OUTPUT_TYPE)
            : 0;
    const size_t ws_bytes =
        call->workspace != nullptr && call->workspace_bytes > 0
            ? static_cast<size_t>(call->workspace_bytes)
            : 0;
    return !ranges_overlap(call->out, out_bytes, call->input, in_bytes) &&
           !ranges_overlap(call->out, out_bytes, call->weight, w_bytes) &&
           !ranges_overlap(call->out, out_bytes, call->bias, bias_bytes) &&
           !ranges_overlap(call->out, out_bytes, call->workspace, ws_bytes) &&
           !ranges_overlap(call->out, out_bytes, call->weight_scale, sizeof(float)) &&
           !ranges_overlap(call->out, out_bytes, call->input_scale, sizeof(float));
  }

  /// Times each valid heuristic candidate on `stream` (outside capture) and picks
  /// the lowest heuristic index within `kTieMargin` of the measured minimum.
  static int select_fastest(cublasLtHandle_t handle, const Matmul* matmul,
                            const EvoserveGemmCall* call,
                            cublasLtMatmulDesc_t live_operation,
                            const cublasLtMatmulHeuristicResult_t* candidates, int count,
                            cudaStream_t stream) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess) {
      if (start != nullptr) cudaEventDestroy(start);
      if (stop != nullptr) cudaEventDestroy(stop);
      return 0;
    }

    const float beta = 0.0f;
    auto time_direct = [&](const cublasLtMatmulHeuristicResult_t& cand, int reps) -> float {
      void* ws = cand.workspaceSize > 0 ? call->workspace : nullptr;
      cublasStatus_t st =
          cublasLtMatmul(handle, live_operation, &call->alpha, call->weight, matmul->a,
                         call->input, matmul->b, &beta, call->out, matmul->c, call->out,
                         matmul->d, &cand.algo, ws, cand.workspaceSize, stream);
      if (st != CUBLAS_STATUS_SUCCESS) {
        return std::numeric_limits<float>::infinity();
      }
      if (cudaEventRecord(start, stream) != cudaSuccess) {
        return std::numeric_limits<float>::infinity();
      }
      for (int r = 0; r < reps; ++r) {
        st = cublasLtMatmul(handle, live_operation, &call->alpha, call->weight, matmul->a,
                            call->input, matmul->b, &beta, call->out, matmul->c, call->out,
                            matmul->d, &cand.algo, ws, cand.workspaceSize, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
          return std::numeric_limits<float>::infinity();
        }
      }
      if (cudaEventRecord(stop, stream) != cudaSuccess ||
          cudaEventSynchronize(stop) != cudaSuccess) {
        return std::numeric_limits<float>::infinity();
      }
      float elapsed_ms = 0.0f;
      if (cudaEventElapsedTime(&elapsed_ms, start, stop) != cudaSuccess || elapsed_ms <= 0.0f) {
        return std::numeric_limits<float>::infinity();
      }
      return elapsed_ms / static_cast<float>(reps);
    };

    // Sub-50us decode GEMMs are shorter than CPU enqueue latency, so direct launches measure host
    // dispatch rather than GPU execution. Capturing a short local graph replays back-to-back on
    // the device (matching production graph replay) and exposes true kernel time.
    auto time_graphed = [&](const cublasLtMatmulHeuristicResult_t& cand) -> float {
      constexpr int kGraphReps = 12;
      constexpr int kGraphIters = 5;
      void* ws = cand.workspaceSize > 0 ? call->workspace : nullptr;
      // Warm candidate once outside capture so cuBLASLt finishes lazy module loading.
      if (cublasLtMatmul(handle, live_operation, &call->alpha, call->weight, matmul->a,
                         call->input, matmul->b, &beta, call->out, matmul->c, call->out,
                         matmul->d, &cand.algo, ws, cand.workspaceSize, stream) !=
          CUBLAS_STATUS_SUCCESS) {
        return std::numeric_limits<float>::infinity();
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return std::numeric_limits<float>::infinity();
      }
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return time_direct(cand, 8);
      }
      bool ok = true;
      for (int r = 0; r < kGraphReps; ++r) {
        if (cublasLtMatmul(handle, live_operation, &call->alpha, call->weight, matmul->a,
                           call->input, matmul->b, &beta, call->out, matmul->c, call->out,
                           matmul->d, &cand.algo, ws, cand.workspaceSize, stream) !=
            CUBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !ok || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return std::numeric_limits<float>::infinity();
      }
      if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess ||
          exec == nullptr) {
        cudaGraphDestroy(graph);
        return time_direct(cand, 8);
      }
      // One warmup replay + median of `kGraphIters` timed replays.
      float best_or_med = std::numeric_limits<float>::infinity();
      if (cudaGraphLaunch(exec, stream) == cudaSuccess &&
          cudaStreamSynchronize(stream) == cudaSuccess) {
        float samples[kGraphIters];
        int valid_samples = 0;
        for (int it = 0; it < kGraphIters; ++it) {
          float ms = 0.0f;
          if (cudaEventRecord(start, stream) == cudaSuccess &&
              cudaGraphLaunch(exec, stream) == cudaSuccess &&
              cudaEventRecord(stop, stream) == cudaSuccess &&
              cudaEventSynchronize(stop) == cudaSuccess &&
              cudaEventElapsedTime(&ms, start, stop) == cudaSuccess && ms > 0.0f) {
            samples[valid_samples++] = ms / static_cast<float>(kGraphReps);
          }
        }
        if (valid_samples > 0) {
          // Insertion sort small array and take median.
          for (int i = 1; i < valid_samples; ++i) {
            float v = samples[i];
            int j = i - 1;
            while (j >= 0 && samples[j] > v) {
              samples[j + 1] = samples[j];
              --j;
            }
            samples[j + 1] = v;
          }
          best_or_med = samples[valid_samples / 2];
        }
      }
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      return best_or_med;
    };

    const float probe_ms = time_direct(candidates[0], 1);
    // Stream 0 (legacy default stream) does not support CUDA graph capture; only capture on
    // explicit non-default streams so no CUDA error state is ever raised.
    const bool can_graph = (stream != nullptr && stream != cudaStreamLegacy);
    const bool use_graph = can_graph && (probe_ms < 0.05f);
    const int direct_reps = (probe_ms >= 0.5f) ? 1 : (probe_ms >= 0.05f ? 3 : 8);

    float times[kMaxHeuristics];
    float best_ms = std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i) {
      times[i] = use_graph ? time_graphed(candidates[i]) : time_direct(candidates[i], direct_reps);
      if (times[i] < best_ms) {
        best_ms = times[i];
      }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    if (!std::isfinite(best_ms)) {
      return 0;
    }
    const float threshold = best_ms * kTieMargin;
    for (int i = 0; i < count; ++i) {
      if (times[i] <= threshold) {
        return i;
      }
    }
    return 0;
  }

  /// Builds one matmul: the four layouts and the chosen heuristic algorithm with
  /// the workspace it asks for.
  static bool build(const MatmulKey& key, cublasLtHandle_t handle, const EvoserveGemmCall* call,
                    cublasLtMatmulDesc_t live_operation, cudaStream_t stream,
                    bool capturing, Matmul* matmul, std::string* error) {
    const bool kxn = EVOSERVE_KXN;
    // cuBLASLt's view: A is [n, k] (kxn, transposed by the layout) or [k, n]
    // (nxk, transposed by the operation), B is [k, m] and C, D are [n, m].
    const uint64_t a_rows = kxn ? static_cast<uint64_t>(key.n) : static_cast<uint64_t>(key.k);
    const uint64_t a_columns = kxn ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.n);

    cublasLtMatmulDescOpaque_t operation;
    cublasStatus_t status = describe(&operation, nullptr, nullptr, nullptr, error);
    if (status != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    status = cublasLtMatrixLayoutCreate(&matmul->a, EVOSERVE_WEIGHT_TYPE, a_rows, a_columns,
                                        key.weight_row_stride);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->b, EVOSERVE_INPUT_TYPE,
                                          static_cast<uint64_t>(key.k),
                                          static_cast<uint64_t>(key.m), key.input_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->c, EVOSERVE_OUTPUT_TYPE,
                                          static_cast<uint64_t>(key.n),
                                          static_cast<uint64_t>(key.m), key.out_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->d, EVOSERVE_OUTPUT_TYPE,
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
    // The algorithm may use at most the workspace every call of this key carries.
    const uint64_t workspace_bytes = static_cast<uint64_t>(key.workspace_bytes);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
          sizeof(workspace_bytes));
    }
    cublasLtMatmulHeuristicResult_t results[kMaxHeuristics]{};
    int returned = 0;
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulAlgoGetHeuristic(handle, &operation, matmul->a, matmul->b,
                                              matmul->c, matmul->d, preference, kMaxHeuristics,
                                              results, &returned);
    }
    cublasLtMatmulPreferenceDestroy(preference);
    if (status != CUBLAS_STATUS_SUCCESS || returned < 1) {
      *error = std::string("asking cuBLASLt for an algorithm: ") +
               (status == CUBLAS_STATUS_SUCCESS ? "no algorithm fits this shape"
                                                : cublas_status(status));
      return false;
    }
    cublasLtMatmulHeuristicResult_t valid[kMaxHeuristics]{};
    int valid_count = 0;
    for (int i = 0; i < returned; ++i) {
      if (results[i].state == CUBLAS_STATUS_SUCCESS) {
        valid[valid_count++] = results[i];
      }
    }
    if (valid_count < 1) {
      *error = "asking cuBLASLt for an algorithm: no valid algorithm fits this shape";
      return false;
    }

    int chosen = 0;
    if (!capturing && valid_count > 1 && live_operation != nullptr && output_disjoint(call)) {
      chosen = select_fastest(handle, matmul, call, live_operation, valid, valid_count, stream);
    }
    matmul->algorithm = valid[chosen].algo;
    matmul->workspace_bytes = valid[chosen].workspaceSize;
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
namespace evoserve_gemm {

int run(EvoserveGemmCall* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->m <= 0 || call->n <= 0 || call->k <= 0) {
    return fail(call, "the product is [%lld, %lld] over %lld, a shape with no work",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k));
  }
  if (call->workspace_bytes < 0 || (call->workspace_bytes > 0 && call->workspace == nullptr)) {
    return fail(call, "the call offers %lld bytes of workspace at %p, which hold none",
                static_cast<long long>(call->workspace_bytes), call->workspace);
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
  cublasLtHandle_t handle = handles().of(device, capturing, &error);
  if (handle == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  MatmulKey key{device,
                call->m,
                call->n,
                call->k,
                call->input_row_stride,
                call->weight_row_stride,
                call->out_row_stride,
                call->workspace_bytes};

  // This launch's own operation, over its bias and scales (`describe`).
  cublasLtMatmulDescOpaque_t operation;
  cublasStatus_t status =
      describe(&operation, call->bias, call->weight_scale, call->input_scale, &error);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return fail(call, "%s", error.c_str());
  }

  // Building a new matmul descriptor and querying cuBLASLt's heuristic are pure host operations
  // inside capture; outside capture (rehearsal/warmup), the first launch of a shape times the
  // valid top heuristic candidates on `stream` and caches the fastest algorithm.
  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  Matmul* matmul = matmuls().of(key, handle, call, &operation, cuda_stream, capturing, &error);
  if (matmul == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  const float beta = 0.0f;
  void* workspace = matmul->workspace_bytes > 0 ? call->workspace : nullptr;
  status = cublasLtMatmul(handle, &operation, &call->alpha, call->weight, matmul->a,
                          call->input, matmul->b, &beta, call->out, matmul->c, call->out, matmul->d,
                          &matmul->algorithm, workspace, matmul->workspace_bytes, cuda_stream);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return fail(call, "cuBLASLt refused [%lld, %lld] over %lld from [%lld, %lld] and [%lld, %lld]: %s",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), static_cast<long long>(call->m),
                static_cast<long long>(call->k),
                EVOSERVE_KXN
                    ? static_cast<long long>(call->k)
                    : static_cast<long long>(call->n),
                EVOSERVE_KXN
                    ? static_cast<long long>(call->n)
                    : static_cast<long long>(call->k),
                cublas_status(status));
  }
  return 0;
}

}  // namespace evoserve_gemm

#ifndef EVOSERVE_GEMM_EMBEDDED
extern "C" int evoserve_launch(EvoserveGemmCall* call, void* stream) {
  return evoserve_gemm::run(call, stream);
}
#endif
