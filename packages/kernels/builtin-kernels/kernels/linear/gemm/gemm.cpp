// The `gemm` operator's cuBLASLt kernel: a native module whose entry
// `hlse_launch` runs one dense product through cuBLASLt.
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
// Algorithm choice is agreed, not drawn: the module's selection table
// (`hlse_selections.h`, `ops::selection`), which the loader hands the module
// before any launch, keeps one algorithm per problem for every rank, thread,
// process and epoch of this module. A shape's first plan or launch on a device
// asks the table; only when nothing is recorded does it measure cuBLASLt's
// valid top heuristic candidates on its stream (a plan entry on its scratch, an
// eager launch on the call's own operands; a capture proposes the top
// candidate) and propose the fastest. The table answers with the first
// proposal recorded for the problem, which every other rank of the group then
// reads instead of its own measurement, so the ranks of one group run the same
// algorithm and a later capture or epoch the same one as the first. The chosen
// matmul (the layouts and the algorithm) is then reused, read-only, by every
// subsequent launch and captured graph of that shape. The operation
// descriptor, which carries a launch's bias and scale pointers, is each
// launch's own (`describe`).
//
// The plan entry (`hlse_plan`, `hlse_planning.h`) builds a shape's matmul
// before any capture of it and runs the chosen algorithm once on each device
// whose cuBLASLt has not yet loaded that algorithm's kernels, which cuBLASLt
// does at an algorithm's first `cublasLtMatmul`, behind locks of the whole
// process that an open capture can deadlock against. The run reads the weight
// where it lies and writes only the plan's scratch.
//
// The workspace is the caller's: every call carries device scratch of
// `workspace_bytes` bytes, which the heuristic may use up to, taken from the
// memory of the forward that launches the product. It therefore lies in the
// region its graphs replay over and is never shared by forwards on other
// streams. cuBLASLt is loaded when the module is loaded (the operator's device
// work runs where CUDA exists).

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "hlse_planning.h"
#include "hlse_selections.h"
#include "gemm.h"

// The module's compile-time choices, which the kernel's constants define: the
// cuBLASLt data types of the input, the weight and the output, the compute type
// of the accumulation, whether the weight is stored `[k, n]` (`HLSE_KXN` 1)
// or `[n, k]`, the checkpoint's own layout (0), and whether the epilogue adds a
// bias (`HLSE_BIAS` 1 or 0).
#if !defined(HLSE_INPUT_TYPE) || !defined(HLSE_WEIGHT_TYPE) ||       \
    !defined(HLSE_ACCUMULATE_TYPE) || !defined(HLSE_OUTPUT_TYPE) || \
    !defined(HLSE_KXN) || !defined(HLSE_BIAS)
#error "the kernel's constants define the module's compile-time choices"
#endif

namespace {

/// Writes this entry's message into the call structure and returns the
/// failure code the operator reports.
int fail(HlseGemmCall* call, const char* format, ...) {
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
  cublasStatus_t status = cublasLtMatmulDescInit(operation, HLSE_ACCUMULATE_TYPE, CUDA_R_32F);
  if (status != CUBLAS_STATUS_SUCCESS) {
    *error = std::string("creating the matmul description: ") + cublas_status(status);
    return status;
  }
  const cublasOperation_t operation_a = HLSE_KXN ? CUBLAS_OP_N : CUBLAS_OP_T;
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
  if (HLSE_BIAS) {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bias_type = HLSE_OUTPUT_TYPE;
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

/// The matmul of one shape: the layouts, the algorithm selected for
/// them and the bytes of the call's workspace it uses. Built once outside the
/// cache's lock, inserted under it and read-only afterwards, so concurrent
/// launches share it without synchronization; the operation is each launch's own (`describe`).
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
/// creating it is host work a capture cannot record (the plan entry makes the first use).
class Handles {
 public:
  ~Handles() { clear(); }

  void clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    // Only destroy handles while the CUDA runtime is still alive (safe on `hlse_unload` and
    // `dlclose`; avoids crashing during process teardown after cudart has unloaded).
    int device = 0;
    const bool cuda_alive = cudaGetDevice(&device) == cudaSuccess;
    if (cuda_alive) {
      for (auto& [dev, handle] : handles_) {
        (void)dev;
        if (handle != nullptr) {
          cublasLtDestroy(handle);
        }
      }
    }
    handles_.clear();
  }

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

/// The bytes of one element of a cuBLASLt data type.
size_t dtype_bytes(cudaDataType_t type) {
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

/// The operands the measurement of a shape's candidates runs on: the weight it reads, the input
/// it reads, the output and the workspace its candidates write (with `beta = 0`), and the
/// operation over the call's bias and scales. A launch passes its own operands when they may be
/// overwritten (`MatmulCache::output_disjoint`); a plan entry passes its scratch with the call's
/// weight. Without one (`operation` null) a shape is not measured and the proposal is cuBLASLt's
/// top candidate.
struct Sample {
  const void* weight = nullptr;
  const void* input = nullptr;
  void* out = nullptr;
  void* workspace = nullptr;
  const float* alpha = nullptr;
  cublasLtMatmulDesc_t operation = nullptr;
  // When non-null (`plan` only), `scratch_input` is zeroed lazily right before any GPU timing run
  // so cached or selection-table-resolved shapes never enqueue async `cudaMemsetAsync` work on
  // `PlanningRegion` when returning `plan->runs == 0`.
  void* scratch_input = nullptr;
  size_t scratch_input_bytes = 0;
  bool* scratch_zeroed = nullptr;
  // True only from `hlse_gemm::plan` on a private planning stream with no pending collectives.
  // `hlse_gemm::run` leaves this false so eager multi-rank launches with pending collectives on
  // `stream` never hold `plan_driver_mutex()` across `cudaStreamSynchronize`.
  bool serialize_driver = false;
};

/// A cuBLASLt algorithm as a planning record's key: its serialized description, which names the
/// kernel cuBLASLt loads for it.
using AlgorithmKey = std::array<uint64_t, sizeof(cublasLtMatmulAlgo_t) / sizeof(uint64_t)>;
static_assert(sizeof(AlgorithmKey) == sizeof(cublasLtMatmulAlgo_t),
              "an algorithm's key holds its whole description");

AlgorithmKey algorithm_key(const cublasLtMatmulAlgo_t& algorithm) {
  AlgorithmKey key{};
  std::memcpy(key.data(), &algorithm, sizeof(algorithm));
  return key;
}

/// The algorithms whose kernels a run of this module loaded on each device. The module's element
/// types, weight order and epilogue are its constants, so an algorithm's description names one
/// kernel of the module.
hlse::DeviceSet<AlgorithmKey>& loaded() {
  static hlse::DeviceSet<AlgorithmKey> instance;
  return instance;
}

/// The table of this module's kernel selections, handed over by the loader
/// through `hlse_selections` before any launch; it lives as long as the
/// process.
std::atomic<const hlse_selection_table*> selection_table{nullptr};

/// A problem as the selection table keys it, beside this module's key (which
/// states the element types, the weight order and the bias): the cuBLASLt
/// version, whose algorithms a recorded choice names, and the shape, strides,
/// batch geometry and workspace of the product. Twelve 64-bit words, so it holds no padding.
struct Problem {
  int64_t library;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t input_row_stride;
  int64_t weight_row_stride;
  int64_t out_row_stride;
  int64_t workspace_bytes;
  int64_t batch_count;
  int64_t input_batch_stride;
  int64_t weight_batch_stride;
  int64_t out_batch_stride;

  bool operator==(const Problem& other) const {
    return library == other.library && m == other.m && n == other.n && k == other.k &&
           input_row_stride == other.input_row_stride &&
           weight_row_stride == other.weight_row_stride &&
           out_row_stride == other.out_row_stride && workspace_bytes == other.workspace_bytes &&
           batch_count == other.batch_count && input_batch_stride == other.input_batch_stride &&
           weight_batch_stride == other.weight_batch_stride &&
           out_batch_stride == other.out_batch_stride;
  }
};
static_assert(sizeof(Problem) == 12 * sizeof(int64_t), "a problem's bytes hold no padding");

struct ProblemHash {
  size_t operator()(const Problem& problem) const {
    size_t hash = static_cast<size_t>(problem.library);
    const int64_t values[] = {problem.m,
                              problem.n,
                              problem.k,
                              problem.input_row_stride,
                              problem.weight_row_stride,
                              problem.out_row_stride,
                              problem.workspace_bytes,
                              problem.batch_count,
                              problem.input_batch_stride,
                              problem.weight_batch_stride,
                              problem.out_batch_stride};
    for (int64_t value : values) {
      hash ^= static_cast<size_t>(value) + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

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
  int64_t batch_count;
  int64_t input_batch_stride;
  int64_t weight_batch_stride;
  int64_t out_batch_stride;

  bool operator==(const MatmulKey& other) const {
    return device == other.device && m == other.m && n == other.n && k == other.k &&
           input_row_stride == other.input_row_stride &&
           weight_row_stride == other.weight_row_stride &&
           out_row_stride == other.out_row_stride && workspace_bytes == other.workspace_bytes &&
           batch_count == other.batch_count && input_batch_stride == other.input_batch_stride &&
           weight_batch_stride == other.weight_batch_stride &&
           out_batch_stride == other.out_batch_stride;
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
                              key.workspace_bytes,
                              key.batch_count,
                              key.input_batch_stride,
                              key.weight_batch_stride,
                              key.out_batch_stride};
    for (int64_t value : values) {
      hash ^= static_cast<size_t>(value) + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

/// Total element span covered by a strided batch of `batch_count` matrices, each taking
/// `rows * row_stride` elements separated by `batch_stride` elements.
size_t batched_span_bytes(int64_t batch_count, int64_t batch_stride, int64_t rows,
                          int64_t row_stride, cudaDataType_t dtype) {
  const uint64_t matrix_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_stride);
  const uint64_t batch_elems =
      batch_count > 1 ? static_cast<uint64_t>(batch_count - 1) * static_cast<uint64_t>(batch_stride)
                      : 0;
  return static_cast<size_t>((batch_elems + matrix_elems) * dtype_bytes(dtype));
}

/// Process-wide mutex serializing cold `hlse_gemm::plan` GPU driver work (`fastest`'s
/// `time_graphed` stream capture and cuBLASLt's one-time lazy kernel load run) across concurrent
/// device-planning threads so `cudaStreamBeginCapture` never races another thread's cuBLASLt
/// driver module load or duplicates an 8-candidate sweep for the same unseen shape. Never held
/// across selection-table filesystem I/O (`table->find` / `table->agree`) and never touched on
/// hot cached launches or `hlse_gemm::run`.
std::mutex& plan_driver_mutex() {
  static std::mutex mutex;
  return mutex;
}

/// In-process cache of algorithms already timed by `fastest()` under `plan_driver_mutex()`, so
/// sibling device-planning threads reuse the measured proposal immediately without waiting on
/// shared-filesystem `table->agree()` I/O or duplicating an 8-candidate GPU sweep.
std::unordered_map<Problem, cublasLtMatmulAlgo_t, ProblemHash>& proposed_algorithms() {
  static std::unordered_map<Problem, cublasLtMatmulAlgo_t, ProblemHash> cache;
  return cache;
}

/// The matmul cache. A matmul is built once per shape and device and then
/// reused; the bias and the operands' scales are the parts that change per
/// launch, so they are in each launch's own operation (`describe`).
///
/// Building a matmul, which may measure cuBLASLt's candidates, runs without
/// holding `mutex_`: a launch of another device never waits on the host for
/// this device's measurement, which its stream orders behind its own work.
/// Two devices that build one shape at once both ask the selection table and
/// leave with its one choice; the first matmul inserted is kept.
class MatmulCache {
 public:
  void clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    matmuls_.clear();
  }

  /// Returns the cached matmul for `key`, or null when the shape has not been built yet.
  Matmul* find(const MatmulKey& key) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = matmuls_.find(key);
    return found == matmuls_.end() ? nullptr : found->second.get();
  }

  /// The matmul for one shape, built when it is first asked for; a build that timed candidates
  /// on `sample` adds their count to `timed`.
  Matmul* of(const MatmulKey& key, cublasLtHandle_t handle, const Sample& sample,
             cudaStream_t stream, int* timed, std::string* error) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      auto found = matmuls_.find(key);
      if (found != matmuls_.end()) {
        return found->second.get();
      }
    }
    auto matmul = std::make_unique<Matmul>();
    if (!build(key, handle, sample, stream, matmul.get(), timed, error)) {
      return nullptr;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    auto [it, inserted] = matmuls_.emplace(key, std::move(matmul));
    return it->second.get();
  }

  /// True when `call->out` is disjoint from every read operand and workspace, so
  /// candidate algorithms can safely write into `call->out` (with `beta = 0`)
  /// before the final launch overwrites it.
  static bool output_disjoint(const HlseGemmCall* call) {
    if (call == nullptr || call->out == nullptr || call->input == nullptr ||
        call->weight == nullptr) {
      return false;
    }
    if (call->batch_count > 1 && (call->out_batch_stride < 0 || call->input_batch_stride < 0 ||
                                  call->weight_batch_stride < 0)) {
      return false;
    }
    const size_t out_bytes = batched_span_bytes(call->batch_count, call->out_batch_stride, call->m,
                                                call->out_row_stride, HLSE_OUTPUT_TYPE);
    const size_t in_bytes = batched_span_bytes(call->batch_count, call->input_batch_stride, call->m,
                                               call->input_row_stride, HLSE_INPUT_TYPE);
    const int64_t weight_rows = HLSE_KXN ? call->k : call->n;
    const size_t w_bytes = batched_span_bytes(call->batch_count, call->weight_batch_stride,
                                              weight_rows, call->weight_row_stride,
                                              HLSE_WEIGHT_TYPE);
    const size_t bias_bytes =
        HLSE_BIAS && call->bias != nullptr
            ? static_cast<size_t>(call->n) * dtype_bytes(HLSE_OUTPUT_TYPE)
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

 private:
  static constexpr int kMaxHeuristics = 8;
  /// Timed samples of each candidate; its time is their minimum, which work
  /// beside the measurement (another epoch's replays on the same GPU) can only
  /// raise.
  static constexpr int kSamples = 5;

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

  /// Measures each valid heuristic candidate on `stream` (outside a capture) and
  /// returns the index of the fastest: the smallest of each candidate's
  /// `kSamples` timed samples, the lower index on an exact tie. A candidate
  /// cuBLASLt refuses to run is never the fastest. The candidates write
  /// `sample.out` with `beta = 0`: a launch's own output, which it then computes
  /// again, or a plan's scratch.
  static int fastest(cublasLtHandle_t handle, const Matmul* matmul, const Sample& sample,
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
    constexpr float kRefused = std::numeric_limits<float>::infinity();
    auto enqueue = [&](const cublasLtMatmulHeuristicResult_t& candidate) {
      void* workspace = candidate.workspaceSize > 0 ? sample.workspace : nullptr;
      return cublasLtMatmul(handle, sample.operation, sample.alpha, sample.weight, matmul->a,
                            sample.input, matmul->b, &beta, sample.out, matmul->c, sample.out,
                            matmul->d, &candidate.algo, workspace, candidate.workspaceSize,
                            stream) == CUBLAS_STATUS_SUCCESS;
    };
    // The milliseconds between the events around `issue`'s work, or `kRefused`.
    auto elapsed = [&](auto&& issue) -> float {
      float milliseconds = 0.0f;
      if (cudaEventRecord(start, stream) != cudaSuccess || !issue() ||
          cudaEventRecord(stop, stream) != cudaSuccess ||
          cudaEventSynchronize(stop) != cudaSuccess ||
          cudaEventElapsedTime(&milliseconds, start, stop) != cudaSuccess ||
          milliseconds <= 0.0f) {
        return kRefused;
      }
      return milliseconds;
    };

    // One product per launch, `reps` back to back per sample.
    auto time_direct = [&](const cublasLtMatmulHeuristicResult_t& candidate, int reps) -> float {
      if (!enqueue(candidate)) {
        return kRefused;
      }
      float best = kRefused;
      for (int sample = 0; sample < kSamples; ++sample) {
        const float milliseconds = elapsed([&] {
          for (int rep = 0; rep < reps; ++rep) {
            if (!enqueue(candidate)) {
              return false;
            }
          }
          return true;
        });
        best = std::min(best, milliseconds / static_cast<float>(reps));
      }
      return best;
    };

    // A product shorter than the host's launch latency (a decode product, under
    // 50 us) is timed as a replay of a local graph of `kGraphReps` launches, so
    // the samples measure the device's time back to back, as a captured
    // graph runs it, rather than the host's dispatch.
    auto time_graphed = [&](const cublasLtMatmulHeuristicResult_t& candidate) -> float {
      constexpr int kGraphReps = 12;
      // The first run outside the capture finishes cuBLASLt's lazy loading of
      // the candidate's kernel.
      if (!enqueue(candidate) || cudaStreamSynchronize(stream) != cudaSuccess) {
        return kRefused;
      }
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return kRefused;
      }
      bool recorded = true;
      for (int rep = 0; rep < kGraphReps && recorded; ++rep) {
        recorded = enqueue(candidate);
      }
      if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !recorded || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return kRefused;
      }
      if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess ||
          exec == nullptr) {
        cudaGraphDestroy(graph);
        return kRefused;
      }
      float best = kRefused;
      // One replay before the samples brings the graph's first launch costs
      // out of them.
      if (cudaGraphLaunch(exec, stream) == cudaSuccess &&
          cudaStreamSynchronize(stream) == cudaSuccess) {
        for (int sample = 0; sample < kSamples; ++sample) {
          const float milliseconds =
              elapsed([&] { return cudaGraphLaunch(exec, stream) == cudaSuccess; });
          best = std::min(best, milliseconds / static_cast<float>(kGraphReps));
        }
      }
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      return best;
    };

    // The top candidate's single run decides how the candidates are timed, so
    // every candidate of a problem is timed alike. The legacy default stream
    // cannot be captured, so only an explicit stream times through a graph.
    const float probe = time_direct(candidates[0], 1);
    const bool capturable = stream != nullptr && stream != cudaStreamLegacy;
    const bool graphed = capturable && probe < 0.05f;
    const int reps = probe >= 0.5f ? 1 : (probe >= 0.05f ? 3 : 8);

    int best_index = 0;
    float best = kRefused;
    for (int index = 0; index < count; ++index) {
      const float milliseconds =
          graphed ? time_graphed(candidates[index]) : time_direct(candidates[index], reps);
      if (milliseconds < best) {
        best = milliseconds;
        best_index = index;
      }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return best_index;
  }

  /// Builds one matmul: the four layouts and the chosen heuristic algorithm with
  /// the workspace it asks for.
  static bool build(const MatmulKey& key, cublasLtHandle_t handle, const Sample& sample,
                    cudaStream_t stream, Matmul* matmul, int* timed, std::string* error) {
    const bool kxn = HLSE_KXN;
    // cuBLASLt's view: A is [n, k] (kxn, transposed by the layout) or [k, n]
    // (nxk, transposed by the operation), B is [k, m] and C, D are [n, m].
    const uint64_t a_rows = kxn ? static_cast<uint64_t>(key.n) : static_cast<uint64_t>(key.k);
    const uint64_t a_columns = kxn ? static_cast<uint64_t>(key.k) : static_cast<uint64_t>(key.n);

    cublasLtMatmulDescOpaque_t operation;
    cublasStatus_t status = describe(&operation, nullptr, nullptr, nullptr, error);
    if (status != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    status = cublasLtMatrixLayoutCreate(&matmul->a, HLSE_WEIGHT_TYPE, a_rows, a_columns,
                                        key.weight_row_stride);
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->b, HLSE_INPUT_TYPE,
                                          static_cast<uint64_t>(key.k),
                                          static_cast<uint64_t>(key.m), key.input_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->c, HLSE_OUTPUT_TYPE,
                                          static_cast<uint64_t>(key.n),
                                          static_cast<uint64_t>(key.m), key.out_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatrixLayoutCreate(&matmul->d, HLSE_OUTPUT_TYPE,
                                          static_cast<uint64_t>(key.n),
                                          static_cast<uint64_t>(key.m), key.out_row_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS && key.batch_count > 1) {
      const int32_t batch_count = static_cast<int32_t>(key.batch_count);
      const auto set_batch = [&](cublasLtMatrixLayout_t layout, int64_t batch_stride) {
        cublasStatus_t s = cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
        if (s == CUBLAS_STATUS_SUCCESS) {
          s = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                               &batch_stride, sizeof(batch_stride));
        }
        return s;
      };
      status = set_batch(matmul->a, key.weight_batch_stride);
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch(matmul->b, key.input_batch_stride);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch(matmul->c, key.out_batch_stride);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch(matmul->d, key.out_batch_stride);
      }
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

    // The algorithm is the one the selection table records for the problem.
    // Only a problem it records nothing for is measured here, and only on a
    // sample whose output the candidates may write (never inside a capture);
    // otherwise the proposal is cuBLASLt's top candidate. Either way the table
    // answers with the first proposal recorded, which may be another rank's.
    const hlse_selection_table* table = selection_table.load(std::memory_order_acquire);
    if (table == nullptr) {
      *error = "no selection table is bound to the module (`hlse_selections`), which its "
               "loader hands it before any launch";
      return false;
    }
    const Problem problem{static_cast<int64_t>(cublasLtGetVersion()),
                          key.m,
                          key.n,
                          key.k,
                          key.input_row_stride,
                          key.weight_row_stride,
                          key.out_row_stride,
                          key.workspace_bytes,
                          key.batch_count,
                          key.input_batch_stride,
                          key.weight_batch_stride,
                          key.out_batch_stride};
    const auto* problem_bytes = reinterpret_cast<const uint8_t*>(&problem);
    char message[HLSE_MESSAGE] = {};
    cublasLtMatmulAlgo_t algorithm{};
    int found = table->find(table->handle, problem_bytes, sizeof(problem),
                            reinterpret_cast<uint8_t*>(&algorithm), sizeof(algorithm), message);
    if (found < 0) {
      *error = std::string("reading the selection of the product: ") + message;
      return false;
    }
    if (found == 0) {
      if (valid_count > 1 && sample.operation != nullptr) {
        if (sample.serialize_driver) {
          std::lock_guard<std::mutex> plan_lock(plan_driver_mutex());
          auto& proposed_cache = proposed_algorithms();
          auto existing = proposed_cache.find(problem);
          if (existing != proposed_cache.end()) {
            algorithm = existing->second;
          } else {
            if (sample.scratch_input != nullptr && sample.scratch_input_bytes > 0 &&
                sample.scratch_zeroed != nullptr && !*sample.scratch_zeroed) {
              const cudaError_t cleared =
                  cudaMemsetAsync(sample.scratch_input, 0, sample.scratch_input_bytes, stream);
              if (cleared != cudaSuccess) {
                *error = std::string("zeroing the planned input: ") + cudaGetErrorString(cleared);
                return false;
              }
              *sample.scratch_zeroed = true;
            }
            const int proposed = fastest(handle, matmul, sample, valid, valid_count, stream);
            *timed = valid_count;
            algorithm = valid[proposed].algo;
            proposed_cache.emplace(problem, algorithm);
          }
        } else {
          if (sample.scratch_input != nullptr && sample.scratch_input_bytes > 0 &&
              sample.scratch_zeroed != nullptr && !*sample.scratch_zeroed) {
            const cudaError_t cleared =
                cudaMemsetAsync(sample.scratch_input, 0, sample.scratch_input_bytes, stream);
            if (cleared != cudaSuccess) {
              *error = std::string("zeroing the planned input: ") + cudaGetErrorString(cleared);
              return false;
            }
            *sample.scratch_zeroed = true;
          }
          const int proposed = fastest(handle, matmul, sample, valid, valid_count, stream);
          *timed = valid_count;
          algorithm = valid[proposed].algo;
        }
      } else {
        algorithm = valid[0].algo;
      }
      // Publish/agree outside `plan_driver_mutex()` so shared-filesystem `publish_selection` /
      // `read_selection` I/O never stalls sibling device-planning threads.
      if (table->agree(table->handle, problem_bytes, sizeof(problem),
                       reinterpret_cast<uint8_t*>(&algorithm), sizeof(algorithm), message) != 0) {
        *error = std::string("agreeing on the selection of the product: ") + message;
        return false;
      }
      if (sample.serialize_driver) {
        std::lock_guard<std::mutex> plan_lock(plan_driver_mutex());
        proposed_algorithms()[problem] = algorithm;
      }
    }

    // A recorded algorithm is cuBLASLt's serialized description, which this
    // cuBLASLt version (part of the problem) restores; cuBLASLt checks that it
    // runs this product and states the workspace it takes.
    cublasLtMatmulHeuristicResult_t checked{};
    status = cublasLtMatmulAlgoCheck(handle, &operation, matmul->a, matmul->b, matmul->c,
                                     matmul->d, &algorithm, &checked);
    if (status != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS ||
        checked.workspaceSize > static_cast<size_t>(key.workspace_bytes)) {
      *error = std::string("the selected algorithm does not run this product: ") +
               cublas_status(status != CUBLAS_STATUS_SUCCESS ? status : checked.state);
      return false;
    }
    matmul->algorithm = algorithm;
    matmul->workspace_bytes = checked.workspaceSize;
    return true;
  }

  std::mutex mutex_;
  std::unordered_map<MatmulKey, std::unique_ptr<Matmul>, MatmulKeyHash> matmuls_;
};

MatmulCache& matmuls() {
  static MatmulCache instance;
  return instance;
}

/// The refusal of a call whose shape or workspace holds no product, else 0.
int check(HlseGemmCall* call) {
  if (call->m <= 0 || call->n <= 0 || call->k <= 0) {
    return fail(call, "the product is [%lld, %lld] over %lld, a shape with no work",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k));
  }
  if (call->batch_count <= 0 ||
      call->batch_count > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return fail(call, "the batch count %lld is outside [1, INT32_MAX]",
                static_cast<long long>(call->batch_count));
  }
  if (call->batch_count > 1 && (call->input_batch_stride < 0 || call->weight_batch_stride < 0 ||
                                call->out_batch_stride < 0)) {
    return fail(call, "negative batch stride (%lld, %lld, %lld) is not supported",
                static_cast<long long>(call->input_batch_stride),
                static_cast<long long>(call->weight_batch_stride),
                static_cast<long long>(call->out_batch_stride));
  }
  if (call->workspace_bytes < 0 || (call->workspace_bytes > 0 && call->workspace == nullptr)) {
    return fail(call, "the call offers %lld bytes of workspace at %p, which hold none",
                static_cast<long long>(call->workspace_bytes), call->workspace);
  }
  return 0;
}

/// The matmul key of a call on `device`.
MatmulKey key_of(const HlseGemmCall* call, int device) {
  const int64_t batch_count = call->batch_count;
  return MatmulKey{device,
                   call->m,
                   call->n,
                   call->k,
                   call->input_row_stride,
                   call->weight_row_stride,
                   call->out_row_stride,
                   call->workspace_bytes,
                   batch_count,
                   batch_count > 1 ? call->input_batch_stride : 0,
                   batch_count > 1 ? call->weight_batch_stride : 0,
                   batch_count > 1 ? call->out_batch_stride : 0};
}

}  // namespace

/// One dense product. Returns 0 when the product ran, 1 with this entry's
/// message in `call->error` otherwise: a module reports through the call
/// structure it was given.
namespace hlse_gemm {

int run(HlseGemmCall* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (const int refused = check(call); refused != 0) {
    return refused;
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

  // This launch's own operation, over its bias and scales (`describe`).
  cublasLtMatmulDescOpaque_t operation;
  cublasStatus_t status =
      describe(&operation, call->bias, call->weight_scale, call->input_scale, &error);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return fail(call, "%s", error.c_str());
  }

  // Building a new matmul descriptor, querying cuBLASLt's heuristic and asking the selection
  // table are host work a capture allows; outside a capture the first launch of a shape whose
  // problem the table records nothing for, and whose output the candidates may write, measures
  // the candidates on `stream` over its own operands (`MatmulCache`). A planned shape finds its
  // matmul built.
  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  Sample sample{};
  if (!capturing && MatmulCache::output_disjoint(call)) {
    sample = Sample{call->weight, call->input, call->out, call->workspace, &call->alpha,
                    &operation};
  }
  int timed = 0;
  Matmul* matmul = matmuls().of(key_of(call, device), handle, sample, cuda_stream, &timed, &error);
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
                HLSE_KXN
                    ? static_cast<long long>(call->k)
                    : static_cast<long long>(call->n),
                HLSE_KXN
                    ? static_cast<long long>(call->n)
                    : static_cast<long long>(call->k),
                cublas_status(status));
  }
  return 0;
}

/// Plans one dense product (`hlse_planning.h`): the device's handle, the shape's matmul (its
/// layouts, the selection table's algorithm, and the measurement of the candidates when the table
/// records none), and one run of the chosen algorithm on a device that has not loaded its kernels.
///
/// The measurement and the run read the call's weight, bias and scales where they lie and run on
/// the plan's scratch, carved as the input (`m * input_row_stride` elements, zeroed), the output
/// (`m * out_row_stride` elements) and the workspace (`workspace_bytes`), each 256-byte aligned.
/// Each timed candidate and the run count as a run in `plan->runs`.
int plan(HlseGemmCall* call, hlse_plan* plan, void* stream) {
  if (call == nullptr || plan == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (const int refused = check(call); refused != 0) {
    return refused;
  }

  int device = 0;
  cudaError_t current = cudaGetDevice(&device);
  if (current != cudaSuccess) {
    return fail(call, "reading the current device: %s", cudaGetErrorString(current));
  }
  std::string error;
  cublasLtHandle_t handle = handles().of(device, /*capturing=*/false, &error);
  if (handle == nullptr) {
    return fail(call, "%s", error.c_str());
  }

  const MatmulKey key = key_of(call, device);
  if (const Matmul* cached = matmuls().find(key);
      cached != nullptr && loaded().contains(device, algorithm_key(cached->algorithm))) {
    return 0;
  }

  cublasLtMatmulDescOpaque_t operation;
  cublasStatus_t status =
      describe(&operation, call->bias, call->weight_scale, call->input_scale, &error);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return fail(call, "%s", error.c_str());
  }

  hlse::Scratch scratch(*plan);
  const uint64_t input_bytes = static_cast<uint64_t>(batched_span_bytes(
      call->batch_count, call->input_batch_stride, call->m, call->input_row_stride,
      HLSE_INPUT_TYPE));
  void* input = scratch.take(input_bytes);
  void* out = scratch.take(static_cast<uint64_t>(batched_span_bytes(
      call->batch_count, call->out_batch_stride, call->m, call->out_row_stride,
      HLSE_OUTPUT_TYPE)));
  void* workspace = scratch.take(static_cast<uint64_t>(call->workspace_bytes));
  if (!scratch.fits()) {
    fail(call,
         "planning [%lld, %lld] over %lld needs %llu bytes of scratch and the plan holds %llu",
         static_cast<long long>(call->m), static_cast<long long>(call->n),
         static_cast<long long>(call->k), static_cast<unsigned long long>(scratch.needed()),
         static_cast<unsigned long long>(scratch.held()));
    return scratch.request_more(plan);
  }

  // Zero the planned input lazily right before any GPU execution (`fastest` or the one-time
  // algorithm load run) so returning `plan->runs == 0` never leaves an async `cudaMemsetAsync`
  // writing into `PlanningRegion` across subsequent scratch growth or drop.
  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  bool input_zeroed = false;
  const Sample sample{call->weight,
                      input,
                      out,
                      workspace,
                      &call->alpha,
                      &operation,
                      input,
                      static_cast<size_t>(input_bytes),
                      &input_zeroed,
                      /*serialize_driver=*/true};
  int timed = 0;
  Matmul* matmul = matmuls().of(key, handle, sample, cuda_stream, &timed, &error);
  plan->runs += timed;
  if (matmul == nullptr) {
    if (input_zeroed) {
      cudaStreamSynchronize(cuda_stream);
    }
    return fail(call, "%s", error.c_str());
  }

  const AlgorithmKey algorithm = algorithm_key(matmul->algorithm);
  if (loaded().contains(device, algorithm)) {
    return 0;
  }
  std::lock_guard<std::mutex> plan_lock(plan_driver_mutex());
  if (loaded().contains(device, algorithm)) {
    return 0;
  }
  if (!input_zeroed && input_bytes > 0) {
    current = cudaMemsetAsync(input, 0, input_bytes, cuda_stream);
    if (current != cudaSuccess) {
      return fail(call, "zeroing the planned input: %s", cudaGetErrorString(current));
    }
    input_zeroed = true;
  }
  const float beta = 0.0f;
  status = cublasLtMatmul(handle, &operation, &call->alpha, call->weight, matmul->a, input,
                          matmul->b, &beta, out, matmul->c, out, matmul->d, &matmul->algorithm,
                          matmul->workspace_bytes > 0 ? workspace : nullptr,
                          matmul->workspace_bytes, cuda_stream);
  if (status != CUBLAS_STATUS_SUCCESS) {
    cudaStreamSynchronize(cuda_stream);
    return fail(call, "running the planned [%lld, %lld] over %lld: %s",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), cublas_status(status));
  }
  const cudaError_t synced = cudaStreamSynchronize(cuda_stream);
  if (synced != cudaSuccess) {
    return fail(call, "synchronizing the planned [%lld, %lld] over %lld: %s",
                static_cast<long long>(call->m), static_cast<long long>(call->n),
                static_cast<long long>(call->k), cudaGetErrorString(synced));
  }
  plan->runs += 1;
  loaded().insert(device, algorithm);
  return 0;
}

}  // namespace hlse_gemm

// The loader hands the module its selection table once per load, before any
// launch (`ops::selection`). A module that embeds this product (`act_linear`)
// exports the entry too, for the products it runs through `hlse_gemm::run`.
extern "C" int32_t hlse_selections(const hlse_selection_table* table, void* stream) {
  (void)stream;
  if (table == nullptr) {
    return 1;
  }
  selection_table.store(table, std::memory_order_release);
  return 0;
}

extern "C" void hlse_unload() {
  matmuls().clear();
  handles().clear();
  loaded().clear();
  {
    std::lock_guard<std::mutex> plan_lock(plan_driver_mutex());
    proposed_algorithms().clear();
  }
  selection_table.store(nullptr, std::memory_order_release);
}

#ifndef HLSE_GEMM_EMBEDDED
extern "C" int hlse_launch(HlseGemmCall* call, void* stream) {
  return hlse_gemm::run(call, stream);
}

extern "C" int32_t hlse_plan(HlseGemmCall* call, struct hlse_plan* plan, void* stream) {
  return hlse_gemm::plan(call, plan, stream);
}
#endif
