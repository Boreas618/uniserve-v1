// SPDX-License-Identifier: Apache-2.0
//
// NVSwitch `multimem` All-Reduce module (`all_reduce`): in-place BF16 and FP32 sum reduction
// across an axis's ranks through a symmetric buffer of the axis (`collective::symmetric`), with
// single-packet GPU-aggregated NVSwitch barriers and Programmatic Dependent Launch (PDL).
//
// The module's own symmetric buffer (`builtin-kernels/all_reduce`, which `core.rs` reserves
// zero-filled with `kRegionBytes` of every rank's memory and `kLocalBytes` of the rank's own),
// laid out as:
//   region  [0, 1 MiB)        one-shot slot 0 (<= 1 MiB)
//           [1 MiB, 2 MiB)    one-shot slot 1 (<= 1 MiB)
//           [2 MiB, 26 MiB)   two-shot window (24 MiB, exit-barrier synchronized)
//           [26 MiB, +256)    barrier flags (+0 one-shot, +128 two-shot)
//   local   [0, 256)          one-shot state ([0] seq, [16] CTA arrivals)
//           [256, 512)        two-shot state
//
// `src` is written within the step and read after `griddepcontrol.wait` with ordinary coherent
// loads, so it is not `__restrict__`: the compiler would otherwise turn its reads into
// read-only-path (`ld.global.nc`) loads, which may be served from a non-coherent line fetched
// before the predecessor's writes and which `ptxas` may move above the wait.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce.h"

// `arrive_inc` allows variable-grid one-shot launches to maintain a fixed per-call
// arrival stride (`sum_cta arrive_inc == arrival_stride`), preserving
// `state_ptr[16] == seq * arrival_stride` across mixed grids and paired shadow runs.
__device__ __forceinline__ void gpu_mc_barrier(
    uint64_t* local_arrive,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(prev)
                 : "l"(local_arrive), "l"(arrive_inc)
                 : "memory");
    if (prev + arrive_inc == target_arrive) {
      if (seq_update_ptr != nullptr) {
        *seq_update_ptr = new_seq;
      }
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   :
                   : "l"(mc_flag)
                   : "memory");
    }
    uint64_t v = 0;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(v)
                   : "l"(local_flag)
                   : "memory");
    } while (v < target_flag);
  }
  __syncthreads();
}

__global__ void __launch_bounds__(512) evoserve_ar_oneshot_f32(
    const void* src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t n_elems,
    int32_t arrival_stride) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int n_u4 = static_cast<int>(n_elems >> 2);

  // Before `griddepcontrol.wait` this grid reads and writes nothing: `src` and the module's
  // sequence state are written within the step and become visible only after the wait, and the
  // staging window and `dst` may still be in use by a predecessor until then.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t seq = state_ptr[0] + 1ULL;
  void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
  void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

  const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  int v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = s4[v];
    uint4 x1 = s4[v + stride];
    u4[v] = x0;
    u4[v + stride] = x1;
  }
  if (v < n_u4) {
    u4[v] = s4[v];
  }

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      seq * static_cast<uint64_t>(arrival_stride),
      seq * static_cast<uint64_t>(nranks));

  float* m = reinterpret_cast<float*>(mc_buf);
  float4* d = reinterpret_cast<float4*>(dst_ptr);
  v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    float x0, y0, z0, w0, x1, y1, z1, w1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(m + v * 4));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x1), "=f"(y1), "=f"(z1), "=f"(w1)
                 : "l"(m + (v + stride) * 4));
    d[v] = make_float4(x0, y0, z0, w0);
    d[v + stride] = make_float4(x1, y1, z1, w1);
  }
  if (v < n_u4) {
    float x0, y0, z0, w0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(m + v * 4));
    d[v] = make_float4(x0, y0, z0, w0);
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(512) evoserve_ar_oneshot_bf16(
    const void* src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf0,
    void* __restrict__ uc_buf1,
    void* __restrict__ mc_buf0,
    void* __restrict__ mc_buf1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t n_elems,
    int32_t arrival_stride) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int n_u4 = static_cast<int>(n_elems >> 3);

  // Before `griddepcontrol.wait` this grid reads and writes nothing: `src` and the module's
  // sequence state are written within the step and become visible only after the wait, and the
  // staging window and `dst` may still be in use by a predecessor until then.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t seq = state_ptr[0] + 1ULL;
  void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
  void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

  const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  int v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = s4[v];
    uint4 x1 = s4[v + stride];
    u4[v] = x0;
    u4[v + stride] = x1;
  }
  if (v < n_u4) {
    u4[v] = s4[v];
  }

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      seq * static_cast<uint64_t>(arrival_stride),
      seq * static_cast<uint64_t>(nranks));

  uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
  uint4* d = reinterpret_cast<uint4*>(dst_ptr);
  v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(m + v * 4));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(m + (v + stride) * 4));
    d[v] = make_uint4(a0, b0, c0, d0);
    d[v + stride] = make_uint4(a1, b1, c1, d1);
  }
  if (v < n_u4) {
    uint32_t a0, b0, c0, d0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(m + v * 4));
    d[v] = make_uint4(a0, b0, c0, d0);
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(512) evoserve_ar_twoshot_f32(
    const void* src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int n_u4 = static_cast<int>(n_elems >> 2);

  // Before `griddepcontrol.wait` this grid reads and writes nothing: `src` and the module's
  // sequence state are written within the step and become visible only after the wait, and the
  // staging window and `dst` may still be in use by a predecessor until then.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t seq = state_ptr[0] + 1ULL;

  const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  int v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = s4[v];
    uint4 x1 = s4[v + stride];
    u4[v] = x0;
    u4[v + stride] = x1;
  }
  if (v < n_u4) {
    u4[v] = s4[v];
  }

  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      1ULL,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  const int r_base = static_cast<int>((rank * n_u4) / nranks);
  const int r_end = static_cast<int>(((rank + 1) * n_u4) / nranks);
  float* m = reinterpret_cast<float*>(mc_buf);
  v = r_base + bid * blockDim.x + tid;
  for (; v + stride < r_end; v += 2 * stride) {
    float* p0 = m + v * 4;
    float* p1 = m + (v + stride) * 4;
    float x0, y0, z0, w0, x1, y1, z1, w1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(p0));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x1), "=f"(y1), "=f"(z1), "=f"(w1)
                 : "l"(p1));
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0), "f"(x0), "f"(y0), "f"(z0), "f"(w0));
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p1), "f"(x1), "f"(y1), "f"(z1), "f"(w1));
  }
  if (v < r_end) {
    float* p0 = m + v * 4;
    float x0, y0, z0, w0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(p0));
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0), "f"(x0), "f"(y0), "f"(z0), "f"(w0));
  }

  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      nullptr,
      0,
      1ULL,
      (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
  v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = u4[v];
    uint4 x1 = u4[v + stride];
    d4[v] = x0;
    d4[v + stride] = x1;
  }
  if (v < n_u4) {
    d4[v] = u4[v];
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__global__ void __launch_bounds__(512) evoserve_ar_twoshot_bf16(
    const void* src_ptr,
    void* __restrict__ dst_ptr,
    void* __restrict__ uc_buf,
    void* __restrict__ mc_buf,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int n_u4 = static_cast<int>(n_elems >> 3);

  // Before `griddepcontrol.wait` this grid reads and writes nothing: `src` and the module's
  // sequence state are written within the step and become visible only after the wait, and the
  // staging window and `dst` may still be in use by a predecessor until then.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint64_t seq = state_ptr[0] + 1ULL;

  const uint4* s4 = reinterpret_cast<const uint4*>(src_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  int v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = s4[v];
    uint4 x1 = s4[v + stride];
    u4[v] = x0;
    u4[v + stride] = x1;
  }
  if (v < n_u4) {
    u4[v] = s4[v];
  }

  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      1ULL,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  const int r_base = static_cast<int>((rank * n_u4) / nranks);
  const int r_end = static_cast<int>(((rank + 1) * n_u4) / nranks);
  uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
  v = r_base + bid * blockDim.x + tid;
  for (; v + stride < r_end; v += 2 * stride) {
    uint32_t* p0 = m + v * 4;
    uint32_t* p1 = m + (v + stride) * 4;
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(p0));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(p1));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
  }
  if (v < r_end) {
    uint32_t* p0 = m + v * 4;
    uint32_t a0, b0, c0, d0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(p0));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
  }

  gpu_mc_barrier(
      state_ptr + 16,
      mc_flag,
      local_flag,
      nullptr,
      0,
      1ULL,
      (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  uint4* d4 = reinterpret_cast<uint4*>(dst_ptr);
  v = bid * blockDim.x + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = u4[v];
    uint4 x1 = u4[v + stride];
    d4[v] = x0;
    d4[v + stride] = x1;
  }
  if (v < n_u4) {
    d4[v] = u4[v];
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kOneShotOffset0 = 0;
constexpr int64_t kOneShotOffset1 = 1 * kMiB;
constexpr int64_t kOneShotMaxBytes = 1 * kMiB;
constexpr int64_t kTwoShotOffset = 2 * kMiB;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr int64_t kFlagBaseOffset = kTwoShotOffset + kTwoShotBytes;
constexpr int64_t kOneShotFlagOffset = 0;
constexpr int64_t kTwoShotFlagOffset = 128;
// The bytes of every rank's memory the layout takes (`ALL_REDUCE_BUFFER` in `core.rs`).
constexpr int64_t kRegionBytes = kFlagBaseOffset + 256;
constexpr int64_t kLocalOneShotOffset = 0;
constexpr int64_t kLocalTwoShotOffset = 256;
constexpr int64_t kLocalBytes = 512;
constexpr unsigned kThreads = 512;
constexpr int kMaxCtas = 128;

int32_t refuse(evoserve_all_reduce_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

int ctas() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int cached = counts[device].load(std::memory_order_relaxed);
  if (cached == 0) {
    int multiprocessors = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) !=
        cudaSuccess) {
      return 0;
    }
    cached = multiprocessors < kMaxCtas ? multiprocessors : kMaxCtas;
    counts[device].store(cached, std::memory_order_relaxed);
  }
  return cached;
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), int grid, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t launch(evoserve_all_reduce_call* call, cudaStream_t stream) {
  if (call->count <= 0) {
    return 0;
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(call, "all_reduce lays out 26 MiB + 256 bytes of its symmetric buffer and 512 bytes of local state");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce meets two or more ranks");
  }
  if (!aligned(call->x)) {
    return refuse(call, "all_reduce requires 16-byte aligned operand storage");
  }

  bool is_bf16 = false;
  int64_t elem_bytes = 0;
  if (call->dtype == EVOSERVE_DTYPE_BF16 && call->count % 8 == 0) {
    is_bf16 = true;
    elem_bytes = 2;
  } else if (call->dtype == EVOSERVE_DTYPE_F32 && call->count % 4 == 0) {
    is_bf16 = false;
    elem_bytes = 4;
  } else {
    return refuse(call, "all_reduce multicast supports 16-byte-aligned BF16 or FP32 buffers");
  }

  const int grid = ctas();
  if (grid <= 0) {
    return refuse(call, "all_reduce cannot read the device's multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  const int64_t bytes = call->count * elem_bytes;

  if (bytes <= kOneShotMaxBytes) {
    auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* state = reinterpret_cast<uint64_t*>(local + kLocalOneShotOffset);
    auto kernel = is_bf16 ? evoserve_ar_oneshot_bf16 : evoserve_ar_oneshot_f32;
    const int64_t n_u4 = is_bf16 ? (call->count >> 3) : (call->count >> 2);
    const int64_t needed_ctas = (n_u4 + kThreads - 1) / kThreads;
    int oneshot_grid = needed_ctas < 1 ? 1 : (needed_ctas < grid ? static_cast<int>(needed_ctas) : grid);
    cudaError_t status = launch_pdl(
        kernel, oneshot_grid, stream, static_cast<const void*>(call->x), call->x,
        static_cast<void*>(uc + kOneShotOffset0), static_cast<void*>(uc + kOneShotOffset1),
        static_cast<void*>(mc + kOneShotOffset0), static_cast<void*>(mc + kOneShotOffset1),
        mc_flag, uc_flag, state, call->ranks, call->count, static_cast<int32_t>(grid));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* state = reinterpret_cast<uint64_t*>(local + kLocalTwoShotOffset);
  auto kernel = is_bf16 ? evoserve_ar_twoshot_bf16 : evoserve_ar_twoshot_f32;
  const int64_t chunk_elems = kTwoShotBytes / elem_bytes;
  for (int64_t offset_elems = 0; offset_elems < call->count; offset_elems += chunk_elems) {
    const int64_t this_elems =
        call->count - offset_elems < chunk_elems ? call->count - offset_elems : chunk_elems;
    const int64_t byte_offset = offset_elems * elem_bytes;
    char* slice = static_cast<char*>(call->x) + byte_offset;
    cudaError_t status = launch_pdl(
        kernel, grid, stream, static_cast<const void*>(slice), static_cast<void*>(slice),
        static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
        mc_flag, uc_flag, state, call->rank, call->ranks, this_elems);
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t evoserve_launch(evoserve_all_reduce_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_reduce's launch failed without stating why");
  }
}
