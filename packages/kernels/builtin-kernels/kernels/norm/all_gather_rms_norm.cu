// SPDX-License-Identifier: Apache-2.0
//
// `all_gather_rms_norm`'s module: fuses column-shard all-gather across NVSwitch multicast
// (`[rows, block]` on each rank -> `[rows, ranks * block]` transposed on the fly via
// `multimem.st`) with RMSNorm in one Blackwell PDL kernel.
//
// Shares `builtin-kernels/all_reduce_add_rms_norm`'s 24 MiB two-shot symmetric window
// (`[4 MiB, 28 MiB)`), `mc_flag2`/`uc_flag2`, and `state2` (`local + 256`) using the exact same
// per-call monotonic barrier protocol (`seq += 1`, `flag += 2 * nranks`, `arrive += 2 * grid`,
// `exit_arrive == 0`), requiring zero additional symmetric GPU memory.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_gather_rms_norm.h"

namespace {

constexpr int64_t kMiB = 1024LL * 1024LL;
constexpr int64_t kSlotBytes = 2LL * kMiB;
constexpr int64_t kTwoShotOffset = 2LL * kSlotBytes;
constexpr int64_t kTwoShotBytes = 24LL * kMiB;
constexpr int64_t kLamportOffset = kTwoShotOffset + kTwoShotBytes;
constexpr int64_t kLamportSlotBytes = 8LL * kMiB;
constexpr int64_t kFlagOffset = kLamportOffset + 3LL * kLamportSlotBytes;
constexpr int64_t kTwoShotFlagOffset = 128;
constexpr int64_t kRegionBytes = kFlagOffset + 384;
constexpr int64_t kStateBytes = 256;
constexpr int64_t kLocalBytes = 3LL * kStateBytes;

constexpr int kWideThreads = 1024;
constexpr int kWideWarps = kWideThreads / 32;
constexpr int64_t kMaxHidden = 8192;
constexpr int kMaxCtas = 128;

__device__ __forceinline__ void gpu_mc_barrier_cta0(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t target_arrive,
    uint64_t target_flag) {
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(local_arrive), "l"(target_arrive)
                   : "memory");
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   ::"l"(mc_flag)
                   : "memory");
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   ::"l"(gpu_done), "l"(target_flag)
                   : "memory");
    } else {
      uint64_t d = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                     : "=l"(d)
                     : "l"(gpu_done)
                     : "memory");
      } while (d < target_flag);
      uint64_t sink;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(sink)
                   : "l"(local_flag)
                   : "memory");
      if (sink == 0xffffffffffffffffULL) {
        *gpu_done = sink;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void gpu_mc_barrier_all(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t target_arrive,
    uint64_t target_flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(local_arrive)
                 : "memory");
    if (prev + 1ULL == target_arrive) {
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   ::"l"(mc_flag)
                   : "memory");
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   ::"l"(gpu_done), "l"(target_flag)
                   : "memory");
    } else {
      uint64_t d = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                     : "=l"(d)
                     : "l"(gpu_done)
                     : "memory");
      } while (d < target_flag);
      uint64_t sink;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(sink)
                   : "l"(local_flag)
                   : "memory");
      if (sink == 0xffffffffffffffffULL) {
        *gpu_done = sink;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum_w32(
    float val, float* slot, int32_t warp, int32_t lane) {
  const float w = warp_reduce_sum_f32(val);
  if (lane == 0) {
    slot[warp] = w;
  }
  __syncthreads();
  float total = slot[lane];
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  return total;
}

__device__ __forceinline__ uint32_t norm_scale_bf16x2(
    float c0, float c1, uint32_t w_raw, float inv_rms, int32_t centred) {
  const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw));
  const float w0 = centred ? (1.0f + wf.x) : wf.x;
  const float w1 = centred ? (1.0f + wf.y) : wf.y;
  const __nv_bfloat162 out = __floats2bfloat162_rn((c0 * inv_rms) * w0, (c1 * inv_rms) * w1);
  return *reinterpret_cast<const uint32_t*>(&out);
}

}  // namespace

__global__ void __launch_bounds__(kWideThreads, 1) evoserve_all_gather_rms_norm_bf16(
    const void* local_in,
    const void* __restrict__ weight_ptr,
    void* out_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t block,
    float eps,
    int32_t centred) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t block_u4 = static_cast<int32_t>(block >> 3);
  const int64_t hidden = nranks * block;
  const int32_t hidden_u4 = static_cast<int32_t>(hidden >> 3);
  const bool valid_col = tid < hidden_u4;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_ptr);
  if (bid < 8 && valid_col && (tid & 7) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_u4 + tid));
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;

  // Barrier 1 (CTA-0 immediate): ensures every peer has finished reading `kTwoShotOffset` from
  // any preceding `all_reduce_add_rms_norm` or `all_gather_rms_norm` call.
  gpu_mc_barrier_cta0(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  // Step 1: Multicast-broadcast this rank's `[rows, block]` shard directly into its column slice
  // `[rows, rank * block .. (rank + 1) * block)` of the `[rows, hidden]` symmetric window.
  const uint4* in_u4 = reinterpret_cast<const uint4*>(local_in);
  uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);
  const int64_t rank_col_u4 = rank * static_cast<int64_t>(block_u4);

  if (block_u4 <= kWideThreads) {
    const int32_t rows_per_cta = kWideThreads / block_u4;
    const int32_t active_threads = rows_per_cta * block_u4;
    if (tid < active_threads) {
      const int32_t lane_r = tid / block_u4;
      const int32_t lane_c = tid - lane_r * block_u4;
      const int64_t step_rows = static_cast<int64_t>(gridDim.x) * rows_per_cta;
      for (int64_t r = static_cast<int64_t>(bid) * rows_per_cta + lane_r;
           r < rows;
           r += step_rows) {
        const uint4 v = in_u4[r * block_u4 + lane_c];
        uint32_t* dst = mc_u32 + (r * hidden_u4 + rank_col_u4 + lane_c) * 4;
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     ::"l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
      }
    }
  } else {
    for (int64_t r = bid; r < rows; r += gridDim.x) {
      for (int32_t c = tid; c < block_u4; c += kWideThreads) {
        const uint4 v = in_u4[r * block_u4 + c];
        uint32_t* dst = mc_u32 + (r * hidden_u4 + rank_col_u4 + c) * 4;
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     ::"l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
      }
    }
  }

  // Barrier 2: guarantees every rank's column shard has landed in `uc_buf`.
  gpu_mc_barrier_all(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  // Step 2: Inline 1024-thread RMSNorm reading directly from L2-hot `uc_buf`.
  if (bid < rows) {
    const uint4 wv = valid_col ? __ldg(w_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);
    const uint4* u4 = reinterpret_cast<const uint4*>(uc_buf);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);
    __shared__ float s_warp[kWideWarps];
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    for (int64_t r = bid; r < rows; r += gridDim.x) {
      const int64_t idx = r * hidden_u4 + tid;
      float c[8];
      float ss = 0.0f;
      if (valid_col) {
        const uint4 xv = u4[idx];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(x2[i]);
          c[2 * i + 0] = f.x;
          c[2 * i + 1] = f.y;
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
      const float inv_rms =
          rsqrtf(block_reduce_sum_w32(ss, s_warp, warp, lane) * inv_hidden + eps);
      if (valid_col) {
        uint4 ov;
        ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms, centred);
        ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms, centred);
        ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms, centred);
        ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms, centred);
        out_u4[idx] = ov;
      }
      if (r + gridDim.x < rows) {
        __syncthreads();
      }
    }
  }

  // Advance `state_ptr[0] = seq` only after ALL `gridDim.x` CTAs have finished, keeping `state2`
  // protocol-identical with `all_reduce_add_rms_norm`'s two-shot path.
  if (tid == 0) {
    uint64_t exit_prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(exit_prev)
                 : "l"(state_ptr + 24)
                 : "memory");
    if (exit_prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(state_ptr + 24) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(state_ptr + 0), "l"(seq)
                   : "memory");
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

namespace {

int32_t refuse(evoserve_all_gather_rms_norm_call* call, const char* message) {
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
  config.blockDim = dim3(kWideThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t launch(evoserve_all_gather_rms_norm_call* call, cudaStream_t stream) {
  if (call->rows <= 0) {
    return 0;
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_gather_rms_norm requires two or more ranks");
  }
  const int64_t hidden = call->ranks * call->block;
  if (call->block <= 0 || call->block % 8 != 0 || hidden > kMaxHidden) {
    return refuse(
        call,
        "all_gather_rms_norm requires block a multiple of 8 BF16 elements with ranks * block <= 8192");
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(
        call,
        "all_gather_rms_norm requires the 52 MiB + 384 B symmetric buffer and 768 B local state");
  }
  if (!aligned(call->local_in) || !aligned(call->weight) || !aligned(call->out)) {
    return refuse(call, "all_gather_rms_norm requires 16-byte aligned operands");
  }
  const int grid = ctas();
  if (grid <= 0) {
    return refuse(call, "all_gather_rms_norm cannot query device multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  auto* mc_flag2 = reinterpret_cast<uint64_t*>(mc + kFlagOffset + kTwoShotFlagOffset);
  auto* uc_flag2 = reinterpret_cast<uint64_t*>(uc + kFlagOffset + kTwoShotFlagOffset);
  auto* state2 = reinterpret_cast<uint64_t*>(local + kStateBytes);

  const int64_t local_row_bytes = call->block * 2;
  const int64_t out_row_bytes = hidden * 2;
  const int64_t chunk_rows = kTwoShotBytes / out_row_bytes > 0 ? kTwoShotBytes / out_row_bytes : 1;
  const int32_t centred = static_cast<int32_t>(call->centred);

  for (int64_t first = 0; first < call->rows; first += chunk_rows) {
    const int64_t rows = call->rows - first < chunk_rows ? call->rows - first : chunk_rows;
    const void* in_ptr =
        static_cast<const void*>(static_cast<const char*>(call->local_in) + first * local_row_bytes);
    void* out_ptr =
        static_cast<void*>(static_cast<char*>(call->out) + first * out_row_bytes);
    cudaError_t status = launch_pdl(
        evoserve_all_gather_rms_norm_bf16, grid, stream, in_ptr, call->weight, out_ptr,
        static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
        mc_flag2, uc_flag2, state2, call->rank, call->ranks, rows, call->block, call->eps, centred);
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t evoserve_launch(evoserve_all_gather_rms_norm_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_gather_rms_norm's launch failed without stating why");
  }
}
