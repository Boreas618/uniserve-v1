// SPDX-License-Identifier: Apache-2.0
//
// The whole greedy DSpark Markov chain of a step in one persistent Blackwell kernel per rank
// (`markov_chain`): every depth's correction, local argmax and cross-rank argmax.
//
//   bias_d[r, c]  = Σ_k head[c, k] · embed[prev_d[r], k]               FP32 over rank K = 256
//   value_d[r, c] = step(step(base[r · depths + d, c]) + step(bias_d[r, c]))
//   draft_d[r]    = argmax_c value_d[r, c] over every rank's shard, the lowest token among equals
//   prev_0 = anchors, prev_{d+1} = draft_d
//
// `step` rounds to BF16 when `rounded` (the chain of a BF16 head) and is the identity otherwise,
// exactly as `markov_argmax` computes one depth. The per-depth composition it replaces is one
// `markov_argmax` (two launches), one cross-rank reduction (`all_gather` + `reduce_argmax`, or
// `all_reduce_argmax`) and one column copy a depth; this kernel runs all depths in one launch:
//
// - CTA `b` owns column tiles `2b` and `2b + 1` (128 columns each) of this rank's shard and keeps
//   their `[128, 256]` BF16 head rows resident in shared memory for the whole chain. They are
//   loaded before `griddepcontrol.wait` (the head is an immutable weight), overlapping the head
//   GEMM that writes `base`, so no depth re-reads the head from L2 or HBM.
// - Each depth gathers the previous tokens' embeddings, computes the correction with
//   `mma.sync.m16n8k16` (head rows as M, requests as N), adds the base logits, and reduces each
//   request's best `(value, token)` key over the CTA, then into a per-depth global key with a
//   64-bit `atomicMax` (keys order by value, then by the lower token).
// - CTA 0 waits for every CTA's key of the depth, then publishes each request's key to every
//   rank's lane with one 8-byte `multimem.st` (a one-way NVSwitch Lamport round over a 3-slot
//   ring, the protocol of `collective/lamport.cuh`), and every CTA polls the ranks' lanes in its
//   own memory to read the depth's drafts, which are the next depth's previous tokens.
//
// Every CTA must be resident at once (CTA 0 spins on the others' arrivals), which the entry
// guarantees by launching at most one CTA per multiprocessor (its shared memory admits one).
//
// The step-produced operands (`anchors`, `base`) are read only after `griddepcontrol.wait` with
// ordinary coherent loads.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "lamport.cuh"
#include "markov_chain.h"

namespace {

namespace lamport = evoserve::lamport;

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRank = 256;              // the Markov head's rank (K)
constexpr int kTileColumns = 128;       // head rows (shard columns) per tile
constexpr int kTilesPerCta = 2;
constexpr int kMaxRows = 64;            // requests a chain serves
constexpr int kMaxRanks = 8;
// Shared-memory row stride in BF16: 256 + 8 so the 16-byte `ldmatrix` rows of 8 consecutive
// rows fall in distinct banks (528 bytes = 132 words, 132 mod 32 = 4).
constexpr int kStride = kRank + 8;

// The symmetric buffer's layout (`MARKOV_CHAIN_BUFFER` in `speculative.rs`).
constexpr size_t kSlotKeys = static_cast<size_t>(kMaxRows) * kMaxRanks;  // 512 keys a slot
constexpr size_t kSlotBytes = kSlotKeys * sizeof(uint64_t);              // 4 KiB
constexpr size_t kLaneKeys = kMaxRows;                                   // one lane a rank
constexpr size_t kInitFlagOffset = 3 * kSlotBytes;
constexpr size_t kMinRegionBytes = kInitFlagOffset + 128;
// The rank's own memory: the ring state, then the two per-depth key arrays.
constexpr size_t kKeysOffset = 256;
constexpr size_t kMinLocalBytes = kKeysOffset + 2 * kMaxRows * sizeof(uint64_t);

// Ring state words (`uint64_t`, rank-local).
constexpr int kStateInit = 0;      // nonzero once the slots hold the not-ready key
constexpr int kStateSeq = 1;       // the ring round of the next depth
constexpr int kStateArrive = 2;    // monotonic CTA arrivals, `kArrivalStride` a round
constexpr int kStateSlotKeys = 3;  // [3]: the keys a lane of each slot was last written with
constexpr uint64_t kArrivalStride = 1024;

template <int NT>
struct Smem {
  __nv_bfloat16 head[kTilesPerCta][kTileColumns][kStride];
  __nv_bfloat16 embed[NT * 8][kStride];
  uint64_t warp_keys[kWarps][NT * 8];
  uint32_t prev[NT * 8];
};

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float ld_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// One depth's value at a column: the correction `bias` added to the base logit `base`, both
// rounded first and the sum after when the chain steps in BF16 (`markov_argmax`'s arithmetic).
template <bool Rounded>
__device__ __forceinline__ float corrected(float base, float bias) {
  if constexpr (Rounded) {
    return bf16_round(bf16_round(base) + bf16_round(bias));
  } else {
    return bias + base;
  }
}

__device__ __forceinline__ uint64_t umax(uint64_t a, uint64_t b) { return a > b ? a : b; }

// Grid: (ctas, 1, 1), Block: (256, 1, 1), one CTA a multiprocessor. `NT` is the request tiles
// of 8 (`rows <= 8 · NT`).
template <int NT, int NRanks, bool Rounded>
__global__ void __launch_bounds__(kThreads, 1) evoserve_markov_chain_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const uint32_t* anchors,
    const __nv_bfloat16* __restrict__ head,
    const float* base,
    uint32_t* __restrict__ drafts,
    uint64_t* __restrict__ uc_slots,
    uint64_t* __restrict__ mc_slots,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ state,
    uint64_t* __restrict__ keys,
    int32_t rank,
    int32_t rows,
    int64_t stride,
    int32_t columns,
    int32_t first,
    int32_t depths,
    int32_t vocab) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& s = *reinterpret_cast<Smem<NT>*>(smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int ctas = static_cast<int>(gridDim.x);
  const int tiles = (columns + kTileColumns - 1) / kTileColumns;

  // The CTA's head rows, resident for the whole chain: 2 x 128 rows x 512 bytes, issued before
  // the wait since no kernel of the step writes the head. Rows past the shard's columns are 0.
  for (int t = 0; t < kTilesPerCta; ++t) {
    const int tile = bid * kTilesPerCta + t;
    for (int idx = tid; idx < kTileColumns * (kRank / 8); idx += kThreads) {
      const int row = idx >> 5;
      const int chunk = idx & 31;
      const int column = tile * kTileColumns + row;
      __nv_bfloat16* dst = &s.head[t][row][chunk * 8];
      if (tile < tiles && column < columns) {
        cp_async_16(dst, head + static_cast<int64_t>(column) * kRank + chunk * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  // The ring's first use on this rank: CTA 0 fills its slots with the not-ready key behind a
  // barrier of every rank (no rank publishes before every rank has filled), the others wait.
  if (lamport::load_acquire_gpu(state + kStateInit) == 0ULL) {
    if (bid == 0) {
      if (tid == 0) {
        for (size_t i = 0; i < 3 * kSlotKeys; ++i) {
          lamport::store_relaxed_gpu(uc_slots + i, lamport::kNotReady);
        }
        lamport::rank_barrier(mc_init_flag, uc_init_flag, NRanks);
        lamport::store_release_gpu(state + kStateInit, 1ULL);
      }
    } else if (tid == 0) {
      while (lamport::load_acquire_gpu(state + kStateInit) == 0ULL) {
      }
    }
    __syncthreads();
  }

  // Every CTA reads the round before any CTA can advance it: CTA 0 advances the state only after
  // every CTA has arrived at the first depth.
  const uint64_t seq0 = lamport::load_relaxed_gpu(state + kStateSeq);
  const uint64_t arrive_inc = (bid == 0) ? (kArrivalStride - static_cast<uint64_t>(ctas) + 1ULL)
                                         : 1ULL;

  if (tid < NT * 8) {
    uint32_t token = (tid < rows) ? anchors[tid] : 0u;
    s.prev[tid] = (token < static_cast<uint32_t>(vocab)) ? token : static_cast<uint32_t>(vocab - 1);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  for (int depth = 0; depth < depths; ++depth) {
    const uint64_t round = seq0 + static_cast<uint64_t>(depth);
    const int slot = static_cast<int>(round % 3ULL);
    uint64_t* depth_keys = keys + (depth & 1) * kMaxRows;

    // 1. The previous tokens' embeddings, `[8 · NT, 256]` BF16 (rows past `rows` are 0).
    for (int idx = tid; idx < NT * 8 * (kRank / 8); idx += kThreads) {
      const int r = idx >> 5;
      const int chunk = idx & 31;
      const uint4 v = (r < rows) ? __ldg(reinterpret_cast<const uint4*>(
                                       embed + static_cast<int64_t>(s.prev[r]) * kRank) +
                                   chunk)
                                 : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s.embed[r][chunk * 8]) = v;
    }
    __syncthreads();

    // 2. The correction of the CTA's columns: warp `w` computes head rows `16w..16w+15` of each
    //    tile against every request, accumulating K = 256 in sixteen k16 steps in order.
    float acc[kTilesPerCta][NT][4];
#pragma unroll
    for (int t = 0; t < kTilesPerCta; ++t) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[t][n][0] = acc[t][n][1] = acc[t][n][2] = acc[t][n][3] = 0.0f;
      }
    }
#pragma unroll 4
    for (int kk = 0; kk < kRank; kk += 16) {
      uint32_t b[NT][2];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        ldmatrix_x2(b[n], &s.embed[n * 8 + (lane & 7)][kk + (((lane >> 3) & 1) << 3)]);
      }
#pragma unroll
      for (int t = 0; t < kTilesPerCta; ++t) {
        uint32_t a[4];
        ldmatrix_x4(a, &s.head[t][warp * 16 + (lane & 15)][kk + ((lane >> 4) << 3)]);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma_bf16(acc[t][n], a, b[n]);
        }
      }
    }

    // 3. Each request's best key over the thread's columns, then over the warp's 16 columns of
    //    both tiles. Fragment `(t, n, e)` holds column `tile·128 + 16·warp + lane/4 + 8·(e/2)`
    //    of request `8n + 2·(lane%4) + e%2`.
    uint64_t best[NT][2];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      best[n][0] = best[n][1] = 0ULL;
    }
    const float* base_depth = base + static_cast<int64_t>(depth) * stride;
#pragma unroll
    for (int t = 0; t < kTilesPerCta; ++t) {
      const int column0 = (bid * kTilesPerCta + t) * kTileColumns + warp * 16 + (lane >> 2);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int column = column0 + ((e >> 1) << 3);
          const int r = n * 8 + ((lane & 3) << 1) + (e & 1);
          if (column < columns && r < rows) {
            const float b = ld_f32(base_depth + static_cast<int64_t>(r) * depths * stride + column);
            const float value = corrected<Rounded>(b, acc[t][n][e]);
            best[n][e & 1] = umax(best[n][e & 1],
                                  lamport::pack_argmax_key(value, static_cast<uint32_t>(first + column)));
          }
        }
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint64_t k = best[n][h];
        k = umax(k, lamport::shfl_xor_u64(k, 4));
        k = umax(k, lamport::shfl_xor_u64(k, 8));
        k = umax(k, lamport::shfl_xor_u64(k, 16));
        if (lane < 4) {
          s.warp_keys[warp][n * 8 + (lane << 1) + h] = k;
        }
      }
    }
    __syncthreads();
    if (tid < rows) {
      uint64_t k = 0ULL;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        k = umax(k, s.warp_keys[w][tid]);
      }
      if (k != 0ULL) {
        atomicMax(reinterpret_cast<unsigned long long*>(depth_keys + tid),
                  static_cast<unsigned long long>(k));
      }
    }

    // 4. Arrive. CTA 0 waits for every CTA, then reads and resets the depth's keys, clears its
    //    copy of the ring slot of the round before (every CTA has finished polling it), and
    //    publishes the keys to every rank's lane of this round's slot.
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      lamport::add_relaxed_gpu(state + kStateArrive, arrive_inc);
    }
    if (bid == 0) {
      if (tid == 0) {
        const uint64_t target = (round + 1ULL) * kArrivalStride;
        while (lamport::load_acquire_gpu(state + kStateArrive) < target) {
        }
      }
      __syncthreads();
      const int clear_slot = static_cast<int>((round + 2ULL) % 3ULL);
      const int clear_keys = static_cast<int>(lamport::load_relaxed_gpu(state + kStateSlotKeys + clear_slot));
      for (int idx = tid; idx < clear_keys * NRanks; idx += kThreads) {
        const int lane_index = idx / clear_keys;
        const int key = idx - lane_index * clear_keys;
        lamport::store_relaxed_gpu(
            uc_slots + clear_slot * kSlotKeys + lane_index * kLaneKeys + key, lamport::kNotReady);
      }
      uint64_t key = 0ULL;
      if (tid < rows) {
        key = lamport::load_relaxed_gpu(depth_keys + tid);
        lamport::store_relaxed_gpu(depth_keys + tid, 0ULL);
      }
      // The clears and resets land before any rank can see this round's keys (and so before any
      // rank can write the cleared slot again, two rounds later).
      lamport::fence_acq_rel_sys();
      if (tid < rows) {
        lamport::multimem_store(mc_slots + slot * kSlotKeys + rank * kLaneKeys + tid, key);
      }
      if (tid == 0) {
        lamport::store_relaxed_gpu(state + kStateSlotKeys + slot, static_cast<uint64_t>(rows));
      }
    }

    // 5. Every CTA reads the round's keys of every rank from its own memory: the depth's drafts.
    if (tid < rows) {
      const uint64_t key =
          lamport::poll_max<NRanks>(uc_slots + slot * kSlotKeys + tid, static_cast<int64_t>(kLaneKeys));
      const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
      const uint32_t token = (winner < static_cast<uint32_t>(vocab)) ? winner : 0u;
      s.prev[tid] = token;
      if (bid == 0) {
        drafts[static_cast<int64_t>(tid) * depths + depth] = token;
      }
    }
    __syncthreads();
  }

  if (bid == 0 && tid == 0) {
    lamport::store_relaxed_gpu(state + kStateSeq, seq0 + static_cast<uint64_t>(depths));
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

int refuse(evoserve_markov_chain_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

int multiprocessors() {
  static std::atomic<int> cached{0};
  int count = cached.load(std::memory_order_relaxed);
  if (count > 0) {
    return count;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      count <= 0) {
    return 0;
  }
  cached.store(count, std::memory_order_relaxed);
  return count;
}

template <int NT, int NRanks, bool Rounded>
cudaError_t launch_typed(const evoserve_markov_chain_call* call, int ctas, cudaStream_t stream) {
  auto kernel = evoserve_markov_chain_kernel<NT, NRanks, Rounded>;
  const size_t smem = sizeof(Smem<NT>);
  // The attribute is set on every launch: it is a host call of a few microseconds that a
  // captured graph does not replay, and it keeps the module free of per-device state.
  cudaError_t err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
  if (err != cudaSuccess) {
    return err;
  }

  auto* uc = static_cast<uint8_t*>(call->unicast);
  auto* mc = static_cast<uint8_t*>(call->multicast);
  auto* local = static_cast<uint8_t*>(call->local);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(ctas));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(
      &config, kernel,
      static_cast<const __nv_bfloat16*>(call->embed),
      static_cast<const uint32_t*>(call->anchors),
      static_cast<const __nv_bfloat16*>(call->head),
      static_cast<const float*>(call->base),
      static_cast<uint32_t*>(call->drafts),
      reinterpret_cast<uint64_t*>(uc),
      reinterpret_cast<uint64_t*>(mc),
      reinterpret_cast<uint64_t*>(uc + kInitFlagOffset),
      reinterpret_cast<uint64_t*>(mc + kInitFlagOffset),
      reinterpret_cast<uint64_t*>(local),
      reinterpret_cast<uint64_t*>(local + kKeysOffset),
      static_cast<int32_t>(call->rank),
      static_cast<int32_t>(call->rows),
      call->stride,
      static_cast<int32_t>(call->columns),
      static_cast<int32_t>(call->first),
      static_cast<int32_t>(call->depths),
      static_cast<int32_t>(call->vocab));
}

template <int NT, bool Rounded>
cudaError_t launch_ranks(const evoserve_markov_chain_call* call, int ctas, cudaStream_t stream) {
  switch (call->ranks) {
    case 2:
      return launch_typed<NT, 2, Rounded>(call, ctas, stream);
    case 4:
      return launch_typed<NT, 4, Rounded>(call, ctas, stream);
    default:
      return launch_typed<NT, 8, Rounded>(call, ctas, stream);
  }
}

template <bool Rounded>
cudaError_t launch_rows(const evoserve_markov_chain_call* call, int ctas, cudaStream_t stream) {
  if (call->rows <= 8) {
    return launch_ranks<1, Rounded>(call, ctas, stream);
  }
  if (call->rows <= 16) {
    return launch_ranks<2, Rounded>(call, ctas, stream);
  }
  if (call->rows <= 32) {
    return launch_ranks<4, Rounded>(call, ctas, stream);
  }
  return launch_ranks<8, Rounded>(call, ctas, stream);
}

int launch_impl(evoserve_markov_chain_call* call, void* stream) {
  call->error[0] = '\0';
  if (call->rows <= 0 || call->depths <= 0) {
    return 0;
  }
  if (call->embed == nullptr || call->anchors == nullptr || call->head == nullptr ||
      call->base == nullptr || call->drafts == nullptr || call->unicast == nullptr ||
      call->multicast == nullptr || call->local == nullptr) {
    return refuse(call, "markov_chain received a null device pointer");
  }
  if (static_cast<size_t>(call->region_bytes) < kMinRegionBytes ||
      static_cast<size_t>(call->local_bytes) < kMinLocalBytes) {
    return refuse(call, "markov_chain lays out 12 KiB + 128 bytes of its symmetric buffer and "
                        "1280 bytes of the rank's own");
  }
  if (call->rows > kMaxRows) {
    return refuse(call, "markov_chain serves at most 64 rows");
  }
  if (call->ranks != 2 && call->ranks != 4 && call->ranks != 8) {
    return refuse(call, "markov_chain reduces over 2, 4 or 8 ranks");
  }
  if (call->rank < 0 || call->rank >= call->ranks || call->columns <= 0 ||
      call->columns > call->stride || call->vocab <= 0) {
    return refuse(call, "markov_chain received an inconsistent shard");
  }
  const int64_t tiles = (call->columns + kTileColumns - 1) / kTileColumns;
  const int64_t ctas = (tiles + kTilesPerCta - 1) / kTilesPerCta;
  const int sms = multiprocessors();
  if (sms <= 0 || ctas > sms) {
    return refuse(call, "markov_chain keeps a shard of at most two 128-column tiles a "
                        "multiprocessor resident");
  }

  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const cudaError_t err = call->rounded ? launch_rows<true>(call, static_cast<int>(ctas), cs)
                                        : launch_rows<false>(call, static_cast<int>(ctas), cs);
  if (err != cudaSuccess) {
    return refuse(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int evoserve_launch(evoserve_markov_chain_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch_impl(call, stream);
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "markov_chain threw an unknown exception");
  }
}
