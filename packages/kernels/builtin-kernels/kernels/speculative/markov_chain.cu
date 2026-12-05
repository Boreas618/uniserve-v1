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
// exactly as `markov_argmax` computes one depth. This persistent kernel runs all depths (`<= 8`)
// for vocabularies up to `262,144` in one launch:
//
// - CTA `b` owns column tiles `2b` and `2b + 1` (128 columns each) of this rank's shard and keeps
//   their `[128, 256]` BF16 head rows resident in shared memory for the whole chain. They are
//   loaded with `cp.async.cg` before `griddepcontrol.wait` (the head is an immutable weight),
//   overlapping the head GEMM that writes `base`.
// - Each depth gathers the previous tokens' embeddings, computes the correction with
//   `mma.sync.m16n8k16`, adds the base logits, and reduces each request's best 50-bit
//   `(ordered_f32[63:32], inv_token[31:14])` key over the CTA and into a rank-local `combine`
//   array via 64-bit `atomicMax`.
// - The last-arriving CTA of the depth atomically claims and zeroes `combine[depth][r]` and
//   `arrivals[depth]`, advances `depth_seq[depth]`, and directly publishes every row's 64-bit
//   epoch-tagged key `(raw_key | tag)` to all ranks via `multimem.st.relaxed.sys.global.b64` into
//   a 2-parity zero-initialized symmetric buffer `[parity 2][depth 8][row 64][rank 8]`.
//   Epoch tagging (`1..16383`, period `32,766` with 2-parity) eliminates the init barrier,
//   per-depth slot clearing, and per-depth `fence.acq_rel.sys`.
// - Every CTA polls `[parity][depth][row][rank]` in rank-contiguous cache lines (`64 B`/row),
//   speculatively L2-prefetches candidate next-depth embeddings while peers are in flight, and
//   reduces across ranks via warp shuffle.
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
#include "hlse_plan.h"
#include "hlse_pdl.h"

namespace {

namespace lamport = hlse::lamport;

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRank = 256;          // the Markov head's rank (K)
constexpr int kTileColumns = 128;   // head rows (shard columns) per tile
constexpr int kTilesPerCta = 2;
constexpr int kMaxRows = 64;        // requests a chain serves
constexpr int kMaxDepths = 8;       // depths per persistent chain
constexpr int kMaxRanks = 8;
// A packed key is `[63:32]` ordered FP32, `[31:14]` inverted token, `[13:0]` epoch tag: 18 index
// bits hold a 262,144-token vocabulary, and 14 tag bits still separate consecutive launches of a
// parity, the only launches whose keys can share a slot.
constexpr uint32_t kTagBits = 14u;
constexpr uint32_t kTagMask = (1u << kTagBits) - 1u;       // 0x3FFF
constexpr uint32_t kIndexBits = 18u;
constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1u;   // 262,143 (vocab <= 262,144)
constexpr int64_t kMaxVocab = static_cast<int64_t>(kIndexMask) + 1LL;

// Shared-memory row stride in BF16: 256 + 8 so the 16-byte `ldmatrix` rows of 8 consecutive
// rows fall in distinct banks (528 bytes = 132 words, 132 mod 32 = 4).
constexpr int kStride = kRank + 8;

// Symmetric buffer layout (`MARKOV_CHAIN_BUFFER` in `speculative.rs`, Fill::Zero):
// `uint64_t slots[2][kMaxDepths][kMaxRows][kMaxRanks]` = 64 KiB.
constexpr size_t kStepWords = static_cast<size_t>(kMaxRows) * kMaxRanks;  // 512 u64s / depth
constexpr size_t kParityWords = static_cast<size_t>(kMaxDepths) * kStepWords;
constexpr size_t kMinRegionBytes = 2 * kParityWords * sizeof(uint64_t);   // 65,536 B

// Rank-local memory layout (zeroed when reserved):
//   [0..127]    uint32_t depth_seq[kMaxDepths]
//   [128..255]  uint32_t arrivals[kMaxDepths]
//   [256..4351] uint64_t combine[kMaxDepths][kMaxRows]
constexpr size_t kArrivalsOffset = 128;
constexpr size_t kCombineOffset = 256;
constexpr size_t kMinLocalBytes =
    kCombineOffset + static_cast<size_t>(kMaxDepths) * kMaxRows * sizeof(uint64_t);

template <int NT>
struct Smem {
  __nv_bfloat16 head[kTilesPerCta][kTileColumns][kStride];
  __nv_bfloat16 embed[NT * 8][kStride];
  uint64_t warp_keys[kWarps][NT * 8];
  uint32_t prev[NT * 8];
  uint32_t seq[kMaxDepths];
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

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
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

// Order-preserving untagged 50-bit key in `[63:14]` (`[63:32]` ordered FP32 with `-0.0 -> +0.0`,
// `[31:14]` inverted 18-bit token so lower token wins ties, `[13:0]` = 0 for the 14-bit epoch tag).
__device__ __forceinline__ uint64_t pack_raw_key(float value, uint32_t token) {
  if (token > kIndexMask || isnan(value)) {
    return 0ULL;
  }
  const float canon = value + 0.0f;
  const uint32_t bits = __float_as_uint(canon);
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) |
         (static_cast<uint64_t>(kIndexMask - token) << kTagBits);
}

// Nonzero 14-bit epoch tag (`1..16383`); coprime with 2-parity (`seq & 1`), giving period 32,766.
__device__ __forceinline__ uint32_t epoch_tag(uint32_t seq) {
  return 1u + (seq % kTagMask);
}

__device__ __forceinline__ uint32_t decode_token(uint64_t tagged, int32_t vocab) {
  const uint64_t raw = tagged & ~static_cast<uint64_t>(kTagMask);
  if (raw == 0ULL) {
    return 0u;
  }
  const uint32_t tok = kIndexMask - static_cast<uint32_t>((raw >> kTagBits) & kIndexMask);
  return (tok < static_cast<uint32_t>(vocab)) ? tok : 0u;
}

__device__ __forceinline__ void prefetch_embed_row_l2(const __nv_bfloat16* row) {
  const char* p = reinterpret_cast<const char*>(row);
#pragma unroll
  for (int line = 0; line < (kRank * 2) / 128; ++line) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p + line * 128));
  }
}

__device__ __forceinline__ uint64_t umax(uint64_t a, uint64_t b) { return a > b ? a : b; }

// Grid: (ctas, 1, 1), Block: (256, 1, 1), one CTA a multiprocessor. `NT` is the request tiles
// of 8 (`rows <= 8 · NT`).
template <int NT, int NRanks, bool Rounded>
__global__ void __launch_bounds__(kThreads, 1) hlse_markov_chain_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const uint32_t* anchors,
    const __nv_bfloat16* __restrict__ head,
    const float* base,
    uint32_t* __restrict__ drafts,
    uint64_t* __restrict__ uc_slots,
    uint64_t* __restrict__ mc_slots,
    uint32_t* __restrict__ depth_seq,
    uint32_t* __restrict__ arrivals,
    uint64_t* __restrict__ combine,
    int32_t rank,
    int32_t rows,
    int64_t stride,
    int32_t columns,
    int32_t first,
    int32_t depths,
    int32_t vocab) {
  // The embedding and the head are model parameters, which no kernel of a step writes: the head is
  // read before the wait and both through the read-only path.
  HLSE_PDL_CONSTANT(embed);
  HLSE_PDL_CONSTANT(head);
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
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  // Every CTA snapshots `depth_seq[0..depths-1]` before any CTA can arrive at depth 0, so the
  // last-arriving CTA of each depth can advance `depth_seq[depth]` immediately without racing.
  if (tid < depths) {
    s.seq[tid] = ld_relaxed_gpu_u32(depth_seq + tid);
  }
  if (tid < NT * 8) {
    uint32_t token = (tid < rows) ? anchors[tid] : 0u;
    s.prev[tid] = (token < static_cast<uint32_t>(vocab)) ? token : static_cast<uint32_t>(vocab - 1);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  for (int depth = 0; depth < depths; ++depth) {
    const uint32_t seq_d = s.seq[depth];
    const uint32_t tag = epoch_tag(seq_d);
    const size_t step_offset =
        static_cast<size_t>(seq_d & 1u) * kParityWords + static_cast<size_t>(depth) * kStepWords;
    uint64_t* const mc_step = mc_slots + step_offset;
    const uint64_t* const uc_step = uc_slots + step_offset;
    uint64_t* const combine_depth = combine + static_cast<size_t>(depth) * kMaxRows;

    // 1. Gather the previous tokens' embeddings (`[8 · NT, 256]` BF16, L2-warmed during prior poll).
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

    // 2. Compute the correction for the CTA's 256 columns across all `8 * NT` request rows.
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

    // 3. Add base logits and reduce each request's best untagged key over warp -> CTA -> rank.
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
            best[n][e & 1] =
                umax(best[n][e & 1], pack_raw_key(value, static_cast<uint32_t>(first + column)));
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
        atomicMax(reinterpret_cast<unsigned long long*>(combine_depth + tid),
                  static_cast<unsigned long long>(k));
      }
    }

    // 4. Last-arriving CTA directly publishes every row's epoch-tagged key via `multimem.st`
    //    (zero CTA-0 spin, zero slot clears, zero `fence.acq_rel.sys`).
    __syncthreads();
    if (warp == 0) {
      int is_last = 0;
      if (lane == 0) {
        __threadfence();
        is_last = (atomicAdd(arrivals + depth, 1u) == static_cast<uint32_t>(ctas - 1)) ? 1 : 0;
      }
      is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
      if (is_last) {
        if (lane == 0) {
          __threadfence();
          atomicExch(arrivals + depth, 0u);
          st_relaxed_gpu_u32(depth_seq + depth, seq_d + 1u);
        }
        __syncwarp();
        // Rewrite all `kMaxRows` slots of this parity/depth so varying batch sizes can never
        // observe a stale matching epoch tag 32,766 launches later.
        for (int r = lane; r < kMaxRows; r += 32) {
          uint64_t rk = 0ULL;
          if (r < rows) {
            rk = static_cast<uint64_t>(atomicExch(
                reinterpret_cast<unsigned long long*>(combine_depth + r), 0ULL));
          }
          lamport::multimem_store(mc_step + r * kMaxRanks + rank, rk | static_cast<uint64_t>(tag));
        }
      }
    } else if (depth + 1 < depths) {
      // Non-publishing warps prefetch this CTA's next-depth `base` lines into L2 while NVSwitch
      // delivers the current depth's epoch-tagged keys (128 B = 32 FP32 columns per line).
      const int col_start = bid * kTilesPerCta * kTileColumns;
      const int col_end = (col_start + kTilesPerCta * kTileColumns) < columns
                              ? (col_start + kTilesPerCta * kTileColumns)
                              : columns;
      const int num_lines = (col_end - col_start + 31) >> 5;
      const int worker = tid - 32;
      const int workers = kThreads - 32;
      const float* base_next = base + static_cast<int64_t>(depth + 1) * stride + col_start;
      const int total_lines = rows * num_lines;
      for (int idx = worker; idx < total_lines; idx += workers) {
        const int r = idx / num_lines;
        const int l = idx - r * num_lines;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            base_next + static_cast<int64_t>(r) * depths * stride + l * 32));
      }
    }

    // 5. Every CTA polls the rank-contiguous `[row][rank]` cache lines in parallel, speculatively
    //    prefetches candidate next-depth embeddings, and reduces across `NRanks` via warp shuffle.
    const int total_polls = rows * NRanks;
    for (int base_pair = 0; base_pair < total_polls; base_pair += kThreads) {
      const int pair = base_pair + tid;
      const bool active_poll = (pair < total_polls);
      const int r = pair / NRanks;
      const int other = pair - r * NRanks;
      uint64_t v = 0ULL;
      if (active_poll) {
        const uint64_t* cell = uc_step + r * kMaxRanks + other;
        v = ld_relaxed_sys_u64(cell);
        while ((v & kTagMask) != tag) {
          v = ld_relaxed_sys_u64(cell);
        }
        if (depth + 1 < depths && (v & ~static_cast<uint64_t>(kTagMask)) != 0ULL) {
          prefetch_embed_row_l2(embed + static_cast<int64_t>(decode_token(v, vocab)) * kRank);
        }
      }
      // `NRanks` in `{2, 4, 8}` divides 32, so each row's `NRanks` lanes are warp-aligned and
      // all 32 lanes converge for the full-mask shuffle.
#pragma unroll
      for (int offset = 1; offset < NRanks; offset <<= 1) {
        v = umax(v, lamport::shfl_xor_u64(v, offset));
      }
      if (active_poll && other == 0) {
        const uint32_t token = decode_token(v, vocab);
        s.prev[r] = token;
        if (bid == 0) {
          drafts[static_cast<int64_t>(r) * depths + depth] = token;
        }
      }
    }
    __syncthreads();
  }
}

int refuse(hlse_markov_chain_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

// The current device's multiprocessor count, read once per device; `0` when it cannot be read.
int multiprocessors() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int count = counts[device].load(std::memory_order_relaxed);
  if (count > 0) {
    return count;
  }
  if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      count <= 0) {
    return 0;
  }
  counts[device].store(count, std::memory_order_relaxed);
  return count;
}

// Raises the dynamic shared memory the kernel instance may take on the current device to its
// `Smem<NT>`, once per device: the attribute is a constant of the instance, so a later launch on
// the device finds it raised and changes nothing (the plan entry raises it before any capture).
template <int NT, int NRanks, bool Rounded>
cudaError_t raise_shared_memory() {
  static std::atomic<bool> raised[64]{};
  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    return err;
  }
  if (device < 0 || device >= 64) {
    return cudaErrorInvalidDevice;
  }
  if (raised[device].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  err = cudaFuncSetAttribute(
      reinterpret_cast<const void*>(hlse_markov_chain_kernel<NT, NRanks, Rounded>),
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Smem<NT>)));
  if (err == cudaSuccess) {
    raised[device].store(true, std::memory_order_release);
  }
  return err;
}

// What the dispatch over the call's kernel instance does with the instance it selects: the plan
// entry's host work alone, or that work and the launch.
enum class Use { kPlan, kLaunch };

template <Use U, int NT, int NRanks, bool Rounded>
cudaError_t use_typed(const hlse_markov_chain_call* call, int ctas, cudaStream_t stream) {
  auto kernel = hlse_markov_chain_kernel<NT, NRanks, Rounded>;
  const size_t smem = sizeof(Smem<NT>);
  cudaError_t err = raise_shared_memory<NT, NRanks, Rounded>();
  if (err != cudaSuccess || U == Use::kPlan) {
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
      reinterpret_cast<uint32_t*>(local),
      reinterpret_cast<uint32_t*>(local + kArrivalsOffset),
      reinterpret_cast<uint64_t*>(local + kCombineOffset),
      static_cast<int32_t>(call->rank),
      static_cast<int32_t>(call->rows),
      call->stride,
      static_cast<int32_t>(call->columns),
      static_cast<int32_t>(call->first),
      static_cast<int32_t>(call->depths),
      static_cast<int32_t>(call->vocab));
}

template <Use U, int NT, bool Rounded>
cudaError_t use_ranks(const hlse_markov_chain_call* call, int ctas, cudaStream_t stream) {
  switch (call->ranks) {
    case 2:
      return use_typed<U, NT, 2, Rounded>(call, ctas, stream);
    case 4:
      return use_typed<U, NT, 4, Rounded>(call, ctas, stream);
    default:
      return use_typed<U, NT, 8, Rounded>(call, ctas, stream);
  }
}

template <Use U, bool Rounded>
cudaError_t use_rows(const hlse_markov_chain_call* call, int ctas, cudaStream_t stream) {
  if (call->rows <= 8) {
    return use_ranks<U, 1, Rounded>(call, ctas, stream);
  }
  if (call->rows <= 16) {
    return use_ranks<U, 2, Rounded>(call, ctas, stream);
  }
  if (call->rows <= 32) {
    return use_ranks<U, 4, Rounded>(call, ctas, stream);
  }
  return use_ranks<U, 8, Rounded>(call, ctas, stream);
}

// Checks the call and dispatches it to the kernel instance its rows, ranks and rounding select,
// which `U` plans or launches. A call of no rows or no depths does nothing.
template <Use U>
int use_impl(hlse_markov_chain_call* call, void* stream) {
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
    return refuse(call, "markov_chain requires 64 KiB of symmetric buffer and 4352 bytes of "
                        "rank-local memory");
  }
  if (call->rows > kMaxRows) {
    return refuse(call, "markov_chain serves at most 64 rows");
  }
  if (call->depths > kMaxDepths) {
    return refuse(call, "markov_chain serves at most 8 depths");
  }
  if (call->ranks != 2 && call->ranks != 4 && call->ranks != 8) {
    return refuse(call, "markov_chain reduces over 2, 4 or 8 ranks");
  }
  if (call->rank < 0 || call->rank >= call->ranks || call->columns <= 0 ||
      call->columns > call->stride || call->vocab <= 0 || call->vocab > kMaxVocab ||
      call->first < 0 || call->first + call->columns > kMaxVocab) {
    return refuse(call, "markov_chain received an inconsistent shard or vocab > 262144");
  }
  const int64_t tiles = (call->columns + kTileColumns - 1) / kTileColumns;
  const int64_t ctas = (tiles + kTilesPerCta - 1) / kTilesPerCta;
  const int sms = multiprocessors();
  if (sms <= 0 || ctas > sms) {
    return refuse(call, "markov_chain keeps a shard of at most two 128-column tiles a "
                        "multiprocessor resident");
  }

  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const cudaError_t err = call->rounded ? use_rows<U, true>(call, static_cast<int>(ctas), cs)
                                        : use_rows<U, false>(call, static_cast<int>(ctas), cs);
  if (err != cudaSuccess) {
    return refuse(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int hlse_launch(hlse_markov_chain_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return use_impl<Use::kLaunch>(call, stream);
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "markov_chain threw an unknown exception");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. The module is issued as a collective, so
/// the entry runs nothing on the device (`plan->runs` stays 0): it reads the multiprocessor count
/// into its per-device cache and raises the dynamic shared memory of the kernel instance the
/// call's rows, ranks and rounding select, refusing the calls the launch refuses.
extern "C" int hlse_plan(const hlse_markov_chain_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_markov_chain_call*>(call);
  try {
    return use_impl<Use::kPlan>(reported, stream);
  } catch (const std::exception& e) {
    return refuse(reported, e.what());
  } catch (...) {
    return refuse(reported, "markov_chain's plan threw an unknown exception");
  }
}
