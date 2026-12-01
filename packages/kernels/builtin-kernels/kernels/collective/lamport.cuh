// SPDX-License-Identifier: Apache-2.0
//
// The device side of the vocabulary-parallel greedy argmax's NVSwitch Lamport rounds, shared by
// the kernels that reduce `(value, token)` keys over the ranks of an axis through a module's
// symmetric buffer (`collective/all_reduce_argmax.cu`, `speculative/markov_chain.cu`).
//
// A round publishes each rank's key of a row once, with one 8-byte `multimem.st` into that rank's
// lane of a ring slot on every rank, and every rank polls the ranks' lanes of the slot in its own
// memory until none holds the not-ready key (`kNotReady`), then takes the largest. Keys order by
// value, then by the lower token (`pack_argmax_key`). A slot is reset to `kNotReady` in the
// owning rank's memory two rounds after its use, so a ring of three slots needs no barrier
// between rounds: a rank writes a slot again only after every rank has published the round in
// between, which each rank does after its reset.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace evoserve::lamport {

// A key no `pack_argmax_key` returns: the largest ordered float (`+inf`, `0xFF800000`) keeps the
// high 32 bits of every key strictly below `0xFFFFFFFF`.
constexpr uint64_t kNotReady = 0xFFFFFFFFFFFFFFFFULL;

// `(value, token)` as an order-preserving key: a larger key is a larger value, or an equal value
// at a lower token. `-0.0` is canonicalized to `+0.0` so the two tie on the token. An empty pair
// (`token == 0xFFFFFFFF`) or a NaN value is `0`, below every real key.
__device__ __forceinline__ uint64_t pack_argmax_key(float value, uint32_t token) {
  if (token == 0xFFFFFFFFu || isnan(value)) {
    return 0ULL;
  }
  const float canon = value + 0.0f;
  const uint32_t bits = __float_as_uint(canon);
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(~token);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t value, int lane_mask) {
  uint32_t lo = static_cast<uint32_t>(value);
  uint32_t hi = static_cast<uint32_t>(value >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask);
  hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t load_relaxed_gpu(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t load_acquire_gpu(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_relaxed_gpu(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void store_release_gpu(uint64_t* p, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void add_relaxed_gpu(uint64_t* p, uint64_t v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// Writes `key` to the same address of every rank through the buffer's multicast address.
__device__ __forceinline__ void multimem_store(uint64_t* multicast, uint64_t key) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(multicast), "l"(key)
               : "memory");
#endif
}

// A one-time barrier of every rank on a flag of the symmetric buffer: each rank adds one through
// the multicast address and waits until its own copy counts every rank. Called by one thread a
// rank, once in the flag's lifetime.
__device__ __forceinline__ void rank_barrier(uint64_t* mc_flag, const uint64_t* uc_flag,
                                             uint64_t ranks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;" ::"l"(mc_flag) : "memory");
#endif
  uint64_t arrived = 0;
  do {
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(arrived) : "l"(uc_flag) : "memory");
  } while (arrived < ranks);
}

// The largest key of `NRanks` lanes `lane_stride` keys apart from `lane0`, in this rank's memory,
// once none holds `kNotReady`. Every lane is polled at once, so the wait is the slowest rank's.
template <int NRanks>
__device__ __forceinline__ uint64_t poll_max(const uint64_t* lane0, int64_t lane_stride) {
  const uint64_t* lanes[NRanks];
  uint64_t values[NRanks];
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    lanes[r] = lane0 + static_cast<int64_t>(r) * lane_stride;
  }
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(values[r]) : "l"(lanes[r]));
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    if (values[r] == kNotReady) {
      pending |= (1u << r);
    }
  }
  while (pending != 0u) {
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (pending & (1u << r)) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(values[r]) : "l"(lanes[r]));
      }
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if ((pending & (1u << r)) && values[r] != kNotReady) {
        pending &= ~(1u << r);
      }
    }
  }
  uint64_t best = 0ULL;
#pragma unroll
  for (int r = 0; r < NRanks; ++r) {
    if (values[r] > best) {
      best = values[r];
    }
  }
  return best;
}

}  // namespace evoserve::lamport
