// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a single-kernel NVSwitch symmetric Engram lookup exchange (`cuda.native`) over
// `Axis::Experts` (`DEP`, where `mesh.tensor.parts == 1` and `mesh.experts.parts > 1`).
//
// Replaces 4 serial `ExpertExchange` dispatch+combine rounds (20 GPU ops, ~94 MiB payload with
// 99% empty dispatch padding) with ONE full-PDL symmetric kernel:
// 1. Preserves existing 1/EP Engram table sharding (~47.2 GiB/rank host-mapped, 0 extra host RAM,
//    0 GPU HBM OOM risk when `host_mapped_weights=false`).
// 2. Exchanges only compact `i32` hashes across peers (~220 KiB at c=192), reads each rank's
//    disjoint `[first, first + rows)` shard once with exact 0-ULP parity to `engram_lookup_sm100`,
//    and writes dequantized BF16 rows directly into the requesting peer's symmetric output slot
//    (zero combine/reduction since table shards partition `0..num_embeddings` disjointly).
// 3. Double-buffered 2-slot chunking (`tile_tokens = 512`, ~24.2 MiB symmetric buffer) covers all
//    decode/verify batches in 1 chunk and loops seamlessly over arbitrary `1..1M` prefill lengths
//    with unequal per-rank `live_rows` (including `live = 0` `expert_join` participants).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_engram_sym_exchange_call {
  const void* hashes_ptr;   // *i32  [tokens, num_layers, cols]
  const void* live_ptr;     // optional *u32 [1]
  const void* table0_ptr;   // *fp8  [rows0, dim]
  const void* scale0_ptr;   // *u8   [rows0, dim / 32]
  const void* table1_ptr;   // *fp8  [rows1, dim]
  const void* scale1_ptr;   // *u8   [rows1, dim / 32]
  const void* table2_ptr;   // *fp8  [rows2, dim]
  const void* scale2_ptr;   // *u8   [rows2, dim / 32]
  const void* table3_ptr;   // *fp8  [rows3, dim]
  const void* scale3_ptr;   // *u8   [rows3, dim / 32]
  void* out_ptr;            // *bf16 [num_layers * tokens, cols * dim]
  void* unicast_ptr;        // *u8   this rank's symmetric region
  void* peers_ptr;          // *u8   [ranks * region_bytes]
  void* local_ptr;          // *u8   this rank's zeroed local state (>= 256 B)
  int64_t region_bytes;     // per-rank symmetric region size
  int64_t local_bytes;      // local state size (>= 256)
  int64_t first0;
  int64_t rows0;
  int64_t first1;
  int64_t rows1;
  int64_t first2;
  int64_t rows2;
  int64_t first3;
  int64_t rows3;
  int64_t tokens;           // this rank's bucket token count
  int64_t num_layers;       // 1..=4
  int64_t cols;             // hash columns per layer
  int64_t dim;              // head_dim (multiple of 32)
  int64_t rank;             // 0..ranks
  int64_t ranks;            // 2..=16
  int64_t tile_tokens;      // tokens per chunk (e.g. 512)
  int64_t grid_ctas;        // resident CTAs (1..=64, <= device SMs)
  char error[512];
} hlse_engram_sym_exchange_call;

static_assert(sizeof(hlse_engram_sym_exchange_call) == 768,
              "hlse_engram_sym_exchange_call size must match engram_sym_exchange_build.py");
static_assert(offsetof(hlse_engram_sym_exchange_call, error) == 256,
              "hlse_engram_sym_exchange_call::error offset must match metadata.json");

namespace {

static constexpr int kMaxEngramLayers = 4;
static constexpr int kMaxRanks = 16;
static constexpr int kMaxGridCtas = 256;
static constexpr int kThreads = 1024;
static constexpr int kWarpsPerCta = kThreads / 32;
static constexpr int kTileHashes = kThreads;
static constexpr int64_t kHeaderBytes = 64;
static constexpr int64_t kLocalStateBytes = 256;
static constexpr uint64_t kPollTimeoutNs = 10000000000ULL;  // 10 s fail-stop deadline

struct alignas(64) SlotHeader {
  uint64_t hash_tag;
  uint64_t done_tag;
  uint64_t live_tokens;
  uint64_t chunk_tokens;
  uint64_t pad[4];
};
static_assert(sizeof(SlotHeader) == kHeaderBytes, "SlotHeader must be 64 bytes");

struct alignas(64) LocalState {
  uint64_t epoch;
  uint64_t pad0[7];
  uint64_t bar_arrived;
  uint64_t bar_gen;
  uint64_t bar_arrived_2;
  uint64_t bar_gen_2;
  uint64_t bar_base;
  uint64_t pad1[3];
};
static_assert(sizeof(LocalState) <= kLocalStateBytes, "LocalState must fit in 256 bytes");

__host__ __device__ __forceinline__ int64_t align_up_64(int64_t n) {
  return (n + 63) & ~int64_t{63};
}

__host__ __device__ __forceinline__ void slot_layout(
    int64_t tile_tokens,
    int64_t num_layers,
    int64_t cols,
    int64_t dim,
    int64_t& hash_bytes,
    int64_t& out_bytes,
    int64_t& slot_bytes) {
  hash_bytes = align_up_64(tile_tokens * num_layers * cols * static_cast<int64_t>(sizeof(int32_t)));
  out_bytes = align_up_64(
      num_layers * tile_tokens * cols * dim * static_cast<int64_t>(sizeof(__nv_bfloat16)));
  slot_bytes = kHeaderBytes + hash_bytes + out_bytes;
}

template <typename T>
__device__ __forceinline__ T* launder_after_wait(T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int32_t ld_global_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t ld_relaxed_sys_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ uint2 ld_relaxed_sys_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_relaxed_sys_u2(void* ptr, uint2 v) {
  asm volatile("st.relaxed.sys.global.v2.u32 [%0], {%1, %2};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint8_t ld_relaxed_sys_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ void st_relaxed_sys_u8(void* ptr, uint8_t v) {
  const uint32_t v32 = static_cast<uint32_t>(v);
  asm volatile("st.relaxed.sys.global.u8 [%0], %1;" : : "l"(ptr), "r"(v32) : "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ uint4 dequant8_fp8_to_bf16_u4(uint2 packed8, uint8_t sc_byte) {
  const float scale = __uint_as_float(static_cast<uint32_t>(sc_byte) << 23);
  const float2 f0 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed8.x & 0xFFFFu));
  const float2 f1 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed8.x >> 16));
  const float2 f2 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed8.y & 0xFFFFu));
  const float2 f3 = e4m3x2_to_f32x2(static_cast<uint16_t>(packed8.y >> 16));
  __nv_bfloat162 out4[4] = {
      __floats2bfloat162_rn(f0.x * scale, f0.y * scale),
      __floats2bfloat162_rn(f1.x * scale, f1.y * scale),
      __floats2bfloat162_rn(f2.x * scale, f2.y * scale),
      __floats2bfloat162_rn(f3.x * scale, f3.y * scale),
  };
  return *reinterpret_cast<const uint4*>(out4);
}

// Monotonic lock-free intra-GPU CTA barrier over `grid_ctas` resident CTAs (safe across live
// `effect=generation` hot-updates even if `grid_ctas` changes between generations).
__device__ __forceinline__ void cta_barrier(
    uint64_t* bar_arrived,
    uint64_t* bar_gen,
    int64_t grid_ctas,
    uint64_t bar_base,
    uint64_t& bar_steps,
    uint64_t& local_gen) {
  __syncthreads();
  const uint64_t next_steps = bar_steps + 1ull;
  const uint64_t next_gen = local_gen + 1ull;
  if (threadIdx.x == 0) {
    __threadfence();
    const uint64_t target = bar_base + next_steps * static_cast<uint64_t>(grid_ctas);
    const uint64_t arrived =
        static_cast<uint64_t>(
            atomicAdd(reinterpret_cast<unsigned long long*>(bar_arrived), 1ull)) +
        1ull;
    if (arrived == target) {
      st_release_gpu_u64(bar_gen, next_gen);
    } else {
      while (ld_acquire_gpu_u64(bar_gen) < next_gen) {
        // Wait for all resident CTAs on this GPU.
      }
    }
  }
  bar_steps = next_steps;
  local_gen = next_gen;
  __syncthreads();
}

__global__ void __launch_bounds__(kThreads, 1) engram_sym_exchange_sm100(
    const int32_t* __restrict__ hashes_ptr,
    const uint32_t* __restrict__ live_ptr,
    const uint8_t* __restrict__ t0,
    const uint8_t* __restrict__ s0,
    int64_t first0,
    int64_t rows0,
    const uint8_t* __restrict__ t1,
    const uint8_t* __restrict__ s1,
    int64_t first1,
    int64_t rows1,
    const uint8_t* __restrict__ t2,
    const uint8_t* __restrict__ s2,
    int64_t first2,
    int64_t rows2,
    const uint8_t* __restrict__ t3,
    const uint8_t* __restrict__ s3,
    int64_t first3,
    int64_t rows3,
    __nv_bfloat16* __restrict__ out_ptr,
    uint8_t* __restrict__ unicast_u8,
    uint8_t* __restrict__ peers_u8,
    LocalState* __restrict__ local_state,
    int64_t region_bytes,
    int64_t tokens,
    int64_t num_layers,
    int64_t cols,
    int64_t dim,
    int64_t rank,
    int64_t ranks,
    int64_t tile_tokens,
    int64_t grid_ctas) {
  // Immutable weights and launch metadata may be loaded before the PDL wait.
  HLSE_PDL_CONSTANT(t0);
  HLSE_PDL_CONSTANT(s0);
  HLSE_PDL_CONSTANT(first0);
  HLSE_PDL_CONSTANT(rows0);
  HLSE_PDL_CONSTANT(t1);
  HLSE_PDL_CONSTANT(s1);
  HLSE_PDL_CONSTANT(first1);
  HLSE_PDL_CONSTANT(rows1);
  HLSE_PDL_CONSTANT(t2);
  HLSE_PDL_CONSTANT(s2);
  HLSE_PDL_CONSTANT(first2);
  HLSE_PDL_CONSTANT(rows2);
  HLSE_PDL_CONSTANT(t3);
  HLSE_PDL_CONSTANT(s3);
  HLSE_PDL_CONSTANT(first3);
  HLSE_PDL_CONSTANT(rows3);
  HLSE_PDL_CONSTANT(region_bytes);
  HLSE_PDL_CONSTANT(tokens);
  HLSE_PDL_CONSTANT(num_layers);
  HLSE_PDL_CONSTANT(cols);
  HLSE_PDL_CONSTANT(dim);
  HLSE_PDL_CONSTANT(rank);
  HLSE_PDL_CONSTANT(ranks);
  HLSE_PDL_CONSTANT(tile_tokens);
  HLSE_PDL_CONSTANT(grid_ctas);

  // Dependency wait: all step-written inputs and symmetric state are touched strictly below.
  asm volatile("griddepcontrol.wait;" : : : "memory");
  hashes_ptr = launder_after_wait(hashes_ptr);
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }
  out_ptr = launder_after_wait(out_ptr);
  unicast_u8 = launder_after_wait(unicast_u8);
  peers_u8 = launder_after_wait(peers_u8);
  local_state = launder_after_wait(local_state);

  int64_t hash_bytes = 0;
  int64_t out_bytes = 0;
  int64_t slot_bytes = 0;
  slot_layout(tile_tokens, num_layers, cols, dim, hash_bytes, out_bytes, slot_bytes);

  const int64_t cta = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t global_tid = cta * kThreads + tid;
  const int64_t total_threads = grid_ctas * kThreads;
  const int warp_in_cta = tid >> 5;
  const int lane = tid & 31;
  const int64_t warp_id = cta * kWarpsPerCta + warp_in_cta;
  const int64_t total_warps = grid_ctas * kWarpsPerCta;

  const int64_t row_elems = cols * dim;
  const int64_t row_u4 = row_elems >> 3;
  const int64_t scale_cols = dim >> 5;

  __shared__ uint64_t s_base_epoch;
  __shared__ uint64_t s_bar_base;
  __shared__ uint64_t s_local_gen;
  __shared__ int64_t s_local_live;
  __shared__ int64_t s_max_live;
  __shared__ int64_t s_peer_chunk_tokens[kMaxRanks];
  __shared__ int64_t s_peer_prefix[kMaxRanks + 1];
  __shared__ uint8_t* s_peer_out_u8[kMaxRanks];
  __shared__ uint8_t* s_peer_sc_u8[kMaxRanks];
  __shared__ int64_t s_total_rows[kMaxEngramLayers];
  __shared__ const uint8_t* s_tables[kMaxEngramLayers];
  __shared__ const uint8_t* s_scales[kMaxEngramLayers];
  __shared__ int64_t s_firsts[kMaxEngramLayers];
  __shared__ int64_t s_row_counts[kMaxEngramLayers];
  __shared__ int32_t s_hit_row[kTileHashes];
  __shared__ uint32_t s_hit_dst[kTileHashes];
  __shared__ uint16_t s_hit_meta[kTileHashes];
  __shared__ int s_n_hits;
  __shared__ int s_has_oob;

  if (tid == 0) {
    s_tables[0] = t0;
    s_tables[1] = t1;
    s_tables[2] = t2;
    s_tables[3] = t3;
    s_scales[0] = s0;
    s_scales[1] = s1;
    s_scales[2] = s2;
    s_scales[3] = s3;
    s_firsts[0] = first0;
    s_firsts[1] = first1;
    s_firsts[2] = first2;
    s_firsts[3] = first3;
    s_row_counts[0] = rows0;
    s_row_counts[1] = rows1;
    s_row_counts[2] = rows2;
    s_row_counts[3] = rows3;
    s_base_epoch = ld_acquire_gpu_u64(&local_state->epoch);
    s_bar_base = ld_acquire_gpu_u64(&local_state->bar_base);
    s_local_gen = ld_acquire_gpu_u64(&local_state->bar_gen_2);
    int64_t lv = tokens;
    if (live_ptr != nullptr) {
      const int64_t raw_live = static_cast<int64_t>(ld_global_u32(live_ptr));
      if (raw_live < lv) {
        lv = raw_live;
      }
      if (lv < 0) {
        lv = 0;
      }
    }
    s_local_live = lv;
    s_max_live = 0;
  }
  __syncthreads();

  const uint64_t base_epoch = s_base_epoch;
  const uint64_t bar_base = s_bar_base;
  uint64_t bar_steps = 0ull;
  uint64_t local_gen = s_local_gen;
  const int64_t local_live = s_local_live;

  // Zero trailing padding rows `[local_live, tokens)` in `out_ptr` once up front.
  const int64_t pad_tokens = tokens - local_live;
  if (pad_tokens > 0) {
    const int64_t pad_u4_per_layer = pad_tokens * row_u4;
    const int64_t pad_u4_total = num_layers * pad_u4_per_layer;
    for (int64_t i = global_tid; i < pad_u4_total; i += total_threads) {
      const int64_t l = i / pad_u4_per_layer;
      const int64_t rem = i - l * pad_u4_per_layer;
      const int64_t t_off = rem / row_u4;
      const int64_t u4_idx = rem - t_off * row_u4;
      reinterpret_cast<uint4*>(out_ptr + (l * tokens + local_live + t_off) * row_elems)[u4_idx] =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }

  int64_t chunks_run = 0;
  for (int64_t chunk_idx = 0;; ++chunk_idx) {
    const uint64_t tag = base_epoch + static_cast<uint64_t>(chunk_idx) + 1ull;
    const int64_t slot = static_cast<int64_t>((tag - 1ull) & 1ull);
    const int64_t slot_offset = slot * slot_bytes;
    const int64_t chunk_start = chunk_idx * tile_tokens;

    int64_t my_chunk_tokens = local_live - chunk_start;
    if (my_chunk_tokens < 0) {
      my_chunk_tokens = 0;
    } else if (my_chunk_tokens > tile_tokens) {
      my_chunk_tokens = tile_tokens;
    }

    uint8_t* my_slot_base = unicast_u8 + slot_offset;
    SlotHeader* my_hdr = reinterpret_cast<SlotHeader*>(my_slot_base);
    int32_t* my_hashes = reinterpret_cast<int32_t*>(my_slot_base + kHeaderBytes);
    __nv_bfloat16* my_out =
        reinterpret_cast<__nv_bfloat16*>(my_slot_base + kHeaderBytes + hash_bytes);

    // Phase A: Stage this rank's chunk hashes only (no 7.1 MB `my_out` zeroing: rank 0 zeroes
    // rare out-of-range hashes directly in Phase B using `total_rows` published by rank `ranks-1`).
    const int64_t hash_elems = my_chunk_tokens * num_layers * cols;
    const int32_t* src_hashes = hashes_ptr + chunk_start * num_layers * cols;
    for (int64_t i = global_tid; i < hash_elems; i += total_threads) {
      my_hashes[i] = ld_global_i32(src_hashes + i);
    }
    if (cta == 0 && tid == 0) {
      my_hdr->live_tokens = static_cast<uint64_t>(local_live);
      my_hdr->chunk_tokens = static_cast<uint64_t>(my_chunk_tokens);
      if (rank == ranks - 1 && chunk_idx == 0) {
        my_hdr->pad[0] = static_cast<uint64_t>(first0 + rows0);
        my_hdr->pad[1] = static_cast<uint64_t>(first1 + rows1);
        my_hdr->pad[2] = static_cast<uint64_t>(first2 + rows2);
        my_hdr->pad[3] = static_cast<uint64_t>(first3 + rows3);
      }
    }

    __syncthreads();
    __threadfence_system();
    cta_barrier(
        &local_state->bar_arrived_2,
        &local_state->bar_gen_2,
        grid_ctas,
        bar_base,
        bar_steps,
        local_gen);

    if (cta == 0 && tid == 0) {
      st_release_sys_u64(&my_hdr->hash_tag, tag);
    }

    // Every CTA acquires peer `hash_tag` at system scope, establishing a happens-before edge for
    // reading every peer's hashes and writing into every peer's output slot.
    if (tid == 0) {
      const uint64_t deadline = read_globaltimer() + kPollTimeoutNs;
      int64_t max_live_seen = 0;
      int64_t prefix = 0;
      for (int64_t p = 0; p < ranks; ++p) {
        const SlotHeader* ph =
            reinterpret_cast<const SlotHeader*>(peers_u8 + p * region_bytes + slot_offset);
        while (ld_acquire_sys_u64(&ph->hash_tag) < tag) {
          if (read_globaltimer() > deadline) {
            asm volatile("trap;");
          }
        }
        const int64_t pct = static_cast<int64_t>(ld_relaxed_sys_u64(&ph->chunk_tokens));
        s_peer_chunk_tokens[p] = pct;
        s_peer_prefix[p] = prefix;
        uint8_t* p_out = peers_u8 + p * region_bytes + slot_offset + kHeaderBytes + hash_bytes;
        s_peer_out_u8[p] = p_out;
        s_peer_sc_u8[p] = p_out + num_layers * pct * cols * dim;
        prefix += pct;
        if (chunk_idx == 0) {
          const int64_t pl = static_cast<int64_t>(ld_relaxed_sys_u64(&ph->live_tokens));
          if (pl > max_live_seen) {
            max_live_seen = pl;
          }
          if (p == ranks - 1) {
            for (int l = 0; l < kMaxEngramLayers; ++l) {
              s_total_rows[l] = static_cast<int64_t>(ld_relaxed_sys_u64(&ph->pad[l]));
            }
          }
        }
      }
      s_peer_prefix[ranks] = prefix;
      if (chunk_idx == 0) {
        s_max_live = max_live_seen;
      }
    }
    __syncthreads();

    // Phase B: CTA-balanced hash scan + simultaneous Cycle-0 host-RAM L2 prefetch + half-bandwidth
    // FP8+E8M0 NVSwitch wire transport across all `grid_ctas * 32` resident warps.
    //
    // Each CTA scans its contiguous hash slice in `<= 1024`-hash tiles (1 coalesced 128B/warp
    // NVSwitch read per thread), issues `prefetch.global.L2` for every owned row in the CTA before
    // `__syncthreads()`, then distributes the resulting hits evenly across all 32 warps (eliminating
    // per-warp binomial straggler tails) while writing compact `dim` B FP8 + `dim/32` B E8M0
    // directly into the peer's existing `my_out` slot (-48.4% NVSwitch write traffic, 0 ULP).
    const int64_t total_chunk_tokens = s_peer_prefix[ranks];
    if (total_chunk_tokens > 0) {
      const int64_t row_lc = num_layers * cols;
      const int64_t total_hashes = total_chunk_tokens * row_lc;
      const int64_t hashes_per_cta = (total_hashes + grid_ctas - 1) / grid_ctas;
      const int64_t cta_start = cta * hashes_per_cta;
      const int64_t cta_end_raw = cta_start + hashes_per_cta;
      const int64_t cta_end = (cta_end_raw < total_hashes) ? cta_end_raw : total_hashes;

      for (int64_t tile_start = cta_start; tile_start < cta_end; tile_start += kTileHashes) {
        if (tid == 0) {
          s_n_hits = 0;
          s_has_oob = 0;
        }
        __syncthreads();

        const int64_t gh = tile_start + tid;
        if (gh < cta_end) {
          const int64_t gtok = gh / row_lc;
          const int64_t rem = gh - gtok * row_lc;
          const int64_t layer = rem / cols;
          const int64_t col = rem - layer * cols;

          int64_t peer = 0;
          while (peer + 1 < ranks && gtok >= s_peer_prefix[peer + 1]) {
            ++peer;
          }
          const int64_t t = gtok - s_peer_prefix[peer];
          const int64_t n_p = s_peer_chunk_tokens[peer];

          const uint8_t* peer_slot_base = peers_u8 + peer * region_bytes + slot_offset;
          const int32_t* peer_hashes =
              reinterpret_cast<const int32_t*>(peer_slot_base + kHeaderBytes);
          const int32_t h_i32 =
              ld_relaxed_sys_i32(peer_hashes + (t * num_layers + layer) * cols + col);

          const int64_t local_row = static_cast<int64_t>(h_i32) - s_firsts[layer];
          if (local_row >= 0 && local_row < s_row_counts[layer]) {
            const int slot_idx = atomicAdd(&s_n_hits, 1);
            s_hit_row[slot_idx] = static_cast<int32_t>(local_row);
            s_hit_dst[slot_idx] = static_cast<uint32_t>((layer * n_p + t) * cols + col);
            s_hit_meta[slot_idx] = static_cast<uint16_t>((layer << 8) | peer);

            const uint8_t* t_pf = s_tables[layer] + local_row * dim;
            const uint8_t* s_pf = s_scales[layer] + local_row * scale_cols;
            prefetch_l2(t_pf);
            if (dim > 128) {
              prefetch_l2(t_pf + 128);
            }
            prefetch_l2(s_pf);
          } else if (
              rank == 0 && (h_i32 < 0 || static_cast<int64_t>(h_i32) >= s_total_rows[layer])) {
            const int slot_idx = atomicAdd(&s_n_hits, 1);
            s_hit_row[slot_idx] = -1;
            s_hit_dst[slot_idx] = static_cast<uint32_t>((layer * n_p + t) * cols + col);
            s_hit_meta[slot_idx] = static_cast<uint16_t>((layer << 8) | peer);
            s_has_oob = 1;
          }
        }
        __syncthreads();

        const int n_hits = s_n_hits;
        if (n_hits > 0) {
          if (dim == 256 && s_has_oob == 0) {
            if (warp_in_cta < n_hits) {
              int k = warp_in_cta;
              int64_t cur_row = static_cast<int64_t>(s_hit_row[k]);
              int64_t cur_dst = static_cast<int64_t>(s_hit_dst[k]);
              uint16_t cur_meta = s_hit_meta[k];
              int cur_layer = static_cast<int>(cur_meta >> 8);
              int cur_peer = static_cast<int>(cur_meta & 0xFFu);

              uint2 cur_p8 = __ldg(reinterpret_cast<const uint2*>(
                  s_tables[cur_layer] + cur_row * 256 + static_cast<int64_t>(lane) * 8));
              uint8_t cur_sc =
                  (lane < 8) ? __ldg(s_scales[cur_layer] + cur_row * 8 + lane) : uint8_t{0};

              for (int next_k = k + kWarpsPerCta; next_k < n_hits; next_k += kWarpsPerCta) {
                const int64_t next_row = static_cast<int64_t>(s_hit_row[next_k]);
                const int64_t next_dst = static_cast<int64_t>(s_hit_dst[next_k]);
                const uint16_t next_meta = s_hit_meta[next_k];
                const int next_layer = static_cast<int>(next_meta >> 8);
                const int next_peer = static_cast<int>(next_meta & 0xFFu);

                const uint2 next_p8 = __ldg(reinterpret_cast<const uint2*>(
                    s_tables[next_layer] + next_row * 256 + static_cast<int64_t>(lane) * 8));
                const uint8_t next_sc =
                    (lane < 8) ? __ldg(s_scales[next_layer] + next_row * 8 + lane) : uint8_t{0};

                st_relaxed_sys_u2(
                    s_peer_out_u8[cur_peer] + cur_dst * 256 + static_cast<int64_t>(lane) * 8,
                    cur_p8);
                if (lane < 8) {
                  st_relaxed_sys_u8(s_peer_sc_u8[cur_peer] + cur_dst * 8 + lane, cur_sc);
                }

                cur_dst = next_dst;
                cur_peer = next_peer;
                cur_p8 = next_p8;
                cur_sc = next_sc;
              }

              st_relaxed_sys_u2(
                  s_peer_out_u8[cur_peer] + cur_dst * 256 + static_cast<int64_t>(lane) * 8,
                  cur_p8);
              if (lane < 8) {
                st_relaxed_sys_u8(s_peer_sc_u8[cur_peer] + cur_dst * 8 + lane, cur_sc);
              }
            }
          } else {
            for (int k = warp_in_cta; k < n_hits; k += kWarpsPerCta) {
              const int64_t hit_row = static_cast<int64_t>(s_hit_row[k]);
              const int64_t hit_dst = static_cast<int64_t>(s_hit_dst[k]);
              const uint16_t meta = s_hit_meta[k];
              const int layer = static_cast<int>(meta >> 8);
              const int peer = static_cast<int>(meta & 0xFFu);

              uint8_t* dst_fp8 = s_peer_out_u8[peer] + hit_dst * dim;
              uint8_t* dst_sc = s_peer_sc_u8[peer] + hit_dst * scale_cols;

              if (hit_row >= 0) {
                const uint8_t* t_row = s_tables[layer] + hit_row * dim;
                const uint8_t* s_row = s_scales[layer] + hit_row * scale_cols;
                for (int64_t d = static_cast<int64_t>(lane) * 8; d < dim; d += 256) {
                  const uint2 packed8 = __ldg(reinterpret_cast<const uint2*>(t_row + d));
                  st_relaxed_sys_u2(dst_fp8 + d, packed8);
                }
                for (int64_t sc_i = lane; sc_i < scale_cols; sc_i += 32) {
                  st_relaxed_sys_u8(dst_sc + sc_i, __ldg(s_row + sc_i));
                }
              } else {
                for (int64_t d = static_cast<int64_t>(lane) * 8; d < dim; d += 256) {
                  st_relaxed_sys_u2(dst_fp8 + d, make_uint2(0u, 0u));
                }
                for (int64_t sc_i = lane; sc_i < scale_cols; sc_i += 32) {
                  st_relaxed_sys_u8(dst_sc + sc_i, uint8_t{0});
                }
              }
            }
          }
        }
        __syncthreads();
      }
    }

    __syncthreads();
    __threadfence_system();
    cta_barrier(
        &local_state->bar_arrived_2,
        &local_state->bar_gen_2,
        grid_ctas,
        bar_base,
        bar_steps,
        local_gen);

    if (cta == 0 && tid == 0) {
      st_release_sys_u64(&my_hdr->done_tag, tag);
    }

    if (tid == 0) {
      const uint64_t deadline = read_globaltimer() + kPollTimeoutNs;
      for (int64_t p = 0; p < ranks; ++p) {
        const SlotHeader* ph =
            reinterpret_cast<const SlotHeader*>(peers_u8 + p * region_bytes + slot_offset);
        while (ld_acquire_sys_u64(&ph->done_tag) < tag) {
          if (read_globaltimer() > deadline) {
            asm volatile("trap;");
          }
        }
      }
    }
    __syncthreads();

    // Phase C: Dequantize this rank's completed FP8+E8M0 chunk from local HBM into BF16 `out_ptr`
    // (`[num_layers * tokens, cols * dim]`, 0 ULP bit-exact).
    if (my_chunk_tokens > 0) {
      const uint8_t* my_fp8 = reinterpret_cast<const uint8_t*>(my_out);
      const int64_t my_rows_per_layer = my_chunk_tokens * cols;
      const int64_t total_my_rows = num_layers * my_rows_per_layer;
      const uint8_t* my_sc = my_fp8 + total_my_rows * dim;

      if (dim == 256) {
        for (int64_t r = warp_id; r < total_my_rows; r += total_warps) {
          const int64_t l = r / my_rows_per_layer;
          const int64_t rem = r - l * my_rows_per_layer;
          const int64_t t = rem / cols;
          const int64_t col = rem - t * cols;
          const uint2 p8 =
              ld_relaxed_sys_u2(my_fp8 + r * 256 + static_cast<int64_t>(lane) * 8);
          const uint8_t sc = ld_relaxed_sys_u8(my_sc + r * 8 + (lane >> 2));
          __nv_bfloat16* dst =
              out_ptr + ((l * tokens + chunk_start + t) * cols + col) * 256;
          reinterpret_cast<uint4*>(dst)[lane] = dequant8_fp8_to_bf16_u4(p8, sc);
        }
      } else {
        for (int64_t r = warp_id; r < total_my_rows; r += total_warps) {
          const int64_t l = r / my_rows_per_layer;
          const int64_t rem = r - l * my_rows_per_layer;
          const int64_t t = rem / cols;
          const int64_t col = rem - t * cols;
          const uint8_t* src_fp8 = my_fp8 + r * dim;
          const uint8_t* src_sc = my_sc + r * scale_cols;
          __nv_bfloat16* dst =
              out_ptr + ((l * tokens + chunk_start + t) * cols + col) * dim;
          for (int64_t d = static_cast<int64_t>(lane) * 8; d < dim; d += 256) {
            const uint2 p8 = ld_relaxed_sys_u2(src_fp8 + d);
            const uint8_t sc = ld_relaxed_sys_u8(src_sc + (d >> 5));
            reinterpret_cast<uint4*>(dst + d)[0] = dequant8_fp8_to_bf16_u4(p8, sc);
          }
        }
      }
    }

    chunks_run = chunk_idx + 1;
    if (chunk_start + tile_tokens >= s_max_live) {
      break;
    }
    cta_barrier(
        &local_state->bar_arrived_2,
        &local_state->bar_gen_2,
        grid_ctas,
        bar_base,
        bar_steps,
        local_gen);
  }

  cta_barrier(
      &local_state->bar_arrived_2,
      &local_state->bar_gen_2,
      grid_ctas,
      bar_base,
      bar_steps,
      local_gen);
  if (cta == 0 && tid == 0) {
    st_release_gpu_u64(
        &local_state->bar_base, bar_base + bar_steps * static_cast<uint64_t>(grid_ctas));
    st_release_gpu_u64(&local_state->epoch, base_epoch + static_cast<uint64_t>(chunks_run));
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail(hlse_engram_sym_exchange_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

int32_t validate(hlse_engram_sym_exchange_call* call) {
  call->error[0] = '\0';
  if (call->tokens < 0) {
    return fail(call, "engram_sym_exchange: negative tokens");
  }
  if (call->tokens == 0) {
    return 0;
  }
  if (call->num_layers <= 0 || call->num_layers > kMaxEngramLayers || call->cols <= 0 ||
      call->dim <= 0 || (call->dim & 31) != 0) {
    return fail(call, "engram_sym_exchange: invalid num_layers, cols, or dim");
  }
  if (call->ranks < 2 || call->ranks > kMaxRanks || call->rank < 0 || call->rank >= call->ranks) {
    return fail(call, "engram_sym_exchange: invalid rank or ranks");
  }
  if (call->tile_tokens <= 0 || call->grid_ctas <= 0 || call->grid_ctas > kMaxGridCtas) {
    return fail(call, "engram_sym_exchange: invalid tile_tokens or grid_ctas");
  }
  if (call->hashes_ptr == nullptr || call->out_ptr == nullptr || call->unicast_ptr == nullptr ||
      call->peers_ptr == nullptr || call->local_ptr == nullptr) {
    return fail(call, "engram_sym_exchange: null required pointer");
  }
  if (call->local_bytes < kLocalStateBytes) {
    return fail(call, "engram_sym_exchange: local_bytes too small");
  }
  int64_t hash_bytes = 0;
  int64_t out_bytes = 0;
  int64_t slot_bytes = 0;
  slot_layout(
      call->tile_tokens, call->num_layers, call->cols, call->dim, hash_bytes, out_bytes, slot_bytes);
  if (call->region_bytes < 2 * slot_bytes) {
    return fail(call, "engram_sym_exchange: region_bytes smaller than double-buffered slots");
  }
  if (((reinterpret_cast<uintptr_t>(call->out_ptr) |
        reinterpret_cast<uintptr_t>(call->unicast_ptr) |
        reinterpret_cast<uintptr_t>(call->peers_ptr) |
        reinterpret_cast<uintptr_t>(call->local_ptr)) &
       15u) != 0u) {
    return fail(call, "engram_sym_exchange: 16B alignment violation");
  }
  const void* tables[kMaxEngramLayers] = {
      call->table0_ptr, call->table1_ptr, call->table2_ptr, call->table3_ptr};
  const void* scales[kMaxEngramLayers] = {
      call->scale0_ptr, call->scale1_ptr, call->scale2_ptr, call->scale3_ptr};
  const int64_t rows[kMaxEngramLayers] = {call->rows0, call->rows1, call->rows2, call->rows3};
  for (int64_t l = 0; l < call->num_layers; ++l) {
    if (tables[l] == nullptr || scales[l] == nullptr || rows[l] < 0) {
      return fail(call, "engram_sym_exchange: missing layer table/scale or negative rows");
    }
    if ((reinterpret_cast<uintptr_t>(tables[l]) & 7u) != 0u) {
      return fail(call, "engram_sym_exchange: table pointer must be 8B aligned");
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_engram_sym_exchange_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  if (validate(call) != 0) {
    return 1;
  }
  if (call->tokens == 0) {
    return 0;
  }
  cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(call->grid_ctas), 1, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  cudaError_t err = cudaLaunchKernelEx(
      &config,
      engram_sym_exchange_sm100,
      static_cast<const int32_t*>(call->hashes_ptr),
      static_cast<const uint32_t*>(call->live_ptr),
      static_cast<const uint8_t*>(call->table0_ptr),
      static_cast<const uint8_t*>(call->scale0_ptr),
      call->first0,
      call->rows0,
      static_cast<const uint8_t*>(call->table1_ptr),
      static_cast<const uint8_t*>(call->scale1_ptr),
      call->first1,
      call->rows1,
      static_cast<const uint8_t*>(call->table2_ptr),
      static_cast<const uint8_t*>(call->scale2_ptr),
      call->first2,
      call->rows2,
      static_cast<const uint8_t*>(call->table3_ptr),
      static_cast<const uint8_t*>(call->scale3_ptr),
      call->first3,
      call->rows3,
      static_cast<__nv_bfloat16*>(call->out_ptr),
      static_cast<uint8_t*>(call->unicast_ptr),
      static_cast<uint8_t*>(call->peers_ptr),
      static_cast<LocalState*>(call->local_ptr),
      call->region_bytes,
      call->tokens,
      call->num_layers,
      call->cols,
      call->dim,
      call->rank,
      call->ranks,
      call->tile_tokens,
      call->grid_ctas);
  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t hlse_plan(
    const hlse_engram_sym_exchange_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_engram_sym_exchange_call*>(call);
  return validate(reported);
}
