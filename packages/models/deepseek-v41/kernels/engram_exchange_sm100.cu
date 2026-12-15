// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a zero-SMEM, full-PDL native CUDA helpers (`cuda.native`) for cross-rank Engram
// lookup over `Axis::Experts` using `collective::dispatch` / `collective::combine` (`DEP`, where
// `mesh.tensor.parts == 1` and `mesh.experts.parts > 1`).
//
// Why this exists: DeepSeek-V4.1's Engram tables total ~188.8 GiB (> 186 GiB per GB200 GPU), so
// under `DEP4` each rank holds `1/4` of each table (`~47.2 GiB/GPU`) along `mesh.experts`.
// Reusing the engine's `Axis::Experts` `ExpertExchange` transport (`alltoall` or `deepep`) gives
// native multi-rank / multi-node NVLink exchange with zero extra symmetric memory, full CUDA-Graph
// replayability, `live=0` (`expert_join`) participation, and unequal per-rank batch support:
// - `op = 0` (`pack_engram_hashes_sm100`): packs one Engram layer's `col_count` `i32` hashes into
//   the leading `col_count * 4` bytes of `send_buf [tokens, hidden]` BF16, builds `ids [tokens, top]`
//   covering `[rank_start, rank_end)` (with distinct valid expert slots) and unit `weights`.
// - `op = 1` (`lookup_dispatched_engram_sm100`): unpacks hashes from `dispatched.hidden` on every
//   live non-vacated received row, dequantizes entries owned by `[first, first + rows)` with exact
//   0-ULP parity to `engram_lookup_sm100`, and writes `0.0` for non-local hashes and padding so
//   `collective::combine` returns the exact unrounded sum to each originating rank.
// - `op = 2` (`extract_engram_rows_sm100`): extracts (or accumulates for multi-round `ranks > top`)
//   the `[tokens, col_count * dim]` slice from `combined [tokens, hidden]` into `out`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_engram_exchange_call {
  const void* hashes_ptr;   // *i32  [tokens, num_layers, cols] (op=0)
  const void* table_ptr;    // *fp8  [rows, dim] (op=1)
  const void* scale_ptr;    // *u8   [rows, dim / 32] (op=1)
  const void* states_ptr;   // *bf16 [received, hidden] (op=1) or [tokens, hidden] (op=2)
  void* ids_ptr;            // *u32  [tokens, top] (write op=0, read op=1)
  void* weights_ptr;        // *f32  [tokens, top] (write op=0)
  const void* live_ptr;     // optional *u32 [1] (op=1)
  void* out_ptr;            // *bf16 [tokens, hidden] (op=0), [received, hidden] (op=1),
                            //       [tokens, cols * dim] (op=2)
  int64_t tokens;           // tokens (op=0,2) or received (op=1)
  int64_t hidden;           // model hidden width
  int64_t top;              // MoE top-k
  int64_t experts;          // total MoE experts
  int64_t ranks;            // Axis::Experts rank count
  int64_t rank_start;       // inclusive target rank start for this round (op=0)
  int64_t rank_end;         // exclusive target rank end for this round (op=0)
  int64_t num_layers;       // total Engram hash layers (op=0)
  int64_t layer_idx;        // active Engram layer index (op=0)
  int64_t col_start;        // starting hash column of this strip
  int64_t col_count;        // hash columns in this strip
  int64_t cols;             // total hash columns per layer
  int64_t dim;              // Engram head_dim
  int64_t first;            // shard start row (op=1)
  int64_t rows;             // shard row count (op=1)
  int64_t accumulate;       // 0=store, 1=add into out (op=2)
  int64_t op;               // 0=pack, 1=lookup_dispatched, 2=extract
  char error[512];
} hlse_engram_exchange_call;

static_assert(sizeof(hlse_engram_exchange_call) == 712,
              "hlse_engram_exchange_call size must match engram_exchange_build.py");
static_assert(offsetof(hlse_engram_exchange_call, error) == 200,
              "hlse_engram_exchange_call::error offset must match metadata.json");

namespace {

template <typename T>
__device__ __forceinline__ T* launder_after_wait(T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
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

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__global__ void __launch_bounds__(128) pack_engram_hashes_sm100(
    const int32_t* __restrict__ hashes_ptr,
    __nv_bfloat16* __restrict__ send_ptr,
    uint32_t* __restrict__ ids_ptr,
    float* __restrict__ weights_ptr,
    int64_t tokens,
    int64_t hidden,
    int64_t top,
    int64_t experts,
    int64_t ranks,
    int64_t rank_start,
    int64_t rank_end,
    int64_t num_layers,
    int64_t layer_idx,
    int64_t col_start,
    int64_t col_count,
    int64_t cols) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  hashes_ptr = launder_after_wait(hashes_ptr);

  const int64_t per_rank = experts / ranks;
  const int64_t round_ranks = rank_end - rank_start;
  const int tid = static_cast<int>(threadIdx.x);
  for (int64_t tok = static_cast<int64_t>(blockIdx.x); tok < tokens;
       tok += static_cast<int64_t>(gridDim.x)) {
    const int32_t* src_row = hashes_ptr + (tok * num_layers + layer_idx) * cols + col_start;
    int32_t* dst_row = reinterpret_cast<int32_t*>(send_ptr + tok * hidden);
    for (int64_t c = tid; c < col_count; c += 128) {
      dst_row[c] = ld_global_i32(src_row + c);
    }
    if (tid < top) {
      uint32_t eid;
      if (tid < round_ranks) {
        eid = static_cast<uint32_t>((rank_start + tid) * per_rank);
      } else {
        eid = static_cast<uint32_t>(rank_start * per_rank + (tid - round_ranks + 1));
      }
      ids_ptr[tok * top + tid] = eid;
      weights_ptr[tok * top + tid] = 1.0f;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(128) lookup_dispatched_engram_sm100(
    const __nv_bfloat16* __restrict__ states_ptr,
    const uint32_t* __restrict__ ids_ptr,
    const uint32_t* __restrict__ live_ptr,
    const uint8_t* __restrict__ table_ptr,
    const uint8_t* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ sums_ptr,
    int64_t received,
    int64_t hidden,
    int64_t top,
    int64_t experts,
    int64_t col_count,
    int64_t dim,
    int64_t first,
    int64_t rows) {
  HLSE_PDL_CONSTANT(table_ptr);
  HLSE_PDL_CONSTANT(scale_ptr);
  HLSE_PDL_CONSTANT(dim);
  HLSE_PDL_CONSTANT(first);
  HLSE_PDL_CONSTANT(rows);
  asm volatile("griddepcontrol.wait;" : : : "memory");
  states_ptr = launder_after_wait(states_ptr);
  ids_ptr = launder_after_wait(ids_ptr);
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  int64_t effective = received;
  if (live_ptr != nullptr) {
    const int64_t live = static_cast<int64_t>(ld_global_u32(live_ptr));
    if (live < effective) {
      effective = live;
    }
    if (effective < 0) {
      effective = 0;
    }
  }

  const int64_t active_elems = col_count * dim;
  const int64_t scale_cols = dim >> 5;
  const int64_t col_base = (static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x) * 8;
  if (col_base >= hidden) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  for (int64_t row = static_cast<int64_t>(blockIdx.y); row < received;
       row += static_cast<int64_t>(gridDim.y)) {
    __nv_bfloat16* dst = sums_ptr + row * hidden + col_base;
    bool live_row = (row < effective);
    if (live_row) {
      // Under `alltoall` vacated rows have every slot set to `invalid == experts`; under `deepep`
      // every live row has at least one slot `< experts` (this rank's routed slot).
      bool has_valid = false;
      const uint32_t* row_ids = ids_ptr + row * top;
      for (int64_t k = 0; k < top; ++k) {
        if (static_cast<int64_t>(ld_global_u32(row_ids + k)) < experts) {
          has_valid = true;
          break;
        }
      }
      live_row = has_valid;
    }

    if (!live_row || col_base >= active_elems) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }

    // `dim % 32 == 0` and `col_base % 8 == 0`, so all 8 elements share one Engram column and one
    // 32-element MXFP8 scale group.
    const int64_t c = col_base / dim;
    const int64_t d = col_base - c * dim;
    const int32_t* row_hashes = reinterpret_cast<const int32_t*>(states_ptr + row * hidden);
    const int64_t h = static_cast<int64_t>(ld_global_i32(row_hashes + c));
    const int64_t local_row = h - first;
    if (local_row < 0 || local_row >= rows) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }

    const uint2 packed8 = *reinterpret_cast<const uint2*>(table_ptr + local_row * dim + d);
    const uint8_t sc_byte = __ldg(scale_ptr + local_row * scale_cols + (d >> 5));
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
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out4);
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(128) extract_engram_rows_sm100(
    const __nv_bfloat16* __restrict__ combined_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t tokens,
    int64_t hidden,
    int64_t col_start,
    int64_t col_count,
    int64_t cols,
    int64_t dim,
    int64_t accumulate) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  combined_ptr = launder_after_wait(combined_ptr);

  const int64_t width = col_count * dim;
  const int64_t out_stride = cols * dim;
  const int64_t col_base = (static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x) * 8;
  if (col_base >= width) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  for (int64_t tok = static_cast<int64_t>(blockIdx.y); tok < tokens;
       tok += static_cast<int64_t>(gridDim.y)) {
    const uint4 src = ld_global_u4(combined_ptr + tok * hidden + col_base);
    __nv_bfloat16* dst = out_ptr + tok * out_stride + col_start * dim + col_base;
    if (accumulate == 0) {
      *reinterpret_cast<uint4*>(dst) = src;
    } else {
      const uint4 prev = ld_global_u4(dst);
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&src);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&prev);
      __nv_bfloat162 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 sf = __bfloat1622float2(s2[i]);
        const float2 pf = __bfloat1622float2(p2[i]);
        out4[i] = __floats2bfloat162_rn(pf.x + sf.x, pf.y + sf.y);
      }
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out4);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail(hlse_engram_exchange_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...), dim3 grid, int threads, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t validate(hlse_engram_exchange_call* call) {
  call->error[0] = '\0';
  if (call->tokens < 0 || call->op < 0 || call->op > 2) {
    return fail(call, "engram_exchange: invalid tokens or op");
  }
  if (call->tokens == 0) {
    return 0;
  }
  if (call->hidden <= 0 || (call->hidden & 7) != 0) {
    return fail(call, "engram_exchange: hidden must be positive and a multiple of 8");
  }
  if (call->op == 0) {
    if (call->hashes_ptr == nullptr || call->out_ptr == nullptr || call->ids_ptr == nullptr ||
        call->weights_ptr == nullptr) {
      return fail(call, "engram_exchange op=0: null required pointer");
    }
    if (call->top <= 0 || call->experts <= 0 || call->ranks <= 0 ||
        (call->experts % call->ranks) != 0 || call->rank_start < 0 ||
        call->rank_end <= call->rank_start || call->rank_end > call->ranks ||
        (call->rank_end - call->rank_start) > call->top || call->col_count <= 0 ||
        call->col_start < 0 || call->col_start + call->col_count > call->cols ||
        call->col_count * 4 > call->hidden * 2) {
      return fail(call, "engram_exchange op=0: invalid rank or column bounds");
    }
    if ((call->experts / call->ranks) < call->top) {
      return fail(call, "engram_exchange op=0: experts per rank must be >= top");
    }
  } else if (call->op == 1) {
    if (call->states_ptr == nullptr || call->ids_ptr == nullptr || call->table_ptr == nullptr ||
        call->scale_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "engram_exchange op=1: null required pointer");
    }
    if (call->dim <= 0 || (call->dim & 31) != 0 || call->col_count <= 0 ||
        call->col_count * call->dim > call->hidden || call->top <= 0 || call->experts <= 0) {
      return fail(call, "engram_exchange op=1: invalid dim, col_count, or routing bounds");
    }
    if (((reinterpret_cast<uintptr_t>(call->states_ptr) |
          reinterpret_cast<uintptr_t>(call->out_ptr)) &
         15u) != 0u) {
      return fail(call, "engram_exchange op=1: 16B alignment violation");
    }
  } else if (call->op == 2) {
    if (call->states_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "engram_exchange op=2: null required pointer");
    }
    if (call->dim <= 0 || (call->dim & 7) != 0 || call->col_count <= 0 ||
        call->col_start < 0 || call->col_start + call->col_count > call->cols ||
        call->col_count * call->dim > call->hidden) {
      return fail(call, "engram_exchange op=2: invalid strip bounds");
    }
    if (((reinterpret_cast<uintptr_t>(call->states_ptr) |
          reinterpret_cast<uintptr_t>(call->out_ptr)) &
         15u) != 0u) {
      return fail(call, "engram_exchange op=2: 16B alignment violation");
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_engram_exchange_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  if (validate(call) != 0) {
    return 1;
  }
  if (call->tokens == 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  cudaError_t err = cudaSuccess;

  if (call->op == 0) {
    const unsigned blocks =
        static_cast<unsigned>(call->tokens < 65535 ? call->tokens : 65535);
    err = launch_pdl(
        pack_engram_hashes_sm100,
        dim3(blocks, 1, 1),
        128,
        stream,
        static_cast<const int32_t*>(call->hashes_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        static_cast<uint32_t*>(call->ids_ptr),
        static_cast<float*>(call->weights_ptr),
        call->tokens,
        call->hidden,
        call->top,
        call->experts,
        call->ranks,
        call->rank_start,
        call->rank_end,
        call->num_layers,
        call->layer_idx,
        call->col_start,
        call->col_count,
        call->cols);
  } else if (call->op == 1) {
    const int64_t n_u4 = call->hidden >> 3;
    const unsigned bx = static_cast<unsigned>((n_u4 + 127) / 128);
    const unsigned by = static_cast<unsigned>(call->tokens < 65535 ? call->tokens : 65535);
    err = launch_pdl(
        lookup_dispatched_engram_sm100,
        dim3(bx, by, 1),
        128,
        stream,
        static_cast<const __nv_bfloat16*>(call->states_ptr),
        static_cast<const uint32_t*>(call->ids_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        static_cast<const uint8_t*>(call->table_ptr),
        static_cast<const uint8_t*>(call->scale_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->tokens,
        call->hidden,
        call->top,
        call->experts,
        call->col_count,
        call->dim,
        call->first,
        call->rows);
  } else if (call->op == 2) {
    const int64_t width_u4 = (call->col_count * call->dim) >> 3;
    const unsigned bx = static_cast<unsigned>((width_u4 + 127) / 128);
    const unsigned by = static_cast<unsigned>(call->tokens < 65535 ? call->tokens : 65535);
    err = launch_pdl(
        extract_engram_rows_sm100,
        dim3(bx, by, 1),
        128,
        stream,
        static_cast<const __nv_bfloat16*>(call->states_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->tokens,
        call->hidden,
        call->col_start,
        call->col_count,
        call->cols,
        call->dim,
        call->accumulate);
  }

  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t hlse_plan(
    const hlse_engram_exchange_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_engram_exchange_call*>(call);
  return validate(reported);
}
