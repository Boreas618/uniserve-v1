// SPDX-License-Identifier: Apache-2.0
//
// The alltoall kernel of expert_exchange: every rank maps every rank's workspace
// and moves rows with plain stores and loads over NVLink.
//
// Each rank owns one workspace, mapped through the CUDA virtual-memory API with a
// handle every peer imports (a fabric handle on a multi-node NVLink domain, an
// in-process file descriptor otherwise). A dispatch writes each token once into
// the workspace of every rank that holds one of its experts, at
// `source rank * step capacity + slot`. A combine reads each token's partial sum
// back from those ranks and adds them in FP32, rounding once. This is the data
// flow of FlashInfer's `MoeAlltoAll`, with one change: the step's capacity is a
// device word the worker writes before a replay, so one captured graph serves
// every capacity the ranks agree on, and the agreement rounds nothing up.
//
// The ranks of a group run the same sequence of launches, so a phase number they
// all count is the value a rank waits to see in its flags: a flag is written with
// a release store of system scope and read with an acquire load of system scope
// (`cuda::atomic_ref` of libcu++). A rank waits for its peers' flags without a
// bound of its own: a peer that never arrives leaves the launch in flight, and
// the host detects it, as it detects any job that stops progressing: the worker's
// watchdog reports the stalled job after half `worker_config.watchdog_timeout`,
// which fails the rank's group, and the group is replaced
// (`backends/engine/src/worker/watchdog.rs`).
//
// Row safety across launches needs no further flag. A rank starts layer `L + 1`'s
// dispatch only after its layer `L` combine saw every peer's flag, and a peer sets
// that flag only after its experts finished reading the rows it received, so a
// dispatch never overwrites rows a peer is reading. The same argument holds for
// `combined`: a rank writes it for layer `L + 1` only after that layer's dispatch
// saw every peer, and a peer dispatches only after it finished reading layer `L`.

#include <hlse_expert_exchange.h>

#include <cuda.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kMaxRanks = 64;
constexpr int kMaxTop = 32;
constexpr int kThreads = 256;

/// The bytes of one row of `hidden` elements of `dtype`, or -1 for a type that
/// is not an activation.
__host__ __device__ int64_t row_bytes(int64_t dtype, int64_t hidden) {
  switch (dtype) {
    case HLSE_DTYPE_F16:
    case HLSE_DTYPE_BF16:
      return 2 * hidden;
    case HLSE_DTYPE_F32:
      return 4 * hidden;
    default:
      return -1;
  }
}

size_t aligned(size_t bytes, size_t to = 256) { return (bytes + to - 1) / to * to; }

/// Offsets of one rank's workspace, the same on every rank. What peers write comes
/// first; the rest only this rank touches, but one mapping holds all of it.
struct Layout {
  size_t dispatch_flags;  // [ranks] u32: the phase each source's dispatch reached
  size_t combine_flags;   // [ranks] u32: the phase each peer's combined rows reached
  size_t received;        // [ranks] i32: rows each source sent here this step
  size_t states;          // [ranks * capacity, row]
  size_t scales;          // [ranks * capacity, hidden / 32] u8 E8M0 (when hidden % 32 == 0)
  size_t ids;             // [ranks * capacity, top] i32
  size_t weights;         // [ranks * capacity, top] f32
  size_t combined;        // [ranks * capacity, row]
  size_t step;            // i32: the rows per rank this step
  size_t live;            // i32: ranks * step, the leading rows the views hold
  size_t phase;           // u32: the phase the last combine finished
  size_t sent;            // [ranks] i32: rows this rank sent to each peer this step
  size_t done;            // u32: blocks of a launch that finished
  size_t targets;         // [capacity, top] i32: the rank each route's token went to, or -1
  size_t slots;           // [capacity, top] i32: the slot it landed in
  size_t bytes;
};

Layout layout_of(int64_t ranks, int64_t capacity, int64_t row, int64_t scale_row, int64_t top) {
  Layout layout{};
  size_t at = 0;
  auto take = [&at](size_t bytes) {
    const size_t here = at;
    at = aligned(at + bytes);
    return here;
  };
  const size_t rows = static_cast<size_t>(ranks) * capacity;
  layout.dispatch_flags = take(ranks * 4);
  layout.combine_flags = take(ranks * 4);
  layout.received = take(ranks * 4);
  layout.states = take(rows * row);
  layout.scales = scale_row > 0 ? take(rows * static_cast<size_t>(scale_row)) : 0;
  layout.ids = take(rows * top * 4);
  layout.weights = take(rows * top * 4);
  layout.combined = take(rows * row);
  layout.step = take(4);
  layout.live = take(4);
  layout.phase = take(4);
  layout.sent = take(ranks * 4);
  layout.done = take(4);
  layout.targets = take(capacity * top * 4);
  layout.slots = take(capacity * top * 4);
  layout.bytes = at;
  return layout;
}

/// What a launch reads: the workspace addresses of every rank, as this rank maps
/// them, and the extents.
struct Peers {
  char* base[kMaxRanks];
};

/// A created transport.
struct Transport {
  int32_t rank;
  int32_t ranks;
  int32_t capacity;
  int32_t hidden;
  int32_t top;
  int32_t experts;
  int64_t dtype;
  int64_t device;
  int64_t row;
  int32_t multiprocessors;
  bool pdl;
  Layout layout;
  CUdeviceptr base;    // `ranks` windows of `window` bytes, this rank's at `rank * window`
  size_t window;
  bool mapped;
  CUmemAllocationHandleType kind;
  CUmemGenericAllocationHandle own;
  CUmemGenericAllocationHandle imported[kMaxRanks];
};

char* own_base(const Transport& transport) {
  return reinterpret_cast<char*>(transport.base) + transport.rank * transport.window;
}

Peers peers_of(const Transport& transport) {
  Peers peers{};
  for (int rank = 0; rank < transport.ranks; ++rank) {
    peers.base[rank] = reinterpret_cast<char*>(transport.base) + rank * transport.window;
  }
  return peers;
}

/// Writes `message` into an entry's error buffer and returns its status.
int32_t refuse(char* error, const char* message) {
  std::snprintf(error, HLSE_MESSAGE, "%s", message);
  return 1;
}

/// Writes a driver call's failure into an entry's error buffer.
int32_t driver_refusal(char* error, const char* what, CUresult status) {
  const char* name = nullptr;
  cuGetErrorName(status, &name);
  std::snprintf(error, HLSE_MESSAGE, "expert_exchange: %s failed: %s", what,
                name ? name : "unknown");
  return 1;
}

CUmemAllocationProp allocation_prop(int device, CUmemAllocationHandleType kind) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.requestedHandleTypes = kind;
  return prop;
}

/// The bytes of one rank's window over a workspace of `bytes` on `device`: whole recommended
/// multiples of the allocation granularity of the fabric storage the window is created as, which are also the
/// alignment of the addresses the windows are mapped at.
CUresult window_bytes(int64_t device, size_t bytes, size_t* window, size_t* granularity) {
  CUmemAllocationProp prop = allocation_prop(static_cast<int>(device), CU_MEM_HANDLE_TYPE_FABRIC);
  const CUresult status =
      cuMemGetAllocationGranularity(granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (status == CUDA_SUCCESS) {
    *window = aligned(bytes, *granularity);
  }
  return status;
}

/// A shareable handle as it crosses the group, whichever kind it is.
struct Shared {
  unsigned char bytes[64];
};

/// Creates this rank's storage and maps every rank's at the transport's addresses.
///
/// A fabric handle is the NVLink domain's own: it needs no process relationship,
/// so it serves ranks on any host of the domain. Where the driver has no fabric, a
/// file descriptor serves the ranks of one process, which is what a main process
/// is. The ranks must all take the same kind, so each states what it could do.
///
/// The rank's storage is cleared on `stream`, the caller's own, and only that
/// stream is drained. The device's context is shared by every epoch of the
/// process and by the sanitizer, any of which may be capturing a graph on a
/// stream of its own: the driver refuses a synchronization of the whole context
/// while a stream of it captures (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`), and
/// a call on the context's default stream invalidates that capture.
int32_t map_storage(Transport& transport, const HlseGroup* group, CUstream stream, char* error) {
  if (stream == nullptr) {
    return refuse(error, "expert_exchange clears its storage on the caller's stream");
  }
  const int ranks = transport.ranks;
  CUresult status = CUDA_SUCCESS;

  size_t granularity = 0;
  status = window_bytes(transport.device, transport.layout.bytes, &transport.window, &granularity);
  if (status != CUDA_SUCCESS) {
    return driver_refusal(error, "cuMemGetAllocationGranularity", status);
  }
  CUmemAllocationProp prop = allocation_prop(static_cast<int>(transport.device),
                                             CU_MEM_HANDLE_TYPE_FABRIC);

  // Fabric first; a driver or a container without it returns at the allocation.
  CUmemAllocationHandleType kind = CU_MEM_HANDLE_TYPE_FABRIC;
  CUmemGenericAllocationHandle own{};
  status = cuMemCreate(&own, transport.window, &prop, 0);
  Shared mine{};
  if (status == CUDA_SUCCESS) {
    status = cuMemExportToShareableHandle(mine.bytes, own, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    if (status != CUDA_SUCCESS) {
      cuMemRelease(own);
    }
  }
  if (status != CUDA_SUCCESS) {
    kind = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop = allocation_prop(static_cast<int>(transport.device), kind);
    status = cuMemCreate(&own, transport.window, &prop, 0);
    if (status != CUDA_SUCCESS) {
      return driver_refusal(error, "cuMemCreate", status);
    }
    int descriptor = -1;
    status = cuMemExportToShareableHandle(&descriptor, own, kind, 0);
    if (status != CUDA_SUCCESS) {
      cuMemRelease(own);
      return driver_refusal(error, "cuMemExportToShareableHandle", status);
    }
    std::memcpy(mine.bytes, &descriptor, sizeof(descriptor));
  }
  transport.kind = kind;
  transport.own = own;

  // The kind travels with the handle: ranks that disagree cannot import each other.
  struct Record {
    Shared handle;
    int64_t kind;
  };
  Record record{mine, static_cast<int64_t>(kind)};
  auto* records = static_cast<Record*>(std::calloc(ranks, sizeof(Record)));
  if (records == nullptr) {
    return refuse(error, "expert_exchange could not hold its peers' handles");
  }
  if (group->all_gather(group->handle, &record, records, sizeof(Record)) != 0) {
    std::free(records);
    return refuse(error, "expert_exchange could not gather its peers' handles");
  }

  if (transport.base == 0) {
    status = cuMemAddressReserve(&transport.base, transport.window * ranks, granularity, 0, 0);
    if (status != CUDA_SUCCESS) {
      std::free(records);
      return driver_refusal(error, "cuMemAddressReserve", status);
    }
  }
  for (int rank = 0; rank < ranks; ++rank) {
    if (records[rank].kind != static_cast<int64_t>(kind)) {
      std::free(records);
      return refuse(error, "expert_exchange's ranks share no handle kind");
    }
    CUmemGenericAllocationHandle mapped = own;
    if (rank != transport.rank) {
      void* shared = nullptr;
      int descriptor = -1;
      if (kind == CU_MEM_HANDLE_TYPE_FABRIC) {
        shared = records[rank].handle.bytes;
      } else {
        std::memcpy(&descriptor, records[rank].handle.bytes, sizeof(descriptor));
        shared = reinterpret_cast<void*>(static_cast<intptr_t>(descriptor));
      }
      status = cuMemImportFromShareableHandle(&mapped, shared, kind);
      if (status != CUDA_SUCCESS) {
        std::free(records);
        return driver_refusal(error, "cuMemImportFromShareableHandle", status);
      }
      transport.imported[rank] = mapped;
    }
    status = cuMemMap(transport.base + rank * transport.window, transport.window, 0, mapped, 0);
    if (status != CUDA_SUCCESS) {
      std::free(records);
      return driver_refusal(error, "cuMemMap", status);
    }
    transport.mapped = true;
  }
  std::free(records);
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = static_cast<int>(transport.device);
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  status = cuMemSetAccess(transport.base, transport.window * ranks, &access, 1);
  if (status != CUDA_SUCCESS) {
    return driver_refusal(error, "cuMemSetAccess", status);
  }

  // A peer's first flag must land in zeroed storage, so no rank writes before
  // every rank cleared its own.
  status = cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(own_base(transport)), 0,
                           transport.window, stream);
  if (status != CUDA_SUCCESS) {
    return driver_refusal(error, "cuMemsetD8Async", status);
  }
  status = cuStreamSynchronize(stream);
  if (status != CUDA_SUCCESS) {
    return driver_refusal(error, "cuStreamSynchronize", status);
  }
  if (group->barrier(group->handle) != 0) {
    return refuse(error, "expert_exchange's ranks did not meet after clearing their storage");
  }
  return 0;
}

/// Unmaps every rank's storage and gives this rank's back, keeping the addresses.
/// Safe to invoke on a partially mapped transport after a mid-`map_storage` error.
void unmap_storage(Transport& transport) {
  if (transport.mapped) {
    for (int rank = 0; rank < transport.ranks; ++rank) {
      cuMemUnmap(transport.base + rank * transport.window, transport.window);
    }
    transport.mapped = false;
  }
  for (int rank = 0; rank < transport.ranks; ++rank) {
    if (rank != transport.rank && transport.imported[rank] != 0) {
      cuMemRelease(transport.imported[rank]);
      transport.imported[rank] = 0;
    }
  }
  if (transport.own != 0) {
    cuMemRelease(transport.own);
    transport.own = 0;
  }
}

/// A flag as every rank of the group sees it: peers on other devices and nodes
/// read and write it over the fabric, so its ordering is of system scope.
using Flag = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
using DeviceCounter = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" : : : "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#endif
}

/// Coherent 16-byte global load (`ld.global.v4.u32`) for PDL-dependent step data.
/// Using coherent `ld.global` instead of `__ldg` (`ld.global.nc`) satisfies Blackwell's
/// `griddepcontrol.wait` coherency contract for buffers written by the preceding kernel.
__device__ __forceinline__ int4 load_global_int4(const void* ptr) {
  uint32_t x, y, z, w;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
               : "l"(ptr));
  return make_int4(static_cast<int>(x), static_cast<int>(y), static_cast<int>(z),
                   static_cast<int>(w));
}

/// Coherent 1-byte global load (`ld.global.u8`) for unaligned MXFP8 scale-row tails under PDL.
__device__ __forceinline__ uint8_t load_global_u8(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

/// Publishes `phase` in `flag`, after every store this thread made before it.
__device__ __forceinline__ void store_release(uint32_t* flag, uint32_t phase) {
  Flag(*flag).store(phase, cuda::memory_order_release);
}

/// Waits until every rank's flag in `flags` reached `phase`; what a peer stored
/// before it published its phase is visible after the wait.
__device__ __forceinline__ void wait_for_peers(uint32_t* flags, int ranks, uint32_t phase) {
  for (int rank = threadIdx.x; rank < ranks; rank += blockDim.x) {
    const Flag flag(flags[rank]);
    // Phases only grow, and the difference stays correct across a wrap.
    while (static_cast<int32_t>(flag.load(cuda::memory_order_acquire) - phase) < 0) {
    }
  }
}

struct DispatchParams {
  Peers peers;
  Layout layout;
  const char* states;
  const char* scales;
  const int32_t* ids;
  const float* weights;
  const int32_t* live;
  int32_t rank;
  int32_t ranks;
  int32_t tokens;
  int32_t top;
  int32_t experts;
  int64_t row;
  int64_t scale_row;
};

/// Sends every live token once to each rank that holds one of its experts, waits for every
/// peer's dispatch, and vacates unfilled trailing slots in the same launch (eliminating the
/// separate `vacate_kernel` launch and barrier).
///
/// The rank holding expert `id`, or -1 for an id that names no expert.
__device__ __forceinline__ int target_of(int32_t id, int experts, int per_rank) {
  return (id >= 0 && id < experts) ? id / per_rank : -1;
}

__global__ void __launch_bounds__(kThreads) dispatch_kernel(const DispatchParams p) {
  __shared__ int32_t target_slot[kMaxRanks];
  __shared__ char* dst_states[kMaxRanks];
  __shared__ char* dst_scales[kMaxRanks];
  __shared__ int32_t* dst_ids[kMaxRanks];
  __shared__ float* dst_weights[kMaxRanks];
  __shared__ int32_t n_dst;
  __shared__ bool is_last;

  // PDL prologue: compute address bases while predecessor kernel's tail drains.
  char* own = p.peers.base[p.rank];
  auto* sent = reinterpret_cast<int32_t*>(own + p.layout.sent);
  auto* targets = reinterpret_cast<int32_t*>(own + p.layout.targets);
  auto* slots = reinterpret_cast<int32_t*>(own + p.layout.slots);
  const int per_rank = p.experts / p.ranks;

  pdl_wait();

  const int32_t step = *reinterpret_cast<const int32_t*>(own + p.layout.step);
  const uint32_t phase = *reinterpret_cast<const uint32_t*>(own + p.layout.phase) + 1;
  const int32_t tokens = p.live != nullptr ? min(*p.live, p.tokens) : p.tokens;
  bool sent_any = false;

  for (int32_t token = blockIdx.x; token < tokens; token += gridDim.x) {
    sent_any = true;
    for (int rank = threadIdx.x; rank < p.ranks; rank += blockDim.x) {
      target_slot[rank] = -1;
    }
    __syncthreads();
    // One route per thread: the first route of each target claims the target's slot. An id
    // outside the vocabulary names no expert, so its route goes nowhere: a row whose hidden state
    // is no token's (a warm pose's) routes by whatever its router made of it.
    if (threadIdx.x < p.top) {
      const int route = threadIdx.x;
      const int target = target_of(p.ids[static_cast<int64_t>(token) * p.top + route],
                                   p.experts, per_rank);
      bool first = target >= 0;
      for (int earlier = 0; earlier < route; ++earlier) {
        first = first && target_of(p.ids[static_cast<int64_t>(token) * p.top + earlier],
                                   p.experts, per_rank) != target;
      }
      int32_t slot = -1;
      if (first) {
        slot = atomicAdd(sent + target, 1);
        target_slot[target] = slot;
      }
      targets[static_cast<int64_t>(token) * p.top + route] = first ? target : -1;
      slots[static_cast<int64_t>(token) * p.top + route] = slot;
    }
    __syncthreads();

    // Compact active peer destinations into shared memory so each `int4` of `p.states` is read
    // once from local memory and multicast to every destination peer in parallel.
    if (threadIdx.x == 0) {
      int32_t count = 0;
      for (int target = 0; target < p.ranks; ++target) {
        const int32_t slot = target_slot[target];
        if (slot < 0) {
          continue;
        }
        const int64_t at = static_cast<int64_t>(p.rank) * step + slot;
        char* peer = p.peers.base[target];
        dst_states[count] = peer + p.layout.states + at * p.row;
        if (p.scales != nullptr) {
          dst_scales[count] = peer + p.layout.scales + at * p.scale_row;
        }
        dst_ids[count] = reinterpret_cast<int32_t*>(peer + p.layout.ids) + at * p.top;
        dst_weights[count] = reinterpret_cast<float*>(peer + p.layout.weights) + at * p.top;
        ++count;
      }
      n_dst = count;
    }
    __syncthreads();

    const int32_t dst_count = n_dst;
    if (dst_count > 0) {
      if (threadIdx.x < p.top) {
        const int64_t src_route = static_cast<int64_t>(token) * p.top + threadIdx.x;
        const int32_t id_val = p.ids[src_route];
        const float w_val = p.weights[src_route];
        for (int32_t d = 0; d < dst_count; ++d) {
          dst_ids[d][threadIdx.x] = id_val;
          dst_weights[d][threadIdx.x] = w_val;
        }
      }
      const char* src = p.states + static_cast<int64_t>(token) * p.row;
      for (int64_t off = static_cast<int64_t>(threadIdx.x) * 16; off < p.row;
           off += static_cast<int64_t>(blockDim.x) * 16) {
        const int4 v = load_global_int4(src + off);
        for (int32_t d = 0; d < dst_count; ++d) {
          *reinterpret_cast<int4*>(dst_states[d] + off) = v;
        }
      }
      if (p.scales != nullptr) {
        const char* src_scales = p.scales + static_cast<int64_t>(token) * p.scale_row;
        const int64_t vec_bytes = p.scale_row & ~int64_t{15};
        for (int64_t off = static_cast<int64_t>(threadIdx.x) * 16; off < vec_bytes;
             off += static_cast<int64_t>(blockDim.x) * 16) {
          const int4 v = load_global_int4(src_scales + off);
          for (int32_t d = 0; d < dst_count; ++d) {
            *reinterpret_cast<int4*>(dst_scales[d] + off) = v;
          }
        }
        for (int64_t off = vec_bytes + threadIdx.x; off < p.scale_row; off += blockDim.x) {
          const uint8_t s = load_global_u8(src_scales + off);
          for (int32_t d = 0; d < dst_count; ++d) {
            reinterpret_cast<uint8_t*>(dst_scales[d])[off] = s;
          }
        }
      }
    }
    __syncthreads();
  }

  // Every remote peer store of this block reaches its peer before the block counts as finished.
  if (sent_any) {
    __threadfence_system();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    auto* done = reinterpret_cast<uint32_t*>(own + p.layout.done);
    is_last = DeviceCounter(*done).fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
  }
  __syncthreads();
  if (!is_last) {
    return;
  }
  for (int target = threadIdx.x; target < p.ranks; target += blockDim.x) {
    char* peer = p.peers.base[target];
    reinterpret_cast<int32_t*>(peer + p.layout.received)[p.rank] = sent[target];
    // `store_release` at system scope orders `peer->received[p.rank]` and all prior stores
    // visible to this thread before publishing `phase`.
    store_release(reinterpret_cast<uint32_t*>(peer + p.layout.dispatch_flags) + p.rank, phase);
    sent[target] = 0;
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<uint32_t*>(own + p.layout.done) = 0;
  }
  wait_for_peers(reinterpret_cast<uint32_t*>(own + p.layout.dispatch_flags), p.ranks, phase);
  __syncthreads();

  // Fused vacate: mark only unfilled trailing slots `[received[src] .. step)` invalid so no
  // stale route from an earlier step executes, avoiding a separate `vacate_kernel` launch.
  const auto* received = reinterpret_cast<const int32_t*>(own + p.layout.received);
  auto* own_ids = reinterpret_cast<int32_t*>(own + p.layout.ids);
  const int32_t invalid = p.experts;
  for (int src = 0; src < p.ranks; ++src) {
    const int32_t rec = received[src];
    const int64_t vacant_rows = static_cast<int64_t>(step - rec);
    if (vacant_rows <= 0) {
      continue;
    }
    const int64_t base = (static_cast<int64_t>(src) * step + rec) * p.top;
    const int64_t count = vacant_rows * p.top;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
      own_ids[base + i] = invalid;
    }
  }
  pdl_launch_dependents();
}

struct CombineParams {
  Peers peers;
  Layout layout;
  void* out;
  const int32_t* live;
  int32_t rank;
  int32_t ranks;
  int32_t tokens;
  int32_t top;
  int64_t dtype;
  int64_t row;
  int32_t hidden;
  int32_t splits;
};

template <typename T>
__device__ __forceinline__ void accumulate_vec(float2& s0, float2& s1, float2& s2, float2& s3,
                                               const int4& packed);

template <>
__device__ __forceinline__ void accumulate_vec<__nv_bfloat16>(float2& s0, float2& s1, float2& s2,
                                                              float2& s3, const int4& packed) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
  const float2 f0 = __bfloat1622float2(pairs[0]);
  const float2 f1 = __bfloat1622float2(pairs[1]);
  const float2 f2 = __bfloat1622float2(pairs[2]);
  const float2 f3 = __bfloat1622float2(pairs[3]);
  s0.x += f0.x;
  s0.y += f0.y;
  s1.x += f1.x;
  s1.y += f1.y;
  s2.x += f2.x;
  s2.y += f2.y;
  s3.x += f3.x;
  s3.y += f3.y;
}

template <>
__device__ __forceinline__ void accumulate_vec<__half>(float2& s0, float2& s1, float2& s2,
                                                       float2& s3, const int4& packed) {
  const auto* pairs = reinterpret_cast<const __half2*>(&packed);
  const float2 f0 = __half22float2(pairs[0]);
  const float2 f1 = __half22float2(pairs[1]);
  const float2 f2 = __half22float2(pairs[2]);
  const float2 f3 = __half22float2(pairs[3]);
  s0.x += f0.x;
  s0.y += f0.y;
  s1.x += f1.x;
  s1.y += f1.y;
  s2.x += f2.x;
  s2.y += f2.y;
  s3.x += f3.x;
  s3.y += f3.y;
}

template <>
__device__ __forceinline__ void accumulate_vec<float>(float2& s0, float2& s1, float2& /*s2*/,
                                                      float2& /*s3*/, const int4& packed) {
  const auto* vals = reinterpret_cast<const float*>(&packed);
  s0.x += vals[0];
  s0.y += vals[1];
  s1.x += vals[2];
  s1.y += vals[3];
}

template <typename T>
__device__ __forceinline__ int4 pack_vec(float2 s0, float2 s1, float2 s2, float2 s3);

template <>
__device__ __forceinline__ int4 pack_vec<__nv_bfloat16>(float2 s0, float2 s1, float2 s2,
                                                        float2 s3) {
  int4 packed;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
  pairs[0] = __floats2bfloat162_rn(s0.x, s0.y);
  pairs[1] = __floats2bfloat162_rn(s1.x, s1.y);
  pairs[2] = __floats2bfloat162_rn(s2.x, s2.y);
  pairs[3] = __floats2bfloat162_rn(s3.x, s3.y);
  return packed;
}

template <>
__device__ __forceinline__ int4 pack_vec<__half>(float2 s0, float2 s1, float2 s2, float2 s3) {
  int4 packed;
  auto* pairs = reinterpret_cast<__half2*>(&packed);
  pairs[0] = __floats2half2_rn(s0.x, s0.y);
  pairs[1] = __floats2half2_rn(s1.x, s1.y);
  pairs[2] = __floats2half2_rn(s2.x, s2.y);
  pairs[3] = __floats2half2_rn(s3.x, s3.y);
  return packed;
}

template <>
__device__ __forceinline__ int4 pack_vec<float>(float2 s0, float2 s1, float2 /*s2*/,
                                                float2 /*s3*/) {
  int4 packed;
  auto* vals = reinterpret_cast<float*>(&packed);
  vals[0] = s0.x;
  vals[1] = s0.y;
  vals[2] = s1.x;
  vals[3] = s1.y;
  return packed;
}

/// Sums each token's partial rows from the ranks that computed them, in FP32, and
/// rounds once. Eight elements per thread of BF16 or FP16 is one 16-byte load.
template <typename T>
__global__ void __launch_bounds__(kThreads, 2) combine_kernel(const CombineParams p) {
  constexpr int kVector = 16 / sizeof(T);
  __shared__ const char* sources[kMaxTop];
  __shared__ int count;
  __shared__ bool is_last;

  // PDL prologue: compute address bases while predecessor local-combine kernel drains.
  char* own = p.peers.base[p.rank];
  const auto* targets = reinterpret_cast<const int32_t*>(own + p.layout.targets);
  const auto* slots = reinterpret_cast<const int32_t*>(own + p.layout.slots);

  // Wait for predecessor (`combine_masked`) to finish writing `own->combined` before signalling
  // peers that our combined rows are ready.
  pdl_wait();

  const int32_t step = *reinterpret_cast<const int32_t*>(own + p.layout.step);
  const uint32_t phase = *reinterpret_cast<const uint32_t*>(own + p.layout.phase) + 1;
  const int32_t tokens = p.live != nullptr ? min(*p.live, p.tokens) : p.tokens;

  // The expert kernels ended before this launch began, so this rank's combined rows
  // are complete: its first block tells every peer so.
  if (blockIdx.x == 0) {
    for (int target = threadIdx.x; target < p.ranks; target += blockDim.x) {
      store_release(reinterpret_cast<uint32_t*>(p.peers.base[target] + p.layout.combine_flags) +
                        p.rank,
                    phase);
    }
  }
  wait_for_peers(reinterpret_cast<uint32_t*>(own + p.layout.combine_flags), p.ranks, phase);
  __syncthreads();

  const int32_t splits = p.splits;
  const int32_t total_vecs = p.hidden / kVector;
  const int32_t slice = blockIdx.x % splits;
  const int32_t vec_per_slice = (total_vecs + splits - 1) / splits;
  const int32_t vec_begin = slice * vec_per_slice;
  const int32_t vec_end = min(total_vecs, vec_begin + vec_per_slice);
  const int32_t token_stride = max(1, static_cast<int32_t>(gridDim.x) / splits);

  for (int32_t token = blockIdx.x / splits; token < p.tokens; token += token_stride) {
    T* out = static_cast<T*>(p.out) + static_cast<int64_t>(token) * p.hidden;
    if (threadIdx.x == 0) {
      int found = 0;
      if (token < tokens) {
        for (int route = 0; route < p.top; ++route) {
          const int target = targets[static_cast<int64_t>(token) * p.top + route];
          if (target >= 0) {
            const int64_t at = static_cast<int64_t>(p.rank) * step +
                               slots[static_cast<int64_t>(token) * p.top + route];
            sources[found++] = p.peers.base[target] + p.layout.combined + at * p.row;
          }
        }
      }
      count = found;
    }
    __syncthreads();
    const int n_src = count;
    for (int32_t vec = vec_begin + threadIdx.x; vec < vec_end; vec += blockDim.x) {
      const int64_t byte_off = static_cast<int64_t>(vec) * 16;
      float2 s0 = make_float2(0.0f, 0.0f);
      float2 s1 = make_float2(0.0f, 0.0f);
      float2 s2 = make_float2(0.0f, 0.0f);
      float2 s3 = make_float2(0.0f, 0.0f);
      // Fast path for up to 4 peer sources (DEP4): issue all peer NVLink loads in parallel
      // before FP32 accumulation to maximize memory-level parallelism with zero register spills.
      if (n_src == 4) {
        const int4 p0 = load_global_int4(sources[0] + byte_off);
        const int4 p1 = load_global_int4(sources[1] + byte_off);
        const int4 p2 = load_global_int4(sources[2] + byte_off);
        const int4 p3 = load_global_int4(sources[3] + byte_off);
        accumulate_vec<T>(s0, s1, s2, s3, p0);
        accumulate_vec<T>(s0, s1, s2, s3, p1);
        accumulate_vec<T>(s0, s1, s2, s3, p2);
        accumulate_vec<T>(s0, s1, s2, s3, p3);
      } else if (n_src == 3) {
        const int4 p0 = load_global_int4(sources[0] + byte_off);
        const int4 p1 = load_global_int4(sources[1] + byte_off);
        const int4 p2 = load_global_int4(sources[2] + byte_off);
        accumulate_vec<T>(s0, s1, s2, s3, p0);
        accumulate_vec<T>(s0, s1, s2, s3, p1);
        accumulate_vec<T>(s0, s1, s2, s3, p2);
      } else if (n_src == 2) {
        const int4 p0 = load_global_int4(sources[0] + byte_off);
        const int4 p1 = load_global_int4(sources[1] + byte_off);
        accumulate_vec<T>(s0, s1, s2, s3, p0);
        accumulate_vec<T>(s0, s1, s2, s3, p1);
      } else if (n_src == 1) {
        const int4 p0 = load_global_int4(sources[0] + byte_off);
        accumulate_vec<T>(s0, s1, s2, s3, p0);
      } else {
        for (int source = 0; source < n_src; ++source) {
          const int4 packed = load_global_int4(sources[source] + byte_off);
          accumulate_vec<T>(s0, s1, s2, s3, packed);
        }
      }
      *reinterpret_cast<int4*>(reinterpret_cast<char*>(out) + byte_off) =
          pack_vec<T>(s0, s1, s2, s3);
    }
    __syncthreads();
  }

  // The last block moves the phase on, once no block reads it any more.
  if (threadIdx.x == 0) {
    auto* done = reinterpret_cast<uint32_t*>(own + p.layout.done);
    is_last = DeviceCounter(*done).fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
    if (is_last) {
      *done = 0;
      *reinterpret_cast<uint32_t*>(own + p.layout.phase) = phase;
    }
  }
  pdl_launch_dependents();
}

template <typename... Args>
cudaError_t launch_exchange_kernel(
    bool pdl, void (*kernel)(Args...), int blocks, int threads, cudaStream_t stream, Args... args) {
  if (pdl) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned>(blocks), 1, 1);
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
  kernel<<<blocks, threads, 0, stream>>>(args...);
  return cudaGetLastError();
}

/// The grid of one launch: one block per row, bounded by the device's multiprocessor count so
/// every CTA is co-resident and a block waiting on a peer flag never blocks the CTA setting it.
int blocks_of(int64_t rows, int32_t max_blocks) {
  if (rows <= 0 || max_blocks <= 1) {
    return 1;
  }
  return static_cast<int>(rows < max_blocks ? rows : max_blocks);
}

/// Refuses a lifecycle call whose shape the transport cannot hold; zero for one it can.
int32_t check_shape(hlse_exchange_lifecycle* call) {
  const int64_t row = row_bytes(call->dtype, call->hidden);
  if (row <= 0 || row % 16 != 0 || call->hidden <= 0 || call->top <= 0 || call->max_tokens <= 0) {
    return refuse(call->error,
                  "expert_exchange needs positive hidden, top and max_tokens, a row of whole "
                  "16-byte vectors, and an activation dtype");
  }
  if (call->ranks < 1 || call->ranks > kMaxRanks || call->top > kMaxTop ||
      call->experts % call->ranks != 0) {
    return refuse(call->error,
                  "expert_exchange serves at most 64 ranks and 32 routes per token, over a "
                  "vocabulary the ranks divide evenly");
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_expert_exchange_create(hlse_exchange_lifecycle* call,
                                                   void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->transport = nullptr;
  if (check_shape(call) != 0) {
    return 1;
  }
  const int64_t row = row_bytes(call->dtype, call->hidden);
  if (call->group == nullptr) {
    return refuse(call->error, "expert_exchange's create needs the group's channel");
  }
  auto* transport = static_cast<Transport*>(std::calloc(1, sizeof(Transport)));
  if (transport == nullptr) {
    return refuse(call->error, "expert_exchange could not allocate its transport record");
  }
  transport->rank = static_cast<int32_t>(call->rank);
  transport->ranks = static_cast<int32_t>(call->ranks);
  transport->capacity = static_cast<int32_t>(call->max_tokens);
  transport->hidden = static_cast<int32_t>(call->hidden);
  transport->top = static_cast<int32_t>(call->top);
  transport->experts = static_cast<int32_t>(call->experts);
  transport->dtype = call->dtype;
  transport->device = call->device;
  transport->row = row;
  int cc_major = 0;
  if (cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           static_cast<CUdevice>(call->device)) == CUDA_SUCCESS) {
    transport->pdl = cc_major >= 9;
  }
  int multiprocessors = 0;
  const CUresult sm_status =
      cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                           static_cast<CUdevice>(call->device));
  if (sm_status != CUDA_SUCCESS || multiprocessors <= 0) {
    std::free(transport);
    return sm_status != CUDA_SUCCESS
               ? driver_refusal(call->error, "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                                sm_status)
               : refuse(call->error, "expert_exchange read a non-positive multiprocessor count");
  }
  transport->multiprocessors = multiprocessors;
  const int64_t scale_row = (call->hidden % 32 == 0) ? (call->hidden / 32) : 0;
  transport->layout = layout_of(call->ranks, call->max_tokens, row, scale_row, call->top);
  const int32_t mapped =
      map_storage(*transport, call->group, reinterpret_cast<CUstream>(stream), call->error);
  if (mapped != 0) {
    unmap_storage(*transport);
    if (transport->base != 0) {
      cuMemAddressFree(transport->base, transport->window * transport->ranks);
    }
    std::free(transport);
    return mapped;
  }
  call->transport = transport;
  return 0;
}

extern "C" int32_t hlse_expert_exchange_footprint(hlse_exchange_lifecycle* call,
                                                      int64_t* bytes) {
  if (call == nullptr || bytes == nullptr || check_shape(call) != 0) {
    return 1;
  }
  // A rank creates its own window alone: it maps its peers' windows, which they create.
  const int64_t scale_row = (call->hidden % 32 == 0) ? (call->hidden / 32) : 0;
  const Layout layout = layout_of(call->ranks, call->max_tokens,
                                  row_bytes(call->dtype, call->hidden), scale_row, call->top);
  size_t window = 0;
  size_t granularity = 0;
  const CUresult status = window_bytes(call->device, layout.bytes, &window, &granularity);
  if (status != CUDA_SUCCESS) {
    return driver_refusal(call->error, "cuMemGetAllocationGranularity", status);
  }
  *bytes = static_cast<int64_t>(window);
  return 0;
}

extern "C" int32_t hlse_expert_exchange_step(hlse_exchange_lifecycle* call, void* stream) {
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  const auto* transport = static_cast<const Transport*>(call->transport);
  if (call->capacity < 0 || call->capacity > transport->capacity) {
    return refuse(call->error, "the step's capacity exceeds the transport's");
  }
  char* own = own_base(*transport);
  const auto capacity = static_cast<unsigned int>(call->capacity);
  auto* raw = reinterpret_cast<CUstream>(stream);
  CUresult status = cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(own + transport->layout.step),
                                     capacity, 1, raw);
  if (status == CUDA_SUCCESS) {
    status = cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(own + transport->layout.live),
                              capacity * static_cast<unsigned int>(transport->ranks), 1, raw);
  }
  if (status != CUDA_SUCCESS) {
    return driver_refusal(call->error, "the step's capacity write", status);
  }
  return 0;
}

extern "C" int32_t hlse_expert_exchange_suspend(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  (void)stream;
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(call->transport);
  if (call->group == nullptr || call->group->barrier(call->group->handle) != 0) {
    return refuse(call->error, "expert_exchange's ranks did not meet before suspending");
  }
  // The storage goes; the addresses stay reserved, so a captured graph keeps
  // addressing them and `restore` maps new storage where the graph expects it.
  unmap_storage(*transport);
  return call->group->barrier(call->group->handle) == 0
             ? 0
             : refuse(call->error, "expert_exchange's ranks did not meet after suspending");
}

extern "C" int32_t hlse_expert_exchange_restore(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  if (call == nullptr || call->transport == nullptr || call->group == nullptr) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(call->transport);
  if (transport->mapped) {
    return 0;
  }
  return map_storage(*transport, call->group, reinterpret_cast<CUstream>(stream), call->error);
}

extern "C" int32_t hlse_expert_exchange_release(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  (void)stream;
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(call->transport);
  // A local stream drain does not retire a peer's remote reads, so every rank
  // reaches this point before any rank's storage goes.
  if (call->group != nullptr) {
    call->group->barrier(call->group->handle);
  }
  unmap_storage(*transport);
  if (transport->base != 0) {
    cuMemAddressFree(transport->base, transport->window * transport->ranks);
  }
  std::free(transport);
  call->transport = nullptr;
  return 0;
}

extern "C" int32_t hlse_expert_exchange_info(hlse_exchange_info* call, void* stream) {
  (void)stream;
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  const auto* transport = static_cast<const Transport*>(call->transport);
  char* own = own_base(*transport);
  call->states = own + transport->layout.states;
  call->scales = (transport->hidden % 32 == 0) ? (own + transport->layout.scales) : nullptr;
  call->ids = own + transport->layout.ids;
  call->weights = own + transport->layout.weights;
  call->combined = own + transport->layout.combined;
  call->live = own + transport->layout.live;
  call->ranks = transport->ranks;
  call->rank = transport->rank;
  call->capacity = transport->capacity;
  call->hidden = transport->hidden;
  call->top = transport->top;
  call->dtype = transport->dtype;
  call->device = transport->device;
  return 0;
}

extern "C" int32_t hlse_launch(hlse_exchange_call* call, void* stream) {
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  const auto* transport = static_cast<const Transport*>(call->transport);
  if (call->ranks != transport->ranks) {
    return refuse(call->error,
                  "expert_exchange's launch names another group size than its transport");
  }
  if (call->tokens > transport->capacity) {
    return refuse(call->error, "expert_exchange's rows exceed the transport's capacity");
  }
  auto* raw = reinterpret_cast<cudaStream_t>(stream);
  const Peers peers = peers_of(*transport);
  cudaError_t launch_err = cudaSuccess;
  if (call->mode == HLSE_EXCHANGE_DISPATCH) {
    int64_t dispatch_row = transport->row;
    const char* dispatch_scales = nullptr;
    int64_t dispatch_scale_row = 0;
    if (call->scales != nullptr) {
      if (transport->hidden % 32 != 0) {
        return refuse(call->error,
                      "expert_exchange quantized MXFP8 dispatch requires hidden divisible by 32");
      }
      dispatch_row = transport->hidden;
      dispatch_scales = static_cast<const char*>(call->scales);
      dispatch_scale_row = transport->hidden / 32;
    }
    const int blocks = blocks_of(call->tokens, transport->multiprocessors);
    const DispatchParams params{peers,
                                transport->layout,
                                static_cast<const char*>(call->states),
                                dispatch_scales,
                                call->ids,
                                call->weights,
                                call->live,
                                transport->rank,
                                transport->ranks,
                                static_cast<int32_t>(call->tokens),
                                transport->top,
                                transport->experts,
                                dispatch_row,
                                dispatch_scale_row};
    launch_err =
        launch_exchange_kernel(transport->pdl, dispatch_kernel, blocks, kThreads, raw, params);
  } else if (call->mode == HLSE_EXCHANGE_COMBINE) {
    // Split wide hidden rows across 2 CTAs per token while 2 * tokens fits in one SM wave and
    // each row spans at least one full coalesced 256-thread x 16B vector pass.
    const int32_t splits = (call->tokens > 0 && call->tokens * 2 <= transport->multiprocessors &&
                            transport->row >= static_cast<int64_t>(kThreads) * 16)
                               ? 2
                               : 1;
    const int blocks = blocks_of(call->tokens * splits, transport->multiprocessors);
    const CombineParams params{peers,
                               transport->layout,
                               call->out,
                               call->live,
                               transport->rank,
                               transport->ranks,
                               static_cast<int32_t>(call->tokens),
                               transport->top,
                               transport->dtype,
                               transport->row,
                               transport->hidden,
                               splits};
    switch (transport->dtype) {
      case HLSE_DTYPE_BF16:
        launch_err = launch_exchange_kernel(transport->pdl, combine_kernel<__nv_bfloat16>, blocks,
                                            kThreads, raw, params);
        break;
      case HLSE_DTYPE_F16:
        launch_err = launch_exchange_kernel(transport->pdl, combine_kernel<__half>, blocks,
                                            kThreads, raw, params);
        break;
      default:
        launch_err = launch_exchange_kernel(transport->pdl, combine_kernel<float>, blocks, kThreads,
                                            raw, params);
        break;
    }
  } else {
    return refuse(call->error, "expert_exchange's alltoall transport launches a dispatch or a combine");
  }
  if (launch_err != cudaSuccess) {
    return refuse(call->error, "expert_exchange could not start its kernels");
  }
  return 0;
}
