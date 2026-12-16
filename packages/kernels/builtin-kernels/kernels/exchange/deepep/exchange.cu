// SPDX-License-Identifier: Apache-2.0
//
// The deepep kernel of expert_exchange: DeepEP's elastic dispatch and combine,
// without its Python extension.
//
// The kernels are DeepEP's (the build's pinned `deepep` source), unchanged. DeepEP specializes them at
// run time through a compiler it carries; here the kernel's constants fix every
// template argument, so the build compiles them once and nothing compiles on a serving host.
// The rest of this file is what DeepEP's `ElasticBuffer` did around them for the one
// path a serving rank takes: its received rows live in the transport's own storage,
// every launch runs on the caller's stream, and no host reads a device count.
//
// The data flow of a step, per rank:
//
// - `route_kernel` turns this rank's expert ids into the 64-bit ids DeepEP reads,
//   shifted past the slots of the ranks that hold no experts, with -1 for the rows
//   past the live count, which DeepEP skips;
// - `dispatch_impl` sends each token once to each rank holding one of its experts,
//   through peer-mapped windows of an NCCL symmetric allocation;
// - `dispatch_copy_epilogue_impl` packs what arrived into `states`, `weights` and
//   the routes, ranks first, with no gaps;
// - `received_kernel` states the packed rows' count in `live` and rewrites the
//   routes as vocabulary ids the sort reads;
// - the rank's experts write each received row's sum into `combined`;
// - `combine_impl` pushes each row back to the rank it came from, and
//   `combine_reduce_epilogue_impl` sums a token's partial rows in FP32.
//
// A group is one NVLink domain: every rank's window is peer-mapped, so DeepEP's
// direct kernels run and its RDMA contexts are never requested.

#include <hlse_device.h>
#include <hlse_expert_exchange.h>
#include <hlse_plan.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <deep_ep/common/layout.cuh>
#include <deep_ep/impls/barrier.cuh>
#include <deep_ep/impls/combine.cuh>
#include <deep_ep/impls/combine_reduce_epilogue.cuh>
#include <deep_ep/impls/dispatch.cuh>
#include <deep_ep/impls/dispatch_copy_epilogue.cuh>

namespace {

using deep_ep::topk_idx_t;
namespace layout = deep_ep::elastic::layout;

// What the kernel's constants fix, as the build states them.
constexpr int kRanks = HLSE_RANKS;
constexpr int kAttentionRanks = HLSE_ATTENTION_RANKS;
constexpr int kHidden = HLSE_HIDDEN;
constexpr int kTop = HLSE_TOP;
constexpr int kExperts = HLSE_EXPERTS;
constexpr int kMaxTokens = HLSE_MAX_TOKENS;

// The rows a rank receives at most, and the vocabulary DeepEP's kernels see: slots
// for the attention ranks too, which no route names.
constexpr int kReceived = kRanks * kMaxTokens;
constexpr int kLocalExperts = kExperts / (kRanks - kAttentionRanks);
constexpr int kWireExperts = kRanks * kLocalExperts;

// The launch shapes of the exchange, as DeepEP derives them from what the build states: the
// multiprocessors the dispatch and combine run on (the constant `exchange_multiprocessors`),
// every multiprocessor of the device for the epilogues (the constant `multiprocessors`), the
// RDMA queue pairs the kernels address (the constant `queue_pairs`), and the shared memory a
// block of the target may opt into, in bytes.
constexpr int kSMs = HLSE_EXCHANGE_MULTIPROCESSORS;
constexpr int kFullSMs = HLSE_MULTIPROCESSORS;
constexpr int kQPs = HLSE_QUEUE_PAIRS;
constexpr int kSharedBytes = HLSE_SHARED_MEMORY;
static_assert(kSMs <= kFullSMs, "the exchange runs on the device's multiprocessors");

// DeepEP bounds each wait for a peer by a count of `clock64` cycles, after which it traps. A
// rank of this exchange waits without a bound of its own, as the alltoall backend's do: a peer
// that never arrives leaves the launch in flight, and the host detects it as it detects any job
// that stops progressing (the worker's watchdog reports the stalled job after half
// `worker_config.watchdog_timeout`, which fails the rank's group, and the group is replaced;
// `backends/engine/src/worker/watchdog.rs`). The largest count is one no wait reaches.
constexpr int64_t kTimeoutCycles = std::numeric_limits<int64_t>::max();

// What follows is DeepEP's derivation of its launches from the values above, which its host code
// at the pinned commit makes at run time and the pin does not hold:
// `csrc/kernels/elastic/dispatch.hpp` (four notify warps; dispatch warps within the shared
// memory, the 32 warps of a block and 512 warps over the dispatch's multiprocessors; a cluster of
// two blocks on an even count, to overlap clustered computation kernels; the copy epilogue's warps
// within the shared memory), `combine.hpp` (the combine's and the reduce epilogue's warps alike)
// and `barrier.hpp` (512 threads).
constexpr int kNotifyWarps = 4;
constexpr int kHiddenBytes = kHidden * 2;

constexpr int align_up(int value, int to) { return (value + to - 1) / to * to; }

/// `layout::TokenLayout::get_num_bytes`, which is no constant expression there.
constexpr int token_bytes(int metadata, bool barrier) {
  return align_up(kHiddenBytes, 32) + align_up(metadata, 32) + (barrier ? align_up(8, 32) : 0);
}
constexpr int kDispatchMetadata = kTop * 8 + (1 + kTop) * 4;
constexpr int kCombineMetadata = kTop * 8;
constexpr int kNotifySharedBytes = align_up(kRanks + kWireExperts, kNotifyWarps * 32) * 4;

constexpr int kDispatchWarps =
    std::min(std::min((kSharedBytes - kNotifySharedBytes) / token_bytes(kDispatchMetadata, true),
                      32 - kNotifyWarps),
             (512 + kSMs - 1) / kSMs);
constexpr int kDispatchThreads = (kNotifyWarps + kDispatchWarps) * 32;
constexpr int kCopyWarps = std::min(kSharedBytes / token_bytes(kDispatchMetadata, true), 32);
constexpr int kCombineWarps = std::min(kSharedBytes / token_bytes(kCombineMetadata, true), 32);
constexpr int kReduceWarps = std::min(kSharedBytes / token_bytes(0, false), 32);
constexpr int kBarrierThreads = 512;
constexpr int kCluster = 2 - (kSMs % 2);

#define HLSE_DISPATCH                                                                   \
  deep_ep::elastic::dispatch_impl<true, false, false, kSMs, kNotifyWarps, kDispatchWarps,  \
                                  kRanks, kHiddenBytes, 0, kMaxTokens, kWireExperts, kTop, \
                                  1, kQPs, kTimeoutCycles>
#define HLSE_COPY                                                                        \
  deep_ep::elastic::dispatch_copy_epilogue_impl<false, false, kFullSMs, 1, kCopyWarps, 1,   \
                                                kRanks, kHiddenBytes, 0, kMaxTokens,        \
                                                kWireExperts, kTop>
#define HLSE_COMBINE                                                                      \
  deep_ep::elastic::combine_impl<true, false, true, kSMs, kCombineWarps, kRanks, kHidden,    \
                                 kMaxTokens, kWireExperts, kTop, kQPs, kTimeoutCycles>
#define HLSE_REDUCE                                                                       \
  deep_ep::elastic::combine_reduce_epilogue_impl<false, true, kFullSMs, kReduceWarps, 1,     \
                                                 kRanks, kHidden, kMaxTokens, kWireExperts,  \
                                                 kTop>
#define HLSE_BARRIER \
  deep_ep::elastic::barrier_impl<true, 1, kBarrierThreads, 1, kRanks, kTimeoutCycles>

/// A created transport. A plain record: a launch may read it from another load of
/// this module, whose code is this file's.
struct Transport {
  int32_t rank;
  int64_t device;
  ncclComm_t comm;
  ncclDevComm_t dev_comm;
  bool dev_comm_created;
  ncclWindow_t window;
  void* raw_window;
  void* workspace;
  void* buffer;
  void* host_workspace;
  void* mapped_host_workspace;
  // This rank's scratch, sized once for the largest step.
  topk_idx_t* routes;        // [max_tokens, top] the routes it sends
  topk_idx_t* received;      // [received, top] the routes it received, as DeepEP states them
  int* slots;                // [max_tokens, top] DeepEP's destination slots
  int* rank_sums;            // [ranks] received rows, inclusive prefix sums
  int* expert_sums;          // [local + 1]
  int* metadata;             // [received, top + 2] where each received row came from
  // The views the layer reads.
  void* states;
  int32_t* ids;
  float* weights;
  void* combined;
  int32_t* live;
};

/// The message buffer every call structure of the header ends with.
using Message = decltype(hlse_exchange_lifecycle::error);

int32_t refuse(Message& error, const char* message) {
  std::snprintf(error, sizeof(Message), "%s", message);
  return 1;
}

int32_t nccl_refusal(Message& error, const char* what, ncclResult_t status) {
  std::snprintf(error, sizeof(Message), "expert_exchange: %s failed: %s", what,
                ncclGetErrorString(status));
  return 1;
}

int32_t cuda_refusal(Message& error, const char* what, cudaError_t status) {
  std::snprintf(error, sizeof(Message), "expert_exchange: %s failed: %s", what,
                cudaGetErrorString(status));
  return 1;
}

int64_t buffer_bytes() {
  const auto dispatch_token = layout::TokenLayout(kHiddenBytes, 0, kTop, true);
  const auto combine_token = layout::TokenLayout(kHiddenBytes, 0, kTop, false);
  // One guard slot beyond the largest step, as DeepEP's elastic metadata can use.
  const int rows = kMaxTokens + 1;
  const auto dispatch_recv = layout::BufferLayout<false>(dispatch_token, kRanks, rows);
  const int in_layout = std::min(kRanks, kTop);
  const auto combine_recv = layout::BufferLayout<false>(combine_token, in_layout, rows);
  return std::max<int64_t>(dispatch_recv.get_num_bytes(), combine_recv.get_num_bytes());
}

/// The bytes of this rank's window in the NCCL symmetric allocation: DeepEP's workspace, then
/// its buffer, in whole 16-byte vectors.
size_t window_bytes() {
  const size_t workspace_bytes = layout::WorkspaceLayout::get_num_bytes();
  return (workspace_bytes + static_cast<size_t>(buffer_bytes()) + 15) / 16 * 16;
}

/// One device allocation of a transport beside its window: the field it fills and its bytes.
struct Allocation {
  void** where;
  size_t bytes;
};

/// The device allocations of `transport` beside its window, sized once for the largest step.
std::array<Allocation, 11> allocations(Transport& transport) {
  constexpr size_t rows = kReceived;
  return {{
      {reinterpret_cast<void**>(&transport.routes), sizeof(topk_idx_t) * kMaxTokens * kTop},
      {reinterpret_cast<void**>(&transport.received), sizeof(topk_idx_t) * rows * kTop},
      {reinterpret_cast<void**>(&transport.slots), sizeof(int) * kMaxTokens * kTop},
      {reinterpret_cast<void**>(&transport.rank_sums), sizeof(int) * kRanks},
      {reinterpret_cast<void**>(&transport.expert_sums), sizeof(int) * (kLocalExperts + 1)},
      {reinterpret_cast<void**>(&transport.metadata), sizeof(int) * rows * (kTop + 2)},
      {&transport.states, rows * kHiddenBytes},
      {reinterpret_cast<void**>(&transport.ids), sizeof(int32_t) * rows * kTop},
      {reinterpret_cast<void**>(&transport.weights), sizeof(float) * rows * kTop},
      {&transport.combined, rows * kHiddenBytes},
      {reinterpret_cast<void**>(&transport.live), sizeof(int32_t)},
  }};
}

/// Sub-allocation alignment within the caller-supplied private VMM region.
constexpr size_t kPrivateAlign = 256;

/// Exact byte length required in `call->private_storage` for all 11 transport buffers beside the
/// NCCL symmetric window (each 256-byte aligned).
size_t private_storage_bytes() {
  Transport sized{};
  size_t total = 0;
  for (const Allocation& allocation : allocations(sized)) {
    total += (allocation.bytes + kPrivateAlign - 1) / kPrivateAlign * kPrivateAlign;
  }
  return total;
}

/// Releases every NCCL and host resource acquired by `transport` (safe on partially initialized
/// transports after a mid-`open` failure).
void cleanup_transport(Transport& transport) {
  if (transport.window != nullptr && transport.comm != nullptr) {
    ncclCommWindowDeregister(transport.comm, transport.window);
    transport.window = nullptr;
  }
  if (transport.raw_window != nullptr) {
    ncclMemFree(transport.raw_window);
    transport.raw_window = nullptr;
  }
  if (transport.dev_comm_created && transport.comm != nullptr) {
    ncclDevCommDestroy(transport.comm, &transport.dev_comm);
    transport.dev_comm_created = false;
  }
  if (transport.comm != nullptr) {
    ncclCommAbort(transport.comm);
    transport.comm = nullptr;
  }
  if (transport.host_workspace != nullptr) {
    cudaFreeHost(transport.host_workspace);
    transport.host_workspace = nullptr;
    transport.mapped_host_workspace = nullptr;
  }
}

/// Launches `kernel` with DeepEP's launch attributes.
template <typename Kernel, typename... Arguments>
cudaError_t launch(Kernel kernel, int blocks, int threads, int shared, int cluster,
                   bool cooperative, bool programmatic, cudaStream_t stream,
                   Arguments... arguments) {
  // A kernel launched with `shared` bytes above the default limit has had its limit raised on
  // the device first (`raise_shared`).
  cudaLaunchAttribute attributes[3];
  int count = 0;
  if (cluster > 1) {
    attributes[count].id = cudaLaunchAttributeClusterDimension;
    attributes[count].val.clusterDim = {static_cast<unsigned>(cluster), 1, 1};
    ++count;
  }
  if (cooperative) {
    attributes[count].id = cudaLaunchAttributeCooperative;
    attributes[count].val.cooperative = 1;
    ++count;
  }
  if (programmatic) {
    attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[count].val.programmaticStreamSerializationAllowed = 1;
    ++count;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks, 1, 1);
  config.blockDim = dim3(threads, 1, 1);
  config.dynamicSmemBytes = shared;
  config.stream = stream;
  config.attrs = attributes;
  config.numAttrs = count;
  void* parameters[] = {&arguments...};
  return cudaLaunchKernelExC(&config, reinterpret_cast<const void*>(kernel), parameters);
}

/// Raises the dynamic shared-memory limit of the two DeepEP kernels a step in `mode` launches
/// (the dispatch and its copy epilogue, or the combine and its reduce epilogue) to the
/// `kSharedBytes` they take, once per device and mode. The limit is an attribute of the function
/// on the current device, a constant of the build, and setting it takes a driver lock a stream
/// capture open meanwhile can deadlock against: the plan entry raises it before any capture, and
/// a launch on a device whose limits are raised changes nothing. Per-device records are atomic,
/// as plan entries for different devices run on different threads at once.
cudaError_t raise_shared(int64_t mode) {
  static hlse::OncePerDevice raised[2];
  const int which = mode == HLSE_EXCHANGE_DISPATCH ? 0 : 1;
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    return status;
  }
  if (kSharedBytes <= 0 || raised[which].is_set(device)) {
    return cudaSuccess;
  }
  const void* kernels[2] = {
      which == 0 ? reinterpret_cast<const void*>(HLSE_DISPATCH)
                 : reinterpret_cast<const void*>(HLSE_COMBINE),
      which == 0 ? reinterpret_cast<const void*>(HLSE_COPY)
                 : reinterpret_cast<const void*>(HLSE_REDUCE),
  };
  for (const void* kernel : kernels) {
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    if (status != cudaSuccess) {
      return status;
    }
  }
  raised[which].mark_set(device);
  return cudaSuccess;
}

/// The threads of a block of this file's own kernels, which traverse their elements by the grid's
/// stride.
constexpr int kStrideThreads = 256;

/// The grid of one of this file's own kernels over at most `elements` elements: blocks of
/// `kStrideThreads` threads, at most one per multiprocessor of the device.
constexpr int stride_blocks(int64_t elements) {
  const int64_t blocks = (elements + kStrideThreads - 1) / kStrideThreads;
  return static_cast<int>(std::min<int64_t>(blocks, kFullSMs));
}

/// This rank's routes as DeepEP reads them.
__global__ void route_kernel(topk_idx_t* routes, const int32_t* ids, const int32_t* live,
                             int32_t tokens, int32_t offset) {
  const int32_t count = live != nullptr ? min(*live, tokens) : tokens;
  const int64_t all = static_cast<int64_t>(tokens) * kTop;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; at < all;
       at += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    routes[at] = at / kTop < count ? static_cast<topk_idx_t>(ids[at]) + offset : -1;
  }
}

/// States how many rows arrived and rewrites their routes as vocabulary ids; a route
/// to another rank's expert names the vocabulary's end, which no sort window holds.
__global__ void received_kernel(int32_t* ids, const topk_idx_t* routes, const int* rank_sums,
                                int32_t* live, int32_t first, int32_t invalid) {
  const int count = rank_sums[kRanks - 1];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *live = count;
  }
  const int64_t all = static_cast<int64_t>(count) * kTop;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; at < all;
       at += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const auto route = routes[at];
    ids[at] = route >= 0 ? static_cast<int32_t>(route) + first : invalid;
  }
}

int32_t open(Transport& transport, const hlse_exchange_lifecycle* call, cudaStream_t stream,
             Message& error) {
  const HlseGroup* group = call->group;
  transport.rank = static_cast<int32_t>(call->rank);
  transport.device = call->device;

  const size_t private_needed = private_storage_bytes();
  if (call->private_storage == nullptr || call->private_bytes < 0 ||
      static_cast<size_t>(call->private_bytes) < private_needed) {
    return refuse(error,
                  "expert_exchange's deepep create requires ledger-backed private_storage");
  }
  // Carve all 11 transport buffers at 256-byte aligned offsets from the caller's private VMM
  // region (no off-ledger cudaMalloc).
  auto* base = static_cast<char*>(call->private_storage);
  size_t cursor = 0;
  for (const Allocation& allocation : allocations(transport)) {
    *allocation.where = base + cursor;
    cursor += (allocation.bytes + kPrivateAlign - 1) / kPrivateAlign * kPrivateAlign;
  }
  cudaError_t cuda = cudaMemsetAsync(call->private_storage, 0, private_needed, stream);
  if (cuda != cudaSuccess) {
    return cuda_refusal(error, "clearing the transport's private storage", cuda);
  }

  // Rank 0's id is the group's, and it travels over the host channel.
  ncclUniqueId mine{};
  if (call->rank == 0) {
    const ncclResult_t drawn = ncclGetUniqueId(&mine);
    if (drawn != ncclSuccess) {
      return nccl_refusal(error, "ncclGetUniqueId", drawn);
    }
  }
  ncclUniqueId ids[kRanks];
  if (group->all_gather(group->handle, &mine, ids, sizeof(ncclUniqueId)) != 0) {
    return refuse(error, "expert_exchange could not gather the communicator's id");
  }
  ncclResult_t status = ncclCommInitRank(&transport.comm, kRanks, ids[0], transport.rank);
  if (status != ncclSuccess) {
    return nccl_refusal(error, "ncclCommInitRank", status);
  }
  ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  status = ncclDevCommCreate(transport.comm, &requirements, &transport.dev_comm);
  if (status != ncclSuccess) {
    return nccl_refusal(error, "ncclDevCommCreate", status);
  }
  transport.dev_comm_created = true;
  if (transport.dev_comm.lsaSize != kRanks || transport.dev_comm.lsaRank != transport.rank) {
    return refuse(error,
                  "expert_exchange's deepep backend serves one NVLink domain, and these ranks "
                  "span several");
  }
  const size_t workspace_bytes = layout::WorkspaceLayout::get_num_bytes();
  status = ncclMemAlloc(&transport.raw_window, window_bytes());
  if (status != ncclSuccess) {
    return nccl_refusal(error, "ncclMemAlloc", status);
  }
  status = ncclCommWindowRegister(transport.comm, transport.raw_window, window_bytes(),
                                  &transport.window, NCCL_WIN_DEFAULT);
  if (status != ncclSuccess) {
    return nccl_refusal(error, "ncclCommWindowRegister", status);
  }
  status = ncclGetLsaDevicePointer(transport.window, 0, transport.rank, &transport.workspace);
  if (status != ncclSuccess) {
    return nccl_refusal(error, "ncclGetLsaDevicePointer", status);
  }
  transport.buffer = static_cast<char*>(transport.workspace) + workspace_bytes;

  cuda = cudaMemsetAsync(transport.workspace, 0, workspace_bytes, stream);
  if (cuda == cudaSuccess) {
    cuda = cudaHostAlloc(&transport.host_workspace, workspace_bytes, cudaHostAllocMapped);
  }
  if (cuda == cudaSuccess) {
    cuda = cudaHostGetDevicePointer(&transport.mapped_host_workspace, transport.host_workspace, 0);
  }
  if (cuda != cudaSuccess) {
    return cuda_refusal(error, "the workspace", cuda);
  }
  std::memset(transport.host_workspace, 0, workspace_bytes);

  cuda = cudaStreamSynchronize(stream);
  if (cuda != cudaSuccess) {
    return cuda_refusal(error, "the transport's setup", cuda);
  }
  // No rank's kernels touch a peer's workspace before every rank cleared its own.
  if (group->barrier(group->handle) != 0) {
    return refuse(error, "expert_exchange's ranks did not meet after clearing their storage");
  }
  cuda = launch(HLSE_BARRIER, 1, kBarrierThreads, 0, 1, true, false, stream,
                transport.dev_comm, transport.window, transport.workspace, 0, transport.rank);
  if (cuda == cudaSuccess) {
    cuda = cudaStreamSynchronize(stream);
  }
  if (cuda != cudaSuccess) {
    return cuda_refusal(error, "the first barrier", cuda);
  }
  return 0;
}

/// Refuses a lifecycle call of another group or shape than the module's; zero for its own.
int32_t check_shape(hlse_exchange_lifecycle* call) {
  if (call->ranks != kRanks || call->attention_ranks != kAttentionRanks ||
      call->hidden != kHidden || call->top != kTop || call->experts != kExperts ||
      call->max_tokens != kMaxTokens || call->dtype != HLSE_DTYPE_BF16) {
    return refuse(call->error,
                  "expert_exchange's deepep module was compiled for another group or another "
                  "shape: its constants fix them");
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
  if (call->group == nullptr) {
    return refuse(call->error, "expert_exchange's create needs the group's channel");
  }
  if (check_shape(call) != 0) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(std::calloc(1, sizeof(Transport)));
  if (transport == nullptr) {
    return refuse(call->error, "expert_exchange could not allocate its transport record");
  }
  const int32_t opened = open(*transport, call, reinterpret_cast<cudaStream_t>(stream), call->error);
  if (opened != 0) {
    cleanup_transport(*transport);
    std::free(transport);
    return opened;
  }
  call->transport = transport;
  return 0;
}

extern "C" int32_t hlse_expert_exchange_footprint(hlse_exchange_lifecycle* call,
                                                      int64_t* bytes) {
  if (call == nullptr || bytes == nullptr || check_shape(call) != 0) {
    return 1;
  }
  // Exact 256-byte-aligned sum of the 11 private buffers carved from `call->private_storage`.
  // NCCL communicator and symmetric window bytes are measured directly via NVML rather than
  // estimated.
  *bytes = static_cast<int64_t>(private_storage_bytes());
  return 0;
}

extern "C" int32_t hlse_expert_exchange_step(hlse_exchange_lifecycle* call, void* stream) {
  (void)stream;
  // DeepEP packs what arrives and counts it on the device, so no capacity reaches it.
  return call == nullptr || call->transport == nullptr ? 1 : 0;
}

extern "C" int32_t hlse_expert_exchange_suspend(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  (void)stream;
  return call == nullptr ? 1
                         : refuse(call->error,
                                  "the deepep exchange's windows cannot keep their addresses, so "
                                  "its transport does not suspend");
}

extern "C" int32_t hlse_expert_exchange_restore(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  (void)stream;
  return call == nullptr ? 1
                         : refuse(call->error, "the deepep exchange does not suspend");
}

extern "C" int32_t hlse_expert_exchange_release(hlse_exchange_lifecycle* call,
                                                    void* stream) {
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(call->transport);
  // Drain only the transport's own stream so concurrent serving streams are never stalled,
  // then meet peers on the host barrier before freeing any rank's symmetric window.
  cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
  if (call->group != nullptr) {
    call->group->barrier(call->group->handle);
  }
  cleanup_transport(*transport);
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
  call->states = transport->states;
  call->scales = nullptr;
  call->ids = transport->ids;
  call->weights = transport->weights;
  call->combined = transport->combined;
  call->live = transport->live;
  call->ranks = kRanks;
  call->rank = transport->rank;
  call->capacity = kMaxTokens;
  call->hidden = kHidden;
  call->top = kTop;
  call->dtype = HLSE_DTYPE_BF16;
  call->device = transport->device;
  return 0;
}

extern "C" int32_t hlse_launch(hlse_exchange_call* call, void* stream) {
  if (call == nullptr || call->transport == nullptr) {
    return 1;
  }
  auto* transport = static_cast<Transport*>(call->transport);
  auto* raw = reinterpret_cast<cudaStream_t>(stream);
  const auto tokens = static_cast<int>(call->tokens);
  if (tokens > kMaxTokens) {
    return refuse(call->error, "expert_exchange's rows exceed the transport's capacity");
  }
  int rank = transport->rank;
  cudaError_t status = cudaSuccess;
  if (call->mode == HLSE_EXCHANGE_DISPATCH || call->mode == HLSE_EXCHANGE_COMBINE) {
    status = raise_shared(call->mode);
    if (status != cudaSuccess) {
      return cuda_refusal(call->error, "raising the exchange kernels' shared memory", status);
    }
  }
  if (call->mode == HLSE_EXCHANGE_DISPATCH) {
    if (call->scales != nullptr) {
      return refuse(call->error,
                    "expert_exchange's deepep transport does not support quantized MXFP8 dispatch");
    }
    if (tokens > 0) {
      route_kernel<<<stride_blocks(static_cast<int64_t>(tokens) * kTop), kStrideThreads, 0, raw>>>(
          transport->routes, call->ids, call->live, tokens, kAttentionRanks * kLocalExperts);
    }
    void* no_scales = nullptr;
    status = launch(
        HLSE_DISPATCH, kSMs, kDispatchThreads, kSharedBytes, kCluster, true, false, raw,
        const_cast<void*>(call->states), static_cast<deep_ep::sf_pack_t*>(no_scales),
        transport->routes, const_cast<float*>(call->weights), static_cast<topk_idx_t*>(nullptr),
        static_cast<int*>(nullptr), transport->rank_sums, transport->expert_sums, transport->slots,
        tokens, 0, 0, transport->dev_comm, transport->window, transport->buffer,
        transport->workspace, transport->mapped_host_workspace, rank);
    if (status == cudaSuccess) {
      status = launch(HLSE_COPY, kFullSMs, kCopyWarps * 32, kSharedBytes, 1, false, true, raw,
                      transport->buffer, transport->workspace, transport->rank_sums,
                      transport->expert_sums + 1, transport->states,
                      static_cast<deep_ep::sf_pack_t*>(no_scales), transport->received,
                      transport->weights, transport->metadata, static_cast<int*>(nullptr),
                      kReceived, 0, 0, 0, rank);
    }
    // The rows that arrived are counted on the device, at most every row a rank receives.
    received_kernel<<<stride_blocks(static_cast<int64_t>(kReceived) * kTop), kStrideThreads, 0,
                      raw>>>(transport->ids, transport->received, transport->rank_sums,
                             transport->live, (rank - kAttentionRanks) * kLocalExperts, kExperts);
  } else if (call->mode == HLSE_EXCHANGE_COMBINE) {
    status = launch(HLSE_COMBINE, kSMs, kCombineWarps * 32, kSharedBytes, kCluster, true,
                    false, raw, static_cast<nv_bfloat16*>(transport->combined),
                    static_cast<float*>(nullptr), transport->metadata, transport->rank_sums,
                    transport->dev_comm, transport->window, transport->buffer,
                    transport->workspace, rank, kReceived);
    if (status == cudaSuccess) {
      void* no_bias = nullptr;
      status = launch(HLSE_REDUCE, kFullSMs, kReduceWarps * 32, kSharedBytes, 1, false, true,
                      raw, static_cast<nv_bfloat16*>(call->out), static_cast<float*>(nullptr),
                      transport->routes, transport->buffer, no_bias, no_bias, tokens, 0, rank);
    }
  } else {
    return refuse(call->error, "expert_exchange's deepep transport launches a dispatch or a combine");
  }
  if (status == cudaSuccess) {
    status = cudaGetLastError();
  }
  return status == cudaSuccess ? 0 : cuda_refusal(call->error, "the exchange's launch", status);
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch in the call's mode does first
/// on the current device, done before any capture of a launch. The exchange meets the other ranks
/// of its group on the device, so the entry runs nothing (`plan->runs` stays 0) and reads no
/// transport, which a planning walk does not hold: it raises the shared-memory limit of the
/// mode's kernels (`raise_shared`).
extern "C" int32_t hlse_plan(const hlse_exchange_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_exchange_call*>(call);
  if (call->mode != HLSE_EXCHANGE_DISPATCH && call->mode != HLSE_EXCHANGE_COMBINE) {
    return refuse(reported->error,
                  "expert_exchange's deepep transport launches a dispatch or a combine");
  }
  const cudaError_t status = raise_shared(call->mode);
  return status == cudaSuccess
             ? 0
             : cuda_refusal(reported->error, "raising the exchange kernels' shared memory", status);
}
