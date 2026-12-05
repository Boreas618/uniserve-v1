// SPDX-License-Identifier: Apache-2.0

// The entry of `paged_attention`'s trtllm-gen kernel: the operator's call turned into a
// trtllm-gen FMHA launch.
//
// The kernels are TensorRT-LLM's: `TllmGenFmhaRunner` selects one from the
// library's generated kernel table for the call's configuration, and
// `fmhaKernels.cuh` loads the chosen cubin through `getCubin`, which the kernel
// library's shared cubin loader defines over the directory `ops` hands the
// module's load entry (`hlse_trtllm/cubins.h`, `hlse_load`).
//
// What this unit owns is the operator's side of the trade: the tier's
// configuration (paged KV, causal, sliding-window or dense mask, persistent scheduler for the
// prefill and static multi-CTA for the decode), the workspace carve-out between
// the multi-CTA counter and the split-KV scratch, and the refusal of a call the
// module does not serve. The call arrives packed by the module's positional
// signature (`build.py`), laid out as `paged_attention.h` declares it.
//
// The plan entry (`hlse_plan`, `hlse_planning.h`) does before any capture what a
// call's first launch does on the host: it builds the device's runner for the
// call's element types, reads the multiprocessor count, latches the multi-wave
// KV split as a qualifying launch would, and runs the call's configuration once
// per device. The run is what loads the selected kernels: trtllm-gen loads a
// kernel's cubin (`cuModuleLoadData`, `cuModuleGetFunction`, and its shared
// memory attribute) inside `run`, keyed by its private kernel hash, which only
// its selection computes. The plan therefore keys its runs by every call field
// that selection reads (the key, `Configuration`), so each kernel a launch can
// select has been loaded by a run of the same selection.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "flashinfer/trtllm/fmha/fmhaRunner.cuh"

#include <hlse_planning.h>
#include <hlse_trtllm/cubins.h>

#include "paged_attention.h"

namespace {

// The message an entry writes before it returns a nonzero status.
int32_t refuse(hlse_paged_attention_call* call, const std::string& message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message.c_str());
  return 1;
}

// The operator's element type as trtllm-gen names it.
bool dtype_of(int64_t code, Data_type& dtype) {
  switch (code) {
    case HLSE_DTYPE_F16:
      dtype = DATA_TYPE_FP16;
      return true;
    case HLSE_DTYPE_BF16:
      dtype = DATA_TYPE_BF16;
      return true;
    case HLSE_DTYPE_F8E4M3:
      dtype = DATA_TYPE_E4M3;
      return true;
    default:
      return false;
  }
}

// The runners are one per device and element-type combination and load the
// artifact's kernel table; the process keeps them for its life, as captured graphs
// do. A runner holds kernels loaded into one device's context, and the ranks of a
// host are threads of one process, so a device never borrows another's runner.
std::mutex& runner_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<uint32_t, TllmGenFmhaRunner>& runners() {
  static std::unordered_map<uint32_t, TllmGenFmhaRunner> table;
  return table;
}

uint32_t runner_key(Data_type query, Data_type key_value, Data_type out) {
  int device = 0;
  cudaGetDevice(&device);
  return static_cast<uint32_t>(device) << 24 | static_cast<uint32_t>(query) << 16 |
         static_cast<uint32_t>(key_value) << 8 | static_cast<uint32_t>(out);
}

// Whether this process already built the runner these dtypes need.
//
// The construction reads the artifact's cubins and initialises the kernel: host work a stream
// capture does not record. A graph captured before this operator ran these dtypes would replay
// a launch whose runner was built inside the capture, which is a graph that writes nothing.
bool runner_is_built(Data_type query, Data_type key_value, Data_type out) {
  std::lock_guard<std::mutex> held(runner_mutex());
  return runners().find(runner_key(query, key_value, out)) != runners().end();
}

TllmGenFmhaRunner& runner_of(Data_type query, Data_type key_value, Data_type out) {
  const auto key = runner_key(query, key_value, out);
  std::lock_guard<std::mutex> held(runner_mutex());
  auto found = runners().find(key);
  if (found == runners().end()) {
    found = runners()
                .emplace(key, TllmGenFmhaRunner(query, key_value, key_value, out))
                .first;
  }
  return found->second;
}

// The multi-processor count the kernel's scheduler is sized by.
int32_t multiprocessor_count() {
  static std::mutex mutex;
  static std::unordered_map<int, int32_t> counts;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return 0;
  }
  std::lock_guard<std::mutex> held(mutex);
  auto found = counts.find(device);
  if (found == counts.end()) {
    int32_t value = 0;
    cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device);
    found = counts.emplace(device, value).first;
  }
  return found->second;
}

// The bytes the decode path's multi-CTA KV counter needs, rounded to whole
// eight-slot groups as the kernel's semaphores expect.
int64_t counter_bytes(int64_t batch, int64_t q_heads, int64_t sm_count) {
  const int64_t slots = std::max(batch * q_heads, sm_count);
  return ((slots + 7) / 8) * 8 * static_cast<int64_t>(sizeof(uint32_t));
}

// The bytes of one element of an operator element type the module serves.
int64_t element_bytes(Data_type dtype) { return dtype == DATA_TYPE_E4M3 ? 1 : 2; }

// The elements a `[rows, heads, head_dim]` tensor spans from its base through its strides.
int64_t span(int64_t rows, int64_t heads, int64_t head_dim, int64_t row_stride,
             int64_t head_stride) {
  return (rows - 1) * row_stride + (heads - 1) * head_stride + head_dim;
}

// A call checked and turned into the runner's parameters, over the call's own operands.
struct Prepared {
  Data_type query_type{};
  Data_type key_value_type{};
  Data_type output_type{};
  TllmGenFmhaRunnerParams params{};
  // The bytes of the decode's multi-CTA counter at the workspace's head; 0 for the prefill.
  int64_t counter = 0;
  // Whether the call is a decode that FlashInfer's multi-wave KV split serves
  // (`latch_multi_wave`).
  bool multi_wave = false;
};

// Sets FlashInfer's multi-wave KV split switch, once for the process. FlashInfer serves the
// cluster-SMEM split (`CgaSmemReduction`, zero GMEM partial reduction) for unwindowed BF16-Q decode
// with `256 <= head_dim < 512` (e.g. 128K global layers of head_dim 256 with one KV head a rank).
// Native FP8-Q and head_dim 128 attention (e.g. 9-token verification) stay on the 1-wave policy,
// where the multi-wave split costs a GMEM reduction. The switch is process-wide and trtllm-gen
// reads it once, at the first `run` of a module: it is set before the first qualifying decode
// runs, by that call's plan or, unplanned, its launch, and a process none of whose decodes
// qualify never sets it.
void latch_multi_wave() {
  static const bool multi_wave_env = []() {
    ::setenv("FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT", "1", 0);
    return true;
  }();
  (void)multi_wave_env;
}

// Checks the call and fills `prepared` with the runner's parameters over the call's operands;
// returns 0, or 1 with `refusal` stating why the module does not serve the call.
int32_t prepare(const hlse_paged_attention_call* call, void* stream, Prepared* prepared,
                std::string* refusal) {
  auto refuse_call = [&](const std::string& message) {
    *refusal = message;
    return 1;
  };

  Data_type& query_type = prepared->query_type;
  Data_type& key_value_type = prepared->key_value_type;
  Data_type& output_type = prepared->output_type;
  if (!dtype_of(call->dtype_query, query_type) || !dtype_of(call->dtype_key_value, key_value_type) ||
      !dtype_of(call->dtype_output, output_type)) {
    return refuse_call("the trtllm module serves bf16, fp16 and fp8 e4m3");
  }
  // Plain FP8 E4M3 caches hold unit-scale values (`k_scale = v_scale = 1.0`, no block scale
  // tensors — per-16 E4M3 block scales in trtllm-gen are NVFP4 E2M1 only). With unit-scale E4M3
  // queries and BF16 output (`QkvE4m3OBfloat16`), trtllm-gen runs native FP8 Tensor Core FMHA
  // in both prefill (Context) and decode (Generation) phases with 256-token KV tiles. With BF16
  // queries and BF16 output on decode, FlashInfer's `SeparateKv` transform kernels remain
  // available when callers keep queries in BF16.
  if (key_value_type == DATA_TYPE_E4M3) {
    const bool fp8_q =
        (query_type == DATA_TYPE_E4M3 && output_type == DATA_TYPE_BF16);
    const bool bf16_q_decode =
        (call->phase == HLSE_PHASE_DECODE && query_type == DATA_TYPE_BF16 &&
         output_type == DATA_TYPE_BF16);
    if (!fp8_q && !bf16_q_decode) {
      return refuse_call(
          "the trtllm module serves a unit-scale E4M3 cache with E4M3 queries and bf16 output "
          "(prefill or decode), or bf16 queries and bf16 output on decode");
    }
  } else if (query_type == DATA_TYPE_E4M3) {
    return refuse_call(
        "the trtllm module serves E4M3 queries only with an E4M3 cache and bf16 output");
  }
  if (call->key_scale != nullptr || call->value_scale != nullptr) {
    return refuse_call("the trtllm module takes no per-page scale pointers");
  }
  if (call->out == nullptr || call->query == nullptr || call->key == nullptr ||
      call->value == nullptr || call->page_table == nullptr || call->seq_lens == nullptr ||
      call->workspace == nullptr) {
    return refuse_call("paged_attention needs out, query, key, value, page_table, seq_lens and workspace");
  }
  // A window's reach is the keys before a query's own it sees; -1 is none. A windowed module
  // holds the sliding-window kernels alone (`build.py`), which take the reach at run time.
  if (call->window_left < -1) {
    return refuse_call("paged_attention takes a window reach of -1 (none) or at least 0");
  }
  const bool windowed = call->window_left >= 0;
  if (call->q_heads % call->kv_heads != 0) {
    return refuse_call("paged_attention needs q_heads to be a multiple of kv_heads");
  }
  if (call->head_dim % 8 != 0 || call->head_dim > 256) {
    return refuse_call("paged_attention serves head widths in whole 8-element groups up to 256");
  }
  if (call->page_size <= 0 || (call->page_size & (call->page_size - 1)) != 0) {
    return refuse_call("paged_attention needs a power-of-two page");
  }
  if (!(call->scale > 0.0)) {
    return refuse_call("paged_attention needs a positive softmax scale");
  }
  if (call->phase != HLSE_PHASE_PREFILL && call->phase != HLSE_PHASE_DECODE) {
    return refuse_call("paged_attention takes the prefill or the decode phase");
  }

  const int32_t sm_count = multiprocessor_count();
  if (sm_count <= 0) {
    return refuse_call("paged_attention could not read the device's multiprocessor count");
  }

  // The workspace is the program's arena: the decode's multi-CTA counter first,
  // then the split-KV scratch. The prefill needs the scratch alone.
  auto* arena = static_cast<char*>(call->workspace);
  const bool decode = call->phase == HLSE_PHASE_DECODE;
  int64_t& counter = prepared->counter;
  if (decode) {
    // Size the multi-CTA arrival counter for `tokens * q_heads` (always >= `batch * q_heads`),
    // covering both single-token decode and multi-token speculative verification.
    counter = counter_bytes(call->tokens, call->q_heads, sm_count);
    if (reinterpret_cast<std::uintptr_t>(arena) % 16 != 0) {
      return refuse_call("the workspace must be 16-byte aligned");
    }
  }
  if (call->workspace_bytes <= counter) {
    return refuse_call("the workspace is too small for the call's counter and scratch");
  }

  TllmGenFmhaRunnerParams& params = prepared->params;
  params.lseScale = 1.0f;
  const bool bf16q_fp8kv_decode = decode && query_type == DATA_TYPE_BF16 &&
                                  key_value_type == DATA_TYPE_E4M3 &&
                                  output_type == DATA_TYPE_BF16;
  params.mBf16QFp8KvTransformMode = bf16q_fp8kv_decode
                                        ? Bf16QFp8KvTransformMode::SeparateKv
                                        : Bf16QFp8KvTransformMode::Full;
  params.qPtr = const_cast<void*>(call->query);
  params.kPtr = const_cast<void*>(call->key);
  params.vPtr = const_cast<void*>(call->value);
  params.kSfBasePtr = nullptr;
  params.vSfBasePtr = nullptr;
  params.kvPageIdxPtr = const_cast<int32_t*>(call->page_table);
  params.seqLensKvPtr = const_cast<int32_t*>(call->seq_lens);
  params.oPtr = call->out;
  params.mHeadDimQk = call->head_dim;
  params.mHeadDimV = call->head_dim;
  params.mNumHeadsQ = call->q_heads;
  params.mNumHeadsKv = call->kv_heads;
  params.mNumHeadsQPerKv = call->q_heads / call->kv_heads;
  params.mBatchSize = call->batch;
  params.mMaxSeqLenKv = call->max_kv_len;
  params.mMaxNumPagesPerSeqKv =
      call->page_size > 0 ? (call->max_kv_len + call->page_size - 1) / call->page_size : 0;
  params.mNumTokensPerPage = call->page_size;
  params.mQkvLayout = QkvLayout::PagedKv;
  params.mMultiProcessorCount = sm_count;
  params.qStrideTokens = call->q_stride_tokens;
  params.qStrideHeads = call->q_stride_heads;
  params.kStrideKeysValues = call->kv_stride_tokens;
  params.kStrideHeads = call->kv_stride_heads;
  params.kStrideBatch = call->kv_stride_page;
  params.vStrideKeysValues = call->kv_stride_tokens;
  params.vStrideHeads = call->kv_stride_heads;
  params.vStrideBatch = call->kv_stride_page;
  params.mNumPagesInMemPool = call->num_pages;
  params.stream = reinterpret_cast<cudaStream_t>(stream);
  params.outputScale = 1.0;
  params.outputScalePtr = nullptr;
  // The cache's per-page scales are applied by the kernel itself, so the softmax
  // scale is the operator's and nothing else is fused into it.
  params.mScaleSfKv = 1.0f;
  params.kvSfScalePtr = nullptr;
  params.scaleSoftmaxLog2 = call->scale * M_LOG2E;
  params.scaleSoftmaxLog2Ptr = nullptr;
  params.oSfPtr = nullptr;
  params.mChunkedAttentionSize = 0;
  // A sliding window is causal: no key after a query's own, so its right reach is zero, as
  // FlashInfer's launcher completes a causal window.
  params.mLeftSlidingWindow = windowed ? static_cast<int>(call->window_left) : -1;
  params.mRightSlidingWindow = windowed ? 0 : -1;
  params.mMaxSeqLenQ = call->max_q_len;
  params.mSumOfSeqLensQ = call->tokens;
  params.mUsesSharedPagedKvIdx = true;
  params.enable_pdl = true;
  params.mUseBlockSparseAttention = false;
  params.mSparseMlaType = TrtllmGenSparseMlaType::None;
  params.mSparseMlaTopK = 0;
  params.mFusesDsv4InvRopeFp8Quant = false;
  params.mSkipsSoftmaxWhenPossible = false;
  params.mSkipSoftmaxThresholdScaleFactor = 0.0f;
  params.mUseFp16Softmax = false;
  params.mUsesSpcompress = false;
  params.ptrAttentionSinks = nullptr;

  if (decode) {
    // At BS=1 with 1 KV head (`base_ctas == 1`, non-windowed, `head_dim < 512`), cap KV splits
    // at 64 SMs so each CTA keeps a large KV tile (~2K tokens at 128K) and avoids GMEM partial
    // reduction overhead across all 148 SMs.
    const int64_t base_ctas = call->batch * call->kv_heads;
    // The decodes FlashInfer's multi-wave KV split serves (`latch_multi_wave`).
    const bool multi_wave = !windowed && query_type != DATA_TYPE_E4M3 && call->head_dim >= 256 &&
                            call->head_dim < 512;
    prepared->multi_wave = multi_wave;
    if (!windowed && base_ctas == 1 && call->head_dim < 512) {
      params.mMultiProcessorCount = std::min(sm_count, 64);
    } else if (multi_wave && base_ctas > 0) {
      // When 1 wave yields 3-4 splits covering < 90% of SMs (e.g. 32 x 4 = 128 / 148 SMs),
      // halving the reported SM count triggers a 2-wave split (`4 * (sm/2) / base_ctas`, e.g.
      // 32 x 9 = 288 CTAs = 97.3% SM util) that still fits inside the 16-CTA CGA cluster limit.
      const int64_t one_wave_splits = static_cast<int64_t>(sm_count) / base_ctas;
      const int64_t two_wave_splits = (2 * static_cast<int64_t>(sm_count)) / base_ctas;
      if (one_wave_splits >= 3 && one_wave_splits <= 4 &&
          base_ctas * one_wave_splits * 10 < static_cast<int64_t>(sm_count) * 9 &&
          two_wave_splits > one_wave_splits && two_wave_splits <= 16 &&
          call->max_kv_len >= two_wave_splits * 256) {
        params.mMultiProcessorCount = sm_count / 2;
      }
    }
    // Allow multi-wave KV splitting for unwindowed BF16-Q long-context attention; keep
    // sliding-window layers and native FP8-Q (`QkvE4m3OBfloat16`, Kv256 tiles) on FlashInfer's
    // zero-scratch 1-wave policy where 1-wave splitting avoids multi-wave GMEM reduction overhead.
    // A short sliding window (`window_left <= 1024`, e.g. 2-4 Kv256 tiles) fits in a single CTA;
    // disabling multi-CTA KV split avoids 2-CTA cluster/GMEM reduction overhead across all batch sizes.
    const bool short_window = windowed && call->window_left <= 1024;
    params.mMaskType = windowed ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
                                : TrtllmGenAttentionMaskType::Causal;
    params.mKernelType = FmhaKernelType::Generation;
    params.mTileScheduler = short_window ? TileScheduler::Persistent : TileScheduler::Static;
    params.mMultiCtasKvMode = !short_window;
    params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(arena);
    params.multiCtasKvScratchPtr = arena + counter;
    params.mMultiCtasKvScratchBytes =
        (!windowed && query_type != DATA_TYPE_E4M3 && call->workspace_bytes > counter)
            ? static_cast<size_t>(call->workspace_bytes - counter)
            : 0;
    params.cumSeqLensQPtr = nullptr;
    params.cumSeqLensKvPtr = nullptr;
  } else {
    params.mMaskType = windowed ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
                       : call->causal != 0 ? TrtllmGenAttentionMaskType::Causal
                                           : TrtllmGenAttentionMaskType::Dense;
    params.mKernelType = FmhaKernelType::Context;
    params.mTileScheduler = TileScheduler::Persistent;
    params.mMultiCtasKvMode = false;
    params.multiCtasKvScratchPtr = arena;
    params.mMultiCtasKvScratchBytes = 0;
    params.cumSeqLensQPtr = const_cast<int32_t*>(call->cum_seq_lens_q);
    params.cumSeqLensKvPtr = nullptr;
  }

  return 0;
}

// The call fields trtllm-gen's kernel selection reads, directly or through the parameters
// `prepare` derives from them (mask, scheduler, multi-CTA mode, reported SM count, split-KV
// scratch bytes): two calls of one configuration on one device select the same kernels. Strides,
// the pool's page count and the operands' addresses enter only the kernel's arguments.
using Configuration = std::array<int64_t, 15>;

Configuration configuration_of(const hlse_paged_attention_call* call) {
  return {call->batch,     call->tokens,          call->max_q_len,       call->max_kv_len,
          call->page_size, call->q_heads,         call->kv_heads,        call->head_dim,
          call->window_left, call->causal,        call->workspace_bytes, call->dtype_query,
          call->dtype_key_value, call->dtype_output, call->phase};
}

// The configurations a plan ran on each device.
hlse::DeviceSet<Configuration>& configurations() {
  static hlse::DeviceSet<Configuration> set;
  return set;
}

}  // namespace

extern "C" int32_t hlse_launch(const hlse_paged_attention_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  auto refuse_call = [&](const std::string& message) {
    return refuse(const_cast<hlse_paged_attention_call*>(call), message);
  };

  Prepared prepared;
  std::string refusal;
  if (prepare(call, stream, &prepared, &refusal) != 0) {
    return refuse_call(refusal);
  }
  const Data_type query_type = prepared.query_type;
  const Data_type key_value_type = prepared.key_value_type;
  const Data_type output_type = prepared.output_type;

  // A capture records launches, not host work. The trtllm-gen runner is built on first use and
  // its construction reads the artifact's cubins and initialises the kernel, so a graph captured
  // before this operator ran these dtypes would replay a launch whose runner does not exist in
  // the replay -- a graph that writes nothing. Refuse it by name: the planning walk hands the call
  // to `hlse_plan` before any capture, which builds the runner for the dtypes the graph will use.
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  if (stream != nullptr &&
      cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture_status) ==
          cudaSuccess &&
      capture_status == cudaStreamCaptureStatusActive &&
      !runner_is_built(query_type, key_value_type, output_type)) {
    return refuse_call(
        "this graph was captured before paged_attention ran these dtypes: the trtllm-gen runner "
        "is built on first use and its construction is host work a capture cannot record; plan "
        "the call (hlse_plan) or run the operator once outside a capture first");
  }

  if (prepared.multi_wave) {
    latch_multi_wave();
  }
  const TllmGenFmhaRunnerParams& params = prepared.params;

  try {
    TllmGenFmhaRunner& runner = runner_of(query_type, key_value_type, output_type);
    const auto [supported, reason] = runner.isSupportedWithInfo(params);
    if (!supported) {
      return refuse_call(std::string("no trtllm-gen kernel for this call: ") + reason);
    }
    runner.run(params);
  } catch (const std::exception& failure) {
    return refuse_call(failure.what());
  }
  return 0;
}

// Plans the call: builds the device's runner for the call's element types and reads the
// multiprocessor count (`prepare`), refuses a configuration no kernel serves, latches the
// multi-wave KV split for a qualifying decode before its run, and runs the call's configuration
// once per device, which loads the kernels its selection picks.
//
// The run reads and writes the plan's scratch alone, laid out front to back:
//   query       span of the call's query rows through its strides, zeroed;
//   output      the call's output rows, `[rows, q_heads, head_dim]`;
//   key, value  one page each, through the call's token and head strides, zeroed;
//   page table  `batch * ceil(max_kv_len / page_size)` int32, zeroed: every page is the one page;
//   seq_lens    `batch` int32, each `max_q_len` clamped to `[1, max_kv_len]`;
//   cum_seq_lens_q (prefill) `batch + 1` int32, zeroed: no query rows to attend;
//   workspace   the call's `workspace_bytes`, its multi-CTA counter zeroed,
// where `rows` is `tokens`, or for a decode the larger of it and `batch * max_q_len`. The
// workspace keeps the call's size because the split-KV scratch bytes enter the selection.
extern "C" int32_t hlse_plan(const hlse_paged_attention_call* call, struct hlse_plan* plan,
                             void* stream) {
  if (call == nullptr || plan == nullptr) {
    return 1;
  }
  auto refuse_call = [&](const std::string& message) {
    return refuse(const_cast<hlse_paged_attention_call*>(call), message);
  };

  Prepared prepared;
  std::string refusal;
  if (prepare(call, stream, &prepared, &refusal) != 0) {
    return refuse_call(refusal);
  }
  const bool decode = call->phase == HLSE_PHASE_DECODE;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return refuse_call("planning paged_attention could not read the current device");
  }

  TllmGenFmhaRunner* runner = nullptr;
  try {
    runner = &runner_of(prepared.query_type, prepared.key_value_type, prepared.output_type);
    const auto [supported, reason] = runner->isSupportedWithInfo(prepared.params);
    if (!supported) {
      return refuse_call(std::string("no trtllm-gen kernel for this call: ") + reason);
    }
  } catch (const std::exception& failure) {
    return refuse_call(failure.what());
  }
  if (prepared.multi_wave) {
    latch_multi_wave();
  }

  // A call with no sequence, query row or key selects nothing a run could load.
  if (call->batch <= 0 || call->tokens <= 0 || call->max_q_len <= 0 || call->max_kv_len <= 0) {
    return 0;
  }
  const Configuration configuration = configuration_of(call);
  if (configurations().contains(device, configuration)) {
    return 0;
  }

  const int64_t rows =
      decode ? std::max(call->tokens, call->batch * call->max_q_len) : call->tokens;
  const int64_t pages_per_sequence = (call->max_kv_len + call->page_size - 1) / call->page_size;
  const uint64_t query_bytes = static_cast<uint64_t>(
      span(rows, call->q_heads, call->head_dim, call->q_stride_tokens, call->q_stride_heads) *
      element_bytes(prepared.query_type));
  const uint64_t output_bytes = static_cast<uint64_t>(
      rows * call->q_heads * call->head_dim * element_bytes(prepared.output_type));
  const uint64_t page_bytes = static_cast<uint64_t>(
      span(call->page_size, call->kv_heads, call->head_dim, call->kv_stride_tokens,
           call->kv_stride_heads) *
      element_bytes(prepared.key_value_type));
  const uint64_t table_bytes =
      static_cast<uint64_t>(call->batch * pages_per_sequence) * sizeof(int32_t);
  const uint64_t cumulative_bytes = static_cast<uint64_t>(call->batch + 1) * sizeof(int32_t);

  hlse::Scratch scratch(*plan);
  void* query = scratch.take(query_bytes);
  void* output = scratch.take(output_bytes);
  void* key = scratch.take(page_bytes);
  void* value = scratch.take(page_bytes);
  void* page_table = scratch.take(table_bytes);
  void* seq_lens = scratch.take(static_cast<uint64_t>(call->batch) * sizeof(int32_t));
  void* cum_seq_lens_q = decode ? nullptr : scratch.take(cumulative_bytes);
  auto* workspace =
      static_cast<char*>(scratch.take(static_cast<uint64_t>(call->workspace_bytes)));
  if (!scratch.fits()) {
    char message[160];
    std::snprintf(message, sizeof(message),
                  "planning paged_attention needs %llu bytes of scratch and the plan holds %llu",
                  static_cast<unsigned long long>(scratch.needed()),
                  static_cast<unsigned long long>(scratch.held()));
    refuse_call(message);
    return scratch.request_more(plan);
  }

  const auto run_stream = reinterpret_cast<cudaStream_t>(stream);
  const auto seq_len =
      static_cast<unsigned int>(std::clamp<int64_t>(call->max_q_len, 1, call->max_kv_len));
  bool zeroed = cudaMemsetAsync(query, 0, query_bytes, run_stream) == cudaSuccess &&
                cudaMemsetAsync(key, 0, page_bytes, run_stream) == cudaSuccess &&
                cudaMemsetAsync(value, 0, page_bytes, run_stream) == cudaSuccess &&
                cudaMemsetAsync(page_table, 0, table_bytes, run_stream) == cudaSuccess &&
                cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(seq_lens), seq_len,
                                 static_cast<size_t>(call->batch),
                                 reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  if (zeroed && cum_seq_lens_q != nullptr) {
    zeroed = cudaMemsetAsync(cum_seq_lens_q, 0, cumulative_bytes, run_stream) == cudaSuccess;
  }
  if (zeroed && prepared.counter > 0) {
    zeroed = cudaMemsetAsync(workspace, 0, static_cast<size_t>(prepared.counter), run_stream) ==
             cudaSuccess;
  }
  if (!zeroed) {
    return refuse_call("planning paged_attention could not clear its scratch operands");
  }

  // The call's parameters over the scratch operands: the selection reads none of these fields.
  TllmGenFmhaRunnerParams params = prepared.params;
  params.qPtr = query;
  params.oPtr = output;
  params.kPtr = key;
  params.vPtr = value;
  params.kvPageIdxPtr = static_cast<int32_t*>(page_table);
  params.seqLensKvPtr = static_cast<int32_t*>(seq_lens);
  params.mNumPagesInMemPool = 1;
  if (decode) {
    params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(workspace);
    params.multiCtasKvScratchPtr = workspace + prepared.counter;
  } else {
    params.multiCtasKvScratchPtr = workspace;
    params.cumSeqLensQPtr = static_cast<int32_t*>(cum_seq_lens_q);
  }

  try {
    runner->run(params);
  } catch (const std::exception& failure) {
    return refuse_call(failure.what());
  }
  plan->runs += 1;
  configurations().insert(device, configuration);
  return 0;
}
