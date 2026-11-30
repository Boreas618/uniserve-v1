// SPDX-License-Identifier: Apache-2.0

// The entry of `paged_attention`'s trtllm-gen kernel: the operator's call turned into a
// trtllm-gen FMHA launch.
//
// The kernels are TensorRT-LLM's: `TllmGenFmhaRunner` selects one from the
// library's generated kernel table for the call's configuration, and
// `fmhaKernels.cuh` loads the chosen cubin through `getCubin`, which the kernel
// library's shared cubin loader defines over the directory `ops` hands the
// module's load entry (`evoserve_trtllm/cubins.h`, `evoserve_load`).
//
// What this unit owns is the operator's side of the trade: the tier's
// configuration (paged KV, causal, sliding-window or dense mask, persistent scheduler for the
// prefill and static multi-CTA for the decode), the workspace carve-out between
// the multi-CTA counter and the split-KV scratch, and the refusal of a call the
// module does not serve. The call arrives packed by the module's positional
// signature (`build.py`), laid out as `paged_attention.h` declares it.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "flashinfer/trtllm/fmha/fmhaRunner.cuh"

#include <evoserve_trtllm/cubins.h>

#include "paged_attention.h"

namespace {

// The message an entry writes before it returns a nonzero status.
int32_t refuse(evoserve_paged_attention_call* call, const std::string& message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message.c_str());
  return 1;
}

// The operator's element type as trtllm-gen names it.
bool dtype_of(int64_t code, Data_type& dtype) {
  switch (code) {
    case EVOSERVE_DTYPE_F16:
      dtype = DATA_TYPE_FP16;
      return true;
    case EVOSERVE_DTYPE_BF16:
      dtype = DATA_TYPE_BF16;
      return true;
    case EVOSERVE_DTYPE_F8E4M3:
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

}  // namespace

extern "C" int32_t evoserve_launch(const evoserve_paged_attention_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  auto refuse_call = [&](const std::string& message) {
    return refuse(const_cast<evoserve_paged_attention_call*>(call), message);
  };

  Data_type query_type{};
  Data_type key_value_type{};
  Data_type output_type{};
  if (!dtype_of(call->dtype_query, query_type) || !dtype_of(call->dtype_key_value, key_value_type) ||
      !dtype_of(call->dtype_output, output_type)) {
    return refuse_call("the trtllm module serves bf16, fp16 and fp8 e4m3");
  }
  // Plain FP8 E4M3 caches hold unit-scale values (`k_scale = v_scale = 1.0`, no block scale
  // tensors — per-16 E4M3 block scales in trtllm-gen are NVFP4 E2M1 only). On decode with BF16
  // queries and BF16 output, FlashInfer's `SeparateKv` transform kernels support grouped
  // multi-token verification and CGA SMEM reduction without quantizing queries.
  if (key_value_type == DATA_TYPE_E4M3) {
    if (call->phase != EVOSERVE_PHASE_DECODE || query_type != DATA_TYPE_BF16 ||
        output_type != DATA_TYPE_BF16) {
      return refuse_call(
          "the trtllm module serves a unit-scale E4M3 cache on decode with bf16 queries and "
          "bf16 output");
    }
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
  if (call->phase != EVOSERVE_PHASE_PREFILL && call->phase != EVOSERVE_PHASE_DECODE) {
    return refuse_call("paged_attention takes the prefill or the decode phase");
  }

  const int32_t sm_count = multiprocessor_count();
  if (sm_count <= 0) {
    return refuse_call("paged_attention could not read the device's multiprocessor count");
  }

  // The workspace is the program's arena: the decode's multi-CTA counter first,
  // then the split-KV scratch. The prefill needs the scratch alone.
  auto* arena = static_cast<char*>(call->workspace);
  const bool decode = call->phase == EVOSERVE_PHASE_DECODE;
  int64_t counter = 0;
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

  // A capture records launches, not host work. The trtllm-gen runner is built on first use and
  // its construction reads the artifact's cubins and initialises the kernel, so a graph captured
  // before this operator ran these dtypes would replay a launch whose runner does not exist in
  // the replay -- a graph that writes nothing. Refuse it by name: the caller's warmup runs this
  // operator once, outside a capture, on the dtypes the graph will use.
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  if (stream != nullptr &&
      cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture_status) ==
          cudaSuccess &&
      capture_status == cudaStreamCaptureStatusActive &&
      !runner_is_built(query_type, key_value_type, output_type)) {
    return refuse_call(
        "this graph was captured before paged_attention ran these dtypes: the trtllm-gen runner "
        "is built on first use and its construction is host work a capture cannot record; run "
        "the operator once outside a capture first");
  }

  TllmGenFmhaRunnerParams params{};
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
    // Enable FlashInfer's multi-wave KV split on long-context decode layers so batches that
    // under-fill a single SM wave (e.g. 128/148 = 86.5% at BS=64 with 2 splits or BS=32 with 4
    // splits) expand to 2 or 4 waves of up to 16 splits inside `CgaSmemReduction` (cluster-SMEM
    // reduction with zero GMEM partial-reduction overhead, lifting SM utilization to 97.3%).
    // Guard on the effective KV length (`window_left + 1` for sliding-window layers) so short
    // local windows (e.g. 512 tokens) stay on 1-wave zero-scratch launches while long global
    // and 32K+ sliding windows get full multi-wave split-KV utilization.
    static const bool multi_wave_env = []() {
      ::setenv("FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT", "1", 0);
      return true;
    }();
    (void)multi_wave_env;

    const int64_t effective_kv_len =
        windowed ? std::min<int64_t>(call->max_kv_len, static_cast<int64_t>(call->window_left) + 1)
                 : call->max_kv_len;
    const bool enable_multi_wave = (effective_kv_len >= 4096) && (call->head_dim < 512);
    int32_t effective_sms = sm_count;
    const int64_t base_ctas = call->batch * call->kv_heads;
    if (enable_multi_wave && base_ctas > 0) {
      const int64_t one_wave_splits = static_cast<int64_t>(sm_count) / base_ctas;
      const int64_t two_wave_splits = (2 * static_cast<int64_t>(sm_count)) / base_ctas;
      if (one_wave_splits >= 3 && one_wave_splits <= 4 &&
          base_ctas * one_wave_splits * 10 < static_cast<int64_t>(sm_count) * 9 &&
          two_wave_splits > one_wave_splits && two_wave_splits <= 16 &&
          effective_kv_len >= two_wave_splits * 256) {
        effective_sms = sm_count / 2;
      }
    }

    params.mMultiProcessorCount = effective_sms;
    params.mMaskType = windowed ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
                                : TrtllmGenAttentionMaskType::Causal;
    params.mKernelType = FmhaKernelType::Generation;
    params.mTileScheduler = TileScheduler::Static;
    params.mMultiCtasKvMode = true;
    params.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(arena);
    params.multiCtasKvScratchPtr = arena + counter;
    params.mMultiCtasKvScratchBytes =
        enable_multi_wave ? static_cast<uint64_t>(call->workspace_bytes - counter) : 0;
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
