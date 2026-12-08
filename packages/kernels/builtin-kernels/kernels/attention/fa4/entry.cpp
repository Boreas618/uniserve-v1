// SPDX-License-Identifier: Apache-2.0

// The entry of `dense_attention`'s FlashAttention-4 kernel: the operator's call turned into
// FlashAttention 4's dense forward pass.
//
// The kernel is FlashAttention's: `build.py` compiled the configuration the vendor's own
// selection chose for the constants' shape and exported it to C, so this unit's
// work is the operator's side of the trade — which of the call's fields the pass reads,
// and what the call must say for the compiled configuration to be the right one. The
// exported tensors are the vendor's own shapes: packed sequences
// (`[tokens, heads, head_dim]`), which the two offset arrays divide into sequences.
//
// The pass reads no cross-CTA counter and no workspace: FA4's scheduler is its own.
//
// The plan entry loads the exported module before any capture (`cute_dsl_plan`).

#include "flash_attn_dense.h"

#include "dense_attention.h"

#include <hlse_cute_dsl.h>
#include <hlse_plan.h>

extern "C" int32_t hlse_launch(const hlse_dense_attention_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  if (call->dtype_query != call->dtype_key_value || call->dtype_query != call->dtype_output) {
    return cute_dsl_refuse(
        call, "the fa4 module serves one element type for query, key, value and output");
  }
  if (call->dtype_query != HLSE_DTYPE_BF16 && call->dtype_query != HLSE_DTYPE_F16) {
    return cute_dsl_refuse(call, "the fa4 module serves bf16 and f16");
  }
  if (call->query == nullptr || call->key == nullptr || call->value == nullptr ||
      call->out == nullptr) {
    return cute_dsl_refuse(call, "dense_attention needs query, key, value and out");
  }
  if (call->cu_seq_lens_q == nullptr || call->cu_seq_lens_k == nullptr) {
    return cute_dsl_refuse(call,
                  "the fa4 module reads the sequences' offsets; a launch without them is a "
                  "compilation this source does not carry");
  }
  if (call->window_left >= 0) {
    return cute_dsl_refuse(call, "the fa4 module is compiled without an attention window");
  }
  if (!(call->scale > 0.0)) {
    return cute_dsl_refuse(call, "dense_attention needs a positive softmax scale");
  }
  if (call->batch <= 0 || call->q_tokens <= 0 || call->kv_tokens <= 0) {
    return cute_dsl_refuse(call, "dense_attention needs a positive batch and token count");
  }
  if (call->q_heads % call->kv_heads != 0) {
    return cute_dsl_refuse(call, "dense_attention needs q_heads to be a multiple of kv_heads");
  }

  flash_attn_dense_Tensor_mQ_t query{};
  query.data = const_cast<void*>(call->query);
  query.dynamic_shapes[0] = static_cast<int32_t>(call->q_tokens);
  query.dynamic_shapes[1] = static_cast<int32_t>(call->q_heads);
  query.dynamic_shapes[2] = static_cast<int32_t>(call->head_dim);
  query.dynamic_strides[0] = call->q_stride_tokens;
  query.dynamic_strides[1] = call->q_stride_heads;

  flash_attn_dense_Tensor_mO_t out{};
  out.data = call->out;
  out.dynamic_shapes[0] = static_cast<int32_t>(call->q_tokens);
  out.dynamic_shapes[1] = static_cast<int32_t>(call->q_heads);
  out.dynamic_shapes[2] = static_cast<int32_t>(call->head_dim);
  out.dynamic_strides[0] = call->o_stride_tokens;
  out.dynamic_strides[1] = call->o_stride_heads;

  flash_attn_dense_Tensor_mK_t key{};
  key.data = const_cast<void*>(call->key);
  key.dynamic_shapes[0] = static_cast<int32_t>(call->kv_tokens);
  key.dynamic_shapes[1] = static_cast<int32_t>(call->kv_heads);
  key.dynamic_shapes[2] = static_cast<int32_t>(call->head_dim);
  key.dynamic_strides[0] = call->kv_stride_tokens;
  key.dynamic_strides[1] = call->kv_stride_heads;

  flash_attn_dense_Tensor_mV_t value{};
  value.data = const_cast<void*>(call->value);
  value.dynamic_shapes[0] = static_cast<int32_t>(call->kv_tokens);
  value.dynamic_shapes[1] = static_cast<int32_t>(call->kv_heads);
  value.dynamic_shapes[2] = static_cast<int32_t>(call->head_dim);
  value.dynamic_strides[0] = call->kv_stride_tokens;
  value.dynamic_strides[1] = call->kv_stride_heads;

  flash_attn_dense_Tensor_mCuSeqlensQ_t cu_seqlens_q{};
  cu_seqlens_q.data = const_cast<void*>(static_cast<const void*>(call->cu_seq_lens_q));
  cu_seqlens_q.dynamic_shapes[0] = static_cast<int32_t>(call->batch + 1);

  flash_attn_dense_Tensor_mCuSeqlensK_t cu_seqlens_k{};
  cu_seqlens_k.data = const_cast<void*>(static_cast<const void*>(call->cu_seq_lens_k));
  cu_seqlens_k.dynamic_shapes[0] = static_cast<int32_t>(call->batch + 1);

  const int32_t status = cute_dsl_flash_attn_dense_wrapper(
      &cute_dsl_module<flash_attn_dense_Kernel_Module_t, flash_attn_dense_Kernel_Module_Load,
                       flash_attn_dense_Kernel_Module_Unload>(),
      &query, &key, &value, &out, static_cast<float>(call->scale), &cu_seqlens_q, &cu_seqlens_k,
      static_cast<int32_t>(call->max_q_len), reinterpret_cast<cudaStream_t>(stream));
  if (status != 0) {
    return cute_dsl_refuse(call, "FlashAttention 4's launch reported an error");
  }
  return 0;
}

extern "C" int32_t hlse_plan(const hlse_dense_attention_call* call, struct hlse_plan* plan,
                             void* stream) {
  (void)call;
  (void)plan;
  (void)stream;
  return cute_dsl_plan<flash_attn_dense_Kernel_Module_t, flash_attn_dense_Kernel_Module_Load,
                       flash_attn_dense_Kernel_Module_Unload>();
}

extern "C" void hlse_unload() {
  cute_dsl_unload<flash_attn_dense_Kernel_Module_t, flash_attn_dense_Kernel_Module_Load,
                  flash_attn_dense_Kernel_Module_Unload>();
}
