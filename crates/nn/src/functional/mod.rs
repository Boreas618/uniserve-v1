//! The fused operators and the stateless functions: one function each, over tensors.
//!
//! A fused operator is a computation the kernel library has one kernel for where a composition of
//! tensor operations would launch several and round between them: a normalization with its row
//! statistics, a gated activation, a product over packed weights, the routed products of a
//! mixture of experts. Each is one function that checks its call and states it as a value of a
//! call type implementing [`Fused`], whose two implementations state the same arithmetic on the
//! two kinds of device a tensor is on:
//!
//! - the **CPU device** computes the operator's formula with the tensor library's operations, in
//!   FP32, rounding where the kernel rounds ([`Fused::cpu`]);
//! - the **device backend** takes the outputs from the context's allocator (`ops::empty`),
//!   states the arguments (`ops::operand`) and calls the operator (`ops::call`), whose kernel the
//!   call's key resolves ([`Fused::launch`]). Under a meta context the call states the modules it
//!   reaches and computes nothing.
//!
//! [`compute`] is the one place the implementation is chosen, by the device of the call's tensors;
//! mixing devices is refused by the tensor operation or the operand that meets the other device.
//!
//! The device backend's arguments are device operands without the tensors they view, and its
//! launches are capture-safe calls of compiled kernels recorded in launch tables; the CPU device
//! computes new tensors through the tensor library's own CPU backend. A call of several launches
//! (an encoding and the product that reads it, a normalization that narrows into another
//! operator's output) states its mathematics once on the CPU, as the composition the function
//! promises. So both implementations are the function's, beside each other, and not a CPU
//! operator of `ops` per kernel.
//!
//! What is not here is every computation that is a composition of generic tensor operations: a
//! transpose, an affine form, a residual add, a cast, a row gather. A model writes those as
//! tensor expressions. A plain activation the tensor library has ([`silu`], [`gelu`]) is such an
//! operation; it is stated here by name for the modules that take an [`Activation`].
//!
//! ## Rows
//!
//! A row-wise function reads its input as `[rows, columns]`: the last axis is the row, and every
//! leading axis counts rows. A tensor of more axes is viewed as its rows and the result takes its
//! leading axes back.
//!
//! ## Kernel facts
//!
//! The constants that belong to a kernel package and not to the model, such as the row
//! tile a normalization loads, the elements one activation program handles, the tile and
//! workspace of a grouped product or whether a launch is a programmatic dependent launch, are
//! the kernel's: each kernel derives them from the call's arguments as it compiles its module
//! (`module(source, constants)`), so a function states only its call's mathematics and every launch site of
//! an operator states the same key.

mod activation;
mod attention;
pub(crate) mod common;
mod embedding;
mod linear;
mod logits;
mod moe;
mod norm;
mod nvfp4;
mod sampling;
mod sequence;
mod state;

pub use activation::{
    Activation, Rounding, act_and_mul, activation1d, gelu, gelu_tanh, silu, snake, swiglu,
    value_first_swiglu,
};
pub use attention::dense::{
    dense_attention, dense_attention_varlen, kv_write_, paged_attention, zero_arrival_counters_,
};
pub use attention::indexed::{index_scores, indexed_attention};
pub use attention::rotary::{grid_positions, qk_norm_rope, qk_norm_rope_, rotary, rotary_factors};
pub use attention::sparse::sparse_attention;
pub use attention::vsa::{
    VSA_BLOCK_ROWS, vsa_add_gated_tiles_, vsa_compose_gated_rows, vsa_compress_pooled,
    vsa_prepare_tiles_, vsa_scores, vsa_select_tiles, vsa_zero_padding_,
};
pub use embedding::{embedding, vocabulary_shard};
pub use linear::{
    WeightOrder, dynamic_scales, linear, linear_as, linear_dequant, linear_fp8, linear_nvfp4,
    mxfp8_gemm,
};
pub use logits::{LOGITS, vocab_unpad};
pub use moe::{
    EXPANDED_TO_PERMUTED, NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED, PERMUTED_TO_TOKEN,
    SORT_MAPS, TILE_TO_EXPERT, TILE_TO_LIMIT, TOTAL_PADDED_TOKENS, expert_combine, expert_dispatch,
    expert_exchange_fused, gather_dequant_gemm, gather_gemm, gather_gemm_nvfp4, moe_sort,
    moe_unpermute, route_dequant_gemm, route_gemm, route_gemm_nvfp4, sigmoid_gated_add_,
    topk_softmax,
};
pub use norm::{
    add_rms_norm, gated_rms_norm, layer_norm, modulated_rms_norm, modulated_rms_norm_, rms_norm,
    scaled_residual_layer_norm, scaled_residual_rms_norm_,
};
pub use nvfp4::nvfp4_quantize;
pub use sampling::{
    argmax, greedy_sample, log_softmax, logits_shape, logprob_gather, logprob_score,
    sampling_from_logits, softmax, top_k, top_logprobs,
};
pub use sequence::conv::{Padding, ProductPrecision, causal_pad, conv_transpose1d, conv1d, conv3d};
pub use sequence::frame::frame_norm_pad;
pub use sequence::noise::{philox_normal, philox_normal_like, philox_normal_rows};
pub use sequence::pool::adaptive_avg_pool2d;
pub use sequence::recurrent::{StateAxes, causal_conv1d, gated_delta_rule};
pub use state::commit::slot_commit_;
pub use state::rows::place_rows_;
