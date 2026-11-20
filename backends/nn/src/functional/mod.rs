//! The fused operators and the stateless functions: one function each, over tensors.
//!
//! A fused operator is a computation the kernel library has one kernel for where a composition of
//! tensor operations would launch several and round between them: a normalization with its row
//! statistics, a product over packed weights, the routed products of a mixture of experts. Each is
//! one function that checks its call and states it as a value of a call type implementing
//! [`common::Fused`], whose two implementations state the same arithmetic on the two kinds of
//! device a tensor is on:
//!
//! - the **CPU device** computes the operator's formula with the tensor library's operations, in
//!   FP32, rounding where the kernel rounds (`Fused::cpu`);
//! - the **device backend** takes the outputs from the context's allocator (`ops::empty`),
//!   states the arguments (`ops::operand`) and calls the operator (`ops::call`), whose kernel the
//!   call's key resolves (`Fused::launch`). Under a meta context the call states the modules it
//!   reaches and computes nothing.
//!
//! `common::compute` is the one place the implementation is chosen, by the device of the call's
//! tensors; mixing devices is refused by the tensor operation or the operand that meets the other
//! device.

mod activation;
mod attention;
pub(crate) mod common;
mod embedding;
mod linear;
mod moe;
mod norm;
mod nvfp4;
mod sampling;
mod sequence;
mod state;

pub use activation::Activation;
pub use attention::dense::{kv_write_, paged_attention};
pub use attention::indexed::{index_scores, indexed_attention};
pub use embedding::embedding;
pub use linear::{WeightOrder, dynamic_scales, linear, linear_dequant, linear_fp8, linear_nvfp4};
pub use moe::{
    EXPANDED_TO_PERMUTED, NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED, PERMUTED_TO_TOKEN,
    SORT_MAPS, TILE_TO_EXPERT, TILE_TO_LIMIT, TOTAL_PADDED_TOKENS, expert_combine, expert_dispatch,
    expert_exchange_fused, gather_dequant_gemm, gather_gemm, gather_gemm_nvfp4, moe_sort,
    moe_unpermute, route_dequant_gemm, route_gemm, route_gemm_nvfp4, topk_softmax,
};
pub use norm::rms_norm;
pub use sampling::{
    argmax, greedy_sample, log_softmax, logits_shape, logprob_gather, logprob_score,
    sampling_from_logits, top_logprobs,
};
pub use sequence::recurrent::{StateAxes, causal_conv1d, gated_delta_rule};
pub use state::commit::slot_commit_;
pub use state::rows::{copy_rows_, place_rows_};
