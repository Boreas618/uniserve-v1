//! The options of a deployment, as the root package states them.

use serde::{Deserialize, Serialize};

/// The options packages read. Their names and meanings are the base's, the names of vLLM's and
/// SGLang's options; the root package states their values under `[package.metadata.uniserve]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Options {
    pub model: String,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub max_running_requests: u32,
    pub chunked_prefill_size: u32,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
}
