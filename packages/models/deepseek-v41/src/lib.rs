//! DeepSeek-V4.1 as a package: `DeepseekV41ForCausalLM` (DeepSeek-V4.1-Flash), including
//! two-level 128K sparse indexing, 16-plane compact MXFP8/NVFP4 KV storage, and DSpark 3-layer
//! speculative drafting (`mtp.{0,1,2}`), whose drafts the base's acceptance verifies.

pub mod attention;
pub mod config;
pub mod dspark;
pub mod engram;
pub mod hyper;
pub mod kernels;
pub mod linear;
mod model;
pub mod moe;
pub mod processor;

pub use config::Config;
pub use model::{DeepseekV41, DeepseekV41State};

use evoserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "DeepseekV41ForCausalLM";

/// Registers the model, its operators' kernels and chat processor.
pub fn register() {
    register_for(ARCHITECTURE);
}

/// Registers DeepSeek-V4.1 under `architecture`.
pub fn register_for(architecture: &str) {
    kernels::register();
    register::model::<DeepseekV41>(architecture);
    register::processor::<processor::Encoding>(architecture);
}
