//! DeepSeek-V4.1 as a package: `DeepseekV41ForCausalLM` (DeepSeek-V4.1-Flash), including
//! two-level sparse indexing, 16-plane compact MXFP8/NVFP4 KV storage, and DSpark 3-layer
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

use hlse::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "DeepseekV41ForCausalLM";

/// Registers the model, its operators' kernels and chat processor for checkpoints of
/// [`ARCHITECTURE`].
pub fn register() {
    kernels::register();
    register::model::<DeepseekV41>(ARCHITECTURE);
    register::processor::<processor::Encoding>(ARCHITECTURE);
}
