//! Built-in numerical kernels, safetensors weight loader (`load/safetensors`), and host storage
//! tier (`Tier: host`) compiled into `hlse-builtins`.

mod attention;
mod core;
mod functional;
mod gemm;
mod indexed;
mod load;
mod media;
mod moe;
mod pixels;
mod primitives;
mod progress;
mod quantized;
mod quantized_moe;
mod recurrent;
mod rows;
mod sampling;
mod speculative;
mod tensor;
mod triton;

pub use attention::{AttentionTactic, register_paged_attention};
pub use core::{CollectiveTactic, register_collective};

/// Registers every built-in kernel.
pub fn register() {
    load::register();
    primitives::register();
    sampling::register();
    progress::register();
    rows::register();
    media::register();
    pixels::register();
    core::register();
    quantized::register();
    quantized_moe::register();
    tensor::register();
    moe::register();
    recurrent::register();
    attention::register();
    indexed::register();
    functional::register();
    speculative::register();
}
