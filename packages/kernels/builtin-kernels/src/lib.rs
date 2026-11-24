//! Built-in numerical kernels, safetensors weight loader (`load/safetensors`), and host storage
//! tier (`Tier: host`) compiled into `evoserve-builtins`.

mod attention;
mod core;
mod functional;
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
mod tensor;
mod triton;

/// Registers every built-in kernel and the built-in `"host"` storage tier.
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
}
