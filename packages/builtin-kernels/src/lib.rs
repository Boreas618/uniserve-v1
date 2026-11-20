//! Built-in numerical kernels, safetensors weight loader (`load/safetensors`), and host storage
//! tier (`Tier: host`) compiled into `uniserve-builtins` (`specs/core.md` §5.1, §7).

mod core;
mod functional;
mod indexed;
mod load;
mod moe;
mod recurrent;
mod speculative;
mod tensor;
mod triton;

/// Registers every built-in kernel and the built-in `"host"` storage tier.
pub fn register() {
    load::register();
    core::register();
    tensor::register();
    moe::register();
    recurrent::register();
    indexed::register();
    functional::register();
    speculative::register();
}
