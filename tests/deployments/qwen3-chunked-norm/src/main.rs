//! A deployment of two packages: the dense Qwen3 model, and the kernel package whose
//! `add_rms_norm` traverses a row in chunks of 1024 elements, which every residual-add normalization
//! of the model then calls.

fn main() {
    qwen3::register();
    chunked_rms_norm::register(1024);
}
