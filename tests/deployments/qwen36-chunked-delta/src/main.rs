//! A deployment of two packages: the hybrid Qwen3.6 model, and the kernel package that solves
//! the gated delta rule of a prompt step in chunks of 32 tokens, which every gated delta layer of
//! the model then calls for prefill.

fn main() {
    qwen36::register();
    chunked_gated_delta::register(32);
}
