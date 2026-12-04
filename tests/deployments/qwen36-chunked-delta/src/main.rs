//! A deployment of two packages: the hybrid Qwen3.6 model, and the kernel package that computes
//! the gated delta layer of a prompt step with its rule solved in chunks of 32 tokens, which
//! every gated delta layer of the model then launches for prefill.

fn main() {
    qwen36::register();
    chunked_gated_delta::register(32);
}
