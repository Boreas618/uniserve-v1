//! A deployment of one package: the Qwen3 model, registered for checkpoints of
//! `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM`.

fn main() {
    qwen3::register();
}
