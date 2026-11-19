//! A deployment of one package: the hybrid Qwen3.6 model with its drafter, registered for
//! checkpoints of `Qwen3_5MoeForConditionalGeneration`.

fn main() {
    qwen36_mtp::register();
}
