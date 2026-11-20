//! A deployment of two packages: the hybrid Qwen3.6 model, and the representation that loads its
//! BF16 weights as FP16 and multiplies with them, so the model computes in FP16.

fn main() {
    qwen36::register();
    f16_weights::register();
}
