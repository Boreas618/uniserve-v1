//! Built-in linear kernels.

mod dequant;
mod dynamic_scale;
mod embedding;
mod fp8;
mod logits;
mod sampler;

use ops::Registry;

pub(crate) fn register(registry: &mut Registry) {
    dequant::register(registry);
    dynamic_scale::register(registry);
    embedding::register(registry);
    fp8::register(registry);
    logits::register(registry);
    sampler::register(registry);
}
