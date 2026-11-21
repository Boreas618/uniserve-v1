//! Built-in linear kernels.

mod dequant;
mod dynamic_scale;
mod fp8;
pub(crate) mod mxfp8;

use ops::Registry;

pub(crate) fn register(registry: &mut Registry) {
    dequant::register(registry);
    dynamic_scale::register(registry);
    fp8::register(registry);
    mxfp8::register(registry);
}
