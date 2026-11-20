//! Built-in element kernels.

mod activation;
mod activation1d;
mod cast;
mod channel_affine;
mod elementwise;
mod fill;
mod modulation;
mod norm;
mod reduce;
mod residual;
mod snake;

use ops::Registry;

pub(crate) fn register(registry: &mut Registry) {
    activation::register(registry);
    activation1d::register(registry);
    cast::register(registry);
    channel_affine::register(registry);
    elementwise::register(registry);
    fill::register(registry);
    modulation::register(registry);
    norm::register(registry);
    reduce::register(registry);
    residual::register(registry);
    snake::register(registry);
}
