//! Built-in media kernels.

mod adaptive_pool;
mod cross_fade;
mod noise;
mod patch;
mod pcm;
mod posterior;
mod rgb;
mod tile_stitch;
mod unpatchify;

use ops::Registry;

pub(crate) fn register(registry: &mut Registry) {
    adaptive_pool::register(registry);
    cross_fade::register(registry);
    noise::register(registry);
    patch::register(registry);
    pcm::register(registry);
    posterior::register(registry);
    rgb::register(registry);
    tile_stitch::register(registry);
    unpatchify::register(registry);
}
