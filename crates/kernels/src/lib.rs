//! The built-in kernel package: one kernel of the CUDA backend for every operator `ops` declares.
//!
//! A kernel is an implementation of an operator ([`ops::Kernel`]): its `launch` checks a call's
//! arguments, names the source it compiles and the constants the arguments fix, finds the module
//! through the cache ([`ops::compute::module`]) and launches it ([`ops::compute::launch`]). Each
//! source lies beside its kernel in this crate, compiled in with `include_str!`; what several
//! sources import (the dependent-launch prologue, the strided-operand arithmetic) is the compile
//! environment's library `uniserve_kernels`, whose digest every key carries.
//!
//! [`register`] registers every kernel at its operator's name, so a package registered after it
//! covers a built-in kernel at any path it registers.

#[cfg(test)]
mod headers;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod testing;
mod strided;
mod triton;

mod activation;
mod activation1d;
mod adaptive_pool;
mod attention;
mod block_copy;
mod cast;
mod channel_affine;
mod commit;
mod conv;
mod copy_block;
mod copy_strided;
mod cross_fade;
mod dynamic_scale;
mod elementwise;
mod embedding;
mod fill;
mod fp4;
mod fp8;
mod frame;
mod gemm;
mod index;
mod kv;
mod logits;
mod modulation;
mod moe;
mod noise;
mod norm;
mod patch;
mod pcm;
mod position;
mod posterior;
mod range_marker;
mod recurrent;
mod reduce;
mod residual;
mod rgb;
mod rope;
mod rows;
mod sampler;
mod snake;
mod tile_stitch;
mod transpose;
mod unpatchify;
mod vsa;


use std::sync::Arc;

use ops::Registry;

/// The name this package registers its kernels under.
pub const PACKAGE: &str = "kernels";

/// Registers every built-in kernel in `registry`.
pub fn register(registry: &mut Registry) {
    activation::register(registry);
    activation1d::register(registry);
    adaptive_pool::register(registry);
    attention::register(registry);
    block_copy::register(registry);
    cast::register(registry);
    channel_affine::register(registry);
    commit::register(registry);
    conv::register(registry);
    copy_block::register(registry);
    copy_strided::register(registry);
    cross_fade::register(registry);
    dynamic_scale::register(registry);
    elementwise::register(registry);
    embedding::register(registry);
    fill::register(registry);
    fp4::register(registry);
    fp8::register(registry);
    frame::register(registry);
    gemm::register(registry);
    index::register(registry);
    kv::register(registry);
    logits::register(registry);
    modulation::register(registry);
    moe::register(registry);
    noise::register(registry);
    norm::register(registry);
    patch::register(registry);
    pcm::register(registry);
    position::register(registry);
    posterior::register(registry);
    range_marker::register(registry);
    recurrent::register(registry);
    reduce::register(registry);
    residual::register(registry);
    rgb::register(registry);
    rope::register(registry);
    rows::register(registry);
    sampler::register(registry);
    snake::register(registry);
    tile_stitch::register(registry);
    transpose::register(registry);
    unpatchify::register(registry);
    vsa::register(registry);
}

/// Makes the built-in kernels the process's base registry, every module keyed for `build`: what
/// each generation the process makes from now on resolves its calls in ([`ops::set_base`]).
pub fn install(build: Option<Arc<compile::Build>>) {
    let mut registry = Registry::new();
    register(&mut registry);
    ops::set_base(Arc::new(registry), build);
}
