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

mod attention;
mod conv;
mod element;
mod fp4;
mod frame;
mod gemm;
mod linear;
mod media;
mod moe;
mod sequence;

mod raster;
mod strided;
#[cfg(test)]
mod testing;
mod triton;

pub use sequence::range_marker;

use std::sync::Arc;

use ops::Registry;

/// The name this package registers its kernels under.
pub const PACKAGE: &str = "kernels";

/// Registers every built-in kernel in `registry`.
pub fn register(registry: &mut Registry) {
    attention::register(registry);
    conv::register(registry);
    element::register(registry);
    fp4::register(registry);
    frame::register(registry);
    gemm::register(registry);
    linear::register(registry);
    media::register(registry);
    moe::register(registry);
    sequence::register(registry);
}

/// Makes the built-in kernels the process's base registry, every module keyed for `build`: what
/// each generation the process makes from now on resolves its calls in ([`ops::set_base`]).
pub fn install(build: Option<Arc<compile::Build>>) {
    let mut registry = Registry::new();
    register(&mut registry);
    ops::set_base(Arc::new(registry), build);
}
