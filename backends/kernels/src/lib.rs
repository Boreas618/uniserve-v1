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
mod fp4;
mod gemm;
mod linear;

#[cfg(test)]
mod testing;
mod triton;

use std::sync::Arc;

use ops::Registry;

/// The name this package registers its kernels under.
pub const PACKAGE: &str = "kernels";

/// Registers every built-in kernel in `registry`.
pub fn register(registry: &mut Registry) {
    attention::register(registry);
    fp4::register(registry);
    gemm::register(registry);
    linear::register(registry);
}

/// Makes the built-in kernels the process's base registry, every module keyed for `build`: what
/// each generation the process makes from now on resolves its calls in ([`ops::set_base`]).
pub fn install(build: Option<Arc<compile::Build>>) {
    let mut registry = Registry::new();
    register(&mut registry);
    ops::set_base(Arc::new(registry), build);
}
