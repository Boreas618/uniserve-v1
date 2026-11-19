//! What a main process loads: the built-in kernel package as the base registry and the compile
//! jobs of the modules its profile runs name ([`kernels`]), and the scheduling policy's module,
//! resolved at the Build Server ([`load`]).

pub(crate) mod kernels;
pub mod load;
