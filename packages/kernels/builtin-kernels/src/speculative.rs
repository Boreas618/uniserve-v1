//! Built-in speculative decoding acceptance (`Accept`) compiled into `uniserve-builtins`.
//!
//! Delegates directly to the standalone [`accept`] kernel package so built-in deployments and
//! hot-swappable acceptance overrides share a single Triton source and launch implementation.

pub(crate) fn register() {
    accept::register();
}
