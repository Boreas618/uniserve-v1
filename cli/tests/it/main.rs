//! The `evoserve` executable's integration tests: its commands run as the
//! processes they start.

#![cfg(test)]

mod architecture;
mod engine;
mod handoff;
mod media;
mod nodes;
mod readiness;
mod sysroot;
