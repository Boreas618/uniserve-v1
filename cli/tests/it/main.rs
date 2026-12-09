//! The `hlse` executable's integration tests: its commands run as the
//! processes they start.

#![cfg(test)]
// Integration tests spawn `hlse` binaries, create temporary deployment fixtures, and inspect live
// sockets directly; production CLI code in `cli/src/` obeys the disallowed-OS-calls policy via
// `service`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

mod architecture;
mod engine;
mod handoff;
mod media;
mod nodes;
mod readiness;
mod sysroot;

/// The body of this test binary's supervisor shell (`service::shell::testing`), which starts
/// every child a test's server runs, as a node's shell does.
#[test]
fn supervisor_shell() {
    service::shell::testing::entry();
}

/// Runs this test process under its supervisor shell.
pub(crate) fn shell() {
    service::shell::testing::install("supervisor_shell");
}
