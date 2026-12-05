//! The storage server's integration tests, through its client.

#![cfg(test)]

mod claim;
mod directory;
mod handoff;
mod hosts;
mod peers;
mod quotas;
mod remote;
mod server;
mod sessions;
mod succession;
mod trace;
mod transfer;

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

/// How long a test waits for the server's response, completion or event before it fails: a bound
/// on a test that would otherwise hang, far above what any of them takes.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);
