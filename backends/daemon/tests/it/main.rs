//! The daemon's integration tests: daemons in this process, and in one
//! process of their own, driven over the process interface as engines drive
//! them, with real child processes.

#![cfg(test)]
#![forbid(unsafe_code)]

mod nodes;
mod supervision;
mod support;
mod waits;

/// The body of this test binary's supervisor shell (`service::shell::testing`), which starts
/// every process the in-process daemons supervise, as a node's shell does.
#[test]
fn supervisor_shell() {
    service::shell::testing::entry();
}

/// Starts a daemon as `Daemon::start` does, under this test process's supervisor shell.
fn start(
    options: daemon::DaemonOptions,
    join: Option<service::Listener>,
) -> anyhow::Result<daemon::Daemon> {
    service::shell::testing::install("supervisor_shell");
    daemon::Daemon::start(options, join)
}
