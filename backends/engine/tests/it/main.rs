//! Consolidated integration test binary for `engine`.

#![cfg(test)]

mod capture_costs;
mod device;
mod dual_registrations;
mod graph_pool;
mod graphs_device;
mod http_handler_wasm;
mod memory;
mod meta_forward;
// Every case replays thousands of interleavings, which a build without optimization takes tens of
// minutes over: the scheduler model's suite runs them with optimization and the crate's
// `verification` feature (`tools/verification/scheduler/model.toml`, `just verify-obligations`).
#[cfg(feature = "verification")]
mod obligations;
mod pixels_device;
mod routed_device;

/// The body of this test binary's supervisor shell (`service::shell::testing`), which starts
/// every Transfer Server child a device test's Storage Server runs.
#[test]
fn supervisor_shell() {
    service::shell::testing::entry();
}

/// The tests' helper executable as the program a device test's Storage Server runs its Transfer
/// Server from: its `storage-server` command is the executable's own (`tests/helper`).
fn helper() -> storage_server::Program {
    service::shell::testing::install("supervisor_shell");
    let path = std::path::Path::new(env!("CARGO_BIN_EXE_engine-helper"));
    storage_server::Program::open(path, Vec::new()).unwrap()
}
