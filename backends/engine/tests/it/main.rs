//! Consolidated integration test binary for `engine`.

#![cfg(test)]
#![allow(clippy::unwrap_used)]

mod capture_costs;
mod device;
mod dual_registrations;
mod graph_pool;
mod graphs_device;
mod http_handler_wasm;
mod memory;
mod meta_forward;
mod obligations;
mod pixels_device;
mod routed_device;

/// The tests' helper executable as the program a device test's Storage Server runs its Transfer
/// Server from: its `storage-server` command is the executable's own (`tests/helper`).
fn helper() -> storage_server::Program {
    let path = std::path::Path::new(env!("CARGO_BIN_EXE_engine-helper"));
    storage_server::Program::open(path, Vec::new()).unwrap()
}
