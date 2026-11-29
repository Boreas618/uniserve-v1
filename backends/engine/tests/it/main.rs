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

/// A lease of the `bytes` of device memory at `address`, of an owner that keeps nothing.
///
/// # Safety
///
/// The calling test keeps the memory mapped until the copies over the lease completed.
pub(crate) unsafe fn lease_at(address: u64, bytes: usize) -> platform::Lease {
    #[expect(
        clippy::disallowed_methods,
        reason = "a test states the range of memory it holds for the copy"
    )]
    let range = platform::DeviceRange::new(platform::DevicePtr::from_address(address), bytes);
    // SAFETY: forwarded from the caller.
    unsafe { platform::Lease::new(std::sync::Arc::new(()), range) }
}

/// The tests' helper executable as the program a device test's Storage Server runs its Transfer
/// Server from: its `storage-server` command is the executable's own (`tests/helper`).
fn helper() -> storage_server::Program {
    let path = std::path::Path::new(env!("CARGO_BIN_EXE_engine-helper"));
    storage_server::Program::open(path, Vec::new()).unwrap()
}
