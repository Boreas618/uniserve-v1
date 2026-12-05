//! `platform`'s integration tests.

#![cfg(test)]
// The device boundary's own tests make the addresses its interface takes.
#![allow(
    clippy::disallowed_methods,
    reason = "platform's tests drive the device boundary, where addresses are made"
)]

mod allocator;
mod cupti;
mod gpu;
mod mapping;
mod read_only_mapping;
mod sm_copy;

use std::sync::Arc;

use platform::{DevicePtr, DeviceRange, Keeper, Lease};

/// A lease of the `bytes` of device memory at `address`, of an owner that keeps nothing.
///
/// # Safety
///
/// The calling test keeps the memory mapped until the device ran every copy and fill over the
/// lease (it synchronizes the stream before it drops the memory's owner).
pub(crate) unsafe fn at(address: u64, bytes: usize) -> Lease {
    let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
    // SAFETY: forwarded from the caller.
    unsafe { Lease::new(Arc::new(()), range) }
}

/// A lease of the `bytes` of page-locked host memory at `address`, of an owner that keeps
/// nothing.
///
/// # Safety
///
/// As [`at`], and the memory is page-locked for as long.
pub(crate) unsafe fn locked(address: u64, bytes: usize) -> Lease {
    let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
    // SAFETY: forwarded from the caller.
    unsafe { Lease::page_locked(Arc::new(()), range) }
}

/// The leases of copies and fills a test records into a graph, which the test keeps until the
/// graph's last launch was synchronized.
#[derive(Default)]
pub(crate) struct Kept(pub(crate) Vec<Lease>);

// SAFETY: each test drops its `Kept` only after it synchronized every launch of the graphs it
// captured.
unsafe impl Keeper for Kept {
    fn keep(&mut self, lease: Lease) -> platform::Result<()> {
        self.0.push(lease);
        Ok(())
    }
}
