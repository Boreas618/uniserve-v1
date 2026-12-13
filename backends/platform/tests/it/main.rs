//! `platform`'s integration tests.

#![cfg(test)]

mod allocator;
mod cupti;
mod gpu;
mod mapping;
mod read_only_mapping;
mod sm_copy;

use std::sync::Arc;
use std::thread::{Builder, JoinHandle};

use platform::{Admission, Background, DeviceRange, Keeper, Lease};

/// [`std::thread::spawn`] for a test thread whose work holds a capability admitted at once: the
/// work maps, captures or waits for devices as background work does ([`Background`]).
pub(crate) fn spawn_background<F, T>(work: F) -> JoinHandle<T>
where
    F: FnOnce(&Background) -> T + Send + 'static,
    T: Send + 'static,
{
    platform::background::spawn(Builder::new(), Admission::Immediate, work)
        .expect("the operating system starts a thread")
}

/// A lease of the `bytes` from byte `offset` of `owner`'s device memory, as the owner states its
/// range, of a lender that keeps nothing.
///
/// # Safety
///
/// The calling test keeps `owner` alive until the device ran every copy and fill over the lease
/// (it synchronizes the stream before it drops the owner).
///
/// # Panics
///
/// When those bytes do not lie in the owner's range.
pub(crate) unsafe fn at<'a, O: ?Sized>(owner: &'a O, offset: usize, bytes: usize) -> Lease
where
    DeviceRange: From<&'a O>,
{
    let range = DeviceRange::from(owner).slice(offset, bytes).unwrap();
    // SAFETY: forwarded from the caller.
    unsafe { Lease::new(Arc::new(()), range) }
}

/// A lease of the `bytes` from byte `offset` of `owner`'s page-locked host memory, as the owner
/// states its range, of a lender that keeps nothing.
///
/// # Safety
///
/// As [`at`], and the memory is page-locked for as long.
///
/// # Panics
///
/// As [`at`].
pub(crate) unsafe fn locked<'a, O: ?Sized>(owner: &'a O, offset: usize, bytes: usize) -> Lease
where
    DeviceRange: From<&'a O>,
{
    let range = DeviceRange::from(owner).slice(offset, bytes).unwrap();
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
