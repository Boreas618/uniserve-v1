//! Unmapped VMM physical allocations (`cuMemCreate`) and per-device created-byte accounting.

use std::os::fd::OwnedFd;
use std::sync::Arc;

use super::handle::{HandleType, ShareableHandle, allocation_granularity};
use crate::Background;
use crate::context::DeviceState;
use crate::driver::driver;
use crate::sys::cuda as sys;
use crate::{DeviceId, Error, PrimaryContext, Result, reclaim};

/// The bytes of VMM physical allocations this process created via `cuMemCreate` on `device` and
/// keeps the creating handles of (`PhysicalAllocation`, `DeviceAllocation`, `SlabPool`, and
/// `VirtualPool`/`Allocator` graph pools), which NVML counts among the process's device storage:
/// driver-owned process bytes are NVML's figure less `created_bytes` and `nvml_counted_bytes`.
pub fn created_bytes(device: DeviceId) -> u64 {
    crate::context::device_state(device).created_bytes()
}

/// The creating handle of a physical allocation (`cuMemCreate`), held apart
/// from every virtual mapping and from every CUDA context.
///
/// Only the creator exports a fabric handle of an allocation, and that handle
/// imports on another host of the NVLink fabric only while the creating handle
/// lives: releasing it, or the creator's exit, makes every later import fail
/// although the storage lives on through its POSIX descriptor. Holding the
/// creating handle keeps the fabric export importable while addresses are
/// remapped, or while another process (a Storage Server) retains the storage.
///
/// The value holds no primary context: the driver keeps the allocation, and
/// its fabric export importable, while the creator's contexts are released,
/// and NVML then lists the creator on no GPU. While the creator holds a
/// context on the allocation's GPU, NVML counts the allocation among the
/// creator's device storage ([`created_bytes`]).
///
/// Dropping queues `cuMemRelease`, which needs no current context, to the
/// [`crate::reclaim`]er; [`Self::release`] releases it at once.
pub struct PhysicalAllocation {
    /// Per-device state that accounted this allocation's `created_bytes`, retained so deferred
    /// drops on `cuda-reclaim` decrement the exact owning state.
    state: Arc<DeviceState>,
    /// The creating handle; `None` once taken into a batched teardown
    /// ([`Self::take_created`]).
    handle: Option<u64>,
    /// The allocation's length, counted in `state.created_bytes()` while the handle is held.
    bytes: usize,
    fabric: Option<[u8; 64]>,
}

impl PhysicalAllocation {
    /// The size unit of storage [`Self::create`] makes on `device`: a length
    /// that is a multiple of it exports a POSIX descriptor and, where the
    /// device makes fabric-exportable storage ([`HandleType::probe`]), a
    /// fabric handle.
    ///
    /// # Errors
    ///
    /// Fails when the driver reports no granularity.
    pub fn granularity(background: &Background, device: DeviceId) -> Result<usize> {
        let descriptor = HandleType::Descriptor.granularity(device)?;
        let probed = HandleType::probe(background, device)?.granularity(device)?;
        // Both are powers of two, so the larger is a multiple of the other.
        Ok(descriptor.max(probed))
    }

    /// Creates `bytes` of device storage on `device`, unmapped, and returns
    /// its creating handle with its POSIX descriptor, which another process
    /// maps and a Storage Server retains. The storage is fabric-exportable
    /// where the device makes such storage and `bytes` is a multiple of its
    /// fabric granularity ([`Self::fabric_handle`]). The device's primary
    /// context is current for the creation alone and retained by nothing
    /// after it.
    ///
    /// # Errors
    ///
    /// Fails when `bytes` is not a positive multiple of the descriptor
    /// granularity, or the driver refuses.
    pub fn create(
        background: &Background,
        device: DeviceId,
        bytes: usize,
    ) -> Result<(Self, OwnedFd)> {
        let local = crate::memory::private::lock_device_window(background, device);
        Self::create_with_lock(background, device, bytes, &local)
    }

    /// Creates `bytes` of process-local unexported physical storage on `device`
    /// (`CU_MEM_HANDLE_TYPE_NONE`), consuming no POSIX file descriptor or fabric export.
    ///
    /// Used by in-process slab pools that map handles exclusively into this process's
    /// [`crate::DualMapping`] reservations. Counted in [`created_bytes`] while held so NVML
    /// window accounting stays aligned.
    pub(crate) fn create_private(
        background: &Background,
        device: DeviceId,
        bytes: usize,
    ) -> Result<Self> {
        let granularity =
            allocation_granularity(device, sys::CU_MEM_HANDLE_TYPE_NONE, "private allocations")?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "private physical allocation of {bytes} bytes is not a positive multiple of the \
                 {granularity}-byte granularity"
            )));
        }
        let properties =
            sys::CUmemAllocationProp::device(device.handle()?, sys::CU_MEM_HANDLE_TYPE_NONE);
        let _local = crate::memory::private::lock_device_window(background, device);
        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let mut handle = 0;
        {
            let op = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
            driver.check(
                // SAFETY: the driver reads the borrowed properties and writes one fresh handle.
                unsafe { driver.mem_create(&op, &mut handle, bytes, &properties, 0) },
                "cuMemCreate",
            )?;
        }
        let state = Arc::clone(context.state());
        state.add_created_bytes(bytes);
        Ok(Self {
            state,
            handle: Some(handle),
            bytes,
            fabric: None,
        })
    }

    /// Creates `bytes` of device storage on `device` while the caller already holds
    /// `device`'s process-local window lock (`lock_device_window`), avoiding re-entrant locking
    /// on paths like [`crate::DualMapping::create_segment`].
    pub(crate) fn create_with_lock(
        background: &Background,
        device: DeviceId,
        bytes: usize,
        _window: &crate::memory::private::DeviceWindow,
    ) -> Result<(Self, OwnedFd)> {
        let granularity = HandleType::Descriptor.granularity(device)?;
        if bytes == 0 || !bytes.is_multiple_of(granularity) {
            return Err(Error::invalid(format!(
                "created storage of {bytes} bytes is not a positive multiple of the \
                 {granularity}-byte granularity"
            )));
        }
        let fabric = HandleType::probe(background, device)? == HandleType::Fabric
            && bytes.is_multiple_of(HandleType::Fabric.granularity(device)?);
        let mut handle_types = sys::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        if fabric {
            handle_types |= sys::CU_MEM_HANDLE_TYPE_FABRIC;
        }
        let properties = sys::CUmemAllocationProp::device(device.handle()?, handle_types);

        let context = PrimaryContext::retain(device)?;
        let _guard = context.enter()?;
        let driver = driver()?;
        let mut handle = 0;
        // Caller holds `_window`, keeping `cuMemCreate` + `add_created_bytes` atomic against
        // in-process NVML window sampling so `nvml - created_bytes` never observes an uncounted
        // handle.
        {
            let op = crate::driver_gate::enter_driver_op(background, "cuMemCreate");
            driver.check(
                // SAFETY: the driver reads the borrowed properties and writes one
                // handle to the local `handle`.
                unsafe { driver.mem_create(&op, &mut handle, bytes, &properties, 0) },
                "cuMemCreate",
            )?;
        }
        let state = Arc::clone(context.state());
        state.add_created_bytes(bytes);
        // From here on dropping `created` releases the handle, on every error
        // path as well.
        let mut created = Self {
            state,
            handle: Some(handle),
            bytes,
            fabric: None,
        };

        let ShareableHandle::Descriptor(descriptor) =
            ShareableHandle::export(background, handle, HandleType::Descriptor)?
        else {
            return Err(Error::invalid(
                "a descriptor export returned a fabric handle",
            ));
        };
        if fabric
            && let ShareableHandle::Fabric(exported) =
                ShareableHandle::export(background, handle, HandleType::Fabric)?
        {
            created.fabric = Some(exported);
        }
        Ok((created, descriptor))
    }

    pub fn device(&self) -> DeviceId {
        self.state.device()
    }

    /// The allocation's length in bytes.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the allocation holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Exports a POSIX file descriptor referencing this physical allocation while its creating
    /// handle is still held.
    pub fn export_descriptor(&self, background: &Background) -> Result<OwnedFd> {
        let handle = self
            .handle
            .ok_or_else(|| Error::invalid("physical allocation handle was already released"))?;
        match ShareableHandle::export(background, handle, HandleType::Descriptor)? {
            ShareableHandle::Descriptor(descriptor) => Ok(descriptor),
            ShareableHandle::Fabric(_) => Err(Error::invalid(
                "a descriptor export returned a fabric handle",
            )),
        }
    }

    /// The fabric handle the allocation exported, when it is
    /// fabric-exportable: another host of the NVLink fabric imports it while
    /// this value lives.
    pub fn fabric_handle(&self) -> Option<[u8; 64]> {
        self.fabric
    }

    /// Releases the creating handle on the calling thread (`cuMemRelease`)
    /// rather than queueing it to the [`crate::reclaim`]er as a drop does:
    /// once this returns, the allocation's physical storage has left the
    /// device unless another handle, mapping or descriptor of it still lives
    /// elsewhere. The calling thread must not be capturing a CUDA graph in
    /// global mode.
    ///
    /// # Errors
    ///
    /// Fails when the driver refuses the release; the handle is given up
    /// either way.
    pub fn release(mut self, background: &Background) -> Result<()> {
        let (handle, bytes, state) = self.take_created();
        let Some(handle) = handle else {
            return Ok(());
        };
        let driver = driver()?;
        // Serialize `cuMemRelease` + `sub_created_bytes` against in-process NVML window sampling
        // on the exact originating `DeviceEntry` so `nvml.process_storage(device) -
        // created_bytes(device)` never skews mid-release even if called cross-thread.
        let _local = crate::memory::private::lock_device_window_entry(background, state.private());
        let released = {
            let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
            // SAFETY: the creating handle is this value's own reference, taken out
            // above so that the drop releases nothing more; `cuMemRelease` needs no
            // current context.
            driver.check(unsafe { driver.mem_release(&op, handle) }, "cuMemRelease")
        };
        // As in the drop, the count follows the release attempt so that it
        // stays aligned with NVML.
        state.sub_created_bytes(bytes);
        released
    }

    /// The raw creating `CUmemGenericAllocationHandle` while still owned here.
    pub(crate) fn raw_handle(&self) -> Option<u64> {
        self.handle
    }

    /// Takes the creating handle, its `created_bytes` count, and the owning [`DeviceState`] out of
    /// this allocation so the caller can release it synchronously or fold it into a batched range
    /// teardown without relying on thread-local device-table lookups on `cuda-reclaim`.
    pub(super) fn take_created(&mut self) -> (Option<u64>, usize, Arc<DeviceState>) {
        let handle = self.handle.take();
        let bytes = if handle.is_some() { self.bytes } else { 0 };
        (handle, bytes, Arc::clone(&self.state))
    }

    /// Constructs a synthetic [`PhysicalAllocation`] bound to the active [`DeviceState`] for
    /// pure-CPU tests (no CUDA driver calls); callers must disarm its handle before drop.
    #[cfg(test)]
    pub(super) fn synthetic_for_test(device: DeviceId, raw: u64, bytes: usize) -> Self {
        let state = crate::context::device_state(device);
        state.add_created_bytes(bytes);
        Self {
            state,
            handle: Some(raw),
            bytes,
            fabric: None,
        }
    }
}

impl Drop for PhysicalAllocation {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        if reclaim::discarding() {
            return;
        }
        let state = Arc::clone(&self.state);
        let bytes = self.bytes;
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let driver = driver()?;
            let released = {
                let op = crate::driver_gate::enter_driver_op(background, "cuMemRelease");
                // SAFETY: the creating handle is this value's own reference,
                // released once; `cuMemRelease` needs no current context.
                driver.check(unsafe { driver.mem_release(&op, handle) }, "cuMemRelease")
            };
            // As in `VirtualRange`'s teardown, the count follows the release
            // attempt so that it stays aligned with NVML.
            state.sub_created_bytes(bytes);
            released
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::TestDeviceScope;

    #[test]
    fn create_with_lock_and_reclaim_flush_never_self_deadlock_under_device_window() {
        crate::background::run(crate::Admission::Immediate, |background| {
            use std::sync::mpsc;
            use std::time::Duration;

            let scope = TestDeviceScope::new();
            let _entered = scope.enter();
            let device = DeviceId(0);
            let guard = crate::memory::private::lock_device_window(background, device);

            // Mirrors `DualMapping::create_segment`: calling `create_with_lock` while already holding
            // `lock_device_window` must reach validation/driver check without re-acquiring the
            // non-reentrant window mutex.
            let err = PhysicalAllocation::create_with_lock(background, device, 0, &guard);
            assert!(err.is_err());

            // Mirrors `TransferContext::retain`: flushing deferred drops while holding
            // `lock_device_window` must complete without deadlocking against the reclaim worker.
            crate::reclaim::flush(background).unwrap();

            // Another thread attempting to lock the same device window must not enter until `guard`
            // drops. Verify mutual exclusion via a shared atomic flag checked inside the critical
            // section rather than a negative timed sleep.
            let held = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            let (started_tx, started_rx) = mpsc::channel();
            let (entered_tx, entered_rx) = mpsc::channel();
            let waiter_scope = scope.clone();
            let waiter_held = std::sync::Arc::clone(&held);
            let waiter = crate::background::spawn_immediate(move |background| {
                let _waiter_entered = waiter_scope.enter();
                let _ = started_tx.send(());
                let _other = crate::memory::private::lock_device_window(background, device);
                let saw_held = waiter_held.load(std::sync::atomic::Ordering::Acquire);
                let _ = entered_tx.send(saw_held);
            });
            started_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("waiter thread did not start");
            assert!(
                entered_rx.try_recv().is_err(),
                "second thread entered device window while first guard was still held"
            );
            held.store(false, std::sync::atomic::Ordering::Release);
            drop(guard);
            let saw_held = entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("second thread did not acquire device window after guard dropped");
            assert!(
                !saw_held,
                "second thread observed first guard still held inside device window"
            );
            waiter.join().unwrap();
        })
    }
}
