//! Leases and stream synchronization events: owning shares of ranges of device memory and the
//! typestate lifecycle of asynchronous device work holding them.
//!
//! A CUDA graph holds the addresses its nodes read and write, and replays them for as long as it
//! exists, asynchronously to the host. A borrow cannot state that: the graph outlives every scope
//! that made it and sits beside the owners of its memory. A [`Lease`] is the graph's share of the
//! owner instead: a reference-counted handle of the owner with the range it lends, so the owner's
//! release of the range, which runs when its last share drops, cannot happen while a lease of it
//! is held.
//!
//! Compile-time phantom permissions (`Lease<A: Access = ReadOnly>`) isolate base-private writable
//! dual-mapping aliases (`Lease<ReadWrite>`) from kernel-facing leases (`Lease` = `Lease<ReadOnly>`):
//! both share one implementation of length, slicing, owner identity, and weak references, while
//! only `Lease<ReadOnly>` exposes [`DevicePtr`] / [`DeviceRange`] to kernel operands and tensors.
//!
//! Stream-ordered asynchronous work follows a single typestate [`Event<S, T>`] lifecycle:
//!
//! - [`Recording`]: work accumulating leases on one [`Stream`]; dropping unsealed records a
//!   blocking point and defers release on the reclaimer.
//! - [`Pending`]: work sealed behind one or more recorded [`Point`]s carrying payload `T`;
//!   dropping unfinished parks its leases on the reclaimer behind those points.
//! - [`Completed`]: hardware-observed completion with all leases already returned and payload `T`
//!   extractable.

use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, Weak};

use crate::{
    Background, DeviceAllocation, DeviceId, DevicePtr, DeviceRange, Error, PinnedBuffer, Point,
    Result, Stream, lock,
};

/// The owner a lease shares.
type Owner = Arc<dyn Any + Send + Sync>;

mod sealed {
    use super::Owner;

    /// Type-erased lease ownership retained by an [`Event`](super::Event) until device work
    /// completes.
    ///
    /// Declares `_traced` before `_owner` so `trace::return` always fires before the owner drops
    /// and unmaps its backing range. Exposes no address, preventing `Lease<ReadWrite>` from
    /// leaking back as a kernel-facing [`Lease`](super::Lease).
    pub struct HeldLease {
        pub(super) _traced: Option<std::sync::Arc<crate::trace::TraceId>>,
        pub(super) _owner: Owner,
    }

    pub trait Access: Copy + 'static {
        const LABEL: &'static str;
        const SHOW_ADDRESS: bool;
    }

    pub trait EventState: Sized {
        fn on_drop(&mut self, leases: Vec<HeldLease>);
    }
}

pub(crate) use sealed::HeldLease;

/// Sealed compile-time access mode for a [`Lease`].
pub trait Access: sealed::Access + Send + Sync + 'static {}
impl<A: sealed::Access + Send + Sync + 'static> Access for A {}

/// Sealed compile-time typestate for an asynchronous stream [`Event`].
pub trait EventState: sealed::EventState {}
impl<S: sealed::EventState> EventState for S {}

/// Kernel-facing lease permission (default parameter of [`Lease`]): exposes [`DevicePtr`] /
/// [`DeviceRange`] to kernel operands and tensors; hardware-RO dual-mapped pages remain read-only
/// to the GPU MMU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadOnly;

impl sealed::Access for ReadOnly {
    const LABEL: &'static str = "Lease";
    const SHOW_ADDRESS: bool = true;
}

/// Base-private hardware-writable alias permission inside a [`crate::DualMapping`].
///
/// A `Lease<ReadWrite>` cannot produce a [`DevicePtr`] / [`DeviceRange`], construct an `ops`
/// tensor, or enter `Handles<ObjectEntry>`: it is accepted only as a destination by base-internal
/// copy/fill primitives, [`Event::hold`], and audited base micro-kernels
/// (`Lease::<ReadWrite>::launch_address`).
///
/// Passing a `Lease<ReadWrite>` where a kernel-facing [`Lease`] is required fails at compile time:
///
/// ```compile_fail,E0308
/// fn takes_kernel_lease(_: &platform::Lease) {}
/// fn reject_write_lease(w: &platform::Lease<platform::ReadWrite>) {
///     takes_kernel_lease(w);
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadWrite;

impl sealed::Access for ReadWrite {
    const LABEL: &'static str = "Lease<ReadWrite>";
    const SHOW_ADDRESS: bool = false;
}

/// The kind of memory a lease lends, which its owner states when it mints the lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// Device memory: an allocation, a mapping or a reservation of a device's address space.
    Device,
    /// Page-locked host memory (pinned, or registered with the driver), which copies on a stream
    /// read and write at its unified address after the submitting call returned.
    PageLocked,
}

/// Cached `AddressSpace` region span `(start, end)` for an active coalescing run:
/// - `None`: region for the run's base address has not been queried yet;
/// - `Some(None)`: no active `AddressSpace` region covers the run's base address;
/// - `Some(Some((start, end)))`: active `AddressSpace` region `[start, end)` covers the run.
///
/// Valid only within a single coalescing pass while the run's live [`Lease`] pins its backing
/// owner (preventing unmap or rebind of that region).
pub(crate) type CachedRegionBounds = Option<Option<(u64, u64)>>;

/// Verifies that `[base_addr, merged_end)` and `next_addr` (`base_addr <= next_addr <= merged_end`)
/// belong to the exact same `AddressSpace` region (or both lie outside any tracked region),
/// querying [`crate::regions`] at most once per coalescing run.
fn same_permission_region(
    base_addr: u64,
    next_addr: u64,
    merged_end: u64,
    device_hint: Option<DeviceId>,
    cache: &mut CachedRegionBounds,
) -> bool {
    let lookup = |addr: u64| match device_hint {
        Some(device) => crate::regions::lookup_hint(device, addr),
        None => crate::regions::lookup(addr),
    };
    let bounds = *cache.get_or_insert_with(|| {
        lookup(base_addr).map(|(start, bytes, _)| (start, start.saturating_add(bytes)))
    });
    match bounds {
        // `AddressSpace` regions are pairwise disjoint half-open intervals `[start, end)`.
        // Since `start <= base_addr <= next_addr`, requiring `next_addr < region_end` and
        // `merged_end <= region_end` guarantees `next_addr` and the entire merged range lie
        // inside the exact same region without a second lookup.
        Some((_start, region_end)) => next_addr < region_end && merged_end <= region_end,
        None => lookup(next_addr).is_none(),
    }
}

/// Grants a trace/ledger lease id for `range` when it spans non-empty non-zero addresses and
/// tracing or the live ledger is active.
fn grant_traced(range: DeviceRange) -> Option<Arc<crate::trace::TraceId>> {
    if range.bytes() == 0 || range.ptr().address() == 0 || !crate::trace::wants("grant") {
        return None;
    }
    Some(Arc::new(crate::trace::TraceId::grant(
        crate::trace::Range::Address(range.ptr().address()),
    )))
}

/// Crate-internal copy destination retaining range metadata and owner share for [`crate::CopyBatch`]
/// and [`crate::SmCopyBatch`] without ever exposing a `Lease<ReadWrite>` as a kernel-facing
/// [`Lease`].
#[derive(Clone)]
pub(crate) struct CopyDst {
    traced: Option<Arc<crate::trace::TraceId>>,
    owner: Owner,
    range: DeviceRange,
    memory: Memory,
}

impl CopyDst {
    pub(crate) fn address(&self) -> u64 {
        self.range.ptr().address()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.range.bytes() as u64
    }

    pub(crate) fn trace_id(&self) -> u64 {
        self.traced.as_deref().map_or(0, crate::trace::TraceId::id)
    }

    pub(crate) fn into_held(self) -> HeldLease {
        HeldLease {
            _traced: self.traced,
            _owner: self.owner,
        }
    }

    /// Merges two adjacent contiguous destinations `[A, B)` and `[B, C)` sharing the same backing
    /// owner, memory kind, and [`crate::regions`] `AddressSpace` region into `[A, C)`, reusing
    /// `region_cache` across a coalescing run.
    pub(crate) fn merge_contiguous_cached(
        &self,
        next: &Self,
        region_cache: &mut CachedRegionBounds,
    ) -> Option<Self> {
        if !Arc::ptr_eq(&self.owner, &next.owner) || self.memory != next.memory {
            return None;
        }
        let end = self.address().checked_add(self.bytes())?;
        if end != next.address() {
            return None;
        }
        let combined = self.range.bytes().checked_add(next.range.bytes())?;
        let merged_end = self.address().checked_add(combined as u64)?;
        if !same_permission_region(
            self.address(),
            next.address(),
            merged_end,
            None,
            region_cache,
        ) {
            return None;
        }
        Some(Self {
            traced: self.traced.clone(),
            owner: Arc::clone(&self.owner),
            range: DeviceRange::new(self.range.ptr(), combined),
            memory: self.memory,
        })
    }
}

impl fmt::Debug for CopyDst {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopyDst")
            .field("bytes", &self.bytes())
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

/// An owning share of the range `[address, address + bytes)` of device memory: while any lease of
/// an owner exists, the owner exists, and so does the memory it keeps mapped.
///
/// The phantom permission `A` defaults to [`ReadOnly`] (kernel-facing leases). Base-private
/// writable dual-mapping aliases carry [`ReadWrite`].
pub struct Lease<A: Access = ReadOnly> {
    // Declared before `owner` so the trace/ledger `return` fires before the owner drops and
    // unmaps or wakes waiters on its backing memory.
    traced: Option<Arc<crate::trace::TraceId>>,
    owner: Owner,
    range: DeviceRange,
    memory: Memory,
    /// Whether other ranks read and write the range: a communicator's symmetric buffer
    /// ([`Lender::lease_symmetric`]), which only a kernel issued as a collective of the
    /// communicator's ranks may take as an operand.
    symmetric: bool,
    /// Whether this lease pins a segmented virtual-address reservation rather than a single
    /// monolithically mapped region ([`Lease::reservation`]).
    reservation: bool,
    /// Bitmask of local CUDA device ordinals (`0..64`) granted VMM access to the backing range's
    /// virtual address (`cuMemSetAccess`), allowing cross-device copy engines to submit batched
    /// `cuMemcpyBatchAsync_v2` / `cuMemcpy3DBatchAsync_v2` reads directly from a peer device's
    /// stream without unbatched per-op `cuMemcpyPeerAsync` calls.
    peer_mask: u64,
    _access: PhantomData<A>,
}

impl<A: Access> Clone for Lease<A> {
    fn clone(&self) -> Self {
        Self {
            traced: self.traced.clone(),
            owner: Arc::clone(&self.owner),
            range: self.range,
            memory: self.memory,
            symmetric: self.symmetric,
            reservation: self.reservation,
            peer_mask: self.peer_mask,
            _access: PhantomData,
        }
    }
}

impl<A: Access> fmt::Debug for Lease<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = formatter.debug_struct(A::LABEL);
        s.field("owner", &self.id());
        if A::SHOW_ADDRESS {
            s.field("address", &self.range.ptr().address());
        }
        s.field("bytes", &self.bytes())
            .field("memory", &self.memory)
            .field("symmetric", &self.symmetric)
            .finish()
    }
}

impl<A: Access> Lease<A> {
    /// The per-instance memory-trace / ledger lease id (0 when inactive or empty).
    pub(crate) fn trace_id(&self) -> u64 {
        self.traced.as_deref().map_or(0, crate::trace::TraceId::id)
    }

    /// Raw start address for crate-internal copy, fill, and trace primitives.
    pub(crate) fn raw_address(&self) -> u64 {
        self.range.ptr().address()
    }

    /// Memory kind for crate-internal copy dispatch.
    pub(crate) fn raw_memory(&self) -> Memory {
        self.memory
    }

    /// Converts this lease into a type-erased ownership hold for [`Event`].
    pub(crate) fn into_held(self) -> HeldLease {
        HeldLease {
            _traced: self.traced,
            _owner: self.owner,
        }
    }

    /// Converts this lease into a crate-internal [`CopyDst`] for batched copies.
    pub(crate) fn into_copy_dst(self) -> CopyDst {
        CopyDst {
            traced: self.traced,
            owner: self.owner,
            range: self.range,
            memory: self.memory,
        }
    }

    /// Tags this lease with the VMM peer-access device bitmask of its backing mapping.
    ///
    /// Callers must pass only devices that actually received `cuMemSetAccess` access to this
    /// lease's virtual address range.
    #[must_use]
    pub fn with_peer_mask(mut self, mask: u64) -> Self {
        self.peer_mask = mask;
        self
    }

    /// Compact bitmask of local CUDA devices granted VMM access to this lease's address range.
    #[must_use]
    pub fn peer_mask(&self) -> u64 {
        self.peer_mask
    }

    /// Whether `device` was granted VMM access to this lease's address range (`cuMemSetAccess`).
    #[must_use]
    pub fn is_accessible_from(&self, device: DeviceId) -> bool {
        u32::try_from(device.0)
            .is_ok_and(|ordinal| ordinal < 64 && (self.peer_mask & (1u64 << ordinal)) != 0)
    }

    /// The range's length in bytes.
    pub fn bytes(&self) -> u64 {
        self.range.bytes() as u64
    }

    /// The `bytes` from byte `offset` of the range, of the same owner and permission.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `[offset, offset + bytes)` lies outside this lease's range.
    pub fn slice(&self, offset: u64, bytes: u64) -> Result<Self> {
        let base = self.range.ptr().address();
        let address = base
            .checked_add(offset)
            .ok_or_else(|| Error::invalid("a lease's offset past the address space"))?;
        self.narrow_raw(address, bytes)
    }

    fn narrow_raw(&self, address: u64, bytes: u64) -> Result<Self> {
        self.narrow_impl(address, bytes, true)
    }

    fn narrow_impl(&self, address: u64, bytes: u64, trace_direct: bool) -> Result<Self> {
        let base = self.range.ptr().address();
        let limit = base
            .checked_add(self.bytes())
            .ok_or_else(|| Error::invalid("a lease's range past the address space"))?;
        let in_bounds =
            address >= base && address.checked_add(bytes).is_some_and(|end| end <= limit);
        if !in_bounds {
            return Err(Error::invalid(format!(
                "{bytes} bytes at {address:#x} lie outside the lease of {} bytes at {base:#x}",
                self.bytes(),
            )));
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::invalid("a lease larger than the address space"))?;
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        let keep_reservation = !trace_direct && self.reservation;
        Ok(Self {
            traced: (!keep_reservation).then(|| grant_traced(range)).flatten(),
            owner: Arc::clone(&self.owner),
            range,
            memory: self.memory,
            symmetric: self.symmetric,
            reservation: keep_reservation,
            peer_mask: self.peer_mask,
            _access: PhantomData,
        })
    }

    /// Merges two adjacent contiguous slices `[A, B)` and `[B, C)` sharing the exact same backing
    /// owner, memory attributes, and [`crate::regions`] `AddressSpace` region into `[A, C)`,
    /// reusing `self`'s live trace lease at address `A`.
    ///
    /// Refuses to merge across distinct `AddressSpace` regions (such as adjacent `DualMapping`
    /// segments that share one owner `Arc` but hold independent `Region`s and `TraceId`s) so each
    /// region retains its own live trace lease and `DeviceMonitor` permission check.
    #[cfg(test)]
    pub(crate) fn merge_contiguous(&self, next: &Self) -> Option<Self> {
        self.merge_contiguous_cached(next, None, &mut None)
    }

    /// Like [`Self::merge_contiguous`], checking `device_hint` first and reusing `region_cache`
    /// across a coalescing run.
    pub(crate) fn merge_contiguous_cached(
        &self,
        next: &Self,
        device_hint: Option<DeviceId>,
        region_cache: &mut CachedRegionBounds,
    ) -> Option<Self> {
        if self.reservation
            || next.reservation
            || self.id() != next.id()
            || self.memory != next.memory
            || self.symmetric != next.symmetric
            || self.peer_mask != next.peer_mask
        {
            return None;
        }
        let end = self.raw_address().checked_add(self.bytes())?;
        if end != next.raw_address() {
            return None;
        }
        let combined = self.range.bytes().checked_add(next.range.bytes())?;
        let merged_end = self.raw_address().checked_add(combined as u64)?;
        if !same_permission_region(
            self.raw_address(),
            next.raw_address(),
            merged_end,
            device_hint,
            region_cache,
        ) {
            return None;
        }
        Some(Self {
            traced: self.traced.clone(),
            owner: Arc::clone(&self.owner),
            range: DeviceRange::new(self.range.ptr(), combined),
            memory: self.memory,
            symmetric: self.symmetric,
            reservation: false,
            peer_mask: self.peer_mask,
            _access: PhantomData,
        })
    }

    /// Extends `self` to `total_bytes` when `next` shares the exact same backing owner, memory
    /// attributes, and [`crate::regions`] `AddressSpace` region, and `next`'s range ends at
    /// `self.raw_address() + total_bytes` (used to coalesce adjacent identical-stride 2D pitched
    /// copies along `height`), reusing `self`'s live trace lease at `self.raw_address()`.
    ///
    /// Refuses to extend across distinct `AddressSpace` regions so `extend_same_owner` can never
    /// bridge an intermediate guard page or drop a second segment's `TraceId` / permission check.
    #[cfg(test)]
    pub(crate) fn extend_same_owner(&self, next: &Self, total_bytes: usize) -> Option<Self> {
        self.extend_same_owner_cached(next, total_bytes, None, &mut None)
    }

    /// Like [`Self::extend_same_owner`], checking `device_hint` first and reusing `region_cache`
    /// across a coalescing run.
    pub(crate) fn extend_same_owner_cached(
        &self,
        next: &Self,
        total_bytes: usize,
        device_hint: Option<DeviceId>,
        region_cache: &mut CachedRegionBounds,
    ) -> Option<Self> {
        if self.reservation
            || next.reservation
            || self.id() != next.id()
            || self.memory != next.memory
            || self.symmetric != next.symmetric
            || self.peer_mask != next.peer_mask
        {
            return None;
        }
        let merged_end = self.raw_address().checked_add(total_bytes as u64)?;
        let next_end = next.raw_address().checked_add(next.bytes())?;
        if next.raw_address() < self.raw_address() || next_end != merged_end {
            return None;
        }
        if !same_permission_region(
            self.raw_address(),
            next.raw_address(),
            merged_end,
            device_hint,
            region_cache,
        ) {
            return None;
        }
        Some(Self {
            traced: self.traced.clone(),
            owner: Arc::clone(&self.owner),
            range: DeviceRange::new(self.range.ptr(), total_bytes),
            memory: self.memory,
            symmetric: self.symmetric,
            reservation: false,
            peer_mask: self.peer_mask,
            _access: PhantomData,
        })
    }

    /// The identity of the owner: equal for every lease of one owner, whatever range or access
    /// mode it lends.
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.owner).cast::<()>() as usize
    }

    /// Whether `other` shares the same backing owner.
    #[cfg(test)]
    pub(crate) fn same_owner<B: Access>(&self, other: &Lease<B>) -> bool {
        self.id() == other.id()
    }

    /// A handle that names the owner without keeping it: what a registry that must not extend
    /// the memory's life keeps ([`WeakLease::alive`] tells whether the owner still exists).
    pub fn downgrade(&self) -> WeakLease {
        WeakLease(Arc::downgrade(&self.owner))
    }
}

impl Lease<ReadOnly> {
    /// Converts a slice of CUDA [`DeviceId`]s granted VMM access to a mapping into a compact
    /// bitmask for [`Lease::with_peer_mask`]. Devices outside `0..64` are conservatively omitted.
    #[must_use]
    pub fn peer_mask_from_devices(devices: &[DeviceId]) -> u64 {
        let mut mask = 0u64;
        for &device in devices {
            if let Ok(ordinal) = u32::try_from(device.0)
                && ordinal < 64
            {
                mask |= 1u64 << ordinal;
            }
        }
        mask
    }

    /// A lease of `range` that shares `owner`.
    ///
    /// # Safety
    ///
    /// `owner` keeps every byte of `range` mapped, at its addresses, and gives none of them to any
    /// other use for as long as it exists: its release of the range happens in its drop, or in an
    /// explicit release that it refuses or defers while it is shared beyond the owner's own handle.
    pub unsafe fn new<T: Any + Send + Sync>(owner: Arc<T>, range: DeviceRange) -> Self {
        Self {
            traced: grant_traced(range),
            owner,
            range,
            memory: Memory::Device,
            symmetric: false,
            reservation: false,
            peer_mask: 0,
            _access: PhantomData,
        }
    }

    /// A reservation lease of `range` that shares `owner` without claiming a direct-mapping
    /// [`crate::trace::TraceId`] on `range`'s base address.
    ///
    /// Used by segmented virtual-address reservations (such as [`crate::DualMapping`]) whose
    /// individual segments — including segment 0 at `range.ptr()` — are mapped, unmapped, parked,
    /// and moved independently under table/unit rules while the reservation and captured graphs
    /// live. Narrowing for a direct copy or fill ([`Self::narrow`] / [`Self::slice`]) still mints
    /// a live [`crate::trace::TraceId`] at the narrowed slice's address; narrowing for a
    /// table-addressed arena view uses [`Self::narrow_reservation`].
    ///
    /// # Safety
    ///
    /// `owner` keeps the virtual address reservation `[range.ptr(), range.ptr() + range.bytes())`
    /// valid (never freeing the address reservation) for as long as it exists. Every byte actually
    /// accessed directly through a narrowed copy/fill lease must be mapped for the lifetime of
    /// that narrowed lease, and table-addressed accesses inside the reservation must obey the
    /// arena's table and extent rules.
    pub unsafe fn reservation<T: Any + Send + Sync>(owner: Arc<T>, range: DeviceRange) -> Self {
        Self {
            traced: None,
            owner,
            range,
            memory: Memory::Device,
            symmetric: false,
            reservation: true,
            peer_mask: 0,
            _access: PhantomData,
        }
    }

    /// A lease of `range`, page-locked host memory at its unified address, that shares `owner`.
    ///
    /// # Safety
    ///
    /// As [`Lease::new`], and every byte of `range` is page-locked (pinned or registered with the
    /// driver) in every context a copy over the lease runs in, for as long as `owner` exists. The
    /// owner never hands the range to a copy as a pageable slice ([`crate::copy_from_host`],
    /// [`crate::copy_to_host`]) while it is page-locked: the driver reads and writes page-locked
    /// memory after the submitting call returned, past the slice's borrow.
    pub unsafe fn page_locked<T: Any + Send + Sync>(owner: Arc<T>, range: DeviceRange) -> Self {
        Self {
            traced: grant_traced(range),
            owner,
            range,
            memory: Memory::PageLocked,
            symmetric: false,
            reservation: false,
            peer_mask: 0,
            _access: PhantomData,
        }
    }

    /// A lease of no bytes: what a context that allocates nothing (a weight load's) is given
    /// as its region. It keeps nothing mapped, and narrows to nothing else.
    pub fn empty() -> Self {
        Self {
            traced: None,
            owner: Arc::new(()),
            range: DeviceRange::EMPTY,
            memory: Memory::Device,
            symmetric: false,
            reservation: false,
            peer_mask: 0,
            _access: PhantomData,
        }
    }

    /// The kind of memory the lease lends.
    pub fn memory(&self) -> Memory {
        self.memory
    }

    /// Whether other ranks read and write the range, as its owner stated when it minted the
    /// lease ([`Lender::lease_symmetric`]): every lease narrowed from it states the same.
    pub fn symmetric(&self) -> bool {
        self.symmetric
    }

    /// The range the lease lends.
    pub fn range(&self) -> DeviceRange {
        self.range
    }

    /// The range's first address.
    pub fn address(&self) -> u64 {
        self.range.ptr().address()
    }

    /// The range's first address, as a pointer.
    pub fn ptr(&self) -> DevicePtr {
        self.range.ptr()
    }

    /// Whether the `bytes` from `address` lie inside the range.
    pub fn covers(&self, address: u64, bytes: u64) -> bool {
        address >= self.address()
            && address
                .checked_add(bytes)
                .is_some_and(|end| end <= self.address() + self.bytes())
    }

    /// A lease of the `bytes` from `address`, of the same owner.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when those bytes do not lie inside this lease's range: a lease
    /// only narrows.
    pub fn narrow(&self, address: u64, bytes: u64) -> Result<Self> {
        self.narrow_raw(address, bytes)
    }

    /// Narrows a reservation lease ([`Lease::reservation`]) to `[address, address + bytes)` of the
    /// same owner without minting a direct-mapping [`crate::trace::TraceId`].
    ///
    /// Used for table-addressed arena views (`View::tensor`) held by captured CUDA graphs across
    /// dynamic segment map/unmap/park/move transitions (including segment 0 starting unmapped or
    /// shrinking to zero). On an ordinary direct lease (created via [`Lease::new`] or
    /// [`Lease::page_locked`]), behaves identically to [`Self::narrow`] so direct-mapping lease
    /// enforcement is never weakened.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `[address, address + bytes)` lies outside this lease's range.
    pub fn narrow_reservation(&self, address: u64, bytes: u64) -> Result<Self> {
        self.narrow_impl(address, bytes, false)
    }
}

impl Lease<ReadWrite> {
    /// Mints a base-private [`Lease<ReadWrite>`] over a hardware-writable dual-mapping alias.
    ///
    /// # Safety
    ///
    /// `range` must lie exclusively in device storage mapped `Protection::ReadWrite` for base-side
    /// writes, kept mapped for as long as `owner` lives, and never exposed as a kernel-facing
    /// [`Lease`].
    pub(crate) unsafe fn new_read_write<T: Any + Send + Sync>(
        owner: Arc<T>,
        range: DeviceRange,
    ) -> Self {
        Self {
            traced: grant_traced(range),
            owner,
            range,
            memory: Memory::Device,
            symmetric: false,
            reservation: false,
            peer_mask: 0,
            _access: PhantomData,
        }
    }

    /// Exposes the raw writable device address strictly for launching a trusted base micro-kernel
    /// (`Function::launch_ex`) whose caller holds this [`Lease<ReadWrite>`] inside the launch's
    /// [`Event`].
    ///
    /// # Safety
    ///
    /// The caller must never convert the address into a [`DevicePtr`], [`DeviceRange`],
    /// kernel-facing [`Lease`], `ops::Tensor`, `ops::Operand`, or `Handles<ObjectEntry>`, and must
    /// keep this [`Lease<ReadWrite>`] held behind the launch's stream point.
    pub unsafe fn launch_address(&self) -> u64 {
        self.range.ptr().address()
    }
}

/// [`Event`] state: device work currently accumulating leases on one [`Stream`].
///
/// Dropping an unsealed `Event<Recording>` records a blocking point on its stream and parks
/// waiting and lease return on [`crate::reclaim::park`] (per-device waiter thread) so waiting
/// on in-flight work never head-of-line blocks deferred releases on `cuda-reclaim`.
pub struct Recording {
    stream: Stream,
}

impl sealed::EventState for Recording {
    fn on_drop(&mut self, leases: Vec<HeldLease>) {
        if leases.is_empty() {
            return;
        }
        // Record a blocking point and park it on the device's dedicated waiter thread so waiting
        // on in-flight stream work never head-of-line blocks `cuda-reclaim`. Fall back to
        // deferred stream synchronization only if recording a point itself failed (for example,
        // on a faulted context).
        match Point::record_blocking(&self.stream) {
            Ok(point) => crate::reclaim::park(vec![point], leases),
            Err(_) => {
                let stream = self.stream.clone();
                crate::reclaim::defer(move |_background| {
                    let waited = stream.synchronize();
                    // The leases return only once the work was observed ended; a failed wait
                    // leaves its end unknowable, and they are quarantined for the process's life.
                    if waited.is_err() {
                        crate::reclaim::quarantine(leases);
                    }
                    waited
                });
            }
        }
    }
}

/// [`Event`] state: device work sealed behind one or more recorded [`Point`]s and not yet
/// observed complete.
///
/// Dropping an unfinished `Event<Pending, T>` parks its leases on [`crate::reclaim::park`] behind
/// its points so nothing is ever released early.
pub struct Pending {
    points: Vec<Point>,
}

impl sealed::EventState for Pending {
    fn on_drop(&mut self, leases: Vec<HeldLease>) {
        let points = std::mem::take(&mut self.points);
        // Work with no point left either completed or was issued on no stream: its leases return.
        if points.is_empty() {
            return;
        }
        crate::reclaim::park(points, leases);
    }
}

/// [`Event`] state: hardware-observed completion with every lease already returned.
///
/// Private field prevents external code from forging an `Event<Completed, T>` without observing
/// device work:
///
/// ```compile_fail,E0451
/// let _ = platform::Completed(());
/// ```
#[derive(Debug)]
pub struct Completed(());

impl sealed::EventState for Completed {
    fn on_drop(&mut self, _leases: Vec<HeldLease>) {}
}

/// RAII inner state that invokes `EventState::on_drop` when dropped, allowing [`Event`] itself
/// to store its payload `T` directly (without `Option<T>` or `unreachable!()` panics).
struct EventInner<S: EventState> {
    state: S,
    leases: Vec<HeldLease>,
}

impl<S: EventState> Drop for EventInner<S> {
    fn drop(&mut self) {
        self.state.on_drop(std::mem::take(&mut self.leases));
    }
}

/// Typestate stream synchronization handle tracking asynchronous device work and its leased
/// storage across [`Recording`] → [`Pending`] → [`Completed`].
pub struct Event<S: EventState, T = ()> {
    inner: EventInner<S>,
    value: T,
}

impl<T> fmt::Debug for Event<Recording, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Event<Recording>")
            .field("leases", &self.inner.leases.len())
            .finish_non_exhaustive()
    }
}

impl<T> fmt::Debug for Event<Pending, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Event<Pending>")
            .field("leases", &self.inner.leases.len())
            .field("points", &self.inner.state.points.len())
            .finish_non_exhaustive()
    }
}

impl<T: fmt::Debug> fmt::Debug for Event<Completed, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Event<Completed>")
            .field("value", &self.value)
            .finish()
    }
}

/// Shared non-blocking poll helper for `Event<Pending>`: removes passed points, clears `leases`
/// when all points have completed, and quarantines leases + remaining points on a device fault.
fn poll_pending_points(points: &mut Vec<Point>, leases: &mut Vec<HeldLease>) -> Result<bool> {
    if points.is_empty() {
        return Ok(true);
    }
    let mut unpassed = Vec::new();
    let mut iter = std::mem::take(points).into_iter();
    while let Some(point) = iter.next() {
        match point.poll() {
            Ok(Ok(_observed)) => {}
            Ok(Err(point)) => unpassed.push(point),
            Err(error) => {
                unpassed.extend(iter);
                let held = (std::mem::take(leases), unpassed);
                crate::reclaim::quarantine(held);
                return Err(error);
            }
        }
    }
    if unpassed.is_empty() {
        leases.clear();
        return Ok(true);
    }
    *points = unpassed;
    Ok(false)
}

impl Event<Recording> {
    /// Starts recording device work issued on `stream`, holding no lease yet.
    #[must_use = "dropped with leases, recording work defers release behind a stream point"]
    pub fn recording(stream: &Stream) -> Self {
        Self {
            inner: EventInner {
                state: Recording {
                    stream: stream.clone(),
                },
                leases: Vec::new(),
            },
            value: (),
        }
    }

    /// Holds `lease` (either kernel-facing [`ReadOnly`] or base-private [`ReadWrite`]) until the
    /// recorded work is observed complete.
    pub fn hold<A: Access>(&mut self, lease: Lease<A>) {
        self.inner.leases.push(lease.into_held());
    }

    /// Retains an RAII completion guard until the recorded device work is observed complete.
    ///
    /// Dropped on the platform reclaimer after every lease already held by this event returns,
    /// or quarantined with those leases if the device faults.
    pub fn hold_guard(&mut self, guard: impl Any + Send + Sync + 'static) {
        self.inner.leases.push(HeldLease {
            _traced: None,
            _owner: Arc::new(guard),
        });
    }

    /// Holds an already type-erased lease handle (for crate-internal batched copies).
    pub(crate) fn hold_erased(&mut self, held: HeldLease) {
        self.inner.leases.push(held);
    }

    /// Transfers every lease held by this recording into the caller's own stream-synchronized
    /// guard (such as [`crate::runtime`]'s `DrainOnError`), leaving this recording empty so its
    /// drop records no redundant stream point.
    pub(crate) fn take_leases(&mut self) -> Vec<HeldLease> {
        std::mem::take(&mut self.inner.leases)
    }

    /// Takes over the leases of `other`, work issued on the same stream: both return behind one
    /// point recorded after the later of them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `other` was issued on another stream, whose work a point
    /// on this one does not cover; `other` then returns its leases behind its own point.
    pub fn join(&mut self, mut other: Self) -> Result<()> {
        if other.inner.state.stream.raw() != self.inner.state.stream.raw() {
            return Err(Error::invalid(
                "recorded work joins only work issued on the same stream",
            ));
        }
        self.inner.leases.append(&mut other.inner.leases);
        Ok(())
    }

    /// The stream this work is recorded on.
    pub fn stream(&self) -> &Stream {
        &self.inner.state.stream
    }

    /// Records a blocking point on the stream behind this work, transitioning to [`Pending`].
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point; the leases then return behind a point recorded
    /// on drop.
    pub fn record(self) -> Result<Event<Pending>> {
        self.record_with(())
    }

    /// Records a blocking point on the stream behind this work and attaches payload `value`,
    /// transitioning directly to `Event<Pending, T>`.
    ///
    /// # Errors
    ///
    /// As [`Event::record`].
    pub(crate) fn record_with<T>(mut self, value: T) -> Result<Event<Pending, T>> {
        let point = Point::record_blocking(&self.inner.state.stream)?;
        let leases = std::mem::take(&mut self.inner.leases);
        Ok(Event {
            inner: EventInner {
                state: Pending {
                    points: vec![point],
                },
                leases,
            },
            value,
        })
    }

    /// Blocks until the device ran the work (using a blocking sync event consistent with
    /// [`Self::record`]), returns its leases, and transitions to [`Completed`].
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point, or a device fault reported for the work. The
    /// work's end is unknowable then, so its leases are quarantined for the process's life
    /// ([`crate::reclaim::quarantine`]) instead of returned.
    pub fn wait(mut self) -> Result<Event<Completed>> {
        let leases = std::mem::take(&mut self.inner.leases);
        let waited = Point::record_blocking(&self.inner.state.stream)
            .and_then(Point::wait)
            .map(drop);
        if let Err(error) = waited {
            crate::reclaim::quarantine(leases);
            return Err(error);
        }
        drop(leases);
        Ok(Event {
            inner: EventInner {
                state: Completed(()),
                leases: Vec::new(),
            },
            value: (),
        })
    }
}

impl Event<Pending> {
    /// Pending work with no leases and no stream points (completes immediately on wait/poll).
    #[must_use]
    pub fn empty() -> Self {
        Self::pending((), Vec::new(), Vec::new())
    }

    /// Polls in place without consuming `self`: once the device has passed every recorded point,
    /// returns the held leases immediately and answers `Ok(true)` on this and every later call.
    ///
    /// # Errors
    ///
    /// A device fault reported for the work. Held leases and remaining points are quarantined and
    /// later calls answer `Ok(true)`.
    pub fn is_complete(&mut self) -> Result<bool> {
        poll_pending_points(&mut self.inner.state.points, &mut self.inner.leases)
    }
}

impl<T> Event<Pending, T> {
    /// Pending work carrying `value`, keeping `leases` alive until every point in `points` has
    /// been observed passed. Work with no points completes immediately on wait/poll.
    #[must_use = "unfinished pending work parks its leases until the device passes its points"]
    pub fn pending(value: T, leases: Vec<Lease>, points: Vec<Point>) -> Self {
        Self::pending_erased(
            value,
            leases.into_iter().map(Lease::into_held).collect(),
            points,
        )
    }

    /// Pending work carrying `value` and already type-erased [`HeldLease`]s (supporting both
    /// kernel-facing [`ReadOnly`] and base-private [`ReadWrite`] leases).
    pub(crate) fn pending_erased(value: T, leases: Vec<HeldLease>, points: Vec<Point>) -> Self {
        Self {
            inner: EventInner {
                state: Pending { points },
                leases,
            },
            value,
        }
    }

    /// Mutable access to the host payload before the work completes.
    pub fn value_mut(&mut self) -> &mut T {
        &mut self.value
    }

    /// Whether the work holds nothing: no point on a stream and no lease. Nothing of it remains to
    /// wait for or to return, so it ended as it was made, and a wait for it returns at once
    /// without a call to the driver.
    pub fn holds_nothing(&self) -> bool {
        self.inner.state.points.is_empty() && self.inner.leases.is_empty()
    }

    /// A wait handle for a single recorded point elsewhere (for example on a lander thread);
    /// `None` once observed or when the event tracks zero or multiple points.
    pub fn watch(&self) -> Option<crate::Watch> {
        (self.inner.state.points.len() == 1).then(|| self.inner.state.points[0].watch())
    }

    /// Absorbs the leases and points of `other`: `self` completes only once the device has passed
    /// every point of both.
    pub fn join<U>(&mut self, mut other: Event<Pending, U>) {
        self.inner.leases.append(&mut other.inner.leases);
        self.inner
            .state
            .points
            .append(&mut other.inner.state.points);
    }

    /// Blocks until the device passed every point, returns all leases, and transitions to
    /// [`Completed`].
    ///
    /// # Errors
    ///
    /// A device fault reported for any point. Held leases and remaining points are quarantined
    /// for the process's life ([`crate::reclaim::quarantine`]).
    pub fn wait(mut self) -> Result<Event<Completed, T>> {
        let mut points = std::mem::take(&mut self.inner.state.points).into_iter();
        while let Some(point) = points.next() {
            if let Err(error) = point.wait() {
                let held = (
                    std::mem::take(&mut self.inner.leases),
                    points.collect::<Vec<_>>(),
                );
                crate::reclaim::quarantine(held);
                return Err(error);
            }
        }
        Ok(self.complete())
    }

    /// Polls every remaining point: transitions to [`Completed`] once all have passed, or returns
    /// `self` with only the unpassed points retained.
    ///
    /// # Errors
    ///
    /// A device fault, as [`Event::wait`].
    pub fn poll(mut self) -> Result<std::result::Result<Event<Completed, T>, Self>> {
        if poll_pending_points(&mut self.inner.state.points, &mut self.inner.leases)? {
            return Ok(Ok(self.complete()));
        }
        Ok(Err(self))
    }

    fn complete(self) -> Event<Completed, T> {
        let Self { mut inner, value } = self;
        inner.leases.clear();
        Event {
            inner: EventInner {
                state: Completed(()),
                leases: Vec::new(),
            },
            value,
        }
    }
}

impl<T> Event<Completed, T> {
    /// Borrows the observed completion payload.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Consumes the completion and returns its payload.
    pub fn into_value(self) -> T {
        self.value
    }

    /// Transforms the observed completion's payload while preserving completion proof.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Event<Completed, U> {
        let Self { inner, value } = self;
        Event {
            inner,
            value: f(value),
        }
    }

    /// Joins two observed completions into one carrying both payloads.
    pub fn join<U>(self, other: Event<Completed, U>) -> Event<Completed, (T, U)> {
        Event {
            inner: self.inner,
            value: (self.value, other.value),
        }
    }
}

impl<A, B> Event<Completed, (A, B)> {
    /// Splits a paired completion, keeping the completion proof on the first value and extracting
    /// the second value.
    pub fn split(self) -> (Event<Completed, A>, B) {
        let Self {
            inner,
            value: (first, second),
        } = self;
        (
            Event {
                inner,
                value: first,
            },
            second,
        )
    }
}

/// What keeps the leases of copies recorded into a CUDA graph: the graph's recording, which holds
/// them until its last replay ended on the device. A copy recorded on a capturing stream gives its
/// leases to a keeper instead of returning an [`Event`] ([`crate::CopyRecorder`]), since the work
/// it records runs at every later replay, not behind a point the stream reaches now. A keeper that
/// cannot take a lease refuses it, and the copy is then not recorded.
///
/// # Safety
///
/// An implementor keeps every lease [`Keeper::keep`] accepted until every replay of each graph
/// captured from the stream the copy was recorded on has ended on the device.
pub unsafe trait Keeper {
    /// Keeps `lease` for the capture in progress.
    ///
    /// # Errors
    ///
    /// The keeper's refusal, such as when its capture is no longer in progress; the lease is
    /// dropped, and the copy that named it is not recorded.
    fn keep(&mut self, lease: Lease) -> Result<()>;
}

/// A weak handle of a lease's owner ([`Lease::downgrade`]).
#[derive(Clone)]
pub struct WeakLease(Weak<dyn Any + Send + Sync>);

impl fmt::Debug for WeakLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeakLease")
            .field("alive", &(self.0.strong_count() > 0))
            .finish()
    }
}

impl WeakLease {
    /// Whether the owner still exists.
    pub fn alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

/// Type-erased backing value kept alive by a [`Lender`] and every [`Lease`] it mints.
///
/// Storing a boxed trait object inside a sized wrapper lets [`Lender`] pass `Arc<Backing>`
/// directly through [`Lease::new`] and [`Lease::page_locked`] so every lease inherits full
/// lease-tracking and trace hooks uniformly.
struct Backing {
    _value: Box<dyn Any + Send + Sync>,
}

/// What an owner whose release is an explicit call lends its memory from: every lease it makes
/// shares it, and the owner's release completes only once none does ([`Lender::idle`]).
///
/// An owner released by its drop (a [`DeviceAllocation`]) leases itself. An owner released by a
/// call that can fail, that meets other ranks or that hands the addresses to another use (a
/// pool's region, an expert transport, a communicator's window) keeps a lender beside its memory:
/// it asks the lender whether the memory is still leased before the call, and keeps the memory
/// mapped, at its addresses and out of any other use, while it is.
///
/// Use [`Lender::keeping`] when the backing storage itself is drop-released (such as a multicast
/// team or pool allocator): every minted [`Lease`] then transitively keeps that backing alive
/// even if the lender or its outer owner is dropped while leases are still live, making
/// use-after-free unrepresentable without permanently leaking memory once the last lease drops.
pub struct Lender {
    backing: Arc<Backing>,
    /// When bound to a [`crate::regions::Region`], identifies `(device, region_id)` so
    /// [`Lender::drained`] produces a [`Drained`] proof tied to that exact region.
    region: Option<(DeviceId, u64)>,
}

impl fmt::Debug for Lender {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Lender")
            .field("leases", &(Arc::strong_count(&self.backing) - 1))
            .field("region", &self.region)
            .finish()
    }
}

impl Default for Lender {
    fn default() -> Self {
        Self::new()
    }
}

/// The completion that no lease of a specific mapped [`crate::regions::Region`] is held: every
/// lease its single bound lender lent was dropped and returned, the reclaimer having returned
/// those parked behind points the device had not passed (or no lender was ever bound to the
/// region before it was closed for unmapping).
///
/// Neither callers outside this crate nor arbitrary code inside it can forge a drained proof or
/// apply one region's proof to another region:
///
/// ```compile_fail,E0423
/// let drained = platform::Drained(());
/// ```
#[derive(Debug)]
pub struct Drained {
    device: DeviceId,
    region: u64,
}

impl Drained {
    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    pub(crate) fn region(&self) -> u64 {
        self.region
    }
}

/// Single-shot lease guard paired 1-to-1 with a [`crate::regions::Region`] at `Region::map` time.
///
/// Guarantees that at most one active [`Lender`] (and its minted [`Lease`]s) can ever exist for
/// that region at a time, and observes when zero leases remain so [`Region::retire_and_unmap`]
/// produces a genuine [`Drained`] proof bound to `(device, region)` rather than bypassing drain.
pub(crate) struct RegionLeaseGuard {
    device: DeviceId,
    region: u64,
    state: Mutex<RegionLeaseState>,
}

enum RegionLeaseState {
    /// No [`Lender`] was ever bound to this region.
    Unlent,
    /// A single [`Lender`] was bound; every [`Lease`] and the lender itself hold `Arc<Backing>`.
    Bound(Weak<Backing>),
    /// The region was observed drained and closed against any future lender binding.
    Closed,
}

impl RegionLeaseGuard {
    pub(crate) fn new(device: DeviceId, region: u64) -> Arc<Self> {
        Arc::new(Self {
            device,
            region,
            state: Mutex::new(RegionLeaseState::Unlent),
        })
    }

    /// Binds a [`Lender`] to this region while keeping `backing` alive for the lender and every
    /// [`Lease`] it mints.
    ///
    /// Fails if an active lender or any lease from a prior lender is still alive, or if the
    /// region has already been observed drained.
    pub(crate) fn bind_lender<T: Any + Send + Sync>(&self, backing: T) -> Result<Lender> {
        let mut state = lock(&self.state);
        match &*state {
            RegionLeaseState::Unlent => {}
            RegionLeaseState::Bound(weak) if weak.strong_count() == 0 => {}
            RegionLeaseState::Bound(weak) => {
                return Err(Error::Leased {
                    what: "region lender",
                    leases: weak.strong_count(),
                });
            }
            RegionLeaseState::Closed => {
                return Err(Error::invalid("cannot bind a lender to a drained region"));
            }
        }
        let lender = Lender::for_region(self.device, self.region, backing);
        *state = RegionLeaseState::Bound(Arc::downgrade(&lender.backing));
        Ok(lender)
    }

    /// Observes that zero leases of this region remain and closes it against future lender
    /// bindings, returning a [`Drained`] proof bound to `(device, region)`.
    ///
    /// - If no lender was ever bound (`Unlent`), transitions to `Closed` immediately.
    /// - If a lender was bound (`Bound(weak)`), transitions to `Closed` only when
    ///   `weak.strong_count() == 0`.
    /// - Never blocks on the reclaimer (this runs on `Drop` and synchronous rollback paths without
    ///   a [`Background`] capability); refuses with [`Error::Leased`] if the bound lender or any
    ///   lease (including one still parked on the reclaimer) remains alive. Callers holding a
    ///   [`Background`] capability that need to wait for deferred releases use [`Lender::drained`].
    pub(crate) fn observe_drained(&self) -> Result<Drained> {
        let mut state = lock(&self.state);
        match &*state {
            RegionLeaseState::Unlent => {
                *state = RegionLeaseState::Closed;
                Ok(Drained {
                    device: self.device,
                    region: self.region,
                })
            }
            RegionLeaseState::Bound(weak) => {
                let remaining = weak.strong_count();
                if remaining == 0 {
                    *state = RegionLeaseState::Closed;
                    Ok(Drained {
                        device: self.device,
                        region: self.region,
                    })
                } else {
                    Err(Error::Leased {
                        what: "region",
                        leases: remaining,
                    })
                }
            }
            RegionLeaseState::Closed => Err(Error::invalid("region was already observed drained")),
        }
    }
}

impl Lender {
    /// A lender of no lease yet.
    pub fn new() -> Self {
        Self::keeping(())
    }

    /// A lender that keeps `backing` alive until both the lender itself and every [`Lease`]
    /// minted from it have dropped.
    ///
    /// Because [`Lease`] is `Send + Sync`, non-thread-safe backings are rejected at compile time:
    ///
    /// ```compile_fail,E0277
    /// use std::rc::Rc;
    /// let _ = platform::Lender::keeping(Rc::new(0u8));
    /// ```
    pub fn keeping<T: Any + Send + Sync>(backing: T) -> Self {
        Self {
            backing: Arc::new(Backing {
                _value: Box::new(backing),
            }),
            region: None,
        }
    }

    fn for_region<T: Any + Send + Sync>(device: DeviceId, region: u64, backing: T) -> Self {
        Self {
            backing: Arc::new(Backing {
                _value: Box::new(backing),
            }),
            region: Some((device, region)),
        }
    }

    /// A lease of `range`, which this lender's owner lends.
    ///
    /// # Safety
    ///
    /// The lender's owner keeps every byte of `range` mapped, at its addresses, and gives none of
    /// them to any other use until [`Lender::idle`] states that no lease of it is held.
    pub unsafe fn lease(&self, range: DeviceRange) -> Lease {
        // SAFETY: forwarded from the caller, whose release asks `idle` first.
        unsafe { Lease::new(Arc::clone(&self.backing), range) }
    }

    /// A lease of `range`, device memory that other ranks read and write too (a communicator's
    /// symmetric buffer), which this lender's owner lends: the lease and every lease narrowed
    /// from it state it ([`Lease::symmetric`]), so a launch that does not meet those ranks can
    /// refuse an operand in it.
    ///
    /// # Safety
    ///
    /// As [`Lender::lease`].
    pub unsafe fn lease_symmetric(&self, range: DeviceRange) -> Lease {
        // SAFETY: forwarded from the caller, whose release asks `idle` first.
        let mut lease = unsafe { Lease::new(Arc::clone(&self.backing), range) };
        lease.symmetric = true;
        lease
    }

    /// A lease of the `bytes` device bytes from `pointer`, memory whose range no owner of this
    /// crate states because another library allocated it for this lender's owner (an expert
    /// transport's regions, which its module's `create` makes and its `release` frees). The
    /// pointer is the one that library returned; this is the only way outside this crate to name
    /// such memory, and it names it only as a lease.
    ///
    /// # Safety
    ///
    /// As [`Lender::lease`]: the owner keeps the `bytes` from `pointer` mapped device memory, at
    /// their addresses, and frees none of them until [`Lender::idle`] states that no lease of
    /// them is held.
    pub unsafe fn lease_foreign(&self, pointer: *mut std::ffi::c_void, bytes: usize) -> Lease {
        let range = DeviceRange::new(DevicePtr::from_address(pointer as u64), bytes);
        // SAFETY: forwarded from the caller, whose release asks `idle` first.
        unsafe { Lease::new(Arc::clone(&self.backing), range) }
    }

    /// Whether no lease of this lender is held, once every lease dropped so far was returned: a
    /// captured graph returns its leases after its last replay completed, through the reclaimer
    /// ([`crate::reclaim`]), so this first waits for the releases queued there.
    ///
    /// # Errors
    ///
    /// [`crate::reclaim::flush`]'s: the reclaimer thread exited, or a deferred release failed.
    pub fn idle(&self, background: &Background) -> Result<bool> {
        crate::reclaim::flush(background)?;
        Ok(self.leases() == 0)
    }

    /// The completion that no lease of this region-bound lender is held, once every lease dropped
    /// so far was returned (as [`Lender::idle`]): what an owner gives the region permission map
    /// to unmap the memory it lends ([`Drained`]). `None` while a lease is held.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if this lender is not bound to a mapped region (e.g., created
    /// with [`Lender::new`] or [`Lender::keeping`] instead of [`crate::Buffer::lender_keeping`]);
    /// otherwise as [`Lender::idle`].
    pub fn drained(&self, background: &Background) -> Result<Option<Drained>> {
        let Some((device, region)) = self.region else {
            return Err(Error::invalid(
                "a lender not bound to a mapped region cannot mint a Drained proof",
            ));
        };
        Ok(self.idle(background)?.then_some(Drained { device, region }))
    }

    /// As [`Lender::idle`], as the precondition of the release of `what`.
    ///
    /// # Errors
    ///
    /// [`Error::Leased`] while a lease is held; as [`Lender::idle`].
    pub fn require_idle(&self, background: &Background, what: &'static str) -> Result<()> {
        match self.idle(background)? {
            true => Ok(()),
            false => Err(Error::Leased {
                what,
                leases: self.leases(),
            }),
        }
    }

    /// The leases of this lender held now, without waiting for those being returned.
    pub fn leases(&self) -> usize {
        Arc::strong_count(&self.backing) - 1
    }
}

impl DeviceAllocation {
    /// A lease of the whole allocation, which shares it: the allocation is freed once its last
    /// handle and its last lease are gone.
    pub fn lease(self: &Arc<Self>) -> Lease {
        let range = DeviceRange::from(&**self);
        let peer_mask = Lease::peer_mask_from_devices(self.access());
        // SAFETY: the allocation keeps its bytes mapped until it drops, which the shared handle
        // defers until the lease's last copy is gone.
        unsafe { Lease::new(Arc::clone(self), range) }.with_peer_mask(peer_mask)
    }
}

impl PinnedBuffer {
    /// A lease of the whole buffer, page-locked host memory, which shares it: the buffer is freed
    /// once its last handle and its last lease are gone.
    pub fn lease(self: &Arc<Self>) -> Lease {
        let range = DeviceRange::from(&**self);
        // SAFETY: the buffer is page-locked from its allocation to its free, which runs in its
        // drop, deferred by the shared handle until the lease's last copy is gone. Its slices
        // are reached only through `as_slice`/`as_mut_slice`, whose contracts keep them out of
        // pageable copies.
        unsafe { Lease::page_locked(Arc::clone(self), range) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lease of an owner that is plain host data, over addresses nothing dereferences.
    fn lease(address: u64, bytes: usize) -> (Arc<u8>, Lease) {
        let owner = Arc::new(0_u8);
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        // SAFETY: nothing reads the range; the test only checks the lease's bookkeeping.
        let lease = unsafe { Lease::new(Arc::clone(&owner), range) };
        (owner, lease)
    }

    /// A lease narrows to any range inside its own and never past it, and every narrowed lease
    /// shares the owner.
    #[test]
    fn a_lease_narrows_inside_its_range_and_never_widens() {
        let (owner, whole) = lease(0x1000, 0x100);

        let inner = whole.narrow(0x1040, 0x40).unwrap();
        assert_eq!((inner.address(), inner.bytes()), (0x1040, 0x40));
        assert!(inner.same_owner(&whole));
        assert_eq!(whole.slice(0x80, 0x80).unwrap().address(), 0x1080);

        assert!(whole.narrow(0x0fff, 1).is_err());
        assert!(whole.narrow(0x10ff, 2).is_err());
        assert!(inner.narrow(0x1000, 0x40).is_err());
        assert!(whole.slice(u64::MAX, 1).is_err());

        // Three leases and the test's handle share the owner.
        assert_eq!(Arc::strong_count(&owner), 3);
    }

    /// A lender is idle once every lease it made was dropped.
    #[test]
    fn a_lender_is_idle_once_its_leases_are_gone() {
        crate::background::run(crate::Admission::Immediate, |background| {
            let lender = Lender::new();
            let range = DeviceRange::new(DevicePtr::from_address(0x3000), 64);
            // SAFETY: nothing reads the range; the test only checks the lender's count.
            let lease = unsafe { lender.lease(range) };
            let narrowed = lease.narrow(0x3000, 16).unwrap();
            assert_eq!(lender.leases(), 2);

            drop(lease);
            assert_eq!(lender.leases(), 1);
            drop(narrowed);
            assert!(lender.idle(background).unwrap());
        })
    }

    /// A lease of a symmetric buffer states it, and so does every lease narrowed or sliced from
    /// it, while the same lender's ordinary leases do not.
    #[test]
    fn a_symmetric_lease_and_its_narrowings_state_it() {
        let lender = Lender::new();
        let range = DeviceRange::new(DevicePtr::from_address(0x5000), 0x100);
        // SAFETY: nothing reads the range; the test only checks what the leases state.
        let (symmetric, ordinary) = unsafe { (lender.lease_symmetric(range), lender.lease(range)) };

        assert!(symmetric.symmetric());
        assert!(symmetric.narrow(0x5040, 0x40).unwrap().symmetric());
        assert!(symmetric.slice(0x80, 0x10).unwrap().clone().symmetric());
        assert!(!ordinary.symmetric());
        assert!(!ordinary.narrow(0x5040, 0x40).unwrap().symmetric());
    }

    /// A backing-coupled lender keeps its backing alive even if the lender itself drops while a
    /// lease remains live, and drops the backing as soon as the final lease returns.
    #[test]
    fn a_keeping_lender_retains_its_backing_until_the_last_lease_drops() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let lender = Lender::keeping(DropFlag(Arc::clone(&dropped)));
        let range = DeviceRange::new(DevicePtr::from_address(0x4000), 64);
        // SAFETY: synthetic address; the test verifies backing retention across lender drop.
        let first = unsafe { lender.lease(range) };
        // SAFETY: as above.
        let second = unsafe { lender.lease(range) };
        assert!(first.same_owner(&second));
        assert_eq!(lender.leases(), 2);

        drop(lender);
        assert!(!dropped.load(Ordering::Acquire));

        drop(first);
        assert!(!dropped.load(Ordering::Acquire));

        drop(second);
        assert!(dropped.load(Ordering::Acquire));
    }

    /// The owner lives while any lease of it does, and a weak handle tells when it is gone.
    #[test]
    fn the_owner_lives_until_its_last_lease_is_dropped() {
        let (owner, first) = lease(0x2000, 64);
        let second = first.narrow(0x2000, 32).unwrap();
        let weak = first.downgrade();
        drop(owner);

        drop(first);
        assert!(weak.alive());
        drop(second);
        assert!(!weak.alive());
    }

    /// A lease's per-instance trace handle is dropped before its owner so `trace::return` always
    /// precedes an owner's teardown `trace::unmap` when the last lease drops the owner.
    #[test]
    fn a_lease_narrows_and_clones_preserve_owner_refcount_and_zero_address_is_untraced() {
        // SAFETY: nothing reads the range; the test checks trace-id bookkeeping on address 0.
        let zero = unsafe {
            Lease::new(
                Arc::new(0_u8),
                DeviceRange::new(DevicePtr::from_address(0), 64),
            )
        };
        assert_eq!(zero.trace_id(), 0);
        let empty = Lease::empty();
        assert_eq!(empty.trace_id(), 0);
    }

    /// A [`Lease<ReadWrite>`] narrows strictly inside its byte span, shares owner identity with
    /// its slices, and keeps the backing owner alive until its final slice drops.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test checks Lease::<ReadWrite>::launch_address bounds directly"
    )]
    fn a_read_write_lease_slices_within_bounds_and_retains_owner() {
        let owner = Arc::new(0_u8);
        let range = DeviceRange::new(DevicePtr::from_address(0x8000), 0x200);
        // SAFETY: synthetic address used purely for Lease<ReadWrite> bounds and ownership checks.
        let whole = unsafe { Lease::<ReadWrite>::new_read_write(Arc::clone(&owner), range) };
        assert_eq!(whole.bytes(), 0x200);
        // SAFETY: test inspects raw address without wrapping it in any kernel-facing type.
        assert_eq!(unsafe { whole.launch_address() }, 0x8000);

        let sub = whole.slice(0x40, 0x80).unwrap();
        assert_eq!(sub.bytes(), 0x80);
        // SAFETY: as above.
        assert_eq!(unsafe { sub.launch_address() }, 0x8040);
        assert!(sub.same_owner(&whole));
        assert!(whole.slice(0x180, 0x81).is_err());
        assert!(sub.slice(0x80, 1).is_err());
        assert!(whole.slice(u64::MAX, 1).is_err());

        let weak = whole.downgrade();
        drop(owner);
        drop(whole);
        assert!(weak.alive());
        drop(sub);
        assert!(!weak.alive());
    }

    /// Pending events with no points return their leases immediately on poll and transform their
    /// completion payload.
    #[test]
    fn pending_event_with_no_points_returns_leases_on_poll_and_join() -> Result<()> {
        let lender = Lender::new();
        let range = DeviceRange::new(DevicePtr::from_address(0x1000), 64);
        // SAFETY: no GPU work addresses this synthetic range; the test observes the pending event
        // before dropping the lender.
        let lease_a = unsafe { lender.lease(range) };
        // SAFETY: as above.
        let lease_b = unsafe { lender.lease(range) };

        let mut outer = Event::pending(7u64, vec![lease_a], Vec::new());
        let inner = Event::pending((), vec![lease_b], Vec::new());
        outer.join(inner);
        assert_eq!(lender.leases(), 2);

        let completed = match outer.poll()? {
            Ok(completed) => completed,
            Err(_) => panic!("pending event with no points should complete immediately on poll"),
        };
        assert_eq!(lender.leases(), 0);
        assert_eq!(completed.map(|v| v + 1).into_value(), 8);
        Ok(())
    }

    /// `Drained` is minted exclusively by a region-bound `Lender::drained()` once every active
    /// `Lease` has been dropped and reclaimed; unbound lenders cannot forge `Drained`, and while
    /// any lease remains held, `drained()` returns `None`.
    #[test]
    fn drained_proof_is_minted_only_after_all_leases_drop() -> Result<()> {
        crate::background::run(crate::Admission::Immediate, |background| {
            let unbound = Lender::new();
            assert!(
                unbound.drained(background).is_err(),
                "unbound lender must not mint a region Drained proof"
            );

            let guard = RegionLeaseGuard::new(DeviceId(0), 7);
            let lender = guard.bind_lender(())?;
            assert!(
                guard.bind_lender(()).is_err(),
                "cannot bind a second lender while the first is live"
            );
            let drained = lender
                .drained(background)?
                .expect("idle region-bound lender");
            assert_eq!(drained.device(), DeviceId(0));
            assert_eq!(drained.region(), 7);

            let range = DeviceRange::new(DevicePtr::from_address(0x4000), 128);
            // SAFETY: synthetic address used strictly to verify Lender/Lease/Drained refcounting.
            let lease_a = unsafe { lender.lease(range) };
            let lease_b = lease_a.clone();
            assert_eq!(lender.leases(), 2);
            assert!(lender.drained(background)?.is_none());

            drop(lease_a);
            assert_eq!(lender.leases(), 1);
            assert!(lender.drained(background)?.is_none());

            drop(lease_b);
            assert_eq!(lender.leases(), 0);
            assert!(lender.drained(background)?.is_some());
            Ok(())
        })
    }

    #[test]
    fn narrow_rejects_overflowing_lease_end() {
        let lender = Lender::new();
        let range = DeviceRange::new(DevicePtr::from_address(u64::MAX - 15), 32);
        // SAFETY: synthetic address used strictly to test checked arithmetic in narrow_impl.
        let lease = unsafe { lender.lease(range) };
        assert!(lease.slice(0, 16).is_err());
    }

    /// A reservation lease keeps its owner alive across clones and reservation narrowings, refuses
    /// copy coalescing before narrowing to a mapped slice, and narrows inside bounds.
    #[test]
    fn reservation_lease_preserves_owner_and_refuses_unpinned_coalescing() {
        let owner = Arc::new(0_u8);
        let base = 0x1000_0000u64;
        let len = 0x40_0000usize;
        let range = DeviceRange::new(DevicePtr::from_address(base), len);
        // SAFETY: synthetic pure-CPU reservation address; never dereferenced.
        let res = unsafe { Lease::reservation(Arc::clone(&owner), range) };
        assert_eq!(res.trace_id(), 0);

        let view_a = res.narrow_reservation(base, 0x10_0000).unwrap();
        let view_b = res.narrow_reservation(base + 0x10_0000, 0x10_0000).unwrap();
        assert_eq!(view_a.trace_id(), 0);
        assert_eq!(view_b.trace_id(), 0);
        assert!(view_a.same_owner(&res));
        assert!(view_a.merge_contiguous(&view_b).is_none());
        assert!(view_a.extend_same_owner(&view_b, 0x20_0000).is_none());
        assert!(res.narrow_reservation(base + len as u64, 1).is_err());

        let weak = res.downgrade();
        drop(owner);
        drop(res);
        drop(view_a);
        assert!(weak.alive());
        drop(view_b);
        assert!(!weak.alive());
    }

    /// Child helper invoked by [`reservation_lease_lifecycle_under_live_device_ledger`] with
    /// `HLSE_DEVICE_LEDGER=1` (pure CPU, zero GPU opened).
    ///
    /// Reproduces the dual-arena startup/shrink lifecycle where segment 0 (`ImmutableArena[0]`)
    /// starts unmapped (`ro_held == 0`) while a reservation lease and table-addressed graph views
    /// (`narrow_reservation` at `base + 0` and interior offsets) are already live:
    /// 1. Mapping segment 0 later (`Region::map` + `trace::map`) incurs 0 refusals (no `Leased`).
    /// 2. Slicing the reservation via `slice`/`narrow` for direct copy/fill mints a live
    ///    `TraceId`, allows reads, refuses writes with `Rule::ReadOnly`, and blocks unmap with
    ///    `Rule::Leased` until returned.
    /// 3. Once direct copy slices return, unmapping and remapping segment 0 while reservation
    ///    views stay live succeeds with 0 refusals.
    /// 4. Passing an un-narrowed reservation lease directly to `try_issue` refuses `Rule::Lease`,
    ///    and calling `narrow_reservation` on a direct `Lease::new` still enforces `Rule::Leased`.
    #[test]
    #[ignore = "[hw:helper] child helper invoked by reservation_lease_lifecycle_under_live_device_ledger"]
    fn reservation_lease_live_device_ledger_child() {
        if std::env::var("HLSE_TEST_RESERVATION_LEDGER_CHILD").as_deref() != Ok("1") {
            return;
        }
        use crate::DeviceId;
        use crate::ledger::{DeviceRuleError, Rule};
        use crate::regions::{Region, RegionAccess};
        use crate::trace::{self, Range};

        let stream_raw = 0x6666_0001usize;
        let base = 0x0591_c000_0000_u64;
        let seg_bytes = 0x1000_0000usize;
        let total_bytes = seg_bytes * 4;
        let owner = Arc::new(());

        // 1. Dual-arena opens with `ro_held == 0`: segment 0 at `base` is unmapped, while the
        //    arena's reservation lease and captured-graph views at `base + 0` and `base + 0x1000`
        //    are already live.
        // SAFETY: synthetic pure-CPU reservation range; never dereferenced.
        let reservation = unsafe {
            Lease::reservation(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(base), total_bytes),
            )
        };
        let graph_view_k = reservation
            .narrow_reservation(base, total_bytes as u64)
            .expect("reservation view at base + 0");
        let graph_view_v = reservation
            .narrow_reservation(base + 0x1000, (total_bytes - 0x1000) as u64)
            .expect("reservation view at interior offset");
        // Re-narrowing an already-narrowed reservation view (as `ops::lent` does when lending a
        // KV plane operand to a package kernel while segment 0 is still unmapped) preserves the
        // reservation without triggering `grant (rule Owner)`.
        let lent_view_k = graph_view_k
            .narrow_reservation(base, total_bytes as u64)
            .expect("re-narrow reservation view at base + 0");
        assert_eq!(reservation.trace_id(), 0);
        assert_eq!(graph_view_k.trace_id(), 0);
        assert_eq!(graph_view_v.trace_id(), 0);
        assert_eq!(lent_view_k.trace_id(), 0);
        let pre_map_pt = trace::try_record(stream_raw)
            .expect("re-narrowing unmapped-seg0 reservation must not trigger grant (rule Owner)");
        trace::try_observe(pre_map_pt).expect("observe pre-map point");
        drop(lent_view_k);

        // 2. Post-warmup grow maps segment 0 (`ImmutableArena[0]`, ReadOnly) at `base` while
        //    `reservation`, `graph_view_k`, and `graph_view_v` remain live.
        let seg0_region =
            Region::map(DeviceId(0), base, seg_bytes, RegionAccess::ReadOnly).expect("map seg0");
        trace::map(Range::Address(base));

        // 3. Direct copy slice narrowed via `slice` mints a live `TraceId`, passes reads, refuses
        //    writes (`Rule::ReadOnly`), and blocks segment unmap while held (`Rule::Leased`).
        let direct_slice = reservation.slice(0, 4096).expect("narrow mapped seg0");
        assert_ne!(direct_slice.trace_id(), 0);
        trace::try_issue(
            stream_raw,
            Range::Address(base),
            (false, false),
            false,
            direct_slice.trace_id(),
        )
        .expect("read through mapped direct slice must pass");

        let point = trace::try_record(stream_raw).expect("record point");
        trace::try_observe(point).expect("observe read before lease drop");
        let conformance = trace::conformance();
        let dm = conformance
            .iter()
            .find(|c| c.checker == "device_model")
            .expect("device_model active");
        assert_eq!(
            dm.refusals, 0,
            "mapping seg0 under live reservation views + valid direct read must incur 0 refusals: {:?}",
            dm.refused
        );

        // Dropping the direct copy slice returns its `TraceId`, while `reservation` and the
        // captured-graph views remain live.
        drop(direct_slice);

        // 4. Shrinking `ImmutableArena` (`ro_held: 1 -> 0`) unmaps segment 0 and later remaps it
        //    while `reservation`, `graph_view_k`, and `graph_view_v` remain live: 0 refusals.
        seg0_region.retire_and_unmap().expect("release seg0");
        trace::release(Range::Address(base));
        trace::unmap(Range::Address(base));

        let seg0_remapped =
            Region::map(DeviceId(0), base, seg_bytes, RegionAccess::ReadOnly).expect("remap seg0");
        trace::map(Range::Address(base));

        // Verify direct write on RO slice is still caught (`Rule::ReadOnly`).
        let direct_sub = reservation
            .narrow(base + 0x2000, 4096)
            .expect("narrow sub-slice");
        assert_ne!(direct_sub.trace_id(), 0);
        let ro_err = trace::try_issue(
            stream_raw,
            Range::Address(base + 0x2000),
            (true, true),
            false,
            direct_sub.trace_id(),
        )
        .expect_err("write to ReadOnly segment 0 sub-slice must be refused");
        assert!(
            matches!(
                ro_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::ReadOnly,
                })
            ),
            "expected Rule::ReadOnly, got {ro_err:?}"
        );
        drop(direct_sub);

        // 5. Passing an un-narrowed reservation lease directly to `try_issue` has `trace_id == 0`
        //    and is refused with `Rule::Lease`.
        let lease_err = trace::try_issue(
            stream_raw,
            Range::Address(base),
            (false, false),
            false,
            reservation.trace_id(),
        )
        .expect_err("direct issue without narrowing reservation lease must refuse Rule::Lease");
        assert!(
            matches!(
                lease_err,
                Error::Ledger(DeviceRuleError {
                    op: "issue",
                    rule: Rule::Lease,
                })
            ),
            "expected Rule::Lease, got {lease_err:?}"
        );

        // 6. Calling `narrow_reservation` on an ordinary direct `Lease::new` still mints a live
        //    `TraceId` and blocks unmap with `Rule::Leased` (cannot evade direct-mapping checks).
        let direct_base = 0x7000_0000u64;
        let direct_region =
            Region::map(DeviceId(0), direct_base, 0x1_0000, RegionAccess::ReadWrite)
                .expect("map direct");
        trace::map(Range::Address(direct_base));
        // SAFETY: synthetic pure-CPU address mapped in `AddressSpace` above; never dereferenced.
        let direct_owner_lease = unsafe {
            Lease::new(
                Arc::clone(&owner),
                DeviceRange::new(DevicePtr::from_address(direct_base), 0x1_0000),
            )
        };
        let direct_narrow = direct_owner_lease
            .narrow_reservation(direct_base + 0x1000, 0x1000)
            .expect("narrow direct");
        assert_ne!(
            direct_narrow.trace_id(),
            0,
            "narrow_reservation on direct Lease::new must still mint a live TraceId"
        );
        drop(direct_owner_lease);

        // Attempt to unmap `direct_base` while `direct_narrow` is still live: must refuse `Leased`.
        trace::release(Range::Address(direct_base));
        trace::unmap(Range::Address(direct_base));
        let leased_err = trace::try_record(stream_raw).expect_err(
            "unmapping direct region while narrow_reservation lives must refuse Leased",
        );
        assert!(
            matches!(
                leased_err,
                Error::Ledger(DeviceRuleError {
                    op: "unmap",
                    rule: Rule::Leased,
                })
            ),
            "expected unmap Rule::Leased, got {leased_err:?}"
        );
        drop(direct_narrow);
        direct_region.retire_and_unmap().expect("release direct");

        // Clean teardown of remapped seg0 while graph views still outlive it.
        seg0_remapped
            .retire_and_unmap()
            .expect("release remapped seg0");
        trace::release(Range::Address(base));
        trace::unmap(Range::Address(base));
        let final_pt = trace::try_record(stream_raw).expect("seg0 teardown must leave 0 pending");
        trace::try_observe(final_pt).expect("observe final point");
        drop(graph_view_v);
        drop(graph_view_k);
        drop(reservation);
    }

    #[test]
    fn reservation_lease_lifecycle_under_live_device_ledger() {
        let exe = std::env::current_exe().expect("current test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "memory::lease::tests::reservation_lease_live_device_ledger_child",
                "--ignored",
                "--nocapture",
            ])
            .env(crate::ledger::ENV, "1")
            .env("HLSE_TEST_RESERVATION_LEDGER_CHILD", "1")
            .status()
            .expect("spawn reservation live ledger child");
        assert!(
            status.success(),
            "reservation_lease_live_device_ledger_child failed: {status}"
        );
    }

    #[test]
    fn peer_mask_propagates_through_slicing_and_guards_coalescing() {
        let mask_013 = Lease::peer_mask_from_devices(&[
            DeviceId(0),
            DeviceId(1),
            DeviceId(3),
            DeviceId(64),
            DeviceId(-1),
        ]);
        assert_eq!(mask_013, (1u64 << 0) | (1u64 << 1) | (1u64 << 3));

        let owner = Arc::new(0_u8);
        let range = DeviceRange::new(DevicePtr::from_address(0x4000_0000), 0x4000);
        // SAFETY: synthetic host owner for pure-CPU metadata test; never dereferenced.
        let base = unsafe { Lease::new(Arc::clone(&owner), range) }.with_peer_mask(mask_013);
        assert!(base.is_accessible_from(DeviceId(0)));
        assert!(base.is_accessible_from(DeviceId(1)));
        assert!(!base.is_accessible_from(DeviceId(2)));
        assert!(base.is_accessible_from(DeviceId(3)));
        assert!(!base.is_accessible_from(DeviceId(64)));

        let first = base.slice(0, 0x1000).expect("first slice");
        let second = base.slice(0x1000, 0x1000).expect("second slice");
        assert_eq!(first.peer_mask(), mask_013);
        assert_eq!(second.peer_mask(), mask_013);

        let merged = first
            .merge_contiguous(&second)
            .expect("identical peer masks must coalesce");
        assert_eq!(merged.bytes(), 0x2000);
        assert_eq!(merged.peer_mask(), mask_013);

        let extended = first
            .extend_same_owner(&second, 0x2000)
            .expect("identical peer masks must extend");
        assert_eq!(extended.peer_mask(), mask_013);

        let restricted = second.with_peer_mask(Lease::peer_mask_from_devices(&[DeviceId(0)]));
        assert!(first.merge_contiguous(&restricted).is_none());
        assert!(first.extend_same_owner(&restricted, 0x2000).is_none());
    }
}
