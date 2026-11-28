//! Leases: owning shares of ranges of device memory.
//!
//! A CUDA graph holds the addresses its nodes read and write, and replays them for as long as it
//! exists, asynchronously to the host. A borrow cannot state that: the graph outlives every scope
//! that made it and sits beside the owners of its memory. A [`Lease`] is the graph's share of the
//! owner instead: a reference-counted handle of the owner with the range it lends, so the owner's
//! release of the range, which runs when its last share drops, cannot happen while a lease of it
//! is held.
//!
//! Only an owner mints a lease ([`Lease::new`], whose contract is the owner's), and a lease only
//! narrows ([`Lease::narrow`]), so a range reached through a lease lies inside memory its owner
//! keeps mapped. The tensors and kernel operands of `ops` carry the lease of the memory they view,
//! and a capture keeps every lease its launches named, which makes "a graph outlives the memory it
//! captured" unrepresentable for every address that reaches a kernel through them.
//!
//! A lease keeps the range mapped and at its addresses. It says nothing about what the bytes mean:
//! an index into a device table that names a page the table's owner gave back is outside it.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Weak};

use crate::{DeviceAllocation, DevicePtr, DeviceRange, Error, Point, Result, Stream};

/// The owner a lease shares.
type Owner = Arc<dyn Any + Send + Sync>;

/// An owning share of the range `[address, address + bytes)` of device memory: while any lease of
/// an owner exists, the owner exists, and so does the memory it keeps mapped.
#[derive(Clone)]
pub struct Lease {
    owner: Owner,
    range: DeviceRange,
}

impl fmt::Debug for Lease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Lease")
            .field("owner", &self.id())
            .field("address", &self.address())
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl Lease {
    /// A lease of `range` that shares `owner`.
    ///
    /// # Safety
    ///
    /// `owner` keeps every byte of `range` mapped, at its addresses, and gives none of them to any
    /// other use for as long as it exists: its release of the range happens in its drop, or in an
    /// explicit release that it refuses or defers while it is shared beyond the owner's own handle.
    pub unsafe fn new<T: Any + Send + Sync>(owner: Arc<T>, range: DeviceRange) -> Self {
        Self { owner, range }
    }

    /// A lease of no bytes: what a context that allocates nothing (a weight load's) is given
    /// as its region. It keeps nothing mapped, and narrows to nothing else.
    pub fn empty() -> Self {
        Self {
            owner: Arc::new(()),
            range: DeviceRange::new(DevicePtr::from_address(0), 0),
        }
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

    /// The range's length in bytes.
    pub fn bytes(&self) -> u64 {
        self.range.bytes() as u64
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
        if !self.covers(address, bytes) {
            return Err(Error::invalid(format!(
                "{bytes} bytes at {address:#x} lie outside the lease of {} bytes at {:#x}",
                self.bytes(),
                self.address()
            )));
        }
        let bytes = usize::try_from(bytes)
            .map_err(|_| Error::invalid("a lease larger than the address space"))?;
        Ok(Self {
            owner: Arc::clone(&self.owner),
            range: DeviceRange::new(DevicePtr::from_address(address), bytes),
        })
    }

    /// The `bytes` from byte `offset` of the range, of the same owner.
    ///
    /// # Errors
    ///
    /// As [`Lease::narrow`].
    pub fn slice(&self, offset: u64, bytes: u64) -> Result<Self> {
        let address = self
            .address()
            .checked_add(offset)
            .ok_or_else(|| Error::invalid("a lease's offset past the address space"))?;
        self.narrow(address, bytes)
    }

    /// The identity of the owner: equal for every lease of one owner, whatever range it lends.
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.owner).cast::<()>() as usize
    }

    /// Whether `other` shares the same owner.
    pub fn same_owner(&self, other: &Self) -> bool {
        self.id() == other.id()
    }

    /// A handle that names the owner without keeping it: what a registry that must not extend
    /// the memory's life keeps ([`WeakLease::alive`] tells whether the owner still exists).
    pub fn downgrade(&self) -> WeakLease {
        WeakLease(Arc::downgrade(&self.owner))
    }

    /// Returns `leases` once the device has run everything queued on `stream` so far: a point is
    /// recorded there, and the reclaimer drops the leases after it is observed
    /// ([`crate::reclaim::defer`]). What a launch the host does not wait for (a replay, an eager
    /// forward) holds its memory with: the memory stays leased until the launch completed on the
    /// device, not until the host call that issued it returned. A stream on which no point can be
    /// recorded (a context that faulted) is waited for whole instead.
    pub fn return_behind(leases: Vec<Self>, stream: &Stream) {
        if leases.is_empty() {
            return;
        }
        let point = Point::record(stream);
        let stream = stream.clone();
        crate::reclaim::defer(move || {
            let waited = match point {
                Ok(point) => point.wait().map(drop),
                Err(_) => stream.synchronize(),
            };
            // The leases go whatever the wait reported: a device whose work failed runs none of
            // it any longer.
            drop(leases);
            waited
        });
    }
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

/// What an owner whose release is an explicit call lends its memory from: every lease it makes
/// shares it, and the owner's release completes only once none does ([`Lender::idle`]).
///
/// An owner released by its drop (a [`DeviceAllocation`]) leases itself. An owner released by a
/// call that can fail, that meets other ranks or that hands the addresses to another use (a
/// pool's region, an expert transport, a communicator's window) keeps a lender beside its memory:
/// it asks the lender whether the memory is still leased before the call, and keeps the memory
/// mapped, at its addresses and out of any other use, while it is.
pub struct Lender(Arc<()>);

impl fmt::Debug for Lender {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Lender")
            .field("leases", &(Arc::strong_count(&self.0) - 1))
            .finish()
    }
}

impl Default for Lender {
    fn default() -> Self {
        Self::new()
    }
}

impl Lender {
    /// A lender of no lease yet.
    pub fn new() -> Self {
        Self(Arc::new(()))
    }

    /// A lease of `range`, which this lender's owner lends.
    ///
    /// # Safety
    ///
    /// The lender's owner keeps every byte of `range` mapped, at its addresses, and gives none of
    /// them to any other use until [`Lender::idle`] states that no lease of it is held.
    pub unsafe fn lease(&self, range: DeviceRange) -> Lease {
        // SAFETY: forwarded from the caller, whose release asks `idle` first.
        unsafe { Lease::new(Arc::clone(&self.0), range) }
    }

    /// Whether no lease of this lender is held, once every lease dropped so far was returned: a
    /// captured graph returns its leases after its last replay completed, through the reclaimer
    /// ([`crate::reclaim`]), so this first waits for the releases queued there.
    ///
    /// # Errors
    ///
    /// [`crate::reclaim::flush`]'s: the reclaimer thread exited, or a deferred release failed.
    pub fn idle(&self) -> Result<bool> {
        crate::reclaim::flush()?;
        Ok(self.leases() == 0)
    }

    /// As [`Lender::idle`], as the precondition of the release of `what`.
    ///
    /// # Errors
    ///
    /// [`Error::Leased`] while a lease is held; as [`Lender::idle`].
    pub fn require_idle(&self, what: &'static str) -> Result<()> {
        match self.idle()? {
            true => Ok(()),
            false => Err(Error::Leased {
                what,
                leases: self.leases(),
            }),
        }
    }

    /// The leases of this lender held now, without waiting for those being returned.
    pub fn leases(&self) -> usize {
        Arc::strong_count(&self.0) - 1
    }
}

impl DeviceAllocation {
    /// A lease of the whole allocation, which shares it: the allocation is freed once its last
    /// handle and its last lease are gone.
    pub fn lease(self: &Arc<Self>) -> Lease {
        let range = DeviceRange::new(DevicePtr::from_address(self.address()), self.len());
        // SAFETY: the allocation keeps its bytes mapped until it drops, which the shared handle
        // defers until the lease's last copy is gone.
        unsafe { Lease::new(Arc::clone(self), range) }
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
        let lender = Lender::new();
        let range = DeviceRange::new(DevicePtr::from_address(0x3000), 64);
        // SAFETY: nothing reads the range; the test only checks the lender's count.
        let lease = unsafe { lender.lease(range) };
        let narrowed = lease.narrow(0x3000, 16).unwrap();
        assert_eq!(lender.leases(), 2);

        drop(lease);
        assert_eq!(lender.leases(), 1);
        drop(narrowed);
        assert!(lender.idle().unwrap());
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
}
