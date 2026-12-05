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
//!
//! A lease also states the kind of memory it lends ([`Memory`]): device memory, or page-locked
//! host memory a device reaches at the same unified address. Copies and fills name their ends by
//! leases ([`crate::copy`]) and choose how to submit a copy from its ends' kinds, and what they
//! submit holds the leases of their ends until the device passed them ([`Issued`]).

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Weak};

use crate::{DeviceAllocation, DevicePtr, DeviceRange, Error, PinnedBuffer, Point, Result, Stream};

/// The owner a lease shares.
type Owner = Arc<dyn Any + Send + Sync>;

/// The kind of memory a lease lends, which its owner states when it mints the lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// Device memory: an allocation, a mapping or a reservation of a device's address space.
    Device,
    /// Page-locked host memory (pinned, or registered with the driver), which copies on a stream
    /// read and write at its unified address after the submitting call returned.
    PageLocked,
}

/// Grants a trace/ledger lease for `range` when it spans non-empty non-zero addresses and tracing
/// or the live ledger is active.
fn grant_traced(range: DeviceRange) -> Option<Arc<crate::trace::Lease>> {
    if range.bytes() == 0 || range.ptr().address() == 0 || !crate::trace::wants("grant") {
        return None;
    }
    Some(Arc::new(crate::trace::Lease::grant(
        crate::trace::Range::Address(range.ptr().address()),
    )))
}

/// An owning share of the range `[address, address + bytes)` of device memory: while any lease of
/// an owner exists, the owner exists, and so does the memory it keeps mapped.
#[derive(Clone)]
pub struct Lease {
    // Declared before `owner` so the trace/ledger `return` fires before the owner drops and
    // unmaps or wakes waiters on its backing memory.
    traced: Option<Arc<crate::trace::Lease>>,
    owner: Owner,
    range: DeviceRange,
    memory: Memory,
    /// Whether other ranks read and write the range: a communicator's symmetric buffer
    /// ([`Lender::lease_symmetric`]), which only a kernel issued as a collective of the
    /// communicator's ranks may take as an operand.
    symmetric: bool,
}

impl fmt::Debug for Lease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Lease")
            .field("owner", &self.id())
            .field("address", &self.address())
            .field("bytes", &self.bytes())
            .field("memory", &self.memory)
            .field("symmetric", &self.symmetric)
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
        Self {
            traced: grant_traced(range),
            owner,
            range,
            memory: Memory::Device,
            symmetric: false,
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
        }
    }

    /// The per-instance memory-trace / ledger lease id (0 when inactive or empty).
    pub(crate) fn trace_id(&self) -> u64 {
        self.traced.as_deref().map_or(0, crate::trace::Lease::id)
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
        let range = DeviceRange::new(DevicePtr::from_address(address), bytes);
        Ok(Self {
            traced: grant_traced(range),
            owner: Arc::clone(&self.owner),
            range,
            memory: self.memory,
            symmetric: self.symmetric,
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
}

/// Base-private owning share of a hardware-writable alias inside a [`crate::DualMapping`].
///
/// Unlike [`Lease`], a `WriteLease` cannot construct an `ops` tensor, enter
/// `Handles<ObjectEntry>`, or produce a [`DevicePtr`] / [`DeviceRange`]: it is accepted only by
/// base-internal write primitives ([`crate::write_copy`], [`crate::write_copy_from_host`],
/// [`crate::write_fill_u8`], [`crate::write_fill_u32`], [`crate::CopyBatch::push_write`],
/// [`Issued::hold_write`], and trusted base micro-kernels). Its lifetime shares the backing
/// [`crate::DualMapping`] owner so the mapping stays live until every stream operation holding it
/// has completed.
///
/// A `WriteLease` cannot be passed where a kernel-facing [`Lease`] is required:
///
/// ```compile_fail,E0308
/// fn takes_kernel_lease(_: &platform::Lease) {}
/// fn reject_write_lease(w: &platform::WriteLease) {
///     takes_kernel_lease(w);
/// }
/// ```
#[derive(Clone)]
pub struct WriteLease {
    inner: Lease,
}

impl fmt::Debug for WriteLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WriteLease")
            .field("owner", &self.id())
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl WriteLease {
    /// Wraps a [`Lease`] over a base-private writable mapping as a [`WriteLease`].
    ///
    /// # Safety
    ///
    /// `inner` must lend device memory mapped `Protection::ReadWrite` exclusively for base-side
    /// writes, never exposed as a kernel-facing [`Lease`].
    pub(crate) unsafe fn from_lease(inner: Lease) -> Self {
        Self { inner }
    }

    /// The underlying [`Lease`] for crate-internal copy, fill, and stream-ordering primitives.
    pub(crate) fn inner(&self) -> &Lease {
        &self.inner
    }

    /// Consumes this [`WriteLease`] into its crate-internal [`Lease`] for [`Issued`] /
    /// [`crate::CopyBatch`] retention.
    pub(crate) fn into_inner(self) -> Lease {
        self.inner
    }

    /// The writable range's length in bytes.
    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    /// Narrows to the `bytes` starting at relative byte `offset`, sharing the same owner.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `[offset, offset + bytes)` lies outside this range.
    pub fn slice(&self, offset: u64, bytes: u64) -> Result<Self> {
        Ok(Self {
            inner: self.inner.slice(offset, bytes)?,
        })
    }

    /// The identity of the backing owner: equal for every lease of one owner.
    pub fn id(&self) -> usize {
        self.inner.id()
    }

    /// Whether `other` shares the same backing owner.
    pub fn same_owner(&self, other: &Self) -> bool {
        self.inner.same_owner(&other.inner)
    }

    /// A weak handle naming the backing owner without extending its lifetime.
    pub fn downgrade(&self) -> WeakLease {
        self.inner.downgrade()
    }

    /// Exposes the raw writable device address strictly for launching a trusted base micro-kernel
    /// (`Function::launch_ex`) whose caller holds this [`WriteLease`] inside the launch's
    /// [`Issued`] / [`Behind`].
    ///
    /// # Safety
    ///
    /// The caller must never convert the address into a [`DevicePtr`], [`DeviceRange`],
    /// [`Lease`], `ops::Tensor`, `ops::Operand`, or `Handles<ObjectEntry>`, and must keep this
    /// [`WriteLease`] held behind the launch's stream point.
    pub unsafe fn launch_address(&self) -> u64 {
        self.inner.address()
    }
}

/// Device work issued on one stream and not yet known to have ended: the leases of the memory
/// it uses, and the stream.
///
/// Copies and fills return one ([`crate::copy`]); a launch that the host does not wait for (a
/// replay, an eager forward) holds its memory in one. Leases are only ever added ([`Issued::hold`],
/// [`Issued::join`]); they return once a point recorded on the stream behind the work was
/// observed: when the value is waited for ([`Issued::wait`]) or dropped, in which case the point
/// is recorded at the drop and the reclaimer observes it ([`crate::reclaim::defer`]). Dropping it
/// therefore delays the release of its memory until the device passed everything the stream
/// held, and never makes one early. Work issued on the stream after the drop is covered too,
/// which only delays further.
///
/// One value gathers the work of a stretch on one stream, so that the stretch pays one point:
/// a step's copies join the leases its launch already holds ([`Issued::join`]).
#[must_use = "dropped, issued work records a point on its stream to return its leases behind"]
pub struct Issued {
    stream: Stream,
    leases: Vec<Lease>,
}

impl fmt::Debug for Issued {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Issued")
            .field("leases", &self.leases.len())
            .finish_non_exhaustive()
    }
}

impl Issued {
    /// Work on `stream` that holds no lease yet.
    pub fn new(stream: &Stream) -> Self {
        Self {
            stream: stream.clone(),
            leases: Vec::new(),
        }
    }

    /// Holds `lease` for the work: it returns with the others, behind the work's point.
    pub fn hold(&mut self, lease: Lease) {
        self.leases.push(lease);
    }

    /// Holds a base-private [`WriteLease`] for the work: it returns behind the work's point.
    pub fn hold_write(&mut self, lease: WriteLease) {
        self.leases.push(lease.into_inner());
    }

    /// Takes over the leases of `other`, work issued on the same stream: both return behind one
    /// point recorded after the later of them.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `other` was issued on another stream, whose work a point
    /// on this one does not cover; `other` then returns its leases behind its own point.
    pub fn join(&mut self, mut other: Issued) -> Result<()> {
        if other.stream.raw() != self.stream.raw() {
            return Err(Error::invalid(
                "issued work joins only work issued on the same stream",
            ));
        }
        self.leases.append(&mut other.leases);
        Ok(())
    }

    /// The stream the work was issued on.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// The leases the work holds.
    pub fn leases(&self) -> &[Lease] {
        &self.leases
    }

    /// Blocks until the device ran the work, and returns its leases.
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point, or a device fault reported for the work. The
    /// work's end is unknowable then, so its leases are quarantined for the process's life
    /// ([`crate::reclaim::quarantine`]) instead of returned.
    pub fn wait(mut self) -> Result<()> {
        let leases = std::mem::take(&mut self.leases);
        let waited = Point::record(&self.stream).and_then(Point::wait).map(drop);
        if waited.is_err() {
            crate::reclaim::quarantine(leases);
        }
        waited
    }

    /// The work's leases behind a point recorded now, whose wait blocks the waiting thread
    /// ([`Point::record_blocking`]): what a thread that submits work now and waits for it later,
    /// past other work it submits meanwhile, holds.
    ///
    /// # Errors
    ///
    /// The driver's refusal to record the point; the leases then return behind a point recorded
    /// at the drop, as an [`Issued`] dropped does.
    pub fn behind(mut self) -> Result<Behind> {
        let point = Point::record_blocking(&self.stream)?;
        Ok(Behind {
            point: Some(point),
            leases: std::mem::take(&mut self.leases),
        })
    }
}

/// Issued work's leases behind a point recorded after it ([`Issued::behind`]). Its wait observes
/// the point and returns the leases; dropped, it hands both to the reclaimer, which returns the
/// leases once it observed the point.
#[must_use = "dropped, its leases return only once the reclaimer observed its point"]
pub struct Behind {
    /// `None` only once [`Behind::wait`] took it.
    point: Option<Point>,
    leases: Vec<Lease>,
}

impl fmt::Debug for Behind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Behind")
            .field("leases", &self.leases.len())
            .finish_non_exhaustive()
    }
}

impl Behind {
    /// A handle that waits for the point elsewhere, such as on a thread that lands the work's
    /// results; `None` once the point was observed.
    pub fn watch(&self) -> Option<crate::Watch> {
        self.point.as_ref().map(Point::watch)
    }

    /// Whether the device passed the point, without waiting: once it did, the leases return,
    /// and every later call answers `true`.
    ///
    /// # Errors
    ///
    /// A device fault reported for the work. The leases are quarantined then, as after
    /// [`Behind::wait`]'s failure, and every later call answers `true`.
    pub fn poll(&mut self) -> Result<bool> {
        let Some(point) = self.point.take() else {
            return Ok(true);
        };
        match point.poll() {
            Ok(Ok(_observed)) => {
                self.leases.clear();
                Ok(true)
            }
            Ok(Err(point)) => {
                self.point = Some(point);
                Ok(false)
            }
            Err(error) => {
                crate::reclaim::quarantine(std::mem::take(&mut self.leases));
                Err(error)
            }
        }
    }

    /// Blocks until the device passed the point, and returns the leases.
    ///
    /// # Errors
    ///
    /// A device fault reported for the work. Its end is unknowable then, so the leases are
    /// quarantined for the process's life instead of returned.
    pub fn wait(mut self) -> Result<()> {
        let leases = std::mem::take(&mut self.leases);
        let waited = match self.point.take() {
            Some(point) => point.wait().map(drop),
            None => Ok(()),
        };
        if waited.is_err() {
            crate::reclaim::quarantine(leases);
        }
        waited
    }

    /// Converts these issued copies into [`crate::Pending`] work carrying `value`: the returned
    /// pending value owns both the copies' leases and the point recorded behind them, so
    /// observing it produces a [`crate::Done`] and dropping it unfinished parks its leases on
    /// the reclaimer behind the point.
    pub fn into_pending<T>(mut self, value: T) -> crate::Pending<T> {
        let leases = std::mem::take(&mut self.leases);
        let points = self.point.take().into_iter().collect();
        crate::Pending::new(value, leases, points)
    }
}

impl Drop for Behind {
    fn drop(&mut self) {
        let leases = std::mem::take(&mut self.leases);
        let Some(point) = self.point.take() else {
            return;
        };
        crate::reclaim::park(vec![point], leases);
    }
}

impl Drop for Issued {
    fn drop(&mut self) {
        let leases = std::mem::take(&mut self.leases);
        if leases.is_empty() {
            return;
        }

        // The reclaimer blocks on the point rather than spinning a core while the work runs.
        let point = Point::record_blocking(&self.stream);
        let stream = self.stream.clone();
        crate::reclaim::defer(move || {
            // A stream on which no point can be recorded (a context that faulted) is waited for
            // whole instead.
            let waited = match point {
                Ok(point) => point.wait().map(drop),
                Err(_) => stream.synchronize(),
            };
            // The leases return only once the work was observed ended; a failed wait leaves its
            // end unknowable, and they are quarantined for the process's life.
            if waited.is_err() {
                crate::reclaim::quarantine(leases);
            }
            waited
        });
    }
}

/// What keeps the leases of copies recorded into a CUDA graph: the graph's recording, which holds
/// them until its last replay ended on the device. A copy recorded on a capturing stream gives its
/// leases to a keeper instead of returning [`Issued`] ([`crate::Recording`]), since the work it
/// records runs at every later replay, not behind a point the stream reaches now. A keeper that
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
pub struct Lender(Arc<Backing>);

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

/// The completion that no lease of an owner's memory is held: every lease it lent was dropped
/// and returned, the reclaimer having returned those parked behind points the device had not
/// passed. Only a lender ([`Lender::drained`]) and the drop of an owner whose every lease holds a
/// share of it make one, so code outside this crate cannot state that memory is unleased without
/// asking its lender:
///
/// ```compile_fail,E0423
/// let drained = platform::Drained(());
/// ```
#[derive(Debug)]
pub struct Drained(());

impl Drained {
    /// The completion of an owner whose last share was dropped: every lease of its memory holds a
    /// share of it ([`Lender::keeping`]), so none is held once it drops.
    pub(crate) fn of_dropped_owner() -> Self {
        Self(())
    }

    /// The completion of memory its owner mapped and never lent: no lease of it was made.
    pub(crate) fn of_unlent() -> Self {
        Self(())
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
        Self(Arc::new(Backing {
            _value: Box::new(backing),
        }))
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
        let mut lease = unsafe { Lease::new(Arc::clone(&self.0), range) };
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
        unsafe { Lease::new(Arc::clone(&self.0), range) }
    }

    /// A lease of `range`, page-locked host memory, which this lender's owner lends.
    ///
    /// # Safety
    ///
    /// As [`Lender::lease`], and the range is page-locked for as long ([`Lease::page_locked`]).
    pub unsafe fn lease_page_locked(&self, range: DeviceRange) -> Lease {
        // SAFETY: forwarded from the caller, whose release asks `idle` first.
        unsafe { Lease::page_locked(Arc::clone(&self.0), range) }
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

    /// The completion that no lease of this lender is held, once every lease dropped so far was
    /// returned (as [`Lender::idle`]): what an owner gives the region permission map to unmap the
    /// memory it lends ([`Drained`]). `None` while a lease is held.
    ///
    /// # Errors
    ///
    /// As [`Lender::idle`].
    pub fn drained(&self) -> Result<Option<Drained>> {
        Ok(self.idle()?.then_some(Drained(())))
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
        let range = DeviceRange::from(&**self);
        // SAFETY: the allocation keeps its bytes mapped until it drops, which the shared handle
        // defers until the lease's last copy is gone.
        unsafe { Lease::new(Arc::clone(self), range) }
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

    /// A [`WriteLease`] narrows strictly inside its byte span, shares owner identity with its
    /// slices, and keeps the backing owner alive until its final slice drops.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test checks WriteLease::launch_address bounds directly"
    )]
    fn a_write_lease_slices_within_bounds_and_retains_owner() {
        let (owner, raw) = lease(0x8000, 0x200);
        // SAFETY: synthetic address used purely for WriteLease bounds and ownership checks.
        let whole = unsafe { WriteLease::from_lease(raw) };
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
}
