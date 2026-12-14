//! Launch-scoped arena extent and lease-return synchronization.
//!
//! Tracks the currently held byte extent of the arena (`Extent`) and the leases of every in-flight
//! launch or copy that addresses it, so segment give-back can wait for every lease covering the
//! released tail to return before unmapping physical memory.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

use platform::{DeviceRange, Lease, ReadWrite};

use crate::error::{Error, Result};
use crate::process::control::host::CancelSignal;
use crate::storage::allocation::Storage;

/// Per-waiter Linux `eventfd` registry used alongside a `Condvar` so event-driven lease drains
/// wake immediately on EITHER lease return OR an epoch's [`CancelSignal`] without polling or
/// arbitrary timeout bounds.
#[derive(Debug, Default)]
pub(crate) struct EventWaiters {
    next_id: u64,
    fds: Vec<(u64, Arc<OwnedFd>)>,
}

impl EventWaiters {
    /// Signals every registered waiter `eventfd` (non-blocking 8-byte write).
    pub(crate) fn wake_all(&self) {
        let one: u64 = 1;
        for (_, fd) in &self.fds {
            // SAFETY: `fd` is a valid non-blocking eventfd owned by the `Arc<OwnedFd>` and `&one`
            // is an initialized 8-byte increment per `eventfd(2)`.
            let _ = unsafe {
                libc::write(
                    fd.as_raw_fd(),
                    std::ptr::from_ref(&one).cast::<libc::c_void>(),
                    std::mem::size_of::<u64>(),
                )
            };
        }
    }

    fn register(&mut self, fd: Arc<OwnedFd>) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.fds.push((id, fd));
        id
    }

    fn unregister(&mut self, id: u64) {
        if let Some(pos) = self.fds.iter().position(|&(entry, _)| entry == id) {
            self.fds.swap_remove(pos);
        }
    }
}

fn new_wait_eventfd() -> Option<Arc<OwnedFd>> {
    // SAFETY: `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)` is a valid Linux syscall.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    (fd >= 0).then(|| {
        // SAFETY: `fd >= 0` is a newly created valid file descriptor owned exclusively here.
        Arc::new(unsafe { OwnedFd::from_raw_fd(fd) })
    })
}

fn drain_wait_eventfd(fd: &OwnedFd) {
    let mut counter: u64 = 0;
    // SAFETY: `fd` is a valid non-blocking eventfd and `&mut counter` is 8 writable bytes.
    let _ = unsafe {
        libc::read(
            fd.as_raw_fd(),
            std::ptr::from_mut(&mut counter).cast::<libc::c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
}

fn poll_wait_or_cancel(wait_fd: &OwnedFd, cancel_fd: i32) {
    let mut fds = [
        libc::pollfd {
            fd: wait_fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: cancel_fd,
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    loop {
        // SAFETY: `fds` points to 2 initialized `pollfd` entries for the duration of the syscall.
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return;
    }
}

/// Blocks until `is_ready(&state)` returns `true` or `cancel` triggers, using a per-waiter
/// `eventfd` polled alongside `cancel.wake_fd()` (zero polling, zero arbitrary deadlines).
///
/// Returns `Ok(())` once `is_ready` holds, or `Err(on_cancel(&state))` if `cancel` fired before
/// `is_ready` became true.
pub(crate) fn wait_state_or_cancel<S, E>(
    mutex: &Mutex<S>,
    condvar: &Condvar,
    cancel: Option<&CancelSignal>,
    mut waiters_of: impl FnMut(&mut S) -> &mut EventWaiters,
    mut is_ready: impl FnMut(&S) -> bool,
    on_cancel: impl FnOnce(&S) -> E,
) -> std::result::Result<(), E> {
    let mut state = mutex.lock().unwrap_or_else(PoisonError::into_inner);
    if is_ready(&state) {
        return Ok(());
    }
    if cancel.is_some_and(CancelSignal::is_cancelled) {
        return Err(on_cancel(&state));
    }

    let Some(cancel_sig) = cancel else {
        while !is_ready(&state) {
            state = condvar.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        return Ok(());
    };

    let Some((wait_fd, cancel_fd)) = cancel_sig
        .wake_fd()
        .and_then(|cfd| new_wait_eventfd().map(|wfd| (wfd, cfd)))
    else {
        while !is_ready(&state) {
            if cancel_sig.is_cancelled() {
                return Err(on_cancel(&state));
            }
            state = condvar.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        return Ok(());
    };

    let id = waiters_of(&mut state).register(Arc::clone(&wait_fd));
    loop {
        if is_ready(&state) {
            waiters_of(&mut state).unregister(id);
            return Ok(());
        }
        if cancel_sig.is_cancelled() {
            waiters_of(&mut state).unregister(id);
            return Err(on_cancel(&state));
        }
        // Drain `wait_fd` while STILL holding `mutex`: any `Drop` that updates `state` and calls
        // `waiters.wake_all()` after we unlock MUST happen strictly after this drain, so `poll`
        // can never miss a wakeup.
        drain_wait_eventfd(&wait_fd);
        drop(state);
        poll_wait_or_cancel(&wait_fd, cancel_fd);
        state = mutex.lock().unwrap_or_else(PoisonError::into_inner);
    }
}

/// The bytes of the region's memory the arena holds now, from its start (module documentation,
/// "The held extent"): the units of the segments it has not given back, all of them for an arena
/// that does not split. A runner shares it with the arena and states it to every step it stages,
/// so the step reads the extent the arena held when the step was issued.
///
/// It also lends the region to the launches that address it by index ([`Extent::lease`]): a
/// replay or an eager forward leases the held extent as it is issued and returns the lease once
/// the device ran it ([`platform::Issued`]), as does every copy and fill of its pages
/// ([`Arena::range`]), and a give-back waits for every lease that
/// reaches the units it gives back ([`Extent::wait_returned`]) before it unmaps them. A graph does
/// not lease the region for its life: its pages are reached by index, through tables the arena
/// keeps inside the extent, so a launch, not a graph, is what still reaches a unit after the
/// extent shrank.
#[derive(Clone, Debug)]
pub(crate) struct Extent(Arc<Held>);

/// The state an [`Extent`] shares.
#[derive(Debug)]
struct Held {
    /// The held extent, and the ends of the launches' live leases, by end with their count.
    ledger: Mutex<Ledger>,
    /// Signalled when a lease is returned.
    returned: Condvar,
    /// The arena's storage, which a lease keeps; `None` for an arena of no device, whose
    /// launches address nothing.
    storage: Option<Weak<Storage>>,
    /// Exclusive arena byte offset of the end of the highest step-page chunk that is mapped and
    /// zeroed. Read lock-free by `ModelRunner::bounds` (`Column::Bound`) on every step, so
    /// `prepare_inputs` bounds every spare page by it on the device. Chunks map and release on
    /// their own, so a chunk below it may be unmapped: the host refuses a row of such a chunk
    /// before it stages it (`KvStorage::require_step_slot_mapped`).
    step_end: AtomicU64,
    /// Explicit epoch [`CancelSignal`] checked by lease-drain waits so draining never depends on
    /// thread-local context state.
    cancel: Option<Arc<CancelSignal>>,
}

#[derive(Debug, Default)]
struct Ledger {
    bytes: u64,
    ro_bytes: u64,
    live: BTreeMap<u64, usize>,
    ro_live: BTreeMap<u64, usize>,
    /// The number the next lease takes, in the order the leases are taken.
    next_launch: u64,
    /// The numbers of the leases not yet returned.
    launches: std::collections::BTreeSet<u64>,
    waiters: EventWaiters,
}

/// A launch's share of the region, returned to the ledger when its lease drops.
struct Launched {
    held: Arc<Held>,
    end: u64,
    ro_end: u64,
    /// The lease's number in the order the leases were taken ([`Extent::launch_mark`]).
    launch: u64,
    /// Keeps the arena's storage mapped while the launch may run; `None` for an arena of no
    /// device.
    _storage: Option<Arc<Storage>>,
}

impl Drop for Launched {
    fn drop(&mut self) {
        let mut ledger = self
            .held
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = ledger.live.get_mut(&self.end) {
            *count -= 1;
            if *count == 0 {
                ledger.live.remove(&self.end);
            }
        }
        if let Some(count) = ledger.ro_live.get_mut(&self.ro_end) {
            *count -= 1;
            if *count == 0 {
                ledger.ro_live.remove(&self.ro_end);
            }
        }
        ledger.launches.remove(&self.launch);
        ledger.waiters.wake_all();
        drop(ledger);
        self.held.returned.notify_all();
    }
}

impl Extent {
    /// An extent of `bytes` over `storage`, wired to explicit epoch `cancel` (or `storage`'s bound
    /// cancellation signal when `cancel` is `None`).
    pub(super) fn new(
        bytes: u64,
        storage: Option<&Arc<Storage>>,
        cancel: Option<Arc<CancelSignal>>,
    ) -> Self {
        let cancel = cancel.or_else(|| storage.and_then(|s| s.cancel().cloned()));
        Self(Arc::new(Held {
            ledger: Mutex::new(Ledger {
                bytes,
                ro_bytes: bytes,
                live: BTreeMap::new(),
                ro_live: BTreeMap::new(),
                next_launch: 0,
                launches: std::collections::BTreeSet::new(),
                waiters: EventWaiters::default(),
            }),
            returned: Condvar::new(),
            storage: storage.map(Arc::downgrade),
            step_end: AtomicU64::new(bytes),
            cancel,
        }))
    }

    fn ledger(&self) -> std::sync::MutexGuard<'_, Ledger> {
        self.0.ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Explicit epoch [`CancelSignal`] bound to this extent, if any.
    pub(crate) fn cancel(&self) -> Option<&CancelSignal> {
        self.0.cancel.as_deref()
    }

    /// Cloned [`CancelSignal`] bound to this extent, if any.
    pub(crate) fn cancel_arc(&self) -> Option<Arc<CancelSignal>> {
        self.0.cancel.as_ref().map(Arc::clone)
    }

    /// The bytes the arena holds now.
    pub(crate) fn bytes(&self) -> u64 {
        self.ledger().bytes
    }

    /// States that the arena's unified upper extent is `bytes`.
    pub(crate) fn set(&self, bytes: u64) {
        self.ledger().bytes = bytes;
    }

    /// States that the `ImmutableArena` extent is `ro_bytes`.
    pub(crate) fn set_ro(&self, ro_bytes: u64) {
        self.ledger().ro_bytes = ro_bytes;
    }

    /// Exclusive arena byte offset up to which step-page chunks are currently mapped.
    pub(crate) fn step_end(&self) -> u64 {
        self.0.step_end.load(Ordering::Acquire)
    }

    /// States the exclusive end of the highest mapped step-page chunk.
    pub(crate) fn set_step_end(&self, step_end: u64) {
        self.0.step_end.store(step_end, Ordering::Release);
    }

    /// The number the next launch lease takes: every lease taken before this call has a lower
    /// one ([`Self::wait_launched_before`]).
    pub(crate) fn launch_mark(&self) -> u64 {
        self.ledger().next_launch
    }

    /// Waits until every launch lease taken before `mark` ([`Self::launch_mark`]) was returned,
    /// whatever the leases taken since, aborting if this extent's bound [`CancelSignal`] fires.
    /// A release of step pages that no step issued from now on addresses waits for the steps
    /// issued before it alone, so a worker that keeps launching never holds it back.
    pub(crate) fn wait_launched_before(&self, mark: u64) -> Result<()> {
        wait_state_or_cancel(
            &self.0.ledger,
            &self.0.returned,
            self.0.cancel.as_deref(),
            |ledger| &mut ledger.waiters,
            |ledger| ledger.launches.range(..mark).next().is_none(),
            |ledger| {
                let reaching = ledger.launches.range(..mark).count();
                Error::Invalid(format!(
                    "epoch cancelled while {reaching} launches issued before a step-page release \
                     still lease the arena"
                ))
            },
        )
    }

    /// A launch's lease of the region's held extent as it is now, `[0, bytes)` of the arena:
    /// what a replay or an eager forward that addresses the region by index holds until the
    /// device ran it ([`platform::Issued`]). An arena of no device has no memory to name, so its
    /// lease spans no bytes and only holds the ledger; an arena whose storage was dropped lends
    /// an empty lease.
    ///
    /// # Errors
    ///
    /// The held extent reaches past the arena's storage.
    pub(crate) fn lease(&self) -> Result<Lease> {
        let storage = match &self.0.storage {
            Some(storage) => match storage.upgrade() {
                Some(storage) => Some(storage),
                None => return Ok(Lease::empty()),
            },
            None => None,
        };
        let whole = storage.as_ref().map(|storage| storage.range());

        // The extent is read and the lease counted under one lock, so a give-back that shrinks
        // the extent either precedes this lease or waits for it.
        let mut ledger = self.ledger();
        let end = ledger.bytes;
        let ro_end = ledger.ro_bytes;
        let range = match whole {
            Some(whole) => whole.slice(0, end as usize)?,
            None => DeviceRange::EMPTY,
        };
        *ledger.live.entry(end).or_default() += 1;
        *ledger.ro_live.entry(ro_end).or_default() += 1;
        let launch = ledger.next_launch;
        ledger.next_launch += 1;
        ledger.launches.insert(launch);
        drop(ledger);
        let segmented = storage.as_ref().is_some_and(|s| s.is_segmented());
        let launched = Launched {
            held: Arc::clone(&self.0),
            end,
            ro_end,
            launch,
            _storage: storage,
        };
        // SAFETY: the share keeps the storage, and with it the reservation, alive; the units of
        // `[0, end)` stay mapped while it lives, since a give-back past `end` waits for it
        // (`wait_returned`) before it unmaps them. For segmented arenas (dual-arena VMM), segment
        // 0 may start unmapped (`ro_held == 0`) or sit before a guard hole, so the launch lease
        // pins the reservation (`Lease::reservation`) while `Arena::range` narrows with
        // `Lease::narrow` to mint a live `DeviceModel` trace lease on each directly copied slice.
        Ok(unsafe {
            if segmented {
                Lease::reservation(Arc::new(launched), range)
            } else {
                Lease::new(Arc::new(launched), range)
            }
        })
    }

    /// Base-private [`Lease<ReadWrite>`] for `[kernel_offset, kernel_offset + bytes)` inside
    /// `ImmutableArena`'s writable alias (`immut_rw`), tracked in `Extent`'s `live` and `ro_live`
    /// lease ledger just like [`Self::lease`].
    ///
    /// Every write into `ImmutableArena` (host-to-device restore, placed-block clear, or
    /// `MutableArena -> ImmutableArena` publish) holds a `Launched` token until its GPU event
    /// completes, so `wait_ro_returned` and `wait_all_returned` wait for all in-flight writes
    /// before any VMM unmap, park, or migration.
    pub(crate) fn write_lease_at(
        &self,
        kernel_offset: u64,
        bytes: u64,
    ) -> Result<Lease<ReadWrite>> {
        let storage = self
            .0
            .storage
            .as_ref()
            .and_then(Weak::upgrade)
            .ok_or(Error::State(
                "the arena holds no live storage for ImmutableArena write_lease_at",
            ))?;
        let span_end = kernel_offset
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("ImmutableArena write_lease_at overflows u64".into()))?;
        let mut ledger = self.ledger();
        let end = ledger.bytes;
        let ro_end = ledger.ro_bytes;
        if span_end > ro_end {
            return Err(Error::Invalid(format!(
                "ImmutableArena write lease [{kernel_offset}, {span_end}) exceeds held extent \
                 {ro_end}"
            )));
        }
        *ledger.live.entry(end).or_default() += 1;
        *ledger.ro_live.entry(ro_end).or_default() += 1;
        let launch = ledger.next_launch;
        ledger.next_launch += 1;
        ledger.launches.insert(launch);
        drop(ledger);
        let launched = Arc::new(Launched {
            held: Arc::clone(&self.0),
            end,
            ro_end,
            launch,
            _storage: Some(Arc::clone(&storage)),
        });
        // SAFETY: `launched` owns `_storage: Some(Arc<Storage>)`, keeping `Storage` and its
        // `DualMapping` alive for at least as long as any clone of the returned `Lease<ReadWrite>`.
        unsafe { storage.write_lease_at_owned(launched, kernel_offset, bytes) }
    }

    /// Non-blocking check: whether zero live launch leases currently reach past byte `from`.
    pub(crate) fn is_returned(&self, from: u64) -> bool {
        let ledger = self.ledger();
        ledger.live.range(from + 1..).all(|(_, &count)| count == 0)
    }

    /// Non-blocking check: whether zero live launch leases issued before `ImmutableArena` shrank
    /// past byte `from` remain active.
    pub(crate) fn is_ro_returned(&self, from: u64) -> bool {
        let ledger = self.ledger();
        ledger
            .ro_live
            .range(from + 1..)
            .all(|(_, &count)| count == 0)
    }

    /// Waits until no launch holds a lease that reaches past byte `from`, aborting immediately if
    /// this extent's bound [`CancelSignal`] fires.
    pub(crate) fn wait_returned(&self, from: u64) -> Result<()> {
        self.wait_returned_or_cancel(from, self.0.cancel.as_deref())
    }

    /// Waits until no launch holds a lease that reaches past byte `from`, or until `cancel` fires.
    pub(crate) fn wait_returned_or_cancel(
        &self,
        from: u64,
        cancel: Option<&CancelSignal>,
    ) -> Result<()> {
        wait_state_or_cancel(
            &self.0.ledger,
            &self.0.returned,
            cancel,
            |ledger| &mut ledger.waiters,
            |ledger| ledger.live.range(from + 1..).all(|(_, &count)| count == 0),
            |ledger| {
                let reaching: usize = ledger.live.range(from + 1..).map(|(_, count)| count).sum();
                Error::Invalid(format!(
                    "epoch cancelled while {reaching} launches in flight still lease the arena \
                     past byte {from}: its segments from there are not given back"
                ))
            },
        )
    }

    /// Waits until no launch issued before `ImmutableArena` shrank past byte `from` still holds a
    /// lease, aborting immediately if this extent's bound [`CancelSignal`] fires.
    pub(crate) fn wait_ro_returned(&self, from: u64) -> Result<()> {
        self.wait_ro_returned_or_cancel(from, self.0.cancel.as_deref())
    }

    /// Waits until no launch issued before `ImmutableArena` shrank past byte `from` still holds a
    /// lease, or until `cancel` fires.
    pub(crate) fn wait_ro_returned_or_cancel(
        &self,
        from: u64,
        cancel: Option<&CancelSignal>,
    ) -> Result<()> {
        wait_state_or_cancel(
            &self.0.ledger,
            &self.0.returned,
            cancel,
            |ledger| &mut ledger.waiters,
            |ledger| {
                ledger
                    .ro_live
                    .range(from + 1..)
                    .all(|(_, &count)| count == 0)
            },
            |ledger| {
                let reaching: usize = ledger
                    .ro_live
                    .range(from + 1..)
                    .map(|(_, count)| count)
                    .sum();
                Error::Invalid(format!(
                    "epoch cancelled while {reaching} launches in flight still lease \
                     ImmutableArena past byte {from}"
                ))
            },
        )
    }
}

#[derive(Debug, Default)]
struct InFlightWorkState {
    active: usize,
    waiters: EventWaiters,
}

#[derive(Debug, Default)]
struct InFlightWorkInner {
    state: Mutex<InFlightWorkState>,
    done: Condvar,
}

/// RAII token held inside an asynchronous [`platform::Event`] (parked on `cuda-reclaim-pa` via
/// [`platform::reclaim::park`]) until the GPU finishes the fill or state-restore work and drops
/// its leases.
#[derive(Debug)]
pub(crate) struct InFlightWorkGuard(Arc<InFlightWorkInner>);

impl Drop for InFlightWorkGuard {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.active = state.active.saturating_sub(1);
        if state.active == 0 {
            state.waiters.wake_all();
            drop(state);
            self.0.done.notify_all();
        }
    }
}

/// Tracks asynchronous GPU fills and state restores (`sync.rs`, `transfer.rs`) whose hardware
/// completion is actively awaited on the per-device `cuda-reclaim-pa` thread via
/// [`platform::reclaim::park`] (when `Event<Pending>` drops).
///
/// Because every retained event is handed straight to `platform::reclaim::park` instead of
/// waiting in a passive `VecDeque<Event<Pending>>` that only worker batches poll, both its
/// [`Extent`] launch leases and its [`InFlightWorkGuard`] drop automatically upon GPU completion
/// even when all worker threads are idle (for example after `Drain`). Consequently, neither
/// `StepGrowHandle::release` (`Extent::wait_launched_before`) nor `SplitRelease` / `DualPool`
/// retire can deadlock waiting on an unpolled event queue.
#[derive(Clone, Debug, Default)]
pub(crate) struct InFlightWork(Arc<InFlightWorkInner>);

impl InFlightWork {
    /// Registers one in-flight asynchronous GPU work item and returns its RAII completion guard.
    pub(crate) fn enter(&self) -> InFlightWorkGuard {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.active += 1;
        InFlightWorkGuard(Arc::clone(&self.0))
    }

    /// Whether every registered asynchronous GPU fill/restore has completed on hardware and
    /// dropped its leases.
    pub(crate) fn is_empty(&self) -> bool {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active
            == 0
    }

    /// Blocks until every currently registered asynchronous GPU fill/restore completes (or
    /// `cancel` fires), using the same zero-polling `eventfd`/`Condvar` wait as [`Extent`].
    pub(crate) fn wait_empty(&self, cancel: Option<&CancelSignal>) -> Result<()> {
        wait_state_or_cancel(
            &self.0.state,
            &self.0.done,
            cancel,
            |state| &mut state.waiters,
            |state| state.active == 0,
            |state| {
                Error::Invalid(format!(
                    "epoch cancelled while {} async KV fills/restores remain in flight",
                    state.active
                ))
            },
        )
    }
}
