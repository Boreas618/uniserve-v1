//! Launch-scoped arena extent and lease-return synchronization.
//!
//! Tracks the currently held byte extent of the arena (`Extent`) and the leases of every in-flight
//! launch or copy that addresses it, so segment give-back can wait for every lease covering the
//! released tail to return before unmapping physical memory.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use platform::{DeviceRange, Lease};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;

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
    /// Exclusive arena byte offset up to which step-page chunks are currently mapped and zeroed.
    /// Read lock-free by `ModelRunner::bounds` (`Column::Bound`) on every step so `prepare_inputs`
    /// hardware-bounds-checks every spare page against live mapped VMM backing.
    step_end: AtomicU64,
}

#[derive(Debug, Default)]
struct Ledger {
    bytes: u64,
    ro_bytes: u64,
    live: BTreeMap<u64, usize>,
    ro_live: BTreeMap<u64, usize>,
}

/// A launch's share of the region, returned to the ledger when its lease drops.
struct Launched {
    held: Arc<Held>,
    end: u64,
    ro_end: u64,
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
        drop(ledger);
        self.held.returned.notify_all();
    }
}

impl Extent {
    /// An extent of `bytes` over `storage`.
    pub(super) fn new(bytes: u64, storage: Option<&Arc<Storage>>) -> Self {
        Self(Arc::new(Held {
            ledger: Mutex::new(Ledger {
                bytes,
                ro_bytes: bytes,
                live: BTreeMap::new(),
                ro_live: BTreeMap::new(),
            }),
            returned: Condvar::new(),
            storage: storage.map(Arc::downgrade),
            step_end: AtomicU64::new(bytes),
        }))
    }

    fn ledger(&self) -> std::sync::MutexGuard<'_, Ledger> {
        self.0.ledger.lock().unwrap_or_else(PoisonError::into_inner)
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

    /// Advances or initializes the mapped step-page exclusive byte end.
    pub(crate) fn set_step_end(&self, step_end: u64) {
        self.0.step_end.store(step_end, Ordering::Release);
    }

    /// Atomically hides mapped step-page backing (`step_end = hidden_end`) under the `ledger`
    /// mutex (the same lock serialized with [`Self::lease`]) iff zero live launch leases currently
    /// exist. Returns `false` without modifying `step_end` whenever any launch lease is still
    /// active, so concurrent readers of [`Self::step_end`] never observe a transient zero bound.
    pub(crate) fn try_clear_step_end_if_idle(&self, hidden_end: u64) -> bool {
        let ledger = self.ledger();
        let live: usize = ledger.live.values().sum();
        if live != 0 {
            return false;
        }
        self.0.step_end.store(hidden_end, Ordering::SeqCst);
        true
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
        drop(ledger);
        let launched = Launched {
            held: Arc::clone(&self.0),
            end,
            ro_end,
            _storage: storage,
        };
        // SAFETY: the share keeps the storage, and with it the reservation, alive; the units of
        // `[0, end)` stay mapped while it lives, since a give-back past `end` waits for it
        // (`wait_returned`) before it unmaps them.
        Ok(unsafe { Lease::new(Arc::new(launched), range) })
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

    /// Waits, for at most `bound`, until no launch holds a lease that reaches past byte `from`.
    ///
    /// # Errors
    ///
    /// [`Error::State`]-like refusal naming the leases still live when `bound` passed.
    pub(crate) fn wait_returned(&self, from: u64, bound: Duration) -> Result<()> {
        let deadline = Instant::now() + bound;
        let mut ledger = self.ledger();
        loop {
            let reaching: usize = ledger.live.range(from + 1..).map(|(_, count)| count).sum();
            if reaching == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Invalid(format!(
                    "{reaching} launches in flight still lease the arena past byte {from}: its \
                     segments from there are not given back"
                )));
            }
            ledger = self
                .0
                .returned
                .wait_timeout(ledger, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Waits, for at most `bound`, until every live launch lease on this arena has returned
    /// (including leases whose KV extent was `0`), so `column = 1` step pages can be unmapped
    /// without racing a finishing forward launch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] naming the remaining live leases if `bound` elapses.
    pub(crate) fn wait_all_returned(&self, bound: Duration) -> Result<()> {
        let deadline = Instant::now() + bound;
        let mut ledger = self.ledger();
        loop {
            let live: usize = ledger.live.values().sum();
            if live == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Invalid(format!(
                    "{live} launches in flight still lease the arena: step pages are not released"
                )));
            }
            ledger = self
                .0
                .returned
                .wait_timeout(ledger, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Waits, for at most `bound`, until no launch issued before `ImmutableArena` shrank past byte
    /// `from` still holds a lease.
    pub(crate) fn wait_ro_returned(&self, from: u64, bound: Duration) -> Result<()> {
        let deadline = Instant::now() + bound;
        let mut ledger = self.ledger();
        loop {
            let reaching: usize = ledger
                .ro_live
                .range(from + 1..)
                .map(|(_, count)| count)
                .sum();
            if reaching == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Invalid(format!(
                    "{reaching} launches in flight still lease ImmutableArena past byte {from}"
                )));
            }
            ledger = self
                .0
                .returned
                .wait_timeout(ledger, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}
