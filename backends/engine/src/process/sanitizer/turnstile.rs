//! Lock-free cross-process passive GPU idle gate between live `Engine` processes and their
//! independent non-MPS `Sanitizer` child processes.
//!
//! ## Physical Motivation and Policy
//! Live serving inference NEVER waits for, yields to, quiesces for, or blocks on `Sanitizer`.
//! `Engine` worker threads maintain only a lightweight lock-free count of overlapping in-flight
//! GPU steps in an anonymous `MAP_SHARED` `memfd` ([`TurnstileShm`]) and wake a waiting
//! `Sanitizer` via `FUTEX_WAKE` when the count drains to zero (`1 -> 0`). `Sanitizer` passively
//! waits via cross-process `FUTEX_WAIT` until every physical GPU it requires is idle (either on
//! unused GPUs or during natural serving idle gaps), keeping live inference host overhead at zero.
//!
//! ## Protocol
//! - A single cache-line-aligned [`TurnstileShm`] lives in an anonymous `memfd` shared
//!   (`MAP_SHARED`) between `Engine` and its `Sanitizer` child:
//!   - `active_and_revoked` (`AtomicU32`):
//!     - bits `0..=30`: `active_workers` (`u31`) — overlapping live `Engine` workers with GPU work
//!       currently in flight;
//!     - bit `31`: `REVOKED_BIT` — set on session teardown/revocation to wake a parked `Sanitizer`
//!       immediately.
//!   - `waiters` (`AtomicU32`): number of `Sanitizer` threads currently parked (or about to park)
//!     in `FUTEX_WAIT`, skipping `FUTEX_WAKE` syscalls on live `Engine` step completions whenever
//!     no `Sanitizer` is waiting.
//! - **Zero steady-state overhead**: when no overlapping `Sanitizer` session is registered, live
//!   worker threads execute one `Ordering::Relaxed` atomic load (`sessions_epoch`) while pipelined
//!   (and a private Dekker `gpu_busy` atomic store on idle-to-busy / busy-to-idle transitions) —
//!   zero mutexes, zero futex waits, zero GPU quiesces, zero syscalls.
//! - **Exact GPU UUID intersection**: only `Engine` workers whose physical GPU UUID intersects the
//!   `Sanitizer`'s device UUID set attach to the session. Disjoint GPUs leave `active_workers == 0`
//!   so `Sanitizer` executes immediately without waiting.
//! - **Dekker pre-existing work visibility**: [`WorkerSlot`] guarantees that a `Sanitizer`
//!   registering while an overlapping live `Engine` worker already has GPU work in flight reserves
//!   that worker's active slot before returning from [`TurnstileHub::register_session`], never
//!   misclassifying a busy GPU as idle and never calling `quiesce()` on the live worker.

use std::collections::{BTreeSet, HashMap};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use service::lock;

use super::group::Peers;

const REVOKED_BIT: u32 = 1 << 31;
const ACTIVE_MASK: u32 = !REVOKED_BIT;
const MAX_ACTIVE_WORKERS: u32 = ACTIVE_MASK;
const SHM_PAGE_BYTES: usize = 4096;

/// Cache-line-aligned shared-memory state exchanged across processes via `MAP_SHARED` `memfd`.
#[repr(C, align(64))]
struct TurnstileShm {
    /// Bits `0..=30`: overlapping live `Engine` workers with GPU work in flight.
    /// Bit `31`: [`REVOKED_BIT`] set on session teardown so waiting `Sanitizer` wakes immediately.
    active_and_revoked: AtomicU32,
    /// Number of `Sanitizer` threads currently waiting in `FUTEX_WAIT` for `active_workers == 0`,
    /// avoiding `FUTEX_WAKE` syscalls on live `Engine` step completions when zero waiters exist.
    waiters: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<TurnstileShm>() == 64);

/// Owned `MAP_SHARED` mapping of one [`TurnstileShm`] page backed by an anonymous `memfd`.
struct MappedShm {
    ptr: *mut TurnstileShm,
    fd: OwnedFd,
}

// SAFETY: `MappedShm` points to a valid page-aligned `MAP_SHARED` mapping whose fields are
// exclusively `AtomicU32` accessed through atomic operations and Linux `FUTEX_WAIT`/`FUTEX_WAKE`.
unsafe impl Send for MappedShm {}
// SAFETY: as above; all concurrent accesses across threads and processes are atomic.
unsafe impl Sync for MappedShm {}

impl MappedShm {
    fn create() -> Result<Self> {
        let name = c"hlse-gpu-idle-gate";
        // SAFETY: valid nul-terminated name and supported Linux `memfd_create` flags.
        let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("creating shared-memory memfd for sanitizer GPU idle gate");
        }
        // SAFETY: `raw_fd >= 0` is a newly created descriptor owned exclusively here.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: `fd` is a valid writable anonymous memfd sized to one page.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), SHM_PAGE_BYTES as libc::off_t) } != 0 {
            return Err(std::io::Error::last_os_error())
                .context("sizing shared-memory memfd for sanitizer GPU idle gate");
        }
        Self::map_fd(fd)
    }

    fn from_inherited(raw_fd: RawFd) -> Result<Self> {
        if raw_fd < 0 {
            return Err(anyhow!("invalid sanitizer GPU idle gate fd {raw_fd}"));
        }
        // SAFETY: the parent process created and inherited `raw_fd` exclusively for this child.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Self::map_fd(fd)
    }

    fn map_fd(fd: OwnedFd) -> Result<Self> {
        // SAFETY: `fd` is a valid `SHM_PAGE_BYTES`-sized `memfd`; `MAP_SHARED` maps it read-write
        // at a page-aligned address suitable for `TurnstileShm`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SHM_PAGE_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error())
                .context("mapping shared-memory page for sanitizer GPU idle gate");
        }
        Ok(Self {
            ptr: ptr.cast::<TurnstileShm>(),
            fd,
        })
    }

    #[inline]
    fn word(&self) -> &AtomicU32 {
        // SAFETY: `self.ptr` remains mapped for the entire lifetime of `self` and `TurnstileShm`
        // consists solely of zero-valid `AtomicU32` fields.
        unsafe { &(*self.ptr).active_and_revoked }
    }

    #[inline]
    fn waiters(&self) -> &AtomicU32 {
        // SAFETY: `self.ptr` remains mapped for the entire lifetime of `self`.
        unsafe { &(*self.ptr).waiters }
    }

    fn raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl Drop for MappedShm {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was mapped by `mmap` with length `SHM_PAGE_BYTES`.
        unsafe {
            libc::munmap(self.ptr.cast::<libc::c_void>(), SHM_PAGE_BYTES);
        }
    }
}

/// Blocks on cross-process `FUTEX_WAIT` while `*word == expected` (up to optional `timeout`).
/// Returns `false` solely on `ETIMEDOUT`; returns `true` on wakeup, `EAGAIN`, or `EINTR`.
fn futex_wait(word: &AtomicU32, expected: u32, timeout: Option<Duration>) -> bool {
    let ts = timeout.map(|d| libc::timespec {
        tv_sec: d.as_secs() as libc::time_t,
        tv_nsec: d.subsec_nanos() as libc::c_long,
    });
    let ts_ptr = ts.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    // SAFETY: `word` points to an aligned `AtomicU32` inside `MAP_SHARED` memory; `FUTEX_WAIT`
    // without `FUTEX_PRIVATE_FLAG` operates on cross-process futex queues.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_futex,
            std::ptr::from_ref(word),
            libc::FUTEX_WAIT,
            expected,
            ts_ptr,
            std::ptr::null::<u32>(),
            0u32,
        )
    };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ETIMEDOUT)
}

/// Wakes every thread across all processes waiting on cross-process `FUTEX_WAIT(word)`.
fn futex_wake_all(word: &AtomicU32) {
    // SAFETY: `word` points to an aligned `AtomicU32` inside `MAP_SHARED` memory.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            std::ptr::from_ref(word),
            libc::FUTEX_WAKE,
            i32::MAX,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

/// Host-side handle for one active `Sanitizer` child process's passive GPU idle gate.
pub(crate) struct HostSession {
    id: u64,
    devices: BTreeSet<[u8; 16]>,
    shm: MappedShm,
}

impl HostSession {
    fn word(&self) -> &AtomicU32 {
        self.shm.word()
    }

    /// Raw `memfd` descriptor to inherit into the `Sanitizer` child process.
    pub(crate) fn raw_fd(&self) -> RawFd {
        self.shm.raw_fd()
    }

    /// Whether physical GPU `uuid` belongs to this sanitizer session's device set.
    pub(crate) fn overlaps(&self, uuid: &[u8; 16]) -> bool {
        self.devices.contains(uuid)
    }

    /// Marks this session revoked (on sanitizer exit or teardown) and immediately wakes any
    /// `Sanitizer` thread parked in [`TurnstileClient::wait_idle`].
    pub(crate) fn revoke(&self) {
        let word = self.word();
        if (word.fetch_or(REVOKED_BIT, Ordering::SeqCst) & REVOKED_BIT) == 0 {
            futex_wake_all(word);
        }
    }

    /// Lock-free non-blocking increment of `active_workers` when an overlapping live `Engine`
    /// worker has GPU work in flight. NEVER blocks, yields, or waits on `Sanitizer`.
    /// Returns `true` iff an active slot was acquired (false if the session is already revoked).
    pub(crate) fn enter_engine(&self) -> bool {
        let word = self.word();
        let mut cur = word.load(Ordering::Acquire);
        loop {
            if (cur & REVOKED_BIT) != 0 || (cur & ACTIVE_MASK) >= MAX_ACTIVE_WORKERS {
                return false;
            }
            match word.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Releases this worker's active slot in `active_workers`. When the final overlapping live
    /// worker transitions `active_workers: 1 -> 0` and a `Sanitizer` thread is parked waiting for
    /// idle GPUs (`waiters > 0`), wakes `Sanitizer` immediately via `FUTEX_WAKE`.
    pub(crate) fn leave_engine(&self) {
        let word = self.word();
        let mut cur = word.load(Ordering::Acquire);
        loop {
            let active = cur & ACTIVE_MASK;
            if active == 0 {
                return;
            }
            let next = (cur & REVOKED_BIT) | (active - 1);
            // `SeqCst` pairs with `TurnstileClient::wait_idle`'s `waiters.fetch_add(1, SeqCst)`
            // followed by `word.load(SeqCst)` so a `1 -> 0` transition never misses a waiter.
            match word.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => {
                    if active == 1 && self.shm.waiters().load(Ordering::SeqCst) > 0 {
                        futex_wake_all(word);
                    }
                    return;
                }
                Err(observed) => cur = observed,
            }
        }
    }

    #[cfg(test)]
    fn active_workers(&self) -> u32 {
        self.word().load(Ordering::Acquire) & ACTIVE_MASK
    }
}

/// Registration guard owned by [`super::ChildState`] / [`super::member::SanitizerMember`] that
/// automatically revokes and unregisters the session from [`TurnstileHub`] on drop.
pub(crate) struct RegisteredSession {
    hub: Arc<TurnstileHub>,
    session: Arc<HostSession>,
}

impl RegisteredSession {
    pub(crate) fn raw_fd(&self) -> RawFd {
        self.session.raw_fd()
    }

    pub(crate) fn revoke(&self) {
        self.session.revoke();
    }

    #[cfg(test)]
    pub(crate) fn active_workers(&self) -> u32 {
        self.session.active_workers()
    }
}

impl Drop for RegisteredSession {
    fn drop(&mut self) {
        self.session.revoke();
        self.hub.unregister_session(self.session.id);
    }
}

#[derive(Default)]
struct SlotClaims {
    attached_sessions: Vec<u64>,
    sessions: Vec<Arc<HostSession>>,
}

/// Per-worker Dekker slot registered in [`TurnstileHub`] for the lifetime of a [`WorkerTurnstile`].
///
/// Guarantees that a newly registered [`HostSession`] never observes `active_workers == 0` while
/// an overlapping live worker is still executing pre-existing GPU work launched before
/// [`TurnstileHub::register_session`]. Steady-state overhead (zero sanitizers): zero mutexes ever
/// locked (`has_claims` stays `false`).
struct WorkerSlot {
    device_uuid: [u8; 16],
    gpu_busy: AtomicBool,
    has_claims: AtomicBool,
    claims: Mutex<SlotClaims>,
}

impl WorkerSlot {
    fn new(device_uuid: [u8; 16]) -> Self {
        Self {
            device_uuid,
            gpu_busy: AtomicBool::new(false),
            has_claims: AtomicBool::new(false),
            claims: Mutex::new(SlotClaims::default()),
        }
    }
}

#[derive(Default)]
struct HubState {
    next_session_id: u64,
    next_worker_id: u64,
    sessions: Vec<Arc<HostSession>>,
    worker_slots: HashMap<u64, Arc<WorkerSlot>>,
}

/// Process-owned GPU idle-gate registry shared across all co-resident epochs in one `hlse engine`
/// OS process (live serving workers and `Sanitizer` supervisors).
#[derive(Default)]
pub(crate) struct TurnstileHub {
    /// Monotonically incremented whenever a session is registered or unregistered.
    /// Live workers check this with a single `Ordering::Relaxed` load on every step boundary.
    sessions_epoch: AtomicU64,
    /// Number of currently active sessions (`0` during steady-state serving).
    active_sessions: AtomicUsize,
    state: Mutex<HubState>,
}

impl TurnstileHub {
    /// Registers a `Sanitizer` child process session covering physical GPU UUIDs `devices`.
    pub(crate) fn register_session(
        self: &Arc<Self>,
        devices: BTreeSet<[u8; 16]>,
    ) -> Result<RegisteredSession> {
        let shm = MappedShm::create()?;
        let (session, overlapping_slots) = {
            let mut state = lock(&self.state);
            state.next_session_id += 1;
            let session = Arc::new(HostSession {
                id: state.next_session_id,
                devices,
                shm,
            });
            state.sessions.push(Arc::clone(&session));
            self.active_sessions
                .store(state.sessions.len(), Ordering::Release);
            // `SeqCst` pairs with `WorkerTurnstile::mark_gpu_busy` (`gpu_busy.store(true, SeqCst)`
            // -> `sessions_epoch.load(SeqCst)`) so no worker can launch untracked GPU work without
            // either seeing this session OR being observed `gpu_busy == true` below.
            self.sessions_epoch.fetch_add(1, Ordering::SeqCst);
            let slots: Vec<Arc<WorkerSlot>> = state
                .worker_slots
                .values()
                .filter(|slot| session.overlaps(&slot.device_uuid))
                .cloned()
                .collect();
            (session, slots)
        };

        // Reserve an `active_workers` slot on `session` for every overlapping live worker that is
        // already busy on GPU (`gpu_busy == true`) and has not yet attached to `session`.
        // Dekker order under `slot.claims`: `has_claims.store(true, SeqCst)` BEFORE loading
        // `gpu_busy.load(SeqCst)` pairs with `clear_gpu_busy()` (`gpu_busy.store(false, SeqCst)`
        // BEFORE loading `has_claims.load(SeqCst)`), ensuring every reserved slot is released.
        for slot in overlapping_slots {
            let mut claims = lock(&slot.claims);
            slot.has_claims.store(true, Ordering::SeqCst);
            if slot.gpu_busy.load(Ordering::SeqCst)
                && !claims.attached_sessions.contains(&session.id)
            {
                if session.enter_engine() {
                    claims.sessions.push(Arc::clone(&session));
                }
            } else if claims.sessions.is_empty() {
                slot.has_claims.store(false, Ordering::Release);
            }
        }

        Ok(RegisteredSession {
            hub: Arc::clone(self),
            session,
        })
    }

    fn register_worker_slot(&self, device_uuid: [u8; 16]) -> (u64, Arc<WorkerSlot>) {
        let mut state = lock(&self.state);
        state.next_worker_id += 1;
        let id = state.next_worker_id;
        let slot = Arc::new(WorkerSlot::new(device_uuid));
        state.worker_slots.insert(id, Arc::clone(&slot));
        (id, slot)
    }

    fn unregister_worker_slot(&self, id: u64) {
        lock(&self.state).worker_slots.remove(&id);
    }

    fn unregister_session(&self, id: u64) {
        let mut state = lock(&self.state);
        state.sessions.retain(|s| s.id != id);
        self.active_sessions
            .store(state.sessions.len(), Ordering::Release);
        self.sessions_epoch.fetch_add(1, Ordering::SeqCst);
    }

    fn overlapping_sessions(&self, uuid: &[u8; 16]) -> Vec<Arc<HostSession>> {
        let state = lock(&self.state);
        state
            .sessions
            .iter()
            .filter(|session| session.overlaps(uuid))
            .cloned()
            .collect()
    }
}

/// Per-worker-thread handle attached to [`crate::worker::thread::Thread`].
///
/// Strictly non-blocking: live workers NEVER wait for, yield to, or quiesce for `Sanitizer`.
/// Hot path (when no overlapping `Sanitizer` is active and GPU steps are already pipelined): ONE
/// `Ordering::Relaxed` atomic load comparing `hub.sessions_epoch` against `self.seen_epoch`, with
/// zero locks and zero syscalls.
pub(crate) struct WorkerTurnstile {
    hub: Arc<TurnstileHub>,
    worker_id: u64,
    slot: Arc<WorkerSlot>,
    device_uuid: [u8; 16],
    seen_epoch: u64,
    /// All active overlapping `HostSession`s attached to this worker, paired with whether this
    /// worker currently holds an `active_workers` slot on that session.
    sessions: Vec<(Arc<HostSession>, bool)>,
    marked_busy: bool,
    open_gpu_steps: usize,
}

impl WorkerTurnstile {
    /// Creates a non-blocking live worker tracker for a GPU worker on `device_uuid`.
    pub(crate) fn new(hub: Arc<TurnstileHub>, device_uuid: [u8; 16]) -> Self {
        let (worker_id, slot) = hub.register_worker_slot(device_uuid);
        Self {
            hub,
            worker_id,
            slot,
            device_uuid,
            seen_epoch: 0,
            sessions: Vec::new(),
            marked_busy: false,
            open_gpu_steps: 0,
        }
    }

    #[cold]
    fn drain_slot_claims(&self) {
        let drained = {
            let mut claims = lock(&self.slot.claims);
            let drained = std::mem::take(&mut claims.sessions);
            self.slot.has_claims.store(false, Ordering::Release);
            drained
        };
        for session in drained {
            session.leave_engine();
        }
    }

    fn clear_gpu_busy(&mut self) {
        if self.marked_busy {
            self.slot.gpu_busy.store(false, Ordering::SeqCst);
            self.marked_busy = false;
            if self.slot.has_claims.load(Ordering::SeqCst) {
                self.drain_slot_claims();
            }
        }
    }

    fn release_held_sessions(&mut self) {
        for (session, holding) in &mut self.sessions {
            if *holding {
                session.leave_engine();
                *holding = false;
            }
        }
    }

    /// Transitions this worker's Dekker slot `gpu_busy: false -> true` while guaranteeing that
    /// every overlapping session registered before `gpu_busy` became `true` has observed this
    /// worker's active count. Strictly lock-free / non-blocking with respect to `Sanitizer`.
    fn mark_gpu_busy(&mut self) {
        if self.marked_busy {
            return;
        }
        loop {
            for (session, holding) in &mut self.sessions {
                if !*holding {
                    *holding = session.enter_engine();
                }
            }
            self.slot.gpu_busy.store(true, Ordering::SeqCst);
            self.marked_busy = true;
            let epoch = self.hub.sessions_epoch.load(Ordering::SeqCst);
            if epoch == self.seen_epoch {
                return;
            }
            // A session registered/unregistered concurrently with `gpu_busy: false -> true`.
            // Clear `gpu_busy`, release any claim reserved in that race window, refresh, and retry.
            self.clear_gpu_busy();
            self.refresh_slow(epoch);
        }
    }

    /// Synchronizes `self.sessions` if the hub's session list changed since `self.seen_epoch`.
    /// Fast path when steady: 1 `Ordering::Relaxed` load.
    #[inline]
    fn refresh(&mut self) {
        let epoch = self.hub.sessions_epoch.load(Ordering::Relaxed);
        if epoch == self.seen_epoch {
            return;
        }
        self.refresh_slow(epoch);
    }

    #[cold]
    fn refresh_slow(&mut self, epoch: u64) {
        let next = if self.hub.active_sessions.load(Ordering::Acquire) == 0 {
            Vec::new()
        } else {
            self.hub.overlapping_sessions(&self.device_uuid)
        };
        let unchanged = self.sessions.len() == next.len()
            && self
                .sessions
                .iter()
                .zip(next.iter())
                .all(|((cur, _), candidate)| cur.id == candidate.id);
        if !unchanged {
            let drained = {
                let mut claims = lock(&self.slot.claims);
                claims.attached_sessions.clear();
                claims.attached_sessions.extend(next.iter().map(|s| s.id));
                let drained = std::mem::take(&mut claims.sessions);
                self.slot.has_claims.store(false, Ordering::Release);
                drained
            };

            // Preserve active slots for every still-overlapping session with ZERO transient
            // `leave_engine()`, transfer Dekker claims 1:1 for newly registered sessions, acquire
            // directly if GPU steps are already open, and release ONLY unregistered sessions.
            let mut prev_held: HashMap<u64, Arc<HostSession>> = HashMap::new();
            for (old, holding) in self.sessions.drain(..) {
                if holding {
                    prev_held.insert(old.id, old);
                }
            }
            let mut claimed_ids: HashMap<u64, Arc<HostSession>> = HashMap::new();
            for claimed in drained {
                if prev_held.contains_key(&claimed.id) || claimed_ids.contains_key(&claimed.id) {
                    claimed.leave_engine();
                } else {
                    claimed_ids.insert(claimed.id, claimed);
                }
            }

            let mut updated = Vec::with_capacity(next.len());
            for session in next {
                let holding = if prev_held.remove(&session.id).is_some()
                    || claimed_ids.remove(&session.id).is_some()
                {
                    true
                } else if self.open_gpu_steps > 0 {
                    session.enter_engine()
                } else {
                    false
                };
                updated.push((session, holding));
            }
            self.sessions = updated;

            for (_, stale) in prev_held {
                stale.leave_engine();
            }
            for (_, stale) in claimed_ids {
                stale.leave_engine();
            }
        }
        self.seen_epoch = epoch;
    }

    /// Called right before a live worker launches a GPU batch (`Job::Execute`).
    ///
    /// Strictly non-blocking: marks this worker busy on its GPU without EVER yielding, waiting,
    /// or quiescing for `Sanitizer`.
    #[inline]
    pub(crate) fn before_execute(&mut self) {
        self.refresh();
        self.mark_gpu_busy();
        self.open_gpu_steps += 1;
    }

    /// Called right after `Job::Control { quiesce: true }` synchronizes the device (`self.quiesce()`):
    /// releases `active_workers` across all overlapping sessions and clears `gpu_busy` without
    /// altering `open_gpu_steps` so any parked `Job::Resume` (whose CUDA event already completed
    /// during `quiesce()`) still decrements `open_gpu_steps` cleanly without underflow.
    pub(crate) fn on_quiesce(&mut self) {
        self.clear_gpu_busy();
        self.release_held_sessions();
    }

    /// Called when a GPU batch completes (`Turn::Complete` / `Err`). When zero GPU batches remain
    /// open on this worker, releases its `active_workers` slot across all overlapping sessions and
    /// clears `gpu_busy` so any passively waiting `Sanitizer` wakes immediately via `FUTEX_WAKE`.
    pub(crate) fn after_step_completed(&mut self) {
        if self.open_gpu_steps == 0 {
            return;
        }
        self.open_gpu_steps -= 1;
        if self.open_gpu_steps == 0 {
            self.clear_gpu_busy();
            self.release_held_sessions();
        }
    }

    /// Explicitly releases any held `active_workers` slots and Dekker claims (used on worker sticky
    /// fault, retirement, or drop).
    pub(crate) fn release(&mut self) {
        self.clear_gpu_busy();
        self.release_held_sessions();
        self.open_gpu_steps = 0;
    }
}

impl Drop for WorkerTurnstile {
    fn drop(&mut self) {
        self.release();
        self.hub.unregister_worker_slot(self.worker_id);
    }
}

/// Child-process (`Sanitizer`) passive idle-gate handle attached to the inherited `memfd`.
pub(crate) struct TurnstileClient {
    shm: MappedShm,
}

impl TurnstileClient {
    /// Maps an inherited `memfd` descriptor passed in [`super::SanitizerSpec`].
    pub(crate) fn from_inherited(fd: RawFd) -> Result<Self> {
        Ok(Self {
            shm: MappedShm::from_inherited(fd)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_dup_fd(raw_fd: RawFd) -> Result<Self> {
        // SAFETY: `raw_fd` is a valid open `memfd` descriptor in this process.
        let dup = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(std::io::Error::last_os_error()).context("duplicating idle gate memfd");
        }
        Self::from_inherited(dup)
    }

    fn word(&self) -> &AtomicU32 {
        self.shm.word()
    }

    /// Lock-free snapshot of this host's passive GPU idle gate:
    /// - `Ok(true)`: all required local GPUs are currently idle (`active_workers == 0`) and not
    ///   revoked;
    /// - `Ok(false)`: at least one overlapping live `Engine` worker is currently busy;
    /// - `Err(_)`: the parent engine revoked this session.
    pub(crate) fn check_idle(&self) -> Result<bool> {
        let word = self.word().load(Ordering::Acquire);
        if (word & REVOKED_BIT) != 0 {
            return Err(anyhow!(
                "sanitizer GPU idle gate was revoked by parent engine"
            ));
        }
        Ok((word & ACTIVE_MASK) == 0)
    }

    /// Passively waits (event-driven via cross-process `FUTEX_WAIT`) until zero overlapping live
    /// `Engine` workers have GPU work in flight (`active_workers == 0`), bounded by `timeout`
    /// (`sanitizer_config.timeout`).
    ///
    /// Live `Engine` threads never block or yield for this wait: when required GPUs are unused or
    /// between live serving bursts, returns `Ok(())` immediately in one lock-free load; otherwise
    /// sleeps without CPU polling until `active_workers` reaches `0`, the parent revokes the
    /// session, or `timeout` elapses.
    pub(crate) fn wait_idle(&self, timeout: Duration) -> Result<()> {
        let word = self.word();
        let fast = word.load(Ordering::Acquire);
        if (fast & REVOKED_BIT) != 0 {
            return Err(anyhow!(
                "sanitizer GPU idle gate was revoked by parent engine"
            ));
        }
        if (fast & ACTIVE_MASK) == 0 {
            return Ok(());
        }

        struct WaiterGuard<'a>(&'a AtomicU32);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }

        let waiters = self.shm.waiters();
        waiters.fetch_add(1, Ordering::SeqCst);
        let _guard = WaiterGuard(waiters);
        let deadline = Instant::now() + timeout;

        loop {
            let cur = word.load(Ordering::SeqCst);
            if (cur & REVOKED_BIT) != 0 {
                return Err(anyhow!(
                    "sanitizer GPU idle gate was revoked by parent engine"
                ));
            }
            if (cur & ACTIVE_MASK) == 0 {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || !futex_wait(word, cur, Some(remaining)) {
                let now = word.load(Ordering::Acquire);
                if (now & REVOKED_BIT) != 0 {
                    return Err(anyhow!(
                        "sanitizer GPU idle gate was revoked by parent engine"
                    ));
                }
                if (now & ACTIVE_MASK) == 0 {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(anyhow!(
                        "timed out after {}ms waiting for idle GPUs",
                        timeout.as_millis()
                    ));
                }
            }
        }
    }
}

/// Abortable all-rank gang barrier used inside `Sanitizer` so rank 0 passively waits until all
/// required GPUs are idle (and agrees across hosts via [`Peers`] when multi-host) once all local
/// sanitizer ranks are ready, every rank launches and synchronizes its step in lockstep, and all
/// ranks meet after completion before starting the next step.
///
/// Unlike `std::sync::Barrier`, any rank exiting early or hitting an error calls [`Self::abort`],
/// waking every sibling rank immediately so no rank can ever deadlock on a failed step.
pub(crate) struct RankGang<'a> {
    ranks: usize,
    client: Option<&'a TurnstileClient>,
    peers: Option<&'a Peers>,
    timeout: Duration,
    state: Mutex<GangState>,
    changed: Condvar,
}

struct GangState {
    phase: u64,
    arrived: usize,
    aborted: Option<String>,
}

impl<'a> RankGang<'a> {
    pub(super) fn new(
        ranks: usize,
        client: Option<&'a TurnstileClient>,
        peers: Option<&'a Peers>,
        timeout: Duration,
    ) -> Self {
        Self {
            ranks: ranks.max(1),
            client,
            peers,
            timeout,
            state: Mutex::new(GangState {
                phase: 0,
                arrived: 0,
                aborted: None,
            }),
            changed: Condvar::new(),
        }
    }

    /// Marks the gang aborted so any rank waiting on [`Self::run_step`] wakes immediately.
    pub(crate) fn abort(&self, reason: impl Into<String>) {
        let mut state = lock(&self.state);
        if state.aborted.is_none() {
            state.aborted = Some(reason.into());
            self.changed.notify_all();
        }
    }

    fn wait_phase(&self) -> Result<()> {
        let mut state = lock(&self.state);
        if let Some(reason) = &state.aborted {
            return Err(anyhow!("sanitizer gang aborted: {reason}"));
        }
        let my_phase = state.phase;
        state.arrived += 1;
        if state.arrived == self.ranks {
            state.arrived = 0;
            state.phase += 1;
            self.changed.notify_all();
            return Ok(());
        }
        while state.phase == my_phase && state.aborted.is_none() {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if let Some(reason) = &state.aborted {
            return Err(anyhow!("sanitizer gang aborted: {reason}"));
        }
        Ok(())
    }

    /// Passively waits for this host's required GPUs to be idle without a cross-rank collective
    /// barrier (used for non-collective per-rank GPU ops such as arena poisoning, future-table
    /// copies, and poison readback).
    pub(crate) fn wait_local_idle(&self) -> Result<()> {
        self.client
            .map_or(Ok(()), |client| client.wait_idle(self.timeout))
    }

    /// Passively waits for idle GPUs locally (and coordinates readiness across hosts via `Peers`
    /// when multi-host so no host enters cross-host NCCL if another host timed out or revoked).
    fn wait_for_idle_gpus(&self) -> Result<()> {
        match self.peers {
            Some(peers) if peers.spans_hosts() => {
                peers.coordinate_turnstile_step(self.client, self.timeout)
            }
            _ => self
                .client
                .map_or(Ok(()), |client| client.wait_idle(self.timeout)),
        }
    }

    /// Executes one natural GPU step `work` across all local ranks once required GPUs are idle
    /// (and agreed across hosts when multi-host).
    pub(crate) fn run_step<T>(
        &self,
        rank_index: usize,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let spans_hosts = self.peers.is_some_and(Peers::spans_hosts);
        if self.client.is_none() && !spans_hosts {
            return work();
        }

        // 1. All local ranks meet before waiting for idle GPUs.
        self.wait_phase()?;

        // 2. Rank 0 passively waits until all required GPUs are idle (and agrees across hosts via
        //    `Peers` when multi-host). Live Engine NEVER waits for Sanitizer.
        if rank_index == 0
            && let Err(error) = self.wait_for_idle_gpus()
        {
            self.abort(format!("{error:#}"));
            return Err(error);
        }

        // 3. Release all local ranks into the replay step simultaneously.
        self.wait_phase()?;

        // 4. Execute the GPU step (`run_shadow_eager` / `run_shadow_diagnostic` synchronizes the
        //    rank's stream before returning).
        let outcome = work();

        // 5. Meet after every rank's stream has synchronized before moving to the next step.
        if let Err(error) = &outcome {
            self.abort(format!("{error:#}"));
            return outcome;
        }
        self.wait_phase()?;
        outcome
    }

    /// Creates an RAII guard for one rank participating in this gang. If dropped before
    /// [`GangGuard::finish`] is called (due to an early return, error, or panic), aborts the
    /// gang so sibling ranks wake immediately instead of blocking on a barrier phase.
    pub(crate) fn guard(&self, reason: &'static str) -> GangGuard<'_, 'a> {
        GangGuard {
            gang: self,
            reason,
            finished: false,
        }
    }
}

/// RAII abort guard for one rank thread participating in a [`RankGang`].
pub(crate) struct GangGuard<'g, 'a> {
    gang: &'g RankGang<'a>,
    reason: &'static str,
    finished: bool,
}

impl GangGuard<'_, '_> {
    /// Marks that this rank completed all gang steps normally and will not abort siblings on drop.
    pub(crate) fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for GangGuard<'_, '_> {
    fn drop(&mut self) {
        if !self.finished {
            self.gang.abort(self.reason);
        }
    }
}

/// Resolves the hardware GPU UUID set for local CUDA ordinals `devices`. Returns an empty set on
/// CPU-only hosts or when no CUDA device UUID is available.
pub(crate) fn resolve_device_uuids(devices: &[u32]) -> BTreeSet<[u8; 16]> {
    devices
        .iter()
        .filter_map(|&ordinal| i32::try_from(ordinal).ok())
        .filter_map(|ordinal| platform::DeviceId(ordinal).uuid().ok())
        .map(|uuid| uuid.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    use super::*;

    fn uuid(n: u8) -> [u8; 16] {
        [n; 16]
    }

    /// Live serving workers NEVER block, yield, or quiesce while a `Sanitizer` child is waiting
    /// for idle GPUs; once all overlapping live workers finish their burst and go idle, the
    /// passively waiting `Sanitizer` wakes immediately via `FUTEX_WAKE`.
    #[test]
    fn live_engine_never_blocks_while_sanitizer_waits_and_wakes_sanitizer_on_idle() {
        let hub = Arc::new(TurnstileHub::default());
        let devices: BTreeSet<[u8; 16]> = (0..4).map(uuid).collect();
        let reg = hub.register_session(devices).expect("register session");
        let client = TurnstileClient::from_dup_fd(reg.raw_fd()).expect("dup fd");

        let started_burst = Arc::new(Barrier::new(5));
        let finished_burst = Arc::new(Barrier::new(5));
        let allow_engine_finish = Arc::new((Mutex::new(false), Condvar::new()));
        let engine_steps = Arc::new(AtomicUsize::new(0));
        let sanitizer_done = Arc::new(AtomicBool::new(false));

        std::thread::scope(|scope| {
            let mut worker_handles = Vec::new();
            for rank in 0..4u8 {
                let hub = Arc::clone(&hub);
                let started = Arc::clone(&started_burst);
                let finished = Arc::clone(&finished_burst);
                let finish_gate = Arc::clone(&allow_engine_finish);
                let steps = Arc::clone(&engine_steps);
                worker_handles.push(scope.spawn(move || {
                    let mut worker = WorkerTurnstile::new(hub, uuid(rank));
                    // Enter step 0 before signaling `Sanitizer` so GPUs are definitely busy.
                    worker.before_execute();
                    started.wait();

                    // Run 50 pipelined steps while `Sanitizer` is actively parked in `wait_idle`:
                    // NONE of these calls may block on `Sanitizer`!
                    for _ in 0..50 {
                        worker.before_execute();
                        worker.after_step_completed();
                        steps.fetch_add(1, Ordering::Relaxed);
                    }
                    finished.wait();

                    // Hold the final step open until the test observes `Sanitizer` still waiting,
                    // then drain cleanly to idle.
                    let (m, cv) = &*finish_gate;
                    drop(
                        cv.wait_while(lock(m), |go| !*go)
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                    worker.after_step_completed();
                }));
            }

            let san_done = Arc::clone(&sanitizer_done);
            let san_handle = scope.spawn(move || {
                started_burst.wait();
                client
                    .wait_idle(Duration::from_secs(5))
                    .expect("sanitizer wakes when GPUs go idle");
                san_done.store(true, Ordering::SeqCst);
            });

            // All 4 live workers must complete all 50 steps each without ever blocking on
            // `Sanitizer`, while still holding step 0 open (`active_workers == 4`).
            finished_burst.wait();
            assert_eq!(engine_steps.load(Ordering::Relaxed), 200);
            assert_eq!(reg.active_workers(), 4);
            assert!(
                !sanitizer_done.load(Ordering::SeqCst),
                "Sanitizer must remain passively parked while live Engine GPUs are busy"
            );

            // Let all 4 live workers drain to idle -> Sanitizer must wake immediately.
            {
                let (m, cv) = &*allow_engine_finish;
                *lock(m) = true;
                cv.notify_all();
            }
            for h in worker_handles {
                h.join().expect("worker join");
            }
            san_handle.join().expect("sanitizer join");
        });

        assert_eq!(reg.active_workers(), 0);
        assert!(sanitizer_done.load(Ordering::SeqCst));
    }

    /// Unused GPUs and disjoint GPU sets return immediately from `wait_idle` without waiting even
    /// while live Engine workers stay continuously busy on other GPUs.
    #[test]
    fn idle_and_disjoint_gpus_pass_immediately_without_waiting() {
        let hub = Arc::new(TurnstileHub::default());
        let mut engine0 = WorkerTurnstile::new(Arc::clone(&hub), uuid(0));
        let mut engine1 = WorkerTurnstile::new(Arc::clone(&hub), uuid(1));

        // Sanitizer owns GPUs 2..4, disjoint from Engine's GPUs 0..2.
        let reg = hub
            .register_session(BTreeSet::from([uuid(2), uuid(3)]))
            .expect("register disjoint");
        let client = TurnstileClient::from_dup_fd(reg.raw_fd()).expect("dup fd");

        engine0.before_execute();
        engine1.before_execute();
        assert_eq!(reg.active_workers(), 0);

        let began = Instant::now();
        client
            .wait_idle(Duration::from_secs(5))
            .expect("disjoint GPUs must pass immediately");
        assert!(began.elapsed() < Duration::from_millis(50));

        engine0.after_step_completed();
        engine1.after_step_completed();
    }

    /// Dekker pre-existing work visibility: a worker that entered GPU execution BEFORE
    /// `register_session` reserves an active slot immediately, keeps tracking accurately across
    /// pipelined follow-up steps without calling `quiesce()`, and wakes a parked `Sanitizer` as
    /// soon as all open steps finish.
    #[test]
    fn preexisting_busy_worker_dekker_tracks_pipelined_steps_and_wakes_on_idle() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(10);
        let mut worker = WorkerTurnstile::new(Arc::clone(&hub), dev);

        // Step 0 launches BEFORE any sanitizer session exists (zero-overhead steady-state path).
        worker.before_execute();

        // Sanitizer registers while Step 0 is already executing on `dev`.
        let reg = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register");
        let client = TurnstileClient::from_dup_fd(reg.raw_fd()).expect("dup fd");
        assert_eq!(
            reg.active_workers(),
            1,
            "Dekker slot must reserve active_workers=1 for pre-existing GPU work"
        );

        // Pipelined Step 1 attaches to `reg` while Step 0 is still open without transiently
        // dropping `active_workers` to 0 or quiescing.
        worker.before_execute();
        assert_eq!(reg.active_workers(), 1);
        worker.after_step_completed();
        assert_eq!(
            reg.active_workers(),
            1,
            "active_workers must remain 1 while Step 1 is still open"
        );

        let san_ready = Arc::new((Mutex::new(false), Condvar::new()));
        let san_done = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let ready_bg = Arc::clone(&san_ready);
            let done_bg = Arc::clone(&san_done);
            let san = scope.spawn(move || {
                {
                    let (m, cv) = &*ready_bg;
                    *lock(m) = true;
                    cv.notify_all();
                }
                client
                    .wait_idle(Duration::from_secs(5))
                    .expect("wait_idle wakes after final step");
                done_bg.store(true, Ordering::SeqCst);
            });

            {
                let (m, cv) = &*san_ready;
                drop(
                    cv.wait_while(lock(m), |v| !*v)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
            assert!(!san_done.load(Ordering::SeqCst));

            // Finish Step 1 -> `active_workers: 1 -> 0` wakes `Sanitizer` immediately.
            worker.after_step_completed();
            san.join().expect("san join");
        });
        assert_eq!(reg.active_workers(), 0);
        assert!(san_done.load(Ordering::SeqCst));
    }

    /// `on_quiesce()` and `release()` drop `active_workers` to `0` and wake a parked `Sanitizer`,
    /// while a follow-up `after_step_completed()` after `on_quiesce()` never underflows.
    #[test]
    fn on_quiesce_and_release_wake_waiting_sanitizer_without_underflow() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(11);
        let reg = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register");
        let client = TurnstileClient::from_dup_fd(reg.raw_fd()).expect("dup fd");
        let mut worker = WorkerTurnstile::new(Arc::clone(&hub), dev);

        worker.before_execute();
        assert_eq!(reg.active_workers(), 1);

        std::thread::scope(|scope| {
            let san = scope.spawn(|| client.wait_idle(Duration::from_secs(5)));
            worker.on_quiesce();
            assert_eq!(reg.active_workers(), 0);
            san.join().unwrap().expect("on_quiesce wakes sanitizer");
        });
        // Parked `Job::Resume` completing after `on_quiesce()` must not underflow.
        worker.after_step_completed();
        assert_eq!(reg.active_workers(), 0);

        // `release()` also wakes a parked `Sanitizer` immediately.
        worker.before_execute();
        assert_eq!(reg.active_workers(), 1);
        std::thread::scope(|scope| {
            let san = scope.spawn(|| client.wait_idle(Duration::from_secs(5)));
            worker.release();
            assert_eq!(reg.active_workers(), 0);
            san.join().unwrap().expect("release wakes sanitizer");
        });
    }

    /// Session revocation and timeout unblock a waiting `Sanitizer` cleanly while live `Engine`
    /// continues uninterrupted without errors.
    #[test]
    fn revocation_and_timeout_unblock_sanitizer_without_affecting_engine() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(12);
        let mut worker = WorkerTurnstile::new(Arc::clone(&hub), dev);

        // Case 1: timeout while live Engine stays busy.
        let reg1 = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register 1");
        let cli1 = TurnstileClient::from_dup_fd(reg1.raw_fd()).expect("dup 1");
        worker.before_execute();
        let err = cli1
            .wait_idle(Duration::from_millis(25))
            .expect_err("must time out while GPU stays busy");
        assert!(err.to_string().contains("timed out"), "err: {err:#}");

        // Live Engine keeps running undisturbed, then finishes and transitions to Session 2.
        worker.before_execute();
        worker.after_step_completed();
        drop(reg1);

        // Case 2: revocation wakes a parked `Sanitizer` immediately.
        let reg2 = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register 2");
        let cli2 = TurnstileClient::from_dup_fd(reg2.raw_fd()).expect("dup 2");
        // Worker still has 1 open step from before `reg2` registered (Dekker reservation!).
        assert_eq!(reg2.active_workers(), 1);

        let began = Instant::now();
        std::thread::scope(|scope| {
            let san = scope.spawn(|| cli2.wait_idle(Duration::from_secs(5)));
            reg2.revoke();
            let revoke_err = san
                .join()
                .unwrap()
                .expect_err("revoked session must fail wait_idle");
            assert!(
                revoke_err.to_string().contains("revoked"),
                "err: {revoke_err:#}"
            );
        });
        assert!(began.elapsed() < Duration::from_secs(1));
        worker.after_step_completed();
    }

    /// Multi-rank `RankGang` coordinates all local `Sanitizer` ranks through passive idle wait and
    /// aborts siblings immediately if any rank exits early or fails.
    #[test]
    fn rank_gang_coordinates_local_ranks_and_aborts_cleanly_on_error() {
        let hub = Arc::new(TurnstileHub::default());
        let devices: BTreeSet<[u8; 16]> = (20..24).map(uuid).collect();
        let reg = hub.register_session(devices).expect("register");
        let client = TurnstileClient::from_dup_fd(reg.raw_fd()).expect("dup");

        let gang = RankGang::new(4, Some(&client), None, Duration::from_secs(5));
        let entered = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let gang = &gang;
                    let entered = Arc::clone(&entered);
                    scope.spawn(move || {
                        gang.run_step(rank, || {
                            entered.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        })
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap().expect("gang step succeeds");
            }
        });
        assert_eq!(entered.load(Ordering::SeqCst), 4);

        // Early error / guard drop aborts all sibling ranks promptly without hanging.
        let gang_abort = RankGang::new(4, Some(&client), None, Duration::from_secs(5));
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let gang = &gang_abort;
                    scope.spawn(move || -> Result<()> {
                        let guard = gang.guard("rank failed early");
                        if rank == 2 {
                            return Err(anyhow!("injected rank 2 failure"));
                        }
                        gang.run_step(rank, || Ok(()))?;
                        guard.finish();
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                assert!(h.join().unwrap().is_err());
            }
        });
    }

    /// Regression test for overlapping multi-session coexistence (e.g., an on-demand `GoldenRef`
    /// publish sanitizer and a candidate verification sanitizer sharing the same GPUs):
    /// 1. When `Session 2` registers while a live worker is already busy on `Session 1`, attaching
    ///    `Session 2` NEVER prematurely calls `leave_engine()` on `Session 1` (both keep
    ///    `active_workers == 1` with zero transient drop to 0).
    /// 2. When a live worker starts a new burst while BOTH `Session 1` and `Session 2` are
    ///    registered, BOTH sessions observe `active_workers == 1` (neither loses protection).
    /// 3. Draining to idle wakes BOTH passively waiting sanitizers cleanly; unregistering one
    ///    session leaves the surviving session's active count untouched while work is in flight.
    #[test]
    fn multiple_overlapping_sanitizer_sessions_all_track_busy_workers_without_transient_drop() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(30);
        let mut worker = WorkerTurnstile::new(Arc::clone(&hub), dev);

        // Phase 1: worker is busy under `Session 1` when `Session 2` registers on the same GPU.
        let reg1 = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register 1");
        let cli1 = TurnstileClient::from_dup_fd(reg1.raw_fd()).expect("dup 1");
        worker.before_execute();
        assert_eq!(reg1.active_workers(), 1);

        let reg2 = hub
            .register_session(BTreeSet::from([dev]))
            .expect("register 2");
        let cli2 = TurnstileClient::from_dup_fd(reg2.raw_fd()).expect("dup 2");
        assert_eq!(reg1.active_workers(), 1);
        assert_eq!(reg2.active_workers(), 1);

        // Pipelined step 2 refreshes `self.sessions` to `[reg1, reg2]`: `reg1` MUST NOT drop to 0!
        worker.before_execute();
        assert_eq!(reg1.active_workers(), 1);
        assert_eq!(reg2.active_workers(), 1);
        assert!(!cli1.check_idle().expect("cli1 unrevoked"));
        assert!(!cli2.check_idle().expect("cli2 unrevoked"));

        // Finish both open steps while BOTH sanitizers are parked in `wait_idle`: BOTH wake!
        worker.after_step_completed();
        assert_eq!(reg1.active_workers(), 1);
        assert_eq!(reg2.active_workers(), 1);

        let ready = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let r1 = Arc::clone(&ready);
            let s1 = scope.spawn(move || {
                r1.wait();
                cli1.wait_idle(Duration::from_secs(5))
            });
            let r2 = Arc::clone(&ready);
            let s2 = scope.spawn(move || {
                r2.wait();
                cli2.wait_idle(Duration::from_secs(5))
            });
            ready.wait();
            worker.after_step_completed();
            s1.join().unwrap().expect("sanitizer 1 wakes on idle");
            s2.join().unwrap().expect("sanitizer 2 wakes on idle");
        });
        assert_eq!(reg1.active_workers(), 0);
        assert_eq!(reg2.active_workers(), 0);

        // Phase 2: idle worker launches a new step while BOTH `reg1` and `reg2` coexist -> BOTH
        // must immediately observe `active_workers == 1`!
        worker.before_execute();
        assert_eq!(reg1.active_workers(), 1);
        assert_eq!(reg2.active_workers(), 1);

        // Phase 3: `reg1` unregisters while worker is pipelined -> `reg2` stays `active_workers == 1`
        // across follow-up steps and drops to `0` once all open steps complete.
        drop(reg1);
        worker.before_execute();
        assert_eq!(reg2.active_workers(), 1);
        worker.after_step_completed();
        assert_eq!(reg2.active_workers(), 1);
        worker.after_step_completed();
        assert_eq!(reg2.active_workers(), 0);
    }
}
