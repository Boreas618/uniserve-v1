//! Event-driven cross-process GPU gang-window turnstile between live `Engine` processes and their
//! independent non-MPS `Sanitizer` child processes.
//!
//! ## Physical Motivation
//! Without MPS (required so an untrusted candidate kernel fault cannot poison the serving engine's
//! CUDA primary context), the NVIDIA GPU hardware scheduler time-slices separate OS processes
//! independently per GPU. When a live multi-GPU `Engine` and a colocated multi-GPU `Sanitizer`
//! both keep runnable NVLS/NCCL collective queues on the same GPUs, the GPUs split across the two
//! processes (`1 - 2 / 2^N` of wall time: `87.5%` on TP4, `99.2%` on TP8) and both processes
//! spin-wait against each other in multi-GPU barriers.
//!
//! ## Protocol
//! - A single cache-line-aligned [`TurnstileShm`] lives in an anonymous `memfd` shared
//!   (`MAP_SHARED`) between `Engine` and its `Sanitizer` child:
//!   - `state` (`AtomicU32`) bit-packs:
//!     - bits `0..=14`: `active_workers` (`u15`, max `32767`) — overlapping live `Engine` workers
//!       with GPU work in flight;
//!     - bit  `15`: `engine_owed` (`bool`) — set atomically by `Sanitizer::release()` when waking
//!       yielded `Engine` workers (`waiting[gen & 1] > 0`), preventing a second consecutive
//!       `Sanitizer` grant or a fast sibling group's `leave_engine()` from starving slower waking
//!       groups until every waking worker from `gen` has entered `active_workers` (or exited);
//!     - bits `16..=17`: `phase` (`ENGINE=0`, `REQUESTED=1`, `GRANTED=2`, `REVOKED=3`);
//!     - bits `18..=31`: `turn_gen` (`u14`) — wrapping generation incremented on every
//!       `GRANTED -> ENGINE` handoff to enforce exact 1:1 step-boundary fairness.
//!   - `waiting: [AtomicU32; 2]` — generation-parity-indexed counts of workers yielded/waking for
//!     `turn_gen & 1`, ensuring workers yielding for `gen + 1` never alias with workers still
//!     waking from `gen`.
//! - **Zero steady-state overhead**: when no overlapping `Sanitizer` session is registered, live
//!   worker threads execute one `Ordering::Relaxed` atomic load (`sessions_epoch`) and nothing
//!   else — zero locks, zero atomic stores, zero syscalls.
//! - **Exact GPU UUID intersection**: only `Engine` workers whose physical GPU UUID intersects the
//!   `Sanitizer`'s device UUID set attach to the session. Disjoint GPUs leave `active_workers == 0`
//!   so `Sanitizer` takes the immediate lock-free `(0, false, ENGINE) -> (0, false, GRANTED)` path.
//! - **Full-topology lockstep safety**:
//!   - Single-host TP/PP (`WorkerMode::LocalGroup`): all local ranks of a group share a
//!     [`GroupGate`] and agree on one monotonic `planned_yield_seq` (`> max_started_seq` and
//!     `> last_yield_seq`), never yielding in-place on the first step after cold-attaching a new
//!     session, and draining in-flight GPU work via `quiesce()` on session switches.
//!   - Single-host Expert Union (`EP4`, `TP2×EP2`, `WorkerMode::LocalUnion`): all local groups of
//!     the epoch share one epoch-wide `GroupGate` keyed by [`UNION_GROUP_ID`] over their lockstep
//!     `union_round`; helper `ExpertJoin` batches never yield so an already-entered union round
//!     always completes before the whole union yields together.
//!   - Multi-host MNNVL (`TP8`, `TEP8`, `DP2×TP4`, `WorkerMode::CoordinatedGroup` /
//!     `CoordinatedUnion`):
//!     - For `TP8` / `DP2×TP4`, `Route` on the scheduler node stamps host-independent
//!       `yield_step: bool` boundaries onto `MainProcessRequest::Submit` while each host's
//!       [`GroupGate`] evaluates its own local `HostSession` generation (zero cross-host `turn_gen`
//!       coupling).
//!     - For `TEP8`, `Route` enforces a cluster-wide union drain fence (`MainProcessRequest::QuiesceTurnstile`)
//!       that waits for already-dispatched union batches to complete naturally before awaiting the
//!       sanitizer turn (zero mid-round `union.agree` split, immune to remote-only head and queued
//!       peer batches).
//!     - `Sanitizer` (`Leader` + `Member`s) executes an ordered two-phase `Peers` acquire
//!       (`Member::post_request -> Leader::acquire -> Member::acquire`, with immediate RAII
//!       cancellation/release if any host fails or revokes).
//! - **Hard fault isolation**: `Engine`'s wait on `GRANTED -> ENGINE` is strictly bounded by the
//!   deployment's explicit `sanitizer_config.timeout`. On expiration, `Engine` unilaterally
//!   transitions `phase -> REVOKED`, wakes all waiting workers via `FUTEX_WAKE`, fires the
//!   supervisor kill hook off the worker thread, and resumes live serving immediately.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use service::lock;

use super::group::Peers;

const ACTIVE_MASK: u32 = 0x7FFF;
const MAX_ACTIVE_WORKERS: u16 = ACTIVE_MASK as u16;
const OWED_BIT: u32 = 1 << 15;
const PHASE_SHIFT: u32 = 16;
const PHASE_MASK: u32 = 0x3 << PHASE_SHIFT;
const GEN_SHIFT: u32 = 18;
const GEN_MASK: u32 = 0x3FFF;

const PHASE_ENGINE: u32 = 0;
const PHASE_REQUESTED: u32 = 1;
const PHASE_GRANTED: u32 = 2;
const PHASE_REVOKED: u32 = 3;

const SHM_PAGE_BYTES: usize = 4096;

/// Sentinel group id inside [`GroupKey`] shared by all local worker groups of a single-host
/// Expert Union epoch (`EP4`, `TP2×EP2`).
pub(crate) const UNION_GROUP_ID: u32 = u32::MAX;

#[inline]
const fn pack(active: u16, owed: bool, phase: u32, turn_gen: u32) -> u32 {
    let owed_mask = if owed { OWED_BIT } else { 0 };
    ((active as u32) & ACTIVE_MASK)
        | owed_mask
        | ((phase & 0x3) << PHASE_SHIFT)
        | ((turn_gen & GEN_MASK) << GEN_SHIFT)
}

#[inline]
const fn unpack(word: u32) -> (u16, bool, u32, u32) {
    let active = (word & ACTIVE_MASK) as u16;
    let owed = (word & OWED_BIT) != 0;
    let phase = (word & PHASE_MASK) >> PHASE_SHIFT;
    let turn_gen = (word >> GEN_SHIFT) & GEN_MASK;
    (active, owed, phase, turn_gen)
}

#[inline]
const fn parity(turn_gen: u32) -> usize {
    (turn_gen & 1) as usize
}

/// Cache-line-aligned shared-memory state exchanged across processes via `MAP_SHARED` `memfd`.
#[repr(C, align(64))]
struct TurnstileShm {
    state: AtomicU32,
    /// Generation-parity-indexed counts of overlapping live `Engine` workers parked in
    /// `wait_turn_complete(turn_gen)` or waking to enter `active_workers` for their promised 1:1
    /// step (`waiting[turn_gen & 1]`).
    waiting: [AtomicU32; 2],
}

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
        let name = c"hlse-gpu-turnstile";
        // SAFETY: valid nul-terminated name and supported Linux `memfd_create` flags.
        let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("creating shared-memory memfd for sanitizer GPU turnstile");
        }
        // SAFETY: `raw_fd >= 0` is a newly created descriptor owned exclusively here.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: `fd` is a valid writable anonymous memfd sized to one page.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), SHM_PAGE_BYTES as libc::off_t) } != 0 {
            return Err(std::io::Error::last_os_error())
                .context("sizing shared-memory memfd for sanitizer GPU turnstile");
        }
        Self::map_fd(fd)
    }

    fn from_inherited(raw_fd: RawFd) -> Result<Self> {
        if raw_fd < 0 {
            return Err(anyhow!("invalid sanitizer GPU turnstile fd {raw_fd}"));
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
                .context("mapping shared-memory page for sanitizer GPU turnstile");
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
        unsafe { &(*self.ptr).state }
    }

    #[inline]
    fn waiting(&self, slot: usize) -> &AtomicU32 {
        // SAFETY: `slot` is `0` or `1` (`turn_gen & 1`), matching `TurnstileShm::waiting`.
        unsafe { &(*self.ptr).waiting[slot & 1] }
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

fn create_nonblock_eventfd() -> Option<OwnedFd> {
    // SAFETY: `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)` is a valid Linux syscall.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    (fd >= 0).then(|| {
        // SAFETY: `fd >= 0` is a newly created descriptor owned exclusively here.
        unsafe { OwnedFd::from_raw_fd(fd) }
    })
}

fn signal_eventfd(fd: RawFd) {
    let one: u64 = 1;
    // SAFETY: `fd` is a valid non-blocking eventfd and `&one` is an initialized 8-byte increment.
    let _ = unsafe {
        libc::write(
            fd,
            std::ptr::from_ref(&one).cast::<libc::c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
}

fn drain_eventfd(fd: RawFd) {
    let mut counter: u64 = 0;
    // SAFETY: `fd` is a valid non-blocking eventfd; draining clears level-triggered readiness.
    let _ = unsafe {
        libc::read(
            fd,
            std::ptr::from_mut(&mut counter).cast::<libc::c_void>(),
            std::mem::size_of::<u64>(),
        )
    };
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

/// Identity of one live collective worker coordination domain inside [`TurnstileHub`]:
/// `(engine_id, group_id)` (or `group_id == UNION_GROUP_ID` for an Expert Union epoch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GroupKey {
    pub(crate) engine: u64,
    pub(crate) group: u32,
}

/// Execution coordination mode for a live GPU worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerMode {
    /// Host-local TP/PP worker group (`all_local_groups && !expert_union`).
    LocalGroup,
    /// Host-local Expert Union (`all_local_groups && expert_union`, e.g., `EP4`, `TP2×EP2`).
    LocalUnion,
    /// Cross-host TP/PP worker group (`!all_local_groups && !expert_union`, e.g., `TP8`).
    CoordinatedGroup,
    /// Cross-host Expert Union (`!all_local_groups && expert_union`, e.g., `TEP8`).
    CoordinatedUnion,
}

impl WorkerMode {
    pub(crate) const fn is_union(self) -> bool {
        matches!(self, Self::LocalUnion | Self::CoordinatedUnion)
    }
}

/// Kind of GPU batch entering [`WorkerTurnstile::before_execute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepKind {
    /// Numbered collective batch (`sequence` from `Route`).
    Collective(u64),
    /// Helper `ExpertJoin` batch assisting an already-entered Expert Union round (`asked_round`
    /// is 1-based: `batch.id.0 + 1`). Never yields in `before_execute`.
    ExpertJoin { asked_round: u64 },
    /// Non-collective single-rank GPU batch (`alone(batch)` or unnumbered solo step).
    Solo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlannedYield {
    session_id: u64,
    turn_gen: u32,
    yield_seq: u64,
}

#[derive(Default)]
struct GroupGateState {
    attached_session_id: u64,
    max_started_seq: u64,
    planned: Option<PlannedYield>,
    last_yield_seq: u64,
    /// Last `(session_id, turn_gen)` already yielded on this host's group gate (prevents a late
    /// local rank or re-sent boundary from double-yielding on the same host generation).
    last_yielded_token: Option<(u64, u32)>,
    /// Host-independent `Route`-scheduled yield boundaries (`seq -> sched_epoch` captured from
    /// `TurnstileHub::sessions_epoch` when enqueued on this host) for [`WorkerMode::CoordinatedGroup`].
    coordinated_yields: BTreeMap<u64, u64>,
}

/// Per-domain lockstep step-boundary coordinator ensuring all ranks of a collective worker group
/// (or Expert Union) yield at the exact same monotonic step without splitting a collective step.
pub(crate) struct GroupGate {
    state: Mutex<GroupGateState>,
}

impl GroupGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(GroupGateState::default()),
        }
    }

    fn record_started(&self, seq: u64) {
        let mut gate = lock(&self.state);
        gate.max_started_seq = gate.max_started_seq.max(seq);
    }

    fn schedule_coordinated_yield(&self, seq: u64, sched_epoch: u64) {
        let mut gate = lock(&self.state);
        gate.coordinated_yields.insert(seq, sched_epoch);
        let floor = seq.saturating_sub(32);
        gate.coordinated_yields.retain(|&s, _| s >= floor);
    }

    /// Coordinates whether this rank in [`WorkerMode::LocalGroup`] or [`WorkerMode::LocalUnion`]
    /// must yield before launching monotonic step `seq` for `session`.
    ///
    /// On the first step observed after cold-attaching to a new `session.id`, never yields
    /// in-place (a sibling rank may have entered `seq` before observing `sessions_epoch`); instead
    /// records `attached_session_id = session.id` and plans `yield_seq = seq + 1` so every rank
    /// completes `seq` together and yields in lockstep before `seq + 1`.
    fn decide_local_before_execute(&self, session: &HostSession, seq: u64) -> Option<u32> {
        let mut gate = lock(&self.state);
        let (_, _, phase, cur_gen) = unpack(session.word().load(Ordering::Acquire));

        // First collective step observed by this group under `session.id`: never split `seq`.
        if gate.attached_session_id != session.id {
            gate.attached_session_id = session.id;
            gate.planned = None;
            gate.max_started_seq = gate.max_started_seq.max(seq);
            gate.last_yield_seq = gate.last_yield_seq.max(seq);
            if phase == PHASE_REQUESTED || phase == PHASE_GRANTED {
                gate.planned = Some(PlannedYield {
                    session_id: session.id,
                    turn_gen: cur_gen,
                    yield_seq: seq.saturating_add(1),
                });
            }
            return None;
        }

        if let Some(planned) = gate.planned {
            let still_active = planned.session_id == session.id
                && (phase == PHASE_REQUESTED || phase == PHASE_GRANTED)
                && cur_gen == planned.turn_gen;
            if still_active {
                if seq >= planned.yield_seq {
                    return Some(planned.turn_gen);
                }
                gate.max_started_seq = gate.max_started_seq.max(seq);
                return None;
            }
            gate.last_yield_seq = gate.last_yield_seq.max(planned.yield_seq);
            gate.last_yielded_token = Some((planned.session_id, planned.turn_gen));
            gate.planned = None;
        }

        if phase == PHASE_REQUESTED || phase == PHASE_GRANTED {
            let can_yield_at_seq = seq > gate.max_started_seq && seq > gate.last_yield_seq;
            if can_yield_at_seq {
                gate.planned = Some(PlannedYield {
                    session_id: session.id,
                    turn_gen: cur_gen,
                    yield_seq: seq,
                });
                return Some(cur_gen);
            }
            let next_yield = gate.max_started_seq.max(seq).saturating_add(1);
            gate.planned = Some(PlannedYield {
                session_id: session.id,
                turn_gen: cur_gen,
                yield_seq: next_yield,
            });
        }

        gate.max_started_seq = gate.max_started_seq.max(seq);
        None
    }

    /// Coordinates whether this rank in [`WorkerMode::CoordinatedGroup`] must yield before
    /// launching `seq` using host-independent `Route`-scheduled boundaries evaluated strictly
    /// against THIS host's local `session` state.
    ///
    /// Enforces TWO strict anti-split invariants:
    /// 1. `seq > gate.max_started_seq`: if any sibling rank already launched `seq` (e.g., under
    ///    `PHASE_ENGINE` microseconds before `PHASE_REQUESTED` arrived), remaining ranks NEVER
    ///    split `seq`'s NCCL AllReduce.
    /// 2. `sched_epoch >= session.registered_epoch`: if `seq` was scheduled before `session`
    ///    existed on this host (so a sibling rank could have entered `seq` with `session == None`
    ///    and been Dekker-reserved), newly attached ranks NEVER split `seq` and instead yield in
    ///    lockstep on the next `Route`-scheduled step after `session` registered.
    fn decide_coordinated_before_execute(&self, session: &HostSession, seq: u64) -> Option<u32> {
        let mut gate = lock(&self.state);
        gate.attached_session_id = session.id;
        let (_, _, phase, cur_gen) = unpack(session.word().load(Ordering::Acquire));

        if let Some(planned) = gate.planned {
            let still_active = planned.session_id == session.id
                && (phase == PHASE_REQUESTED || phase == PHASE_GRANTED)
                && cur_gen == planned.turn_gen;
            if still_active {
                if seq == planned.yield_seq {
                    return Some(planned.turn_gen);
                }
                gate.max_started_seq = gate.max_started_seq.max(seq);
                return None;
            }
            gate.last_yield_seq = gate.last_yield_seq.max(planned.yield_seq);
            gate.last_yielded_token = Some((planned.session_id, planned.turn_gen));
            gate.planned = None;
        }

        if seq > gate.max_started_seq
            && seq > gate.last_yield_seq
            && let Some(&sched_epoch) = gate.coordinated_yields.get(&seq)
            && sched_epoch >= session.registered_epoch
            && (phase == PHASE_REQUESTED || phase == PHASE_GRANTED)
            && gate.last_yielded_token != Some((session.id, cur_gen))
        {
            gate.planned = Some(PlannedYield {
                session_id: session.id,
                turn_gen: cur_gen,
                yield_seq: seq,
            });
            return Some(cur_gen);
        }

        gate.max_started_seq = gate.max_started_seq.max(seq);
        None
    }

    /// Marks that `turn_gen` for `session_id` has completed and this rank is now advancing into
    /// `seq`, recording `last_yield_seq = seq` and `last_yielded_token` to enforce 1:1 fairness
    /// and prevent late ranks from yielding again on `turn_gen + 1`.
    fn finish_yield(&self, session_id: u64, turn_gen: u32, seq: u64) {
        let mut gate = lock(&self.state);
        if gate
            .planned
            .is_some_and(|p| p.session_id == session_id && p.turn_gen == turn_gen)
        {
            gate.last_yield_seq = gate.last_yield_seq.max(seq);
            gate.last_yielded_token = Some((session_id, turn_gen));
            gate.planned = None;
        }
        gate.max_started_seq = gate.max_started_seq.max(seq);
    }
}

/// Host-side handle for one active `Sanitizer` child process's GPU turnstile session.
pub(crate) struct HostSession {
    id: u64,
    /// `TurnstileHub::sessions_epoch` value published when this session registered.
    registered_epoch: u64,
    devices: BTreeSet<[u8; 16]>,
    shm: MappedShm,
    timeout: Duration,
    /// `true` for standalone or leader `Sanitizer` sessions whose request should wake this host's
    /// `Upstream::WatchTurnstile` long-poll; `false` for multi-host `SanitizerMember` sessions
    /// whose leader already initiates cross-host `Route` coordination (preventing premature peer
    /// yield before the leader posts Phase 2).
    notify_upstream: bool,
    on_timeout: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// RAII guard decrementing `waiting[parity]` when a parked `Engine` worker either re-enters
/// `active_workers` or exits early. When the final waking worker from `gen` drops its guard
/// (`waiting[prev_p]: 1 -> 0`), clears `engine_owed = false` and promotes
/// `PHASE_REQUESTED -> PHASE_GRANTED` if `active_workers == 0`.
struct WaitingEngineGuard<'a> {
    session: &'a HostSession,
    slot: usize,
}

impl Drop for WaitingEngineGuard<'_> {
    fn drop(&mut self) {
        let prev = self
            .session
            .shm
            .waiting(self.slot)
            .fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.session.finish_waiting_slot(self.slot);
        }
    }
}

impl HostSession {
    fn word(&self) -> &AtomicU32 {
        self.shm.word()
    }

    fn begin_waiting(&self, turn_gen: u32) -> WaitingEngineGuard<'_> {
        let slot = parity(turn_gen);
        self.shm.waiting(slot).fetch_add(1, Ordering::AcqRel);
        WaitingEngineGuard {
            session: self,
            slot,
        }
    }

    /// Called when `waiting[slot]` reaches `0`. If `slot` is the previous turn's parity
    /// (`(cur_gen & 1) == (slot ^ 1)`), clears `engine_owed` and promotes
    /// `PHASE_REQUESTED -> PHASE_GRANTED` immediately if `active_workers == 0`.
    fn finish_waiting_slot(&self, slot: usize) {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, cur_gen) = unpack(cur);
            if parity(cur_gen) != (slot ^ 1) {
                return;
            }
            if self.shm.waiting(slot).load(Ordering::Acquire) != 0 {
                return;
            }
            let promote = active == 0 && phase == PHASE_REQUESTED;
            if !owed && !promote {
                return;
            }
            let next_phase = if promote { PHASE_GRANTED } else { phase };
            let next = pack(active, false, next_phase, cur_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if promote {
                    futex_wake_all(word);
                }
                return;
            }
        }
    }

    /// Raw `memfd` descriptor to inherit into the `Sanitizer` child process.
    pub(crate) fn raw_fd(&self) -> RawFd {
        self.shm.raw_fd()
    }

    /// Whether physical GPU `uuid` belongs to this sanitizer session's device set.
    pub(crate) fn overlaps(&self, uuid: &[u8; 16]) -> bool {
        self.devices.contains(uuid)
    }

    /// Returns `Some((session_id, turn_gen))` iff this session is currently requesting or holding
    /// a GPU gang window.
    fn pending_token(&self) -> Option<(u64, u32)> {
        let (_, _, phase, cur_gen) = unpack(self.word().load(Ordering::Acquire));
        (phase == PHASE_REQUESTED || phase == PHASE_GRANTED).then_some((self.id, cur_gen))
    }

    /// Binds a one-shot supervisor kill callback invoked if a live worker revokes this session
    /// because the sanitizer exceeded its explicit `sanitizer_config.timeout`.
    pub(crate) fn set_timeout_callback(&self, callback: impl FnOnce() + Send + 'static) {
        *lock(&self.on_timeout) = Some(Box::new(callback));
    }

    /// Unilaterally revokes this turnstile session (on sanitizer exit, teardown, or timeout),
    /// waking every waiting `Engine` and `Sanitizer` thread immediately.
    pub(crate) fn revoke(&self) {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, _, phase, turn_gen) = unpack(cur);
            if phase == PHASE_REVOKED {
                return;
            }
            let next = pack(active, false, PHASE_REVOKED, turn_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                futex_wake_all(word);
                return;
            }
        }
    }

    /// Revokes this session due to explicit timeout expiration and fires the supervisor kill hook
    /// on a detached helper thread so live `Engine` worker threads never block on child teardown.
    fn revoke_on_timeout(&self) {
        self.revoke();
        if let Some(callback) = lock(&self.on_timeout).take() {
            tracing::error!(
                session = self.id,
                timeout_ms = self.timeout.as_millis() as u64,
                "sanitizer exceeded explicit timeout while holding GPU gang window; revoking \
                 turnstile and terminating sanitizer"
            );
            let _ = std::thread::Builder::new()
                .name("sanitizer-turnstile-kill".to_owned())
                .spawn(callback);
        }
    }

    /// Atomically reserves an `active_workers` slot during [`TurnstileHub::register_session_inner`]
    /// on behalf of a live worker that already had in-flight GPU work before this session existed.
    fn reserve_preexisting_worker(&self) -> bool {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, turn_gen) = unpack(cur);
            if phase == PHASE_REVOKED || active >= MAX_ACTIVE_WORKERS {
                return false;
            }
            let next = pack(active + 1, owed, phase, turn_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Enters an active `Engine` GPU window on this session, waiting until `PHASE_ENGINE` if
    /// `Sanitizer` currently holds `PHASE_GRANTED`. Returns `true` iff this worker now holds an
    /// active slot in `active_workers` (false if the session was revoked).
    pub(crate) fn enter_engine(&self) -> bool {
        let word = self.word();
        let mut granted_deadline: Option<Instant> = None;
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, turn_gen) = unpack(cur);
            match phase {
                PHASE_REVOKED => return false,
                PHASE_ENGINE | PHASE_REQUESTED => {
                    if active >= MAX_ACTIVE_WORKERS {
                        return false;
                    }
                    let next = pack(active + 1, owed, phase, turn_gen);
                    if word
                        .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        return true;
                    }
                }
                PHASE_GRANTED => {
                    let deadline =
                        *granted_deadline.get_or_insert_with(|| Instant::now() + self.timeout);
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() || !futex_wait(word, cur, Some(remaining)) {
                        let (_, _, now_phase, _) = unpack(word.load(Ordering::Acquire));
                        if now_phase == PHASE_GRANTED && Instant::now() >= deadline {
                            self.revoke_on_timeout();
                            return false;
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    /// Releases this worker's active slot in `active_workers`. If this was the final active
    /// overlapping worker (`1 -> 0`) while `Sanitizer` was waiting in `PHASE_REQUESTED` AND no
    /// waking engine workers from the prior turn are still owed their 1:1 step (`!owed`),
    /// atomically transitions `PHASE_REQUESTED -> PHASE_GRANTED` and wakes `Sanitizer`.
    pub(crate) fn leave_engine(&self) {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, turn_gen) = unpack(cur);
            if active == 0 {
                return;
            }
            let next_active = active - 1;
            let promote = next_active == 0 && !owed && phase == PHASE_REQUESTED;
            let next_phase = if promote { PHASE_GRANTED } else { phase };
            let next = pack(next_active, owed, next_phase, turn_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if promote {
                    futex_wake_all(word);
                }
                return;
            }
        }
    }

    /// Blocks an already-quiesced `Engine` worker (whose `active_workers` slot was already
    /// released) until `turn_gen` finishes (`cur_gen != turn_gen` or `phase == PHASE_ENGINE`)
    /// or the session is revoked / times out.
    pub(crate) fn wait_turn_complete(&self, turn_gen: u32) {
        let word = self.word();
        let deadline = Instant::now() + self.timeout;
        loop {
            let cur = word.load(Ordering::Acquire);
            let (_, _, phase, cur_gen) = unpack(cur);
            if phase == PHASE_REVOKED || cur_gen != turn_gen || phase == PHASE_ENGINE {
                return;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || !futex_wait(word, cur, Some(remaining)) {
                let (_, _, now_phase, _) = unpack(word.load(Ordering::Acquire));
                if (now_phase == PHASE_GRANTED || now_phase == PHASE_REQUESTED)
                    && Instant::now() >= deadline
                {
                    self.revoke_on_timeout();
                    return;
                }
            }
        }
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

    pub(crate) fn event_fd(&self) -> Option<RawFd> {
        self.hub.event_fd()
    }

    pub(crate) fn set_timeout_callback(&self, callback: impl FnOnce() + Send + 'static) {
        self.session.set_timeout_callback(callback);
    }

    pub(crate) fn revoke(&self) {
        self.session.revoke();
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
    attached_session: Option<u64>,
    sessions: Vec<Arc<HostSession>>,
}

/// Per-worker Dekker slot registered in [`TurnstileHub`] for the lifetime of a [`WorkerTurnstile`].
///
/// Guarantees that a newly registered `HostSession` never observes `active_workers == 0` while an
/// overlapping worker is still executing pre-existing GPU work launched before `register_session`.
/// Steady-state overhead (zero sanitizers): zero mutexes ever locked (`has_claims` stays `false`).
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
    groups: HashMap<GroupKey, Arc<GroupGate>>,
    worker_slots: HashMap<u64, Arc<WorkerSlot>>,
}

/// Process-owned GPU gang-window registry shared across all co-resident epochs in one `hlse engine`
/// OS process (live serving workers, `Route`/`Upstream`, and `Sanitizer` supervisors).
pub(crate) struct TurnstileHub {
    /// Monotonically incremented whenever a session is registered or unregistered.
    /// Live workers check this with a single `Ordering::Relaxed` load on every step boundary.
    sessions_epoch: AtomicU64,
    /// Number of currently active sessions (`0` during steady-state serving).
    active_sessions: AtomicUsize,
    /// Non-blocking Linux `eventfd` inherited by `Sanitizer` children and signaled on
    /// `PHASE_ENGINE -> PHASE_REQUESTED` so cross-host `Upstream::WatchTurnstile` waits
    /// event-driven via `poll(2)` without busy-waiting or blocking `Upstream::close()`.
    request_eventfd: Option<OwnedFd>,
    state: Mutex<HubState>,
}

impl Default for TurnstileHub {
    fn default() -> Self {
        Self {
            sessions_epoch: AtomicU64::new(0),
            active_sessions: AtomicUsize::new(0),
            request_eventfd: create_nonblock_eventfd(),
            state: Mutex::new(HubState::default()),
        }
    }
}

impl TurnstileHub {
    fn event_fd(&self) -> Option<RawFd> {
        self.request_eventfd.as_ref().map(OwnedFd::as_raw_fd)
    }

    /// Registers a new standalone or leader `Sanitizer` child process session covering physical
    /// GPU UUIDs `devices` with explicit timeout `timeout` (`sanitizer_config.timeout`).
    pub(crate) fn register_session(
        self: &Arc<Self>,
        devices: BTreeSet<[u8; 16]>,
        timeout: Duration,
    ) -> Result<RegisteredSession> {
        self.register_session_inner(devices, timeout, true)
    }

    /// Registers a multi-host `SanitizerMember` session on a peer host (`notify_upstream = false`
    /// so Phase 1 `post_request()` does not prematurely wake `WatchTurnstile` before the leader
    /// enters Phase 2).
    pub(crate) fn register_member_session(
        self: &Arc<Self>,
        devices: BTreeSet<[u8; 16]>,
        timeout: Duration,
    ) -> Result<RegisteredSession> {
        self.register_session_inner(devices, timeout, false)
    }

    fn register_session_inner(
        self: &Arc<Self>,
        devices: BTreeSet<[u8; 16]>,
        timeout: Duration,
        notify_upstream: bool,
    ) -> Result<RegisteredSession> {
        let shm = MappedShm::create()?;
        let (session, overlapping_slots) = {
            let mut state = lock(&self.state);
            state.next_session_id += 1;
            // `self.state` serializes every `sessions_epoch` increment, so `cur + 1` is the exact
            // epoch published below strictly AFTER `session` is inserted into `state.sessions`.
            let registered_epoch = self.sessions_epoch.load(Ordering::Relaxed) + 1;
            let session = Arc::new(HostSession {
                id: state.next_session_id,
                registered_epoch,
                devices,
                shm,
                timeout,
                notify_upstream,
                on_timeout: Mutex::new(None),
            });
            state.sessions.push(Arc::clone(&session));
            self.active_sessions
                .store(state.sessions.len(), Ordering::Release);
            // `SeqCst` pairs with `WorkerTurnstile::mark_gpu_busy` (`gpu_busy.store(true, SeqCst)`
            // -> `sessions_epoch.load(SeqCst)`) so no worker can launch untracked GPU work without
            // either seeing this session OR being observed `gpu_busy == true` below.
            let prev_epoch = self.sessions_epoch.fetch_add(1, Ordering::SeqCst);
            debug_assert_eq!(prev_epoch + 1, registered_epoch);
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
            if slot.gpu_busy.load(Ordering::SeqCst) && claims.attached_session != Some(session.id) {
                if session.reserve_preexisting_worker() {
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

    /// Removes all group gates belonging to `engine` once that epoch exits.
    pub(crate) fn remove_epoch_groups(&self, engine: u64) {
        let mut state = lock(&self.state);
        state.groups.retain(|key, _| key.engine != engine);
    }

    fn group_gate(&self, key: GroupKey) -> Arc<GroupGate> {
        let mut state = lock(&self.state);
        Arc::clone(
            state
                .groups
                .entry(key)
                .or_insert_with(|| Arc::new(GroupGate::new())),
        )
    }

    /// Blocks event-driven via `futex_wait` until `(session_id, turn_gen)` finishes
    /// (`cur_gen != turn_gen`, `phase == PHASE_ENGINE`, or session revoked / exited / timed out).
    pub(crate) fn wait_turn_complete(&self, session_id: u64, turn_gen: u32) {
        let session = {
            let state = lock(&self.state);
            state.sessions.iter().find(|s| s.id == session_id).cloned()
        };
        if let Some(session) = session {
            session.wait_turn_complete(turn_gen);
        }
    }

    /// Returns `Some((session_id, turn_gen))` if any active `Sanitizer` session on this host is
    /// currently requesting or holding a GPU gang window. Fast path when steady: 1 `Relaxed` load.
    pub(crate) fn pending_request_token(&self) -> Option<(u64, u32)> {
        if self.active_sessions.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let state = lock(&self.state);
        state
            .sessions
            .iter()
            .rev()
            .find_map(|session| session.pending_token())
    }

    /// Returns `Some((session_id, turn_gen))` iff any upstream-notifying (`notify_upstream = true`)
    /// `Sanitizer` session on this host is currently requesting or holding a GPU gang window.
    fn pending_upstream_token(&self) -> Option<(u64, u32)> {
        if self.active_sessions.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let state = lock(&self.state);
        state
            .sessions
            .iter()
            .rev()
            .filter(|session| session.notify_upstream)
            .find_map(|session| session.pending_token())
    }

    /// Blocks event-driven via `futex_wait` until any currently requesting or granted
    /// upstream-notifying (`notify_upstream == true`) `Sanitizer` session on this host finishes
    /// its active turn (strictly ignores multi-host `SanitizerMember` sessions with
    /// `notify_upstream == false` and is bounded by each session's explicit `sanitizer.timeout`).
    pub(crate) fn wait_pending_upstream_turn(&self) {
        if self.active_sessions.load(Ordering::Relaxed) == 0 {
            return;
        }
        let target = {
            let state = lock(&self.state);
            state.sessions.iter().rev().find_map(|session| {
                if !session.notify_upstream {
                    return None;
                }
                session
                    .pending_token()
                    .map(|(_, turn_gen)| (Arc::clone(session), turn_gen))
            })
        };
        if let Some((session, turn_gen)) = target {
            session.wait_turn_complete(turn_gen);
        }
    }

    /// Schedules a host-independent cross-host `Route` yield boundary at `seq` for `key`,
    /// recording the current `sessions_epoch` so sessions registered AFTER `seq` was queued
    /// cannot split `seq` across cold-attaching ranks.
    pub(crate) fn schedule_coordinated_yield(&self, key: GroupKey, seq: u64) {
        let sched_epoch = self.sessions_epoch.load(Ordering::Acquire);
        self.group_gate(key)
            .schedule_coordinated_yield(seq, sched_epoch);
    }

    #[cfg(test)]
    pub(crate) fn has_coordinated_yield(&self, key: GroupKey, seq: u64) -> bool {
        let gate = {
            let state = lock(&self.state);
            state.groups.get(&key).cloned()
        };
        gate.is_some_and(|gate| lock(&gate.state).coordinated_yields.contains_key(&seq))
    }

    /// Blocks event-driven via `poll(2)` until a `Sanitizer` session on this host posts a pending
    /// request whose token differs from `after_token`, or until `cancel_fd` becomes readable.
    ///
    /// Returns `Some((session_id, turn_gen))` on a new pending request, or `None` when cancelled.
    pub(crate) fn wait_request_or_cancel(
        &self,
        after_token: Option<(u64, u32)>,
        cancel_fd: RawFd,
    ) -> Option<(u64, u32)> {
        let event_fd = self.event_fd()?;
        loop {
            if let Some(token) = self.pending_upstream_token()
                && Some(token) != after_token
            {
                drain_eventfd(event_fd);
                return Some(token);
            }
            let mut fds = [
                libc::pollfd {
                    fd: event_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: cancel_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            // SAFETY: `fds` points to 2 valid initialized `pollfd` entries.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return None;
            }
            if (fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL))
                != 0
            {
                return None;
            }
            if (fds[0].revents & libc::POLLIN) != 0 {
                drain_eventfd(event_fd);
            }
        }
    }

    fn overlapping_session(&self, uuid: &[u8; 16]) -> Option<Arc<HostSession>> {
        let state = lock(&self.state);
        state
            .sessions
            .iter()
            .rev()
            .find(|session| session.overlaps(uuid))
            .cloned()
    }
}

/// Per-worker-thread handle attached to [`crate::worker::thread::Thread`].
///
/// Hot path (when no overlapping `Sanitizer` is active and GPU steps are already pipelined): ONE
/// `Ordering::Relaxed` atomic load comparing `hub.sessions_epoch` against `self.seen_epoch`, with
/// zero locks and zero syscalls. On idle-to-busy (`0 -> 1`) and busy-to-idle (`1 -> 0`), updates
/// its private [`WorkerSlot`] atomic so a concurrently registering `Sanitizer` never sees
/// `active_workers == 0` while pre-existing GPU work is still executing.
pub(crate) struct WorkerTurnstile {
    hub: Arc<TurnstileHub>,
    worker_id: u64,
    slot: Arc<WorkerSlot>,
    device_uuid: [u8; 16],
    group_key: GroupKey,
    mode: WorkerMode,
    group_gate: Option<Arc<GroupGate>>,
    seen_epoch: u64,
    session: Option<Arc<HostSession>>,
    holding_active: bool,
    marked_busy: bool,
    open_gpu_steps: usize,
    union_round: u64,
    last_solo_yield: Option<(u64, u32)>,
}

impl WorkerTurnstile {
    /// Creates a live worker turnstile handle for a GPU worker on `device_uuid`.
    pub(crate) fn new(
        hub: Arc<TurnstileHub>,
        device_uuid: [u8; 16],
        group_key: GroupKey,
        mode: WorkerMode,
    ) -> Self {
        // Single-host Expert Union (`LocalUnion`) coordinates all local groups via one epoch-wide
        // `UNION_GROUP_ID` gate over lockstep `union_round`. Cross-host `CoordinatedUnion` (`TEP8`)
        // drains across all groups at `Route` via `QuiesceTurnstile` and only schedules per-group
        // `yield_step` boundaries on the first post-drain batch.
        let effective_key = if matches!(mode, WorkerMode::LocalUnion) {
            GroupKey {
                engine: group_key.engine,
                group: UNION_GROUP_ID,
            }
        } else {
            group_key
        };
        let (worker_id, slot) = hub.register_worker_slot(device_uuid);
        Self {
            hub,
            worker_id,
            slot,
            device_uuid,
            group_key: effective_key,
            mode,
            group_gate: None,
            seen_epoch: 0,
            session: None,
            holding_active: false,
            marked_busy: false,
            open_gpu_steps: 0,
            union_round: 0,
            last_solo_yield: None,
        }
    }

    /// Whether this worker participates in an Expert Union whose forward batches run in lockstep
    /// across union groups.
    pub(crate) const fn is_union(&self) -> bool {
        self.mode.is_union()
    }

    #[cfg(test)]
    pub(crate) const fn union_round(&self) -> u64 {
        self.union_round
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

    /// Transitions this worker's Dekker slot `gpu_busy: false -> true` while guaranteeing that
    /// every session registered before `gpu_busy` became `true` has been attached and entered,
    /// and never blocking in `enter_engine()` while `gpu_busy == true`.
    fn mark_gpu_busy(&mut self, quiesce: &mut impl FnMut()) {
        if self.marked_busy {
            return;
        }
        loop {
            if let Some(session) = self.session.clone()
                && !self.holding_active
            {
                self.holding_active = session.enter_engine();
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
            self.refresh_slow(epoch, quiesce);
        }
    }

    /// Synchronizes `self.session` if the hub's session list changed since `self.seen_epoch`.
    /// Fast path when steady: 1 `Ordering::Relaxed` load.
    #[inline]
    fn refresh(&mut self, quiesce: &mut impl FnMut()) {
        let epoch = self.hub.sessions_epoch.load(Ordering::Relaxed);
        if epoch == self.seen_epoch {
            return;
        }
        self.refresh_slow(epoch, quiesce);
    }

    #[cold]
    fn refresh_slow(&mut self, epoch: u64, quiesce: &mut impl FnMut()) {
        let next = if self.hub.active_sessions.load(Ordering::Acquire) == 0 {
            None
        } else {
            self.hub.overlapping_session(&self.device_uuid)
        };
        let changed = match (&self.session, &next) {
            (Some(old), Some(new)) => old.id != new.id,
            (None, None) => false,
            _ => true,
        };
        if changed {
            // Drain any in-flight GPU work from prior steps before releasing the previous session
            // or attaching to a new session so a newly registered sanitizer never observes
            // `active_workers == 0` while previously launched kernels are still executing on GPU.
            if self.open_gpu_steps > 0 {
                quiesce();
            }
            let drained = {
                let mut claims = lock(&self.slot.claims);
                claims.attached_session = next.as_ref().map(|s| s.id);
                let drained = std::mem::take(&mut claims.sessions);
                self.slot.has_claims.store(false, Ordering::Release);
                drained
            };
            if self.holding_active
                && let Some(old) = self.session.take()
            {
                old.leave_engine();
                self.holding_active = false;
            } else {
                self.session = None;
            }
            for claimed in drained {
                if next.as_ref().is_some_and(|n| n.id == claimed.id) && !self.holding_active {
                    // Exact 1:1 ownership transfer of the slot reserved by `register_session_inner`
                    // so `active_workers` never transiently drops to `0` while transitioning.
                    self.holding_active = true;
                } else {
                    claimed.leave_engine();
                }
            }
            if next.is_some() && self.group_gate.is_none() {
                self.group_gate = Some(self.hub.group_gate(self.group_key));
            }
            self.session = next;
            // Maintain the strict invariant: outside `refresh_slow`, whenever `marked_busy` is
            // `true` and `self.session` is an active (unrevoked) session, `self.holding_active`
            // MUST be `true`. Because `quiesce()` already drained prior GPU work above, clearing
            // `gpu_busy`/`marked_busy` whenever no pre-existing claim transferred into
            // `holding_active` forces `mark_gpu_busy()` to call `session.enter_engine()` (and
            // re-check `sessions_epoch`) before launching the next GPU step.
            if !self.holding_active {
                self.clear_gpu_busy();
            }
        }
        self.seen_epoch = epoch;
    }

    /// Called right before a live worker launches a GPU batch (`Job::Execute`).
    ///
    /// - Steady state (no overlapping `Sanitizer`): 1 relaxed atomic load when pipelined.
    /// - `StepKind::ExpertJoin`: never yields (assists an already-entered Expert Union round).
    /// - `StepKind::Collective(seq)`: coordinates yield boundary via [`GroupGate`] (`LocalGroup`,
    ///   `LocalUnion` over lockstep `union_round`, or `Route`-scheduled `Coordinated*`).
    /// - `StepKind::Solo`: yields 1:1 on host-local solo GPU steps.
    pub(crate) fn before_execute(&mut self, kind: StepKind, mut quiesce: impl FnMut()) {
        self.refresh(&mut quiesce);

        // Advance lockstep `union_round` unconditionally on `LocalUnion` (pure local u64 update on
        // steady state) so cold-attaching mid-serving keeps exact round alignment across all local
        // union groups.
        let coord_seq = match (self.mode, kind) {
            (WorkerMode::LocalUnion, StepKind::ExpertJoin { asked_round }) => {
                let live_join = asked_round > self.union_round;
                if live_join {
                    self.union_round = asked_round;
                    if let Some(gate) = &self.group_gate {
                        gate.record_started(asked_round);
                    }
                }
                self.mark_gpu_busy(&mut quiesce);
                self.open_gpu_steps += 1;
                return;
            }
            (_, StepKind::ExpertJoin { .. }) => {
                self.mark_gpu_busy(&mut quiesce);
                self.open_gpu_steps += 1;
                return;
            }
            (WorkerMode::LocalUnion, StepKind::Collective(_)) => {
                let next_round = self.union_round.saturating_add(1);
                self.union_round = next_round;
                Some(next_round)
            }
            (_, StepKind::Collective(seq)) => Some(seq),
            (_, StepKind::Solo) => None,
        };

        if let Some(session) = self.session.clone() {
            let yield_turn = match (self.mode, coord_seq, self.group_gate.clone()) {
                // Multi-host Expert Union (`TEP8`) converges 100% on `Route`'s `union_fence` +
                // `QuiesceTurnstile` drain barrier; workers NEVER yield inside `before_execute`.
                (WorkerMode::CoordinatedUnion, _, _) => None,
                (WorkerMode::CoordinatedGroup, Some(seq), Some(gate)) => {
                    gate.decide_coordinated_before_execute(&session, seq)
                }
                (WorkerMode::LocalGroup | WorkerMode::LocalUnion, Some(seq), Some(gate)) => {
                    gate.decide_local_before_execute(&session, seq)
                }
                (WorkerMode::LocalGroup | WorkerMode::LocalUnion, _, _) => {
                    let (_, _, phase, cur_gen) = unpack(session.word().load(Ordering::Acquire));
                    if (phase == PHASE_REQUESTED || phase == PHASE_GRANTED)
                        && self.last_solo_yield != Some((session.id, cur_gen))
                    {
                        Some(cur_gen)
                    } else {
                        None
                    }
                }
                (WorkerMode::CoordinatedGroup, _, _) => None,
            };

            let _waiting = if let Some(turn_gen) = yield_turn {
                let waiting = session.begin_waiting(turn_gen);
                if self.holding_active || self.open_gpu_steps > 0 || self.marked_busy {
                    quiesce();
                    self.clear_gpu_busy();
                    if self.holding_active {
                        session.leave_engine();
                        self.holding_active = false;
                    }
                }
                session.wait_turn_complete(turn_gen);
                if let Some(seq) = coord_seq
                    && let Some(gate) = &self.group_gate
                {
                    gate.finish_yield(session.id, turn_gen, seq);
                } else {
                    self.last_solo_yield = Some((session.id, turn_gen));
                }
                Some(waiting)
            } else {
                None
            };

            self.mark_gpu_busy(&mut quiesce);
            drop(_waiting);
        } else {
            self.mark_gpu_busy(&mut quiesce);
        }
        self.open_gpu_steps += 1;
    }

    /// Called right after `Job::Control { quiesce: true }` synchronizes the device (`self.quiesce()`):
    /// releases `active_workers` and clears `gpu_busy` without altering `open_gpu_steps` so any
    /// parked `Job::Resume` (whose CUDA event already completed during `quiesce()`) still decrements
    /// `open_gpu_steps` cleanly without underflow.
    pub(crate) fn on_quiesce(&mut self) {
        self.clear_gpu_busy();
        if self.holding_active {
            if let Some(session) = &self.session {
                session.leave_engine();
            }
            self.holding_active = false;
        }
    }

    /// Called when a GPU batch completes (`Turn::Complete` / `Err`). When zero GPU batches remain
    /// open on this worker, releases its `active_workers` slot and clears `gpu_busy` so a waiting
    /// or idle-triggered `Sanitizer` acquires the GPU immediately without waiting for another batch.
    pub(crate) fn after_step_completed(&mut self) {
        if self.open_gpu_steps == 0 {
            return;
        }
        self.open_gpu_steps -= 1;
        if self.open_gpu_steps == 0 {
            self.clear_gpu_busy();
            if self.holding_active {
                if let Some(session) = &self.session {
                    session.leave_engine();
                }
                self.holding_active = false;
            }
        }
    }

    /// Explicitly releases any held `active_workers` slot and Dekker claim (used on worker sticky
    /// fault, retirement, or drop).
    pub(crate) fn release(&mut self) {
        self.clear_gpu_busy();
        if self.holding_active {
            if let Some(session) = &self.session {
                session.leave_engine();
            }
            self.holding_active = false;
        }
        self.open_gpu_steps = 0;
    }
}

impl Drop for WorkerTurnstile {
    fn drop(&mut self) {
        self.release();
        self.hub.unregister_worker_slot(self.worker_id);
    }
}

/// Child-process (`Sanitizer`) client handle attached to the inherited `memfd` and optional
/// notification `eventfd`.
pub(crate) struct TurnstileClient {
    shm: MappedShm,
    event_fd: Option<OwnedFd>,
}

/// RAII guard holding exclusive `PHASE_GRANTED` GPU ownership for one natural `Sanitizer` gang
/// step. Releases `PHASE_GRANTED -> PHASE_ENGINE` (`turn_gen += 1`, setting `engine_owed = 1`
/// iff waiting engines from this turn must run their 1:1 step) and wakes all waiting `Engine`
/// workers on drop.
pub(crate) struct TurnGuard<'a> {
    client: &'a TurnstileClient,
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        self.client.release();
    }
}

/// RAII guard for a multi-host member's pre-posted `PHASE_REQUESTED` before `Leader` grants the
/// go-ahead to acquire `PHASE_GRANTED`. Cancels `PHASE_REQUESTED` / `PHASE_GRANTED` back to
/// `PHASE_ENGINE` on drop if aborted before conversion into [`TurnGuard`].
pub(crate) struct PendingRequestGuard<'a> {
    client: &'a TurnstileClient,
    armed: bool,
}

impl<'a> PendingRequestGuard<'a> {
    /// Upgrades this pre-posted request into an exclusive [`TurnGuard`] once `Leader` has
    /// acquired its host turnstile.
    pub(crate) fn acquire(mut self, timeout: Duration) -> Result<TurnGuard<'a>> {
        self.armed = false;
        self.client.acquire(timeout)
    }
}

impl Drop for PendingRequestGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.client.cancel_request();
        }
    }
}

impl TurnstileClient {
    /// Maps an inherited `memfd` descriptor and optional notification `eventfd` passed in
    /// [`super::SanitizerSpec`].
    pub(crate) fn from_inherited(fd: RawFd, event_fd: Option<RawFd>) -> Result<Self> {
        let event_fd = event_fd.filter(|&efd| efd >= 0).map(|efd| {
            // SAFETY: the parent inherited `efd` exclusively for this child process.
            unsafe { OwnedFd::from_raw_fd(efd) }
        });
        Ok(Self {
            shm: MappedShm::from_inherited(fd)?,
            event_fd,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_dup_fds(raw_fd: RawFd, event_fd: Option<RawFd>) -> Result<Self> {
        // SAFETY: `raw_fd` is a valid open `memfd` descriptor in this process.
        let dup = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(std::io::Error::last_os_error()).context("duplicating turnstile memfd");
        }
        let dup_event = match event_fd {
            Some(efd) => {
                // SAFETY: `efd` is a valid open `eventfd` descriptor in this process.
                let d = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
                if d < 0 {
                    // SAFETY: closing `dup` on error avoids leaking the duplicated fd.
                    unsafe { libc::close(dup) };
                    return Err(std::io::Error::last_os_error())
                        .context("duplicating turnstile eventfd");
                }
                Some(d)
            }
            None => None,
        };
        Self::from_inherited(dup, dup_event)
    }

    fn word(&self) -> &AtomicU32 {
        self.shm.word()
    }

    fn notify_host_request(&self) {
        if let Some(efd) = &self.event_fd {
            signal_eventfd(efd.as_raw_fd());
        }
    }

    /// Transitions `PHASE_ENGINE -> PHASE_REQUESTED` without jumping straight to `PHASE_GRANTED`
    /// (used by multi-host `SanitizerMember` in Phase 1 so `Member` signals its host turnstile
    /// BEFORE `Leader` acquires, guaranteeing happens-before arrival of `PHASE_REQUESTED` without
    /// blocking peer live workers on in-flight batches).
    pub(crate) fn post_request(&self) -> Result<PendingRequestGuard<'_>> {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, turn_gen) = unpack(cur);
            match phase {
                PHASE_REVOKED => {
                    return Err(anyhow!(
                        "sanitizer GPU gang turnstile was revoked by parent engine"
                    ));
                }
                PHASE_REQUESTED | PHASE_GRANTED => {
                    return Ok(PendingRequestGuard {
                        client: self,
                        armed: true,
                    });
                }
                PHASE_ENGINE => {
                    let next = pack(active, owed, PHASE_REQUESTED, turn_gen);
                    if word
                        .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        futex_wake_all(word);
                        self.notify_host_request();
                        return Ok(PendingRequestGuard {
                            client: self,
                            armed: true,
                        });
                    }
                }
                _ => return Err(anyhow!("corrupt GPU turnstile phase {phase}")),
            }
        }
    }

    /// Cancels an unacquired `PHASE_REQUESTED` or `PHASE_GRANTED` back to `PHASE_ENGINE`
    /// (advancing `turn_gen` so any live workers parked in `wait_turn_complete` wake immediately).
    fn cancel_request(&self) {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, _, phase, turn_gen) = unpack(cur);
            if phase == PHASE_ENGINE || phase == PHASE_REVOKED {
                return;
            }
            let prev_waiting = self.shm.waiting(parity(turn_gen)).load(Ordering::Acquire) > 0;
            let next_gen = turn_gen.wrapping_add(1) & GEN_MASK;
            let next = pack(active, prev_waiting, PHASE_ENGINE, next_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                futex_wake_all(word);
                return;
            }
        }
    }

    /// Requests and waits (event-driven via cross-process `FUTEX_WAIT`) for exclusive GPU
    /// ownership across all overlapping live `Engine` GPUs for one natural step, bounded by
    /// `timeout` (`sanitizer_config.timeout`).
    ///
    /// - If zero overlapping live `Engine` workers are active (`active_workers == 0`), none are
    ///   owed a 1:1 step (`!engine_owed`), and none from the previous turn are still waking,
    ///   acquires immediately in one lock-free CAS.
    /// - Returns `Err` if the parent revoked the turnstile or `timeout` elapsed.
    pub(crate) fn acquire(&self, timeout: Duration) -> Result<TurnGuard<'_>> {
        let word = self.word();
        let deadline = Instant::now() + timeout;
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, owed, phase, turn_gen) = unpack(cur);
            let prev_slot = parity(turn_gen) ^ 1;
            match phase {
                PHASE_REVOKED => {
                    return Err(anyhow!(
                        "sanitizer GPU gang turnstile was revoked by parent engine"
                    ));
                }
                PHASE_GRANTED => {
                    return Ok(TurnGuard { client: self });
                }
                PHASE_ENGINE => {
                    let prev_waiting = self.shm.waiting(prev_slot).load(Ordering::Acquire) > 0;
                    let can_grant_now = active == 0 && !owed && !prev_waiting;
                    let next_phase = if can_grant_now {
                        PHASE_GRANTED
                    } else {
                        PHASE_REQUESTED
                    };
                    let next = pack(active, owed, next_phase, turn_gen);
                    if word
                        .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        if next_phase == PHASE_GRANTED {
                            return Ok(TurnGuard { client: self });
                        }
                        futex_wake_all(word);
                        self.notify_host_request();
                        // Re-check after publishing `PHASE_REQUESTED` in case the last waking
                        // engine worker cleared `waiting[prev_slot]` right before our CAS.
                        if active == 0
                            && !owed
                            && self.shm.waiting(prev_slot).load(Ordering::Acquire) == 0
                            && word
                                .compare_exchange(
                                    next,
                                    pack(0, false, PHASE_GRANTED, turn_gen),
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                        {
                            return Ok(TurnGuard { client: self });
                        }
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() || !futex_wait(word, next, Some(remaining)) {
                            let (_, _, now_phase, _) = unpack(word.load(Ordering::Acquire));
                            if now_phase != PHASE_GRANTED && Instant::now() >= deadline {
                                return Err(anyhow!(
                                    "timed out after {}ms waiting for GPU gang window",
                                    timeout.as_millis()
                                ));
                            }
                        }
                    }
                }
                PHASE_REQUESTED => {
                    if active == 0
                        && !owed
                        && self.shm.waiting(prev_slot).load(Ordering::Acquire) == 0
                    {
                        let granted = pack(0, false, PHASE_GRANTED, turn_gen);
                        if word
                            .compare_exchange_weak(
                                cur,
                                granted,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            return Ok(TurnGuard { client: self });
                        }
                        continue;
                    }
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() || !futex_wait(word, cur, Some(remaining)) {
                        let (_, _, now_phase, _) = unpack(word.load(Ordering::Acquire));
                        if now_phase != PHASE_GRANTED && Instant::now() >= deadline {
                            return Err(anyhow!(
                                "timed out after {}ms waiting for GPU gang window",
                                timeout.as_millis()
                            ));
                        }
                    }
                }
                _ => return Err(anyhow!("corrupt GPU turnstile phase {phase}")),
            }
        }
    }

    fn release(&self) {
        let word = self.word();
        loop {
            let cur = word.load(Ordering::Acquire);
            let (active, _, phase, turn_gen) = unpack(cur);
            if phase != PHASE_GRANTED {
                return;
            }
            let engines_waiting = self.shm.waiting(parity(turn_gen)).load(Ordering::Acquire) > 0;
            let next_gen = turn_gen.wrapping_add(1) & GEN_MASK;
            let next = pack(active, engines_waiting, PHASE_ENGINE, next_gen);
            if word
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                futex_wake_all(word);
                return;
            }
        }
    }
}

/// Abortable all-rank gang barrier used inside `Sanitizer` so rank 0 acquires a cross-process
/// [`TurnstileClient`] window (and coordinates across hosts via [`Peers`] when multi-host) once
/// all local sanitizer ranks are ready, every rank launches and synchronizes its step in lockstep,
/// and rank 0 releases the window once every rank finishes.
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

    /// Acquires the local turnstile (and runs ordered two-phase cross-host agreement via `Peers`
    /// when spanning multiple hosts so no host enters cross-host NCCL while another host failed
    /// or revoked its turnstile).
    fn acquire_window(&self) -> Result<Option<TurnGuard<'a>>> {
        match self.peers {
            Some(peers) if peers.spans_hosts() => {
                peers.coordinate_turnstile_step(self.client, self.timeout)
            }
            _ => self.client.map(|c| c.acquire(self.timeout)).transpose(),
        }
    }

    /// Executes one natural GPU step `work` across all local ranks inside one exclusive
    /// cross-process gang window (and coordinated across hosts when multi-host).
    pub(crate) fn run_step<T>(
        &self,
        rank_index: usize,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let spans_hosts = self.peers.is_some_and(Peers::spans_hosts);
        if self.client.is_none() && !spans_hosts {
            return work();
        }

        // 1. All local ranks meet before requesting the gang window.
        self.wait_phase()?;

        // 2. Rank 0 acquires the host turnstile (and coordinates across hosts via `Peers`).
        let _guard = if rank_index == 0 {
            match self.acquire_window() {
                Ok(guard) => guard,
                Err(error) => {
                    self.abort(format!("{error:#}"));
                    return Err(error);
                }
            }
        } else {
            None
        };

        // 3. Release all local ranks into the exclusive GPU step simultaneously.
        if let Err(error) = self.wait_phase() {
            drop(_guard);
            return Err(error);
        }

        // 4. Execute the GPU step (`run_shadow_eager` / `run_shadow_diagnostic` synchronizes the
        //    rank's stream before returning).
        let outcome = work();

        // 5. Meet after every rank's stream has synchronized before rank 0 releases `_guard`.
        if let Err(error) = &outcome {
            self.abort(format!("{error:#}"));
            drop(_guard);
            return outcome;
        }
        let post = self.wait_phase();
        drop(_guard);
        post?;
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
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::thread;

    use super::*;

    fn uuid(tag: u8) -> [u8; 16] {
        [tag; 16]
    }

    #[test]
    fn overlapping_gpu_turnstile_enforces_strict_mutual_exclusion_and_1_to_1_fairness() {
        let hub = Arc::new(TurnstileHub::default());
        let gpus = BTreeSet::from([uuid(0), uuid(1), uuid(2), uuid(3)]);
        let registered = hub
            .register_session(gpus, Duration::from_secs(5))
            .expect("register session");
        let client = Arc::new(
            TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
                .expect("dup fds"),
        );

        let engine_in_gpu = Arc::new(AtomicUsize::new(0));
        let sanitizer_in_gpu = Arc::new(AtomicUsize::new(0));
        let overlap_violations = Arc::new(AtomicUsize::new(0));
        let sanitizer_steps_done = Arc::new(AtomicUsize::new(0));
        let engine_steps_done = Arc::new(AtomicUsize::new(0));
        let start_barrier = Arc::new(Barrier::new(5));
        let step_barrier = Arc::new(Barrier::new(4));

        let engine_steps = 12_u64;
        let sanitizer_steps = 6_usize;

        let mut engine_threads = Vec::new();
        for rank in 0..4_u8 {
            let hub = Arc::clone(&hub);
            let engine_in_gpu = Arc::clone(&engine_in_gpu);
            let sanitizer_in_gpu = Arc::clone(&sanitizer_in_gpu);
            let overlap_violations = Arc::clone(&overlap_violations);
            let engine_steps_done = Arc::clone(&engine_steps_done);
            let start_barrier = Arc::clone(&start_barrier);
            let step_barrier = Arc::clone(&step_barrier);
            engine_threads.push(thread::spawn(move || {
                let mut turnstile = WorkerTurnstile::new(
                    hub,
                    uuid(rank),
                    GroupKey {
                        engine: 1,
                        group: 0,
                    },
                    WorkerMode::LocalGroup,
                );
                start_barrier.wait();
                for seq in 1..=engine_steps {
                    turnstile.before_execute(StepKind::Collective(seq), || {});
                    let prev = engine_in_gpu.fetch_add(1, Ordering::SeqCst);
                    if sanitizer_in_gpu.load(Ordering::SeqCst) > 0 {
                        overlap_violations.fetch_add(1, Ordering::SeqCst);
                    }
                    // Simulate lockstep 4-rank collective step.
                    step_barrier.wait();
                    if sanitizer_in_gpu.load(Ordering::SeqCst) > 0 {
                        overlap_violations.fetch_add(1, Ordering::SeqCst);
                    }
                    let _ = prev;
                    engine_in_gpu.fetch_sub(1, Ordering::SeqCst);
                    turnstile.after_step_completed();
                    if rank == 0 {
                        engine_steps_done.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }));
        }

        let san_client = Arc::clone(&client);
        let san_engine_in = Arc::clone(&engine_in_gpu);
        let san_in = Arc::clone(&sanitizer_in_gpu);
        let san_violations = Arc::clone(&overlap_violations);
        let san_done = Arc::clone(&sanitizer_steps_done);
        let san_start = Arc::clone(&start_barrier);
        let san_thread = thread::spawn(move || {
            let gang = RankGang::new(4, Some(san_client.as_ref()), None, Duration::from_secs(5));
            san_start.wait();
            for _ in 0..sanitizer_steps {
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for rank in 0..4 {
                        let gang = &gang;
                        let san_engine_in = &san_engine_in;
                        let san_in = &san_in;
                        let san_violations = &san_violations;
                        handles.push(scope.spawn(move || {
                            gang.run_step(rank, || {
                                san_in.fetch_add(1, Ordering::SeqCst);
                                if san_engine_in.load(Ordering::SeqCst) > 0 {
                                    san_violations.fetch_add(1, Ordering::SeqCst);
                                }
                                san_in.fetch_sub(1, Ordering::SeqCst);
                                Ok(())
                            })
                        }));
                    }
                    for h in handles {
                        h.join().expect("rank join").expect("gang step");
                    }
                });
                san_done.fetch_add(1, Ordering::SeqCst);
            }
        });

        for t in engine_threads {
            t.join().expect("engine thread join");
        }
        san_thread.join().expect("sanitizer thread join");

        assert_eq!(
            overlap_violations.load(Ordering::SeqCst),
            0,
            "overlapping Engine and Sanitizer GPUs must NEVER execute concurrently"
        );
        assert_eq!(
            engine_steps_done.load(Ordering::SeqCst),
            engine_steps as usize
        );
        assert_eq!(sanitizer_steps_done.load(Ordering::SeqCst), sanitizer_steps);
        drop(registered);
    }

    #[test]
    fn disjoint_gpus_pass_through_without_blocking() {
        let hub = Arc::new(TurnstileHub::default());
        let registered = hub
            .register_session(BTreeSet::from([uuid(4), uuid(5)]), Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");

        // Live worker runs on disjoint GPU `uuid(0)` and holds an open GPU step indefinitely.
        let mut live = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(0),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );
        live.before_execute(StepKind::Collective(1), || {});

        // Sanitizer on GPUs 4,5 acquires immediately with zero blocking.
        let guard = client
            .acquire(Duration::from_millis(200))
            .expect("disjoint sanitizer must acquire immediately");
        drop(guard);

        live.after_step_completed();
        drop(registered);
    }

    #[test]
    fn hung_sanitizer_is_unilaterally_revoked_on_timeout_and_triggers_kill_callback() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(7);
        let registered = hub
            .register_session(BTreeSet::from([dev]), Duration::from_millis(40))
            .expect("register session");
        let killed = Arc::new((Mutex::new(false), Condvar::new()));
        let killed_bg = Arc::clone(&killed);
        registered.set_timeout_callback(move || {
            let (lock_m, cv) = &*killed_bg;
            *lock(lock_m) = true;
            cv.notify_all();
        });

        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");

        // Sanitizer acquires the GPU gang window and hangs without releasing `_held_guard`.
        let _held_guard = client
            .acquire(Duration::from_secs(5))
            .expect("initial acquire");

        let mut live = WorkerTurnstile::new(
            Arc::clone(&hub),
            dev,
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );
        let began = Instant::now();
        // Live worker must unilaterally revoke after the 40ms timeout and resume serving.
        live.before_execute(StepKind::Collective(1), || {});
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "live worker must not hang beyond explicit sanitizer timeout"
        );
        live.after_step_completed();

        // Subsequent sanitizer acquire must fail because the session was revoked.
        drop(_held_guard);
        assert!(
            client.acquire(Duration::from_millis(50)).is_err(),
            "revoked turnstile must refuse future acquires"
        );

        // Supervisor kill callback must have fired off-thread.
        let (lock_m, cv) = &*killed;
        let (fired, _) = cv
            .wait_timeout_while(lock(lock_m), Duration::from_secs(2), |v| !*v)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(*fired, "timeout revocation must fire supervisor kill hook");
    }

    #[test]
    fn pipelined_engine_steps_yield_at_coordinated_boundary_with_1_to_1_fairness() {
        let hub = Arc::new(TurnstileHub::default());
        let gpus = BTreeSet::from([uuid(0), uuid(1)]);
        let registered = hub
            .register_session(gpus, Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");

        let mut r0 = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(0),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );
        let mut r1 = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(1),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );

        // Step 1 starts asynchronously on both ranks (`open_gpu_steps == 1`, `queue_depth = 2`).
        r0.before_execute(StepKind::Collective(1), || {});
        r1.before_execute(StepKind::Collective(1), || {});
        // Rank 0 also starts step 2 BEFORE Sanitizer requests (`max_started_seq == 2`).
        r0.before_execute(StepKind::Collective(2), || {});

        let granted = Arc::new((Mutex::new(false), Condvar::new()));
        let granted_bg = Arc::clone(&granted);
        let release_san = Arc::new((Mutex::new(false), Condvar::new()));
        let release_bg = Arc::clone(&release_san);
        let san_thread = thread::spawn(move || {
            let guard = client
                .acquire(Duration::from_secs(5))
                .expect("sanitizer acquire");
            {
                let (m, cv) = &*granted_bg;
                *lock(m) = true;
                cv.notify_all();
            }
            {
                let (m, cv) = &*release_bg;
                drop(
                    cv.wait_while(lock(m), |go| !*go)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
            drop(guard);
        });

        // Wait event-driven until Sanitizer has flipped `phase` to `PHASE_REQUESTED`.
        loop {
            let observed = registered.session.word().load(Ordering::Acquire);
            if unpack(observed).2 == PHASE_REQUESTED {
                break;
            }
            futex_wait(
                registered.session.word(),
                observed,
                Some(Duration::from_secs(5)),
            );
        }

        // Rank 1 arrives at step 2 AFTER `PHASE_REQUESTED` — because Rank 0 already started
        // step 2 (`max_started_seq == 2`), Rank 1 MUST proceed into step 2 (not split step 2!)
        // and plan the yield for step 3!
        let mut r1_quiesced_on_step2 = false;
        r1.before_execute(StepKind::Collective(2), || {
            r1_quiesced_on_step2 = true;
        });
        assert!(
            !r1_quiesced_on_step2,
            "Rank 1 must NOT yield before step 2 when Rank 0 already started step 2"
        );

        // Step 1 finishes on both ranks (step 2 still open -> `open_gpu_steps == 1`).
        r0.after_step_completed();
        r1.after_step_completed();

        // Now step 3 arrives on both ranks: both must quiesce step 2 and yield together for
        // Sanitizer!
        let quiesced_count = Arc::new(AtomicUsize::new(0));
        let q0 = Arc::clone(&quiesced_count);
        let q1 = Arc::clone(&quiesced_count);
        let t0 = thread::spawn(move || {
            r0.before_execute(StepKind::Collective(3), || {
                q0.fetch_add(1, Ordering::SeqCst);
            });
            r0.after_step_completed();
            r0.after_step_completed();
        });
        let t1 = thread::spawn(move || {
            r1.before_execute(StepKind::Collective(3), || {
                q1.fetch_add(1, Ordering::SeqCst);
            });
            r1.after_step_completed();
            r1.after_step_completed();
        });

        {
            let (m, cv) = &*granted;
            let (ok, _) = cv
                .wait_timeout_while(lock(m), Duration::from_secs(5), |g| !*g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(
                *ok,
                "sanitizer must be granted once both ranks quiesce at step 3"
            );
        }
        assert_eq!(quiesced_count.load(Ordering::SeqCst), 2);

        {
            let (m, cv) = &*release_san;
            *lock(m) = true;
            cv.notify_all();
        }
        san_thread.join().expect("sanitizer join");
        t0.join().expect("r0 join");
        t1.join().expect("r1 join");
    }

    #[test]
    fn rank_gang_aborts_cleanly_when_one_rank_fails_mid_step() {
        let hub = Arc::new(TurnstileHub::default());
        let registered = hub
            .register_session(BTreeSet::from([uuid(9)]), Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");
        let gang = RankGang::new(2, Some(&client), None, Duration::from_secs(5));

        std::thread::scope(|scope| {
            let r0 = scope.spawn(|| gang.run_step(0, || Ok::<(), anyhow::Error>(())));
            let r1 = scope.spawn(|| gang.run_step(1, || Err::<(), _>(anyhow!("rank 1 fault"))));
            assert!(r0.join().expect("r0 join").is_err());
            assert!(r1.join().expect("r1 join").is_err());
        });

        let (_, _, phase, _) = unpack(registered.session.word().load(Ordering::Acquire));
        assert_eq!(phase, PHASE_ENGINE);
    }

    #[test]
    fn solo_non_collective_worker_yields_1_to_1_without_starving_sanitizer() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(11);
        let registered = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");
        let mut worker = WorkerTurnstile::new(
            Arc::clone(&hub),
            dev,
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );

        worker.before_execute(StepKind::Solo, || {});

        let granted = Arc::new((Mutex::new(false), Condvar::new()));
        let granted_bg = Arc::clone(&granted);
        let release_san = Arc::new((Mutex::new(false), Condvar::new()));
        let release_bg = Arc::clone(&release_san);
        let san_thread = thread::spawn(move || {
            let guard = client
                .acquire(Duration::from_secs(5))
                .expect("sanitizer acquire");
            {
                let (m, cv) = &*granted_bg;
                *lock(m) = true;
                cv.notify_all();
            }
            {
                let (m, cv) = &*release_bg;
                drop(
                    cv.wait_while(lock(m), |go| !*go)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
            drop(guard);
        });

        loop {
            let observed = registered.session.word().load(Ordering::Acquire);
            if unpack(observed).2 == PHASE_REQUESTED {
                break;
            }
            futex_wait(
                registered.session.word(),
                observed,
                Some(Duration::from_secs(5)),
            );
        }

        let quiesced = Arc::new(AtomicUsize::new(0));
        let q = Arc::clone(&quiesced);
        let worker_thread = thread::spawn(move || {
            worker.before_execute(StepKind::Solo, || {
                q.fetch_add(1, Ordering::SeqCst);
            });
            worker.after_step_completed();
            worker.after_step_completed();
        });

        {
            let (m, cv) = &*granted;
            let (ok, _) = cv
                .wait_timeout_while(lock(m), Duration::from_secs(5), |g| !*g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(*ok, "sanitizer must acquire GPU from pipelined solo worker");
        }
        assert_eq!(quiesced.load(Ordering::SeqCst), 1);

        {
            let (m, cv) = &*release_san;
            *lock(m) = true;
            cv.notify_all();
        }
        san_thread.join().expect("sanitizer join");
        worker_thread.join().expect("worker join");
    }

    /// Regression test for Defect 1 (`EP4` / Expert Union 3-way deadlock):
    /// 4 independent DP groups (`group = 0..4`) share one Expert Union (`WorkerMode::LocalUnion`).
    /// Group 0 enters round 1 (`active_workers = 1`), then `Sanitizer` posts `PHASE_REQUESTED`
    /// while Groups 1..3 receive a mix of `ExpertJoin { asked_round: 1 }` and their own real
    /// batches. None of Groups 1..3 may yield before round 1 completes (eliminating the 3-way
    /// deadlock), and once round 1 finishes all 4 groups yield cleanly before round 2 so
    /// `Sanitizer` runs exclusively.
    #[test]
    fn ep4_expert_union_never_deadlocks_when_sanitizer_requests_mid_round_with_expert_join() {
        let hub = Arc::new(TurnstileHub::default());
        let gpus = BTreeSet::from([uuid(0), uuid(1), uuid(2), uuid(3)]);
        let registered = hub
            .register_session(gpus, Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");

        let mut g: Vec<WorkerTurnstile> = (0..4_u32)
            .map(|group| {
                WorkerTurnstile::new(
                    Arc::clone(&hub),
                    uuid(group as u8),
                    GroupKey { engine: 1, group },
                    WorkerMode::LocalUnion,
                )
            })
            .collect();

        // Group 0 starts round 1 (with its own group-local sequence `10`) before `PHASE_REQUESTED`.
        g[0].before_execute(StepKind::Collective(10), || {});

        let granted = Arc::new((Mutex::new(false), Condvar::new()));
        let granted_bg = Arc::clone(&granted);
        let release_san = Arc::new((Mutex::new(false), Condvar::new()));
        let release_bg = Arc::clone(&release_san);
        let san_thread = thread::spawn(move || {
            let guard = client
                .acquire(Duration::from_secs(5))
                .expect("sanitizer acquire after EP4 round 1");
            {
                let (m, cv) = &*granted_bg;
                *lock(m) = true;
                cv.notify_all();
            }
            {
                let (m, cv) = &*release_bg;
                drop(
                    cv.wait_while(lock(m), |go| !*go)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
            drop(guard);
        });

        // Wait event-driven until Sanitizer flips `PHASE_REQUESTED`.
        loop {
            let observed = registered.session.word().load(Ordering::Acquire);
            if unpack(observed).2 == PHASE_REQUESTED {
                break;
            }
            futex_wait(
                registered.session.word(),
                observed,
                Some(Duration::from_secs(5)),
            );
        }

        // Group 1 receives its own real batch (with distinct group-local seq `77`), while Groups 2
        // and 3 receive `ExpertJoin { asked_round: 1 }` dispatched by Group 0's `union.enter()`.
        // ALL THREE MUST enter round 1 immediately without yielding (zero 3-way deadlock)!
        g[1].before_execute(StepKind::Collective(77), || {});
        g[2].before_execute(StepKind::ExpertJoin { asked_round: 1 }, || {});
        g[3].before_execute(StepKind::ExpertJoin { asked_round: 1 }, || {});

        // Stale duplicate `ExpertJoin { asked_round: 1 }` on Group 1 (which already joined round 1)
        // must also complete without blocking or advancing `union_round`.
        g[1].before_execute(StepKind::ExpertJoin { asked_round: 1 }, || {});
        g[1].after_step_completed();

        // All 4 groups finish round 1 -> `active_workers` drops `4 -> 0` -> `PHASE_GRANTED`!
        for worker in &mut g {
            worker.after_step_completed();
        }

        {
            let (m, cv) = &*granted;
            let (ok, _) = cv
                .wait_timeout_while(lock(m), Duration::from_secs(5), |v| !*v)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(*ok, "sanitizer must acquire GPU once EP4 round 1 completes");
        }

        // Release Sanitizer and verify all 4 groups proceed cleanly into round 2.
        {
            let (m, cv) = &*release_san;
            *lock(m) = true;
            cv.notify_all();
        }
        san_thread.join().expect("sanitizer join");

        for (idx, worker) in g.iter_mut().enumerate() {
            worker.before_execute(StepKind::Collective(100 + idx as u64), || {});
            worker.after_step_completed();
        }
    }

    /// RAII guard that notifies a `(Mutex<bool>, Condvar)` pair on drop so assertion panics in
    /// scoped-thread tests never hang `std::thread::scope`.
    struct NotifyOnDrop(Arc<(Mutex<bool>, Condvar)>);

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            let (m, cv) = &*self.0;
            *lock(m) = true;
            cv.notify_all();
        }
    }

    /// Regression test for Defect 1 & 3a (cold session attach split-step + pre-existing GPU work):
    /// Rank 0 enters collective step `N = 5` BEFORE `register_session` publishes `sessions_epoch`;
    /// Sanitizer registers and enters `PHASE_REQUESTED`; Rank 1 enters step `5` AFTER
    /// `register_session`. Even when Rank 1 reaches step `6` and quiesces BEFORE Rank 0 enters
    /// step `6`, Rank 0's pre-existing Step 5 Dekker claim keeps `active_workers == 1` so
    /// Sanitizer CANNOT receive `PHASE_GRANTED` until Rank 0 ALSO quiesces Step 5!
    #[test]
    fn cold_session_attach_never_splits_in_progress_collective_step() {
        for _ in 0..20 {
            let hub = Arc::new(TurnstileHub::default());
            let mut r0 = WorkerTurnstile::new(
                Arc::clone(&hub),
                uuid(20),
                GroupKey {
                    engine: 1,
                    group: 0,
                },
                WorkerMode::LocalGroup,
            );
            let mut r1 = WorkerTurnstile::new(
                Arc::clone(&hub),
                uuid(21),
                GroupKey {
                    engine: 1,
                    group: 0,
                },
                WorkerMode::LocalGroup,
            );

            // Rank 0 enters step 5 BEFORE any sanitizer session exists (`seen_epoch == 0`).
            r0.before_execute(StepKind::Collective(5), || {});

            // Now Sanitizer registers on GPUs 20, 21: Rank 0's pre-existing GPU work is reserved
            // immediately (`active_workers == 1`), and `post_request` sets `PHASE_REQUESTED`.
            let registered = hub
                .register_session(BTreeSet::from([uuid(20), uuid(21)]), Duration::from_secs(5))
                .expect("register session");
            assert_eq!(
                unpack(registered.session.word().load(Ordering::Acquire)).0,
                1,
                "register_session must reserve active_workers=1 for pre-existing busy Rank 0"
            );
            let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
                .expect("dup fds");
            let pending = client.post_request().expect("post_request");

            // Rank 1 arrives at step 5 AFTER `register_session` and `PHASE_REQUESTED`.
            // Must NOT yield on attach step 5 (plans yield at step 6 instead).
            let mut r1_quiesced_step5 = false;
            r1.before_execute(StepKind::Collective(5), || {
                r1_quiesced_step5 = true;
            });
            assert!(
                !r1_quiesced_step5,
                "cold-attaching Rank 1 must not split in-progress collective step 5"
            );
            assert_eq!(
                unpack(registered.session.word().load(Ordering::Acquire)).0,
                2,
                "active_workers must cover both Rank 0 (reserved) and Rank 1 (attached)"
            );

            let granted = Arc::new((Mutex::new(false), Condvar::new()));
            let release_san = Arc::new((Mutex::new(false), Condvar::new()));
            let r1_quiesced = Arc::new((Mutex::new(false), Condvar::new()));
            let r0_quiesced_flag = Arc::new(AtomicBool::new(false));
            let r1_quiesced_flag = Arc::new(AtomicBool::new(false));

            std::thread::scope(|scope| {
                let _unblock_san = NotifyOnDrop(Arc::clone(&release_san));
                let _unblock_r0 = NotifyOnDrop(Arc::clone(&r1_quiesced));

                let granted_bg = Arc::clone(&granted);
                let release_bg = Arc::clone(&release_san);
                let san_thread = scope.spawn(move || {
                    let guard = pending
                        .acquire(Duration::from_secs(5))
                        .expect("sanitizer acquire at step 6");
                    {
                        let (m, cv) = &*granted_bg;
                        *lock(m) = true;
                        cv.notify_all();
                    }
                    {
                        let (m, cv) = &*release_bg;
                        drop(
                            cv.wait_while(lock(m), |go| !*go)
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                        );
                    }
                    drop(guard);
                });

                // Force the exact worst-case interleaving: Rank 1 enters step 6, quiesces GPU 1,
                // and calls `leave_engine()` BEFORE Rank 0 is even released to enter step 6!
                let r1_done = Arc::clone(&r1_quiesced);
                let r1_flag = Arc::clone(&r1_quiesced_flag);
                let t1 = scope.spawn(move || {
                    r1.before_execute(StepKind::Collective(6), || {
                        r1_flag.store(true, Ordering::SeqCst);
                        let (m, cv) = &*r1_done;
                        *lock(m) = true;
                        cv.notify_all();
                    });
                    r1.after_step_completed();
                    r1.after_step_completed();
                });

                // Wait until Rank 1 has quiesced GPU 1; Sanitizer MUST STILL NOT be granted!
                {
                    let (m, cv) = &*r1_quiesced;
                    let (ok, _) = cv
                        .wait_timeout_while(lock(m), Duration::from_secs(5), |v| !*v)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    assert!(*ok, "Rank 1 must quiesce at step 6");
                }
                assert!(
                    !*lock(&granted.0),
                    "sanitizer must NOT be granted while Rank 0 has not quiesced step 5"
                );

                // Now let Rank 0 enter step 6: `refresh_slow` quiesces GPU 0 and transfers its
                // reserved slot, then step 6 yield drops `active_workers: 1 -> 0` -> GRANT!
                let r0_flag = Arc::clone(&r0_quiesced_flag);
                let t0 = scope.spawn(move || {
                    r0.before_execute(StepKind::Collective(6), || {
                        r0_flag.store(true, Ordering::SeqCst);
                    });
                    r0.after_step_completed();
                    r0.after_step_completed();
                });

                {
                    let (m, cv) = &*granted;
                    let (ok, _) = cv
                        .wait_timeout_while(lock(m), Duration::from_secs(5), |v| !*v)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    assert!(
                        *ok,
                        "sanitizer must be granted once BOTH ranks quiesced step 5"
                    );
                }
                assert!(
                    r0_quiesced_flag.load(Ordering::SeqCst)
                        && r1_quiesced_flag.load(Ordering::SeqCst),
                    "both Rank 0 and Rank 1 must quiesce in-flight step 5 before granting sanitizer"
                );

                {
                    let (m, cv) = &*release_san;
                    *lock(m) = true;
                    cv.notify_all();
                }
                san_thread.join().expect("sanitizer join");
                t0.join().expect("r0 join");
                t1.join().expect("r1 join");
            });
        }
    }

    /// Regression test for Defect 1b (all ranks already busy on GPU before `register_session` and
    /// going idle via `after_step_completed` without any subsequent step arriving):
    /// Both `r0` and `r1` launch Step 5 BEFORE `register_session`; `Sanitizer::acquire()` MUST
    /// block until BOTH complete Step 5 via `after_step_completed()`, then immediately grant!
    #[test]
    fn preexisting_in_flight_gpu_workers_block_sanitizer_until_completion() {
        let hub = Arc::new(TurnstileHub::default());
        let mut r0 = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(22),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );
        let mut r1 = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(23),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );

        r0.before_execute(StepKind::Collective(5), || {});
        r1.before_execute(StepKind::Collective(5), || {});

        let registered = hub
            .register_session(BTreeSet::from([uuid(22), uuid(23)]), Duration::from_secs(5))
            .expect("register");
        assert_eq!(
            unpack(registered.session.word().load(Ordering::Acquire)).0,
            2
        );

        let client =
            TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd()).unwrap();
        let granted = Arc::new(AtomicBool::new(false));
        let granted_bg = Arc::clone(&granted);
        let san = thread::spawn(move || {
            let guard = client.acquire(Duration::from_secs(5)).expect("acquire");
            granted_bg.store(true, Ordering::SeqCst);
            drop(guard);
        });

        loop {
            let word = registered.session.word().load(Ordering::Acquire);
            if unpack(word).2 == PHASE_REQUESTED {
                break;
            }
            futex_wait(
                registered.session.word(),
                word,
                Some(Duration::from_secs(5)),
            );
        }

        // Rank 0 completes Step 5 (`active_workers: 2 -> 1`): Sanitizer must stay blocked.
        r0.after_step_completed();
        assert_eq!(
            unpack(registered.session.word().load(Ordering::Acquire)).0,
            1
        );
        assert!(!granted.load(Ordering::SeqCst));

        // Rank 1 completes Step 5 (`active_workers: 1 -> 0`): Sanitizer grants immediately.
        r1.after_step_completed();
        san.join().expect("sanitizer join");
        assert!(granted.load(Ordering::SeqCst));
    }

    /// Regression test for Defect 4 (multimodal / media / solo batches on Expert Union workers):
    /// Non-token batches classified as `StepKind::Solo` must NEVER advance `union_round`, keeping
    /// subsequent `StepKind::ExpertJoin` rounds aligned with `Member::round`.
    #[test]
    fn expert_union_solo_batches_never_advance_union_round() {
        let hub = Arc::new(TurnstileHub::default());
        let mut worker = WorkerTurnstile::new(
            Arc::clone(&hub),
            uuid(24),
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalUnion,
        );

        assert_eq!(worker.union_round(), 0);
        worker.before_execute(StepKind::Collective(1), || {});
        worker.after_step_completed();
        assert_eq!(worker.union_round(), 1);

        // Media / solo steps MUST NOT advance `union_round`.
        worker.before_execute(StepKind::Solo, || {});
        worker.after_step_completed();
        worker.before_execute(StepKind::Solo, || {});
        worker.after_step_completed();
        assert_eq!(
            worker.union_round(),
            1,
            "StepKind::Solo (media/non-token) must not skew union_round"
        );

        // Subsequent live `ExpertJoin` for round 2 is NOT misclassified as stale and advances 1 -> 2.
        worker.before_execute(StepKind::ExpertJoin { asked_round: 2 }, || {});
        worker.after_step_completed();
        assert_eq!(worker.union_round(), 2);
    }

    /// Regression test for Defect 3b (`refresh_slow` `S1 -> S2` switch with `open_gpu_steps > 0`):
    /// When `S1` exits and `S2` registers while a pipelined worker has `open_gpu_steps == 1`,
    /// `refresh_slow` must invoke `quiesce()` to drain GPU work BEFORE releasing `S1` and
    /// attaching `S2`, and `S2` must observe `active_workers == 1` while the new step runs.
    #[test]
    fn session_switch_with_pipelined_steps_quiesces_before_attaching_new_session() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(30);
        let s1 = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register s1");
        let mut worker = WorkerTurnstile::new(
            Arc::clone(&hub),
            dev,
            GroupKey {
                engine: 1,
                group: 0,
            },
            WorkerMode::LocalGroup,
        );

        // Start step 1 under `S1` (`open_gpu_steps == 1`, `holding_active == true`).
        worker.before_execute(StepKind::Collective(1), || {});
        assert_eq!(unpack(s1.session.word().load(Ordering::Acquire)).0, 1);

        // Unregister `S1` and register `S2` while step 1 is still in flight on GPU.
        drop(s1);
        let s2 = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register s2");

        // Step 2 triggers `refresh_slow`: must call `quiesce()` BEFORE attaching `S2` and entering
        // `S2`'s `active_workers`.
        let quiesced = AtomicBool::new(false);
        worker.before_execute(StepKind::Collective(2), || {
            quiesced.store(true, Ordering::SeqCst);
        });
        assert!(
            quiesced.load(Ordering::SeqCst),
            "refresh_slow must quiesce open GPU steps when switching S1 -> S2"
        );
        assert_eq!(
            unpack(s2.session.word().load(Ordering::Acquire)).0,
            1,
            "worker must hold active_workers=1 on S2 immediately after switching"
        );

        worker.after_step_completed();
        assert_eq!(
            unpack(s2.session.word().load(Ordering::Acquire)).0,
            1,
            "active_workers must stay 1 until all open GPU steps complete"
        );
        worker.after_step_completed();
        assert_eq!(unpack(s2.session.word().load(Ordering::Acquire)).0, 0);
    }

    /// Regression test for Defect 4 (`engine_owed` strict 1:1 fairness across two overlapping
    /// live worker groups):
    /// Groups A and B both yield for `Sanitizer` turn `gen = 0`. Once `Sanitizer` releases
    /// (`gen = 1, engine_owed = 1`) and immediately requests `gen = 1`, Group A wakes, runs its
    /// step, and completes (`active: 1 -> 0`) BEFORE Group B finishes waking. Because
    /// `engine_owed == 1`, Group A's `leave_engine()` MUST NOT promote `gen = 1` to
    /// `PHASE_GRANTED` — Group B must still get its promised 1:1 live step before `Sanitizer`
    /// receives `gen = 1`!
    #[test]
    fn two_overlapping_groups_preserve_strict_1_to_1_fairness_with_engine_owed() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(40);
        let registered = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register session");
        let client = TurnstileClient::from_dup_fds(registered.raw_fd(), registered.event_fd())
            .expect("dup fds");

        // Simulate both Group A and Group B yielded for `gen = 0` (`waiting[0] = 2`).
        let guard_gen0 = client.acquire(Duration::from_secs(5)).expect("gen 0");
        let wait_a = registered.session.begin_waiting(0);
        let wait_b = registered.session.begin_waiting(0);

        // Sanitizer releases `gen = 0`: transitions to `(0, owed=true, PHASE_ENGINE, gen=1)`.
        drop(guard_gen0);
        let (active, owed, phase, turn_gen) =
            unpack(registered.session.word().load(Ordering::Acquire));
        assert_eq!((active, owed, phase, turn_gen), (0, true, PHASE_ENGINE, 1));

        // Sanitizer immediately requests `gen = 1` on a background thread — MUST park in
        // `PHASE_REQUESTED` because `engine_owed == true`!
        let gen1_granted = Arc::new(AtomicBool::new(false));
        let gen1_bg = Arc::clone(&gen1_granted);
        let san_thread = thread::spawn(move || {
            let guard_gen1 = client.acquire(Duration::from_secs(5)).expect("gen 1");
            gen1_bg.store(true, Ordering::SeqCst);
            drop(guard_gen1);
        });

        loop {
            let observed = registered.session.word().load(Ordering::Acquire);
            if unpack(observed).2 == PHASE_REQUESTED {
                break;
            }
            futex_wait(
                registered.session.word(),
                observed,
                Some(Duration::from_secs(5)),
            );
        }

        // Group A wakes first, enters active_workers (`0 -> 1`), drops `wait_a` (`waiting[0]: 2 -> 1`),
        // finishes its step (`active: 1 -> 0`), AND even starts yielding for `gen = 1` (`waiting[1]: 0 -> 1`)!
        assert!(registered.session.enter_engine());
        drop(wait_a);
        registered.session.leave_engine();
        let wait_a_gen1 = registered.session.begin_waiting(1);

        // `gen = 1` MUST STILL NOT be promoted to `PHASE_GRANTED` because Group B hasn't entered yet!
        let (active, owed, phase, turn_gen) =
            unpack(registered.session.word().load(Ordering::Acquire));
        assert_eq!(
            (active, owed, phase, turn_gen),
            (0, true, PHASE_REQUESTED, 1),
            "Group A finishing must not steal Group B's owed 1:1 turn"
        );
        assert!(!gen1_granted.load(Ordering::SeqCst));

        // Now Group B wakes up, enters `active_workers` (`0 -> 1`, succeeds immediately even
        // though `phase == PHASE_REQUESTED`!), and drops `wait_b` (`waiting[0]: 1 -> 0`, clearing
        // `engine_owed = false` while `active == 1`).
        assert!(registered.session.enter_engine());
        drop(wait_b);
        let (active, owed, phase, turn_gen) =
            unpack(registered.session.word().load(Ordering::Acquire));
        assert_eq!(
            (active, owed, phase, turn_gen),
            (1, false, PHASE_REQUESTED, 1)
        );
        assert!(!gen1_granted.load(Ordering::SeqCst));

        // Once Group B completes its promised 1:1 step, `leave_engine()` promotes `gen = 1` to
        // `PHASE_GRANTED` and wakes Sanitizer immediately!
        registered.session.leave_engine();
        san_thread.join().expect("sanitizer gen 1 join");
        assert!(gen1_granted.load(Ordering::SeqCst));
        drop(wait_a_gen1);
    }

    /// Regression test for Defect 2a (`CoordinatedGroup` host-independent `yield_step: bool`):
    /// 1. Multi-host workers NEVER autonomously yield on `PHASE_REQUESTED` without `Route`
    ///    scheduling that `seq`.
    /// 2. Diverged per-host `turn_gen` (`Leader turn_gen = 0` vs `Peer turn_gen = 5`) STILL yield
    ///    in lockstep on the exact same `Route`-scheduled `seq = 3` using each host's own local
    ///    `cur_gen` (eliminating cross-host `turn_gen` mismatch deadlocks).
    /// 3. A late-arriving local rank on `seq = 3` after `turn_gen` advances `5 -> 6` never
    ///    double-yields for `cur_gen = 6`.
    #[test]
    fn cross_host_coordinated_workers_yield_in_lockstep_despite_diverged_host_turn_gens() {
        let hub_leader = Arc::new(TurnstileHub::default());
        let hub_peer = Arc::new(TurnstileHub::default());
        let dev_leader = uuid(50);
        let dev_peer = uuid(51);

        let reg_leader = hub_leader
            .register_session(BTreeSet::from([dev_leader]), Duration::from_secs(5))
            .expect("register leader");
        let reg_peer = hub_peer
            .register_member_session(BTreeSet::from([dev_peer]), Duration::from_secs(5))
            .expect("register peer");
        let cli_leader =
            TurnstileClient::from_dup_fds(reg_leader.raw_fd(), reg_leader.event_fd()).unwrap();
        let cli_peer = TurnstileClient::from_dup_fds(reg_peer.raw_fd(), None).unwrap();

        // Advance Peer's local `turn_gen` from `0 -> 5` independently of Leader (`turn_gen = 0`),
        // modeling prior `cancel_request()` / overlapping sanitizer activity on Peer.
        for _ in 0..5 {
            let g = cli_peer
                .acquire(Duration::from_secs(5))
                .expect("bump peer gen");
            drop(g);
        }
        assert_eq!(
            unpack(reg_leader.session.word().load(Ordering::Acquire)).3,
            0
        );
        assert_eq!(unpack(reg_peer.session.word().load(Ordering::Acquire)).3, 5);

        let key_leader = GroupKey {
            engine: 7,
            group: 0,
        };
        let key_peer = GroupKey {
            engine: 8,
            group: 0,
        };
        let mut w_leader = WorkerTurnstile::new(
            Arc::clone(&hub_leader),
            dev_leader,
            key_leader,
            WorkerMode::CoordinatedGroup,
        );
        let mut w_peer0 = WorkerTurnstile::new(
            Arc::clone(&hub_peer),
            dev_peer,
            key_peer,
            WorkerMode::CoordinatedGroup,
        );
        let mut w_peer1 = WorkerTurnstile::new(
            Arc::clone(&hub_peer),
            dev_peer,
            key_peer,
            WorkerMode::CoordinatedGroup,
        );

        // Step 1 starts while `PHASE_ENGINE`.
        w_leader.before_execute(StepKind::Collective(1), || {});
        w_peer0.before_execute(StepKind::Collective(1), || {});
        w_peer1.before_execute(StepKind::Collective(1), || {});

        // Both hosts post `PHASE_REQUESTED` (Leader at `gen = 0`, Peer at `gen = 5`).
        let pending_leader = cli_leader.post_request().expect("post leader gen 0");
        let pending_peer = cli_peer.post_request().expect("post peer gen 5");

        // Unscheduled step 2 MUST NOT yield autonomously on either host.
        let mut unscheduled = false;
        w_leader.before_execute(StepKind::Collective(2), || unscheduled = true);
        w_peer0.before_execute(StepKind::Collective(2), || unscheduled = true);
        w_peer1.before_execute(StepKind::Collective(2), || unscheduled = true);
        assert!(
            !unscheduled,
            "CoordinatedGroup must not yield on unscheduled seq 2"
        );
        w_leader.after_step_completed();
        w_peer0.after_step_completed();
        w_peer1.after_step_completed();

        // `Route` schedules host-independent `yield_step = true` at `seq = 3` on both hosts.
        hub_leader.schedule_coordinated_yield(key_leader, 3);
        hub_peer.schedule_coordinated_yield(key_peer, 3);

        let granted_both = Arc::new((Mutex::new(0usize), Condvar::new()));
        let release_san = Arc::new((Mutex::new(false), Condvar::new()));
        let q_leader = Arc::new(AtomicBool::new(false));
        let q_peer0 = Arc::new(AtomicBool::new(false));
        let q_peer1 = Arc::new(AtomicBool::new(false));

        let (mut w_peer0, mut w_peer1) = std::thread::scope(|scope| {
            let _unblock = NotifyOnDrop(Arc::clone(&release_san));

            let gb_l = Arc::clone(&granted_both);
            let rel_l = Arc::clone(&release_san);
            let san_l = scope.spawn(move || {
                let guard = pending_leader
                    .acquire(Duration::from_secs(5))
                    .expect("leader acquire gen 0");
                {
                    let (m, cv) = &*gb_l;
                    *lock(m) += 1;
                    cv.notify_all();
                }
                {
                    let (m, cv) = &*rel_l;
                    drop(
                        cv.wait_while(lock(m), |go| !*go)
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                }
                drop(guard);
            });

            let gb_p = Arc::clone(&granted_both);
            let rel_p = Arc::clone(&release_san);
            let san_p = scope.spawn(move || {
                let guard = pending_peer
                    .acquire(Duration::from_secs(5))
                    .expect("peer acquire gen 5");
                {
                    let (m, cv) = &*gb_p;
                    *lock(m) += 1;
                    cv.notify_all();
                }
                {
                    let (m, cv) = &*rel_p;
                    drop(
                        cv.wait_while(lock(m), |go| !*go)
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                }
                drop(guard);
            });

            let ql = Arc::clone(&q_leader);
            let tl = scope.spawn(move || {
                w_leader.before_execute(StepKind::Collective(3), || {
                    ql.store(true, Ordering::SeqCst);
                });
                w_leader.after_step_completed();
                w_leader.after_step_completed();
            });
            let qp0 = Arc::clone(&q_peer0);
            let tp0 = scope.spawn(move || {
                w_peer0.before_execute(StepKind::Collective(3), || {
                    qp0.store(true, Ordering::SeqCst);
                });
                w_peer0.after_step_completed();
                w_peer0.after_step_completed();
                w_peer0
            });
            let qp1 = Arc::clone(&q_peer1);
            let tp1 = scope.spawn(move || {
                w_peer1.before_execute(StepKind::Collective(3), || {
                    qp1.store(true, Ordering::SeqCst);
                });
                w_peer1.after_step_completed();
                w_peer1.after_step_completed();
                w_peer1
            });

            {
                let (m, cv) = &*granted_both;
                let (count, _) = cv
                    .wait_timeout_while(lock(m), Duration::from_secs(5), |c| *c < 2)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(
                    *count, 2,
                    "both Leader (gen=0) and Peer (gen=5) must grant at scheduled seq 3"
                );
            }
            assert!(q_leader.load(Ordering::SeqCst));
            assert!(q_peer0.load(Ordering::SeqCst));
            assert!(q_peer1.load(Ordering::SeqCst));

            {
                let (m, cv) = &*release_san;
                *lock(m) = true;
                cv.notify_all();
            }
            san_l.join().expect("san_l");
            san_p.join().expect("san_p");
            tl.join().expect("tl");
            (tp0.join().expect("tp0"), tp1.join().expect("tp1"))
        });

        // After Peer advances `5 -> 6` and immediately posts `gen = 6`, re-entering `seq = 3`
        // (e.g. a late rank) MUST NOT yield again because `last_yield_seq == 3`.
        let _pending_peer6 = cli_peer.post_request().expect("post peer gen 6");
        let mut late_quiesced = false;
        w_peer0.before_execute(StepKind::Collective(3), || late_quiesced = true);
        w_peer1.before_execute(StepKind::Collective(3), || late_quiesced = true);
        assert!(
            !late_quiesced,
            "late rank on already-yielded seq 3 must not double-yield on gen 6"
        );
        w_peer0.after_step_completed();
        w_peer1.after_step_completed();
    }

    /// Regression test for Round-3 Defect 1A (`S2 -> S1` pipelined session fallback):
    /// `S1` registers while worker is idle (zero pre-existing claim on `S1`), then `S2` registers;
    /// pipelined worker starts Step 1 under `S2` (`open_gpu_steps == 1, marked_busy == true`),
    /// `S2` unregisters leaving `S1`, and worker enters Step 2. `refresh_slow` MUST clear
    /// `marked_busy` when no pre-existing claim transferred for `S1`, forcing `mark_gpu_busy()`
    /// to call `S1.enter_engine()` (incrementing `S1.active_workers == 1` and blocking while `S1`
    /// holds `PHASE_GRANTED`).
    #[test]
    fn refresh_slow_s2_to_s1_fallback_enters_s1_and_respects_phase_granted() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(60);
        let key = GroupKey {
            engine: 1,
            group: 0,
        };
        let mut worker = WorkerTurnstile::new(Arc::clone(&hub), dev, key, WorkerMode::LocalGroup);

        // `S1` registers while worker is IDLE (no pre-existing claim on `S1`).
        let s1 = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register s1");
        let cli1 = TurnstileClient::from_dup_fds(s1.raw_fd(), s1.event_fd()).unwrap();
        assert_eq!(unpack(s1.session.word().load(Ordering::Acquire)).0, 0);

        // `S2` registers on the same GPU; worker attaches to `S2` on Step 1 (`open_gpu_steps = 1`).
        let s2 = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register s2");
        worker.before_execute(StepKind::Collective(1), || {});
        assert_eq!(unpack(s2.session.word().load(Ordering::Acquire)).0, 1);
        assert_eq!(unpack(s1.session.word().load(Ordering::Acquire)).0, 0);

        // `S2` unregisters while Step 1 is still open (`marked_busy == true`), falling back to `S1`.
        drop(s2);

        // Sub-case 1: `S1` is in `PHASE_ENGINE` -> Step 2 MUST call `S1.enter_engine()` (`active = 1`).
        let mut quiesced = false;
        worker.before_execute(StepKind::Collective(2), || quiesced = true);
        assert!(quiesced, "refresh_slow must quiesce prior open GPU step");
        assert_eq!(
            unpack(s1.session.word().load(Ordering::Acquire)).0,
            1,
            "worker MUST hold active_workers=1 on S1 after S2 -> S1 fallback"
        );
        worker.after_step_completed();
        worker.after_step_completed();
        assert_eq!(unpack(s1.session.word().load(Ordering::Acquire)).0, 0);

        // Sub-case 2: `S2` registers again, worker launches Step 3 under `S2`, `S2` drops while
        // `S1` IMMEDIATELY acquires `PHASE_GRANTED` -> Step 4 MUST block until `S1` releases!
        let s2_again = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register s2 again");
        worker.before_execute(StepKind::Collective(3), || {});
        drop(s2_again);

        let guard1 = cli1.acquire(Duration::from_secs(5)).expect("s1 acquire");
        let step4_entered = Arc::new(AtomicBool::new(false));
        let entered_bg = Arc::clone(&step4_entered);
        let (started_tx, started_rx) = crossbeam_channel::bounded::<()>(1);
        let t = thread::spawn(move || {
            let _ = started_tx.send(());
            worker.before_execute(StepKind::Collective(4), || {});
            entered_bg.store(true, Ordering::SeqCst);
            worker.after_step_completed();
            worker.after_step_completed();
            worker
        });
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // Wait until worker reaches `refresh_slow` (`S2 -> S1`) and clears `gpu_busy` before
        // blocking in `S1.enter_engine()` (verified cleanly once `guard1` drops).
        assert!(
            !step4_entered.load(Ordering::SeqCst),
            "worker must NOT launch Step 4 while S1 holds PHASE_GRANTED"
        );
        drop(guard1);
        let mut worker = t.join().expect("worker join");
        assert!(step4_entered.load(Ordering::SeqCst));
        worker.release();
    }

    /// Regression test for Round-3 Defect 1B (concurrent `register_session` vs pipelined
    /// `refresh_slow` race):
    /// When a worker has `open_gpu_steps == 1, marked_busy == true, session == None` and
    /// `register_session(S1)` publishes `sessions_epoch` concurrently with `before_execute(2)`
    /// entering `refresh_slow` BEFORE `register_session` locks `slot.claims`, `refresh_slow`
    /// clears `marked_busy` so `mark_gpu_busy()` calls `S1.enter_engine()`, guaranteeing
    /// `S1.active_workers == 1` (never `0`) after Step 2 launches across 50 concurrent rounds.
    #[test]
    fn refresh_slow_concurrent_register_session_never_leaves_active_workers_zero() {
        for _ in 0..50 {
            let hub = Arc::new(TurnstileHub::default());
            let dev = uuid(61);
            let key = GroupKey {
                engine: 1,
                group: 0,
            };
            let mut worker =
                WorkerTurnstile::new(Arc::clone(&hub), dev, key, WorkerMode::LocalGroup);
            worker.before_execute(StepKind::Collective(1), || {});

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b_reg = Arc::clone(&barrier);
            let hub_reg = Arc::clone(&hub);

            let (registered, mut worker) = std::thread::scope(|scope| {
                let reg_thread = scope.spawn(move || {
                    b_reg.wait();
                    hub_reg
                        .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
                        .expect("register s1")
                });
                let worker_thread = scope.spawn(move || {
                    barrier.wait();
                    worker.before_execute(StepKind::Collective(2), || {});
                    worker
                });
                (
                    reg_thread.join().expect("reg join"),
                    worker_thread.join().expect("worker join"),
                )
            });

            // Regardless of which side won `slot.claims`, `S1` MUST observe `active_workers == 1`
            // while Step 1/2 remain open!
            assert_eq!(
                unpack(registered.session.word().load(Ordering::Acquire)).0,
                1,
                "active_workers must be 1 while pipelined worker holds open GPU steps"
            );
            worker.after_step_completed();
            worker.after_step_completed();
            assert_eq!(
                unpack(registered.session.word().load(Ordering::Acquire)).0,
                0,
                "active_workers must return to 0 once all open GPU steps complete"
            );
        }
    }

    /// Regression test for Round-3 Defect 2A (`PHASE_ENGINE -> PHASE_REQUESTED` split on a
    /// `Route`-scheduled `CoordinatedGroup` step):
    /// Rank 4 enters scheduled `seq = 2` while Peer's session is still in `PHASE_ENGINE` (enters
    /// NCCL and sets `max_started_seq = 2`). Microseconds later Peer transitions to
    /// `PHASE_REQUESTED`; Rank 5 arriving at `seq = 2` MUST NOT yield (`seq > max_started_seq`
    /// is false) so `seq = 2` never splits into a 300s 3-way deadlock!
    #[test]
    fn coordinated_group_never_splits_step_on_mid_dispatch_phase_transition() {
        let hub = Arc::new(TurnstileHub::default());
        let dev4 = uuid(62);
        let dev5 = uuid(63);
        let key = GroupKey {
            engine: 9,
            group: 0,
        };
        let reg = hub
            .register_session(BTreeSet::from([dev4, dev5]), Duration::from_secs(5))
            .expect("register");
        let cli = TurnstileClient::from_dup_fds(reg.raw_fd(), reg.event_fd()).unwrap();

        let mut r4 =
            WorkerTurnstile::new(Arc::clone(&hub), dev4, key, WorkerMode::CoordinatedGroup);
        let mut r5 =
            WorkerTurnstile::new(Arc::clone(&hub), dev5, key, WorkerMode::CoordinatedGroup);

        // `Route` marked `yield_step = true` on `seq = 2`, while Peer's session is `PHASE_ENGINE`.
        hub.schedule_coordinated_yield(key, 2);

        let mut r4_quiesced = false;
        r4.before_execute(StepKind::Collective(2), || r4_quiesced = true);
        assert!(!r4_quiesced);

        // Peer's session now posts `PHASE_REQUESTED` BEFORE Rank 5 enters `seq = 2`!
        let _pending = cli.post_request().expect("post request");

        let mut r5_quiesced = false;
        r5.before_execute(StepKind::Collective(2), || r5_quiesced = true);
        assert!(
            !r5_quiesced,
            "Rank 5 must NOT yield on seq 2 after Rank 4 already started seq 2"
        );
        r4.after_step_completed();
        r5.after_step_completed();
    }

    /// Regression test for Round-3 Defect 2B (`seq` scheduled BEFORE `session` registered):
    /// `Route` schedules `yield_step = true` on `seq = 2` when Peer has NO session yet
    /// (`sched_epoch == 0`); Rank 4 enters `seq = 2` with `session == None`; then `S1` registers
    /// on Peer (`registered_epoch == 1`, reserving Rank 4) and posts `PHASE_REQUESTED`. Rank 5
    /// attaching to `S1` MUST NOT yield on `seq = 2` (`sched_epoch < registered_epoch`), and both
    /// ranks yield cleanly in lockstep on the next `Route`-scheduled `seq = 3` (`sched_epoch >= 1`).
    #[test]
    fn coordinated_group_never_splits_step_scheduled_before_session_registered() {
        let hub = Arc::new(TurnstileHub::default());
        let dev4 = uuid(64);
        let dev5 = uuid(65);
        let key = GroupKey {
            engine: 10,
            group: 0,
        };
        let mut r4 =
            WorkerTurnstile::new(Arc::clone(&hub), dev4, key, WorkerMode::CoordinatedGroup);
        let mut r5 =
            WorkerTurnstile::new(Arc::clone(&hub), dev5, key, WorkerMode::CoordinatedGroup);

        // `Route` schedules `seq = 2` BEFORE any session exists on Peer (`sched_epoch == 0`).
        hub.schedule_coordinated_yield(key, 2);
        // Rank 4 enters `seq = 2` with `session == None` (enters NCCL).
        r4.before_execute(StepKind::Collective(2), || {});

        // Now `S1` registers (`registered_epoch == 1`, reserving Rank 4) and posts `PHASE_REQUESTED`.
        let reg = hub
            .register_session(BTreeSet::from([dev4, dev5]), Duration::from_secs(5))
            .expect("register");
        let cli = TurnstileClient::from_dup_fds(reg.raw_fd(), reg.event_fd()).unwrap();
        let pending = cli.post_request().expect("post request");

        // Rank 5 attaches to `S1` and enters `seq = 2`: MUST NOT split `seq = 2`!
        let mut r5_quiesced_seq2 = false;
        r5.before_execute(StepKind::Collective(2), || r5_quiesced_seq2 = true);
        assert!(
            !r5_quiesced_seq2,
            "Rank 5 must NOT yield on seq 2 scheduled before session registered"
        );

        // Now `Route` schedules `seq = 3` AFTER `S1` registered (`sched_epoch == 1 >= 1`).
        hub.schedule_coordinated_yield(key, 3);
        let granted = Arc::new((Mutex::new(false), Condvar::new()));
        let release_san = Arc::new((Mutex::new(false), Condvar::new()));
        let r4_q3 = Arc::new(AtomicBool::new(false));
        let r5_q3 = Arc::new(AtomicBool::new(false));

        std::thread::scope(|scope| {
            let _unblock = NotifyOnDrop(Arc::clone(&release_san));
            let g_bg = Arc::clone(&granted);
            let rel_bg = Arc::clone(&release_san);
            let san = scope.spawn(move || {
                let guard = pending.acquire(Duration::from_secs(5)).expect("acquire 3");
                {
                    let (m, cv) = &*g_bg;
                    *lock(m) = true;
                    cv.notify_all();
                }
                {
                    let (m, cv) = &*rel_bg;
                    drop(
                        cv.wait_while(lock(m), |go| !*go)
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                }
                drop(guard);
            });

            let q4 = Arc::clone(&r4_q3);
            let t4 = scope.spawn(move || {
                r4.before_execute(StepKind::Collective(3), || {
                    q4.store(true, Ordering::SeqCst);
                });
                r4.after_step_completed();
                r4.after_step_completed();
            });
            let q5 = Arc::clone(&r5_q3);
            let t5 = scope.spawn(move || {
                r5.before_execute(StepKind::Collective(3), || {
                    q5.store(true, Ordering::SeqCst);
                });
                r5.after_step_completed();
                r5.after_step_completed();
            });

            {
                let (m, cv) = &*granted;
                let (ok, _) = cv
                    .wait_timeout_while(lock(m), Duration::from_secs(5), |v| !*v)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert!(*ok, "both ranks must yield in lockstep at seq 3");
            }
            assert!(r4_q3.load(Ordering::SeqCst) && r5_q3.load(Ordering::SeqCst));
            {
                let (m, cv) = &*release_san;
                *lock(m) = true;
                cv.notify_all();
            }
            san.join().expect("san");
            t4.join().expect("t4");
            t5.join().expect("t5");
        });
    }

    /// Regression test for Round-3 Defect 3 (`CoordinatedUnion` never yields in `before_execute`):
    /// Multi-host Expert Union (`TEP8`) workers converge 100% on `Route`'s `union_fence` +
    /// `QuiesceTurnstile` drain barrier and MUST NEVER yield inside `before_execute` (even if
    /// `PHASE_REQUESTED` is active and a coordinated yield was recorded for that `seq`).
    #[test]
    fn coordinated_union_worker_never_yields_in_before_execute() {
        let hub = Arc::new(TurnstileHub::default());
        let dev = uuid(66);
        let key = GroupKey {
            engine: 11,
            group: 0,
        };
        let reg = hub
            .register_session(BTreeSet::from([dev]), Duration::from_secs(5))
            .expect("register");
        let cli = TurnstileClient::from_dup_fds(reg.raw_fd(), reg.event_fd()).unwrap();
        let _pending = cli.post_request().expect("post request");

        let mut worker =
            WorkerTurnstile::new(Arc::clone(&hub), dev, key, WorkerMode::CoordinatedUnion);
        hub.schedule_coordinated_yield(key, 1);

        let mut quiesced = false;
        worker.before_execute(StepKind::Collective(1), || quiesced = true);
        assert!(
            !quiesced,
            "CoordinatedUnion must never yield inside before_execute"
        );
        // `on_quiesce()` (called by `Job::Control` during `QuiesceTurnstile`) drops `active_workers`
        // to 0 cleanly without underflowing `open_gpu_steps`.
        assert_eq!(unpack(reg.session.word().load(Ordering::Acquire)).0, 1);
        worker.on_quiesce();
        assert_eq!(unpack(reg.session.word().load(Ordering::Acquire)).0, 0);
        worker.after_step_completed();
    }
}
