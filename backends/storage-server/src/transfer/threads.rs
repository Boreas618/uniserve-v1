//! The copy threads that run copies: one thread per link and copy runner, its
//! queue of pieces by priority, and its link's byte budget.
//!
//! A task's moves become pieces, each queued on the copy thread of its link and of
//! the GPU whose copy engine runs it (or the CPU, between host buffers, or the
//! NIXL agent, for a READ from another host). A copy thread repeatedly takes one
//! chunk off the front piece of its highest priority that has one, waits until its
//! link's budget covers the chunk, and copies it. Every runner copies through one
//! loop ([`Copier`]): it submits a chunk, keeps its link's chunks in flight, and
//! counts a chunk copied once the host saw it complete.
//!
//! - **Chunks.** A chunk lasts the configured chunk time at the link's
//!   bandwidth, as the host's calibration states it, and at least the link's
//!   fixed cost of one copy, in whole pages ([`Sizing`]): a copy engine is never
//!   held by one copy much longer than that, far below a scheduler step of the
//!   epoch executing beside the transfers, and a task of a higher priority starts
//!   on the next chunk.
//! - **Budgets.** A link may move its budget's share of its bandwidth: a token
//!   bucket refilled at that rate, holding at most the chunks the thread keeps in
//!   flight, and charged before each chunk. The share follows [`Throttle`]'s
//!   policy: whole at first, halved by a head down to [`Throttle::FLOOR`] while its
//!   scheduler steps slow down, and grown back by [`Throttle::RESTORE_PER_SECOND`]
//!   of the bandwidth per second after its restoration. A chunk waits for its
//!   budget on a timed wait that a throttle change cuts short, since the change
//!   alters the refill rate, and so does the end of its task, which abandons it.
//! - **Completion.** A GPU copy thread keeps its link's chunks in flight on its
//!   own stream, so its copy engine never waits for the host, and counts a chunk
//!   copied once the blocking event recorded after it completed. A network copy
//!   thread keeps its link's NIXL READs posted and counts a chunk copied once its
//!   READ completed, as the host observes it: a READ passes through no CUDA
//!   stream. A task ends when its last chunk completed: complete, cancelled or
//!   failed. A cancelled or failed task's queued pieces leave at once, and it
//!   ends once its submitted chunks completed, since only then are its regions
//!   free of copies: a cancellation never cuts the wait for a chunk in flight.
//!   A network chunk the transport neither reports complete nor shows stopped,
//!   past its bound or after a failure, may still read and write its regions:
//!   its task ends lost ([`TaskStatus::Lost`]), and the chunk's transfer and
//!   the mappings and holds of its ends stay with the process for its life
//!   ([`Copied::Lost`]), so the transport never writes storage released or
//!   mapped anew.
//! - **Rounds.** A task's pieces copy in the rounds its submission states
//!   (`storage::protocol::Rounds`): only the pieces of its earliest round left are queued, and
//!   once every chunk of them completed the next round's are queued, on the copy threads of
//!   their links, starting those that do not run. A plan whose rounds each give every end one
//!   partner so runs as planned, instead of crowding an end that several free-running sources
//!   copy into at once. A cancelled or failed task's later rounds leave with its queued pieces.
//! - **Links from other hosts.** The calibration states the rate of copies from
//!   another host into each end of this host, over the NVLink fabric and by READ;
//!   the first copy thread of such a link reports the link at that rate, so the
//!   listing names the links tasks copied over. A source another host exposed
//!   with a fabric handle is copied over the fabric only into a GPU the
//!   calibration states that rate for, and READ otherwise. A link the
//!   calibration does not state fails the chunks queued for it.
//! - **Threads and contexts.** A copy thread runs while its queue has
//!   chunks queued or in flight, and ends when it has none; the next piece
//!   queued for its link and runner starts another. A GPU copy thread holds its GPU
//!   ([`Hold`]) and creates its stream in the GPU's context, and every piece
//!   holds the GPUs whose storage or context its ends need, so a GPU's
//!   context is released once its last task's last chunk completed and its
//!   copy threads ended ([`super::contexts`]).
//!
//! A device fault (a failed copy submission or completion) leaves the CUDA
//! context unusable, so the process ends: the Storage Server fails every
//! task it held and starts a new Transfer Server. A failed READ (another
//! host or the network failed) fails its task alone.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ::storage::protocol::{
    FabricExport, Link, LinkBandwidth, LinkEnd, LinkShare, Priority, TaskFailure, TaskStatus,
    Throttle,
};
use hlse::kv::Transport;
use platform::{
    Behind, DeviceId, DeviceRange, Pitched, PitchedBatch, SmCopier, SmCopyBatch, Stream,
};

use super::calibration::{Calibration, Cost, RemotePath, Sizing};
use super::contexts::{Contexts, Hold};
use super::network::{Direction, Inbound, Lease, Network, Source};
use super::storage::{Fabric, Mapping};
use super::storage_name;
use super::transport::{Flight, RowTransfer, remote_path};

/// What runs a copy thread's copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Runner {
    /// The copy engines of this GPU, on a stream of the copy thread's.
    Device(DeviceId),
    /// The CPU, between host buffers.
    Host,
    /// This process's NIXL agent or Transfer Engine, with READs from and
    /// WRITEs into another host through the network adapters.
    Network,
}

/// A copy thread: the link it moves bytes over, what runs its copies, and,
/// for a link from or to another host's storage, the path its copies take.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ThreadKey {
    pub(super) link: Link,
    pub(super) runner: Runner,
    /// `None` for a link within the host.
    pub(super) path: Option<RemotePath>,
}

/// One end of a piece: an allocation the server gave, another host's
/// allocation imported on the copy thread's GPU, or another host's storage that a
/// READ reaches. Each holds the GPU whose context reaches it, declared after
/// what lives in that context, so that it is dropped last.
#[derive(Clone)]
pub(super) enum End {
    /// An allocation the server gave, and the hold on the GPU whose session
    /// maps or registers it: a device allocation's own GPU; for host
    /// storage, the GPU whose copy engines run the copy, and none when the
    /// CPU copies it or a READ writes it.
    Given {
        mapped: Arc<Mapping>,
        hold: Option<Hold>,
    },
    /// Another host's allocation of the fabric, imported on the GPU that
    /// runs the copy, which `_hold` holds.
    Fabric {
        import: Arc<Fabric>,
        _hold: Hold,
    },
    Remote(Arc<Source>),
}

impl End {
    /// Whether the end is host storage of this host (registered, so page-locked), which a GPU's
    /// copy engines reach over the host interface.
    fn on_host(&self) -> bool {
        matches!(self, End::Given { mapped, .. } if matches!(mapped.link_end(), LinkEnd::Host))
    }

    /// The address of byte 0 in this process's own host mapping, which the host runner's copies
    /// read and write with the CPU.
    fn host_address(&self) -> Result<u64, String> {
        match self {
            End::Given { mapped, hold: None } => mapped.host_address(),
            End::Remote(_) => {
                Err("another host's storage is read by a READ, not copied by address".into())
            }
            _ => Err("a copy's runner does not reach one of its ends".into()),
        }
    }

    /// The end's range as the GPU that runs its copies reaches it, as its owner states it: the
    /// GPU session's mapping or registration of the allocation, or the fabric import.
    fn device_range(&self) -> Result<DeviceRange, String> {
        match self {
            End::Given {
                mapped,
                hold: Some(hold),
            } => {
                let session = hold.session()?;
                match mapped.link_end() {
                    LinkEnd::Device { .. } => session.device_range(mapped),
                    LinkEnd::Host => session.host_range(mapped),
                    LinkEnd::Remote { .. } => {
                        Err("the server gives allocations of this host only".into())
                    }
                }
            }
            End::Fabric { import, .. } => import.range(),
            End::Remote(_) => {
                Err("another host's storage is read by a READ, not copied by address".into())
            }
            End::Given { hold: None, .. } => {
                Err("a copy's runner does not reach one of its ends".into())
            }
        }
    }

    /// A lease of the `bytes` from byte `offset` of the end, as `runner`'s copies reach them:
    /// page-locked for host storage of this host, device memory otherwise. The lease shares a
    /// handle of the end, which keeps its allocation mapped (and registered) in the session of
    /// the GPU it holds for as long as the lease exists.
    fn lease(&self, runner: Runner, offset: u64, bytes: u64) -> Result<platform::Lease, String> {
        if !matches!(runner, Runner::Device(_)) {
            return Err("a copy's runner does not reach one of its ends".into());
        }
        let offset =
            usize::try_from(offset).map_err(|_| "a piece's range runs past the address space")?;
        let bytes =
            usize::try_from(bytes).map_err(|_| "a piece's range exceeds the address space")?;
        let range = self
            .device_range()?
            .slice(offset, bytes)
            .map_err(|error| format!("a piece's range: {error}"))?;
        let owner = Arc::new(self.clone());
        // SAFETY: the end holds its allocation (`Mapping`, `Fabric`) and the hold of the GPU
        // session that maps or registers it: the session's mapping or registration of the
        // allocation is dropped only when the allocation's last handle drops (`forget_hook`)
        // or the session closes after its last hold, neither of which happens while the lease
        // shares this end. The range is a slice of what that mapping or registration states.
        Ok(unsafe {
            match self.on_host() {
                true => platform::Lease::page_locked(owner, range),
                false => platform::Lease::new(owner, range),
            }
        })
    }
}

/// Bytes of one move still to copy, or one chunk of them.
#[derive(Clone)]
pub(super) struct Piece {
    pub(super) task: u64,
    pub(super) source: End,
    pub(super) source_offset: u64,
    pub(super) destination: End,
    pub(super) destination_offset: u64,
    /// The bytes of each row.
    pub(super) bytes: u64,
    /// Rows at the pitches, row `r` from `source_offset + r *
    /// source_pitch` to `destination_offset + r * destination_pitch`; one
    /// row is a plain copy.
    pub(super) rows: u64,
    pub(super) source_pitch: u64,
    pub(super) destination_pitch: u64,
    /// The round of its task the piece copies in ([`Threads::submit`]).
    pub(super) round: u32,
}

impl Piece {
    /// The bytes the piece copies.
    fn copied(&self) -> u64 {
        self.bytes * self.rows
    }
}

/// Maximum wait time past a network chunk's expected arrival, so a wedged RDMA operation or hung
/// peer cannot pin a copy thread forever: a chunk not seen to end by then is lost
/// ([`Copied::Lost`]), and its regions stay held.
const NETWORK_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// A task as the copy threads run it.
struct TaskState {
    /// Pieces queued and not taken whole.
    pieces: usize,
    /// Chunks submitted, or waiting for their budget, and not completed.
    running: usize,
    copied: u64,
    /// How the task ends, once a cancellation, a failure or a lost chunk decided it; a lost
    /// chunk decides it whatever decided it before.
    end: Option<TaskStatus>,
    reported: Instant,
    /// When the task's pieces were queued, and how many there were: the
    /// task's time on the copy threads, which its end reports.
    queued: Instant,
    queued_pieces: usize,
    /// The links its pieces copy over, which a halving of its tasks names.
    links: HashSet<Link>,
    /// Per-link bandwidth share caps in `[Throttle::FLOOR, 1.0]` for pre-copy tasks, combined with
    /// each link's serving-step feedback throttle (`min(throttle_share, cap)`).
    pre_copy: HashMap<Link, f64>,
    /// The pieces of its rounds after the one queued, by round, and the priority they queue at.
    later: BTreeMap<u32, Vec<(ThreadKey, Piece)>>,
    priority: Priority,
    /// The timeline of its rounds, which its end reports beside a copy manifest's prediction.
    timeline: Timeline,
}

/// When each round of a task ran: the round's queueing, its first chunk's start and its last
/// chunk's end. The wait from a round's queueing to its first chunk is what the barrier between
/// rounds costs beyond the copies (copy threads that ended with the round before start again);
/// a round's span from its first chunk to its last is its copy time.
#[derive(Default)]
struct Timeline {
    /// The round queued last: when it queued and when its first chunk started.
    current: Option<(Instant, Option<Instant>)>,
    /// Each ended round's wait before its first chunk and its copy time, in seconds.
    rounds: Vec<(f64, f64)>,
}

impl Timeline {
    fn queued(&mut self, now: Instant) {
        self.current = Some((now, None));
    }

    fn started(&mut self, now: Instant) {
        if let Some((_, first @ None)) = &mut self.current {
            *first = Some(now);
        }
    }

    fn ended(&mut self, now: Instant) {
        if let Some((queued, first)) = self.current.take() {
            let first = first.unwrap_or(now);
            self.rounds.push((
                first.duration_since(queued).as_secs_f64(),
                now.duration_since(first).as_secs_f64(),
            ));
        }
    }
}

/// A link's byte budget: a share of its bandwidth, and the token bucket
/// that holds the link to it.
struct Budget {
    share: f64,
    /// When a restoration started, and the share then.
    restoring: Option<(Instant, f64)>,
    /// Number of times serving-step feedback (`Throttle::Halve`) lowered this link's budget.
    halvings: u64,
    /// Bytes the link may move before it waits; negative while a chunk
    /// charged ahead of its rate.
    tokens: f64,
    refilled: Instant,
}

impl Budget {
    fn new(now: Instant) -> Self {
        Self {
            share: 1.0,
            restoring: None,
            halvings: 0,
            tokens: f64::INFINITY,
            refilled: now,
        }
    }

    fn share(&self, now: Instant) -> f64 {
        match self.restoring {
            Some((since, from)) => (from
                + Throttle::RESTORE_PER_SECOND * now.duration_since(since).as_secs_f64())
            .min(1.0),
            None => self.share,
        }
    }

    /// Effective share combining serving-step feedback throttle with a task's pre-copy cap.
    fn effective_share(&self, now: Instant, cap: f64) -> f64 {
        self.share(now).min(cap).clamp(Throttle::FLOOR, 1.0)
    }

    fn change(&mut self, throttle: Throttle, now: Instant) {
        let share = self.share(now);
        match throttle {
            Throttle::Halve => {
                self.share = (share / 2.0).max(Throttle::FLOOR);
                self.restoring = None;
                self.halvings = self.halvings.saturating_add(1);
            }
            Throttle::Restore => {
                self.share = share;
                if self.restoring.is_none() && share < 1.0 {
                    self.restoring = Some((now, share));
                }
            }
        }
    }

    /// Add the tokens the link earned since the last refill, at its effective share of
    /// `bandwidth` bytes per second, up to `capacity` bytes.
    fn refill(&mut self, bandwidth: f64, capacity: f64, now: Instant, cap: f64) {
        let rate = self.effective_share(now, cap) * bandwidth;
        let elapsed = now.duration_since(self.refilled).as_secs_f64();
        self.refilled = now;
        self.tokens = (self.tokens + rate * elapsed).min(capacity);
    }

    /// Charge `bytes` of a link of `bandwidth`, whose bucket holds `capacity` bytes.
    fn charge(&mut self, bytes: u64, bandwidth: f64, capacity: f64, now: Instant, cap: f64) {
        self.refill(bandwidth, capacity, now, cap);
        self.tokens -= bytes as f64;
    }

    /// How long until the bytes charged are covered, at the link's effective share now.
    fn delay(&mut self, bandwidth: f64, capacity: f64, now: Instant, cap: f64) -> Duration {
        self.refill(bandwidth, capacity, now, cap);
        let rate = self.effective_share(now, cap) * bandwidth;
        if self.tokens >= 0.0 || rate <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(-self.tokens / rate)
        }
    }

    /// Give back `bytes` a chunk charged and did not copy.
    fn refund(&mut self, bytes: u64) {
        self.tokens += bytes as f64;
    }
}

/// The pieces of one copy thread, by priority.
#[derive(Default)]
struct Queue {
    levels: [VecDeque<Piece>; Priority::COUNT],
}

/// What the copy threads share with the main thread.
struct State {
    tasks: HashMap<u64, TaskState>,
    queues: HashMap<ThreadKey, Queue>,
    /// The copy threads whose thread runs.
    running: HashSet<ThreadKey>,
    /// Copy threads a task's next round queued pieces on while they did not run, which the
    /// Transfer Server's main thread starts ([`Threads::reports`]).
    starting: Vec<ThreadKey>,
    budgets: HashMap<Link, Budget>,
    /// Each report: the task, the bytes it copied, and its end once it
    /// ended.
    reports: Vec<(u64, u64, Option<TaskStatus>)>,
    /// Links from other hosts copy threads started on, at their calibrated
    /// bandwidths, not reported yet.
    remote_links: Vec<LinkBandwidth>,
    /// Links from other hosts reported so far.
    reported_links: HashSet<Link>,
    /// What lost chunks may still use ([`Copied::Lost`]): kept while the process runs, since
    /// only the process's end shows that the transport stopped using it.
    stranded: Vec<Box<dyn Send>>,
}

/// What a copy thread does next.
enum Next {
    /// Copy this chunk.
    Chunk(Piece),
    /// Nothing is queued: complete the oldest chunk in flight.
    Busy,
    /// Nothing is queued or in flight: the thread ends.
    Idle,
}

impl State {
    /// One chunk of at most `chunk` bytes off the front piece of the
    /// highest priority `copy thread` has.
    fn take(&mut self, thread: &ThreadKey, chunk: u64) -> Option<Piece> {
        let queue = self.queues.get_mut(thread)?;
        let level = queue.levels.iter_mut().find(|level| !level.is_empty())?;
        let front = level.front_mut()?;
        let mut taken = front.clone();
        let whole = if front.rows > 1 {
            // Rows at a pitch are taken whole, as many as fit the chunk,
            // and at least one.
            let rows = (chunk / front.bytes).clamp(1, front.rows);
            taken.rows = rows;
            front.rows -= rows;
            front.source_offset += rows * front.source_pitch;
            front.destination_offset += rows * front.destination_pitch;
            front.rows == 0
        } else {
            let bytes = front.bytes.min(chunk);
            taken.bytes = bytes;
            front.bytes -= bytes;
            front.source_offset += bytes;
            front.destination_offset += bytes;
            front.bytes == 0
        };
        if whole {
            level.pop_front();
        }
        if let Some(task) = self.tasks.get_mut(&taken.task) {
            if whole {
                task.pieces -= 1;
            }
            task.running += 1;
            task.timeline.started(Instant::now());
        }
        Some(taken)
    }

    /// Take every queued piece of `task` out of its queue. The caller drops
    /// them once it released the lock: the last holds of a GPU close its
    /// session as they drop.
    fn dequeue(&mut self, task: u64) -> Vec<Piece> {
        let mut dequeued = Vec::new();
        for queue in self.queues.values_mut() {
            for level in &mut queue.levels {
                let (kept, removed) = std::mem::take(level)
                    .into_iter()
                    .partition(|piece| piece.task != task);
                *level = kept;
                dequeued.extend::<VecDeque<Piece>>(removed);
            }
        }
        if let Some(state) = self.tasks.get_mut(&task) {
            state.pieces = 0;
            let later = std::mem::take(&mut state.later);
            dequeued.extend(later.into_values().flatten().map(|(_, piece)| piece));
        }
        dequeued
    }

    /// Queue the pieces of `task`'s next round on their copy threads, noting the threads that do
    /// not run for the main thread to start; false when it has no round left.
    fn next_round(&mut self, task: u64) -> bool {
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        let Some((_, pieces)) = state.later.pop_first() else {
            return false;
        };
        state.pieces = pieces.len();
        state.timeline.queued(Instant::now());
        let level = state.priority.rank();
        for (thread, piece) in pieces {
            if self.running.insert(thread.clone()) {
                self.starting.push(thread.clone());
            }
            self.queues.entry(thread).or_default().levels[level].push_back(piece);
        }
        true
    }

    /// Whether `task` ended or its end is decided: a chunk of it waiting for
    /// its budget is not copied.
    fn ended(&self, task: u64) -> bool {
        self.tasks
            .get(&task)
            .is_none_or(|state| state.end.is_some())
    }

    /// Report `task` ended when nothing of it is queued or running, or its
    /// progress when it last reported at least `progress` ago. Returns
    /// whether a report was made.
    fn report(&mut self, task: u64, now: Instant, progress: Duration) -> bool {
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        if state.pieces == 0 && state.running == 0 {
            state.timeline.ended(now);
        }
        // A round ended: the next one queues, unless the task's end is decided.
        if state.pieces == 0 && state.running == 0 && state.end.is_none() && self.next_round(task) {
            self.reports.push((task, self.tasks[&task].copied, None));
            return true;
        }
        let Some(state) = self.tasks.get_mut(&task) else {
            return false;
        };
        if state.pieces == 0 && state.running == 0 {
            let end = state.end.take().unwrap_or(TaskStatus::Complete);
            let copied = state.copied;
            // The task's time on the copy threads: the waits before each round's first chunk
            // (the barriers between rounds) and the rounds' copy times, in milliseconds.
            let rounds = &state.timeline.rounds;
            let waits: f64 = rounds.iter().map(|(wait, _)| wait).sum();
            let copies: Vec<u64> = rounds
                .iter()
                .map(|(_, copy)| (copy * 1e3).round() as u64)
                .collect();
            let budget_halvings: u64 = state
                .links
                .iter()
                .filter_map(|link| self.budgets.get(link))
                .map(|budget| budget.halvings)
                .sum();
            tracing::info!(
                task,
                pieces = state.queued_pieces,
                bytes = copied,
                queued_ms = now.duration_since(state.queued).as_millis() as u64,
                rounds = rounds.len(),
                round_waits_ms = (waits * 1e3).round() as u64,
                round_copies_ms = ?copies,
                budget_halvings,
                "a transfer task left the threads"
            );
            self.tasks.remove(&task);
            self.reports.push((task, copied, Some(end)));
            return true;
        }
        if now.duration_since(state.reported) >= progress {
            state.reported = now;
            self.reports.push((task, state.copied, None));
            return true;
        }
        false
    }

    /// A chunk of `task` completed, copying `bytes`, failed, or was lost. Returns
    /// whether a report was made, and the pieces a failure or a loss dequeued.
    fn complete(
        &mut self,
        task: u64,
        bytes: u64,
        copied: Copied,
        now: Instant,
        progress: Duration,
    ) -> (bool, Vec<Piece>) {
        let (end, held) = match copied {
            Copied::Whole => (None, None),
            Copied::Failed(message) => (
                Some(TaskStatus::Failed {
                    failure: TaskFailure::Copy,
                    message,
                }),
                None,
            ),
            Copied::Lost { message, held } => (Some(TaskStatus::Lost { message }), Some(held)),
        };
        // A lost chunk's transfer and ends outlive its task, whatever becomes of the task.
        self.stranded.extend(held);
        let Some(state) = self.tasks.get_mut(&task) else {
            return (false, Vec::new());
        };
        state.running -= 1;
        let dequeued = match end {
            None => {
                state.copied += bytes;
                Vec::new()
            }
            Some(end) => {
                let lost = matches!(end, TaskStatus::Lost { .. });
                if state.end.is_none()
                    || (lost && !matches!(state.end, Some(TaskStatus::Lost { .. })))
                {
                    state.end = Some(end);
                }
                self.dequeue(task)
            }
        };
        (self.report(task, now, progress), dequeued)
    }

    /// A chunk of `task` that waited for its budget is not copied: its task
    /// ended meanwhile. Returns whether a report was made.
    fn abandon(&mut self, task: u64, now: Instant, progress: Duration) -> bool {
        if let Some(state) = self.tasks.get_mut(&task) {
            state.running -= 1;
        }
        self.report(task, now, progress)
    }
}

/// The state behind its lock, the main thread's wake-up, and what every copy
/// thread sizes its chunks by.
struct Shared {
    state: Mutex<State>,
    /// Signalled when a budget's rate changes or a task's end is decided, which
    /// a chunk waiting for its budget takes up at once.
    paced: Condvar,
    /// The write end of the main thread's wake pipe, written when a report
    /// is made.
    wake: OwnedFd,
    calibration: Arc<Calibration>,
    /// Each GPU's UUID, by the device that runs its copy threads.
    gpus: HashMap<DeviceId, [u8; 16]>,
    /// The time a chunk lasts at its link's bandwidth, in nanoseconds: the server may change it
    /// while threads run ([`CopyThreads::pace`]), and each thread sizes its next chunk by the
    /// value it reads then.
    chunk: AtomicU64,
    /// How often a running task reports its progress at most, in nanoseconds, read at each
    /// report.
    progress: AtomicU64,
    /// The host's page size, which chunks are whole multiples of.
    page: u64,
}

/// `duration` in whole nanoseconds, the longest a `u64` holds at most.
fn nanoseconds(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }

    /// The time a chunk lasts at its link's bandwidth now.
    fn chunk(&self) -> Duration {
        Duration::from_nanos(self.chunk.load(Ordering::Relaxed))
    }

    /// How often a running task reports its progress at most now.
    fn progress(&self) -> Duration {
        Duration::from_nanos(self.progress.load(Ordering::Relaxed))
    }

    fn wake_main(&self) {
        let _ = rustix::io::write(&self.wake, b"x");
    }

    /// The cost of `thread`'s link, as the host's calibration states it: a
    /// link within the host; or copies from another host along the thread's
    /// path, into the link's destination for a READ and through the runner's
    /// GPU over the fabric, which is reported the first time a thread starts
    /// on it.
    fn cost(&self, thread: &ThreadKey) -> Result<Cost, String> {
        let link = &thread.link;
        let Some(path) = thread.path else {
            return self.calibration.link(link).ok_or_else(|| {
                format!(
                    "the host's calibration states no link from {} to {}",
                    storage_name(&link.source),
                    storage_name(&link.destination)
                )
            });
        };
        let end = match (path, thread.runner) {
            // A WRITE's local end is its source, whose RDMA rate the READs into it measure.
            (RemotePath::Read | RemotePath::Mooncake, _)
                if matches!(link.destination, LinkEnd::Remote { .. }) =>
            {
                link.source.clone()
            }
            (RemotePath::Read | RemotePath::Mooncake, _) => link.destination.clone(),
            (RemotePath::Fabric, Runner::Device(device)) => {
                let gpu = self
                    .gpus
                    .get(&device)
                    .ok_or_else(|| format!("{device} is not calibrated"))?;
                LinkEnd::Device { gpu: *gpu }
            }
            (RemotePath::Fabric, Runner::Host | Runner::Network) => {
                return Err(
                    "a GPU of this host copies another host's storage of the fabric".into(),
                );
            }
        };
        let cost = self.calibration.remote(path, &end).ok_or_else(|| {
            format!(
                "the host's calibration states no rate of copies from another host ({path:?}) \
                 into {}",
                storage_name(&end)
            )
        })?;
        let mut state = self.lock();
        if state.reported_links.insert(link.clone()) {
            tracing::info!(
                ?link,
                gigabytes_per_second = cost.bytes_per_second as f64 / 1e9,
                "copies over a link from another host start"
            );
            state.remote_links.push(LinkBandwidth {
                link: link.clone(),
                bytes_per_second: cost.bytes_per_second,
            });
            drop(state);
            self.wake_main();
        }
        Ok(cost)
    }

    /// What the copy thread `thread` does next: copy a chunk of at most
    /// `chunk` bytes; complete a chunk in flight when `busy` and nothing is
    /// queued; or end. A thread that ends leaves under the lock that saw its
    /// queue empty, so a piece queued after it starts a new thread.
    fn next(&self, thread: &ThreadKey, chunk: u64, busy: bool) -> Next {
        let mut state = self.lock();
        if let Some(piece) = state.take(thread, chunk) {
            return Next::Chunk(piece);
        }
        if busy {
            return Next::Busy;
        }
        state.running.remove(thread);
        Next::Idle
    }

    /// Charge `piece`, a chunk, to `link`'s budget and wait until the budget
    /// covers it. The wait is cut short by a change of the budget's rate (a
    /// throttle) and by the end of the piece's task, which abandons the chunk
    /// and refunds its bytes. Returns whether the chunk is to be copied.
    fn pace(&self, link: &Link, piece: &Piece, sizing: &Sizing) -> bool {
        let bytes = piece.copied();
        let capacity = (sizing.depth as u64 * sizing.bytes) as f64;
        let mut state = self.lock();
        let cap = state
            .tasks
            .get(&piece.task)
            .and_then(|task| task.pre_copy.get(link))
            .copied()
            .unwrap_or(1.0);
        let charged = Instant::now();
        state
            .budgets
            .entry(link.clone())
            .or_insert_with(|| Budget::new(charged))
            .charge(bytes, sizing.bandwidth, capacity, charged, cap);
        loop {
            let now = Instant::now();
            if state.ended(piece.task) {
                if let Some(budget) = state.budgets.get_mut(link) {
                    budget.refund(bytes);
                }
                let reported = state.abandon(piece.task, now, self.progress());
                drop(state);
                if reported {
                    self.wake_main();
                }
                return false;
            }
            let delay = state
                .budgets
                .get_mut(link)
                .map_or(Duration::ZERO, |budget| {
                    budget.delay(sizing.bandwidth, capacity, now, cap)
                });
            if delay.is_zero() {
                return true;
            }
            state = ::service::wait_timeout(&self.paced, state, delay).0;
        }
    }

    /// `piece`, a chunk, completed, failed or was lost; the caller drops it after.
    fn complete(&self, piece: &Piece, copied: Copied) {
        let failed = !matches!(copied, Copied::Whole);
        let (reported, dequeued) = self.lock().complete(
            piece.task,
            piece.copied(),
            copied,
            Instant::now(),
            self.progress(),
        );
        drop(dequeued);
        if failed {
            // The task's chunks waiting for their budget are abandoned.
            self.paced.notify_all();
        }
        if reported {
            self.wake_main();
        }
    }

    /// Fail every chunk queued for `thread` with `message`, until nothing is
    /// queued: the thread cannot copy. It ends when its queue is idle.
    fn refuse(&self, thread: &ThreadKey, message: &str) {
        while let Next::Chunk(piece) = self.next(thread, u64::MAX, false) {
            self.complete(&piece, Copied::Failed(message.to_owned()));
        }
    }
}

/// How copies are cut and reported: the Transfer Server's options.
pub(super) struct Policy {
    /// The time a chunk lasts at its link's bandwidth.
    pub(super) chunk: Duration,
    /// How often a running task reports its progress at most.
    pub(super) progress: Duration,
}

/// The copy threads and their shared state, as the main thread drives them.
pub(super) struct CopyThreads {
    shared: Arc<Shared>,
    /// The NIXL agent network copy threads post their READs with.
    network: Arc<Network>,
    /// The GPUs' contexts, which GPU copy threads hold while their threads run.
    contexts: Arc<Contexts>,
    /// Managed handles of spawned copy threads, reaped as they exit and joined on shutdown.
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl CopyThreads {
    /// Copy threads that cut and report copies by `policy` at the rates of
    /// `calibration` on `gpus` (each one's device and UUID), and wake the main
    /// thread through `wake`.
    pub(super) fn new(
        wake: OwnedFd,
        policy: &Policy,
        (calibration, gpus): (Arc<Calibration>, HashMap<DeviceId, [u8; 16]>),
        network: Arc<Network>,
        contexts: Arc<Contexts>,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    tasks: HashMap::new(),
                    queues: HashMap::new(),
                    running: HashSet::new(),
                    budgets: HashMap::new(),
                    reports: Vec::new(),
                    starting: Vec::new(),
                    remote_links: Vec::new(),
                    reported_links: HashSet::new(),
                    stranded: Vec::new(),
                }),
                paced: Condvar::new(),
                wake,
                calibration,
                gpus,
                chunk: AtomicU64::new(nanoseconds(policy.chunk)),
                progress: AtomicU64::new(nanoseconds(policy.progress)),
                page: rustix::param::page_size() as u64,
            }),
            network,
            contexts,
            handles: Vec::new(),
        }
    }

    /// Queue task `task`'s pieces at `priority`, the pieces of its earliest round first: each
    /// later round's queue once every chunk of the round before it completed.
    pub(super) fn submit(
        &mut self,
        task: u64,
        priority: Priority,
        pieces: Vec<(ThreadKey, Piece)>,
        pre_copy: Vec<LinkShare>,
    ) {
        self.reap_finished();
        let mut state = self.shared.lock();
        let now = Instant::now();
        let queued_pieces = pieces.len();
        let links = pieces
            .iter()
            .map(|(thread, _)| thread.link.clone())
            .collect();
        let pre_copy: HashMap<Link, f64> = pre_copy
            .into_iter()
            .map(|entry| {
                let share = entry.share();
                (entry.link, share)
            })
            .collect();
        let mut later: BTreeMap<u32, Vec<(ThreadKey, Piece)>> = BTreeMap::new();
        for (thread, piece) in pieces {
            later.entry(piece.round).or_default().push((thread, piece));
        }
        state.tasks.insert(
            task,
            TaskState {
                pieces: 0,
                running: 0,
                copied: 0,
                end: None,
                reported: now,
                queued: now,
                queued_pieces,
                links,
                pre_copy,
                later,
                priority,
                timeline: Timeline::default(),
            },
        );
        state.next_round(task);
        let started = std::mem::take(&mut state.starting);
        drop(state);
        for thread in started {
            self.spawn(thread);
        }
    }

    /// End task `task` at once as `end`, before it copied anything: it
    /// cannot run, or it was cancelled before its pieces were queued.
    pub(super) fn end(&mut self, task: u64, end: TaskStatus) {
        self.shared.lock().reports.push((task, 0, Some(end)));
        self.shared.wake_main();
    }

    /// Cancel task `task`: its queued pieces leave, its chunks waiting for
    /// their budget are abandoned, and it ends once its submitted chunks
    /// completed, or were lost.
    pub(super) fn cancel(&mut self, task: u64) {
        let mut state = self.shared.lock();
        let Some(entry) = state.tasks.get_mut(&task) else {
            return;
        };
        if entry.end.is_none() {
            entry.end = Some(TaskStatus::Cancelled);
        }
        let dequeued = state.dequeue(task);
        let reported = state.report(task, Instant::now(), self.shared.progress());
        drop(state);
        drop(dequeued);
        self.shared.paced.notify_all();
        if reported {
            self.shared.wake_main();
        }
    }

    /// Cut every chunk from now on by `policy`: each thread sizes its next chunk by the new chunk
    /// time, and each task reports its progress by the new period from its next report.
    pub(super) fn pace(&self, policy: &Policy) {
        self.shared
            .chunk
            .store(nanoseconds(policy.chunk), Ordering::Relaxed);
        self.shared
            .progress
            .store(nanoseconds(policy.progress), Ordering::Relaxed);
    }

    /// Change the budgets of `links` and of every link a task of `tasks`
    /// copies over; a restoration that names neither restores every link
    /// whose budget is reduced.
    pub(super) fn throttle(&mut self, links: &[Link], tasks: &[u64], throttle: Throttle) {
        let now = Instant::now();
        let mut state = self.shared.lock();
        let mut changed: HashSet<Link> = links.iter().cloned().collect();
        for task in tasks {
            if let Some(entry) = state.tasks.get(task) {
                changed.extend(entry.links.iter().cloned());
            }
        }
        if changed.is_empty() && tasks.is_empty() && throttle == Throttle::Restore {
            changed = state
                .budgets
                .iter()
                .filter(|(_, budget)| budget.share(now) < 1.0)
                .map(|(link, _)| link.clone())
                .collect();
        }
        for link in changed {
            state
                .budgets
                .entry(link)
                .or_insert_with(|| Budget::new(now))
                .change(throttle, now);
        }
        drop(state);
        // Chunks waiting for their budget wait by the new rate.
        self.shared.paced.notify_all();
    }

    /// The reports made since the last call.
    pub(super) fn reports(&mut self) -> Vec<(u64, u64, Option<TaskStatus>)> {
        self.reap_finished();
        let (reports, starting) = {
            let mut state = self.shared.lock();
            (
                std::mem::take(&mut state.reports),
                std::mem::take(&mut state.starting),
            )
        };
        // The copy threads a task's next round queued pieces on while they did not run.
        for thread in starting {
            self.spawn(thread);
        }
        reports
    }

    /// The links from other hosts copy threads started on since the last
    /// call, at their calibrated bandwidths.
    pub(super) fn remote_links(&mut self) -> Vec<LinkBandwidth> {
        std::mem::take(&mut self.shared.lock().remote_links)
    }

    /// Cancels all active tasks, wakes paced threads, and joins every running copy thread.
    pub(super) fn shutdown(&mut self) {
        let dequeued = {
            let mut state = self.shared.lock();
            let task_ids: Vec<u64> = state.tasks.keys().copied().collect();
            let mut dequeued = Vec::new();
            for task in task_ids {
                if let Some(entry) = state.tasks.get_mut(&task)
                    && entry.end.is_none()
                {
                    entry.end = Some(TaskStatus::Cancelled);
                }
                dequeued.extend(state.dequeue(task));
            }
            dequeued
        };
        drop(dequeued);
        self.shared.paced.notify_all();

        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current && handle.join().is_err() {
                tracing::warn!("a Transfer Server copy thread panicked");
            }
        }
    }

    fn reap_finished(&mut self) {
        let mut index = 0;
        while index < self.handles.len() {
            if self.handles[index].is_finished() {
                let handle = self.handles.swap_remove(index);
                if handle.join().is_err() {
                    tracing::warn!("a Transfer Server copy thread panicked");
                }
            } else {
                index += 1;
            }
        }
    }

    /// Start a thread for the copy thread `thread`.
    fn spawn(&mut self, thread: ThreadKey) {
        let shared = Arc::clone(&self.shared);
        let network = Arc::clone(&self.network);
        let contexts = Arc::clone(&self.contexts);
        let spawned = std::thread::Builder::new()
            .name("hlse-transfer-thread".into())
            .spawn(move || {
                let born = Instant::now();
                let cost = match shared.cost(&thread) {
                    Ok(cost) => cost,
                    Err(message) => {
                        tracing::warn!(message, "a copy thread cannot copy");
                        shared.refuse(&thread, &message);
                        return;
                    }
                };
                match thread.runner {
                    Runner::Device(device) => {
                        device_thread(&shared, &thread, &contexts, device, (cost, born));
                    }
                    Runner::Host => run(&shared, &thread, &mut HostCopier, cost, born),
                    Runner::Network => {
                        let mut copier = NetworkCopier {
                            network: &network,
                            bandwidth: cost.bytes_per_second as f64,
                            due: Instant::now(),
                        };
                        run(&shared, &thread, &mut copier, cost, born);
                    }
                }
            });
        match spawned {
            Ok(handle) => self.handles.push(handle),
            Err(error) => fatal("starting a copy thread", &error),
        }
    }
}

impl Drop for CopyThreads {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// What runs one copy thread's chunks: it submits a chunk's copy, and later
/// waits until the copy completed, as the host observes it.
trait Copier {
    /// A submitted chunk's copy, until it is waited for.
    type Flight;

    /// Whether a submitted copy runs on after [`Copier::submit`] returns
    /// (copy engines, READs), so that the thread keeps several in flight; the
    /// CPU's copies end within it.
    const ASYNCHRONOUS: bool;

    /// Submit `piece`'s copy; an error fails the piece's task, and no copy
    /// runs.
    fn submit(&mut self, piece: &Piece) -> Result<Self::Flight, String>;

    /// Wait until `flight`, the copy of `piece`, completed, whatever became of its task meanwhile:
    /// returns how it came out.
    fn complete(&mut self, piece: &Piece, flight: Self::Flight) -> Copied;
}

/// How a submitted chunk's copy came out, as its copier saw it.
enum Copied {
    /// Every byte arrived.
    Whole,
    /// The copy failed, and touches its regions no more.
    Failed(String),
    /// The copy was not seen to end: it may still read its source and write its destination.
    /// `held` is what it may still use, its transfer and its piece with the mappings and holds
    /// of its ends, which the process keeps for its life.
    Lost {
        message: String,
        held: Box<dyn Send>,
    },
}

/// Where a copy thread's time went, from its start to its end: what a task's measured copy time
/// is read against beside its links' calibrated rates.
#[derive(Default)]
struct Spent {
    chunks: u64,
    bytes: u64,
    /// Waiting for the link's budget to cover a chunk ([`Shared::pace`]).
    paced: Duration,
    /// Submitting chunks to the runner.
    submitting: Duration,
    /// Waiting for chunks in flight to complete.
    completing: Duration,
}

impl Spent {
    /// Logs the thread's end: its link and runner, its chunks and bytes, the time from its start
    /// (`born`) to its first chunk (holding the GPU and making its stream, for a GPU's copy
    /// engines) and from then to its end, and the parts of the latter it paced, submitted and
    /// waited for completions.
    fn log(&self, thread: &ThreadKey, born: Instant, first: Option<Instant>) {
        let ended = Instant::now();
        let first = first.unwrap_or(ended);
        let millis = |duration: Duration| duration.as_secs_f64() * 1e3;
        let copying = ended.duration_since(first);
        tracing::info!(
            source = %super::storage_name(&thread.link.source),
            destination = %super::storage_name(&thread.link.destination),
            runner = ?thread.runner,
            chunks = self.chunks,
            bytes = self.bytes,
            setup_ms = millis(first.duration_since(born)),
            copying_ms = millis(copying),
            paced_ms = millis(self.paced),
            submitting_ms = millis(self.submitting),
            completing_ms = millis(self.completing),
            gigabytes_per_second = self.bytes as f64 / copying.as_secs_f64().max(1e-9) / 1e9,
            "a copy thread ended"
        );
    }
}

/// Run `thread`'s chunks with `copier`, sized by the link's `cost`, until
/// nothing is queued or in flight; the thread started at `born`.
fn run<C: Copier>(shared: &Shared, thread: &ThreadKey, copier: &mut C, cost: Cost, born: Instant) {
    let mut chunk = shared.chunk();
    let mut sizing = Sizing::of(cost, chunk, shared.page, C::ASYNCHRONOUS);
    let mut flight: VecDeque<(Piece, C::Flight)> = VecDeque::with_capacity(sizing.depth);
    let mut spent = Spent::default();
    let mut first: Option<Instant> = None;
    let complete = |copier: &mut C, spent: &mut Spent, (piece, submitted): (Piece, C::Flight)| {
        let waiting = Instant::now();
        let copied = copier.complete(&piece, submitted);
        spent.completing += waiting.elapsed();
        shared.complete(&piece, copied);
    };
    loop {
        // A chunk time the server changed sizes the next chunk; the chunks in flight keep theirs.
        let paced = shared.chunk();
        if paced != chunk {
            chunk = paced;
            sizing = Sizing::of(cost, chunk, shared.page, C::ASYNCHRONOUS);
        }
        let piece = match shared.next(thread, sizing.bytes, !flight.is_empty()) {
            Next::Chunk(piece) => piece,
            Next::Busy => {
                // Nothing is queued: the oldest chunk in flight completes
                // first.
                if let Some(oldest) = flight.pop_front() {
                    complete(copier, &mut spent, oldest);
                }
                continue;
            }
            Next::Idle => {
                spent.log(thread, born, first);
                return;
            }
        };
        let pacing = Instant::now();
        first.get_or_insert(pacing);
        let paced = shared.pace(&thread.link, &piece, &sizing);
        spent.paced += pacing.elapsed();
        if !paced {
            continue;
        }
        let submitting = Instant::now();
        let submitted = copier.submit(&piece);
        spent.submitting += submitting.elapsed();
        match submitted {
            Ok(submitted) => {
                spent.chunks += 1;
                spent.bytes += piece.copied();
                flight.push_back((piece, submitted));
            }
            Err(message) => {
                shared.complete(&piece, Copied::Failed(message));
                continue;
            }
        }
        if flight.len() >= sizing.depth
            && let Some(oldest) = flight.pop_front()
        {
            complete(copier, &mut spent, oldest);
        }
    }
}

/// Whether `thread` copies within a single local GPU's HBM (intra-GPU D2D).
///
/// On GB200, intra-GPU D2D copies use the shared stream-ordered batched SM copy kernel
/// (`platform::SmCopier`, `pdl: false`), avoiding `cuMemcpyBatchAsync_v2` driver fallback
/// serialization overhead; cross-GPU NVLink P2P and host-device paths remain on hardware copy
/// engines.
fn is_intra_gpu(thread: &ThreadKey) -> bool {
    matches!(thread.link.source, LinkEnd::Device { .. })
        && thread.link.source == thread.link.destination
        && thread.path.is_none()
}

/// Builds an [`SmCopyBatch`] for a single contiguous or 2D strided intra-GPU device copy.
pub(super) fn sm_copy_batch(
    destination: platform::Lease,
    source: platform::Lease,
    rows: u64,
    row_bytes: u64,
    destination_pitch: u64,
    source_pitch: u64,
) -> platform::Result<SmCopyBatch> {
    let mut batch = SmCopyBatch::with_capacity(usize::try_from(rows).unwrap_or(0));
    for row in 0..rows {
        let dst_row = destination.slice(row * destination_pitch, row_bytes)?;
        let src_row = source.slice(row * source_pitch, row_bytes)?;
        batch.push(dst_row, src_row)?;
    }
    Ok(batch)
}

/// Run `thread`'s chunks on `device` (the shared batched SM copy kernel for intra-GPU self-copies;
/// the copy engines of `device` for cross-GPU NVLink P2P and host-device paths), until nothing is
/// queued or in flight.
///
/// The thread holds the GPU and makes its stream in the GPU's context. A
/// context it cannot retain, or a stream it cannot make (the GPU has no
/// storage left for them), fails the copy thread's chunks, not the process:
/// no copy ran in the context.
fn device_thread(
    shared: &Shared,
    thread: &ThreadKey,
    contexts: &Contexts,
    device: DeviceId,
    (cost, born): (Cost, Instant),
) {
    let intra_gpu = is_intra_gpu(thread);
    // Locals drop in reverse order: the copier (its SM copier ring first, then its stream), then
    // the hold, which may release the context. Every chunk in flight completed when `run`
    // returns.
    let started = contexts.hold(device).and_then(|hold| {
        hold.session()?;
        // A stream kept idle would keep the GPU's context past the session.
        let stream = Stream::transient(device)
            .map_err(|error| format!("creating a stream for transfers on {device}: {error}"))?;
        let sm = if intra_gpu {
            Some(
                SmCopier::new(device)
                    .map_err(|error| format!("creating an SM copier on {device}: {error}"))?,
            )
        } else {
            None
        };
        Ok((hold, stream, sm))
    });
    let (_hold, stream, sm) = match started {
        Ok(started) => started,
        Err(message) => {
            tracing::warn!(message, "a GPU thread cannot copy");
            shared.refuse(thread, &message);
            return;
        }
    };
    let mut copier = DeviceCopier {
        sm,
        stream,
        runner: thread.runner,
    };
    run(shared, thread, &mut copier, cost, born);
}

/// Copies on one GPU, on a stream of the copy thread's: uses the shared batched SM copy kernel
/// (`SmCopier`) for intra-GPU D2D links and hardware copy engines otherwise.
struct DeviceCopier {
    /// Declared before `stream` so its descriptor ring and `Behind` holds drop before the stream.
    sm: Option<SmCopier>,
    stream: Stream,
    runner: Runner,
}

impl Copier for DeviceCopier {
    /// The leases of the chunk's ends, behind the blocking point recorded after its copy.
    type Flight = Behind;

    const ASYNCHRONOUS: bool = true;

    fn submit(&mut self, piece: &Piece) -> Result<Behind, String> {
        // Each end's lease spans the rows the piece copies: the last row starts `rows - 1`
        // pitches past the first.
        let span = |pitch: u64| (piece.rows - 1) * pitch + piece.bytes;
        let destination = piece.destination.lease(
            self.runner,
            piece.destination_offset,
            span(piece.destination_pitch),
        )?;
        let source =
            piece
                .source
                .lease(self.runner, piece.source_offset, span(piece.source_pitch))?;

        // The submitter keeps the source unchanged and the destination unread until the task
        // ends. Intra-GPU copies dispatch through the shared stream-ordered batched SM copy kernel
        // (`pdl: false`); cross-GPU NVLink P2P and host-device copies stay on copy engines.
        let submitted = if let Some(sm) = &mut self.sm {
            sm_copy_batch(
                destination,
                source,
                piece.rows,
                piece.bytes,
                piece.destination_pitch,
                piece.source_pitch,
            )
            .and_then(|batch| sm.submit(&batch, &self.stream))
        } else if piece.rows > 1 {
            let mut batch = PitchedBatch::new();
            batch
                .push(Pitched {
                    destination,
                    destination_pitch: piece.destination_pitch as usize,
                    destination_layer: 0,
                    source,
                    source_pitch: piece.source_pitch as usize,
                    source_layer: 0,
                    width: piece.bytes as usize,
                    height: piece.rows as usize,
                    depth: 1,
                })
                .and_then(|()| batch.submit(&self.stream))
        } else {
            platform::copy(&destination, &source, &self.stream)
        };
        // The thread blocks on the point when it waits for the copy, holding no core meanwhile.
        match submitted.and_then(platform::Issued::behind) {
            Ok(behind) => Ok(behind),
            Err(error) => fatal("submitting a copy", &error),
        }
    }

    fn complete(&mut self, _piece: &Piece, completion: Behind) -> Copied {
        if let Err(error) = completion.wait() {
            fatal("waiting for a copy", &error);
        }
        Copied::Whole
    }
}

/// The CPU, between host buffers.
struct HostCopier;

impl Copier for HostCopier {
    type Flight = ();

    const ASYNCHRONOUS: bool = false;

    fn submit(&mut self, piece: &Piece) -> Result<(), String> {
        let destination = piece.destination.host_address()?;
        let source = piece.source.host_address()?;
        for row in 0..piece.rows {
            // SAFETY: every row lies within mappings the piece holds (the
            // server checked each span's rows against its allocation). `copy`
            // allows the two to overlap within one allocation.
            unsafe {
                std::ptr::copy(
                    (source + piece.source_offset + row * piece.source_pitch) as *const u8,
                    (destination + piece.destination_offset + row * piece.destination_pitch)
                        as *mut u8,
                    piece.bytes as usize,
                );
            }
        }
        Ok(())
    }

    fn complete(&mut self, _piece: &Piece, (): ()) -> Copied {
        Copied::Whole
    }
}

/// This process's NIXL agent and Transfer Engine, with READs from another host's storage into
/// this host's and WRITEs the other way.
struct NetworkCopier<'a> {
    network: &'a Network,
    /// The rate of the link's READs, in bytes per second.
    bandwidth: f64,
    /// When the bytes of the READs posted so far are due at that rate.
    due: Instant,
}

impl Copier for NetworkCopier<'_> {
    /// The READ or WRITE, and when its bytes are due.
    type Flight = (Flight, Instant);

    const ASYNCHRONOUS: bool = true;

    fn submit(&mut self, piece: &Piece) -> Result<Self::Flight, String> {
        let transfer = post(self.network, piece)?;
        // Its bytes follow those of the READs posted before it.
        let seconds = piece.copied() as f64 / self.bandwidth;
        self.due = self.due.max(Instant::now()) + Duration::from_secs_f64(seconds);
        Ok((transfer, self.due))
    }

    fn complete(&mut self, piece: &Piece, (mut transfer, due): Self::Flight) -> Copied {
        // A READ or a WRITE that failed (another host or the network failed) fails its task, not
        // the process: no CUDA context took part in it. It frees its regions only once the
        // transport saw it end or stop.
        let Err(error) = transfer.wait(due, NETWORK_WAIT_TIMEOUT) else {
            tracing::debug!(task = piece.task, "a transfer with another host completed");
            return Copied::Whole;
        };
        let message = format!("a transfer with another host failed: {error}");
        if transfer.settle() {
            tracing::debug!(
                task = piece.task,
                message,
                "a transfer with another host ended"
            );
            return Copied::Failed(message);
        }
        tracing::error!(
            task = piece.task,
            message,
            "a transfer with another host was not seen to end; its regions stay held while this process runs"
        );
        Copied::Lost {
            message,
            held: Box::new((piece.clone(), transfer)),
        }
    }
}

/// Posts `piece` as one READ or WRITE over the transport named by its remote endpoint: registers
/// this host's allocation if needed (device storage in its GPU session, host storage on the
/// allocation) and submits the row-strided spans through [`Network::post`].
fn post(network: &Network, piece: &Piece) -> Result<Flight, String> {
    let (remote, mapped, hold, transfer) = match (&piece.source, &piece.destination) {
        (End::Remote(source), End::Given { mapped, hold }) => (
            source,
            mapped,
            hold,
            RowTransfer {
                direction: Direction::Read,
                local_offset: piece.destination_offset,
                local_pitch: piece.destination_pitch,
                remote_offset: piece.source_offset,
                remote_pitch: piece.source_pitch,
                row_bytes: piece.bytes,
                rows: piece.rows,
            },
        ),
        (End::Given { mapped, hold }, End::Remote(destination)) => (
            destination,
            mapped,
            hold,
            RowTransfer {
                direction: Direction::Write,
                local_offset: piece.source_offset,
                local_pitch: piece.source_pitch,
                remote_offset: piece.destination_offset,
                remote_pitch: piece.destination_pitch,
                row_bytes: piece.bytes,
                rows: piece.rows,
            },
        ),
        _ => {
            return Err(
                "a READ or a WRITE moves bytes between another host's storage and this host's"
                    .into(),
            );
        }
    };
    let transport = remote.reach.transport();
    let local = network.register_local(transport, mapped, hold.as_ref())?;
    let flight = network.post(&remote.endpoint, &remote.reach, local, transfer)?;
    tracing::debug!(
        task = piece.task,
        bytes = piece.bytes,
        endpoint = remote.endpoint,
        ?transport,
        direction = ?transfer.direction,
        "posted a transfer with another host"
    );
    Ok(flight)
}

/// A task's pieces from other hosts, each on its copy thread, and the exposures
/// it ends when it ends.
pub(super) struct Sources {
    pub(super) pieces: Vec<(ThreadKey, Piece)>,
    pub(super) leases: Vec<Lease>,
}

/// Exposes remote regions through `network`, checks each span against its exposed range,
/// registers local allocations (or imports NVLink fabric handles where `calibration` states
/// copies over the fabric into the destination's GPU), and builds the pieces for task `task`.
/// Releases any exposures acquired if preparing any move fails.
pub(super) fn pieces(
    network: &Network,
    calibration: &Calibration,
    task: u64,
    moves: Vec<Inbound>,
    cancelled: &AtomicBool,
) -> Result<Sources, (TaskFailure, String)> {
    // The time other hosts took to expose their ranges, and this host to register its own
    // allocations with the transport (the first registration of an allocation is the slow one):
    // the stages of a task's copies from other hosts before any is posted.
    let exposing = Instant::now();
    let (sources, leases) = network.expose_sources(&moves, cancelled)?;
    let expose_ms = exposing.elapsed().as_millis() as u64;
    let registering = Instant::now();
    match build_pieces(network, calibration, task, moves, &sources, cancelled) {
        Ok(pieces) => {
            tracing::info!(
                task,
                pieces = pieces.len(),
                expose_ms,
                register_ms = registering.elapsed().as_millis() as u64,
                "a transfer task's pieces from other hosts are ready"
            );
            Ok(Sources { pieces, leases })
        }
        Err(failed) => {
            let _ = network.unexpose(leases, false);
            Err(failed)
        }
    }
}

fn build_pieces(
    network: &Network,
    calibration: &Calibration,
    task: u64,
    moves: Vec<Inbound>,
    sources: &super::network::ExposedSources,
    cancelled: &AtomicBool,
) -> Result<Vec<(ThreadKey, Piece)>, (TaskFailure, String)> {
    let copy_err = |message: String| (TaskFailure::Copy, message);
    let mut pieces = Vec::with_capacity(moves.len());
    // Each fabric handle is imported once per task and GPU.
    let mut imports: HashMap<([u8; 64], DeviceId), Arc<Fabric>> = HashMap::new();
    for copy in moves {
        if cancelled.load(Ordering::Acquire) {
            return Err(copy_err(
                "the task was cancelled while registering local regions".into(),
            ));
        }
        let transport = copy.transport;
        // Another host checked each range against its region and registered it alone: the
        // span lies in one of them, from its first row's start to its last row's end, and its
        // offsets count from that range's first byte from here on.
        let Some(source) = super::network::exposed_source(sources, &copy) else {
            return Err(copy_err(format!(
                "a span of {} rows of {} bytes at offset {} and pitch {} lies in no range {} \
                 exposed",
                copy.rows, copy.bytes, copy.remote_offset, copy.remote_pitch, copy.endpoint
            )));
        };
        let remote_offset = copy.remote_offset - source.offset;
        let local = End::Given {
            mapped: Arc::clone(&copy.local),
            hold: copy.hold.clone(),
        };
        if copy.direction == Direction::Write {
            // A WRITE posts from this host's allocation into the other host's region.
            network
                .register_local(transport, &copy.local, copy.hold.as_ref())
                .map_err(copy_err)?;
            let link = Link {
                source: copy.local.link_end(),
                destination: source.end.clone(),
            };
            pieces.push((
                ThreadKey {
                    link,
                    runner: Runner::Network,
                    path: Some(remote_path(transport)),
                },
                Piece {
                    task,
                    source: local,
                    source_offset: copy.local_offset,
                    destination: End::Remote(Arc::clone(source)),
                    destination_offset: remote_offset,
                    bytes: copy.bytes,
                    rows: copy.rows,
                    source_pitch: copy.local_pitch,
                    destination_pitch: copy.remote_pitch,
                    round: copy.round,
                },
            ));
            continue;
        }
        let read = Piece {
            task,
            source: End::Remote(Arc::clone(source)),
            source_offset: remote_offset,
            destination: local,
            destination_offset: copy.local_offset,
            bytes: copy.bytes,
            rows: copy.rows,
            source_pitch: copy.remote_pitch,
            destination_pitch: copy.local_pitch,
            round: copy.round,
        };
        let End::Given { mapped, hold } = &read.destination else {
            unreachable!("a READ's destination is this host's allocation");
        };
        // A span over the Transfer Engine is the engine's to carry.
        let fabric = source
            .fabric
            .filter(|_| transport == Transport::Nixl && network.fabric_reachable(&source.endpoint));
        if let (Some(fabric), Some(hold)) = (fabric, hold)
            && calibration
                .remote(RemotePath::Fabric, &mapped.link_end())
                .is_some()
        {
            match over_fabric(source, fabric, mapped, hold, &mut imports) {
                Ok((thread, import)) => {
                    let source_offset = fabric
                        .offset
                        .checked_add(read.source_offset)
                        .ok_or_else(|| copy_err("a span's source offset overflows".into()))?;
                    pieces.push((
                        thread,
                        Piece {
                            source: import,
                            source_offset,
                            ..read
                        },
                    ));
                    continue;
                }
                Err(message) => {
                    network.mark_fabric_unreachable(&source.endpoint);
                    tracing::warn!(
                        message,
                        endpoint = source.endpoint,
                        "a source's fabric handle did not import; using READ for subsequent \
                         transfers from this peer"
                    );
                }
            }
        }
        network
            .register_local(transport, mapped, hold.as_ref())
            .map_err(copy_err)?;
        let link = Link {
            source: source.end.clone(),
            destination: mapped.link_end(),
        };
        pieces.push((
            ThreadKey {
                link,
                runner: Runner::Network,
                path: Some(remote_path(transport)),
            },
            read,
        ));
    }
    Ok(pieces)
}

/// The copy thread and the source end of a move from `source`, which its host
/// exposed with the fabric handle `fabric`, into `destination`, copied over
/// the NVLink fabric by the copy engines of the destination's GPU, which
/// `hold` holds. Caller must confirm the host's calibration states a rate of
/// copies over the fabric into `destination`.
fn over_fabric(
    source: &Source,
    fabric: FabricExport,
    destination: &Mapping,
    hold: &Hold,
    imports: &mut HashMap<([u8; 64], DeviceId), Arc<Fabric>>,
) -> Result<(ThreadKey, End), String> {
    let LinkEnd::Remote { gpu: Some(gpu), .. } = &source.end else {
        return Err("a fabric handle names device storage".into());
    };
    let device = destination.device()?;
    // The destination's GPU context, which the import lives in.
    hold.session()?;
    let import = Arc::clone(
        imports
            .entry((fabric.handle.0, device))
            .or_insert_with(|| Arc::new(Fabric::new(fabric.handle.0, fabric.bytes, device))),
    );
    import.range()?;
    Ok((
        ThreadKey {
            link: Link {
                source: LinkEnd::Device { gpu: *gpu },
                destination: destination.link_end(),
            },
            runner: Runner::Device(device),
            path: Some(RemotePath::Fabric),
        },
        End::Fabric {
            import,
            _hold: hold.clone(),
        },
    ))
}

/// End the process after a device fault: its CUDA contexts are no longer
/// trusted. The Storage Server fails every task and starts another.
pub(super) fn fatal(what: &str, error: &dyn std::fmt::Display) -> ! {
    tracing::error!(%error, "the Transfer Server failed {what}; it ends");
    std::process::exit(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_combines_pre_copy_cap_with_throttle_halving_and_counts_triggers() {
        let t0 = Instant::now();
        let mut budget = Budget::new(t0);
        let bw = 1_000_000_000.0; // 1 GB/s
        let cap_bytes = 1_000_000.0; // 1 MB bucket

        // Drain the bucket with a 2 MB charge at pre-copy cap 0.5 -> deficit 1 MB -> 2 ms delay
        // at 0.5 GB/s, while a full-rate task (cap 1.0) on the same bucket sees 1 ms delay.
        budget.charge(2_000_000, bw, cap_bytes, t0, 0.5);
        let paced = budget.delay(bw, cap_bytes, t0, 0.5);
        assert!(
            (paced.as_secs_f64() - 0.002).abs() < 1e-6,
            "expected 2 ms delay at 0.5 share, got {paced:?}"
        );
        let full = budget.delay(bw, cap_bytes, t0, 1.0);
        assert!(
            (full.as_secs_f64() - 0.001).abs() < 1e-6,
            "expected 1 ms delay at 1.0 share, got {full:?}"
        );

        // Serving-step feedback halving lowers the shared budget and increments `halvings`.
        budget.change(Throttle::Halve, t0);
        assert_eq!(budget.halvings, 1);
        assert!((budget.effective_share(t0, 0.8) - 0.5).abs() < 1e-9);
        assert!((budget.effective_share(t0, 0.25) - 0.25).abs() < 1e-9);

        budget.change(Throttle::Halve, t0);
        assert_eq!(budget.halvings, 2);
        assert!((budget.effective_share(t0, 1.0) - 0.25).abs() < 1e-9);

        // Restoration grows share back toward 1.0 without clearing the halving trigger count.
        budget.change(Throttle::Restore, t0);
        let t_later = t0 + Duration::from_secs(1);
        assert!(budget.effective_share(t_later, 1.0) > 0.25);
        assert_eq!(budget.halvings, 2);
    }

    #[test]
    fn only_local_self_device_links_select_batched_sm_copy() {
        let g0 = LinkEnd::Device { gpu: [0; 16] };
        let g1 = LinkEnd::Device { gpu: [1; 16] };
        let dev = Runner::Device(DeviceId(0));

        // Intra-GPU D2D -> batched SM copy kernel.
        assert!(is_intra_gpu(&ThreadKey {
            link: Link {
                source: g0.clone(),
                destination: g0.clone(),
            },
            runner: dev,
            path: None,
        }));
        // Cross-GPU NVLink P2P -> hardware copy engines.
        assert!(!is_intra_gpu(&ThreadKey {
            link: Link {
                source: g0.clone(),
                destination: g1,
            },
            runner: dev,
            path: None,
        }));
        // H2D / D2H / remote fabric -> hardware copy engines.
        assert!(!is_intra_gpu(&ThreadKey {
            link: Link {
                source: LinkEnd::Host,
                destination: g0.clone(),
            },
            runner: dev,
            path: None,
        }));
        assert!(!is_intra_gpu(&ThreadKey {
            link: Link {
                source: g0.clone(),
                destination: g0,
            },
            runner: dev,
            path: Some(RemotePath::Fabric),
        }));
    }

    #[test]
    fn sm_copy_batch_slices_single_row_and_pitched_rows_to_row_bytes() {
        let lender = platform::Lender::new();
        let lease = |base: usize, len: usize| {
            // SAFETY: synthetic device range used only to verify descriptor address/length slicing
            // without submitting any GPU copy; `lender` outlives every lease in this test.
            unsafe { lender.lease_foreign(base as *mut std::ffi::c_void, len) }
        };
        let dst = lease(0x1000_0000, 1 << 20);
        let src = lease(0x2000_0000, 1 << 20);

        // A single-row batch over a larger backing lease must copy only `row_bytes`, not the
        // entire backing lease (regression: `rows == 1` skipped slicing during calibration).
        let single = sm_copy_batch(dst.clone(), src.clone(), 1, 65_536, 131_072, 131_072).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single.total_bytes(), 65_536);
        let single_descs = single.descriptors();
        assert_eq!(single_descs[0].dst, 0x1000_0000);
        assert_eq!(single_descs[0].src, 0x2000_0000);
        assert_eq!(single_descs[0].bytes, 65_536);

        // Multi-row strided batch advances each descriptor by its pitch.
        let pitched = sm_copy_batch(dst, src, 3, 256, 1024, 512).unwrap();
        assert_eq!(pitched.len(), 3);
        assert_eq!(pitched.total_bytes(), 768);
        let descs = pitched.descriptors();
        assert_eq!(descs[1].dst, 0x1000_0000 + 1024);
        assert_eq!(descs[1].src, 0x2000_0000 + 512);
        assert_eq!(descs[2].dst, 0x1000_0000 + 2048);
        assert_eq!(descs[2].src, 0x2000_0000 + 1024);
    }
}
