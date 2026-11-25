//! Shared scheduler protocol types, executor trait, error/message/output enums, step budget,
//! clock conversion, buffer-pool request overlap helpers, and doorbell relay.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use proto::config::{SchedulerConfig, Tuning};
use proto::report::SchedulerStats;
use proto::request::{Event, FinishReason, MigrationCause, RequestId};
use storage::QueuePair;
use storage::runtime::{self, GroupId, OwnerId};

use crate::batch::{Batch, BatchId, BatchOutput, Capacity, Numerics};

/// The tracing target of each step's trace line (`schedule.rs`, `mod.rs`).
pub(super) const STEPS: &str = "engine::scheduler::steps";

/// The executor of a scheduler's worker groups, as the scheduler drives it (BP §9 and §17, A1
/// to A4): the seam between the scheduler, which decides through the core's machines what each
/// batch computes and which pages each request holds, and the workers, which run the batches and
/// keep the device tables.
///
/// - `submit`: the batch's output arrives exactly once as [`Message::Output`]. Each call row of
///   a token batch ([`crate::batch::Row`]) is one row of a step the core launched
///   (`evoserve_core::serving::LaunchRow`): its request's slot on the group, its function, and
///   its rows in the batch's columns; a staged row (a prompt chunk) states its tokens' ids,
///   rotary positions and cache positions, a progress row continues at its slot's length on the
///   device. The runner derives the device row record `prepare_inputs` reads (`[rows, 6]`: slot,
///   first token, tokens, extent, a staged row's first draw and cache position, `u32::MAX` to
///   continue at the slot's length) from these columns alone.
/// - `map`: the device tables' only writer. A completion of the buffer pool that places, moves or
///   frees pages, with the request it responds (`None` for a completion that responds to no
///   request) and that request's number, is applied to `group`'s device tables before the
///   group's next batch launches, under `slot` (the slot row of the request's owner on that
///   group; `u32::MAX` for a completion that names no owner):
///   - `Attach` / `Attached`: the owner holds `slot`;
///   - `Grow` / `Place { owner, blocks }`: each new block `(class, position, pages)` is entered in
///     the owner's per-layer page tables of its class (an appended context: one page per layer
///     at the block's index; an overwritten one: its live page or the checkpoint column of the
///     block), writable;
///   - `Pin` / `Pinned { blocks }`: each shared block is entered read-only from block `at`;
///   - `Import` / `Imported { pages }` and `Replicate` / `Replicated { pages }`: the pages of a
///     handoff or a replica are entered at the positions the request names;
///   - `None` / `Move { id, page, to, after }`: once the batches `after` ended the page is copied
///     to `to` (`copy_pages`), every table entry naming it is repointed, and
///     `Request::Moved { id, ok, after }`, with the group's stamp, returns in
///     [`Message::Submit`];
///   - `None` / `Freed { pages }`: no table names these pages any more (the tables check it);
///   - `Copy` and the responses to a copy's `Finish` (`Loaded`, `Cloned`, `Duplicate`): as before,
///     the copy is queued, and its `Finish { copy, ok, after }` returns in [`Message::Submit`].
///
///   A table entry is a page's index in the device arena at its class's alignment, `u32::MAX`
///   for none; the per-layer tables are `[layers, slots + 1, width]`, the state tables
///   `[slots + 1, fields, columns]` (column 0 the live page). The executor writes no entry from
///   any other source.
/// - `stamp`: `Release`, `Detach`, `Commit`, `Lend`, `Replicate`, `Moved` and the
///   `Finish { ok: false }` that gives a copy up are applied to `group`'s device tables (the
///   entries a `Release` or a `Detach` names are cleared, the entry a `Commit` names is marked
///   read-only; a given-up copy joins no further batch and is dropped if it has not started),
///   stamped with the sequence of the last batch the group launched in their `after`, and every
///   one of them returns in [`Message::Submit`]. A given-up copy that has started is covered by
///   that stamp and gets no `Finish` of its own.
/// - A batch writes only entries that came from `Place` or `Cloned` and that no `Commit` has
///   marked, and a copy's destination is written only by that copy.
pub trait Executor: Send {
    /// Runs a batch on its group.
    fn submit(&self, batch: Batch);

    /// Applies a completion of the buffer pool to `group`'s device tables (the contract above),
    /// with the request it responds, if any.
    fn map(
        &self,
        group: GroupId,
        slot: u32,
        id: storage::runtime::RequestId,
        request: Option<storage::runtime::Request>,
        completion: storage::runtime::Completion,
    );

    /// Applies requests to `group`'s device tables and returns them stamped.
    fn stamp(&self, group: GroupId, requests: Vec<storage::runtime::Request>);
}

/// A fault of the schedule: what ends or unregisters the implementation that serves.
#[derive(Debug)]
pub enum Fault {
    /// The call failed through the registry: the module did not load, the instance trapped,
    /// violated a handle check, ran past fuel or epoch deadline, returned an error, or failed
    /// to decode.
    Package(registry::Error),
    /// The schedule returned a value the interface does not allow.
    Illegal(String),
    /// A ready request made no progress past the stall watchdog bound while a group had room.
    Stalled(RequestId),
    /// The model of the module did not open on the scheduler's thread, or its `next` failed or
    /// trapped.
    Model(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Package(error) => error.fmt(formatter),
            Self::Illegal(reason) => write!(formatter, "the schedule returned {reason}"),
            Self::Stalled(request) => {
                write!(
                    formatter,
                    "the schedule stalled ready request {} past starvation_timeout",
                    request.0
                )
            }
            Self::Model(error) => write!(formatter, "the model's `next`: {error}"),
        }
    }
}

impl std::error::Error for Fault {}

/// The engine's error: what ends a scheduler, fails a batch or refuses an operation.
#[derive(Debug)]
pub enum Error {
    /// The schedule faulted.
    Schedule(Fault),
    /// The executor failed a batch or its group.
    Executor(String),
    /// The buffer pool or the queue pair broke the interface, or responded to a request the
    /// scheduler chose from its own counts with a refusal.
    Storage(String),
    /// A request or an operation the scheduler refuses as stated.
    InvalidRequest(String),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(fault) => write!(formatter, "the schedule faulted: {fault}"),
            Self::Executor(message) => write!(formatter, "an executor failed: {message}"),
            Self::Storage(message) => write!(formatter, "the buffer pool failed: {message}"),
            Self::InvalidRequest(message) => write!(formatter, "invalid request: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// What reaches the scheduler's thread, on its one channel (vLLM's engine-core input queue).
///
/// The buffer pool's completions and capacity words are not messages: the thread reads them
/// from its queue pair at every pass of its loop. Every operation at a batch boundary (a policy
/// or kernel generation switch, sleep and wake, an expert commit, a cache flush) is the engine
/// sending `Pause`, doing its work once the reply arrives, and sending `Resume`.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a batch and its output travel once per batch, by value, as the message itself"
)]
pub enum Message {
    /// A request from the daemon, with the event window its consumer stated.
    AddRequest(proto::request::Request, std::num::NonZeroU32),
    /// A warm-up request of the engine (SD §3.2), with the event window it is scheduled under:
    /// served like a request from the daemon, under an id the scheduler gives it, with its events
    /// dropped ([`Scheduler::warm_up`]).
    WarmUp(Box<proto::request::GenerationRequest>, std::num::NonZeroU32),
    /// End a request: `Cancelled`, `Aborted`, or `Stop` when a handler ended the response early.
    Cancel(RequestId, FinishReason),
    /// The events of a request its consumer took: credit returned.
    Consumed(RequestId, u32),
    /// A submitted batch's output, from the executor, exactly once per batch.
    Output(Batch, Result<BatchOutput, Error>),
    /// From the executor: the requests a group's workers applied to its device block tables,
    /// each with the group's stamp, and the stamped `Finish` of each copy they ran.
    Submit(Vec<runtime::Request>),
    /// From the executor: a job of a worker group outside a batch, a `map` or a `stamp`, failed.
    /// The group's device block tables lack what the scheduler counts on, so it fails at once.
    Failed(Error),
    /// How the full pages of a request that imports a lend arrive, which the KV program chose
    /// for its [`Output::Handoff`].
    Path(RequestId, evoserve::kv::Path),
    /// Form no batch; the reply is sent once nothing is in flight.
    Pause(Sender<()>),
    Resume,
    /// Admit nothing new; running requests end or migrate for the cause by the deadline, and with
    /// no deadline every request held runs to its end, the queued ones admitted in their turn;
    /// with `true`, give device memory back by `Resize`. The reply is sent once no request
    /// remains.
    Drain(MigrationCause, Option<Instant>, bool, Sender<()>),
    /// What a schedule of this scheduler is instantiated over (`Preparation`): the reply,
    /// which another thread instantiates a schedule with beside serving.
    Prepare(Sender<super::package::Preparation>),
    /// The schedule a `Prepare`'s reply instantiated serves from the next step, the serving one
    /// kept; the reply is sent once it serves, and the serving schedule is untouched on failure.
    SetSchedule(Box<super::package::Prepared>, Sender<Result<(), Error>>),
    /// Serve the schedule the last `SetSchedule` replaced.
    RollbackSchedule(Sender<Result<(), Error>>),
    /// Drop the schedule kept for rollback.
    CommitSchedule,
    /// Key every block from the next batch on by the numerics the batches compute with from
    /// there: a generation's switch, its commit and its rollback, at a boundary of every
    /// scheduler (`Kv::renumber`). The reply is sent once the scheduler took them.
    Numerics(Numerics, Sender<()>),
    /// Form every batch from the next step on within what a kernel generation's graphs capture
    /// (`GraphLimits`): the generation of other graph options that switches, or the one a
    /// rollback serves again. The reply is sent once the scheduler took them.
    SetGraphs(Arc<GraphLimits>, Sender<()>),
    /// Wake an idle scheduler so it immediately takes a step and applies the latest [`Tuning`]
    /// snapshot (`report_period`, `kv_events`, `starvation_timeout`, `schedule_fuel`, etc.).
    Retune,
    /// Evict every cached block the scheduler knows of; the requests it holds keep theirs. The
    /// reply is sent once the evictions are submitted.
    Flush(Sender<()>),
    /// `Resize { region, units }` at the buffer pool, the region by its number; the reply, sent at
    /// its `Resized`, is the units the region reached, which a shrink and a grow may stop short of.
    Resize(u8, u32, Sender<u32>),
    /// `Resize { region, units }` at the buffer pool, the region by its number, which bounds the
    /// region to `units` as `Resize` does; the reply is sent once a `Resized` states that the
    /// region holds no more than `units`, which it reaches as the requests holding units past
    /// the bound let them go (`resize.rs`), with the units it holds then. A drain that ends the
    /// bound first is responded to with the units the region holds at that moment.
    Bound(u8, u32, Sender<u32>),
    /// Before a region (by number) gives back its units past `units`, as a generation update's
    /// room does, store to the host tier the cached blocks the shrink to `units` evicts that have
    /// no host copy, so a later prompt finds them there; the reply is sent, with the blocks
    /// demoted, once every store issued ended. A region of a class without a host tier, or a
    /// step whose values switch the tier off, demotes nothing.
    Demote(u8, u32, Sender<u32>),
    /// End every request the scheduler holds, aborted, and stop.
    Shutdown,
}

/// What leaves the scheduler's thread, on its one channel (vLLM's `EngineCoreOutputs`).
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a request's event and the statistics travel by value as the message itself"
)]
pub enum Output {
    /// Requests' events, to the daemon, each request's in the order they happened: every event
    /// one batch's output produced together, once all of its calls are applied ([`Scheduler`]'s
    /// `update`), and any other event as it happens.
    Events(Vec<(RequestId, Event)>),
    /// The statistics of the last second.
    Stats(SchedulerStats),
    /// The serving schedule faulted, with this fault, and the schedule it replaced serves again,
    /// or with none a fresh instance of it (SD §5.2 "Faults").
    ScheduleRolledBack(String),
    /// A batch computed non-finite logits for these requests.
    NumericalFault(BatchId, Vec<RequestId>),
    /// A region, by its number, and its units after a shrink of a drain.
    Shrunk(u8, u32),
    /// A request imports what a prefill replica lent: how its full pages arrive is the KV
    /// program's to choose, through the engine's Storage Server, and the engine responds with
    /// [`Message::Path`].
    Handoff(RequestId, evoserve::kv::Handoff),
    /// The scheduler stopped.
    Failed(Error),
}

/// What a kernel generation's graphs bound a scheduler's steps to (`Message::SetGraphs`): the
/// configuration a scheduler resolves against its groups, of the generation's batched tokens,
/// drafts and graph tiers ([`SchedulerConfig::of`]); each group's captured shapes under the
/// generation and the phases they serve, by the group's number; and the candidates a request may
/// ask for at a position.
/// A generation of other graph options switches every scheduler to its own, and a rollback to
/// the one the kept generation captured.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLimits {
    /// The scheduler configuration before it is lowered to the groups ([`resolved`]).
    pub config: SchedulerConfig,
    /// The shapes each group's workers captured, which replace its capacity's.
    pub buckets: Vec<(GroupId, Vec<crate::batch::Shape>)>,
    /// The functions each group's workers serve under the generation (`Capacity::functions`),
    /// which replace its capacity's: a generation of drafts serves `"verify"` where one of none
    /// serves `"decode"`.
    pub functions: Vec<(GroupId, BTreeMap<String, u32>)>,
    /// The most likely tokens a request may ask for at a position (`max_logprobs`).
    pub max_logprobs: u32,
}

/// What one step may assemble: the step values of the
/// snapshot the step began with, lowered to what the groups' workers captured.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Budget {
    /// The configuration revision the values are of, which the step's batches name.
    pub(crate) revision: u64,
    /// Tokens of the step.
    pub(crate) tokens: u32,
    /// Calls of the step.
    pub(crate) calls: usize,
    /// Prompt tokens one request prefills in the step, at most `tokens`.
    pub(crate) chunk: u32,
    /// Waiting requests before a submission is refused; unbounded when `None`.
    pub(crate) queued: Option<usize>,
    /// Whether the step reads and writes cached prefixes, where the group's cache does.
    pub(crate) prefix_caching: bool,
    /// Whether the step offloads pages to the host tier, where the group's cache does.
    pub(crate) host_tier: bool,
    /// The bytes the copies started with each of the step's batches move together over the
    /// batch's group, which the batch carries to every rank.
    pub(crate) copy_budget: u64,
    /// The state blocks a running request of a model that keeps a recurrent state holds: its
    /// live block, and in a deployment that speculates a block per token a verification
    /// evaluates (`crate::batch::cache::state_blocks`).
    pub(crate) state_blocks: u32,
}

impl Budget {
    /// The budget of a step under `tuning` within `ceilings`, for a scheduler resolved to
    /// `config`: a value the snapshot leaves unstated is the scheduler's own (the step's tokens:
    /// the widest captured prefill bucket's, else the longest sequence) or the step's tokens (the
    /// prefill chunk); the calls are at most the running requests; every value is at least one
    /// and at most what the workers captured.
    pub(crate) fn of(tuning: &Tuning, ceilings: &Ceilings, config: &SchedulerConfig) -> Self {
        let count = |value: NonZeroUsize| u32::try_from(value.get()).unwrap_or(u32::MAX);
        let resolved = u32::try_from(config.max_num_batched_tokens).unwrap_or(u32::MAX);
        let tokens = tuning
            .max_num_batched_tokens
            .map_or(resolved, count)
            .clamp(1, ceilings.tokens.max(1));
        let chunk = tuning
            .chunked_prefill_size
            .map_or(tokens, count)
            .clamp(1, tokens);
        let calls = tuning
            .max_batch
            .get()
            .min(ceilings.rows)
            .min(config.max_running_requests)
            .max(1);
        Self {
            revision: tuning.revision,
            tokens,
            calls,
            chunk,
            queued: tuning.max_queued_requests.map(NonZeroUsize::get),
            prefix_caching: tuning.prefix_caching,
            host_tier: tuning.host_tier,
            copy_budget: tuning.copy_budget,
            state_blocks: crate::batch::cache::state_blocks(
                u32::try_from(config.draft_tokens).unwrap_or(u32::MAX),
            ),
        }
    }
}

/// The `Migratable` a request leaves with for `cause`, naming no stored step: a preempted video
/// request's stored step is written into it when its `Save` is responded to.
pub(super) fn migratable(cause: MigrationCause) -> Event {
    Event::Migratable {
        cause,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend: None,
    }
}

/// The one value of `stated`, the statements of a scheduler's groups, that every group stating
/// one (a value other than the empty default) states; the empty default when none does, `None`
/// when two differ.
/// What a refusal of the identities of the weights that compute the encoder outputs names.
pub(super) const ENCODER_IDENTITIES: &str =
    "identities of the weights that compute their encoder outputs";

/// The refusal of what the scheduler's groups state differently, `what` naming it.
pub(super) fn differ(what: &str) -> Error {
    Error::InvalidRequest(format!("the scheduler's groups state different {what}"))
}

pub(super) fn agreed<'a, T>(stated: impl IntoIterator<Item = &'a T>) -> Option<T>
where
    T: Clone + Default + PartialEq + 'a,
{
    let empty = T::default();
    let mut stated = stated.into_iter().filter(|value| **value != empty);
    let first = stated.next().cloned().unwrap_or_default();
    stated.all(|other| *other == first).then_some(first)
}

/// The scheduler's one reading of the host's monotonic clocks, taken once per process, from
/// which every instant is placed: an `Instant` and the buffer pool's protocol clock in
/// nanoseconds at that instant (`storage::runtime::monotonic_nanos`).
fn clocks() -> (Instant, u64) {
    static ORIGIN: OnceLock<(Instant, u64)> = OnceLock::new();
    *ORIGIN.get_or_init(|| (Instant::now(), storage::runtime::monotonic_nanos()))
}

/// `span` in whole nanoseconds, saturating.
fn nanos(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

/// Nanoseconds of the host's monotonic clock at `at`: the clock of `Cached::last_used` and of a
/// `Prefetch`'s deadline, which the buffer pool compares with its own reading of the clock in
/// its own process (`storage::runtime::Request::Prefetch`). A package is lent instants on the
/// base's clock instead ([`base_nanos`]).
pub(super) fn monotonic_nanos(at: Instant) -> u64 {
    let (origin, monotonic) = clocks();
    if at >= origin {
        monotonic.saturating_add(nanos(at - origin))
    } else {
        monotonic.saturating_sub(nanos(origin - at))
    }
}

/// The instant `monotonic` ([`monotonic_nanos`]) on the base's clock, nanoseconds since the UNIX
/// epoch (`registry::clock`): what a schedule is lent of a block's last use.
pub(super) fn base_nanos(monotonic: u64) -> u64 {
    let (origin, at) = clocks();
    let instant = if monotonic >= at {
        origin.checked_add(Duration::from_nanos(monotonic - at))
    } else {
        origin.checked_sub(Duration::from_nanos(at - monotonic))
    };
    instant.map_or(0, registry::clock::at)
}

/// The base's clock, in seconds since the Unix epoch, at the instant `at` (SD §7.2 "Timestamps
/// of `Scheduled`", `S/clock.rs:39`).
pub(super) fn unix_secs(at: Instant) -> f64 {
    registry::clock::at(at) as f64 / 1e9
}

/// The owner a request names.
pub(super) fn owner_of(request: &runtime::Request) -> Option<OwnerId> {
    match request {
        runtime::Request::Attach { owner, .. }
        | runtime::Request::Detach { owner, .. }
        | runtime::Request::Allocate { owner, .. }
        | runtime::Request::Pin { owner, .. }
        | runtime::Request::Release { owner, .. }
        | runtime::Request::Commit { owner, .. }
        | runtime::Request::Clone { owner, .. }
        | runtime::Request::Lend { owner, .. }
        | runtime::Request::Import { owner, .. }
        | runtime::Request::Load { owner, .. }
        | runtime::Request::Save { owner, .. }
        | runtime::Request::Restore { owner, .. }
        | runtime::Request::Replicate { owner, .. } => Some(*owner),
        _ => None,
    }
}

/// Whether two requests name a common entry of one owner's tables.
pub(super) fn overlap(one: &runtime::Request, other: &runtime::Request) -> bool {
    let (Some(one), Some(other)) = (span(one), span(other)) else {
        return false;
    };
    one.0 == other.0
        && one
            .1
            .zip(other.1)
            .is_none_or(|(class, other)| class == other)
        && one.2.start < other.2.end
        && other.2.start < one.2.end
}

/// The entries a request names: its owner, the class (`None` for every class) and the
/// positions. A `Lend` and a `Detach` name every entry of their owner.
pub(super) fn span(request: &runtime::Request) -> Option<(OwnerId, Option<u8>, Range<u32>)> {
    let positions = |at: u32, count: usize| {
        let count = u32::try_from(count).unwrap_or(u32::MAX);
        at..at.saturating_add(count)
    };
    match request {
        runtime::Request::Allocate {
            owner,
            class,
            at,
            count,
            ..
        }
        | runtime::Request::Release {
            owner,
            class,
            at,
            count,
            ..
        } => Some((*owner, Some(*class), positions(*at, *count as usize))),
        runtime::Request::Pin {
            owner,
            class,
            at,
            keys,
        }
        | runtime::Request::Load {
            owner,
            class,
            at,
            keys,
        } => Some((*owner, Some(*class), positions(*at, keys.len()))),
        runtime::Request::Commit {
            owner, class, at, ..
        }
        | runtime::Request::Clone {
            owner, class, at, ..
        }
        | runtime::Request::Replicate {
            owner, class, at, ..
        } => Some((*owner, Some(*class), positions(*at, 1))),
        runtime::Request::Lend { owner, .. } | runtime::Request::Detach { owner, .. } => {
            Some((*owner, None, 0..u32::MAX))
        }
        _ => None,
    }
}

/// The stamps of a request that carries them.
pub(super) fn stamps_of(request: &mut runtime::Request) -> Option<&mut runtime::Stamps> {
    match request {
        runtime::Request::Detach { after, .. }
        | runtime::Request::Release { after, .. }
        | runtime::Request::Commit { after, .. }
        | runtime::Request::Lend { after, .. }
        | runtime::Request::Finish { after, .. }
        | runtime::Request::Replicate { after, .. } => Some(after),
        _ => None,
    }
}

pub(super) fn storage_error(error: storage::Error) -> Error {
    Error::Storage(error.to_string())
}

/// Forwards the rings of a scheduler's doorbell to its loop ([`Scheduler::run`]).
///
/// The loop waits on its inbox, a channel, and the doorbell is a descriptor, which a channel
/// cannot be waited on together with. The relay's thread blocks on the doorbell, takes each
/// ring and sends it on a channel of its own, which the loop waits on beside its inbox; rings
/// the loop has not taken yet coalesce into one. The thread ends when the relay is dropped:
/// it waits on its end of a socket pair beside the doorbell, whose other end the relay holds.
pub(super) struct Relay {
    /// One message per ring the loop has not taken yet, at most one.
    pub(super) rings: Receiver<()>,
    /// Closing it ends the thread.
    stop: std::os::unix::net::UnixStream,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Relay {
    /// Starts the relay of `queue`'s doorbell.
    ///
    /// # Errors
    ///
    /// Fails when the doorbell cannot be duplicated, the socket pair made, or the thread
    /// started.
    pub(super) fn start(queue: &QueuePair) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd as _;

        let doorbell = queue.doorbell().try_clone_to_owned()?;
        let (stop, stopped) = std::os::unix::net::UnixStream::pair()?;
        let (ring, rings) = crossbeam_channel::bounded(1);
        let thread = std::thread::Builder::new()
            .name("scheduler-doorbell".into())
            .spawn(move || {
                let mut count = [0_u8; 8];
                loop {
                    let mut descriptors = [
                        libc::pollfd {
                            fd: doorbell.as_raw_fd(),
                            events: libc::POLLIN,
                            revents: 0,
                        },
                        libc::pollfd {
                            fd: stopped.as_raw_fd(),
                            events: libc::POLLIN,
                            revents: 0,
                        },
                    ];
                    // SAFETY: poll borrows this live array only for the call.
                    let polled = unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) };
                    if polled < 0 {
                        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                        {
                            continue;
                        }
                        return;
                    }
                    // The relay's end closed: the scheduler stopped.
                    if descriptors[1].revents != 0 {
                        return;
                    }
                    if descriptors[0].revents & libc::POLLIN != 0 {
                        // SAFETY: an eventfd read of its eight-byte counter into a live buffer,
                        // which resets it; the descriptor is non-blocking.
                        unsafe { libc::read(doorbell.as_raw_fd(), count.as_mut_ptr().cast(), 8) };
                        // A full channel already holds a ring the loop has not taken.
                        let _ = ring.try_send(());
                    }
                }
            })?;
        Ok(Self {
            rings,
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        // Closing the relay's end of the socket pair ends the thread's poll.
        let _ = self.stop.shutdown(std::net::Shutdown::Both);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// States a step of the scheduler of data-parallel rank `scheduler` on the step trace
/// (`STEPS`): `ready`, the running requests ready and with room before the policy was
/// asked ([`Scheduler::ready_with_room`]); `responded`, whether the policy decided the step (one
/// that faulted decided nothing, and its step is rolled back or fails); the batches the step
/// `formed`; and each region's view as [`Kv::observed`] states it.
/// `tools/verification/scheduler/scripts/steps.py` reads these records and checks them against
/// the scheduler's model: a step that finds a request ready and with room, and whose policy
/// decided it, forms a batch; a stale view counts no unit beyond the buffer pool's word; and a
/// `Full` leaves its region's view stale.
pub(super) fn trace_view(
    (scheduler, step): (u32, u64),
    (ready, responded): (usize, bool),
    view: &str,
    batches: &[Batch],
) {
    tracing::debug!(
        target: STEPS,
        scheduler,
        step,
        ready,
        responded,
        formed = batches.len(),
        regions = view,
        "a step's readiness and view of capacity"
    );
}

/// What a scheduler's groups bound its steps to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceilings {
    /// Tokens of one step, and of one prefill chunk: the widest prefill bucket the workers
    /// captured; `u32::MAX` when they captured none, and nothing binds.
    pub tokens: u32,
    /// Calls of one step: the largest bucket's rows; `usize::MAX` when none binds.
    pub rows: usize,
}

/// The ceilings of a scheduler whose workers captured the buckets of `capacities`: the step's
/// tokens and a prefill chunk at most the widest prefill bucket's tokens, its calls at most the
/// largest bucket's rows. A bound no captured bucket states (no group captured a prefill, or any,
/// bucket: no such batch is formed) does not bind.
pub fn ceilings<'a>(capacities: impl IntoIterator<Item = &'a Capacity>) -> Ceilings {
    let buckets: Vec<&crate::batch::Shape> = capacities
        .into_iter()
        .flat_map(|capacity| &capacity.buckets)
        .collect();

    let tokens = buckets
        .iter()
        .filter(|shape| shape.is_prefill())
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX);
    let rows = buckets
        .iter()
        .map(|shape| shape.rows as usize)
        .max()
        .unwrap_or(usize::MAX);

    Ceilings { tokens, rows }
}
