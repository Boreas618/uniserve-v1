//! The queue-pair executor: the scheduler's end of its queue pair with the buffer pool, which
//! writes the requests the serving machine's effects state into the submission queue, reads the
//! completions, and hands each completion that places, moves or frees pages to the workers' device
//! tables ([`Executor::map`]) before the scheduler applies it.
//!
//! It decides nothing of what a request holds: every request it writes is an effect of
//! `hlse_core::serving::Serving` (or the allocator's answer to the pool's question), and
//! every completion it reads goes back to the scheduler. What it keeps is the queue pair's own
//! protocol:
//!
//! - **Stamps**: a `Release`, `Commit` or `Detach` is first applied to the device tables of the
//!   owner's group, which stamps it with the sequence of the last batch the group launched
//!   ([`Executor::stamp`]); it is written once the stamped copy returns ([`Pair::stamped`]). Every
//!   later request of the same owner waits behind it, so the pool takes one owner's requests in the
//!   order the machine stated them; a later request the workers stamp too goes to its own stamp at
//!   once while nothing else waits behind the owner's last, since a group's stamps return in the
//!   order they were asked. A step's end thus stamps the commits and releases of its blocks
//!   together, in one call per group, rather than one round trip through the workers each: a long
//!   prompt's chunk commits hundreds of blocks, and its owner's next `Grow` waits behind them.
//! - **Growth before release**: a `Release` or `Lend` of an owner one of whose `Grow`s is
//!   unanswered waits, with every later request of the owner, until that `Grow`'s completion was
//!   read ([`Pair::post`]). The pool takes a `Grow` across its allocator's questions and may take
//!   a later request meanwhile, and the executor applies a stamped request to its tables when it
//!   stamps it: without the wait, a release of a block the `Grow` places would reach the pool and
//!   the device tables before the placement does. A `Detach` waits for no `Grow`, and takes the
//!   requests waiting before it along: it takes every entry of its owner back, and a completion
//!   of a detached owner is never mapped (**Forgotten owners**). The pool answers a `Detach` as
//!   it takes it, and frees the owner's slot row once the group's `completed` word passed the
//!   stamps it carries: the scheduler attaches no owner to that row until the `Detach` is
//!   answered and the batches of those stamps returned (`Scheduler::retiring`).
//! - **A step's growth**: the `Grow`s of one step on one group leave as one request of every
//!   item whose owner waits for nothing ([`Pair::submit_grows`]): the pool asks its allocator one
//!   question for the step's pages instead of one per row, and the request stays outstanding
//!   until each item's `Place` or `Shortage` was read ([`Pair::next_completion`]).
//! - **Room**: a request is written only while the completion queue has room for the response of
//!   every request outstanding and its own ([`Pair::post`]); its number is drawn as it is written,
//!   so numbers rise in the order the pool takes them.
//! - **Slots**: a completion that gives entries is passed to the executor under its owner's slot
//!   row, which the owner's `Attached` states; one read before that `Attached` waits for it
//!   ([`Pair::next_completion`]).
//! - **Forgotten owners**: a completion that gives entries to an owner whose `Detach` was submitted
//!   is dropped, since the `Detach` takes every entry of the owner back.
//! - **Superseded entries**: an executor's tables take a release's entries away when they stamp
//!   it, and enter a completion's when it is read. A completion read after a later request of
//!   its owner took some of its positions away (a `Release` of them, a `Lend` or a `Detach`)
//!   enters none of those positions, which the owner no longer holds: the rest of it is entered
//!   ([`Pair::map`]).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::os::fd::{AsRawFd as _, BorrowedFd};
use std::time::{Duration, Instant};

use storage::queue::Lane;
use storage::runtime::{self, Completion, GroupId, OwnerId, Page};
use storage::{Interest, QueuePair, Signals};

const fn lane_index(lane: Lane) -> usize {
    match lane {
        Lane::Hot => 0,
        Lane::Cold => 1,
    }
}

use super::types::{Error, GrowItem, Relay, stamps_of, storage_error};
use super::{Executor, LENGTH_WORD, Mapping};

/// Outcome of blocking on the queue pair's doorbell while outside [`super::Scheduler::run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitOutcome {
    /// The buffer pool published at least one completion after `seen`.
    Ready,
    /// The buffer pool closed the doorbell peer without publishing a completion.
    Closed,
    /// The caller's cancel descriptor fired or the enclosing host slot began shutting down.
    Cancelled,
    /// The optional wait deadline elapsed before a completion arrived.
    TimedOut,
}

/// The slot row no owner holds: a completion that names no owner is mapped under it.
pub(super) const NO_SLOT: u32 = u32::MAX;

/// One owner the scheduler attached: its group and, once its `Attached` is read, its slot row.
#[derive(Clone, Copy, Debug)]
struct Owner {
    group: GroupId,
    slot: Option<u32>,
}

/// A request handed to the executor for its group's stamp: its owner and the owner's group, the
/// request, and the requests of its owner submitted after it, which wait behind it (each paired
/// with whether it requires worker stamping when released).
#[derive(Debug)]
struct Stamping {
    /// The owner the request acts for; `None` for the give-up of a store's copy, which names none.
    owner: Option<OwnerId>,
    group: GroupId,
    request: runtime::Request,
    following: Vec<(runtime::Request, bool)>,
}

/// The size of a context class's block as the completion bounds read it: the pages of one block,
/// and for an appended context the positions a block holds.
#[derive(Clone, Copy, Debug)]
pub(super) struct ClassShape {
    pub(super) pages: usize,
    pub(super) positions: Option<u32>,
}

/// The scheduler's end of its queue pair.
pub(super) struct Pair {
    queue: QueuePair,
    /// Requests waiting to be written, partitioned by `[Lane::Hot, Lane::Cold]` so full cold
    /// maintenance rings never head-of-line block hot step requests.
    held: [Vec<runtime::Request>; 2],
    /// Requests passed to the executor for a stamp, by the number they wait under.
    stamping: BTreeMap<u64, Stamping>,
    /// FIFO index of `stamping` keys bucketed by `owner_of(&request)` so [`Pair::stamped`]
    /// matches returned requests in O(1) amortized instead of scanning every in-flight stamp.
    stamping_by_owner: HashMap<Option<OwnerId>, VecDeque<u64>>,
    /// Requests queued for each group's stamp, passed to the executor in one call per group
    /// before any `map`, after every message and at the end of every step ([`Pair::flush`]).
    pending_stamps: Vec<(GroupId, Vec<runtime::Request>)>,
    /// The pages of each group's arenas the pool stated free since the last [`Pair::flush`],
    /// which passes them to the executor as one `Freed` per group: the pool frees the pages of
    /// a region it reclaims one completion each, and a rank's tables take them as one job.
    pending_freed: Vec<(GroupId, Vec<Page>)>,
    /// Every request written whose completion has not been read, by its number: the owner it
    /// acts for, the request, the bytes of its lane's completion queue its response may take, and
    /// the lane it was submitted on.
    outstanding: HashMap<u64, (Option<OwnerId>, runtime::Request, usize, Lane)>,
    /// Per outstanding `Grow` of more than one item, by its number, the owners of the items whose
    /// `Place` or `Shortage` was not read yet: the pool responds to each item on its own, and an
    /// owner whose item was answered waits for the `Grow` no more.
    unanswered_items: HashMap<u64, Vec<OwnerId>>,
    /// The counter every number of the pair is drawn from; starts at 1, since the pool takes only
    /// numbers above every one it took and 0 is the number of what responds to no request.
    next_submission: u64,
    /// Every owner attached and not detached.
    owners: HashMap<OwnerId, Owner>,
    /// Completions that give entries read before their owner's `Attached`, in the order read.
    unmapped: HashMap<OwnerId, Vec<(runtime::RequestId, runtime::Request, Completion)>>,
    /// Per arena (by number), the group whose device tables its pages are entered in.
    arenas: HashMap<u32, GroupId>,
    /// Per context class, its block's shape; `None` for a class that is no context.
    classes: Vec<Option<ClassShape>>,
    /// The moves the pool asked for and the executor was not passed yet, in the pool's order
    /// (the allocator's `migrate` order), each with the group of its page's arena.
    moves: VecDeque<(GroupId, u64, Completion)>,
    /// `Evict`s and `Resize`s waiting for the requests that were being stamped when they were
    /// submitted, and for the owners whose releases then waited for their growth
    /// ([`Pair::behind_grows`]): an eviction reaches the pool after every release submitted
    /// before it, so a block a request just gave up is evicted rather than refused as still held.
    /// Each carries the lane it is written on once ready: a shortage eviction or a target goes to
    /// [`Lane::Hot`], a maintenance eviction to [`Pair::cold_evicts`].
    behind_stamps: Vec<(Vec<u64>, Vec<OwnerId>, runtime::Request, Lane)>,
    /// Maintenance `Evict`s ([`Pair::submit_maintenance_evicts`]) whose stamps and growth ahead
    /// were settled, waiting for the cross-lane fence before they are held on [`Lane::Cold`]: the
    /// pool reads the two lanes independently, so the order a single lane gives a hot eviction
    /// does not hold here. Each waits first until every hot request submitted ahead of it was
    /// written (its fence is then the next submission number), then until every written request
    /// that takes entries away (`Release`, `Lend`, `Detach`) numbered below its fence was
    /// answered: the pool then took those give-ups before it reads the eviction.
    cold_evicts: Vec<(Option<u64>, runtime::Request)>,
    /// Per owner, its group and its requests from the first that gives up blocks (`Release`,
    /// `Lend`) submitted while a `Grow` of the owner was unanswered, in order (each paired with
    /// whether it requires worker stamping): they wait until no `Grow` of the owner submitted
    /// before them is held or outstanding ([`Pair::post`]), or until the owner's `Detach`.
    behind_grows: HashMap<OwnerId, (GroupId, Vec<(runtime::Request, bool)>)>,
    /// The owner whose pages each clone's copy fills, by the number of its `Clone`: the copy's
    /// `Finish` names that number, and its answer enters the filled pages under the owner's slot.
    filling: HashMap<u64, OwnerId>,
    /// The requests written that take entries of an owner away (a `Release`'s positions, or every
    /// position of a `Lend` or a `Detach`), each with the number it was written under, kept while
    /// a completion that gives the owner entries and was submitted before it may still be read
    /// (**Superseded entries**).
    given_up: Vec<GivenUp>,
    /// Every copy the executor was passed and whose `Finish` was not answered, by the number of
    /// the request its `Copy` responds to: the group whose workers carry it out, the owner whose
    /// pages it fills (none for a store), and its optional bound, past which it is given up
    /// ([`Pair::give_up_late_copies`]).
    copies: HashMap<u64, (GroupId, Option<OwnerId>, Option<Instant>)>,
    /// The time the bounds of copies are read on, as the scheduler last stated it, and the
    /// optional timeouts a copy's bound is set from: `prefetch_timeout_base`, and
    /// `prefetch_timeout_per_ki_token` for every 1024 tokens it moves ([`Pair::set_bounds`]).
    bounds: (Instant, Option<Duration>, Option<Duration>),
    /// The submission lane that produced the most recent non-unsolicited completion returned by
    /// [`Pair::next_completion`], used by callers whose queue spans both lanes (e.g. hot waiting
    /// `Request::List` vs. cold background `relist_shrunk`) to correlate out-of-order completions.
    last_completion_lane: Option<Lane>,
}

/// A written request that takes entries of `owner` away: the positions `[from, to)` of class
/// `class`, or every position of the owner (`None`), and the number it was written under.
#[derive(Clone, Copy, Debug)]
struct GivenUp {
    owner: OwnerId,
    positions: Option<(u8, u32, u32)>,
    number: u64,
}

/// The positions a request takes away from its owner: a `Release`'s, or every one of a `Lend`
/// or a `Detach` (`Some(None)`); `None` for a request that takes none away.
fn taken_away(request: &runtime::Request) -> Option<Option<(u8, u32, u32)>> {
    match request {
        runtime::Request::Release {
            class, at, count, ..
        } => Some(Some((*class, *at, at.saturating_add(*count)))),
        runtime::Request::Lend { .. } | runtime::Request::Detach { .. } => Some(None),
        _ => None,
    }
}

/// The request of `owner`'s item of the `Grow` `request`: the same step's growth of that owner
/// alone. `None` when `request` is no `Grow` or grows no such item.
fn item_of(request: &runtime::Request, owner: OwnerId) -> Option<runtime::Request> {
    let runtime::Request::Grow {
        group,
        stamp,
        items,
    } = request
    else {
        return None;
    };
    let item = items.iter().find(|(of, _)| *of == owner)?;
    Some(runtime::Request::Grow {
        group: *group,
        stamp: *stamp,
        items: vec![item.clone()],
    })
}

/// Whether the positions `taken` (a request's, as [`taken_away`] states them) name position `at`
/// of class `class`.
fn names(taken: Option<(u8, u32, u32)>, class: u8, at: u32) -> bool {
    taken.is_none_or(|(of, from, to)| of == class && from <= at && at < to)
}

/// A completion as the scheduler applies it: the number and request it responds (number 0 and
/// no request for one the pool wrote of its own: `Upcall`, `Move`, `Freed`), and the completion.
pub(super) type Response = (runtime::RequestId, Option<runtime::Request>, Completion);

impl Pair {
    /// The end `queue`, whose arenas are those of `arenas` (each with the group whose tables
    /// enter its pages) and whose context classes have the block shapes `classes`.
    pub(super) fn new(
        queue: QueuePair,
        arenas: HashMap<u32, GroupId>,
        classes: Vec<Option<ClassShape>>,
    ) -> Self {
        Self {
            queue,
            held: [Vec::new(), Vec::new()],
            stamping: BTreeMap::new(),
            stamping_by_owner: HashMap::new(),
            pending_stamps: Vec::new(),
            pending_freed: Vec::new(),
            outstanding: HashMap::new(),
            unanswered_items: HashMap::new(),
            next_submission: 1,
            owners: HashMap::new(),
            unmapped: HashMap::new(),
            arenas,
            classes,
            moves: VecDeque::new(),
            behind_stamps: Vec::new(),
            cold_evicts: Vec::new(),
            behind_grows: HashMap::new(),
            filling: HashMap::new(),
            given_up: Vec::new(),
            copies: HashMap::new(),
            bounds: (Instant::now(), None, None),
            last_completion_lane: None,
        }
    }

    /// The lane on which the most recent completion returned by [`Pair::next_completion`] was
    /// originally submitted (`None` for unsolicited pool messages).
    pub(super) fn last_completion_lane(&self) -> Option<Lane> {
        self.last_completion_lane
    }

    fn push_held(&mut self, request: runtime::Request) {
        self.held[lane_index(Lane::Hot)].push(request);
    }

    fn held_iter(&self) -> impl Iterator<Item = &runtime::Request> {
        self.held[0].iter().chain(self.held[1].iter())
    }

    /// States the time copies' bounds are read on and the timeouts they are set from, before
    /// the completions of a step are read.
    pub(super) fn set_bounds(
        &mut self,
        now: Instant,
        base: Option<Duration>,
        per_ki_token: Option<Duration>,
    ) {
        self.bounds = (now, base, per_ki_token);
    }

    /// The bound of a copy that moves `tokens` tokens, from the time last stated.
    fn bound_of(&self, tokens: u32) -> Option<Instant> {
        let (now, base, per_ki_token) = self.bounds;
        proto::config::SchedulerConfig::copy_timeout_for(base, per_ki_token, tokens)
            .map(|timeout| now + timeout)
    }

    /// The tokens a copy of `keys` of context class `class` moves (a block's positions each),
    /// or, for a copy that names no class (a store's), each key at the largest block any
    /// appended class holds.
    fn copy_tokens(&self, class: Option<u8>, keys: usize) -> u32 {
        let positions = match class {
            Some(class) => self
                .classes
                .get(usize::from(class))
                .and_then(|shape| shape.as_ref()?.positions)
                .unwrap_or(0),
            None => self
                .classes
                .iter()
                .filter_map(|shape| shape.as_ref()?.positions)
                .max()
                .unwrap_or(0),
        };
        u32::try_from(keys)
            .unwrap_or(u32::MAX)
            .saturating_mul(positions)
    }

    /// Records the copy that responded to request `id` with `Copy`, carried out by `group`'s
    /// workers for `owner`, with its bound.
    fn track_copy(
        &mut self,
        id: runtime::RequestId,
        group: GroupId,
        owner: Option<OwnerId>,
        tokens: u32,
    ) {
        let bound = self.bound_of(tokens);
        self.copies.insert(id.0, (group, owner, bound));
    }

    /// Gives up the copy that responded to request `copy` with a `Finish { copy, ok: false }`
    /// stamped by its group's workers, which drop it if it has not started (one `Finish` ends a
    /// copy: a give-up crossing the workers' own is discarded). The pool's answer to the
    /// `Finish` is the copy's result, which the scheduler takes as for any failed copy.
    fn give_up_copy(&mut self, copy: runtime::RequestId, group: GroupId, owner: Option<OwnerId>) {
        self.copies.remove(&copy.0);
        let give_up = runtime::Request::Finish {
            copy,
            ok: false,
            after: Vec::new(),
        };
        self.hand(owner, group, give_up);
    }

    /// Gives up every copy whose bound passed by the time last stated (`kv_cache_config`'s
    /// prefetch timeouts): a stuck copy holds its request no longer.
    pub(super) fn give_up_late_copies(&mut self) -> usize {
        let now = self.bounds.0;
        let late: Vec<(u64, GroupId, Option<OwnerId>)> = self
            .copies
            .iter()
            .filter(|(_, (_, _, bound))| bound.is_some_and(|due| due <= now))
            .map(|(&copy, &(group, owner, _))| (copy, group, owner))
            .collect();
        for &(copy, group, owner) in &late {
            tracing::warn!(
                copy,
                group = group.0,
                "a copy passed its bound: it is given up"
            );
            self.give_up_copy(runtime::RequestId(copy), group, owner);
        }
        late.len()
    }

    /// The earliest bound of a copy still carried out, for the loop's wake-up.
    pub(super) fn copy_due(&self) -> Option<Instant> {
        self.copies
            .values()
            .filter_map(|(_, _, bound)| *bound)
            .min()
    }

    /// Starts the doorbell relay forwarding queue-pair wakeups to the scheduler loop.
    pub(super) fn start_relay(&self) -> std::io::Result<Relay> {
        Relay::start(&self.queue)
    }

    /// Reads the buffer pool's current signal word.
    pub(super) fn signals(&self) -> Signals {
        self.queue.signals()
    }

    /// Arms the queue pair's doorbell for `interest` relative to `seen`, returning whether the
    /// scheduler may park immediately (`true`) or must take another pass (`false`).
    pub(super) fn arm(&self, interest: Interest, seen: Signals) -> bool {
        self.queue.arm(interest, seen)
    }

    /// Blocks until the pool publishes a completion after `seen`, `cancel_fd` becomes readable or
    /// closes, the enclosing host slot begins shutting down, `deadline` elapses, or the pool
    /// closes the doorbell: the wait of a scheduler that is not running its loop yet.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when polling the doorbell descriptor fails.
    pub(super) fn wait(
        &self,
        seen: Signals,
        cancel_fd: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<WaitOutcome, Error> {
        loop {
            if crate::process::control::host::epoch_shutting_down() {
                return Ok(WaitOutcome::Cancelled);
            }
            if !self.queue.arm(Interest::RECORDS, seen) {
                return Ok(WaitOutcome::Ready);
            }
            if crate::process::control::host::epoch_shutting_down() {
                self.queue.disarm();
                return Ok(WaitOutcome::Cancelled);
            }
            if deadline.is_some_and(|bound| Instant::now() >= bound) {
                self.queue.disarm();
                return Ok(WaitOutcome::TimedOut);
            }

            let mut fds = [
                libc::pollfd {
                    fd: self.queue.doorbell().as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: cancel_fd.map_or(-1, |fd| fd.as_raw_fd()),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let count = if cancel_fd.is_some() { 2 } else { 1 };
            let polled = service::wait_until(&mut fds[..count], deadline);
            self.queue.disarm();
            self.queue.drain();
            if let Err(error) = polled {
                return Err(Error::Storage(format!(
                    "polling the queue pair doorbell failed: {error}"
                )));
            }
            if count == 2
                && fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)
                    != 0
            {
                return Ok(WaitOutcome::Cancelled);
            }
            if fds[0].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
                if !self.queue.arm(Interest::RECORDS, seen) {
                    return Ok(WaitOutcome::Ready);
                }
                self.queue.disarm();
                return Ok(WaitOutcome::Closed);
            }
        }
    }

    /// Disarms the queue pair's doorbell after waking.
    pub(super) fn disarm(&self) {
        self.queue.disarm();
    }

    /// Whether the pool owes a response to a written request.
    pub(super) fn owes(&self) -> bool {
        !self.outstanding.is_empty()
    }

    /// Whether an `Evict` waits to be written, behind releases or in order, or for its response.
    pub(super) fn evicting(&self) -> bool {
        let evict = |request: &runtime::Request| matches!(request, runtime::Request::Evict { .. });
        self.held_iter().any(evict)
            || !self.cold_evicts.is_empty()
            || self
                .behind_stamps
                .iter()
                .any(|(_, _, request, _)| evict(request))
            || self
                .outstanding
                .values()
                .any(|(_, request, _, _)| evict(request))
    }

    /// Whether any unsent `Request::Evict` is still held locally (in either lane's held queue,
    /// waiting behind pending stamps, or waiting for the cold lane's fence).
    pub(super) fn has_held_evicts(&self) -> bool {
        let evict = |request: &runtime::Request| matches!(request, runtime::Request::Evict { .. });
        self.held_iter().any(evict)
            || !self.cold_evicts.is_empty()
            || self
                .behind_stamps
                .iter()
                .any(|(_, _, request, _)| evict(request))
    }

    /// Removes keys matching `cancel` from unsent `Request::Evict` records still held locally in
    /// either lane's held queue, behind pending stamps, or behind the cold lane's fence, dropping
    /// records whose key list becomes empty.
    ///
    /// Called when a catalogue listing or commit re-learns live keys so a stale unsent `Evict`
    /// queued before the listing cannot destroy a block `Serving` now considers live.
    pub(super) fn cancel_held_evicts(&mut self, mut cancel: impl FnMut(&storage::Key) -> bool) {
        for lane_held in &mut self.held {
            lane_held.retain_mut(|request| {
                if let runtime::Request::Evict { keys } = request {
                    keys.retain(|key| !cancel(key));
                    !keys.is_empty()
                } else {
                    true
                }
            });
        }
        self.behind_stamps.retain_mut(|(_, _, request, _)| {
            if let runtime::Request::Evict { keys } = request {
                keys.retain(|key| !cancel(key));
                !keys.is_empty()
            } else {
                true
            }
        });
        self.cold_evicts.retain_mut(|(_, request)| {
            if let runtime::Request::Evict { keys } = request {
                keys.retain(|key| !cancel(key));
                !keys.is_empty()
            } else {
                true
            }
        });
    }

    /// The groups with moves waiting for a step to start them.
    pub(super) fn moving_groups(&self) -> impl Iterator<Item = GroupId> + '_ {
        self.moves.iter().map(|(group, ..)| *group)
    }

    /// Maximum keys per `Request::Store` so both the request and its `Completion::Copy` response
    /// fit comfortably within a quarter of the queue ring, derived from `storage::runtime::wire`.
    pub(super) fn max_store_keys(&self) -> usize {
        let pages = self.max_class_pages();
        let overhead = runtime::wire::framed_record_bytes(
            usize::MAX,
            runtime::wire::max_store_copy_payload(0, pages),
        );
        let per_key = runtime::wire::max_store_copy_payload(1, pages)
            .saturating_sub(runtime::wire::max_store_copy_payload(0, pages));
        let budget = self.ring() / 4;
        budget
            .saturating_sub(overhead)
            .checked_div(per_key)
            .unwrap_or(1)
            .max(1)
    }

    /// Maximum keys per `Request::Pin` on `class` so both the request and its `Completion::Pinned`
    /// response fit comfortably within a quarter of the queue ring, derived from
    /// `storage::runtime::wire`.
    pub(super) fn max_pin_keys(&self, class: u8) -> usize {
        let pages = self
            .shape(class)
            .map_or_else(|| self.max_class_pages(), |shape| shape.pages.max(1));
        let per_block = runtime::wire::max_pinned_payload(1, pages)
            .saturating_sub(runtime::wire::max_pinned_payload(0, pages));
        let per_key = runtime::wire::KEY_BYTES.max(per_block);
        let overhead = runtime::wire::framed_record_bytes(
            usize::MAX,
            runtime::wire::max_pinned_payload(0, pages),
        )
        .saturating_add(16);
        let budget = self.ring() / 4;
        budget
            .saturating_sub(overhead)
            .checked_div(per_key)
            .unwrap_or(1)
            .max(1)
    }

    /// Largest page count per block across all configured context classes (at least 1).
    fn max_class_pages(&self) -> usize {
        self.classes
            .iter()
            .filter_map(|shape| shape.as_ref().map(|shape| shape.pages))
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Whether requests on `lane` wait for room in `lane`'s submission queue, or behind other
    /// requests.
    pub(super) fn holds_on(&self, lane: Lane) -> bool {
        match lane {
            Lane::Hot => {
                !self.held[0].is_empty()
                    || !self.behind_grows.is_empty()
                    || !self.behind_stamps.is_empty()
            }
            Lane::Cold => !self.held[1].is_empty(),
        }
    }

    /// The group `owner` is attached to, while it is.
    pub(super) fn group_of(&self, owner: OwnerId) -> Option<GroupId> {
        self.owners.get(&owner).map(|attached| attached.group)
    }

    /// Forgets `owner`, which a lend that took effect now holds: the pool releases it when the
    /// lend ends (its importer returns it or its lease passes), so the scheduler detaches it
    /// never, and the completions waiting for its slot go with it.
    pub(super) fn lent(&mut self, owner: OwnerId) {
        self.owners.remove(&owner);
        self.unmapped.remove(&owner);
    }

    /// The slot row of `owner` on its group, once its `Attached` was read.
    pub(super) fn slot_of(&self, owner: OwnerId) -> Option<u32> {
        self.owners.get(&owner).and_then(|attached| attached.slot)
    }

    /// The owners attached on group `group`, each with its slot row once its `Attached` was read
    /// and `None` before. A lent owner is not among them: the pair forgets it at its lend
    /// ([`Self::lent`]).
    pub(super) fn placed_on(
        &self,
        group: GroupId,
    ) -> impl Iterator<Item = (OwnerId, Option<u32>)> + '_ {
        self.owners
            .iter()
            .filter(move |(_, attached)| attached.group == group)
            .map(|(&owner, attached)| (owner, attached.slot))
    }

    /// Takes a request for the pool; [`Pair::post`] writes it. Nothing here waits.
    ///
    /// An `Attach` records its owner's group. A `Release`, `Commit`, `Lend` or `Detach` is queued
    /// for the stamp of its owner's group ([`Pair::flush`] passes it to the executor); a `Detach` forgets
    /// its owner, and the completions waiting for that owner's slot go with it. A request of an
    /// owner one of whose requests is being stamped waits behind the latest of them. Every other
    /// request is held.
    pub(super) fn submit(&mut self, request: runtime::Request) {
        let owner = super::types::owner_of(&request);
        if let runtime::Request::Attach { owner, group } = &request {
            self.owners.insert(
                *owner,
                Owner {
                    group: *group,
                    slot: None,
                },
            );
        }
        let group = owner.and_then(|owner| self.group_of(owner));
        if let runtime::Request::Detach { owner, .. } = &request {
            self.owners.remove(owner);
            self.unmapped.remove(owner);
        }
        // An eviction or an arena's declarative target reaches the pool after the releases and
        // detaches submitted before it (and in FIFO order behind any earlier queued eviction or
        // target): a block or a page they give up is not still held when it is taken.
        if matches!(
            request,
            runtime::Request::Evict { .. } | runtime::Request::SetTarget { .. }
        ) && (!self.stamping.is_empty()
            || !self.behind_grows.is_empty()
            || !self.behind_stamps.is_empty())
        {
            let waits = self.stamping.keys().copied().collect();
            let growing = self.behind_grows.keys().copied().collect();
            self.behind_stamps
                .push((waits, growing, request, Lane::Hot));
            return;
        }
        self.enqueue(request, owner.zip(group), true);
    }

    /// Submits a `Request::Commit` whose blocks were populated synchronously by
    /// `Completion::Imported` rather than a worker GPU batch, preserving per-owner causal
    /// ordering behind any pending `Grow` or in-flight `Stamp` while keeping `after` empty as
    /// required by `BufferPool`'s imported-block promotion path.
    pub(super) fn submit_unstamped_commit(&mut self, request: runtime::Request) {
        debug_assert!(matches!(
            &request,
            runtime::Request::Commit { after, .. } if after.is_empty()
        ));
        let owner = super::types::owner_of(&request);
        let group = owner.and_then(|owner| self.group_of(owner));
        self.enqueue(request, owner.zip(group), false);
    }

    /// Submits a background maintenance request that no online request is waiting on (for example,
    /// post-shrink catalogue reconciliation `relist_shrunk`) onto [`Lane::Cold`].
    ///
    /// Online requests and every request on a waiting causal chain (`Lease`, `SetTarget`,
    /// continuation/prefix-seed `List`, shortage `Evict`) use [`Self::submit`] on [`Lane::Hot`],
    /// so causal ordering holds naturally within one lane without cross-lane backpressure
    /// coupling. A maintenance `Evict`, which must still follow the releases ahead of it, uses
    /// [`Self::submit_maintenance_evicts`].
    pub(super) fn submit_cold(&mut self, request: runtime::Request) {
        debug_assert!(matches!(
            request,
            runtime::Request::List
                | runtime::Request::Evict { .. }
                | runtime::Request::EvictHost { .. }
        ));
        self.held[lane_index(Lane::Cold)].push(request);
    }

    /// Submits the eviction of the host copies of `keys` (`Request::EvictHost`) on
    /// [`Lane::Cold`], in as few requests as that lane's ring allows (each response at most a
    /// quarter of the ring, as for [`Self::submit_evicts`]). No request waits for the answer.
    pub(super) fn submit_host_evicts(&mut self, keys: Vec<storage::Key>) {
        let bound = self.ring_on(Lane::Cold) / 4;
        let overhead =
            runtime::wire::framed_record_bytes(usize::MAX, runtime::wire::max_evicted_payload(0));
        let max_keys = (bound.saturating_sub(overhead) / runtime::wire::KEY_BYTES).max(1);
        let mut keys = keys.into_iter().peekable();
        while keys.peek().is_some() {
            let chunk: Vec<storage::Key> = keys.by_ref().take(max_keys).collect();
            self.submit_cold(runtime::Request::EvictHost { keys: chunk });
        }
    }

    /// Maximum keys per `Request::Evict` so its `Completion::Evicted` response fits comfortably
    /// within a quarter of the hot queue ring, derived from `storage::runtime::wire`.
    pub(super) fn max_evict_keys(&self) -> usize {
        let bound = self.ring_on(Lane::Hot) / 4;
        let overhead =
            runtime::wire::framed_record_bytes(usize::MAX, runtime::wire::max_evicted_payload(0));
        (bound.saturating_sub(overhead) / runtime::wire::KEY_BYTES).max(1)
    }

    /// Maximum keys per maintenance `Request::Evict`: [`Pair::max_evict_keys`], further bounded so
    /// its `Completion::Evicted` takes at most a quarter of the cold completion ring it travels on.
    fn max_cold_evict_keys(&self) -> usize {
        let bound = self.ring_on(Lane::Cold) / 4;
        let overhead =
            runtime::wire::framed_record_bytes(usize::MAX, runtime::wire::max_evicted_payload(0));
        let cold = (bound.saturating_sub(overhead) / runtime::wire::KEY_BYTES).max(1);
        cold.min(self.max_evict_keys())
    }

    /// Submits `keys` of blocks the scheduler gave up as maintenance (an eviction no online
    /// request waits for, such as the switch's offload of unheld tail blocks) for eviction on
    /// [`Lane::Cold`], in batches of at most [`Pair::max_cold_evict_keys`] keys.
    ///
    /// The pool advances a cold eviction in bounded slices between online requests, whereas a hot
    /// eviction is one indivisible transition that every later request of this queue pair waits
    /// behind; a large maintenance batch on the hot lane therefore held the next step's `Grow`
    /// for the whole batch. Causal order is kept explicitly: each batch first waits behind the
    /// stamps and growth of the releases submitted before it, exactly as a hot eviction does, and
    /// then behind the cold lane's fence ([`Pair::cold_evicts`], applied in [`Pair::post`]).
    pub(super) fn submit_maintenance_evicts(&mut self, keys: Vec<storage::Key>) {
        if keys.is_empty() {
            return;
        }
        let max_keys = self.max_cold_evict_keys();
        let mut iter = keys.into_iter();
        loop {
            let chunk: Vec<storage::Key> = iter.by_ref().take(max_keys).collect();
            if chunk.is_empty() {
                break;
            }
            let request = runtime::Request::Evict { keys: chunk };
            if !self.stamping.is_empty()
                || !self.behind_grows.is_empty()
                || !self.behind_stamps.is_empty()
            {
                let waits = self.stamping.keys().copied().collect();
                let growing = self.behind_grows.keys().copied().collect();
                self.behind_stamps
                    .push((waits, growing, request, Lane::Cold));
            } else {
                self.cold_evicts.push((None, request));
            }
        }
    }

    /// Moves the maintenance evictions whose fence passed onto [`Lane::Cold`]'s held queue, in
    /// order. Runs right after [`Lane::Hot`] was written, so an eviction whose fence is still
    /// unset takes the next submission number as its fence exactly when no request that takes
    /// entries away is still held for the hot lane (each held one was submitted before it, and
    /// is written under a number below the fence).
    fn fence_cold_evicts(&mut self) {
        if self.cold_evicts.is_empty() {
            return;
        }
        let gives_up_held = self.held[lane_index(Lane::Hot)]
            .iter()
            .any(|request| taken_away(request).is_some());
        let fence = self.next_submission;
        let earliest_unanswered = self
            .outstanding
            .iter()
            .filter(|(_, (_, request, _, _))| taken_away(request).is_some())
            .map(|(&number, _)| number)
            .min();
        let mut passed = true;
        for (set, request) in std::mem::take(&mut self.cold_evicts) {
            let set = set.or((!gives_up_held).then_some(fence));
            // Evictions keep their order: once one waits, those behind it wait too.
            passed = passed
                && set.is_some_and(|set| earliest_unanswered.is_none_or(|number| number >= set));
            if passed {
                self.held[lane_index(Lane::Cold)].push(request);
            } else {
                self.cold_evicts.push((set, request));
            }
        }
    }

    /// Submits `keys` for eviction in as few `Request::Evict` batches as the hot ring allows
    /// (each response at most a quarter of the hot ring, matching [`Pair::submit_grows`]).
    /// Keeps each chunk behind any pending stamps/grows via [`Pair::submit`] on [`Lane::Hot`]:
    /// a shortage eviction frees the pages a waiting `Grow` is retried on, so it is written in
    /// order with that `Grow` rather than behind background maintenance.
    pub(super) fn submit_evicts(&mut self, keys: Vec<storage::Key>) {
        if keys.is_empty() {
            return;
        }
        let max_keys = self.max_evict_keys();
        if keys.len() <= max_keys {
            self.submit(runtime::Request::Evict { keys });
            return;
        }
        let mut iter = keys.into_iter();
        loop {
            let chunk: Vec<storage::Key> = iter.by_ref().take(max_keys).collect();
            if chunk.is_empty() {
                break;
            }
            self.submit(runtime::Request::Evict { keys: chunk });
        }
    }

    /// Takes the `Grow` items of one step on `group`, whose batch `stamp` writes their pages.
    ///
    /// The items of owners that wait for nothing leave together, as few requests as the
    /// completion queue's room allows (each at most a quarter of a ring): the pool's ledger asks
    /// the allocator one question per request, and the step launches once every item is placed,
    /// so one request costs the step one round trip where one request per row costs one each, in
    /// turn. An owner whose earlier requests still wait (behind its growth or behind a request
    /// being stamped) keeps its own order: its item leaves alone, behind them, as
    /// [`Pair::submit`] queues it.
    pub(super) fn submit_grows(&mut self, group: GroupId, stamp: u64, items: Vec<GrowItem>) {
        let bound = self.ring() / 4;
        let mut together: Vec<GrowItem> = Vec::new();
        let mut sizes = GrowBytes::default();
        for item in items {
            if self.waits(item.0) {
                self.submit(runtime::Request::Grow {
                    group,
                    stamp,
                    items: vec![item],
                });
                continue;
            }

            let Some(size) = self.item_bytes(&item.1) else {
                // A reach of no context class: the pool refuses it, alone.
                self.submit(runtime::Request::Grow {
                    group,
                    stamp,
                    items: vec![item],
                });
                continue;
            };
            if !together.is_empty() && sizes.with(size).total(self.ring()) > bound {
                self.submit(runtime::Request::Grow {
                    group,
                    stamp,
                    items: std::mem::take(&mut together),
                });
                sizes = GrowBytes::default();
            }
            sizes = sizes.with(size);
            together.push(item);
        }
        if !together.is_empty() {
            self.submit(runtime::Request::Grow {
                group,
                stamp,
                items: together,
            });
        }
    }

    /// Whether a request of `owner` submitted now would wait behind earlier ones of the owner:
    /// those waiting for its growth, or one being stamped ([`Pair::enqueue`]).
    fn waits(&self, owner: OwnerId) -> bool {
        self.behind_grows.contains_key(&owner) || self.latest_stamping(owner).is_some()
    }

    /// Queues `request` of `owned` (its owner and the owner's group, if it names one) behind the
    /// owner's requests waiting for its growth, behind its request being stamped, behind its
    /// unanswered `Grow`s when it gives up blocks, for its own stamp (when `allow_stamp` is true),
    /// or to be written.
    fn enqueue(
        &mut self,
        request: runtime::Request,
        owned: Option<(OwnerId, GroupId)>,
        allow_stamp: bool,
    ) {
        if let Some((owner, _)) = owned
            && matches!(request, runtime::Request::Detach { .. })
            && let Some((group, waiting)) = self.behind_grows.remove(&owner)
        {
            // The owner's requests that waited for its growth go ahead of its `Detach`, in order.
            for (earlier, stamp) in waiting {
                self.enqueue_after_growth(earlier, owner, group, stamp);
            }
            self.growth_ended(owner);
        }
        if let Some((owner, group)) = owned {
            // One owner's requests reach the pool in the order they were submitted.
            if let Some((_, waiting)) = self.behind_grows.get_mut(&owner) {
                waiting.push((request, allow_stamp));
                return;
            }
            if gives_up(&request) && self.grows_unanswered(owner) {
                self.behind_grows
                    .insert(owner, (group, vec![(request, allow_stamp)]));
                return;
            }
            self.enqueue_after_growth(request, owner, group, allow_stamp);
            return;
        }
        self.push_held(request);
    }

    /// Queues `request` of `owner` on `group`, which waits for none of the owner's growth: behind
    /// the owner's request being stamped, for its own stamp (when `allow_stamp` is true), or to
    /// be written.
    fn enqueue_after_growth(
        &mut self,
        request: runtime::Request,
        owner: OwnerId,
        group: GroupId,
        allow_stamp: bool,
    ) {
        let stamped = allow_stamp
            && matches!(
                request,
                runtime::Request::Release { .. }
                    | runtime::Request::Commit { .. }
                    | runtime::Request::Lend { .. }
                    | runtime::Request::Detach { .. }
            );
        if let Some(key) = self.latest_stamping(owner)
            && let Some(waiting) = self.stamping.get_mut(&key)
            // A stamped request behind a stamp nothing else waits for is stamped after it by the
            // same group, whose stamps return in order: it waits for no return.
            && !(stamped && waiting.following.is_empty())
        {
            waiting.following.push((request, allow_stamp));
            return;
        }
        if stamped {
            self.hand(Some(owner), group, request);
            return;
        }
        self.push_held(request);
    }

    /// Whether a `Grow` naming `owner` is held or outstanding: written and the completion of
    /// `owner`'s item not read.
    fn grows_unanswered(&self, owner: OwnerId) -> bool {
        let grows = |request: &runtime::Request| {
            matches!(request, runtime::Request::Grow { items, .. }
                if items.iter().any(|(of, _)| *of == owner))
        };
        self.held[0].iter().any(grows)
            || self.outstanding.iter().any(|(number, (_, request, _, _))| {
                grows(request) && self.item_unanswered(*number, owner)
            })
    }

    /// Whether the outstanding request of number `number` still owes `owner`'s item a response:
    /// a `Grow` of several items answers each on its own.
    fn item_unanswered(&self, number: u64, owner: OwnerId) -> bool {
        self.unanswered_items
            .get(&number)
            .is_none_or(|owners| owners.contains(&owner))
    }

    /// Queues again, in order, the requests of each owner that waited for its growth once no
    /// `Grow` of the owner is held or outstanding: a stamped one goes to its stamp (passed to the
    /// executor at the next [`Pair::flush`]), and the rest waits behind it as it would have.
    fn release_behind_grows(&mut self) {
        let ready: Vec<OwnerId> = self
            .behind_grows
            .keys()
            .copied()
            .filter(|owner| !self.grows_unanswered(*owner))
            .collect();
        for owner in ready {
            let Some((group, requests)) = self.behind_grows.remove(&owner) else {
                continue;
            };
            for (request, allow_stamp) in requests {
                self.enqueue(request, Some((owner, group)), allow_stamp);
            }
            if !self.behind_grows.contains_key(&owner) {
                self.growth_ended(owner);
            }
        }
    }

    /// An eviction that waited for `owner`'s requests behind its growth, which went on, now waits
    /// for their stamps.
    fn growth_ended(&mut self, owner: OwnerId) {
        let stamping: Vec<u64> = self
            .stamping
            .iter()
            .filter(|(_, waiting)| waiting.owner == Some(owner))
            .map(|(key, _)| *key)
            .collect();
        for (waits, growing, ..) in &mut self.behind_stamps {
            if growing.contains(&owner) {
                growing.retain(|of| *of != owner);
                waits.extend(stamping.iter().copied());
            }
        }
    }

    /// The key of the latest request of `owner` being stamped: the last owner's in key order,
    /// usually the last key of all.
    fn latest_stamping(&self, owner: OwnerId) -> Option<u64> {
        self.stamping
            .iter()
            .rev()
            .find(|(_, waiting)| waiting.owner == Some(owner))
            .map(|(key, _)| *key)
    }

    /// Queues `request` for `group`'s stamp and keeps it until the stamped copy returns.
    fn hand(&mut self, owner: Option<OwnerId>, group: GroupId, request: runtime::Request) {
        let key = self.next_submission;
        self.next_submission += 1;
        let owner_key = super::types::owner_of(&request);
        match self
            .pending_stamps
            .iter_mut()
            .find(|(queued, _)| *queued == group)
        {
            Some((_, queued)) => queued.push(request.clone()),
            None => self.pending_stamps.push((group, vec![request.clone()])),
        }
        self.stamping_by_owner
            .entry(owner_key)
            .or_default()
            .push_back(key);
        self.stamping.insert(
            key,
            Stamping {
                owner,
                group,
                request,
                following: Vec::new(),
            },
        );
    }

    /// Takes the requests the executor returns ([`super::Message::Submit`]): a request passed for
    /// a stamp is held once its stamped copy returns, with its stamps, followed by the requests
    /// that waited behind it. A request no stamp was asked for (a `Moved` the workers return
    /// after carrying a move out) is held as it is.
    ///
    /// Processed in two passes so every returned stamped request lands in `self.held` before the
    /// `following` chains are re-enqueued, and any ready `Request::Grow` items released across
    /// owners of the same `(group, stamp)` are coalesced back into ring-sized batched `Grow`
    /// requests (preventing `K` serial allocator `Upcall`/`Reply` roundtrips when `submit_grows`
    /// queued individual post-stamp `Grow`s behind commits or releases).
    pub(super) fn stamped(&mut self, requests: Vec<runtime::Request>) {
        let mut followed = Vec::new();
        for mut request in requests {
            let stamps = stamps_of(&mut request)
                .map(std::mem::take)
                .unwrap_or_default();
            // The earliest stamp asked for the request: stamps return in the order they were asked,
            // so bucketing by `owner_of(&request)` finds it at the front in O(1) with zero clones.
            let owner_key = super::types::owner_of(&request);
            let matched = self.stamping_by_owner.get(&owner_key).and_then(|queue| {
                queue.iter().enumerate().find_map(|(pos, &key)| {
                    self.stamping
                        .get(&key)
                        .filter(|waiting| same_ignoring_stamps(&waiting.request, &request))
                        .map(|_| (pos, key))
                })
            });
            let Some((pos, key)) = matched else {
                if let Some(after) = stamps_of(&mut request) {
                    *after = stamps;
                }
                self.push_held(request);
                continue;
            };
            if let Some(queue) = self.stamping_by_owner.get_mut(&owner_key) {
                queue.remove(pos);
                if queue.is_empty() {
                    self.stamping_by_owner.remove(&owner_key);
                }
            }
            if let Some(mut waiting) = self.stamping.remove(&key) {
                if let Some(after) = stamps_of(&mut waiting.request) {
                    after.extend(stamps);
                }
                self.push_held(waiting.request);
                if !waiting.following.is_empty() {
                    followed.push((key, waiting.owner, waiting.group, waiting.following));
                }
            }
        }
        // Re-enqueue what waited behind each returned stamp, transferring any `behind_stamps`
        // eviction or target waiter onto new stamps or growth holds produced by `following`.
        let grow_start = self.held[0].len();
        for (key, owner, group, following) in followed {
            let owned = owner.map(|owner| (owner, group));
            let before_next = self.next_submission;
            for (request, allow_stamp) in following {
                self.enqueue(request, owned, allow_stamp);
            }
            self.stamp_followed(key, owner, before_next);
        }
        self.coalesce_held_grows(grow_start);
    }

    /// Coalesces consecutive `Request::Grow` entries added to `self.held[0][from..]` that share the
    /// same `(group, stamp)` and disjoint owners into ring-sized batches (`ring / 4` response
    /// budget, matching [`Pair::submit_grows`]). Does not touch requests submitted directly before
    /// `from` (such as single-item `grow_alone` retries).
    fn coalesce_held_grows(&mut self, from: usize) {
        if self.held[0].len().saturating_sub(from) < 2 {
            return;
        }
        let ring = self.ring();
        let bound = ring / 4;
        let tail = self.held[0].split_off(from);
        let mut active_sizes: Option<GrowBytes> = None;

        for request in tail {
            let runtime::Request::Grow {
                group,
                stamp,
                items,
            } = request
            else {
                active_sizes = None;
                self.held[0].push(request);
                continue;
            };
            let Some(add_sizes) = items
                .iter()
                .try_fold(GrowBytes::default(), |acc, (_, reaches)| {
                    Some(acc.with(self.item_bytes(reaches)?))
                })
            else {
                active_sizes = None;
                self.held[0].push(runtime::Request::Grow {
                    group,
                    stamp,
                    items,
                });
                continue;
            };
            if let (
                Some(sizes),
                Some(runtime::Request::Grow {
                    group: prev_group,
                    stamp: prev_stamp,
                    items: prev_items,
                }),
            ) = (active_sizes, self.held[0].last_mut())
                && *prev_group == group
                && *prev_stamp == stamp
                && sizes.with(add_sizes).total(ring) <= bound
                && items
                    .iter()
                    .all(|(owner, _)| !prev_items.iter().any(|(prev, _)| prev == owner))
            {
                prev_items.extend(items);
                active_sizes = Some(sizes.with(add_sizes));
                continue;
            }
            active_sizes = Some(add_sizes);
            self.held[0].push(runtime::Request::Grow {
                group,
                stamp,
                items,
            });
        }
    }

    /// Transfers `behind_stamps` waiters of `finished` onto any new `stamping` keys (and any
    /// renewed `behind_grows` hold on `owner`) created when `finished`'s `following` chain was
    /// re-enqueued, so an `Evict` or `Resize` submitted behind an owner's chain never overtakes a
    /// chained `Release`, `Commit`, `Lend`, or `Detach`.
    fn stamp_followed(&mut self, finished: u64, owner: Option<OwnerId>, from_key: u64) {
        let added: Vec<u64> = self
            .stamping
            .range(from_key..)
            .map(|(&key, _)| key)
            .collect();
        let growing_owner = owner.filter(|owner| self.behind_grows.contains_key(owner));
        if added.is_empty() && growing_owner.is_none() {
            return;
        }
        for (waits, growing, ..) in &mut self.behind_stamps {
            if waits.contains(&finished) {
                waits.retain(|&key| key != finished);
                waits.extend(added.iter().copied());
                if let Some(owner) = growing_owner
                    && !growing.contains(&owner)
                {
                    growing.push(owner);
                }
            }
        }
    }

    /// Writes the held requests into the submission queue, in order, each under the next number,
    /// while the submission queue has room and the completion queue has room for a response of
    /// every request outstanding and of the one being written. What is not written stays held, in
    /// order; nothing waits.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when a record exceeds a ring or the queue pair is corrupt.
    pub(super) fn post(&mut self) -> Result<(), Error> {
        // Requests that waited for their owner's growth go on once its `Grow`s were answered.
        // This runs here rather than as a completion is read, so that a release reaches the
        // executor's tables only after the completion it waited for was mapped there.
        self.release_behind_grows();

        // An eviction or declarative target whose releases ahead of it were all stamped is held
        // behind them on its lane.
        let stamping = &self.stamping;
        let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.behind_stamps)
            .into_iter()
            .partition(|(waits, growing, ..)| {
                growing.is_empty() && waits.iter().all(|key| !stamping.contains_key(key))
            });
        self.behind_stamps = waiting;
        for (.., request, lane) in ready {
            match lane {
                Lane::Hot => self.push_held(request),
                Lane::Cold => self.cold_evicts.push((None, request)),
            }
        }

        // Always flush `Lane::Hot` before `Lane::Cold` so saturated background maintenance never
        // head-of-line blocks latency-critical online traffic. Every request on a waiting causal
        // chain (`Lease`, `SetTarget`, waiting `List`, shortage `Evict`, `Pin`, `Load`, `Grow`)
        // travels on `Lane::Hot`. Of the background `Lane::Cold` requests, only a maintenance
        // `Evict` depends on hot requests (the releases ahead of it); the fence between the two
        // writes keeps that order without coupling the lanes' room.
        self.post_lane(Lane::Hot)?;
        self.fence_cold_evicts();
        self.post_lane(Lane::Cold)?;
        Ok(())
    }

    fn post_lane(&mut self, lane: Lane) -> Result<(), Error> {
        let li = lane_index(lane);
        if self.held[li].is_empty() {
            return Ok(());
        }
        let ring = self.ring_on(lane);
        let mut owed: usize = self
            .outstanding
            .values()
            .filter(|&&(.., item_lane)| item_lane == lane)
            .map(|&(_, _, bytes, _)| bytes)
            .fold(0, usize::saturating_add);

        let mut requests = std::mem::take(&mut self.held[li]).into_iter();
        let mut record = Vec::new();
        let mut posted = Ok(());
        // Once a request waits for room, those behind it on the same lane wait too, except a
        // reply: a `Reply` or a `Moved` owes nothing of the completion queue, and the pool may
        // wait for it before it responds to the requests outstanding, so it never waits behind
        // one.
        let mut waiting = false;
        for request in requests.by_ref() {
            let reply = matches!(
                request,
                runtime::Request::Reply { .. } | runtime::Request::Moved { .. }
            );
            let owner = super::types::owner_of(&request);
            let bytes = self.response_bytes(lane, &request);
            if !reply && (waiting || owed.saturating_add(bytes) > ring) {
                self.held[li].push(request);
                waiting = true;
                continue;
            }
            record.clear();
            let number = self.next_submission;
            request.encode(runtime::RequestId(number), &mut record);
            match self.queue.submit_on(lane, &record) {
                Ok(true) => {}
                Ok(false) => {
                    self.held[li].push(request);
                    break;
                }
                Err(error) => {
                    self.held[li].push(request);
                    posted = Err(storage_error(error));
                    break;
                }
            }
            self.next_submission += 1;
            // A `Reply` or a `Moved` replies to a token the pool holds (the question, the move):
            // the Storage Server consumes it into the pool's input, and nothing responds to it, so
            // it owes nothing of the completion queue.
            if reply {
                continue;
            }
            owed = owed.saturating_add(bytes);
            // `Instance` acts for no owner.
            if let (Some(owner), Some(positions)) = (owner, taken_away(&request)) {
                self.given_up.push(GivenUp {
                    owner,
                    positions,
                    number,
                });
            }
            if let runtime::Request::Grow { items, .. } = &request
                && items.len() > 1
            {
                let owners = items.iter().map(|(owner, _)| *owner).collect();
                self.unanswered_items.insert(number, owners);
            }
            self.outstanding
                .insert(number, (owner, request, bytes, lane));
        }
        self.held[li].extend(requests);
        posted
    }

    /// Reads the next completion the scheduler applies, and passes it to the executor first when it
    /// gives or frees entries: `Attached` under its slot, then every completion that waited for
    /// that slot; `Place` and `Pinned` under the slot of their owner (or waiting for it); `Move`
    /// and `Freed` under [`NO_SLOT`] to the group of each page's arena. A completion of an owner
    /// whose `Detach` was submitted is dropped, but a `Committed`, which outlives its owner, and a
    /// `Shortage`, which answers the machine's question all the same. `None` when the completion
    /// queue holds no more.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when a record is not a completion of this version, or responds to no
    /// outstanding request.
    pub(super) fn next_completion(
        &mut self,
        executor: &dyn Executor,
    ) -> Result<Option<Response>, Error> {
        let mut record = Vec::new();
        while self
            .queue
            .next_completion_prioritized(&mut record)
            .map_err(storage_error)?
            .is_some()
        {
            let (id, completion) =
                Completion::decode(&record).map_err(|error| Error::Storage(error.to_string()))?;
            if id.0 == 0 {
                self.last_completion_lane = None;
                self.unsolicited(&completion);
                return Ok(Some((id, None, completion)));
            }
            let (owner, request, lane) = self.responded(id, &completion)?;
            self.last_completion_lane = Some(lane);

            let forgotten = owner.is_some_and(|owner| !self.owners.contains_key(&owner));
            // A commit's completion, whatever it is, outlives its owner's `Detach`: the machine's
            // `Publish` learns from it, and a migration's terminal waits for it. The `Detach`'s own
            // completion frees its owner's slot row, which the home group then counts free.
            let outlives = matches!(
                completion,
                Completion::Committed | Completion::Shortage { .. }
            ) || matches!(
                request,
                runtime::Request::Commit { .. } | runtime::Request::Detach { .. }
            );
            if forgotten && !outlives {
                // The machine still waits for the answer to its question; the pages the
                // completion gave are its owner's, which the `Detach` took back.
                if matches!(completion, Completion::Place { .. }) {
                    return Ok(Some((
                        id,
                        Some(request),
                        Completion::Shortage {
                            owner,
                            rollback_pages: Vec::new(),
                        },
                    )));
                }
                // A copy for an owner the `Detach` took back is given up: no batch of its group
                // carries it out for a request that left, and the pool waits for its `Finish`.
                if let Completion::Copy { group, .. } = &completion {
                    self.give_up_copy(id, *group, owner);
                }
                continue;
            }
            self.map(executor, id, &request, &completion);
            self.prune_given_up();
            return Ok(Some((id, Some(request), completion)));
        }
        Ok(None)
    }

    /// The owner and request a completion of number `id` responds to, the request no longer
    /// outstanding once answered whole. A `Grow` of several items is answered item by item: each
    /// `Place` or `Shortage` responds to its owner's item alone (the request of that one item),
    /// and the `Grow` stays outstanding until its last item is answered; any other completion
    /// (a `Refused`) answers it whole.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when no request of number `id` is outstanding.
    fn responded(
        &mut self,
        id: runtime::RequestId,
        completion: &Completion,
    ) -> Result<(Option<OwnerId>, runtime::Request, Lane), Error> {
        // Streaming follow emits intermediate `Completion::Followed { done: false }` updates
        // while keeping the original `Request::Import { follow: true }` outstanding until the
        // terminal `done: true` (or `Shortage`/`Failed`/`Refused`).
        if matches!(completion, Completion::Followed { done: false, .. }) {
            let (owner, request, _, lane) = self.outstanding.get(&id.0).ok_or_else(|| {
                Error::Storage(format!(
                    "a completion responds to request {}, which is not outstanding",
                    id.0
                ))
            })?;
            return Ok((*owner, request.clone(), *lane));
        }

        let item_owner = match completion {
            Completion::Place { owner, .. } => Some(*owner),
            Completion::Shortage { owner, .. } => *owner,
            _ => None,
        };
        if let Some(owner) = item_owner
            && let Some(left) = self.unanswered_items.get_mut(&id.0)
        {
            let item = self
                .outstanding
                .get(&id.0)
                .and_then(|(_, request, _, lane)| item_of(request, owner).map(|req| (req, *lane)));
            if let Some((item, lane)) = item {
                left.retain(|of| *of != owner);
                if left.is_empty() {
                    self.unanswered_items.remove(&id.0);
                    self.outstanding.remove(&id.0);
                }
                return Ok((Some(owner), item, lane));
            }
        }

        self.unanswered_items.remove(&id.0);
        let (owner, request, _, lane) = self.outstanding.remove(&id.0).ok_or_else(|| {
            Error::Storage(format!(
                "a completion responds to request {}, which is not outstanding",
                id.0
            ))
        })?;
        Ok((owner, request, lane))
    }

    /// Passes a completion that gives entries to the executor (or keeps it for its owner's slot).
    fn map(
        &mut self,
        executor: &dyn Executor,
        id: runtime::RequestId,
        request: &runtime::Request,
        completion: &Completion,
    ) {
        match (request, completion) {
            (runtime::Request::Attach { owner, group }, Completion::Attached { slot }) => {
                if let Some(attached) = self.owners.get_mut(owner) {
                    attached.slot = Some(*slot);
                }
                self.flush(executor);
                // The completions that waited for the slot follow the `Attached` in the order
                // they were read, in the same hand-off.
                let mut mappings = vec![Mapping {
                    slot: *slot,
                    id,
                    request: Some(request.clone()),
                    completion: completion.clone(),
                }];
                for (number, waited, given) in self.unmapped.remove(owner).unwrap_or_default() {
                    mappings.push(Mapping {
                        slot: *slot,
                        id: number,
                        request: Some(waited),
                        completion: given,
                    });
                }
                executor.map(*group, mappings);
            }
            (
                runtime::Request::Attach { owner, .. },
                Completion::Shortage { .. } | Completion::Refused { .. },
            ) => {
                self.owners.remove(owner);
                self.unmapped.remove(owner);
            }
            (
                runtime::Request::Grow { .. },
                Completion::Place {
                    owner,
                    through,
                    blocks,
                },
            ) if !blocks.is_empty() => {
                let gone = self.superseded(*owner, id.0);
                let kept: Vec<_> = blocks
                    .iter()
                    .filter(|(class, at, _)| !gone.iter().any(|taken| names(*taken, *class, *at)))
                    .cloned()
                    .collect();
                if !kept.is_empty() {
                    let placed = Completion::Place {
                        owner: *owner,
                        through: *through,
                        blocks: kept,
                    };
                    self.give(executor, *owner, id, request, &placed);
                }
            }
            (
                runtime::Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, host },
            ) => {
                // The pinned blocks lie at `at`, `at + 1`, ...: each run of them no later request
                // took away is entered as a pin of its own keys.
                let gone = self.superseded(*owner, id.0);
                let mut run: Option<usize> = None;
                for index in 0..=blocks.len() {
                    let position = at.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
                    let kept = index < blocks.len()
                        && !gone.iter().any(|taken| names(*taken, *class, position));
                    match (kept, run) {
                        (true, None) => run = Some(index),
                        (false, Some(start)) => {
                            run = None;
                            let first = at.saturating_add(u32::try_from(start).unwrap_or(u32::MAX));
                            let pin = runtime::Request::Pin {
                                owner: *owner,
                                class: *class,
                                at: first,
                                keys: keys[start..index].to_vec(),
                            };
                            let pinned = Completion::Pinned {
                                blocks: blocks[start..index].to_vec(),
                                host: *host,
                            };
                            self.give(executor, *owner, id, &pin, &pinned);
                        }
                        _ => {}
                    }
                }
            }
            (
                runtime::Request::Take {
                    owner,
                    session,
                    lent,
                    class,
                    at,
                    ..
                },
                Completion::Taken { blocks },
            ) => {
                // The taken blocks lie at `at`, `at + 1`, ...: each run of them no later request
                // took away is entered as a take of its own positions.
                let gone = self.superseded(*owner, id.0);
                let mut run: Option<usize> = None;
                for index in 0..=blocks.len() {
                    let position = at.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
                    let kept = index < blocks.len()
                        && !gone.iter().any(|taken| names(*taken, *class, position));
                    match (kept, run) {
                        (true, None) => run = Some(index),
                        (false, Some(start)) => {
                            run = None;
                            let first = at.saturating_add(u32::try_from(start).unwrap_or(u32::MAX));
                            let take = runtime::Request::Take {
                                owner: *owner,
                                session: *session,
                                lent: *lent,
                                class: *class,
                                at: first,
                                count: u32::try_from(index - start).unwrap_or(u32::MAX),
                            };
                            let taken = Completion::Taken {
                                blocks: blocks[start..index].to_vec(),
                            };
                            self.give(executor, *owner, id, &take, &taken);
                        }
                        _ => {}
                    }
                }
            }
            (runtime::Request::Import { owner, tables, .. }, Completion::Imported { .. }) => {
                // Zero-copy lend-return imports (`tables.is_empty()`) mount no new pages.
                if tables.is_empty() {
                    return;
                }
                // An import's pages are entered whole, or not at all once a later request took
                // any of its positions away.
                let gone = self.superseded(*owner, id.0);
                let taken = tables.iter().any(|&(class, at, count)| {
                    (at..at.saturating_add(count))
                        .any(|position| gone.iter().any(|taken| names(*taken, class, position)))
                });
                if !taken {
                    self.give(executor, *owner, id, request, completion);
                }
            }
            (
                runtime::Request::Import {
                    owner,
                    lender,
                    transport,
                    trace,
                    ..
                },
                Completion::Followed { blocks, pages, .. },
            ) if !blocks.is_empty() && !pages.is_empty() => {
                // Each incremental follow batch carries its exact `(class, pos)` block list in
                // 1:1 order with `pages`. Synthesize an `Import`/`Imported` pair for this batch
                // so worker device tables enter every landed block at its exact `(class, pos)`.
                let gone = self.superseded(*owner, id.0);
                let taken = blocks.iter().any(|&(class, position)| {
                    gone.iter().any(|taken| names(*taken, class, position))
                });
                if !taken {
                    let batch_tables: Vec<(u8, u32, u32)> =
                        blocks.iter().map(|&(class, pos)| (class, pos, 1)).collect();
                    let synthetic_import = runtime::Request::Import {
                        owner: *owner,
                        tables: batch_tables,
                        lender: lender.clone(),
                        follow: false,
                        transport: *transport,
                        trace: *trace,
                    };
                    let synthetic_comp = Completion::Imported {
                        pages: pages.clone(),
                    };
                    self.give(executor, *owner, id, &synthetic_import, &synthetic_comp);
                }
            }
            // A host-tier store's copy is queued for the next batch of the group whose device
            // copy it reads; it names no owner's entry.
            (runtime::Request::Store { group, .. }, Completion::Copy { keys, .. }) => {
                let tokens = self.copy_tokens(None, keys.len());
                self.track_copy(id, *group, None, tokens);
                self.flush(executor);
                executor.map(
                    *group,
                    vec![Mapping {
                        slot: u32::MAX,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            // A swap-out copies a lent owner's device blocks into host blocks: like a store, it
            // fills no rank table entry and is queued for the next batch of its group's workers,
            // with one host part set per block (`parts`).
            (runtime::Request::SwapOut { .. }, Completion::Copy { group, parts, .. }) => {
                let tokens = self.copy_tokens(None, parts.len());
                self.track_copy(id, *group, None, tokens);
                self.flush(executor);
                executor.map(
                    *group,
                    vec![Mapping {
                        slot: u32::MAX,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            // A clone's copy is queued for the next batch of its group's workers, and once its
            // `Finish` is answered `Cloned` the owner's pages it filled are entered writable.
            (
                runtime::Request::Clone { owner, class, .. }
                | runtime::Request::Load { owner, class, .. },
                Completion::Copy { group, keys, .. },
            ) => {
                let tokens = self.copy_tokens(Some(*class), keys.len());
                self.track_copy(id, *group, Some(*owner), tokens);
                self.filling.insert(id.0, *owner);
                self.give(executor, *owner, id, request, completion);
            }
            (runtime::Request::Finish { copy, .. }, completion) => {
                // The copy's result: it holds its request no longer.
                self.copies.remove(&copy.0);
                if let Some(owner) = self.filling.remove(&copy.0)
                    && matches!(
                        completion,
                        Completion::Cloned | Completion::Loaded | Completion::Duplicate
                    )
                {
                    self.give(executor, owner, id, request, completion);
                }
            }
            (_, Completion::Shortage { rollback_pages, .. }) if !rollback_pages.is_empty() => {
                self.map_freed_pages(rollback_pages);
            }
            _ => {}
        }
    }

    /// The positions of `owner` that requests submitted after its request `number` take away
    /// (as [`taken_away`] states each): those written under a later number, and every one being
    /// stamped, waiting for the owner's growth or held, which reach the pool after every request
    /// written.
    fn superseded(&self, owner: OwnerId, number: u64) -> Vec<Option<(u8, u32, u32)>> {
        let mut taken: Vec<Option<(u8, u32, u32)>> = self
            .given_up
            .iter()
            .filter(|given| given.owner == owner && given.number > number)
            .map(|given| given.positions)
            .collect();
        let pending = self
            .stamping
            .values()
            .filter(|waiting| waiting.owner == Some(owner))
            .flat_map(|waiting| {
                std::iter::once(&waiting.request)
                    .chain(waiting.following.iter().map(|(req, _)| req))
            })
            .chain(
                self.behind_grows
                    .get(&owner)
                    .into_iter()
                    .flat_map(|(_, waiting)| waiting.iter().map(|(req, _)| req)),
            )
            .chain(
                self.held_iter()
                    .filter(|request| super::types::owner_of(request) == Some(owner)),
            );
        taken.extend(pending.filter_map(taken_away));
        taken
    }

    /// Drops each record of [`Pair::given_up`] written no later than every request of its owner
    /// still outstanding: it supersedes no completion still to be read.
    fn prune_given_up(&mut self) {
        if self.given_up.is_empty() {
            return;
        }
        let mut earliest: HashMap<OwnerId, u64> = HashMap::new();
        for (&number, (owner, request, _, _)) in &self.outstanding {
            // A `Grow` acts for each of its items' owners, until their items are answered.
            let owners: Vec<OwnerId> = match request {
                runtime::Request::Grow { items, .. } => items
                    .iter()
                    .map(|(of, _)| *of)
                    .filter(|of| self.item_unanswered(number, *of))
                    .collect(),
                _ => owner.iter().copied().collect(),
            };
            for owner in owners {
                let first = earliest.entry(owner).or_insert(number);
                *first = (*first).min(number);
            }
        }
        self.given_up.retain(|given| {
            earliest
                .get(&given.owner)
                .is_some_and(|first| given.number > *first)
        });
    }

    /// Hands a completion that gives entries of `owner` to the executor under its slot, or keeps
    /// it until its `Attached` is read.
    fn give(
        &mut self,
        executor: &dyn Executor,
        owner: OwnerId,
        id: runtime::RequestId,
        request: &runtime::Request,
        completion: &Completion,
    ) {
        let Some(attached) = self.owners.get(&owner).copied() else {
            return;
        };
        match attached.slot {
            Some(slot) => {
                self.flush(executor);
                executor.map(
                    attached.group,
                    vec![Mapping {
                        slot,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            None => self.unmapped.entry(owner).or_default().push((
                id,
                request.clone(),
                completion.clone(),
            )),
        }
    }

    /// Keeps a `Freed` the pool wrote of its own for the group of each page's arena
    /// ([`Pair::map_freed_pages`]), and queues a `Move` for the step that starts it
    /// ([`Pair::start_moves`]). A `Fixed` changes no table a worker reads: only the scheduler's
    /// allocator applies it.
    fn unsolicited(&mut self, completion: &Completion) {
        match completion {
            // A move waits for the step that starts it within the group's copy budget.
            Completion::Move { page, .. } => {
                if let Some(group) = self.arenas.get(&page.arena) {
                    self.moves
                        .push_back((*group, page.bytes, completion.clone()));
                }
            }
            Completion::Freed { pages } => self.map_freed_pages(pages),
            _ => {}
        }
    }

    /// Splits freed (or atomically rolled-back `Shortage`) pages by arena group and keeps each
    /// group's pages for its next `Freed` ([`Pair::flush`]), which goes to the executor's device
    /// tables before any later `map`: a completion that gives a freed place out again is mapped
    /// after the tables took the place as freed.
    fn map_freed_pages(&mut self, pages: &[Page]) {
        for page in pages {
            let Some(group) = self.arenas.get(&page.arena).copied() else {
                continue;
            };
            match self
                .pending_freed
                .iter_mut()
                .find(|(known, _)| *known == group)
            {
                Some((_, list)) => list.push(*page),
                None => self.pending_freed.push((group, vec![*page])),
            }
        }
    }

    /// Whether any pool-initiated move is queued waiting to be mapped onto a worker group.
    pub(super) fn has_moves(&self) -> bool {
        !self.moves.is_empty()
    }

    /// Passes the executor the moves the pool asked for, in order, at most `budget` bytes of them
    /// per group in this step (`worker_config.copy_budget`) for groups where `may_start` allows
    /// starting a new slice: a move larger than the budget starts alone, a zero-copy alias move
    /// (`is_zero_copy`) charges 0 bytes against the budget so every alias move starts together,
    /// and a group whose budget the next move exceeds starts no later one this step. Returns each
    /// group it passed moves to with whether any zero-copy alias move was started on it.
    pub(super) fn start_moves(
        &mut self,
        executor: &dyn Executor,
        budget: u64,
        mut may_start: impl FnMut(GroupId) -> bool,
        is_zero_copy: impl Fn(&Completion) -> bool,
    ) -> Vec<(GroupId, bool)> {
        if self.moves.is_empty() {
            return Vec::new();
        }
        self.flush(executor);
        let mut started: HashMap<GroupId, (u64, bool)> = HashMap::new();
        // Each group's moves of this step, in the pool's order: one hand-off per group, whose
        // workers apply them as consecutive table jobs before the group's next batch.
        let mut passed: Vec<(GroupId, Vec<Mapping>)> = Vec::new();
        let mut closed: Vec<GroupId> = Vec::new();
        let mut waiting = VecDeque::new();
        while let Some((group, bytes, completion)) = self.moves.pop_front() {
            if !closed.contains(&group) && !started.contains_key(&group) && !may_start(group) {
                closed.push(group);
            }
            let zero_copy = is_zero_copy(&completion);
            let charge = if zero_copy { 0 } else { bytes };
            let (moved, has_zero) = started.get(&group).copied().unwrap_or((0, false));
            let fits =
                budget == 0 || charge == 0 || moved == 0 || moved.saturating_add(charge) <= budget;
            if closed.contains(&group) || !fits {
                if !closed.contains(&group) {
                    closed.push(group);
                }
                waiting.push_back((group, bytes, completion));
                continue;
            }
            started.insert(group, (moved.saturating_add(charge), has_zero || zero_copy));
            let mapping = Mapping {
                slot: NO_SLOT,
                id: runtime::RequestId(0),
                request: None,
                completion,
            };
            match passed.iter_mut().find(|(of, _)| *of == group) {
                Some((_, mappings)) => mappings.push(mapping),
                None => passed.push((group, vec![mapping])),
            }
        }
        for (group, mappings) in passed {
            executor.map(group, mappings);
        }
        self.moves = waiting;
        started
            .into_iter()
            .map(|(group, (_, urgent))| (group, urgent))
            .collect()
    }

    /// Passes the queued stamps and then the freed pages to the executor: both go before any
    /// later `map`, so a worker applies the requests in the order the scheduler stated them and
    /// takes a place as freed, after the release that left it unnamed, before a completion gives
    /// it out again.
    pub(super) fn flush(&mut self, executor: &dyn Executor) {
        for (group, requests) in std::mem::take(&mut self.pending_stamps) {
            executor.stamp(group, requests);
        }

        for (group, pages) in std::mem::take(&mut self.pending_freed) {
            executor.map(
                group,
                vec![Mapping {
                    slot: NO_SLOT,
                    id: runtime::RequestId(0),
                    request: None,
                    completion: Completion::Freed { pages },
                }],
            );
        }
    }

    /// The most bytes the completion of `request` takes in the completion queue, derived directly
    /// from the protocol's authoritative wire bounds (`storage::runtime::wire`), padded, at most a
    /// whole ring.
    fn response_bytes(&self, lane: Lane, request: &runtime::Request) -> usize {
        use runtime::wire;
        let ring = self.ring_on(lane);

        let payload = match request {
            runtime::Request::Detach { .. }
            | runtime::Request::Release { .. }
            | runtime::Request::Commit { .. }
            | runtime::Request::Lend { .. }
            | runtime::Request::Reply { .. }
            | runtime::Request::Moved { .. }
            | runtime::Request::Instance
            | runtime::Request::Lease { .. } => Some(wire::max_status_payload()),
            runtime::Request::Finish { .. } => Some(wire::max_finish_payload()),
            runtime::Request::Attach { .. } => Some(wire::max_attached_payload()),
            runtime::Request::SetTarget { .. } => Some(wire::max_resized_payload()),
            runtime::Request::Evict { keys } | runtime::Request::EvictHost { keys } => {
                Some(wire::max_evicted_payload(keys.len()))
            }
            runtime::Request::Store { keys, .. } => {
                let pages = self.max_class_pages();
                Some(wire::max_store_copy_payload(keys.len(), pages))
            }
            runtime::Request::Pin { class, keys, .. } => self
                .shape(*class)
                .map(|shape| wire::max_pinned_payload(keys.len(), shape.pages)),
            runtime::Request::Take { class, count, .. } => self
                .shape(*class)
                .map(|shape| wire::max_taken_payload(*count as usize, shape.pages)),
            // One `Imported { pages }` (or incremental `Followed { blocks, pages, done }` / smaller
            // `Shortage`/`Failed`/`Refused`), plus allocator `Upcall`s.
            runtime::Request::Import { tables, follow, .. } => {
                if *follow {
                    // Open streaming follows are long-lived asynchronous subscriptions that stay
                    // in `self.outstanding` across steps until the lender finishes/lends or the
                    // follower detaches, and the Storage Server buffers their incremental
                    // `Followed` completions via `served.push_pending` just like unsolicited
                    // `RequestId(0)` events (`Upcall`/`Freed`/`Fixed`/`Returned`). Reserving any
                    // non-zero `owed` bytes on `Lane::Hot` permanently deadlocks every `ring`-
                    // bounded request (`Request::Owners`, `Request::List`, `Request::Load`,
                    // `Request::Clone`, or any large `Grow`/final `Import` clamping to `ring`)
                    // because `owed + ring > ring` holds until the open follow closes.
                    return 0;
                }
                let mut total_pages: usize = 0;
                let mut upcalls: usize = 0;
                for &(class, _, count) in tables {
                    let Some(shape) = self.shape(class) else {
                        return ring;
                    };
                    let pages = (count as usize).saturating_mul(shape.pages);
                    total_pages = total_pages.saturating_add(pages);
                    let ask = wire::framed_record_bytes(ring, wire::max_upcall_payload(pages, 0));
                    upcalls = upcalls.saturating_add(ask);
                }
                let imported = wire::framed_record_bytes(
                    ring,
                    wire::max_imported_payload(total_pages)
                        .max(wire::max_shortage_payload(total_pages)),
                );
                return imported.saturating_add(upcalls).min(ring);
            }
            // One `Place` (or `Shortage`) per item, plus the allocator's `Upcall` over their pages.
            runtime::Request::Grow { items, .. } => {
                return items
                    .iter()
                    .try_fold(GrowBytes::default(), |sizes, (_, reaches)| {
                        Some(sizes.with(self.item_bytes(reaches)?))
                    })
                    .map_or(ring, |sizes| sizes.total(ring));
            }
            _ => None,
        };

        payload.map_or(ring, |bytes| wire::framed_record_bytes(ring, bytes))
    }

    /// The block shape of context class `class`.
    fn shape(&self, class: u8) -> Option<ClassShape> {
        self.classes.get(usize::from(class)).copied().flatten()
    }

    /// The bytes of one ring on `lane`, with its length word.
    fn ring_on(&self, lane: Lane) -> usize {
        self.queue.max_record_on(lane) + LENGTH_WORD
    }

    /// The bytes of the hot-lane ring, with its length word.
    fn ring(&self) -> usize {
        self.ring_on(Lane::Hot)
    }

    /// The most a `Grow` item of `reaches` adds to its request's response: the larger of its
    /// `Place` and `Shortage` payloads, and the pages it may ask the allocator for. `None` for a
    /// reach of no context class.
    fn item_bytes(&self, reaches: &[(u8, u32)]) -> Option<GrowBytes> {
        use runtime::wire;
        let (place_payload, pages) = reaches.iter().try_fold(
            (wire::PLACE_HEADER_BYTES, 0usize),
            |(payload, pages), (class, through)| {
                let shape = self.shape(*class)?;
                let blocks = match shape.positions {
                    Some(positions) => through.div_ceil(positions.max(1)) as usize,
                    None => 1,
                };
                let block = wire::placed_block_bytes(shape.pages);
                Some((
                    payload.saturating_add(blocks.saturating_mul(block)),
                    pages.saturating_add(blocks.saturating_mul(shape.pages)),
                ))
            },
        )?;
        let item_payload = place_payload.max(wire::max_shortage_payload(pages));
        Some(GrowBytes {
            places: wire::framed_record_bytes(self.ring(), item_payload),
            pages,
        })
    }
}

/// The most a `Grow`'s response takes of the completion queue, summed over its items: a `Place`
/// (or `Shortage`) record per item, and the allocator's `Upcall` over every page the items may
/// need.
#[derive(Clone, Copy, Debug, Default)]
struct GrowBytes {
    /// The framed bytes of the items' `Place`/`Shortage` records.
    places: usize,
    /// The pages the items may ask for.
    pages: usize,
}

impl GrowBytes {
    /// These items' bytes and those of `item`.
    fn with(self, item: GrowBytes) -> Self {
        Self {
            places: self.places.saturating_add(item.places),
            pages: self.pages.saturating_add(item.pages),
        }
    }

    /// The bytes of the whole response in a ring of `ring` bytes, at most the ring.
    fn total(self, ring: usize) -> usize {
        let ask = runtime::wire::framed_record_bytes(
            ring,
            runtime::wire::max_upcall_payload(self.pages, 0),
        );
        self.places.saturating_add(ask).min(ring)
    }
}

/// Whether two requests are the same but for their stamps, without cloning.
fn same_ignoring_stamps(one: &runtime::Request, other: &runtime::Request) -> bool {
    match (one, other) {
        (
            runtime::Request::Detach { owner: oa, .. },
            runtime::Request::Detach { owner: ob, .. },
        ) => oa == ob,
        (
            runtime::Request::Release {
                owner: oa,
                class: ca,
                at: aa,
                count: na,
                ..
            },
            runtime::Request::Release {
                owner: ob,
                class: cb,
                at: ab,
                count: nb,
                ..
            },
        ) => oa == ob && ca == cb && aa == ab && na == nb,
        (
            runtime::Request::Commit {
                owner: oa,
                class: ca,
                at: aa,
                key: ka,
                tokens: ta,
                ..
            },
            runtime::Request::Commit {
                owner: ob,
                class: cb,
                at: ab,
                key: kb,
                tokens: tb,
                ..
            },
        ) => oa == ob && ca == cb && aa == ab && ka == kb && ta == tb,
        (
            runtime::Request::Lend {
                owner: oa,
                lease: la,
                ..
            },
            runtime::Request::Lend {
                owner: ob,
                lease: lb,
                ..
            },
        ) => oa == ob && la == lb,
        (
            runtime::Request::Finish {
                copy: ca, ok: oa, ..
            },
            runtime::Request::Finish {
                copy: cb, ok: ob, ..
            },
        ) => ca == cb && oa == ob,
        (
            runtime::Request::Replicate {
                owner: oa,
                class: ca,
                at: aa,
                from: fa,
                group: ga,
                ..
            },
            runtime::Request::Replicate {
                owner: ob,
                class: cb,
                at: ab,
                from: fb,
                group: gb,
                ..
            },
        ) => oa == ob && ca == cb && aa == ab && fa == fb && ga == gb,
        (
            runtime::Request::Moved { id: ia, ok: oa, .. },
            runtime::Request::Moved { id: ib, ok: ob, .. },
        ) => ia == ib && oa == ob,
        _ => one == other,
    }
}

/// Whether `request` gives up blocks its owner holds, which a `Grow` of the owner submitted
/// before it may place: it must reach the pool and the executor's tables after that `Grow`'s
/// completion.
fn gives_up(request: &runtime::Request) -> bool {
    matches!(
        request,
        runtime::Request::Release { .. } | runtime::Request::Lend { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pair() -> (Pair, QueuePair) {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let classes = vec![Some(ClassShape {
            pages: 1,
            positions: Some(16),
        })];
        let pair = Pair::new(engine, HashMap::from([(0, GroupId(0))]), classes);
        // Drain any initial state; return engine-side Pair and pool-side QueuePair.
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}
        (pair, pool)
    }

    fn drain_pool(pool: &mut QueuePair) -> Vec<runtime::Request> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request(&mut record).unwrap() {
            let (_, req) = runtime::Request::decode(&record).unwrap();
            out.push(req);
        }
        out
    }

    /// An `Evict` or `Resize` submitted while an owner has a chain of requests behind a stamp
    /// (`Release` -> non-stamped request -> `Detach`) must still wait for the chained `Detach`
    /// once the leading `Release` returns its stamp; releasing it early sends `Evict`/`Resize(0)`
    /// to the pool ahead of the owner's `Detach`.
    #[test]
    fn evict_and_resize_wait_for_stamped_requests_queued_behind_an_earlier_stamp() {
        let (mut pair, mut pool) = test_pair();
        let owner = OwnerId(7);
        let group = GroupId(0);
        let key = storage::Key([1u8; 32]);

        pair.submit(runtime::Request::Attach { owner, group });
        // First stamped request for `owner` enters `stamping`.
        let release = runtime::Request::Release {
            owner,
            class: 0,
            at: 0,
            count: 1,
            after: Vec::new(),
        };
        pair.submit(release.clone());
        // A non-stamped request for `owner` queues in `waiting.following`, forcing the subsequent
        // `Detach` into `waiting.following` behind it rather than straight into `stamping`.
        pair.submit(runtime::Request::Pin {
            owner,
            class: 0,
            keys: vec![key],
            at: 0,
        });
        let detach = runtime::Request::Detach {
            owner,
            after: Vec::new(),
        };
        pair.submit(detach.clone());

        // Now submit `Evict` and `SetTarget(0)` — both must reach the pool AFTER `Detach`.
        pair.submit(runtime::Request::Evict { keys: vec![key] });
        pair.submit(runtime::Request::SetTarget { arena: 0, bytes: 0 });

        // First stamp (`Release`) returns; `Detach` is now queued for its own stamp.
        let mut stamped_release = release;
        if let Some(after) = stamps_of(&mut stamped_release) {
            after.push((group, 1));
        }
        pair.stamped(vec![stamped_release]);
        pair.post().unwrap();

        let written = drain_pool(&mut pool);
        assert!(
            !written.iter().any(|request| matches!(
                request,
                runtime::Request::Evict { .. } | runtime::Request::SetTarget { .. }
            )),
            "Evict/SetTarget jumped ahead of the owner's queued Detach: {written:?}"
        );

        // Once `Detach` returns its stamp, `Detach` reaches the pool ahead of `Evict`/`SetTarget`.
        let mut stamped_detach = detach;
        if let Some(after) = stamps_of(&mut stamped_detach) {
            after.push((group, 1));
        }
        pair.stamped(vec![stamped_detach]);
        pair.post().unwrap();

        let written_after = drain_pool(&mut pool);
        let detach_pos = written_after
            .iter()
            .position(|r| matches!(r, runtime::Request::Detach { .. }));
        let evict_pos = written_after
            .iter()
            .position(|r| matches!(r, runtime::Request::Evict { .. }));
        let resize_pos = written_after
            .iter()
            .position(|r| matches!(r, runtime::Request::SetTarget { .. }));
        assert!(
            matches!(
                (detach_pos, evict_pos, resize_pos),
                (Some(d), Some(e), Some(r)) if d < e && d < r
            ),
            "expected Detach before Evict and SetTarget: {written_after:?}"
        );
    }

    /// When several owners commit/release in the same step and `submit_grows` queues their next
    /// step's `Grow` items behind their pending stamps, returning the batched stamp coalesces
    /// those owners' `Grow` items back into one batched `Request::Grow` after every stamped
    /// `Commit`/`Release` rather than issuing `K` separate `Grow` requests (and `K` serial
    /// allocator `Upcall`/`Reply` roundtrips).
    #[test]
    fn post_stamp_grows_coalesce_into_a_single_batched_grow_after_stamps() {
        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owners = [OwnerId(1), OwnerId(2), OwnerId(3), OwnerId(4)];

        for &owner in &owners {
            pair.submit(runtime::Request::Attach { owner, group });
        }
        pair.post().unwrap();
        let _ = drain_pool(&mut pool);

        // Each owner commits a block from step 1 -> enters `stamping`.
        let mut commits = Vec::new();
        for (i, &owner) in owners.iter().enumerate() {
            let commit = runtime::Request::Commit {
                owner,
                class: 0,
                at: 0,
                key: storage::Key([i as u8 + 1; 32]),
                tokens: 16,
                after: Vec::new(),
            };
            pair.submit(commit.clone());
            commits.push(commit);
        }

        // Next decision calls `submit_grows` for step 2 while all four commits are stamping.
        let grow_items: Vec<GrowItem> =
            owners.iter().map(|&owner| (owner, vec![(0, 32)])).collect();
        pair.submit_grows(group, 2, grow_items);
        pair.post().unwrap();
        assert!(
            drain_pool(&mut pool).is_empty(),
            "grows must wait for each owner's pending stamp"
        );

        // The single batched stamp returns for all four commits.
        for commit in &mut commits {
            if let Some(after) = stamps_of(commit) {
                after.push((group, 1));
            }
        }
        pair.stamped(commits);
        pair.post().unwrap();

        let written = drain_pool(&mut pool);
        // Expected: 4 `Commit` records followed by exactly 1 coalesced `Grow` holding all 4 items.
        assert_eq!(
            written.len(),
            5,
            "expected 4 commits + 1 coalesced grow: {written:?}"
        );
        assert!(
            written[..4]
                .iter()
                .all(|req| matches!(req, runtime::Request::Commit { .. })),
            "all commits must precede the coalesced grow: {written:?}"
        );
        match &written[4] {
            runtime::Request::Grow {
                group: g,
                stamp,
                items,
            } => {
                assert_eq!(*g, group);
                assert_eq!(*stamp, 2);
                let got: Vec<OwnerId> = items.iter().map(|(owner, _)| *owner).collect();
                assert_eq!(got, owners);
            }
            other => panic!("expected coalesced Request::Grow, got {other:?}"),
        }
    }

    /// Multiple `Request::Import`s and a following `Request::Grow` reserve only their actual
    /// `Imported` + `Upcall` completion bytes rather than the whole completion ring, so all of
    /// them post concurrently without serializing imports or blocking grows of landed requests.
    #[test]
    fn imports_and_following_grows_post_concurrently_within_ring_room() {
        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owners = [OwnerId(1), OwnerId(2), OwnerId(3)];

        for &owner in &owners {
            pair.submit(runtime::Request::Attach { owner, group });
        }
        pair.post().unwrap();
        let _ = drain_pool(&mut pool);

        let import = |owner: OwnerId, lent: u64| runtime::Request::Import {
            owner,
            tables: vec![(0, 0, 2)],
            lender: runtime::Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(lent),
            },
            follow: false,
            transport: runtime::TransportCode(0),
            trace: 0,
        };
        pair.submit(import(OwnerId(1), 10));
        pair.submit(import(OwnerId(2), 11));
        pair.submit_grows(group, 1, vec![(OwnerId(3), vec![(0, 16)])]);
        pair.post().unwrap();

        let written = drain_pool(&mut pool);
        assert_eq!(
            written.len(),
            3,
            "both imports and the following grow must post concurrently: {written:?}"
        );
        assert!(matches!(
            written[0],
            runtime::Request::Import {
                owner: OwnerId(1),
                ..
            }
        ));
        assert!(matches!(
            written[1],
            runtime::Request::Import {
                owner: OwnerId(2),
                ..
            }
        ));
        assert!(matches!(written[2], runtime::Request::Grow { .. }));
    }

    /// A bulk eviction splits into chunks sized purely from the cold ring's quarter-capacity
    /// bound rather than a hardcoded key cap or a monolithic request that overflows the ring.
    #[test]
    fn bulk_evicts_split_into_bounded_slices() {
        let (mut pair, mut pool) = test_pair();
        let overhead =
            runtime::wire::framed_record_bytes(usize::MAX, runtime::wire::max_evicted_payload(0));
        let cap = ((pair.ring_on(Lane::Hot) / 4).saturating_sub(overhead)
            / runtime::wire::KEY_BYTES)
            .max(1);
        let total = cap * 2 + 5;
        let keys: Vec<storage::Key> = (0..total)
            .map(|index| {
                let mut bytes = [0u8; 32];
                bytes[..8].copy_from_slice(&(index as u64).to_le_bytes());
                storage::Key(bytes)
            })
            .collect();
        pair.submit_evicts(keys);
        pair.post().unwrap();

        let mut lengths = Vec::new();
        loop {
            let written = drain_pool(&mut pool);
            if written.is_empty() {
                break;
            }
            for request in written {
                match request {
                    runtime::Request::Evict { keys } => lengths.push(keys.len()),
                    other => panic!("expected Request::Evict, got {other:?}"),
                }
            }
            pair.post().unwrap();
        }
        assert_eq!(lengths, vec![cap, cap, 5]);
    }

    /// The requests written on `lane`, each with its number, in order.
    fn drain_lane(pool: &mut QueuePair, lane: Lane) -> Vec<(runtime::RequestId, runtime::Request)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request_on(lane, &mut record).unwrap() {
            out.push(runtime::Request::decode(&record).unwrap());
        }
        out
    }

    /// A maintenance eviction of more keys than one request carries travels on the cold lane,
    /// split into bounded requests, and a `Grow` submitted after it is written on the hot lane
    /// at once: the step's growth never waits behind the eviction on the lane the pool serves
    /// first.
    #[test]
    fn maintenance_evictions_travel_on_the_cold_lane_and_never_hold_a_later_grow() {
        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owner = OwnerId(3);
        pair.submit(runtime::Request::Attach { owner, group });
        pair.post().unwrap();
        assert_eq!(drain_lane(&mut pool, Lane::Hot).len(), 1);

        let cap = pair.max_cold_evict_keys();
        let total = cap * 2 + 5;
        let keys: Vec<storage::Key> = (0..total)
            .map(|index| {
                let mut bytes = [0u8; 32];
                bytes[..8].copy_from_slice(&(index as u64).to_le_bytes());
                storage::Key(bytes)
            })
            .collect();
        pair.submit_maintenance_evicts(keys.clone());
        pair.submit_grows(group, 1, vec![(owner, vec![(0, 16)])]);
        pair.post().unwrap();

        let hot = drain_lane(&mut pool, Lane::Hot);
        assert!(
            matches!(hot.as_slice(), [(_, runtime::Request::Grow { .. })]),
            "only the Grow is written on the hot lane: {hot:?}"
        );
        let mut evicted = Vec::new();
        let mut lengths = Vec::new();
        for (_, request) in drain_lane(&mut pool, Lane::Cold) {
            match request {
                runtime::Request::Evict { keys } => {
                    lengths.push(keys.len());
                    evicted.extend(keys);
                }
                other => panic!("expected Request::Evict on the cold lane, got {other:?}"),
            }
        }
        assert_eq!(lengths, vec![cap, cap, 5]);
        assert_eq!(evicted, keys, "the cold lane carries every key, in order");
    }

    /// A maintenance eviction submitted after a `Release` reaches the pool only once the pool
    /// answered that `Release`: the pool reads the two lanes independently, so being written
    /// after it is not enough for a block the `Release` gave up to be evicted rather than refused
    /// as still held.
    #[test]
    fn maintenance_eviction_is_written_after_the_release_ahead_of_it_was_answered() {
        let (mut pair, mut pool) = test_pair();
        let owner = OwnerId(7);
        let group = GroupId(0);
        let key = storage::Key([9u8; 32]);
        pair.submit(runtime::Request::Attach { owner, group });
        pair.post().unwrap();
        let attach = drain_lane(&mut pool, Lane::Hot);

        let release = runtime::Request::Release {
            owner,
            class: 0,
            at: 0,
            count: 1,
            after: Vec::new(),
        };
        pair.submit(release.clone());
        pair.submit_maintenance_evicts(vec![key]);
        pair.post().unwrap();
        assert!(
            drain_lane(&mut pool, Lane::Cold).is_empty(),
            "the eviction waits while the Release is being stamped"
        );

        // The Release's stamp returns: the Release is written, the eviction still waits for the
        // pool's answer to it.
        let mut stamped = release;
        if let Some(after) = stamps_of(&mut stamped) {
            after.push((group, 1));
        }
        pair.stamped(vec![stamped]);
        pair.post().unwrap();
        let hot = drain_lane(&mut pool, Lane::Hot);
        let release_id = match hot.as_slice() {
            [(id, runtime::Request::Release { .. })] => *id,
            other => panic!("expected the Release on the hot lane, got {other:?}"),
        };
        assert!(
            drain_lane(&mut pool, Lane::Cold).is_empty(),
            "the eviction waits until the pool answered the Release"
        );

        struct NoopExecutor;
        impl Executor for NoopExecutor {
            fn submit(&self, _: crate::batch::ScheduleOutput) {}
            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}
            fn stamp(&self, _: GroupId, _: Vec<runtime::Request>) {}
        }
        let mut record = Vec::new();
        Completion::Attached { slot: 0 }.encode(attach[0].0, &mut record);
        assert!(pool.complete_on(Lane::Hot, &record).unwrap());
        record.clear();
        Completion::Done.encode(release_id, &mut record);
        assert!(pool.complete_on(Lane::Hot, &record).unwrap());
        while pair.next_completion(&NoopExecutor).unwrap().is_some() {}
        pair.post().unwrap();

        let cold = drain_lane(&mut pool, Lane::Cold);
        assert!(
            matches!(cold.as_slice(), [(_, runtime::Request::Evict { keys })] if keys == &vec![key]),
            "the eviction is written on the cold lane once the Release was answered: {cold:?}"
        );
    }

    /// Dual-lane v4 isolation: saturating the cold lane with background `List`/`Evict` requests
    /// never blocks hot-lane `Attach`/`Grow`/`SetTarget` traffic, and hot-lane completions always
    /// drain strictly ahead of cold-lane completions.
    #[test]
    fn dual_lane_isolates_hot_from_cold_and_prioritizes_hot_completions() {
        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owner = OwnerId(7);

        // Saturate the cold lane until its held queue retains unanswered background work.
        for _ in 0..8 {
            pair.submit_cold(runtime::Request::List);
        }
        pair.post().unwrap();
        assert!(
            pair.holds_on(storage::queue::Lane::Cold),
            "saturated cold lane must hold excess List requests"
        );
        assert!(
            !pair.holds_on(storage::queue::Lane::Hot),
            "cold-lane saturation must not backpressure the hot lane"
        );

        // Hot-lane Attach + Grow must post immediately even while the cold lane is held.
        pair.submit(runtime::Request::Attach { owner, group });
        pair.submit_grows(group, 1, vec![(owner, vec![(0, 16)])]);
        pair.post().unwrap();

        let mut rec = Vec::new();
        let mut hot_reqs = Vec::new();
        while pool
            .next_request_on(storage::queue::Lane::Hot, &mut rec)
            .unwrap()
        {
            hot_reqs.push(runtime::Request::decode(&rec).unwrap());
        }
        assert_eq!(
            hot_reqs.len(),
            2,
            "hot-lane Attach and Grow must post despite cold-lane saturation: {hot_reqs:?}"
        );
        assert!(matches!(hot_reqs[0].1, runtime::Request::Attach { .. }));
        assert!(matches!(hot_reqs[1].1, runtime::Request::Grow { .. }));

        // Enqueue a cold completion first, then a hot completion: `take()` must deliver Hot
        // strictly before Cold.
        let mut cold_id = None;
        while pool
            .next_request_on(storage::queue::Lane::Cold, &mut rec)
            .unwrap()
        {
            let (id, _) = runtime::Request::decode(&rec).unwrap();
            cold_id.get_or_insert(id);
        }
        let cold_id = cold_id.expect("at least one cold List posted");
        let hot_id = hot_reqs[0].0;

        rec.clear();
        runtime::Completion::Listing { keys: Vec::new() }.encode(cold_id, &mut rec);
        assert!(pool.complete_on(storage::queue::Lane::Cold, &rec).unwrap());
        rec.clear();
        runtime::Completion::Done.encode(hot_id, &mut rec);
        assert!(pool.complete_on(storage::queue::Lane::Hot, &rec).unwrap());

        #[derive(Default)]
        struct NoopExec;
        impl super::super::Executor for NoopExec {
            fn submit(&self, _batch: super::super::ScheduleOutput) {}
            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}
            fn stamp(&self, _group: GroupId, _requests: Vec<runtime::Request>) {}
        }
        let exec = NoopExec;

        let first = pair
            .next_completion(&exec)
            .unwrap()
            .expect("hot completion arrives first");
        assert_eq!(first.0, hot_id);
        assert!(matches!(first.2, runtime::Completion::Done));
        let second = pair
            .next_completion(&exec)
            .unwrap()
            .expect("cold completion arrives second");
        assert_eq!(second.0, cold_id);
        assert!(matches!(second.2, runtime::Completion::Listing { .. }));
    }

    /// Atomic `Completion::Shortage { rollback_pages }` gives the executor a `Completion::Freed`
    /// of the rolled-back pages with the next flush, so device page tables release them without
    /// an extra completion record.
    #[test]
    fn shortage_with_rollback_pages_maps_atomic_freed_to_executor() {
        #[derive(Default)]
        struct Capture(std::sync::Mutex<Vec<runtime::Completion>>);
        impl super::super::Executor for Capture {
            fn submit(&self, _batch: super::super::ScheduleOutput) {}
            fn map(&self, _: GroupId, mappings: Vec<crate::scheduler::Mapping>) {
                self.0
                    .lock()
                    .unwrap()
                    .extend(mappings.into_iter().map(|mapping| mapping.completion));
            }
            fn stamp(&self, _group: GroupId, _requests: Vec<runtime::Request>) {}
        }

        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owner = OwnerId(9);
        let rolled = runtime::Page {
            arena: 0,
            offset: 4096,
            bytes: 4096,
        };
        pair.submit(runtime::Request::Attach { owner, group });
        pair.submit_grows(group, 1, vec![(owner, vec![(0, 16)])]);
        pair.post().unwrap();

        let mut rec = Vec::new();
        let mut grow_id = None;
        while pool.next_request(&mut rec).unwrap() {
            let (id, req) = runtime::Request::decode(&rec).unwrap();
            if matches!(req, runtime::Request::Grow { .. }) {
                grow_id = Some(id);
            }
        }
        let grow_id = grow_id.expect("Grow posted");
        rec.clear();
        runtime::Completion::Shortage {
            owner: Some(owner),
            rollback_pages: vec![rolled],
        }
        .encode(grow_id, &mut rec);
        assert!(pool.complete(&rec).unwrap());

        let exec = Capture::default();
        let (id, _req, _completion) = pair
            .next_completion(&exec)
            .unwrap()
            .expect("Shortage received");
        assert_eq!(id, grow_id);
        pair.flush(&exec);
        let mapped = exec.0.lock().unwrap();
        assert_eq!(
            mapped.as_slice(),
            &[runtime::Completion::Freed {
                pages: vec![rolled],
            }]
        );
    }

    /// The pool frees the pages of a region it reclaims one completion each. The pages freed
    /// between two flushes reach the executor as one `Freed`, in the order the pool freed them,
    /// and before the map of a completion read after them, which may give a freed place out
    /// again.
    #[test]
    fn the_pages_freed_in_one_drain_reach_the_executor_as_one_freed_before_a_later_map() {
        #[derive(Default)]
        struct Capture(std::sync::Mutex<Vec<runtime::Completion>>);
        impl super::super::Executor for Capture {
            fn submit(&self, _batch: super::super::ScheduleOutput) {}
            fn map(&self, _: GroupId, mappings: Vec<crate::scheduler::Mapping>) {
                self.0
                    .lock()
                    .unwrap()
                    .extend(mappings.into_iter().map(|mapping| mapping.completion));
            }
            fn stamp(&self, _group: GroupId, _requests: Vec<runtime::Request>) {}
        }

        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);
        let owner = OwnerId(9);
        let page = |index: u64| runtime::Page {
            arena: 0,
            offset: index * 4096,
            bytes: 4096,
        };
        pair.submit(runtime::Request::Attach { owner, group });
        pair.post().unwrap();

        let mut rec = Vec::new();
        let mut attach_id = None;
        while pool.next_request(&mut rec).unwrap() {
            let (id, req) = runtime::Request::decode(&rec).unwrap();
            if matches!(req, runtime::Request::Attach { .. }) {
                attach_id = Some(id);
            }
        }

        // Three pages freed one completion each, then the owner's attachment.
        for index in 1..=3 {
            rec.clear();
            runtime::Completion::Freed {
                pages: vec![page(index)],
            }
            .encode(runtime::RequestId(0), &mut rec);
            assert!(pool.complete(&rec).unwrap());
        }
        rec.clear();
        runtime::Completion::Attached { slot: 5 }
            .encode(attach_id.expect("Attach posted"), &mut rec);
        assert!(pool.complete(&rec).unwrap());

        let exec = Capture::default();
        while pair.next_completion(&exec).unwrap().is_some() {}
        pair.flush(&exec);

        let mapped = exec.0.lock().unwrap();
        assert_eq!(
            mapped.as_slice(),
            &[
                runtime::Completion::Freed {
                    pages: vec![page(1), page(2), page(3)],
                },
                runtime::Completion::Attached { slot: 5 },
            ]
        );
    }

    #[test]
    fn unstamped_commit_respects_owner_stamp_ordering_and_stays_unstamped() {
        let (mut pair, mut pool) = test_pair();
        let owner = OwnerId(42);
        let group = GroupId(0);
        let key = storage::Key([9u8; 32]);

        pair.submit(runtime::Request::Attach { owner, group });
        pair.post().unwrap();
        let _ = drain_pool(&mut pool);

        let release = runtime::Request::Release {
            owner,
            class: 0,
            at: 0,
            count: 1,
            after: Vec::new(),
        };
        pair.submit(release.clone());
        pair.submit_unstamped_commit(runtime::Request::Commit {
            owner,
            class: 0,
            at: 1,
            key,
            tokens: 16,
            after: Vec::new(),
        });
        pair.post().unwrap();
        assert!(
            drain_pool(&mut pool).is_empty(),
            "unstamped commit must wait behind the same owner's in-flight Release stamp"
        );

        let mut stamped_release = release;
        if let Some(after) = stamps_of(&mut stamped_release) {
            after.push((group, 5));
        }
        pair.stamped(vec![stamped_release]);
        pair.post().unwrap();

        let written = drain_pool(&mut pool);
        assert_eq!(written.len(), 2);
        assert!(matches!(written[0], runtime::Request::Release { .. }));
        assert!(matches!(
            written[1],
            runtime::Request::Commit { ref after, .. } if after.is_empty()
        ));
    }

    #[test]
    fn same_ignoring_stamps_matches_all_stamped_variants_without_cloning() {
        let group = GroupId(2);
        let cases: Vec<(runtime::Request, runtime::Request)> = vec![
            (
                runtime::Request::Detach {
                    owner: OwnerId(1),
                    after: vec![],
                },
                runtime::Request::Detach {
                    owner: OwnerId(1),
                    after: vec![(group, 7)],
                },
            ),
            (
                runtime::Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    count: 3,
                    after: vec![],
                },
                runtime::Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    count: 3,
                    after: vec![(group, 8)],
                },
            ),
            (
                runtime::Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    key: storage::Key([3u8; 32]),
                    tokens: 16,
                    after: vec![],
                },
                runtime::Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    key: storage::Key([3u8; 32]),
                    tokens: 16,
                    after: vec![(group, 9)],
                },
            ),
            (
                runtime::Request::Lend {
                    owner: OwnerId(1),
                    lease: 100,
                    after: vec![],
                },
                runtime::Request::Lend {
                    owner: OwnerId(1),
                    lease: 100,
                    after: vec![(group, 10)],
                },
            ),
            (
                runtime::Request::Finish {
                    copy: runtime::RequestId(4),
                    ok: true,
                    after: vec![],
                },
                runtime::Request::Finish {
                    copy: runtime::RequestId(4),
                    ok: true,
                    after: vec![(group, 11)],
                },
            ),
            (
                runtime::Request::Replicate {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    from: 1,
                    group,
                    after: vec![],
                },
                runtime::Request::Replicate {
                    owner: OwnerId(1),
                    class: 0,
                    at: 2,
                    from: 1,
                    group,
                    after: vec![(group, 12)],
                },
            ),
            (
                runtime::Request::Moved {
                    id: 5,
                    ok: true,
                    after: vec![],
                },
                runtime::Request::Moved {
                    id: 5,
                    ok: true,
                    after: vec![(group, 13)],
                },
            ),
        ];
        for (a, b) in &cases {
            assert!(same_ignoring_stamps(a, b), "expected match: {a:?} vs {b:?}");
        }
        assert!(!same_ignoring_stamps(&cases[0].0, &cases[1].0));
    }

    #[test]
    fn pair_wait_wakes_immediately_on_cancel_fd_and_timeout() {
        use std::io::Write as _;
        use std::os::fd::AsFd as _;
        use std::os::unix::net::UnixStream;

        let (pair, _pool) = test_pair();
        let seen = pair.signals();

        // A ready cancel descriptor interrupts wait immediately without waiting for the deadline.
        let (mut tx, rx) = UnixStream::pair().unwrap();
        tx.write_all(&[1u8]).unwrap();
        let started = Instant::now();
        let outcome = pair
            .wait(
                seen,
                Some(rx.as_fd()),
                Some(Instant::now() + Duration::from_secs(30)),
            )
            .expect("cancel wait succeeds");
        assert_eq!(outcome, WaitOutcome::Cancelled);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "cancel_fd must wake Pair::wait immediately"
        );

        // An expired deadline returns TimedOut without blocking.
        let timeout_outcome = pair
            .wait(seen, None, Some(Instant::now()))
            .expect("deadline wait succeeds");
        assert_eq!(timeout_outcome, WaitOutcome::TimedOut);
    }

    #[test]
    fn waiting_list_evict_and_set_target_travel_on_hot_lane_in_fifo_while_background_list_uses_cold_lane()
     {
        // Use a small ring (128 bytes) so hot submissions saturate `HotSub` while leaving `ColdSub`
        // completely empty, verifying that causal requests (`Lease`, `SetTarget`, shortage `Evict`,
        // waiting `List`) stay in strict FIFO on `Lane::Hot`, while background maintenance
        // `submit_cold(List)` travels independently on `Lane::Cold`.
        let mut pool = QueuePair::create(128, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let classes = vec![Some(ClassShape {
            pages: 1,
            positions: Some(16),
        })];
        let mut pair = Pair::new(engine, HashMap::from([(0, GroupId(0))]), classes);
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        // Fill `HotSub` with `Attach` requests until `held[Hot]` retains `Request::Lease`.
        for owner in 1..=8 {
            pair.submit(runtime::Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            });
        }
        pair.submit(runtime::Request::Lease { arena: 0 });
        pair.post().unwrap();
        assert!(
            pair.holds_on(Lane::Hot),
            "HotSub backpressure must leave Lease held on Lane::Hot"
        );

        // Submit waiting `SetTarget`, shortage `Evict`, and continuation `List` via `submit`
        // (`Lane::Hot` strict FIFO behind `Lease`), plus one background `submit_cold(List)` on
        // `Lane::Cold`.
        pair.submit(runtime::Request::SetTarget {
            arena: 0,
            bytes: 4096,
        });
        pair.submit(runtime::Request::Evict {
            keys: vec![storage::Key([7u8; 32])],
        });
        pair.submit(runtime::Request::List);
        pair.submit_cold(runtime::Request::List);
        pair.post().unwrap();

        // Background `submit_cold(List)` posts immediately on `Lane::Cold` with zero cross-lane
        // backpressure coupling while `SetTarget`, `Evict`, and waiting `List` stay queued
        // behind `Lease` on `Lane::Hot`.
        let mut cold_rec = Vec::new();
        assert!(
            pool.next_request_on(Lane::Cold, &mut cold_rec).unwrap(),
            "background submit_cold(List) must post independently on Lane::Cold"
        );
        let (_, cold_req) = runtime::Request::decode(&cold_rec).unwrap();
        assert!(matches!(cold_req, runtime::Request::List));
        assert!(!pool.next_request_on(Lane::Cold, &mut cold_rec).unwrap());

        struct NoopExecutor;
        impl Executor for NoopExecutor {
            fn submit(&self, _: crate::batch::ScheduleOutput) {}
            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}
            fn stamp(&self, _: GroupId, _: Vec<runtime::Request>) {}
        }

        // Drain `HotSub` and verify `Lease -> SetTarget -> Evict -> List` arrive in exact FIFO
        // order on `Lane::Hot`.
        let mut hot_seen = Vec::new();
        let executor = NoopExecutor;
        for _ in 0..8 {
            let mut rec = Vec::new();
            while pool.next_request_on(Lane::Hot, &mut rec).unwrap() {
                let (id, req) = runtime::Request::decode(&rec).unwrap();
                hot_seen.push(req);
                let mut comp = Vec::new();
                runtime::Completion::Done.encode(id, &mut comp);
                assert!(pool.complete_on(Lane::Hot, &comp).unwrap());
            }
            while pair.next_completion(&executor).unwrap().is_some() {}
            pair.post().unwrap();
            if !pair.holds_on(Lane::Hot) {
                while pool.next_request_on(Lane::Hot, &mut rec).unwrap() {
                    let (id, req) = runtime::Request::decode(&rec).unwrap();
                    hot_seen.push(req);
                    let mut comp = Vec::new();
                    runtime::Completion::Done.encode(id, &mut comp);
                    assert!(pool.complete_on(Lane::Hot, &comp).unwrap());
                }
                break;
            }
        }

        assert!(
            !pair.holds_on(Lane::Hot) && !pair.holds_on(Lane::Cold),
            "both lanes must drain cleanly once hot backpressure clears"
        );
        let lease_pos = hot_seen
            .iter()
            .position(|req| matches!(req, runtime::Request::Lease { arena: 0 }));
        let target_pos = hot_seen
            .iter()
            .position(|req| matches!(req, runtime::Request::SetTarget { .. }));
        let evict_pos = hot_seen
            .iter()
            .position(|req| matches!(req, runtime::Request::Evict { .. }));
        let list_pos = hot_seen
            .iter()
            .position(|req| matches!(req, runtime::Request::List));
        assert!(
            matches!((lease_pos, target_pos, evict_pos, list_pos), (Some(l), Some(t), Some(e), Some(li)) if l < t && t < e && e < li),
            "Lease -> SetTarget -> Evict -> waiting List must travel in strict FIFO on Lane::Hot: {hot_seen:?}"
        );
    }

    /// Parity test: verifies `Pair::response_bytes` strictly covers the actual worst-case framed
    /// wire length of every `Completion` the buffer pool can return (including dual-arena
    /// `Upcall { arena: Some, copy_of: Some(Page) }` and `Copy { encodings: Some }`).
    #[test]
    fn response_bytes_covers_worst_case_encoded_completions() {
        let (pair, _pool) = test_pair();
        let framed = |comp: runtime::Completion| -> usize {
            let mut buf = Vec::new();
            comp.encode(runtime::RequestId(u64::MAX), &mut buf);
            buf.len().next_multiple_of(8) + LENGTH_WORD
        };
        let sample_page = runtime::Page {
            arena: 1,
            offset: 4096,
            bytes: 2 * 1024 * 1024,
        };
        let worst_demand = runtime::Demand {
            owner: OwnerId(u64::MAX),
            context: 0,
            position: 9,
            arena: 1,
            bytes: 2 * 1024 * 1024,
            align: 4096,
            optional: true,
            copy_of: Some(runtime::Location::Page(sample_page)),
        };

        // `Request::Grow` with 2 blocks (32 positions): `Place` + `Upcall` (with arena=Some and
        // copy_of=Some(Page)).
        let grow_req = runtime::Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 32)])],
        };
        let place_bytes = framed(runtime::Completion::Place {
            owner: OwnerId(1),
            through: 32,
            blocks: vec![(0, 0, vec![sample_page]), (0, 1, vec![sample_page])],
        });
        let upcall_bytes = framed(runtime::Completion::Upcall {
            question: 1,
            migrate: false,
            demands: vec![worst_demand, worst_demand],
            held: None,
            arena: Some(1),
        });
        assert!(
            pair.response_bytes(Lane::Hot, &grow_req) >= place_bytes + upcall_bytes,
            "Grow budget {} must cover Place ({place_bytes}) + Upcall ({upcall_bytes})",
            pair.response_bytes(Lane::Hot, &grow_req)
        );

        // `Request::Store` with 2 keys: `Completion::Copy` with `encodings: Some`.
        let store_req = runtime::Request::Store {
            group: GroupId(0),
            keys: vec![storage::Key([1; 32]), storage::Key([2; 32])],
            tier: runtime::Medium::Host,
            reservation: None,
        };
        let copy_bytes = framed(runtime::Completion::Copy {
            group: GroupId(0),
            keys: vec![storage::Key([1; 32]), storage::Key([2; 32])],
            from: vec![sample_page, sample_page],
            to: vec![sample_page, sample_page],
            encodings: Some(([0xaa; 32], [0xbb; 32])),
            parts: vec![u64::MAX, u64::MAX],
        });
        assert!(
            pair.response_bytes(Lane::Hot, &store_req) >= copy_bytes,
            "Store budget {} must cover Copy ({copy_bytes})",
            pair.response_bytes(Lane::Hot, &store_req)
        );

        // `Request::Import` with 2 blocks: `Imported` + `Upcall`.
        let import_req = runtime::Request::Import {
            owner: OwnerId(1),
            tables: vec![(0, 0, 2)],
            lender: runtime::Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(2),
            },
            follow: false,
            transport: runtime::TransportCode(0),
            trace: 0,
        };
        let imported_bytes = framed(runtime::Completion::Imported {
            pages: vec![sample_page, sample_page],
        });
        assert!(
            pair.response_bytes(Lane::Hot, &import_req) >= imported_bytes + upcall_bytes,
            "Import budget {} must cover Imported ({imported_bytes}) + Upcall ({upcall_bytes})",
            pair.response_bytes(Lane::Hot, &import_req)
        );

        // `Request::SetTarget`: `Completion::Resized`.
        let target_req = runtime::Request::SetTarget {
            arena: 0,
            bytes: 1 << 30,
        };
        let resized_bytes = framed(runtime::Completion::Resized { bytes: 1 << 30 });
        assert!(pair.response_bytes(Lane::Cold, &target_req) >= resized_bytes);
    }

    /// A `Request::SwapOut` answered with `Completion::Copy` must forward its mapping to the
    /// group's executor and stay tracked in `copies` until its `Request::Finish` completes.
    #[test]
    fn swap_out_copy_forwards_mapping_to_executor_and_tracks_until_finish() {
        let (mut pair, mut pool) = test_pair();
        let group = GroupId(0);

        struct RecordingExecutor {
            mapped: std::cell::RefCell<Vec<(GroupId, Vec<Mapping>)>>,
        }
        impl Executor for RecordingExecutor {
            fn submit(&self, _: crate::batch::ScheduleOutput) {}
            fn map(&self, group: GroupId, mappings: Vec<Mapping>) {
                self.mapped.borrow_mut().push((group, mappings));
            }
            fn stamp(&self, _: GroupId, _: Vec<runtime::Request>) {}
        }

        let executor = RecordingExecutor {
            mapped: std::cell::RefCell::new(Vec::new()),
        };

        pair.submit(runtime::Request::SwapOut {
            owner: OwnerId(9),
            reservations: vec![(0, 1)],
        });
        pair.post().unwrap();

        let mut req_rec = Vec::new();
        assert!(pool.next_request(&mut req_rec).unwrap());
        let (swap_id, decoded) = runtime::Request::decode(&req_rec).unwrap();
        assert!(matches!(
            decoded,
            runtime::Request::SwapOut {
                owner: OwnerId(9),
                ..
            }
        ));

        let device_page = runtime::Page {
            arena: 0,
            offset: 0,
            bytes: 4096,
        };
        let host_page = runtime::Page {
            arena: 1,
            offset: 0,
            bytes: 4096,
        };
        let mut comp_rec = Vec::new();
        runtime::Completion::Copy {
            group,
            keys: Vec::new(),
            from: vec![device_page],
            to: vec![host_page],
            encodings: None,
            parts: vec![1],
        }
        .encode(swap_id, &mut comp_rec);
        assert!(pool.complete(&comp_rec).unwrap());

        let received = pair.next_completion(&executor).unwrap();
        assert!(matches!(
            received,
            Some((id, Some(runtime::Request::SwapOut { .. }), Completion::Copy { .. }))
                if id == swap_id
        ));

        let mapped = executor.mapped.borrow();
        assert_eq!(
            mapped.len(),
            1,
            "SwapOut copy must be forwarded to executor"
        );
        assert_eq!(mapped[0].0, group);
        assert_eq!(mapped[0].1.len(), 1);
        assert_eq!(mapped[0].1[0].slot, u32::MAX);
        assert_eq!(mapped[0].1[0].id, swap_id);
        assert!(matches!(
            mapped[0].1[0].request,
            Some(runtime::Request::SwapOut {
                owner: OwnerId(9),
                ..
            })
        ));
        assert!(
            pair.copies.contains_key(&swap_id.0),
            "SwapOut copy must be tracked until Finish completes"
        );
        drop(mapped);

        // Once Finish completes, the tracked copy entry clears.
        pair.submit(runtime::Request::Finish {
            copy: swap_id,
            ok: true,
            after: vec![(group, 1)],
        });
        pair.stamped(vec![runtime::Request::Finish {
            copy: swap_id,
            ok: true,
            after: vec![(group, 1)],
        }]);
        pair.post().unwrap();
        req_rec.clear();
        assert!(pool.next_request(&mut req_rec).unwrap());
        let (finish_id, finish_req) = runtime::Request::decode(&req_rec).unwrap();
        assert!(matches!(
            finish_req,
            runtime::Request::Finish { copy, .. } if copy == swap_id
        ));
        comp_rec.clear();
        runtime::Completion::Done.encode(finish_id, &mut comp_rec);
        assert!(pool.complete(&comp_rec).unwrap());
        let finished = pair.next_completion(&executor).unwrap();
        assert!(matches!(
            finished,
            Some((_, Some(runtime::Request::Finish { .. }), Completion::Done))
        ));
        assert!(!pair.copies.contains_key(&swap_id.0));
    }
}
