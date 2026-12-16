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

use std::collections::{HashMap, HashSet, VecDeque};
use std::os::fd::{AsRawFd as _, BorrowedFd};
use std::time::{Duration, Instant};

use hlse_core::Machine as _;
use hlse_core::serving::{
    CompletionKind, CopyKind, EntryMeta, OrderInput, OrderLane, OrderOutput, QueueOrder,
    RequestKind, ReturnedStampItem, TakeAway,
};
use storage::queue::Lane;
use storage::runtime::{self, Completion, GroupId, OwnerId, Page};
use storage::{Interest, QueuePair, Signals};

use super::catalogue::FastBuildHasher;

const fn lane_to_order(lane: Lane) -> OrderLane {
    match lane {
        Lane::Hot => OrderLane::Hot,
        Lane::Cold => OrderLane::Cold,
    }
}

const fn order_to_lane(lane: OrderLane) -> Lane {
    match lane {
        OrderLane::Hot => Lane::Hot,
        OrderLane::Cold => Lane::Cold,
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

/// The size of a context class's block as the completion bounds read it: the pages of one block,
/// and for an appended context the positions a block holds.
#[derive(Clone, Copy, Debug)]
pub(super) struct ClassShape {
    pub(super) pages: usize,
    pub(super) positions: Option<u32>,
}

/// The scheduler's end of its queue pair: a pure I/O, wire-framing, and payload shell around
/// [`hlse_core::serving::QueueOrder`].
pub(super) struct Pair {
    queue: QueuePair,
    /// Verified queue-pair ordering, fencing, stamping, and completion-tracking state machine.
    order: QueueOrder,
    /// Request payloads owned while queued, stamping, fenced, or outstanding, keyed by entry ID.
    payloads: HashMap<u64, runtime::Request>,
    /// Pure payload lookup index mapping each key present in a `Request::Evict` payload to its
    /// payload entry ID(s), keeping single-key held-evict cancellation O(1).
    evict_entries_by_key: HashMap<storage::Key, Vec<u64>, FastBuildHasher>,
    /// Pure payload lookup index counting `Request::Release` / `Request::Detach` payloads per
    /// owner in `payloads`, keeping `has_pending_releases_for_owners` O(|owners|).
    release_entries_by_owner: HashMap<OwnerId, usize, FastBuildHasher>,
    /// Buffered completion payloads awaiting their owner's `Attached` slot, keyed by mapping ID.
    unmapped_payloads: HashMap<u64, (runtime::RequestId, runtime::Request, Completion)>,
    /// Requests queued for each group's stamp, passed to the executor in one call per group
    /// before any `map`, after every message and at the end of every step ([`Pair::flush`]).
    pending_stamps: Vec<(GroupId, Vec<runtime::Request>)>,
    /// The pages of each group's arenas the pool stated free since the last [`Pair::flush`],
    /// which passes them to the executor as one `Freed` per group.
    pending_freed: Vec<(GroupId, Vec<Page>)>,
    /// Per arena (by number), the group whose device tables its pages are entered in.
    arenas: HashMap<u32, GroupId>,
    /// Per context class, its block's shape; `None` for a class that is no context.
    classes: Vec<Option<ClassShape>>,
    /// The moves the pool asked for and the executor was not passed yet, in the pool's order
    /// (the allocator's `migrate` order), each with the group of its page's arena.
    moves: VecDeque<(GroupId, u64, Completion)>,
    /// Monotonic clock anchor converting `Instant` bounds into nanosecond timestamps for
    /// [`QueueOrder`].
    epoch: Instant,
    /// The time copies' bounds are read on, as the scheduler last stated it, and the optional
    /// timeouts a copy's bound is set from: `prefetch_timeout_base`, and
    /// `prefetch_timeout_per_ki_token` for every 1024 tokens it moves ([`Pair::set_bounds`]).
    bounds: (Instant, Option<Duration>, Option<Duration>),
}

/// Classifies `request` into [`EntryMeta`] for [`QueueOrder`].
fn describe_request(request: &runtime::Request, allow_stamp: bool) -> EntryMeta {
    let owner = super::types::owner_of(request).map(|o| o.0);
    let take_away = match request {
        runtime::Request::Release {
            class, at, count, ..
        } => TakeAway::Range {
            class: *class,
            from: *at,
            to: at.saturating_add(*count),
        },
        runtime::Request::Lend { .. } | runtime::Request::Detach { .. } => TakeAway::All,
        _ => TakeAway::None,
    };
    let kind = match request {
        runtime::Request::Attach { owner, group } => RequestKind::Attach {
            owner: owner.0,
            group: u32::from(group.0),
        },
        runtime::Request::Detach { owner, .. } => RequestKind::Detach { owner: owner.0 },
        runtime::Request::Release { .. } => RequestKind::Release,
        runtime::Request::Lend { .. } => RequestKind::Lend,
        runtime::Request::Commit { .. } | runtime::Request::Seal { .. } => RequestKind::Commit,
        runtime::Request::Grow { .. } => RequestKind::Grow,
        runtime::Request::Evict { .. } => RequestKind::Evict,
        runtime::Request::SetTarget { .. } => RequestKind::SetTarget,
        runtime::Request::Reply { .. } | runtime::Request::Moved { .. } => {
            RequestKind::ReplyOrMoved
        }
        _ => RequestKind::Other,
    };
    let grow_owners = match request {
        runtime::Request::Grow { items, .. } => items.iter().map(|(o, _)| o.0).collect(),
        _ => Vec::new(),
    };
    let copy_kind = match request {
        runtime::Request::Store { group, .. } => CopyKind::Store {
            group: u32::from(group.0),
        },
        runtime::Request::Clone { owner, .. } | runtime::Request::Load { owner, .. } => {
            CopyKind::OwnerCopy { owner: owner.0 }
        }
        runtime::Request::SwapOut { .. } => CopyKind::SwapOut,
        runtime::Request::Finish { copy, .. } => CopyKind::Finish { copy: copy.0 },
        _ => CopyKind::None,
    };
    EntryMeta {
        kind,
        owner,
        allow_stamp,
        take_away,
        grow_owners,
        copy_kind,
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
        let now = Instant::now();
        Self {
            queue,
            order: QueueOrder::new(),
            payloads: HashMap::new(),
            evict_entries_by_key: HashMap::with_hasher(FastBuildHasher),
            release_entries_by_owner: HashMap::with_hasher(FastBuildHasher),
            unmapped_payloads: HashMap::new(),
            pending_stamps: Vec::new(),
            pending_freed: Vec::new(),
            arenas,
            classes,
            moves: VecDeque::new(),
            epoch: now,
            bounds: (now, None, None),
        }
    }

    /// The lane on which the most recent completion returned by [`Pair::next_completion`] was
    /// originally submitted (`None` for unsolicited pool messages).
    pub(super) fn last_completion_lane(&self) -> Option<Lane> {
        self.order.last_completion_lane().map(order_to_lane)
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

    fn instant_to_ns(&self, instant: Instant) -> u64 {
        u64::try_from(instant.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }

    /// The nanosecond deadline of a copy that moves `tokens` tokens, from the time last stated.
    fn deadline_ns_of(&self, tokens: u32) -> Option<u64> {
        let (now, base, per_ki_token) = self.bounds;
        proto::config::SchedulerConfig::copy_timeout_for(base, per_ki_token, tokens)
            .map(|timeout| self.instant_to_ns(now + timeout))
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

    fn queue_pending_stamp(&mut self, group: GroupId, request: runtime::Request) {
        match self
            .pending_stamps
            .iter_mut()
            .find(|(queued, _)| *queued == group)
        {
            Some((_, queued)) => queued.push(request),
            None => self.pending_stamps.push((group, vec![request])),
        }
    }

    fn insert_payload(&mut self, entry: u64, request: runtime::Request) {
        if let Some(prev) = self.payloads.remove(&entry) {
            self.unindex_payload(entry, &prev);
        }
        match &request {
            runtime::Request::Evict { keys } => {
                for &key in keys {
                    self.evict_entries_by_key
                        .entry(key)
                        .or_default()
                        .push(entry);
                }
            }
            runtime::Request::Release { owner, .. } | runtime::Request::Detach { owner, .. } => {
                *self.release_entries_by_owner.entry(*owner).or_insert(0) += 1;
            }
            _ => {}
        }
        self.payloads.insert(entry, request);
    }

    fn unindex_evict_key(&mut self, key: &storage::Key, entry: u64) {
        let empty = if let Some(entries) = self.evict_entries_by_key.get_mut(key) {
            entries.retain(|&id| id != entry);
            entries.is_empty()
        } else {
            false
        };
        if empty {
            self.evict_entries_by_key.remove(key);
        }
    }

    fn unindex_payload(&mut self, entry: u64, request: &runtime::Request) {
        match request {
            runtime::Request::Evict { keys } => {
                for key in keys {
                    self.unindex_evict_key(key, entry);
                }
            }
            runtime::Request::Release { owner, .. } | runtime::Request::Detach { owner, .. } => {
                let empty = if let Some(count) = self.release_entries_by_owner.get_mut(owner) {
                    *count = count.saturating_sub(1);
                    *count == 0
                } else {
                    false
                };
                if empty {
                    self.release_entries_by_owner.remove(owner);
                }
            }
            _ => {}
        }
    }

    fn remove_payload(&mut self, entry: u64) -> Option<runtime::Request> {
        let req = self.payloads.remove(&entry)?;
        self.unindex_payload(entry, &req);
        Some(req)
    }

    fn handle_give_up_stamp(&mut self, entry: u64, copy: u64, group: u32) {
        let group = GroupId(group as u8);
        let give_up = runtime::Request::Finish {
            copy: runtime::RequestId(copy),
            ok: false,
            after: Vec::new(),
        };
        self.insert_payload(entry, give_up.clone());
        self.queue_pending_stamp(group, give_up);
    }

    fn discard_unmapped(&mut self, mapping_ids: Vec<u64>) {
        for mid in mapping_ids {
            self.unmapped_payloads.remove(&mid);
        }
    }

    /// Gives up every copy whose bound passed by the time last stated (`kv_cache_config`'s
    /// prefetch timeouts): a stuck copy holds its request no longer.
    pub(super) fn give_up_late_copies(&mut self) -> usize {
        let now_ns = self.instant_to_ns(self.bounds.0);
        self.order.take(OrderInput::TickCopies { now_ns });
        let mut count = 0usize;
        while let Some(out) = self.order.next() {
            if let OrderOutput::SendGiveUpCopyStamp {
                entry, copy, group, ..
            } = out
            {
                tracing::warn!(
                    copy,
                    group = group as u8,
                    "a copy passed its bound: it is given up"
                );
                self.handle_give_up_stamp(entry, copy, group);
                count += 1;
            }
        }
        count
    }

    /// The earliest bound of a copy still carried out, for the loop's wake-up.
    pub(super) fn copy_due(&self) -> Option<Instant> {
        self.order
            .earliest_copy_deadline_ns()
            .map(|ns| self.epoch + Duration::from_nanos(ns))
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

    /// Whether the pool owes a response to a written request that may return room to `group`.
    ///
    /// Excludes long-lived streaming `Request::Import { follow: true }` subscriptions (which await
    /// incoming blocks rather than returning freed pages) and read-only/host-only queries
    /// (`List`, `Owners`, `Instance`, `Lease`, `Admission`, `EvictHost`).
    pub(super) fn owes_for_group(
        &self,
        group: GroupId,
        key_in_group: impl Fn(&storage::Key) -> bool,
    ) -> bool {
        self.order
            .outstanding_entries()
            .into_iter()
            .any(|(entry, owner)| {
                self.payloads.get(&entry).is_some_and(|request| {
                    self.request_may_return_to_group(
                        request,
                        owner.map(OwnerId),
                        group,
                        &key_in_group,
                    )
                })
            })
    }

    fn request_may_return_to_group(
        &self,
        request: &runtime::Request,
        owner: Option<OwnerId>,
        group: GroupId,
        key_in_group: &impl Fn(&storage::Key) -> bool,
    ) -> bool {
        match request {
            runtime::Request::Import { follow: true, .. }
            | runtime::Request::EvictHost { .. }
            | runtime::Request::Instance
            | runtime::Request::Lease { .. }
            | runtime::Request::Admission { .. }
            | runtime::Request::List
            | runtime::Request::Owners => false,
            runtime::Request::Attach { group: g, .. }
            | runtime::Request::Grow { group: g, .. }
            | runtime::Request::Store { group: g, .. } => *g == group,
            runtime::Request::SetTarget { arena, .. } => {
                self.arenas.get(arena).is_none_or(|&g| g == group)
            }
            runtime::Request::Finish { copy, .. } => self
                .order
                .copy_group(copy.0)
                .is_none_or(|g| g == u32::from(group.0)),
            runtime::Request::Evict { keys } => keys.iter().any(key_in_group),
            _ => owner
                .and_then(|id| self.order.group_of(id.0))
                .is_none_or(|g| g == u32::from(group.0)),
        }
    }

    /// Whether an `Evict` targeting a key matched by `key_in_group` waits to be written, behind
    /// releases or in order, or for its response.
    pub(super) fn evicting_for_group(&self, key_in_group: impl Fn(&storage::Key) -> bool) -> bool {
        let entry_matches = |entry: u64| {
            self.payloads.get(&entry).is_some_and(|request| {
                matches!(request, runtime::Request::Evict { keys } if keys.iter().any(&key_in_group))
            })
        };
        self.order
            .held_evict_entries()
            .into_iter()
            .any(entry_matches)
            || self
                .order
                .outstanding_evict_entries()
                .into_iter()
                .any(entry_matches)
    }

    /// Whether any `Release` or `Detach` belonging to `group` is still awaiting stamping on the
    /// worker, queued behind a `Grow`, held for ring space, or unanswered by the buffer pool.
    pub(super) fn has_pending_releases_for_group(&self, group: GroupId) -> bool {
        self.pending_stamps.iter().any(|(queued, reqs)| {
            *queued == group
                && reqs.iter().any(|req| {
                    matches!(
                        req,
                        runtime::Request::Release { .. } | runtime::Request::Detach { .. }
                    )
                })
        }) || self.release_entries_by_owner.keys().any(|owner| {
            self.order
                .group_of(owner.0)
                .is_none_or(|g| g == u32::from(group.0))
        })
    }

    /// Whether any `Release` or `Detach` for an owner in `owners` is still awaiting stamping,
    /// queued behind a `Grow`, held for ring space, or unanswered by the buffer pool.
    pub(super) fn has_pending_releases_for_owners(
        &self,
        owners: &std::collections::BTreeSet<OwnerId>,
    ) -> bool {
        if owners.is_empty() {
            return false;
        }
        let matches_owner = |request: &runtime::Request| {
            matches!(
                request,
                runtime::Request::Release { owner, .. } | runtime::Request::Detach { owner, .. }
                    if owners.contains(owner)
            )
        };
        self.pending_stamps
            .iter()
            .any(|(_, reqs)| reqs.iter().any(matches_owner))
            || owners
                .iter()
                .any(|owner| self.release_entries_by_owner.contains_key(owner))
    }

    /// Whether an `Evict` waits to be written, behind releases or in order, or for its response.
    pub(super) fn evicting(&self) -> bool {
        self.order.evicting()
    }

    /// Whether any unsent `Request::Evict` is still held locally (in either lane's held queue,
    /// waiting behind pending stamps, or waiting for the cold lane's fence).
    pub(super) fn has_held_evicts(&self) -> bool {
        self.order.has_held_evicts()
    }

    /// Removes `key` from any unsent `Request::Evict` still held locally in O(1) via the pure
    /// payload reverse index, dropping records whose key list becomes empty.
    pub(super) fn cancel_held_evict_key(&mut self, key: &storage::Key) {
        let Some(entries) = self.evict_entries_by_key.get(key) else {
            return;
        };
        let matched: Vec<u64> = entries
            .iter()
            .copied()
            .filter(|&entry| self.order.is_held_evict_entry(entry))
            .collect();
        if matched.is_empty() {
            return;
        }
        let mut dropped = Vec::new();
        for entry in matched {
            let empty =
                if let Some(runtime::Request::Evict { keys }) = self.payloads.get_mut(&entry) {
                    keys.retain(|k| k != key);
                    keys.is_empty()
                } else {
                    false
                };
            self.unindex_evict_key(key, entry);
            if empty {
                self.remove_payload(entry);
                dropped.push(entry);
            }
        }
        if !dropped.is_empty() {
            self.order.take(OrderInput::CancelHeldEvicts { dropped });
        }
    }

    /// Removes all keys in `keys` from unsent `Request::Evict` records still held locally,
    /// using the smaller of `|keys|` and held evict entries so both small commits and large
    /// catalogue listings stay linear.
    pub(super) fn cancel_held_evict_keys<S: std::hash::BuildHasher>(
        &mut self,
        keys: &HashSet<storage::Key, S>,
    ) {
        if keys.is_empty() || self.evict_entries_by_key.is_empty() {
            return;
        }
        if keys.len() > self.evict_entries_by_key.len() {
            self.cancel_held_evicts(|key| keys.contains(key));
            return;
        }
        let mut affected: HashSet<u64, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
        for key in keys {
            if let Some(entries) = self.evict_entries_by_key.get(key) {
                for &entry in entries {
                    if self.order.is_held_evict_entry(entry) {
                        affected.insert(entry);
                    }
                }
            }
        }
        if affected.is_empty() {
            return;
        }
        let mut dropped = Vec::new();
        let mut removed_pairs: Vec<(storage::Key, u64)> = Vec::new();
        for entry in affected {
            let empty = if let Some(runtime::Request::Evict { keys: evict_keys }) =
                self.payloads.get_mut(&entry)
            {
                evict_keys.retain(|k| {
                    if keys.contains(k) {
                        removed_pairs.push((*k, entry));
                        false
                    } else {
                        true
                    }
                });
                evict_keys.is_empty()
            } else {
                false
            };
            if empty {
                self.remove_payload(entry);
                dropped.push(entry);
            }
        }
        for (key, entry) in removed_pairs {
            self.unindex_evict_key(&key, entry);
        }
        if !dropped.is_empty() {
            self.order.take(OrderInput::CancelHeldEvicts { dropped });
        }
    }

    /// Removes keys matching `cancel` from unsent `Request::Evict` records still held locally in
    /// either lane's held queue, behind pending stamps, or behind the cold lane's fence, dropping
    /// records whose key list becomes empty.
    ///
    /// Called when a catalogue listing or commit re-learns live keys so a stale unsent `Evict`
    /// queued before the listing cannot destroy a block `Serving` now considers live.
    pub(super) fn cancel_held_evicts(&mut self, mut cancel: impl FnMut(&storage::Key) -> bool) {
        if self.evict_entries_by_key.is_empty() {
            return;
        }
        let candidates = self.order.held_evict_entries();
        let mut dropped = Vec::new();
        let mut removed_pairs: Vec<(storage::Key, u64)> = Vec::new();
        for entry in candidates {
            let empty =
                if let Some(runtime::Request::Evict { keys }) = self.payloads.get_mut(&entry) {
                    keys.retain(|key| {
                        if cancel(key) {
                            removed_pairs.push((*key, entry));
                            false
                        } else {
                            true
                        }
                    });
                    keys.is_empty()
                } else {
                    false
                };
            if empty {
                self.remove_payload(entry);
                dropped.push(entry);
            }
        }
        for (key, entry) in removed_pairs {
            self.unindex_evict_key(&key, entry);
        }
        if !dropped.is_empty() {
            self.order.take(OrderInput::CancelHeldEvicts { dropped });
        }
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
        self.order.holds_on(lane_to_order(lane))
    }

    /// The group `owner` is attached to, while it is.
    pub(super) fn group_of(&self, owner: OwnerId) -> Option<GroupId> {
        self.order.group_of(owner.0).map(|g| GroupId(g as u8))
    }

    /// Forgets `owner`, which a lend that took effect now holds: the pool releases it when the
    /// lend ends (its importer returns it or its lease passes), so the scheduler detaches it
    /// never, and the completions waiting for its slot go with it.
    pub(super) fn lent(&mut self, owner: OwnerId) {
        self.order.take(OrderInput::Lent { owner: owner.0 });
        while let Some(out) = self.order.next() {
            if let OrderOutput::DiscardUnmapped { mapping_ids } = out {
                self.discard_unmapped(mapping_ids);
            }
        }
    }

    /// The slot row of `owner` on its group, once its `Attached` was read.
    pub(super) fn slot_of(&self, owner: OwnerId) -> Option<u32> {
        self.order.slot_of(owner.0)
    }

    fn submit_ordered(
        &mut self,
        request: runtime::Request,
        lane: OrderLane,
        direct_cold: bool,
        allow_stamp: bool,
    ) {
        let meta = describe_request(&request, allow_stamp);
        let mut payload = Some(request);
        self.order.take(OrderInput::Submit {
            meta,
            lane,
            direct_cold,
        });
        while let Some(out) = self.order.next() {
            match out {
                OrderOutput::Stored { entry } => {
                    if let Some(req) = payload.take() {
                        self.insert_payload(entry, req);
                    }
                }
                OrderOutput::SendStamp { group, entry } => {
                    if let Some(req) = self.payloads.get(&entry).cloned() {
                        self.queue_pending_stamp(GroupId(group as u8), req);
                    }
                }
                OrderOutput::DiscardUnmapped { mapping_ids } => {
                    self.discard_unmapped(mapping_ids);
                }
                _ => {}
            }
        }
    }

    /// The owners attached on group `group`, each with its slot row once its `Attached` was read
    /// and `None` before. A lent owner is not among them: the pair forgets it at its lend
    /// ([`Self::lent`]).
    pub(super) fn placed_on(&self, group: GroupId) -> impl Iterator<Item = (OwnerId, Option<u32>)> {
        self.order
            .placed_on(u32::from(group.0))
            .into_iter()
            .map(|(owner, slot)| (OwnerId(owner), slot))
    }

    /// Takes a request for the pool; [`Pair::post`] writes it. Nothing here waits.
    pub(super) fn submit(&mut self, request: runtime::Request) {
        self.submit_ordered(request, OrderLane::Hot, false, true);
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
        self.submit_ordered(request, OrderLane::Hot, false, false);
    }

    /// Submits a background maintenance request that no online request is waiting on (for example,
    /// post-shrink catalogue reconciliation `relist_shrunk`) onto [`Lane::Cold`].
    pub(super) fn submit_cold(&mut self, request: runtime::Request) {
        debug_assert!(matches!(
            request,
            runtime::Request::List
                | runtime::Request::Evict { .. }
                | runtime::Request::EvictHost { .. }
        ));
        self.submit_ordered(request, OrderLane::Cold, true, false);
    }

    /// Whether at least one `Request::List` is still buffered locally in `held(OrderLane::Cold)`
    /// and has not yet been written to `ColdSub`.
    pub(super) fn has_held_cold_list(&self) -> bool {
        self.order
            .held(OrderLane::Cold)
            .iter()
            .rev()
            .any(|entry| matches!(self.payloads.get(entry), Some(runtime::Request::List)))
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
            self.submit_ordered(request, OrderLane::Cold, false, false);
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
    /// those waiting for its growth, or one being stamped.
    fn waits(&self, owner: OwnerId) -> bool {
        self.order.owner_waits(owner.0)
    }

    /// Takes the requests the executor returns ([`super::Message::Submit`]): a request passed for
    /// a stamp is held once its stamped copy returns, with its stamps, followed by the requests
    /// that waited behind it. A request no stamp was asked for (a `Moved` the workers return
    /// after carrying a move out) is held as it is.
    pub(super) fn stamped(&mut self, requests: Vec<runtime::Request>) {
        let mut items = Vec::with_capacity(requests.len());
        let mut matched_keys: HashSet<u64, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(requests.len(), FastBuildHasher);
        let mut candidates_by_owner: HashMap<
            Option<u64>,
            (Vec<hlse_core::serving::StampingRef>, usize),
            FastBuildHasher,
        > = HashMap::with_hasher(FastBuildHasher);
        let mut unmatched_payloads = VecDeque::new();

        for mut request in requests {
            let stamps = stamps_of(&mut request)
                .map(std::mem::take)
                .unwrap_or_default();
            let req_owner = super::types::owner_of(&request).map(|o| o.0);
            let (cands, cursor) = candidates_by_owner
                .entry(req_owner)
                .or_insert_with(|| (self.order.stamping_candidates(req_owner), 0));
            // Advance past already-matched head candidates so FIFO stamp returns match in O(1)
            // amortized time instead of re-scanning earlier matched entries per owner.
            while *cursor < cands.len() && matched_keys.contains(&cands[*cursor].key) {
                *cursor += 1;
            }
            let matched = cands[*cursor..].iter().copied().find(|cand| {
                !matched_keys.contains(&cand.key)
                    && self
                        .payloads
                        .get(&cand.entry)
                        .is_some_and(|waiting| same_ignoring_stamps(waiting, &request))
            });
            if let Some(cand) = matched {
                if let Some(waiting) = self.payloads.get_mut(&cand.entry)
                    && let Some(after) = stamps_of(waiting)
                {
                    after.extend(stamps);
                }
                matched_keys.insert(cand.key);
                items.push(ReturnedStampItem::Matched { key: cand.key });
            } else {
                if let Some(after) = stamps_of(&mut request) {
                    *after = stamps;
                }
                let meta = describe_request(&request, true);
                unmatched_payloads.push_back(request);
                items.push(ReturnedStampItem::Unmatched { meta });
            }
        }

        self.order.take(OrderInput::StampsReturned { items });
        let mut coalesce_from = None;
        while let Some(out) = self.order.next() {
            match out {
                OrderOutput::Stored { entry } => {
                    if let Some(req) = unmatched_payloads.pop_front() {
                        self.insert_payload(entry, req);
                    }
                }
                OrderOutput::SendStamp { group, entry } => {
                    if let Some(req) = self.payloads.get(&entry).cloned() {
                        self.queue_pending_stamp(GroupId(group as u8), req);
                    }
                }
                OrderOutput::CoalesceWindow { from } => {
                    coalesce_from = Some(from);
                }
                _ => {}
            }
        }
        if let Some(from) = coalesce_from {
            self.coalesce_held_grows(from);
        }
    }

    /// Coalesces consecutive `Request::Grow` entries added to `held_hot[from..]` that share the
    /// same `(group, stamp)` and disjoint owners into ring-sized batches (`ring / 4` response
    /// budget, matching [`Pair::submit_grows`]).
    fn coalesce_held_grows(&mut self, from: usize) {
        let held_hot = self.order.held(OrderLane::Hot);
        if held_hot.len().saturating_sub(from) < 2 {
            return;
        }
        let ring = self.ring();
        let bound = ring / 4;
        let tail_entries: Vec<u64> = held_hot[from..].to_vec();
        let mut active: Option<(u64, GrowBytes)> = None;

        for entry in tail_entries {
            let Some(runtime::Request::Grow {
                group,
                stamp,
                items,
            }) = self.payloads.get(&entry)
            else {
                active = None;
                continue;
            };
            let group = *group;
            let stamp = *stamp;
            let Some(add_sizes) = items
                .iter()
                .try_fold(GrowBytes::default(), |acc, (_, reaches)| {
                    Some(acc.with(self.item_bytes(reaches)?))
                })
            else {
                active = None;
                continue;
            };
            let can_merge = if let Some((target_entry, sizes)) = active
                && sizes.with(add_sizes).total(ring) <= bound
                && let Some(runtime::Request::Grow {
                    group: prev_group,
                    stamp: prev_stamp,
                    items: prev_items,
                }) = self.payloads.get(&target_entry)
                && *prev_group == group
                && *prev_stamp == stamp
                && items
                    .iter()
                    .all(|(owner, _)| !prev_items.iter().any(|(prev, _)| prev == owner))
            {
                Some((target_entry, sizes))
            } else {
                None
            };
            if let Some((target_entry, sizes)) = can_merge {
                let Some(runtime::Request::Grow {
                    items: absorbed_items,
                    ..
                }) = self.payloads.remove(&entry)
                else {
                    active = None;
                    continue;
                };
                let mut new_owners = Vec::new();
                if let Some(runtime::Request::Grow {
                    items: prev_items, ..
                }) = self.payloads.get_mut(&target_entry)
                {
                    prev_items.extend(absorbed_items);
                    new_owners = prev_items.iter().map(|(owner, _)| owner.0).collect();
                }
                self.order.take(OrderInput::MergeHeldGrow {
                    target_entry,
                    absorbed_entry: entry,
                    new_owners,
                });
                active = Some((target_entry, sizes.with(add_sizes)));
            } else {
                active = Some((entry, add_sizes));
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
        self.order.take(OrderInput::PreparePost);
        while let Some(out) = self.order.next() {
            if let OrderOutput::SendStamp { group, entry } = out
                && let Some(req) = self.payloads.get(&entry).cloned()
            {
                self.queue_pending_stamp(GroupId(group as u8), req);
            }
        }

        // Always flush `Lane::Hot` before `Lane::Cold` so saturated background maintenance never
        // head-of-line blocks latency-critical online traffic.
        self.post_lane(Lane::Hot)?;
        self.order.take(OrderInput::FenceColdEvicts);
        self.post_lane(Lane::Cold)?;
        Ok(())
    }

    fn post_lane(&mut self, lane: Lane) -> Result<(), Error> {
        let ol = lane_to_order(lane);
        let entries: Vec<u64> = self.order.held(ol).to_vec();
        if entries.is_empty() {
            return Ok(());
        }
        let ring = self.ring_on(lane);
        let mut owed = self.order.owed_bytes(ol) as usize;
        let mut record = Vec::new();
        let mut waiting = false;

        for entry in entries {
            let Some(request) = self.payloads.get(&entry) else {
                continue;
            };
            let reply = matches!(
                request,
                runtime::Request::Reply { .. } | runtime::Request::Moved { .. }
            );
            let bytes = self.response_bytes(lane, request);
            if !reply && (waiting || owed.saturating_add(bytes) > ring) {
                waiting = true;
                continue;
            }
            record.clear();
            let number = self.order.next_submission();
            request.encode(runtime::RequestId(number), &mut record);
            match self.queue.submit_on(lane, &record) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => return Err(storage_error(error)),
            }
            self.order.take(OrderInput::CommitPosted {
                lane: ol,
                entry,
                response_bytes: bytes as u64,
            });
            if reply {
                self.remove_payload(entry);
            } else {
                owed = owed.saturating_add(bytes);
            }
        }
        Ok(())
    }

    fn classify_completion(
        &self,
        id: runtime::RequestId,
        completion: &Completion,
    ) -> CompletionKind {
        match completion {
            Completion::Followed { done: false, .. } => CompletionKind::FollowedProgress,
            Completion::Place { owner, .. } => CompletionKind::Place { owner: owner.0 },
            Completion::Shortage { owner, .. } => CompletionKind::Shortage {
                owner: owner.map(|o| o.0),
            },
            Completion::Committed => CompletionKind::Committed,
            Completion::Attached { slot } => CompletionKind::Attached { slot: *slot },
            Completion::Refused { .. } => CompletionKind::Refused,
            Completion::Copy {
                group, keys, parts, ..
            } => {
                let req = self
                    .order
                    .outstanding_entry(id.0)
                    .and_then(|entry| self.payloads.get(&entry));
                let class = req.and_then(|req| match req {
                    runtime::Request::Clone { class, .. }
                    | runtime::Request::Load { class, .. } => Some(*class),
                    _ => None,
                });
                let count = match req {
                    Some(runtime::Request::SwapOut { .. }) => parts.len(),
                    _ => keys.len(),
                };
                let tokens = self.copy_tokens(class, count);
                CompletionKind::Copy {
                    group: u32::from(group.0),
                    deadline_ns: self.deadline_ns_of(tokens),
                }
            }
            Completion::Cloned | Completion::Loaded | Completion::Duplicate => {
                CompletionKind::CopyFinished { ok: true }
            }
            _ => CompletionKind::Other,
        }
    }

    fn take_completed_request(
        &mut self,
        id: runtime::RequestId,
        entry: u64,
        owner: Option<u64>,
        retire_entry: bool,
        is_multi_grow_item: bool,
    ) -> Result<runtime::Request, Error> {
        let base = if retire_entry {
            self.remove_payload(entry)
        } else {
            self.payloads.get(&entry).cloned()
        }
        .ok_or_else(|| {
            Error::Storage(format!(
                "outstanding request {} payload (entry {entry}) is missing",
                id.0
            ))
        })?;
        if is_multi_grow_item
            && let Some(o) = owner
            && let Some(item) = item_of(&base, OwnerId(o))
        {
            return Ok(item);
        }
        Ok(base)
    }

    /// Reads the next completion the scheduler applies, and passes it to the executor first when it
    /// gives or frees entries.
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
                self.order.take(OrderInput::UnsolicitedCompletion);
                self.unsolicited(&completion);
                return Ok(Some((id, None, completion)));
            }
            let kind = self.classify_completion(id, &completion);
            self.order.take(OrderInput::Complete { number: id.0, kind });
            let mut outcome = None;
            while let Some(out) = self.order.next() {
                match out {
                    OrderOutput::UnknownCompletion { number } => {
                        return Err(Error::Storage(format!(
                            "a completion responds to request {number}, which is not outstanding",
                        )));
                    }
                    OrderOutput::SendGiveUpCopyStamp {
                        entry, copy, group, ..
                    } => {
                        self.handle_give_up_stamp(entry, copy, group);
                    }
                    OrderOutput::DiscardUnmapped { mapping_ids } => {
                        self.discard_unmapped(mapping_ids);
                    }
                    other => outcome = Some(other),
                }
            }
            match outcome {
                Some(OrderOutput::ForgottenPlaceAsShortage {
                    entry,
                    owner,
                    retire_entry,
                    is_multi_grow_item,
                    ..
                }) => {
                    let request = self.take_completed_request(
                        id,
                        entry,
                        owner,
                        retire_entry,
                        is_multi_grow_item,
                    )?;
                    return Ok(Some((
                        id,
                        Some(request),
                        Completion::Shortage {
                            owner: owner.map(OwnerId),
                            rollback_pages: Vec::new(),
                        },
                    )));
                }
                Some(OrderOutput::DropForgotten {
                    entry,
                    retire_entry,
                }) => {
                    if retire_entry {
                        self.remove_payload(entry);
                    }
                    continue;
                }
                Some(OrderOutput::Completed {
                    entry,
                    owner,
                    retire_entry,
                    is_multi_grow_item,
                    attached,
                    finish_owner,
                    ..
                }) => {
                    let request = self.take_completed_request(
                        id,
                        entry,
                        owner,
                        retire_entry,
                        is_multi_grow_item,
                    )?;
                    self.map(executor, id, &request, &completion, attached, finish_owner);
                    return Ok(Some((id, Some(request), completion)));
                }
                _ => unreachable!("QueueOrder::Complete always produces an outcome"),
            }
        }
        // Prune `given_up` once at the end of a completion drain rather than scanning every
        // outstanding entry on each individual completion (avoiding O(K * M) blowups on bursts).
        if self.order.has_given_up() {
            self.order.take(OrderInput::PruneGivenUp);
        }
        Ok(None)
    }

    /// Passes a completion that gives entries to the executor (or keeps it for its owner's slot).
    fn map(
        &mut self,
        executor: &dyn Executor,
        id: runtime::RequestId,
        request: &runtime::Request,
        completion: &Completion,
        attached: Option<(u64, u32, u32, Vec<u64>)>,
        finish_owner: Option<u64>,
    ) {
        if let Some((_, a_group, slot, unmapped_ids)) = attached {
            self.flush(executor);
            let mut mappings = vec![Mapping {
                slot,
                id,
                request: Some(request.clone()),
                completion: completion.clone(),
            }];
            for mid in unmapped_ids {
                if let Some((number, waited, given)) = self.unmapped_payloads.remove(&mid) {
                    mappings.push(Mapping {
                        slot,
                        id: number,
                        request: Some(waited),
                        completion: given,
                    });
                }
            }
            executor.map(GroupId(a_group as u8), mappings);
            return;
        }
        if let Some(owner_raw) = finish_owner {
            self.give(executor, OwnerId(owner_raw), id, request, completion);
            return;
        }

        match (request, completion) {
            (
                runtime::Request::Grow { .. },
                Completion::Place {
                    owner,
                    through,
                    blocks,
                },
            ) if !blocks.is_empty() => {
                let gone = self.order.superseded_take_aways(owner.0, id.0);
                let kept: Vec<_> = blocks
                    .iter()
                    .filter(|(class, at, _)| !gone.iter().any(|taken| taken.names(*class, *at)))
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
                if blocks.is_empty() {
                    return;
                }
                let gone = self.order.superseded_take_aways(owner.0, id.0);
                if gone.is_empty() {
                    self.give(executor, *owner, id, request, completion);
                    return;
                }
                let mut run: Option<usize> = None;
                for index in 0..=blocks.len() {
                    let position = at.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
                    let kept = index < blocks.len()
                        && !gone.iter().any(|taken| taken.names(*class, position));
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
                if blocks.is_empty() {
                    return;
                }
                let gone = self.order.superseded_take_aways(owner.0, id.0);
                if gone.is_empty() {
                    self.give(executor, *owner, id, request, completion);
                    return;
                }
                let mut run: Option<usize> = None;
                for index in 0..=blocks.len() {
                    let position = at.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
                    let kept = index < blocks.len()
                        && !gone.iter().any(|taken| taken.names(*class, position));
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
                if tables.is_empty() {
                    return;
                }
                let gone = self.order.superseded_take_aways(owner.0, id.0);
                let taken = tables.iter().any(|&(class, at, count)| {
                    (at..at.saturating_add(count))
                        .any(|position| gone.iter().any(|taken| taken.names(class, position)))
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
                let gone = self.order.superseded_take_aways(owner.0, id.0);
                let taken = blocks.iter().any(|&(class, position)| {
                    gone.iter().any(|taken| taken.names(class, position))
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
            (runtime::Request::Store { group, .. }, Completion::Copy { .. }) => {
                self.flush(executor);
                executor.map(
                    *group,
                    vec![Mapping {
                        slot: NO_SLOT,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            // A swap-out copies a lent owner's device blocks into host blocks: like a store, it
            // fills no rank table entry and is queued for the next batch of its group's workers,
            // with one host part set per block (`parts`).
            (runtime::Request::SwapOut { .. }, Completion::Copy { group, .. }) => {
                self.flush(executor);
                executor.map(
                    *group,
                    vec![Mapping {
                        slot: NO_SLOT,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            // A clone's copy is queued for the next batch of its group's workers, and once its
            // `Finish` is answered `Cloned` the owner's pages it filled are entered writable.
            (
                runtime::Request::Clone { owner, .. } | runtime::Request::Load { owner, .. },
                Completion::Copy { .. },
            ) => {
                self.give(executor, *owner, id, request, completion);
            }
            (_, Completion::Shortage { rollback_pages, .. }) if !rollback_pages.is_empty() => {
                self.map_freed_pages(rollback_pages);
            }
            _ => {}
        }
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
        let Some((group_raw, slot)) = self.order.owner_group_and_slot(owner.0) else {
            return;
        };
        match slot {
            Some(slot) => {
                self.flush(executor);
                executor.map(
                    GroupId(group_raw as u8),
                    vec![Mapping {
                        slot,
                        id,
                        request: Some(request.clone()),
                        completion: completion.clone(),
                    }],
                );
            }
            None => {
                self.order
                    .take(OrderInput::BufferUnmapped { owner: owner.0 });
                while let Some(out) = self.order.next() {
                    if let OrderOutput::UnmappedBuffered {
                        mapping_id: Some(mid),
                    } = out
                    {
                        self.unmapped_payloads
                            .insert(mid, (id, request.clone(), completion.clone()));
                    }
                }
            }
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
            // Zero-copy repoints perform no device copy and consume zero copy budget.
            Completion::Repoint { page, .. } => {
                if let Some(group) = self.arenas.get(&page.arena) {
                    self.moves.push_back((*group, 0, completion.clone()));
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

    /// Whether any pool-initiated move is queued waiting to be mapped onto `group`.
    pub(super) fn has_moves_for_group(&self, group: GroupId) -> bool {
        self.moves.iter().any(|(g, _, _)| *g == group)
    }

    /// Whether any pool-initiated move is queued waiting to be mapped onto a worker group.
    pub(super) fn has_moves(&self) -> bool {
        !self.moves.is_empty()
    }

    /// Whether any pool-initiated intra-arena move whose source page reaches past `bytes` on
    /// `arena` is still queued waiting to be passed to the executor.
    pub(super) fn has_intra_arena_moves_past(&self, arena: u32, bytes: u64) -> bool {
        self.moves.iter().any(|(_, _, completion)| {
            matches!(
                completion,
                Completion::Move {
                    page,
                    to: runtime::Location::Page(dest),
                    ..
                } | Completion::Repoint { page, to: dest, .. }
                    if page.arena == arena
                        && dest.arena == arena
                        && page.offset.saturating_add(page.bytes) > bytes
            )
        })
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
            | runtime::Request::Seal { .. }
            | runtime::Request::Lend { .. }
            | runtime::Request::Reply { .. }
            | runtime::Request::Moved { .. }
            | runtime::Request::Instance
            | runtime::Request::Lease { .. }
            | runtime::Request::Admission { .. } => Some(wire::max_status_payload()),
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
            runtime::Request::Clone { class, .. } => {
                let Some(shape) = self.shape(*class) else {
                    return ring;
                };
                let copy = wire::framed_record_bytes(
                    ring,
                    wire::max_store_copy_payload(1, shape.pages)
                        .max(wire::max_shortage_payload(shape.pages)),
                );
                let upcall =
                    wire::framed_record_bytes(ring, wire::max_upcall_payload(shape.pages, 0));
                return copy.saturating_add(upcall).min(ring);
            }
            runtime::Request::Load { class, keys, .. } => {
                let Some(shape) = self.shape(*class) else {
                    return ring;
                };
                let pages = keys.len().saturating_mul(shape.pages);
                let copy = wire::framed_record_bytes(
                    ring,
                    wire::max_store_copy_payload(keys.len(), shape.pages)
                        .max(wire::max_shortage_payload(pages)),
                );
                let upcall = wire::framed_record_bytes(ring, wire::max_upcall_payload(pages, 0));
                return copy.saturating_add(upcall).min(ring);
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

        // `Request::Clone` (1 key) and `Request::Load` (2 keys): tight wire-derived bounds strictly
        // below `ring` so neither clamps to `ring` and head-of-line blocks `Lane::Hot` behind
        // in-flight imports/grows.
        let clone_req = runtime::Request::Clone {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: storage::Key([3; 32]),
        };
        let clone_copy = framed(runtime::Completion::Copy {
            group: GroupId(0),
            keys: vec![storage::Key([3; 32])],
            from: vec![sample_page],
            to: vec![sample_page],
            encodings: Some(([0xaa; 32], [0xbb; 32])),
            parts: vec![u64::MAX],
        });
        let clone_upcall = framed(runtime::Completion::Upcall {
            question: 2,
            migrate: false,
            demands: vec![worst_demand],
            held: None,
            arena: Some(1),
        });
        let clone_budget = pair.response_bytes(Lane::Hot, &clone_req);
        assert!(
            clone_budget >= clone_copy + clone_upcall && clone_budget < pair.ring(),
            "Clone budget {clone_budget} must cover Copy+Upcall ({}) and stay below ring ({})",
            clone_copy + clone_upcall,
            pair.ring()
        );

        let load_req = runtime::Request::Load {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            keys: vec![storage::Key([1; 32]), storage::Key([2; 32])],
        };
        let load_budget = pair.response_bytes(Lane::Hot, &load_req);
        assert!(
            load_budget >= copy_bytes + upcall_bytes && load_budget < pair.ring(),
            "Load budget {load_budget} must cover Copy+Upcall ({}) and stay below ring ({})",
            copy_bytes + upcall_bytes,
            pair.ring()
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
            pair.order.is_copy_tracked(swap_id.0),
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
        assert!(!pair.order.is_copy_tracked(swap_id.0));
    }

    /// Verifies that O(1) single-key and set-key held-evict cancellation removes keys from
    /// queued maintenance evictions, drops emptied records cleanly, leaves unrelated/posted
    /// records intact, and scales linearly with M3-sized maintenance eviction queues.
    #[test]
    fn cancel_held_evict_key_is_indexed_and_exact_at_scale() {
        let (mut pair, mut pool) = test_pair();
        let make_key = |i: u32| -> storage::Key {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            storage::Key(raw)
        };

        // Submit 20,000 maintenance evict keys on Lane::Cold.
        let total = 20_000u32;
        let keys: Vec<storage::Key> = (0..total).map(make_key).collect();
        pair.submit_maintenance_evicts(keys);
        assert!(pair.has_held_evicts());

        // Cancel 1,000 non-existent keys (fast-path O(1) misses) and 500 live keys.
        for i in total..total + 1_000 {
            pair.cancel_held_evict_key(&make_key(i));
        }
        for i in 0..500u32 {
            pair.cancel_held_evict_key(&make_key(i));
        }
        // Cancel another 500 keys via the set API.
        let set_cancel: HashSet<storage::Key> = (500..1_000u32).map(make_key).collect();
        pair.cancel_held_evict_keys(&set_cancel);

        struct NoopExecutor;
        impl Executor for NoopExecutor {
            fn submit(&self, _: crate::batch::ScheduleOutput) {}
            fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}
            fn stamp(&self, _: GroupId, _: Vec<runtime::Request>) {}
        }

        // Post and drain all remaining maintenance evicts; verify exact remaining key count.
        let exec = NoopExecutor;
        let mut posted_keys = 0usize;
        let mut cancelled_seen = false;
        while pair.has_held_evicts() {
            pair.post().unwrap();
            let mut rec = Vec::new();
            let mut drained = false;
            while pool.next_request(&mut rec).unwrap() {
                drained = true;
                let (id, req) = runtime::Request::decode(&rec).unwrap();
                if let runtime::Request::Evict { keys } = req {
                    for k in &keys {
                        let idx = u32::from_le_bytes(k.0[..4].try_into().unwrap());
                        if idx < 1_000 {
                            cancelled_seen = true;
                        }
                    }
                    posted_keys += keys.len();
                    let mut reply = Vec::new();
                    runtime::Completion::Evicted { keys: Vec::new() }.encode(id, &mut reply);
                    pool.complete_on(Lane::Cold, &reply).unwrap();
                }
            }
            while pair.next_completion(&exec).unwrap().is_some() {}
            assert!(drained, "expected maintenance evicts to drain cleanly");
        }
        assert!(!cancelled_seen, "cancelled keys must never be posted");
        assert_eq!(posted_keys, (total - 1_000) as usize);
        assert!(
            pair.evict_entries_by_key.is_empty(),
            "reverse key index must be completely empty after all evicts settle"
        );
    }
}
