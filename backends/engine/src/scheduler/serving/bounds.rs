//! Bounds (`Message::Bound`): a region's quota lowered below pages it still holds, as the engine
//! does when it gives back the tail of its KV cache to make room (`process::operations`).
//!
//! The buffer pool takes a lower quota of an arena only once no page it holds reaches past it
//! (`Request::SetTarget`). A bound therefore waits for the region to get there, and keeps the bound
//! as the region's quota meanwhile: the allocator is stated the bound as the arena's bytes and
//! places no new page past it, and the scheduler admits requests within it
//! ([`super::allocator::Allocator::bound`]). The pages past the bound leave as the requests that
//! hold them end; a `Resize` to the bound is asked of the pool once the places the allocator host
//! knows end within it, again after each `Freed` the pool sends while it refuses, and never while
//! another resize of the arena is unanswered.
//!
//! A bound evicts the cached blocks that lie past it and nothing else. The pool's shrink of an
//! arena first evicts every cached block with a page past the new end that only its cache holds
//! (`Request::SetTarget`), so the `SetTarget` is asked as soon as no running request owns a place past
//! the bound and none can map a cached block there: the places past it are then cached blocks the
//! shrink takes away. The blocks within the bound stay cached. The requests that hold pages past
//! a bound that waits for them grow within it as any request does: the page reserve keeps room
//! for their next steps (`Scheduler::refill`) and a shortage is relieved by the schedule, each
//! evicting the cached blocks the cache's least-recently-used order gives way first, only as
//! many as the steps take. The machine still knows the blocks the shrink evicted, so each
//! `Resized` of a shrink that may have evicted some is followed by a `List`, whose answer has
//! the machine forget the blocks the pool no longer holds without an `Evict`
//! ([`Scheduler::relist_shrunk`]).
//!
//! A cached block past the bound that a running request maps is no page of that request's, nor
//! of the request that published it, which may still run: the pool keeps the block while a
//! request holds it, and evicts it with the shrink once none does. Under a yielding bound
//! (which preempts holders past the bound) or a custom deployment
//! allocator that may not compact tail pages below a bound, new admissions skip reading the prefix
//! cache (`Arrival::skip_reading_prefix_cache`) so requests admitted after the bound do not keep
//! pinning blocks past it. Under a non-yielding bound (such as switch-time reclaim) with the
//! built-in `slab` allocator, periodic `migrate(&[])` (`Slabs::evacuate_tail`) compacts pinned
//! tail pages below the bound and repoints their holders atomically, so new admissions keep
//! reading both device and host prefix caches; any shared blocks that were held at bound start
//! and lose their last holder before `Request::SetTarget` are stored to an attached host tier first
//! so `BufferPool::evict_past` never drops them without a host copy.
//!
//! The bound lowers what the region places pages within, and what an admission finds free there,
//! not what a request is judged by: no request is refused for size or ended at capacity for a
//! bound, and a request short of pages while one is outstanding is relieved within it, or waits
//! for it to end.
//!
//! A `Resize` the pool takes short holds the allocator the same way, with no deadline and no one
//! to answer ([`Scheduler::hold_shrink`]), when the region reaches past the room the allocator
//! was given and the bytes asked for: the units past them hold another engine's pages, and the
//! hold keeps this engine's allocator off them until the region shrinks off them. Every page and
//! cached block of this engine lies within such a hold, so it evicts nothing, changes no
//! admission and takes no room from a request. The pool evicted the cached blocks past the asked
//! bytes that only its cache held as it took the shrink (`Request::SetTarget`), so no admission maps
//! one; the pages past them that something still holds leave as their holders let go, each
//! `Freed` asking the shrink again.
//!
//! The reply ([`Bounded`]) comes at the `Resized` that states the region holds no more than the
//! bound; at the deadline the caller states, with the region left at the quota it holds and the
//! pages past the bound counted; or when a drain or a later `Resize` or `Bound` of the region ends
//! the bound first. While a bound is outstanding, movable pages past it are compacted below the
//! bound via periodic `migrate(&[])` (`Move`) whenever free or LRU-evictable room exists below the
//! bound; any remaining unmovable or tight-capacity pages wait for their requests without
//! preempting them.
//!
//! A reclaim bound (`BoundMode::Reclaim`, a generation update's reclaim pass) has no deadline and
//! waits for no request to end by itself. It waits only for releases it issued: the host stores of
//! its yield or of blocks that lost their last holder, the preemption of the requests that give
//! way, and a `Resize` in flight. Once none of them is under way and the region still reaches
//! past the bound, it is answered as held ([`Bounded::Held`]) at once, with the units the region
//! holds and the running requests that keep it past the bound: in [`Scheduler::approach_bounds`]
//! when running requests own pages past it, and in [`Scheduler::bound_resized`] when the pool
//! took the shrink short.
//!
//! A bound that yields (a generation update's room, which the update cannot wait out) does not
//! wait for the requests that hold pages past it to end: it has them give way at once, their KV
//! kept in the host tier. Each holder’s recoverable blocks missing from the host are stored there
//! first, and once those stores ended the requests are preempted ([`Scheduler::preempt_yielding`]):
//! their pages are released, their published blocks evicted from the device behind the stores,
//! and each resumes later from the host tier's copies ([`Scheduler::readmit`]), recomputing only
//! what no published block held (the positions past its last whole block, and what it published
//! after the stores began). The requests that hold pages past the bound are the running requests
//! that own places there, and, while a cached block lies there, every request that held a place
//! as the bound began (the only ones that may map it). A region whose classes have no host tier,
//! or a store that failed, keeps the requests running and answers the bound at once
//! ([`Bounded::Unkept`]): a yield never discards a request's KV.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, OwnerId};

use super::super::Scheduler;
use super::super::catalogue::FastBuildHasher;
use super::super::types::{BoundMode, Bounded, KeepFailure, TailState};
use super::tier::{PendingTailDemand, next_slice_quantum};

/// Move-id and offset-indexed set of in-flight intra-arena moves `(src_offset, dst_offset)`,
/// providing O(1) insertion and O(1) amortized removal either when the worker returns
/// `Request::Moved { id, .. }` or when `Completion::Freed` releases the source/destination.
#[derive(Default)]
struct MovingSet {
    pairs: HashMap<u64, (u64, u64), FastBuildHasher>,
    by_offset: HashMap<u64, Vec<u64>, FastBuildHasher>,
}

impl MovingSet {
    fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    fn insert(&mut self, id: u64, src: u64, dst: u64) {
        self.remove_id(id);
        self.pairs.insert(id, (src, dst));
        self.by_offset.entry(src).or_default().push(id);
        if dst != src {
            self.by_offset.entry(dst).or_default().push(id);
        }
    }

    fn remove_id(&mut self, id: u64) -> bool {
        let Some((src, dst)) = self.pairs.remove(&id) else {
            return false;
        };
        for offset in [src, dst] {
            let empty = if let Some(list) = self.by_offset.get_mut(&offset) {
                list.retain(|&entry| entry != id);
                list.is_empty()
            } else {
                false
            };
            if empty {
                self.by_offset.remove(&offset);
            }
        }
        true
    }

    fn remove_offset(&mut self, offset: u64) {
        let Some(ids) = self.by_offset.remove(&offset) else {
            return;
        };
        for id in ids {
            let Some((src, dst)) = self.pairs.remove(&id) else {
                continue;
            };
            let other = if src == offset { dst } else { src };
            if other != offset {
                let empty = if let Some(list) = self.by_offset.get_mut(&other) {
                    list.retain(|&entry| entry != id);
                    list.is_empty()
                } else {
                    false
                };
                if empty {
                    self.by_offset.remove(&other);
                }
            }
        }
    }
}

/// Event-driven progress phase of a [`BoundMode::Compact`] donor shrink.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactState {
    /// Waiting for an in-flight `Request::SetTarget` to settle.
    Resizing,
    /// `SetTarget` stopped short; waiting for below-bound evictions and in-flight compaction moves
    /// to complete before probing `migrate(&[])`.
    Preparing,
    /// Waiting for a `migrate(&[])` upcall on the arena's ledger after all in-flight evictions and
    /// moves settled; `empty` flips to `true` once that upcall answers with zero moves on `arena`,
    /// and `carried` ensures at most one idle carrier batch is launched to bump `completed` if no
    /// batch is in flight.
    Probing { empty: bool, carried: bool },
}

/// A bound the scheduler waits for its region to reach.
pub(in crate::scheduler) struct Bound {
    /// The region's arena, by the pool's number.
    pub(in crate::scheduler) arena: u32,
    /// The bound in bytes: units of the arena's part bytes.
    pub(in crate::scheduler) bytes: u64,
    /// When the bound is answered as held, if the region has not reached it by then; none for a
    /// shrink a `Resize` asked that the pool took short ([`Scheduler::hold_shrink`]), which holds
    /// until the region reaches it.
    deadline: Option<Instant>,
    /// Who is answered once the region reaches the bound, or the bound ends; none for a held
    /// shrink, whose `Resize` was answered already.
    reply: Option<Sender<Bounded>>,
    /// Whether places may have been freed since the last `Resize` to the bound: the pool
    /// refuses a shrink while a place it holds reaches past it, so a refused resize is asked
    /// again only after a `Freed`.
    freed: bool,
    /// Arena reach (in `part_bytes` units) observed when `approach_bounds` last submitted
    /// `Request::SetTarget` (`None` before the initial resize): intra-segment `Completion::Freed`
    /// events that leave `reach` in the same top unit past `bytes` cannot shrink even one unit
    /// and must not spam `Request::SetTarget` + `relist_shrunk` (`Request::List`) storms.
    last_resize_reach_units: Option<u64>,
    /// The requests that held a place when the bound began and still run: they may map cached
    /// blocks past the bound, which no request admitted since maps. Once the last left, the
    /// shrink may evict every cached block past the bound.
    mapping: BTreeSet<RequestId>,
    /// Determines whether the scheduler can wait for a holder or must
    /// return the occupancy that another session pins.
    mode: BoundMode,
    /// Whether this non-yielding bound tracks blocks existing at bound start (`id <
    /// started_block_id`) that lose their last holder so they are stored to host before
    /// `Request::SetTarget` (`evict_past`) evicts them from device.
    track_unheld: bool,
    /// Monotonic `Catalogue::next_id()` watermark captured when the bound began: only blocks with
    /// `id < started_block_id` existed before the bound constrained new allocations below `bytes`.
    started_block_id: usize,
    /// Keys existing at bound start that dropped to zero effective holders since the last
    /// [`Scheduler::offload_unheld_bound_blocks`] check, keeping `begin_bound` and
    /// `approach_bounds` O(1) without scanning all running requests' block tables.
    dirty_unheld: Vec<Key>,
    /// Newly-unheld keys currently being stored to host before `Resize`.
    offloading: HashSet<Key>,
    /// While the requests holding pages past the bound are to give way (a yielding bound), the
    /// host-tier stores they wait for, and why the first of them that did not keep its block
    /// failed; `None` for a bound that waits for its requests, and once they gave way.
    keeping: Option<(HashSet<Key>, Option<KeepFailure>)>,
    /// Running requests marked to yield specifically for this bound once its host stores landed;
    /// owned by this `Bound` so ending, expiring, reaching, or unkeeping the bound clears them
    /// automatically without leaking stale marks into `exec.yielding`.
    pub(in crate::scheduler) yielding: BTreeSet<RequestId>,
    /// Owners of running requests that THIS bound preempted via [`Scheduler::preempt_yielding`],
    /// used to wait strictly for THIS bound's own `Release`/`Detach` completions and deferred
    /// batch stamps rather than engine-wide quiescence of unrelated active requests.
    pub(in crate::scheduler) yielded_owners: BTreeSet<OwnerId>,
    /// Highest unreturned batch stamp per group carried by `Release`/`Detach` (for an owner in
    /// `yielded_owners`) or `Finish` (for a key in `keeping`/`offloading`) whose `BufferPool`
    /// retirement was deferred behind an in-flight GPU batch.
    pub(in crate::scheduler) deferred_until: BTreeMap<runtime::GroupId, u64>,
    /// One-shot snapshot of batch stamps already in flight on groups using `arena` when a
    /// [`BoundMode::Compact`] bound submitted `SetTarget`: keeps `advance_compact_bounds` from
    /// declaring `Bounded::Held` before `Hold::Retiring` frees deferred behind those batches
    /// arrive, without blocking `approach_bounds` from retrying `SetTarget` on copy completions.
    compact_retiring_until: BTreeMap<runtime::GroupId, u64>,
    /// One-shot watermark of `blocks.publishes.next_id()` snapshotted when a non-reclaim bound
    /// (`BoundMode::Wait`, `BoundMode::Yield`, `BoundMode::Compact`, or `hold_shrink`) on a
    /// dual-arena immutable partner (`kv_ro`) clamped the allocator to `bytes`: only pre-bound
    /// publishes (`pub_id < pre_bound_publish_before`) could have allocated pages at or above
    /// `bytes`; later publishes allocate strictly below `bytes` and must not stall or reset
    /// `CompactState::Probing`. Cleared to `0` once drained.
    pre_bound_publish_before: u64,
    /// Event-driven compaction phase for [`BoundMode::Compact`]; `None` for all other modes.
    compact: Option<CompactState>,
    /// In-flight intra-arena compaction moves on `arena`, cleared once the worker reports
    /// `Request::Moved` (handing any unreturned batch stamps to `deferred_until`) or when
    /// `Completion::Freed` releases the source/destination.
    moving: MovingSet,
    /// One-shot snapshot of already-submitted local `Request::Store` keys on `arena` captured
    /// when `Request::Moved` settles an intra-arena move, so a bound waits for this scheduler's
    /// own concurrent D2H copies that could transiently hold `BufferPool` `HeldEnd` without
    /// waiting on later `offer()` stores or external cross-host `Import` copies.
    move_readers: HashSet<Key>,
    /// One-shot snapshot of active local `Request::Clone` copy IDs on `arena` captured when
    /// `Request::Moved` settles an intra-arena move, cleared when each clone's `Finish` completes.
    move_clones: HashSet<u64>,
    /// Whether this yielding reclaim bound has already performed its one-shot wait for active
    /// same-epoch P/D handoff lends on `arena`, preventing unbounded retries if an external pin
    /// still holds the tail afterward.
    awaited_lends: bool,
    /// One-shot snapshot of active same-epoch non-drain P/D handoff lend owners on `arena` that a
    /// reclaim bound waits for under an armed allocator bound before re-submitting
    /// `Request::SetTarget`.
    waiting_lends: BTreeSet<OwnerId>,
    /// Set whenever any owner in `waiting_lends` returns via `Completion::Returned` so the bound
    /// immediately probes `Request::SetTarget` instead of waiting for unrelated lends below the
    /// bound to finish too; cleared when `approach_bounds` submits `Request::SetTarget`.
    lend_returned: bool,
}

impl Bound {
    /// Whether this bound is an active [`BoundMode::Compact`] shrink.
    pub(super) fn is_compact(&self) -> bool {
        self.compact.is_some()
    }

    /// Whether this active bound belongs to a handover release (`BoundMode::Wait` with a caller
    /// reply channel) or handover tail compaction (`BoundMode::Compact`), which an in-flight
    /// `ExpandArena` resize must never preempt or cancel.
    pub(in crate::scheduler) fn is_handover_bound(&self) -> bool {
        self.reply.is_some() && matches!(self.mode, BoundMode::Wait | BoundMode::Compact)
    }
}

/// One live unheld cached tail block eligible for switch-time host offload.
pub(in crate::scheduler) struct TailCandidate {
    pub(in crate::scheduler) group: usize,
    pub(in crate::scheduler) block: usize,
    pub(in crate::scheduler) key: Key,
    pub(in crate::scheduler) class: u8,
}

/// The keys of a reclaim bound's tail ([`BoundMode::Reclaim`]) as a set.
fn tail_keys(tail: &[Key]) -> HashSet<Key, FastBuildHasher> {
    let mut keys = HashSet::with_capacity_and_hasher(tail.len(), FastBuildHasher);
    keys.extend(tail.iter().copied());
    keys
}

impl Scheduler {
    /// The device block and context class of published block `key` of group `group` (its index
    /// in [`Scheduler::groups`]) when a reclaim must make a host copy of it before giving its
    /// pages back: the group's device holds the block, the host tier holds no copy of it, and it
    /// is the current copy of a whole block (a superseded checkpoint is reclaimed and a sub-block
    /// tail recomputed instead). The class is that of the block's context, the class whose
    /// reservation its store takes a unit from.
    ///
    /// This is the one test of which blocks of a reclaim tail take a host unit: the units the
    /// reclaim reserves ([`Self::tail_host_demand`]), the unheld blocks it demotes
    /// ([`Self::region_unheld_tail_candidates`]) and the held blocks a yield stores
    /// ([`Self::missing_host_blocks`]) all follow it, so the stores of the tail never take more
    /// units of a class than were reserved for it.
    pub(in crate::scheduler) fn host_copy_needed(
        &self,
        group: usize,
        key: Key,
    ) -> Option<(usize, u8)> {
        let contexts = self.serving.contexts();
        let digest = hlse_core::key::Key(key.0);
        if contexts.has_tier_block(&digest) {
            return None;
        }
        let shared = contexts.shared_entry(group, &digest)?;
        let block = shared.id?;
        if self.blocks.catalogue.is_superseded_or_tail(block) {
            return None;
        }
        let class = *self.arenas.contexts.get(shared.ctx)?;
        Some((block, class))
    }

    /// Returns the context class needing one host unit for `cached` on `group`, or `None` when
    /// no host copy is needed.
    ///
    /// When `include_held` is `true` (switch-time offload reservation), a block resolved from
    /// `BufferPool` that is not yet present in local `Contexts` (for example, awaiting an
    /// in-flight `PendingListing` or `Completion::Committed`) is counted under its authoritative
    /// `cached.class` if that class belongs to this scheduler, so the reservation never
    /// undercounts blocks that become visible in `Contexts` before `DemoteUnheld` runs.
    fn tail_demand_class(
        &self,
        group: usize,
        cached: &storage::protocol::CachedBlock,
        include_held: bool,
    ) -> Option<u8> {
        let contexts = self.serving.contexts();
        let digest = hlse_core::key::Key(cached.key.0);
        if contexts.has_tier_block(&digest) {
            return None;
        }
        match contexts
            .shared_entry(group, &digest)
            .and_then(|shared| shared.id.map(|block| (shared, block)))
        {
            Some((shared, block)) => {
                if !include_held && contexts.holder_count(group, &digest) != 0 {
                    return None;
                }
                if self.blocks.catalogue.is_superseded_or_tail(block) {
                    return None;
                }
                self.arenas.contexts.get(shared.ctx).copied()
            }
            None if include_held => self
                .arenas
                .contexts
                .contains(&cached.class)
                .then_some(cached.class),
            None => None,
        }
    }

    /// `Message::TailDemand`: the host copies, per context class, that the tail past a reclaim
    /// bound needs before its pages can be given back, from its published blocks as the pool
    /// resolved them by address: each block [`Self::host_copy_needed`] states, once. An unheld
    /// one is demoted; when `include_held` is `true`, a held one is also counted because a
    /// yielding bound stores it before its holders give way (when `false`, held blocks are
    /// skipped for an unheld-only demotion). A block the pool states a usable host copy of
    /// (`hosted`) takes no unit, since a store of it writes no new host block, and nothing below
    /// the bound is counted.
    pub(in crate::scheduler) fn tail_host_demand(
        &self,
        blocks: &[storage::protocol::CachedBlock],
        include_held: bool,
    ) -> Vec<u32> {
        let mut counts = Vec::new();
        let mut seen: HashSet<Key, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(blocks.len(), FastBuildHasher);
        let mut last_group: Option<(runtime::GroupId, usize)> = None;
        for cached in blocks {
            if cached.hosted || !seen.insert(cached.key) {
                continue;
            }
            let group = if let Some((id, idx)) = last_group
                && id == cached.group
            {
                idx
            } else {
                let Some(idx) = self
                    .groups
                    .iter()
                    .position(|group| group.id() == cached.group)
                else {
                    continue;
                };
                last_group = Some((cached.group, idx));
                idx
            };
            let Some(class) = self.tail_demand_class(group, cached, include_held) else {
                continue;
            };
            let class = usize::from(class);
            if class >= counts.len() {
                counts.resize(class + 1, 0u32);
            }
            counts[class] = counts[class].saturating_add(1);
        }
        counts
    }

    /// Handles `Message::TailDemand`: while online requests are active with a measured GPU step
    /// duration, enqueues `blocks` in O(1) for post-dispatch incremental scanning so large reclaim
    /// tails never stall online batch dispatch; otherwise answers synchronously at once.
    pub(in crate::scheduler) fn enqueue_or_answer_tail_demand(
        &mut self,
        blocks: Arc<[storage::protocol::CachedBlock]>,
        include_held: bool,
        reply: Sender<Vec<u32>>,
    ) {
        if blocks.is_empty() || self.measured_step_time().is_none() {
            let _ = reply.send(self.tail_host_demand(&blocks, include_held));
            return;
        }
        self.tier.pending_tail_demands.push_back(PendingTailDemand {
            blocks,
            include_held,
            cursor: 0,
            seen: HashSet::with_hasher(FastBuildHasher),
            counts: Vec::new(),
            last_group: None,
            reply,
        });
    }

    /// Advances queued `PendingTailDemand` scans in adaptive doubling + rate-fit quanta bounded by
    /// `deadline` and `should_yield()`.
    pub(in crate::scheduler) fn advance_tail_demands(
        &mut self,
        deadline: Option<Instant>,
        should_yield: &mut dyn FnMut() -> bool,
    ) {
        let slice_start = Instant::now();
        let mut done_total = 0usize;
        let mut quantum = 1usize;

        while let Some(mut pending) = self.tier.pending_tail_demands.pop_front() {
            let mut yielded = false;
            while pending.cursor < pending.blocks.len() {
                if should_yield() {
                    yielded = true;
                    break;
                }
                if let Some(limit) = deadline {
                    let now = Instant::now();
                    if now >= limit {
                        yielded = true;
                        break;
                    }
                    if done_total > 0 {
                        quantum = next_slice_quantum(
                            quantum,
                            done_total,
                            now.saturating_duration_since(slice_start),
                            limit.saturating_duration_since(now),
                        );
                    }
                }
                let remaining = pending.blocks.len() - pending.cursor;
                let take = if deadline.is_some() {
                    quantum.min(remaining)
                } else {
                    remaining
                };
                let end = pending.cursor + take;
                for cached in &pending.blocks[pending.cursor..end] {
                    if cached.hosted || !pending.seen.insert(cached.key) {
                        continue;
                    }
                    let group = if let Some((id, idx)) = pending.last_group
                        && id == cached.group
                    {
                        idx
                    } else {
                        let Some(idx) = self
                            .groups
                            .iter()
                            .position(|group| group.id() == cached.group)
                        else {
                            continue;
                        };
                        pending.last_group = Some((cached.group, idx));
                        idx
                    };
                    let Some(class) = self.tail_demand_class(group, cached, pending.include_held)
                    else {
                        continue;
                    };
                    let class = usize::from(class);
                    if class >= pending.counts.len() {
                        pending.counts.resize(class + 1, 0u32);
                    }
                    pending.counts[class] = pending.counts[class].saturating_add(1);
                }
                pending.cursor = end;
                done_total = done_total.saturating_add(take.max(1));
            }
            if yielded {
                self.tier.pending_tail_demands.push_front(pending);
                break;
            }
            let _ = pending.reply.send(pending.counts);
        }
    }

    /// The pool identifies physical copies. The scheduler decides which ones are still useful and
    /// unheld when a copy is about to start: a superseded checkpoint, a sub-block tail or a block
    /// the pool holds a usable host copy of is reclaimed, and an unheld block
    /// [`Self::host_copy_needed`] states is demoted.
    pub(in crate::scheduler) fn region_unheld_tail_candidates(
        &self,
        blocks: &[storage::protocol::CachedBlock],
    ) -> (Vec<usize>, Vec<TailCandidate>) {
        let contexts = self.serving.contexts();
        let mut reclaims = Vec::new();
        let mut live = Vec::new();
        let mut last_group: Option<(runtime::GroupId, usize)> = None;
        for cached in blocks {
            let group = if let Some((id, idx)) = last_group
                && id == cached.group
            {
                idx
            } else {
                let Some(idx) = self
                    .groups
                    .iter()
                    .position(|group| group.id() == cached.group)
                else {
                    continue;
                };
                last_group = Some((cached.group, idx));
                idx
            };
            let key = cached.key;
            let digest = hlse_core::key::Key(key.0);
            let Some(shared) = contexts.shared_entry(group, &digest) else {
                continue;
            };
            let Some(block) = shared.id else {
                continue;
            };
            if contexts.holder_count(group, &digest) != 0 {
                continue;
            }
            if cached.hosted || self.blocks.catalogue.is_superseded_or_tail(block) {
                reclaims.push(block);
            } else if !contexts.has_tier_block(&digest)
                && let Some(&class) = self.arenas.contexts.get(shared.ctx)
            {
                live.push(TailCandidate {
                    group,
                    block,
                    key,
                    class,
                });
            }
        }
        (reclaims, live)
    }

    /// Reports occupancy and the host copies needed if running requests
    /// yield. The pool resolves unowned pages only for the selected tail.
    ///
    /// When inspecting a dual-arena mutable half (`kv_rw`) whose running reach still extends past
    /// the requested tail bound, latches `(bytes, donor_free_seq)` in `compact_held` (matching
    /// `answer_held` for `BoundMode::Compact`) so any genuine tail-freeing event between
    /// `InspectTail` (`T0`) and the operations thread's `CancelExpand { donor_pinned: true }`
    /// (`T2`) deterministically clears a stale `donor_pinned` latch.
    pub(in crate::scheduler) fn inspect_tail(
        &mut self,
        region: u8,
        units: u32,
        reply: Sender<TailState>,
    ) {
        let arena = u32::from(region);
        let part = self.part(arena);
        let bytes = u64::from(units).saturating_mul(part);
        let (reach_bytes, _) = self.allocator.reach(arena);
        let reach = u32::try_from(reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let running = self.running_owners();
        let running_reach_bytes = if running.is_empty() {
            0
        } else {
            self.allocator.running_owner_reach_in(arena, running.keys())
        };
        if (running_reach_bytes > bytes || reach_bytes > bytes)
            && self.dual_pair(arena).is_some_and(|(rw, _)| rw == arena)
        {
            let seq = self.arenas.donor_free_seq_of(arena);
            self.arenas.compact_held.insert(arena, (bytes, seq));
        }
        let running_reach = u32::try_from(running_reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let past_running: BTreeSet<RequestId> = self
            .allocator
            .owners_past(arena, bytes, running.keys())
            .into_iter()
            .filter_map(|owner| running.get(&owner).copied())
            .collect();
        let past_unowned = self.allocator.past_unowned_in(arena, bytes, running.keys());
        // Which running requests' pages the tail state counts past the bound, each with the
        // bytes its pages reach in the arena.
        if running_reach_bytes > bytes && tracing::enabled!(tracing::Level::DEBUG) {
            let past: Vec<(RequestId, u64)> = running
                .iter()
                .map(|(owner, &request)| {
                    let reach = self
                        .allocator
                        .running_owner_reach_in(arena, std::iter::once(owner));
                    (request, reach)
                })
                .filter(|&(_, reach)| reach > bytes)
                .collect();
            tracing::debug!(
                arena,
                bound_bytes = bytes,
                running_reach_bytes,
                ?past,
                "running requests' pages reach past a tail state's bound"
            );
        }

        let import_bytes: u64 = self
            .handoff
            .imports
            .values()
            .filter_map(|imp| imp.transfer()?.needs.get(&arena).copied())
            .fold(0u64, u64::saturating_add);
        let shortage_bytes = self.live_shortage_bytes(arena);
        let pending_demand =
            u32::try_from(import_bytes.max(shortage_bytes).div_ceil(part)).unwrap_or(u32::MAX);
        let _ = reply.send(TailState {
            reach,
            running_reach,
            past_unowned,
            past_running: past_running.len(),
            pending_demand,
        });
    }

    /// `Message::Bound`: bounds region `region` (by number) to `units` from now on and answers
    /// `reply` once it holds no more than them, or at `deadline` ([`Bounded`]). An earlier
    /// bound of the region ends; a region that already holds no more than `units` is answered at
    /// once, and grows to nothing. With `yields`, the running requests that hold pages past the
    /// bound give way at once, their KV kept in the host tier (the module's documentation).
    pub(in crate::scheduler) fn bound(
        &mut self,
        region: u8,
        units: u32,
        deadline: Option<Instant>,
        mode: BoundMode,
        reply: Sender<Bounded>,
    ) {
        let arena = u32::from(region);
        self.end_bounds(Some(arena));
        let part = self.arenas.part_bytes.get(&arena).copied().unwrap_or(0);
        let bytes = u64::from(units).saturating_mul(part);
        // What the region holds at the pool, which a release of its tail needs to have shrunk:
        // not the allocator's effective quota, which a fence of a release plan or a mapped limit
        // lowers while the pool's region still spans the units past it.
        let holds = self.allocator.bytes(arena);
        if holds <= bytes && !self.resizing(arena) {
            if matches!(mode, BoundMode::Compact) {
                let seq = self.arenas.donor_free_seq_of(arena);
                self.arenas.compact_held.insert(arena, (bytes, seq));
            }
            let _ = reply.send(Bounded::Reached(self.units_of(arena, holds)));
            return;
        }

        // The arena's ledger is leased to one queue pair at a time, as for a `Resize`: the
        // engine that bounds the region places its pages.
        if self.context_arenas().contains(&arena) {
            self.pair.submit(runtime::Request::Lease { arena });
        }
        let yields = mode.yields();
        let is_compact = matches!(mode, BoundMode::Compact);
        self.begin_bound(arena, bytes, deadline, mode, reply);
        // A yield issues its stores and marks its requests before the bound is first approached:
        // a reclaim bound is answered as held once no release it issued can move its region
        // ([`Self::approach_bounds`]), and its yield is such a release.
        if yields {
            self.begin_yield(arena);
        }
        self.approach_bounds(Some(&[]));
        if is_compact
            && !self.resizing(arena)
            && let Some(bound) = self
                .arenas
                .bounds
                .iter_mut()
                .find(|bound| bound.arena == arena)
        {
            bound.compact = Some(CompactState::Preparing);
        }
    }

    /// The `Resize` of arena `arena` was answered with more bytes than `bytes`, the most this
    /// engine's allocator may place pages within: the bytes it asked for, or those it was given
    /// before when more ([`Scheduler::resized`]). The pages past `bytes` are none of this
    /// engine's, since it never placed a page there, but another engine's that shares the region
    /// (a target's, which grew the region into segments only its own ranks map). The allocator is
    /// bounded to `bytes`, which holds every page and cached block of this engine, so the bound
    /// takes no room from a request, evicts nothing and changes no admission; the resize is
    /// asked again as places come free, so that the region leaves the units past `bytes` once
    /// their pages are gone. A later `Resize` or `Bound` of the region, or a drain, ends it.
    pub(in crate::scheduler) fn hold_shrink(&mut self, arena: u32, bytes: u64) {
        self.end_bounds(Some(arena));
        self.allocator.bound(arena, Some(bytes));
        let pre_bound_publish_before = if self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena)
            && !self.blocks.publishes.is_empty()
        {
            self.blocks.publishes.next_id()
        } else {
            0
        };
        // The pool has just refused the shrink: it is asked again once places were freed since.
        self.arenas.bounds.push(Bound {
            arena,
            bytes,
            deadline: None,
            reply: None,
            freed: false,
            last_resize_reach_units: None,
            mapping: BTreeSet::new(),
            mode: BoundMode::Wait,
            track_unheld: false,
            started_block_id: 0,
            dirty_unheld: Vec::new(),
            offloading: HashSet::new(),
            keeping: None,
            yielding: BTreeSet::new(),
            yielded_owners: BTreeSet::new(),
            deferred_until: BTreeMap::new(),
            compact_retiring_until: BTreeMap::new(),
            pre_bound_publish_before,
            compact: None,
            moving: MovingSet::default(),
            move_readers: HashSet::new(),
            move_clones: HashSet::new(),
            awaited_lends: false,
            waiting_lends: BTreeSet::new(),
            lend_returned: false,
        });
        self.sync_expand_bound(arena);
    }

    /// Bounds the allocator of arena `arena` to `bytes` for a `Message::Bound` answered on
    /// `reply`, at `deadline` at the latest. The caller then moves the bound toward its region
    /// ([`Self::approach_bounds`]); the pool's `evict_past` evicts unheld cached blocks past
    /// `bytes` atomically on `Request::SetTarget`.
    fn begin_bound(
        &mut self,
        arena: u32,
        bytes: u64,
        deadline: Option<Instant>,
        mode: BoundMode,
        reply: Sender<Bounded>,
    ) {
        self.allocator.bound(arena, Some(bytes));
        let mapping = self.running_owners().into_values().collect();
        // `BoundMode::Compact` holds no host reservation (`mode.reservations().is_none()`) and
        // relocates held tail pages below `bound` rather than offloading arbitrary below-bound
        // blocks to an attached switch-time host region; tracking `dirty_unheld` there would
        // submit unreserved `Input::Store`s into a switch host region with zero unreserved slack.
        let track_unheld =
            !mode.yields() && !matches!(mode, BoundMode::Compact) && self.tier.stores_any();
        let started_block_id = self.blocks.catalogue.next_id();
        let is_compact = matches!(mode, BoundMode::Compact);
        let pre_bound_publish_before = if !matches!(mode, BoundMode::Reclaim { .. })
            && self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena)
            && !self.blocks.publishes.is_empty()
        {
            self.blocks.publishes.next_id()
        } else {
            0
        };
        let waiting_lends = if is_compact {
            self.standing_handoff_lends_for_arena(arena)
        } else {
            BTreeSet::new()
        };
        self.arenas.bounds.push(Bound {
            arena,
            bytes,
            deadline,
            reply: Some(reply),
            freed: true,
            last_resize_reach_units: None,
            mapping,
            mode,
            track_unheld,
            started_block_id,
            dirty_unheld: Vec::new(),
            offloading: HashSet::new(),
            keeping: None,
            yielding: BTreeSet::new(),
            yielded_owners: BTreeSet::new(),
            deferred_until: BTreeMap::new(),
            compact_retiring_until: BTreeMap::new(),
            pre_bound_publish_before,
            compact: is_compact.then_some(CompactState::Resizing),
            moving: MovingSet::default(),
            move_readers: HashSet::new(),
            move_clones: HashSet::new(),
            awaited_lends: false,
            waiting_lends,
            lend_returned: false,
        });
        self.sync_expand_bound(arena);
    }

    /// Whether context class `class` maps any layout region onto device `arena`.
    fn class_placed_on_arena(&self, class: u8, arena: u32) -> bool {
        self.groups.iter().any(|group| {
            group
                .regions(class)
                .iter()
                .any(|&region| self.arena(region) == arena)
        })
    }

    /// Whether worker group `index` maps any context class onto device `arena`.
    fn group_uses_arena(&self, index: usize, arena: u32) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.arenas.contexts.iter().any(|&class| {
            group
                .regions(class)
                .iter()
                .any(|&region| self.arena(region) == arena)
        })
    }

    /// Active same-epoch P/D handoff lend owners (`drain == false`, either already standing in
    /// `handoff.standing` or with `Request::Lend` in flight in `handoff.lending`) whose home group
    /// places context pages on `arena`.
    ///
    /// Cross-epoch drain lends (`drain == true`) are excluded: their borrower may be a successor
    /// epoch waiting on this GPU's reclaim queue, so waiting for them risks AB-BA deadlock.
    ///
    /// In dual-arena mode, mutable `kv_rw` is also excluded: locking `kv_rw` behind remote P/D
    /// decode leases starves live prefill/decode allocations (`ExpandRule::Bounded`) while the
    /// retained immutable `kv_ro` arena holds the bulk of reclaimable cache segments.
    fn standing_handoff_lends_for_arena(&self, arena: u32) -> BTreeSet<OwnerId> {
        if self.dual_pair(arena).is_some_and(|(rw, _)| rw == arena) {
            return BTreeSet::new();
        }
        let mut owners: BTreeSet<OwnerId> = self
            .handoff
            .standing
            .iter()
            .filter_map(|(&owner, entry)| {
                (!entry.drain && self.group_uses_arena(entry.home, arena)).then_some(owner)
            })
            .collect();
        owners.extend(self.handoff.lending.iter().filter_map(|(&owner, lend)| {
            if lend.drains() {
                return None;
            }
            let uses_arena = self
                .requests
                .homes
                .get(&lend.request())
                .is_none_or(|&home| self.group_uses_arena(home, arena));
            uses_arena.then_some(owner)
        }));
        owners
    }

    /// Records that published key `key` just dropped to zero holders so any active non-yielding
    /// bound tracking blocks existing at bound start (`id < started_block_id`) inspects only
    /// newly-unheld keys on its next [`Self::offload_unheld_bound_blocks`] pass. Runs in O(1)
    /// without pre-scanning all running requests at `begin_bound`.
    pub(in crate::scheduler) fn note_unheld_key_for_bounds(&mut self, key: Key) {
        if self.arenas.bounds.is_empty() || !self.tier.stores_any() {
            return;
        }
        let Some((block_id, class)) = self.blocks.catalogue.id_and_class_of(&key) else {
            return;
        };
        if !self.tier.stores_class(class) {
            return;
        }
        let digest = hlse_core::key::Key(key.0);
        if self.serving.contexts().has_tier_block(&digest) {
            return;
        }
        let matched: Vec<usize> = self
            .arenas
            .bounds
            .iter()
            .enumerate()
            .filter_map(|(idx, bound)| {
                (bound.track_unheld
                    && block_id < bound.started_block_id
                    && self.class_placed_on_arena(class, bound.arena))
                .then_some(idx)
            })
            .collect();
        for idx in matched {
            self.arenas.bounds[idx].dirty_unheld.push(key);
        }
    }

    /// Returns the published full blocks needed to resume these requests that have no host copy,
    /// each with its device block and class, by [`Self::host_copy_needed`]: an overwritten
    /// checkpoint can become superseded, and a partial block is recomputed from its last
    /// committed boundary.
    ///
    /// With `tail`, the published blocks whose pages lie past a reclaim bound, only those of
    /// the holders' blocks are returned: the holders' blocks below the bound stay on the device
    /// when they give way, and a resumed request maps them there again.
    fn missing_host_blocks(
        &self,
        holders: &BTreeSet<RequestId>,
        tail: Option<&HashSet<Key, FastBuildHasher>>,
    ) -> HashMap<Key, (usize, u8)> {
        let mut blocks = HashMap::new();
        for id in holders {
            let Some(entry) = self.requests.get(id) else {
                continue;
            };
            let Some(&group) = self.requests.homes.get(id) else {
                continue;
            };
            for (_, &key) in entry.binding.shared.iter() {
                if tail.is_some_and(|tail| !tail.contains(&key)) || blocks.contains_key(&key) {
                    continue;
                }
                if let Some(needed) = self.host_copy_needed(group, key) {
                    blocks.insert(key, needed);
                }
            }
        }
        blocks
    }

    /// Has the running requests that hold pages past the bound of `arena` give way: the
    /// published blocks the host tier holds no copy of are stored there, and once those stores
    /// ended the requests are preempted ([`Self::yield_kept`]). A region whose classes have no
    /// host tier answers the bound as unkept, its requests left running.
    fn begin_yield(&mut self, arena: u32) {
        let running = self.running_owners();
        let Some(bound) = self.arenas.bounds.iter().find(|bound| bound.arena == arena) else {
            return;
        };
        let tail = bound.mode.reclaim_tail().map(tail_keys);
        let holders = self.holders_with_tail(bound, &running, tail.as_ref());
        if holders.is_empty() {
            // Only cached blocks no request maps lie past the bound: the shrink evicts them.
            return;
        }
        if !self.tier.stores_any() {
            self.unkept(arena, holders.len(), KeepFailure::NoHostTier);
            return;
        }
        let yielded_tail = bound.mode.yielded_tail().is_some().then_some(()).and(tail);
        let reservations = bound.mode.reservations().cloned();
        let blocks = self.missing_host_blocks(&holders, yielded_tail.as_ref());
        if blocks
            .values()
            .any(|(_, class)| !self.tier.stores_class(*class))
        {
            self.unkept(arena, holders.len(), KeepFailure::NoHostTier);
            return;
        }
        // The holders give way only once their reservations hold a unit for every host copy
        // they still need: a store the pool answers short after a holder was preempted would
        // leave the request's KV on neither side.
        if let Some(reservations) = &reservations {
            let needs = self.reservations_short(&blocks, reservations);
            if !needs.is_empty() {
                self.end_unyielded(arena, Bounded::Short { needs });
                return;
            }
        }
        let keys = match self.store_for_yield(blocks, reservations.as_ref()) {
            Ok(keys) => keys,
            Err(key) => {
                self.unkept(arena, holders.len(), KeepFailure::Unstored { key });
                return;
            }
        };
        if let Some(bound) = self
            .arenas
            .bounds
            .iter_mut()
            .find(|bound| bound.arena == arena)
        {
            bound.keeping = Some((keys, None));
        }
        self.yield_kept();
    }

    /// The context classes whose reservation in `reservations` has fewer units left than the host
    /// copies `blocks` still need, each with the units they need in all: a block not yet stored
    /// under its class's reservation takes one unit, and the reservation has left its granted
    /// units less the stores queued under it so far
    /// ([`super::tier::TierState::reserved_stores`]). A class without a reservation stores into
    /// the unreserved units and is not counted. Sorted by class.
    fn reservations_short(
        &self,
        blocks: &HashMap<Key, (usize, u8)>,
        reservations: &crate::scheduler::Reservations,
    ) -> Vec<(u8, u32)> {
        let mut needs: BTreeMap<u8, u32> = BTreeMap::new();
        for (key, &(_, class)) in blocks {
            let Some((reservation, _)) = reservations.granted(class) else {
                continue;
            };
            let stored_under_it = self
                .tier
                .storing
                .get(key)
                .is_some_and(|storing| storing.bucket.reservation == Some(reservation));
            if !stored_under_it {
                *needs.entry(class).or_default() += 1;
            }
        }
        needs
            .into_iter()
            .filter_map(|(class, need)| {
                let (reservation, granted) = reservations.granted(class)?;
                let given = self
                    .tier
                    .reserved_stores
                    .get(&reservation)
                    .copied()
                    .unwrap_or(0);
                (need > granted.saturating_sub(given)).then_some((class, need))
            })
            .collect()
    }

    /// The running requests holding pages past `bound` known to a reclaim bound: owners of pages
    /// past the bound plus, when `bound.mode` carries resolved tail keys ([`BoundMode::Reclaim`]),
    /// every running request whose shared table maps one of those keys (necessary for read-only
    /// published blocks that carry no `OwnerLedger` owner).
    fn reclaim_holders(
        &self,
        bound: &Bound,
        running: &HashMap<OwnerId, RequestId>,
    ) -> BTreeSet<RequestId> {
        let tail = bound.mode.reclaim_tail().map(tail_keys);
        self.reclaim_holders_with_tail(bound, running, tail.as_ref())
    }

    fn reclaim_holders_with_tail(
        &self,
        bound: &Bound,
        running: &HashMap<OwnerId, RequestId>,
        tail: Option<&HashSet<Key, FastBuildHasher>>,
    ) -> BTreeSet<RequestId> {
        let mut holders: BTreeSet<RequestId> = self
            .allocator
            .owners_past(bound.arena, bound.bytes, running.keys())
            .into_iter()
            .filter_map(|owner| running.get(&owner).copied())
            .collect();
        if let Some(tail) = tail
            && !tail.is_empty()
        {
            holders.extend(running.values().copied().filter(|id| {
                self.requests.get(id).is_some_and(|entry| {
                    entry
                        .binding
                        .shared
                        .iter()
                        .any(|(_, key)| tail.contains(key))
                })
            }));
        }
        holders
    }

    /// The running requests that hold pages past `bound`: those that own places past it, and
    /// those that map a cached block past it. A reclaim bound states the published blocks past it
    /// ([`BoundMode::Reclaim`]), so a request maps one exactly when its table holds one of their
    /// keys. Any other bound knows no block's place: while places no running request owns lie past
    /// it, every request that held a place as the bound began may map them.
    fn holders(&self, bound: &Bound, running: &HashMap<OwnerId, RequestId>) -> BTreeSet<RequestId> {
        let tail = bound.mode.reclaim_tail().map(tail_keys);
        self.holders_with_tail(bound, running, tail.as_ref())
    }

    fn holders_with_tail(
        &self,
        bound: &Bound,
        running: &HashMap<OwnerId, RequestId>,
        tail: Option<&HashSet<Key, FastBuildHasher>>,
    ) -> BTreeSet<RequestId> {
        if bound.mode.reclaim_tail().is_some() {
            return self.reclaim_holders_with_tail(bound, running, tail);
        }
        let mut holders: BTreeSet<RequestId> = self
            .allocator
            .owners_past(bound.arena, bound.bytes, running.keys())
            .into_iter()
            .filter_map(|owner| running.get(&owner).copied())
            .collect();
        let has_cached = self
            .allocator
            .has_past_unowned(bound.arena, bound.bytes, |owner| {
                running.contains_key(owner)
            });
        if has_cached {
            let requests: BTreeSet<RequestId> = running.values().copied().collect();
            holders.extend(bound.mapping.intersection(&requests).copied());
        }
        holders
    }

    /// The host-tier store of `key`, of context class `class`, ended, with the host holding its
    /// copy (`failure` is `None`) or not for the reason `failure` states, having taken its units
    /// from reservation `under` (`None`: the unreserved free units): updates both yielding
    /// bounds waiting on `keeping`, which keep the first such reason, and non-yielding bounds
    /// waiting on pre-resize `offloading`. Returns whether any bound's pre-resize offload set
    /// just drained to empty, so the caller re-runs [`Self::approach_bounds`], and the arenas of
    /// the bounds that keep waiting on `key` to store it again under their own reservation
    /// ([`Self::store_again_for_bounds`]): the store that failed took none of it.
    pub(in crate::scheduler) fn bounds_stored(
        &mut self,
        key: &Key,
        failure: Option<KeepFailure>,
        under: Option<u64>,
        class: u8,
    ) -> (bool, Vec<u32>) {
        let mut offload_drained = false;
        let mut again = Vec::new();
        for index in 0..self.arenas.bounds.len() {
            let own = self.arenas.bounds[index]
                .mode
                .reservations()
                .and_then(|reservations| reservations.of(class));
            let store_again = failure.is_some() && own.is_some() && own != under;
            if let Some((keys, first)) = self.arenas.bounds[index].keeping.as_mut()
                && keys.contains(key)
            {
                if store_again {
                    again.push(self.arenas.bounds[index].arena);
                } else {
                    keys.remove(key);
                    if first.is_none() {
                        first.clone_from(&failure);
                    }
                }
            }
            if self.arenas.bounds[index].offloading.contains(key) {
                if store_again {
                    again.push(self.arenas.bounds[index].arena);
                } else if self.arenas.bounds[index].offloading.remove(key)
                    && self.arenas.bounds[index].offloading.is_empty()
                {
                    self.arenas.bounds[index].freed = true;
                    offload_drained = true;
                }
            }
            if self.arenas.bounds[index].move_readers.remove(key)
                && self.arenas.bounds[index].move_readers.is_empty()
                && self.arenas.bounds[index].move_clones.is_empty()
                && self.arenas.bounds[index].moving.is_empty()
                && !self.has_pending_deferred_retires(&self.arenas.bounds[index])
            {
                self.arenas.bounds[index].freed = true;
                if matches!(
                    self.arenas.bounds[index].compact,
                    Some(CompactState::Probing { .. })
                ) {
                    self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                }
                offload_drained = true;
            }
        }
        (offload_drained, again)
    }

    /// Stores each key `again` names once more, under the reservation of the bound of its arena:
    /// the store of it the bound waited on took none of the reservation's units and ended
    /// without a host copy. A key a store is under way for again waits for that store instead;
    /// a key the machine issues no store for (its device copy is gone) ends the bound's wait for
    /// it: a yield's as unstored, a pre-resize offload's as the shrink's to evict.
    pub(in crate::scheduler) fn store_again_for_bounds(&mut self, again: Vec<(u32, Key)>) {
        let mut offload_drained = false;
        for (arena, key) in again {
            let Some(reservations) = self
                .arenas
                .bounds
                .iter()
                .find(|bound| bound.arena == arena)
                .and_then(|bound| bound.mode.reservations().cloned())
            else {
                continue;
            };
            if self.tier.storing.contains_key(&key) {
                self.reserve_queued([key], &reservations);
                continue;
            }
            let digest = hlse_core::key::Key(key.0);
            let contexts = self.serving.contexts();
            let block = (0..self.groups.len()).find_map(|group| {
                contexts
                    .shared_entry(group, &digest)
                    .and_then(|shared| shared.id)
            });
            if let Some(block) = block {
                self.tier.offered.insert(key);
                self.take(hlse_core::serving::Input::Store { block });
                self.perform_into(None, Some(&reservations));
            }
            if self.tier.storing.contains_key(&key) {
                continue;
            }
            let Some(bound) = self
                .arenas
                .bounds
                .iter_mut()
                .find(|bound| bound.arena == arena)
            else {
                continue;
            };
            if let Some((keys, first)) = bound.keeping.as_mut()
                && keys.remove(&key)
                && first.is_none()
            {
                *first = Some(KeepFailure::Unstored { key });
            }
            if bound.offloading.remove(&key) && bound.offloading.is_empty() {
                bound.freed = true;
                offload_drained = true;
            }
        }
        if offload_drained {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Makes the requests of every yield whose stores all ended give way
    /// ([`Self::preempt_yielding`] preempts each once its steps in flight ended), or answers the
    /// bound as unkept when one of the stores failed.
    pub(in crate::scheduler) fn yield_kept(&mut self) {
        let running = self.running_owners();
        let mut unkept = Vec::new();
        let mut ready = false;
        for index in 0..self.arenas.bounds.len() {
            let Some((keys, failure)) = &self.arenas.bounds[index].keeping else {
                continue;
            };
            if !keys.is_empty() {
                continue;
            }
            let failure = failure.clone();
            let holders = self.holders(&self.arenas.bounds[index], &running);
            self.arenas.bounds[index].keeping = None;
            if let Some(failure) = failure {
                unkept.push((self.arenas.bounds[index].arena, holders.len(), failure));
                continue;
            }
            if holders
                .iter()
                .any(|id| !self.arenas.bounds[index].mapping.contains(id))
            {
                unkept.push((
                    self.arenas.bounds[index].arena,
                    holders.len(),
                    KeepFailure::Arrived,
                ));
                continue;
            }
            tracing::info!(
                arena = self.arenas.bounds[index].arena,
                requests = holders.len(),
                "the requests past a bound give way, their KV kept in the host tier"
            );
            if holders.is_empty() {
                self.arenas.bounds[index].freed = true;
                ready = true;
            } else {
                self.arenas.bounds[index].yielding.extend(holders);
            }
        }
        for (arena, requests, failure) in unkept {
            self.unkept(arena, requests, failure);
        }
        if ready {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Whether `id` is currently marked to yield — either by shortage/import relief
    /// (`Control::is_yielding`) or by an active yielding [`Bound`].
    pub(super) fn is_yielding(&self, id: RequestId) -> bool {
        self.control.is_yielding(id)
            || self
                .arenas
                .bounds
                .iter()
                .any(|bound| bound.yielding.contains(&id))
    }

    /// Whether any request is currently marked to yield (shortage/import or active bound).
    pub(super) fn has_yielding(&self) -> bool {
        self.control.has_yielding()
            || self
                .arenas
                .bounds
                .iter()
                .any(|bound| !bound.yielding.is_empty())
    }

    /// All requests currently marked to yield (shortage/import and active bounds), sorted and
    /// deduplicated for deterministic preemption order.
    pub(super) fn all_yielding(&self) -> Vec<RequestId> {
        let mut yielding: Vec<RequestId> = self.control.yielding_requests().to_vec();
        for bound in &self.arenas.bounds {
            yielding.extend(bound.yielding.iter().copied());
        }
        yielding.sort_unstable_by_key(|request| request.0);
        yielding.dedup();
        yielding
    }

    /// Clears `id`'s yielding mark from both `Control` and every active [`Bound`].
    pub(super) fn remove_yielding(&mut self, id: RequestId) {
        self.control
            .take(hlse_core::serving::ControlInput::ClearYielding { request: id });
        for bound in &mut self.arenas.bounds {
            bound.yielding.remove(&id);
        }
    }

    /// Releases any held model questions for requests whose yielding mark vanished when their
    /// owning [`Bound`] ended, expired, reached its target, or failed to keep blocks.
    fn release_bound_yielding(&mut self, yielding: BTreeSet<RequestId>) {
        for req in yielding {
            if !self.is_yielding(req) {
                self.release_held(req);
            }
        }
    }

    /// Ends the bound of `arena` as unkept ([`Bounded::Unkept`]): `requests` running requests hold
    /// pages past it and the host tier cannot keep their KV, for the reason `failure` states.
    fn unkept(&mut self, arena: u32, requests: usize, failure: KeepFailure) {
        self.end_unyielded(arena, Bounded::Unkept { requests, failure });
    }

    /// Ends the yielding bound of `arena` with `answer`, its requests left running and the region
    /// at the quota it holds: their KV could not be kept on the host ([`Bounded::Unkept`]), or
    /// the reservations were short before any of them gave way ([`Bounded::Short`]).
    fn end_unyielded(&mut self, arena: u32, answer: Bounded) {
        let Some(position) = self
            .arenas
            .bounds
            .iter()
            .position(|bound| bound.arena == arena)
        else {
            return;
        };
        let bound = self.arenas.bounds.remove(position);
        self.finish_removed_bound(arena, bound.yielding, true);
        tracing::info!(
            arena,
            ?answer,
            "a yielding bound ends with its requests running"
        );
        // A yielding bound is a `Message::Bound`'s, which always has a reply.
        if let Some(reply) = bound.reply {
            let _ = reply.send(answer);
        }
    }

    /// Event-driven trigger for active `hold_shrink` bounds (`reply.is_none()`): marks any
    /// eligible bound whose arena still exceeds its target ready and approaches it immediately
    /// when a buffer-pool completion or session-count drop reports progress. Skips arenas whose
    /// `SetTarget` just stopped short with no reduction in the same batch so stalled shrinks
    /// never spin.
    pub(in crate::scheduler) fn trigger_hold_shrink(&mut self, stalled_arenas: &[u32]) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut any = false;
        for bound in &mut self.arenas.bounds {
            if bound.reply.is_none()
                && !stalled_arenas.contains(&bound.arena)
                && self.allocator.bytes(bound.arena) > bound.bytes
                && !self
                    .arenas
                    .resizing
                    .iter()
                    .any(|entry| entry.arena == bound.arena)
            {
                bound.freed = true;
                any = true;
            }
        }
        if any {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Whether `bound` still waits on any unreturned GPU batch stamp in `bound.deferred_until`.
    fn has_pending_deferred_retires(&self, bound: &Bound) -> bool {
        bound.deferred_until.iter().any(|(&group, &stamp)| {
            self.group_index(group)
                .is_some_and(|index| self.groups[index].returned() < stamp)
        })
    }

    /// Whether `bound` still has bound-local work in flight whose completion can free pages or
    /// pins past `bound.bytes`, never requiring engine-wide quiescence of unrelated requests:
    /// - `keeping`: host-tier stores issued by this yielding bound before preempting holders;
    /// - `offloading`: host-tier stores issued by this non-yielding bound for newly-unheld keys;
    /// - `yielding`: running requests this bound marked to yield, not yet preempted;
    /// - `yielded_owners`: owners this bound preempted whose `Release`/`Detach` is still in flight;
    /// - `deferred_until`: batch stamps carried by `Release`/`Detach`/`Finish`/`Moved` of this
    ///   bound's own preemptions, host stores, or intra-arena moves whose in-flight GPU batch has
    ///   not yet returned;
    /// - `moving` / `has_intra_arena_moves_past`: intra-arena moves relocating pages past
    ///   `bound.bytes` whose worker `Request::Moved` has not yet returned.
    fn bound_work_in_flight(&self, bound: &Bound) -> bool {
        bound.keeping.is_some()
            || !bound.offloading.is_empty()
            || !bound.yielding.is_empty()
            || !bound.moving.is_empty()
            || !bound.move_readers.is_empty()
            || !bound.move_clones.is_empty()
            || (!bound.is_compact() && !bound.waiting_lends.is_empty() && !bound.lend_returned)
            || self
                .pair
                .has_intra_arena_moves_past(bound.arena, bound.bytes)
            || self
                .pair
                .has_pending_releases_for_owners(&bound.yielded_owners)
            || self.has_pending_deferred_retires(bound)
    }

    /// Records deferred `BufferPool::retire` batch stamps from a completed `Release`/`Detach`
    /// strictly on active bounds that preempted `owner`.
    pub(in crate::scheduler) fn note_bound_deferred_retire_for_owner(
        &mut self,
        owner: OwnerId,
        after: &[(runtime::GroupId, u64)],
    ) {
        if after.is_empty() || self.arenas.bounds.is_empty() {
            return;
        }
        let pending: Vec<(runtime::GroupId, u64)> = after
            .iter()
            .copied()
            .filter(|&(group, stamp)| {
                self.group_index(group)
                    .is_some_and(|index| self.groups[index].returned() < stamp)
            })
            .collect();
        if pending.is_empty() {
            return;
        }
        for bound in &mut self.arenas.bounds {
            if !bound.yielded_owners.contains(&owner) {
                continue;
            }
            for &(group, stamp) in &pending {
                bound
                    .deferred_until
                    .entry(group)
                    .and_modify(|cur| *cur = (*cur).max(stamp))
                    .or_insert(stamp);
            }
        }
    }

    /// Records deferred `BufferPool::retire` batch stamps from a completed host-store `Finish`
    /// strictly on active bounds waiting on any of `keys` in `keeping` or `offloading`, or on any
    /// active [`BoundMode::Compact`] bound covering an arena mapped to `class` (so background
    /// `offer()` stores finishing with deferred `HeldEnd` stamps never let `Compact` probe early).
    pub(in crate::scheduler) fn note_bound_deferred_store(
        &mut self,
        keys: &[Key],
        class: u8,
        after: &[(runtime::GroupId, u64)],
    ) {
        if keys.is_empty() || after.is_empty() || self.arenas.bounds.is_empty() {
            return;
        }
        let pending: Vec<(runtime::GroupId, u64)> = after
            .iter()
            .copied()
            .filter(|&(group, stamp)| {
                self.group_index(group)
                    .is_some_and(|index| self.groups[index].returned() < stamp)
            })
            .collect();
        if pending.is_empty() {
            return;
        }
        let compact_arenas: Vec<u32> = self
            .arenas
            .bounds
            .iter()
            .filter(|bound| {
                bound.compact.is_some() && self.class_placed_on_arena(class, bound.arena)
            })
            .map(|bound| bound.arena)
            .collect();
        for bound in &mut self.arenas.bounds {
            let relevant = compact_arenas.contains(&bound.arena)
                || keys.iter().any(|key| {
                    bound.offloading.contains(key)
                        || bound.move_readers.contains(key)
                        || bound
                            .keeping
                            .as_ref()
                            .is_some_and(|(keeping, _)| keeping.contains(key))
                });
            if !relevant {
                continue;
            }
            for &(group, stamp) in &pending {
                bound
                    .deferred_until
                    .entry(group)
                    .and_modify(|cur| *cur = (*cur).max(stamp))
                    .or_insert(stamp);
            }
        }
    }

    /// Clears satisfied deferred retire stamps on `group` once `returned` advances, waking only
    /// the bounds whose own deferred stamps (or tracked cross-arena tail publishes) just drained.
    pub(in crate::scheduler) fn clear_bound_deferred_retires(
        &mut self,
        group: runtime::GroupId,
        returned: u64,
    ) {
        let ready_publishes = self
            .arenas
            .in_flight_publishes
            .clear_deferred_retires(group, returned);
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for bound in &mut self.arenas.bounds {
            let cleared_deferred = bound
                .deferred_until
                .get(&group)
                .is_some_and(|&stamp| returned >= stamp);
            if cleared_deferred {
                bound.deferred_until.remove(&group);
            }
            let cleared_compact = bound
                .compact_retiring_until
                .get(&group)
                .is_some_and(|&stamp| returned >= stamp);
            if cleared_compact {
                bound.compact_retiring_until.remove(&group);
            }
            let cleared_publish = bound.compact.is_some()
                && ready_publishes.iter().any(|dst| {
                    dst.arena == bound.arena && dst.offset.saturating_add(dst.bytes) > bound.bytes
                });
            if ((cleared_deferred || cleared_compact)
                && bound.deferred_until.is_empty()
                && bound.moving.is_empty()
                && bound.move_readers.is_empty()
                && bound.move_clones.is_empty())
                || (cleared_publish
                    && bound.move_readers.is_empty()
                    && bound.move_clones.is_empty())
            {
                bound.freed = true;
                if matches!(bound.compact, Some(CompactState::Probing { .. })) {
                    bound.compact = Some(CompactState::Preparing);
                }
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Wakes non-reclaim bounds and any reclaim bound whose own preempted holders (`yielded_owners`)
    /// intersect `owners` after one or more `Release`/`Detach` completions arrive.
    pub(in crate::scheduler) fn wake_bounds_after_release(&mut self, owners: &[OwnerId]) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for bound in &mut self.arenas.bounds {
            let relevant = !matches!(bound.mode, BoundMode::Reclaim { .. })
                || owners
                    .iter()
                    .any(|owner| bound.yielded_owners.contains(owner));
            if relevant {
                bound.freed = true;
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Wakes any active bound whose `yielding` set just drained in [`Scheduler::preempt_yielding`]
    /// and that has no remaining bound-local work in flight (e.g. a yielded holder that held zero
    /// pages and emitted no `Release`).
    pub(in crate::scheduler) fn wake_idle_reclaim_bounds(&mut self) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for index in 0..self.arenas.bounds.len() {
            if !self.bound_work_in_flight(&self.arenas.bounds[index]) {
                self.arenas.bounds[index].freed = true;
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Moves every bound toward its region: a `Resize` to the bound once no running request owns
    /// a place past it and none may map a cached block there (the requests that held a place as
    /// the bound began, while cached blocks lie past it), after a `Freed` since the last one
    /// (`freed`) and with no resize of the arena unanswered. The shrink evicts the cached blocks
    /// past the bound that only the cache holds; a place something else still holds keeps it
    /// short, and it is asked again after the next `Freed`. Called as a bound begins, as the pool
    /// frees places and as it answers a resize short of a bound.
    pub(in crate::scheduler) fn approach_bounds(
        &mut self,
        freed: Option<&[storage::runtime::Page]>,
    ) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut running: Option<HashMap<OwnerId, RequestId>> = None;
        let mut index = 0;
        while index < self.arenas.bounds.len() {
            let (arena, bytes, is_bound, yields) = (
                self.arenas.bounds[index].arena,
                self.arenas.bounds[index].bytes,
                self.arenas.bounds[index].reply.is_some(),
                self.arenas.bounds[index].mode.yields(),
            );
            let part = self.part(arena);
            let (reach_bytes, _) = self.allocator.reach(arena);
            let reach_units = reach_bytes.div_ceil(part);
            let freed_relevant = match freed {
                None => true,
                Some(pages) if is_bound => {
                    let any_past = pages
                        .iter()
                        .any(|p| p.arena == arena && p.offset.saturating_add(p.bytes) > bytes);
                    let unit_dropped = reach_bytes <= bytes
                        || self.arenas.bounds[index]
                            .last_resize_reach_units
                            .is_none_or(|prev| reach_units < prev);
                    any_past && unit_dropped
                }
                Some(pages) => !pages.is_empty(),
            };
            self.arenas.bounds[index].freed |= freed_relevant;

            // Fast-skip before querying running owners when no relevant tail free arrived or a
            // resize of `arena` is already in flight.
            if !self.arenas.bounds[index].freed || self.resizing(arena) {
                index += 1;
                continue;
            }

            // Do not submit `Request::SetTarget` while this bound's own causal work is still in
            // flight (`keeping`, `offloading`, `yielding`, `yielded_owners` releases, deferred
            // stamps from those releases/stores, or intra-arena moves past `bound.bytes`). Never
            // wait on engine-wide quiescence of unrelated active requests.
            if self.bound_work_in_flight(&self.arenas.bounds[index]) {
                index += 1;
                continue;
            }

            // A running request's own page past the bound leaves only as the request ends or gives
            // way; every other place past it is a cached block or another holder's page. Submit
            // `Request::SetTarget` immediately without waiting for unrelated running requests to end:
            // `BufferPool::evict_past` only evicts unheld cached blocks (`refs == 1`, Verus-proven
            // `held_eq`) and preserves every block still held by a running request.
            let running = running.get_or_insert_with(|| self.running_owners());
            if self.allocator.any_owner_past(arena, bytes, running.keys()) {
                // A reclaim bound waits only for releases it issued: the host stores of its
                // yield (`keeping`) or of blocks that lost their last holder (`offloading`), and
                // the preemption of the requests that give way (`yielding`). With none of them
                // under way, the running requests that own pages past the bound keep them until
                // they end by themselves, which nothing issued, so the bound is answered now
                // with the units its region holds and the requests that keep it past the bound.
                let bound = &self.arenas.bounds[index];
                if is_bound
                    && matches!(bound.mode, BoundMode::Reclaim { .. })
                    && bound.keeping.is_none()
                    && bound.offloading.is_empty()
                    && bound.yielding.is_empty()
                {
                    let bound = self.arenas.bounds.remove(index);
                    self.answer_held(bound, running);
                    continue;
                }
                index += 1;
                continue;
            }
            // Any shrinking bound calls `BufferPool::evict_past`, which may evict published
            // blocks placed past `bytes` after the scheduler's last allocator snapshot (for
            // instance dual-arena publishes into `ImmutableArena`). Always relist after a
            // shrinking bound so the machine forgets evicted blocks before later maps pin them.
            let cached = reach_bytes > bytes || bytes < self.allocator.bytes(arena);
            // Before `Request::SetTarget` invokes `BufferPool::evict_past`, store any block from
            // `held_at_start` that has now lost its last holder (`holder_count == 0`) to an
            // attached host tier (`Input::Store`, preserving blocks below `bytes` on GPU while
            // ensuring blocks evicted past `bytes` survive in host tier). Uses `cached` (not just
            // local `past > 0`) so blocks placed by dual-arena publish or an earlier epoch past
            // `bytes` are also protected before `evict_past`.
            if is_bound && !yields && cached {
                if !self.arenas.bounds[index].offloading.is_empty() {
                    index += 1;
                    continue;
                }
                if self.arenas.bounds[index].track_unheld {
                    if !self.tier.stores_any() {
                        self.arenas.bounds[index].track_unheld = false;
                        self.arenas.bounds[index].dirty_unheld.clear();
                    } else if self.offload_unheld_bound_blocks(arena) {
                        index += 1;
                        continue;
                    }
                }
            }
            // Snapshot any GPU batches already in flight on groups using `arena` when a
            // `BoundMode::Compact` bound submits `SetTarget`: `BufferPool::converge_target_slice`
            // defers freeing evicted tail blocks read by an in-flight batch (`Hold::Retiring`)
            // until that batch returns, so `Compact` must wait for those finite stamps before
            // concluding the tail is pinned.
            let compact_in_flight_stamps: Vec<(runtime::GroupId, u64)> = if self
                .arenas
                .bounds
                .iter()
                .any(|bound| bound.arena == arena && bound.compact.is_some())
            {
                self.groups
                    .iter()
                    .filter(|group| {
                        group.in_flight > 0
                            && self.arenas.contexts.iter().any(|&class| {
                                group
                                    .regions(class)
                                    .iter()
                                    .any(|&region| self.arena(region) == arena)
                            })
                    })
                    .map(|group| {
                        (
                            group.id(),
                            group.returned().saturating_add(u64::from(group.in_flight)),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(bound) = self
                .arenas
                .bounds
                .iter_mut()
                .find(|bound| bound.arena == arena)
            {
                bound.freed = false;
                bound.lend_returned = false;
                bound.last_resize_reach_units = Some(reach_units);
                if bound.compact.is_some() {
                    bound.compact = Some(CompactState::Resizing);
                    for &(gid, stamp) in &compact_in_flight_stamps {
                        bound
                            .compact_retiring_until
                            .entry(gid)
                            .and_modify(|cur| *cur = (*cur).max(stamp))
                            .or_insert(stamp);
                    }
                }
            }
            self.submit_target(arena, bytes, None);
            index += 1;
        }
    }

    /// Offloads any blocks in the bound of `arena`'s `held_at_start` set that recently lost their
    /// last holder (`dirty_unheld`) and are not yet in the host tier via `Input::Store`, returning
    /// `true` if any host stores are now in flight and `Request::SetTarget` should wait for them to
    /// settle. Runs in O(1) whenever no tracked key lost its last holder.
    fn offload_unheld_bound_blocks(&mut self, arena: u32) -> bool {
        let Some(pos) = self
            .arenas
            .bounds
            .iter()
            .position(|bound| bound.arena == arena)
        else {
            return false;
        };
        if self.arenas.bounds[pos].dirty_unheld.is_empty() {
            return false;
        }
        let dirty = std::mem::take(&mut self.arenas.bounds[pos].dirty_unheld);
        let started_block_id = self.arenas.bounds[pos].started_block_id;
        let reservations = self.arenas.bounds[pos].mode.reservations().cloned();
        let contexts = self.serving.contexts();
        let mut seen: HashSet<Key, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(dirty.len(), FastBuildHasher);
        let mut to_store = Vec::new();
        let mut waiting = HashSet::new();
        for key in dirty {
            if !seen.insert(key) {
                continue;
            }
            let digest = hlse_core::key::Key(key.0);
            if contexts.has_tier_block(&digest) {
                continue;
            }
            // Aggregate per-key residency and total holders across all groups via O(1) lookups so
            // a block still pinned by a second group is not treated as unheld.
            let mut block_id = None;
            let mut holders = 0usize;
            for group_idx in 0..self.groups.len() {
                if let Some(shared) = contexts.shared_entry(group_idx, &digest)
                    && let Some(id) = shared.id
                {
                    block_id.get_or_insert(id);
                    holders = holders.saturating_add(contexts.holder_count(group_idx, &digest));
                }
            }
            let Some(block) = block_id else {
                // Already evicted or vanished from device cache.
                continue;
            };
            if block >= started_block_id || holders > 0 {
                continue;
            }
            if self.tier.storing.contains_key(&key) {
                waiting.insert(key);
            } else {
                to_store.push((block, key));
            }
        }
        if let Some(reservations) = &reservations {
            self.reserve_queued(waiting.iter().copied(), reservations);
        }
        if !to_store.is_empty() {
            let mut issued = HashSet::new();
            for (block, key) in to_store {
                self.tier.offered.insert(key);
                self.take(hlse_core::serving::Input::Store { block });
            }
            self.perform_into(Some(&mut issued), reservations.as_ref());
            waiting.extend(issued);
            self.flush_stores();
        }
        if waiting.is_empty() {
            return false;
        }
        if let Some(bound) = self
            .arenas
            .bounds
            .iter_mut()
            .find(|bound| bound.arena == arena)
        {
            bound.offloading.extend(waiting);
        }
        true
    }

    /// A `Resized` stated that arena `arena` takes `bytes`: its bound, when they are within it,
    /// is reached and answered; otherwise the bound waits for the next freed places.
    pub(in crate::scheduler) fn bound_resized(&mut self, arena: u32, bytes: u64) {
        let Some(position) = self
            .arenas
            .bounds
            .iter()
            .position(|bound| bound.arena == arena)
        else {
            return;
        };
        if bytes > self.arenas.bounds[position].bytes {
            if self.arenas.bounds[position].compact.is_some() {
                self.arenas.bounds[position].compact = Some(CompactState::Preparing);
                self.approach_bounds(Some(&[]));
                return;
            }
            let bound = &self.arenas.bounds[position];
            if matches!(bound.mode, BoundMode::Reclaim { .. })
                && !bound.freed
                && !self.bound_work_in_flight(bound)
            {
                // A reclaim bound authorized to await lends (`await_lends == true`, Stage 2 with
                // physical GPU headroom or freed bytes) waits once under its armed allocator bound
                // for the finite snapshot of active same-epoch P/D handoff lends on `arena` to
                // return, probing `SetTarget` on each return so an unrelated lend below the bound
                // cannot delay settling once the tail-pinning lend finishes.
                if bound.mode.awaits_lends() && !bound.awaited_lends {
                    let lends = self.standing_handoff_lends_for_arena(arena);
                    if !lends.is_empty() {
                        let bound = &mut self.arenas.bounds[position];
                        bound.awaited_lends = true;
                        bound.waiting_lends = lends;
                        bound.lend_returned = false;
                        return;
                    }
                }
                // A standing loan or running holder keeps the tail occupied, and this bound has
                // no remaining bound-local work in flight. Give the reclaimer the actual ceiling
                // immediately so it can harvest the free suffix or advance to Pass 2 / next region
                // without spinning on unrelated active requests.
                let bound = self.arenas.bounds.remove(position);
                self.answer_held(bound, &self.running_owners());
                return;
            }
            self.approach_bounds(Some(&[]));
            return;
        }
        let bound = self.arenas.bounds.remove(position);
        let is_compact = bound.compact.is_some();
        if is_compact {
            // Preserve the `(bound.bytes, donor_free_seq)` watermark across `Bounded::Reached`
            // until the surrounding expansion flight settles: `withdraw_for_migration` can still
            // observe a transient server-side hold (such as a returning P/D `StandingLend` or
            // retiring tail page) and emit `CancelExpand { donor_pinned: true }` after restoring
            // the donor's target.
            let seq = self.arenas.donor_free_seq_of(arena);
            self.arenas.compact_held.insert(arena, (bound.bytes, seq));
        }
        self.finish_removed_bound(arena, bound.yielding, !is_compact);
        if let Some(reply) = bound.reply {
            let _ = reply.send(Bounded::Reached(self.units_of(arena, bytes)));
        }
    }

    /// Records an intra-arena `Completion::Move` or `Completion::Repoint` for any active bound on
    /// that arena, and (when `record_publish` is `true`) records cross-arena `Publish` moves
    /// (`kv_rw -> kv_ro`) in [`ArenaState::in_flight_publishes`] so [`BoundMode::Compact`] tracks
    /// them whether they started before or after `begin_bound`.
    pub(in crate::scheduler) fn note_compact_move(
        &mut self,
        id: u64,
        page: &runtime::Page,
        to: &runtime::Location,
        record_publish: bool,
    ) {
        let runtime::Location::Page(dest) = to else {
            return;
        };
        if page.arena != dest.arena {
            if record_publish {
                self.arenas.in_flight_publishes.insert(id, *dest);
                let dst_end = dest.offset.saturating_add(dest.bytes);
                for bound in &mut self.arenas.bounds {
                    if bound.arena == dest.arena && bound.compact.is_some() && dst_end > bound.bytes
                    {
                        bound.compact = Some(CompactState::Preparing);
                    }
                }
            }
            return;
        }
        for bound in &mut self.arenas.bounds {
            if bound.arena == page.arena
                && (bound.compact.is_some() || page.offset.saturating_add(page.bytes) > bound.bytes)
            {
                bound.moving.insert(id, page.offset, dest.offset);
                if bound.compact.is_some() {
                    bound.compact = Some(CompactState::Preparing);
                }
            }
        }
    }

    /// Settles intra-arena moves and cross-arena `Publish` moves whose workers have returned
    /// `Request::Moved { id, after }` (already queued on `Lane::Hot` via `Pair::stamped` strictly
    /// ahead of any `Request::SetTarget` issued here).
    ///
    /// Any unreturned GPU batch stamps in `after` are tracked in `bound.deferred_until` (for
    /// intra-arena moves) or on the [`InFlightPublish`] entry (for cross-arena publishes) so the
    /// follow-up `SetTarget` still waits for the worker's own batch retirement. Once those local
    /// stamps return (or when `after` is already satisfied), the bound retries `SetTarget`
    /// immediately without waiting indefinitely if `BufferPool` parked the move end in `held_ends`
    /// behind an external cross-epoch drain lend.
    pub(in crate::scheduler) fn note_compact_moved(
        &mut self,
        moved: &[(u64, Vec<(runtime::GroupId, u64)>)],
    ) {
        if moved.is_empty() {
            return;
        }
        let has_bounds = !self.arenas.bounds.is_empty();
        let mut touched = vec![false; self.arenas.bounds.len()];
        let mut publish_touched = vec![false; self.arenas.bounds.len()];
        let mut publish_ready = vec![false; self.arenas.bounds.len()];
        for (id, after) in moved {
            let pending: Vec<(runtime::GroupId, u64)> = after
                .iter()
                .copied()
                .filter(|&(group, stamp)| {
                    self.group_index(group)
                        .is_some_and(|index| self.groups[index].returned() < stamp)
                })
                .collect();
            if let Some(dst) = self.arenas.in_flight_publishes.note_moved(*id, &pending) {
                if has_bounds {
                    let dst_end = dst.offset.saturating_add(dst.bytes);
                    for (index, bound) in self.arenas.bounds.iter().enumerate() {
                        if bound.arena == dst.arena
                            && bound.compact.is_some()
                            && dst_end > bound.bytes
                        {
                            publish_touched[index] = true;
                            if pending.is_empty() {
                                publish_ready[index] = true;
                            }
                        }
                    }
                }
                continue;
            }
            if !has_bounds {
                continue;
            }
            for (index, bound) in self.arenas.bounds.iter_mut().enumerate() {
                if !bound.moving.remove_id(*id) {
                    continue;
                }
                touched[index] = true;
                for &(group, stamp) in &pending {
                    bound
                        .deferred_until
                        .entry(group)
                        .and_modify(|cur| *cur = (*cur).max(stamp))
                        .or_insert(stamp);
                }
            }
        }
        if !has_bounds {
            return;
        }
        let mut woke = false;
        for index in 0..self.arenas.bounds.len() {
            if !touched[index] && !publish_touched[index] {
                continue;
            }
            // Snapshot any already-submitted local `Store` or active `Clone` copies reading
            // `arena` at the instant `Request::Moved` settles. Only copies already in flight
            // before `Request::Moved` can hold `BufferPool` `HeldEnd` on the moved page, and
            // because this is a finite one-shot snapshot, later `offer()` stores or external
            // cross-host `Import` copies can never starve or deadlock the bound.
            let arena = self.arenas.bounds[index].arena;
            let local_stores: Vec<Key> = self
                .tier
                .storing
                .iter()
                .filter_map(|(&key, storing)| {
                    storing.submitted?;
                    let uses_arena = self.group_index(storing.bucket.group).is_some_and(|gidx| {
                        self.groups[gidx]
                            .regions(storing.bucket.class)
                            .iter()
                            .any(|&region| self.arena(region) == arena)
                    });
                    uses_arena.then_some(key)
                })
                .collect();
            let local_clones: Vec<u64> = self
                .blocks
                .cloning
                .iter()
                .filter_map(|(&copy_id, &(_, class, _, _))| {
                    self.class_placed_on_arena(class, arena).then_some(copy_id)
                })
                .collect();
            self.arenas.bounds[index].move_readers.extend(local_stores);
            self.arenas.bounds[index].move_clones.extend(local_clones);
            if publish_touched[index] {
                // One-shot snapshot of active same-epoch non-drain lends when a pre-bound tail
                // `Publish` (`dst.end() > bound.bytes`) settles: if one of those lends parked
                // `Request::Moved` in `BufferPool` `held_ends`, `Compact` waits for that finite
                // set rather than prematurely answering `Bounded::Held`.
                let lends = self.standing_handoff_lends_for_arena(arena);
                self.arenas.bounds[index].waiting_lends.extend(lends);
            }

            let intra_ready = touched[index]
                && self.arenas.bounds[index].moving.is_empty()
                && self.arenas.bounds[index].move_readers.is_empty()
                && self.arenas.bounds[index].move_clones.is_empty()
                && !self.has_pending_deferred_retires(&self.arenas.bounds[index]);
            let pub_ready = publish_ready[index]
                && self.arenas.bounds[index].move_readers.is_empty()
                && self.arenas.bounds[index].move_clones.is_empty();
            if intra_ready || pub_ready {
                self.arenas.bounds[index].freed = true;
                if matches!(
                    self.arenas.bounds[index].compact,
                    Some(CompactState::Probing { .. })
                ) {
                    self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                }
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Clears a finished local `Request::Clone` copy from any bound's `move_clones` snapshot,
    /// transfers any unreturned `after` batch stamps into `bound.deferred_until`, and wakes the
    /// bound once its local move work has drained.
    pub(in crate::scheduler) fn note_bound_clone_finished(
        &mut self,
        copy_id: u64,
        after: &[(runtime::GroupId, u64)],
    ) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let pending: Vec<(runtime::GroupId, u64)> = after
            .iter()
            .copied()
            .filter(|&(group, stamp)| {
                self.group_index(group)
                    .is_some_and(|index| self.groups[index].returned() < stamp)
            })
            .collect();
        let mut woke = false;
        for index in 0..self.arenas.bounds.len() {
            if !self.arenas.bounds[index].move_clones.remove(&copy_id) {
                continue;
            }
            for &(group, stamp) in &pending {
                self.arenas.bounds[index]
                    .deferred_until
                    .entry(group)
                    .and_modify(|cur| *cur = (*cur).max(stamp))
                    .or_insert(stamp);
            }
            if self.arenas.bounds[index].move_clones.is_empty()
                && self.arenas.bounds[index].move_readers.is_empty()
                && self.arenas.bounds[index].moving.is_empty()
                && !self.has_pending_deferred_retires(&self.arenas.bounds[index])
            {
                self.arenas.bounds[index].freed = true;
                if matches!(
                    self.arenas.bounds[index].compact,
                    Some(CompactState::Probing { .. })
                ) {
                    self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                }
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Wakes every non-reclaim bound (`BoundMode::Wait`, `BoundMode::Yield`, `BoundMode::Compact`,
    /// or `hold_shrink`) after a shared-block pin leaves without emitting `Completion::Freed`
    /// (such as a standing lend returning via `Completion::Returned` or swapping out via
    /// `SwapOut`).
    pub(in crate::scheduler) fn wake_non_reclaim_bounds(&mut self) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for bound in &mut self.arenas.bounds {
            if matches!(bound.mode, BoundMode::Reclaim { .. }) {
                continue;
            }
            bound.freed = true;
            if matches!(bound.compact, Some(CompactState::Probing { .. })) {
                bound.compact = Some(CompactState::Preparing);
            }
            woke = true;
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Clears `owner` from any active reclaim bound's one-shot `waiting_lends` snapshot once its
    /// same-epoch P/D handoff lend returns or fails, and wakes all non-reclaim bounds
    /// (`BoundMode::Wait`, `BoundMode::Yield`, `BoundMode::Compact`, `hold_shrink`) because
    /// returning a lent owner's reference on shared cached blocks (`refs: 2 -> 1`) emits no
    /// `Completion::Freed` for those blocks.
    pub(in crate::scheduler) fn note_standing_lend_ended(&mut self, owner: OwnerId) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for index in 0..self.arenas.bounds.len() {
            if matches!(self.arenas.bounds[index].mode, BoundMode::Reclaim { .. }) {
                if !self.arenas.bounds[index].waiting_lends.remove(&owner) {
                    continue;
                }
                self.arenas.bounds[index].lend_returned = true;
                if !self.bound_work_in_flight(&self.arenas.bounds[index]) {
                    self.arenas.bounds[index].freed = true;
                    woke = true;
                }
            } else {
                self.arenas.bounds[index].waiting_lends.remove(&owner);
                self.arenas.bounds[index].freed = true;
                if matches!(
                    self.arenas.bounds[index].compact,
                    Some(CompactState::Probing { .. })
                ) {
                    self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                }
                woke = true;
            }
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Wakes active bounds whose tail (`> bound.bytes`) had one or more pages transition from
    /// fixed (`Hold::Moving`) to evictable (`Hold::Live`) via `Completion::Fixed { fixed: false }`.
    pub(in crate::scheduler) fn note_bounds_unfixed(&mut self, pages: &[runtime::Page]) {
        if pages.is_empty() || self.arenas.bounds.is_empty() {
            return;
        }
        let mut woke = false;
        for bound in &mut self.arenas.bounds {
            let tail_unfixed = pages.iter().any(|page| {
                page.arena == bound.arena && page.offset.saturating_add(page.bytes) > bound.bytes
            });
            if !tail_unfixed {
                continue;
            }
            bound.freed = true;
            if matches!(bound.compact, Some(CompactState::Probing { .. })) {
                bound.compact = Some(CompactState::Preparing);
            }
            woke = true;
        }
        if woke {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Clears completed intra-arena moves whose source or failed destination returned via
    /// `Completion::Freed`, marks the bound ready to retry `SetTarget` once its last move
    /// settles, and resets any stale `Probing` state on [`BoundMode::Compact`] bounds.
    pub(in crate::scheduler) fn note_compact_freed(&mut self, pages: &[runtime::Page]) {
        if pages.is_empty() || self.arenas.bounds.is_empty() {
            return;
        }
        for index in 0..self.arenas.bounds.len() {
            let arena = self.arenas.bounds[index].arena;
            let was_moving = !self.arenas.bounds[index].moving.is_empty();
            let probing = matches!(
                self.arenas.bounds[index].compact,
                Some(CompactState::Probing { .. })
            );
            if !was_moving && !probing {
                continue;
            }
            let mut touched = false;
            for page in pages {
                if page.arena != arena {
                    continue;
                }
                touched = true;
                if !self.arenas.bounds[index].moving.is_empty() {
                    self.arenas.bounds[index].moving.remove_offset(page.offset);
                } else if probing {
                    break;
                }
            }
            if was_moving
                && self.arenas.bounds[index].moving.is_empty()
                && self.arenas.bounds[index].move_readers.is_empty()
                && self.arenas.bounds[index].move_clones.is_empty()
                && !self.has_pending_deferred_retires(&self.arenas.bounds[index])
            {
                self.arenas.bounds[index].freed = true;
            }
            if touched && probing {
                self.arenas.bounds[index].compact = Some(CompactState::Preparing);
            }
        }
    }

    /// Observes the scheduler's answer to an empty periodic `migrate(&[])` upcall: if it covered a
    /// [`BoundMode::Compact`] bound's ledger, moves on that arena record progress (`Preparing`)
    /// while zero moves mark the active probe empty (`Probing { empty: true }`).
    pub(in crate::scheduler) fn note_compact_migrate_answer(
        &mut self,
        instance: Option<usize>,
        answers: &[runtime::Request],
    ) {
        let Some(instance) = instance else {
            return;
        };
        if self.arenas.bounds.is_empty() {
            return;
        }
        let moves = answers.iter().find_map(|req| match req {
            runtime::Request::Reply { moves, .. } => Some(moves.as_slice()),
            _ => None,
        });
        let Some(moves) = moves else {
            return;
        };
        for bound in &mut self.arenas.bounds {
            if bound.compact.is_none() || !self.allocator.arena_in_instance(bound.arena, instance) {
                continue;
            }
            let moved_here = moves.iter().any(|(page, _)| page.arena == bound.arena);
            if moved_here {
                bound.compact = Some(CompactState::Preparing);
            } else if let Some(CompactState::Probing { empty, .. }) = bound.compact.as_mut() {
                *empty = true;
            }
        }
    }

    /// Notes that a read-only `Store` or `Clone` copy reading `class` finished on `group_idx` (or
    /// any group when `group_idx` is `None`), releasing its `BufferPool` read pin on the mapped
    /// arenas. Any active [`BoundMode::Compact`] bound on those arenas retries eviction/shrink
    /// immediately, and any dual-arena `ro` partner receives a deterministic `DonorFreed` wake.
    pub(in crate::scheduler::serving) fn note_copy_released_class(
        &mut self,
        group_idx: Option<usize>,
        class: u8,
    ) {
        let mut arenas: Vec<u32> = Vec::new();
        let groups: &[crate::scheduler::WorkerGroup] = match group_idx {
            Some(idx) => self.groups.get(idx).map_or(&[], std::slice::from_ref),
            None => &self.groups,
        };
        for group in groups {
            for &region in group.regions(class) {
                let arena = self.arena(region);
                if !arenas.contains(&arena) {
                    arenas.push(arena);
                }
            }
        }
        let mut need_approach = false;
        for &arena in &arenas {
            for bound in &mut self.arenas.bounds {
                if bound.arena == arena && bound.compact.is_some() {
                    bound.freed = true;
                    if matches!(bound.compact, Some(CompactState::Probing { .. })) {
                        bound.compact = Some(CompactState::Preparing);
                    }
                    need_approach = true;
                }
            }
            if self.dual_pair(arena).is_some_and(|(_, ro)| arena == ro) {
                self.expand_donor_freed(arena);
            }
        }
        if need_approach {
            self.approach_bounds(Some(&[]));
        }
        if self.serving.shortage_waiting() > 0 {
            self.take(hlse_core::serving::Input::WakeShortage { group: None });
            self.perform();
        }
    }

    /// Notes that dual-arena `Commit`/`Publish` promotions (`blocks.publishes`) progressed, waking
    /// any active non-reclaim bound (`BoundMode::Wait`, `BoundMode::Yield`, `BoundMode::Compact`,
    /// or `hold_shrink`) on a dual-arena immutable half (`kv_ro`) whose pre-bound publish watermark
    /// (`pre_bound_publish_before`) has just drained so it retries `SetTarget` immediately without
    /// waiting for unrelated post-bound low-address publishes.
    ///
    /// Does not emit `expand_donor_freed(ro)` unconditionally when no bound is waiting:
    /// routine steady-state `Commit`s on unrelated requests must not clear a genuine `DonorPinned`
    /// state held by a remote cross-host P/D `StandingLend`.
    pub(in crate::scheduler::serving) fn note_publish_drained(&mut self) {
        if self.arenas.bounds.is_empty() {
            return;
        }
        let mut ro_arenas: Vec<u32> = Vec::new();
        for arena in self.context_arenas() {
            if let Some((_, ro)) = self.dual_pair(arena)
                && !ro_arenas.contains(&ro)
            {
                ro_arenas.push(ro);
            }
        }
        if ro_arenas.is_empty() {
            return;
        }
        let mut need_approach = false;
        for &ro in &ro_arenas {
            for bound in &mut self.arenas.bounds {
                if bound.arena == ro
                    && bound.pre_bound_publish_before > 0
                    && !self
                        .blocks
                        .publishes
                        .has_pending_before(bound.pre_bound_publish_before)
                {
                    bound.pre_bound_publish_before = 0;
                    bound.freed = true;
                    if matches!(bound.compact, Some(CompactState::Probing { .. })) {
                        bound.compact = Some(CompactState::Preparing);
                    }
                    need_approach = true;
                }
            }
        }
        if need_approach {
            self.approach_bounds(Some(&[]));
        }
    }

    /// Drives [`BoundMode::Compact`] bounds after `refill()` and `flush_evicts()`:
    /// - waits while any `SetTarget`, below-bound eviction, offload, in-flight `Store`/`Clone`
    ///   copy reading the arena, or compaction move is in flight;
    /// - once idle with free room below the bound (or nothing left to evict), enters `Probing` and
    ///   launches an empty carrier batch if no batch is currently in flight so `BufferPool::advance`
    ///   triggers `migrate(&[])`;
    /// - once a probe answers with zero moves and nothing remains in flight or evictable, answers
    ///   [`Bounded::Held`] immediately with no timeout.
    pub(in crate::scheduler) fn advance_compact_bounds(&mut self, halted: bool) {
        if !self
            .arenas
            .bounds
            .iter()
            .any(|bound| bound.compact.is_some())
        {
            return;
        }
        let mut to_hold: Vec<u32> = Vec::new();
        let mut to_carry: Vec<runtime::GroupId> = Vec::new();
        let mut urgent_carriers: Vec<runtime::GroupId> = Vec::new();
        let mut need_approach = false;

        for index in 0..self.arenas.bounds.len() {
            let Some(state) = self.arenas.bounds[index].compact else {
                continue;
            };
            let arena = self.arenas.bounds[index].arena;
            let bytes = self.arenas.bounds[index].bytes;
            let groups_of_arena: Vec<(usize, runtime::GroupId)> = self
                .groups
                .iter()
                .enumerate()
                .filter(|(_, group)| {
                    self.arenas.contexts.iter().any(|&class| {
                        group
                            .regions(class)
                            .iter()
                            .any(|&region| self.arena(region) == arena)
                    })
                })
                .map(|(gidx, group)| (gidx, group.id()))
                .collect();

            let evictions_in_flight = groups_of_arena.iter().any(|&(gidx, _)| {
                self.blocks
                    .reserve
                    .returning(gidx)
                    .bytes()
                    .get(&arena)
                    .copied()
                    .unwrap_or(0)
                    > 0
                    || self
                        .in_flight_eviction_demote_places_for_group(gidx)
                        .bytes()
                        .get(&arena)
                        .copied()
                        .unwrap_or(0)
                        > 0
            }) || !self.blocks.evicts.pending_evicts.is_empty()
                || !self.blocks.evicts.kept.is_empty();
            let stores_reading_arena = self.tier.store_copies.values().any(|&(gid, class, _)| {
                groups_of_arena.iter().any(|&(gidx, group_id)| {
                    group_id == gid
                        && self.groups[gidx]
                            .regions(class)
                            .iter()
                            .any(|&region| self.arena(region) == arena)
                })
            }) || groups_of_arena.iter().any(|&(_, gid)| {
                self.tier
                    .store_bytes_in_flight
                    .get(&gid)
                    .copied()
                    .unwrap_or(0)
                    > 0
            });
            let clones_reading_arena = self.blocks.cloning.values().any(|&(_, class, _, _)| {
                groups_of_arena.iter().any(|&(gidx, _)| {
                    self.groups[gidx]
                        .regions(class)
                        .iter()
                        .any(|&region| self.arena(region) == arena)
                })
            });
            let pending_releases = groups_of_arena
                .iter()
                .any(|&(_, gid)| self.pair.has_pending_releases_for_group(gid));
            let pending_publishes = if self.dual_pair(arena).is_some_and(|(_, ro)| ro == arena) {
                let watermark = self.arenas.bounds[index].pre_bound_publish_before;
                let still_pending = self.blocks.publishes.has_pending_before(watermark);
                if !still_pending && watermark > 0 {
                    self.arenas.bounds[index].pre_bound_publish_before = 0;
                }
                still_pending
            } else {
                false
            };
            let pending_tail_publish_moves = self
                .arenas
                .in_flight_publishes
                .has_pending_past(arena, bytes);
            let pending_tail_publish_workers = self
                .arenas
                .in_flight_publishes
                .has_worker_pending_past(arena, bytes);
            let pending_waiting_lends = !self.arenas.bounds[index].waiting_lends.is_empty();
            let pending_compact_retires = self.arenas.bounds[index]
                .compact_retiring_until
                .iter()
                .any(|(&group, &stamp)| {
                    self.group_index(group)
                        .is_some_and(|gidx| self.groups[gidx].returned() < stamp)
                });
            let copies_reading_arena = stores_reading_arena || clones_reading_arena;
            let in_flight = self.resizing(arena)
                || !self.arenas.bounds[index].offloading.is_empty()
                || self.arenas.bounds[index].freed
                || !self.arenas.bounds[index].moving.is_empty()
                || !self.arenas.bounds[index].move_readers.is_empty()
                || !self.arenas.bounds[index].move_clones.is_empty()
                || pending_waiting_lends
                || self.has_pending_deferred_retires(&self.arenas.bounds[index])
                || pending_compact_retires
                || self.allocator.has_unstarted(arena)
                || self.pair.has_moves()
                || evictions_in_flight
                || copies_reading_arena
                || pending_releases
                || pending_publishes
                || pending_tail_publish_moves;

            if in_flight {
                if (evictions_in_flight
                    || copies_reading_arena
                    || pending_releases
                    || pending_publishes
                    || pending_tail_publish_moves
                    || pending_waiting_lends
                    || pending_compact_retires)
                    && matches!(
                        self.arenas.bounds[index].compact,
                        Some(CompactState::Probing { .. })
                    )
                {
                    self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                }
                if pending_tail_publish_workers && !halted {
                    for &(gidx, gid) in &groups_of_arena {
                        if self.control.pending_carrier(u32::from(gid.0)) == Some(false) {
                            let depth = u32::try_from(self.groups[gidx].config.queue_depth.max(1))
                                .unwrap_or(u32::MAX);
                            if self.groups[gidx].in_flight < depth {
                                if !to_carry.contains(&gid) {
                                    to_carry.push(gid);
                                }
                            } else if !urgent_carriers.contains(&gid) {
                                urgent_carriers.push(gid);
                            }
                        }
                    }
                }
                if stores_reading_arena && !halted {
                    for &(gid, class, _) in self.tier.store_copies.values() {
                        let Some(&(gidx, _)) = groups_of_arena.iter().find(|&&(gidx, group_id)| {
                            group_id == gid
                                && self.groups[gidx]
                                    .regions(class)
                                    .iter()
                                    .any(|&region| self.arena(region) == arena)
                        }) else {
                            continue;
                        };
                        if self.control.pending_carrier(u32::from(gid.0)) == Some(false) {
                            let depth = u32::try_from(self.groups[gidx].config.queue_depth.max(1))
                                .unwrap_or(u32::MAX);
                            if self.groups[gidx].in_flight < depth {
                                if !to_carry.contains(&gid) {
                                    to_carry.push(gid);
                                }
                            } else if !urgent_carriers.contains(&gid) {
                                urgent_carriers.push(gid);
                            }
                        }
                    }
                }
                continue;
            }

            let (reach_bytes, _) = self.allocator.reach(arena);
            if reach_bytes <= bytes {
                self.arenas.bounds[index].freed = true;
                self.arenas.bounds[index].compact = Some(CompactState::Resizing);
                need_approach = true;
                continue;
            }

            if groups_of_arena.is_empty() {
                to_hold.push(arena);
                continue;
            }

            match state {
                CompactState::Resizing | CompactState::Preparing => {
                    if halted {
                        self.arenas.bounds[index].compact = Some(CompactState::Preparing);
                        continue;
                    }
                    let any_active_batch = groups_of_arena.iter().any(|&(gidx, gid)| {
                        self.groups[gidx].in_flight > 0
                            || self.control.pending_carrier(u32::from(gid.0)).is_some()
                    });
                    if any_active_batch {
                        self.arenas.bounds[index].compact = Some(CompactState::Probing {
                            empty: false,
                            carried: false,
                        });
                    } else {
                        let gid = groups_of_arena[0].1;
                        self.arenas.bounds[index].compact = Some(CompactState::Probing {
                            empty: false,
                            carried: true,
                        });
                        if !to_carry.contains(&gid) {
                            to_carry.push(gid);
                        }
                    }
                }
                CompactState::Probing {
                    empty: false,
                    carried: false,
                } => {
                    if !halted {
                        let any_active_batch = groups_of_arena.iter().any(|&(gidx, gid)| {
                            self.groups[gidx].in_flight > 0
                                || self.control.pending_carrier(u32::from(gid.0)).is_some()
                        });
                        if !any_active_batch {
                            let gid = groups_of_arena[0].1;
                            self.arenas.bounds[index].compact = Some(CompactState::Probing {
                                empty: false,
                                carried: true,
                            });
                            if !to_carry.contains(&gid) {
                                to_carry.push(gid);
                            }
                        }
                    }
                }
                CompactState::Probing {
                    empty: false,
                    carried: true,
                } => {}
                CompactState::Probing { empty: true, .. } => {
                    to_hold.push(arena);
                }
            }
        }

        for gid in urgent_carriers {
            self.control
                .take(hlse_core::serving::ControlInput::MarkCarrier {
                    group: u32::from(gid.0),
                    urgent: true,
                });
        }
        for gid in to_carry {
            self.control
                .take(hlse_core::serving::ControlInput::MarkCarrier {
                    group: u32::from(gid.0),
                    urgent: true,
                });
            self.carry(gid);
        }
        if need_approach {
            self.approach_bounds(None);
        }
        if !to_hold.is_empty() {
            let running = self.running_owners();
            for arena in to_hold {
                if let Some(pos) = self
                    .arenas
                    .bounds
                    .iter()
                    .position(|bound| bound.arena == arena && bound.compact.is_some())
                {
                    let bound = self.arenas.bounds.remove(pos);
                    self.answer_held(bound, &running);
                }
            }
        }
    }

    /// Answers every bound whose deadline passed as held: its region keeps the quota it holds,
    /// and the reply counts the units its pages reach and the running requests that hold pages
    /// past the bound.
    pub(in crate::scheduler) fn expire_bounds(&mut self) {
        let now = self.clock.now();
        let expired = |bound: &Bound| bound.deadline.is_some_and(|deadline| deadline <= now);
        if !self.arenas.bounds.iter().any(expired) {
            return;
        }
        let running = self.running_owners();
        let (expired, kept): (Vec<Bound>, Vec<Bound>) = std::mem::take(&mut self.arenas.bounds)
            .into_iter()
            .partition(expired);
        self.arenas.bounds = kept;
        for bound in expired {
            self.answer_held(bound, &running);
        }
    }

    /// Single convergence exit for every `Bound` removed from `self.arenas.bounds` (whether a
    /// `Message::Bound` or a `hold_shrink`): synchronizes `DualExpandPolicy::SetBounded`, clears
    /// the allocator bound, releases yielding requests, and wakes any shortage-parked requests.
    /// Pass `clear_compact_held = false` only from [`Self::answer_held`], which latches
    /// `compact_held` at `T0` for a `BoundMode::Compact` refusal.
    fn finish_removed_bound(
        &mut self,
        arena: u32,
        yielding: BTreeSet<RequestId>,
        clear_compact_held: bool,
    ) {
        if clear_compact_held {
            self.arenas.compact_held.remove(&arena);
        }
        self.sync_expand_bound(arena);
        self.allocator.bound(arena, None);
        self.release_bound_yielding(yielding);
        if self.serving.shortage_waiting() > 0 {
            self.take(hlse_core::serving::Input::WakeShortage { group: None });
        }
    }

    pub(in crate::scheduler::serving) fn answer_held(
        &mut self,
        bound: Bound,
        running: &HashMap<OwnerId, RequestId>,
    ) {
        let arena = bound.arena;
        let is_compact = bound.compact.is_some();
        if is_compact {
            let seq = self.arenas.donor_free_seq_of(arena);
            self.arenas.compact_held.insert(arena, (bound.bytes, seq));
        }
        let requests = self.reclaim_holders(&bound, running);
        let awaited_lends = bound.awaited_lends;
        let mode = bound.mode;
        let reply = bound.reply;
        self.finish_removed_bound(arena, bound.yielding, !is_compact);
        let Some(reply) = reply else {
            return;
        };
        let (_, holds) = self.allocator.usage(arena);
        let (reach, _) = self.allocator.reach(arena);
        let lends = if awaited_lends || mode.yields() || mode.awaits_lends() {
            0
        } else {
            self.standing_handoff_lends_for_arena(arena).len()
        };
        let held = Bounded::Held {
            units: self.units_of(arena, holds),
            reach: u32::try_from(reach.div_ceil(self.part(arena))).unwrap_or(u32::MAX),
            requests: requests.len(),
            lends,
        };
        let _ = reply.send(held);
    }

    /// Ends the bound of `arena`, or every bound (`None`), answering each with the units its
    /// region holds: a drain, or a new quota of the region, ended it.
    pub(in crate::scheduler) fn end_bounds(&mut self, arena: Option<u32>) {
        self.end_bounds_matching(|bound| arena.is_none_or(|arena| bound.arena == arena));
    }

    /// Ends only legacy reclaim and yielding bounds, preserving in-flight non-yielding handover
    /// bounds (`BoundMode::Wait` / `BoundMode::Compact`) that remain valid across a non-shrinking
    /// lending drain (`!shrink && lend`).
    pub(in crate::scheduler) fn end_non_handover_bounds(&mut self) {
        self.end_bounds_matching(|bound| {
            matches!(bound.mode, BoundMode::Yield | BoundMode::Reclaim { .. })
        });
    }

    fn end_bounds_matching(&mut self, mut predicate: impl FnMut(&Bound) -> bool) {
        let (ended, kept): (Vec<Bound>, Vec<Bound>) = std::mem::take(&mut self.arenas.bounds)
            .into_iter()
            .partition(|bound| predicate(bound));
        self.arenas.bounds = kept;
        for bound in ended {
            let arena = bound.arena;
            self.finish_removed_bound(arena, bound.yielding, true);
            let (_, holds) = self.allocator.usage(arena);
            if let Some(reply) = bound.reply {
                let _ = reply.send(Bounded::Ended(self.units_of(arena, holds)));
            }
        }
    }

    /// Single source of truth for whether `arena` currently holds an active `Bound` (either a
    /// `Message::Bound` or a `hold_shrink`). Shared by [`Self::sync_expand_bound`] and
    /// [`Self::bounded`] so `DualExpandPolicy`'s `ExpandRule::Bounded` and
    /// [`Self::group_room_pending`] never disagree.
    fn arena_bounded(&self, arena: u32) -> bool {
        self.arenas.bounds.iter().any(|bound| bound.arena == arena)
    }

    /// Whether any context arena of group `index` holds an active `Bound` ([`Self::arena_bounded`]).
    pub(super) fn bounded(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.arenas.contexts.iter().any(|&class| {
            group
                .regions(class)
                .iter()
                .any(|&region| self.arena_bounded(self.arena(region)))
        })
    }

    /// Whether an active `Message::Bound` or unresolved fence on group `index` requires new
    /// admissions to skip reading the prefix cache (`Arrival::skip_reading_prefix_cache`).
    ///
    /// Resolved handover tail/hole fences mark only the exact cached blocks overlapping the
    /// fenced byte intervals as unreadable in `Contexts` (`Input::SetFenced`), so resident prefix
    /// blocks outside the fence remain readable; only an unresolved fence (`fenced_pending`,
    /// waiting for `Message::Holders`/`RelocateHolders` to supply the overlapping `CachedBlock`
    /// keys) conservatively skips prefix reads until resolved.
    ///
    /// Yielding bounds (`yields == true`, generation update room) preempt holders past the bound
    /// and rely on new arrivals not pinning cached blocks there, and custom deployment allocators
    /// may not compact tail pages below a bound. Non-yielding bounds (such as switch-time reclaim)
    /// under the built-in `slab` allocator compact pinned tail pages below the bound via
    /// `Slabs::evacuate_tail`, so new arrivals continue reading both device and host prefix caches.
    pub(super) fn bound_skips_prefix_read(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        let builtin = self.allocator.uses_builtin();
        self.arenas.contexts.iter().any(|&class| {
            group.regions(class).iter().any(|&region| {
                let arena = self.arena(region);
                self.arenas.fenced_pending.contains(&arena)
                    || self.arenas.bounds.iter().any(|bound| {
                        bound.arena == arena
                            && bound.reply.is_some()
                            && (bound.mode.yields() || !builtin)
                    })
            })
        })
    }

    /// Active `Message::Bound` (`reply.is_some()`, excluding `hold_shrink`) byte limits as
    /// `(arena, bound_bytes)`.
    pub(super) fn active_bounds(&self) -> Vec<(u32, u64)> {
        self.arenas
            .bounds
            .iter()
            .filter(|bound| bound.reply.is_some())
            .map(|bound| (bound.arena, bound.bytes))
            .collect()
    }

    /// The earliest deadline of a bound still owed.
    pub(in crate::scheduler) fn bounds_due(&self) -> Option<Instant> {
        self.arenas
            .bounds
            .iter()
            .filter_map(|bound| bound.deadline)
            .min()
    }

    /// Synchronizes whether `arena` currently holds any active `Bound` into
    /// [`hlse_core::dual_pool::DualExpandPolicy`].
    pub(in crate::scheduler::serving) fn sync_expand_bound(&mut self, arena: u32) {
        let bounded = self.arena_bounded(arena);
        if let Err(error) = self.arenas.expand_take_if_dual(
            arena,
            hlse_core::dual_pool::ExpandInput::SetBounded { arena, bounded },
        ) {
            self.fail(error);
        }
    }

    /// The owner of every running request the scheduler holds, with its request. A preempted
    /// request holds no place until it resumes, and is none (derived directly from `Serving`).
    pub(super) fn running_owners(&self) -> HashMap<OwnerId, RequestId> {
        let preempted: HashSet<RequestId> = self.serving.preempted().into_iter().collect();
        self.requests
            .iter()
            .filter(|(id, entry)| !entry.delivery.ended && !preempted.contains(id))
            .filter_map(|(id, entry)| entry.owner.map(|(owner, _)| (owner, *id)))
            .collect()
    }

    /// The part bytes of arena `arena`: what its units are stated in (at least one).
    pub(in crate::scheduler) fn part(&self, arena: u32) -> u64 {
        self.arenas
            .part_bytes
            .get(&arena)
            .copied()
            .unwrap_or(0)
            .max(1)
    }

    /// The units `bytes` of arena `arena` hold.
    fn units_of(&self, arena: u32, bytes: u64) -> u32 {
        u32::try_from(bytes / self.part(arena)).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::MovingSet;
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use proto::config::{DeviceKind, KvCacheConfig, SchedulerConfig, WorkerGroupConfig};
    use proto::request::{
        CachePolicy, FinishReason, GenerationFeatures, GenerationLimits, GenerationRequest,
        MultimodalInputs, Request, RequestId as ProtoRequestId, SamplingParams,
    };
    use storage::runtime::{
        Class, Completion, Context, Group, GroupId, Medium, Open, Opened, Page, Region, Registers,
        Request as PoolRequest, RequestId as PoolRequestId, Segments,
    };
    use storage::{Key, QueuePair};

    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{
        BatchOutput, CallOutput, CallStatus, Generations, ScheduleOutput, Shape, StepMode,
        TimingCounters,
    };
    use crate::scheduler::types::tests::{built_in, capacity, tuned};
    use crate::scheduler::{BoundMode, Bounded, Executor, Message, Reservations, Scheduler};
    use hlse_core::contexts::ContextDecl;

    const PAGE: u64 = 4096;

    #[derive(Default)]
    struct TestExecutor {
        submitted: Arc<Mutex<Vec<ScheduleOutput>>>,
        stamped: Arc<Mutex<Vec<PoolRequest>>>,
    }

    impl Executor for TestExecutor {
        fn submit(&self, batch: ScheduleOutput) {
            self.submitted.lock().unwrap().push(batch);
        }

        fn map(&self, _: GroupId, _: Vec<crate::scheduler::Mapping>) {}

        fn stamp(&self, _: GroupId, requests: Vec<PoolRequest>) {
            self.stamped.lock().unwrap().extend(requests);
        }
    }

    type TestHarness = (
        Scheduler,
        QueuePair,
        Arc<Mutex<Vec<ScheduleOutput>>>,
        Arc<Mutex<Vec<PoolRequest>>>,
    );

    fn make_scheduler() -> TestHarness {
        make_scheduler_with(PAGE, 2, 4)
    }

    fn make_scheduler_with(part: u64, units: u32, limit: u32) -> TestHarness {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: part,
                    part_bytes: part,
                    reserved: 0,
                    units,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, units), (1, 4)],
            segments: vec![Segments::default(), Segments::default()],
            limits: vec![limit, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.call_window = 1;
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![(ContextDecl::append(), 16)];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            1,
            BTreeMap::new(),
        )
        .remove(0);

        let executor = TestExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let stamped = Arc::clone(&executor.stamped);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("scheduler builds on CPU");
        (sched, pool, submitted, stamped)
    }

    fn flush_stamped(sched: &mut Scheduler, stamped: &Arc<Mutex<Vec<PoolRequest>>>) {
        let reqs: Vec<PoolRequest> = std::mem::take(&mut *stamped.lock().unwrap());
        if !reqs.is_empty() {
            sched.apply(Message::Submit(reqs));
            sched.step();
        }
    }

    fn drain_requests(pool: &mut QueuePair) -> Vec<(PoolRequestId, PoolRequest)> {
        let mut out = Vec::new();
        let mut record = Vec::new();
        while pool.next_request(&mut record).unwrap() {
            out.push(PoolRequest::decode(&record).unwrap());
        }
        out
    }

    fn push_completion(pool: &mut QueuePair, id: PoolRequestId, completion: Completion) {
        let mut record = Vec::new();
        completion.encode(id, &mut record);
        assert!(pool.complete(&record).unwrap());
    }

    fn finish_initial_listing(sched: &mut Scheduler, pool: &mut QueuePair) {
        sched.step();
        for (id, req) in drain_requests(pool) {
            if matches!(req, PoolRequest::List) {
                push_completion(pool, id, Completion::Listing { keys: Vec::new() });
            }
        }
        sched.step();
        let _ = drain_requests(pool);
    }

    fn gen_request(id: u64, prompt: Vec<u32>) -> Request {
        Request::Generation(Box::new(GenerationRequest {
            request_id: ProtoRequestId(id),
            trace: 0,
            prompt_token_ids: prompt,
            multimodal_inputs: MultimodalInputs::default(),
            sampling: SamplingParams::default(),
            max_und_tokens: 8,
            priority: 0,
            cache: CachePolicy::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }))
    }

    /// Runs a 24-token prompt through its initial prefill step so block 0 (`16` tokens) is
    /// committed into the cache while the request remains running and holding that block.
    fn run_and_commit_prefix(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        submitted: &Arc<Mutex<Vec<ScheduleOutput>>>,
        stamped: &Arc<Mutex<Vec<PoolRequest>>>,
        req_id: u64,
        prompt: Vec<u32>,
    ) -> Key {
        sched.apply(Message::AddRequest(
            gen_request(req_id, prompt),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        // Answer `Request::Attach` and `Request::Grow` (which `Pair` may emit in the same step
        // or consecutive steps) until the scheduler submits the prefill batch.
        let mut seen = Vec::new();
        let batch = loop {
            sched.step();
            if let Some(batch) = submitted.lock().unwrap().pop() {
                break batch;
            }
            let reqs = drain_requests(pool);
            let mut progressed = false;
            for (id, req) in reqs {
                seen.push(req.clone());
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(pool, id, Completion::Attached { slot: 0 });
                        progressed = true;
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (owner, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                                .iter()
                                .flat_map(|&(class, through)| {
                                    (0..through).map(move |at| {
                                        (
                                            class,
                                            at,
                                            vec![Page {
                                                arena: 0,
                                                offset: u64::from(at) * PAGE,
                                                bytes: PAGE,
                                            }],
                                        )
                                    })
                                })
                                .collect();
                            push_completion(
                                pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks,
                                },
                            );
                        }
                        progressed = true;
                    }
                    _ => {}
                }
            }
            assert!(
                progressed,
                "prefill batch submitted; saw pool requests {seen:?}"
            );
        };
        sched.apply(Message::Output(
            batch,
            Ok(BatchOutput {
                calls: vec![CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![99],
                    committed: 24,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                }],
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();
        flush_stamped(sched, stamped);

        // Answer any follow-up decode `Grow` launched in the same step so no `Grow` stays
        // unanswered in `Pair::outstanding` blocking later `Release`/`Detach`.
        let mut commit_id = None;
        let mut key = None;
        for (id, req) in drain_requests(pool) {
            match req {
                PoolRequest::Commit { key: k, .. } => {
                    commit_id = Some(id);
                    key = Some(k);
                }
                PoolRequest::Grow { items, .. } => {
                    for (owner, reaches) in items {
                        let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                        push_completion(
                            pool,
                            id,
                            Completion::Place {
                                owner,
                                through,
                                blocks: Vec::new(),
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        let commit_id = commit_id.expect("prefill crossing block boundary submits Request::Commit");
        let key = key.expect("prefill crossing block boundary submits Request::Commit");
        push_completion(pool, commit_id, Completion::Committed);
        sched.step();
        for (id, req) in drain_requests(pool) {
            if let PoolRequest::Grow { items, .. } = req {
                for (owner, reaches) in items {
                    let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                    push_completion(
                        pool,
                        id,
                        Completion::Place {
                            owner,
                            through,
                            blocks: Vec::new(),
                        },
                    );
                }
            }
        }
        sched.step();
        let _ = drain_requests(pool);
        key
    }

    fn finish_request(
        sched: &mut Scheduler,
        pool: &mut QueuePair,
        submitted: &Arc<Mutex<Vec<ScheduleOutput>>>,
        stamped: &Arc<Mutex<Vec<PoolRequest>>>,
        req_id: u64,
    ) -> bool {
        sched.apply(Message::Cancel(ProtoRequestId(req_id), FinishReason::Stop));
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            let calls = (0..batch.requests.len())
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![100],
                    committed: 25,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        sched.step();
        flush_stamped(sched, stamped);
        let mut saw_release_or_detach = false;
        let drained = drain_requests(pool);
        for (id, req) in &drained {
            if matches!(
                req,
                PoolRequest::Release { .. } | PoolRequest::Detach { .. }
            ) {
                saw_release_or_detach = true;
                push_completion(pool, *id, Completion::Done);
            }
        }
        if !saw_release_or_detach {
            panic!(
                "finish_request({req_id}) saw no Release/Detach; drained={drained:?}, \
                 stamped={:?}, submitted_left={}, stopped={}, view={:?}, bounds_len={}",
                stamped.lock().unwrap(),
                submitted.lock().unwrap().len(),
                sched.control.is_stopped(),
                sched.serving.view(proto::request::RequestId(req_id)),
                sched.arenas.bounds.len(),
            );
        }
        sched.step();
        saw_release_or_detach
    }

    /// The host copies a reclaim tail needs are those of the published blocks in it that no
    /// request holds and the host lacks: a block a running request holds stays with it and asks
    /// for none until the request ends, and a block outside the tail asks for none.
    #[test]
    fn tail_demand_counts_the_unheld_blocks_in_the_tail_and_no_other() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        // Request 1 runs on after its prompt's first block was published: it holds the block.
        let prompt: Vec<u32> = (1..=24).collect();
        let held = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);
        let id = sched
            .blocks
            .catalogue
            .id_of(&held)
            .expect("the block is published");
        let class = sched
            .blocks
            .catalogue
            .class_of(id)
            .expect("the block has a class");
        let tail = |keys: &[Key]| -> Arc<[storage::protocol::CachedBlock]> {
            keys.iter()
                .map(|&key| storage::protocol::CachedBlock {
                    group: GroupId(0),
                    class,
                    key,
                    hosted: false,
                    offset: 0,
                })
                .collect()
        };
        let demand = |sched: &mut Scheduler, keys: &[Key]| -> u32 {
            let (reply, replied) = crossbeam_channel::bounded(1);
            sched.apply(Message::TailDemand(tail(keys), false, reply));
            replied
                .try_recv()
                .expect("TailDemand is answered at once")
                .iter()
                .sum()
        };

        assert_eq!(
            demand(&mut sched, &[held]),
            0,
            "a block a running request holds stays with it"
        );
        assert!(finish_request(
            &mut sched, &mut pool, &submitted, &stamped, 1
        ));
        assert_eq!(
            demand(&mut sched, &[held]),
            1,
            "the block no request holds any more needs a copy"
        );
        assert_eq!(
            demand(&mut sched, &[Key([0xA7; 32])]),
            0,
            "a tail without the block needs no copy of it"
        );
    }

    /// The stores a yielding reclaim bound issues for its holders' blocks are exactly the host
    /// copies `TailDemand` counted for the tail, class by class, and each takes its units from
    /// the reservation the engine made for that class: the yield never needs a unit the
    /// reservation does not hold.
    #[test]
    fn a_yield_stores_exactly_the_host_copies_tail_demand_counted() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        // Request 1 runs on after its prompt's first block was published: it holds the block.
        let prompt: Vec<u32> = (1..=24).collect();
        let held = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);
        let id = sched
            .blocks
            .catalogue
            .id_of(&held)
            .expect("the block is published");
        let class = sched
            .blocks
            .catalogue
            .class_of(id)
            .expect("the block has a class");
        let (attached, attach) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![class], None, attached));
        assert_eq!(attach.try_recv(), Ok(()));
        let tail: Arc<[storage::protocol::CachedBlock]> = [storage::protocol::CachedBlock {
            group: GroupId(0),
            class,
            key: held,
            offset: 0,
            hosted: false,
        }]
        .into();

        let (reply, replied) = crossbeam_channel::bounded(1);
        sched.apply(Message::TailDemand(Arc::clone(&tail), true, reply));
        let demand = replied.try_recv().expect("TailDemand is answered at once");

        // The engine reserves each class's demand under reservation `100 + class`.
        let reservations = Reservations::new(
            (0u8..)
                .zip(&demand)
                .filter(|&(_, &units)| units > 0)
                .map(|(class, &units)| (class, 100 + u64::from(class), units))
                .collect(),
        );
        let (bound_tx, _bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            Some(Instant::now() + Duration::from_secs(30)),
            BoundMode::Reclaim {
                tail: tail.iter().map(|cached| cached.key).collect(),
                yields: true,
                await_lends: false,
                reservations,
            },
            bound_tx,
        ));
        sched.step();

        let mut stored = vec![0u32; demand.len()];
        for (_, request) in drain_requests(&mut pool) {
            if let PoolRequest::Store {
                keys, reservation, ..
            } = request
            {
                let reservation = reservation.expect("a yield's store names its reservation");
                let class = usize::try_from(reservation - 100).unwrap();
                assert!(
                    class < stored.len(),
                    "a store of a class TailDemand counted none of"
                );
                stored[class] += u32::try_from(keys.len()).unwrap();
            }
        }
        assert_eq!(
            stored, demand,
            "the yield stores exactly what TailDemand counted"
        );
        assert_eq!(
            demand.iter().sum::<u32>(),
            1,
            "the held block needs its one host copy"
        );
    }

    /// A yield whose reservation has fewer units left than its holders' host copies need gives
    /// none of its requests way and stores nothing: the bound ends `Short`, stating the units
    /// each short class needs in all, so the engine can reserve that much and bound the region
    /// again.
    #[test]
    fn a_yield_short_of_reserved_units_preempts_nothing_and_states_its_needs() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let prompt: Vec<u32> = (1..=24).collect();
        let held = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);
        let id = sched
            .blocks
            .catalogue
            .id_of(&held)
            .expect("the block is published");
        let class = sched
            .blocks
            .catalogue
            .class_of(id)
            .expect("the block has a class");
        let (attached, attach) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![class], None, attached));
        assert_eq!(attach.try_recv(), Ok(()));

        // The class's reservation granted no unit, and the held block needs one.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            Some(Instant::now() + Duration::from_secs(30)),
            BoundMode::Reclaim {
                tail: [held].into(),
                yields: true,
                await_lends: false,
                reservations: Reservations::new(vec![(class, 100, 0)]),
            },
            bound_tx,
        ));
        sched.step();

        assert_eq!(
            bound_rx.try_recv(),
            Ok(Bounded::Short {
                needs: vec![(class, 1)]
            })
        );
        assert!(!sched.has_yielding(), "no request gives way");
        assert!(
            drain_requests(&mut pool)
                .iter()
                .all(|(_, request)| !matches!(request, PoolRequest::Store { .. })),
            "a short yield stores nothing"
        );
    }

    #[test]
    fn non_yielding_bound_keeps_prefix_cache_reads_while_yielding_bound_skips_them() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let prompt: Vec<u32> = (1..=24).collect();
        let key = run_and_commit_prefix(
            &mut sched,
            &mut pool,
            &submitted,
            &stamped,
            1,
            prompt.clone(),
        );

        // End request 1 so the cached prefix block stays resident in the cache for later arrivals.
        assert!(finish_request(
            &mut sched, &mut pool, &submitted, &stamped, 1
        ));
        let _ = drain_requests(&mut pool);

        // Start a non-yielding switch-reclaim bound (`yields = false`) on arena 0 (`2 -> 1` unit).
        let (reply_tx, _reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            1,
            Some(Instant::now() + Duration::from_secs(30)),
            crate::scheduler::BoundMode::Wait,
            reply_tx,
        ));
        sched.step();
        let _ = drain_requests(&mut pool);

        // Request 2 with the same prefix MUST pin the cached block while the non-yielding bound
        // is active.
        sched.apply(Message::AddRequest(
            gen_request(2, prompt.clone()),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();
        let reqs = drain_requests(&mut pool);
        let pinned_key = reqs.iter().find_map(|(_, req)| match req {
            PoolRequest::Pin { keys, .. } => keys.first().copied(),
            _ => None,
        });
        assert_eq!(
            pinned_key,
            Some(key),
            "arrival during non-yielding bound must read and pin cached prefix block: {reqs:?}"
        );

        // Now install a yielding bound (`yields = true`, generation update room): arrivals MUST
        // skip reading the prefix cache.
        let (reply_tx2, _reply_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            1,
            Some(Instant::now() + Duration::from_secs(30)),
            crate::scheduler::BoundMode::Yield,
            reply_tx2,
        ));
        sched.step();
        let _ = drain_requests(&mut pool);

        sched.apply(Message::AddRequest(
            gen_request(3, prompt),
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        sched.step();
        let reqs3 = drain_requests(&mut pool);
        assert!(
            !reqs3
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::Pin { .. })),
            "arrival during yielding bound must not pin cached prefix blocks: {reqs3:?}"
        );
    }

    #[test]
    fn non_yielding_bound_offloads_newly_unheld_blocks_before_resize_and_handles_store_shortage() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        // Attach temporary switch host tier on class 0.
        let (host_tx, host_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![0], None, host_tx));
        sched.step();
        assert_eq!(host_rx.try_recv(), Ok(()));

        // Request 1 commits block 0 and keeps holding it (`holder_count == 1`).
        let prompt: Vec<u32> = (10..34).collect();
        let key = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);

        // Start a non-yielding bound (`2 -> 1` unit) while Request 1 holds `key`.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            1,
            Some(Instant::now() + Duration::from_secs(30)),
            crate::scheduler::BoundMode::Wait,
            bound_tx,
        ));
        // Answer the initial `Lease`, short `Resize` (still `2 * PAGE` because Request 1 pins it),
        // and the post-resize `relist_shrunk()` `List` so no `List` stays outstanding blocking
        // `Pair::post`.
        for _ in 0..3 {
            sched.step();
            let batch = drain_requests(&mut pool);
            if batch.is_empty() {
                break;
            }
            for (id, req) in batch {
                match req {
                    PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                    PoolRequest::SetTarget { arena: 0, .. } => {
                        push_completion(&mut pool, id, Completion::Resized { bytes: 2 * PAGE });
                    }
                    PoolRequest::List => {
                        push_completion(
                            &mut pool,
                            id,
                            Completion::Listing {
                                keys: vec![(key, 0, 16, 0, 1, 0)],
                            },
                        );
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (owner, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            push_completion(
                                &mut pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks: Vec::new(),
                                },
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        // Cancel Request 1 (completing any in-flight decode batch so the request finishes and
        // drops `key`'s `holder_count` from `1 -> 0` mid-bound).
        assert!(
            finish_request(&mut sched, &mut pool, &submitted, &stamped, 1),
            "cancelling Request 1 must emit Release/Detach"
        );

        // Scheduler MUST submit `Request::Store` for `key` BEFORE submitting `Request::SetTarget`.
        let after_unhold = drain_requests(&mut pool);
        let store_id = after_unhold
            .iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                } if keys.contains(&key) => Some(*id),
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!(
                    "newly unheld bound block must be stored to host before Resize; \
                     after_unhold={after_unhold:?}"
                )
            });
        assert!(
            !after_unhold
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::SetTarget { .. })),
            "Request::SetTarget must wait until pre-resize host Store completes: {after_unhold:?}"
        );

        // Simulate host-tier `Shortage` on `Store`: bound MUST still proceed to `Request::SetTarget`
        // and settle `Bounded::Reached(1)` without deadlocking.
        push_completion(
            &mut pool,
            store_id,
            Completion::Shortage {
                owner: None,
                rollback_pages: Vec::new(),
            },
        );
        sched.step();
        let after_shortage = drain_requests(&mut pool);
        let resize_id = after_shortage
            .iter()
            .find_map(|(id, req)| match req {
                PoolRequest::SetTarget {
                    arena: 0,
                    bytes: PAGE,
                } => Some(*id),
                _ => None,
            })
            .expect("Resize must proceed immediately after pre-resize Store fails with Shortage");
        push_completion(&mut pool, resize_id, Completion::Resized { bytes: PAGE });
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));
    }

    /// Under a non-yielding bound whose arena reach lies in a top unit containing multiple pages,
    /// freeing an individual page inside that same top unit (`reach_units` unchanged) must NOT
    /// re-submit redundant `Request::SetTarget` (and `relist_shrunk` `Request::List`) calls; once the
    /// last page in that top unit frees and `reach_units` drops, `Request::SetTarget` fires at once.
    #[test]
    fn non_yielding_bound_skips_intra_segment_freed_resizes_until_reach_unit_drops() {
        let part = 2 * PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler_with(part, 4, 4);
        finish_initial_listing(&mut sched, &mut pool);

        // Seed 2 pages inside unit 3 (`[6*PAGE, 8*PAGE)`) so `reach_units == 4`.
        let page_a = Page {
            arena: 0,
            offset: 6 * PAGE,
            bytes: PAGE,
        };
        let page_b = Page {
            arena: 0,
            offset: 7 * PAGE,
            bytes: PAGE,
        };
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(0),
                demands: Vec::new(),
                held: Some(vec![page_a, page_b]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Start a non-yielding bound (`4 -> 1` unit): answer initial `Lease`, short `Resize`, and
        // `relist_shrunk` `List`.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            1,
            Some(Instant::now() + Duration::from_secs(30)),
            crate::scheduler::BoundMode::Wait,
            bound_tx,
        ));
        for _ in 0..3 {
            sched.step();
            let batch = drain_requests(&mut pool);
            if batch.is_empty() {
                break;
            }
            for (id, req) in batch {
                match req {
                    PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                    PoolRequest::SetTarget { arena: 0, .. } => {
                        push_completion(&mut pool, id, Completion::Resized { bytes: 4 * part });
                    }
                    PoolRequest::List => {
                        push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                    }
                    _ => {}
                }
            }
        }

        // (1) Freeing `page_a` leaves `page_b` at `7*PAGE..8*PAGE` (`reach_units` still `4`):
        //     must NOT emit redundant `Request::SetTarget` or `Request::List`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Freed {
                pages: vec![page_a],
            },
        );
        sched.step();
        let intra_reqs = drain_requests(&mut pool);
        assert!(
            !intra_reqs
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::SetTarget { .. } | PoolRequest::List)),
            "intra-segment Freed must not spam Resize/List while reach_units is unchanged: {intra_reqs:?}"
        );

        // (2) Freeing `page_b` drops `reach_units` (`4 -> 0 <= 1`): `Request::SetTarget(0, part)`
        //     must fire immediately and settle `Bounded::Reached(1)`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Freed {
                pages: vec![page_b],
            },
        );
        sched.step();
        let after_unit_drop = drain_requests(&mut pool);
        let resize_id = after_unit_drop
            .iter()
            .find_map(|(id, req)| {
                matches!(
                    req,
                    PoolRequest::SetTarget {
                        arena: 0,
                        bytes
                    } if *bytes == part
                )
                .then_some(*id)
            })
            .expect("Resize must fire immediately once reach_units drops");
        push_completion(&mut pool, resize_id, Completion::Resized { bytes: part });
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));
    }

    #[test]
    fn coalesced_freed_burst_emits_single_resize_under_active_bound() {
        let part = 2 * PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler_with(part, 4, 4);
        finish_initial_listing(&mut sched, &mut pool);

        // Seed 6 pages spanning units 1..4 (`[2*PAGE..8*PAGE)`).
        let tail_pages: Vec<Page> = (2..8u64)
            .map(|i| Page {
                arena: 0,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(0),
                demands: Vec::new(),
                held: Some(tail_pages.clone()),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            1,
            Some(Instant::now() + Duration::from_secs(30)),
            crate::scheduler::BoundMode::Wait,
            bound_tx,
        ));
        for _ in 0..3 {
            sched.step();
            let batch = drain_requests(&mut pool);
            if batch.is_empty() {
                break;
            }
            for (id, req) in batch {
                match req {
                    PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                    PoolRequest::SetTarget { arena: 0, .. } => {
                        push_completion(&mut pool, id, Completion::Resized { bytes: 4 * part });
                    }
                    PoolRequest::List => {
                        push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                    }
                    _ => {}
                }
            }
        }

        // Push 6 separate `Completion::Freed` records (one per page) before a single `step()`:
        // coalescing must collapse them into ONE `Request::SetTarget(0, part)`.
        for &page in &tail_pages {
            push_completion(
                &mut pool,
                PoolRequestId(0),
                Completion::Freed { pages: vec![page] },
            );
        }
        sched.step();
        let resizes: Vec<(PoolRequestId, u64)> = drain_requests(&mut pool)
            .into_iter()
            .filter_map(|(id, req)| match req {
                PoolRequest::SetTarget { arena: 0, bytes } => Some((id, bytes)),
                _ => None,
            })
            .collect();
        assert_eq!(
            resizes.len(),
            1,
            "burst of 6 Freed completions must coalesce into a single Resize: {resizes:?}"
        );
        assert_eq!(resizes[0].1, part);
        push_completion(&mut pool, resizes[0].0, Completion::Resized { bytes: part });
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));
    }

    /// Regression for `Bound`-owned yielding marks: when a yielding bound marks a running request
    /// to yield and then expires or ends before the request is preempted, the yielding mark must
    /// disappear automatically with the bound so `preempt_yielding()` never preempts it later.
    #[test]
    fn bound_yielding_clears_automatically_on_bound_expiry_and_end() {
        let part = 2 * PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler_with(part, 4, 4);
        let clock = crate::scheduler::Clock::driven();
        sched.set_clock(clock.clone());
        finish_initial_listing(&mut sched, &mut pool);

        let req_id = ProtoRequestId(42);
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.arenas.bounds.push(super::Bound {
            arena: 0,
            bytes: part,
            deadline: Some(clock.now() + Duration::from_secs(5)),
            reply: Some(bound_tx),
            freed: false,
            last_resize_reach_units: None,
            mapping: std::collections::BTreeSet::new(),
            mode: crate::scheduler::BoundMode::Yield,
            track_unheld: false,
            started_block_id: 0,
            dirty_unheld: Vec::new(),
            offloading: std::collections::HashSet::new(),
            keeping: None,
            yielding: std::collections::BTreeSet::from([req_id]),
            yielded_owners: std::collections::BTreeSet::new(),
            deferred_until: std::collections::BTreeMap::new(),
            compact_retiring_until: std::collections::BTreeMap::new(),
            pre_bound_publish_before: 0,
            compact: None,
            moving: MovingSet::default(),
            move_readers: std::collections::HashSet::new(),
            move_clones: std::collections::HashSet::new(),
            awaited_lends: false,
            waiting_lends: std::collections::BTreeSet::new(),
            lend_returned: false,
        });
        assert!(sched.is_yielding(req_id));
        assert!(sched.has_yielding());
        assert!(!sched.control.is_yielding(req_id));

        // Expiring the bound drops its yielding marks automatically.
        clock.advance(Duration::from_secs(10));
        sched.expire_bounds();
        assert!(matches!(bound_rx.try_recv(), Ok(Bounded::Held { .. })));
        assert!(!sched.is_yielding(req_id));
        assert!(!sched.has_yielding());

        // Ending a bound early also clears its yielding marks automatically.
        let (end_tx, end_rx) = crossbeam_channel::bounded(1);
        sched.arenas.bounds.push(super::Bound {
            arena: 0,
            bytes: part,
            deadline: None,
            reply: Some(end_tx),
            freed: false,
            last_resize_reach_units: None,
            mapping: std::collections::BTreeSet::new(),
            mode: crate::scheduler::BoundMode::Yield,
            track_unheld: false,
            started_block_id: 0,
            dirty_unheld: Vec::new(),
            offloading: std::collections::HashSet::new(),
            keeping: None,
            yielding: std::collections::BTreeSet::from([req_id]),
            yielded_owners: std::collections::BTreeSet::new(),
            deferred_until: std::collections::BTreeMap::new(),
            compact_retiring_until: std::collections::BTreeMap::new(),
            pre_bound_publish_before: 0,
            compact: None,
            moving: MovingSet::default(),
            move_readers: std::collections::HashSet::new(),
            move_clones: std::collections::HashSet::new(),
            awaited_lends: false,
            waiting_lends: std::collections::BTreeSet::new(),
            lend_returned: false,
        });
        assert!(sched.is_yielding(req_id));
        sched.end_bounds(Some(0));
        assert!(matches!(end_rx.try_recv(), Ok(Bounded::Ended(_))));
        assert!(!sched.is_yielding(req_id));
    }

    #[test]
    fn bound_waits_for_in_flight_resize_even_when_current_holds_are_within_bound() {
        let mut pool = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
        let engine = QueuePair::open(pool.duplicate().expect("QueuePair::duplicate"), true)
            .expect("QueuePair::open");
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).expect("drain init") {}

        let part = 2 * PAGE;
        let group_id = GroupId(0);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: part,
                    part_bytes: part,
                    reserved: 0,
                    units: 2,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 2), (1, 4)],
            segments: vec![Segments::default(), Segments::default()],
            limits: vec![4, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };
        let mut cap = capacity();
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![(ContextDecl::append(), 16)];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            1,
            BTreeMap::new(),
        )
        .remove(0);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(TestExecutor::default()),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("scheduler builds on CPU");
        finish_initial_listing(&mut sched, &mut pool);

        // Start a grow resize from 2 -> 4 units and leave it unanswered at the pool.
        let (grow_tx, grow_rx) = crossbeam_channel::bounded(1);
        sched.resize(0, 4, grow_tx);
        sched.step();
        let grow_req = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::SetTarget { arena: 0, bytes } => Some((id, bytes)),
                _ => None,
            })
            .expect("grow resize submitted");
        assert_eq!(grow_req.1, 4 * part);
        assert!(sched.resizing(0));
        assert_eq!(sched.allocator.bytes(0), 2 * part);

        // A bound to 2 units must NOT short-circuit while the 2 -> 4 grow is in flight.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.bound(0, 2, None, crate::scheduler::BoundMode::Wait, bound_tx);
        sched.step();
        assert!(
            bound_rx.try_recv().is_err(),
            "bound must wait while an arena resize is still in flight"
        );
        // Drain any Lease request queued by `bound`; no shrink SetTarget may be sent until the
        // grow settles.
        let while_growing: Vec<_> = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { arena: 0, .. }))
            .collect();
        assert!(while_growing.is_empty(), "must not overlap two resizes");

        // The in-flight grow completes at 4 units; the pending bound must immediately submit a
        // shrink SetTarget back to 2 units rather than answering prematurely.
        push_completion(
            &mut pool,
            grow_req.0,
            Completion::Resized { bytes: 4 * part },
        );
        sched.step();
        assert_eq!(grow_rx.try_recv(), Ok(4));
        assert!(bound_rx.try_recv().is_err());

        let shrink_req = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::SetTarget { arena: 0, bytes } => Some((id, bytes)),
                _ => None,
            })
            .expect("bound submits shrink resize once grow settles");
        assert_eq!(shrink_req.1, 2 * part);

        push_completion(
            &mut pool,
            shrink_req.0,
            Completion::Resized { bytes: 2 * part },
        );
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(2)));
        assert_eq!(sched.allocator.bytes(0), 2 * part);
    }

    /// A `BoundMode::Compact` bound with no deadline answers `Bounded::Held` immediately on the
    /// exact event that its `migrate(&[])` probe returns zero moves and no below-bound room can be
    /// freed — never waiting for a timeout or stalling the caller.
    #[test]
    fn compact_bound_answers_held_immediately_when_tail_cannot_compact() {
        let mut pool = QueuePair::create(1 << 20, 1).expect("QueuePair::create");
        let engine = QueuePair::open(pool.duplicate().expect("QueuePair::duplicate"), true)
            .expect("QueuePair::open");
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).expect("drain init") {}

        let part = 2 * PAGE;
        let group_id = GroupId(0);
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-0".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: part,
                    part_bytes: part,
                    reserved: 0,
                    units: 2,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-0-ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: part,
                    part_bytes: part,
                    reserved: 0,
                    units: 2,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 16,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, 2), (1, 2), (2, 16)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![4, 4, 16],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };
        let mut cap = capacity();
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![(ContextDecl::append(), 16)];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            1,
            BTreeMap::new(),
        )
        .remove(0);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let clock = crate::scheduler::Clock::driven();
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(TestExecutor::default()),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("scheduler builds on CPU");
        sched.set_clock(clock);
        finish_initial_listing(&mut sched, &mut pool);

        // Fill all 4 pages of `kv-0-ro` (arena 1, 2 units * 2 pages) as held pages so `ro` holds
        // 2 units with zero unheld room below `bound = 1`.
        let held_pages: Vec<storage::runtime::Page> = (0u64..4)
            .map(|i| storage::runtime::Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        assert_eq!(sched.allocator.usage(1), (2 * part, 2 * part));

        // Issue `BoundMode::Compact` to 1 unit with `deadline = None`.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            1,
            None,
            crate::scheduler::BoundMode::Compact,
            bound_tx,
        ));
        sched.step();

        // Answer `Lease` + `SetTarget(1 * part)` with `Resized { bytes: 2 * part }` (tail pinned).
        let mut saw_set_target = false;
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    saw_set_target = true;
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                PoolRequest::List => {
                    push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
                }
                _ => {}
            }
        }
        assert!(saw_set_target, "Compact bound must attempt SetTarget first");
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            if matches!(req, PoolRequest::List) {
                push_completion(&mut pool, id, Completion::Listing { keys: Vec::new() });
            }
        }
        sched.step();
        assert!(
            bound_rx.try_recv().is_err(),
            "Compact bound must wait for migrate(&[]) probe before answering Held"
        );

        // Answer the empty `migrate(&[])` upcall on arena 1: zero moves exist, so the next step
        // must settle the bound as `Bounded::Held` immediately with zero clock advance.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        match bound_rx.try_recv() {
            Ok(Bounded::Held { reach, .. }) => assert_eq!(reach, 2),
            other => panic!("expected Bounded::Held {{ reach: 2 }}, got {other:?}"),
        }
    }

    /// Published blocks in a dual-arena read-only half carry no `OwnerLedger` owner, so
    /// `owners_past` is 0 even while running requests hold them. A non-yielding Pass-1
    /// `BoundMode::Reclaim` carrying the resolved `tail` keys must still report `Bounded::Held`
    /// with the exact count of running holders (so Stage 2 runs instead of falsely reporting
    /// `Exhausted`), and a yielding Pass-2 `BoundMode::Reclaim` must store the tail block, wait
    /// until preemption releases it before sending `SetTarget`, and reach the bound.
    #[test]
    fn unowned_ro_reclaim_reports_running_holders_in_pass1_and_yields_in_pass2() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        // Request 1 commits a shared prefix block and keeps running while holding it.
        let prompt: Vec<u32> = (1..=24).collect();
        let held = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);
        let id = sched
            .blocks
            .catalogue
            .id_of(&held)
            .expect("the block is published");
        let class = sched
            .blocks
            .catalogue
            .class_of(id)
            .expect("the block has a class");
        let (attached, attach) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![class], None, attached));
        assert_eq!(attach.try_recv(), Ok(()));

        // Simulate `kv_ro` after removing `OwnerLedger` attribution on published copies: free
        // all owner-tracked pages in arena 0 while keeping an unowned page past `bound = 0` so
        // `owners_past` is 0 while request 1 still maps `held` in `entry.binding.shared`.
        let arena_bytes = sched.allocator.bytes(0);
        let owned_pages: Vec<Page> = (0..(arena_bytes / PAGE))
            .map(|i| Page {
                arena: 0,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Freed { pages: owned_pages },
        );
        sched.step();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(0),
                demands: Vec::new(),
                held: Some(vec![Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                }]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        let running = sched.running_owners();
        assert!(
            sched.allocator.owners_past(0, 0, running.keys()).is_empty(),
            "test setup: published ro block has no OwnerLedger owner"
        );

        // Pass 1 (`yields: false`, `tail: [held]`): pool answers `SetTarget` short of `0`
        // because request 1 still pins `held` in `kv_ro`. Scheduler must report `requests: 1`.
        let (p1_tx, p1_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [held].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            p1_tx,
        ));
        sched.step();
        let mut saw_p1_resize = false;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, req_id, Completion::Done),
                PoolRequest::SetTarget { arena: 0, bytes: 0 } => {
                    saw_p1_resize = true;
                    push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
                }
                PoolRequest::List => {
                    push_completion(
                        &mut pool,
                        req_id,
                        Completion::Listing {
                            keys: vec![(held, class, 16, 0, 1, 0)],
                        },
                    );
                }
                _ => {}
            }
        }
        assert!(
            saw_p1_resize,
            "Pass 1 must attempt SetTarget on unowned ro tail"
        );
        sched.step();
        match p1_rx.try_recv() {
            Ok(Bounded::Held { requests, .. }) => assert_eq!(
                requests, 1,
                "Pass 1 must report the running holder of the unowned ro tail key"
            ),
            other => panic!("expected Bounded::Held {{ requests: 1 }}, got {other:?}"),
        }

        // Pass 2 (`yields: true`, `tail: [held]`): must store `held` to host, wait without
        // sending `SetTarget` while storing/preempting, preempt request 1, and only then submit
        // `SetTarget` (fenced behind `Release`) and answer `Bounded::Reached`.
        let (p2_tx, p2_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [held].into(),
                yields: true,
                await_lends: false,
                reservations: Reservations::new(vec![(class, 200, 1)]),
            },
            p2_tx,
        ));
        sched.step();
        let mut store_id = None;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, req_id, Completion::Done),
                PoolRequest::Store { keys, .. } if keys == vec![held] => store_id = Some(req_id),
                PoolRequest::SetTarget { .. } => {
                    panic!("Pass 2 must not send SetTarget while storing/yielding tail holders")
                }
                _ => {}
            }
        }
        let store_id = store_id.expect("Pass 2 must store the unowned ro tail block");
        push_completion(&mut pool, store_id, Completion::Stored { keys: vec![held] });
        sched.step();

        // Finish any in-flight decode batch so request 1 becomes preemptible and gives way.
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            let calls = (0..batch.requests.len())
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![100],
                    committed: 25,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        sched.step();

        // Request 1 was preempted and its `Release` was sent to `stamp`: feed the stamped
        // requests back, complete `Release`, and confirm `SetTarget` follows and reaches `0`.
        let to_stamp: Vec<PoolRequest> = std::mem::take(&mut *stamped.lock().unwrap());
        assert!(
            to_stamp.iter().any(|req| matches!(
                req,
                PoolRequest::Release { .. } | PoolRequest::Detach { .. }
            )),
            "Pass 2 must preempt and release the running holder of the ro tail key"
        );
        sched.apply(Message::Submit(to_stamp));
        sched.step();

        // Complete the holder's `Release`/`Detach` first: `SetTarget` must only follow after
        // `handle_release_done()` runs (never before the holder release completes).
        let mut saw_release = false;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Release { .. } | PoolRequest::Detach { .. } => {
                    saw_release = true;
                    push_completion(&mut pool, req_id, Completion::Done);
                }
                PoolRequest::SetTarget { .. } => {
                    panic!("Pass 2 must not submit SetTarget before holder Release completes")
                }
                _ => {}
            }
        }
        assert!(saw_release, "Pass 2 must submit holder Release to the pool");
        sched.step();

        let mut saw_p2_resize = false;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::SetTarget { arena: 0, bytes: 0 } => {
                    saw_p2_resize = true;
                    push_completion(&mut pool, req_id, Completion::Resized { bytes: 0 });
                }
                PoolRequest::List => {
                    push_completion(&mut pool, req_id, Completion::Listing { keys: Vec::new() });
                }
                _ => {}
            }
        }
        assert!(
            saw_p2_resize,
            "Pass 2 must submit SetTarget after holder release completes"
        );
        sched.step();
        assert_eq!(p2_rx.try_recv(), Ok(Bounded::Reached(0)));
    }

    /// Regression for the two-host `E03_tp8_to_dp8` 20s livelock: neither Pass 1 (`yields: false`)
    /// nor Pass 2 (`yields: true`) may wait on engine-wide quiescence (`tier.storing`, unrelated
    /// pending `Release`s, or unrelated `Release` completions arriving while `SetTarget` is in
    /// flight). Both must submit a single `SetTarget` and settle `Bounded::Held` immediately on a
    /// short `Resized` with zero retry spin.
    #[test]
    fn reclaim_bounds_settle_immediately_despite_unrelated_stores_and_releases() {
        let (mut sched, mut pool, submitted, stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        // First commit an unrelated cached block (`unrelated_key`) and let request 2 leave so
        // `unrelated_key` stays in the catalogue as a live unheld block we can place into
        // `tier.storing` via `Input::Store` without affecting `held`.
        let prompt2: Vec<u32> = (101..=124).collect();
        let unrelated_key =
            run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 2, prompt2);
        let unrelated_id = sched
            .blocks
            .catalogue
            .id_of(&unrelated_key)
            .expect("unrelated block is published");
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: vec![CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: vec![100],
                        committed: 25,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }],
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        sched.apply(Message::Cancel(
            ProtoRequestId(2),
            proto::request::FinishReason::Cancelled,
        ));
        sched.step();
        flush_stamped(&mut sched, &stamped);
        for (req_id, req) in drain_requests(&mut pool) {
            if matches!(
                req,
                PoolRequest::Release { .. } | PoolRequest::Detach { .. }
            ) {
                push_completion(&mut pool, req_id, Completion::Done);
            }
        }
        sched.step();

        let prompt: Vec<u32> = (1..=24).collect();
        let held = run_and_commit_prefix(&mut sched, &mut pool, &submitted, &stamped, 1, prompt);
        let id = sched
            .blocks
            .catalogue
            .id_of(&held)
            .expect("the block is published");
        let class = sched
            .blocks
            .catalogue
            .class_of(id)
            .expect("the block has a class");
        // Attach host tier AFTER `held` committed, then start a genuine background host store of
        // `unrelated_key` and leave it unanswered across both Pass 1 and Pass 2.
        let (attached, attach) = crossbeam_channel::bounded(1);
        sched.apply(Message::AttachHost(vec![class], None, attached));
        assert_eq!(attach.try_recv(), Ok(()));

        sched.tier.offered.insert(unrelated_key);
        sched.take(hlse_core::serving::Input::Store {
            block: unrelated_id,
        });
        sched.perform();
        sched.flush_stores();
        assert!(
            sched.tier.storing.contains_key(&unrelated_key),
            "test setup: unrelated host store must be in flight in tier.storing"
        );

        // Simulate an unowned `kv_ro` tail page past `bound = 0` while request 1 still maps `held`.
        let arena_bytes = sched.allocator.bytes(0);
        let owned_pages: Vec<Page> = (0..(arena_bytes / PAGE))
            .map(|i| Page {
                arena: 0,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Freed { pages: owned_pages },
        );
        sched.step();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(0),
                demands: Vec::new(),
                held: Some(vec![Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                }]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Keep an unrelated pending `Release` for `OwnerId(998)` continuously in flight across
        // both Pass 1 and Pass 2, and complete unrelated `Release` for `OwnerId(999)` while
        // Pass 1's `SetTarget` is in flight.
        sched.pair.submit(PoolRequest::Release {
            owner: storage::runtime::OwnerId(998),
            class,
            at: 0,
            count: 1,
            after: Vec::new(),
        });
        sched.pair.submit(PoolRequest::Release {
            owner: storage::runtime::OwnerId(999),
            class,
            at: 0,
            count: 1,
            after: Vec::new(),
        });
        sched.step();
        let mut inflight_unrelated_release = None;
        for (req_id, req) in drain_requests(&mut pool) {
            if matches!(
                req,
                PoolRequest::Release {
                    owner: storage::runtime::OwnerId(999),
                    ..
                }
            ) {
                inflight_unrelated_release = Some(req_id);
            }
        }
        let inflight_unrelated_release =
            inflight_unrelated_release.expect("unrelated release 999 submitted");

        // Pass 1 (`yields: false`): must submit exactly ONE `SetTarget`, ignore an unrelated
        // `Release` completing while `SetTarget` is in flight, and immediately settle
        // `Bounded::Held` on a short `Resized` while unrelated store & release remain active.
        let (p1_tx, p1_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [held].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            p1_tx,
        ));
        sched.step();
        let mut p1_set_targets = 0usize;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, req_id, Completion::Done),
                PoolRequest::SetTarget { arena: 0, bytes: 0 } => {
                    p1_set_targets += 1;
                    // Complete unrelated Release 999 right before Resized to verify it cannot
                    // flip `bound.freed` and re-trigger `SetTarget`.
                    push_completion(&mut pool, inflight_unrelated_release, Completion::Done);
                    push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
                }
                PoolRequest::List => {
                    push_completion(
                        &mut pool,
                        req_id,
                        Completion::Listing {
                            keys: vec![(held, class, 16, 0, 1, 0)],
                        },
                    );
                }
                _ => {}
            }
        }
        assert_eq!(p1_set_targets, 1, "Pass 1 must send exactly one SetTarget");
        sched.step();
        assert!(
            matches!(p1_rx.try_recv(), Ok(Bounded::Held { requests: 1, .. })),
            "Pass 1 must settle Bounded::Held immediately despite active unrelated store/release"
        );
        let extra_p1_resizes = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(extra_p1_resizes, 0, "Pass 1 must not re-send SetTarget");

        // Pass 2 (`yields: true`): while unrelated `tier.storing` and unrelated pending Release
        // 998 remain in flight, Pass 2 must wait ONLY for its own holder's store + preemption +
        // Release, then submit exactly ONE `SetTarget` and settle `Bounded::Held` immediately on
        // a short `Resized` (e.g. standing loan).
        let (p2_tx, p2_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [held].into(),
                yields: true,
                await_lends: false,
                reservations: Reservations::new(vec![(class, 200, 1)]),
            },
            p2_tx,
        ));
        sched.step();
        let mut store_id = None;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, req_id, Completion::Done),
                PoolRequest::Store { keys, .. } if keys == vec![held] => store_id = Some(req_id),
                PoolRequest::SetTarget { .. } => {
                    panic!("Pass 2 must not send SetTarget before its own holder yields")
                }
                _ => {}
            }
        }
        let store_id = store_id.expect("Pass 2 must store its own holder's tail block");
        push_completion(&mut pool, store_id, Completion::Stored { keys: vec![held] });
        sched.step();

        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            let calls = (0..batch.requests.len())
                .map(|_| CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![100],
                    committed: 25,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                })
                .collect();
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls,
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        sched.step();
        let to_stamp: Vec<PoolRequest> = std::mem::take(&mut *stamped.lock().unwrap());
        sched.apply(Message::Submit(to_stamp));
        sched.step();

        let mut holder_release = None;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Release { owner, .. } | PoolRequest::Detach { owner, .. }
                    if owner != storage::runtime::OwnerId(998) =>
                {
                    holder_release = Some(req_id);
                }
                PoolRequest::SetTarget { .. } => {
                    panic!("Pass 2 must wait for its own preempted holder's Release")
                }
                _ => {}
            }
        }
        let holder_release = holder_release.expect("Pass 2 must submit its own holder's Release");
        // Complete ONLY the preempted holder's Release (leaving unrelated Release 998 and
        // unrelated `tier.storing` entry still active!).
        push_completion(&mut pool, holder_release, Completion::Done);
        sched.step();

        let mut p2_set_targets = 0usize;
        for (req_id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::SetTarget { arena: 0, bytes: 0 } => {
                    p2_set_targets += 1;
                    push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
                }
                PoolRequest::List => {
                    push_completion(&mut pool, req_id, Completion::Listing { keys: Vec::new() });
                }
                _ => {}
            }
        }
        assert_eq!(
            p2_set_targets, 1,
            "Pass 2 must submit SetTarget immediately once its own holder's Release finishes, \
             without waiting on unrelated tier.storing or unrelated Release 998"
        );
        sched.step();
        assert!(
            matches!(p2_rx.try_recv(), Ok(Bounded::Held { .. })),
            "Pass 2 must settle Bounded::Held immediately on short Resized despite unrelated \
             tier.storing and unrelated Release 998"
        );
        let extra_p2_resizes = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(extra_p2_resizes, 0, "Pass 2 must not re-send SetTarget");
        assert!(
            sched.tier.storing.contains_key(&unrelated_key),
            "unrelated host store remained active throughout both passes"
        );
    }

    #[test]
    fn moving_set_tracks_and_clears_large_compaction_waves_by_either_endpoint() {
        let mut moving = MovingSet::default();
        assert!(moving.is_empty());

        // Overlapping moves and self-offset edge cases clear cleanly via either endpoint.
        moving.insert(1, 100, 200);
        moving.insert(2, 200, 300);
        moving.insert(3, 400, 400);
        moving.remove_offset(200);
        assert!(!moving.is_empty());
        moving.remove_offset(400);
        assert!(moving.is_empty());

        // M3-scale compaction wave: 18,343 moves cleared by 50,000 freed pages.
        const MOVES: u64 = 18_343;
        for i in 0..MOVES {
            moving.insert(i, 1_000_000 + i * 64, i * 64);
        }
        assert!(!moving.is_empty());
        for i in 0..50_000u64 {
            let offset = if i < MOVES {
                1_000_000 + i * 64
            } else {
                10_000_000 + i * 64
            };
            moving.remove_offset(offset);
        }
        assert!(moving.is_empty());
    }

    /// Regression for the two-host `E03 dp8 -> tp8` (`stall-03-tp8`) 40.3s AB-BA deadlock:
    /// when a cross-host `precopy` `Import` copy reads a source page being moved during
    /// `BoundMode::Reclaim`, `BufferPool::answered` parks the move end in `HeldEnd` without
    /// emitting `Completion::Freed`. Once the worker submits `Request::Moved { id, after: [] }`,
    /// the bound must clear the move, queue a follow-up `Request::SetTarget` strictly behind
    /// `Request::Moved`, and immediately settle `Bounded::Held` on a short `Completion::Resized`
    /// instead of waiting forever for `Completion::Freed`.
    #[test]
    fn reclaim_bound_settles_held_after_moved_when_pool_holds_end_without_freed() {
        let (mut sched, mut pool, submitted, _stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            reply_tx,
        ));
        sched.step();

        let first_resize = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("reclaim bound must submit initial SetTarget");

        // Pool starts an intra-arena move out of the tail past bound 0 and answers the initial
        // SetTarget short while the worker has not yet returned Request::Moved.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 42,
                page: Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
                to: storage::runtime::Location::Page(Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                }),
                after: Vec::new(),
            },
        );
        push_completion(
            &mut pool,
            first_resize,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();

        // While move 42 is still executing on the worker, the bound must neither answer Held
        // prematurely nor spam another SetTarget.
        assert_eq!(
            reply_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty),
            "reclaim bound must wait while worker executes move 42"
        );
        let premature_resizes = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(
            premature_resizes, 0,
            "reclaim bound must not re-send SetTarget while move 42 is in flight"
        );

        // Drain the carrier batch spawned to execute move 42.
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: Vec::new(),
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }

        // Worker completes move 42 with `after: []`. Simulate `BufferPool` parking the move end
        // in `HeldEnd` because an external precopy Import copy reads the source page (so NO
        // `Completion::Freed` is emitted).
        sched.apply(Message::Submit(vec![PoolRequest::Moved {
            id: 42,
            ok: true,
            after: Vec::new(),
        }]));
        sched.step();

        let drained = drain_requests(&mut pool);
        let moved_pos = drained
            .iter()
            .position(|(_, req)| {
                matches!(
                    req,
                    PoolRequest::Moved {
                        id: 42,
                        ok: true,
                        ..
                    }
                )
            })
            .expect("Request::Moved(42) must be forwarded to the pool");
        let (second_resize_pos, second_resize_id) = drained
            .iter()
            .enumerate()
            .find_map(|(pos, (req_id, req))| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 })
                    .then_some((pos, *req_id))
            })
            .expect("follow-up SetTarget must be submitted once Request::Moved settles the move");
        assert!(
            moved_pos < second_resize_pos,
            "Request::Moved(42) must be queued strictly ahead of follow-up SetTarget (moved={moved_pos}, resize={second_resize_pos})"
        );

        // Pool answers short again (page still pinned by HeldEnd, still no Completion::Freed).
        push_completion(
            &mut pool,
            second_resize_id,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();

        assert!(
            matches!(reply_rx.try_recv(), Ok(Bounded::Held { .. })),
            "reclaim bound must settle Bounded::Held immediately on short Resized after Request::Moved even without Completion::Freed"
        );
        let extra_resizes = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(
            extra_resizes, 0,
            "settled bound must not submit extra SetTarget"
        );
    }

    /// Verifies that when a worker's `Request::Moved { id, after }` carries an unreturned GPU
    /// batch stamp, `BoundMode::Reclaim` defers its follow-up `SetTarget` until that batch stamp
    /// retires, and then settles `Bounded::Held` on a short `Resized` even if `BufferPool` parks
    /// the move end in `HeldEnd` without emitting `Completion::Freed`.
    #[test]
    fn reclaim_bound_waits_for_deferred_moved_stamp_then_settles_held_on_held_end() {
        let (mut sched, mut pool, submitted, _stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            reply_tx,
        ));
        sched.step();

        let first_resize = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("reclaim bound must submit initial SetTarget");

        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 43,
                page: Page {
                    arena: 0,
                    offset: PAGE,
                    bytes: PAGE,
                },
                to: storage::runtime::Location::Page(Page {
                    arena: 0,
                    offset: 0,
                    bytes: PAGE,
                }),
                after: Vec::new(),
            },
        );
        push_completion(
            &mut pool,
            first_resize,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Keep the carrier batch in flight so its stamp is not yet returned.
        let carriers = std::mem::take(&mut *submitted.lock().unwrap());
        assert_eq!(carriers.len(), 1, "expected one carrier batch for move 43");
        let carrier = carriers.into_iter().next().unwrap();
        let group = carrier.group;
        let stamp = sched.groups[0].submitted;
        assert!(
            sched.groups[0].returned() < stamp,
            "test setup: carrier batch stamp must be unreturned"
        );

        // Worker returns `Request::Moved` gated on the still-running carrier batch stamp.
        sched.apply(Message::Submit(vec![PoolRequest::Moved {
            id: 43,
            ok: true,
            after: vec![(group, stamp)],
        }]));
        sched.step();

        let drained = drain_requests(&mut pool);
        assert!(
            drained.iter().any(|(_, req)| matches!(
                req,
                PoolRequest::Moved {
                    id: 43,
                    ok: true,
                    ..
                }
            )),
            "Request::Moved(43) must be forwarded immediately"
        );
        assert!(
            !drained
                .iter()
                .any(|(_, req)| matches!(req, PoolRequest::SetTarget { .. })),
            "follow-up SetTarget must wait until deferred stamp {stamp} retires"
        );
        assert_eq!(
            reply_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty),
            "bound must not answer Held while deferred move stamp is still unreturned"
        );

        // Carrier batch completes (advancing returned >= stamp), while BufferPool still emits NO
        // Completion::Freed (HeldEnd).
        sched.apply(Message::Output(
            carrier,
            Ok(BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();

        let second_resize = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("follow-up SetTarget must fire as soon as deferred stamp retires");

        push_completion(
            &mut pool,
            second_resize,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();

        assert!(
            matches!(reply_rx.try_recv(), Ok(Bounded::Held { .. })),
            "reclaim bound must settle Bounded::Held after deferred stamp retires even without Completion::Freed"
        );
        let extra_resizes = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(
            extra_resizes, 0,
            "settled bound must not submit extra SetTarget"
        );
    }

    /// Regression for `#879`/`#884` (`dp4tp2-2p2d` Prefill premature `exhausted=true`):
    /// 1. Pass 1 (`yields: false`) with zero running holders and an active same-epoch P/D handoff
    ///    lend (`drain: false`) settles immediately with `Bounded::Held { requests: 0, lends: 1 }`.
    /// 2. Pass 2 (`yields: true`) keeps the allocator bound armed on the arena while waiting once
    ///    for that finite snapshot of same-epoch lends to end (`Completion::Returned`), then
    ///    immediately re-submits `Request::SetTarget` and settles `Bounded::Reached`.
    /// 3. One-shot termination: if the post-snapshot `Request::SetTarget` still returns short
    ///    (even if a newer lend started meanwhile), Pass 2 settles immediately with `lends: 0`
    ///    without waiting a second time or spinning.
    /// 4. AB-BA deadlock safety: cross-epoch drain lends (`drain: true`) are never reported in
    ///    `lends` and never waited on in Pass 2.
    #[test]
    fn reclaim_bound_reports_and_waits_once_for_same_epoch_standing_lends_without_waiting_on_drain_lends()
     {
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let pd_owner = storage::runtime::OwnerId(77);
        sched.handoff.standing.insert(
            pd_owner,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(77),
                home: 0,
                drain: false,
                detaching: false,
            },
        );

        // 1. Pass 1 (`yields: false`): settles immediately with `requests: 0, lends: 1`.
        let (p1_tx, p1_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            p1_tx,
        ));
        sched.step();
        let p1_resize = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("Pass 1 must submit SetTarget");
        push_completion(
            &mut pool,
            p1_resize,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();
        assert!(
            matches!(
                p1_rx.try_recv(),
                Ok(Bounded::Held {
                    requests: 0,
                    lends: 1,
                    ..
                })
            ),
            "Pass 1 must report active same-epoch P/D handoff lend in Bounded::Held::lends"
        );

        // 2. Pass 2 (`yields: true`): keeps allocator bound armed while waiting once for `pd_owner`
        //    to return, then re-submits `SetTarget` and reaches `Bounded::Reached(0)`.
        let (p2_tx, p2_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: true,
                reservations: Reservations::default(),
            },
            p2_tx,
        ));
        sched.step();
        let p2_first = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("Pass 2 must submit initial SetTarget");
        push_completion(&mut pool, p2_first, Completion::Resized { bytes: 2 * PAGE });
        sched.step();
        assert_eq!(
            p2_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty),
            "Pass 2 must wait once for snapshot same-epoch P/D handoff lend instead of failing immediately"
        );
        assert!(
            sched.bounded(0),
            "Pass 2 must keep the allocator bound armed on arena 0 while waiting for standing lends"
        );
        let extra_while_waiting = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(
            extra_while_waiting, 0,
            "Pass 2 must not spam SetTarget while waiting for standing lend to return"
        );

        // Standing P/D lend finishes (`Completion::Returned`): Pass 2 immediately re-submits
        // `SetTarget` and settles `Bounded::Reached(0)`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Returned { owner: pd_owner },
        );
        sched.step();
        let p2_second = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("Pass 2 must immediately re-submit SetTarget once snapshot lend returns");
        push_completion(&mut pool, p2_second, Completion::Resized { bytes: 0 });
        sched.step();
        assert_eq!(
            p2_rx.try_recv(),
            Ok(Bounded::Reached(0)),
            "Pass 2 must settle Bounded::Reached(0) once post-lend SetTarget succeeds"
        );

        // 3. One-shot guarantee: on a fresh scheduler (arena back at 2 * PAGE), after waiting for
        //    `{pd_owner2}`, a still-short `Resized` settles immediately with `lends: 0` even if a
        //    newer lend `{pd_owner3}` started meanwhile.
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);
        let pd_owner2 = storage::runtime::OwnerId(78);
        let pd_owner3 = storage::runtime::OwnerId(79);
        sched.handoff.standing.insert(
            pd_owner2,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(78),
                home: 0,
                drain: false,
                detaching: false,
            },
        );
        let (os_tx, os_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            0,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: true,
                reservations: Reservations::default(),
            },
            os_tx,
        ));
        sched.step();
        let os_first = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("one-shot Pass 2 must submit initial SetTarget");
        push_completion(&mut pool, os_first, Completion::Resized { bytes: 2 * PAGE });
        sched.step();
        assert_eq!(
            os_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        );

        // Newer lend starts while waiting; original snapshot lend finishes.
        sched.handoff.standing.insert(
            pd_owner3,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(79),
                home: 0,
                drain: false,
                detaching: false,
            },
        );
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Returned { owner: pd_owner2 },
        );
        sched.step();
        let os_second = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(req_id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
            })
            .expect("one-shot Pass 2 must re-submit SetTarget when snapshot lend returns");
        push_completion(
            &mut pool,
            os_second,
            Completion::Resized { bytes: 2 * PAGE },
        );
        sched.step();
        assert!(
            matches!(
                os_rx.try_recv(),
                Ok(Bounded::Held {
                    requests: 0,
                    lends: 0,
                    ..
                })
            ),
            "one-shot Pass 2 must settle immediately with lends: 0 if still short after snapshot drains"
        );
        sched.handoff.standing.clear();

        // 4. AB-BA deadlock safety: cross-epoch drain lends (`drain: true`) are excluded from
        //    `lends` and never waited on in Pass 2.
        let drain_owner = storage::runtime::OwnerId(80);
        sched.handoff.standing.insert(
            drain_owner,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(80),
                home: 0,
                drain: true,
                detaching: false,
            },
        );
        for (yields, await_lends) in [(false, false), (true, true)] {
            let (tx, rx) = crossbeam_channel::bounded(1);
            sched.apply(Message::Bound(
                0,
                0,
                None,
                BoundMode::Reclaim {
                    tail: [].into(),
                    yields,
                    await_lends,
                    reservations: Reservations::default(),
                },
                tx,
            ));
            sched.step();
            let resize_id = drain_requests(&mut pool)
                .into_iter()
                .find_map(|(req_id, req)| {
                    matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(req_id)
                })
                .expect("drain-lend probe must submit SetTarget");
            push_completion(
                &mut pool,
                resize_id,
                Completion::Resized { bytes: 2 * PAGE },
            );
            sched.step();
            assert!(
                matches!(
                    rx.try_recv(),
                    Ok(Bounded::Held {
                        requests: 0,
                        lends: 0,
                        ..
                    })
                ),
                "cross-epoch drain lend must never be counted in lends or waited on (yields={yields}, await_lends={await_lends})"
            );
        }
    }

    fn make_dual_scheduler(rw_units: u32, ro_units: u32) -> TestHarness {
        let mut pool = QueuePair::create(1 << 20, 1).unwrap();
        let engine = QueuePair::open(pool.duplicate().unwrap(), true).unwrap();
        let mut scratch = Vec::new();
        while pool.next_request(&mut scratch).unwrap() {}

        let group_id = GroupId(0);
        let limit = rw_units + ro_units + 4;
        let layout = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv_rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: rw_units,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv_ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: ro_units,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 16 }),
                    pages: vec![(PAGE, 64)],
                },
                Class {
                    units: 0,
                    host: None,
                    tensors: [0; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![Group {
                id: group_id,
                memory: "memory".to_owned(),
                slots: 16,
                regions: vec![vec![0, 1], Vec::new()],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![group_id]],
        };
        let opened = Opened {
            regions: vec![(0, rw_units), (1, ro_units), (2, 4)],
            segments: vec![
                Segments::default(),
                Segments::default(),
                Segments::default(),
            ],
            limits: vec![limit, limit, 4],
            registers: vec![Registers { completed: vec![0] }],
            session: 1,
            version: Some(storage::runtime::VERSIONS.newest()),
            transports: Vec::new(),
        };

        let mut cap = capacity();
        cap.call_window = 1;
        cap.kv_cache = Some(KvCacheConfig {
            block_size: NonZeroU32::new(16),
            host_tier: false,
            ..KvCacheConfig::default()
        });
        cap.cache_groups = vec![(ContextDecl::append(), 16)];
        cap.functions.insert("prefill".to_owned(), 16);
        cap.functions.insert("decode".to_owned(), 16);
        cap.buckets = CapturedShapes::from(vec![
            Shape::prefill(16, 64, StepMode::PREFILL_GREEDY),
            Shape::prefill(16, 64, StepMode::PREFILL_WRITE),
            Shape::prefill(16, 64, StepMode::PREFILL_OUTPUT),
            Shape::decode(16, true),
            Shape::decode(16, false),
        ]);
        let group_cfg = WorkerGroupConfig::data_parallel(
            &["localhost".to_owned()],
            DeviceKind::Cpu,
            1,
            1,
            1,
            BTreeMap::new(),
        )
        .remove(0);

        let executor = TestExecutor::default();
        let submitted = Arc::clone(&executor.submitted);
        let stamped = Arc::clone(&executor.stamped);
        let (out_tx, _out_rx) = crossbeam_channel::unbounded();
        let sched = Scheduler::new(
            SchedulerConfig::default(),
            GenerationLimits {
                features: GenerationFeatures::UNDERSTANDING,
                ..GenerationLimits::default()
            },
            &layout,
            &opened,
            0,
            engine,
            vec![(group_cfg, cap)],
            built_in(),
            Box::new(executor),
            out_tx,
            Arc::new(Generations::new(1, 1)),
            tuned(),
        )
        .expect("dual scheduler constructs");
        (sched, pool, submitted, stamped)
    }

    /// Dual-arena `kv_rw` exclusion, per-return `SetTarget` re-probe, and `await_lends: false`
    /// boundary for switch reclaim:
    /// 1. In dual-arena mode (`rw=0, ro=1`), mutable `kv_rw` never counts or awaits standing P/D
    ///    lends (`lends: 0`), preventing `ExpandRule::Bounded` starvation on `kv_rw` while `kv_ro`
    ///    reports `lends: 2`.
    /// 2. With `{owner_a, owner_b}` snapshotted on `kv_ro`, returning `owner_a` immediately probes
    ///    `SetTarget` without waiting for `owner_b`: a short reply keeps waiting on `{owner_b}`,
    ///    while a reached reply settles `Bounded::Reached` immediately even with `owner_b` active.
    /// 3. With `await_lends: false` (99.9%-full GPU boundary), even `kv_ro` settles `Bounded::Held`
    ///    immediately with `lends: 0` instead of parking in `waiting_lends`.
    #[test]
    fn dual_arena_rw_never_awaits_standing_lends_and_per_return_reprobe_settles_early() {
        let (mut sched, mut pool, _submitted, _stamped) = make_dual_scheduler(2, 2);
        finish_initial_listing(&mut sched, &mut pool);
        assert_eq!(sched.dual_pair(0), Some((0, 1)));
        assert_eq!(sched.dual_pair(1), Some((0, 1)));

        let owner_a = storage::runtime::OwnerId(91);
        let owner_b = storage::runtime::OwnerId(92);
        for owner in [owner_a, owner_b] {
            sched.handoff.standing.insert(
                owner,
                crate::scheduler::handoff::StandingLend {
                    request: proto::request::RequestId(owner.0),
                    home: 0,
                    drain: false,
                    detaching: false,
                },
            );
        }

        // 1. Mutable `kv_rw` (arena 0): neither Pass 1 nor Pass 2 awaits standing lends.
        for await_lends in [false, true] {
            let (tx, rx) = crossbeam_channel::bounded(1);
            sched.apply(Message::Bound(
                0,
                0,
                None,
                BoundMode::Reclaim {
                    tail: [].into(),
                    yields: false,
                    await_lends,
                    reservations: Reservations::default(),
                },
                tx,
            ));
            sched.step();
            let req_id = drain_requests(&mut pool)
                .into_iter()
                .find_map(|(id, req)| {
                    matches!(req, PoolRequest::SetTarget { arena: 0, bytes: 0 }).then_some(id)
                })
                .expect("kv_rw bound submits SetTarget");
            push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
            sched.step();
            assert!(
                matches!(
                    rx.try_recv(),
                    Ok(Bounded::Held {
                        requests: 0,
                        lends: 0,
                        ..
                    })
                ),
                "dual-arena kv_rw must never count or await standing lends (await_lends={await_lends})"
            );
        }

        // 2. Immutable `kv_ro` (arena 1): Pass 1 reports `lends: 2`; `await_lends: false` settles
        //    immediately with `lends: 0` (99.9%-full GPU boundary).
        let (p1_tx, p1_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: false,
                reservations: Reservations::default(),
            },
            p1_tx,
        ));
        sched.step();
        let req_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .expect("kv_ro Pass 1 submits SetTarget");
        push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
        sched.step();
        assert!(matches!(
            p1_rx.try_recv(),
            Ok(Bounded::Held {
                requests: 0,
                lends: 2,
                ..
            })
        ));

        let (full_tx, full_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: true,
                await_lends: false,
                reservations: Reservations::default(),
            },
            full_tx,
        ));
        sched.step();
        let req_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .expect("kv_ro await_lends=false submits SetTarget");
        push_completion(&mut pool, req_id, Completion::Resized { bytes: 2 * PAGE });
        sched.step();
        assert!(
            matches!(
                full_rx.try_recv(),
                Ok(Bounded::Held {
                    requests: 0,
                    lends: 0,
                    ..
                })
            ),
            "await_lends=false must never wait in waiting_lends even when standing lends exist"
        );

        // 3. Per-return re-probe on `kv_ro`: snapshot `{owner_a, owner_b}`, return `owner_a`
        //    first -> immediate `SetTarget` probe settles `Bounded::Reached(0)` without waiting
        //    for `owner_b`.
        let (p2_tx, p2_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: true,
                reservations: Reservations::default(),
            },
            p2_tx,
        ));
        sched.step();
        let first_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .expect("kv_ro Pass 2 submits initial SetTarget");
        push_completion(&mut pool, first_id, Completion::Resized { bytes: 2 * PAGE });
        sched.step();
        assert_eq!(
            p2_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty)
        );

        // First lend returns while `owner_b` stays active: immediately triggers a `SetTarget`
        // probe, and reaching the bound settles immediately without waiting for `owner_b`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Returned { owner: owner_a },
        );
        sched.step();
        let probe_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .expect("returning one lend must immediately probe SetTarget while owner_b stands");
        push_completion(&mut pool, probe_id, Completion::Resized { bytes: 0 });
        sched.step();
        assert_eq!(
            p2_rx.try_recv(),
            Ok(Bounded::Reached(0)),
            "early probe reaching bound must settle immediately without waiting for unrelated lends"
        );
        assert!(
            sched.handoff.standing.contains_key(&owner_b),
            "unrelated owner_b still stands while bound already settled"
        );

        // 4. Short intermediate re-probe keeps waiting for the remaining lend without spamming.
        let (mut sched2, mut pool2, _, _) = make_dual_scheduler(2, 2);
        finish_initial_listing(&mut sched2, &mut pool2);
        for owner in [owner_a, owner_b] {
            sched2.handoff.standing.insert(
                owner,
                crate::scheduler::handoff::StandingLend {
                    request: proto::request::RequestId(owner.0),
                    home: 0,
                    drain: false,
                    detaching: false,
                },
            );
        }
        let (s_tx, s_rx) = crossbeam_channel::bounded(1);
        sched2.apply(Message::Bound(
            1,
            0,
            None,
            BoundMode::Reclaim {
                tail: [].into(),
                yields: false,
                await_lends: true,
                reservations: Reservations::default(),
            },
            s_tx,
        ));
        sched2.step();
        let id1 = drain_requests(&mut pool2)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .unwrap();
        push_completion(&mut pool2, id1, Completion::Resized { bytes: 2 * PAGE });
        sched2.step();
        push_completion(
            &mut pool2,
            PoolRequestId(0),
            Completion::Returned { owner: owner_a },
        );
        sched2.step();
        let id2 = drain_requests(&mut pool2)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .unwrap();
        push_completion(&mut pool2, id2, Completion::Resized { bytes: 2 * PAGE });
        sched2.step();
        assert_eq!(
            s_rx.try_recv(),
            Err(crossbeam_channel::TryRecvError::Empty),
            "short intermediate probe must stay parked until remaining snapshotted lend returns"
        );
        let spam = drain_requests(&mut pool2)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::SetTarget { .. }))
            .count();
        assert_eq!(spam, 0, "must not spam SetTarget while waiting for owner_b");
        push_completion(
            &mut pool2,
            PoolRequestId(0),
            Completion::Returned { owner: owner_b },
        );
        sched2.step();
        let id3 = drain_requests(&mut pool2)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes: 0 }).then_some(id)
            })
            .unwrap();
        push_completion(&mut pool2, id3, Completion::Resized { bytes: 2 * PAGE });
        sched2.step();
        assert!(matches!(
            s_rx.try_recv(),
            Ok(Bounded::Held {
                requests: 0,
                lends: 0,
                ..
            })
        ));
    }

    /// An active `Message::Bound` constraining a group's context arena counts as
    /// `group_room_pending`, preventing `Input::ResolveShortageStall` from waking shortage-parked
    /// requests on every tick and spinning `BufferPool` `Allocate`/`Migrate` requests; ending the
    /// bound immediately issues `Input::WakeShortage`.
    #[test]
    fn bounded_arena_suppresses_shortage_stall_grow_spin_and_wakes_on_bound_end() {
        let (mut sched, mut pool, submitted, _stamped) = make_scheduler();
        finish_initial_listing(&mut sched, &mut pool);

        let r1 = ProtoRequestId(101);
        let r2 = ProtoRequestId(102);
        for req_id in [r1, r2] {
            sched.apply(Message::AddRequest(
                gen_request(req_id.0, vec![1, 2, 3, 4]),
                NonZeroU32::new(16).unwrap(),
                Vec::new(),
            ));
        }
        // Drive both requests through Attach + Grow + their initial prefill batch so both are
        // settled in `Serving` (`reserved == false`, `live == 2 > 1` -> `shared == true` in
        // `core::Serving::resolve_shortage_stall`).
        let mut next_slot = 0u32;
        let batch = loop {
            sched.step();
            if let Some(batch) = submitted.lock().unwrap().pop() {
                break batch;
            }
            for (id, req) in drain_requests(&mut pool) {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: next_slot });
                        next_slot += 1;
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (idx, (owner, reaches)) in items.into_iter().enumerate() {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            push_completion(
                                &mut pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks: vec![(
                                        0,
                                        0,
                                        vec![Page {
                                            arena: 0,
                                            offset: (idx as u64) * PAGE,
                                            bytes: PAGE,
                                        }],
                                    )],
                                },
                            );
                        }
                    }
                    _ => {}
                }
            }
        };
        let calls = batch
            .columns
            .rows
            .calls
            .iter()
            .map(|_| CallOutput {
                status: CallStatus::Ok,
                error_code: None,
                error_message: None,
                tokens: vec![9],
                committed: 4,
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                media_output: None,
            })
            .collect();
        sched.apply(Message::Output(
            batch,
            Ok(BatchOutput {
                calls,
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        // Both requests are now settled (`reserved == false`, `in_flight == 0`); park both in
        // `DeferShortage` under an active `Message::Bound` (matching the post-`Shortage` state
        // before `ResolveShortageStall` runs on the next step).
        let (tx, rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(0, 0, None, BoundMode::Wait, tx));
        sched.take(hlse_core::serving::Input::DeferShortage { request: r1 });
        sched.take(hlse_core::serving::Input::DeferShortage { request: r2 });
        sched.perform();
        let _ = drain_requests(&mut pool);
        assert!(sched.bounded(0));
        assert!(sched.group_room_pending(0));
        assert_eq!(
            sched.serving.shortage_waiting(),
            2,
            "both requests must be parked in DeferShortage"
        );

        // Repeated ticks while the bound is active must keep both requests parked (`ResolveShortageStall`
        // sees `group_room_pending(0) == true`) with zero spinning `BufferPool` `Grow` requests.
        for _ in 0..5 {
            sched.step();
        }
        assert_eq!(
            sched.serving.shortage_waiting(),
            2,
            "ResolveShortageStall must not wake shortage-deferred requests while Message::Bound is active"
        );
        let grow_spin = drain_requests(&mut pool)
            .into_iter()
            .filter(|(_, req)| matches!(req, PoolRequest::Grow { .. }))
            .count();
        assert_eq!(
            grow_spin, 0,
            "must not submit spinning BufferPool Grow requests while arena is bounded"
        );

        // Lifting the bound clears `bounded(0)` and immediately wakes both parked requests via
        // `WakeShortage`, and the next step immediately resumes scheduling.
        sched.apply(Message::LiftBound(Some(0)));
        assert!(matches!(rx.try_recv(), Ok(Bounded::Ended(_))));
        assert!(!sched.bounded(0));
        assert_eq!(
            sched.serving.shortage_waiting(),
            0,
            "ending Message::Bound must wake shortage-deferred requests immediately"
        );
        sched.step();
        assert!(
            !submitted.lock().unwrap().is_empty()
                || drain_requests(&mut pool)
                    .into_iter()
                    .any(|(_, req)| matches!(req, PoolRequest::Grow { .. })),
            "woken requests must resume progress on the step after Message::Bound ends"
        );
    }

    /// A non-shrinking lending drain (`shrink = false, lend = true`) preserves in-flight
    /// handover bounds (`BoundMode::Wait` / `BoundMode::Compact`) so an active
    /// `prepare_release_tail` does not abort with `Bounded::Ended` right as `Drain` arrives,
    /// while still ending legacy `BoundMode::Yield` / `BoundMode::Reclaim` bounds; a shrinking
    /// drain (`shrink = true`) ends every bound.
    #[test]
    fn non_shrinking_lending_drain_preserves_handover_bounds_and_ends_legacy_bounds() {
        let part = 2 * PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_scheduler_with(part, 4, 4);
        finish_initial_listing(&mut sched, &mut pool);

        let (wait_tx, wait_rx) = crossbeam_channel::bounded(1);
        let (yield_tx, yield_rx) = crossbeam_channel::bounded(1);
        let (drain_tx, _drain_rx) = crossbeam_channel::bounded(1);

        // Register a handover `BoundMode::Wait` and a legacy `BoundMode::Yield` bound.
        sched.arenas.bounds.push(super::Bound {
            arena: 0,
            bytes: part,
            deadline: None,
            reply: Some(wait_tx),
            freed: false,
            last_resize_reach_units: None,
            mapping: std::collections::BTreeSet::new(),
            mode: BoundMode::Wait,
            track_unheld: false,
            started_block_id: 0,
            dirty_unheld: Vec::new(),
            offloading: std::collections::HashSet::new(),
            keeping: None,
            yielding: std::collections::BTreeSet::new(),
            yielded_owners: std::collections::BTreeSet::new(),
            deferred_until: std::collections::BTreeMap::new(),
            compact_retiring_until: std::collections::BTreeMap::new(),
            pre_bound_publish_before: 0,
            compact: None,
            moving: MovingSet::default(),
            move_readers: std::collections::HashSet::new(),
            move_clones: std::collections::HashSet::new(),
            awaited_lends: false,
            waiting_lends: std::collections::BTreeSet::new(),
            lend_returned: false,
        });
        sched.arenas.bounds.push(super::Bound {
            arena: 0,
            bytes: part,
            deadline: None,
            reply: Some(yield_tx),
            freed: false,
            last_resize_reach_units: None,
            mapping: std::collections::BTreeSet::new(),
            mode: BoundMode::Yield,
            track_unheld: false,
            started_block_id: 0,
            dirty_unheld: Vec::new(),
            offloading: std::collections::HashSet::new(),
            keeping: None,
            yielding: std::collections::BTreeSet::new(),
            yielded_owners: std::collections::BTreeSet::new(),
            deferred_until: std::collections::BTreeMap::new(),
            compact_retiring_until: std::collections::BTreeMap::new(),
            pre_bound_publish_before: 0,
            compact: None,
            moving: MovingSet::default(),
            move_readers: std::collections::HashSet::new(),
            move_clones: std::collections::HashSet::new(),
            awaited_lends: false,
            waiting_lends: std::collections::BTreeSet::new(),
            lend_returned: false,
        });

        sched.apply(Message::Drain(
            proto::request::MigrationCause::Drain,
            None,
            false,
            true,
            drain_tx,
        ));
        assert!(
            matches!(yield_rx.try_recv(), Ok(Bounded::Ended(_))),
            "legacy BoundMode::Yield must end when lending drain starts"
        );
        assert!(
            wait_rx.try_recv().is_err(),
            "in-flight handover BoundMode::Wait must NOT receive Bounded::Ended on non-shrinking lending drain"
        );
        assert!(
            sched
                .arenas
                .bounds
                .iter()
                .any(|bound| matches!(bound.mode, BoundMode::Wait)),
            "handover BoundMode::Wait must remain active across non-shrinking lending drain"
        );

        // A shrinking drain (`shrink = true`) ends even remaining `BoundMode::Wait` bounds.
        let (shrink_drain_tx, _shrink_drain_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Drain(
            proto::request::MigrationCause::Drain,
            None,
            true,
            true,
            shrink_drain_tx,
        ));
        assert!(
            matches!(wait_rx.try_recv(), Ok(Bounded::Ended(_))),
            "shrinking drain must end every remaining bound"
        );
        assert!(sched.arenas.bounds.is_empty());
    }

    /// Regression for S6 `RoToRw` `350–635ms` `BoundMode::Compact` stalls:
    /// When a shrinking `SetTarget(kv_ro)` returns short and `arenas.rs` fires a background
    /// `relist_shrunk()` (`Request::List` on `Lane::Cold`), `advance_compact_bounds` MUST NOT wait
    /// for the cold full-pool listing to finish before probing `migrate(&[])` and answering
    /// `Bounded::Held`; the cold listing continues reconciling asynchronously in the background.
    #[test]
    fn compact_bound_does_not_wait_for_in_flight_cold_relist_shrunk() {
        let part = PAGE;
        let (mut sched, mut pool, submitted, _stamped) = make_dual_scheduler(2, 2);
        finish_initial_listing(&mut sched, &mut pool);

        // Seed one published key in `catalogue` so `has_cached_evictables()` is `true` and a
        // short `SetTarget(kv_ro)` triggers `relist_shrunk()` on `Lane::Cold`.
        let key = storage::Key([0x42; 32]);
        let _ = sched.blocks.catalogue.identity(key, 0);

        // Mark both `kv_ro` (arena 1) pages occupied so the tail is pinned at 2 units.
        let held_pages: Vec<storage::runtime::Page> = (0u64..2)
            .map(|i| storage::runtime::Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        assert_eq!(sched.allocator.usage(1), (2 * part, 2 * part));

        // Start `BoundMode::Compact` targeting 1 unit on `kv_ro` (arena 1).
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            1,
            None,
            crate::scheduler::BoundMode::Compact,
            bound_tx,
        ));
        sched.step();

        // Answer `Lease` + `SetTarget(1 * part)` short (`2 * part`).
        let mut saw_set_target = false;
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    saw_set_target = true;
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        assert!(saw_set_target, "Compact bound must submit SetTarget first");

        // Next step triggers `relist_shrunk()` (`PoolRequest::List` on `Lane::Cold`). Deliberately
        // leave that cold `List` UNANSWERED (`has_pending_listings() == true`): `BoundMode::Compact`
        // must still enter `Probing` immediately and launch its carrier batch without stalling.
        let batches_before = submitted.lock().unwrap().len();
        sched.step();
        assert!(
            sched.tier.has_pending_listings(),
            "short SetTarget(kv_ro) with cached blocks must still submit background relist_shrunk()"
        );
        let mut cold_reqs = Vec::new();
        let mut record = Vec::new();
        while pool
            .next_request_on(storage::queue::Lane::Cold, &mut record)
            .unwrap()
        {
            cold_reqs.push(PoolRequest::decode(&record).unwrap());
        }
        let list_id = cold_reqs
            .iter()
            .find_map(|(id, req)| matches!(req, PoolRequest::List).then_some(*id))
            .expect("relist_shrunk() must post Request::List on Lane::Cold");
        assert!(
            submitted.lock().unwrap().len() > batches_before,
            "BoundMode::Compact must launch its Probing carrier immediately while cold \
             relist_shrunk() is still in flight"
        );

        // Answer the empty `migrate(&[])` probe while `list_id` is STILL unanswered: the bound
        // must settle as `Bounded::Held` immediately.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        match bound_rx.try_recv() {
            Ok(Bounded::Held { reach, .. }) => assert_eq!(reach, 2),
            other => panic!(
                "Compact bound must answer Bounded::Held immediately despite in-flight cold \
                 relist_shrunk(), got {other:?}"
            ),
        }
        assert!(
            sched.tier.has_pending_listings(),
            "background cold relist_shrunk() must still be tracked until answered"
        );

        // Completing the background cold `List` afterwards drains cleanly.
        let mut comp_rec = Vec::new();
        Completion::Listing { keys: Vec::new() }.encode(list_id, &mut comp_rec);
        assert!(
            pool.complete_on(storage::queue::Lane::Cold, &comp_rec)
                .unwrap()
        );
        sched.step();
        assert!(!sched.tier.has_pending_listings());
    }

    /// Regression for `#1412` (`S6` `BoundMode::Compact` publish watermark):
    /// a `BoundMode::Compact` bound on dual-arena `kv_ro` must wait only for publishes already in
    /// flight BEFORE `begin_bound` clamped the allocator (`pub_id < compact_publish_before`). Once
    /// those pre-bound publishes finish, continuous post-bound low-address publishes (`pub_id >=
    /// compact_publish_before`, guaranteed `< bound_bytes`) must NOT stall or reset
    /// `CompactState::Probing`.
    #[test]
    fn compact_bound_waits_only_for_pre_bound_publishes_not_post_bound_publishes() {
        let part = PAGE;
        let (mut sched, mut pool, submitted, stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);
        sched.policy.budget.prefix_caching = true;

        // Helper that runs a 24-token prefill with `max_und_tokens` through `Message::Output`,
        // leaving its `Request::Commit` unanswered in `sched.blocks.publishes` and returning the
        // commit id.
        let start_unanswered_commit = |sched: &mut Scheduler,
                                       pool: &mut QueuePair,
                                       req_id: u64,
                                       slot: u32,
                                       max_und_tokens: usize,
                                       prompt: Vec<u32>|
         -> PoolRequestId {
            let mut req = gen_request(req_id, prompt);
            if let proto::request::Request::Generation(ref mut body) = req {
                body.max_und_tokens = max_und_tokens;
            }
            sched.apply(Message::AddRequest(
                req,
                NonZeroU32::new(16).unwrap(),
                Vec::new(),
            ));
            let batch = loop {
                sched.step();
                if let Some(batch) = submitted.lock().unwrap().pop() {
                    break batch;
                }
                let reqs = drain_requests(pool);
                assert!(!reqs.is_empty(), "expected Attach or Grow for req {req_id}");
                for (id, req) in reqs {
                    match req {
                        PoolRequest::Attach { .. } => {
                            push_completion(pool, id, Completion::Attached { slot });
                        }
                        PoolRequest::Grow { items, .. } => {
                            for (owner, reaches) in items {
                                let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                                let blocks: Vec<(u8, u32, Vec<Page>)> = reaches
                                    .iter()
                                    .flat_map(|&(class, through)| {
                                        (0..through).map(move |at| {
                                            (
                                                class,
                                                at,
                                                vec![Page {
                                                    arena: 0,
                                                    offset: (u64::from(slot) * 4 + u64::from(at))
                                                        * PAGE,
                                                    bytes: PAGE,
                                                }],
                                            )
                                        })
                                    })
                                    .collect();
                                push_completion(
                                    pool,
                                    id,
                                    Completion::Place {
                                        owner,
                                        through,
                                        blocks,
                                    },
                                );
                            }
                        }
                        PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                            push_completion(pool, id, Completion::Resized { bytes: 2 * part });
                        }
                        PoolRequest::Lease { .. }
                        | PoolRequest::Detach { .. }
                        | PoolRequest::Release { .. } => {
                            push_completion(pool, id, Completion::Done);
                        }
                        _ => {}
                    }
                }
            };
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: vec![CallOutput {
                        status: CallStatus::Ok,
                        error_code: None,
                        error_message: None,
                        tokens: vec![99],
                        committed: 24,
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        media_output: None,
                    }],
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
            sched.step();
            flush_stamped(sched, &stamped);
            sched.pair.post().unwrap();
            let mut commit_id = None;
            for (id, req) in drain_requests(pool) {
                match req {
                    PoolRequest::Commit { .. } => commit_id = Some(id),
                    PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                        push_completion(pool, id, Completion::Resized { bytes: 2 * part });
                    }
                    PoolRequest::Lease { .. }
                    | PoolRequest::Detach { .. }
                    | PoolRequest::Release { .. } => {
                        push_completion(pool, id, Completion::Done);
                    }
                    _ => {}
                }
            }
            commit_id.expect("prefill crossing block boundary must submit Request::Commit")
        };

        // Mark both `kv_ro` (arena 1) pages occupied so the tail stays at 2 units.
        let held_pages: Vec<storage::runtime::Page> = (0u64..2)
            .map(|i| storage::runtime::Page {
                arena: 1,
                offset: i * PAGE,
                bytes: PAGE,
            })
            .collect();
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // 1. Start a PRE-BOUND publish (`req 1`, `max_und_tokens = 1`) BEFORE
        //    `Message::Bound(1, 1, Compact)`.
        let pre_commit_id = start_unanswered_commit(&mut sched, &mut pool, 1, 0, 1, vec![1u32; 24]);
        assert!(!sched.blocks.publishes.is_empty());

        // Start `BoundMode::Compact` on `kv_ro` (arena 1).
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(
            1,
            1,
            None,
            crate::scheduler::BoundMode::Compact,
            bound_tx,
        ));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. }
                | PoolRequest::Detach { .. }
                | PoolRequest::Release { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        // While the PRE-BOUND publish is still unanswered, `Compact` must NOT launch a probing
        // carrier batch.
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                PoolRequest::Lease { .. }
                | PoolRequest::Detach { .. }
                | PoolRequest::Release { .. } => push_completion(&mut pool, id, Completion::Done),
                _ => {}
            }
        }
        assert_eq!(
            submitted.lock().unwrap().len(),
            0,
            "Compact bound must wait while a pre-bound publish is still in flight"
        );
        assert!(bound_rx.try_recv().is_err());

        // 2. Start a POST-BOUND publish (`req 2`, `max_und_tokens = 4` so it remains active with
        //    no pending `Detach`/`Release`) AFTER `begin_bound` clamped the allocator.
        let _post_commit_id =
            start_unanswered_commit(&mut sched, &mut pool, 2, 1, 4, vec![2u32; 24]);

        // 3. Complete ONLY the PRE-BOUND commit while the POST-BOUND commit remains in flight
        //    (`!sched.blocks.publishes.is_empty()`). `Compact` must immediately retry `SetTarget`,
        //    enter `Probing`, launch its carrier, and settle as `Bounded::Held` without waiting
        //    for `_post_commit_id`.
        push_completion(&mut pool, pre_commit_id, Completion::Committed);
        for _ in 0..8 {
            sched.step();
            flush_stamped(&mut sched, &stamped);
            sched.pair.post().unwrap();
            let hot = drain_requests(&mut pool);
            let mut cold = Vec::new();
            let mut cold_rec = Vec::new();
            while pool
                .next_request_on(storage::queue::Lane::Cold, &mut cold_rec)
                .unwrap()
            {
                cold.push(PoolRequest::decode(&cold_rec).unwrap());
            }
            for (id, req) in hot {
                match req {
                    PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                        push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                    }
                    PoolRequest::Lease { .. }
                    | PoolRequest::Detach { .. }
                    | PoolRequest::Release { .. } => {
                        push_completion(&mut pool, id, Completion::Done);
                    }
                    PoolRequest::Evict { keys } => {
                        let n = keys.len();
                        push_completion(&mut pool, id, Completion::Evicted { keys });
                        for _ in 0..n {
                            sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
                        }
                    }
                    _ => {}
                }
            }
            for (id, req) in cold {
                if let PoolRequest::Evict { keys } = req {
                    let n = keys.len();
                    let mut comp = Vec::new();
                    Completion::Evicted { keys }.encode(id, &mut comp);
                    let _ = pool.complete_on(storage::queue::Lane::Cold, &comp);
                    for _ in 0..n {
                        sched.blocks.reserve.arrived([(1, PAGE)], |_| None);
                    }
                }
            }
            if !submitted.lock().unwrap().is_empty() {
                break;
            }
        }
        assert!(
            !sched.blocks.publishes.is_empty(),
            "post-bound publish must still be in flight"
        );
        assert!(
            !submitted.lock().unwrap().is_empty(),
            "Compact bound must launch its Probing carrier immediately once pre-bound publishes \
             drain, even while post-bound publishes remain in flight"
        );
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        match bound_rx.try_recv() {
            Ok(Bounded::Held { reach, .. }) => assert_eq!(reach, 2),
            other => panic!(
                "Compact bound must settle immediately despite in-flight post-bound publish, \
                 got {other:?}"
            ),
        }
        assert!(
            !sched.blocks.publishes.is_empty(),
            "post-bound publish remains tracked until its own Commit answers"
        );
    }

    /// Regression for `#1480` / `#1483` Bug 1b (`daemon-rank-1.log:2082` `Ended(128)`):
    /// a `Message::ExpandResize` arriving from an in-flight `ExpandArena` while a handover
    /// `Message::Fence` or active `BoundMode::Wait` / `BoundMode::Compact` stands on `kv_ro`
    /// MUST be rejected with `None` at the scheduler linearization point without cancelling the
    /// active handover bound or submitting a conflicting `SetTarget`.
    #[test]
    fn expand_resize_defers_while_handover_fence_or_bound_stands_without_ending_bound() {
        let part = PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        // 1. Handover `Fence` + `BoundMode::Wait` active on `kv_ro` (arena 1).
        sched.apply(Message::Fence(1, vec![(part, u64::MAX)]));
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Wait, bound_tx));
        sched.step();
        let reqs = drain_requests(&mut pool);
        assert!(
            reqs.iter().any(
                |(_, r)| matches!(r, PoolRequest::SetTarget { arena: 1, bytes } if *bytes == part)
            ),
            "BoundMode::Wait must submit SetTarget(1, part): {reqs:?}"
        );
        for (id, req) in reqs {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert!(
            bound_rx.try_recv().is_err(),
            "BoundMode::Wait must remain active after short Resized(2 * part)"
        );

        // Concurrent `ExpandResize(1, 2)` arrives while handover Fence + Wait bound stand.
        let (exp_tx, exp_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::ExpandResize(1, 2, exp_tx));
        assert_eq!(
            exp_rx.try_recv(),
            Ok(None),
            "ExpandResize must reply None while handover Fence/BoundMode::Wait stands"
        );
        assert!(
            bound_rx.try_recv().is_err(),
            "ExpandResize must NOT cancel the active handover BoundMode::Wait with Ended(2)"
        );
        let after_reqs = drain_requests(&mut pool);
        assert!(
            !after_reqs
                .iter()
                .any(|(_, r)| matches!(r, PoolRequest::SetTarget { arena: 1, bytes } if *bytes == 2 * part)),
            "rejected ExpandResize must submit zero SetTarget requests: {after_reqs:?}"
        );

        // Lift fence and finish the Wait bound; also verify unfenced `BoundMode::Compact` is
        // equally protected against `ExpandResize`.
        sched.apply(Message::Fence(1, Vec::new()));
        sched.wake_non_reclaim_bounds();
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            if let PoolRequest::SetTarget { arena: 1, .. } = req {
                push_completion(&mut pool, id, Completion::Resized { bytes: part });
            }
        }
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));

        // Expand back to 2 units now that neither fence nor handover bound stands.
        let (exp_tx2, exp_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::ExpandResize(1, 2, exp_tx2));
        sched.step();
        let reqs2 = drain_requests(&mut pool);
        for (id, req) in reqs2 {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == 2 * part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert_eq!(
            exp_rx2.try_recv(),
            Ok(Some(2)),
            "unfenced ExpandResize with no handover bound must succeed and reply Some(2)"
        );

        // Unfenced `BoundMode::Compact` on arena 1 must also block `ExpandResize`.
        let (cmp_tx, cmp_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, cmp_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        let (exp_tx3, exp_rx3) = crossbeam_channel::bounded(1);
        sched.apply(Message::ExpandResize(1, 2, exp_tx3));
        assert_eq!(
            exp_rx3.try_recv(),
            Ok(None),
            "ExpandResize must reply None while BoundMode::Compact stands"
        );
        assert!(
            cmp_rx.try_recv().is_err(),
            "ExpandResize must NOT end an active BoundMode::Compact"
        );
    }

    /// Regression for `#1480` / `#1483` Bug 2a (`Completion::Returned` and `SwapOut::Done` lost
    /// wakeup deadlock):
    /// when `BoundMode::Wait` (used by `handover::prepare_release_tail`) receives a short
    /// `Resized` because a standing P/D lend pins a shared cached `kv_ro` block (`refs == 2`),
    /// returning that lend (`Completion::Returned`) or swapping it out (`SwapOut` `Done`) drops
    /// `refs` from `2 -> 1` without emitting `Completion::Freed`. Both transitions must wake the
    /// parked `BoundMode::Wait` bound to re-submit `SetTarget` and converge to `Bounded::Reached`.
    #[test]
    fn completion_returned_and_swap_out_wake_wait_bound_without_freed() {
        let part = PAGE;
        let (mut sched, mut pool, _submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        // 1. Park `BoundMode::Wait` on `kv_ro` (arena 1) after initial `SetTarget` stops short at
        //    `2 * part` (pinned by standing lend `OwnerId(99)`).
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Wait, bound_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert!(bound_rx.try_recv().is_err());
        assert!(!sched.resizing(1));
        assert!(drain_requests(&mut pool).is_empty());

        // Deliver `Completion::Returned` with ZERO `Completion::Freed`: `BoundMode::Wait` must
        // immediately re-submit `SetTarget(1, part)` and settle `Bounded::Reached(1)`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Returned {
                owner: storage::runtime::OwnerId(99),
            },
        );
        sched.step();
        let retried = drain_requests(&mut pool);
        let set_target_id = retried
            .iter()
            .find_map(|&(id, ref req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if *bytes == part)
                    .then_some(id)
            })
            .expect("Completion::Returned must re-submit SetTarget for parked BoundMode::Wait");
        push_completion(
            &mut pool,
            set_target_id,
            Completion::Resized { bytes: part },
        );
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));

        // Grow back to 2 units, park a second `BoundMode::Wait`, and verify `swapped_out(...,
        // &Completion::Done)` likewise wakes it without `Completion::Freed`.
        let (r_tx, r_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(1, 2, r_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert_eq!(r_rx.try_recv(), Ok(2));

        let (bound_tx2, bound_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Wait, bound_tx2));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert!(bound_rx2.try_recv().is_err());

        sched.swapped_out(storage::runtime::OwnerId(100), &Completion::Done);
        sched.step();
        let retried2 = drain_requests(&mut pool);
        let set_target_id2 = retried2
            .iter()
            .find_map(|&(id, ref req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if *bytes == part)
                    .then_some(id)
            })
            .expect("SwapOut Done must re-submit SetTarget for parked BoundMode::Wait");
        push_completion(
            &mut pool,
            set_target_id2,
            Completion::Resized { bytes: part },
        );
        sched.step();
        assert_eq!(bound_rx2.try_recv(), Ok(Bounded::Reached(1)));
    }

    /// Regression for `#1480` / `#1483` Bug 2b & 2c:
    /// 1. `Message::Holders` (`Scheduler::segment_holders`) must report a running request whose
    ///    `Request::Commit` batch is still in flight in `blocks.publishes` when `cached_blocks`
    ///    already resolves that block in the tail segment (before `publish.learned()` populates
    ///    `entry.binding.shared`).
    /// 2. A `BoundMode::Wait` bound on dual-arena `kv_ro` started while a pre-bound publish is in
    ///    flight must re-submit `SetTarget` as soon as `pre_bound_publish_before` drains.
    #[test]
    fn wait_bound_reprobes_on_pre_bound_publish_drain_and_segment_holders_tracks_in_flight_publish()
    {
        let part = PAGE;
        let (mut sched, mut pool, submitted, stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);
        sched.policy.budget.prefix_caching = true;

        // Occupy `kv_ro` (arena 1) page 1 (`offset = PAGE`, `owner = None` shared/publish page).
        let held_pages = vec![
            storage::runtime::Page {
                arena: 1,
                offset: 0,
                bytes: PAGE,
            },
            storage::runtime::Page {
                arena: 1,
                offset: PAGE,
                bytes: PAGE,
            },
        ];
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(held_pages),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Start a running request (`req 7`) with a `CacheResume` key and leave its `Request::Commit`
        // unanswered in `sched.blocks.publishes`.
        let mut req = gen_request(7, vec![42u32; 24]);
        if let proto::request::Request::Generation(ref mut body) = req {
            body.max_und_tokens = 4;
            body.cache.resume = Some(proto::request::CacheResume {
                epoch: 1,
                request_id: 7,
                num_computed_tokens: 0,
            });
        }
        sched.apply(Message::AddRequest(
            req,
            NonZeroU32::new(16).unwrap(),
            Vec::new(),
        ));
        let batch = loop {
            sched.step();
            if let Some(batch) = submitted.lock().unwrap().pop() {
                break batch;
            }
            for (id, req) in drain_requests(&mut pool) {
                match req {
                    PoolRequest::Attach { .. } => {
                        push_completion(&mut pool, id, Completion::Attached { slot: 0 });
                    }
                    PoolRequest::Grow { items, .. } => {
                        for (owner, reaches) in items {
                            let through = reaches.iter().map(|&(_, t)| t).max().unwrap_or(0);
                            let blocks = reaches
                                .iter()
                                .flat_map(|&(class, through)| {
                                    (0..through).map(move |at| {
                                        (
                                            class,
                                            at,
                                            vec![Page {
                                                arena: 0,
                                                offset: u64::from(at) * PAGE,
                                                bytes: PAGE,
                                            }],
                                        )
                                    })
                                })
                                .collect();
                            push_completion(
                                &mut pool,
                                id,
                                Completion::Place {
                                    owner,
                                    through,
                                    blocks,
                                },
                            );
                        }
                    }
                    _ => {}
                }
            }
        };
        sched.apply(Message::Output(
            batch,
            Ok(BatchOutput {
                calls: vec![CallOutput {
                    status: CallStatus::Ok,
                    error_code: None,
                    error_message: None,
                    tokens: vec![99],
                    committed: 24,
                    token_logprobs: Vec::new(),
                    prompt_logprobs: Vec::new(),
                    media_output: None,
                }],
                timing: TimingCounters::default(),
                forward_stats: None,
            }),
        ));
        sched.step();
        flush_stamped(&mut sched, &stamped);
        sched.pair.post().unwrap();
        let (commit_id, commit_key, commit_class) = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Commit { key, class, .. } => Some((id, key, class)),
                _ => None,
            })
            .expect("prefill crossing block boundary must submit Request::Commit");
        assert!(!sched.blocks.publishes.is_empty());

        // 1. Bug 2c: `Message::Holders` must report `req 7` while its publish is still in flight
        //    in `blocks.publishes` (not yet in `entry.binding.shared`).
        let cached: Arc<[storage::protocol::CachedBlock]> =
            Arc::from([storage::protocol::CachedBlock {
                group: GroupId(0),
                class: commit_class,
                key: commit_key,
                hosted: false,
                offset: PAGE,
            }]);
        let (h_tx, h_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Holders(1, vec![PAGE], cached, h_tx));
        let found = h_rx.try_recv().expect("Message::Holders answers at once");
        assert_eq!(
            found[0].holders,
            vec![(
                storage::protocol::RequestKey {
                    origin: 1,
                    request: 7,
                },
                false,
            )],
            "segment_holders must include running requests whose Publish batch is still in flight"
        );

        // 2. Bug 2b: start `BoundMode::Wait` on `kv_ro` while the pre-bound publish is in flight.
        //    Initial `SetTarget` stops short at `2 * part`; completing `commit_id` must drain
        //    `pre_bound_publish_before` and immediately re-submit `SetTarget(1, part)`.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Wait, bound_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert!(bound_rx.try_recv().is_err());

        push_completion(&mut pool, commit_id, Completion::Committed);
        sched.step();
        let retried = drain_requests(&mut pool);
        let retry_id = retried
            .iter()
            .find_map(|&(id, ref req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if *bytes == part)
                    .then_some(id)
            })
            .expect(
                "draining pre_bound_publish_before must re-submit SetTarget for BoundMode::Wait",
            );
        push_completion(&mut pool, retry_id, Completion::Resized { bytes: part });
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));
    }

    /// Regression for `DonorPinned` bug 1 (`f22a` `arena=6` 63s silence):
    /// 1. When `kv_ro` is `DonorPinned` after `BoundMode::Compact` answered `Bounded::Held`,
    ///    `Completion::Fixed { fixed: false }` on a page BELOW the held bound must NOT spuriously
    ///    clear `donor_pinned`, whereas `Completion::Fixed { fixed: false }` on a tail page PAST
    ///    the held bound (e.g. a cross-arena `Publish` destination transitioning from
    ///    `Hold::Moving` to evictable `Hold::Live`) MUST clear `donor_pinned` and immediately
    ///    unlock `RoToRw` expansion.
    /// 2. While a `BoundMode::Compact` bound is active on `kv_ro`, `Completion::Fixed { fixed: false }`
    ///    on a tail page past `bound.bytes` must immediately re-submit `Request::SetTarget` without
    ///    requiring `Completion::Freed` and converge to `Bounded::Reached`.
    #[test]
    fn completion_fixed_false_on_tail_unpins_donor_and_wakes_compact_bound() {
        let part = PAGE;
        let (mut sched, mut pool, submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        let low_page = storage::runtime::Page {
            arena: 1,
            offset: 0,
            bytes: PAGE,
        };
        let tail_page = storage::runtime::Page {
            arena: 1,
            offset: PAGE,
            bytes: PAGE,
        };
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(vec![low_page, tail_page]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Start a `RoToRw` expansion flight, drive `BoundMode::Compact` on `kv_ro` (arena 1) to
        // `Bounded::Held`, and latch `DonorPinned` via `CancelExpand { donor_pinned: true }`.
        assert!(sched.expand_arena(0, PAGE));
        let flight_id = sched
            .arenas
            .expand
            .active_flight_id(0)
            .expect("RoToRw expansion flight must be active");
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        let _ = submitted.lock().unwrap().drain(..);
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        assert!(matches!(bound_rx.try_recv(), Ok(Bounded::Held { .. })));

        sched.apply(Message::CancelExpand {
            target: 0,
            flight_id: crate::scheduler::ExpandFlightId::Policy(flight_id),
            free_units: None,
            donor_pinned: true,
        });
        sched.step();
        assert!(
            sched.arenas.expand.donor_pinned(1),
            "CancelExpand must latch donor_pinned(1)"
        );

        // Below-bound `Completion::Fixed(false)` must NOT spuriously clear `donor_pinned(1)`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![low_page],
                fixed: false,
            },
        );
        sched.step();
        assert!(
            sched.arenas.expand.donor_pinned(1),
            "below-bound Completion::Fixed(false) must not clear donor_pinned(1)"
        );

        // Past-bound `Completion::Fixed(false)` MUST clear `donor_pinned(1)` and allow expansion.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![tail_page],
                fixed: false,
            },
        );
        sched.step();
        assert!(
            !sched.arenas.expand.donor_pinned(1),
            "past-bound Completion::Fixed(false) must clear donor_pinned(1)"
        );
        assert!(
            sched.expand_arena(0, PAGE),
            "clearing donor_pinned via Completion::Fixed(false) must unlock RoToRw expansion"
        );

        // Part 2: an active `BoundMode::Compact` bound whose tail page is fixed must immediately
        // re-submit `SetTarget` when `Completion::Fixed { fixed: false }` arrives (without
        // `Completion::Freed`) and settle `Bounded::Reached(1)`.
        sched.groups[0].in_flight = 0;
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![tail_page],
                fixed: true,
            },
        );
        sched.step();
        let (bound_tx2, bound_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx2));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        let _ = drain_requests(&mut pool);
        assert!(bound_rx2.try_recv().is_err());

        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![tail_page],
                fixed: false,
            },
        );
        sched.step();
        let retry_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if bytes == part)
                    .then_some(id)
            })
            .expect(
                "Completion::Fixed(false) on tail must re-submit SetTarget for BoundMode::Compact",
            );
        push_completion(&mut pool, retry_id, Completion::Resized { bytes: part });
        sched.step();
        assert_eq!(bound_rx2.try_recv(), Ok(Bounded::Reached(1)));
    }

    /// Regression for `DonorPinned` bugs 2 & 4 (pre-bound cross-arena `Publish` moves + carrier
    /// expedition + no `held_ends` / cross-session `Fixed(true)` deadlock):
    /// 1. A cross-arena `Completion::Move` (`kv_rw -> kv_ro`) emitted BEFORE `begin_bound` (and
    ///    already popped from `Pair.moves`) must keep `BoundMode::Compact` out of premature
    ///    `Probing -> Bounded::Held`, expedite a non-urgent carrier (`pending_carrier == Some(false)`),
    ///    re-submit `SetTarget` strictly behind `Request::Moved`, and converge to `Bounded::Reached`
    ///    once `Completion::Fixed(false)` unfixes the destination.
    /// 2. If `Request::Moved` was parked in `BufferPool` `held_ends` by an external cross-epoch
    ///    drain lend, the post-`Moved` `SetTarget` returning short clears the move from blocking
    ///    `Compact` so it probes and settles `Bounded::Held` immediately with zero deadlock.
    /// 3. A post-`Moved` `Completion::Fixed { fixed: true }` (cross-session pin) prunes the
    ///    settled publish entry cleanly.
    #[test]
    fn compact_bound_tracks_pre_bound_cross_arena_publish_move_and_avoids_held_end_deadlock() {
        let part = PAGE;
        let (mut sched, mut pool, submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        let src_page = storage::runtime::Page {
            arena: 0,
            offset: 0,
            bytes: PAGE,
        };
        let dst_tail = storage::runtime::Page {
            arena: 1,
            offset: PAGE,
            bytes: PAGE,
        };
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(vec![
                    storage::runtime::Page {
                        arena: 1,
                        offset: 0,
                        bytes: PAGE,
                    },
                    dst_tail,
                ]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Emit a pre-bound cross-arena `Publish` move (`kv_rw -> kv_ro` tail); `step()` pops it
        // onto a carrier batch (`!pair.has_moves()`), and we simulate a non-urgent pending carrier
        // (`pending_carrier == Some(false)`) to also verify carrier expedition.
        use hlse_core::Machine as _;
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 77,
                page: src_page,
                to: storage::runtime::Location::Page(dst_tail),
                after: Vec::new(),
            },
        );
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![dst_tail],
                fixed: true,
            },
        );
        sched.step();
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: Vec::new(),
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        assert!(!sched.pair.has_moves());
        sched
            .control
            .take(hlse_core::serving::ControlInput::MarkCarrier {
                group: 0,
                urgent: false,
            });
        while sched.control.next().is_some() {}
        assert_eq!(sched.control.pending_carrier(0), Some(false));
        let _ = submitted.lock().unwrap().drain(..);

        // Start `BoundMode::Compact` on `kv_ro` (arena 1): initial `SetTarget` returns short.
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        // `advance_compact_bounds` must expedite the non-urgent carrier for move 77 without
        // entering `Probing` or answering `Bounded::Held`.
        sched.step();
        assert!(
            !submitted.lock().unwrap().is_empty(),
            "Compact bound must expedite non-urgent carrier for pending cross-arena publish move"
        );
        let _ = submitted.lock().unwrap().drain(..);
        assert!(bound_rx.try_recv().is_err());

        // Even if an empty periodic `migrate(&[])` upcall fires while move 77 is still executing,
        // `Compact` must NOT answer `Bounded::Held`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);
        assert!(
            bound_rx.try_recv().is_err(),
            "Compact must not answer Held while pre-bound cross-arena publish move is executing"
        );

        // Worker finishes move 77 (`Request::Moved`): `Compact` immediately re-submits `SetTarget`
        // strictly behind `Request::Moved` on `Lane::Hot`.
        sched.apply(Message::Submit(vec![PoolRequest::Moved {
            id: 77,
            ok: true,
            after: Vec::new(),
        }]));
        sched.step();
        let post_moved_id = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if bytes == part)
                    .then_some(id)
            })
            .expect("Request::Moved for tail publish must immediately retry SetTarget");
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![dst_tail],
                fixed: false,
            },
        );
        push_completion(
            &mut pool,
            post_moved_id,
            Completion::Resized { bytes: part },
        );
        sched.step();
        assert_eq!(bound_rx.try_recv(), Ok(Bounded::Reached(1)));

        // Part 2: no deadlock when `Request::Moved` is parked in `held_ends` behind an external
        // cross-epoch drain lend. Grow `kv_ro` back to 2 units first.
        sched.groups[0].in_flight = 0;
        let (r_tx, r_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Resize(1, 2, r_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        assert_eq!(r_rx.try_recv(), Ok(2));

        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 78,
                page: src_page,
                to: storage::runtime::Location::Page(dst_tail),
                after: Vec::new(),
            },
        );
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![dst_tail],
                fixed: true,
            },
        );
        sched.step();
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: Vec::new(),
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }

        let (bound_tx2, bound_rx2) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx2));
        sched.step();
        // Leave initial `SetTarget #1` in flight while `Request::Moved(78)` arrives: `SetTarget #1`
        // returning short MUST NOT falsely mark move 78 as `resized_after_moved`.
        let st1 = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Lease { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                    None
                }
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => Some(id),
                _ => None,
            })
            .expect("initial SetTarget #1 submitted");
        sched.apply(Message::Submit(vec![PoolRequest::Moved {
            id: 78,
            ok: true,
            after: Vec::new(),
        }]));
        push_completion(&mut pool, st1, Completion::Resized { bytes: 2 * part });
        sched.step();
        assert!(
            sched.arenas.in_flight_publishes.has_pending_past(1, part),
            "pre-Moved SetTarget #1 returning short must not clear pending tail publish"
        );
        let st2 = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if bytes == part)
                    .then_some(id)
            })
            .expect("post-Moved SetTarget #2 must be submitted");
        // Post-`Moved` `SetTarget #2` returns short WITHOUT `Completion::Fixed(false)`: proves
        // move 78 is parked in `held_ends`, so `Compact` must probe and answer `Bounded::Held`
        // rather than deadlocking.
        push_completion(&mut pool, st2, Completion::Resized { bytes: 2 * part });
        sched.step();
        assert!(
            !sched.arenas.in_flight_publishes.has_pending_past(1, part),
            "post-Moved SetTarget #2 returning short must mark parked publish resized_after_moved"
        );
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 3,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        assert!(
            matches!(bound_rx2.try_recv(), Ok(Bounded::Held { .. })),
            "Compact must settle Bounded::Held with zero deadlock when publish is parked in held_ends"
        );

        // Part 3: post-`Moved` `Completion::Fixed { fixed: true }` (cross-session pin) prunes entry.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 79,
                page: src_page,
                to: storage::runtime::Location::Page(dst_tail),
                after: Vec::new(),
            },
        );
        sched.step();
        for batch in std::mem::take(&mut *submitted.lock().unwrap()) {
            sched.apply(Message::Output(
                batch,
                Ok(BatchOutput {
                    calls: Vec::new(),
                    timing: TimingCounters::default(),
                    forward_stats: None,
                }),
            ));
        }
        sched.apply(Message::Submit(vec![PoolRequest::Moved {
            id: 79,
            ok: true,
            after: Vec::new(),
        }]));
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![dst_tail],
                fixed: true,
            },
        );
        sched.step();
        assert!(
            !sched.arenas.in_flight_publishes.has_pending_past(1, part),
            "post-Moved Completion::Fixed(true) must prune settled publish entry"
        );
    }

    /// Regression for `DonorPinned` bug 3 (`f22a` `arena=9` `scheduler=2` same-epoch P/D lends):
    /// `BoundMode::Compact` on `kv_ro` must submit its initial `SetTarget` immediately (so
    /// unrelated below-bound lends never delay shrinking), snapshot pre-bound same-epoch non-drain
    /// `handoff.standing` lends once into `waiting_lends` to avoid premature `Bounded::Held`,
    /// ignore cross-epoch `drain == true` lends (no AB-BA deadlock) and post-bound lends (no
    /// starvation), and settle once the snapshotted pre-bound lends return.
    #[test]
    fn compact_bound_waits_once_for_same_epoch_standing_lends_ignoring_post_bound_and_drain_lends()
    {
        let part = PAGE;
        let (mut sched, mut pool, submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        let ro_pages = vec![
            storage::runtime::Page {
                arena: 1,
                offset: 0,
                bytes: PAGE,
            },
            storage::runtime::Page {
                arena: 1,
                offset: PAGE,
                bytes: PAGE,
            },
        ];
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(ro_pages),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        let pre_lend = storage::runtime::OwnerId(501);
        let drain_lend = storage::runtime::OwnerId(502);
        let post_lend = storage::runtime::OwnerId(503);
        sched.handoff.standing.insert(
            pre_lend,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(501),
                home: 0,
                drain: false,
                detaching: false,
            },
        );
        sched.handoff.standing.insert(
            drain_lend,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(502),
                home: 0,
                drain: true,
                detaching: false,
            },
        );

        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx));
        sched.step();
        // Initial `SetTarget` must fire immediately (not blocked behind `waiting_lends`).
        let first_st = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| match req {
                PoolRequest::Lease { .. } => {
                    push_completion(&mut pool, id, Completion::Done);
                    None
                }
                PoolRequest::SetTarget { arena: 1, bytes } if bytes == part => Some(id),
                _ => None,
            })
            .expect("Compact must submit initial SetTarget immediately even with standing lends");
        push_completion(&mut pool, first_st, Completion::Resized { bytes: 2 * part });

        // Insert a post-bound same-epoch lend after `begin_bound`.
        sched.handoff.standing.insert(
            post_lend,
            crate::scheduler::handoff::StandingLend {
                request: proto::request::RequestId(503),
                home: 0,
                drain: false,
                detaching: false,
            },
        );
        let _ = submitted.lock().unwrap().drain(..);
        sched.step();
        assert_eq!(
            submitted.lock().unwrap().len(),
            0,
            "Compact must wait for pre-bound same-epoch standing lend without probing"
        );
        assert!(bound_rx.try_recv().is_err());

        // Return ONLY `pre_lend` while `drain_lend` (drain=true) and `post_lend` (post-bound)
        // remain standing: `Compact` must immediately retry `SetTarget`, and when that still
        // returns short it must NOT wait on `drain_lend` or `post_lend` — it probes and settles.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Returned { owner: pre_lend },
        );
        sched.step();
        let retry_st = drain_requests(&mut pool)
            .into_iter()
            .find_map(|(id, req)| {
                matches!(req, PoolRequest::SetTarget { arena: 1, bytes } if bytes == part)
                    .then_some(id)
            })
            .expect("returning pre-bound standing lend must immediately retry SetTarget");
        push_completion(&mut pool, retry_st, Completion::Resized { bytes: 2 * part });
        sched.step();
        assert!(
            !submitted.lock().unwrap().is_empty(),
            "once pre-bound lends return, Compact must launch probe without waiting on drain/post-bound lends"
        );
        let _ = submitted.lock().unwrap().drain(..);
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        assert!(
            matches!(bound_rx.try_recv(), Ok(Bounded::Held { .. })),
            "Compact must settle Held without starving on post-bound or AB-BA deadlocking on drain lends"
        );
    }

    /// Regression for `DonorPinned` bug 5 (`dual_donor_releasing_for_group`):
    /// while `kv_ro` is `DonorPinned`, an active cross-arena `Publish` move targeting `kv_ro`'s
    /// held tail (`dst.end() > compact_held[ro].0`) must make `dual_donor_releasing_for_group`
    /// return `true` (so an `alone` shortage on `kv_rw` defers cleanly rather than failing with
    /// `Cause::Size`), while a below-bound publish or a publish already proved parked in
    /// `held_ends` (`resized_after_moved`) must return `false`.
    #[test]
    fn dual_donor_releasing_reflects_pending_tail_cross_arena_publish_only() {
        let part = PAGE;
        let (mut sched, mut pool, submitted, _stamped) = make_dual_scheduler(8, 2);
        finish_initial_listing(&mut sched, &mut pool);

        let src_page = storage::runtime::Page {
            arena: 0,
            offset: 0,
            bytes: PAGE,
        };
        let low_ro = storage::runtime::Page {
            arena: 1,
            offset: 0,
            bytes: PAGE,
        };
        let tail_ro = storage::runtime::Page {
            arena: 1,
            offset: PAGE,
            bytes: PAGE,
        };
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 1,
                migrate: false,
                arena: Some(1),
                demands: Vec::new(),
                held: Some(vec![low_ro, tail_ro]),
            },
        );
        sched.step();
        let _ = drain_requests(&mut pool);

        // Latch `DonorPinned` on `kv_ro` (`arena = 1`, `compact_held[1] = (PAGE, seq)`).
        assert!(sched.expand_arena(0, PAGE));
        let flight_id = sched.arenas.expand.active_flight_id(0).unwrap();
        let (bound_tx, bound_rx) = crossbeam_channel::bounded(1);
        sched.apply(Message::Bound(1, 1, None, BoundMode::Compact, bound_tx));
        sched.step();
        for (id, req) in drain_requests(&mut pool) {
            match req {
                PoolRequest::Lease { .. } => push_completion(&mut pool, id, Completion::Done),
                PoolRequest::SetTarget { arena: 1, .. } => {
                    push_completion(&mut pool, id, Completion::Resized { bytes: 2 * part });
                }
                _ => {}
            }
        }
        sched.step();
        let _ = submitted.lock().unwrap().drain(..);
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Upcall {
                question: 2,
                migrate: true,
                arena: Some(1),
                demands: Vec::new(),
                held: None,
            },
        );
        sched.step();
        assert!(matches!(bound_rx.try_recv(), Ok(Bounded::Held { .. })));
        sched.apply(Message::CancelExpand {
            target: 0,
            flight_id: crate::scheduler::ExpandFlightId::Policy(flight_id),
            free_units: None,
            donor_pinned: true,
        });
        sched.step();
        assert!(sched.arenas.expand.donor_pinned(1));
        assert!(
            !sched.dual_donor_releasing_for_group(0),
            "idle DonorPinned kv_ro with no active readers or publishes must not report releasing"
        );

        // A below-bound cross-arena publish (`dst = low_ro <= held_bound`) must NOT report releasing.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 87,
                page: src_page,
                to: storage::runtime::Location::Page(low_ro),
                after: Vec::new(),
            },
        );
        sched.step();
        assert!(
            !sched.dual_donor_releasing_for_group(0),
            "below-bound cross-arena publish must not mark DonorPinned kv_ro as releasing"
        );

        // A tail cross-arena publish (`dst = tail_ro > held_bound`) MUST report releasing.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Move {
                id: 88,
                page: src_page,
                to: storage::runtime::Location::Page(tail_ro),
                after: Vec::new(),
            },
        );
        sched.step();
        assert!(
            sched.dual_donor_releasing_for_group(0),
            "active tail cross-arena publish into DonorPinned kv_ro must report releasing"
        );

        // Once the publish unfixes (`Completion::Fixed(false)`), `donor_pinned(1)` clears and
        // `dual_donor_releasing_for_group(0)` returns `false`.
        push_completion(
            &mut pool,
            PoolRequestId(0),
            Completion::Fixed {
                pages: vec![tail_ro],
                fixed: false,
            },
        );
        sched.step();
        assert!(!sched.arenas.expand.donor_pinned(1));
        assert!(!sched.dual_donor_releasing_for_group(0));
    }
}
