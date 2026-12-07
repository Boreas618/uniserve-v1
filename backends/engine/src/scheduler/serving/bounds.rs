//! Bounds (`Message::Bound`): a region's quota lowered below pages it still holds, as the engine
//! does when it gives back the tail of its KV cache to make room (`process::operations`).
//!
//! The buffer pool takes a lower quota of an arena only once no page it holds reaches past it
//! (`Request::Resize`). A bound therefore waits for the region to get there, and keeps the bound
//! as the region's quota meanwhile: the allocator is stated the bound as the arena's bytes and
//! places no new page past it, and the scheduler admits requests within it
//! ([`super::allocator::Allocator::bound`]). The pages past the bound leave as the requests that
//! hold them end; a `Resize` to the bound is asked of the pool once the places the allocator host
//! knows end within it, again after each `Freed` the pool sends while it refuses, and never while
//! another resize of the arena is unanswered.
//!
//! A bound evicts the cached blocks that lie past it and nothing else. The pool's shrink of an
//! arena first evicts every cached block with a page past the new end that only its cache holds
//! (`Request::Resize`), so the `Resize` is asked as soon as no running request owns a place past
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
//! A cached block past the bound that a running request maps is no page of that request's: the
//! block's pages are its publisher's, long ended, and no shrink evicts it while a request holds
//! it. A block every request maps (a prompt prefix all requests share) is held as long as
//! requests keep arriving. So while a bound is outstanding, a request its group admits reads no
//! cached block (`Arrival::skip_reading_prefix_cache`) and computes its prompt within the bound;
//! the requests that held a place when the bound began are the only ones that may map such a
//! block, and the shrink is asked once the last of them ended.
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
//! bytes that only its cache held as it took the shrink (`Request::Resize`), so no admission maps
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
//! A bound that yields (a generation update's room, which the update cannot wait out) does not
//! wait for the requests that hold pages past it to end: it has them give way at once, their KV
//! kept in the host tier. Every published block the host tier holds no copy of is stored there
//! first, and once those stores ended the requests are preempted ([`Scheduler::preempt_yielding`]):
//! their pages are released, their published blocks evicted from the device behind the stores,
//! and each resumes later from the host tier's copies ([`Scheduler::readmit`]), recomputing only
//! what no published block held (the positions past its last whole block, and what it published
//! after the stores began). The requests that hold pages past the bound are the running requests
//! that own places there, and, while a cached block lies there, every request that held a place
//! as the bound began (the only ones that may map it). A region whose classes have no host tier,
//! or a store that failed, keeps the requests running and answers the bound at once
//! ([`Bounded::Unkept`]): a yield never discards a request's KV.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crossbeam_channel::Sender;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, OwnerId};

use super::super::types::{Bounded, TailState};
use super::super::{Owed, Scheduler};

/// A bound the scheduler waits for its region to reach.
pub(in crate::scheduler) struct Bound {
    /// The region's arena, by the pool's number.
    pub(in crate::scheduler) arena: u32,
    /// The bound in bytes: units of the arena's part bytes.
    bytes: u64,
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
    /// The requests that held a place when the bound began and still run: they may map cached
    /// blocks past the bound, which no request admitted since maps. Once the last left, the
    /// shrink may evict every cached block past the bound.
    mapping: BTreeSet<RequestId>,
    /// While the requests holding pages past the bound are to give way (a yielding bound), the
    /// host-tier stores they wait for, and whether one of them failed; `None` for a bound that
    /// waits for its requests, and once they gave way.
    keeping: Option<(HashSet<Key>, bool)>,
}

impl Scheduler {
    /// `Message::InspectTail`: inspects occupancy past `units` on `region`, classifying the
    /// authoritative unheld tail keys reported by the buffer pool into per-class counts so
    /// switch-time reclaim sizes temporary host registration strictly to the tail.
    pub(in crate::scheduler) fn inspect_tail(
        &self,
        region: u8,
        units: u32,
        unheld_keys: &[Key],
        reply: Sender<TailState>,
    ) {
        let arena = u32::from(region);
        let part = self.part(arena);
        let bytes = u64::from(units).saturating_mul(part);
        let (reach_bytes, _) = self.allocator.reach(arena);
        let reach = u32::try_from(reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let running = self.running_owners();
        let running_reach_bytes = self
            .allocator
            .running_owner_reach(arena, |owner| running.contains_key(owner));
        let running_reach = u32::try_from(running_reach_bytes.div_ceil(part)).unwrap_or(u32::MAX);
        let (_, owners) = self.allocator.past(arena, bytes);
        let past_running: BTreeSet<RequestId> = owners
            .iter()
            .filter_map(|owner| running.get(owner).copied())
            .collect();
        let past_unowned = self
            .allocator
            .past_unowned(arena, bytes, |owner| running.contains_key(owner));

        let unheld_set: HashSet<Key> = unheld_keys.iter().copied().collect();
        let mut tail_by_class: Vec<u32> = Vec::new();
        let mut hosted_by_class: Vec<u32> = Vec::new();
        let mut resident_by_class: Vec<u32> = Vec::new();
        let mut seen_resident: HashSet<Key> = HashSet::new();
        let mut seen_tail: HashSet<Key> = HashSet::new();
        let mut hosted_set: HashSet<Key> = HashSet::new();
        let contexts = self.serving.contexts();
        for (digest, shared) in contexts.tier_blocks() {
            let key = Key(digest.0);
            if hosted_set.insert(key)
                && let Some(&class) = self.contexts.get(shared.ctx)
            {
                let idx = usize::from(class);
                if hosted_by_class.len() <= idx {
                    hosted_by_class.resize(idx + 1, 0);
                }
                hosted_by_class[idx] = hosted_by_class[idx].saturating_add(1);
            }
        }
        for group in 0..self.groups.len() {
            for (digest, shared) in contexts.shared_blocks(group) {
                if shared.id.is_none() {
                    continue;
                }
                let Some(&class) = self.contexts.get(shared.ctx) else {
                    continue;
                };
                let key = Key(digest.0);
                let idx = usize::from(class);
                if seen_resident.insert(key) {
                    if resident_by_class.len() <= idx {
                        resident_by_class.resize(idx + 1, 0);
                    }
                    resident_by_class[idx] = resident_by_class[idx].saturating_add(1);
                }
                if unheld_set.contains(&key)
                    && !hosted_set.contains(&key)
                    && contexts.holder_count(group, &digest) == 0
                    && seen_tail.insert(key)
                {
                    if tail_by_class.len() <= idx {
                        tail_by_class.resize(idx + 1, 0);
                    }
                    tail_by_class[idx] = tail_by_class[idx].saturating_add(1);
                }
            }
        }
        let import_bytes: u64 = self
            .importing
            .values()
            .filter_map(|imp| imp.needs.get(&arena).copied())
            .fold(0u64, u64::saturating_add);
        let shortage_bytes = self.rw_shortage_bytes.get(&arena).copied().unwrap_or(0);
        let pending_demand =
            u32::try_from(import_bytes.max(shortage_bytes).div_ceil(part)).unwrap_or(u32::MAX);
        let _ = reply.send(TailState {
            reach,
            running_reach,
            past_unowned,
            past_running: past_running.len(),
            tail_by_class,
            hosted_by_class,
            resident_by_class,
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
        deadline: Instant,
        yields: bool,
        reply: Sender<Bounded>,
    ) {
        let arena = u32::from(region);
        self.end_bounds(Some(arena));
        let part = self.part_bytes.get(&arena).copied().unwrap_or(0);
        let bytes = u64::from(units).saturating_mul(part);
        let (_, holds) = self.allocator.usage(arena);
        if holds <= bytes {
            let _ = reply.send(Bounded::Reached(self.units_of(arena, holds)));
            return;
        }

        // The arena's ledger is leased to one queue pair at a time, as for a `Resize`: the
        // engine that bounds the region places its pages.
        if self.context_arenas().contains(&arena) {
            self.pair.submit(runtime::Request::Lease { arena });
        }
        self.begin_bound(arena, bytes, deadline, reply);
        if yields {
            self.begin_yield(arena);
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
        // The pool has just refused the shrink: it is asked again once places were freed since.
        self.bounds.push(Bound {
            arena,
            bytes,
            deadline: None,
            reply: None,
            freed: false,
            mapping: BTreeSet::new(),
            keeping: None,
        });
        self.sync_expand_bound(arena);
    }

    /// Bounds the allocator of arena `arena` to `bytes` for a `Message::Bound` answered on
    /// `reply`, at `deadline` at the latest, and moves the bound toward its region
    /// ([`Self::approach_bounds`]). The pool's `evict_past` evicts unheld cached blocks past
    /// `bytes` atomically on `Request::Resize`.
    fn begin_bound(&mut self, arena: u32, bytes: u64, deadline: Instant, reply: Sender<Bounded>) {
        self.allocator.bound(arena, Some(bytes));
        let mapping = self.running_owners().into_values().collect();
        self.bounds.push(Bound {
            arena,
            bytes,
            deadline: Some(deadline),
            reply: Some(reply),
            freed: true,
            mapping,
            keeping: None,
        });
        self.sync_expand_bound(arena);
        self.approach_bounds(Some(&[]));
    }

    /// Has the running requests that hold pages past the bound of `arena` give way: the
    /// published blocks the host tier holds no copy of are stored there, and once those stores
    /// ended the requests are preempted ([`Self::yield_kept`]). A region whose classes have no
    /// host tier answers the bound as unkept, its requests left running.
    fn begin_yield(&mut self, arena: u32) {
        let running = self.running_owners();
        let Some(bound) = self.bounds.iter().find(|bound| bound.arena == arena) else {
            return;
        };
        let holders = self.holders(bound, &running);
        if holders.is_empty() {
            // Only cached blocks no request maps lie past the bound: the shrink evicts them.
            return;
        }
        if self.hosted.is_empty() && self.switch_hosted.is_empty() {
            self.unkept(arena, holders.len());
            return;
        }
        let keys = self.store_published();
        if let Some(bound) = self.bounds.iter_mut().find(|bound| bound.arena == arena) {
            bound.keeping = Some((keys, false));
        }
        self.yield_kept();
    }

    /// The running requests that hold pages past `bound`: those that own places past it and,
    /// while places no running request owns lie there (cached blocks), every request that held a
    /// place as the bound began, which alone may map them.
    fn holders(&self, bound: &Bound, running: &HashMap<OwnerId, RequestId>) -> BTreeSet<RequestId> {
        let (_, owners) = self.allocator.past(bound.arena, bound.bytes);
        let mut holders: BTreeSet<RequestId> = owners
            .iter()
            .filter_map(|owner| running.get(owner).copied())
            .collect();
        let cached = self
            .allocator
            .past_unowned(bound.arena, bound.bytes, |owner| {
                running.contains_key(owner)
            });
        if cached > 0 {
            let requests: BTreeSet<RequestId> = running.values().copied().collect();
            holders.extend(bound.mapping.intersection(&requests).copied());
        }
        holders
    }

    /// The host-tier store of `key` ended, `failed` or with the host holding its copy: the yields
    /// that wait for it no longer do ([`Self::yield_kept`] then acts on those that wait for none).
    pub(in crate::scheduler) fn bounds_stored(&mut self, key: &Key, failed: bool) {
        for bound in &mut self.bounds {
            if let Some((keys, failure)) = bound.keeping.as_mut()
                && keys.remove(key)
            {
                *failure |= failed;
            }
        }
    }

    /// Makes the requests of every yield whose stores all ended give way
    /// ([`Self::preempt_yielding`] preempts each once its steps in flight ended), or answers the
    /// bound as unkept when one of the stores failed.
    pub(in crate::scheduler) fn yield_kept(&mut self) {
        let running = self.running_owners();
        let mut unkept = Vec::new();
        for index in 0..self.bounds.len() {
            let Some((keys, failed)) = &self.bounds[index].keeping else {
                continue;
            };
            if !keys.is_empty() {
                continue;
            }
            let failed = *failed;
            let holders = self.holders(&self.bounds[index], &running);
            self.bounds[index].keeping = None;
            if failed {
                unkept.push((self.bounds[index].arena, holders.len()));
                continue;
            }
            tracing::info!(
                arena = self.bounds[index].arena,
                requests = holders.len(),
                "the requests past a bound give way, their KV kept in the host tier"
            );
            self.yielding.extend(holders);
        }
        for (arena, requests) in unkept {
            self.unkept(arena, requests);
        }
    }

    /// Ends the bound of `arena` as unkept ([`Bounded::Unkept`]): `requests` running requests hold
    /// pages past it and the host tier cannot keep their KV.
    fn unkept(&mut self, arena: u32, requests: usize) {
        let Some(position) = self.bounds.iter().position(|bound| bound.arena == arena) else {
            return;
        };
        let bound = self.bounds.remove(position);
        self.sync_expand_bound(arena);
        self.allocator.bound(arena, None);
        // A yielding bound is a `Message::Bound`'s, which always has a reply.
        if let Some(reply) = bound.reply {
            let _ = reply.send(Bounded::Unkept { requests });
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
        if self.bounds.is_empty() {
            return;
        }
        let running = self.running_owners();
        for index in 0..self.bounds.len() {
            let (arena, bytes, is_bound) = (
                self.bounds[index].arena,
                self.bounds[index].bytes,
                self.bounds[index].reply.is_some(),
            );
            let freed_relevant = match freed {
                None => true,
                Some(pages) if is_bound => pages
                    .iter()
                    .any(|p| p.arena == arena && p.offset.saturating_add(p.bytes) > bytes),
                Some(pages) => !pages.is_empty(),
            };
            self.bounds[index].freed |= freed_relevant;

            // A running request's own page past the bound leaves only as the request ends or gives
            // way; every other place past it is a cached block or another holder's page. Submit
            // `Request::Resize` immediately without waiting for unrelated running requests to end:
            // `BufferPool::evict_past` only evicts unheld cached blocks (`refs == 1`, Verus-proven
            // `held_eq`) and preserves every block still held by a running request.
            let (past, owners) = self.allocator.past(arena, bytes);
            if owners.iter().any(|owner| running.contains_key(owner)) {
                continue;
            }
            // Any shrinking bound calls `BufferPool::evict_past`, which may evict published
            // blocks placed past `bytes` after the scheduler's last allocator snapshot (for
            // instance dual-arena publishes into `ImmutableArena`). Always relist after a
            // shrinking bound so the machine forgets evicted blocks before later maps pin them.
            let cached = past > 0 || bytes < self.allocator.bytes(arena);
            if !self.bounds[index].freed || self.resizing(arena) {
                continue;
            }
            self.bounds[index].freed = false;
            self.submit_resize(arena, bytes, Owed::Bound { evicts: cached });
        }
    }

    /// A `Resized` stated that arena `arena` takes `bytes`: its bound, when they are within it,
    /// is reached and answered; otherwise the bound waits for the next freed places.
    pub(in crate::scheduler) fn bound_resized(&mut self, arena: u32, bytes: u64) {
        let Some(position) = self.bounds.iter().position(|bound| bound.arena == arena) else {
            return;
        };
        if bytes > self.bounds[position].bytes {
            self.approach_bounds(Some(&[]));
            return;
        }
        let bound = self.bounds.remove(position);
        self.sync_expand_bound(arena);
        self.allocator.bound(arena, None);
        if let Some(reply) = bound.reply {
            let _ = reply.send(Bounded::Reached(self.units_of(arena, bytes)));
        }
    }

    /// Answers every bound whose deadline passed as held: its region keeps the quota it holds,
    /// and the reply counts the units its pages reach and the running requests that hold pages
    /// past the bound.
    pub(in crate::scheduler) fn expire_bounds(&mut self) {
        let now = Instant::now();
        let expired = |bound: &Bound| bound.deadline.is_some_and(|deadline| deadline <= now);
        if !self.bounds.iter().any(expired) {
            return;
        }
        let running = self.running_owners();
        let (expired, kept): (Vec<Bound>, Vec<Bound>) = std::mem::take(&mut self.bounds)
            .into_iter()
            .partition(expired);
        self.bounds = kept;
        for bound in expired {
            self.sync_expand_bound(bound.arena);
            // Only a bound with a deadline expires, and each such bound has a reply.
            let Some(reply) = bound.reply else {
                continue;
            };
            self.allocator.bound(bound.arena, None);
            let (_, holds) = self.allocator.usage(bound.arena);
            let (reach, _) = self.allocator.reach(bound.arena);
            let (_, owners) = self.allocator.past(bound.arena, bound.bytes);
            let requests: BTreeSet<RequestId> = owners
                .iter()
                .filter_map(|owner| running.get(owner).copied())
                .collect();
            let held = Bounded::Held {
                units: self.units_of(bound.arena, holds),
                reach: u32::try_from(reach.div_ceil(self.part(bound.arena))).unwrap_or(u32::MAX),
                requests: requests.len(),
            };
            let _ = reply.send(held);
        }
    }

    /// Ends the bound of `arena`, or every bound (`None`), answering each with the units its
    /// region holds: a drain, or a new quota of the region, ended it.
    pub(in crate::scheduler) fn end_bounds(&mut self, arena: Option<u32>) {
        let (ended, kept): (Vec<Bound>, Vec<Bound>) = std::mem::take(&mut self.bounds)
            .into_iter()
            .partition(|bound| arena.is_none_or(|arena| bound.arena == arena));
        self.bounds = kept;
        for bound in ended {
            self.sync_expand_bound(bound.arena);
            self.allocator.bound(bound.arena, None);
            let (_, holds) = self.allocator.usage(bound.arena);
            if let Some(reply) = bound.reply {
                let _ = reply.send(Bounded::Ended(self.units_of(bound.arena, holds)));
            }
        }
    }

    /// Whether an arena group `index` takes context pages from has a `Message::Bound`
    /// outstanding: its admissions read no cached block, which may lie past the bound, and a
    /// lone decoding request short of pages waits for the bound's room. A held shrink
    /// ([`Self::hold_shrink`]) counts for neither: every page and cached block of this engine
    /// lies within it, and it takes no room from a request.
    pub(super) fn bounded(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.contexts.iter().any(|&class| {
            group.regions(class).iter().any(|&region| {
                let arena = self.arena(region);
                self.bounds
                    .iter()
                    .any(|bound| bound.arena == arena && bound.reply.is_some())
            })
        })
    }

    /// Active `Message::Bound` (`reply.is_some()`, excluding `hold_shrink`) byte limits as
    /// `(arena, bound_bytes)`.
    pub(super) fn active_bounds(&self) -> Vec<(u32, u64)> {
        self.bounds
            .iter()
            .filter(|bound| bound.reply.is_some())
            .map(|bound| (bound.arena, bound.bytes))
            .collect()
    }

    /// The earliest deadline of a bound still owed.
    pub(in crate::scheduler) fn bounds_due(&self) -> Option<Instant> {
        self.bounds.iter().filter_map(|bound| bound.deadline).min()
    }

    /// Synchronizes whether `arena` currently holds any active `Bound` into
    /// [`hlse_core::buffer_pool::DualExpandPolicy`].
    fn sync_expand_bound(&mut self, arena: u32) {
        let bounded = self.bounds.iter().any(|bound| bound.arena == arena);
        self.expand_take(hlse_core::buffer_pool::ExpandInput::SetBounded { arena, bounded });
    }

    /// The owner of every running request the scheduler holds, with its request. A preempted
    /// request holds no place until it resumes, and is none.
    fn running_owners(&self) -> HashMap<OwnerId, RequestId> {
        self.cache
            .iter()
            .filter(|(id, entry)| !entry.ended && !self.preempted.contains(*id))
            .filter_map(|(id, entry)| entry.owner.map(|(owner, _)| (owner, *id)))
            .collect()
    }

    /// The part bytes of arena `arena`: what its units are stated in (at least one).
    pub(in crate::scheduler) fn part(&self, arena: u32) -> u64 {
        self.part_bytes.get(&arena).copied().unwrap_or(0).max(1)
    }

    /// The units `bytes` of arena `arena` hold.
    fn units_of(&self, arena: u32, bytes: u64) -> u32 {
        u32::try_from(bytes / self.part(arena)).unwrap_or(u32::MAX)
    }
}
