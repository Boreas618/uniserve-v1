//! The leaving epoch's side of an update's request-granular hand over (`Message::Holders`,
//! `Message::Fence`, `Message::Hand`, `Message::Unfence`).
//!
//! During an update every byte the new epoch of the deployment asks for comes from the epoch that
//! leaves. The engine head states, at the Storage Server's request, a release plan of each GPU:
//! the tail segments of its KV regions, tail first, each with its exact bytes and the requests that
//! hold it (`crate::process::updates::operations::handover`). This module answers the three
//! questions that plan needs of the scheduler that owns a region:
//!
//! - **Who holds a segment** ([`Scheduler::segment_holders`]). A page of the region is held by
//!   the running request that owns it, by the request whose lend owns it (the demanding epoch's
//!   import of that request releases it), or, for a cached block's page, by every running or lent
//!   request whose table maps the block. A cached block no request maps is held by nobody: the
//!   release demotes it to the host first. A page of any other owner (a shared-prefix helper of
//!   a seeding target) is no request's: the plan ends before its segment.
//! - **That a segment gains no holder** ([`Scheduler::fence`]). The planned tail is fenced: the
//!   allocator places no page at or past the fence, and no admission maps a cached block there
//!   while it stands, so a later plan binds no more requests to an object than an earlier one.
//! - **Hand one request over** ([`Scheduler::hand`]). The request stops at its next step
//!   boundary, the pool moves every page its owner holds to the host arena of the switch, and the
//!   request lends its committed positions; the demanding epoch's import reads them from the host.
//!   The request then holds nothing in the leaving epoch's device memory, which is what the
//!   Storage Server's `CommandDone` states. A request a drain lent already has only its lent
//!   owner's pages moved. The request's `Migratable` terminal is held until the leaving epoch's
//!   drain begins or the update ends ([`Scheduler::release_handed`]), so the daemon routes its
//!   continuation to the engine that serves then, never back to this epoch while it still serves
//!   beside the target.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crossbeam_channel::Sender;
use hlse_core::serving::Input;
use proto::request::{Event, RequestId};
use storage::Key;
use storage::protocol::{CachedBlock, RequestKey};
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::catalogue::FastBuildHasher;
use super::super::types::{Handed, Reservations, SegmentHolders};

/// A request whose hand over is under way, with the channel that tells the head how far it got.
pub(in crate::scheduler) struct Handing {
    /// The request's name across epochs, as the Storage Server's command states it.
    key: RequestKey,
    /// The command that drives the hand over: told [`Handed::Lent`] once the lend stands, and
    /// [`Handed::Done`] or [`Handed::Failed`] at the end.
    reply: Sender<Handed>,
    /// Additional commands that named the same request while this hand over is already under way
    /// (for instance, a tensor-parallel request spanning several GPUs): each waits for the same
    /// hand over to end and receives its final [`Handed::Done`] or [`Handed::Failed`].
    waiters: Vec<Sender<Handed>>,
    /// How far the hand over got.
    phase: HandPhase,
    /// Whether the request's `Migratable` terminal is held while this epoch serves beside the
    /// update's target. Cleared if the switch ends while the request is still lending so its
    /// terminal is not held with no later release.
    hold_terminal: bool,
}

/// The phases of one hand over, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandPhase {
    /// The running request forms no new step; it lends once its steps in flight landed.
    Stopping,
    /// The request's lend is submitted to the pool.
    Lending,
    /// The lend of `owner` stands; the head grows the switch's host region by the exact units its
    /// swap-out takes and then asks for it (`Message::SwapOut`).
    Lent { owner: OwnerId },
    /// The pool copies the pages of `owner` to the host and repoints its table there.
    SwappingOut { owner: OwnerId },
    /// An import already reads the lend of `owner`, so its pages are not swapped out: they leave
    /// as that import returns the lend, which needs no memory of this epoch.
    Returning { owner: OwnerId },
}

/// The request a lent owner's lend carries, with the published blocks its table maps.
pub(in crate::scheduler) struct LentRequest {
    /// The request's name across epochs.
    pub(in crate::scheduler) key: RequestKey,
    /// The engine's number of the request.
    pub(in crate::scheduler) id: RequestId,
    /// The group whose arenas hold the lent owner's pages.
    pub(in crate::scheduler) home: usize,
    /// The published blocks the lent owner's table maps, each with its context class.
    pub(in crate::scheduler) shared: HashMap<Key, u8, FastBuildHasher>,
    /// Whether the lent owner's blocks have already been swapped out to host memory: a later
    /// `Message::Hand` for the same request then holds no device page and completes at once.
    pub(in crate::scheduler) swapped: bool,
    /// Whether the lend is a hand over's: its pages are in the switch's host memory, which stays
    /// attached until the lend ends.
    pub(in crate::scheduler) handed: bool,
}

impl Scheduler {
    /// The name across epochs of request `id`: the epoch that first admitted it and the number
    /// that epoch gave it (`CacheResume`, set for every entry at its arrival).
    pub(in crate::scheduler) fn request_key(&self, id: RequestId) -> Option<RequestKey> {
        let resume = self.requests.get(&id)?.input.cache.resume.as_ref()?;
        Some(RequestKey {
            origin: resume.epoch,
            request: resume.request_id,
        })
    }

    /// `Message::Holders`: the holders of each tail segment of region `region` whose byte starts
    /// are `starts` (ascending; the last segment runs to the region's end), from the allocator's
    /// pages and the cached blocks `blocks` the pool resolved by address past `starts[0]`.
    pub(in crate::scheduler) fn segment_holders(
        &self,
        region: u8,
        starts: &[u64],
        blocks: &[CachedBlock],
        reply: Sender<Vec<SegmentHolders>>,
    ) {
        let mut segments: Vec<SegmentHolders> = vec![SegmentHolders::default(); starts.len()];
        let Some(&first) = starts.first() else {
            let _ = reply.send(segments);
            return;
        };
        let arena = u32::from(region);
        let segment_of = |offset: u64| {
            starts
                .partition_point(|&start| start <= offset)
                .checked_sub(1)
        };

        // Who maps each published block: the running requests by their tables, the lent
        // requests by the tables their lends keep.
        let running = self.running_owners();
        let mut mappers: HashMap<Key, Vec<(RequestKey, bool)>, FastBuildHasher> =
            HashMap::default();
        for &id in running.values() {
            let (Some(entry), Some(key)) = (self.requests.get(&id), self.request_key(id)) else {
                continue;
            };
            for (_, &block) in entry.binding.shared.iter() {
                mappers.entry(block).or_default().push((key, false));
            }
        }
        for lent in self.handoff.lent_requests.values() {
            for &block in lent.shared.keys() {
                mappers.entry(block).or_default().push((lent.key, true));
            }
        }

        let cached: HashMap<u64, Key> = blocks
            .iter()
            .map(|block| (block.offset, block.key))
            .collect();
        let mut foreign: BTreeSet<OwnerId> = BTreeSet::new();
        for (offset, _, owner) in self.allocator.held_past(arena, first) {
            // A page that starts below the first segment and crosses into it is held there.
            let Some(index) = segment_of(offset.max(first)) else {
                continue;
            };
            let segment = &mut segments[index];
            match owner {
                Some(owner) => {
                    if let Some(key) = running.get(&owner).and_then(|&id| self.request_key(id)) {
                        segment.holders.push((key, false));
                    } else if let Some(lent) = self.handoff.lent_requests.get(&owner) {
                        segment.holders.push((lent.key, true));
                    } else {
                        segment.foreign = true;
                        foreign.insert(owner);
                    }
                }
                None => {
                    if let Some(block) = cached.get(&offset)
                        && let Some(found) = mappers.get(block)
                    {
                        segment.holders.extend(found.iter().copied());
                    }
                }
            }
        }
        for segment in &mut segments {
            segment.holders.sort_unstable();
            segment.holders.dedup_by_key(|(key, _)| *key);
        }
        if !foreign.is_empty() {
            self.log_foreign_owners(region, &foreign);
        }
        let _ = reply.send(segments);
    }

    /// States what the owners of a region's tail pages are that no running or lent request is:
    /// for each, the request whose entry names it, if any, and whether that request ended, is
    /// preempted, or waits.
    fn log_foreign_owners(&self, region: u8, foreign: &BTreeSet<OwnerId>) {
        let preempted: BTreeSet<RequestId> = self.serving.preempted().into_iter().collect();
        let described: Vec<String> = foreign
            .iter()
            .map(|&owner| {
                let request = self
                    .requests
                    .iter()
                    .find(|(_, entry)| entry.owner.is_some_and(|(held, _)| held == owner));
                match request {
                    Some((id, entry)) => format!(
                        "{}:request={} ended={} preempted={} waiting={}",
                        owner.0,
                        id.0,
                        entry.delivery.ended,
                        preempted.contains(id),
                        self.requests.waiting.contains(id)
                    ),
                    None => format!("{}:no request", owner.0),
                }
            })
            .collect();
        tracing::info!(
            region,
            owners = foreign.len(),
            described = ?described,
            "owners that are no running or lent request hold pages of a release plan's tail"
        );
    }

    /// The fence of arena `arena`, if a release plan stands on it (`Message::Fence`).
    pub(in crate::scheduler) fn fence(&self, arena: u32) -> Option<u64> {
        self.arenas.fences.get(&arena).copied()
    }

    /// The bytes an allocator bound of arena `arena` to `bytes` places pages within: no further
    /// than the arena's fence.
    pub(in crate::scheduler) fn fenced(&self, arena: u32, bytes: u64) -> u64 {
        self.fence(arena).map_or(bytes, |fence| fence.min(bytes))
    }

    /// The allocator bound arena `arena` keeps without a fence: its outstanding bound's, if any.
    fn bound_bytes(&self, arena: u32) -> Option<u64> {
        self.arenas
            .bounds
            .iter()
            .find(|bound| bound.arena == arena)
            .map(|bound| bound.bytes)
    }

    /// `Message::Fence`: from now on arena `region` places no page at or past `bytes` and no
    /// admission maps a cached block of it, so no object of the release plan above the fence
    /// gains a holder; `None` lifts the arena's fence. A later fence of the arena replaces it.
    pub(in crate::scheduler) fn set_fence(&mut self, region: u8, bytes: Option<u64>) {
        let arena = u32::from(region);
        match bytes {
            Some(bytes) => {
                self.arenas.fences.insert(arena, bytes);
            }
            None => {
                self.arenas.fences.remove(&arena);
            }
        }
        let bound = self.bound_bytes(arena);
        let limit = match (bound, bytes) {
            (Some(bound), Some(fence)) => Some(bound.min(fence)),
            (bound, fence) => bound.or(fence),
        };
        self.allocator.bound(arena, limit);
        if bytes.is_none() {
            self.admit();
        }
    }

    /// `Message::Unfence`: no release plan currently stands on any GPU of this epoch, so every
    /// fence is lifted while an outstanding bound keeps its own limit. Terminals of handed
    /// requests stay held until the switch actually ends ([`Self::end_handover_switch`]) or this
    /// epoch drains ([`Self::drain`]), so a `LiftReclaim` between allocation waves of a starting
    /// target never sends a handed request back to this still-serving epoch.
    pub(in crate::scheduler) fn unfence(&mut self) {
        let fenced: Vec<u32> = self.arenas.fences.drain().map(|(arena, _)| arena).collect();
        for arena in fenced {
            let bound = self.bound_bytes(arena);
            self.allocator.bound(arena, bound);
        }
        self.admit();
    }

    /// `Message::ReleaseHanded`: the switch ended while this epoch keeps serving (the update
    /// rolled back or the other epoch left). Lifts any remaining fence, cancels any hand over
    /// that has not yet lent (releasing its held model questions), stops holding terminals for
    /// in-flight hand overs, and sends every held terminal whose `SwapOut` copy is not currently
    /// in flight.
    pub(in crate::scheduler) fn end_handover_switch(&mut self) {
        self.unfence();
        let stopping: Vec<RequestId> = self
            .handoff
            .handing
            .iter()
            .filter(|(_, handing)| handing.phase == HandPhase::Stopping)
            .map(|(&id, _)| id)
            .collect();
        for id in stopping {
            self.release_held(id);
            self.finish_hand(id, Handed::Done);
        }
        for handing in self.handoff.handing.values_mut() {
            handing.hold_terminal = false;
        }
        self.release_handed();
    }

    /// `Message::Hand`: hands the request named `key` over to the deployment's other epoch.
    /// `reply` is told [`Handed::Lent`] once the request's lend stands, with the host units its
    /// swap-out takes, and [`Handed::Done`] once the request holds nothing in this epoch's
    /// device memory; [`Handed::Absent`] at once when this scheduler holds no page of it.
    ///
    /// A second command naming a request whose hand over is already under way joins it and waits
    /// for its outcome rather than failing: a tensor-parallel request spans several GPUs whose
    /// release plans may each command its hand over.
    pub(in crate::scheduler) fn hand(&mut self, key: RequestKey, reply: Sender<Handed>) {
        if let Some(handing) = self
            .handoff
            .handing
            .values_mut()
            .find(|handing| handing.key == key)
        {
            handing.waiters.push(reply);
            return;
        }
        // A request lent already: if its pages are already on the host it holds nothing on the
        // device; otherwise only its lent owner's pages move to the host.
        if let Some((&owner, lent)) = self
            .handoff
            .lent_requests
            .iter()
            .find(|(_, lent)| lent.key == key)
        {
            if lent.swapped {
                let _ = reply.send(Handed::Done);
                return;
            }
            let id = lent.id;
            self.handoff.handing.insert(
                id,
                Handing {
                    key,
                    reply,
                    waiters: Vec::new(),
                    phase: HandPhase::Lent { owner },
                    hold_terminal: true,
                },
            );
            self.tell_lent(id, owner);
            return;
        }
        let running = self
            .running_owners()
            .into_values()
            .find(|&id| self.request_key(id) == Some(key));
        let Some(id) = running else {
            let _ = reply.send(Handed::Absent);
            return;
        };
        tracing::info!(
            request = id.0,
            origin = key.origin,
            number = key.request,
            "a request is handed over to the deployment's other epoch"
        );
        self.handoff.handing.insert(
            id,
            Handing {
                key,
                reply,
                waiters: Vec::new(),
                phase: HandPhase::Stopping,
                hold_terminal: true,
            },
        );
        self.hand_idle();
    }

    /// `Message::Lends`: the requests whose lends stand now, by their names across epochs. A
    /// release plan names those no planned object names (`Request::ReleasePlan::lends`): each
    /// keeps the epoch's session, and so its retirement, until it is handed over.
    pub(in crate::scheduler) fn standing_lends(&self) -> Vec<RequestKey> {
        self.handoff
            .lent_requests
            .values()
            .map(|lent| lent.key)
            .collect()
    }

    /// Whether request `id` is being handed over: it forms no new step.
    pub(in crate::scheduler) fn is_handing(&self, id: RequestId) -> bool {
        self.handoff.handing.contains_key(&id)
    }

    /// Lends every stopping request whose steps in flight landed. A request that ended meanwhile
    /// holds nothing any more, and its hand over is done.
    pub(in crate::scheduler) fn hand_idle(&mut self) {
        let stopping: Vec<RequestId> = self
            .handoff
            .handing
            .iter()
            .filter(|(_, handing)| handing.phase == HandPhase::Stopping)
            .map(|(&id, _)| id)
            .collect();
        if stopping.is_empty() {
            return;
        }
        let preemptible = self.serving.preemptible();
        let mut lent_any = false;
        for id in stopping {
            if self.serving.view(id).is_none() {
                self.finish_hand(id, Handed::Done);
                continue;
            }
            if !preemptible.contains(&id) || self.has_in_flight_pins(id) {
                continue;
            }
            if let Some(handing) = self.handoff.handing.get_mut(&id) {
                handing.phase = HandPhase::Lending;
            }
            self.take(Input::Lend { request: id });
            lent_any = true;
        }
        if lent_any {
            self.perform();
        }
    }

    /// Whether the lend of request `id` is a hand over's: it migrates as a drain's does.
    pub(in crate::scheduler) fn lends_for_hand(&self, id: RequestId) -> bool {
        self.handoff
            .handing
            .get(&id)
            .is_some_and(|handing| handing.phase == HandPhase::Lending)
    }

    /// The pool answered the lend of request `id`: it stands under `owner`, or it was refused
    /// (`None`). A handed request's terminal is held from now on ([`Self::hold_handed`]), and the
    /// head is told the host units its swap-out takes.
    pub(in crate::scheduler) fn hand_lent(&mut self, id: RequestId, owner: Option<OwnerId>) {
        if !self.lends_for_hand(id) {
            return;
        }
        let Some(owner) = owner else {
            self.finish_hand(
                id,
                Handed::Failed(format!(
                    "the pool refused the lend of handed request {}",
                    id.0
                )),
            );
            return;
        };
        let hold = self
            .handoff
            .handing
            .get(&id)
            .is_some_and(|handing| handing.hold_terminal);
        if hold {
            self.handoff.handed.insert(id);
        }
        if let Some(lent) = self.handoff.lent_requests.get_mut(&owner) {
            lent.handed = true;
        }
        if let Some(handing) = self.handoff.handing.get_mut(&id) {
            handing.phase = HandPhase::Lent { owner };
        }
        self.tell_lent(id, owner);
    }

    /// Tells the head of handed request `id` that the lend of `owner` stands, with the host units
    /// of each context class its swap-out takes: one per page the owner holds in the class's
    /// arenas of its group, and one per published block its table maps (the buffer pool's
    /// `swap_out` deduplicates shared blocks through `imported_sources`, never through the host
    /// tier's cache, so every shared block in the table may take a host unit). Every count is of
    /// the owner's own tables, none an estimate.
    fn tell_lent(&mut self, id: RequestId, owner: OwnerId) {
        let Some(lent) = self.handoff.lent_requests.get(&owner) else {
            self.finish_hand(
                id,
                Handed::Failed(format!(
                    "the lend of handed request {} is not recorded",
                    id.0
                )),
            );
            return;
        };
        let mut units = self.private_units(owner, lent.home);
        for &class in lent.shared.values() {
            add_units(&mut units, class, 1);
        }
        if let Some(handing) = self.handoff.handing.get(&id) {
            let _ = handing.reply.send(Handed::Lent { units });
        }
    }

    /// The pages of each context class `owner` holds in the arenas of group `home`: the private
    /// host blocks its swap-out takes.
    fn private_units(&self, owner: OwnerId, home: usize) -> Vec<u32> {
        let mut units = Vec::new();
        let Some(group) = self.groups.get(home) else {
            return units;
        };
        for &class in &self.arenas.contexts {
            let pages: usize = group
                .regions(class)
                .iter()
                .map(|&region| self.allocator.owned_pages(self.arena(region), owner))
                .sum();
            add_units(&mut units, class, u32::try_from(pages).unwrap_or(u32::MAX));
        }
        units
    }

    /// `Message::SwapOut`: the head answered [`Handed::Lent`] for the handed request named `key`.
    /// With `Ok(reservations)`, the pool copies its lent owner's pages to the host under those
    /// reservations and repoints the owner's table; with `Err(reason)`, host reservation failed
    /// and the hand over fails, waking every coalesced command waiting on it.
    pub(in crate::scheduler) fn swap_out(
        &mut self,
        key: RequestKey,
        reservations: Result<Reservations, String>,
    ) {
        let Some((id, owner, hold_terminal)) = self
            .handoff
            .handing
            .iter()
            .find(|(_, handing)| handing.key == key)
            .and_then(|(&id, handing)| match handing.phase {
                HandPhase::Lent { owner } => Some((id, owner, handing.hold_terminal)),
                _ => None,
            })
        else {
            return;
        };
        if !hold_terminal {
            // The switch ended while host reservation ran and the terminal was already released
            // back to this epoch: skip starting a late SwapOut that would race the returning
            // continuation's import.
            self.finish_hand(id, Handed::Done);
            return;
        }
        let reservations = match reservations {
            Ok(reservations) => reservations,
            Err(reason) => {
                self.finish_hand(id, Handed::Failed(reason));
                return;
            }
        };
        if let Some(handing) = self.handoff.handing.get_mut(&id) {
            handing.phase = HandPhase::SwappingOut { owner };
        }
        tracing::info!(
            request = id.0,
            owner = owner.0,
            "a handed request's pages are swapped out to the host"
        );
        self.pair.submit(runtime::Request::SwapOut {
            owner,
            reservations: reservations.pairs(),
        });
    }

    /// The pool answered the swap-out of `owner`: its table points at the host and its device
    /// pages are released (`Done`). The pool refuses the swap-out of a lend an import already
    /// reads (`Cause::Copy`): that import returns the lend with no memory of this epoch, so the
    /// pages are left to the return. Any other answer fails the hand over.
    pub(in crate::scheduler) fn swapped_out(&mut self, owner: OwnerId, completion: &Completion) {
        let Some(id) = self
            .handoff
            .handing
            .iter()
            .find(|(_, handing)| handing.phase == HandPhase::SwappingOut { owner })
            .map(|(&id, _)| id)
        else {
            return;
        };
        match completion {
            Completion::Done => {
                if let Some(lent) = self.handoff.lent_requests.get_mut(&owner) {
                    lent.swapped = true;
                }
                self.finish_hand(id, Handed::Done);
            }
            Completion::Refused {
                cause: runtime::Cause::Copy,
            } => {
                tracing::info!(
                    request = id.0,
                    owner = owner.0,
                    "an import reads the lend already: its pages leave as it returns the lend"
                );
                if let Some(handing) = self.handoff.handing.get_mut(&id) {
                    handing.phase = HandPhase::Returning { owner };
                }
            }
            other => {
                self.finish_hand(
                    id,
                    Handed::Failed(format!(
                        "the pool answered the swap-out of handed request {} with {other:?}",
                        id.0
                    )),
                );
            }
        }
    }

    /// Follows a swap-out: the pool answers `Request::SwapOut` with the copy of the lent owner's
    /// pages to the host, which its group's next batch carries out (a batch of no rows when the
    /// group forms none), and the `Finish` of that copy with `Done` once the owner's table points
    /// at the host; or the swap-out at once with `Done` when nothing needs copying, or with a
    /// refusal or a shortage ([`Self::swapped_out`]).
    pub(in crate::scheduler) fn swap_copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        match (request, completion) {
            (Some(runtime::Request::SwapOut { owner, .. }), Completion::Copy { group, .. }) => {
                self.handoff.swap_copies.insert(number.0, *owner);
                self.exec.pending_carriers.insert(*group, true);
            }
            (Some(runtime::Request::SwapOut { owner, .. }), completion) => {
                self.swapped_out(*owner, completion);
            }
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                if let Some(owner) = self.handoff.swap_copies.remove(&copy.0) {
                    self.swapped_out(owner, completion);
                }
            }
            _ => {}
        }
    }

    /// The lend of `owner` ended: its pages are no request's any more, and any hand over waiting
    /// on that owner (whether waiting for host reservation, swapping out, or waiting for its
    /// import's return) is done.
    pub(in crate::scheduler) fn forget_lent(&mut self, owner: OwnerId) {
        let handed = self
            .handoff
            .lent_requests
            .remove(&owner)
            .is_some_and(|lent| lent.handed);
        let returned = self
            .handoff
            .handing
            .iter()
            .find(|(_, handing)| {
                matches!(
                    handing.phase,
                    HandPhase::Lent { owner: held }
                        | HandPhase::SwappingOut { owner: held }
                        | HandPhase::Returning { owner: held }
                        if held == owner
                )
            })
            .map(|(&id, _)| id);
        if let Some(id) = returned {
            self.finish_hand(id, Handed::Done);
        }
        if handed {
            self.respond_to_drain();
        }
    }

    /// Records the lend of request `id` by `owner` that now stands, so that its pages and the
    /// blocks it maps name the request as their holder in later plans.
    pub(in crate::scheduler) fn note_lent(&mut self, id: RequestId, owner: OwnerId) {
        let (Some(key), Some(&home), Some(entry)) = (
            self.request_key(id),
            self.requests.homes.get(&id),
            self.requests.get(&id),
        ) else {
            return;
        };
        let shared = entry
            .binding
            .shared
            .iter()
            .filter_map(|((ctx, _), &block)| Some((block, *self.arenas.contexts.get(ctx)?)))
            .collect();
        self.handoff.lent_requests.insert(
            owner,
            LentRequest {
                key,
                id,
                home,
                shared,
                swapped: false,
                handed: false,
            },
        );
    }

    /// The terminal of handed request `id`, held while this epoch still serves beside the update's
    /// target: the daemon routes a continuation to the engine that serves, which would be this
    /// one. Once this epoch drains, the target serves, and the terminal leaves at once; so does
    /// the terminal of a request that was not handed over. Returns the event when it leaves now.
    pub(in crate::scheduler) fn hold_handed(
        &mut self,
        id: RequestId,
        terminal: Event,
    ) -> Option<Event> {
        if !self.handoff.handed.remove(&id) || self.lifecycle.draining.is_some() {
            return Some(terminal);
        }
        self.handoff.held_terminals.insert(id, terminal);
        None
    }

    /// Sends the held terminals of the requests handed over: the drain began, or the update
    /// ended. Any request whose `SwapOut` copy is still in flight stays held until `SwapOut`
    /// completes (`finish_hand`), so a returning continuation never races the copy with
    /// `Refused { cause: Copy }`.
    pub(in crate::scheduler) fn release_handed(&mut self) {
        let swapping: BTreeSet<RequestId> = self
            .handoff
            .handing
            .iter()
            .filter(|(_, handing)| matches!(handing.phase, HandPhase::SwappingOut { .. }))
            .map(|(&id, _)| id)
            .collect();
        let mut released = BTreeMap::new();
        let mut kept = HashMap::new();
        for (id, terminal) in std::mem::take(&mut self.handoff.held_terminals) {
            if swapping.contains(&id) {
                kept.insert(id, terminal);
            } else {
                released.insert(id, terminal);
            }
        }
        self.handoff.held_terminals = kept;
        for (id, terminal) in released {
            self.send_unheld(id, terminal);
        }
    }

    /// Answers the hand over of request `id` (its driver and every coalesced waiter) and forgets
    /// it. A request that failed to hand over and still runs takes its held questions back; a
    /// request whose terminal waited for an in-flight `SwapOut` after the switch ended releases
    /// it now.
    fn finish_hand(&mut self, id: RequestId, outcome: Handed) {
        let Some(handing) = self.handoff.handing.remove(&id) else {
            return;
        };
        if let Handed::Failed(reason) = &outcome {
            tracing::warn!(request = id.0, %reason, "handing a request over failed");
            self.release_held(id);
        }
        if (!handing.hold_terminal || self.lifecycle.draining.is_some())
            && let Some(terminal) = self.handoff.held_terminals.remove(&id)
        {
            self.send_unheld(id, terminal);
        }
        for waiter in handing.waiters {
            let _ = waiter.send(outcome.clone());
        }
        let _ = handing.reply.send(outcome);
    }

    /// Fails every hand over under way with `reason`: the scheduler stops.
    pub(in crate::scheduler) fn abort_hands(&mut self, reason: &str) {
        for (_, handing) in std::mem::take(&mut self.handoff.handing) {
            let failure = Handed::Failed(reason.to_owned());
            for waiter in handing.waiters {
                let _ = waiter.send(failure.clone());
            }
            let _ = handing.reply.send(failure);
        }
    }
}

/// Adds `count` units of context class `class` to `units`.
fn add_units(units: &mut Vec<u32>, class: u8, count: u32) {
    let class = usize::from(class);
    if units.len() <= class {
        units.resize(class + 1, 0);
    }
    units[class] = units[class].saturating_add(count);
}
