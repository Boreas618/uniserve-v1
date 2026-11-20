//! Scheduler lifecycle control: draining, region resizing and bounds, KV handoffs between
//! replicas, and memory reclamation / preemption.

use std::time::Instant;

use crossbeam_channel::Sender;
use proto::request::{Event, FinishReason, Lend, MigrationCause, RequestId};
use scheduling::kv::{Path, Tier};
use storage::runtime::{self, Lender, OwnerId};

use crate::batch::Phase;
use uniserve::schedule::{BlockId, Victim};

use super::Scheduler;
use super::kv::{self, Step};
use super::request::{Request, RequestStatus};
use super::types::{Output, migratable};

impl Scheduler {
    /// Starts a drain for `cause` (SD §3.8): from here on nothing new is admitted; every queued
    /// request leaves at once as migratable, holding nothing worth keeping, and the daemon
    /// resubmits it; the running requests end by themselves or at `deadline`. A complete drain
    /// (no deadline, before an epoch that processes requests otherwise) ends no request as
    /// migratable: the queued ones are admitted in their turn and every one runs to its end. With
    /// `shrink` (a drain to an epoch of another layout) the device memory is given back as
    /// requests end. `reply` is responded to once no request remains.
    pub(super) fn drain(
        &mut self,
        cause: MigrationCause,
        deadline: Option<Instant>,
        shrink: bool,
        reply: Sender<()>,
    ) {
        self.draining = Some((reply, cause, deadline, shrink));
        self.released.fill(false);
        // A draining epoch no longer sizes its regions (`resize.rs`): with `shrink` it gives
        // them back, and otherwise the epoch of the same layout serving beside it sizes the
        // regions the two share.
        self.end_bounds();
        self.drain_due(Instant::now());
    }

    /// A drain's work at every pass of the loop: every waiting request leaves as migratable, a
    /// request that arrived since the drain began included; once the deadline has passed every
    /// running request does too, but a video request whose denoising is fully scheduled, which
    /// runs to its end; and with `shrink` the device regions give back what came free.
    pub(super) fn drain_due(&mut self, now: Instant) {
        let Some(&(_, cause, deadline, shrink)) = self.draining.as_ref() else {
            return;
        };
        // A complete drain's requests continue nowhere else: each runs here to its end.
        let Some(deadline) = deadline else {
            if shrink {
                self.shrink_regions();
            }
            return;
        };

        // A queued video request leaves with no stored step, even one its admission restored
        // (SD §7.3 "Preemption").
        let queued: Vec<_> = self.waiting.iter().copied().collect();
        for id in queued {
            if let Some(request) = self.requests.get_mut(&id) {
                request.scheduled[Phase::Denoise.index()] = 0;
                request.completed[Phase::Denoise.index()] = 0;
            }
            self.finish(id, migratable(cause));
        }

        if now >= deadline {
            for id in self.running.clone() {
                let Some(request) = self.requests.get(&id) else {
                    continue;
                };
                if !request.runs_to_end(&self.groups) {
                    self.finish(id, migratable(cause));
                }
            }
        }

        if shrink {
            self.shrink_regions();
        }
    }

    /// Gives a drain's device memory back (SD §3.8): for each device region of this queue pair
    /// with no `Resize` held or outstanding, `Resize { region, units }` giving back the units free
    /// or evictable now that no running request may still take before it ends
    /// (`Kv::units_to_end`), when there are such units; once no request remains, also
    /// while units still retire, which come free once the batches that may read them have ended;
    /// and when a request that gives units back was responded to since the region's last `Resize`
    /// (`Scheduler::released`).
    /// A running request steps on to its end, and gives its units back as it leaves. The buffer
    /// pool evicts in the order this queue pair installed, the whole of each region's order
    /// while it shrinks (`install_victims`), and never takes a private or pinned block, so a
    /// shrink stops short while requests run and each `Resized` lets the next one take what has
    /// come free since. Each `Resized` is reported as `Output::Shrunk` (`responded`).
    ///
    /// What a region gives back is never more than it holds beyond the blocks the live requests
    /// asked for (`Kv::units_asked`) and the units the running ones may still take: the
    /// scheduler's own count of its requests. `available` alone may show more than the region
    /// can give, since the capacity words read with a response may not show what it changed yet,
    /// a `Resized` among them, and since it counts, beyond the installed head, the blocks the
    /// scheduler believes to be in the region's order, a belief that another queue pair's
    /// evictions may have made wrong (SD §4.5). A `Resize` that asked for fewer units would take
    /// the units a running request is still to take, which would end it at the length the
    /// region holds.
    fn shrink_regions(&mut self) {
        let ended = self.requests.is_empty();
        let running = self.running.iter().filter_map(|id| self.requests.get(id));
        let kept = self.kv.units_to_end(running, &self.groups, &self.budget);
        // Counted once a region shows something to give back.
        let mut asked: Option<Vec<u32>> = None;
        for (index, number) in self.device_regions() {
            if self.resizing_region(number) {
                continue;
            }
            let available = self.kv.available(index);
            let kept = kept.get(index).copied().unwrap_or(0);
            let retiring = self.kv.retiring(index);
            let released = self.released.get(index).copied().unwrap_or(false);
            let idle = |free: u32| free == 0 && (retiring == 0 || !ended) && !released;
            let shown = available.saturating_sub(kept);
            if idle(shown) {
                continue;
            }

            let capacity = self.kv.capacity(index);
            let units_asked = asked
                .get_or_insert_with(|| self.kv.units_asked(self.requests.values(), &self.groups));
            let held = units_asked.get(index).copied().unwrap_or(0);
            let free = shown.min(capacity.saturating_sub(held.saturating_add(kept)));
            if idle(free) {
                continue;
            }
            self.submit(runtime::Request::Resize {
                region: number,
                units: capacity.saturating_sub(free),
            });
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
    }

    /// Whether a `Resize` of region `number` is held or outstanding: one at a time per region.
    pub(super) fn resizing_region(&self, number: u8) -> bool {
        let of = |request: &runtime::Request| match request {
            runtime::Request::Resize { region, .. } => *region == number,
            _ => false,
        };
        self.held.iter().any(of) || self.outstanding.values().any(|(_, request, _)| of(request))
    }
}

impl Scheduler {
    /// `Message::Demote`: the cached blocks of region `region` (by number) a shrink to `units`
    /// may evict, those that lie past its first `units` units, which the buffer pool names
    /// (`Request::Tail`, responded in [`Scheduler::demote_tail`]); a region the session does not
    /// name demotes nothing.
    pub(super) fn demote(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        if self.kv.region_index(region).is_none() {
            let _ = reply.send(0);
            return;
        }
        self.submit(runtime::Request::Tail { region, units });
        self.tails.push((region, reply));
    }

    /// The response to a demotion's `Tail`: of the blocks `keys` names, those with no host copy are
    /// offered to the host tier (`Scheduler::offload`, which skips a block its class or the
    /// step's values give no host tier), and the demotion's reply is responded to with the blocks
    /// offered once every store they started ended ([`Scheduler::respond_to_demotions`]).
    pub(super) fn demote_tail(&mut self, region: u8, keys: &[storage::Key]) {
        let Some(at) = self.tails.iter().position(|(owed, _)| *owed == region) else {
            return;
        };
        let (_, reply) = self.tails.remove(at);
        let pages = self.kv.undemoted(keys);
        let ids: Vec<u64> = pages.iter().map(|(page, _)| page.0).collect();
        self.offload(&ids);

        // The demotion waits for the stores it started, of the keys now stored or storing.
        let storing = self.host_stores();
        let keys = pages
            .into_iter()
            .map(|(_, key)| key)
            .filter(|key| storing.contains(key))
            .collect::<std::collections::HashSet<_>>();
        let demoted = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        self.demoting.push((keys, demoted, reply));
        self.respond_to_demotions();
    }

    /// Responds to each `Message::Demote` whose stores all ended.
    pub(super) fn respond_to_demotions(&mut self) {
        if self.demoting.is_empty() {
            return;
        }
        let storing = self.host_stores();
        let (ended, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut self.demoting)
            .into_iter()
            .partition(|(keys, _, _)| keys.is_disjoint(&storing));
        self.demoting = owed;
        // A requester that stopped waiting needs no reply.
        for (_, demoted, reply) in ended {
            let _ = reply.send(demoted);
        }
    }

    /// `Message::Resize`: `Resize { region, units }` at the buffer pool, whose `Resized` responds
    /// `reply` with the units the region reached. From here on the region holds at most `units`,
    /// whatever this shrink reaches.
    pub(super) fn resize(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        self.set_bound(region, units);
        self.resizing.push((region, Some(reply)));
    }

    /// `Message::Bound`: `Resize { region, units }` at the buffer pool, bounding the region to
    /// `units` as [`Scheduler::resize`] does; `reply` is responded to once the region holds no more
    /// than `units` ([`Scheduler::respond_to_bounds`]).
    pub(super) fn bound(&mut self, region: u8, units: u32, reply: Sender<u32>) {
        self.set_bound(region, units);
        self.resizing.push((region, None));
        self.bounded.push((region, reply));
    }

    /// Bounds region `region` (by number) to `units` from here on, and asks the buffer pool for
    /// that size.
    fn set_bound(&mut self, region: u8, units: u32) {
        if let Some(index) = self.kv.region_index(region) {
            self.kv.bound(index, units);
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
        self.submit(runtime::Request::Resize { region, units });
    }

    /// Responds to each `Message::Bound` of region `region` (by number) whose region holds no more
    /// than its bound now, with the units it holds, after a `Resized` set the region's capacity.
    pub(super) fn respond_to_bounds(&mut self, region: u8) {
        let Some(index) = self.kv.region_index(region) else {
            return;
        };
        let units = self.kv.capacity(index);
        let reached = self.kv.bound_of(index).is_some_and(|bound| units <= bound);
        if !reached {
            return;
        }

        let (responded, owed): (Vec<_>, Vec<_>) = std::mem::take(&mut self.bounded)
            .into_iter()
            .partition(|(owed, _)| *owed == region);
        self.bounded = owed;
        // A requester that stopped waiting needs no reply.
        for (_, reply) in responded {
            let _ = reply.send(units);
        }
    }

    /// Responds to every `Message::Bound` still owed with the units its region holds now: a drain
    /// ended the bounds, so no shrink toward them follows.
    pub(super) fn end_bounds(&mut self) {
        self.kv.end_bounds();
        for (region, reply) in std::mem::take(&mut self.bounded) {
            let units = self
                .kv
                .region_index(region)
                .map_or(0, |index| self.kv.capacity(index));
            let _ = reply.send(units);
        }
    }

    /// Asks each region that holds more units than its bound to shrink to it again, one `Resize`
    /// of a region at a time, once something there may leave: a request of this scheduler that
    /// gives units back was responded to since the region's last `Resize` (`Scheduler::released`).
    /// The units held past the bound lie in the region's tail, which a block leaves only once
    /// its holders let it go, so none is asked while nothing was let go, and the region reaches
    /// its bound at the passes after the last of them is.
    pub(super) fn shrink_to_bounds(&mut self) {
        for (number, index) in self.kv.used().to_vec() {
            let Some(bound) = self.kv.bound_of(index) else {
                continue;
            };
            let released = self.released.get(index).copied().unwrap_or(false);
            if self.kv.excess(index) == 0 || self.resizing_region(number) || !released {
                continue;
            }

            self.submit(runtime::Request::Resize {
                region: number,
                units: bound,
            });
            self.resizing.push((number, None));
            if let Some(released) = self.released.get_mut(index) {
                *released = false;
            }
        }
    }
}

impl Scheduler {
    /// Whether running request `id` lends its KV now: it transfers, its prompt is computed and a
    /// token sampled after it, it has not ended, and no call of it is in flight.
    pub(super) fn transfers(&self, id: RequestId) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        request.status == RequestStatus::Running
            && request.terminal.is_none()
            && request.generation().is_some_and(|input| input.transfer)
            && request.num_computed_tokens >= request.num_prompt_tokens
            && request.token_ids.len() as u32 > request.num_prompt_tokens
            && request.idle()
    }

    /// Lends the KV of every running request that transfers now ([`Self::transfers`]): called
    /// once per pass of the loop.
    pub(super) fn start_handoffs(&mut self) {
        let due: Vec<RequestId> = self
            .running
            .iter()
            .copied()
            .filter(|&id| self.transfers(id))
            .collect();
        for id in due {
            self.transfer(id);
        }
    }

    /// Lends request `id`'s KV: its owner's `Lend`, stamped by the groups whose device block
    /// tables hold its entries. The request waits out of every batch until the lend's response.
    pub(super) fn transfer(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let Some(owner) = kv::kv_owner(request) else {
            return self.finish(id, handoff_migratable(None));
        };
        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        if let Some(request) = self.requests.get_mut(&id) {
            request.status = RequestStatus::WaitingForRemoteKvs;
            request.pending = 1;
        }
        self.submit(runtime::Request::Lend {
            owner,
            lease,
            after: Vec::new(),
        });
    }

    /// The response to request `id`'s `Lend` of `owner`, which took effect (a refusal names the
    /// scheduler's own defect and stops it before this): the request ends as migratable with the
    /// lend, which the owner leaves the request for.
    pub(super) fn lend_responded(&mut self, id: RequestId, owner: OwnerId) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.status = RequestStatus::Running;
        request.pending = 0;

        // The owner is the lend's: it is detached when the lend ends, not with the request.
        request
            .attachments
            .retain(|attachment| attachment.1 != owner);
        let tokens = request.num_prompt_tokens;
        let stored = self.stored_pages(id);
        self.owners.remove(&owner);
        self.drop_unmapped(owner);
        let lend = Lend {
            endpoint: self.config.storage.clone(),
            session: self.session,
            owner: owner.0,
            tokens,
            stored,
        };
        self.finish(id, handoff_migratable(Some(lend)));
    }

    /// The leading full pages of request `id`'s prompt that `cache` holds in the remote store:
    /// what a decode replica may pull from there ([`kv::Kv::stored_pages`]).
    fn stored_pages(&self, id: RequestId) -> u32 {
        self.requests
            .get(&id)
            .map_or(0, |request| self.kv.stored_pages(request, &self.groups))
    }

    /// Asks the KV program how request `id`'s lent pages arrive, from what this replica's tiers
    /// hold of them as `cache` sees it ([`kv::Kv::handoff`]); the engine responds with
    /// [`Self::routed`]. A request that imports nothing (a model with no class every request
    /// reads) takes a pull of what the tiers hold as its path.
    pub(super) fn ask_path(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let Some(lend) = request.generation().and_then(|input| input.lend.as_ref()) else {
            return;
        };
        let local = self.local(lend);
        match self.kv.handoff(request, lend, local, &self.groups) {
            Some(handoff) => self.emit(Output::Handoff(id, handoff)),
            None => self.routed(id, Path::Pull(Tier::Host)),
        }
    }

    /// Whether `lend` lies in this host's buffer pool: its Storage Server is this host's.
    fn local(&self, lend: &Lend) -> bool {
        lend.endpoint.is_none() || lend.endpoint == self.config.storage
    }

    /// The KV program chose `path` for request `id`'s lent pages: its admission goes on with the
    /// round it calls for.
    pub(super) fn routed(&mut self, id: RequestId, path: Path) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if request.path.is_some() {
            return;
        }
        request.path = Some(path);
        // An admission already placed and attached waits for the path alone.
        let waiting = request.status == RequestStatus::WaitingForRemoteKvs && request.queued;
        if waiting {
            for ask in self.handoff_requests(id) {
                self.ask(id, ask);
            }
            self.response_arrived(id);
        }
    }

    /// The first round of the admission of request `id`, which imports a lend once its path is
    /// known ([`kv::Kv::handoff_requests`]), from the lender its lend names: this host's buffer
    /// pool, or the Storage Server of another.
    pub(super) fn handoff_requests(&mut self, id: RequestId) -> Vec<runtime::Request> {
        let Some(request) = self.requests.get(&id) else {
            return Vec::new();
        };
        let lender = request
            .generation()
            .and_then(|input| input.lend.as_ref())
            .map(|lend| Lender {
                endpoint: (!self.local(lend)).then(|| lend.endpoint.clone()).flatten(),
                session: lend.session,
                owner: OwnerId(lend.owner),
            });
        let step = Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        };
        let Some(request) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        self.kv.handoff_requests(request, lender, &step)
    }
}

/// The terminal of a request that transfers, with the lend its continuation imports.
fn handoff_migratable(lend: Option<Lend>) -> Event {
    Event::Migratable {
        cause: MigrationCause::Handoff,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend,
    }
}

impl Scheduler {
    /// Makes room in the region `region` (its number) for the admission of request `id`, which
    /// the buffer pool responded to with `Full` there although the units it counted, its free
    /// units and those of the cached blocks no request holds, cover what the admission takes (SD
    /// §3.5 `fits`): the free units lie in runs too short for one of its blocks, a sized
    /// product's block of many units, past cached blocks the pool's allocations had no need to
    /// evict for the blocks before it. The schedule names the cached blocks to give up for the
    /// admission's units there, as for a running request's shortage (`specs/design.md` §5.3),
    /// and their `Evict` precedes the admission's next round, whose blocks then lie in the runs
    /// they free. A request the schedule names is not preempted for a request that waits.
    pub(super) fn make_room(&mut self, id: RequestId, region: u8) {
        let Some(index) = self.kv.region_index(region) else {
            return;
        };
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let need = self
            .units_needed(request, 0)
            .get(index)
            .copied()
            .unwrap_or(0);
        if need == 0 {
            return;
        }
        let blocks = self.kv.blocks(index, need);
        if blocks.is_empty() {
            return;
        }

        // The shortage is stated as a running request's is: the group the admission takes, the
        // positions its units hold, and the region's cached blocks no request holds.
        let group = request
            .placement
            .iter()
            .flatten()
            .next()
            .copied()
            .and_then(|group| self.group_index(group))
            .unwrap_or(0);
        let units = self.kv.block_units(0, 0).unwrap_or(1).max(1);
        let positions = need
            .div_ceil(units)
            .saturating_mul(self.config.block_tokens.max(1));
        let victims = match self.victims(group, positions, blocks) {
            Ok(victims) => victims,
            Err(fault) => return self.schedule_failed(fault),
        };

        let (mut evict, mut freed) = (Vec::new(), 0u32);
        for victim in victims {
            if let Victim::Block(BlockId(block)) = victim
                && freed < need
                && let Some((key, class)) = self.kv.victim(block, index, &self.groups)
            {
                evict.push(key);
                freed += self.kv.class_units(class, index).max(1);
            }
        }
        if !evict.is_empty() {
            self.submit(runtime::Request::Evict { keys: evict });
        }
    }

    /// Running request `id` is short in `region`, an index into the session's regions as a
    /// group's layout names them (not the number completions name it by): `available` did not
    /// cover what it asks for ahead, or the buffer pool responded to its `Allocate` with `Full`, after
    /// which its `asked` is back at `end` (SD §3.6).
    ///
    /// A request that can never fit ends with `CacheCapacity`, once its calls in flight have
    /// returned (`finish_outgrown`). Otherwise the units it lacks
    /// beyond the region's `available`, less the region's retiring units, which come back once
    /// the batches that may read them end, are relieved in this order until covered: draft
    /// tables of idle requests, admissions under way, the policy's victims (a running request
    /// ends as migratable, but `id` itself while it runs alone; a block of the shortage's blocks,
    /// the region's cached blocks no request holds, is evicted by key until the region has room);
    /// and when the policy named no request and every running token request is short, the latest
    /// of the lowest priority is preempted. A recurrent state's blocks lie in the KV region
    /// beside its pages, so its shortage is the region's. The request then waits for the
    /// region's `available` word to show the units it needs, and asks again; until its blocks
    /// arrive it is not scheduled.
    pub(super) fn preempt(&mut self, id: RequestId, region: u8) {
        let region = usize::from(region);

        // A request that can never fit ends with `FinishReason::CacheCapacity`, or waits for its
        // calls in flight to end first.
        if self.finish_outgrown(id, region) {
            return;
        }

        // Retired units come back once the batches that may read them end: the request waits for
        // the capacity words to show them instead of taking victims for them.
        let available = self.kv.available(region);
        let retiring = self.kv.retiring(region);
        let need = self
            .units_short(id, region)
            .saturating_sub(available)
            .saturating_sub(retiring);
        if need == 0 {
            return self.wait_for_available(id, region);
        }
        let need = self.give_up_drafts(region, need);
        if need == 0 {
            return self.wait_for_available(id, region);
        }
        let need = self.return_admissions(region, need);
        if need == 0 {
            return self.wait_for_available(id, region);
        }

        // The schedule orders what gives way: the region's cached blocks no request holds, and
        // the running requests of the group the short request runs on.
        let group = self
            .requests
            .get(&id)
            .and_then(|request| request.placement.iter().flatten().next().copied())
            .and_then(|group| self.group_index(group))
            .unwrap_or(0);
        let units = self.kv.block_units(0, 0).unwrap_or(1).max(1);
        let positions = need
            .div_ceil(units)
            .saturating_mul(self.config.block_tokens.max(1));
        let blocks = self.kv.blocks(region, need);
        let victims = match self.victims(group, positions, blocks) {
            Ok(victims) => victims,
            Err(fault) => return self.schedule_failed(fault),
        };
        let mut evict = Vec::new();
        let mut freed = 0;
        let mut named = false;
        // A request running alone gains nothing from giving up its own units: they are all it
        // would free, and it needs them again when it is resubmitted. Named for its own
        // shortage, it waits for the region's units instead, which come back from what was
        // given up and not yet responded to, from evictions, or from another epoch's requests that
        // share the region; one that can never fit has ended above.
        let alone = self.running.iter().all(|running| *running == id);
        // The base takes the victims in the schedule's order until what they free covers the
        // shortage.
        for victim in victims {
            if freed >= need {
                break;
            }
            match victim {
                Victim::Request(victim) => {
                    let victim = RequestId(victim.0);
                    let held = self.requests.get(&victim).filter(|request| {
                        !(alone && victim == id)
                            && request.status == RequestStatus::Running
                            && !request.runs_to_end(&self.groups)
                    });
                    if let Some(request) = held {
                        freed += self.units_held(request, region);
                        named = true;
                        self.count_preempted();
                        self.finish(victim, migratable(MigrationCause::Drain));
                    }
                }
                // A cached block no request of this scheduler holds, found by its id in `cache`,
                // whose eviction frees units of the short region, taken until there is room; a
                // block a request holds, or an id that names nothing, is skipped.
                Victim::Block(BlockId(block)) => {
                    if let Some((key, class)) = self.kv.victim(block, region, &self.groups) {
                        evict.push(key);
                        freed += self.kv.class_units(class, region).max(1);
                    }
                }
            }
        }
        if !evict.is_empty() {
            self.submit(runtime::Request::Evict { keys: evict });
        }

        // The schedule named no request and every running token request is short.
        if !named {
            self.preempt_last_if_all_short();
        }
        if self.is_running(id) {
            self.wait_for_available(id, region);
        }
    }

    /// Whether running request `id` can never fit in `region`: the units it holds there and the
    /// units its next call still needs there exceed the units the region is declared to hold
    /// (`Kv::declared`), so that neither a victim nor a resize in progress could let it
    /// grow (`S/preemption/tokens.rs:133-164`). It ends with
    /// `FinishReason::CacheCapacity` at the length the cache holds, once no call of it is in
    /// flight: those calls write within the blocks it holds and may end it themselves, and their
    /// outputs are applied (a call in flight of a finished request is dropped, SD §3.7). Until
    /// then it waits, and takes no victim. True when it can never fit.
    fn finish_outgrown(&mut self, id: RequestId, region: usize) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let held = self.units_held(request, region);
        let need = self.units_short(id, region);
        if held.saturating_add(need) <= self.kv.declared(region) {
            return false;
        }

        if request.idle() {
            let terminal = self.finished(id, FinishReason::CacheCapacity, None);
            self.finish(id, terminal);
        } else {
            self.wait_for_available(id, region);
        }
        true
    }

    /// The units of `region` (an index) request `id`'s next call needs beyond the blocks it asked
    /// for: the blocks that call writes (SD §3.6, §4.4), neither those of the low watermark nor
    /// those of its draft cache, which take only the units the regions have free; for a video
    /// request, the runs its crossings not asked yet take there.
    fn units_short(&self, id: RequestId, region: usize) -> u32 {
        let Some(request) = self.requests.get(&id) else {
            return 0;
        };
        let crossings = request
            .crossings
            .iter()
            .filter(|(.., state)| state.is_none())
            .flat_map(|&(at, group, from, _)| self.receiving(request, (at, group, from)))
            .filter(|&(taken, _)| taken == region)
            .fold(0u32, |units, (_, taken)| units.saturating_add(taken));
        let Some(owner) = kv::kv_owner(request) else {
            return crossings;
        };
        let mut short = crossings;
        for (class, _, _, needed) in kv::ahead(request, &self.kv_step()) {
            let there = self
                .class_regions(owner, class)
                .is_some_and(|regions| regions.contains(&region));
            if there {
                let each = self.kv.block_units(class, 0).unwrap_or(0);
                short = short.saturating_add(needed.saturating_mul(each));
            }
        }
        short
    }

    /// Request `id` waits for `region`'s `available` word to show the units its shortage needs;
    /// it asks again once it does (`allocate_ahead`) and is not scheduled until its blocks
    /// arrive.
    fn wait_for_available(&mut self, id: RequestId, region: usize) {
        let units = self.units_short(id, region);
        let awaited = self.given_back(region);
        self.short.insert(id, (region, units, awaited));
    }

    /// Gives up draft tables until their units in `region` cover `need`, and returns what is left
    /// of it (SD §3.6, §7.2 "Draft release"; `S/speculation.rs:474-525`). Draft blocks are outside
    /// admission: the idle running requests with the fewest tokens left to generate go first
    /// (`draft_order`), each giving up its whole draft table by one `Release` through the
    /// executor and starting its draft cache again from nothing (`give_up_draft`).
    pub(super) fn give_up_drafts(&mut self, region: usize, need: u32) -> u32 {
        let mut need = need;
        let running = self.running.iter().filter_map(|id| self.requests.get(id));
        for id in kv::draft_order(running, region, &self.groups) {
            if need == 0 {
                break;
            }
            let freed = self.give_up_draft(id);
            need = need.saturating_sub(freed.get(region).copied().unwrap_or(0));
        }
        need
    }

    /// Returns admissions under way to the waiting queue until the units their tables hold in
    /// `region` cover `need`, and returns what is left of it (SD §3.6): a running request goes
    /// before a request still admitting. The latest in the queue goes first, as it would be
    /// admitted last.
    fn return_admissions(&mut self, region: usize, need: u32) -> u32 {
        let admitting: Vec<RequestId> = self
            .waiting
            .iter()
            .rev()
            .copied()
            .filter(|id| {
                self.requests.get(id).is_some_and(|request| {
                    request.queued && request.status == RequestStatus::WaitingForRemoteKvs
                })
            })
            .collect();

        let mut need = need;
        for id in admitting {
            if need == 0 {
                break;
            }
            let Some(request) = self.requests.get(&id) else {
                continue;
            };
            let units = self.units_held(request, region);
            if units == 0 {
                continue;
            }
            self.requeue(id);
            need = need.saturating_sub(units);
        }
        need
    }
}

impl Scheduler {
    pub(super) fn preempt_last_if_all_short(&mut self) {
        if self
            .groups
            .iter()
            .any(|group| group.occupancy.in_flight() > 0)
        {
            return;
        }
        let tokens: Vec<&Request> = self
            .running
            .iter()
            .filter_map(|id| self.requests.get(id))
            .filter(|request| !request.is_video())
            .collect();
        let leaving = self
            .requests
            .values()
            .any(|request| request.status == RequestStatus::Finished);
        let step = self.kv_step();
        let short = |request: &&Request| {
            let ahead = kv::ahead(request, &step);
            ahead.iter().any(|&(.., needed)| needed > 0)
        };
        if tokens.len() < 2 || leaving || !tokens.iter().all(short) {
            return;
        }

        let victim = tokens
            .iter()
            .max_by_key(|request| (request.input.priority(), request.arrival))
            .map(|request| request.id);
        if let Some(victim) = victim {
            self.count_preempted();
            self.finish(victim, migratable(MigrationCause::Drain));
        }
    }
}

#[cfg(test)]
mod tests {
    //! Drains over the scheduler of `scheduler::tests::bench`, whose four regions, numbered 4 to
    //! 7, are device regions of 64, 64, 64 and 16 units.

    use std::time::{Duration, Instant};

    use crossbeam_channel::Receiver;
    use proto::request::{Event, MigrationCause, RequestId};
    use storage::runtime::{self, Completion};

    use super::super::tests::{A, Bench, OWNER_A, bench};
    use super::super::{Output, RequestStatus};

    fn scheduler() -> (Bench, Receiver<Output>) {
        let mut bench = bench(4096);
        let (output, outputs) = crossbeam_channel::unbounded();
        bench.scheduler.output = output;
        (bench, outputs)
    }

    /// The requests that left as migratable for `Drain`, in order.
    fn migrated(outputs: &Receiver<Output>) -> Vec<RequestId> {
        outputs
            .try_iter()
            .flat_map(|output| match output {
                Output::Events(events) => events,
                _ => Vec::new(),
            })
            .filter_map(|(id, event)| match event {
                Event::Migratable {
                    cause: MigrationCause::Drain,
                    denoised_steps: 0,
                    ..
                } => Some(id),
                _ => None,
            })
            .collect()
    }

    /// The requests the scheduler wrote into the submission queue.
    fn written(bench: &mut Bench) -> Vec<runtime::Request> {
        bench.scheduler.post().unwrap();
        bench
            .take()
            .into_iter()
            .map(|(_, request)| request)
            .collect()
    }

    /// A waiting request leaves at once, one that arrives during the drain at the next pass, and a
    /// running one at the deadline.
    #[test]
    fn a_drain_ends_queued_requests_at_once_and_running_ones_at_its_deadline() {
        let (mut bench, outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let queued = RequestId(1);
        let running = RequestId(2);
        let mut request = scheduler.requests[&queued].clone();
        request.id = running;
        request.status = RequestStatus::Running;
        request.queued = false;
        request.attachments.clear();
        scheduler.requests.insert(running, request);
        scheduler.waiting.push_back(queued);
        scheduler.running.push(running);

        let now = Instant::now();
        let (reply, _replied) = crossbeam_channel::bounded(1);
        scheduler.drain(
            MigrationCause::Drain,
            Some(now + Duration::from_secs(60)),
            false,
            reply,
        );
        assert_eq!(migrated(&outputs), [queued]);
        assert!(scheduler.requests.contains_key(&running));

        // A request that arrives while the drain runs leaves at the next pass.
        let mut arrived = scheduler.requests[&running].clone();
        arrived.id = RequestId(3);
        arrived.status = RequestStatus::Waiting;
        arrived.queued = true;
        scheduler.requests.insert(arrived.id, arrived);
        scheduler.waiting.push_back(RequestId(3));
        scheduler.drain_due(now);
        assert_eq!(migrated(&outputs), [RequestId(3)]);

        scheduler.drain_due(now + Duration::from_secs(61));
        assert_eq!(migrated(&outputs), [running]);
        assert!(scheduler.requests.is_empty());
    }

    /// A complete drain, before an epoch that processes requests otherwise, ends no request as
    /// migratable, however long it runs: the queued and the running requests stay to run here
    /// to their ends.
    #[test]
    fn a_complete_drain_keeps_every_request_it_holds() {
        let (mut bench, outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let queued = RequestId(1);
        let running = RequestId(2);
        let mut request = scheduler.requests[&queued].clone();
        request.id = running;
        request.status = RequestStatus::Running;
        request.queued = false;
        request.attachments.clear();
        scheduler.requests.insert(running, request);
        scheduler.waiting.push_back(queued);
        scheduler.running.push(running);

        let (reply, replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, None, false, reply);
        scheduler.drain_due(Instant::now() + Duration::from_secs(24 * 3600));
        assert_eq!(migrated(&outputs), Vec::<RequestId>::new());
        assert!(scheduler.requests.contains_key(&queued));
        assert!(scheduler.requests.contains_key(&running));
        assert!(
            replied.try_recv().is_err(),
            "the drain holds requests still"
        );
    }

    /// A drain to another layout gives back what is free in each device region, keeping what the
    /// live requests hold, one `Resize` per region at a time; each `Resized` is reported, and
    /// once nothing more frees no further `Resize` is asked for.
    #[test]
    fn a_shrinking_drain_gives_back_what_came_free_until_nothing_more_does() {
        let (mut bench, outputs) = scheduler();
        let scheduler = &mut bench.scheduler;
        *scheduler.kv.available_mut() = vec![10, 0, 0, 0];
        let (reply, _replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        scheduler.drain_due(Instant::now());

        let resize = runtime::Request::Resize {
            region: 4,
            units: 54,
        };
        let taken = {
            bench.scheduler.post().unwrap();
            bench.take()
        };
        assert_eq!(
            taken
                .iter()
                .map(|(_, request)| request.clone())
                .collect::<Vec<_>>(),
            [resize]
        );

        // Units still retiring once no request remains come free soon: the region is asked again.
        bench.scheduler.kv.retiring_mut()[1] = 3;
        bench.scheduler.drain_due(Instant::now());
        assert_eq!(
            written(&mut bench),
            [runtime::Request::Resize {
                region: 5,
                units: 64,
            }]
        );

        bench.complete(
            taken[0].0,
            &Completion::Resized {
                units: 54,
                evicted: Vec::new(),
            },
        );
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        assert_eq!(bench.scheduler.kv.capacity(0), 54);
        assert!(
            outputs
                .try_iter()
                .any(|output| matches!(output, Output::Shrunk(4, 54)))
        );

        // Nothing is free or retiring in region 4 any more.
        bench.scheduler.kv.available_mut()[0] = 0;
        bench.scheduler.kv.retiring_mut()[1] = 0;
        bench.scheduler.drain_due(Instant::now());
        assert!(written(&mut bench).is_empty());
    }

    /// The buffer pool writes a `Detach`'s response before the capacity words that show what it
    /// gave back: a shrinking drain whose last request was detached is responded to only once every
    /// device region responded to a `Resize` submitted after that response (SD §3.8).
    #[test]
    fn a_shrinking_drain_responds_after_a_resize_that_follows_the_last_detach() {
        let (mut bench, _outputs) = scheduler();
        bench.attach(&[(A, OWNER_A, 3)]);
        let scheduler = &mut bench.scheduler;
        let request = scheduler.requests.get_mut(&RequestId(1)).unwrap();
        request.status = RequestStatus::Running;
        request.queued = false;
        scheduler.running.push(RequestId(1));
        *scheduler.kv.available_mut() = vec![0; 4];

        // At its deadline the running request leaves, and its owner's `Detach` is passed to
        // group A's workers; nothing is free yet.
        let (reply, replied) = crossbeam_channel::bounded(1);
        scheduler.drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        assert!(bench.scheduler.requests.is_empty());
        let detach = |after| runtime::Request::Detach {
            owner: OWNER_A,
            after,
        };
        assert_eq!(bench.stamps(), [(A, detach(Vec::new()))]);
        bench.scheduler.stamped(vec![detach(vec![(A, 1)])]);
        bench.scheduler.post().unwrap();
        let taken = bench.take();
        let [(detached, ref request)] = taken[..] else {
            panic!("the `Detach` is written");
        };
        assert_eq!(*request, detach(vec![(A, 1)]));

        // Its response arrives with words that show nothing free: every device region is asked
        // once more, and the drain waits for the responses.
        bench.complete(detached, &Completion::Done);
        assert!(bench.responses().is_empty(), "its owner is forgotten");
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());
        bench.scheduler.post().unwrap();
        let resizes = bench.take();
        let regions: Vec<u8> = resizes
            .iter()
            .filter_map(|(_, request)| match request {
                runtime::Request::Resize { region, .. } => Some(*region),
                _ => None,
            })
            .collect();
        assert_eq!(regions, [4, 5, 6, 7]);

        for (id, request) in resizes {
            let runtime::Request::Resize { units, .. } = request else {
                continue;
            };
            let resized = Completion::Resized {
                units,
                evicted: Vec::new(),
            };
            bench.complete(id, &resized);
        }
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert_eq!(replied.try_recv(), Ok(()));
    }

    /// The host store of a block a request committed as it left holds the block's device copy
    /// until it ends: a shrinking drain is responded to only once the store was responded to and every
    /// device region responded to a `Resize` submitted after it, which takes the block (SD §3.8; a
    /// sleep then finds its regions holding no unit).
    #[test]
    fn a_shrinking_drain_responds_after_the_host_stores_of_its_blocks_end() {
        let (mut bench, _outputs) = scheduler();
        *bench.scheduler.kv.available_mut() = vec![0; 4];
        let store = runtime::Request::Store {
            group: A,
            keys: vec![storage::Key([7; 32])],
            tier: runtime::Tier::Host,
        };
        bench.scheduler.submit(store.clone());
        let taken = {
            bench.scheduler.post().unwrap();
            bench.take()
        };
        let [(stored, ref request)] = taken[..] else {
            panic!("the `Store` is written");
        };
        assert_eq!(*request, store);

        // No request remains and nothing is free, but the store is outstanding: no response.
        let (reply, replied) = crossbeam_channel::bounded(1);
        bench
            .scheduler
            .drain(MigrationCause::Drain, Some(Instant::now()), true, reply);
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());

        // The store ends; the words read with its response may not show the block's units yet, so
        // every device region is asked once more, and the drain waits for the responses.
        bench.complete(stored, &Completion::Stored { keys: Vec::new() });
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert!(replied.try_recv().is_err());
        bench.scheduler.post().unwrap();
        let resizes = bench.take();
        assert_eq!(resizes.len(), 4, "{resizes:?}");
        for (id, request) in resizes {
            let runtime::Request::Resize { units, .. } = request else {
                panic!("a `Resize` is written: {request:?}");
            };
            let resized = Completion::Resized {
                units,
                evicted: Vec::new(),
            };
            bench.complete(id, &resized);
        }
        while let Some((id, owner, request, completion)) =
            bench.scheduler.next_completion().unwrap()
        {
            bench.scheduler.responded(id, owner, request, completion);
        }
        bench.scheduler.drain_due(Instant::now());
        bench.scheduler.reply_at_boundary();
        assert_eq!(replied.try_recv(), Ok(()));
    }
}
