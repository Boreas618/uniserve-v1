//! Host-tier prefix loading and tail-copy completion.

use std::collections::HashSet;

use hlse_core::serving::{Input, Load};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use crate::scheduler::serving::{Loading, Places};
use crate::scheduler::{Scheduler, types};

impl Scheduler {
    /// `Load`: the host tier's blocks a waiting request's start reaches are copied into its
    /// owner's pages at their positions, a `Load` per block; once every one is answered the
    /// machine learns the identities of those loaded (`Load::loaded`) and admits the request,
    /// whose map finds those positions filled. The load waits its turn behind the loads the
    /// machine gave before it ([`Scheduler::start_loads`]).
    pub(in crate::scheduler::serving) fn load(&mut self, load: Load) {
        self.tier.loads_waiting.push_back(load);
        self.start_loads();
    }

    /// Starts the waiting loads in the machine's order while the next one's group has room for
    /// its request's record ([`Scheduler::spare_positions`]), or holds no running request and
    /// no load under way; the first that does not start waits, and those behind it with it, as
    /// preempted requests resume ([`Scheduler::readmit`]).
    ///
    /// A request waiting for its loads holds the pages placed for them while it is no running
    /// request. Loads started side by side into room for one of them would each hold part of
    /// it, and a load that finds a running request holding the room would take it from a
    /// request that runs. So a load starts only into the room its group's running requests and
    /// loads under way do not still need; a load short of room anyway (a running request grew
    /// into it) gives way to its group's shortage in the schedule's order like a running request
    /// ([`Scheduler::relieve`]).
    pub(in crate::scheduler) fn start_loads(&mut self) {
        // Track blocked groups so a full/short group preserves per-group FIFO load order without
        // head-of-line blocking loads queued for other groups with spare room.
        let mut blocked_groups = HashSet::new();
        let mut index = 0;
        while index < self.tier.loads_waiting.len() {
            let id = RequestId(self.tier.loads_waiting[index].request());
            let owner = self
                .requests
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            let home = self.requests.homes.get(&id).copied();
            let (Some(owner), Some(home)) = (owner, home) else {
                // The request has no owner to load into: nothing is loaded.
                let Some(load) = self.tier.loads_waiting.remove(index) else {
                    break;
                };
                self.take(load.loaded(Vec::new()));
                self.perform();
                continue;
            };
            if blocked_groups.contains(&home) {
                index += 1;
                continue;
            }
            // No load starts in a step whose decision found its group short.
            if self.exec.shortages.contains(&home) {
                blocked_groups.insert(home);
                index += 1;
                continue;
            }
            let busy = self.loading_in(home).next().is_some()
                || self.requests.homes.iter().any(|(request, group)| {
                    *group == home && self.serving.view(request.0).is_some()
                });
            if busy && self.spare_positions(home) < self.waiting_record(id) {
                blocked_groups.insert(home);
                index += 1;
                continue;
            }
            let Some(load) = self.tier.loads_waiting.remove(index) else {
                break;
            };
            self.begin_load(load, owner);
        }
    }

    /// Asks the pool for every block of `load` into `owner`'s pages.
    fn begin_load(&mut self, load: Load, owner: OwnerId) {
        let mut blocks = Vec::new();
        for (context, index, digest) in load.blocks() {
            let Some(&class) = self.arenas.contexts.get(*context) else {
                continue;
            };
            // Never ask the buffer pool to load from a class whose temporary host tier was
            // already detached.
            if !self.tier.has_host_class(class) {
                continue;
            }
            let at = self.position(class, *index);
            let key = Key(digest.0);
            self.pair.submit(runtime::Request::Load {
                owner,
                class,
                at,
                keys: vec![key],
            });
            blocks.push((class, at, key, None));
        }
        if blocks.is_empty() {
            self.take(load.loaded(Vec::new()));
            self.perform();
            return;
        }
        self.tier.loading.push(Loading {
            load,
            owner,
            blocks,
            short: Vec::new(),
            yielding: false,
            unfilled: Vec::new(),
            started: self.clock.now(),
        });
    }

    /// The pool found no room for the pages of `owner`'s block at `(class, at)` that a `Load`
    /// fills. The block waits, unanswered, while the request's group is relieved as for a
    /// prompt's reservation through the load's last block ([`Scheduler::relieve`]: cached
    /// blocks no request holds are reclaimed first, and the group's requests, this one among
    /// them, give way in the schedule's order): a load is the prompt's own positions, whose
    /// pages the request takes either way, and loading every block the host holds keeps what
    /// the request finds cached independent of the device's occupancy. A block of a load that
    /// gives way is not loaded.
    pub(in crate::scheduler::serving) fn load_short(&mut self, owner: OwnerId, class: u8, at: u32) {
        let Some(position) = self
            .tier
            .loading
            .iter()
            .position(|loading| loading.owner == owner)
        else {
            return;
        };
        let detached = !self.tier.has_host_class(class);
        let loading = &mut self.tier.loading[position];
        let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        else {
            return;
        };
        if loading.yielding || detached {
            loading.blocks[index].3 = Some(false);
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                self.finish_load(position);
            }
            return;
        }
        // The load's blocks the pool finds short in one turn are relieved once, for all it
        // lacks: the relief asked for the first frees the room the next ones wait for, until
        // they are asked again ([`Scheduler::load_room`]).
        let relieved = !loading.short.is_empty();
        if !loading.short.contains(&index) {
            loading.short.push(index);
        }
        if relieved {
            return;
        }
        let id = RequestId(loading.load.request());
        let last = loading
            .blocks
            .iter()
            .map(|block| block.1)
            .max()
            .unwrap_or(at);
        let top = (last as usize + 1).saturating_mul(self.arenas.block_size.max(1));
        let group = self
            .requests
            .get(&id)
            .and_then(|entry| entry.owner)
            .and_then(|(_, group)| self.group_index(group));
        if let Some(group) = group {
            self.relieve(
                id,
                group,
                top,
                Places::default(),
                "short of room for a host load",
            );
        }
    }

    /// Room returned to the pool (an eviction, a release, a detach or an arena's resize): the
    /// blocks whose loads found none are asked again, unless their class's host tier has since
    /// been detached.
    pub(in crate::scheduler) fn load_room(&mut self) {
        let mut loads = Vec::new();
        let mut finished = Vec::new();
        let hosted = &self.tier.hosted;
        let switch_hosted = &self.tier.switch_hosted;
        for (pos, loading) in self.tier.loading.iter_mut().enumerate() {
            for index in std::mem::take(&mut loading.short) {
                let (class, at, key, _) = loading.blocks[index];
                if hosted.contains(&class) || switch_hosted.contains(&class) {
                    loads.push(runtime::Request::Load {
                        owner: loading.owner,
                        class,
                        at,
                        keys: vec![key],
                    });
                } else {
                    loading.blocks[index].3 = Some(false);
                }
            }
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                finished.push(pos);
            }
        }
        for load in loads {
            self.pair.submit(load);
        }
        for pos in finished.into_iter().rev() {
            self.finish_load(pos);
        }
        self.start_loads();
    }

    /// The pool's answer to a block's `Load` of `owner`, at `(class, at)`: loaded (`Some`), the
    /// owner's pages filled with it (`Some(true)`) or the device holding it already
    /// (`Some(false)`), or not loaded (`None`). A `Load` whose blocks are all answered ends
    /// ([`Scheduler::finish_load`]).
    pub(in crate::scheduler::serving) fn loaded(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        loaded: Option<bool>,
    ) {
        let ok = loaded.is_some();
        let Some(position) = self.tier.loading.iter().position(|loading| {
            loading.owner == owner
                && loading
                    .blocks
                    .iter()
                    .any(|block| block.0 == class && block.1 == at && block.3.is_none())
        }) else {
            return;
        };
        let loading = &mut self.tier.loading[position];
        if let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        {
            loading.blocks[index].3 = Some(ok);
            if loaded == Some(false) {
                loading.unfilled.push(index);
            }
        }
        if loading.blocks.iter().any(|block| block.3.is_none()) {
            return;
        }
        self.finish_load(position);
    }

    /// Follows the copy of a tail an admission clones: the pool answers the `Clone` (request
    /// `number`) with the copy its workers carry out with the next batch of the copy's group
    /// (a batch of no rows when the group forms none: the request it fills forms no step
    /// meanwhile), and their `Finish` of that copy with `Cloned` once the owner's pages hold the
    /// tail; the request forms steps from then on.
    ///
    /// A refusal (the pool no longer holds the tail under its key), or a copy that failed or was
    /// given up at its bound, leaves the request's prefix without the positions the machine
    /// mapped there: the tail is a miss, as a block another session evicted is for a pin
    /// ([`Scheduler::map_settled`]). The request, which formed no step meanwhile, is preempted,
    /// the machine forgets the tail (keeping its host copy when the tier holds one), and the
    /// request is resumed from the blocks its group still caches, computing the tail's positions
    /// again on this engine. A refused tail took no page of the owner's, so its positions are
    /// not released. A clone the pool answers `Shortage` (no room for the copy's page) took no
    /// page either, and the tail stays cached: the request is preempted the same way and its
    /// resumption, once its group has room for its record, maps and clones the tail again. Only
    /// a request the machine cannot preempt, or a tail it does not know, ends as migratable, to
    /// compute its prefix where the daemon submits it again.
    ///
    /// The clone is a run of the request's admission map until it is answered whole: a miss of
    /// another run of the map gives back what the request holds only once the copy ended
    /// ([`Scheduler::map_settled`]), so no release of the tail's position overtakes the copy
    /// that fills it.
    pub(in crate::scheduler) fn copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        self.store_copied(number, request, completion);
        let (tail, refused, short, failed) = match (request, completion) {
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Copy { group, .. },
            ) => {
                self.blocks
                    .cloning
                    .insert(number.0, (*owner, *class, *at, *key));
                self.exec.pending_carriers.insert(*group, true);
                return;
            }
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Refused { cause },
            ) => (
                (*owner, *class, *at, *key),
                true,
                false,
                Some(format!(
                    "the buffer pool refused the request's tail: {cause:?}"
                )),
            ),
            // The pool found no room for the copy's page and gave its page set up: like a
            // refusal, it took no page at the tail's position.
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Shortage { .. },
            ) => (
                (*owner, *class, *at, *key),
                true,
                true,
                Some("the buffer pool had no room for the copy of the request's tail".to_owned()),
            ),
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                let Some(tail) = self.blocks.cloning.remove(&copy.0) else {
                    return;
                };
                let failed = (*completion != Completion::Cloned)
                    .then(|| format!("the copy of the request's tail ended {completion:?}"));
                (tail, false, false, failed)
            }
            _ => return,
        };
        let (owner, class, at, key) = tail;
        self.blocks.mapping_pins.remove(&(owner, class, at));
        let Some(id) = self.request_of(owner) else {
            return;
        };
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.binding.admission.pins = entry.binding.admission.pins.saturating_sub(1);
            entry.binding.admission.unanswered =
                entry.binding.admission.unanswered.saturating_sub(1);
        }
        let Some(message) = failed else {
            // The owner's pages hold the tail: the map settles with its other runs, a miss
            // among them giving back what it holds, the tail's page with it.
            self.map_settled(owner);
            return;
        };

        // The tail is a miss the request computes here, settled with the rest of its map.
        // A request that cannot be preempted yet settles the miss once it can
        // ([`Scheduler::map_settled`]).
        let block = self.blocks.catalogue.id_of(&key);
        match block {
            Some(block) => {
                tracing::warn!(
                    request = id.0,
                    %message,
                    "a request's tail is a miss: it computes the tail again"
                );
                // A refused clone took no page at the tail's position; a copy given up holds
                // the page it was filling, which the preemption releases. A clone short of room
                // leaves the tail cached, so the machine keeps it and the resumption maps it
                // again; any other failure forgets it.
                let unpinned = if refused { at.saturating_add(1) } else { at };
                let vanished = if short { Vec::new() } else { vec![block] };
                if let Some(entry) = self.requests.get_mut(&id) {
                    entry
                        .binding
                        .admission
                        .missing
                        .push((class, at, unpinned, vanished));
                }
                self.map_settled(owner);
            }
            _ => {
                self.migrate_away(id, message);
                self.perform();
            }
        }
    }

    /// Ends request `id`, a copy for which failed (`message`), as migratable: the machine ends it
    /// as cancelled, and its terminal tells the daemon to submit it again.
    fn migrate_away(&mut self, id: RequestId, message: String) {
        tracing::warn!(request = id.0, %message, "a request's copy failed: it migrates");
        if let Some(entry) = self.requests.get_mut(&id) {
            entry
                .delivery
                .terminal
                .get_or_insert(types::migratable(proto::request::MigrationCause::Transfer));
        }
        self.take(Input::Cancelled { request: id.0 });
    }
}
