//! The scheduler's end of its buffer-pool queue pair, doorbell relay, and KV decision bridges
//! (`specs/scheduler-design.md` §3.1, §3.5, §4.1; BP §9, §11).

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::batch::Batch;
use crossbeam_channel::Receiver;
use proto::request::RequestId;
use storage::runtime::{self, Cause, Completion, GroupId, OwnerId, Tier};
use storage::{Key, QueuePair};

use super::kv::{self, Kv, Step, span};
use super::{Error, Request, Scheduler, WorkerGroup};

/// The bytes of a record's length word in a ring of a queue pair (`storage::queue`): a ring of
/// `max_record()` bytes of record holds that many more.
const LENGTH_WORD: usize = 8;

/// The scheduler's end of its queue pair (SD §3.1, §3.5 `responded`, §4.1).
impl Scheduler {
    /// Takes a request for the buffer pool; a later [`Scheduler::post`] writes it into the
    /// submission queue. Nothing here touches the queue pair or waits.
    pub(super) fn submit(&mut self, request: runtime::Request) -> bool {
        if self.merge(&request) {
            return false;
        }
        self.kv.submitted(&request);

        let groups = match &request {
            runtime::Request::Release { owner, class, .. }
            | runtime::Request::Commit { owner, class, .. } => self.holders(*owner, Some(*class)),
            runtime::Request::Replicate {
                owner,
                class,
                group,
                ..
            } => {
                let mut groups = self.holders(*owner, Some(*class));
                if !groups.contains(group) {
                    groups.push(*group);
                }
                groups
            }
            runtime::Request::Detach { owner, .. } | runtime::Request::Lend { owner, .. } => {
                self.holders(*owner, None)
            }
            runtime::Request::Finish {
                copy, ok: false, ..
            } => self
                .outstanding
                .get(&copy.0)
                .and_then(|(_, copied, _)| self.copy_group(copied))
                .into_iter()
                .collect(),
            _ => {
                match self.release_ahead(&request) {
                    Some(key) => {
                        if let Some((_, _, following)) = self.stamping.get_mut(&key) {
                            following.push(request);
                        }
                    }
                    None => self.held.push(request),
                }
                return true;
            }
        };

        if let runtime::Request::Detach { owner, .. } = &request {
            self.owners.remove(owner);
            self.drop_unmapped(*owner);
        }
        self.hand(request, groups);
        true
    }

    /// Drops the completions `unmapped` holds that `owner` leaving concerns.
    pub(super) fn drop_unmapped(&mut self, owner: OwnerId) {
        self.unmapped.remove(&owner);
        for waiting in self.unmapped.values_mut() {
            waiting.retain(|(_, _, request, _)| owner_of(request) != Some(owner));
        }
        self.unmapped.retain(|_, waiting| !waiting.is_empty());
    }

    /// Hands `request` to the executor for the stamps of `groups` and keeps it in `stamping`.
    fn hand(&mut self, request: runtime::Request, groups: Vec<GroupId>) {
        if groups.is_empty() {
            self.held.push(request);
            return;
        }

        let key = self.next_submission;
        self.next_submission += 1;
        for &group in &groups {
            self.executor.stamp(group, vec![request.clone()]);
        }
        let count = u8::try_from(groups.len()).unwrap_or(u8::MAX);
        self.stamping.insert(key, (request, count, Vec::new()));
    }

    /// Raises the count of a held or waiting `Allocate` that `request` continues.
    fn merge(&mut self, request: &runtime::Request) -> bool {
        let runtime::Request::Allocate {
            owner,
            class,
            at,
            count,
            units,
        } = *request
        else {
            return false;
        };
        if units > 0 {
            return false;
        }

        let continues = |held: &runtime::Request| {
            matches!(
                *held,
                runtime::Request::Allocate {
                    owner: o,
                    class: c,
                    at: a,
                    count: n,
                    units: u,
                } if o == owner && c == class && u == units && a.checked_add(n) == Some(at)
            )
        };
        let waiting = self
            .stamping
            .values_mut()
            .flat_map(|(_, _, following)| following.iter_mut());
        let found = self
            .held
            .iter_mut()
            .rev()
            .chain(waiting)
            .find(|held| continues(held));

        match found {
            Some(runtime::Request::Allocate { count: held, .. }) => {
                *held = held.saturating_add(count);
                true
            }
            _ => false,
        }
    }

    /// The key of the latest `Release` being stamped that frees positions `request` names.
    fn release_ahead(&self, request: &runtime::Request) -> Option<u64> {
        if !matches!(
            request,
            runtime::Request::Allocate { .. }
                | runtime::Request::Pin { .. }
                | runtime::Request::Load { .. }
                | runtime::Request::Clone { .. }
        ) {
            return None;
        }

        self.stamping
            .iter()
            .filter(|(_, (waiting, _, _))| {
                matches!(waiting, runtime::Request::Release { .. }) && overlap(request, waiting)
            })
            .map(|(key, _)| *key)
            .max()
    }

    /// Takes the requests the executor returns ([`super::Message::Submit`]).
    pub(super) fn stamped(&mut self, requests: Vec<runtime::Request>) {
        for mut request in requests {
            let stamps = stamps_of(&mut request)
                .map(std::mem::take)
                .unwrap_or_default();

            let key = self
                .stamping
                .iter()
                .filter(|(_, (waiting, _, _))| {
                    let mut waiting = waiting.clone();
                    let gathered = stamps_of(&mut waiting)
                        .map(std::mem::take)
                        .unwrap_or_default();
                    waiting == request
                        && !gathered
                            .iter()
                            .any(|(group, _)| stamps.iter().any(|(stamp, _)| stamp == group))
                })
                .map(|(key, _)| *key)
                .min();

            let Some(key) = key else {
                if let runtime::Request::Finish { copy, .. } = &request {
                    self.copies.remove(&copy.0);
                }
                if let Some(after) = stamps_of(&mut request) {
                    *after = stamps;
                }
                self.held.push(request);
                continue;
            };
            let Some((waiting, remaining, _)) = self.stamping.get_mut(&key) else {
                continue;
            };
            if let Some(after) = stamps_of(waiting) {
                after.extend(stamps);
            }
            *remaining = remaining.saturating_sub(1);
            if *remaining == 0
                && let Some((waiting, _, following)) = self.stamping.remove(&key)
            {
                self.held.push(waiting);
                self.held.extend(following);
            }
        }
    }

    /// Writes the held requests into the submission queue, in order, while both queues have room.
    pub(super) fn post(&mut self) -> Result<(), Error> {
        let ring = self.queue.max_record() + LENGTH_WORD;
        let mut owed: usize = self
            .outstanding
            .values()
            .map(|&(.., bytes)| bytes)
            .fold(0, usize::saturating_add);

        let mut requests = std::mem::take(&mut self.held).into_iter();
        let mut record = Vec::new();
        let mut waiting = false;
        let mut posted = Ok(());
        for request in requests.by_ref() {
            let bytes = self.response_bytes(&request);
            let finish = matches!(request, runtime::Request::Finish { .. });
            let list = matches!(request, runtime::Request::List);
            if owed.saturating_add(bytes) > ring {
                if !list {
                    waiting = true;
                }
                self.held.push(request);
                continue;
            }
            if waiting && !finish && !list {
                self.held.push(request);
                continue;
            }

            record.clear();
            let number = self.next_submission;
            request.encode(runtime::RequestId(number), &mut record);
            match self.queue.submit(&record) {
                Ok(true) => {}
                Ok(false) => {
                    self.held.push(request);
                    break;
                }
                Err(error) => {
                    self.held.push(request);
                    posted = Err(storage_error(error));
                    break;
                }
            }
            let owner = self.acting_owner(&request);
            self.next_submission += 1;
            owed = owed.saturating_add(bytes);
            self.outstanding.insert(number, (owner, request, bytes));
        }
        self.held.extend(requests);
        posted
    }

    /// Reads the next completion the scheduler applies from the completion queue.
    #[expect(
        clippy::type_complexity,
        reason = "a completion is applied with the number, owner and request it responds, which \
                  are the storage interface's own types"
    )]
    pub(super) fn next_completion(
        &mut self,
    ) -> Result<
        Option<(
            runtime::RequestId,
            Option<OwnerId>,
            runtime::Request,
            Completion,
        )>,
        Error,
    > {
        let mut record = Vec::new();
        while self
            .queue
            .next_completion(&mut record)
            .map_err(storage_error)?
        {
            let (id, completion) = Completion::decode(&record).map_err(storage_error)?;
            let (owner, request, bytes) = self.outstanding.remove(&id.0).ok_or_else(|| {
                Error::Storage(format!(
                    "a completion responds to request {}, which is not outstanding",
                    id.0
                ))
            })?;
            self.learn(&request, &completion);
            if Self::gives_back(&request) {
                for (region, _) in self.kv.device_regions() {
                    self.released[region] = true;
                }
            }

            if let runtime::Request::Finish { copy, .. } = request {
                if let Some((owner, copied)) = self.matched_finish(id, copy, request, &completion) {
                    return Ok(Some((copy, owner, copied, completion)));
                }
                continue;
            }
            let applied = kv::covered(&request, &completion);
            if self.matched(id, owner, &request, &applied, &completion, bytes) {
                return Ok(Some((id, owner, applied, completion)));
            }
        }
        Ok(None)
    }

    fn matched(
        &mut self,
        id: runtime::RequestId,
        owner: Option<OwnerId>,
        request: &runtime::Request,
        applied: &runtime::Request,
        completion: &Completion,
        bytes: usize,
    ) -> bool {
        if matches!(completion, Completion::Copy { .. }) {
            self.outstanding
                .insert(id.0, (owner, applied.clone(), bytes));
        }

        let gives = matches!(
            completion,
            Completion::Allocated { .. }
                | Completion::Pinned { .. }
                | Completion::Imported { .. }
                | Completion::Copy { .. }
                | Completion::Replicated { .. }
        );
        let outlives = matches!(completion, Completion::Committed);
        if (self.forgotten(owner) && !outlives) || (gives && self.superseded(id.0, owner, request))
        {
            if let Completion::Copy { group, .. } = completion {
                self.give_up_copy(id, *group);
            }
            return false;
        }

        for (group, slot) in self.mapped(owner, request, completion) {
            self.give(group, slot, id, request.clone(), completion.clone());
        }

        if let (runtime::Request::Attach { owner, .. }, Completion::Attached { slot }) =
            (request, completion)
        {
            for (group, number, waited, given) in self.unmapped.remove(owner).unwrap_or_default() {
                self.give(group, Ok(*slot), number, waited, given);
            }
        }
        true
    }

    fn give(
        &mut self,
        group: GroupId,
        slot: Result<u32, OwnerId>,
        id: runtime::RequestId,
        request: runtime::Request,
        completion: Completion,
    ) {
        let slot = match slot {
            Ok(slot) => slot,
            Err(owner) => {
                let waiting = self.unmapped.entry(owner).or_default();
                waiting.push((group, id, request, completion));
                return;
            }
        };
        if let Completion::Copy {
            group: copier,
            keys,
            ..
        } = &completion
        {
            let tokens = self.copy_tokens(&request, keys, *copier);
            let bound = Instant::now() + self.config.copy_timeout(tokens);
            self.copies.insert(id.0, (*copier, bound));
        }
        self.executor.map(group, slot, id, request, completion);
    }

    fn give_up_copy(&mut self, copy: runtime::RequestId, group: GroupId) {
        self.copies.remove(&copy.0);
        let give_up = runtime::Request::Finish {
            copy,
            ok: false,
            after: Vec::new(),
        };
        self.hand(give_up, vec![group]);
    }

    /// Gives up every copy that has not finished by its bound (SD §4.4).
    pub(super) fn give_up_late_copies(&mut self, now: Instant) {
        let late: Vec<(u64, GroupId)> = self
            .copies
            .iter()
            .filter(|(_, (_, bound))| *bound <= now)
            .map(|(&copy, &(group, _))| (copy, group))
            .collect();
        for (copy, group) in late {
            self.give_up_copy(runtime::RequestId(copy), group);
        }
    }

    fn copy_tokens(&self, request: &runtime::Request, keys: &[Key], group: GroupId) -> u32 {
        let Some(shapes) = self.group(group).map(WorkerGroup::cache_groups) else {
            return 0;
        };
        let class_of = |key: &Key| match request {
            runtime::Request::Load { class, .. } | runtime::Request::Clone { class, .. } => {
                Some(*class)
            }
            runtime::Request::Store { .. } => self.kv.class_of(key),
            _ => None,
        };
        keys.iter()
            .filter_map(class_of)
            .filter_map(|class| shapes.get(usize::from(class)))
            .map(|&(_, block)| block)
            .fold(0, u32::saturating_add)
    }

    fn matched_finish(
        &mut self,
        id: runtime::RequestId,
        copy: runtime::RequestId,
        finish: runtime::Request,
        completion: &Completion,
    ) -> Option<(Option<OwnerId>, runtime::Request)> {
        if *completion == (Completion::Refused { cause: Cause::Copy }) {
            return None;
        }
        let (owner, copied, _) = self.outstanding.remove(&copy.0)?;
        if self.forgotten(owner) {
            return None;
        }

        let fills = matches!(
            completion,
            Completion::Loaded | Completion::Cloned | Completion::Duplicate
        );
        if fills {
            if self.superseded(copy.0, owner, &copied) {
                return None;
            }
            if let Some(group) = self.copy_group(&copied) {
                let slot = self.slot_of(owner, group);
                self.give(group, slot, id, finish, completion.clone());
            }
        }
        Some((owner, copied))
    }

    /// Reads the capacity words of every region this queue pair uses into [`Kv`].
    fn read_words(&mut self) {
        let words: Vec<(usize, [u32; 3])> = self
            .registers
            .capacity
            .iter()
            .filter_map(|&(number, word)| {
                let region = self.kv.region_index(number)?;
                let first = usize::try_from(word).unwrap_or(usize::MAX);
                let word = |at: usize| self.word(first.saturating_add(at));
                Some((region, [word(0), word(1), word(2)]))
            })
            .collect();
        for (region, words) in words {
            self.kv.set_words(region, words);
        }
    }

    /// Reads capacity words and updates each region's available units in [`Kv`].
    pub(super) fn read_capacity(&mut self) {
        self.read_words();
        let copying = self.copying();
        let waiting = self
            .stamping
            .values()
            .flat_map(|(_, _, following)| following.iter());
        let without_response = self
            .outstanding
            .iter()
            .filter(|(number, _)| !copying.contains(number))
            .map(|(_, (_, request, _))| request);
        let asked: Vec<(usize, u32)> = self
            .held
            .iter()
            .chain(waiting)
            .chain(without_response)
            .flat_map(|request| self.taken(request))
            .collect();
        self.kv.read_capacity(&asked);
    }

    pub(super) fn learn(&mut self, request: &runtime::Request, completion: &Completion) {
        self.read_words();
        let copied;
        let (asked, copy) = match request {
            runtime::Request::Finish { copy, after, .. } => match self.outstanding.get(&copy.0) {
                Some((_, request, _)) => {
                    copied = request.clone();
                    (&copied, Some(kv::stamped_groups(after)))
                }
                None => return,
            },
            request => (request, None),
        };
        let holder = owner_of(asked)
            .and_then(|owner| self.owners.get(&owner))
            .and_then(|id| self.requests.get(id));
        let evicted = self
            .kv
            .learn((asked, copy), holder, completion, &self.groups);
        self.count_evicted(evicted);
    }

    /// Installs the head of each region's eviction order ahead of unwritten requests.
    pub(super) fn install_victims(&mut self) {
        self.read_words();
        let mut taking = vec![0u32; self.kv.region_count()];
        let waiting = self
            .stamping
            .values()
            .flat_map(|(_, _, following)| following.iter());
        for request in self.held.iter().chain(waiting) {
            for (region, units) in self.taken(request) {
                if let Some(taken) = taking.get_mut(region) {
                    *taken = taken.saturating_add(units);
                }
            }
        }
        let pending = self
            .outstanding
            .values()
            .map(|(_, request, _)| match request {
                runtime::Request::Commit { .. } => 1,
                runtime::Request::Store {
                    keys,
                    tier: Tier::Host,
                    ..
                }
                | runtime::Request::Prefetch { keys, .. } => keys.len(),
                _ => 0,
            })
            .sum::<usize>();
        let pending = u32::try_from(pending).unwrap_or(u32::MAX);
        let shrinking = self.draining.as_ref().is_some_and(|(.., shrink)| *shrink);

        let (installing, list) = self.kv.victims(
            (&taking, pending),
            (shrinking, self.running.len()),
            &self.config,
            &self.groups,
        );
        let replaced = |held: &runtime::Request| {
            installing.iter().any(|victims| match (held, victims) {
                (
                    runtime::Request::Victims { region: held, .. },
                    runtime::Request::Victims { region, .. },
                ) => held == region,
                _ => false,
            })
        };
        self.held.retain(|held| !replaced(held));
        self.held.splice(0..0, installing);
        if list {
            self.submit(runtime::Request::List);
        }
    }

    fn copying(&self) -> HashSet<u64> {
        let stamped = self
            .stamping
            .values()
            .flat_map(|(request, _, following)| std::iter::once(request).chain(following.iter()));
        let finishes = self
            .held
            .iter()
            .chain(stamped)
            .chain(self.outstanding.values().map(|(_, request, _)| request))
            .filter_map(|request| match request {
                runtime::Request::Finish { copy, .. } => Some(copy.0),
                _ => None,
            });
        self.copies.keys().copied().chain(finishes).collect()
    }

    fn word(&self, index: usize) -> u32 {
        let value = self.queue.register(index).load(Ordering::Acquire);
        u32::try_from(value).unwrap_or(u32::MAX)
    }

    fn forgotten(&self, owner: Option<OwnerId>) -> bool {
        owner.is_some_and(|owner| !self.owners.contains_key(&owner))
    }

    fn acting_owner(&self, request: &runtime::Request) -> Option<OwnerId> {
        match request {
            runtime::Request::Finish { copy, .. } => {
                self.outstanding.get(&copy.0).and_then(|(owner, ..)| *owner)
            }
            request => owner_of(request),
        }
    }

    fn slot_of(&self, owner: Option<OwnerId>, group: GroupId) -> Result<u32, OwnerId> {
        owner
            .and_then(|owner| self.request_of(owner))
            .and_then(|request| request.slot_or_pending_owner(group))
            .unwrap_or(Ok(0))
    }

    fn holders(&self, owner: OwnerId, class: Option<u8>) -> Vec<GroupId> {
        let Some(request) = self.request_of(owner) else {
            return Vec::new();
        };
        let Some((home, _)) = request.attachment(owner) else {
            return Vec::new();
        };
        let mut groups = vec![home];
        let Some(writer) = self.group(home) else {
            return groups;
        };

        let classes = match class {
            Some(class) => class..class.saturating_add(1),
            None => 0..self.kv.class_count(),
        };
        for (group, other) in request.attached_groups() {
            if other == owner || groups.contains(&group) {
                continue;
            }
            let Some(reader) = self.group(group) else {
                continue;
            };
            if classes
                .clone()
                .any(|class| reader.reads_class_from(writer, class))
            {
                groups.push(group);
            }
        }
        groups
    }

    fn copy_group(&self, request: &runtime::Request) -> Option<GroupId> {
        match request {
            runtime::Request::Store { group, .. } => Some(*group),
            runtime::Request::Load { owner, .. }
            | runtime::Request::Clone { owner, .. }
            | runtime::Request::Save { owner, .. }
            | runtime::Request::Restore { owner, .. } => self
                .request_of(*owner)
                .and_then(|row| row.attachment(*owner))
                .map(|(group, _)| group),
            _ => None,
        }
    }

    fn mapped(
        &self,
        owner: Option<OwnerId>,
        request: &runtime::Request,
        completion: &Completion,
    ) -> Vec<(GroupId, Result<u32, OwnerId>)> {
        match (request, completion) {
            (runtime::Request::Attach { group, .. }, Completion::Attached { slot }) => {
                vec![(*group, Ok(*slot))]
            }
            (runtime::Request::Import { owner, .. }, Completion::Imported { .. }) => self
                .holders(*owner, None)
                .into_iter()
                .map(|group| (group, self.slot_of(Some(*owner), group)))
                .collect(),
            (_, Completion::Copy { group, .. }) => vec![(*group, self.slot_of(owner, *group))],
            (
                runtime::Request::Allocate {
                    owner, class, at, ..
                }
                | runtime::Request::Pin {
                    owner, class, at, ..
                },
                Completion::Allocated { .. } | Completion::Pinned { .. },
            ) => self
                .holders(*owner, Some(*class))
                .into_iter()
                .filter(|group| self.reads_where_written(*owner, (*class, *at), *group))
                .map(|group| (group, self.slot_of(Some(*owner), group)))
                .collect(),
            (runtime::Request::Replicate { owner, group, .. }, Completion::Replicated { .. }) => {
                vec![(*group, self.slot_of(Some(*owner), *group))]
            }
            _ => Vec::new(),
        }
    }

    fn superseded(&self, number: u64, owner: Option<OwnerId>, request: &runtime::Request) -> bool {
        if owner.is_none() {
            return false;
        }
        let names = |other: &runtime::Request| {
            matches!(
                other,
                runtime::Request::Release { .. }
                    | runtime::Request::Commit { .. }
                    | runtime::Request::Replicate { .. }
            ) && overlap(request, other)
        };

        self.stamping.values().any(|(waiting, _, _)| names(waiting))
            || self.held.iter().any(names)
            || self
                .outstanding
                .iter()
                .any(|(later, (_, other, _))| *later > number && names(other))
    }

    /// Per region (by index), the units `request` takes from its target regions.
    pub(super) fn taken(&self, request: &runtime::Request) -> Vec<(usize, u32)> {
        if let runtime::Request::Replicate {
            owner,
            at,
            from,
            group,
            ..
        } = *request
        {
            return self
                .request_of(owner)
                .map(|row| self.receiving(row, (at, group, from)))
                .unwrap_or_default();
        }
        if let runtime::Request::Import { owner, tables, .. } = request {
            let mut taken = Vec::new();
            for (class, _, count) in tables {
                let each = self.kv.block_units(*class, 0).unwrap_or(0);
                for region in self.class_regions(*owner, *class).unwrap_or_default() {
                    taken.push((region, count.saturating_mul(each)));
                }
            }
            return taken;
        }
        if let runtime::Request::Prefetch {
            class, units, keys, ..
        } = request
        {
            let count = u32::try_from(keys.len()).unwrap_or(u32::MAX);
            return self
                .kv
                .host_block(*class, *units)
                .map_or_else(Vec::new, |(region, each)| {
                    vec![(region, count.saturating_mul(each))]
                });
        }
        let (owner, class, count, units) = match request {
            runtime::Request::Allocate {
                owner,
                class,
                count,
                units,
                ..
            } => (*owner, *class, *count, *units),
            runtime::Request::Load {
                owner,
                class,
                at,
                keys,
            } => {
                let size = self.request_of(*owner).and_then(|row| {
                    let (group, _) = row.attachment(*owner)?;
                    self.kv
                        .encoding_size(row, (*class, *at), group, &self.groups)
                });
                let count = u32::try_from(keys.len()).unwrap_or(u32::MAX);
                (*owner, *class, count, size.unwrap_or(0))
            }
            runtime::Request::Clone { owner, class, .. } => (*owner, *class, 1, 0),
            runtime::Request::Pin {
                owner,
                class,
                at,
                keys,
            } => {
                let Some(row) = self.request_of(*owner) else {
                    return Vec::new();
                };
                let Some((group, _)) = row.attachment(*owner) else {
                    return Vec::new();
                };
                let Some(holder) = self.group(group) else {
                    return Vec::new();
                };
                let positions = (*at..).zip(keys);
                return positions
                    .flat_map(|(at, key)| {
                        let size = self
                            .kv
                            .encoding_size(row, (*class, at), group, &self.groups);
                        self.kv.evictable(key, holder, size.unwrap_or(0))
                    })
                    .collect();
            }
            _ => return Vec::new(),
        };
        let Some(regions) = self.class_regions(owner, class) else {
            return Vec::new();
        };

        let each = self.kv.block_units(class, units).unwrap_or(0);
        regions
            .into_iter()
            .map(|region| (region, count.saturating_mul(each)))
            .collect()
    }

    /// The group of `owner`'s attachment.
    pub(super) fn owner_group(&self, owner: OwnerId) -> Option<&WorkerGroup> {
        let (group, _) = self.request_of(owner)?.attachment(owner)?;
        self.group(group)
    }

    /// The regions, as indices, owner `owner`'s blocks of `class` are taken from.
    pub(super) fn class_regions(&self, owner: OwnerId, class: u8) -> Option<Vec<usize>> {
        Some(Kv::class_regions(self.owner_group(owner)?, class))
    }

    /// The most bytes the completion of `request` takes in the completion queue (BP §11).
    fn response_bytes(&self, request: &runtime::Request) -> usize {
        if let runtime::Request::Finish { copy, .. } = request
            && self.outstanding.contains_key(&copy.0)
        {
            return 0;
        }

        const KEY: usize = 32;
        const RUN: usize = 9;
        const LIST: usize = 4;
        let copy = |keys: usize, from: usize, to: usize, evicted: usize| {
            1 + LIST
                + KEY.saturating_mul(keys)
                + LIST
                + RUN.saturating_mul(from)
                + LIST
                + RUN.saturating_mul(to)
                + LIST
                + KEY.saturating_mul(evicted)
        };
        let shape = |owner: OwnerId, class: u8, units: u32| {
            self.kv.block_shape(self.owner_group(owner)?, class, units)
        };

        let fields = match request {
            runtime::Request::Detach { .. }
            | runtime::Request::Release { .. }
            | runtime::Request::Commit { .. }
            | runtime::Request::Victims { .. } => Some(0),
            runtime::Request::Attach { .. } => Some(4),
            runtime::Request::Prefetch {
                class, units, keys, ..
            } => {
                let each = self
                    .kv
                    .host_block(*class, *units)
                    .map_or(0, |(_, each)| each);
                Some(4 + LIST + KEY.saturating_mul(keys.len().saturating_mul(each as usize)))
            }
            runtime::Request::Finish { .. } => Some(LIST),
            runtime::Request::Allocate {
                owner,
                class,
                count,
                units,
                ..
            } => shape(*owner, *class, *units).map(|(runs, units)| {
                let runs = runs.saturating_mul(*count as usize);
                LIST + RUN.saturating_mul(runs)
                    + LIST
                    + KEY.saturating_mul(runs.saturating_mul(units))
            }),
            runtime::Request::Pin {
                owner, class, keys, ..
            } => shape(*owner, *class, 0)
                .map(|(runs, _)| LIST + RUN.saturating_mul(runs.saturating_mul(keys.len())) + 4),
            runtime::Request::Clone { owner, class, .. } => shape(*owner, *class, 0)
                .map(|(runs, units)| copy(1, runs, runs, runs.saturating_mul(units))),
            runtime::Request::Load {
                owner, class, keys, ..
            } => shape(*owner, *class, 0).map(|(runs, units)| {
                let keys = keys.len();
                let blocks = runs.saturating_mul(keys);
                copy(keys, keys, blocks, blocks.saturating_mul(units))
            }),
            runtime::Request::Store {
                keys,
                tier: Tier::Remote,
                ..
            }
            | runtime::Request::Evict { keys } => Some(LIST + KEY.saturating_mul(keys.len())),
            runtime::Request::Store { group, keys, .. } => self
                .group(*group)
                .and_then(|group| self.kv.store_bytes(group, keys, &copy)),
            runtime::Request::Save { units, .. } => Some(copy(1, 1, 1, *units as usize)),
            runtime::Request::Restore { .. } => Some(copy(1, 1, 1, 0)),
            runtime::Request::Import { owner, tables, .. } => {
                tables
                    .iter()
                    .try_fold(LIST + LIST, |bytes, (class, _, count)| {
                        let (runs, units) = shape(*owner, *class, 0)?;
                        let runs = runs.saturating_mul(*count as usize);
                        Some(
                            bytes
                                + RUN.saturating_mul(runs)
                                + KEY.saturating_mul(runs.saturating_mul(units)),
                        )
                    })
            }
            runtime::Request::Lend { .. } => Some(0),
            runtime::Request::Resize { region, units } => self
                .kv
                .region_index(*region)
                .map(|index| self.kv.tail_units(index, *units))
                .map(|tail| 4 + LIST + KEY * tail as usize),
            runtime::Request::Replicate {
                owner,
                class,
                at,
                from,
                group,
                ..
            } => self
                .request_of(*owner)
                .zip(self.group(*group))
                .map(|(row, reader)| {
                    let receiving = self.receiving(row, (*at, *group, *from));
                    let runs = reader.regions(*class).len() + receiving.len();
                    let evicted = receiving.iter().map(|(_, units)| *units as usize).sum();
                    LIST + RUN.saturating_mul(runs) + LIST + KEY.saturating_mul(evicted)
                }),
            runtime::Request::List | runtime::Request::Tail { .. } => None,
        };

        let ring = self.queue.max_record() + LENGTH_WORD;
        fields.map_or(ring, |fields| {
            let record = 8usize.saturating_add(1).saturating_add(fields.max(1));
            record
                .checked_next_multiple_of(8)
                .map_or(ring, |padded| (padded + LENGTH_WORD).min(ring))
        })
    }

    /// Whether the end of `request` may give units of the scheduler's regions back.
    pub(super) fn gives_back(request: &runtime::Request) -> bool {
        match request {
            runtime::Request::Detach { .. }
            | runtime::Request::Release { .. }
            | runtime::Request::Evict { .. }
            | runtime::Request::Commit { .. }
            | runtime::Request::Lend { .. }
            | runtime::Request::Import { .. }
            | runtime::Request::Load { .. }
            | runtime::Request::Clone { .. }
            | runtime::Request::Save { .. }
            | runtime::Request::Restore { .. }
            | runtime::Request::Finish { .. }
            | runtime::Request::Replicate { .. } => true,
            runtime::Request::Store { tier, .. } => *tier == Tier::Host,
            runtime::Request::Attach { .. }
            | runtime::Request::Allocate { .. }
            | runtime::Request::Pin { .. }
            | runtime::Request::Victims { .. }
            | runtime::Request::Prefetch { .. }
            | runtime::Request::List
            | runtime::Request::Tail { .. }
            | runtime::Request::Resize { .. } => false,
        }
    }

    /// Whether a request that gives units back or a `Resize` is still pending or outstanding.
    pub(super) fn giving_back(&self) -> bool {
        let pending = |request: &runtime::Request| {
            Self::gives_back(request) || matches!(request, runtime::Request::Resize { .. })
        };
        let stamping = self
            .stamping
            .values()
            .any(|(request, _, following)| pending(request) || following.iter().any(pending));
        stamping
            || self.held.iter().any(pending)
            || self
                .outstanding
                .values()
                .any(|(_, request, _)| pending(request))
    }

    /// Whether a `Resize` of region `number` is held or outstanding: one at a time per region.
    pub(super) fn resizing_region(&self, number: u8) -> bool {
        let of = |request: &runtime::Request| match request {
            runtime::Request::Resize { region, .. } => *region == number,
            _ => false,
        };
        self.held.iter().any(of) || self.outstanding.values().any(|(_, request, _)| of(request))
    }

    /// Whether a `Save` for the owner `save` names is held or outstanding: one `Save` per request.
    pub(super) fn saving(&self, save: &runtime::Request) -> bool {
        let runtime::Request::Save { owner, .. } = save else {
            return false;
        };
        let of = |request: &runtime::Request| match request {
            runtime::Request::Save { owner: other, .. } => other == owner,
            _ => false,
        };
        self.held.iter().any(of) || self.outstanding.values().any(|(_, request, _)| of(request))
    }

    /// The keys a `Store` to the host held or outstanding names.
    pub(super) fn host_stores(&self) -> HashSet<Key> {
        self.held
            .iter()
            .chain(self.outstanding.values().map(|(_, request, _)| request))
            .filter_map(|request| match request {
                runtime::Request::Store {
                    keys,
                    tier: Tier::Host,
                    ..
                } => Some(keys),
                _ => None,
            })
            .flatten()
            .copied()
            .collect()
    }

    /// Offloads device pages to the host tier when enabled.
    pub(super) fn offload(&mut self, pages: &[u64]) {
        if !self.budget.host_tier {
            return;
        }
        let storing = self.host_stores();
        for store in self.kv.offload(pages, &storing, &self.groups) {
            self.submit(store);
        }
    }
}

/// The scheduler's side of its KV decisions (`kv`).
impl Scheduler {
    /// What the scheduler states of itself to a KV decision at this step.
    pub(super) fn kv_step(&self) -> Step<'_> {
        Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        }
    }

    /// The first round of request `id`'s admission ([`Kv::admission_requests`]).
    pub(super) fn admission_requests(&mut self, id: RequestId) -> Vec<runtime::Request> {
        let crossings = match self.requests.get(&id) {
            Some(request) if request.is_video() => Some(self.crossings_of(request)),
            Some(_) => None,
            None => return Vec::new(),
        };
        let step = Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        };
        let Some(request) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        if let Some(crossings) = crossings {
            request.install_crossings(crossings);
        }
        self.kv.admission_requests(request, &step)
    }

    /// One more round of request `id`'s admission ([`Kv::missing_requests`]).
    pub(super) fn missing_requests(&mut self, id: RequestId) -> Vec<runtime::Request> {
        let step = Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        };
        let Some(request) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        self.kv.missing_requests(request, &step)
    }

    /// What the response `completion` to `asked` states of request `id`'s tables ([`Kv::filled`]).
    pub(super) fn filled(
        &mut self,
        id: RequestId,
        asked: &runtime::Request,
        completion: &Completion,
    ) -> Vec<runtime::Request> {
        let step = Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        };
        let Some(request) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        self.kv.filled(request, (asked, completion), &step)
    }

    /// Whether the admission of request `id` waits for a `List`, asking one when due.
    pub(super) fn awaits_listing(&mut self, id: RequestId, expected: u32) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let (waits, ask) = self
            .kv
            .awaits_listing(request, expected, &self.groups, &self.budget);
        if ask {
            self.submit(runtime::Request::List);
        }
        waits
    }

    /// Per region, the units the running requests still need to reach their next call and
    /// watermark, plus unasked video crossings.
    pub(super) fn admission_reserve(&self) -> Vec<u32> {
        let running = || self.running.iter().filter_map(|id| self.requests.get(id));
        let mut reserve = self.kv.admission_reserve(running(), &self.kv_step());
        for request in running() {
            for (at, group, from) in request.unasked_crossings() {
                if !request.reads_result(at, &self.groups) {
                    continue;
                }
                for (region, units) in self.receiving(request, (at, group, from)) {
                    if let Some(reserved) = reserve.get_mut(region) {
                        *reserved = reserved.saturating_add(units);
                    }
                }
            }
        }
        reserve
    }

    /// Per region, the units the admission of `request` with a prefix hit of `hit` allocates.
    pub(super) fn units_needed(&self, request: &Request, hit: u32) -> Vec<u32> {
        let units = self
            .kv
            .units_needed(request, hit, &self.groups, &self.budget);
        self.with_crossings(request, units)
    }

    /// Per region, the units `request`'s admission holds alone.
    pub(super) fn units_alone(&self, request: &Request) -> Vec<u32> {
        let units = self.kv.units_alone(request, &self.groups, &self.budget);
        self.with_crossings(request, units)
    }

    fn with_crossings(&self, request: &Request, mut units: Vec<u32>) -> Vec<u32> {
        if !request.is_video() {
            return units;
        }
        for (at, group, from, _) in self.crossings_of(request) {
            for (region, taken) in self.receiving(request, (at, group, from)) {
                if let Some(units) = units.get_mut(region) {
                    *units = units.saturating_add(taken);
                }
            }
        }
        units
    }

    /// Submits the `Commit`s of blocks filled by `batch`'s row `row`.
    pub(super) fn commit_filled(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let commits = self
            .kv
            .commit_filled(request, (batch, row), &self.groups, &self.budget);
        for commit in commits {
            self.submit(commit);
        }
    }

    /// Submits the `Commit`s of tails as a migratable request leaves.
    pub(super) fn commit_tails(&mut self, id: RequestId) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let commits = self.kv.commit_tails(request, &self.groups, &self.config);
        for commit in commits {
            self.submit(commit);
        }
    }

    /// Submits the `Commit` of an encoder output computed in `batch`'s row `row`.
    pub(super) fn commit_encoding(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if let Some(commit) = self.kv.commit_encoding(request, (batch, row), &self.groups) {
            self.submit(commit);
        }
    }

    /// Submits the `Release`s of blocks behind `batch`'s row `row`.
    pub(super) fn give_up_behind(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let context = (&self.groups[..], &self.config);
        let releases = self.kv.give_up_behind(request, (batch, row), context);
        for release in releases {
            self.submit(release);
        }
    }

    /// Gives up request `id`'s whole draft table and returns freed units per region.
    pub(super) fn give_up_draft(&mut self, id: RequestId) -> Vec<u32> {
        let none = vec![0; self.kv.region_count()];
        let Some(request) = self.requests.get_mut(&id) else {
            return none;
        };
        let Some((releases, freed, blocks)) = self.kv.give_up_draft(request, &self.groups) else {
            return none;
        };
        self.count_given_up_drafts(blocks);
        for release in releases {
            self.submit(release);
        }
        freed
    }

    /// Request `id` gave up the read-only blocks of `keys` ([`Kv::unpin`]).
    pub(super) fn unpin(&mut self, id: RequestId, keys: &[Key]) {
        let request = self.requests.get_mut(&id);
        self.kv.unpin(request, keys, &self.groups);
    }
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
fn overlap(one: &runtime::Request, other: &runtime::Request) -> bool {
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

/// The stamps of a request that carries them.
fn stamps_of(request: &mut runtime::Request) -> Option<&mut runtime::Stamps> {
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

fn storage_error(error: storage::Error) -> Error {
    Error::Storage(error.to_string())
}

/// Forwards the rings of a scheduler's doorbell to its loop ([`Scheduler::run`]).
pub(super) struct Relay {
    /// One message per ring the loop has not taken yet, at most one.
    pub(super) rings: Receiver<()>,
    /// Closing it ends the thread.
    stop: std::os::unix::net::UnixStream,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Relay {
    /// Starts the relay of `queue`'s doorbell.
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
                    if descriptors[1].revents != 0 {
                        return;
                    }
                    if descriptors[0].revents & libc::POLLIN != 0 {
                        // SAFETY: an eventfd read of its eight-byte counter into a live buffer,
                        // which resets it; the descriptor is non-blocking.
                        unsafe { libc::read(doorbell.as_raw_fd(), count.as_mut_ptr().cast(), 8) };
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
        let _ = self.stop.shutdown(std::net::Shutdown::Both);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
