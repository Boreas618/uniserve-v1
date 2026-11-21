//! Buffer-pool queue pair submission, completion matching, copy timeouts, eviction-order
//! installation, and KV request helpers on [`Scheduler`].

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::time::Instant;

use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Cause, Completion, GroupId, Medium, OwnerId};
use uniserve::schedule::{BlockId, Victim};

use crate::batch::Batch;

use super::kv::{self, Kv, Step};
use super::types::{Error, overlap, owner_of, stamps_of, storage_error};
use super::{LENGTH_WORD, Request, RequestStatus, Scheduler, WorkerGroup};

impl Scheduler {
    /// Takes a request for the buffer pool; a later [`Scheduler::post`] writes it into the
    /// submission queue. Nothing here touches the queue pair or waits.
    ///
    /// - An `Allocate` of blocks of the class's size that continues a held `Allocate` of the same
    ///   owner and class at the position after it raises that one's count instead. A sized block
    ///   (a declared result, an encoder output) is asked by an `Allocate` of its own, whose response
    ///   goes to the groups that read it where its writer writes it (`Scheduler::mapped`).
    /// - A `Release`, a `Commit`, a `Detach`, a `Lend` or a `Replicate` is passed to
    ///   `Executor::stamp` of every group whose device block tables may hold the entries it
    ///   names: the group of the owner's attachment, and every other group the request is
    ///   attached to that reads the class (one that states a region of the class that the
    ///   owner's group states too), and for a `Replicate` the group it copies into. The
    ///   groups are found from the request's `attachments`, so an owner's `Detach` is submitted
    ///   before its attachment is cleared. A `Finish { ok: false }` that gives a copy
    ///   up is passed to the copy's group. A request with no group to stamp it is held at once
    ///   with no stamp. A `Detach` takes its owner out of `owners`, and the completions waiting
    ///   for that owner's slot, or acting for it, are dropped with it.
    /// - An `Allocate`, a `Pin`, a `Load` or a `Clone` at positions a `Release` being stamped
    ///   frees waits behind that `Release`, so that the buffer pool takes it after the positions
    ///   are free.
    /// - Every other request is held, in order.
    ///
    /// True when the request is to be written as a record of its own, which one completion
    /// responds; false when it raised a held `Allocate`, whose completion responds to both. The caller
    /// submits no `Allocate` of an owner and class whose `Allocate` is outstanding: that need is
    /// asked again after its completion.
    pub(super) fn submit(&mut self, request: runtime::Request) -> bool {
        if self.merge(&request) {
            return false;
        }
        self.kv.submitted(&request);

        let groups = match &request {
            runtime::Request::Release { owner, class, .. }
            | runtime::Request::Commit { owner, class, .. } => self.holders(*owner, Some(*class)),
            // A crossing reads its block once no batch of a group that may write it is in flight
            // (BP §9, A2): the groups that hold the entry, and the group it copies into.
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

    /// Drops the completions `unmapped` holds that `owner` leaving concerns: those waiting for
    /// its slot, and those of requests acting for it, whose entries its `Detach` takes back.
    pub(super) fn drop_unmapped(&mut self, owner: OwnerId) {
        self.unmapped.remove(&owner);
        for waiting in self.unmapped.values_mut() {
            waiting.retain(|(_, _, request, _)| owner_of(request) != Some(owner));
        }
        self.unmapped.retain(|_, waiting| !waiting.is_empty());
    }

    /// Hands `request` to the executor for the stamps of the workers of `groups` and keeps it in
    /// `stamping` until each has returned it; with no group it is held at once, with no stamp.
    ///
    /// Stamps are buffered per group in `pending_stamps` and flushed in one `Executor::stamp`
    /// call per group before any subsequent `map`, `submit`, `post`, or end of `apply`.
    fn hand(&mut self, request: runtime::Request, groups: Vec<GroupId>) {
        if groups.is_empty() {
            self.held.push(request);
            return;
        }

        let key = self.next_submission;
        self.next_submission += 1;
        if self.batch_stamps {
            for &group in &groups {
                if let Some((_, queued)) = self
                    .pending_stamps
                    .iter_mut()
                    .find(|(existing, _)| *existing == group)
                {
                    queued.push(request.clone());
                } else {
                    self.pending_stamps.push((group, vec![request.clone()]));
                }
            }
        } else {
            for &group in &groups {
                self.executor.stamp(group, vec![request.clone()]);
            }
        }
        let count = u8::try_from(groups.len()).unwrap_or(u8::MAX);
        self.stamping.insert(key, (request, count, Vec::new()));
    }

    /// Flushes all buffered stamp requests to the executor, one `Executor::stamp` call per group.
    pub(super) fn flush_stamps(&mut self) {
        if self.pending_stamps.is_empty() {
            return;
        }
        for (group, requests) in std::mem::take(&mut self.pending_stamps) {
            self.executor.stamp(group, requests);
        }
    }

    /// Raises the count of a held or waiting `Allocate` that `request` continues: the same
    /// owner and class, blocks of the class's size, at the position after its last. True when it
    /// did.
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
        // A sized block is a declared result or an encoder output, whose response may go to other
        // groups than its neighbour's: it keeps an `Allocate` of its own.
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

    /// The key of the latest `Release` being stamped that frees positions `request` names, for an
    /// `Allocate`, a `Pin`, a `Load` or a `Clone`.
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

    /// Takes the requests the executor returns ([`Message::Submit`]). A request passed for stamps
    /// gathers the stamp each returned copy carries, and once every group has returned it, it is
    /// held, followed by the requests that waited behind it. A request no executor was passed
    /// for stamps (the `Finish` of a copy a worker ran) is held as it is, and its copy leaves
    /// `copies`.
    pub(super) fn stamped(&mut self, requests: Vec<runtime::Request>) {
        for mut request in requests {
            let stamps = stamps_of(&mut request)
                .map(std::mem::take)
                .unwrap_or_default();

            // The earliest adopted request it is, which no group of these stamps has returned yet.
            let key = self
                .stamping
                .iter()
                .filter(|(_, (waiting, _, _))| {
                    same_request_ignoring_stamps(waiting, &request)
                        && !stamps_slice(waiting)
                            .iter()
                            .any(|(group, _)| stamps.iter().any(|(stamp, _)| stamp == group))
                })
                .map(|(key, _)| *key)
                .min();

            // The `Finish` of a copy the executor ran: the executor holds the copy no more.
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

    /// Writes the held requests into the submission queue, in order, each under the next number,
    /// while the submission queue has room and the completion queue has room for a completion of
    /// every request outstanding and of the one being written (SD §3.1). Each request's bound is
    /// taken as it is written and kept with it in `outstanding` until its response is read. What is
    /// not written stays held for the next pass, in order; nothing waits.
    ///
    /// A request the completion queue has no room for stays held, and every request behind it
    /// with it, but a `Finish`, which is written as soon as the submission queue takes it: it
    /// takes no room of its own, since its response is paid for by its copy's request
    /// (`response_bytes`). The room is made by the responses outstanding, and a response may wait for
    /// a copy to end: a request responded to with `Copy` owes until the response to its `Finish`, and an
    /// import until its task ends. A `Finish` held
    /// behind a request that waits for room (a `List`, which owes the whole ring, waits for every
    /// response), or beside a copy whose request owes the whole ring, would hold back the very
    /// responses that make it.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when a request's record exceeds a ring or the queue pair is corrupt.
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
            // `List` is read-only and owes the full completion ring; keeping it held when
            // long-running requests (such as cross-host `Import`s) occupy ring credit must not
            // head-of-line block running requests' `Allocate`/`Release`/`Commit`/`Detach` calls.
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
                // The submission queue is full: this request and every one after it wait.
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

    /// Reads the next completion the scheduler applies: its request's number, the owner the
    /// request acts for, the request, and the completion. `None` when the completion queue has no
    /// more.
    ///
    /// The response to a `Finish` is returned as the result of its copy: under the number and with
    /// the request of the copy (the `Load`, `Clone`, `Store`, `Save` or `Restore` responded
    /// `Copy`), which leaves `outstanding` with it.
    ///
    /// A completion is dropped, and the next one read, when the owner its request acts for has
    /// left `owners` (what it gave goes with that owner's `Detach`), but a `Committed`, whose
    /// block a `Detach` does not take back (BP §9, R6) and which the write policy may store; and
    /// a completion that gives entries when a `Release` or a `Commit` naming them
    /// was passed to the executor after its request was submitted (BP §9, obligation 1). A
    /// dropped `Copy` is given up at once with `Finish { ok: false }` through its group's
    /// executor; any other enters `copies` until it ends. A `Refused` with the cause `copy`
    /// responds to a `Finish` for a copy another `Finish` ended, and is dropped.
    ///
    /// Before it is returned, a completion that gives entries is passed to `Executor::map`, with
    /// the request as it was written: to the group an `Attach` names, to a copy's
    /// group, and otherwise to the owner's group and every other group that reads the class, each
    /// with the slot of the request's own owner there. Where that owner's `Attached` has not been
    /// read yet, the slot is not known and the completion waits in `unmapped` for it
    /// ([`Scheduler::give`]): it is passed on as that `Attached` is, whatever order the buffer
    /// pool responds in.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] when a record is not a completion of this version, or responds to no
    /// outstanding request.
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
            let (id, completion) =
                Completion::decode(&record).map_err(|e| Error::Storage(e.to_string()))?;
            let (owner, request, bytes) = self.outstanding.remove(&id.0).ok_or_else(|| {
                Error::Storage(format!(
                    "a completion responds to request {}, which is not outstanding",
                    id.0
                ))
            })?;
            // What it states of the cache holds whether or not the completion is dropped.
            self.learn(&request, &completion);
            // The capacity words read with the response of a request that gives units back may not
            // show what it gave.
            if Self::gives_back(&request) {
                for (region, _) in self.device_regions() {
                    self.released[region] = true;
                }
            }

            if let runtime::Request::Finish { copy, .. } = request {
                if let Some((owner, copied)) = self.matched_finish(id, copy, request, &completion) {
                    return Ok(Some((copy, owner, copied, completion)));
                }
                continue;
            }
            // A copy's request is applied, and kept for the response to its `Finish`, as the keys
            // its copy covers, for which that response speaks; the executor is passed it as it
            // was written, which the completion responds.
            let applied = kv::covered(&request, &completion);
            if self.matched(id, owner, &request, &applied, &completion, bytes) {
                return Ok(Some((id, owner, applied, completion)));
            }
        }
        Ok(None)
    }

    /// Matches the completion of a request other than a `Finish`, as
    /// [`Scheduler::next_completion`] states: false when it is dropped, true when it was passed
    /// to the executor that takes it, or waits for the slot it is passed under, and is to be
    /// applied. `request` is the request as it was written, which the executor is passed,
    /// and `applied` the request as it is applied ([`kv::covered`]); `bytes` is what it owed
    /// the completion queue.
    fn matched(
        &mut self,
        id: runtime::RequestId,
        owner: Option<OwnerId>,
        request: &runtime::Request,
        applied: &runtime::Request,
        completion: &Completion,
        bytes: usize,
    ) -> bool {
        // A request responded to with `Copy` waits for the response to its `Finish`, owing what it owed.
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
        // A commit outlives its owner's `Detach` (BP §9, R6): its block is shared under its key
        // all the same, and the write policy may store it.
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

        // The slot of the owner's attachment, on the one group it is attached to, is known now:
        // the completions read before it are passed on under it, in the order they were read.
        if let (runtime::Request::Attach { owner, .. }, Completion::Attached { slot }) =
            (request, completion)
        {
            for (group, number, waited, given) in self.unmapped.remove(owner).unwrap_or_default() {
                self.give(group, Ok(*slot), number, waited, given);
            }
        }
        true
    }

    /// Hands a completion that gives entries to the executor, for `group`, under `slot` (SD §2.1
    /// `Executor::map`); a `Copy` it hands over is the workers' to run from then on, and enters
    /// `copies` with its bound (SD §4.4). With `Err(owner)`, the slot is that of `owner`'s
    /// attachment to `group`, whose `Attached` has not been read: the completion waits in
    /// `unmapped` until it is.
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
        self.flush_stamps();
        self.executor.map(group, slot, id, request, completion);
    }

    /// Gives up the copy that responded to request `copy` with `Finish { copy, ok: false }`, stamped
    /// by its group's workers, which drop it if it has not started (SD §3.1, §4.4). The
    /// destination is released only once the copy has ended; the response to the `Finish` is the
    /// copy's result.
    fn give_up_copy(&mut self, copy: runtime::RequestId, group: GroupId) {
        self.copies.remove(&copy.0);
        let give_up = runtime::Request::Finish {
            copy,
            ok: false,
            after: Vec::new(),
        };
        self.hand(give_up, vec![group]);
    }

    /// Gives up every copy that has not finished by its bound (SD §4.4 "The bound of a copy"):
    /// the request then computes those tokens, starts from noise, or leaves with no stored step.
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

    /// The tokens a copy of `request` that covers `keys` moves, by which its bound is set (SD
    /// §4.4): a block's tokens for each key of a cache group's class, as `group` states the class
    /// (class `c` is cache group `c`); none for a trajectory, a product or an encoder output.
    fn copy_tokens(&self, request: &runtime::Request, keys: &[Key], group: GroupId) -> u32 {
        let Some(shapes) = self.group(group).map(|group| &group.capacity.cache_groups) else {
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

    /// Matches the response to the `Finish` numbered `id` of the copy `copy`, as
    /// [`Scheduler::next_completion`] states: the owner and the request of the copy, whose result
    /// it is, or `None` when it is dropped.
    fn matched_finish(
        &mut self,
        id: runtime::RequestId,
        copy: runtime::RequestId,
        finish: runtime::Request,
        completion: &Completion,
    ) -> Option<(Option<OwnerId>, runtime::Request)> {
        // Another `Finish` ended the copy; the copy's request waits for that one's response.
        if *completion == (Completion::Refused { cause: Cause::Copy }) {
            return None;
        }
        let (owner, copied, _) = self.outstanding.remove(&copy.0)?;
        if self.forgotten(owner) {
            return None;
        }

        // The entries of a `Load` or a `Clone` appear with the response to its `Finish`.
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

    /// Reads the capacity words of every region this queue pair uses into the KV decisions
    /// ([`Kv::set_words`]).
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

    /// Reads the capacity words of every region this queue pair uses and sets what each region
    /// has available to the scheduler's allocations ([`Kv::read_capacity`]): the buffer pool's
    /// word, lowered by the units of the scheduler's `Allocate`s, `Load`s and `Clone`s held,
    /// being stamped or outstanding, which the buffer pool's word may not show yet (a `Load` or a
    /// `Clone` responded to with `Copy` took its blocks then, and the word shows them), and by what it
    /// counts as evictable of the blocks its `Pin`s held, being stamped or outstanding name
    /// (`Kv::evictable`), which no allocation can evict once the buffer pool has taken them.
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

    /// Tells the KV decisions what the completion of `request` states of the cache
    /// ([`Kv::learn`]), with the request of the owner it acts for, and counts the blocks it
    /// evicted. The response to a `Finish` is the result of its copy's request, which
    /// `outstanding` keeps, with the copy's group as its stamp; one whose copy is not outstanding
    /// states nothing.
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

    /// Installs the head of each region's eviction order the step's requests may take, ahead of
    /// every request not yet written, whatever step held it ([`Kv::victims`]): each `Victims`
    /// replaces one of its region not yet written, which would replace it in turn. Then asks for
    /// the `List` the KV decisions find due.
    pub(super) fn install_victims(&mut self) {
        self.read_words();
        // Per region, the units the requests not yet written take: those held and those waiting
        // behind a `Release` being stamped.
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
        // The blocks the requests outstanding may have made shared and unpinned before their
        // responses are read: a `Commit`'s block, a `Store`'s and a `Prefetch`'s keys. The
        // scheduler's own requests thus never make it `List`.
        let pending = self
            .outstanding
            .values()
            .map(|(_, request, _)| match request {
                runtime::Request::Commit { .. } => 1,
                runtime::Request::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                }
                | runtime::Request::Prefetch { keys, .. } => keys.len(),
                _ => 0,
            })
            .sum::<usize>();
        let pending = u32::try_from(pending).unwrap_or(u32::MAX);
        let shrinking = self.draining.as_ref().is_some_and(|(.., shrink)| *shrink);

        let (regions, list) = self.kv.victim_regions(
            (&taking, pending),
            (shrinking, self.running.len()),
            &self.config,
            &self.groups,
        );
        let units = self.kv.block_units(0, 0).unwrap_or(1).max(1);
        let mut installing = Vec::new();
        for entry in regions {
            let mut ordered = (!entry.batches.is_empty()).then(Vec::new);
            if !entry.batches.is_empty() {
                let group = self
                    .groups
                    .iter()
                    .position(|group| {
                        (0..self.kv.class_count()).any(|class| {
                            group
                                .regions(class as u8)
                                .iter()
                                .any(|&r| usize::from(r) == entry.region)
                        })
                    })
                    .unwrap_or(0);
                for (need_units, blocks) in entry.batches {
                    let positions = need_units
                        .div_ceil(units)
                        .saturating_mul(self.config.block_tokens.max(1));
                    let victims = match self.victims(group, positions, blocks) {
                        Ok(victims) => victims,
                        Err(fault) => {
                            self.schedule_failed(fault);
                            return;
                        }
                    };
                    if let Some(ids) = ordered.as_mut() {
                        ids.extend(victims.into_iter().filter_map(|victim| match victim {
                            Victim::Block(BlockId(id)) => Some(id),
                            Victim::Request(_) => None,
                        }));
                    }
                }
            }
            if let Some(request) = self.kv.apply_victims(
                entry.region,
                entry.number,
                entry.reserve,
                entry.fits,
                entry.replace,
                ordered.as_deref(),
            ) {
                installing.push(request);
            }
        }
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

    /// The numbers of the requests responded to with `Copy` whose copy has not been responded to yet: the
    /// copies the workers hold, and those whose `Finish` is held, being stamped or outstanding.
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

    /// The register at `index` as a count of units.
    fn word(&self, index: usize) -> u32 {
        let value = self.queue.register(index).load(Ordering::Acquire);
        u32::try_from(value).unwrap_or(u32::MAX)
    }

    /// The index in `groups` of the group the session numbers `id`.
    pub(super) fn group_index(&self, id: GroupId) -> Option<usize> {
        self.groups.iter().position(|group| group.id() == id)
    }

    /// Whether the owner a request acts for has left `owners`.
    fn forgotten(&self, owner: Option<OwnerId>) -> bool {
        owner.is_some_and(|owner| !self.owners.contains_key(&owner))
    }

    /// The owner a request acts for: the one it names, or for a `Finish` the one its copy's
    /// request names.
    fn acting_owner(&self, request: &runtime::Request) -> Option<OwnerId> {
        match request {
            runtime::Request::Finish { copy, .. } => {
                self.outstanding.get(&copy.0).and_then(|(owner, ..)| *owner)
            }
            request => owner_of(request),
        }
    }

    /// The slot row of the request `owner` is for on `group`, which its attachment there states
    /// once that attachment's `Attached` is read (slot rows start at 1); before then, `Err` with
    /// the attachment's owner. 0, a row no owner holds, when the request has no attachment there
    /// (a `Store`'s copy acts for no owner).
    fn slot_of(&self, owner: Option<OwnerId>, group: GroupId) -> Result<u32, OwnerId> {
        let attached = owner
            .and_then(|owner| self.request_of(owner))
            .and_then(|request| {
                let attachments = request.attachments.iter();
                attachments
                    .into_iter()
                    .find(|attachment| attachment.0 == group)
            });
        match attached {
            Some(&(_, attached, 0, _)) => Err(attached),
            Some(&(_, _, slot, _)) => Ok(slot),
            None => Ok(0),
        }
    }

    /// The groups whose device block tables may hold entries of `owner`, of `class` or of any
    /// class: the group of the owner's attachment, and every other group its request is attached
    /// to that states a region of the class that the owner's group states too, or receives the
    /// class, holding the entries a crossing brought it.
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
            None => 0..u8::try_from(self.kv.class_count()).unwrap_or(u8::MAX),
        };
        for &(group, other, _, _) in &request.attachments {
            if other == owner || groups.contains(&group) {
                continue;
            }
            let Some(reader) = self.group(group) else {
                continue;
            };
            let reads = classes.clone().any(|class| {
                let receives = reader.layout.receives.get(usize::from(class));
                reader
                    .regions(class)
                    .iter()
                    .any(|region| writer.regions(class).contains(region))
                    || receives.is_some_and(|regions| !regions.is_empty())
            });
            if reads {
                groups.push(group);
            }
        }
        groups
    }

    /// The group whose workers run the copies of `request`: the group a `Store` names, and the
    /// owner's group of a `Load`, a `Clone`, a `Save` or a `Restore`.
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

    /// The groups, each with its slot as [`Scheduler::slot_of`] states it, that a completion of
    /// `request` is passed to by `map`: none for a completion that gives no entries. A block's
    /// allocation or pin goes to the groups that may hold its entry and read it in a memory its
    /// writer writes it in, and a crossing's `Replicated` to the group it copied into, which
    /// reads it in the memories the crossing made it valid in (BP §9, obligation 1).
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

    /// Whether a `Release`, a `Commit` or a `Replicate` naming entries `request`
    /// gives was passed to the executor after `request`, numbered `number`, was submitted: it is
    /// being stamped, held, or outstanding under a later number. A request submitted after such
    /// a `Release` waited behind it, so it was written after it.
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

    /// Per region (by index), the units a request takes from the device regions of a class in
    /// its owner's group: an `Allocate` its blocks, a `Load` a block per key, which the copy
    /// from the host fills (of an encoder output, its size as its request computes it), and a
    /// `Clone` the one block it copies into; a `Pin` what `available` counts as evictable of the
    /// blocks it names until its `Pinned` is read (`evictable`); a `Replicate` the runs it takes
    /// in the receiving regions of the group it copies into; and from its class's host region, a
    /// `Prefetch` a host block per key, which it brings the key into.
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
        // An import takes the blocks of every table it names.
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
                // A sized block takes its size, which its request computes (SD §4.4 "Classes").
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

    /// The regions, as indices, owner `owner`'s blocks of `class` are taken from: those of the
    /// class in the group of the owner's attachment. `None` when the owner is unknown.
    pub(super) fn class_regions(&self, owner: OwnerId, class: u8) -> Option<Vec<usize>> {
        Some(Kv::class_regions(self.owner_group(owner)?, class))
    }

    /// The most bytes the completion of `request` takes in the completion queue: the largest
    /// record any of its responses can have (BP §11), padded, with its length word, and at most a
    /// whole ring. A response's lists are bounded by what the request names: a run per block and
    /// region, and an evicted key per unit the request takes, since every evicted block frees at
    /// least one. A `Listing`, and a response whose lists the scheduler cannot bound, may take the
    /// whole ring. A `Finish` takes nothing beyond what its copy's request owes: that request
    /// stays outstanding, owing its bound, until the response to the `Finish` is read, and its
    /// bound is at least that response (a `Copy` record is larger than any response to a `Finish`).
    fn response_bytes(&self, request: &runtime::Request) -> usize {
        // A `Finish` must fit whatever its copy's request owes, even the whole ring (a request
        // of an owner detached before it was written, whose response has no bound): its response is
        // what releases that debt, so reserving room beside it would hold the `Finish`, and
        // every request behind it, for good.
        if let runtime::Request::Finish { copy, .. } = request
            && self.outstanding.contains_key(&copy.0)
        {
            return 0;
        }

        // The fields of the records (`storage::runtime`): a key, a run, a list's length.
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
            // Its count, and an evicted key per host unit the blocks of its keys take.
            runtime::Request::Prefetch {
                class, units, keys, ..
            } => {
                let each = self
                    .kv
                    .host_block(*class, *units)
                    .map_or(0, |(_, each)| each);
                Some(4 + LIST + KEY.saturating_mul(keys.len().saturating_mul(each as usize)))
            }
            // The responses to a `Finish`: the largest is a `Stored` with its empty list.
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
            // One host run per key read, and the device blocks it fills.
            runtime::Request::Load {
                owner, class, keys, ..
            } => shape(*owner, *class, 0).map(|(runs, units)| {
                let keys = keys.len();
                let blocks = runs.saturating_mul(keys);
                copy(keys, keys, blocks, blocks.saturating_mul(units))
            }),
            runtime::Request::Store {
                keys,
                tier: Medium::Remote,
                ..
            }
            | runtime::Request::Evict { keys } => Some(LIST + KEY.saturating_mul(keys.len())),
            runtime::Request::Store { group, keys, .. } => self
                .group(*group)
                .and_then(|group| self.kv.store_bytes(group, keys, &copy)),
            // From the slot's row to one host block of `units`.
            runtime::Request::Save { units, .. } => Some(copy(1, 1, 1, *units as usize)),
            runtime::Request::Restore { .. } => Some(copy(1, 1, 1, 0)),
            // A run per block of its tables, and an evicted key per unit they take.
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
            // A shrink evicts the blocks in the region's tail, at most one a unit there.
            runtime::Request::Resize { region, units } => self
                .kv
                .region_index(*region)
                .map(|index| self.kv.tail_units(index, *units))
                .map(|tail| 4 + LIST + KEY * tail as usize),
            // The block's runs in the group's regions and receiving regions of the class, and a
            // key evicted per unit its receiving runs take.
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
            // Every cached block in the region's tail, which other queue pairs' blocks share.
            runtime::Request::List | runtime::Request::Tail { .. } => None,
        };

        // The number, the variant, and at least the one byte of a `Refused` or a `Full`.
        let ring = self.queue.max_record() + LENGTH_WORD;
        fields.map_or(ring, |fields| {
            let record = 8usize.saturating_add(1).saturating_add(fields.max(1));
            record
                .checked_next_multiple_of(8)
                .map_or(ring, |padded| (padded + LENGTH_WORD).min(ring))
        })
    }
}

/// The scheduler's side of its KV decisions (`kv`): each call resolves the request a decision
/// is for, states the scheduler's step ([`Step`]) and the policy's event sink, and submits what
/// the decision asks of the buffer pool. The decisions themselves are [`Kv`]'s.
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

    /// The first round of request `id`'s admission ([`Kv::admission_requests`]); a video
    /// request's crossings follow its placement.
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
            request.crossings = crossings;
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

    /// What the response `completion` to `asked`, one of request `id`'s memory requests, states of
    /// its tables, and the requests it calls for ([`Kv::filled`]).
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

    /// Whether the admission of request `id`, whose hit `cache` expects to be `expected` tokens,
    /// waits for a `List` ([`Kv::awaits_listing`]), which is asked here when it is due.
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

    /// Per region, the units the running requests still need to reach their next call and the
    /// low watermark ([`Kv::admission_reserve`]), and the runs a video request's crossings not
    /// asked yet take in their receiving regions.
    pub(super) fn admission_reserve(&self) -> Vec<u32> {
        let running = || self.running.iter().filter_map(|id| self.requests.get(id));
        let mut reserve = self.kv.admission_reserve(running(), &self.kv_step());
        for request in running() {
            for &(at, group, from, state) in &request.crossings {
                if state.is_some() || !request.reads_result(at, &self.groups) {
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

    /// Per region, the units the admission of `request` with a prefix hit of `hit` tokens
    /// allocates ([`Kv::units_needed`]), and for a video request the runs its crossings take.
    pub(super) fn units_needed(&self, request: &Request, hit: u32) -> Vec<u32> {
        let units = self
            .kv
            .units_needed(request, hit, &self.groups, &self.budget);
        self.with_crossings(request, units)
    }

    /// Per region, the units `request`'s admission holds when no other request holds any
    /// ([`Kv::units_alone`]), and for a video request the runs its crossings take.
    pub(super) fn units_alone(&self, request: &Request) -> Vec<u32> {
        let units = self.kv.units_alone(request, &self.groups, &self.budget);
        self.with_crossings(request, units)
    }

    /// `units` with the runs a video request's crossings take, each in every memory its reading
    /// group reads its result in where the block has none.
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

    /// Submits the `Commit`s of the blocks the output of request `id`'s call in `batch`'s row
    /// `row`, which started at cache position `start`, showed full ([`Kv::commit_filled`]).
    pub(super) fn commit_filled(
        &mut self,
        id: RequestId,
        (batch, row, start): (&Batch, usize, u32),
    ) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let commits =
            self.kv
                .commit_filled(request, (batch, row, start), &self.groups, &self.budget);
        for commit in commits {
            self.submit(commit);
        }
    }

    /// Submits the `Commit`s of what request `id` holds and its continuation reads as it leaves
    /// as migratable ([`Kv::commit_tails`]).
    pub(super) fn commit_tails(&mut self, id: RequestId) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let commits = self.kv.commit_tails(request, &self.groups, &self.config);
        for commit in commits {
            self.submit(commit);
        }
    }

    /// Submits the `Commit` of the encoder output the call in `batch`'s row `row` computed for
    /// request `id`, which holds it from now on ([`Kv::commit_encoding`]).
    pub(super) fn commit_encoding(&mut self, id: RequestId, batch: &Batch, row: usize) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if let Some(commit) = self.kv.commit_encoding(request, (batch, row), &self.groups) {
            self.submit(commit);
        }
    }

    /// Submits the `Release`s of what no later call of request `id` reads after its call in
    /// `batch`'s row `row`, which started at cache position `start` ([`Kv::give_up_behind`]).
    pub(super) fn give_up_behind(
        &mut self,
        id: RequestId,
        (batch, row, start): (&Batch, usize, u32),
    ) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        let context = (&self.groups[..], &self.config);
        let releases = self
            .kv
            .give_up_behind(request, (batch, row, start), context);
        for release in releases {
            self.submit(release);
        }
    }

    /// Request `id` gave up the read-only blocks of `keys` ([`Kv::unpin`]).
    pub(super) fn unpin(&mut self, id: RequestId, keys: &[Key]) {
        let request = self.requests.get_mut(&id);
        self.kv.unpin(request, keys, &self.groups);
    }
}

impl Scheduler {
    /// The device regions this queue pair uses: each one's index in the session's regions and
    /// the number the buffer pool names it by.
    pub(super) fn device_regions(&self) -> Vec<(usize, u8)> {
        let used = self.kv.used().iter();
        used.filter(|&&(_, index)| self.kv.on_tier(index, Medium::Device))
            .map(|&(number, index)| (index, number))
            .collect()
    }

    /// Whether `request` gives units of `region` (an index) back: a `Release` of a class, or a
    /// `Detach` of an owner, whose blocks lie there, or an `Evict` of a key of a class some group
    /// takes from there. One whose owner the scheduler no longer knows may give back anywhere.
    pub(super) fn gives_back_to(&self, request: &runtime::Request, region: usize) -> bool {
        match request {
            runtime::Request::Release { owner, class, .. } => self
                .class_regions(*owner, *class)
                .is_none_or(|regions| regions.contains(&region)),
            runtime::Request::Detach { owner, .. } => {
                self.owner_group(*owner).is_none_or(|group| {
                    (0..self.kv.class_count())
                        .filter_map(|class| u8::try_from(class).ok())
                        .any(|class| kv::Kv::class_regions(group, class).contains(&region))
                })
            }
            runtime::Request::Evict { keys } => keys.iter().any(|key| {
                self.kv.class_of(key).is_none_or(|class| {
                    self.groups
                        .iter()
                        .any(|group| kv::Kv::class_regions(group, class).contains(&region))
                })
            }),
            _ => false,
        }
    }

    /// The keys a `Store` to the host held or outstanding names: until its response, `cache` does
    /// not show them on the host.
    pub(super) fn host_stores(&self) -> HashSet<Key> {
        self.held
            .iter()
            .chain(self.outstanding.values().map(|(_, request, _)| request))
            .filter_map(|request| match request {
                runtime::Request::Store {
                    keys,
                    tier: Medium::Host,
                    ..
                } => Some(keys),
                _ => None,
            })
            .flatten()
            .copied()
            .collect()
    }

    /// The policy's `offload` (SD §3.4): one `Store` to the host per group whose memory holds
    /// the device copies of the blocks it names, with their keys in its order. A `BlockId` that is
    /// not in `cache`, not on the device, already on the host or being stored there (a block is
    /// offered to the host once, SD §4.4), whose last `Store` stored nothing while nothing that
    /// could change that has happened since (`Kv::store_refused`), or of a class without
    /// a host region is skipped.
    ///
    /// A block whose last `Store` to the host stored nothing is offered again, after `pages` and
    /// least recently used first,
    /// once something that could change that response has happened, while no request holds it and
    /// it has a device copy and no host copy (SD §4.4 "The write policy"). A step whose values
    /// switch the host tier off offloads nothing (`kv_cache_config.host_tier`).
    pub(super) fn offload(&mut self, pages: &[u64]) {
        if !self.budget.host_tier {
            return;
        }
        let storing = self.host_stores();
        for store in self.kv.offload(pages, &storing, &self.groups) {
            self.submit(store);
        }
    }

    /// Submits one admission request for `id`, counting it in the request's awaited responses
    /// unless it raised the count of a held `Allocate` of the same owner and class (SD §3.1),
    /// whose one response the admission already waits for. The round that made it counted what it
    /// asks in the request's tables. The units it takes leave the regions' `available`, as
    /// `allocate_ahead`'s do, so that the step's later admissions are compared with what is left
    /// (SD §3.5).
    pub(super) fn ask(&mut self, id: RequestId, request: runtime::Request) {
        for (region, units) in self.taken(&request) {
            self.kv.take(region, units);
        }
        // A prefetch names no owner: which admission its response is for is kept here.
        if let runtime::Request::Prefetch { .. } = request {
            self.prefetches.push((id, request.clone()));
        }
        if self.submit(request)
            && let Some(row) = self.requests.get_mut(&id)
        {
            row.pending += 1;
        }
    }
}

impl Scheduler {
    /// Asks for each crossing of a running video request whose product its writer's call wrote
    /// and which is not asked yet ([`Request::written`]), once per pass of the loop.
    pub(super) fn cross(&mut self) {
        let mut asks = Vec::new();
        for id in &self.running {
            let Some(request) = self.requests.get(id) else {
                continue;
            };
            if request.status != RequestStatus::Running || self.short.contains_key(id) {
                continue;
            }
            for (index, &(at, group, from, state)) in request.crossings.iter().enumerate() {
                let due =
                    request.reads_result(at, &self.groups) && request.written(at, &self.groups);
                if state.is_some() || !due {
                    continue;
                }
                let Some(&(phase, kind)) = request.declared(&self.groups).get(at as usize) else {
                    continue;
                };
                let (Some(owner), Some(class)) = (
                    request.owner_on(phase.name()),
                    self.kv.product_class(kind, &self.groups),
                ) else {
                    continue;
                };
                let replicate = runtime::Request::Replicate {
                    owner,
                    class,
                    at,
                    from,
                    group,
                    after: Vec::new(),
                };
                asks.push((*id, index, replicate));
            }
        }

        for (id, index, replicate) in asks {
            for (region, units) in self.taken(&replicate) {
                self.kv.take(region, units);
            }
            let crossing = self
                .requests
                .get_mut(&id)
                .and_then(|row| row.crossings.get_mut(index));
            if let Some(crossing) = crossing {
                crossing.3 = Some(false);
            }
            self.submit(replicate);
        }
    }

    /// Whether what was on its way back to `region` (an index) at a request's shortage,
    /// `awaited` ([`Self::given_back`] then), is still on its way: a `Release`, a `Detach` or an
    /// `Evict` of the region not yet responded to, or a finished request that still holds units
    /// there. What was given back since, or to another region, does not count.
    pub(super) fn returning(&self, region: usize, awaited: &[runtime::Request]) -> bool {
        if awaited.is_empty() {
            return false;
        }
        let now = self.given_back(region);
        awaited.iter().any(|request| now.contains(request))
    }

    /// What is on its way back to `region` (an index) now: every `Release`, `Detach` and `Evict`
    /// whose units lie there, held, being stamped, waiting behind a request being stamped or
    /// outstanding, and for each finished request that still holds units there the `Detach` of
    /// its owners that gives them back. Each is stated without its stamps, which gather while it
    /// is stamped, so that one request is the same through its way to the buffer pool.
    pub(super) fn given_back(&self, region: usize) -> Vec<runtime::Request> {
        let unstamped = |request: &runtime::Request| match request {
            runtime::Request::Release {
                owner,
                class,
                at,
                count,
                ..
            } => Some(runtime::Request::Release {
                owner: *owner,
                class: *class,
                at: *at,
                count: *count,
                after: Vec::new(),
            }),
            runtime::Request::Detach { owner, .. } => Some(runtime::Request::Detach {
                owner: *owner,
                after: Vec::new(),
            }),
            runtime::Request::Evict { keys } => {
                Some(runtime::Request::Evict { keys: keys.clone() })
            }
            _ => None,
        };
        let following = self
            .stamping
            .values()
            .flat_map(|(request, _, following)| std::iter::once(request).chain(following));
        let pending = self
            .held
            .iter()
            .chain(following)
            .chain(self.outstanding.values().map(|(_, request, _)| request));
        let mut given: Vec<runtime::Request> = pending
            .filter(|request| self.gives_back_to(request, region))
            .filter_map(unstamped)
            .collect();

        // A finished request gives its units back by its owners' `Detach`, which it may not
        // have written yet.
        let finished = self.requests.values().filter(|request| {
            request.status == RequestStatus::Finished && self.units_held(request, region) > 0
        });
        for request in finished {
            for &(_, owner, ..) in &request.attachments {
                let detach = runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                };
                if !given.contains(&detach) {
                    given.push(detach);
                }
            }
        }
        given
    }

    /// The units of `region` (an index) the entries of `request`'s tables of fixed-size blocks
    /// hold there.
    pub(super) fn units_held(&self, request: &Request, region: usize) -> u32 {
        let mut held = 0u32;
        for (class, blocks) in (0u8..).zip(&request.blocks) {
            let owners = request.attachments.iter().map(|attached| attached.1);
            let there = owners
                .filter_map(|owner| self.class_regions(owner, class))
                .any(|regions| regions.contains(&region));
            if there {
                let each = self.kv.block_units(class, 0).unwrap_or(0);
                let entries = blocks.end.saturating_sub(blocks.first);
                held = held.saturating_add(entries.saturating_mul(each));
                // The state group's live block and a verification's lie apart from its table's
                // counted positions.
                if self.state_class(request) == Some(class) {
                    held = held.saturating_add(request.live.saturating_mul(each));
                }
            }
        }
        held
    }

    /// The class of the state group of `request`'s model, when it keeps a recurrent state.
    pub(super) fn state_class(&self, request: &Request) -> Option<u8> {
        let (class, _, _) = kv::state_shape(request, &self.groups)?;
        u8::try_from(class).ok()
    }
}

/// The stamps currently attached to `request`, or an empty slice for unstamped variants.
fn stamps_slice(request: &runtime::Request) -> &[(GroupId, u64)] {
    match request {
        runtime::Request::Detach { after, .. }
        | runtime::Request::Release { after, .. }
        | runtime::Request::Commit { after, .. }
        | runtime::Request::Lend { after, .. }
        | runtime::Request::Replicate { after, .. }
        | runtime::Request::Finish { after, .. } => after,
        _ => &[],
    }
}

/// Compares two buffer-pool requests while ignoring their `after` stamp vectors, avoiding cloning
/// every entry in `Scheduler::stamping` on each returned stamp.
fn same_request_ignoring_stamps(lhs: &runtime::Request, rhs: &runtime::Request) -> bool {
    match (lhs, rhs) {
        (runtime::Request::Detach { owner: a, .. }, runtime::Request::Detach { owner: b, .. }) => {
            a == b
        }
        (
            runtime::Request::Release {
                owner: a_o,
                class: a_c,
                at: a_at,
                count: a_n,
                ..
            },
            runtime::Request::Release {
                owner: b_o,
                class: b_c,
                at: b_at,
                count: b_n,
                ..
            },
        ) => a_o == b_o && a_c == b_c && a_at == b_at && a_n == b_n,
        (
            runtime::Request::Commit {
                owner: a_o,
                class: a_c,
                at: a_at,
                key: a_k,
                tokens: a_t,
                ..
            },
            runtime::Request::Commit {
                owner: b_o,
                class: b_c,
                at: b_at,
                key: b_k,
                tokens: b_t,
                ..
            },
        ) => a_o == b_o && a_c == b_c && a_at == b_at && a_k == b_k && a_t == b_t,
        (
            runtime::Request::Lend {
                owner: a_o,
                lease: a_l,
                ..
            },
            runtime::Request::Lend {
                owner: b_o,
                lease: b_l,
                ..
            },
        ) => a_o == b_o && a_l == b_l,
        (
            runtime::Request::Replicate {
                owner: a_o,
                class: a_c,
                at: a_at,
                from: a_f,
                group: a_g,
                ..
            },
            runtime::Request::Replicate {
                owner: b_o,
                class: b_c,
                at: b_at,
                from: b_f,
                group: b_g,
                ..
            },
        ) => a_o == b_o && a_c == b_c && a_at == b_at && a_f == b_f && a_g == b_g,
        (
            runtime::Request::Finish {
                copy: a_c,
                ok: a_ok,
                ..
            },
            runtime::Request::Finish {
                copy: b_c,
                ok: b_ok,
                ..
            },
        ) => a_c == b_c && a_ok == b_ok,
        _ => lhs == rhs,
    }
}
