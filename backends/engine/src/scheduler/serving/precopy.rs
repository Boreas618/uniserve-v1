//! Streaming KV follow for:
//! 1. **Cross-replica P/D follow (`Message::Follow` / `Message::CancelFollow`)**: a decode
//!    replica attaches a holder owner and submits a single `Request::Import { follow: true }` to
//!    stream each committed block from the prefill replica as soon as it commits.
//! 2. **Intra-engine multi-group follow**: when a multi-chunk prompt is admitted on one group
//!    while the schedule predicts decode on another group of the same scheduler, a local holder
//!    follows the prefill owner into the predicted decode group.
//! 3. **Config-switch pre-copy (`Message::Precopy` / `Message::PrecopyDemand`)**: lists the
//!    predecessor's running owners (`Request::Owners`), mounts seeded shared prefix blocks via
//!    zero-copy `Request::Pin`, and submits a single `Request::Import { follow: true }` per
//!    unseeded owner — replying ready once the listed committed blocks the predecessor still
//!    holds land (while leaving the open follow to stream any newer commits until the
//!    predecessor's `Lend`). A position the predecessor releases before its follow read it (a
//!    preempted request gives every position back) is waited for by no one: the pool ends the
//!    follow of an owner that withdraws a position it had not read, and a second listing, taken
//!    once every follow started, confirms what each owner still holds. Nothing is polled and no
//!    stagnation heuristic is used.
//!
//! All three paths share one `ImportPhase::Following` state machine in `HandoffState::imports`,
//! one adoption path ([`Scheduler::adopt`]), one shortage-abandonment path
//! ([`Scheduler::abandon_follower`], marking `abandoned_follows` so abandoned requests are never
//! re-followed and fall back cleanly to final `Import`), and one detach/cleanup path
//! ([`Scheduler::release_holder`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use hlse_core::Machine as _;
use hlse_core::handoff::{PrecopyInput, PrecopyOutput};
use proto::request::wire::PrecopySource;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId, TransportCode};

use super::super::handoff::{BlockRanges, FollowOrigin, ImportPhase, PendingImport};
use super::super::{FollowRequest, Scheduler};

/// Default stale-follower horizon when no lend lease duration is configured.
pub(in crate::scheduler) const DEFAULT_FOLLOWER_TTL: Duration = Duration::from_secs(60);

/// Whether a continuation's follower holder may be batched on its slot row
/// ([`Scheduler::holder_backing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HolderBacking {
    /// No holder waits for step pages: there is none, or every rank of its group maps the step
    /// pages of its row.
    Backed,
    /// The holder's `Attached` is not read yet, so it has no row to judge: the continuation waits
    /// with it, and the step that reads the answer judges again.
    Unplaced,
    /// The step pages of the holder's row are not mapped on every rank of group `home`: the
    /// continuation waits. `chunk` is the chunk to map, `None` while the engine has not stated
    /// the group's chunks.
    Unmapped { home: usize, chunk: Option<u32> },
}

impl HolderBacking {
    /// Whether the continuation waits for its holder's step pages.
    pub(super) fn waits(self) -> bool {
        self != Self::Backed
    }
}

enum PrecopyReply {
    /// Complete pre-copy once every listed owner's initial committed blocks have landed.
    Run(Sender<Vec<PrecopySource>>),
    /// Demand-only probe returning exact raw unseeded `(region_number, needed_bytes)` across all
    /// listed predecessor owners (after deducting blocks already seeded in the target prefix cache)
    /// together with the distinct listed owner count.
    Demand(Sender<super::super::PrecopyDemand>),
}

/// Pure I/O handle (reply channel + start timestamp) for an active epoch-update pre-copy; all
/// phase transitions live inside [`hlse_core::handoff::PrecopyGate`].
pub(in crate::scheduler) struct PrecopyHandle {
    reply: PrecopyReply,
    began: Instant,
}

impl Scheduler {
    /// Normalizes a lender endpoint relative to this scheduler's own Storage Server TCP endpoint:
    /// empty strings or endpoints matching `self.policy.config.storage` normalize to `None`
    /// (same-host pool).
    pub(super) fn normalized_endpoint(&self, endpoint: Option<&str>) -> Option<String> {
        endpoint
            .filter(|ep| !ep.is_empty() && Some(*ep) != self.policy.config.storage.as_deref())
            .map(ToOwned::to_owned)
    }

    /// Computes full committed block runs `(class, first, count)` for a prompt of `prompt_tokens`,
    /// excluding overwritten/recurrent classes and trimming sliding-window classes to the window
    /// that will still be live at the end of the prompt.
    fn follow_tables_for_prompt(&self, prompt_tokens: usize) -> Vec<(u8, u32, u32)> {
        let block = self.arenas.block_size.max(1);
        let end = u32::try_from(prompt_tokens / block).unwrap_or(u32::MAX);
        let mut tables = Vec::new();
        for (context, &class) in self.arenas.contexts.iter().enumerate() {
            if self.arenas.overwritten.contains(&class) {
                continue;
            }
            let window = self.arenas.windows.get(context).copied().unwrap_or(0);
            let first = if window == 0 {
                0
            } else {
                u32::try_from(prompt_tokens.saturating_sub(window) / block).unwrap_or(u32::MAX)
            };
            if end > first {
                tables.push((class, first, end - first));
            }
        }
        tables
    }

    /// Starts a cross-replica streaming KV follow (`Message::Follow`) for a prefill request
    /// running on another replica.
    pub(in crate::scheduler) fn start_cross_replica_follow(&mut self, follow: FollowRequest) {
        if self.control.is_admission_closed() || self.control.is_draining() {
            return;
        }
        let endpoint = self.normalized_endpoint(follow.endpoint.as_deref());
        let key = (endpoint.clone(), follow.session, follow.owner.0);
        if self.handoff.abandoned_follows.contains(&key) {
            return;
        }
        if self
            .handoff
            .follower_owner_for(endpoint.as_deref(), follow.session, follow.owner.0)
            .is_some()
        {
            return;
        }
        // Single-chunk prompts finish in one step and gain nothing from streaming follow.
        let chunk = self
            .policy
            .config
            .chunked_prefill_size
            .map(NonZeroUsize::get);
        if chunk.is_none_or(|c| (follow.prompt_tokens as usize) <= c) {
            return;
        }
        let tables = self.follow_tables_for_prompt(follow.prompt_tokens as usize);
        if tables.is_empty() {
            return;
        }
        let transport = match self.handoff.transports.first().copied() {
            Some(t) => t,
            None if endpoint.is_some() => return,
            None => TransportCode(0),
        };
        let Some(home) = self.holder_home() else {
            return;
        };
        let owner = self.alloc_owner();
        let group = self.groups[home].id();
        self.groups[home].held += 1;
        self.pair.submit(runtime::Request::Attach { owner, group });
        let mut covered_by_follow = BlockRanges::default();
        for &(class, at, count) in &tables {
            covered_by_follow.insert_range(class, at, count);
        }
        self.handoff.imports.insert(
            owner,
            PendingImport {
                owner,
                home,
                lender: Some((follow.session, follow.owner)),
                held: BlockRanges::default(),
                phase: ImportPhase::Following {
                    origin: FollowOrigin::CrossReplica,
                    endpoint: endpoint.clone(),
                    follow_active: true,
                    covered_by_follow,
                    pinning_pending: 0,
                    precopy_target: BlockRanges::default(),
                    pending_follow: Vec::new(),
                    created_at: self.clock.now(),
                },
            },
        );
        self.pair.submit(runtime::Request::Import {
            owner,
            tables,
            lender: runtime::Lender {
                endpoint,
                session: follow.session,
                owner: follow.owner,
            },
            follow: true,
            transport,
            trace: follow.trace,
        });
    }

    /// Starts an intra-engine multi-group streaming KV follow on `dest_home` for a multi-chunk
    /// prefill request admitted on another group of this scheduler.
    pub(super) fn start_intra_group_follow(
        &mut self,
        from_owner: OwnerId,
        dest_home: usize,
        prompt_tokens: usize,
        trace: u64,
    ) {
        if dest_home >= self.groups.len()
            || self.group_slot_demand(dest_home) >= self.slots(dest_home)
        {
            return;
        }
        let session = self.handoff.session;
        let key = (None, session, from_owner.0);
        if self.handoff.abandoned_follows.contains(&key) {
            return;
        }
        if self
            .handoff
            .follower_owner_for(None, session, from_owner.0)
            .is_some()
        {
            return;
        }
        let tables = self.follow_tables_for_prompt(prompt_tokens);
        if tables.is_empty() {
            return;
        }
        let transport = self
            .handoff
            .transports
            .first()
            .copied()
            .unwrap_or(TransportCode(0));
        let owner = self.alloc_owner();
        let group = self.groups[dest_home].id();
        self.groups[dest_home].held += 1;
        self.pair.submit(runtime::Request::Attach { owner, group });
        let mut covered_by_follow = BlockRanges::default();
        for &(class, at, count) in &tables {
            covered_by_follow.insert_range(class, at, count);
        }
        self.handoff.imports.insert(
            owner,
            PendingImport {
                owner,
                home: dest_home,
                lender: Some((session, from_owner)),
                held: BlockRanges::default(),
                phase: ImportPhase::Following {
                    origin: FollowOrigin::IntraGroup,
                    endpoint: None,
                    follow_active: true,
                    covered_by_follow,
                    pinning_pending: 0,
                    precopy_target: BlockRanges::default(),
                    pending_follow: Vec::new(),
                    created_at: self.clock.now(),
                },
            },
        );
        self.pair.submit(runtime::Request::Import {
            owner,
            tables,
            lender: runtime::Lender {
                endpoint: None,
                session,
                owner: from_owner,
            },
            follow: true,
            transport,
            trace,
        });
    }

    /// Cancels an active cross-replica streaming follow (`Message::CancelFollow`), detaching its
    /// holder cleanly and leaving zero holders.
    pub(in crate::scheduler) fn cancel_cross_replica_follow(
        &mut self,
        endpoint: Option<String>,
        session: u32,
        lent: OwnerId,
    ) {
        let normalized = self.normalized_endpoint(endpoint.as_deref());
        self.handoff
            .abandoned_follows
            .remove(&(normalized.clone(), session, lent.0));
        if let Some(holder) =
            self.handoff
                .follower_owner_for(normalized.as_deref(), session, lent.0)
            && self.detach_follower(holder, false)
        {
            self.admit();
        }
    }

    /// Cancels any intra-engine multi-group follower watching `from_owner` (e.g. when the request
    /// finishes, cancels, or is evicted without migrating).
    pub(super) fn cancel_intra_group_follow(&mut self, from_owner: OwnerId) {
        let session = self.handoff.session;
        let holder = self.handoff.imports.values().find_map(|entry| {
            matches!(
                entry.phase,
                ImportPhase::Following {
                    origin: FollowOrigin::IntraGroup,
                    ..
                }
            )
            .then_some(entry)
            .filter(|entry| entry.lender == Some((session, from_owner)))
            .map(|entry| entry.owner)
        });
        if let Some(owner) = holder {
            self.release_holder(owner);
        }
    }

    /// Detaches streaming follower holder `owner` if and only if its entry in
    /// `self.handoff.imports` is still in [`ImportPhase::Following`]. Never removes or detaches an
    /// entry that has already been adopted into a live continuation (`Handoff` / `Adopting`),
    /// intra-engine move (`Moving`), or prefix seed (`Seed`).
    fn detach_follower(&mut self, owner: OwnerId, abandon: bool) -> bool {
        if !self
            .handoff
            .imports
            .get(&owner)
            .is_some_and(PendingImport::is_following)
        {
            return false;
        }
        let Some(entry) = self.handoff.imports.remove(&owner) else {
            return false;
        };
        if abandon && let Some(key) = entry.follow_key() {
            self.handoff.abandoned_follows.insert(key);
        }
        self.control
            .take(hlse_core::serving::ControlInput::StartDetach {
                owner: entry.owner.0,
                home: entry.home,
            });
        self.pair.submit(runtime::Request::Detach {
            owner: entry.owner,
            after: Vec::new(),
        });
        true
    }

    /// Abandons a streaming follower on shortage: detaches its holder owner and records its lender
    /// in `abandoned_follows` (`noFollow = true`) so it is never re-followed and falls back
    /// cleanly to final `Import`.
    pub(super) fn abandon_follower(&mut self, owner: OwnerId) {
        if self.detach_follower(owner, true) {
            self.finish_precopy_if_ready();
            self.admit();
        }
    }

    /// Abandons every streaming follower on worker group `home` first when target memory hits
    /// `Completion::Shortage` so speculative follow holders never starve real serving requests or
    /// final handoffs. Detaches every follower in the batch before calling `admit()` so
    /// re-entrant continuation admission cannot adopt a later victim's `OwnerId` and have its live
    /// `ImportPhase::Handoff` entry stripped out of `self.handoff.imports`. Returns the number of
    /// followers abandoned.
    pub(super) fn abandon_followers_on_group(&mut self, home: usize) -> usize {
        let victims: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| entry.home == home && entry.is_following())
            .map(|entry| entry.owner)
            .collect();
        let mut abandoned = 0usize;
        for owner in victims {
            if self.detach_follower(owner, true) {
                abandoned += 1;
            }
        }
        if abandoned > 0 {
            self.finish_precopy_if_ready();
            self.admit();
        }
        abandoned
    }

    /// Releases every active streaming follower holder (`CrossReplica`, `IntraGroup`, and
    /// `Precopy`), used on numerics `renumber`, drain, fault, or shutdown so no stale-numerics
    /// followed blocks can ever be adopted.
    pub(in crate::scheduler) fn release_all_followers(&mut self) {
        let followers: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| entry.is_following())
            .map(|entry| entry.owner)
            .collect();
        let mut released = 0usize;
        for owner in followers {
            if self.detach_follower(owner, false) {
                released += 1;
            }
        }
        self.handoff.abandoned_follows.clear();
        if released > 0 {
            self.admit();
        }
    }

    /// Drives `self.handoff.precopy_gate` with `input` and performs every output it emits.
    fn drive_precopy(
        &mut self,
        input: PrecopyInput,
        mut next_handle: Option<PrecopyHandle>,
        mut missing: Option<Missing>,
        mut listed: Option<Vec<OwnerRun>>,
    ) {
        self.handoff.precopy_gate.take(input);
        let outputs = hlse_core::machine::drain(&mut self.handoff.precopy_gate);
        for output in outputs {
            match output {
                PrecopyOutput::ReleaseWaitingHolders => {
                    self.release_waiting_precopy_holders();
                }
                PrecopyOutput::ReplyAborted { .. } => {
                    if let Some(handle) = self.handoff.precopy_handle.take() {
                        match handle.reply {
                            PrecopyReply::Run(tx) => {
                                let _ = tx.send(self.precopied());
                            }
                            PrecopyReply::Demand(tx) => {
                                let _ = tx.send(super::super::PrecopyDemand::default());
                            }
                        }
                    }
                }
                PrecopyOutput::QueryOwners => {
                    self.handoff.precopy_handle = next_handle.take();
                    self.pair.submit(runtime::Request::Owners);
                }
                PrecopyOutput::QueryConfirmOwners => {
                    self.pair.submit(runtime::Request::Owners);
                }
                PrecopyOutput::ConfirmTargets { ok } => {
                    let confirmed = if ok { listed.take() } else { None };
                    self.confirm_targets(confirmed.as_deref());
                    self.finish_precopy_if_ready();
                }
                PrecopyOutput::ReplyDemand => {
                    if let Some(handle) = self.handoff.precopy_handle.take()
                        && let PrecopyReply::Demand(tx) = handle.reply
                    {
                        let missing = missing.take().unwrap_or_default();
                        let listed = listed.take().unwrap_or_default();
                        let needed = self.precopy_demand_bytes(&missing, &listed);
                        let _ = tx.send(needed);
                    }
                }
                PrecopyOutput::StartFollows => {
                    if let Some(missing) = missing.take() {
                        self.start_precopy_follows(missing);
                    }
                    self.finish_precopy_if_ready();
                }
                PrecopyOutput::ReplyRun { zero_missing } => {
                    if let Some(handle) = self.handoff.precopy_handle.take() {
                        self.clear_seeded_owners();
                        let elapsed_ms = self
                            .clock
                            .now()
                            .saturating_duration_since(handle.began)
                            .as_millis() as u64;
                        if zero_missing {
                            tracing::info!(
                                copied_bytes = self.held_bytes(),
                                elapsed_ms,
                                "streaming pre-copy ready: zero missing blocks"
                            );
                        } else {
                            tracing::info!(
                                copied_bytes = self.held_bytes(),
                                elapsed_ms,
                                "streaming pre-copy caught up: ready for switch"
                            );
                        }
                        if let PrecopyReply::Run(tx) = handle.reply {
                            let _ = tx.send(self.precopied());
                        }
                    }
                }
            }
        }
    }

    /// Computes exact per-region bytes required in the target's unshared writable arena to hold:
    /// 1. every unseeded committed appended block in `missing` (pre-copy phase),
    /// 2. each listed running owner's unfinalized active tail block per appended context class
    ///    (not reported by `Request::Owners`, which lists only committed whole blocks), and
    /// 3. each listed running owner's overwritten recurrent-state live page (`position 0`) plus
    ///    committed checkpoint page (`position checkpoint > 0`, when the owner holds committed
    ///    blocks) imported simultaneously at switch instant (`Scheduler::import`).
    ///
    /// The aggregate per-region page counts are rounded through the arena allocator's exact
    /// slab/cell geometry (`Allocator::minimum_bytes`) so cross-layout switches enter the switch
    /// instant without immediate `Shortage` / `Demand` bursts.
    fn precopy_demand_bytes(
        &self,
        missing: &Missing,
        listed: &[OwnerRun],
    ) -> super::super::PrecopyDemand {
        let Some(group) = self.groups.first() else {
            return super::super::PrecopyDemand::default();
        };

        let mut class_blocks: BTreeMap<u8, u64> = BTreeMap::new();
        for (&lender, runs) in missing {
            let (_, unseeded) = self.split_seeded_and_unseeded(0, lender, runs);
            for (class, _, count) in unseeded {
                *class_blocks.entry(class).or_insert(0) += u64::from(count);
            }
        }

        // Collect every distinct running predecessor owner assigned to this scheduler, tracking
        // whether each owner already holds committed blocks (so its switch-instant `Import`
        // brings a committed checkpoint alongside its live page for overwritten classes).
        let mut owners: HashSet<(u32, u64)> = HashSet::new();
        let mut has_committed: HashSet<(u32, u64)> = HashSet::new();
        for &(session, owner, _, _, count) in listed {
            let key = (session, owner.0);
            owners.insert(key);
            if count > 0 {
                has_committed.insert(key);
            }
        }
        for &lender in missing.keys() {
            owners.insert(lender);
            has_committed.insert(lender);
        }

        let owner_count = owners.len() as u64;
        if owner_count > 0 {
            let committed_owners = has_committed.len() as u64;
            let mut contexts = self.arenas.contexts.clone();
            contexts.sort_unstable();
            contexts.dedup();
            for class in contexts {
                if self.arenas.overwritten.contains(&class) {
                    // Live state (`at = 0`) for every running owner + checkpoint (`at > 0`) for
                    // every owner with committed blocks, matching `Scheduler::import`.
                    let pages = owner_count.saturating_add(committed_owners);
                    *class_blocks.entry(class).or_insert(0) += pages;
                } else {
                    // One active unfinalized tail block currently being written on the
                    // predecessor per running owner.
                    *class_blocks.entry(class).or_insert(0) += owner_count;
                }
            }
        }

        let mut pages_by_region: BTreeMap<u8, Vec<(u64, u64, u64)>> = BTreeMap::new();
        for (class, blocks) in class_blocks {
            if blocks == 0 {
                continue;
            }
            let Some(&region) = group.regions(class).first() else {
                continue;
            };
            let Some(shape) = self.arenas.layout_classes.get(usize::from(class)) else {
                continue;
            };
            let entry = pages_by_region.entry(region).or_default();
            for &(bytes, align) in &shape.pages {
                if bytes > 0 {
                    entry.push((bytes, align.max(1), blocks));
                }
            }
        }

        let regions = pages_by_region
            .into_iter()
            .filter_map(|(region, pages)| {
                let arena = self.arena(region);
                let bytes = self.allocator.minimum_bytes(arena, &pages);
                let region_num = self
                    .arenas
                    .region_numbers
                    .get(usize::from(region))
                    .copied()
                    .unwrap_or(region);
                (bytes > 0).then_some((region_num, bytes))
            })
            .collect();
        super::super::PrecopyDemand {
            owners: owners.len(),
            regions,
        }
    }

    /// Starts either a full streaming pre-copy (`PrecopyReply::Run`) or a demand-only probe
    /// (`PrecopyReply::Demand`), cancelling any superseded pre-copy first.
    fn begin_precopy(&mut self, reply: PrecopyReply) {
        let demand_only = matches!(reply, PrecopyReply::Demand(_));
        let handle = PrecopyHandle {
            reply,
            began: self.clock.now(),
        };
        self.drive_precopy(
            PrecopyInput::Start { demand_only },
            Some(handle),
            None,
            None,
        );
    }

    /// Reports the unseeded demand of the sources assigned to this scheduler. Growth
    /// and the subsequent streaming subscription use the same assignment.
    pub(in crate::scheduler) fn start_precopy_demand(
        &mut self,
        reply: Sender<super::super::PrecopyDemand>,
    ) {
        self.begin_precopy(PrecopyReply::Demand(reply));
    }

    /// Starts streaming pre-copy of the predecessor's running requests into holder owners of this
    /// scheduler, replying on `reply` once the initially-listed committed blocks land.
    pub(in crate::scheduler) fn start_precopy(&mut self, reply: Sender<Vec<PrecopySource>>) {
        self.begin_precopy(PrecopyReply::Run(reply));
    }

    /// Detaches any pre-copy holder that is still waiting for pins or initial follow blocks so an
    /// aborted pre-copy leaks neither temporary owners nor `groups[home].held` slots.
    fn release_waiting_precopy_holders(&mut self) {
        let waiting: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| entry.is_precopy_waiting())
            .map(|entry| entry.owner)
            .collect();
        for owner in waiting {
            self.release_holder(owner);
        }
    }

    /// Aborts any active pre-copy on cancellation, drain, fault, or shutdown, detaching holders
    /// that have not yet finished pre-copying.
    pub(in crate::scheduler) fn abort_precopy(&mut self) {
        self.drive_precopy(PrecopyInput::Abort, None, None, None);
    }

    /// The runs of each listed owner's appended classes that its holder does not hold, by the
    /// listed `(session, owner)`. A pre-copy holder whose owner the listing no longer names is
    /// detached.
    fn missing(&mut self, runs: &[OwnerRun]) -> Missing {
        let listed: HashSet<(u32, u64)> = runs
            .iter()
            .map(|(session, owner, ..)| (*session, owner.0))
            .collect();
        let gone: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| {
                entry.is_precopy()
                    && entry
                        .lender
                        .is_none_or(|(session, owner)| !listed.contains(&(session, owner.0)))
            })
            .map(|entry| entry.owner)
            .collect();
        for owner in gone {
            self.release_holder(owner);
        }

        let mut missing: Missing = BTreeMap::new();
        for &(session, owner, class, at, count) in runs {
            if self.arenas.overwritten.contains(&class) || !self.arenas.contexts.contains(&class) {
                continue;
            }
            let held = self
                .handoff
                .holder_owner_for(session, owner.0)
                .and_then(|holder_owner| self.handoff.imports.get(&holder_owner))
                .map(|entry| &entry.held);
            missing
                .entry((session, owner.0))
                .or_default()
                .extend(lacking(held, class, at, at.saturating_add(count)));
        }
        missing.retain(|_, runs| !runs.is_empty());
        missing
    }

    /// Splits `runs` for predecessor `lender` on target `home` into:
    /// - `pin_runs`: maximal contiguous runs `(class, at, keys)` already resident in this target's
    ///   prefix cache from cross-layout `prefix_seed` (mounted via zero-copy `Request::Pin`);
    /// - `import_runs`: maximal contiguous runs `(class, at, count)` not yet seeded (streamed via
    ///   `Request::Import { follow: true }`).
    fn split_seeded_and_unseeded(
        &self,
        home: usize,
        lender: (u32, u64),
        runs: &[ImportRun],
    ) -> (Vec<PinRun>, Vec<ImportRun>) {
        if !self.has_seeded_owners() {
            return (Vec::new(), runs.to_vec());
        }
        let mut pin_runs: Vec<PinRun> = Vec::new();
        let mut import_runs: Vec<ImportRun> = Vec::new();
        for &(class, at, count) in runs {
            let mut cur_pin: Option<(u32, Vec<Key>)> = None;
            let mut cur_imp: Option<(u32, u32)> = None;
            for offset in 0..count {
                let pos = at.saturating_add(offset);
                if let Some(key) = self.seeded_key_for(home, lender, class, pos) {
                    if let Some((imp_at, imp_count)) = cur_imp.take() {
                        import_runs.push((class, imp_at, imp_count));
                    }
                    match &mut cur_pin {
                        Some((_, keys)) => keys.push(key),
                        None => cur_pin = Some((pos, vec![key])),
                    }
                } else {
                    if let Some((pin_at, keys)) = cur_pin.take() {
                        pin_runs.push((class, pin_at, keys));
                    }
                    match &mut cur_imp {
                        Some((_, imp_count)) => *imp_count = imp_count.saturating_add(1),
                        None => cur_imp = Some((pos, 1)),
                    }
                }
            }
            if let Some((pin_at, keys)) = cur_pin {
                pin_runs.push((class, pin_at, keys));
            }
            if let Some((imp_at, imp_count)) = cur_imp {
                import_runs.push((class, imp_at, imp_count));
            }
        }
        (pin_runs, import_runs)
    }

    /// Launches zero-copy `Request::Pin` (for seeded prefix blocks) and a single streaming
    /// `Request::Import { follow: true }` (for unseeded blocks) per listed predecessor owner.
    fn start_precopy_follows(&mut self, missing: Missing) {
        if self.handoff.transports.is_empty() {
            tracing::warn!("the Storage Server states no transport: nothing is pre-copied");
            return;
        }
        let mut reserved: HashMap<u32, u64> = HashMap::new();
        for ((session, lent), runs) in missing {
            let existing = self.handoff.holder_owner_for(session, lent);
            // If a holder already has an open `Request::Import { follow: true }` in flight (for
            // example on a second `Message::Precopy` call), do not queue `Pin` or `pending_follow`
            // behind an open-ended follow that will not close until `Lend`; instead extend
            // `precopy_target` with every missing position already covered by the active follow.
            if let Some(owner) = existing
                && let Some(entry) = self.handoff.imports.get_mut(&owner)
                && let ImportPhase::Following {
                    follow_active: true,
                    covered_by_follow,
                    precopy_target,
                    ..
                } = &mut entry.phase
            {
                for &(class, at, count) in &runs {
                    let end = at.saturating_add(count);
                    if covered_by_follow.lacking(class, at, end).is_empty() {
                        precopy_target.insert_range(class, at, count);
                    }
                }
                continue;
            }
            let home = match existing.and_then(|owner| self.handoff.imports.get(&owner)) {
                Some(entry) => entry.home,
                None => match self.holder_home() {
                    Some(home) => home,
                    None => continue,
                },
            };
            let (pin_runs, mut import_runs) =
                self.split_seeded_and_unseeded(home, (session, lent), &runs);

            let mut follow_runs: Vec<ImportRun> = Vec::new();
            let mut fits = true;
            if !import_runs.is_empty() {
                let mut needs: HashMap<u32, u64> = HashMap::new();
                if let Some(group) = self.groups.get(home) {
                    for &(class, _, count) in &import_runs {
                        if let Some(&region) = group.regions(class).first() {
                            let arena = self.arena(region);
                            let bytes =
                                u64::from(count).saturating_mul(self.class_block_bytes(class));
                            if bytes > 0 {
                                *needs.entry(arena).or_insert(0) += bytes;
                            }
                        }
                    }
                }
                fits = needs.iter().all(|(&arena, &need)| {
                    let (held, capacity) = self.allocator.usage(arena);
                    let in_round = reserved.get(&arena).copied().unwrap_or(0);
                    need <= capacity.saturating_sub(held).saturating_sub(in_round)
                });
                if fits {
                    for (arena, bytes) in needs {
                        *reserved.entry(arena).or_insert(0) += bytes;
                    }
                } else {
                    import_runs.clear();
                }
            }
            if fits {
                // Build open-ended follow ranges covering every initially unseeded run plus any
                // future commits past each appended class's listed frontier (`class_end..u32::MAX`)
                // across ALL appended context classes so one open follow covers future rounds too,
                // while `precopy_target` stays bounded to the initially listed runs.
                let mut follow_ranges = BlockRanges::default();
                for &(class, at, count) in &import_runs {
                    follow_ranges.insert_range(class, at, count);
                }
                let mut class_ends: BTreeMap<u8, u32> = BTreeMap::new();
                for &class in &self.arenas.contexts {
                    if !self.arenas.overwritten.contains(&class) {
                        class_ends.insert(class, 0);
                    }
                }
                for &(class, at, count) in &runs {
                    let end = at.saturating_add(count);
                    class_ends
                        .entry(class)
                        .and_modify(|cur| *cur = (*cur).max(end))
                        .or_insert(end);
                }
                for (class, class_end) in class_ends {
                    if class_end < u32::MAX {
                        follow_ranges.insert_range(class, class_end, u32::MAX - class_end);
                    }
                }
                follow_runs = follow_ranges.runs().collect();
            }

            if pin_runs.is_empty() && follow_runs.is_empty() {
                continue;
            }
            let mut target_ranges = BlockRanges::default();
            for &(class, at, count) in &import_runs {
                target_ranges.insert_range(class, at, count);
            }
            let owner = match existing {
                Some(owner) => owner,
                None => {
                    let owner = self.alloc_owner();
                    let group = self.groups[home].id();
                    self.groups[home].held += 1;
                    self.pair.submit(runtime::Request::Attach { owner, group });
                    self.handoff.imports.insert(
                        owner,
                        PendingImport {
                            owner,
                            home,
                            lender: Some((session, OwnerId(lent))),
                            held: BlockRanges::default(),
                            phase: ImportPhase::Following {
                                origin: FollowOrigin::Precopy,
                                endpoint: None,
                                follow_active: false,
                                covered_by_follow: BlockRanges::default(),
                                pinning_pending: 0,
                                precopy_target: BlockRanges::default(),
                                pending_follow: Vec::new(),
                                created_at: self.clock.now(),
                            },
                        },
                    );
                    owner
                }
            };
            let mut pin_chunks = 0usize;
            for (class, at, keys) in pin_runs {
                let pin_chunk = self.pair.max_pin_keys(class);
                for (chunk_idx, chunk) in keys.chunks(pin_chunk).enumerate() {
                    let chunk_at = at.saturating_add((chunk_idx * pin_chunk) as u32);
                    self.pair.submit(runtime::Request::Pin {
                        owner,
                        class,
                        at: chunk_at,
                        keys: chunk.to_vec(),
                    });
                    pin_chunks += 1;
                }
            }
            if let Some(entry) = self.handoff.imports.get_mut(&owner)
                && let ImportPhase::Following {
                    pinning_pending,
                    precopy_target,
                    pending_follow,
                    ..
                } = &mut entry.phase
            {
                *pinning_pending += pin_chunks;
                precopy_target.merge_from(&target_ranges);
                pending_follow.extend(follow_runs);
            }
            // Launches immediately when `pin_chunks == 0`; when zero-copy pins are in flight,
            // waits one pool turn so any short-pinned tail coalesces into the single open follow
            // without racing or deadlocking `Message::Precopy`.
            self.launch_pending_follow(owner);
        }
    }

    /// A source is a routing hint only after its holder actually owns blocks.
    fn precopied(&self) -> Vec<PrecopySource> {
        self.handoff
            .imports
            .values()
            .filter(|entry| entry.is_precopy() && !entry.held.is_empty())
            .filter_map(|entry| entry.lender)
            .map(|(session, owner)| PrecopySource {
                session,
                owner: owner.0,
            })
            .collect()
    }

    /// The bytes every pre-copy holder holds, in this session's representation.
    fn held_bytes(&self) -> u64 {
        self.handoff
            .imports
            .values()
            .filter(|entry| entry.is_precopy())
            .flat_map(|entry| entry.held.class_counts())
            .map(|(class, count)| count.saturating_mul(self.class_block_bytes(class)))
            .sum()
    }

    /// The group a new holder is attached to: the one with the most slots free, if any is.
    pub(super) fn holder_home(&self) -> Option<usize> {
        (0..self.groups.len())
            .filter(|&index| self.group_slot_demand(index) < self.slots(index))
            .max_by_key(|&index| self.slots(index) - self.group_slot_demand(index))
    }

    /// Detaches follower/pre-copy holder `owner`: its group takes another owner once the pool
    /// answers the detach.
    pub(super) fn release_holder(&mut self, owner: OwnerId) {
        self.detach_follower(owner, false);
    }

    /// Detaches stale holders:
    /// - pre-copy holders no continuation took once `holders_until` passes;
    /// - `CrossReplica` / `IntraGroup` followers older than the lease TTL (guarding against a
    ///   lost cancel notification).
    pub(in crate::scheduler) fn release_stale_holders(&mut self) {
        let now = self.clock.now();
        let mut released = 0usize;
        if let Some(until) = self.handoff.holders_until
            && now >= until
        {
            self.handoff.holders_until = None;
            let holders: Vec<OwnerId> = self
                .handoff
                .imports
                .values()
                .filter(|entry| entry.is_precopy())
                .map(|entry| entry.owner)
                .collect();
            if !holders.is_empty() {
                tracing::info!(
                    holders = holders.len(),
                    "the pre-copy's holders no continuation took are given back"
                );
            }
            for owner in holders {
                if self.detach_follower(owner, false) {
                    released += 1;
                }
            }
        }
        let ttl = self.policy.config.lease.unwrap_or(DEFAULT_FOLLOWER_TTL);
        let stale_followers: Vec<OwnerId> = self
            .handoff
            .imports
            .values()
            .filter(|entry| {
                matches!(
                    entry.phase,
                    ImportPhase::Following {
                        origin: FollowOrigin::CrossReplica | FollowOrigin::IntraGroup,
                        created_at,
                        ..
                    } if now.saturating_duration_since(created_at) >= ttl
                )
            })
            .map(|entry| entry.owner)
            .collect();
        for owner in stale_followers {
            if self.detach_follower(owner, false) {
                released += 1;
            }
        }
        if released > 0 {
            self.admit();
        }
    }

    /// The pool's answer to an `Owners` listing: the first computes demand or launches streaming
    /// follow holders; the second confirms each holder's target ([`Self::confirm_targets`]), all
    /// driven through [`hlse_core::handoff::PrecopyGate`].
    pub(super) fn owners_answered(&mut self, completion: Completion) {
        if self.handoff.precopy_gate.has_stale_listings() {
            self.drive_precopy(
                PrecopyInput::OwnersListed { has_missing: false },
                None,
                None,
                None,
            );
            return;
        }
        if !self.handoff.precopy_gate.is_active() {
            return;
        }
        let runs = match completion {
            Completion::Owners { runs } => self.assigned_runs(runs),
            other => {
                tracing::warn!(
                    ?other,
                    "the buffer pool refused the listing of running owners"
                );
                self.drive_precopy(PrecopyInput::OwnersFailed, None, None, None);
                return;
            }
        };

        if matches!(
            self.handoff.precopy_gate.phase(),
            hlse_core::handoff::PrecopyPhase::Confirming
        ) {
            self.drive_precopy(
                PrecopyInput::OwnersListed { has_missing: false },
                None,
                None,
                Some(runs),
            );
            return;
        }

        let missing = self.missing(&runs);
        let has_missing = !missing.is_empty();
        self.drive_precopy(
            PrecopyInput::OwnersListed { has_missing },
            None,
            Some(missing),
            Some(runs),
        );
    }

    /// Launches the single coalesced `Request::Import { follow: true }` queued in `pending_follow`
    /// on `owner` once all pending zero-copy pins have settled and no earlier follow is active.
    fn launch_pending_follow(&mut self, owner: OwnerId) {
        let Some(&transport) = self.handoff.transports.first() else {
            if let Some(entry) = self.handoff.imports.get_mut(&owner)
                && let ImportPhase::Following { pending_follow, .. } = &mut entry.phase
            {
                pending_follow.clear();
            }
            return;
        };
        let to_launch = self.handoff.imports.get_mut(&owner).and_then(|entry| {
            let (session, lent) = entry.lender?;
            let ImportPhase::Following {
                follow_active,
                covered_by_follow,
                pinning_pending,
                pending_follow,
                ..
            } = &mut entry.phase
            else {
                return None;
            };
            if *follow_active || *pinning_pending > 0 || pending_follow.is_empty() {
                return None;
            }
            let mut coalesced = BlockRanges::default();
            for (class, at, count) in pending_follow.drain(..) {
                coalesced.insert_range(class, at, count);
            }
            let tables: Vec<(u8, u32, u32)> = coalesced.runs().collect();
            if tables.is_empty() {
                return None;
            }
            *follow_active = true;
            *covered_by_follow = coalesced;
            Some((session, lent, tables))
        });
        if let Some((session, lent, tables)) = to_launch {
            self.pair.submit(runtime::Request::Import {
                owner,
                tables,
                lender: runtime::Lender {
                    endpoint: None,
                    session,
                    owner: lent,
                },
                follow: true,
                transport,
                trace: 0,
            });
        }
    }

    /// Intercepts `Completion::Pinned` (or refusal) for a pre-copy holder's zero-copy seeded
    /// prefix pins before `Scheduler::responded`. Any unpinned tail is evicted from the passive
    /// seeded-owner index and coalesced into the single `Request::Import { follow: true }` once
    /// all pins settle, without re-polling `Request::Owners`. Returns `true` if consumed.
    pub(in crate::scheduler) fn handle_holder_pin_completion(
        &mut self,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) -> bool {
        let Some(runtime::Request::Pin {
            owner,
            class,
            at,
            keys,
        }) = request
        else {
            return false;
        };
        let requested = u32::try_from(keys.len()).unwrap_or(0);
        let Some(entry) = self.handoff.imports.get_mut(owner) else {
            return false;
        };
        let ImportPhase::Following {
            pinning_pending,
            precopy_target,
            pending_follow,
            ..
        } = &mut entry.phase
        else {
            return false;
        };
        if *pinning_pending == 0 {
            return false;
        }
        *pinning_pending -= 1;
        let home = entry.home;
        let lender = entry.lender.map(|(session, lent)| (session, lent.0));
        let pinned = if let Completion::Pinned { blocks, .. } = completion {
            let count = u32::try_from(blocks.len()).unwrap_or(0).min(requested);
            if count > 0 {
                entry.held.insert_range(*class, *at, count);
            }
            count
        } else {
            tracing::info!(
                owner = owner.0,
                class,
                at,
                ?completion,
                "a pre-copy zero-copy prefix pin was not answered with pages: remaining blocks will follow"
            );
            0
        };
        if pinned < requested {
            let missing_start = at.saturating_add(pinned);
            let missing_count = requested - pinned;
            precopy_target.insert_range(*class, missing_start, missing_count);
            pending_follow.push((*class, missing_start, missing_count));
            if let Some(lender) = lender {
                let _ =
                    self.evict_seeded_positions(home, lender, *class, missing_start, missing_count);
            }
        }
        self.launch_pending_follow(*owner);
        self.finish_precopy_if_ready();
        if self
            .handoff
            .imports
            .get(owner)
            .is_some_and(|entry| !entry.is_follow_in_flight())
        {
            self.admit();
        }
        true
    }

    /// Handles `Completion::Followed` / `Shortage` / `Failed` / `Refused` for any streaming
    /// follower holder (`CrossReplica`, `IntraGroup`, or `Precopy`).
    pub(super) fn holder_followed(&mut self, owner: OwnerId, completion: &Completion) {
        match completion {
            Completion::Followed { blocks, done, .. } => {
                let Some(entry) = self.handoff.imports.get_mut(&owner) else {
                    return;
                };
                let ImportPhase::Following {
                    follow_active,
                    covered_by_follow,
                    ..
                } = &mut entry.phase
                else {
                    return;
                };
                for &(class, pos) in blocks {
                    entry.held.insert_range(class, pos, 1);
                }
                if *done {
                    *follow_active = false;
                    covered_by_follow.clear();
                }
                if *done {
                    self.launch_pending_follow(owner);
                }
                // If the follow ended with zero blocks held and nothing else queued on this
                // holder, detach it immediately so it does not leak a `groups[home].held` slot.
                let drop_empty = *done
                    && self.handoff.imports.get(&owner).is_some_and(|entry| {
                        entry.held.is_empty()
                            && matches!(
                                &entry.phase,
                                ImportPhase::Following {
                                    follow_active: false,
                                    pinning_pending: 0,
                                    pending_follow,
                                    ..
                                } if pending_follow.is_empty()
                            )
                    });
                if drop_empty {
                    self.release_holder(owner);
                }
                self.finish_precopy_if_ready();
                if *done {
                    self.admit();
                }
            }
            Completion::Shortage { .. }
                if !self
                    .handoff
                    .imports
                    .get(&owner)
                    .is_some_and(|entry| entry.is_precopy() && !entry.held.is_empty()) =>
            {
                self.abandon_follower(owner);
            }
            // A failed follow batch only rolls back its own pages. The pre-copy
            // holder still owns all earlier deliveries, so a continuation can
            // adopt them and request just the positions it lacks.
            Completion::Shortage { .. } | Completion::Failed | Completion::Refused { .. } => {
                let drop_empty = self.handoff.imports.get_mut(&owner).is_some_and(|entry| {
                    if let ImportPhase::Following {
                        follow_active,
                        covered_by_follow,
                        pending_follow,
                        ..
                    } = &mut entry.phase
                    {
                        *follow_active = false;
                        covered_by_follow.clear();
                        pending_follow.clear();
                    }
                    entry.held.is_empty()
                });
                if drop_empty {
                    self.release_holder(owner);
                }
                self.finish_precopy_if_ready();
                self.admit();
            }
            _ => {}
        }
    }

    /// The listed runs of the running owners this scheduler pre-copies: with several targets
    /// beside one predecessor, each source is assigned to one of them
    /// ([`PrecopySource::target`]).
    fn assigned_runs(&self, mut runs: Vec<OwnerRun>) -> Vec<OwnerRun> {
        let targets = &self.policy.precopy_targets;
        if !targets.is_empty() {
            runs.retain(|&(session, owner, ..)| {
                let source = PrecopySource {
                    session,
                    owner: owner.0,
                };
                source.target(targets) == Some(self.policy.ordinal)
            });
        }
        runs
    }

    /// Narrows each pre-copy holder's target to the positions the confirming listing `listed`
    /// shows its owner still holding, or to nothing when the pool refused the listing.
    fn confirm_targets(&mut self, listed: Option<&[OwnerRun]>) {
        let mut held_by_owner: HashMap<(u32, u64), BlockRanges> = HashMap::new();
        for &(session, owner, class, at, count) in listed.unwrap_or_default() {
            held_by_owner
                .entry((session, owner.0))
                .or_default()
                .insert_range(class, at, count);
        }
        let empty = BlockRanges::default();
        for entry in self.handoff.imports.values_mut() {
            let Some((session, lent)) = entry.lender else {
                continue;
            };
            let ImportPhase::Following {
                origin: FollowOrigin::Precopy,
                precopy_target,
                ..
            } = &mut entry.phase
            else {
                continue;
            };
            let held = held_by_owner.get(&(session, lent.0)).unwrap_or(&empty);
            *precopy_target = precopy_target.intersection(held);
        }
    }

    /// Completes `Message::Precopy` as soon as every `FollowOrigin::Precopy` holder has finished
    /// its zero-copy pins, drained any short-pin fallback, and covered its `precopy_target` (or
    /// its follow terminated). When a holder still waits once every holder's follow started,
    /// `PrecopyGate` transitions to `Confirming` and requests a confirming `Owners` listing.
    pub(super) fn finish_precopy_if_ready(&mut self) {
        let any_waiting = self
            .handoff
            .imports
            .values()
            .any(PendingImport::is_precopy_waiting);
        let all_started = self.handoff.imports.values().all(|entry| {
            !entry.is_precopy()
                || matches!(
                    &entry.phase,
                    ImportPhase::Following {
                        pinning_pending: 0,
                        pending_follow,
                        ..
                    } if pending_follow.is_empty()
                )
        });
        self.drive_precopy(
            PrecopyInput::CheckReady {
                any_waiting,
                all_started,
            },
            None,
            None,
            None,
        );
    }

    /// Whether a follower holder for `lend` exists and still has an open `follow: true` import,
    /// in-flight zero-copy `Pin`, or queued `pending_follow` on the pool.
    pub(super) fn has_active_follow_for(&self, lend: &proto::request::Lend) -> bool {
        let endpoint = self.normalized_endpoint(lend.endpoint.as_deref());
        self.handoff
            .follower_owner_for(endpoint.as_deref(), lend.session, lend.owner)
            .and_then(|owner| self.handoff.imports.get(&owner))
            .is_some_and(PendingImport::is_follow_in_flight)
    }

    /// Worker-group index of an already-attached follower holder matching `lend`, if any.
    pub(super) fn follower_home_for(&self, lend: &proto::request::Lend) -> Option<usize> {
        let endpoint = self.normalized_endpoint(lend.endpoint.as_deref());
        let owner =
            self.handoff
                .follower_owner_for(endpoint.as_deref(), lend.session, lend.owner)?;
        self.handoff.imports.get(&owner).map(|entry| entry.home)
    }

    /// Whether the step pages of the slot row of the follower holder a continuation of `lend`
    /// would take are mapped on every rank of its group ([`WorkerGroup::backs`]): a batch of a
    /// row whose chunk is unmapped would address step pages the ranks have not mapped.
    pub(super) fn holder_backing(&self, lend: &proto::request::Lend) -> HolderBacking {
        let endpoint = self.normalized_endpoint(lend.endpoint.as_deref());
        let Some(owner) =
            self.handoff
                .follower_owner_for(endpoint.as_deref(), lend.session, lend.owner)
        else {
            return HolderBacking::Backed;
        };
        let Some((home, group)) = self
            .handoff
            .imports
            .get(&owner)
            .and_then(|entry| self.groups.get(entry.home).map(|group| (entry.home, group)))
        else {
            return HolderBacking::Backed;
        };

        let Some(slot) = self.pair.slot_of(owner) else {
            return HolderBacking::Unplaced;
        };
        if group.backs(slot) {
            return HolderBacking::Backed;
        }
        HolderBacking::Unmapped {
            home,
            chunk: group.unmapped_chunk(slot),
        }
    }

    /// Asks the engine to map chunk `chunk` of the step pages of group `home`
    /// (`Output::MapStepChunks`), once until a statement shows it mapped
    /// ([`WorkerGroup::asked_chunks`]): the row of a continuation's holder lies in it.
    pub(super) fn ask_step_chunk(&mut self, home: usize, chunk: u32) {
        self.ask_step_chunks(home, vec![chunk]);
    }

    /// Asks the engine to map `chunks` of the step pages of group `home` in one batched
    /// `Output::MapStepChunks`, filtering out chunks already in flight (`WorkerGroup::asked_chunks`)
    /// so bursts of waiting requests at cutover avoid serial one-chunk-at-a-time roundtrips.
    pub(super) fn ask_step_chunks(&mut self, home: usize, chunks: Vec<u32>) {
        let Some(group) = self.groups.get_mut(home) else {
            return;
        };
        let to_ask: Vec<u32> = chunks
            .into_iter()
            .filter(|&chunk| group.asked_chunks.insert(chunk))
            .collect();
        if to_ask.is_empty() {
            return;
        }
        let group = group.id();
        self.emit(crate::scheduler::Output::MapStepChunks {
            group,
            chunks: to_ask,
        });
    }

    /// Takes the follower holder matching `lend` (same-host or cross-host) for an arriving
    /// continuation: its owner becomes the request's, already attached to its group, and the
    /// positions it holds are kept aside for the final import ([`Scheduler::import`]), which names
    /// only the unfollowed tail.
    pub(super) fn adopt(&mut self, lend: &proto::request::Lend) -> Option<PendingImport> {
        let endpoint = self.normalized_endpoint(lend.endpoint.as_deref());
        self.handoff
            .abandoned_follows
            .remove(&(endpoint.clone(), lend.session, lend.owner));
        let owner =
            self.handoff
                .follower_owner_for(endpoint.as_deref(), lend.session, lend.owner)?;
        self.handoff.imports.remove(&owner)
    }

    /// Releases the positions the continuation's owner `owner` holds from the holder it took,
    /// once its import failed: the request then computes its prompt from position 0, and its
    /// steps' `Grow`s, which follow these releases on the queue pair, place those positions anew.
    pub(super) fn release_adopted(&mut self, owner: OwnerId) {
        self.handoff.in_place.remove(&owner);
        self.handoff.already_sealed.remove(&owner);
        self.handoff.adoptions_done.remove(&owner);
        let Some(held) = self.handoff.adopted.remove(&owner) else {
            return;
        };
        for (class, at, count) in held.runs() {
            self.pair.submit(runtime::Request::Release {
                owner,
                class,
                at,
                count,
                after: Vec::new(),
            });
        }
    }
}

/// The runs `(class, at, count)` of the positions of `[first, end)` of class `class` that `held`
/// lacks (all of them for no `held`).
pub(super) fn lacking(
    held: Option<&BlockRanges>,
    class: u8,
    first: u32,
    end: u32,
) -> Vec<(u8, u32, u32)> {
    match held {
        Some(ranges) => ranges.lacking(class, first, end),
        None if first < end => vec![(class, first, end - first)],
        None => Vec::new(),
    }
}

/// A run of a running owner's committed positions the pool lists (`Completion::Owners`):
/// `(session, owner, class, at, count)`.
type OwnerRun = (u32, OwnerId, u8, u32, u32);

/// A contiguous run of seeded prefix blocks mounted via zero-copy `Request::Pin`:
/// `(class, at, keys)`.
type PinRun = (u8, u32, Vec<Key>);

/// A contiguous run of unseeded blocks copied via `Request::Import`: `(class, at, count)`.
type ImportRun = (u8, u32, u32);

/// The runs `(class, at, count)` each running owner's holder lacks, by the owner's
/// `(session, owner)`.
type Missing = BTreeMap<(u32, u64), Vec<ImportRun>>;
