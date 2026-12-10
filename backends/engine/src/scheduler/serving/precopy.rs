//! An epoch update's pre-copy: the target copies the committed KV of every request its
//! predecessor runs into its own layout after the shadow sandbox judges it and immediately before
//! it reports `Parked`, while the predecessor still serves, so that each request's move at the
//! switch carries only its tail and its recurrent state.
//!
//! The pool lists the predecessor's running owners on the devices this session's groups address
//! whose committed blocks this session cannot read in place (`Request::Owners`: another parallel
//! configuration, another region, or another representation of the class).
//! For each, the scheduler attaches a holder owner on one of its groups and imports the listed
//! positions of every appended class from the running owner (`Request::Import` of a lender that
//! holds no lend): the copy manifest converts them, and the pool holds the blocks it reads until
//! the copy ends, so the predecessor runs, evicts and detaches meanwhile. Each round lists again
//! and imports what the predecessor committed since; the rounds end once nothing is left, once
//! the residue no longer shrinks (the predecessor commits as fast as the copies run), once no
//! further imports fit, or on pool refusal/cancellation: what is left moves at the switch.
//!
//! At the switch the predecessor's drain lends each request, and its continuation arrives with
//! the lend. The holder of the lent owner becomes the request's owner ([`Scheduler::adopt`]):
//! the request reads no cached prefix, and its import names only the positions the holder lacks.
//! A holder whose request finished before the drain, or that no continuation took, is detached
//! when the scheduler resumes.
//!
//! The copies run as pool tasks on the Transfer Server, whose per-link budget paces them; the
//! scheduler issues every listed import at once and adds no pacing of its own.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crossbeam_channel::Sender;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::handoff::BlockRanges;

/// A holder owner: the target's owner into which one of the predecessor's running owners'
/// committed blocks are copied (or zero-copy pinned from seeded shared prefixes), until the
/// request's continuation takes it at the switch.
#[derive(Debug)]
pub(in crate::scheduler) struct Holder {
    /// The holder's owner in this scheduler's session.
    pub(in crate::scheduler) owner: OwnerId,
    /// The index of the group the holder is attached to: the continuation's home.
    pub(in crate::scheduler) home: usize,
    /// The positions of each class the holder's blocks hold.
    pub(in crate::scheduler) held: BlockRanges,
    /// The runs of the import under way, `(class, at, count)`; empty when none is.
    importing: Vec<(u8, u32, u32)>,
    /// Number of in-flight zero-copy `Request::Pin` chunks for seeded prefix blocks.
    pinning_pending: usize,
}

impl Holder {
    fn is_busy(&self) -> bool {
        !self.importing.is_empty() || self.pinning_pending > 0
    }
}

/// What one round of a pre-copy listed and copied, for the update's stage table.
#[derive(Clone, Copy, Debug, Default)]
struct Round {
    /// The blocks the listing names that no holder holds: what the round copies.
    residue_blocks: u64,
    /// Their bytes in this session's representation.
    residue_bytes: u64,
    /// The bytes the round's imports filled: those its holders hold once the pool answered them.
    copied_bytes: u64,
}

enum PrecopyReply {
    /// Complete pre-copy rounds completed.
    Run(Sender<()>),
    /// Demand-only probe returning exact raw unseeded `(region_number, needed_bytes)` across all
    /// listed predecessor owners (after deducting blocks already seeded in the target prefix cache).
    Demand(Sender<Vec<(u8, u64)>>),
}

/// An epoch update's pre-copy running on the scheduler's loop (`Message::Precopy` /
/// `Message::PrecopyDemand`).
///
/// The pre-copy alternates between listing the predecessor's running owners (`Listing`) and
/// waiting for the round's holder pins and imports to land (`Importing`), replying once converged,
/// when no runnable pins/imports fit, on pool refusal, or on cancellation.
pub(in crate::scheduler) struct Precopy {
    reply: PrecopyReply,
    began: Instant,
    round: usize,
    previous: Option<u64>,
    /// Whether the immediately preceding round deliberately submitted only one owner (`seed_only`)
    /// to warm session-scoped `imported_sources`, so Round 1 must not treat concurrent predecessor
    /// growth on the uncopied owners as stagnation convergence.
    seeded_round_zero: bool,
    /// Whether any zero-copy `Request::Pin` in the immediately preceding round returned short or
    /// was refused and evicted stale seeded positions, granting the next round one clean
    /// `Request::Import` fallback pass without tripping stagnation.
    fallback_pin_evicted: bool,
    total: u64,
    phase: Phase,
}

enum Phase {
    /// Waiting for `Completion::Owners` to list the predecessor's running owners.
    Listing,
    /// Waiting for every holder's `Request::Import` in the current round to be answered.
    Importing { stated: Round, before: u64 },
}

impl Scheduler {
    /// Starts either a full pre-copy (`PrecopyReply::Run`) or a demand-only probe
    /// (`PrecopyReply::Demand`), cancelling any superseded pre-copy first.
    fn begin_precopy(&mut self, reply: PrecopyReply) {
        self.abort_precopy();
        let now = self.clock.now();
        self.pair.submit(runtime::Request::Owners);
        self.handoff.precopy = Some(Precopy {
            reply,
            began: now,
            round: 0,
            previous: None,
            seeded_round_zero: false,
            fallback_pin_evicted: false,
            total: 0,
            phase: Phase::Listing,
        });
    }

    /// Queries `Completion::Owners` without submitting imports and replies with exact per-region
    /// raw unseeded KV byte demand (`(region_number, needed_bytes)`) after deducting blocks already
    /// seeded into this target's prefix cache so `precopy_beside` can partition demand across
    /// sibling target schedulers and grow unshared target arenas before pre-copy begins.
    pub(in crate::scheduler) fn start_precopy_demand(&mut self, reply: Sender<Vec<(u8, u64)>>) {
        self.begin_precopy(PrecopyReply::Demand(reply));
    }

    /// Starts copying the committed blocks of every request the predecessor runs into holder
    /// owners of this scheduler until convergence, replying on `reply` once the pre-copy ends.
    /// Driven by the scheduler's loop (`Message::Precopy`) after the target's shadow sandbox
    /// passes and immediately before the engine reports `Parked`, so the holders reflect the
    /// requests still running at the switch.
    pub(in crate::scheduler) fn start_precopy(&mut self, reply: Sender<()>) {
        self.begin_precopy(PrecopyReply::Run(reply));
    }

    /// Detaches any pre-copy holder whose round pin or import is still in flight so an aborted
    /// pre-copy leaks neither temporary owners nor `groups[home].held` slots.
    fn release_importing_holders(&mut self) {
        let in_flight: Vec<(u32, u64)> = self
            .handoff
            .holders
            .iter()
            .filter(|(_, holder)| holder.is_busy())
            .map(|(&lender, _)| lender)
            .collect();
        for lender in in_flight {
            self.release_holder(lender);
        }
    }

    /// Aborts any active pre-copy on cancellation, drain, fault, or shutdown, detaching holders
    /// whose imports are still in flight.
    pub(in crate::scheduler) fn abort_precopy(&mut self) {
        if let Some(precopy) = self.handoff.precopy.take() {
            self.release_importing_holders();
            match precopy.reply {
                PrecopyReply::Run(tx) => {
                    let _ = tx.send(());
                }
                PrecopyReply::Demand(tx) => {
                    let _ = tx.send(Vec::new());
                }
            }
        }
    }

    /// The runs of each listed owner's appended classes that its holder does not hold, by the
    /// listed `(session, owner)`. A holder whose owner the listing no longer names (its request
    /// ended, or the predecessor lent it) is detached: its copies serve nothing.
    fn missing(&mut self, runs: &[OwnerRun]) -> Missing {
        let listed: HashSet<(u32, u64)> = runs
            .iter()
            .map(|(session, owner, ..)| (*session, owner.0))
            .collect();
        let gone: Vec<(u32, u64)> = self
            .handoff
            .holders
            .keys()
            .filter(|lender| !listed.contains(lender))
            .copied()
            .collect();
        for lender in gone {
            self.release_holder(lender);
        }

        let mut missing: Missing = BTreeMap::new();
        for &(session, owner, class, at, count) in runs {
            // An overwritten class's value moves at the switch: its live page is written by
            // every step, and the checkpoints the admission would map are not read by a request
            // that imports its state.
            if self.arenas.overwritten.contains(&class) || !self.arenas.contexts.contains(&class) {
                continue;
            }
            let held = self
                .handoff
                .holders
                .get(&(session, owner.0))
                .map(|holder| &holder.held);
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
    ///   prefix cache from cross-layout `prefix_seed` (mounted via zero-copy `Request::Pin`, 0 HBM
    ///   allocation, 0 DMA copy);
    /// - `import_runs`: maximal contiguous runs `(class, at, count)` not yet seeded (imported via
    ///   `Request::Import`).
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

    /// Submits zero-copy `Request::Pin` for seeded shared prefix blocks and `Request::Import` for
    /// unseeded unique tail blocks per listed owner, attaching a holder on the group with the most
    /// free slots and skipping any owner's `Import` whose unseeded runs do not fit in remaining
    /// free arena bytes.
    ///
    /// Returns `true` iff this round intentionally stopped after 1 owner (`seed_only`) to populate
    /// `imported_sources` on unseeded cross-layout pre-copy.
    fn import_missing(&mut self, missing: Missing) -> bool {
        let Some(&transport) = self.handoff.transports.first() else {
            tracing::warn!("the Storage Server states no transport: nothing is pre-copied");
            return false;
        };
        let mut reserved: HashMap<u32, u64> = HashMap::new();
        // When `prefix_seed` has NOT already seeded shared prefixes, seed Round 0 with a single
        // holder when multiple predecessor owners are listed so the pool populates session-scoped
        // `imported_sources` before Round 1 submits the remaining holders.
        let seed_only =
            self.handoff.holders.is_empty() && missing.len() > 1 && !self.has_seeded_owners();
        let mut ordered: Vec<MissingOwner> = missing.into_iter().collect();
        if ordered.len() > 1 {
            // Partition starting offsets across sibling multi-DP schedulers sharing `Owners` using
            // the low-discrepancy bit-reversal (van der Corput) sequence so replicas at indices
            // `0, 1, 2, 3, ...` start at `0, 1/2, 1/4, 3/4, ...` without knowing sibling count.
            let offset = rotation_offset(self.policy.index as usize, ordered.len());
            ordered.rotate_left(offset);
        }
        let mut used_seed_only = false;
        for ((session, lent), runs) in ordered {
            let home = match self.handoff.holders.get(&(session, lent)) {
                Some(holder) => holder.home,
                None => match self.holder_home() {
                    Some(home) => home,
                    None => continue,
                },
            };
            let (pin_runs, mut import_runs) =
                self.split_seeded_and_unseeded(home, (session, lent), &runs);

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
                let fits = needs.iter().all(|(&arena, &need)| {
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

            if pin_runs.is_empty() && import_runs.is_empty() {
                continue;
            }
            if !self.handoff.holders.contains_key(&(session, lent)) {
                let owner = self.alloc_owner();
                let group = self.groups[home].id();
                self.groups[home].held += 1;
                self.pair.submit(runtime::Request::Attach { owner, group });
                self.handoff.holders.insert(
                    (session, lent),
                    Holder {
                        owner,
                        home,
                        held: BlockRanges::default(),
                        importing: Vec::new(),
                        pinning_pending: 0,
                    },
                );
            }
            let Some(owner) = self.handoff.holders.get(&(session, lent)).map(|h| h.owner) else {
                continue;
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
            if let Some(holder) = self.handoff.holders.get_mut(&(session, lent)) {
                holder.pinning_pending += pin_chunks;
                if !import_runs.is_empty() {
                    holder.importing.clone_from(&import_runs);
                }
            }
            if !import_runs.is_empty() {
                self.pair.submit(runtime::Request::Import {
                    owner,
                    tables: import_runs,
                    lender: runtime::Lender {
                        endpoint: None,
                        session,
                        owner: OwnerId(lent),
                    },
                    push: false,
                    transport,
                    trace: 0,
                });
            }
            if seed_only {
                used_seed_only = true;
                break;
            }
        }
        used_seed_only
    }

    /// The bytes every holder holds, in this session's representation.
    fn held_bytes(&self) -> u64 {
        self.handoff
            .holders
            .values()
            .flat_map(|holder| holder.held.class_counts())
            .map(|(class, count)| count.saturating_mul(self.class_block_bytes(class)))
            .sum()
    }

    /// The group a new holder is attached to: the one with the most slots free, if any is.
    fn holder_home(&self) -> Option<usize> {
        (0..self.groups.len())
            .filter(|&index| self.groups[index].held < self.slots(index))
            .max_by_key(|&index| self.slots(index) - self.groups[index].held)
    }

    /// Detaches the holder of the lent `(session, owner)`: its group takes another owner once the
    /// pool answered the detach.
    fn release_holder(&mut self, lender: (u32, u64)) {
        if let Some(holder) = self.handoff.holders.remove(&lender) {
            self.exec.detaching.insert(holder.owner, holder.home);
            self.pair.submit(runtime::Request::Detach {
                owner: holder.owner,
                after: Vec::new(),
            });
        }
    }

    /// Detaches every holder no continuation took once a drain's lend has stood its span since
    /// the scheduler resumed ([`Scheduler::holders_until`]): every continuation of the
    /// predecessor's drain that can still import has arrived by then, and a holder left copied a
    /// request that finished before the drain.
    pub(in crate::scheduler) fn release_stale_holders(&mut self) {
        let Some(until) = self.handoff.holders_until else {
            return;
        };
        if self.clock.now() < until {
            return;
        }
        self.handoff.holders_until = None;
        let lenders: Vec<(u32, u64)> = self.handoff.holders.keys().copied().collect();
        if !lenders.is_empty() {
            tracing::info!(
                holders = lenders.len(),
                "the pre-copy's holders no continuation took are given back"
            );
        }
        for lender in lenders {
            self.release_holder(lender);
        }
    }

    /// The pool's answer to an `Owners` listing: computes what each running owner lacks and
    /// submits the round's holder imports, or ends the pre-copy once converged or refused.
    pub(super) fn owners_answered(&mut self, completion: Completion) {
        let Some(mut precopy) = self.handoff.precopy.take() else {
            return;
        };
        let runs = match completion {
            Completion::Owners { runs } => runs,
            other => {
                tracing::warn!(
                    ?other,
                    "the buffer pool refused the listing of running owners"
                );
                tracing::warn!("the buffer pool listed no running owners: the pre-copy ends");
                match precopy.reply {
                    PrecopyReply::Run(tx) => {
                        let _ = tx.send(());
                    }
                    PrecopyReply::Demand(tx) => {
                        let _ = tx.send(Vec::new());
                    }
                }
                return;
            }
        };

        let missing = self.missing(&runs);
        if let PrecopyReply::Demand(tx) = precopy.reply {
            // Sum exact raw UNSEEDED bytes per primary device region across all listed predecessor
            // owners (deducting every shared prefix block already seeded into this target's prefix
            // cache). `epoch::ready_promotion` partitions this session-wide raw total across
            // sibling target schedulers and subtracts available capacity so multi-DP replicas do
            // not 4x over-grow.
            let mut needed_by_region: BTreeMap<u8, u64> = BTreeMap::new();
            if let Some(group) = self.groups.first() {
                for (&lender, runs) in &missing {
                    let (_, unseeded) = self.split_seeded_and_unseeded(0, lender, runs);
                    for (class, _, count) in unseeded {
                        if let Some(&region) = group.regions(class).first() {
                            let bytes =
                                u64::from(count).saturating_mul(self.class_block_bytes(class));
                            if bytes > 0 {
                                *needed_by_region.entry(region).or_insert(0) += bytes;
                            }
                        }
                    }
                }
            }
            let needed: Vec<(u8, u64)> = needed_by_region
                .into_iter()
                .filter_map(|(region, bytes)| {
                    let region_num = self
                        .arenas
                        .region_numbers
                        .get(usize::from(region))
                        .copied()
                        .unwrap_or(region);
                    (bytes > 0).then_some((region_num, bytes))
                })
                .collect();
            let _ = tx.send(needed);
            return;
        }
        let now = self.clock.now();
        let elapsed_ms = now.saturating_duration_since(precopy.began).as_millis() as u64;
        let mut stated = Round::default();
        for runs in missing.values() {
            for &(class, _, count) in runs {
                stated.residue_blocks += u64::from(count);
                stated.residue_bytes += u64::from(count) * self.class_block_bytes(class);
            }
        }
        // The residue no longer shrinks: the predecessor commits as fast as the copies run, and
        // the switch's imports move what is left. Skip stagnation detection immediately after a
        // deliberate 1-owner `seed_only` Round 0 (so concurrent growth on uncopied owners does not
        // abort Round 1) or immediately after a stale zero-copy `Pin` fell back to `Import`.
        let skip_stagnation = precopy.seeded_round_zero || precopy.fallback_pin_evicted;
        precopy.fallback_pin_evicted = false;
        let stagnated = !skip_stagnation
            && precopy
                .previous
                .is_some_and(|previous| stated.residue_blocks >= previous);
        let converged = stated.residue_blocks == 0 || stagnated;
        if converged {
            self.clear_seeded_owners();
            tracing::info!(
                round = precopy.round,
                residue_blocks = stated.residue_blocks,
                residue_bytes = stated.residue_bytes,
                copied_bytes = precopy.total,
                elapsed_ms,
                "the pre-copy ends: what is left moves at the switch"
            );
            if let PrecopyReply::Run(tx) = precopy.reply {
                let _ = tx.send(());
            }
            return;
        }
        precopy.previous = Some(stated.residue_blocks);

        // What the round copied is what its holders hold after its pins/imports were answered more
        // than before: an import the pool answers without its pages copies nothing.
        let before = self.held_bytes();
        precopy.seeded_round_zero = self.import_missing(missing);
        if self
            .handoff
            .holders
            .values()
            .all(|holder| !holder.is_busy())
        {
            self.clear_seeded_owners();
            tracing::info!(
                round = precopy.round,
                residue_blocks = stated.residue_blocks,
                residue_bytes = stated.residue_bytes,
                copied_bytes = precopy.total,
                elapsed_ms,
                "the pre-copy ends: what is left moves at the switch"
            );
            if let PrecopyReply::Run(tx) = precopy.reply {
                let _ = tx.send(());
            }
            return;
        }
        precopy.phase = Phase::Importing { stated, before };
        self.handoff.precopy = Some(precopy);
    }

    /// Whether `owner` is a holder whose import or zero-copy pin is under way.
    pub(super) fn holder_importing(&self, owner: OwnerId) -> bool {
        self.handoff
            .holders
            .values()
            .any(|holder| holder.owner == owner && holder.is_busy())
    }

    /// Intercepts `Completion::Pinned` (or refusal) for a pre-copy holder's zero-copy seeded
    /// prefix pins before `Scheduler::responded`. Any unpinned tail is removed from the passive
    /// seeded-owner index so the next round imports it cleanly via `Request::Import`. Returns
    /// `true` if consumed.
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
        let matched = self
            .handoff
            .holders
            .iter_mut()
            .find(|(_, holder)| holder.owner == *owner && holder.pinning_pending > 0);
        let Some((&lender, holder)) = matched else {
            return false;
        };
        holder.pinning_pending -= 1;
        let home = holder.home;
        let pinned = if let Completion::Pinned { blocks, .. } = completion {
            let count = u32::try_from(blocks.len()).unwrap_or(0).min(requested);
            if count > 0 {
                holder.held.insert_range(*class, *at, count);
            }
            count
        } else {
            tracing::info!(
                owner = owner.0,
                class,
                at,
                ?completion,
                "a pre-copy zero-copy prefix pin was not answered with pages: remaining blocks will import"
            );
            0
        };
        if pinned < requested {
            let missing_start = at.saturating_add(pinned);
            let missing_count = requested - pinned;
            if self.evict_seeded_positions(home, lender, *class, missing_start, missing_count)
                && let Some(precopy) = self.handoff.precopy.as_mut()
            {
                precopy.fallback_pin_evicted = true;
            }
        }
        self.advance_precopy_round_if_done();
        true
    }

    /// The pool's answer to a holder's import: `Imported` adds the imported positions to what the
    /// holder holds; any other answer leaves them to the switch. Once every pin and import of the
    /// active pre-copy round is answered, starts the next listing round to check convergence.
    pub(super) fn holder_imported(&mut self, owner: OwnerId, completion: &Completion) {
        let Some(holder) = self
            .handoff
            .holders
            .values_mut()
            .find(|holder| holder.owner == owner)
        else {
            return;
        };
        let runs = std::mem::take(&mut holder.importing);
        if matches!(completion, Completion::Imported { .. }) {
            for (class, at, count) in runs {
                holder.held.insert_range(class, at, count);
            }
        } else {
            tracing::warn!(
                owner = owner.0,
                ?completion,
                "a pre-copy import was not answered with its pages: they move at the switch"
            );
        }
        self.advance_precopy_round_if_done();
    }

    /// Advances an active pre-copy round to the next `Request::Owners` listing once every holder
    /// finishes both its zero-copy pins and its unseeded imports.
    fn advance_precopy_round_if_done(&mut self) {
        let round_done = matches!(
            self.handoff.precopy.as_ref().map(|precopy| &precopy.phase),
            Some(Phase::Importing { .. })
        ) && self
            .handoff
            .holders
            .values()
            .all(|holder| !holder.is_busy());
        if !round_done {
            return;
        }
        let Some(mut precopy) = self.handoff.precopy.take() else {
            return;
        };
        let Phase::Importing { mut stated, before } = precopy.phase else {
            return;
        };
        let now = self.clock.now();
        let elapsed_ms = now.saturating_duration_since(precopy.began).as_millis() as u64;
        stated.copied_bytes = self.held_bytes().saturating_sub(before);
        precopy.total += stated.copied_bytes;
        tracing::info!(
            round = precopy.round,
            residue_blocks = stated.residue_blocks,
            residue_bytes = stated.residue_bytes,
            copied_bytes = stated.copied_bytes,
            elapsed_ms,
            "a pre-copy round"
        );
        precopy.round += 1;
        self.pair.submit(runtime::Request::Owners);
        precopy.phase = Phase::Listing;
        self.handoff.precopy = Some(precopy);
    }

    /// The holder of the owner `lend` names, taken for the continuation that arrives with that
    /// lend: its owner becomes the request's, attached to its group, and the positions it holds
    /// are kept aside for the request's import ([`Scheduler::import`]), which names only the
    /// others. `None` when no holder holds that owner's blocks.
    pub(super) fn adopt(&mut self, lend: &proto::request::Lend) -> Option<Holder> {
        if !self.lent_here(lend) {
            return None;
        }
        self.handoff.holders.remove(&(lend.session, lend.owner))
    }

    /// Releases the positions the continuation's owner `owner` holds from the holder it took,
    /// once its import failed: the request then computes its prompt from position 0, and its
    /// steps' `Grow`s, which follow these releases on the queue pair, place those positions anew.
    pub(super) fn release_adopted(&mut self, owner: OwnerId) {
        self.handoff.in_place.remove(&owner);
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

/// Low-discrepancy bit-reversal (van der Corput) starting offset in `[0, len)` for scheduler
/// `index`, spreading multi-DP replicas evenly (`0, 1/2, 1/4, 3/4, ...`) without knowing `N`.
fn rotation_offset(index: usize, len: usize) -> usize {
    if index == 0 || len <= 1 {
        return 0;
    }
    let bits = usize::BITS - index.leading_zeros();
    let rev = index.reverse_bits() >> (usize::BITS - bits);
    let denom = 1_usize << bits;
    (len.saturating_mul(rev)) / denom
}

/// A run of a running owner's committed positions the pool lists (`Completion::Owners`):
/// `(session, owner, class, at, count)`.
type OwnerRun = (u32, OwnerId, u8, u32, u32);

/// A contiguous run of seeded prefix blocks mounted via zero-copy `Request::Pin`:
/// `(class, at, keys)`.
type PinRun = (u8, u32, Vec<Key>);

/// A contiguous run of unseeded blocks copied via `Request::Import`: `(class, at, count)`.
type ImportRun = (u8, u32, u32);

/// One predecessor owner's missing block runs: `((session, owner), runs)`.
type MissingOwner = ((u32, u64), Vec<ImportRun>);

/// The runs `(class, at, count)` each running owner's holder lacks, by the owner's
/// `(session, owner)`.
type Missing = BTreeMap<(u32, u64), Vec<ImportRun>>;

/// The holders of a scheduler, by the `(session, owner)` of the predecessor's owner each copies.
pub(in crate::scheduler) type Holders = HashMap<(u32, u64), Holder>;

#[cfg(test)]
mod tests {
    use super::rotation_offset;

    #[test]
    fn rotation_offset_spreads_multi_dp_schedulers_across_low_discrepancy_quarters() {
        // PD S7 shape: 4 DP target schedulers over 68 predecessor owners -> 0, 34, 17, 51.
        assert_eq!(rotation_offset(0, 68), 0);
        assert_eq!(rotation_offset(1, 68), 34);
        assert_eq!(rotation_offset(2, 68), 17);
        assert_eq!(rotation_offset(3, 68), 51);
        assert_eq!(rotation_offset(0, 0), 0);
        assert_eq!(rotation_offset(3, 1), 0);
    }
}
