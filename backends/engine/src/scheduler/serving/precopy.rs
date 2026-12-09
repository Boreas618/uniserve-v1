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
//! the residue no longer shrinks (the predecessor commits as fast as the copies run), or after
//! [`ROUNDS`]: what is left moves at the switch.
//!
//! At the switch the predecessor's drain lends each request, and its continuation arrives with
//! the lend. The holder of the lent owner becomes the request's owner ([`Scheduler::adopt`]):
//! the request reads no cached prefix, and its import names only the positions the holder lacks.
//! A holder whose request finished before the drain, or that no continuation took, is detached
//! when the scheduler resumes.
//!
//! The copies run as pool tasks on the Transfer Server, whose per-link budget paces them; the
//! scheduler issues every listed import at once and adds no pacing of its own.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;

/// The most listing rounds a pre-copy takes. A round copies what the predecessor committed
/// during the previous one, so the residue shrinks geometrically while the copies outpace the
/// commits; past this many rounds what is left moves at the switch.
const ROUNDS: usize = 8;

/// The longest a round waits for the pool's answers. The pool answers a listing from its tables
/// at once; an import's copy is paced by the Transfer Server's link budget, and a round that
/// outlasts this ends the pre-copy: the imports still under way end on their own, and their
/// holders are given up.
const ROUND_WAIT: Duration = Duration::from_secs(120);

/// A holder owner: the target's owner into which one of the predecessor's running owners'
/// committed blocks are copied, until the request's continuation takes it at the switch.
#[derive(Debug)]
pub(in crate::scheduler) struct Holder {
    /// The holder's owner in this scheduler's session.
    pub(in crate::scheduler) owner: OwnerId,
    /// The index of the group the holder is attached to: the continuation's home.
    pub(in crate::scheduler) home: usize,
    /// The positions of each class the holder's blocks hold.
    pub(in crate::scheduler) held: BTreeMap<u8, BTreeSet<u32>>,
    /// The runs of the import under way, `(class, at, count)`; empty when none is.
    importing: Vec<(u8, u32, u32)>,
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
    /// Demand-only probe returning exact `(region_number, deficit_bytes)` above current capacity.
    Demand(Sender<Vec<(u8, u64)>>),
}

/// An epoch update's pre-copy running on the scheduler's loop (`Message::Precopy` /
/// `Message::PrecopyDemand`).
///
/// The pre-copy alternates between listing the predecessor's running owners (`Listing`) and
/// waiting for the round's holder imports to land (`Importing`), replying once converged, after
/// [`ROUNDS`], on pool refusal, or when a round passes [`ROUND_WAIT`].
pub(in crate::scheduler) struct Precopy {
    reply: PrecopyReply,
    began: Instant,
    round: usize,
    previous: Option<u64>,
    total: u64,
    phase: Phase,
}

impl Precopy {
    fn deadline(&self) -> Instant {
        match self.phase {
            Phase::Listing { deadline } | Phase::Importing { deadline, .. } => deadline,
        }
    }
}

enum Phase {
    /// Waiting for `Completion::Owners` to list the predecessor's running owners.
    Listing { deadline: Instant },
    /// Waiting for every holder's `Request::Import` in the current round to be answered.
    Importing {
        deadline: Instant,
        stated: Round,
        before: u64,
    },
}

impl Scheduler {
    /// Starts either a full pre-copy (`PrecopyReply::Run`) or a demand-only probe
    /// (`PrecopyReply::Demand`), cancelling any superseded pre-copy first.
    fn begin_precopy(&mut self, reply: PrecopyReply) {
        if let Some(earlier) = self.handoff.precopy.take() {
            self.release_importing_holders();
            match earlier.reply {
                PrecopyReply::Run(tx) => {
                    let _ = tx.send(());
                }
                PrecopyReply::Demand(tx) => {
                    let _ = tx.send(Vec::new());
                }
            }
        }
        let now = self.clock.now();
        self.pair.submit(runtime::Request::Owners);
        self.handoff.precopy = Some(Precopy {
            reply,
            began: now,
            round: 0,
            previous: None,
            total: 0,
            phase: Phase::Listing {
                deadline: now + ROUND_WAIT,
            },
        });
    }

    /// Queries `Completion::Owners` without submitting imports and replies with exact per-region
    /// KV byte deficits (`(region_number, deficit_bytes)`) above current allocator capacity so
    /// `precopy_beside` can grow unshared target arenas (triggering predecessor unpinned reclaim)
    /// before pre-copy begins.
    pub(in crate::scheduler) fn start_precopy_demand(&mut self, reply: Sender<Vec<(u8, u64)>>) {
        self.begin_precopy(PrecopyReply::Demand(reply));
    }

    /// Starts copying the committed blocks of every request the predecessor runs into holder
    /// owners of this scheduler, in bounded rounds ([`ROUNDS`]), replying on `reply` once the
    /// pre-copy ends. Driven by the scheduler's loop (`Message::Precopy`) after the target's
    /// shadow sandbox passes and immediately before the engine reports `Parked`, so the holders
    /// reflect the requests still running at the switch.
    pub(in crate::scheduler) fn start_precopy(&mut self, reply: Sender<()>) {
        self.begin_precopy(PrecopyReply::Run(reply));
    }

    /// When the active pre-copy round times out, for the scheduler loop's wake-up.
    pub(in crate::scheduler) fn precopy_due(&self) -> Option<Instant> {
        self.handoff.precopy.as_ref().map(Precopy::deadline)
    }

    /// Detaches any pre-copy holder whose round import is still in flight so an aborted or timed
    /// out pre-copy leaks neither temporary owners nor `groups[home].held` slots.
    fn release_importing_holders(&mut self) {
        let in_flight: Vec<(u32, u64)> = self
            .handoff
            .holders
            .iter()
            .filter(|(_, holder)| !holder.importing.is_empty())
            .map(|(&lender, _)| lender)
            .collect();
        for lender in in_flight {
            self.release_holder(lender);
        }
    }

    /// Ends an active pre-copy whose current listing or import round outlasted [`ROUND_WAIT`],
    /// detaching any holders whose imports did not finish in time.
    pub(in crate::scheduler) fn expire_precopy(&mut self) {
        let now = self.clock.now();
        let expired = self
            .handoff
            .precopy
            .as_ref()
            .is_some_and(|precopy| now >= precopy.deadline());
        if !expired {
            return;
        }
        let Some(precopy) = self.handoff.precopy.take() else {
            return;
        };
        let elapsed_ms = now.saturating_duration_since(precopy.began).as_millis() as u64;
        match precopy.phase {
            Phase::Listing { .. } => {
                tracing::warn!("the buffer pool listed no running owners: the pre-copy ends");
            }
            Phase::Importing {
                mut stated, before, ..
            } => {
                stated.copied_bytes = self.held_bytes().saturating_sub(before);
                tracing::info!(
                    round = precopy.round,
                    residue_blocks = stated.residue_blocks,
                    residue_bytes = stated.residue_bytes,
                    copied_bytes = stated.copied_bytes,
                    elapsed_ms,
                    "a pre-copy round"
                );
                tracing::warn!(
                    round = precopy.round,
                    wait_ms = ROUND_WAIT.as_millis() as u64,
                    "a pre-copy round outlasted its wait: the pre-copy ends"
                );
            }
        }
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
                .and_then(|holder| holder.held.get(&class));
            missing
                .entry((session, owner.0))
                .or_default()
                .extend(lacking(held, class, at, at.saturating_add(count)));
        }
        missing.retain(|_, runs| !runs.is_empty());
        missing
    }

    /// Submits one import per listed owner of the runs its holder lacks, attaching a holder for
    /// an owner that has none on the group with the most free slots, skipping any owner whose
    /// runs do not fit in the target arena's remaining free bytes so pre-copy never triggers
    /// doomed `Shortage` round-trips when `rw` is still small before the switch.
    fn import_missing(&mut self, missing: Missing) {
        let Some(&transport) = self.handoff.transports.first() else {
            tracing::warn!("the Storage Server states no transport: nothing is pre-copied");
            return;
        };
        let mut reserved: HashMap<u32, u64> = HashMap::new();
        // Seed Round 0 with a single holder when multiple predecessor owners are listed so the
        // pool populates session-scoped `imported_sources` on its completion before Round 1
        // submits the remaining holders for zero-copy shared-prefix deduplication.
        let seed_only = self.handoff.holders.is_empty() && missing.len() > 1;
        for ((session, lent), runs) in missing {
            let home = match self.handoff.holders.get(&(session, lent)) {
                Some(holder) => holder.home,
                None => match self.holder_home() {
                    Some(home) => home,
                    None => continue,
                },
            };
            let mut needs: HashMap<u32, u64> = HashMap::new();
            if let Some(group) = self.groups.get(home) {
                for &(class, _, count) in &runs {
                    if let Some(&region) = group.regions(class).first() {
                        let arena = self.arena(region);
                        let bytes = u64::from(count).saturating_mul(self.class_block_bytes(class));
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
            if !fits {
                continue;
            }
            for (arena, bytes) in needs {
                *reserved.entry(arena).or_insert(0) += bytes;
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
                        held: BTreeMap::new(),
                        importing: Vec::new(),
                    },
                );
            }
            let Some(holder) = self.handoff.holders.get_mut(&(session, lent)) else {
                continue;
            };
            holder.importing.clone_from(&runs);
            let owner = holder.owner;
            self.pair.submit(runtime::Request::Import {
                owner,
                tables: runs,
                lender: runtime::Lender {
                    endpoint: None,
                    session,
                    owner: OwnerId(lent),
                },
                push: false,
                transport,
                trace: 0,
            });
            if seed_only {
                break;
            }
        }
    }

    /// The bytes every holder holds, in this session's representation.
    fn held_bytes(&self) -> u64 {
        self.handoff
            .holders
            .values()
            .flat_map(|holder| holder.held.iter())
            .map(|(&class, positions)| positions.len() as u64 * self.class_block_bytes(class))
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
            // Sum exact needed bytes per primary device region across all listed predecessor
            // owners, then subtract currently available capacity in each region's arena.
            let mut needed_by_region: BTreeMap<u8, u64> = BTreeMap::new();
            if let Some(group) = self.groups.first() {
                for runs in missing.values() {
                    for &(class, _, count) in runs {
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
            let deficits: Vec<(u8, u64)> = needed_by_region
                .into_iter()
                .filter_map(|(region, needed)| {
                    let (held, capacity) = self.allocator.usage(self.arena(region));
                    let free = capacity.saturating_sub(held);
                    let deficit = needed.saturating_sub(free);
                    let region_num = self
                        .arenas
                        .region_numbers
                        .get(usize::from(region))
                        .copied()
                        .unwrap_or(region);
                    (deficit > 0).then_some((region_num, deficit))
                })
                .collect();
            let _ = tx.send(deficits);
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
        // The residue no longer shrinks: the predecessor commits as fast as the copies run,
        // and the switch's imports move what is left.
        let converged = stated.residue_blocks == 0
            || precopy
                .previous
                .is_some_and(|previous| stated.residue_blocks >= previous);
        if converged {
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

        // What the round copied is what its holders hold after its imports were answered more
        // than before: an import the pool answers without its pages copies nothing.
        let before = self.held_bytes();
        self.import_missing(missing);
        if self
            .handoff
            .holders
            .values()
            .all(|holder| holder.importing.is_empty())
        {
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
        precopy.phase = Phase::Importing {
            deadline: now + ROUND_WAIT,
            stated,
            before,
        };
        self.handoff.precopy = Some(precopy);
    }

    /// Whether `owner` is a holder whose import is under way.
    pub(super) fn holder_importing(&self, owner: OwnerId) -> bool {
        self.handoff
            .holders
            .values()
            .any(|holder| holder.owner == owner && !holder.importing.is_empty())
    }

    /// The pool's answer to a holder's import: `Imported` adds the imported positions to what the
    /// holder holds; any other answer leaves them to the switch. Once every import of the active
    /// pre-copy round is answered, starts the next round or ends the pre-copy at [`ROUNDS`].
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
                holder
                    .held
                    .entry(class)
                    .or_default()
                    .extend(at..at.saturating_add(count));
            }
        } else {
            tracing::warn!(
                owner = owner.0,
                ?completion,
                "a pre-copy import was not answered with its pages: they move at the switch"
            );
        }

        let round_done = matches!(
            self.handoff.precopy.as_ref().map(|precopy| &precopy.phase),
            Some(Phase::Importing { .. })
        ) && self
            .handoff
            .holders
            .values()
            .all(|holder| holder.importing.is_empty());
        if !round_done {
            return;
        }
        let Some(mut precopy) = self.handoff.precopy.take() else {
            return;
        };
        let Phase::Importing {
            mut stated, before, ..
        } = precopy.phase
        else {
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
        if precopy.round >= ROUNDS {
            tracing::info!(
                rounds = ROUNDS,
                copied_bytes = precopy.total,
                elapsed_ms,
                "the pre-copy took its most rounds: what is left moves at the switch"
            );
            if let PrecopyReply::Run(tx) = precopy.reply {
                let _ = tx.send(());
            }
            return;
        }
        self.pair.submit(runtime::Request::Owners);
        precopy.phase = Phase::Listing {
            deadline: now + ROUND_WAIT,
        };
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
        for (class, positions) in held {
            for (at, count) in consecutive(&positions) {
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
}

/// The runs `(class, at, count)` of the positions of `[first, end)` of class `class` that `held`
/// lacks (all of them for no `held`).
pub(super) fn lacking(
    held: Option<&BTreeSet<u32>>,
    class: u8,
    first: u32,
    end: u32,
) -> Vec<(u8, u32, u32)> {
    let mut runs = Vec::new();
    let mut start: Option<u32> = None;
    for position in first..end {
        let lacks = held.is_none_or(|held| !held.contains(&position));
        match (lacks, start) {
            (true, None) => start = Some(position),
            (false, Some(at)) => {
                runs.push((class, at, position - at));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(at) = start {
        runs.push((class, at, end - at));
    }
    runs
}

/// The runs `(at, count)` of consecutive positions of `positions`.
fn consecutive(positions: &BTreeSet<u32>) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &position in positions {
        match runs.last_mut() {
            Some((at, count)) if u64::from(*at) + u64::from(*count) == u64::from(position) => {
                *count += 1;
            }
            _ => runs.push((position, 1)),
        }
    }
    runs
}

/// A run of a running owner's committed positions the pool lists (`Completion::Owners`):
/// `(session, owner, class, at, count)`.
type OwnerRun = (u32, OwnerId, u8, u32, u32);

/// The runs `(class, at, count)` each running owner's holder lacks, by the owner's
/// `(session, owner)`.
type Missing = BTreeMap<(u32, u64), Vec<(u8, u32, u32)>>;

/// The holders of a scheduler, by the `(session, owner)` of the predecessor's owner each copies.
pub(in crate::scheduler) type Holders = HashMap<(u32, u64), Holder>;
