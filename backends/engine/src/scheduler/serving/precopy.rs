//! An epoch update's pre-copy: the target copies the committed KV of every request its
//! predecessor runs into its own layout before it reports `Parked`, while the predecessor still
//! serves, so that each request's move at the switch carries only its tail and its recurrent
//! state.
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

use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;
use super::super::types::Error;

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
    /// The bytes the round's imports filled.
    copied_bytes: u64,
}

impl Scheduler {
    /// Copies the committed blocks of every request the predecessor runs into holder owners of
    /// this scheduler, in bounded rounds ([`ROUNDS`]), before the engine reports `Parked`. Called
    /// once, on the starting thread of an epoch update's target, after
    /// [`Scheduler::learn_catalogue`] and before [`Scheduler::run`].
    ///
    /// A pre-copy that cannot proceed (no transport, the pool's refusal, a round past
    /// [`ROUND_WAIT`]) ends early: what it did not copy moves at the switch.
    ///
    /// # Errors
    ///
    /// The queue pair's failure.
    pub(crate) fn precopy(&mut self) -> Result<(), Error> {
        let began = Instant::now();
        let mut previous: Option<u64> = None;
        let mut total = 0u64;
        for round in 0..ROUNDS {
            let Some(runs) = self.list_owners()? else {
                tracing::warn!("the buffer pool listed no running owners: the pre-copy ends");
                break;
            };
            let missing = self.missing(&runs);
            let mut stated = Round::default();
            for runs in missing.values() {
                for &(class, _, count) in runs {
                    stated.residue_blocks += u64::from(count);
                    stated.residue_bytes += u64::from(count) * self.class_bytes(class);
                }
            }
            // The residue no longer shrinks: the predecessor commits as fast as the copies run,
            // and the switch's imports move what is left.
            let converged = stated.residue_blocks == 0
                || previous.is_some_and(|previous| stated.residue_blocks >= previous);
            if converged {
                tracing::info!(
                    round,
                    residue_blocks = stated.residue_blocks,
                    residue_bytes = stated.residue_bytes,
                    copied_bytes = total,
                    elapsed_ms = began.elapsed().as_millis() as u64,
                    "the pre-copy ends: what is left moves at the switch"
                );
                return Ok(());
            }
            previous = Some(stated.residue_blocks);

            let submitted = self.import_missing(missing);
            let answered = self.pump(ROUND_WAIT, |scheduler| {
                scheduler
                    .holders
                    .values()
                    .all(|holder| holder.importing.is_empty())
            })?;
            stated.copied_bytes = submitted;
            total += submitted;
            tracing::info!(
                round,
                residue_blocks = stated.residue_blocks,
                residue_bytes = stated.residue_bytes,
                copied_bytes = stated.copied_bytes,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "a pre-copy round"
            );
            if !answered {
                tracing::warn!(
                    round,
                    wait_ms = ROUND_WAIT.as_millis() as u64,
                    "a pre-copy round outlasted its wait: the pre-copy ends"
                );
                return Ok(());
            }
        }
        tracing::info!(
            rounds = ROUNDS,
            copied_bytes = total,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "the pre-copy took its most rounds: what is left moves at the switch"
        );
        Ok(())
    }

    /// The pool's `Owners` listing, `(session, owner, class, at, count)` each run; `None` when the
    /// pool refused it.
    fn list_owners(&mut self) -> Result<Option<Vec<OwnerRun>>, Error> {
        self.owners_listed = None;
        self.pair.submit(runtime::Request::Owners);
        let answered = self.pump(ROUND_WAIT, |scheduler| scheduler.owners_listed.is_some())?;
        if !answered {
            return Ok(None);
        }
        Ok(self.owners_listed.take().flatten())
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
            if self.overwritten.contains(&class) || !self.contexts.contains(&class) {
                continue;
            }
            let held = self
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
    /// an owner that has none on the group with the most free slots. Returns the bytes the
    /// imports fill. An owner no group has a slot for is left to the switch.
    fn import_missing(&mut self, missing: Missing) -> u64 {
        let Some(&transport) = self.transports.first() else {
            tracing::warn!("the Storage Server states no transport: nothing is pre-copied");
            return 0;
        };
        let mut bytes = 0;
        for ((session, lent), runs) in missing {
            if !self.holders.contains_key(&(session, lent)) {
                let Some(home) = self.holder_home() else {
                    continue;
                };
                let owner = OwnerId(self.next_owner);
                self.next_owner += 1;
                let group = self.groups[home].id();
                self.groups[home].held += 1;
                self.pair.submit(runtime::Request::Attach { owner, group });
                self.holders.insert(
                    (session, lent),
                    Holder {
                        owner,
                        home,
                        held: BTreeMap::new(),
                        importing: Vec::new(),
                    },
                );
            }
            let Some(holder) = self.holders.get_mut(&(session, lent)) else {
                continue;
            };
            holder.importing.clone_from(&runs);
            let owner = holder.owner;
            bytes += runs
                .iter()
                .map(|&(class, _, count)| u64::from(count) * self.class_bytes(class))
                .sum::<u64>();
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
        }
        bytes
    }

    /// The group a new holder is attached to: the one with the most slots free, if any is.
    fn holder_home(&self) -> Option<usize> {
        (0..self.groups.len())
            .filter(|&index| self.groups[index].held < self.slots(index))
            .max_by_key(|&index| self.slots(index) - self.groups[index].held)
    }

    /// The bytes one block of class `class` takes in this session's representation: its pages'.
    fn class_bytes(&self, class: u8) -> u64 {
        self.layout_classes
            .get(usize::from(class))
            .map_or(0, |shape| shape.pages.iter().map(|(bytes, _)| *bytes).sum())
    }

    /// Detaches the holder of the lent `(session, owner)`: its group takes another owner once the
    /// pool answered the detach.
    fn release_holder(&mut self, lender: (u32, u64)) {
        if let Some(holder) = self.holders.remove(&lender) {
            self.detaching.insert(holder.owner, holder.home);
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
        let Some(until) = self.holders_until else {
            return;
        };
        if self.clock.now() < until {
            return;
        }
        self.holders_until = None;
        let lenders: Vec<(u32, u64)> = self.holders.keys().copied().collect();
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

    /// The pool's answer to an `Owners` listing.
    pub(super) fn owners_answered(&mut self, completion: Completion) {
        self.owners_listed = Some(match completion {
            Completion::Owners { runs } => Some(runs),
            other => {
                tracing::warn!(
                    ?other,
                    "the buffer pool refused the listing of running owners"
                );
                None
            }
        });
    }

    /// Whether `owner` is a holder whose import is under way.
    pub(super) fn holder_importing(&self, owner: OwnerId) -> bool {
        self.holders
            .values()
            .any(|holder| holder.owner == owner && !holder.importing.is_empty())
    }

    /// The pool's answer to a holder's import: `Imported` adds the imported positions to what the
    /// holder holds; any other answer leaves them to the switch.
    pub(super) fn holder_imported(&mut self, owner: OwnerId, completion: &Completion) {
        let Some(holder) = self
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
    }

    /// The holder of the owner `lend` names, taken for the continuation that arrives with that
    /// lend: its owner becomes the request's, attached to its group, and the positions it holds
    /// are kept aside for the request's import ([`Scheduler::import`]), which names only the
    /// others. `None` when no holder holds that owner's blocks.
    pub(super) fn adopt(&mut self, lend: &proto::request::Lend) -> Option<Holder> {
        if !self.lent_here(lend) {
            return None;
        }
        self.holders.remove(&(lend.session, lend.owner))
    }

    /// Releases the positions the continuation's owner `owner` holds from the holder it took,
    /// once its import failed: the request then computes its prompt from position 0, and its
    /// steps' `Grow`s, which follow these releases on the queue pair, place those positions anew.
    pub(super) fn release_adopted(&mut self, owner: OwnerId) {
        self.in_place.remove(&owner);
        let Some(held) = self.adopted.remove(&owner) else {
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

    /// Pumps the queue pair until `done` holds, or for at most `wait`: whether `done` held.
    fn pump(&mut self, wait: Duration, done: impl Fn(&Self) -> bool) -> Result<bool, Error> {
        let deadline = Instant::now() + wait;
        loop {
            let seen = self.pair.signals();
            self.pair.post()?;
            while let Some((number, request, completion)) =
                self.pair.next_completion(self.executor.as_ref())?
            {
                self.copied(number, request.as_ref(), &completion);
                self.responded(request, completion);
            }
            if done(self) {
                return Ok(true);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !self.pair.wait(seen, left)? {
                return Ok(done(self));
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
pub(in crate::scheduler) type OwnerRun = (u32, OwnerId, u8, u32, u32);

/// The runs `(class, at, count)` each running owner's holder lacks, by the owner's
/// `(session, owner)`.
type Missing = BTreeMap<(u32, u64), Vec<(u8, u32, u32)>>;

/// The holders of a scheduler, by the `(session, owner)` of the predecessor's owner each copies.
pub(in crate::scheduler) type Holders = HashMap<(u32, u64), Holder>;
