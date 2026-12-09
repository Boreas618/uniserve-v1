//! A lent request's committed blocks taken in place: the continuation of a request lent by a
//! session of this scheduler's own Storage Server (an epoch update's predecessor, whose drain
//! lends every running request) takes the lent owner's committed blocks it can read as they lie
//! by position, and its import copies only the rest.
//!
//! Before the import, for each appended class the scheduler sends one `Request::Take` from the
//! import's first position through the whole blocks below its top, and for each overwritten class
//! sends one `Request::Take` for its committed checkpoint when the import crosses a block end. The
//! pool moves each committed block (shared, or a private duplicate a commit left with the lent
//! owner) directly from the lent owner's table into the continuation owner's table at the same
//! position with no byte copied, when this session's group reads the lent owner's group in place;
//! a session of another layout takes none and imports every position. A taken block is the
//! continuation owner's from then on and the lent owner's no longer: neither the lend's end nor
//! the predecessor's exit releases it, and at no moment does neither owner hold it. The import
//! then names only the positions the take did not hold, the tail block the lent owner still
//! writes, and each overwritten class's live value (and checkpoint if not taken).
//!
//! A taken block was committed on the predecessor already: the continuation's imported step
//! publishes it as it lies without a `Commit` (the pool refuses a commit of a block the owner
//! holds shared), as a commit answered `Duplicate` does ([`Scheduler::publish`]). A continuation
//! lent under another key root publishes nothing it commits (`Arrival::no_write`), so no other
//! request of this scheduler maps KV its kernels did not compute.

use std::collections::{BTreeSet, HashMap};

use hlse_core::serving::Import;
use proto::request::RequestId;
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;

/// A continuation's in-place adoption while its `Take` answers are outstanding.
pub(in crate::scheduler) struct Adoption {
    /// The lent `(session, owner)` taken from.
    lender: (u32, u64),
    /// The import that waits for the adoption: it is taken again once every `Take` is answered.
    import: Import,
    /// The `Take` requests submitted and not answered yet.
    takes: usize,
    /// The positions the takes held, `(class, position)`.
    taken: BTreeSet<(u8, u32)>,
    /// The blocks the takes asked for.
    named: u64,
}

/// The adoptions of a scheduler, by the continuation's owner.
pub(in crate::scheduler) type Adoptions = HashMap<OwnerId, Adoption>;

impl Scheduler {
    /// Whether `lend` lies in the pool this scheduler's session uses: a lend of its own Storage
    /// Server, which names no endpoint or this scheduler's. A lend of another host's server lies
    /// in another pool, whose blocks no take or holder of this one reads.
    pub(super) fn lent_here(&self, lend: &proto::request::Lend) -> bool {
        lend.endpoint
            .as_ref()
            .is_none_or(|endpoint| Some(endpoint) == self.policy.config.storage.as_ref())
    }

    /// Whether a cross-session lend (`lend.session != self.session`) is provably unable to adopt
    /// any block in place via `Request::Take`: `BufferPool::group_reads_in_place` requires every
    /// context class's immutable (or single) region to be shared between both sessions, so once
    /// the Storage Server explicitly reports `RegionSessions <= 1` for any context class's
    /// in-place region on the continuation's home group, no foreign session shares that region
    /// and every `Request::Take` would return zero blocks.
    fn skips_in_place_take(&self, owner: OwnerId, lend: &proto::request::Lend) -> bool {
        if lend.session == self.handoff.session {
            return false;
        }
        let Some(home) = self
            .request_of(owner)
            .and_then(|id| self.requests.homes.get(&id).copied())
        else {
            return false;
        };
        let Some(group) = self.groups.get(home) else {
            return false;
        };
        for &class in &self.arenas.contexts {
            for &region in group.regions(class) {
                let Some(&num) = self.arenas.region_numbers.get(usize::from(region)) else {
                    continue;
                };
                let arena = u32::from(num);
                let in_place_arena = self.dual_pair(arena).map_or(arena, |(_, ro)| ro);
                if self
                    .arenas
                    .region_sessions
                    .get(&in_place_arena)
                    .is_some_and(|&sessions| sessions <= 1)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Starts the adoption of `import`'s lent blocks, whose request's owner is `owner`: for each
    /// appended class, sends one `Request::Take` covering the whole blocks below the import's top,
    /// and for each overwritten class sends one `Request::Take` covering its committed checkpoint.
    /// The import is taken again once every `Take` is answered ([`Scheduler::adoption_taken`]).
    pub(super) fn adopt_in_place(
        &mut self,
        owner: OwnerId,
        lend: &proto::request::Lend,
        import: Import,
    ) {
        let request = import.request();
        if self.skips_in_place_take(owner, lend) {
            tracing::info!(
                request,
                session = lend.session,
                lent = lend.owner,
                named = 0u64,
                taken = 0usize,
                skipped = true,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "a lent request's committed blocks are taken in place"
            );
            self.handoff.adoptions_done.insert(owner);
            self.handoff.adopted.entry(owner).or_default();
            self.import(import);
            return;
        }

        let (base, top) = import.positions();
        let block = self.arenas.block_size.max(1);
        let first = u32::try_from(base / block).unwrap_or(u32::MAX);
        // Only whole blocks below `top` are committed: the block `top` ends in, when it ends
        // inside one, is the lent owner's private tail, which the import copies.
        let end = u32::try_from(top / block).unwrap_or(u32::MAX);
        let checkpoint = self.checkpoint(RequestId(request), base, top);

        let already_held = self.handoff.adopted.get(&owner);
        let mut runs: Vec<(u8, u32, u32)> = Vec::new();
        for (context, &class) in self.arenas.contexts.iter().enumerate() {
            if self.class_exceeds_mapped(class) {
                tracing::info!(
                    request,
                    class,
                    session = lend.session,
                    lent = lend.owner,
                    "skipping in-place Take while shared arena exceeds this engine's mapped \
                     extent; falling back to Import"
                );
                continue;
            }
            let held = already_held.and_then(|held| held.get(&class));
            if self.arenas.overwritten.contains(&class) {
                if checkpoint > 0 && held.is_none_or(|held| !held.contains(&checkpoint)) {
                    runs.push((class, checkpoint, 1));
                }
                continue;
            }
            let window = self.arenas.windows.get(context).copied().unwrap_or(0);
            let at = if window == 0 {
                first
            } else {
                first.max(u32::try_from(top.saturating_sub(window) / block).unwrap_or(u32::MAX))
            };
            if end > at {
                runs.extend(super::precopy::lacking(held, class, at, end));
            }
        }

        let takes = runs.len();
        let named: u64 = runs.iter().map(|(_, _, count)| u64::from(*count)).sum();
        if takes == 0 {
            tracing::info!(
                request,
                session = lend.session,
                lent = lend.owner,
                named = 0u64,
                taken = 0usize,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "a lent request's committed blocks are taken in place"
            );
            self.handoff.adoptions_done.insert(owner);
            self.handoff.adopted.entry(owner).or_default();
            self.import(import);
            return;
        }

        for (class, at, count) in runs {
            self.pair.submit(runtime::Request::Take {
                owner,
                session: lend.session,
                lent: OwnerId(lend.owner),
                class,
                at,
                count,
            });
        }
        // The request's batches wait for the takes' answers, as they wait for a map's pins: the
        // executor's tables hold the taken pages once an answer is read.
        if let Some(entry) = self.requests.get_mut(&RequestId(request)) {
            entry.binding.admission.unanswered += u32::try_from(takes).unwrap_or(u32::MAX);
        }
        self.handoff.adoptions.insert(
            owner,
            Adoption {
                lender: (lend.session, lend.owner),
                import,
                takes,
                taken: BTreeSet::new(),
                named,
            },
        );
    }

    /// Whether a `Take` of `owner` belongs to an adoption.
    pub(super) fn adoption_taking(&self, owner: OwnerId) -> bool {
        self.handoff
            .adoptions
            .get(&owner)
            .is_some_and(|adoption| adoption.takes > 0)
    }

    /// The pool answered an adoption's `Take` of `owner`'s run at `(class, at)`: the pool moved
    /// the leading prefix of committed blocks readable in place from the lent owner to `owner`. A
    /// refusal takes none.
    pub(super) fn adoption_taken(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        completion: &Completion,
    ) {
        let Some(adoption) = self.handoff.adoptions.get_mut(&owner) else {
            return;
        };
        if let Completion::Taken { blocks } = completion {
            for index in 0..blocks.len() {
                let position = at.saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
                adoption.taken.insert((class, position));
            }
        }
        adoption.takes = adoption.takes.saturating_sub(1);
        if adoption.takes == 0 {
            self.adopted_in_place(owner);
            self.perform();
        }
    }

    /// Every `Take` of `owner`'s adoption is answered: the positions it held are the import's to
    /// omit ([`Scheduler::adopted`]) and the request's to publish without a commit
    /// ([`Scheduler::in_place`]), and the import is taken again.
    fn adopted_in_place(&mut self, owner: OwnerId) {
        let Some(adoption) = self.handoff.adoptions.remove(&owner) else {
            return;
        };
        tracing::info!(
            request = adoption.import.request(),
            session = adoption.lender.0,
            lent = adoption.lender.1,
            named = adoption.named,
            taken = adoption.taken.len(),
            // The wall clock in milliseconds places the adoption between the lend and the
            // import on an epoch switch's timeline, as those lines do.
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a lent request's committed blocks are taken in place"
        );
        // A request that ended meanwhile detached its owner, which gave the taken blocks back;
        // its import fails ([`Scheduler::import`]).
        let id = RequestId(adoption.import.request());
        let current = self
            .requests
            .get(&id)
            .is_some_and(|entry| entry.owner.is_some_and(|(held, _)| held == owner));
        self.handoff.adoptions_done.insert(owner);
        if current {
            let held = self.handoff.adopted.entry(owner).or_default();
            for &(class, position) in &adoption.taken {
                held.entry(class).or_default().insert(position);
            }
            if !adoption.taken.is_empty() {
                self.handoff.in_place.insert(owner, adoption.taken);
            }
        }
        self.import(adoption.import);
    }
}
