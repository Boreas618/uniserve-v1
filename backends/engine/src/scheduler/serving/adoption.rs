//! A lent request's committed blocks taken in place: the continuation of a request lent by a
//! session of this scheduler's own Storage Server (an epoch update's predecessor, whose drain
//! lends every running request) holds the lent owner's committed blocks it can read as they lie,
//! and its import copies only the rest.
//!
//! Before the import, the scheduler asks the pool for the keys of the blocks the lent owner holds
//! shared (`Request::Keys`), and pins each run of consecutive positions of an appended class the
//! import would bring (`Request::Pin`). The pool pins a block only where this session's group
//! reads it in place, in the group's own region and representation (`BufferPool::usable`), so a
//! session of another layout pins none and imports every position. A pinned block is the
//! continuation owner's from then on: the predecessor's release, eviction or exit leaves it in
//! place. The import then names only the positions the pins did not hold, the tail block the lent
//! owner still writes, and each overwritten class's live value and checkpoint.
//!
//! A pinned block is cached under its key already: the commit the continuation's imported step
//! makes at its position publishes it as it lies, without a `Commit` (the pool takes no commit of
//! a block the owner holds by a pin), as a commit answered `Duplicate` does
//! ([`Scheduler::publish`]). The pins name the predecessor's keys, which another build roots
//! elsewhere: such a continuation publishes nothing it commits (`Arrival::no_write`), so no other
//! request of this scheduler maps KV its kernels did not compute.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hlse_core::serving::Import;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, OwnerId};

use super::super::Scheduler;

/// A continuation's in-place adoption while its pool answers are outstanding.
pub(in crate::scheduler) struct Adoption {
    /// The lent `(session, owner)` whose keys were asked.
    lender: (u32, u64),
    /// The import that waits for the adoption: it is taken again once every pin is answered.
    import: Import,
    /// The pins submitted and not answered yet.
    pins: usize,
    /// The positions the pins held, `(class, position)`, each with the key it was pinned under.
    pinned: BTreeMap<(u8, u32), Key>,
    /// The blocks the pins named.
    named: u64,
}

/// The adoptions of a scheduler, by the continuation's owner.
pub(in crate::scheduler) type Adoptions = HashMap<OwnerId, Adoption>;

impl Scheduler {
    /// Whether `lend` lies in the pool this scheduler's session uses: a lend of its own Storage
    /// Server, which names no endpoint or this scheduler's. A lend of another host's server lies
    /// in another pool, whose blocks no pin or holder of this one reads.
    pub(super) fn lent_here(&self, lend: &proto::request::Lend) -> bool {
        lend.endpoint
            .as_ref()
            .is_none_or(|endpoint| Some(endpoint) == self.config.storage.as_ref())
    }

    /// Starts the adoption of `import`'s lent blocks, whose request's owner is `owner`: asks the
    /// keys of the lent owner's shared blocks. The import is taken again once the adoption ends
    /// ([`Scheduler::keys_answered`], [`Scheduler::adoption_pinned`]).
    pub(super) fn adopt_in_place(
        &mut self,
        owner: OwnerId,
        lend: &proto::request::Lend,
        import: Import,
    ) {
        self.pair.submit(runtime::Request::Keys {
            session: lend.session,
            owner: OwnerId(lend.owner),
        });
        self.adoptions.insert(
            owner,
            Adoption {
                lender: (lend.session, lend.owner),
                import,
                pins: 0,
                pinned: BTreeMap::new(),
                named: 0,
            },
        );
    }

    /// Whether a `Keys` request for the lent `(session, owner)` belongs to an adoption.
    pub(super) fn keys_asked(&self, session: u32, owner: OwnerId) -> bool {
        self.adoptions
            .values()
            .any(|adoption| adoption.lender == (session, owner.0))
    }

    /// The pool answered the keys of the lent `(session, owner)`: pins each run of consecutive
    /// positions the import would bring of each appended class, within the import's positions.
    /// A refusal, or no key, adopts nothing, and the import names every position.
    pub(super) fn keys_answered(&mut self, session: u32, lent: OwnerId, completion: Completion) {
        let Some(owner) = self
            .adoptions
            .iter()
            .find(|(_, adoption)| adoption.lender == (session, lent.0))
            .map(|(owner, _)| *owner)
        else {
            return;
        };
        let blocks = match completion {
            Completion::Keys { blocks } => blocks,
            _ => Vec::new(),
        };
        let Some(adoption) = self.adoptions.get(&owner) else {
            return;
        };
        let (base, top) = adoption.import.positions();
        let request = adoption.import.request();
        let block = self.block_size.max(1);
        let first = u32::try_from(base / block).unwrap_or(u32::MAX);
        // Only whole blocks below `top` are committed: the block `top` ends in, when it ends
        // inside one, is the lent owner's private tail, which the import copies.
        let end = u32::try_from(top / block).unwrap_or(u32::MAX);

        // The runs of consecutive positions by class, each with its keys in position order.
        let mut runs: Vec<(u8, u32, Vec<Key>)> = Vec::new();
        let mut keyed: BTreeMap<u8, BTreeMap<u32, Key>> = BTreeMap::new();
        for (class, position, key) in blocks {
            let appended = self.contexts.contains(&class) && !self.overwritten.contains(&class);
            if appended && (first..end).contains(&position) {
                keyed.entry(class).or_default().insert(position, key);
            }
        }
        for (class, positions) in keyed {
            for (position, key) in positions {
                match runs.last_mut() {
                    Some((last, at, keys))
                        if *last == class
                            && u64::from(*at) + keys.len() as u64 == u64::from(position) =>
                    {
                        keys.push(key);
                    }
                    _ => runs.push((class, position, vec![key])),
                }
            }
        }

        let pins = runs.len();
        let named: u64 = runs.iter().map(|(_, _, keys)| keys.len() as u64).sum();
        for (class, at, keys) in runs {
            self.pair.submit(runtime::Request::Pin {
                owner,
                class,
                at,
                keys,
            });
        }
        // The request's batches wait for the pins' answers, as they wait for a map's: the
        // executor's tables hold the pinned pages once an answer is read.
        if let Some(entry) = self.cache.get_mut(&RequestId(request)) {
            entry.unanswered += u32::try_from(pins).unwrap_or(u32::MAX);
        }
        if let Some(adoption) = self.adoptions.get_mut(&owner) {
            adoption.pins = pins;
            adoption.named = named;
        }
        if pins == 0 {
            self.adopted_in_place(owner);
        }
    }

    /// Whether a pin of `owner` belongs to an adoption.
    pub(super) fn adoption_pinning(&self, owner: OwnerId) -> bool {
        self.adoptions
            .get(&owner)
            .is_some_and(|adoption| adoption.pins > 0)
    }

    /// The pool answered an adoption's pin of `owner`'s run of `keys` at `(class, at)`: the pool
    /// pins the keys up to the first it holds no copy of that the group reads in place, and these
    /// positions are the owner's. A refusal pins none.
    pub(super) fn adoption_pinned(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: &[Key],
        completion: &Completion,
    ) {
        let Some(adoption) = self.adoptions.get_mut(&owner) else {
            return;
        };
        if let Completion::Pinned { blocks, .. } = completion {
            let held = keys.iter().take(blocks.len());
            adoption.pinned.extend(
                (at..)
                    .zip(held)
                    .map(|(position, key)| ((class, position), *key)),
            );
        }
        adoption.pins = adoption.pins.saturating_sub(1);
        if adoption.pins == 0 {
            self.adopted_in_place(owner);
        }
    }

    /// Every pin of `owner`'s adoption is answered: the positions it held are the import's to
    /// omit ([`Scheduler::adopted`]) and the request's to publish without a commit
    /// ([`Scheduler::in_place`]), and the import is taken again.
    fn adopted_in_place(&mut self, owner: OwnerId) {
        let Some(adoption) = self.adoptions.remove(&owner) else {
            return;
        };
        tracing::info!(
            request = adoption.import.request(),
            session = adoption.lender.0,
            lent = adoption.lender.1,
            named = adoption.named,
            pinned = adoption.pinned.len(),
            // The wall clock in milliseconds places the adoption between the lend and the
            // import on an epoch switch's timeline, as those lines do.
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "a lent request's committed blocks are taken in place"
        );
        // A request that ended meanwhile detached its owner, which gave the pins back; its
        // import fails ([`Scheduler::import`]).
        let id = RequestId(adoption.import.request());
        let current = self
            .cache
            .get(&id)
            .is_some_and(|entry| entry.owner.is_some_and(|(held, _)| held == owner));
        if current {
            let mut held: BTreeMap<u8, BTreeSet<u32>> = BTreeMap::new();
            for &(class, position) in adoption.pinned.keys() {
                held.entry(class).or_default().insert(position);
            }
            self.adopted.insert(owner, held);
            if !adoption.pinned.is_empty() {
                self.in_place.insert(owner, adoption.pinned);
            }
        }
        self.import(adoption.import);
    }
}
