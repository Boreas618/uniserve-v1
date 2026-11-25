//! The device block table of one rank of a worker group, as its worker keeps it on the host.
//!
//! The buffer pool in the Storage Server is the authority for every block a request holds; the
//! device block table is a copy of what the buffer pool's owner tables say, and the kernels'
//! addresses come only from it. [`BlockTables`] is that copy on the host side: for every class,
//! by slot and position, the runs of the block in the memory the rank's process maps and whether
//! a batch may write it. The runner writes its changes into the pooled tables in device memory
//! and derives every address of a batch from it; a batch from the scheduler carries slots and
//! positions, never units.
//!
//! A value is the table of one rank and is owned by that rank's worker thread: every method
//! takes `&self` or `&mut self`, nothing is shared and nothing locks. The ranks of a group are
//! passed the same pairs and requests in the same order, so their tables differ only in which
//! run of a block each keeps.
//!
//! Every entry belongs to the owner whose request gave it. A slot holds the entries of the owner
//! attached to the group there and, in a group that reads a class another group writes, the
//! entries of that class's owner too; a request that takes entries away takes only its owner's.
//! A group whose ranks lie in several processes reads a product in each process's memory: where
//! its writer wrote it, from the writer's allocation, and elsewhere from the crossing that copied
//! it there (`Replicate`), so a rank holds an entry only once its process's memory holds the
//! block.
//!
//! ## What feeds the table
//!
//! Only two things change it, and both come from the scheduler through the worker's queue:
//!
//! - [`BlockTables::map`]: a request with its completion, and the slot the scheduler keeps the
//!   request's entries under in this group: the slot row of the request's owner on the group, or,
//!   for a group that reads a class it does not write (a decoder reading a media product), the
//!   slot of the request's own owner there. `(Attach, Attached)` attaches an owner to the group
//!   in the slot it states. `(Allocate, Allocated)`, `(Pin, Pinned)` and `(Import, Imported)` put
//!   runs at the positions the request named, an import's with no reset: its task wrote them.
//!   `(Replicate, Replicated)` puts, read-only, the runs the crossing made valid at the position
//!   it named, those the process maps; a rank whose process held the block already keeps its
//!   entry. A `Copy` that responds to a `Load`, `Clone`, `Store`, `Save` or `Restore` queues the
//!   copies the rank must run. The response of a `Finish` to a `Load` or a `Clone` (`Loaded`,
//!   `Duplicate`, `Cloned`) puts the destination runs at the positions the `Load` or the `Clone`
//!   named. Any other pair gives the table nothing.
//! - [`BlockTables::apply`]: a `Release`, `Detach`, `Commit`, `Lend`, `Replicate` or
//!   `Finish` on its way to the submission queue, before the worker stamps it. Every `Finish`
//!   passes through it, the worker's own that reports a copy run as well as the scheduler's
//!   give-up.
//!
//! ## The obligations of the control plane each method serves
//!
//! The numbers are those of the buffer pool design's queue pair section ("what the control
//! plane must do right").
//!
//! | Method | Obligation |
//! | --- | --- |
//! | [`BlockTables::map`] | 1: an entry exists only as a run a completion gave, at the position its request named. 4: an entry is writable only when it came from `Allocated`, from a `Clone` responded to with `Cloned` or from `Imported`; the destination of a load or a clone is no entry until the `Finish` of its copy is responded to, so only the copy writes it |
//! | [`BlockTables::apply`] | 2, the part before the stamp: the entries of a `Release`, a `Detach` or a `Lend` leave, the entry of a `Commit` or a `Replicate` becomes read-only, a given-up copy that no batch has started is dropped and its destinations are no longer awaited. The stamp itself, the sequence of the last batch launched, is the worker's |
//! | [`BlockTables::run`], [`BlockTables::runs`], [`BlockTables::units`], [`BlockTables::entries`] | 1: the only source of a kernel's addresses and of a media copy's |
//! | [`BlockTables::writable`] | 4: whether a batch may write a position |
//! | [`BlockTables::changes`], [`BlockTables::written`] | 1: what the runner writes into the device block table, each change until every runner wrote it, so a failed write leaves no change unwritten. A run is stated for reset only while its entry is in the table, so the units of a block that left are never touched. 4: and only while a batch may write it, so a block a `Commit` marked before the next batch is never reset; each change states whether a batch may write the entry, which the device block table keeps beside the entry's unit for the kernels that compute write positions on the device |
//! | [`BlockTables::queued_copies`], [`BlockTables::start_copy`] | 2 and 4: a copy is started once, by the batch that takes it, and only that copy writes its destination; a copy given up before a batch takes it never runs |
//!
//! Obligation 3, advancing `completed`, concerns batches and is not the table's.
//!
//! ## Runs and regions
//!
//! A run is `(region, first unit, count)`, the region by the number the buffer pool's response to
//! `Open` gave it. A block of a KV class, an encoder output or a trajectory has one run; a media
//! product has one run per backing rank, each in that rank's product buffer. The table is told
//! the regions its rank maps (its own memory: the KV units, the slot rows, its parts of the host
//! regions, its product buffer) and the product buffers of the other ranks of its process, which
//! its device reaches by peer access ([`BlockTables::with_peers`]). It keeps, of each block,
//! every run that lies in one of them: [`BlockTables::run`] is the one in the rank's own memory,
//! which the device block table and the kernels address, and [`BlockTables::runs`] every one, so
//! the rank that runs a call reaches the runs of the backing ranks of its process that do not,
//! and a decode reaches the run its successor reads. A block with no run there gives this rank no
//! entry. A copy is the rank's to run when its own memory holds both the run read and the run
//! written: an encoder output in another rank's product buffer is stored to the host by that rank
//! alone, onto that rank's part of the host block.
//!
//! What a copy moves is counted from every run its completion states, whichever rank maps them,
//! in the unit sizes the table is given for the session's regions: the same figure on every rank
//! of the group, so the group's workers agree on which queued copies start with a batch.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::RangeInclusive;

use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId, Run};

use crate::error::{Error, Result};

/// One position whose entry changed since the changes were last taken: what the rank's device
/// block table must hold there now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    /// The slot whose table changed.
    pub slot: u32,
    /// The class of the table.
    pub class: u8,
    /// The position in the slot's table of the class.
    pub position: u32,
    /// The run the entry names in the rank's own memory; `None` when the position holds no
    /// entry, or one whose block lies in other ranks' memory alone, so the device block table
    /// addresses nothing there.
    pub run: Option<Run>,
    /// Whether the run's units were given by `Allocated` since the changes were last taken:
    /// the runner resets their per-unit state before a batch addresses them. Never set for a
    /// position without an entry, for a block that holds content, nor for an entry a batch may
    /// not write, since a reset writes the units.
    pub reset: bool,
    /// Whether a batch may write this entry (`Allocated`, `Cloned`, or `Imported` and not yet
    /// `Commit`ted or `Replicate`d). False when `run` is `None`.
    pub writable: bool,
}

/// The copies the rank runs for one request: a `Load`, `Clone`, `Store`, `Save` or `Restore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCopy {
    /// The request that started the copies, which their `Finish` names.
    pub request: RequestId,
    /// Each copy, from a run to a run, in the order the completion stated them. Empty when
    /// every copy of the request lies in other ranks' memory; the request still counts as run
    /// by this rank once it is started.
    pub runs: Vec<(Run, Run)>,
    /// The encoding the runs read were written in and the encoding of the class they write,
    /// when they differ (`storage::runtime::Completion::Copy`): the copies then lay the bytes
    /// out through the copy manifest of the two, which a copy of bytes as they are does not.
    pub encodings: Option<([u8; 32], [u8; 32])>,
}

/// The device block table of one rank of a worker group on the host: see the module
/// documentation.
pub struct BlockTables {
    group: GroupId,
    /// The regions whose memory the rank maps.
    regions: Vec<u8>,
    /// The product buffers of the process's other ranks, which the rank's device reaches by
    /// peer access.
    peers: Vec<u8>,
    /// By host region number, the bit of the rank's host part in a copy's statement of the parts
    /// it writes (`storage::runtime::Completion::Copy::parts`): its place among the host parts its
    /// group copies the region's class with, in the order of their hosts' names and part indices,
    /// `None` where they do not include it. A region not
    /// named is one whose group states no host part, whose every rank writes its own.
    parts: HashMap<u8, Option<u32>>,
    /// By region number, the bytes of a unit summed over the ranks that hold a part of it, for
    /// every region a copy of the group may name.
    unit_bytes: HashMap<u8, u64>,
    /// The slot under which each owner's entries are kept, and whether the owner is attached to
    /// the group there; an owner of another group, whose class this group reads, is not.
    slots: HashMap<OwnerId, (u32, bool)>,
    /// By slot, class and position: the runs of the block the process maps, in the order the
    /// completion stated them, at most one in the rank's own memory; whether a batch may write
    /// it; and the owner whose request gave it. Every owner named here is in `slots` under that
    /// slot.
    entries: BTreeMap<(u32, u8, u32), Kept>,
    /// The positions that changed since the tables were last written, each with whether its
    /// entry's units were given by `Allocated` since then. The latest change of a position
    /// replaces the earlier ones.
    changed: BTreeMap<(u32, u8, u32), bool>,
    /// Dense per-`(slot, class)` index of this rank's own run `(unit, units)` by logical block
    /// position (`(0, 0)` where absent), maintained in lockstep with `entries` for O(1) page-table
    /// expansion without scanning the `BTreeMap`.
    dense_runs: HashMap<(u32, u8), Vec<(u32, u32)>>,
    /// Per-run writability transitions `(run, writable)` observed since the tables were last
    /// written ([`Self::written`]): `true` when a private block is mapped writable (`Allocated`,
    /// `Cloned`, `Imported`), `false` when a block is published shared (`Commit`, `Replicate`,
    /// `Pinned`, `Loaded`). Used by the cache planes to enforce V1 read-only VMM protection.
    protections: Vec<(Run, bool)>,
    /// The copies no batch has started, oldest first, each with the bytes it moves summed over
    /// the group's ranks.
    queued: VecDeque<(BlockCopy, u64)>,
    /// By the request that started the copies of a `Load` or a `Clone`: its owner, whether the
    /// `Finish` that reports the copies run was applied, and the entries (class, position,
    /// run, writable) the owner gets when that `Finish` is responded to, one per destination in
    /// the rank's memory. A loaded entry is read-only, also when its block stays private
    /// because the key kept another block; a cloned one is writable. One `Finish` ends a copy,
    /// so a give-up applied after the copy's own is discarded and the entries stay awaited.
    destinations: HashMap<RequestId, (OwnerId, bool, Vec<Entry>)>,
}

/// An entry of one slot's tables as a completion gives it: the class, the position, the runs the
/// process maps, and whether a batch may write it.
type Entry = (u8, u32, Vec<Run>, bool);

/// An entry as the table keeps it: the runs, whether a batch may write it, and its owner.
type Kept = (Vec<Run>, bool, OwnerId);

/// The encoding a copy reads and the encoding of the class it writes.
type Encodings = ([u8; 32], [u8; 32]);

/// The position `index` places after `at`.
fn position(at: u32, index: usize) -> Result<u32> {
    u32::try_from(index)
        .ok()
        .and_then(|index| at.checked_add(index))
        .ok_or_else(|| {
            Error::Invalid(format!(
                "a completion states {index} runs after position {at}, past the last position"
            ))
        })
}

/// Whether `run` is a run of units: it has some, and its last is on the unit axis.
fn check_run((region, first, count): Run) -> Result<()> {
    if count == 0 || first.checked_add(count).is_none() {
        return Err(Error::Invalid(format!(
            "a completion states the run of {count} units from unit {first} of region {region}, \
             which is no run of units"
        )));
    }

    Ok(())
}

/// Whether `slot`, under which a completion is mapped, is the slot the completion states.
fn check_stated(slot: u32, stated: u32) -> Result<()> {
    if slot != stated || slot == 0 {
        return Err(Error::Invalid(format!(
            "a completion that states slot {stated} is mapped under slot {slot}"
        )));
    }

    Ok(())
}

impl BlockTables {
    /// The empty table of a rank of `group` that maps the memory of `regions`, by the numbers
    /// the response to `Open` gave them: the group's slot rows, the device and host regions of
    /// the group's classes that the rank addresses, and its own product buffer.
    ///
    /// `unit_bytes` states, by the same numbers, the bytes of a unit of every region a copy of
    /// the group may name, mapped by this rank or not, summed over the ranks that hold a part of
    /// it (`storage::runtime::Region::unit_bytes`). Every rank of the group is given the same,
    /// so each counts what a copy moves alike.
    pub fn new(group: GroupId, regions: &[u8], unit_bytes: &[(u8, u64)]) -> Self {
        Self {
            group,
            regions: regions.to_vec(),
            peers: Vec::new(),
            parts: HashMap::new(),
            unit_bytes: unit_bytes.iter().copied().collect(),
            slots: HashMap::new(),
            entries: BTreeMap::new(),
            changed: BTreeMap::new(),
            dense_runs: HashMap::new(),
            protections: Vec::new(),
            queued: VecDeque::new(),
            destinations: HashMap::new(),
        }
    }

    /// The table of a rank whose process holds other ranks too, `peers` their product buffers by
    /// the numbers the response to `Open` gave them: the rank's device reaches them by peer access
    /// (`crate::memory::buffers::BufferMemory::connect`), so the table keeps the runs a block has
    /// there beside the one in the rank's own memory. Called before the table is fed.
    pub(crate) fn with_peers(mut self, peers: &[u8]) -> Self {
        self.peers = peers
            .iter()
            .copied()
            .filter(|region| !self.regions.contains(region))
            .collect();
        self
    }

    /// The table of a rank whose group states the host parts it copies with: `parts` states, per
    /// host region by the number the response to `Open` gave it, the place of the rank's own host
    /// part among the group's host parts of the class the region holds copies of
    /// (`storage::runtime::Group::parts`), `None` where they do not include it. A copy to the
    /// host is the rank's to run only where its response names the rank's part among those it
    /// writes. Called before the table is fed.
    pub(crate) fn with_parts(mut self, parts: &[(u8, Option<u32>)]) -> Self {
        self.parts = parts.iter().copied().collect();
        self
    }

    /// The worker group whose rank the table belongs to.
    pub(crate) fn group(&self) -> GroupId {
        self.group
    }

    /// The slot under which the entries of `owner` are kept: the one its `Attached` stated, or for an owner of another group the one its first completion here
    /// was mapped under. `None` for an owner the table does not hold.
    pub(crate) fn slot(&self, owner: OwnerId) -> Option<u32> {
        self.slots.get(&owner).map(|(slot, _)| *slot)
    }

    /// The run of the block that `slot` holds at `position` of `class` in the rank's own
    /// memory; `None` where the slot holds no entry, or one whose block lies in other ranks'
    /// memory alone.
    pub(crate) fn run(&self, slot: u32, class: u8, position: u32) -> Option<Run> {
        self.runs(slot, class, position)
            .iter()
            .copied()
            .find(|run| self.regions.contains(&run.0))
    }

    /// Every run of the block that `slot` holds at `position` of `class` in the memory the
    /// process maps, the rank's own and its other ranks' product buffers, in the order the
    /// completion stated them; empty where the slot holds no entry.
    pub(crate) fn runs(&self, slot: u32, class: u8, position: u32) -> &[Run] {
        self.entries
            .get(&(slot, class, position))
            .map_or(&[], |(runs, ..)| runs.as_slice())
    }

    /// Whether a batch may write the block that `slot` holds at `position` of `class`: the
    /// entry came from `Allocated`, from `Cloned` or from `Imported`, and
    /// no `Commit` or `Replicate` has named it. A position without an entry is not writable.
    pub fn writable(&self, slot: u32, class: u8, position: u32) -> bool {
        self.entries
            .get(&(slot, class, position))
            .is_some_and(|(_, writable, _)| *writable)
    }

    /// The rank's own run at `position` of `class` in `slot`, together with whether a batch may
    /// write it, in a single table lookup.
    pub fn run_and_writable(&self, slot: u32, class: u8, position: u32) -> Option<(Run, bool)> {
        let (runs, writable, _) = self.entries.get(&(slot, class, position))?;
        let own = runs
            .iter()
            .copied()
            .find(|run| self.regions.contains(&run.0))?;
        Some((own, *writable))
    }

    /// Dense slice of `(first_unit, unit_count)` indexed by logical block position for `slot` and
    /// `class` in this rank's own memory (`(0, 0)` at vacant positions).
    pub fn dense_runs(&self, slot: u32, class: u8) -> &[(u32, u32)] {
        self.dense_runs
            .get(&(slot, class))
            .map_or(&[], Vec::as_slice)
    }

    /// The entries of `slot` in `class` whose block has a run in the rank's own memory, in
    /// position order: each position with that run.
    pub fn entries(&self, slot: u32, class: u8) -> impl Iterator<Item = (u32, Run)> + '_ {
        self.entries
            .range((slot, class, 0)..=(slot, class, u32::MAX))
            .filter_map(|(&(_, _, position), (runs, ..))| {
                let own = runs.iter().find(|run| self.regions.contains(&run.0));
                own.map(|run| (position, *run))
            })
    }

    /// The changes since the tables were last written ([`Self::written`]), in slot, class and
    /// position order, one per position that changed: the state the position has now, whatever
    /// it passed through. They stay stated until [`Self::written`], so a write that failed is
    /// stated again, whole, to the next one.
    ///
    /// A change asks for a reset only of an entry that `Allocated` gave since the tables were
    /// last written and that a batch may still write: a reset writes the units, and a `Commit`
    /// passed between the `Allocated` and the next batch made the block read-only (obligation
    /// 4). Stating a change again is harmless: it states the position's whole entry, and no batch
    /// runs between a failed write and the next one, so a repeated reset clears units no batch
    /// wrote.
    pub(crate) fn changes(&self) -> Vec<Change> {
        self.changed
            .iter()
            .map(|(&(slot, class, position), &allocated)| {
                let run = self.run(slot, class, position);
                let writable = self
                    .entries
                    .get(&(slot, class, position))
                    .is_some_and(|(_, writable, _)| *writable);

                Change {
                    slot,
                    class,
                    position,
                    run,
                    reset: allocated && run.is_some() && writable,
                    writable: run.is_some() && writable,
                }
            })
            .collect()
    }

    /// Every per-run writability transition `(run, writable)` recorded since the tables were last
    /// written ([`Self::written`]), in order (`true` for private writable allocations, `false`
    /// for shared read-only commits or pins), for V1 device VMM protection enforcement. A
    /// transition applied again leaves the protection it set.
    pub(crate) fn protections(&self) -> &[(Run, bool)] {
        &self.protections
    }

    /// Every runner of the rank wrote [`Self::changes`] and applied [`Self::protections`]: they
    /// are not stated again. Called only once every write succeeded; a rank whose write failed
    /// keeps them stated, and the batch that would have read the tables fails instead.
    pub(crate) fn written(&mut self) {
        self.changed.clear();
        self.protections.clear();
    }

    /// The copies no batch has started, oldest first, each with the bytes it moves summed over
    /// the group's ranks: every key at the larger of what it reads and what it writes, counted
    /// from the runs its completion states, also those in other ranks' memory. The figure is the
    /// same on every rank of the group.
    pub(crate) fn queued_copies(&self) -> impl Iterator<Item = (&BlockCopy, u64)> + '_ {
        self.queued.iter().map(|(copy, bytes)| (copy, *bytes))
    }

    /// Takes the oldest copy that no batch has started, for the batch about to launch: the
    /// copy is started and is not offered again. `None` when nothing is queued.
    pub(crate) fn start_copy(&mut self) -> Option<BlockCopy> {
        self.queued.pop_front().map(|(copy, _)| copy)
    }

    /// Takes the completion of `request`, whose number is `id`, and changes the table by what
    /// it gives: an owner's slot, runs at the positions the request named, or copies to run.
    /// `slot` is the slot under which the scheduler keeps the request's entries in this group
    /// (module documentation): the slot an `Attached` states, and for any
    /// other pair the slot of the owner the request names on this group, or of the request's own
    /// owner here when this group reads a class it does not write.
    ///
    /// A pair that gives the table nothing (`Done`, `Refused`, `Full`, `Committed`, `Evicted`
    /// and the like, a `Load` or a `Store` responded at once, the response of a `Finish` whose
    /// copies fill no position here) changes nothing. The response of a `Finish` for a copy that
    /// was given up or whose owner left since is such a pair. A `Copy` of a `Load` or a `Clone`
    /// whose owner left the group before it arrived queues the copies, which must run and end,
    /// and fills nothing: the owner is not held again. The caller hands a pair only
    /// before any `Release`, `Detach`, `Commit`, `Lend` or `Replicate` that names its
    /// entries is applied, and hands a group that reads a product in a process its writer did
    /// not write it in the product's runs there only by the `Replicated` that made them valid.
    ///
    /// # Errors
    ///
    /// Nothing changes when the pair is refused: a completion that carries a slot, runs or
    /// copies and does not respond to a request of its kind; a group that is not the table's; slot
    /// 0, which addresses nothing, or a slot other than the one the completion states or the
    /// owner's entries are kept under; an owner attached twice; a slot another owner attached
    /// to the group holds; a position that holds an entry already, other than the entry a
    /// `Replicated` names again; runs that do not divide into the request's blocks, a `Pinned`
    /// of more blocks than keys or of a block with no run, a `Replicated` of no run, or a block
    /// with two runs in the rank's regions; a load or a clone whose destination the rank maps and
    /// whose source it does not; a copy that names a region whose unit size the table was not
    /// given.
    pub(crate) fn map(
        &mut self,
        slot: u32,
        id: RequestId,
        request: Option<&Request>,
        completion: &Completion,
    ) -> Result<()> {
        let Some(request) = request else {
            return Err(Error::Invalid(format!(
                "request {}: the tables apply no {completion:?} that responds to no request",
                id.0
            )));
        };
        match (request, completion) {
            (Request::Attach { owner, group }, Completion::Attached { slot: stated }) => {
                self.check_group(*group)?;
                check_stated(slot, *stated)?;
                self.check_attach(*owner, slot)?;

                self.slots.insert(*owner, (slot, true));
                Ok(())
            }

            (
                Request::Allocate {
                    owner,
                    class,
                    at,
                    count,
                    ..
                },
                Completion::Allocated { runs, .. },
            ) => {
                // The runs are block-major: every block states one run per region of its
                // class, so the blocks divide the runs evenly.
                let blocks = *count as usize;
                if blocks == 0 || runs.is_empty() || !runs.len().is_multiple_of(blocks) {
                    return Err(Error::Invalid(format!(
                        "`Allocated` states {} runs for {count} blocks",
                        runs.len()
                    )));
                }

                let mut entries = Vec::new();
                for (index, block) in runs.chunks(runs.len() / blocks).enumerate() {
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, true));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, true);
                Ok(())
            }

            (
                Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, .. },
            ) => {
                // The leading keys that were pinned, a block each with every run it holds, which
                // the rank keeps as it keeps an allocated block's.
                if blocks.len() > keys.len() {
                    return Err(Error::Invalid(format!(
                        "`Pinned` states {} blocks for {} keys",
                        blocks.len(),
                        keys.len()
                    )));
                }

                let mut entries = Vec::new();
                for (index, block) in blocks.iter().enumerate() {
                    if block.is_empty() {
                        return Err(Error::Invalid(format!(
                            "`Pinned` states block {index} with no run"
                        )));
                    }
                    let reached = self.reached(block)?;
                    if !reached.is_empty() {
                        entries.push((*class, position(*at, index)?, reached, false));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                self.put(*owner, slot, entries, false);
                Ok(())
            }

            (Request::Import { owner, tables, .. }, Completion::Imported { runs, .. }) => {
                // A run per block, in the order of the import's tables and their positions.
                let positions: Vec<(u8, u32)> = tables
                    .iter()
                    .flat_map(|&(class, at, count)| {
                        (0..count).map(move |index| (class, at.saturating_add(index)))
                    })
                    .collect();
                if positions.len() != runs.len() {
                    return Err(Error::Invalid(format!(
                        "`Imported` states {} runs for {} blocks",
                        runs.len(),
                        positions.len()
                    )));
                }

                let mut entries = Vec::new();
                for ((class, position), run) in positions.into_iter().zip(runs) {
                    let reached = self.reached(std::slice::from_ref(run))?;
                    if !reached.is_empty() {
                        entries.push((class, position, reached, true));
                    }
                }

                self.check_held(*owner, slot)?;
                self.check_vacant(slot, &entries)?;
                // The import's task wrote the blocks' content: nothing is reset.
                self.put(*owner, slot, entries, false);
                Ok(())
            }

            (
                Request::Load {
                    owner, class, at, ..
                },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                    ..
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                Some((*owner, slot, *class, *at, false)),
            ),

            (
                Request::Clone {
                    owner, class, at, ..
                },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                    ..
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                Some((*owner, slot, *class, *at, true)),
            ),

            (
                Request::Store { .. } | Request::Save { .. } | Request::Restore { .. },
                Completion::Copy {
                    group,
                    keys,
                    from,
                    to,
                    encodings,
                    parts,
                    ..
                },
            ) => self.queue(
                id,
                (*group, keys.len()),
                (from, to, *encodings, parts),
                None,
            ),

            (
                Request::Replicate {
                    owner,
                    class,
                    at,
                    group,
                    ..
                },
                Completion::Replicated { runs, .. },
            ) => {
                self.check_group(*group)?;
                if runs.is_empty() {
                    return Err(Error::Invalid(format!(
                        "`Replicated` states no run for position {at} of class {class}"
                    )));
                }
                let reached = self.reached(runs)?;
                self.check_held(*owner, slot)?;

                // A block its allocation already gave this process stays the entry it is: the
                // crossing wrote other memory.
                if let Some((held, _, holder)) = self.entries.get(&(slot, *class, *at))
                    && holder == owner
                    && *held == reached
                {
                    return Ok(());
                }
                let entries = if reached.is_empty() {
                    Vec::new()
                } else {
                    vec![(*class, *at, reached, false)]
                };
                self.check_vacant(slot, &entries)?;

                // The crossing wrote the block's content into the run here: nothing is reset,
                // and no batch writes a copy another memory's readers hold too.
                self.put(*owner, slot, entries, false);
                Ok(())
            }

            (
                Request::Finish { copy, ok: true, .. },
                Completion::Loaded | Completion::Duplicate | Completion::Cloned,
            ) => self.fill(slot, *copy),

            (
                _,
                Completion::Attached { .. }
                | Completion::Allocated { .. }
                | Completion::Pinned { .. }
                | Completion::Imported { .. }
                | Completion::Copy { .. }
                | Completion::Cloned
                | Completion::Replicated { .. },
            ) => Err(Error::Invalid(format!(
                "{completion:?} does not respond {request:?}"
            ))),

            _ => Ok(()),
        }
    }

    /// Applies a request that the worker stamps, before it is stamped and submitted:
    ///
    /// - `Release`: the owner's entries at the positions it names leave;
    /// - `Detach`, `Lend`: the owner leaves with every entry of it, and the destinations of
    ///   a copy that was to fill a position of it are no longer awaited. The entries other
    ///   owners keep in the same slot stay. Its
    ///   copies that no batch has started stay queued until their `Finish`: the buffer pool
    ///   holds what a copy reads and writes until then;
    /// - `Commit`, `Replicate`: the entry it names becomes read-only, and stays so whatever the
    ///   response: a crossing reads the block once no batch in flight writes it, and none launched
    ///   after the stamp does. An entry that was writable is a change, which clears its writable
    ///   bit in the device block table before the next batch;
    /// - `Finish` that reports a copy run: the copy is offered to no further batch, which it
    ///   already is once started;
    /// - `Finish` that gives a copy up: a copy that no batch has started is dropped and never
    ///   runs, and the destinations of a load or a clone are no longer awaited, unless the
    ///   copy's own `Finish` was applied before, which ends it.
    ///
    /// A request that names an owner, a position or a copy the table does not hold changes
    /// nothing: every group that reads a class is passed the request, whether or not its
    /// table holds the entries.
    ///
    /// # Errors
    ///
    /// Nothing changes when the request is refused: a request a worker does not stamp, or
    /// a `Finish` that reports as run a copy no batch has started.
    pub(crate) fn apply(&mut self, request: &Request) -> Result<()> {
        match request {
            Request::Release {
                owner,
                class,
                at,
                count,
                ..
            } => {
                if let (Some(slot), Some(further)) = (self.slot(*owner), count.checked_sub(1)) {
                    let last = at.saturating_add(further);
                    self.remove(*owner, (slot, *class, *at)..=(slot, *class, last));
                }
                Ok(())
            }

            Request::Detach { owner, .. } | Request::Lend { owner, .. } => {
                if let Some((slot, _)) = self.slots.remove(owner) {
                    self.remove(*owner, (slot, 0, 0)..=(slot, u8::MAX, u32::MAX));
                }
                self.destinations.retain(|_, (holder, ..)| holder != owner);
                Ok(())
            }

            // A crossing reads the block in the memory its writer wrote it in, so no later batch
            // writes it, as no later batch writes a block a commit shares.
            Request::Commit {
                owner, class, at, ..
            }
            | Request::Replicate {
                owner, class, at, ..
            } => {
                let key = self.slot(*owner).map(|slot| (slot, *class, *at));
                let mut protected = None;
                let mut turned = false;
                let entry = key.and_then(|key| self.entries.get_mut(&key));
                if let Some((runs, writable, holder)) = entry
                    && holder == owner
                {
                    if *writable {
                        turned = true;
                        protected = runs
                            .iter()
                            .copied()
                            .find(|run| self.regions.contains(&run.0));
                    }
                    *writable = false;
                }
                if let Some(run) = protected {
                    self.protections.push((run, false));
                }
                // The entry's writable bit in the device block table clears with the next write
                // of the tables: the position is a change, its unit unchanged. An allocation not
                // yet written stays marked as one, and is reset by no change: it is read-only.
                if let Some(key) = key.filter(|_| turned) {
                    self.changed.entry(key).or_insert(false);
                }
                Ok(())
            }

            Request::Finish { copy, ok: true, .. } => {
                if self
                    .queued
                    .iter()
                    .any(|(queued, _)| queued.request == *copy)
                {
                    return Err(Error::Invalid(format!(
                        "a `Finish` reports copy {} as run, and no batch has started it",
                        copy.0
                    )));
                }

                if let Some((_, ended, _)) = self.destinations.get_mut(copy) {
                    *ended = true;
                }
                Ok(())
            }

            Request::Finish {
                copy, ok: false, ..
            } => {
                self.queued.retain(|(queued, _)| queued.request != *copy);

                let open = self
                    .destinations
                    .get(copy)
                    .is_some_and(|(_, ended, _)| !ended);
                if open {
                    self.destinations.remove(copy);
                }
                Ok(())
            }

            other => Err(Error::Invalid(format!(
                "{other:?} is not a request a worker stamps"
            ))),
        }
    }

    /// Whether the rank's own memory holds `run`.
    ///
    /// # Errors
    ///
    /// As [`check_run`].
    fn own(&self, run: Run) -> Result<bool> {
        check_run(run)?;
        Ok(self.regions.contains(&run.0))
    }

    /// Whether a copy into host region `region` that writes the host parts `parts` (a bit per
    /// host part of the group, `storage::runtime::Completion::Copy::parts`) writes the rank's
    /// own: always where the group states no host part of the region's class.
    fn writes_part(&self, region: u8, parts: u64) -> bool {
        match self.parts.get(&region) {
            None => true,
            Some(None) => false,
            Some(Some(bit)) => parts & 1u64.checked_shl(*bit).unwrap_or(0) != 0,
        }
    }

    /// Whether the process maps `region`: the rank's own memory, or another rank's product
    /// buffer that the rank's device reaches.
    fn reaches(&self, region: u8) -> bool {
        self.regions.contains(&region) || self.peers.contains(&region)
    }

    /// The bytes of `run`, summed over the ranks that hold a part of its units.
    ///
    /// # Errors
    ///
    /// A region the table was given no unit size of.
    fn bytes(&self, run: Run) -> Result<u64> {
        let (region, _, count) = run;

        match self.unit_bytes.get(&region) {
            Some(unit) => Ok(unit.saturating_mul(u64::from(count))),
            None => Err(Error::Invalid(format!(
                "`Copy` names region {region}, whose unit size the block table was not given"
            ))),
        }
    }

    /// Of the runs of one block, those the process maps, in their order; empty for a block that
    /// lies in memory the process does not map.
    ///
    /// # Errors
    ///
    /// A run that is no run of units ([`check_run`]), or a block with two runs in the rank's own
    /// memory.
    fn reached(&self, block: &[Run]) -> Result<Vec<Run>> {
        let mut kept = Vec::new();
        let mut own = false;
        for &run in block {
            if self.own(run)? {
                if own {
                    return Err(Error::Invalid(format!(
                        "a block has two runs in the rank's regions, the second in region {}",
                        run.0
                    )));
                }
                own = true;
            }
            if self.reaches(run.0) {
                kept.push(run);
            }
        }

        Ok(kept)
    }

    fn check_group(&self, group: GroupId) -> Result<()> {
        if group != self.group {
            return Err(Error::Invalid(format!(
                "the block table of group {} is passed a completion for group {}",
                self.group.0, group.0
            )));
        }

        Ok(())
    }

    /// Whether the entries `owner` is given may be kept under `slot`: a slot that addresses
    /// something, and the one the owner's entries are kept under already, if any.
    fn check_held(&self, owner: OwnerId, slot: u32) -> Result<()> {
        if slot == 0 {
            return Err(Error::Invalid(format!(
                "the entries of owner {} are mapped under slot 0, which addresses nothing",
                owner.0
            )));
        }

        match self.slot(owner) {
            Some(held) if held != slot => Err(Error::Invalid(format!(
                "the entries of owner {} are mapped under slot {slot} and kept under slot {held}",
                owner.0
            ))),
            _ => Ok(()),
        }
    }

    /// Whether `owner` can attach to the group in `slot`: it is not attached already, its
    /// entries are not kept under another slot, and no other owner attached to the group holds
    /// the slot. Owners of other groups whose classes this group reads share the slot.
    fn check_attach(&self, owner: OwnerId, slot: u32) -> Result<()> {
        self.check_held(owner, slot)?;
        if self
            .slots
            .get(&owner)
            .is_some_and(|(_, attached)| *attached)
        {
            return Err(Error::Invalid(format!(
                "owner {} is attached to group {} twice",
                owner.0, self.group.0
            )));
        }

        let holder = self
            .slots
            .iter()
            .find(|(held, (at, attached))| *attached && *at == slot && **held != owner);
        if let Some((holder, _)) = holder {
            return Err(Error::Invalid(format!(
                "owner {} is given slot {slot}, which owner {} holds",
                owner.0, holder.0
            )));
        }

        Ok(())
    }

    /// Whether every position of `entries` is without an entry in `slot`.
    fn check_vacant(&self, slot: u32, entries: &[Entry]) -> Result<()> {
        let occupied = entries
            .iter()
            .find(|(class, position, ..)| self.entries.contains_key(&(slot, *class, *position)));

        match occupied {
            Some((class, position, ..)) => Err(Error::Invalid(format!(
                "a completion gives a run for position {position} of class {class} in slot \
                 {slot}, which holds an entry"
            ))),
            None => Ok(()),
        }
    }

    /// Puts `entries` of `owner` into `slot`'s tables and records the change of each, keeping
    /// the owner's entries under `slot` from here on; `allocated` states that their units were
    /// given by `Allocated`.
    fn put(&mut self, owner: OwnerId, slot: u32, entries: Vec<Entry>, allocated: bool) {
        self.slots.entry(owner).or_insert((slot, false));

        for (class, position, runs, writable) in entries {
            let own_run = runs
                .iter()
                .copied()
                .find(|run| self.regions.contains(&run.0));
            let own = own_run.map_or((0, 0), |(_, unit, count)| (unit, count));
            if let Some(run) = own_run {
                self.protections.push((run, writable));
            }
            self.entries
                .insert((slot, class, position), (runs, writable, owner));
            self.changed.insert((slot, class, position), allocated);

            // Only sequential paged block positions live in `dense_runs`; recurrent-state
            // working blocks start at `LIVE` (`1 << 30`) and would otherwise resize a
            // contiguous Vec to 8 GiB per request slot.
            if position < crate::batch::cache::LIVE {
                let table = self.dense_runs.entry((slot, class)).or_default();
                let pos = position as usize;
                if pos >= table.len() {
                    if own != (0, 0) {
                        table.resize(pos + 1, (0, 0));
                        table[pos] = own;
                    }
                } else {
                    table[pos] = own;
                }
            }
        }
    }

    /// Removes the entries of `owner` in `range` and records the change of each.
    fn remove(&mut self, owner: OwnerId, range: RangeInclusive<(u32, u8, u32)>) {
        let left: Vec<_> = self
            .entries
            .range(range)
            .filter(|(_, (.., holder))| *holder == owner)
            .map(|(key, _)| *key)
            .collect();

        for key in left {
            self.entries.remove(&key);
            self.changed.insert(key, false);
            if key.2 < crate::batch::cache::LIVE
                && let Some(table) = self.dense_runs.get_mut(&(key.0, key.1))
            {
                let pos = key.2 as usize;
                if pos < table.len() {
                    table[pos] = (0, 0);
                }
            }
        }
    }

    /// Queues the copies of request `id`, which its completion states for `keys` keys of
    /// `group`: for each key, from the run of `from` to the run of `to`, in `encodings` when the
    /// source's is not the destination's, writing the host parts `parts` names for a copy to the
    /// host (none named for any other), with the bytes they move over the group.
    /// `destination` is the owner, the slot its entries are kept under, the class, the first
    /// position and whether the request is a clone, for a request whose copies fill positions.
    ///
    /// The copy of an owner the table no longer holds, whose `Detach` or `Lend` was applied
    /// before its `Copy` arrived, is queued all the same, since it must run and end with its
    /// `Finish`, and fills nothing: the owner gets no slot and no destination is awaited.
    fn queue(
        &mut self,
        id: RequestId,
        (group, keys): (GroupId, usize),
        (from, to, encodings, parts): (&[Run], &[Run], Option<Encodings>, &[u64]),
        destination: Option<(OwnerId, u32, u8, u32, bool)>,
    ) -> Result<()> {
        self.check_group(group)?;
        if from.len() != keys || to.len() != keys || !(parts.is_empty() || parts.len() == keys) {
            return Err(Error::Invalid(format!(
                "`Copy` states {} sources, {} destinations and the host parts of {} for {keys} \
                 keys",
                from.len(),
                to.len(),
                parts.len()
            )));
        }

        // A copy's group is its owner's, so an owner this table does not hold has left the
        // group: the slot the scheduler names for it is no longer the owner's to fill.
        let destination = destination.filter(|(owner, ..)| self.slots.contains_key(owner));
        if let Some((owner, slot, ..)) = destination {
            self.check_held(owner, slot)?;
        }

        let mut runs = Vec::new();
        let mut entries = Vec::new();
        // The bytes the copy moves over the group: each key at the larger of what it reads and
        // what it writes, whichever ranks hold the runs.
        let mut bytes: u64 = 0;
        for (index, (&source, &target)) in from.iter().zip(to).enumerate() {
            let (reads, writes) = (self.own(source)?, self.own(target)?);
            bytes = bytes.saturating_add(self.bytes(source)?.max(self.bytes(target)?));

            // A position whose block lies in the rank's memory gets an entry, so the rank must
            // be able to fill it.
            if writes && !reads && destination.is_some() {
                return Err(Error::Invalid(format!(
                    "`Copy` fills region {}, which the rank maps, from region {}, which it \
                     does not",
                    target.0, source.0
                )));
            }
            // A copy to the host writes only the host parts its response names: a rank whose part
            // holds the key's host copy already leaves it as it is.
            let named = parts
                .get(index)
                .is_none_or(|parts| self.writes_part(target.0, *parts));
            if reads && writes && named {
                runs.push((source, target));
            }

            // A destination the process maps becomes an entry: in the rank's own memory the
            // rank fills it, in another rank's product buffer that rank does. Only a clone's
            // block is its owner's to write; a loaded one is read-only whatever responds to the
            // `Finish`.
            if let Some((_, _, class, at, cloned)) = destination
                && self.reaches(target.0)
            {
                entries.push((class, position(at, index)?, vec![target], cloned));
            }
        }

        let copy = BlockCopy {
            request: id,
            runs,
            encodings,
        };
        self.queued.push_back((copy, bytes));
        if let Some((owner, ..)) = destination {
            self.destinations.insert(id, (owner, false, entries));
        }
        Ok(())
    }

    /// The response of the `Finish` of `copy` reports the copies of a `Load` or of a `Clone`
    /// done: their destinations become entries at the positions the request named, under
    /// `slot`, which is where the request's owner keeps its entries.
    fn fill(&mut self, slot: u32, copy: RequestId) -> Result<()> {
        // A copy that fills no position here: a store, a save, a restore, or a copy that was
        // given up or whose owner left since.
        let Some((owner, _, entries)) = self.destinations.get(&copy) else {
            return Ok(());
        };
        let owner = *owner;
        self.check_held(owner, slot)?;
        self.check_vacant(slot, entries)?;

        // The copy wrote the blocks' content: nothing is reset.
        if let Some((_, _, entries)) = self.destinations.remove(&copy) {
            self.put(owner, slot, entries, false);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
