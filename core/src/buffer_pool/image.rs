//! The pool's whole state as a pure value [`Snapshot`]: what a restart in place hands to
//! its successor, and what the enumeration of request sequences branches a state from.
//!
//! Uses the pool's domain types directly with zero parallel mirror structs and zero mandatory
//! external dependencies (optional `serde` derives activate only when the `serde` feature is
//! enabled outside Verus verification).
//!
//! [`BufferPool::from_snapshot`] is verified: it refuses a snapshot whose regions, quota,
//! tables, blocks, block numbers or free list are not a pool's, and the pool it restores holds
//! the representation invariant [`BufferPool::safe_inv`] and has the snapshot's state
//! ([`Snapshot::state`], [`BufferPool::state`]): every block under the number the imaged pool
//! gave it, and the imaged pool's free list in its order, so the restored pool numbers the
//! blocks it creates and visits its blocks as the imaged pool would have.

use std::collections::{HashMap, HashSet};

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
use crate::key::Key;
use crate::storage::{Class, Completion, GroupId, OwnerId, Page, RequestId, Segments};
#[cfg(verus_keep_ghost)]
use crate::storage::{Location, Medium};

#[cfg(verus_keep_ghost)]
use super::Validity;
use super::arena::{Arenas, LedgerSnapshot};
#[cfg(verus_keep_ghost)]
use super::arena::{LedgerState, ledger_state};
use super::lends::{Follow, Import, PeerFollow, Transfer};
use super::machine::Output;
#[cfg(verus_keep_ghost)]
use super::machine::SpanEvent;
use super::pages::{Continuation, HeldEnd, PageTable, Placing, UnpublishedItem, UnpublishedKey};
use super::region::{Region, Run, runs_overlap};
#[cfg(verus_keep_ghost)]
use super::table_sorted;
use super::util::push_u64;
#[cfg(verus_keep_ghost)]
use super::util::{range_end_spec, ranges_wf};
use super::{
    Block, BlockId, BufferPool, ClientId, Copy, Deferred, Entry, Group, Held, ImportSourceKey,
    LedgerId, Memories, Owner, QueueId,
};
#[cfg(verus_keep_ghost)]
use super::{blocks_disjoint, free_blocks_wf};

/// The snapshot formats this build reads and writes ([`Snapshot::express`]).
///
/// A Storage Server writes its handover's images in the format its predecessor wrote until the
/// update that started it commits, and in the newest format from then on: an update that rolls
/// back before it commits hands the pools back to the previous build in a format that build
/// reads. A new format therefore keeps the previous build's format in the window, and every
/// field it adds is left out of an older format's encoding.
///
/// Format 21 pairs segmented maintenance log/trace records (`StepMaintenance` kind 35 and budgeted
/// record kinds `36..=40`, retiring legacy unbudgeted kinds `2/3/11/29/31`) with the snapshot
/// format so cross-version live handovers are refused cleanly during `Message::Versions`
/// negotiation rather than misinterpreting `Message::Log` frames.
///
/// Format 22 states each ledger's pending step-end `migrate` (`LedgerSnapshot::pending_migrate`),
/// which a format-21 image leaves out: a pool restored from such an image asks no step-end
/// `migrate` the imaged pool had pending.
///
/// Format 23 adds the reservations of host region units: each region's reservations
/// (`Region::reserved`), the count of reservations issued (`Snapshot::issued`), the records of
/// reserving, growing and ending, and the ring's reserved store and host eviction requests
/// (variants 30 through 32). An image of an older format states no reservation, which is what a pool
/// of that format held.
///
/// Format 24 states the copies of a lent owner's swap to host memory (`Request::SwapOut`, whose
/// copies write a [`super::Target::Swap`]), which no older format can state: a pool whose swap
/// copies run writes no image of an older format until they landed.
///
/// Format 25 states the move ends the pool holds back while a live copy reads the moved block
/// (`Snapshot::held_ends`, [`HeldEnd`]): an image of an older format states none, which it can
/// only once no end is held (`Snapshot::express`).
///
/// Format 26 ([`BLOCK_NUMBERS`]) names every block by the pool's own number and states the
/// pool's free block list, which an older image leaves out: a pool restored from such an image
/// numbers its blocks by their place in the image and has no empty slot in its block table.
///
/// Format 27 states the sessions whose admission is closed (`Snapshot::admission_closed`), which
/// an older image leaves out: a pool restored from such an image takes every session as one that
/// may still attach an owner, so a drained session bounds a newer session's growth again until it
/// closes.
///
/// Format 28 ([`REPOINT_SNAPSHOT`]) states the sessions supporting zero-copy `Completion::Repoint`
/// (`Snapshot::repoint_sessions`) and out-of-band repoint flight ids (`LedgerSnapshot::repoints`).
/// An older format leaves both out once no repoint flight or `Completion::Repoint` is pending
/// (`Snapshot::express`).
///
/// Format 29 ([`TRANSFERS`]) states the lends transferred to their importing sessions
/// (`Snapshot::transfers`), which no older format can state: a pool with a transfer standing
/// writes no image of an older format until the transfer ends.
///
/// Format 30 ([`UNDONE_SNAPSHOT`]) states the open sessions supporting `Completion::Undone`
/// (`Snapshot::undone_sessions`). An older format leaves it out (`Snapshot::express`).
pub const FORMATS: crate::storage::Versions = crate::storage::Versions::new(21, 30);

/// The first image format that names every block by the pool's own number and states the pool's
/// free block list ([`Snapshot::block_numbers`], [`Snapshot::free_blocks`]).
pub(crate) const BLOCK_NUMBERS: u32 = 26;

verus! {

/// Complete portable snapshot of a [`BufferPool`]. Maps are stored as ordered pair lists;
/// optional `serde` derives serialize the pool's domain types directly without mirror structs.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Snapshot {
    pub(crate) classes: Vec<(ClientId, (Vec<Class>, u8))>,
    pub(crate) regions: Vec<Region>,
    pub(crate) spaces: Vec<String>,
    pub(crate) memories: Vec<(String, Option<u32>)>,
    pub(crate) quota: Vec<Vec<(u64, u64)>>,
    pub(crate) segments: Vec<Segments>,
    /// Every live block held by at least one holder. Block `i` has the number `block_numbers[i]`
    /// in the pool, and every reference to a block in the snapshot uses that number; a snapshot
    /// without `block_numbers` numbers its blocks `0..blocks.len()`.
    pub(crate) blocks: Vec<Block>,
    pub(crate) cache: Vec<(Key, Entry)>,
    pub(crate) owners: Vec<((ClientId, OwnerId), Owner)>,
    pub(crate) groups: Vec<((ClientId, GroupId), Group)>,
    pub(crate) copies: Vec<((QueueId, RequestId), Vec<Copy>)>,
    pub(crate) responses: Vec<((QueueId, RequestId), Vec<Key>)>,
    pub(crate) sessions: Vec<(ClientId, u64)>,
    pub(crate) trial: Vec<(u64, bool)>,
    pub(crate) numbers: Vec<(QueueId, (u64, u64))>,
    pub(crate) limits: (u64, u64),
    pub(crate) now: u64,
    pub(crate) completions: Vec<(QueueId, RequestId, Completion)>,
    pub(crate) started: Vec<(QueueId, RequestId)>,
    pub(crate) stopped: Vec<(QueueId, RequestId)>,
    pub(crate) holds: Vec<(u64, Vec<BlockId>)>,
    /// Each lend as `((session, owner), (end_of_lease, queue_pair_index))`.
    pub(crate) lends: Vec<((ClientId, OwnerId), (u64, u16))>,
    pub(crate) imports: Vec<((QueueId, RequestId), Import)>,
    pub(crate) imported_sources: Vec<(ImportSourceKey, BlockId)>,
    pub(crate) next_block_uid: u64,
    pub(crate) borrows: Vec<((u64, ClientId, OwnerId), Vec<BlockId>)>,
    pub(crate) follows: Vec<((QueueId, RequestId), Follow)>,
    pub(crate) peer_follows: Vec<((u64, ClientId, OwnerId), PeerFollow)>,
    /// The ledger of every queue pair that owns arenas.
    pub(crate) ledgers: Vec<LedgerSnapshot>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub(crate) placing: Vec<(u64, Placing)>,
    /// The paged block that holds each place `(arena, offset)`, by its number in the snapshot.
    pub(crate) places: Vec<((u32, u64), u64)>,
    /// The number of the next page set.
    pub(crate) next_set: usize,
    /// Borrowed peer-space quota ranges `(borrower_region, lender_space, offset, bytes)` backing
    /// shared dual-arena elastic sizing.
    pub(crate) dual_borrowed: Vec<(u8, u8, u64, u64)>,
    /// Units past `reserved` mapped by each open session `(client, region)` for device regions.
    pub(crate) mapped: Vec<((ClientId, u8), u32)>,
    /// Deferred dual-arena publish retry entries `(key, item)` (`S9-008`).
    pub(crate) unpublished: Vec<(UnpublishedKey, UnpublishedItem)>,
    /// The reservations of host region units the pool issued ([`Topology::issued`]); `None` in
    /// an image of a format before [`HOST_RESERVATIONS`], which leaves the field out (it can only
    /// once no region holds a reservation).
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) issued: Option<u64>,
    /// The successful move ends the pool holds back while a live copy reads the moved block, in
    /// the order they arrived ([`HeldEnd`]). `None` in an image of a format before
    /// [`HELD_ENDS`], which leaves the field out of its encoding: the image is MessagePack by
    /// position, so the field is left out only as a whole.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) held_ends: Option<Vec<HeldEnd>>,
    /// The pool's own number of each block of `blocks`, in the same order: every block the
    /// snapshot names, it names by this number, and each number is a distinct slot of the pool's
    /// block table (a pool's snapshot states them ascending). Absent in an image of a format
    /// before [`BLOCK_NUMBERS`], which numbers each block by its place in `blocks`.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) block_numbers: Option<Vec<BlockId>>,
    /// The pool's free block list as the pool holds it: every empty slot of its block table once,
    /// in the order the pool freed them (the next block takes the last). The block table has
    /// `blocks.len() + free_blocks.len()` slots. Absent in an image of a format before
    /// [`BLOCK_NUMBERS`], whose pool has no empty slot.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) free_blocks: Option<Vec<BlockId>>,
    /// The sessions whose admission is closed (`Request::Admission`); `None` in an image of a
    /// format before [`CLOSED_ADMISSIONS`], which leaves the field out, so a build that reads only
    /// those formats reads the image.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) admission_closed: Option<Vec<ClientId>>,
    /// The sessions whose negotiated protocol supports zero-copy `Completion::Repoint`; `None` in
    /// an image of a format before [`REPOINT_SNAPSHOT`].
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) repoint_sessions: Option<Vec<ClientId>>,
    /// The lends transferred to their importing sessions, by the lender's name. `None` in an
    /// image of a format before [`TRANSFERS`], which has no such field: the field is then left out
    /// of the encoding, and a pool restored from it has no transfer ([`Snapshot::express`]).
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) transfers: Option<Vec<((ClientId, OwnerId), Transfer)>>,
    /// The sessions whose negotiated protocol supports `Completion::Undone`; `None` in an image
    /// of a format before [`UNDONE_SNAPSHOT`]. It is the last field, so an image an earlier build
    /// wrote reads with it absent.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Option::is_none"))]
    pub(crate) undone_sessions: Option<Vec<ClientId>>,
}

// -------------------------------------------------------------------------
// The state a snapshot states, and the state of a pool
// -------------------------------------------------------------------------

/// What a region is, without the count the pool derives from its runs (`free_units`).
#[cfg(verus_keep_ghost)]
pub(crate) ghost struct RegionState {
    pub(crate) id: u8,
    pub(crate) name: Seq<char>,
    pub(crate) tier: Medium,
    pub(crate) space: u8,
    pub(crate) unit_bytes: u64,
    pub(crate) part_bytes: u64,
    pub(crate) memory: Option<u8>,
    pub(crate) closed: bool,
    pub(crate) free: Seq<Run>,
    pub(crate) outside: Seq<Run>,
    pub(crate) units: u32,
    pub(crate) span: (u32, u32),
    pub(crate) returned: Seq<u32>,
}

/// What a block is, without the counts the pool derives from its holders (`cached`, `owned`,
/// `refs`).
#[cfg(verus_keep_ghost)]
pub(crate) ghost struct BlockState {
    pub(crate) class: Option<u8>,
    pub(crate) runs: Seq<Run>,
    pub(crate) paged: Option<(LedgerId, u8, usize, Seq<Location>)>,
    pub(crate) encoding: ([u8; 32], [u8; 32]),
    pub(crate) valid: Validity,
    pub(crate) committed: bool,
    pub(crate) uid: u64,
}

/// The state of a pool: its tables, regions, block table, free list, queues and words, without
/// the counts the pool derives from its holders (`cached`, `owned`, `refs`, `free_units`). It is
/// the abstraction a restart in place hands over: a snapshot states it ([`Snapshot::state`]) and
/// [`BufferPool::from_snapshot`] restores it. The block table keeps every block at the number
/// its holders name it by, with the empty slots between, and the free list keeps its order,
/// because the pool visits blocks by number and reuses the slots of the free list from its end.
#[cfg(verus_keep_ghost)]
pub(crate) ghost struct PoolState {
    pub(crate) classes: Map<ClientId, (Vec<Class>, u8)>,
    pub(crate) regions: Seq<RegionState>,
    pub(crate) spaces: Seq<String>,
    pub(crate) memories: Seq<(String, Option<u32>)>,
    pub(crate) quota: Seq<Vec<(u64, u64)>>,
    pub(crate) segments: Seq<Segments>,
    pub(crate) blocks: Seq<Option<BlockState>>,
    pub(crate) free_blocks: Seq<BlockId>,
    pub(crate) cache: Map<Key, Entry>,
    pub(crate) owners: Map<(ClientId, OwnerId), Owner>,
    pub(crate) groups: Map<(ClientId, GroupId), Group>,
    pub(crate) copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pub(crate) responses: Map<(QueueId, RequestId), Vec<Key>>,
    pub(crate) sessions: Map<ClientId, u64>,
    pub(crate) trial: Map<u64, bool>,
    pub(crate) numbers: Map<QueueId, (u64, u64)>,
    pub(crate) limits: (u64, u64),
    pub(crate) now: u64,
    pub(crate) completions: Seq<(QueueId, RequestId, Completion)>,
    pub(crate) started: Seq<(QueueId, RequestId)>,
    pub(crate) stopped: Seq<(QueueId, RequestId)>,
    pub(crate) holds: Map<u64, Vec<BlockId>>,
    pub(crate) lends: Map<(ClientId, OwnerId), (u64, u16)>,
    pub(crate) imports: Map<(QueueId, RequestId), Import>,
    pub(crate) imported_sources: Map<ImportSourceKey, BlockId>,
    pub(crate) next_block_uid: u64,
    pub(crate) borrows: Map<(u64, ClientId, OwnerId), Vec<BlockId>>,
    pub(crate) follows: Map<(QueueId, RequestId), Follow>,
    pub(crate) peer_follows: Map<(u64, ClientId, OwnerId), PeerFollow>,
    pub(crate) transfers: Map<(ClientId, OwnerId), Transfer>,
    pub(crate) traces: Map<(QueueId, RequestId), u64>,
    pub(crate) spans: Seq<SpanEvent>,
    pub(crate) responses_out: Seq<Output>,
    pub(crate) ledgers: Map<LedgerId, LedgerState>,
    pub(crate) placing: Map<u64, Placing>,
    pub(crate) places: Map<(u32, u64), u64>,
    pub(crate) next_set: usize,
    pub(crate) dual_borrowed: Seq<(u8, u8, u64, u64)>,
    pub(crate) mapped: Map<(ClientId, u8), u32>,
    pub(crate) unpublished: Map<UnpublishedKey, UnpublishedItem>,
    pub(crate) held_ends: Seq<HeldEnd>,
    pub(crate) admission_closed: Seq<ClientId>,
    pub(crate) repoint_sessions: Seq<ClientId>,
    pub(crate) undone_sessions: Seq<ClientId>,
}

/// The move ends an image's optional list states: none when the image's format has no such list.
pub(crate) open spec fn held_ends_state(held_ends: Option<Vec<HeldEnd>>) -> Seq<HeldEnd> {
    match held_ends {
        Some(list) => list@,
        None => Seq::empty(),
    }
}

/// The map a list of pairs states: a later pair of a key replaces an earlier one.
pub open(crate) spec fn pairs_map<K, V>(pairs: Seq<(K, V)>) -> Map<K, V>
    decreases pairs.len(),
{
    if pairs.len() == 0 {
        Map::empty()
    } else {
        pairs_map(pairs.drop_last()).insert(pairs.last().0, pairs.last().1)
    }
}

/// One more pair of a list states the map of the pairs before it with that pair inserted.
pub proof fn lemma_pairs_map_push<K, V>(pairs: Seq<(K, V)>, i: int)
    requires
        0 <= i < pairs.len(),
    ensures
        pairs_map(pairs.subrange(0, i + 1)) == pairs_map(pairs.subrange(0, i)).insert(
            pairs[i].0,
            pairs[i].1,
        ),
{
    assert(pairs.subrange(0, i + 1).drop_last() =~= pairs.subrange(0, i));
}

impl Region {
    pub(crate) open spec fn state(&self) -> RegionState {
        RegionState {
            id: self.id,
            name: self.name@,
            tier: self.tier,
            space: self.space,
            unit_bytes: self.unit_bytes,
            part_bytes: self.part_bytes,
            memory: self.memory,
            closed: self.closed,
            free: self.free@,
            outside: self.outside@,
            units: self.units,
            span: self.span,
            returned: self.returned@,
        }
    }
}

pub(crate) open spec fn paged_state(
    p: Option<PageTable>,
) -> Option<(LedgerId, u8, usize, Seq<Location>)> {
    match p {
        Some(q) => Some(((q.ledger, q.tag), q.arena, q.set, q.pages@)),
        None => None,
    }
}

impl Block {
    pub(crate) open spec fn state(&self) -> BlockState {
        BlockState {
            class: self.class,
            runs: self.runs@,
            paged: paged_state(self.paged),
            encoding: self.encoding,
            valid: self.valid,
            committed: self.committed,
            uid: self.uid,
        }
    }
}

/// The arena's blocks without their derived counts.
pub(crate) open spec fn blocks_state(blocks: Seq<Option<Block>>) -> Seq<Option<BlockState>> {
    blocks.map_values(
        |b: Option<Block>| match b {
            Some(b) => Some(b.state()),
            None => None,
        },
    )
}

/// The block table, without derived counts, that a snapshot's blocks and their numbers state:
/// `slots` slots, slot `numbers[i]` holding block `blocks[i]` and every other slot empty. The
/// blocks are placed in list order, so with distinct numbers the order does not matter.
pub(crate) open spec fn placed_blocks_state(
    blocks: Seq<Block>,
    numbers: Seq<BlockId>,
    slots: nat,
) -> Seq<Option<BlockState>>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::new(slots, |_b: int| None)
    } else {
        let last = blocks.len() - 1;
        placed_blocks_state(blocks.drop_last(), numbers, slots).update(
            numbers[last] as int,
            Some(blocks[last].state()),
        )
    }
}

/// Placing one more block of a list places it on the table the blocks before it state.
proof fn lemma_placed_blocks_push(blocks: Seq<Block>, numbers: Seq<BlockId>, slots: nat, i: int)
    requires
        0 <= i < blocks.len(),
    ensures
        placed_blocks_state(blocks.subrange(0, i + 1), numbers, slots)
            == placed_blocks_state(blocks.subrange(0, i), numbers, slots).update(
            numbers[i] as int,
            Some(blocks[i].state()),
        ),
{
    assert(blocks.subrange(0, i + 1).drop_last() =~= blocks.subrange(0, i));
}

/// The regions without their derived counts.
pub(crate) open spec fn regions_state(regions: Seq<Region>) -> Seq<RegionState> {
    regions.map_values(|r: Region| r.state())
}

pub(crate) open spec fn ledgers_state(m: Map<LedgerId, Arenas>) -> Map<LedgerId, LedgerState> {
    m.map_values(|a: Arenas| ledger_state(a.view()))
}

pub(crate) open spec fn snapshot_ledgers_pairs(
    ledgers: Seq<LedgerSnapshot>,
) -> Seq<(LedgerId, LedgerState)> {
    ledgers.map_values(|l: LedgerSnapshot| ((l.owner, l.tag), l.state()))
}

/// The pool's numbers of `count` blocks a snapshot states: `numbers`, or `0..count` for a
/// snapshot of a format that states none.
pub(crate) open spec fn stated_numbers(numbers: Option<Vec<BlockId>>, count: nat) -> Seq<BlockId> {
    match numbers {
        Some(numbers) => numbers@,
        None => Seq::new(count, |i: int| i as BlockId),
    }
}

/// The pool's free list a snapshot states: `free`, or empty for a snapshot of a format that
/// states none.
pub(crate) open spec fn stated_free(free: Option<Vec<BlockId>>) -> Seq<BlockId> {
    match free {
        Some(free) => free@,
        None => Seq::empty(),
    }
}

impl Snapshot {
    /// The pool's number of each block of the snapshot.
    pub(crate) open spec fn numbers_spec(&self) -> Seq<BlockId> {
        stated_numbers(self.block_numbers, self.blocks@.len())
    }

    /// The pool's free list.
    pub(crate) open spec fn free_spec(&self) -> Seq<BlockId> {
        stated_free(self.free_blocks)
    }

    /// The number of slots of the pool's block table: one for every block and one for every
    /// empty slot, which the free list names each once.
    pub(crate) open spec fn slots_spec(&self) -> nat {
        (self.blocks@.len() + self.free_spec().len()) as nat
    }

    /// The state the snapshot states. A snapshot holds no trace ids of imports, no span events,
    /// and no control responses: those parts of its state are empty.
    pub(crate) open spec fn state(&self) -> PoolState {
        PoolState {
            classes: pairs_map(self.classes@),
            regions: regions_state(self.regions@),
            spaces: self.spaces@,
            memories: self.memories@,
            quota: self.quota@,
            segments: self.segments@,
            blocks: placed_blocks_state(self.blocks@, self.numbers_spec(), self.slots_spec()),
            free_blocks: self.free_spec(),
            cache: pairs_map(self.cache@),
            owners: pairs_map(self.owners@),
            groups: pairs_map(self.groups@),
            copies: pairs_map(self.copies@),
            responses: pairs_map(self.responses@),
            sessions: pairs_map(self.sessions@),
            trial: pairs_map(self.trial@),
            numbers: pairs_map(self.numbers@),
            limits: self.limits,
            now: self.now,
            completions: self.completions@,
            started: self.started@,
            stopped: self.stopped@,
            holds: pairs_map(self.holds@),
            lends: pairs_map(self.lends@),
            imports: pairs_map(self.imports@),
            imported_sources: pairs_map(self.imported_sources@),
            next_block_uid: self.next_block_uid,
            borrows: pairs_map(self.borrows@),
            follows: pairs_map(self.follows@),
            peer_follows: pairs_map(self.peer_follows@),
            transfers: match self.transfers {
                Some(transfers) => pairs_map(transfers@),
                None => Map::empty(),
            },
            traces: Map::empty(),
            spans: Seq::empty(),
            responses_out: Seq::empty(),
            ledgers: pairs_map(snapshot_ledgers_pairs(self.ledgers@)),
            placing: pairs_map(self.placing@),
            places: pairs_map(self.places@),
            next_set: self.next_set,
            dual_borrowed: self.dual_borrowed@,
            mapped: pairs_map(self.mapped@),
            unpublished: pairs_map(self.unpublished@),
            held_ends: held_ends_state(self.held_ends),
            admission_closed: closed_sessions(self.admission_closed),
            repoint_sessions: closed_sessions(self.repoint_sessions),
            undone_sessions: closed_sessions(self.undone_sessions),
        }
    }
}

impl BufferPool {
    /// The pool's [`PoolState`].
    pub(crate) open spec fn state(&self) -> PoolState {
        PoolState {
            classes: self.topology.classes.map_view(),
            regions: regions_state(self.topology.regions@),
            spaces: self.topology.spaces@,
            memories: self.topology.memories@,
            quota: self.topology.quota@,
            segments: self.topology.segments@,
            blocks: blocks_state(self.store.blocks@),
            free_blocks: self.store.free_blocks@,
            cache: self.store.cache.map_view(),
            owners: self.workload.owners.map_view(),
            groups: self.workload.groups.map_view(),
            copies: self.workload.copies.map_view(),
            responses: self.workload.responses.map_view(),
            sessions: self.topology.sessions.map_view(),
            trial: self.topology.trial.map_view(),
            numbers: self.workload.numbers.map_view(),
            limits: self.workload.limits,
            now: self.workload.now,
            completions: self.outbox.completions.view(),
            started: self.outbox.started.view(),
            stopped: self.outbox.stopped.view(),
            holds: self.store.holds.map_view(),
            lends: self.handoffs.lends.map_view(),
            imports: self.handoffs.imports.map_view(),
            imported_sources: self.handoffs.imported_sources.map_view(),
            next_block_uid: self.store.next_block_uid,
            borrows: self.handoffs.borrows.map_view(),
            follows: self.handoffs.follows.map_view(),
            peer_follows: self.handoffs.peer_follows.map_view(),
            transfers: pairs_map(self.handoffs.transfers@),
            traces: self.handoffs.traces.map_view(),
            spans: self.outbox.spans.view(),
            responses_out: self.outbox.responses_out.view(),
            ledgers: ledgers_state(self.paging.ledgers.map_view()),
            placing: self.paging.placing.map_view(),
            places: self.paging.places.map_view(),
            next_set: self.paging.next_set,
            dual_borrowed: self.topology.dual_borrowed@,
            mapped: self.topology.mapped.map_view(),
            unpublished: self.paging.unpublished.map_view(),
            held_ends: self.paging.held_ends@,
            admission_closed: self.topology.admission_closed@,
            repoint_sessions: self.topology.repoint_sessions@,
            undone_sessions: self.topology.undone_sessions@,
        }
    }

    /// Two pools that differ at most in the counts derived from their holders have the same
    /// state.
    pub open(crate) spec fn same_state_as(&self, other: &BufferPool) -> bool {
        &&& blocks_state(self.store.blocks@) == blocks_state(other.store.blocks@)
        &&& self.same_but_blocks(other)
    }

    /// Two pools that have the same state but for their blocks', with block tables of the same
    /// length and the same free list.
    pub open(crate) spec fn same_but_blocks(&self, other: &BufferPool) -> bool {
        &&& self.store.blocks@.len() == other.store.blocks@.len()
        &&& self.store.free_blocks@ == other.store.free_blocks@
        &&& regions_state(self.topology.regions@) == regions_state(other.topology.regions@)
        &&& self.topology.classes == other.topology.classes
        &&& self.topology.spaces == other.topology.spaces
        &&& self.topology.memories == other.topology.memories
        &&& self.topology.quota == other.topology.quota
        &&& self.topology.segments == other.topology.segments
        &&& self.store.cache == other.store.cache
        &&& self.workload.owners == other.workload.owners
        &&& self.workload.groups == other.workload.groups
        &&& self.workload.copies == other.workload.copies
        &&& self.workload.responses == other.workload.responses
        &&& self.topology.sessions == other.topology.sessions
        &&& self.topology.trial == other.topology.trial
        &&& self.workload.numbers == other.workload.numbers
        &&& self.workload.limits == other.workload.limits
        &&& self.workload.now == other.workload.now
        &&& self.outbox.completions == other.outbox.completions
        &&& self.outbox.started == other.outbox.started
        &&& self.outbox.stopped == other.outbox.stopped
        &&& self.store.holds == other.store.holds
        &&& self.handoffs.lends == other.handoffs.lends
        &&& self.handoffs.imports == other.handoffs.imports
        &&& self.handoffs.imported_sources == other.handoffs.imported_sources
        &&& self.store.next_block_uid == other.store.next_block_uid
        &&& self.handoffs.borrows == other.handoffs.borrows
        &&& self.handoffs.follows == other.handoffs.follows
        &&& self.handoffs.peer_follows == other.handoffs.peer_follows
        &&& self.handoffs.transfers == other.handoffs.transfers
        &&& self.handoffs.traces == other.handoffs.traces
        &&& self.outbox.spans == other.outbox.spans
        &&& self.outbox.responses_out == other.outbox.responses_out
        &&& self.paging.ledgers == other.paging.ledgers
        &&& self.paging.placing == other.paging.placing
        &&& self.paging.places == other.paging.places
        &&& self.paging.next_set == other.paging.next_set
        &&& self.topology.dual_borrowed == other.topology.dual_borrowed
        &&& self.topology.mapped == other.topology.mapped
        &&& self.paging.unpublished == other.paging.unpublished
        &&& self.paging.held_ends == other.paging.held_ends
        &&& self.topology.admission_closed@ == other.topology.admission_closed@
        &&& self.topology.repoint_sessions@ == other.topology.repoint_sessions@
        &&& self.topology.undone_sessions@ == other.topology.undone_sessions@
    }
}

/// Two pools that differ at most in the counts derived from their holders (a block's `cached`,
/// `owned` and `refs`, a region's `free_units`).
pub open(crate) spec fn same_state(a: BufferPool, b: BufferPool) -> bool {
    a.same_state_as(&b)
}

/// Pools of the same state but for derived counts state the same [`PoolState`].
pub(crate) proof fn lemma_same_state(a: BufferPool, b: BufferPool)
    requires
        same_state(a, b),
    ensures
        a.state() == b.state(),
{
}

// -------------------------------------------------------------------------
// Generic verified move helpers (zero-clone restore)
// -------------------------------------------------------------------------

/// Reverses `v` in place by popping into a new vector so callers can move elements out in
/// original forward order via `pop()` without requiring `Clone`.
fn vec_reverse<T>(mut v: Vec<T>) -> (res: Vec<T>)
    ensures
        v@.len() <= usize::MAX,
        res@.len() == v@.len(),
        forall|i: int| 0 <= i < res@.len() ==> (#[trigger] res@[i]) == v@[v@.len() - 1 - i],
{
    let ghost orig = v@;
    let len = v.len();
    let mut out: Vec<T> = Vec::with_capacity(len);
    while v.len() > 0
        invariant
            orig.len() == len,
            out@.len() + v@.len() == orig.len(),
            v@ =~= orig.subrange(0, v@.len() as int),
            forall|i: int| 0 <= i < out@.len() ==> (#[trigger] out@[i]) == orig[orig.len() - 1 - i],
        decreases v@.len(),
    {
        if let Some(item) = v.pop() {
            out.push(item);
        }
    }
    out
}

/// The sessions whose admission an image states closed: none when it leaves them out.
pub open(crate) spec fn closed_sessions(closed: Option<Vec<ClientId>>) -> Seq<ClientId> {
    match closed {
        Some(sessions) => sessions@,
        None => Seq::empty(),
    }
}

/// Inserts an ordered list of `(K, V)` pairs into a fresh [`DenseMap`], preserving last-wins
/// semantics (`pairs_map`).
fn pairs_into_map<K: TableKey, V>(pairs: Vec<(K, V)>) -> (res: DenseMap<K, V>)
    ensures
        res.wf(),
        res.map_view() == pairs_map(pairs@),
{
    let ghost orig = pairs@;
    let mut rev = vec_reverse(pairs);
    let mut map: DenseMap<K, V> = DenseMap::new();
    let mut i: usize = 0;
    while rev.len() > 0
        invariant
            orig.len() <= usize::MAX,
            i as int + rev@.len() == orig.len(),
            forall|j: int| 0 <= j < rev@.len() ==> (#[trigger] rev@[j]) == orig[orig.len() - 1 - j],
            map.wf(),
            map.map_view() =~= pairs_map(orig.subrange(0, i as int)),
        decreases rev@.len(),
    {
        if let Some((key, value)) = rev.pop() {
            let ghost before = map.map_view();
            let _ = map.insert(key, value);
            proof {
                assert((key, value) == orig[i as int]);
                lemma_pairs_map_push(orig, i as int);
                assert(map.map_view() =~= before.insert(key, value));
            }
            i = i + 1;
        }
    }
    proof {
        assert(orig.subrange(0, orig.len() as int) =~= orig);
    }
    map
}

/// Moves a vector of items into a fresh [`FifoQueue`] in original order.
fn vec_into_queue<T>(items: Vec<T>) -> (res: FifoQueue<T>)
    ensures
        res.wf(),
        res.view() == items@,
{
    let ghost orig = items@;
    let mut rev = vec_reverse(items);
    let mut q: FifoQueue<T> = FifoQueue::new();
    let mut i: usize = 0;
    while rev.len() > 0
        invariant
            orig.len() <= usize::MAX,
            i as int + rev@.len() == orig.len(),
            forall|j: int| 0 <= j < rev@.len() ==> (#[trigger] rev@[j]) == orig[orig.len() - 1 - j],
            q.wf(),
            q.view() =~= orig.subrange(0, i as int),
        decreases rev@.len(),
    {
        if let Some(item) = rev.pop() {
            let ghost before = q.view();
            q.push_back(item);
            proof {
                assert(item == orig[i as int]);
                assert(q.view() =~= before.push(item));
                assert(
                    orig.subrange(0, i as int + 1)
                        =~= orig.subrange(0, i as int).push(orig[i as int])
                );
            }
            i = i + 1;
        }
    }
    proof {
        assert(orig.subrange(0, orig.len() as int) =~= orig);
    }
    q
}

// -------------------------------------------------------------------------
// Snapshot validation helpers
// -------------------------------------------------------------------------

/// The text of a refusal to restore a snapshot naming a block it does not hold.
fn no_block(index: usize) -> String {
    let mut message = String::new();
    message.push_str("the snapshot names block ");
    push_u64(&mut message, index as u64);
    message.push_str(", which it does not hold");
    message
}

/// The text of a refusal to restore a snapshot whose region `index` is not well formed.
fn no_region(index: usize) -> String {
    let mut message = String::new();
    message.push_str("the snapshot's region ");
    push_u64(&mut message, index as u64);
    message.push_str(" is not a well-formed region");
    message
}

/// Whether the restored block table holds a block numbered `bid`. The holder tables and the
/// places of paged blocks name only slots that hold a block, because the pool drops a holder's
/// reference before it empties the slot; publish retries alone may name an empty slot
/// (`check_unpublished`).
fn holds_block(block_table: &Vec<Option<Block>>, bid: BlockId) -> bool {
    bid < block_table.len() && block_table[bid].is_some()
}

/// Refuses a reference to block `bid` unless the restored block table holds a block there.
fn check_block_id(bid: BlockId, block_table: &Vec<Option<Block>>) -> Result<(), String> {
    if holds_block(block_table, bid) {
        Ok(())
    } else {
        Err(no_block(bid))
    }
}

fn check_block_ids(ids: &Vec<BlockId>, block_table: &Vec<Option<Block>>) -> Result<(), String> {
    let mut i: usize = 0;
    while i < ids.len()
        invariant
            0 <= i <= ids@.len(),
        decreases ids@.len() - i,
    {
        check_block_id(ids[i], block_table)?;
        i = i + 1;
    }
    Ok(())
}

/// Checks that `ranges` are ascending, disjoint, non-adjacent, non-empty, and inside `u64::MAX`.
fn check_ranges(s: &Vec<(u64, u64)>) -> (ok: bool)
    ensures
        ok ==> ranges_wf(s@),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| 0 <= k < i ==> {
                &&& (#[trigger] s@[k]).1 > 0
                &&& range_end_spec(s@[k]) <= u64::MAX as int
            },
            forall|a: int, b: int|
                #![trigger s@[a], s@[b]]
                0 <= a < b < i ==> range_end_spec(s@[a]) < s@[b].0 as int,
        decreases s@.len() - i,
    {
        let (offset, bytes) = s[i];
        if bytes == 0 || bytes > u64::MAX - offset {
            return false;
        }
        if i > 0 && s[i - 1].0 + s[i - 1].1 >= offset {
            return false;
        }
        proof {
            assert forall|a: int, b: int|
                #![trigger s@[a], s@[b]]
                0 <= a < b < i + 1 implies range_end_spec(s@[a]) < s@[b].0 as int
            by {
                if b == i as int && a < i - 1 {
                    assert(range_end_spec(s@[a]) < s@[i - 1].0 as int);
                }
            };
        }
        i = i + 1;
    }
    true
}

/// Validates every block id in `cache` names a block the restored block table holds.
fn check_cache(
    cache: &Vec<(Key, Entry)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < cache.len()
        invariant
            0 <= i <= cache@.len(),
        decreases cache@.len() - i,
    {
        let entry = &cache[i].1;
        let mut d: usize = 0;
        while d < entry.device.len()
            invariant
                0 <= d <= entry.device@.len(),
            decreases entry.device@.len() - d,
        {
            check_block_id(entry.device[d].0, block_table)?;
            d = d + 1;
        }
        if let Some((bid, _, _)) = entry.host {
            check_block_id(bid, block_table)?;
        }
        i = i + 1;
    }
    Ok(())
}

/// Spec predicate: every class table of `owner` has strictly ascending positions.
spec fn owner_wf(owner: Owner) -> bool {
    forall|cls: int|
        0 <= cls < owner.tables@.len() ==> table_sorted((#[trigger] owner.tables@[cls])@)
}

/// Validates every table of `owner` has strictly ascending positions and names only blocks the
/// restored block table holds.
fn check_owner(owner: &Owner, block_table: &Vec<Option<Block>>) -> (res: Result<(), String>)
    ensures
        res.is_ok() ==> owner_wf(*owner),
{
    check_block_id(owner.slot, block_table)?;
    let mut cls: usize = 0;
    while cls < owner.tables.len()
        invariant
            0 <= cls <= owner.tables@.len(),
            forall|c: int|
                0 <= c < cls ==> table_sorted((#[trigger] owner.tables@[c])@),
        decreases owner.tables@.len() - cls,
    {
        let table = &owner.tables[cls];
        let mut i: usize = 0;
        while i < table.len()
            invariant
                0 <= i <= table@.len(),
                forall|a: int, b: int|
                    #![trigger table@[a], table@[b]]
                    0 <= a < b < i ==> table@[a].0 < table@[b].0,
            decreases table@.len() - i,
        {
            if i > 0 && table[i - 1].0 >= table[i].0 {
                return Err("an owner's table is not in ascending position order".to_owned());
            }
            let bid = match table[i].1 {
                Held::Private(b) => b,
                Held::Shared(b) => b,
            };
            check_block_id(bid, block_table)?;
            proof {
                assert forall|a: int, b: int|
                    #![trigger table@[a], table@[b]]
                    0 <= a < b < i + 1 implies table@[a].0 < table@[b].0
                by {
                    if b == i as int && a < i - 1 {
                        assert(table@[a].0 < table@[i - 1].0);
                    }
                };
            }
            i = i + 1;
        }
        cls = cls + 1;
    }
    Ok(())
}

/// Validates and inserts `owners` into a [`DenseMap`] satisfying [`super::owner_tables_wf`].
fn owners_into_map(
    owners: Vec<((ClientId, OwnerId), Owner)>,
    block_table: &Vec<Option<Block>>,
) -> (res: Result<DenseMap<(ClientId, OwnerId), Owner>, String>)
    ensures
        match res {
            Ok(map) => {
                &&& map.wf()
                &&& super::owner_tables_wf(map.map_view())
                &&& map.map_view() == pairs_map(owners@)
            }
            Err(_) => true,
        },
{
    let mut k: usize = 0;
    while k < owners.len()
        invariant
            0 <= k <= owners@.len(),
            forall|j: int| 0 <= j < k ==> owner_wf((#[trigger] owners@[j]).1),
        decreases owners@.len() - k,
    {
        check_owner(&owners[k].1, block_table)?;
        k = k + 1;
    }
    let ghost orig = owners@;
    let mut rev = vec_reverse(owners);
    let mut map: DenseMap<(ClientId, OwnerId), Owner> = DenseMap::new();
    let mut i: usize = 0;
    while rev.len() > 0
        invariant
            orig.len() <= usize::MAX,
            i as int + rev@.len() == orig.len(),
            forall|j: int| 0 <= j < orig.len() ==> owner_wf((#[trigger] orig[j]).1),
            forall|j: int| 0 <= j < rev@.len() ==> (#[trigger] rev@[j]) == orig[orig.len() - 1 - j],
            map.wf(),
            super::owner_tables_wf(map.map_view()),
            map.map_view() =~= pairs_map(orig.subrange(0, i as int)),
        decreases rev@.len(),
    {
        if let Some((key, value)) = rev.pop() {
            let ghost before = map.map_view();
            let _ = map.insert(key, value);
            proof {
                assert((key, value) == orig[i as int]);
                assert(owner_wf(value));
                lemma_pairs_map_push(orig, i as int);
                assert(map.map_view() =~= before.insert(key, value));
                // Every table of the inserted owner is sorted (`owner_wf`), and every other
                // owner's tables are the ones the map held before.
                assert forall|o: (ClientId, OwnerId), cls: int|
                    #![trigger map.map_view()[o].tables@[cls]]
                    map.map_view().dom().contains(o) && 0 <= cls < map.map_view()[o].tables@.len()
                    implies table_sorted(map.map_view()[o].tables@[cls]@)
                by {
                    if o == key {
                        assert(map.map_view()[o] == value);
                        assert(table_sorted(value.tables@[cls]@));
                    } else {
                        assert(before.dom().contains(o));
                        assert(map.map_view()[o] == before[o]);
                        assert(table_sorted(before[o].tables@[cls]@));
                    }
                };
            }
            i = i + 1;
        }
    }
    proof {
        assert(orig.subrange(0, orig.len() as int) =~= orig);
    }
    Ok(map)
}

/// Validates every block id in `groups`' deferred items names a block the restored block table
/// holds.
fn check_groups(
    groups: &Vec<((ClientId, GroupId), Group)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < groups.len()
        invariant
            0 <= i <= groups@.len(),
        decreases groups@.len() - i,
    {
        let deferred = &groups[i].1.deferred;
        let mut d: usize = 0;
        while d < deferred.len()
            invariant
                0 <= d <= deferred@.len(),
            decreases deferred@.len() - d,
        {
            match &deferred[d].1 {
                Deferred::Release { blocks } => check_block_ids(blocks, block_table)?,
                Deferred::Commit { block, .. } | Deferred::Seal { block, .. } => {
                    check_block_id(*block, block_table)?
                }
                Deferred::Replicate { block, .. } => check_block_id(*block, block_table)?,
                Deferred::Lend { .. } | Deferred::Finish { .. } => {}
            }
            d = d + 1;
        }
        i = i + 1;
    }
    Ok(())
}

/// Validates every block id in `copies` names a block the restored block table holds.
fn check_copies(
    copies: &Vec<((QueueId, RequestId), Vec<Copy>)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < copies.len()
        invariant
            0 <= i <= copies@.len(),
        decreases copies@.len() - i,
    {
        let list = &copies[i].1;
        let mut c: usize = 0;
        while c < list.len()
            invariant
                0 <= c <= list@.len(),
            decreases list@.len() - c,
        {
            check_block_ids(&list[c].reads, block_table)?;
            check_block_id(list[c].write, block_table)?;
            c = c + 1;
        }
        i = i + 1;
    }
    Ok(())
}

/// Validates every block id in a table of block lists names a block the restored block table
/// holds.
fn check_block_list_pairs<K>(
    pairs: &Vec<(K, Vec<BlockId>)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < pairs.len()
        invariant
            0 <= i <= pairs@.len(),
        decreases pairs@.len() - i,
    {
        check_block_ids(&pairs[i].1, block_table)?;
        i = i + 1;
    }
    Ok(())
}

/// Builds the O(1) reverse index `BlockId -> ImportSourceKey` from `imported_sources`,
/// failing if two distinct keys reference the same block (which violates `imp <= 1`).
fn build_imported_by_block(
    imported_sources: &DenseMap<ImportSourceKey, BlockId>,
) -> (res: Result<DenseMap<BlockId, ImportSourceKey>, String>)
    requires
        imported_sources.wf(),
    ensures
        match res {
            Ok(rev) => {
                &&& rev.wf()
                &&& super::imported_by_block_wf(imported_sources.map_view(), rev)
            }
            Err(_) => true,
        },
{
    proof {
        imported_sources.lemma_wf_lens();
    }
    let mut rev: DenseMap<BlockId, ImportSourceKey> = DenseMap::new();
    let mut i: usize = 0;
    while i < imported_sources.len()
        invariant
            imported_sources.wf(),
            imported_sources.keys_spec().len() == imported_sources.vals_spec().len(),
            rev.wf(),
            0 <= i <= imported_sources.keys_spec().len(),
            forall|j: int|
                0 <= j < i ==> (
                    rev.map_view().dom().contains(#[trigger] imported_sources.vals_spec()[j])
                    && rev.map_view()[imported_sources.vals_spec()[j]] == imported_sources.keys_spec()[j]
                ),
            forall|b: BlockId| #[trigger] rev.map_view().dom().contains(b) ==> exists|j: int|
                0 <= j < i
                    && imported_sources.keys_spec()[j] == rev.map_view()[b]
                    && imported_sources.vals_spec()[j] == b,
        decreases imported_sources.keys_spec().len() - i,
    {
        let key = *imported_sources.key_at(i);
        let bid = *imported_sources.val_at(i);
        if rev.contains_key(&bid) {
            return Err("imported_sources maps two keys to the same block".to_owned());
        }
        let ghost pre_rev = rev.map_view();
        let ghost old_i = i as int;
        let _ = rev.insert(bid, key);
        i = i + 1;
        proof {
            assert(rev.map_view() =~= pre_rev.insert(bid, key));
            assert forall|j: int|
                0 <= j < i implies (
                    rev.map_view().dom().contains(#[trigger] imported_sources.vals_spec()[j])
                    && rev.map_view()[imported_sources.vals_spec()[j]] == imported_sources.keys_spec()[j]
                )
            by {
                if j < old_i {
                    let b = imported_sources.vals_spec()[j];
                    assert(pre_rev.dom().contains(b));
                    assert(pre_rev[b] == imported_sources.keys_spec()[j]);
                    assert(b != bid);
                } else {
                    assert(j == old_i);
                    assert(imported_sources.vals_spec()[old_i] == bid);
                    assert(imported_sources.keys_spec()[old_i] == key);
                }
            };
            assert forall|b: BlockId| #[trigger] rev.map_view().dom().contains(b) implies exists|j: int|
                0 <= j < i
                    && imported_sources.keys_spec()[j] == rev.map_view()[b]
                    && imported_sources.vals_spec()[j] == b
            by {
                if b == bid {
                    assert(imported_sources.keys_spec()[old_i] == key);
                    assert(imported_sources.vals_spec()[old_i] == bid);
                } else {
                    assert(pre_rev.dom().contains(b));
                    let j = choose|j: int|
                        0 <= j < old_i
                            && imported_sources.keys_spec()[j] == pre_rev[b]
                            && imported_sources.vals_spec()[j] == b;
                    assert(0 <= j < i);
                }
            };
        }
    }
    proof {
        reveal(super::imported_by_block_wf);
        assert forall|k: ImportSourceKey|
            #[trigger] imported_sources.map_view().dom().contains(k)
        implies (
            rev.map_view().dom().contains(imported_sources.map_view()[k])
            && rev.map_view()[imported_sources.map_view()[k]] == k
        ) by {
            let j = choose|j: int|
                0 <= j < imported_sources.keys_spec().len()
                    && imported_sources.keys_spec()[j] == k;
            imported_sources.lemma_map_view_at(j);
            let b = imported_sources.vals_spec()[j];
            assert(b == imported_sources.map_view()[k]);
            assert(rev.map_view().dom().contains(b));
        };
        assert forall|b: BlockId|
            #[trigger] rev.map_view().dom().contains(b)
        implies (
            imported_sources.map_view().dom().contains(rev.map_view()[b])
            && imported_sources.map_view()[rev.map_view()[b]] == b
        ) by {
            let j = choose|j: int|
                0 <= j < imported_sources.keys_spec().len()
                    && imported_sources.keys_spec()[j] == rev.map_view()[b]
                    && imported_sources.vals_spec()[j] == b;
            imported_sources.lemma_map_view_at(j);
        };
    }
    Ok(rev)
}

/// Validates every block id in `imported_sources` names a block the restored block table holds.
fn check_imported_sources(
    pairs: &Vec<(ImportSourceKey, BlockId)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < pairs.len()
        invariant
            0 <= i <= pairs@.len(),
        decreases pairs@.len() - i,
    {
        check_block_id(pairs[i].1, block_table)?;
        i = i + 1;
    }
    Ok(())
}

/// Validates every block id in `placing` names a block the restored block table holds.
fn check_placing(
    placing: &Vec<(u64, Placing)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < placing.len()
        invariant
            0 <= i <= placing@.len(),
        decreases placing@.len() - i,
    {
        let blocks = &placing[i].1.blocks;
        let mut b: usize = 0;
        while b < blocks.len()
            invariant
                0 <= b <= blocks@.len(),
            decreases blocks@.len() - b,
        {
            check_block_id(blocks[b].0, block_table)?;
            b = b + 1;
        }
        i = i + 1;
    }
    Ok(())
}

/// Validates every block id in `places` names a block the restored block table holds.
fn check_places(
    places: &Vec<((u32, u64), u64)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < places.len()
        invariant
            0 <= i <= places@.len(),
        decreases places@.len() - i,
    {
        let bid = places[i].1;
        if bid >= block_table.len() as u64 {
            return Err(no_block(bid as usize));
        }
        check_block_id(bid as usize, block_table)?;
        i = i + 1;
    }
    Ok(())
}

/// Restores all arena ledgers from `ledgers`.
fn ledgers_from_snapshot(
    ledgers: &Vec<LedgerSnapshot>,
) -> (res: Result<DenseMap<LedgerId, Arenas>, String>)
    ensures
        match res {
            Ok(map) => {
                &&& map.wf()
                &&& forall|q: LedgerId|
                    #[trigger] map.dom_spec().contains(q) ==> {
                        &&& map.map_view()[q].wf()
                        &&& map.map_view()[q].spec_ledger() == q
                    }
                &&& forall|q: LedgerId, idx: u32, h: super::arena::Held|
                    map.dom_spec().contains(q) ==> !(#[trigger] map.map_view()[q].unheld_contains_spec(idx, h))
                &&& ledgers_state(map.map_view()) == pairs_map(snapshot_ledgers_pairs(ledgers@))
            }
            Err(_) => true,
        },
{
    let mut map: DenseMap<LedgerId, Arenas> = DenseMap::new();
    let mut i: usize = 0;
    while i < ledgers.len()
        invariant
            0 <= i <= ledgers@.len(),
            map.wf(),
            forall|q: LedgerId| #[trigger] map.dom_spec().contains(q) ==> {
                &&& map.map_view()[q].wf()
                &&& map.map_view()[q].spec_ledger() == q
            },
            forall|q: LedgerId, idx: u32, h: super::arena::Held|
                map.dom_spec().contains(q) ==> !(#[trigger] map.map_view()[q].unheld_contains_spec(idx, h)),
            ledgers_state(map.map_view())
                =~= pairs_map(snapshot_ledgers_pairs(ledgers@).subrange(0, i as int)),
        decreases ledgers@.len() - i,
    {
        let ledger = match Arenas::restore(&ledgers[i]) {
            Some(ledger) => ledger,
            None => return Err("an arena ledger of the snapshot is not well formed".to_owned()),
        };
        let key = (ledgers[i].owner, ledgers[i].tag);
        let ghost before = map.map_view();
        let ghost value = ledger;
        let _ = map.insert(key, ledger);
        proof {
            lemma_pairs_map_push(snapshot_ledgers_pairs(ledgers@), i as int);
            assert(
                ledgers_state(map.map_view())
                    =~= ledgers_state(before).insert(key, ledger_state(value.view()))
            );
            assert(
                snapshot_ledgers_pairs(ledgers@)[i as int] == (key, ledger_state(value.view()))
            );
        }
        i = i + 1;
    }
    proof {
        assert(
            snapshot_ledgers_pairs(ledgers@).subrange(0, ledgers@.len() as int)
                =~= snapshot_ledgers_pairs(ledgers@)
        );
    }
    Ok(map)
}

// -------------------------------------------------------------------------
// The blocks of a snapshot fit its regions
// -------------------------------------------------------------------------

/// Run `k` of block `b` exists in `blocks`.
pub(crate) open spec fn has_run(blocks: Seq<Option<Block>>, b: int, k: int) -> bool {
    &&& 0 <= b < blocks.len()
    &&& blocks[b].is_some()
    &&& 0 <= k < blocks[b].unwrap().runs@.len()
}

/// Run `k` of block `b`.
pub(crate) open spec fn run_of(blocks: Seq<Option<Block>>, b: int, k: int) -> Run {
    blocks[b].unwrap().runs@[k]
}

/// Run `(b1, k1)` comes before run `(b2, k2)`, by block and then by run.
pub(crate) open spec fn run_before(b1: int, k1: int, b2: int, k2: int) -> bool {
    b1 < b2 || (b1 == b2 && k1 < k2)
}

/// A run lies in its region's span and shares no unit with the region's free or outside runs.
pub(crate) open spec fn run_fits(regions: Seq<Region>, run: Run) -> bool {
    &&& (run.region as int) < regions.len()
    &&& run.wf(
        run.region,
        regions[run.region as int].span_spec().0,
        regions[run.region as int].span_spec().1,
    )
    &&& regions[run.region as int].free_set().disjoint(run.unit_set())
    &&& regions[run.region as int].outside_set().disjoint(run.unit_set())
}

/// Spec predicate: whether entry `e` appears in `s`.
pub(crate) open spec fn run_entry_in_seq(s: Seq<(Run, usize, usize)>, e: (Run, usize, usize)) -> bool {
    exists|j: int| 0 <= j < s.len() && s[j] == e
}

/// Bottom-up O(R log R) merge sort of `(Run, block_idx, run_idx)` by `(run.region, run.first)`,
/// preserving exact membership in both directions (`S9-011`).
fn sort_run_entries(items: &mut Vec<(Run, usize, usize)>)
    ensures
        final(items)@.len() == old(items)@.len(),
        forall|k: int| 0 <= k < old(items)@.len()
            ==> run_entry_in_seq(final(items)@, #[trigger] old(items)@[k]),
        forall|k: int| 0 <= k < final(items)@.len()
            ==> run_entry_in_seq(old(items)@, #[trigger] final(items)@[k]),
{
    let n = items.len();
    if n <= 1 {
        proof {
            assert forall|k: int| 0 <= k < items@.len() implies run_entry_in_seq(items@, #[trigger] old(items)@[k]) by {
                assert(items@[k] == old(items)@[k]);
            };
            assert forall|k: int| 0 <= k < items@.len() implies run_entry_in_seq(old(items)@, #[trigger] items@[k]) by {
                assert(old(items)@[k] == items@[k]);
            };
        }
        return;
    }
    proof {
        assert forall|k: int| 0 <= k < items@.len() implies run_entry_in_seq(items@, #[trigger] old(items)@[k]) by {
            assert(items@[k] == old(items)@[k]);
        };
        assert forall|k: int| 0 <= k < items@.len() implies run_entry_in_seq(old(items)@, #[trigger] items@[k]) by {
            assert(old(items)@[k] == items@[k]);
        };
    }
    let mut width: usize = 1;
    while width < n
        invariant
            items@.len() == n,
            n == old(items)@.len(),
            width >= 1,
            forall|k: int| 0 <= k < n ==> run_entry_in_seq(items@, #[trigger] old(items)@[k]),
            forall|k: int| 0 <= k < n ==> run_entry_in_seq(old(items)@, #[trigger] items@[k]),
        decreases if n > width { n - width } else { 0 },
    {
        let mut out: Vec<(Run, usize, usize)> = Vec::with_capacity(n);
        let mut left: usize = 0;
        while left < n
            invariant
                items@.len() == n,
                n == old(items)@.len(),
                out@.len() == left,
                0 <= left <= n,
                width >= 1,
                forall|k: int| 0 <= k < n ==> run_entry_in_seq(items@, #[trigger] old(items)@[k]),
                forall|k: int| 0 <= k < n ==> run_entry_in_seq(old(items)@, #[trigger] items@[k]),
                forall|k: int| 0 <= k < left ==> run_entry_in_seq(out@, #[trigger] items@[k]),
                forall|k: int| 0 <= k < out@.len() ==> run_entry_in_seq(old(items)@, #[trigger] out@[k]),
            decreases n - left,
        {
            let mid = if width < n - left { left + width } else { n };
            let right = if width < n - mid { mid + width } else { n };
            let mut a = left;
            let mut b = mid;
            while a < mid && b < right
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(items@, #[trigger] old(items)@[k]),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| (0 <= k < a || (mid <= k < b)) ==> run_entry_in_seq(out@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> run_entry_in_seq(old(items)@, #[trigger] out@[k]),
                decreases (mid - a) + (right - b),
            {
                let x = items[a];
                let y = items[b];
                if x.0.region > y.0.region || (x.0.region == y.0.region && x.0.first > y.0.first) {
                    let ghost prev_out = out@;
                    out.push(y);
                    proof {
                        assert forall|k: int| (0 <= k < a || (mid <= k < b + 1))
                            implies run_entry_in_seq(out@, #[trigger] items@[k])
                        by {
                            if k == b as int {
                                assert(out@[prev_out.len() as int] == items@[b as int]);
                            } else {
                                assert(run_entry_in_seq(prev_out, items@[k]));
                                let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j] == items@[k];
                                assert(out@[j] == items@[k]);
                            }
                        };
                    }
                    b = b + 1;
                } else {
                    let ghost prev_out = out@;
                    out.push(x);
                    proof {
                        assert forall|k: int| (0 <= k < a + 1 || (mid <= k < b))
                            implies run_entry_in_seq(out@, #[trigger] items@[k])
                        by {
                            if k == a as int {
                                assert(out@[prev_out.len() as int] == items@[a as int]);
                            } else {
                                assert(run_entry_in_seq(prev_out, items@[k]));
                                let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j] == items@[k];
                                assert(out@[j] == items@[k]);
                            }
                        };
                    }
                    a = a + 1;
                }
            }
            while a < mid
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a <= mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(items@, #[trigger] old(items)@[k]),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| (0 <= k < a || (mid <= k < b)) ==> run_entry_in_seq(out@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> run_entry_in_seq(old(items)@, #[trigger] out@[k]),
                decreases mid - a,
            {
                let ghost prev_out = out@;
                out.push(items[a]);
                proof {
                    assert forall|k: int| (0 <= k < a + 1 || (mid <= k < b))
                        implies run_entry_in_seq(out@, #[trigger] items@[k])
                    by {
                        if k == a as int {
                            assert(out@[prev_out.len() as int] == items@[a as int]);
                        } else {
                            assert(run_entry_in_seq(prev_out, items@[k]));
                            let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j] == items@[k];
                            assert(out@[j] == items@[k]);
                        }
                    };
                }
                a = a + 1;
            }
            while b < right
                invariant
                    items@.len() == n,
                    n == old(items)@.len(),
                    left <= a == mid <= b <= right <= n,
                    out@.len() == left + (a - left) + (b - mid),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(items@, #[trigger] old(items)@[k]),
                    forall|k: int| 0 <= k < n ==> run_entry_in_seq(old(items)@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < b ==> run_entry_in_seq(out@, #[trigger] items@[k]),
                    forall|k: int| 0 <= k < out@.len() ==> run_entry_in_seq(old(items)@, #[trigger] out@[k]),
                decreases right - b,
            {
                let ghost prev_out = out@;
                out.push(items[b]);
                proof {
                    assert forall|k: int| 0 <= k < b + 1
                        implies run_entry_in_seq(out@, #[trigger] items@[k])
                    by {
                        if k == b as int {
                            assert(out@[prev_out.len() as int] == items@[b as int]);
                        } else {
                            assert(run_entry_in_seq(prev_out, items@[k]));
                            let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j] == items@[k];
                            assert(out@[j] == items@[k]);
                        }
                    };
                }
                b = b + 1;
            }
            left = right;
        }
        proof {
            let ghost prev_items = items@;
            assert forall|k: int| 0 <= k < n implies run_entry_in_seq(out@, #[trigger] old(items)@[k]) by {
                assert(run_entry_in_seq(prev_items, old(items)@[k]));
                let j = choose|j: int| 0 <= j < n && prev_items[j] == old(items)@[k];
                assert(run_entry_in_seq(out@, prev_items[j]));
            };
        }
        *items = out;
        if width > n - width {
            break;
        }
        width = width + width;
    }
}

/// Whether every block's runs lie in their regions' spans apart from the regions' free and
/// outside runs, and no two runs of the blocks share a unit; runs in O(|runs| log |runs|) time
/// and O(|runs|) memory via sorted interval sweep (`S9-011`). Empty slots of the block table hold
/// no runs.
fn blocks_fit(blocks: &Vec<Option<Block>>, regions: &Vec<Region>) -> (ok: bool)
    requires
        regions@.len() <= 255,
        forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
        forall|b: int|
            0 <= b < blocks@.len() && (#[trigger] blocks@[b]).is_some()
                ==> blocks@[b].unwrap().refs > 0,
    ensures
        ok ==> forall|b: int| 0 <= b < blocks@.len() ==> match #[trigger] blocks@[b] {
            None => true,
            Some(block) => block.wf(regions@),
        },
        ok ==> blocks_disjoint(blocks@),
{
    let mut entries: Vec<(Run, usize, usize)> = Vec::new();
    let mut b: usize = 0;
    while b < blocks.len()
        invariant
            regions@.len() <= 255,
            forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
            forall|x: int|
                0 <= x < b && (#[trigger] blocks@[x]).is_some()
                    ==> blocks@[x].unwrap().runs@.len() <= usize::MAX,
            0 <= b <= blocks@.len(),
            forall|b1: int, k1: int|
                #![trigger run_of(blocks@, b1, k1)]
                has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, 0) ==> {
                    &&& run_fits(regions@, run_of(blocks@, b1, k1))
                    &&& run_entry_in_seq(entries@, (run_of(blocks@, b1, k1), b1 as usize, k1 as usize))
                },
            forall|p: int| 0 <= p < entries@.len() ==> run_fits(regions@, (#[trigger] entries@[p]).0),
        decreases blocks@.len() - b,
    {
        let block = match &blocks[b] {
            Some(block) => block,
            None => {
                b = b + 1;
                continue;
            },
        };
        let _block_runs_len = block.runs.len();
        let mut k: usize = 0;
        while k < block.runs.len()
            invariant
                regions@.len() <= 255,
                forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
                forall|x: int|
                    0 <= x < b && (#[trigger] blocks@[x]).is_some()
                        ==> blocks@[x].unwrap().runs@.len() <= usize::MAX,
                0 <= b < blocks@.len(),
                blocks@[b as int] == Some(*block),
                block.runs@.len() <= usize::MAX,
                0 <= k <= block.runs@.len(),
                forall|b1: int, k1: int|
                    #![trigger run_of(blocks@, b1, k1)]
                    has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, k as int) ==> {
                        &&& run_fits(regions@, run_of(blocks@, b1, k1))
                        &&& run_entry_in_seq(entries@, (run_of(blocks@, b1, k1), b1 as usize, k1 as usize))
                    },
                forall|p: int| 0 <= p < entries@.len() ==> run_fits(regions@, (#[trigger] entries@[p]).0),
            decreases block.runs@.len() - k,
        {
            let run = block.runs[k];
            proof {
                assert(run == run_of(blocks@, b as int, k as int));
            }
            if run.region as usize >= regions.len() {
                return false;
            }
            let region = &regions[run.region as usize];
            if run.count == 0
                || run.first < region.span.0
                || run.first as u64 + run.count as u64 > region.span.1 as u64
            {
                return false;
            }
            if runs_overlap(&region.free, run.first, run.count)
                || runs_overlap(&region.outside, run.first, run.count)
            {
                return false;
            }
            let ghost prev_entries = entries@;
            entries.push((run, b, k));
            proof {
                assert forall|b1: int, k1: int|
                    #![trigger run_of(blocks@, b1, k1)]
                    has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, (k + 1) as int)
                    implies (
                        run_fits(regions@, run_of(blocks@, b1, k1))
                        && run_entry_in_seq(entries@, (run_of(blocks@, b1, k1), b1 as usize, k1 as usize))
                    )
                by {
                    if b1 == b as int && k1 == k as int {
                        assert(entries@[prev_entries.len() as int] == (run, b, k));
                    } else {
                        assert(run_before(b1, k1, b as int, k as int));
                        let j = choose|j: int| 0 <= j < prev_entries.len()
                            && prev_entries[j] == (run_of(blocks@, b1, k1), b1 as usize, k1 as usize);
                        assert(entries@[j] == prev_entries[j]);
                    }
                };
            }
            k = k + 1;
        }
        b = b + 1;
    }

    let ghost unsorted = entries@;
    sort_run_entries(&mut entries);
    proof {
        assert forall|p: int| 0 <= p < entries@.len() implies run_fits(regions@, (#[trigger] entries@[p]).0) by {
            assert(run_entry_in_seq(unsorted, entries@[p]));
            let q = choose|q: int| 0 <= q < unsorted.len() && unsorted[q] == entries@[p];
            assert(run_fits(regions@, unsorted[q].0));
        };
        assert forall|b1: int, k1: int|
            #![trigger run_of(blocks@, b1, k1)]
            has_run(blocks@, b1, k1)
            implies (
                run_fits(regions@, run_of(blocks@, b1, k1))
                && run_entry_in_seq(entries@, (run_of(blocks@, b1, k1), b1 as usize, k1 as usize))
            )
        by {
            assert(run_before(b1, k1, blocks@.len() as int, 0));
            let target = (run_of(blocks@, b1, k1), b1 as usize, k1 as usize);
            assert(run_entry_in_seq(unsorted, target));
            let q = choose|q: int| 0 <= q < unsorted.len() && unsorted[q] == target;
            assert(run_entry_in_seq(entries@, unsorted[q]));
        };
    }

    let mut i: usize = 1;
    while i < entries.len()
        invariant
            1 <= i <= entries@.len() || entries@.len() == 0,
            forall|p: int| 0 <= p < entries@.len() ==> run_fits(regions@, (#[trigger] entries@[p]).0),
            forall|x: int, y: int|
                0 <= x < y < i && y < entries@.len() ==> (
                    (#[trigger] entries@[x]).0.region < (#[trigger] entries@[y]).0.region
                    || (entries@[x].0.region == entries@[y].0.region
                        && entries@[x].0.end_spec() <= entries@[y].0.first as int)
                ),
        decreases if entries@.len() > i { entries@.len() - i } else { 0 },
    {
        let prev = entries[i - 1].0;
        let cur = entries[i].0;
        if prev.region > cur.region {
            return false;
        }
        if prev.region == cur.region && prev.first + prev.count > cur.first {
            return false;
        }
        proof {
            assert(prev.count > 0 && cur.count > 0);
            assert forall|x: int, y: int|
                0 <= x < y < i + 1 && y < entries@.len() implies (
                    (#[trigger] entries@[x]).0.region < (#[trigger] entries@[y]).0.region
                    || (entries@[x].0.region == entries@[y].0.region
                        && entries@[x].0.end_spec() <= entries@[y].0.first as int)
                )
            by {
                if y == i as int && x < (i - 1) as int {
                    assert(entries@[x].0.region < prev.region
                        || (entries@[x].0.region == prev.region && entries@[x].0.end_spec() <= prev.first as int));
                    assert(prev.first < prev.end_spec());
                }
            };
        }
        i = i + 1;
    }

    proof {
        assert forall|b1: int, k1: int, b2: int, k2: int|
            #![trigger run_of(blocks@, b1, k1), run_of(blocks@, b2, k2)]
            has_run(blocks@, b1, k1)
                && has_run(blocks@, b2, k2)
                && (b1 != b2 || k1 != k2)
                && run_of(blocks@, b1, k1).region == run_of(blocks@, b2, k2).region
            implies run_of(blocks@, b1, k1).unit_set().disjoint(run_of(blocks@, b2, k2).unit_set())
        by {
            let e1 = (run_of(blocks@, b1, k1), b1 as usize, k1 as usize);
            let e2 = (run_of(blocks@, b2, k2), b2 as usize, k2 as usize);
            assert(0 <= b1 < blocks@.len() <= usize::MAX);
            assert(0 <= b2 < blocks@.len() <= usize::MAX);
            assert(0 <= k1 < blocks@[b1].unwrap().runs@.len() <= usize::MAX);
            assert(0 <= k2 < blocks@[b2].unwrap().runs@.len() <= usize::MAX);
            assert(e1.1 as int == b1 && e1.2 as int == k1);
            assert(e2.1 as int == b2 && e2.2 as int == k2);
            assert(e1 != e2);
            let p1 = choose|p: int| 0 <= p < entries@.len() && entries@[p] == e1;
            let p2 = choose|p: int| 0 <= p < entries@.len() && entries@[p] == e2;
            assert(p1 != p2);
            if p1 < p2 {
                assert(entries@[p1].0.end_spec() <= entries@[p2].0.first as int);
            } else {
                assert(entries@[p2].0.end_spec() <= entries@[p1].0.first as int);
            }
        };
        assert forall|x: int| 0 <= x < blocks@.len() implies match #[trigger] blocks@[x] {
            None => true,
            Some(block) => block.wf(regions@),
        } by {
            if blocks@[x].is_some() {
                let block = blocks@[x].unwrap();
                assert forall|k: int| 0 <= k < block.runs@.len() implies run_fits(
                    regions@,
                    #[trigger] block.runs@[k],
                ) by {
                    assert(has_run(blocks@, x, k));
                    assert(run_of(blocks@, x, k) == block.runs@[k]);
                };
                assert forall|ia: int, ib: int|
                    #![trigger block.runs@[ia], block.runs@[ib]]
                    0 <= ia < ib < block.runs@.len()
                        && block.runs@[ia].region == block.runs@[ib].region
                    implies block.runs@[ia].unit_set().disjoint(block.runs@[ib].unit_set())
                by {
                    assert(run_of(blocks@, x, ia) == block.runs@[ia]);
                    assert(run_of(blocks@, x, ib) == block.runs@[ib]);
                    assert(has_run(blocks@, x, ia) && has_run(blocks@, x, ib));
                };
            }
        };
        assert forall|b1: int, b2: int, k1: int, k2: int|
            #![trigger blocks@[b1].unwrap().runs@[k1], blocks@[b2].unwrap().runs@[k2]]
            0 <= b1 < blocks@.len()
                && 0 <= b2 < blocks@.len()
                && b1 != b2
                && blocks@[b1].is_some()
                && blocks@[b2].is_some()
                && 0 <= k1 < blocks@[b1].unwrap().runs@.len()
                && 0 <= k2 < blocks@[b2].unwrap().runs@.len()
                && blocks@[b1].unwrap().runs@[k1].region == blocks@[b2].unwrap().runs@[k2].region
            implies blocks@[b1]
                .unwrap()
                .runs@[k1]
                .unit_set()
                .disjoint(blocks@[b2].unwrap().runs@[k2].unit_set())
        by {
            assert(run_of(blocks@, b1, k1) == blocks@[b1].unwrap().runs@[k1]);
            assert(run_of(blocks@, b2, k2) == blocks@[b2].unwrap().runs@[k2]);
            assert(has_run(blocks@, b1, k1) && has_run(blocks@, b2, k2));
        };
    }
    true
}

/// Reconstructs per-page cross-ledger publish pins on mutable ledgers from every sibling ledger's
/// active external publish flights and open/pending publish demands during
/// [`BufferPool::from_snapshot`]. Preserves [`ledgers_state`] identically so `FORMATS` stays 17.
fn restore_cross_ledger_publish_pins(ledgers: &mut DenseMap<LedgerId, Arenas>)
    requires
        old(ledgers).wf(),
        forall|q: LedgerId|
            #[trigger] old(ledgers).dom_spec().contains(q) ==> {
                &&& old(ledgers).map_view()[q].wf()
                &&& old(ledgers).map_view()[q].spec_ledger() == q
            },
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            old(ledgers).dom_spec().contains(q) ==> !(#[trigger] old(ledgers).map_view()[q].unheld_contains_spec(idx, h)),
    ensures
        final(ledgers).wf(),
        forall|q: LedgerId|
            #[trigger] final(ledgers).dom_spec().contains(q) ==> {
                &&& final(ledgers).map_view()[q].wf()
                &&& final(ledgers).map_view()[q].spec_ledger() == q
            },
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            final(ledgers).dom_spec().contains(q) ==> !(#[trigger] final(ledgers).map_view()[q].unheld_contains_spec(idx, h)),
        ledgers_state(final(ledgers).map_view()) == ledgers_state(old(ledgers).map_view()),
{
    let ghost orig = old(ledgers).map_view();
    let mut pins: Vec<(LedgerId, Page)> = Vec::new();
    let n = ledgers.len();
    let mut i: usize = 0;
    while i < n
        invariant
            ledgers.wf(),
            ledgers.map_view() == orig,
            forall|q: LedgerId| #[trigger] ledgers.dom_spec().contains(q) ==> {
                &&& ledgers.map_view()[q].wf()
                &&& ledgers.map_view()[q].spec_ledger() == q
            },
            n == ledgers.keys_spec().len(),
            0 <= i <= n,
        decreases n - i,
    {
        proof {
            ledgers.lemma_map_view_at(i as int);
        }
        let ro_key = *ledgers.key_at(i);
        let pages = ledgers.val_at(i).active_external_publish_pages();
        let mut p: usize = 0;
        while p < pages.len()
            invariant
                0 <= p <= pages@.len(),
            decreases pages@.len() - p,
        {
            pins.push((ro_key, pages[p]));
            p = p + 1;
        }
        i = i + 1;
    }
    let mut pi: usize = 0;
    while pi < pins.len()
        invariant
            ledgers.wf(),
            forall|q: LedgerId| #[trigger] ledgers.dom_spec().contains(q) ==> {
                &&& ledgers.map_view()[q].wf()
                &&& ledgers.map_view()[q].spec_ledger() == q
            },
            forall|q: LedgerId, idx: u32, h: super::arena::Held|
                ledgers.dom_spec().contains(q) ==> !(#[trigger] ledgers.map_view()[q].unheld_contains_spec(idx, h)),
            ledgers_state(ledgers.map_view()) == ledgers_state(orig),
            0 <= pi <= pins@.len(),
        decreases pins@.len() - pi,
    {
        let (ro_key, page) = pins[pi];
        // The first other ledger holding the page's arena, by its index: the pin is restored in
        // place, so the ledgers keep the order the image states them in, which the pool's
        // iterations over its ledgers follow.
        let mut target: Option<usize> = None;
        let len = ledgers.len();
        let mut li: usize = 0;
        while li < len
            invariant
                ledgers.wf(),
                len == ledgers.keys_spec().len(),
                0 <= li <= len,
                match target {
                    Some(t) => t < len,
                    None => true,
                },
            decreases len - li,
        {
            let k = *ledgers.key_at(li);
            if target.is_none()
                && (k.0.0 != ro_key.0.0 || k.0.1 != ro_key.0.1 || k.1 != ro_key.1)
                && ledgers.val_at(li).arena_bytes(page.arena).is_some()
            {
                target = Some(li);
            }
            li = li + 1;
        }
        if let Some(rw) = target {
            proof {
                ledgers.lemma_map_view_at(rw as int);
            }
            let ghost rw_key = ledgers.keys_spec()[rw as int];
            let ghost pre_map = ledgers.map_view();
            {
                let mut rw_ledger = super::arena::Arenas::vacant();
                ledgers.swap_val(rw, &mut rw_ledger);
                proof {
                    assert(pre_map.dom().contains(rw_key));
                    assert(rw_ledger == pre_map[rw_key]);
                }
                rw_ledger.restore_page_pin(page);
                ledgers.swap_val(rw, &mut rw_ledger);
                proof {
                    let post_map = ledgers.map_view();
                    assert forall|q: LedgerId| #[trigger] ledgers.dom_spec().contains(q)
                        implies ledgers.map_view()[q].wf()
                            && ledgers.map_view()[q].spec_ledger() == q by {
                        if q != rw_key {
                            assert(pre_map.dom().contains(q));
                        }
                    };
                    assert(ledgers_state(post_map) =~= ledgers_state(pre_map)) by {
                        assert(post_map.dom() =~= pre_map.dom());
                        assert forall|q: LedgerId| #[trigger] post_map.dom().contains(q)
                            implies ledger_state(post_map[q].view()) == ledger_state(pre_map[q].view()) by {
                            if q != rw_key {
                                assert(post_map[q] == pre_map[q]);
                            }
                        };
                    };
                }
            }
        }
        pi = pi + 1;
    }
}

/// Reconstructs per-page copy-write compaction pins on owning ledgers from every live in-flight
/// `Copy` in `copies` whose destination block `cp.write` holds placed pages during
/// [`BufferPool::from_snapshot`]. Preserves [`ledgers_state`] identically so snapshot formats stay
/// unchanged.
fn restore_copy_write_pins(
    ledgers: &mut DenseMap<LedgerId, Arenas>,
    copies: &DenseMap<(QueueId, RequestId), Vec<Copy>>,
    blocks: &Vec<Option<Block>>,
)
    requires
        old(ledgers).wf(),
        copies.wf(),
        forall|q: LedgerId|
            #[trigger] old(ledgers).dom_spec().contains(q) ==> {
                &&& old(ledgers).map_view()[q].wf()
                &&& old(ledgers).map_view()[q].spec_ledger() == q
            },
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            old(ledgers).dom_spec().contains(q) ==> !(#[trigger] old(ledgers).map_view()[q].unheld_contains_spec(idx, h)),
    ensures
        final(ledgers).wf(),
        forall|q: LedgerId|
            #[trigger] final(ledgers).dom_spec().contains(q) ==> {
                &&& final(ledgers).map_view()[q].wf()
                &&& final(ledgers).map_view()[q].spec_ledger() == q
            },
        forall|q: LedgerId, idx: u32, h: super::arena::Held|
            final(ledgers).dom_spec().contains(q) ==> !(#[trigger] final(ledgers).map_view()[q].unheld_contains_spec(idx, h)),
        ledgers_state(final(ledgers).map_view()) == ledgers_state(old(ledgers).map_view()),
{
    let ghost orig = old(ledgers).map_view();
    let mut pins: Vec<Page> = Vec::new();
    let cn = copies.len();
    let mut ti: usize = 0;
    while ti < cn
        invariant
            copies.wf(),
            cn == copies.keys_spec().len(),
            0 <= ti <= cn,
        decreases cn - ti,
    {
        let list = copies.val_at(ti);
        let mut ci: usize = 0;
        while ci < list.len()
            invariant
                0 <= ci <= list@.len(),
            decreases list@.len() - ci,
        {
            let bid = list[ci].write;
            if bid < blocks.len() {
                if let Some(b) = &blocks[bid] {
                    if let Some(paged) = &b.paged {
                        let mut pi: usize = 0;
                        while pi < paged.pages.len()
                            invariant
                                0 <= pi <= paged.pages@.len(),
                            decreases paged.pages@.len() - pi,
                        {
                            if let crate::storage::Location::Page(page) = paged.pages[pi] {
                                pins.push(page);
                            }
                            pi = pi + 1;
                        }
                    }
                }
            }
            ci = ci + 1;
        }
        ti = ti + 1;
    }
    let mut pi: usize = 0;
    while pi < pins.len()
        invariant
            ledgers.wf(),
            forall|q: LedgerId| #[trigger] ledgers.dom_spec().contains(q) ==> {
                &&& ledgers.map_view()[q].wf()
                &&& ledgers.map_view()[q].spec_ledger() == q
            },
            forall|q: LedgerId, idx: u32, h: super::arena::Held|
                ledgers.dom_spec().contains(q) ==> !(#[trigger] ledgers.map_view()[q].unheld_contains_spec(idx, h)),
            ledgers_state(ledgers.map_view()) == ledgers_state(orig),
            0 <= pi <= pins@.len(),
        decreases pins@.len() - pi,
    {
        let page = pins[pi];
        let mut target: Option<usize> = None;
        let len = ledgers.len();
        let mut li: usize = 0;
        while li < len
            invariant
                ledgers.wf(),
                len == ledgers.keys_spec().len(),
                0 <= li <= len,
                match target {
                    Some(t) => t < len,
                    None => true,
                },
            decreases len - li,
        {
            if target.is_none() && ledgers.val_at(li).arena_bytes(page.arena).is_some() {
                target = Some(li);
            }
            li = li + 1;
        }
        if let Some(idx) = target {
            proof {
                ledgers.lemma_map_view_at(idx as int);
            }
            let ghost key = ledgers.keys_spec()[idx as int];
            let ghost pre_map = ledgers.map_view();
            {
                let mut ledger = super::arena::Arenas::vacant();
                ledgers.swap_val(idx, &mut ledger);
                proof {
                    assert(pre_map.dom().contains(key));
                    assert(ledger == pre_map[key]);
                }
                ledger.restore_write_pin(page);
                ledgers.swap_val(idx, &mut ledger);
                proof {
                    let post_map = ledgers.map_view();
                    assert forall|q: LedgerId| #[trigger] ledgers.dom_spec().contains(q)
                        implies ledgers.map_view()[q].wf()
                            && ledgers.map_view()[q].spec_ledger() == q by {
                        if q != key {
                            assert(pre_map.dom().contains(q));
                        }
                    };
                    assert(ledgers_state(post_map) =~= ledgers_state(pre_map)) by {
                        assert(post_map.dom() =~= pre_map.dom());
                        assert forall|q: LedgerId| #[trigger] post_map.dom().contains(q)
                            implies ledger_state(post_map[q].view()) == ledger_state(pre_map[q].view()) by {
                            if q != key {
                                assert(post_map[q] == pre_map[q]);
                            }
                        };
                    };
                }
            }
        }
        pi = pi + 1;
    }
}

/// Validates that every persisted unpublished publish-retry entry names a slot of the restored
/// block table. The slot may be empty: the pool keeps a retry whose block it reclaimed until the
/// retry comes up, and drops it then.
fn check_unpublished(
    entries: &Vec<(UnpublishedKey, UnpublishedItem)>,
    block_table: &Vec<Option<Block>>,
) -> Result<(), String> {
    let mut i: usize = 0;
    while i < entries.len()
        invariant
            0 <= i <= entries@.len(),
        decreases entries@.len() - i,
    {
        let ((k_bid, _, _), item) = entries[i];
        if k_bid >= block_table.len() || item.block >= block_table.len() {
            return Err("the snapshot's unpublished retry names an unknown block".to_owned());
        }
        i = i + 1;
    }
    Ok(())
}

/// Whether two held move ends name the same move: the same ledger and the same move number.
pub(crate) open spec fn same_move(a: HeldEnd, b: HeldEnd) -> bool {
    a.ledger == b.ledger && a.id == b.id
}

/// No two held move ends of `held_ends` name the same move: a move ends once, by consuming its
/// token, so a pool holds back at most one end of each move.
pub(crate) open spec fn held_ends_distinct(held_ends: Seq<HeldEnd>) -> bool {
    forall|i: int, j: int|
        #![trigger held_ends[i], held_ends[j]]
        0 <= i < j < held_ends.len() ==> !same_move(held_ends[i], held_ends[j])
}

/// Refuses held move ends two of which name the same move ([`held_ends_distinct`]). A held end
/// whose ledger or move is gone, or whose block no live copy reads any more, is a state a pool
/// holds between two inputs and resolves at its next release of held ends, so it is accepted.
fn check_held_ends(held_ends: &Option<Vec<HeldEnd>>) -> (res: Result<(), String>)
    ensures
        res.is_ok() ==> held_ends_distinct(held_ends_state(*held_ends)),
{
    let list = match held_ends {
        Some(list) => list,
        None => return Ok(()),
    };
    let mut j: usize = 0;
    while j < list.len()
        invariant
            0 <= j <= list@.len(),
            *held_ends == Some(*list),
            forall|a: int, b: int|
                #![trigger list@[a], list@[b]]
                0 <= a < b < j ==> !same_move(list@[a], list@[b]),
        decreases list@.len() - j,
    {
        // The ends before `j` are distinct; `j` is compared with each of them.
        let mut i: usize = 0;
        while i < j
            invariant
                0 <= i <= j < list@.len(),
                forall|a: int| 0 <= a < i ==> !same_move(#[trigger] list@[a], list@[j as int]),
            decreases j - i,
        {
            let (earlier, later) = (&list[i], &list[j]);
            if earlier.ledger.0.0 == later.ledger.0.0 && earlier.ledger.0.1 == later.ledger.0.1
                && earlier.ledger.1 == later.ledger.1 && earlier.id == later.id
            {
                return Err("the snapshot holds back two ends of one move".to_owned());
            }
            i = i + 1;
        }
        j = j + 1;
    }
    Ok(())
}

// -------------------------------------------------------------------------
// Copy fill-disjointness validation
// -------------------------------------------------------------------------

/// Whether copy `i` of task list `x` comes before position `(a, n)` in the order the check
/// below visits the copies: by list, then by position in the list.
spec fn copy_visited(x: int, i: int, a: int, n: int) -> bool {
    x < a || (x == a && i < n)
}

/// Every fill copy visited before `(a, n)` has its memories in `filled`'s union for the block it
/// writes.
spec fn fills_covered(
    lists: Seq<Vec<Copy>>,
    filled: Map<BlockId, Memories>,
    a: int,
    n: int,
) -> bool {
    forall|x: int, i: int|
        0 <= x < lists.len()
            && 0 <= i < lists[x]@.len()
            && copy_visited(x, i, a, n)
            && (#[trigger] lists[x]@[i]).fill
            ==> filled.dom().contains(lists[x]@[i].write)
                && filled[lists[x]@[i].write].holds_spec(lists[x]@[i].memory)
}

/// Every two distinct copies visited before `(a, n)` are fill-disjoint.
spec fn fills_disjoint_before(lists: Seq<Vec<Copy>>, a: int, n: int) -> bool {
    forall|x: int, i: int, y: int, j: int|
        #![trigger lists[x]@[i], lists[y]@[j]]
        0 <= x < lists.len()
            && 0 <= i < lists[x]@.len()
            && 0 <= y < lists.len()
            && 0 <= j < lists[y]@.len()
            && copy_visited(x, i, a, n)
            && copy_visited(y, j, a, n)
            && (x != y || i != j)
            ==> super::copy_fill_disjoint_pair(lists[x]@[i], lists[y]@[j])
}

/// Whether no two fill copies of the snapshot, in one task or in two, write overlapping memories
/// of one block.
fn copies_fill_disjoint_check(copies: &DenseMap<(QueueId, RequestId), Vec<Copy>>) -> (ok: bool)
    requires
        copies.wf(),
    ensures
        ok ==> super::copies_fill_disjoint(copies.map_view()),
{
    let mut filled: DenseMap<BlockId, Memories> = DenseMap::new();
    proof {
        copies.lemma_wf_lens();
    }
    let mut a: usize = 0;
    while a < copies.len()
        invariant
            copies.wf(),
            filled.wf(),
            0 <= a <= copies.keys_spec().len(),
            copies.vals_spec().len() == copies.keys_spec().len(),
            fills_covered(copies.vals_spec(), filled.map_view(), a as int, 0),
            fills_disjoint_before(copies.vals_spec(), a as int, 0),
        decreases copies.keys_spec().len() - a,
    {
        let la = copies.val_at(a);
        let mut i: usize = 0;
        while i < la.len()
            invariant
                copies.wf(),
                filled.wf(),
                a < copies.keys_spec().len(),
                copies.vals_spec().len() == copies.keys_spec().len(),
                la@ == copies.vals_spec()[a as int]@,
                0 <= i <= la@.len(),
                fills_covered(copies.vals_spec(), filled.map_view(), a as int, i as int),
                fills_disjoint_before(copies.vals_spec(), a as int, i as int),
            decreases la@.len() - i,
        {
            let c = &la[i];
            if c.fill {
                let prev = match filled.get(&c.write) {
                    Some(u) => *u,
                    None => Memories::NONE,
                };
                if prev.meets(c.memory) {
                    return false;
                }
                let ghost pre = filled.map_view();
                let _ = filled.insert(c.write, prev.union(c.memory));
                proof {
                    let lists = copies.vals_spec();
                    let p = prev.0;
                    let m = c.memory.0;
                    assert(lists[a as int]@[i as int] == *c);
                    assert forall|y: int, j: int|
                        0 <= y < lists.len()
                            && 0 <= j < lists[y]@.len()
                            && copy_visited(y, j, a as int, i as int)
                        implies super::copy_fill_disjoint_pair(*c, #[trigger] lists[y]@[j])
                            && super::copy_fill_disjoint_pair(lists[y]@[j], *c)
                    by {
                        let v = lists[y]@[j];
                        if v.fill && v.write == c.write {
                            assert(pre.dom().contains(c.write));
                            let vm = v.memory.0;
                            assert((p & vm) == vm);
                            assert((m & vm) == 0u64 && (vm & m) == 0u64) by (bit_vector)
                                requires
                                    (p & vm) == vm,
                                    (p & m) == 0u64,
                            ;
                        }
                    };
                    assert(fills_disjoint_before(lists, a as int, (i + 1) as int));
                    assert forall|x: int, k: int|
                        0 <= x < lists.len()
                            && 0 <= k < lists[x]@.len()
                            && copy_visited(x, k, a as int, (i + 1) as int)
                            && (#[trigger] lists[x]@[k]).fill
                        implies filled.map_view().dom().contains(lists[x]@[k].write)
                            && filled.map_view()[lists[x]@[k].write]
                                .holds_spec(lists[x]@[k].memory)
                    by {
                        let v = lists[x]@[k];
                        let vm = v.memory.0;
                        if v.write == c.write {
                            if x == a as int && k == i as int {
                                assert(((p | m) & m) == m) by (bit_vector);
                            } else {
                                assert((p & vm) == vm);
                                assert(((p | m) & vm) == vm) by (bit_vector)
                                    requires
                                        (p & vm) == vm,
                                ;
                            }
                        }
                    };
                }
            } else {
                proof {
                    let lists = copies.vals_spec();
                    assert(lists[a as int]@[i as int] == *c);
                    assert(fills_disjoint_before(lists, a as int, (i + 1) as int));
                    assert(fills_covered(lists, filled.map_view(), a as int, (i + 1) as int));
                }
            }
            i = i + 1;
        }
        proof {
            let lists = copies.vals_spec();
            assert forall|x: int, k: int|
                0 <= x < lists.len() && 0 <= k < lists[x]@.len()
                implies #[trigger] copy_visited(x, k, (a + 1) as int, 0)
                    == copy_visited(x, k, a as int, la@.len() as int)
            by {};
            assert(fills_covered(lists, filled.map_view(), (a + 1) as int, 0));
            assert(fills_disjoint_before(lists, (a + 1) as int, 0));
        }
        a = a + 1;
    }
    proof {
        let lists = copies.vals_spec();
        assert forall|k: (QueueId, RequestId)|
            #![trigger copies.map_view()[k]]
            copies.dom_spec().contains(k)
            implies super::copy_list_fill_disjoint(copies.map_view()[k]@)
        by {
            let idx = choose|idx: int|
                0 <= idx < copies.keys_spec().len() && copies.keys_spec()[idx] == k;
            copies.lemma_map_view_at(idx);
            assert forall|i: int, j: int|
                #![trigger lists[idx]@[i], lists[idx]@[j]]
                0 <= i < j < lists[idx]@.len()
                implies super::copy_fill_disjoint_pair(lists[idx]@[i], lists[idx]@[j])
            by {
                assert(copy_visited(idx, i, a as int, 0) && copy_visited(idx, j, a as int, 0));
            };
        };
        assert forall|k1: (QueueId, RequestId), k2: (QueueId, RequestId), i1: int, i2: int|
            #![trigger copies.map_view()[k1]@[i1], copies.map_view()[k2]@[i2]]
            copies.dom_spec().contains(k1)
                && copies.dom_spec().contains(k2)
                && k1 != k2
                && 0 <= i1 < copies.map_view()[k1]@.len()
                && 0 <= i2 < copies.map_view()[k2]@.len()
            implies super::copy_fill_disjoint_pair(
                copies.map_view()[k1]@[i1],
                copies.map_view()[k2]@[i2],
            )
        by {
            let x = choose|idx: int|
                0 <= idx < copies.keys_spec().len() && copies.keys_spec()[idx] == k1;
            let y = choose|idx: int|
                0 <= idx < copies.keys_spec().len() && copies.keys_spec()[idx] == k2;
            copies.lemma_map_view_at(x);
            copies.lemma_map_view_at(y);
            assert(x != y);
            assert(copy_visited(x, i1, a as int, 0) && copy_visited(y, i2, a as int, 0));
            assert(lists[x]@[i1] == copies.map_view()[k1]@[i1]);
            assert(lists[y]@[i2] == copies.map_view()[k2]@[i2]);
        };
    }
    true
}

// -------------------------------------------------------------------------
// The block table and free list a snapshot states
// -------------------------------------------------------------------------

/// The numbers `0..count`, which a snapshot of a format that states no block numbers gives its
/// blocks.
fn dense_numbers(count: usize) -> (res: Vec<BlockId>)
    ensures
        res@ == Seq::new(count as nat, |i: int| i as BlockId),
{
    let mut numbers: Vec<BlockId> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            0 <= i <= count,
            numbers@ =~= Seq::new(i as nat, |j: int| j as BlockId),
        decreases count - i,
    {
        numbers.push(i);
        i = i + 1;
    }
    numbers
}

/// The number of `true` entries of `marks`.
spec fn count_marked(marks: Seq<bool>) -> nat
    decreases marks.len(),
{
    if marks.len() == 0 {
        0
    } else {
        count_marked(marks.drop_last()) + if marks.last() { 1nat } else { 0nat }
    }
}

/// An unmarked entry once marked counts one more.
proof fn lemma_count_marked_set(marks: Seq<bool>, i: int)
    requires
        0 <= i < marks.len(),
        !marks[i],
    ensures
        count_marked(marks.update(i, true)) == count_marked(marks) + 1,
    decreases marks.len(),
{
    let set = marks.update(i, true);
    if i == marks.len() - 1 {
        assert(set.drop_last() =~= marks.drop_last());
    } else {
        assert(set.drop_last() =~= marks.drop_last().update(i, true));
        lemma_count_marked_set(marks.drop_last(), i);
    }
}

/// At most every entry is marked.
proof fn lemma_count_marked_le(marks: Seq<bool>)
    ensures
        count_marked(marks) <= marks.len(),
    decreases marks.len(),
{
    if marks.len() > 0 {
        lemma_count_marked_le(marks.drop_last());
    }
}

/// When as many entries are marked as there are entries, every entry is marked.
proof fn lemma_count_marked_all(marks: Seq<bool>)
    requires
        count_marked(marks) == marks.len(),
    ensures
        forall|i: int| 0 <= i < marks.len() ==> #[trigger] marks[i],
    decreases marks.len(),
{
    if marks.len() > 0 {
        let rest = marks.drop_last();
        lemma_count_marked_le(rest);
        lemma_count_marked_all(rest);
        assert forall|i: int| 0 <= i < marks.len() implies #[trigger] marks[i] by {
            if i < rest.len() {
                assert(rest[i] == marks[i]);
            }
        };
    }
}

/// The pool's block table and free list that a snapshot's `blocks`, block numbers and free list
/// state: a table of `blocks.len() + free.len()` slots holding block `blocks[i]` at slot
/// `numbers[i]` and nothing elsewhere, with each block's derived holder counts (`cached`,
/// `owned`, `refs`) reset for [`BufferPool::recount`], and the free list as stated.
///
/// The table has one slot for each block and one for each entry of the free list, so numbers
/// that name distinct slots of the table and a free list that names distinct other slots of it
/// leave no slot out: the restored free list names every empty slot exactly once.
///
/// # Errors
///
/// Refuses a snapshot that states block numbers without a free list or the reverse, numbers
/// that are fewer or more than its blocks, number two blocks alike or a block past the table,
/// and a free list that names a slot past the table, a slot holding a block, or one slot twice.
fn block_table_from_snapshot(
    blocks: Vec<Block>,
    numbers: Option<Vec<BlockId>>,
    free: Option<Vec<BlockId>>,
) -> (res: Result<(Vec<Option<Block>>, Vec<BlockId>), String>)
    ensures
        match res {
            Ok((table, free_list)) => {
                &&& blocks_state(table@) == placed_blocks_state(
                    blocks@,
                    stated_numbers(numbers, blocks@.len()),
                    (blocks@.len() + stated_free(free).len()) as nat,
                )
                &&& free_list@ == stated_free(free)
                &&& free_blocks_wf(free_list@, table@)
                &&& forall|b: int|
                    0 <= b < table@.len() && (#[trigger] table@[b]).is_some()
                        ==> table@[b].unwrap().refs > 0
            },
            Err(_) => true,
        },
{
    let ghost orig = blocks@;
    let ghost stated_n = stated_numbers(numbers, blocks@.len());
    let ghost stated_f = stated_free(free);
    let count = blocks.len();
    let (numbers, free) = match numbers {
        Some(numbers) => match free {
            Some(free) => (numbers, free),
            None => return Err("the snapshot states block numbers without a free list".to_owned()),
        },
        None => match free {
            Some(_) => {
                return Err("the snapshot states a free list without block numbers".to_owned());
            },
            None => (dense_numbers(count), Vec::new()),
        },
    };
    proof {
        assert(numbers@ =~= stated_n);
        assert(free@ =~= stated_f);
    }
    if numbers.len() != count {
        return Err("the snapshot's blocks and block numbers differ in number".to_owned());
    }
    if free.len() > usize::MAX - count {
        return Err("the snapshot's block table has more slots than a pool".to_owned());
    }
    let slots = count + free.len();

    // Every slot starts empty and unmarked; `marked[b]` records whether a block or an entry of
    // the free list seen so far takes slot `b`.
    let mut table: Vec<Option<Block>> = Vec::with_capacity(slots);
    let mut marked: Vec<bool> = Vec::with_capacity(slots);
    let mut z: usize = 0;
    while z < slots
        invariant
            0 <= z <= slots,
            table@.len() == z,
            marked@.len() == z,
            forall|b: int| 0 <= b < z ==> (#[trigger] table@[b]).is_none() && !marked@[b],
            count_marked(marked@) == 0,
        decreases slots - z,
    {
        let ghost before = marked@;
        table.push(None);
        marked.push(false);
        proof {
            assert(marked@.drop_last() =~= before);
        }
        z = z + 1;
    }
    proof {
        assert(
            blocks_state(table@)
                =~= placed_blocks_state(orig.subrange(0, 0), numbers@, slots as nat)
        );
    }

    // Each block goes to the slot of its number, which no other block takes.
    let mut rev = vec_reverse(blocks);
    let mut i: usize = 0;
    while rev.len() > 0
        invariant
            count == orig.len(),
            numbers@.len() == count,
            i as int + rev@.len() == orig.len(),
            forall|j: int| 0 <= j < rev@.len() ==> (#[trigger] rev@[j]) == orig[orig.len() - 1 - j],
            table@.len() == slots,
            marked@.len() == slots,
            forall|b: int| 0 <= b < slots ==> (#[trigger] marked@[b]) == table@[b].is_some(),
            count_marked(marked@) == i,
            blocks_state(table@)
                == placed_blocks_state(orig.subrange(0, i as int), numbers@, slots as nat),
            forall|b: int|
                0 <= b < table@.len() && (#[trigger] table@[b]).is_some()
                    ==> table@[b].unwrap().refs > 0,
        decreases rev@.len(),
    {
        if let Some(mut block) = rev.pop() {
            let ghost orig_b = block;
            let number = numbers[i];
            if number >= slots || marked[number] {
                return Err(
                    "the snapshot numbers two blocks alike or a block past its block table".to_owned(),
                );
            }
            block.cached = None;
            block.owned = 0;
            block.refs = 1;
            let ghost table_before = table@;
            let ghost marked_before = marked@;
            table.set(number, Some(block));
            marked.set(number, true);
            proof {
                assert(orig_b == orig[i as int]);
                assert(block.state() == orig_b.state());
                lemma_placed_blocks_push(orig, numbers@, slots as nat, i as int);
                assert(
                    blocks_state(table@)
                        =~= blocks_state(table_before).update(number as int, Some(block.state()))
                );
                lemma_count_marked_set(marked_before, number as int);
            }
            i = i + 1;
        }
    }
    proof {
        assert(orig.subrange(0, orig.len() as int) =~= orig);
    }

    // Each entry of the free list names a slot no block and no earlier entry takes.
    let mut k: usize = 0;
    while k < free.len()
        invariant
            table@.len() == slots,
            marked@.len() == slots,
            slots == count + free@.len(),
            0 <= k <= free@.len(),
            count_marked(marked@) == count + k,
            forall|b: int| 0 <= b < slots && (#[trigger] table@[b]).is_some() ==> marked@[b],
            forall|j: int|
                0 <= j < k ==> {
                    &&& ((#[trigger] free@[j]) as int) < slots
                    &&& table@[free@[j] as int].is_none()
                    &&& marked@[free@[j] as int]
                },
            forall|j1: int, j2: int|
                #![trigger free@[j1], free@[j2]]
                0 <= j1 < j2 < k ==> free@[j1] != free@[j2],
            forall|b: int|
                0 <= b < slots && (#[trigger] marked@[b]) ==> table@[b].is_some() || exists|j: int|
                    0 <= j < k && free@[j] == b as BlockId,
        decreases free@.len() - k,
    {
        let slot = free[k];
        if slot >= slots || marked[slot] {
            return Err(
                "the snapshot's free list names a slot twice or one that holds a block".to_owned(),
            );
        }
        let ghost before = marked@;
        marked.set(slot, true);
        proof {
            lemma_count_marked_set(before, slot as int);
            assert forall|j: int| 0 <= j < k + 1 implies {
                &&& ((#[trigger] free@[j]) as int) < slots
                &&& table@[free@[j] as int].is_none()
                &&& marked@[free@[j] as int]
            } by {
                if j < k {
                    assert(before[free@[j] as int]);
                }
            };
            assert forall|j1: int, j2: int|
                #![trigger free@[j1], free@[j2]]
                0 <= j1 < j2 < k + 1 implies free@[j1] != free@[j2]
            by {
                if j2 == k as int {
                    assert(before[free@[j1] as int]);
                }
            };
            assert forall|b: int|
                0 <= b < slots && (#[trigger] marked@[b]) implies table@[b].is_some() || exists|j: int|
                    0 <= j < k + 1 && free@[j] == b as BlockId
            by {
                if b == slot as int {
                    assert(free@[k as int] == slot);
                } else {
                    assert(before[b]);
                }
            };
        }
        k = k + 1;
    }

    // Every slot is marked, as many as there are slots: an empty slot is one the free list names.
    proof {
        lemma_count_marked_all(marked@);
        reveal(free_blocks_wf);
        assert forall|c: BlockId|
            (c as int) < table@.len() && (#[trigger] table@[c as int]).is_none()
            implies free@.contains(c)
        by {
            assert(marked@[c as int]);
        };
    }
    Ok((table, free))
}

// -------------------------------------------------------------------------
// Restoring a pool from its snapshot
// -------------------------------------------------------------------------

impl BufferPool {
    /// Reconstructs a pool from its [`Snapshot`]: the restored pool holds the representation
    /// invariant and its state is the snapshot's ([`Snapshot::state`]); the counts the pool
    /// derives from its holders are counted again.
    ///
    /// # Errors
    ///
    /// Fails if the snapshot names a block it does not hold, holds a block with no holder,
    /// numbers more regions or memories than a pool does, contains an ill-formed region, quota,
    /// ledger or owner table, has blocks whose runs leave their regions or share units, numbers
    /// two blocks alike or a block past its block table, or states a free list that does not name
    /// every empty slot of the table exactly once.
    pub(crate) fn from_snapshot(snapshot: Snapshot) -> (res: Result<Self, String>)
        ensures
            match res {
                Ok(pool) => pool.safe_inv() && pool.state() == snapshot.state(),
                Err(_) => true,
            },
    {
        let ghost snap_state = snapshot.state();
        let Snapshot {
            classes: raw_classes,
            regions: raw_regions,
            spaces: raw_spaces,
            memories: raw_memories,
            quota: raw_quota,
            segments: raw_segments,
            blocks: raw_blocks,
            cache: raw_cache,
            owners: raw_owners,
            groups: raw_groups,
            copies: raw_copies,
            responses: raw_responses,
            sessions: raw_sessions,
            trial: raw_trial,
            numbers: raw_numbers,
            limits: raw_limits,
            now: raw_now,
            completions: raw_completions,
            started: raw_started,
            stopped: raw_stopped,
            holds: raw_holds,
            lends: raw_lends,
            imports: raw_imports,
            imported_sources: raw_imported_sources,
            next_block_uid: raw_next_block_uid,
            borrows: raw_borrows,
            follows: raw_follows,
            peer_follows: raw_peer_follows,
            transfers: raw_transfers,
            ledgers: raw_ledgers,
            placing: raw_placing,
            places: raw_places,
            next_set: raw_next_set,
            dual_borrowed: raw_dual_borrowed,
            mapped: raw_mapped,
            unpublished: raw_unpublished,
            issued: raw_issued,
            held_ends: raw_held_ends,
            block_numbers: raw_block_numbers,
            free_blocks: raw_free_blocks,
            admission_closed: raw_admission_closed,
            repoint_sessions: raw_repoint_sessions,
            undone_sessions: raw_undone_sessions,
        } = snapshot;

        if raw_regions.len() > 255 {
            return Err("the snapshot numbers more regions than a pool".to_owned());
        }
        if raw_memories.len() > Memories::CAPACITY {
            return Err("the snapshot numbers more memories than a pool".to_owned());
        }
        if raw_spaces.len() > super::topology::SPACES {
            return Err("the snapshot numbers more memory spaces than a pool".to_owned());
        }
        if raw_quota.len() != raw_spaces.len() || raw_segments.len() != raw_spaces.len() {
            return Err(
                "the snapshot's memory spaces, quotas and segment tables differ in number".to_owned(),
            );
        }
        // The block table with every block at its number and the free list, both as the imaged
        // pool had them; the derived holder counts are reset for `recount()`.
        let (blocks, free_blocks) =
            block_table_from_snapshot(raw_blocks, raw_block_numbers, raw_free_blocks)?;

        // Validate every region against `Region::wf(r as u8)` and recompute `free_units`.
        let ghost orig_regions = raw_regions@;
        let num_regions = raw_regions.len();
        let mut rev_regions = vec_reverse(raw_regions);
        let mut regions: Vec<Region> = Vec::with_capacity(num_regions);
        let mut r: usize = 0;
        while rev_regions.len() > 0
            invariant
                num_regions == orig_regions.len(),
                orig_regions.len() <= 255,
                r as int + rev_regions@.len() == orig_regions.len(),
                forall|j: int|
                    0 <= j < rev_regions@.len()
                        ==> (#[trigger] rev_regions@[j])
                            == orig_regions[orig_regions.len() - 1 - j],
                regions@.len() == r,
                forall|x: int| 0 <= x < r ==> (#[trigger] regions@[x]).wf(x as u8),
                regions_state(regions@) =~= regions_state(orig_regions).subrange(0, r as int),
            decreases rev_regions@.len(),
        {
            if let Some(raw_region) = rev_regions.pop() {
                let ghost orig_r = raw_region;
                if raw_region.id as usize != r {
                    return Err(no_region(r));
                }
                let region = match Region::from_snapshot(raw_region) {
                    Some(region) => region,
                    None => return Err(no_region(r)),
                };
                let ghost before = regions@;
                regions.push(region);
                proof {
                    assert(orig_r == orig_regions[r as int]);
                    assert(region.state() == orig_r.state());
                    assert(regions@ =~= before.push(region));
                    assert(
                        regions_state(orig_regions).subrange(0, r as int + 1)
                            =~= regions_state(orig_regions)
                                .subrange(0, r as int)
                                .push(orig_r.state())
                    );
                }
                r = r + 1;
            }
        }
        proof {
            assert(
                regions_state(orig_regions).subrange(0, num_regions as int)
                    =~= regions_state(orig_regions)
            );
        }

        if !blocks_fit(&blocks, &regions) {
            return Err("the snapshot's blocks leave their regions or share units".to_owned());
        }

        // Validate every space's free quota ranges in place.
        let mut q: usize = 0;
        while q < raw_quota.len()
            invariant
                0 <= q <= raw_quota@.len(),
                forall|x: int| 0 <= x < q ==> ranges_wf((#[trigger] raw_quota@[x])@),
            decreases raw_quota@.len() - q,
        {
            if !check_ranges(&raw_quota[q]) {
                return Err(
                    "the snapshot's quota of a memory space is not well formed".to_owned(),
                );
            }
            q = q + 1;
        }

        // Validate block indices across all holder tables before building maps.
        check_cache(&raw_cache, &blocks)?;
        check_groups(&raw_groups, &blocks)?;
        check_copies(&raw_copies, &blocks)?;
        check_block_list_pairs(&raw_holds, &blocks)?;
        check_imported_sources(&raw_imported_sources, &blocks)?;
        check_block_list_pairs(&raw_borrows, &blocks)?;
        check_placing(&raw_placing, &blocks)?;
        check_places(&raw_places, &blocks)?;
        check_unpublished(&raw_unpublished, &blocks)?;
        check_held_ends(&raw_held_ends)?;

        let classes = pairs_into_map(raw_classes);
        let cache = pairs_into_map(raw_cache);
        let owners = owners_into_map(raw_owners, &blocks)?;
        let groups = pairs_into_map(raw_groups);
        let ghost pre_sync_regions = regions@;
        super::sync_immutable_partners(&mut regions, &groups);
        proof {
            super::lemma_regions_partner_only_preserves(
                pre_sync_regions,
                regions@,
                blocks@,
                groups.vals_spec(),
            );
            assert(regions_state(regions@) =~= regions_state(pre_sync_regions));
        }
        let copies = pairs_into_map(raw_copies);
        if !copies_fill_disjoint_check(&copies) {
            return Err("the snapshot's fill copies overlap on a block and memory".to_owned());
        }
        let responses = pairs_into_map(raw_responses);
        let sessions = pairs_into_map(raw_sessions);
        let trial = pairs_into_map(raw_trial);
        let admission_closed: Vec<ClientId> = match raw_admission_closed {
            Some(closed) => closed,
            None => Vec::new(),
        };
        let repoint_sessions: Vec<ClientId> = match raw_repoint_sessions {
            Some(sessions) => sessions,
            None => Vec::new(),
        };
        let undone_sessions: Vec<ClientId> = match raw_undone_sessions {
            Some(sessions) => sessions,
            None => Vec::new(),
        };
        let numbers = pairs_into_map(raw_numbers);
        let holds = pairs_into_map(raw_holds);
        let lends = pairs_into_map(raw_lends);
        let imports = pairs_into_map(raw_imports);
        let imported_sources = pairs_into_map(raw_imported_sources);
        let imported_by_block = build_imported_by_block(&imported_sources)?;
        let borrows = pairs_into_map(raw_borrows);
        let follows = pairs_into_map(raw_follows);
        let peer_follows = pairs_into_map(raw_peer_follows);
        let transfers = match raw_transfers {
            Some(transfers) => transfers,
            None => Vec::new(),
        };
        let mut ledgers = ledgers_from_snapshot(&raw_ledgers)?;
        restore_cross_ledger_publish_pins(&mut ledgers);
        restore_copy_write_pins(&mut ledgers, &copies, &blocks);
        let mut dirty_ledgers: DenseMap<LedgerId, ()> = DenseMap::new();
        let mut dl_i: usize = 0;
        while dl_i < ledgers.len()
            invariant
                ledgers.wf(),
                dirty_ledgers.wf(),
                0 <= dl_i <= ledgers.keys_spec().len(),
            decreases ledgers.keys_spec().len() - dl_i,
        {
            if ledgers.val_at(dl_i).has_retirements() {
                let _ = dirty_ledgers.insert(*ledgers.key_at(dl_i), ());
            }
            dl_i = dl_i + 1;
        }
        let placing = pairs_into_map(raw_placing);
        let places = pairs_into_map(raw_places);
        let mapped = pairs_into_map(raw_mapped);
        let unpublished = pairs_into_map(raw_unpublished);
        let unpublished_queues = super::pages::Paging::build_unpublished_queues(&unpublished);
        // An image of a format before `HOST_RESERVATIONS` states no reservations issued.
        let issued: u64 = match raw_issued {
            Some(issued) => issued,
            None => 0,
        };
        // An image of a format before `HELD_ENDS` states no held move end.
        let ghost raw_held_state = held_ends_state(raw_held_ends);
        let held_ends = match raw_held_ends {
            Some(list) => list,
            None => Vec::new(),
        };
        proof {
            assert(held_ends@ =~= raw_held_state);
        }

        let completions = vec_into_queue(raw_completions);
        let started = vec_into_queue(raw_started);
        let stopped = vec_into_queue(raw_stopped);

        let ghost orig_blocks = blocks;
        let ghost orig_free = free_blocks;
        let ghost orig_cache = cache;
        let ghost orig_holds = holds;
        let mut store = super::blocks::BlockStore {
            blocks,
            free_blocks,
            next_block_uid: raw_next_block_uid,
            cache,
            trial_keys: DenseMap::new(),
            non_paged_keys: DenseMap::new(),
            holds,
        };
        proof {
            reveal(super::non_paged_keys_wf);
            store.cache.lemma_wf_lens();
        }
        let clen = store.cache.len();
        let mut ci: usize = 0;
        while ci < clen
            invariant
                store.cache.wf(),
                store.trial_keys.wf(),
                super::non_paged_keys_wf(store.non_paged_keys),
                clen == store.cache.keys_spec().len(),
                clen == store.cache.vals_spec().len(),
                0 <= ci <= clen,
                forall|j: int| 0 <= j < ci && super::entry_has_trial(store.cache.vals_spec()[j])
                    ==> store.trial_keys.dom_spec().contains(#[trigger] store.cache.keys_spec()[j]),
                store.blocks == orig_blocks,
                store.free_blocks == orig_free,
                store.next_block_uid == raw_next_block_uid,
                store.cache == orig_cache,
                store.holds == orig_holds,
            decreases clen - ci,
        {
            let key = *store.cache.key_at(ci);
            let has_trial: bool;
            let mut host_region: Option<u8> = None;
            let mut dev_regions: Vec<u8> = Vec::new();
            {
                let entry = store.cache.val_at(ci);
                has_trial = super::blocks::BlockStore::entry_has_trial_exec(entry);
                if let Some((hid, _, _)) = entry.host {
                    if hid < store.blocks.len() {
                        if let Some(b) = &store.blocks[hid] {
                            host_region = Some(b.region());
                        }
                    }
                }
                let mut d: usize = 0;
                while d < entry.device.len()
                    invariant
                        0 <= d <= entry.device@.len(),
                    decreases entry.device@.len() - d,
                {
                    let bid = entry.device[d].0;
                    if bid < store.blocks.len() {
                        if let Some(b) = &store.blocks[bid] {
                            if b.paged.is_none() {
                                dev_regions.push(b.region());
                            }
                        }
                    }
                    d = d + 1;
                }
            }
            if has_trial {
                let _ = store.trial_keys.insert(key, ());
            }
            if let Some(reg) = host_region {
                store.non_paged_add(reg, key);
            }
            let mut dr: usize = 0;
            while dr < dev_regions.len()
                invariant
                    super::non_paged_keys_wf(store.non_paged_keys),
                    store.trial_keys.wf(),
                    store.blocks == orig_blocks,
                    store.free_blocks == orig_free,
                    store.next_block_uid == raw_next_block_uid,
                    store.cache == orig_cache,
                    store.holds == orig_holds,
                    forall|j: int| 0 <= j < ci && super::entry_has_trial(store.cache.vals_spec()[j])
                        ==> store.trial_keys.dom_spec().contains(#[trigger] store.cache.keys_spec()[j]),
                    has_trial ==> store.trial_keys.dom_spec().contains(key),
                    0 <= dr <= dev_regions@.len(),
                decreases dev_regions@.len() - dr,
            {
                store.non_paged_add(dev_regions[dr], key);
                dr = dr + 1;
            }
            ci = ci + 1;
        }
        proof {
            reveal(super::trial_keys_wf);
            assert forall|k: Key|
                #[trigger] store.cache.dom_spec().contains(k) && super::entry_has_trial(store.cache.map_view()[k])
            implies store.trial_keys.dom_spec().contains(k) by {
                let j = choose|j: int| 0 <= j < store.cache.keys_spec().len() && store.cache.keys_spec()[j] == k;
                store.cache.lemma_map_view_at(j);
            };
        }

        let mut pool = Self {
            store,
            topology: super::topology::Topology {
                regions,
                spaces: raw_spaces,
                memories: raw_memories,
                quota: raw_quota,
                segments: raw_segments,
                dual_borrowed: raw_dual_borrowed,
                mapped,
                classes,
                sessions,
                trial,
                issued,
                admission_closed,
                repoint_sessions,
                undone_sessions,
            },
            workload: super::workload::Workload {
                owners,
                groups,
                numbers,
                copies,
                responses,
                limits: raw_limits,
                now: raw_now,
                active_maintenance: None,
                pending_maintenance: FifoQueue::new(),
            },
            handoffs: super::handoffs::Handoffs {
                lends,
                imports,
                imported_sources,
                imported_by_block,
                borrows,
                follows,
                peer_follows,
                transfers,
                traces: DenseMap::new(),
            },
            paging: super::pages::Paging {
                ledgers,
                dirty_ledgers,
                placing,
                places,
                next_set: raw_next_set,
                unpublished,
                unpublished_queues,
                held_ends,
            },
            outbox: super::outbox::Outbox {
                completions,
                started,
                stopped,
                spans: FifoQueue::new(),
                asked: FifoQueue::new(),
                responses_out: FifoQueue::new(),
            },
            read_sets: super::ReadSets::new(),
            _ghost_held: Ghost(super::held_empty()),
            _ghost_priv: Ghost(super::held_empty()),
            _ghost_commit: Ghost(super::held_empty()),
            _ghost_closing: Ghost(None),
        };
        proof {
            reveal(super::pending_maintenance_wf);
            reveal(super::dirty_ledgers_wf);
            reveal(super::topology::spaces_numbered);
            reveal(super::read_set_map_pos);
            assert(pool.state() == snap_state);
            assert(pool.struct_inv());
            assert(super::ghost_held_empty_map(pool._ghost_held@));
            assert(super::ghost_held_empty_map(pool._ghost_priv@));
            assert(super::ghost_held_empty_map(pool._ghost_commit@));
        }
        let ghost restored = pool;
        pool.recount()?;
        pool.verify_regions_covered()?;
        pool.validate_roles()?;
        proof {
            reveal(super::extents_unheld_sound);
            lemma_same_state(pool, restored);
        }
        pool.rebuild_read_sets();
        pool.sync_all_unheld_flags();
        Ok(pool)
    }

    /// Rebuilds the derived O(1) read-set refcount indices (`Workload::copy_read_sets` and
    /// `Handoffs::borrow_read_sets`) and held-end recheck gate from `workload.copies`,
    /// `handoffs.borrows`, `paging.held_ends`, and `store.blocks` during [`Self::from_snapshot`],
    /// establishing [`Self::inv`] without altering [`Self::state`].
    fn rebuild_read_sets(&mut self)
        requires
            old(self).struct_inv(),
            old(self).refs_balanced(),
            super::regions_covered(old(self).topology.regions@, old(self).store.blocks@),
            old(self).roles_inv(),
            super::extents_unheld_sound(
                old(self).paging.ledgers.map_view(),
                old(self).paging.places.map_view(),
                old(self).store.blocks@,
                old(self).store.cache.vals_spec(),
                old(self).handoffs.imported_by_block.dom_spec(),
            ),
            super::ghost_held_empty_map(old(self)._ghost_held@),
            super::ghost_held_empty_map(old(self)._ghost_priv@),
            super::ghost_held_empty_map(old(self)._ghost_commit@),
            old(self).closing_idle(),
        ensures
            final(self).inv(),
            super::ghost_held_empty_map(final(self)._ghost_held@),
            super::ghost_held_empty_map(final(self)._ghost_priv@),
            super::ghost_held_empty_map(final(self)._ghost_commit@),
            final(self).closing_idle(),
            final(self).state() == old(self).state(),
    {
        let mut copy_read_sets: DenseMap<BlockId, u64> = DenseMap::new();
        let mut copy_overflowed = false;
        proof {
            reveal(super::read_set_map_pos);
            self.workload.copies.lemma_wf_lens();
            self.handoffs.borrows.lemma_wf_lens();
        }
        let cn = self.workload.copies.len();
        let mut ti: usize = 0;
        while ti < cn
            invariant
                self.workload.copies.wf(),
                cn == self.workload.copies.vals_spec().len(),
                cn == self.workload.copies.keys_spec().len(),
                0 <= ti <= cn,
                copy_read_sets.wf(),
                super::read_set_map_pos(copy_read_sets),
                !copy_overflowed ==> forall|s: BlockId|
                    #[trigger] super::read_set_map_count(copy_read_sets, s)
                        == crate::collections::seq_sum(
                            self.workload.copies.vals_spec().subrange(0, ti as int),
                            super::f_copy_list_read_set_count(self.store.blocks@, s),
                        ),
            decreases cn - ti,
        {
            let ghost pre_map = copy_read_sets;
            let cs = self.workload.copies.val_at(ti);
            super::invariants::read_set_map_add_copies(
                &self.store.blocks,
                cs,
                &mut copy_read_sets,
                &mut copy_overflowed,
            );
            proof {
                if !copy_overflowed {
                    let sub_pre = self.workload.copies.vals_spec().subrange(0, ti as int);
                    let sub_post = self.workload.copies.vals_spec().subrange(0, ti as int + 1);
                    assert(sub_post =~= sub_pre.push(self.workload.copies.vals_spec()[ti as int]));
                    assert forall|s: BlockId|
                        #[trigger] super::read_set_map_count(copy_read_sets, s)
                            == crate::collections::seq_sum(
                                sub_post,
                                super::f_copy_list_read_set_count(self.store.blocks@, s),
                            )
                    by {
                        crate::collections::lemma_seq_sum_push(
                            sub_pre,
                            self.workload.copies.vals_spec()[ti as int],
                            super::f_copy_list_read_set_count(self.store.blocks@, s),
                        );
                        assert(super::read_set_map_count(pre_map, s)
                            == crate::collections::seq_sum(
                                sub_pre,
                                super::f_copy_list_read_set_count(self.store.blocks@, s),
                            ));
                    };
                }
            }
            ti = ti + 1;
        }

        let mut borrow_read_sets: DenseMap<BlockId, u64> = DenseMap::new();
        let mut borrow_overflowed = false;
        let bn = self.handoffs.borrows.len();
        let mut bi: usize = 0;
        while bi < bn
            invariant
                self.handoffs.borrows.wf(),
                bn == self.handoffs.borrows.vals_spec().len(),
                bn == self.handoffs.borrows.keys_spec().len(),
                0 <= bi <= bn,
                borrow_read_sets.wf(),
                super::read_set_map_pos(borrow_read_sets),
                !borrow_overflowed ==> forall|s: BlockId|
                    #[trigger] super::read_set_map_count(borrow_read_sets, s)
                        == crate::collections::seq_sum(
                            self.handoffs.borrows.vals_spec().subrange(0, bi as int),
                            super::f_bid_list_set_count(self.store.blocks@, s),
                        ),
            decreases bn - bi,
        {
            let ghost pre_map = borrow_read_sets;
            let blks = self.handoffs.borrows.val_at(bi);
            super::invariants::read_set_map_add_bids(
                &self.store.blocks,
                blks,
                &mut borrow_read_sets,
                &mut borrow_overflowed,
            );
            proof {
                if !borrow_overflowed {
                    let sub_pre = self.handoffs.borrows.vals_spec().subrange(0, bi as int);
                    let sub_post = self.handoffs.borrows.vals_spec().subrange(0, bi as int + 1);
                    assert(sub_post =~= sub_pre.push(self.handoffs.borrows.vals_spec()[bi as int]));
                    assert forall|s: BlockId|
                        #[trigger] super::read_set_map_count(borrow_read_sets, s)
                            == crate::collections::seq_sum(
                                sub_post,
                                super::f_bid_list_set_count(self.store.blocks@, s),
                            )
                    by {
                        crate::collections::lemma_seq_sum_push(
                            sub_pre,
                            self.handoffs.borrows.vals_spec()[bi as int],
                            super::f_bid_list_set_count(self.store.blocks@, s),
                        );
                        assert(super::read_set_map_count(pre_map, s)
                            == crate::collections::seq_sum(
                                sub_pre,
                                super::f_bid_list_set_count(self.store.blocks@, s),
                            ));
                    };
                }
            }
            bi = bi + 1;
        }

        let mut read_sets = super::ReadSets {
            copy_counts: copy_read_sets,
            copy_overflowed,
            borrow_counts: borrow_read_sets,
            borrow_overflowed,
            held_end_sets: DenseMap::new(),
            held_ends_recheck: self.paging.held_ends.len() > 0,
            unheld_imported: DenseMap::new(),
        };
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
        }
        let in_len = self.handoffs.imported_sources.len();
        let mut ii: usize = 0;
        while ii < in_len
            invariant
                self.handoffs.imported_sources.wf(),
                in_len == self.handoffs.imported_sources.keys_spec().len(),
                in_len == self.handoffs.imported_sources.vals_spec().len(),
                0 <= ii <= in_len,
                read_sets.copy_counts == copy_read_sets,
                read_sets.copy_overflowed == copy_overflowed,
                read_sets.borrow_counts == borrow_read_sets,
                read_sets.borrow_overflowed == borrow_overflowed,
                read_sets.held_end_sets.wf(),
                read_sets.held_end_sets.dom_spec() =~= Set::empty(),
                read_sets.held_ends_recheck == (self.paging.held_ends@.len() > 0),
                super::unheld_imported_map_wf(read_sets.unheld_imported),
                forall|j: int| 0 <= j < ii ==> {
                    let k = #[trigger] self.handoffs.imported_sources.keys_spec()[j];
                    let bid = self.handoffs.imported_sources.vals_spec()[j];
                    ((bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().refs == 1)
                        ==> super::unheld_imported_has(
                            read_sets.unheld_imported,
                            (k.client, self.store.blocks@[bid as int].unwrap().region_spec()),
                            k,
                        )
                },
            decreases in_len - ii,
        {
            let ik = *self.handoffs.imported_sources.key_at(ii);
            let ibid = *self.handoffs.imported_sources.val_at(ii);
            if self.store.refs(ibid) == 1 {
                let reg = self.store.region(ibid);
                read_sets.unheld_imported_add((ik.client, reg), ik);
            }
            ii = ii + 1;
        }
        self.read_sets = read_sets;
        proof {
            assert(self.workload.copies.vals_spec().subrange(0, cn as int) =~= self.workload.copies.vals_spec());
            assert(self.handoffs.borrows.vals_spec().subrange(0, bn as int) =~= self.handoffs.borrows.vals_spec());
            reveal(super::read_sets_inv_fields);
            reveal(super::read_sets_sound);
            reveal(super::held_ends_sound);
            reveal(super::unheld_imported_sound);
            assert forall|k: ImportSourceKey|
                #[trigger] self.handoffs.imported_sources.dom_spec().contains(k)
            implies {
                let bid = self.handoffs.imported_sources.map_view()[k];
                ((bid as int) < self.store.blocks@.len()
                    && self.store.blocks@[bid as int].is_some()
                    && self.store.blocks@[bid as int].unwrap().refs == 1)
                    ==> super::unheld_imported_has(
                        self.read_sets.unheld_imported,
                        (k.client, self.store.blocks@[bid as int].unwrap().region_spec()),
                        k,
                    )
            } by {
                let j = choose|j: int|
                    0 <= j < in_len && self.handoffs.imported_sources.keys_spec()[j] == k;
                self.handoffs.imported_sources.lemma_map_view_at(j);
                assert(self.handoffs.imported_sources.vals_spec()[j]
                    == self.handoffs.imported_sources.map_view()[k]);
            };
            lemma_same_state(*old(self), *self);
        }
    }
}

} // verus!

/// Whether `value` is its type's zero: an image leaves such a trailing count out, which a reader
/// of any format takes back as zero.
#[cfg(all(not(verus_keep_ghost), feature = "serde"))]
pub(crate) fn is_zero<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

impl BufferPool {
    /// Captures the pool's whole state as a portable [`Snapshot`].
    ///
    /// Every map is stated in the order the pool iterates it, and the pool restored from the
    /// snapshot ([`BufferPool::from_snapshot`]) iterates it in the same order: the pool steps its
    /// ledgers, scans its owners and flushes its retries in that order, so a pool a handover's
    /// successor restores asks the same questions in the same order as the pool it was made from
    /// (`buffer-pool-verify handover`).
    ///
    /// The snapshot is of the newest image format this build writes ([`Self::snapshot_in`]).
    ///
    /// # Errors
    ///
    /// Fails if outputs for the backend are still queued, if any ledger still holds queued
    /// outputs, or if a holder references an absent arena slot.
    pub fn snapshot(&self) -> Result<Snapshot, String> {
        self.snapshot_in(FORMATS.newest())
    }

    /// The pool's snapshot in image format `format`. From [`BLOCK_NUMBERS`] on, the snapshot
    /// names every block by the pool's own number and states the pool's free block list, so the
    /// pool restored from it numbers the blocks it makes next as this pool does; the pool scans
    /// its blocks and frees their pages in the order of their numbers. Before it, the blocks are
    /// numbered by their place in the snapshot, in the order of the pool's numbers, and no free
    /// block list is stated.
    ///
    /// # Errors
    ///
    /// As [`Self::snapshot`].
    pub fn snapshot_in(&self, format: u32) -> Result<Snapshot, String> {
        // Every live block, in ascending order of the pool's numbers (`blocks_scan`).
        let held = self.blocks_scan();
        let own_numbers = format >= BLOCK_NUMBERS;
        let mut index: HashMap<BlockId, BlockId> = HashMap::with_capacity(held.len());
        let mut blocks: Vec<Block> = Vec::with_capacity(held.len());
        for (number, &(bid, _, _)) in held.iter().enumerate() {
            let block = self
                .store
                .blocks
                .get(bid)
                .and_then(|slot| slot.as_ref())
                .ok_or_else(|| "scanned block missing from arena".to_owned())?;
            index.insert(bid, if own_numbers { bid } else { number });
            blocks.push(Block {
                class: block.class,
                runs: block.runs.clone(),
                paged: block.paged.as_ref().map(|pt| PageTable {
                    ledger: pt.ledger,
                    tag: pt.tag,
                    arena: pt.arena,
                    set: pt.set,
                    writer: pt.writer,
                    pages: pt.pages.clone(),
                }),
                encoding: block.encoding,
                valid: block.valid,
                cached: None,
                owned: 0,
                refs: 0,
                committed: block.committed,
                uid: block.uid,
            });
        }
        let remap = |bid: BlockId| -> Result<BlockId, String> {
            index
                .get(&bid)
                .copied()
                .ok_or_else(|| "a holder holds a block the pool does not list".to_owned())
        };

        let mut cache = Vec::with_capacity(self.store.cache.len());
        for (key, entry) in self.store.cache.iter() {
            let mut device = Vec::with_capacity(entry.device.len());
            for &(bid, maker) in &entry.device {
                device.push((remap(bid)?, maker));
            }
            let host = match entry.host {
                Some((bid, maker, enc)) => Some((remap(bid)?, maker, enc)),
                None => None,
            };
            cache.push((
                *key,
                Entry {
                    class: entry.class,
                    device,
                    host,
                    tokens: entry.tokens,
                    remote: entry.remote,
                },
            ));
        }

        let mut owners = Vec::with_capacity(self.workload.owners.len());
        for (&key, found) in self.workload.owners.iter() {
            let mut tables = Vec::with_capacity(found.tables.len());
            for table in &found.tables {
                let mut remapped = Vec::with_capacity(table.len());
                for &(pos, entry_held) in table {
                    let next_held = match entry_held {
                        Held::Private(bid) => Held::Private(remap(bid)?),
                        Held::Shared(bid) => Held::Shared(remap(bid)?),
                    };
                    remapped.push((pos, next_held));
                }
                tables.push(remapped);
            }
            owners.push((
                key,
                Owner {
                    group: found.group,
                    slot: remap(found.slot)?,
                    tables,
                    moving: found.moving,
                },
            ));
        }

        let mut groups = Vec::with_capacity(self.workload.groups.len());
        for (&key, found) in self.workload.groups.iter() {
            let mut deferred = Vec::with_capacity(found.deferred.len());
            for (stamp, work) in &found.deferred {
                let remapped_work = match work {
                    Deferred::Release { blocks: blks } => {
                        let mut mapped = Vec::with_capacity(blks.len());
                        for &bid in blks {
                            mapped.push(remap(bid)?);
                        }
                        Deferred::Release { blocks: mapped }
                    }
                    Deferred::Commit {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        key: commit_key,
                        tokens,
                        rest,
                    } => Deferred::Commit {
                        queue: *queue,
                        request: *request,
                        owner: *owner,
                        class: *class,
                        at: *at,
                        block: remap(*block)?,
                        key: *commit_key,
                        tokens: *tokens,
                        rest: rest.clone(),
                    },
                    Deferred::Seal {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        rest,
                    } => Deferred::Seal {
                        queue: *queue,
                        request: *request,
                        owner: *owner,
                        class: *class,
                        at: *at,
                        block: remap(*block)?,
                        rest: rest.clone(),
                    },
                    Deferred::Lend {
                        queue,
                        request,
                        owner,
                        lease,
                        rest,
                    } => Deferred::Lend {
                        queue: *queue,
                        request: *request,
                        owner: *owner,
                        lease: *lease,
                        rest: rest.clone(),
                    },
                    Deferred::Finish {
                        queue,
                        request,
                        copy,
                        ok,
                        rest,
                    } => Deferred::Finish {
                        queue: *queue,
                        request: *request,
                        copy: *copy,
                        ok: *ok,
                        rest: rest.clone(),
                    },
                    Deferred::Replicate {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        from,
                        to,
                        rest,
                    } => Deferred::Replicate {
                        queue: *queue,
                        request: *request,
                        owner: *owner,
                        class: *class,
                        at: *at,
                        block: remap(*block)?,
                        from: *from,
                        to: *to,
                        rest: rest.clone(),
                    },
                };
                deferred.push((*stamp, remapped_work));
            }
            groups.push((
                key,
                Group {
                    memory: found.memory,
                    slots: found.slots,
                    regions: found.regions.clone(),
                    receives: found.receives.clone(),
                    parts: found.parts.clone(),
                    completed: found.completed,
                    deferred,
                },
            ));
        }

        let mut copies = Vec::with_capacity(self.workload.copies.len());
        for (&key, found) in self.workload.copies.iter() {
            let mut mapped = Vec::with_capacity(found.len());
            for cp in found {
                let mut reads = Vec::with_capacity(cp.reads.len());
                for &bid in &cp.reads {
                    reads.push(remap(bid)?);
                }
                mapped.push(Copy {
                    memory: cp.memory,
                    reads,
                    write: remap(cp.write)?,
                    to: cp.to,
                    fill: cp.fill,
                    deadline: cp.deadline,
                });
            }
            copies.push((key, mapped));
        }

        let mut holds = Vec::with_capacity(self.store.holds.len());
        for (&holder, blks) in self.store.holds.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(remap(bid)?);
            }
            holds.push((holder, mapped));
        }

        let mut borrows = Vec::with_capacity(self.handoffs.borrows.len());
        for (&key, blks) in self.handoffs.borrows.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(remap(bid)?);
            }
            borrows.push((key, mapped));
        }

        // The allocators' questions and moves are tokens the backend takes as they leave: a
        // snapshot is made once it took them, and states the questions and moves open in the
        // ledgers.
        if self.outbox.asked.iter().next().is_some() {
            return Err("outputs for the backend wait to be taken".to_owned());
        }
        if self.outbox.responses_out.iter().next().is_some() {
            return Err("control responses wait to be taken".to_owned());
        }
        if self.outbox.spans.iter().next().is_some() {
            return Err("span events wait to be taken".to_owned());
        }
        if self.has_pending_maintenance() {
            return Err("maintenance work waits to finish".to_owned());
        }
        let mut ledgers = Vec::with_capacity(self.paging.ledgers.len());
        for (_name, ledger) in self.paging.ledgers.iter() {
            let snap = ledger
                .stated()
                .ok_or_else(|| "a ledger's outputs wait to be taken".to_owned())?;
            ledgers.push(snap);
        }

        let mut placing = Vec::with_capacity(self.paging.placing.len());
        for (&set, waiting) in self.paging.placing.iter() {
            let mut remapped_blocks = Vec::with_capacity(waiting.blocks.len());
            for &(bid, class, position, count) in &waiting.blocks {
                remapped_blocks.push((remap(bid)?, class, position, count));
            }
            placing.push((
                set,
                Placing {
                    queue: waiting.queue,
                    request: waiting.request,
                    owner: waiting.owner,
                    blocks: remapped_blocks,
                    then: match &waiting.then {
                        Continuation::Grow { through } => Continuation::Grow { through: *through },
                        Continuation::Copy { completion } => Continuation::Copy {
                            completion: completion.clone(),
                        },
                        Continuation::Task => Continuation::Task,
                    },
                },
            ));
        }

        let mut places = Vec::with_capacity(self.paging.places.len());
        for (&place, &bid) in self.paging.places.iter() {
            places.push((place, remap(bid as BlockId)? as u64));
        }

        let lends: Vec<((ClientId, OwnerId), (u64, u16))> =
            self.handoffs.lends.iter().map(|(&k, &v)| (k, v)).collect();

        let mut imported_sources: Vec<(ImportSourceKey, BlockId)> =
            Vec::with_capacity(self.handoffs.imported_sources.len());
        for (&k, &bid) in self.handoffs.imported_sources.iter() {
            imported_sources.push((k, remap(bid)?));
        }

        let classes: Vec<(ClientId, (Vec<Class>, u8))> = self
            .topology
            .classes
            .iter()
            .map(|(&client, (classes, traj))| (client, (classes.clone(), *traj)))
            .collect();

        let responses: Vec<((QueueId, RequestId), Vec<Key>)> = self
            .workload
            .responses
            .iter()
            .map(|(&key, ks)| (key, ks.clone()))
            .collect();

        let sessions: Vec<(ClientId, u64)> = self
            .topology
            .sessions
            .iter()
            .map(|(&c, &e)| (c, e))
            .collect();

        let trial: Vec<(u64, bool)> = self.topology.trial.iter().map(|(&e, &t)| (e, t)).collect();

        let numbers: Vec<(QueueId, (u64, u64))> = self
            .workload
            .numbers
            .iter()
            .map(|(&q, &n)| (q, n))
            .collect();

        let imports: Vec<((QueueId, RequestId), Import)> = self
            .handoffs
            .imports
            .iter()
            .map(|(&key, imp)| (key, imp.clone()))
            .collect();

        let follows: Vec<((QueueId, RequestId), Follow)> = self
            .handoffs
            .follows
            .iter()
            .map(|(&key, fl)| (key, fl.clone()))
            .collect();

        let peer_follows: Vec<((u64, ClientId, OwnerId), PeerFollow)> = self
            .handoffs
            .peer_follows
            .iter()
            .map(|(&key, pf)| (key, pf.clone()))
            .collect();

        // A transfer names no block, so it needs no renumbering. The image states the transfers
        // in the order the pool keeps them, so a successor's replay steps them alike.
        let transfers: Vec<((ClientId, OwnerId), Transfer)> = self
            .handoffs
            .transfers
            .iter()
            .map(|(key, transfer)| (*key, transfer.clone()))
            .collect();

        let mapped: Vec<((ClientId, u8), u32)> =
            self.topology.mapped.iter().map(|(&k, &v)| (k, v)).collect();

        // A held end names its move by ledger and number, not by block, so it is stated as is.
        let held_ends: Vec<HeldEnd> = self
            .paging
            .held_ends
            .iter()
            .map(|held| HeldEnd {
                ledger: held.ledger,
                owner: held.owner,
                id: held.id,
                after: held.after.clone(),
            })
            .collect();
        let admission_closed = Some(self.topology.admission_closed.clone());
        let repoint_sessions = Some(self.topology.repoint_sessions.clone());
        let undone_sessions = Some(self.topology.undone_sessions.clone());

        let mut unpublished: Vec<(UnpublishedKey, UnpublishedItem)> =
            Vec::with_capacity(self.paging.unpublished.len());
        let mut emitted: HashSet<UnpublishedKey> =
            HashSet::with_capacity(self.paging.unpublished.len());
        let mut push_unpublished = |key: UnpublishedKey, item: UnpublishedItem| {
            if !emitted.insert(key) {
                return;
            }
            let (bid, page_index, arena) = key;
            if own_numbers {
                // The pool keeps a retry whose block it freed until the retry's turn comes, and
                // such retries hold places in the retry queues: the image keeps them all.
                unpublished.push(((bid, page_index, arena), item));
            } else if let Some(&new_bid) = index.get(&bid) {
                let mut remapped = item;
                remapped.block = new_bid;
                unpublished.push(((new_bid, page_index, arena), remapped));
            }
        };
        // State live retries in each target arena's FIFO queue order (`unpublished_queues`),
        // with arenas in ascending order, so `from_snapshot` -> `Paging::build_unpublished_queues`
        // restores every arena's exact pop order (even across swap-removals in `unpublished`) and
        // re-snapshotting is byte-identical.
        let mut queue_arenas: Vec<usize> = (0..self.paging.unpublished_queues.len()).collect();
        queue_arenas.sort_by_key(|&idx| *self.paging.unpublished_queues.key_at(idx));
        for idx in queue_arenas {
            let queue = self.paging.unpublished_queues.val_at(idx);
            for &key in queue.iter() {
                if let Some(&item) = self.paging.unpublished.get(&key) {
                    push_unpublished(key, item);
                }
            }
        }
        // Preserve any entry absent from `unpublished_queues` (cannot arise under normal
        // enqueueing, maintains exact map equivalence if it ever did).
        for (&key, &item) in self.paging.unpublished.iter() {
            push_unpublished(key, item);
        }

        Ok(Snapshot {
            classes,
            regions: self
                .topology
                .regions
                .iter()
                .map(|r| Region {
                    id: r.id,
                    name: r.name.clone(),
                    tier: r.tier,
                    space: r.space,
                    unit_bytes: r.unit_bytes,
                    part_bytes: r.part_bytes,
                    memory: r.memory,
                    closed: r.closed,
                    free: r.free.clone(),
                    outside: r.outside.clone(),
                    units: r.units,
                    span: r.span,
                    returned: r.returned.clone(),
                    free_units: r.free_units,
                    immutable_partner: r.immutable_partner,
                    target_units: r.target_units,
                    reserved: r.reserved.clone(),
                    reserved_units: r.reserved_units,
                })
                .collect(),
            spaces: self.topology.spaces.clone(),
            memories: self.topology.memories.clone(),
            quota: self.topology.quota.clone(),
            segments: self.topology.segments.clone(),
            blocks,
            cache,
            owners,
            groups,
            copies,
            responses,
            sessions,
            trial,
            numbers,
            limits: self.workload.limits,
            now: self.workload.now,
            completions: self
                .outbox
                .completions
                .active_slice()
                .iter()
                .filter_map(|slot| slot.clone())
                .collect(),
            started: self
                .outbox
                .started
                .active_slice()
                .iter()
                .filter_map(|slot| *slot)
                .collect(),
            stopped: self
                .outbox
                .stopped
                .active_slice()
                .iter()
                .filter_map(|slot| *slot)
                .collect(),
            holds,
            lends,
            imports,
            imported_sources,
            next_block_uid: self.store.next_block_uid,
            borrows,
            follows,
            peer_follows,
            ledgers,
            placing,
            places,
            next_set: self.paging.next_set,
            dual_borrowed: self.topology.dual_borrowed.clone(),
            mapped,
            unpublished,
            issued: Some(self.topology.issued),
            held_ends: Some(held_ends),
            block_numbers: own_numbers.then(|| held.iter().map(|&(bid, _, _)| bid).collect()),
            free_blocks: own_numbers.then(|| self.store.free_blocks.clone()),
            admission_closed,
            repoint_sessions,
            transfers: Some(transfers),
            undone_sessions,
        })
    }

    /// Reconstructs a pool from its [`Snapshot`] for a backend that goes on from the one that
    /// made it ([`Self::from_snapshot`]), with the tokens of every question its ledgers have open
    /// and every move they have in flight ([`Arenas::outstanding`]). A snapshot whose space
    /// tables end at different numbers states no name, quota or segment for the numbers past a
    /// table's end ([`Snapshot::number_every_space`]).
    ///
    /// # Errors
    ///
    /// Fails as [`Self::from_snapshot`] does, among others for a snapshot that numbers more
    /// memory spaces than a pool (one whose numbers ran past a byte).
    pub fn resume(mut snapshot: Snapshot) -> Result<(Self, Vec<Output>), String> {
        snapshot.number_every_space();
        let pool = Self::from_snapshot(snapshot)?;
        let outstanding = pool.outstanding();
        Ok((pool, outstanding))
    }
}

/// The first image format that states a ledger's pending step-end `migrate`
/// (`LedgerSnapshot::pending_migrate`).
const PENDING_MIGRATE: u32 = 22;

/// The first image format that states the reservations of host region units
/// (`Region::reserved`, `Snapshot::issued`).
pub(crate) const HOST_RESERVATIONS: u32 = 23;

/// The first image format that states the copies of a swap to host memory
/// ([`super::Target::Swap`]).
pub(crate) const SWAP_COPIES: u32 = 24;

/// The first image format that states the move ends held back while a live copy reads the moved
/// block (`Snapshot::held_ends`).
pub(crate) const HELD_ENDS: u32 = 25;

/// The first image format that states the sessions whose admission is closed
/// (`Snapshot::admission_closed`).
const CLOSED_ADMISSIONS: u32 = 27;

/// The first image format that states zero-copy repoint sessions (`Snapshot::repoint_sessions`)
/// and out-of-band repoint flight ids (`LedgerSnapshot::repoints`).
const REPOINT_SNAPSHOT: u32 = 28;

/// The first image format that states the lends transferred to their importing sessions
/// (`Snapshot::transfers`).
pub(crate) const TRANSFERS: u32 = 29;

/// The first image format that states the sessions supporting `Completion::Undone`
/// (`Snapshot::undone_sessions`).
const UNDONE_SNAPSHOT: u32 = 30;

impl Snapshot {
    /// Makes this snapshot, which states the pool in the newest of [`FORMATS`], the snapshot of
    /// image format `format`, one of [`FORMATS`]: the fields an older format lacks are left out
    /// of its encoding, and a build that reads only that format reads its image.
    ///
    /// # Errors
    ///
    /// Refuses, changing nothing, a state that `format` cannot state, which the pool leaves by
    /// itself: a ledger whose step-end `migrate` waits for the open question to close
    /// (`Arenas::pending_migrate`) in a format before 22. The snapshot of the pool once the
    /// question closed, which asks that `migrate`, can be stated. In a format before 23, a
    /// region that holds a reservation of its units (`Region::reserved`): a reservation ends with
    /// the reclaim whose stores take it, or with its session or region, after which the pool can
    /// be stated, its count of reservations issued left out. In a format before 24, a swap's
    /// copies to host memory that run ([`super::Target::Swap`]): the snapshot of the pool once
    /// they landed, whose positions then name their host blocks, can be stated. In a format
    /// before 25, a move end held back while a live copy reads the moved block
    /// (`Snapshot::held_ends`): the pool gives the end to its ledger once the copies that read
    /// the block ended, after which the pool can be stated. In a format before [`TRANSFERS`]
    /// (29), a lend transferred to its importing session ([`BufferPool::transfer_lend`]): once
    /// the transfer ends, the pool can be stated.
    ///
    /// A format before [`CLOSED_ADMISSIONS`] leaves out the sessions whose admission is closed:
    /// the build that reads it takes each of them as one that may still attach an owner, which
    /// only bounds a newer session's growth by it again and never lets a session step past the
    /// units it maps, so the image is stated rather than refused.
    pub fn express(&mut self, format: u32) -> Result<(), String> {
        // Every state `format` cannot state is refused before any field is left out, so a refused
        // snapshot is the snapshot it was.
        if format < TRANSFERS
            && self
                .transfers
                .as_ref()
                .is_some_and(|transfers| !transfers.is_empty())
        {
            return Err(format!(
                "a lend is transferred to its importing session, which an image of format \
                 {format} cannot state"
            ));
        }
        if format < TRANSFERS
            && self.groups.iter().any(|(_, group)| {
                group
                    .deferred
                    .iter()
                    .any(|(_, work)| matches!(work, Deferred::Seal { .. }))
            })
        {
            return Err(format!(
                "a private block seal waits for a stamp, which an image of format {format} cannot \
                 state"
            ));
        }
        if format < REPOINT_SNAPSHOT
            && (self.ledgers.iter().any(|ledger| {
                ledger
                    .repoints
                    .as_ref()
                    .is_some_and(|repoints| !repoints.is_empty())
            }) || self
                .completions
                .iter()
                .any(|(_, _, completion)| matches!(completion, Completion::Repoint { .. })))
        {
            return Err(format!(
                "a zero-copy page repoint is in flight or queued, which an image of format \
                 {format} cannot state"
            ));
        }
        if format < HELD_ENDS
            && self
                .held_ends
                .as_ref()
                .is_some_and(|held_ends| !held_ends.is_empty())
        {
            return Err(format!(
                "a move's end waits for the copies that read its block, which an image of \
                 format {format} cannot state"
            ));
        }
        if format < SWAP_COPIES
            && self.copies.iter().any(|(_, copies)| {
                copies
                    .iter()
                    .any(|copy| matches!(copy.to, super::Target::Swap { .. }))
            })
        {
            return Err(format!(
                "the copies of a swap to host memory run, which an image of format {format} \
                 cannot state"
            ));
        }
        if format < HOST_RESERVATIONS
            && self
                .regions
                .iter()
                .any(|region| !region.reserved.is_empty())
        {
            return Err(format!(
                "a host region holds a reservation of its units, which an image of format \
                 {format} cannot state"
            ));
        }
        if format < PENDING_MIGRATE
            && self
                .ledgers
                .iter()
                .any(|ledger| ledger.pending_migrate == Some(true))
        {
            return Err(format!(
                "a ledger's step-end migrate waits for its open question, which an image of \
                 format {format} cannot state"
            ));
        }
        if format < TRANSFERS {
            self.transfers = None;
        }
        if format < BLOCK_NUMBERS {
            self.compact_block_numbers()?;
        }
        if format < HELD_ENDS {
            self.held_ends = None;
        }
        if format < HOST_RESERVATIONS {
            // With no reservation the regions' reserved units are none, and both fields are
            // left out of the encoding; the count of reservations issued is left out with them.
            self.issued = None;
        }
        if format < PENDING_MIGRATE {
            for ledger in &mut self.ledgers {
                ledger.pending_migrate = None;
            }
        }
        if format < CLOSED_ADMISSIONS {
            self.admission_closed = None;
        }
        if format < REPOINT_SNAPSHOT {
            for ledger in &mut self.ledgers {
                ledger.repoints = None;
            }
            self.repoint_sessions = None;
        }
        if format < UNDONE_SNAPSHOT {
            self.undone_sessions = None;
        }
        Ok(())
    }

    /// Rewrites a snapshot carrying explicit [`Self::block_numbers`] and [`Self::free_blocks`]
    /// into the compacted `0..blocks.len()` block numbering expected by formats before
    /// [`BLOCK_NUMBERS`], leaving both optional fields out of the encoding.
    fn compact_block_numbers(&mut self) -> Result<(), String> {
        let Some(numbers) = self.block_numbers.take() else {
            self.free_blocks = None;
            return Ok(());
        };
        self.free_blocks = None;
        if numbers.len() != self.blocks.len() {
            return Err("the snapshot's block numbers differ in count from its blocks".to_owned());
        }
        let mut index: HashMap<BlockId, BlockId> = HashMap::with_capacity(numbers.len());
        for (compact, &bid) in numbers.iter().enumerate() {
            if index.insert(bid, compact).is_some() {
                return Err("the snapshot numbers two blocks alike".to_owned());
            }
        }
        let remap = |bid: BlockId| -> Result<BlockId, String> {
            index
                .get(&bid)
                .copied()
                .ok_or_else(|| "a holder holds a block the snapshot does not list".to_owned())
        };

        for (_, entry) in &mut self.cache {
            for (bid, _) in &mut entry.device {
                *bid = remap(*bid)?;
            }
            if let Some((bid, _, _)) = &mut entry.host {
                *bid = remap(*bid)?;
            }
        }
        for (_, owner) in &mut self.owners {
            owner.slot = remap(owner.slot)?;
            for table in &mut owner.tables {
                for (_, held) in table {
                    match held {
                        Held::Private(bid) | Held::Shared(bid) => *bid = remap(*bid)?,
                    }
                }
            }
        }
        for (_, group) in &mut self.groups {
            for (_, work) in &mut group.deferred {
                match work {
                    Deferred::Release { blocks } => {
                        for bid in blocks {
                            *bid = remap(*bid)?;
                        }
                    }
                    Deferred::Commit { block, .. }
                    | Deferred::Seal { block, .. }
                    | Deferred::Replicate { block, .. } => {
                        *block = remap(*block)?;
                    }
                    Deferred::Lend { .. } | Deferred::Finish { .. } => {}
                }
            }
        }
        for (_, copies) in &mut self.copies {
            for cp in copies {
                for bid in &mut cp.reads {
                    *bid = remap(*bid)?;
                }
                cp.write = remap(cp.write)?;
            }
        }
        for (_, blks) in &mut self.holds {
            for bid in blks {
                *bid = remap(*bid)?;
            }
        }
        for (_, blks) in &mut self.borrows {
            for bid in blks {
                *bid = remap(*bid)?;
            }
        }
        for (_, waiting) in &mut self.placing {
            for (bid, _, _, _) in &mut waiting.blocks {
                *bid = remap(*bid)?;
            }
        }
        for (_, bid) in &mut self.places {
            *bid = remap(*bid as BlockId)? as u64;
        }
        for (_, bid) in &mut self.imported_sources {
            *bid = remap(*bid)?;
        }
        let mut compacted_unpublished = Vec::with_capacity(self.unpublished.len());
        for ((bid, page_index, arena), mut item) in std::mem::take(&mut self.unpublished) {
            if let Some(&new_bid) = index.get(&bid) {
                item.block = new_bid;
                compacted_unpublished.push(((new_bid, page_index, arena), item));
            }
        }
        self.unpublished = compacted_unpublished;
        Ok(())
    }

    /// Gives every space number of the snapshot an entry in each of its three space tables: a
    /// number past a table's end has no name, no free quota and no segment. A pool's own
    /// snapshot has three equally long tables; an image a predecessor build made may end its
    /// quota and segment tables at the last number that had memory or segments.
    fn number_every_space(&mut self) {
        let numbers = self
            .spaces
            .len()
            .max(self.quota.len())
            .max(self.segments.len());
        self.spaces.resize_with(numbers, String::new);
        self.quota.resize_with(numbers, Vec::new);
        self.segments.resize_with(numbers, Vec::new);
    }
}
