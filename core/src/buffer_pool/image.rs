//! The pool's whole state as a pure value image: what a restart in place hands to
//! its successor, and what the enumeration of request sequences branches a state from.
//!
//! Converts between [`BufferPool`] and plain data structures with zero mandatory external
//! dependencies (optional `serde` derives activate only when the `serde` feature is enabled
//! outside Verus verification).
//!
//! [`BufferPool::from_image`] is verified: it refuses an image whose regions, quota or blocks
//! are not a pool's, and the pool it restores holds the representation invariant
//! [`BufferPool::inv`] and has the image's state ([`PoolImage::state`], [`BufferPool::state`]).
//!
//! An image is in the newest format of the build that wrote it ([`FORMATS`]). This build writes
//! format 15 and reads formats 14 to 15, so that a Storage Server of an earlier build passes
//! itself on in place: format 14 is format 15 without each block's `committed`, which reads as
//! false.

use std::collections::{BTreeMap, HashMap};

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::spec_encode_completion;
use crate::storage::{
    Class, Completion, Context, GroupId, Lender, Location, Medium, OwnerId, RequestId, Segment,
    Segments, TransportCode,
};

#[cfg(verus_keep_ghost)]
use super::arena::ledger_state;
use super::arena::{Arenas, LedgerState};
pub use super::arena::{ImageArena, ImageLedger};
#[cfg(verus_keep_ghost)]
use super::blocks_disjoint;
use super::lends::Import;
use super::machine::{Output, SpanEvent};
use super::pages::{Continuation, PageTable, Placing};
use super::region::{Region, Run, runs_overlap};
use super::util::{Queue, clone_vec_vec_u8, push_u64};
#[cfg(verus_keep_ghost)]
use super::util::{range_end_spec, ranges_wf};
use super::{
    Block, BlockId, BufferPool, ClientId, Copy, Deadline, Deferred, Encoding, Entry, Group, Held,
    Memories, Owner, QueueId, Target, Validity,
};

/// The formats of the images this build reads, of which it writes the newest.
pub const FORMATS: crate::storage::Versions = crate::storage::Versions::new(14, 15);

verus! {

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageKey(pub [u8; 32]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageGroupId(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageTransportCode(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageMedium {
    Device,
    Host,
    Remote,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageClass {
    pub units: u32,
    pub host: Option<(u8, u32)>,
    pub tensors: [u8; 32],
    pub encoding: [u8; 32],
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub context: Option<Context>,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub pages: Vec<(u64, u64)>,
}

/// Where a paged block's pages lie: the queue pair of its ledger, its arena region, its page
/// set, and its pages.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImagePageTable {
    pub ledger: QueueId,
    pub arena: u8,
    pub set: u64,
    pub pages: Vec<Location>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageSegment {
    pub epoch: u64,
    pub ordinal: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageLender {
    pub endpoint: Option<String>,
    pub session: u32,
    pub owner: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageRun {
    pub region: u8,
    pub first: u32,
    pub count: u32,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageRegion {
    pub id: u8,
    pub name: String,
    pub tier: ImageMedium,
    pub space: u8,
    pub unit_bytes: u64,
    pub part_bytes: u64,
    pub memory: Option<u8>,
    pub closed: bool,
    pub free: Vec<ImageRun>,
    pub outside: Vec<ImageRun>,
    pub units: u32,
    pub span: (u32, u32),
    pub returned: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageMemories(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageValidity {
    Everywhere,
    In(ImageMemories),
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageBlock {
    pub class: Option<u8>,
    pub runs: Vec<ImageRun>,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub paged: Option<ImagePageTable>,
    /// The representation its bytes hold (`Block::encoding`). An image that states none states
    /// zero, which no class writes: such a block serves no group until it is evicted.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub encoding: ([u8; 32], [u8; 32]),
    pub valid: ImageValidity,
    /// Whether a commit took its content (`Block::committed`). Images of formats 13 and 14 state
    /// none, and read as stating no block committed: a duplicate committed before such an image
    /// is then not listed as a running owner's committed block, and moves at a switch as the
    /// rest of its owner's positions do.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub committed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageHeld {
    Private(u32),
    Shared(u32),
}

/// An owner's table of one class: its entries by ascending position. It is written as a map
/// from position to entry.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(from = "BTreeMap<u32, ImageHeld>", into = "BTreeMap<u32, ImageHeld>"))]
pub struct ImageTable(pub Vec<(u32, ImageHeld)>);

/// The free quota of one memory space: its byte ranges `(offset, bytes)` by ascending offset.
/// It is written as a map from offset to bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(from = "BTreeMap<u64, u64>", into = "BTreeMap<u64, u64>"))]
pub struct ImageRanges(pub Vec<(u64, u64)>);

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageOwner {
    pub group: ImageGroupId,
    pub slot: u32,
    pub tables: Vec<ImageTable>,
    pub moving: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageEntry {
    pub class: u8,
    pub device: Vec<(u32, Option<u64>)>,
    pub host: Option<(u32, Option<u64>, Encoding)>,
    pub tokens: u16,
    pub remote: bool,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageDeferred {
    Release {
        blocks: Vec<u32>,
    },
    Commit {
        queue: QueueId,
        request: u64,
        owner: u64,
        class: u8,
        at: u32,
        block: u32,
        key: ImageKey,
        tokens: u16,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Lend {
        queue: QueueId,
        request: u64,
        owner: u64,
        lease: u64,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Finish {
        queue: QueueId,
        request: u64,
        copy: u64,
        ok: bool,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Replicate {
        queue: QueueId,
        request: u64,
        owner: u64,
        class: u8,
        at: u32,
        block: u32,
        from: u8,
        to: ImageGroupId,
        rest: Vec<(ImageGroupId, u64)>,
    },
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageGroup {
    pub memory: u8,
    pub slots: u8,
    pub regions: Vec<Vec<u8>>,
    pub receives: Vec<Vec<u8>>,
    pub parts: Vec<ImageMemories>,
    pub completed: u64,
    pub deferred: Vec<(u64, ImageDeferred)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageTarget {
    Owner {
        owner: u64,
        class: u8,
        at: u32,
        key: Option<ImageKey>,
    },
    Entry {
        key: ImageKey,
        remote: bool,
    },
    Slot {
        owner: u64,
    },
    Import {
        owner: u64,
        class: u8,
        at: u32,
    },
    Memory {
        owner: u64,
        class: u8,
        at: u32,
        group: ImageGroupId,
        from: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageDeadline {
    At(u64),
    Passed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageCopy {
    pub memory: ImageMemories,
    pub reads: Vec<u32>,
    pub write: u32,
    pub to: ImageTarget,
    pub fill: bool,
    pub deadline: Option<ImageDeadline>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageImport {
    pub owner: u64,
    pub lender: ImageLender,
    pub push: bool,
    pub transport: ImageTransportCode,
    /// Whether it reads a running owner's shared blocks (`Import::live`); an image that states
    /// none states a lend's import.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub live: bool,
}

/// What a page set's placement completes, as an image states it: a `Copy` completion by its
/// record under request number 0 (`Completion::encode`).
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageContinuation {
    Grow { through: u32 },
    Copy { completion: Vec<u8> },
    Task,
}

/// A page set asked of a ledger and not yet placed or short: its blocks by their numbers in the
/// image.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImagePlacing {
    pub queue: QueueId,
    pub request: u64,
    pub owner: u64,
    pub blocks: Vec<(u32, u8, u32, u32)>,
    pub then: ImageContinuation,
}

/// Complete portable snapshot of a [`BufferPool`]. Maps keyed by more than a number are lists of
/// pairs.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct PoolImage {
    pub classes: Vec<(ClientId, Vec<ImageClass>, u8)>,
    pub regions: Vec<ImageRegion>,
    pub spaces: Vec<String>,
    pub memories: Vec<(String, Option<u32>)>,
    pub quota: Vec<ImageRanges>,
    pub segments: Vec<Vec<(ImageSegment, u32, u32)>>,
    /// Every block a holder holds, once.
    pub blocks: Vec<ImageBlock>,
    pub cache: Vec<(ImageKey, ImageEntry)>,
    pub owners: Vec<(ClientId, u64, ImageOwner)>,
    pub groups: Vec<(ClientId, ImageGroupId, ImageGroup)>,
    pub copies: Vec<(QueueId, u64, Vec<ImageCopy>)>,
    pub responses: Vec<(QueueId, u64, Vec<ImageKey>)>,
    pub sessions: Vec<(ClientId, u64)>,
    pub trial: Vec<(u64, bool)>,
    pub numbers: Vec<(QueueId, (u64, u64))>,
    pub limits: (u64, u64),
    pub now: u64,
    /// The completions not yet written, each as its record (`Completion::encode`).
    pub completions: Vec<(QueueId, Vec<u8>)>,
    pub started: Vec<(QueueId, u64)>,
    pub stopped: Vec<(QueueId, u64)>,
    pub holds: Vec<(u64, Vec<u32>)>,
    /// Each lend as its session, owner, end of lease and the number of the queue pair that lent
    /// it.
    pub lends: Vec<(ClientId, u64, u64, u16)>,
    pub imports: Vec<(QueueId, u64, ImageImport)>,
    pub borrows: Vec<(u64, ClientId, u64, Vec<u32>)>,
    /// The ledger of every queue pair that owns arenas.
    pub ledgers: Vec<ImageLedger>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub placing: Vec<(u64, ImagePlacing)>,
    /// The paged block that holds each place `(arena, offset)`, by its number in the image.
    pub places: Vec<((u32, u64), u32)>,
    /// The number of the next page set.
    pub next_set: u64,
    /// Borrowed peer-space quota ranges `(borrower_region, lender_space, offset, bytes)` backing
    /// shared dual-arena elastic sizing.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub dual_borrowed: Vec<(u8, u8, u64, u64)>,
}

// -------------------------------------------------------------------------
// The state an image states, and the state of a pool
// -------------------------------------------------------------------------

/// What a region is, without the count the pool derives from its runs (`free_units`).
pub ghost struct RegionState {
    pub id: u8,
    pub name: Seq<char>,
    pub tier: Medium,
    pub space: u8,
    pub unit_bytes: u64,
    pub part_bytes: u64,
    pub memory: Option<u8>,
    pub closed: bool,
    pub free: Seq<ImageRun>,
    pub outside: Seq<ImageRun>,
    pub units: u32,
    pub span: (u32, u32),
    pub returned: Seq<u32>,
}

/// What a block is, without the counts the pool derives from its holders (`cached`, `owned`,
/// `refs`).
pub ghost struct BlockState {
    pub class: Option<u8>,
    pub runs: Seq<ImageRun>,
    pub paged: Option<(QueueId, u8, usize, Seq<Location>)>,
    pub encoding: ([u8; 32], [u8; 32]),
    pub valid: Validity,
    pub committed: bool,
}

/// An owner: its group, its slot, per class its entries as `(position, (private, block))`, and
/// whether it moves.
pub ghost struct OwnerState {
    pub group: GroupId,
    pub slot: usize,
    pub tables: Seq<Seq<(u32, (bool, usize))>>,
    pub moving: bool,
}

/// A key's content.
pub ghost struct EntryState {
    pub class: u8,
    pub device: Seq<(usize, Option<u64>)>,
    pub host: Option<(usize, Option<u64>, Encoding)>,
    pub tokens: u16,
    pub remote: bool,
}

/// Work that waits for stamps.
pub ghost enum DeferredState {
    Release { blocks: Seq<usize> },
    Commit {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: usize,
        key: Key,
        tokens: u16,
        rest: Seq<(GroupId, u64)>,
    },
    Lend { queue: QueueId, request: RequestId, owner: OwnerId, lease: u64, rest: Seq<(GroupId, u64)> },
    Finish { queue: QueueId, request: RequestId, copy: RequestId, ok: bool, rest: Seq<(GroupId, u64)> },
    Replicate {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: usize,
        from: u8,
        to: GroupId,
        rest: Seq<(GroupId, u64)>,
    },
}

/// A worker group.
pub ghost struct GroupState {
    pub memory: u8,
    pub slots: u8,
    pub regions: Seq<Seq<u8>>,
    pub receives: Seq<Seq<u8>>,
    pub parts: Seq<Memories>,
    pub completed: u64,
    pub deferred: Seq<(u64, DeferredState)>,
}

/// A copy in flight.
pub ghost struct CopyState {
    pub memory: Memories,
    pub reads: Seq<usize>,
    pub write: usize,
    pub to: ImageTarget,
    pub fill: bool,
    pub deadline: Option<ImageDeadline>,
}

/// What an import keeps until its task starts and ends.
pub ghost struct ImportState {
    pub owner: OwnerId,
    pub endpoint: Option<Seq<char>>,
    pub session: u32,
    pub lender: OwnerId,
    pub push: bool,
    pub transport: TransportCode,
    pub live: bool,
}

/// What a page set's placement completes: a `Copy` completion by its record under request
/// number 0.
pub ghost enum ContinuationState {
    Grow { through: u32 },
    Copy { completion: Seq<u8> },
    Task,
}

/// A page set asked of a ledger and not yet placed or short.
pub ghost struct PlacingState {
    pub queue: QueueId,
    pub request: RequestId,
    pub owner: OwnerId,
    pub blocks: Seq<(usize, u8, u32, u32)>,
    pub then: ContinuationState,
}

/// The state of a pool: its tables, regions, blocks, queues and words, without the counts the
/// pool derives from its holders and without the arena's free list. Blocks are named by their
/// number in the arena, and a completion not yet written by its record (`Completion::encode`).
/// It is the abstraction a restart in place hands over: an image states it
/// ([`PoolImage::state`]) and [`BufferPool::from_image`] restores it.
pub ghost struct PoolState {
    pub classes: Map<ClientId, (Seq<ClassState>, u8)>,
    pub regions: Seq<RegionState>,
    pub spaces: Seq<Seq<char>>,
    pub memories: Seq<(Seq<char>, Option<u32>)>,
    pub quota: Seq<Seq<(u64, u64)>>,
    pub segments: Seq<Seq<(Segment, u32, u32)>>,
    pub blocks: Seq<Option<BlockState>>,
    pub cache: Map<Key, EntryState>,
    pub owners: Map<(ClientId, OwnerId), OwnerState>,
    pub groups: Map<(ClientId, GroupId), GroupState>,
    pub copies: Map<(QueueId, RequestId), Seq<CopyState>>,
    pub responses: Map<(QueueId, RequestId), Seq<Key>>,
    pub sessions: Map<ClientId, u64>,
    pub trial: Map<u64, bool>,
    pub numbers: Map<QueueId, (u64, u64)>,
    pub limits: (u64, u64),
    pub now: u64,
    pub completions: Seq<(QueueId, Seq<u8>)>,
    pub started: Seq<(QueueId, RequestId)>,
    pub stopped: Seq<(QueueId, RequestId)>,
    pub holds: Map<u64, Seq<usize>>,
    pub lends: Map<(ClientId, OwnerId), (u64, u16)>,
    pub imports: Map<(QueueId, RequestId), ImportState>,
    pub borrows: Map<(u64, ClientId, OwnerId), Seq<usize>>,
    pub traces: Map<(QueueId, RequestId), u64>,
    pub spans: Seq<SpanEvent>,
    pub responses_out: Seq<Output>,
    pub ledgers: Map<QueueId, LedgerState>,
    pub placing: Map<u64, PlacingState>,
    pub places: Map<(u32, u64), u64>,
    pub next_set: usize,
    pub dual_borrowed: Seq<(u8, u8, u64, u64)>,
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

pub open(crate) spec fn key_of(k: ImageKey) -> Key {
    Key(k.0)
}

pub open(crate) spec fn medium_of(m: ImageMedium) -> Medium {
    match m {
        ImageMedium::Device => Medium::Device,
        ImageMedium::Host => Medium::Host,
        ImageMedium::Remote => Medium::Remote,
    }
}

pub open(crate) spec fn validity_of(v: ImageValidity) -> Validity {
    match v {
        ImageValidity::Everywhere => Validity::Everywhere,
        ImageValidity::In(m) => Validity::In(Memories(m.0)),
    }
}

/// A class as the state an image states it: its page shapes as a sequence.
pub ghost struct ClassState {
    pub units: u32,
    pub host: Option<(u8, u32)>,
    pub tensors: [u8; 32],
    pub encoding: [u8; 32],
    pub context: Option<Context>,
    pub pages: Seq<(u64, u64)>,
}

pub open(crate) spec fn class_of(c: ImageClass) -> ClassState {
    ClassState {
        units: c.units,
        host: c.host,
        tensors: c.tensors,
        encoding: c.encoding,
        context: c.context,
        pages: c.pages@,
    }
}

pub open(crate) spec fn class_state(c: Class) -> ClassState {
    ClassState {
        units: c.units,
        host: c.host,
        tensors: c.tensors,
        encoding: c.encoding,
        context: c.context,
        pages: c.pages@,
    }
}

pub open(crate) spec fn paged_of(p: Option<ImagePageTable>) -> Option<(QueueId, u8, usize, Seq<Location>)> {
    match p {
        Some(q) => Some((q.ledger, q.arena, q.set as usize, q.pages@)),
        None => None,
    }
}

pub open(crate) spec fn held_of(h: ImageHeld) -> (bool, usize) {
    match h {
        ImageHeld::Private(i) => (true, i as usize),
        ImageHeld::Shared(i) => (false, i as usize),
    }
}

pub open(crate) spec fn stamps_of(s: Seq<(ImageGroupId, u64)>) -> Seq<(GroupId, u64)> {
    s.map_values(|x: (ImageGroupId, u64)| (GroupId(x.0.0), x.1))
}

pub open(crate) spec fn ids_of(s: Seq<u32>) -> Seq<usize> {
    s.map_values(|i: u32| i as usize)
}

pub open(crate) spec fn keys_of(s: Seq<ImageKey>) -> Seq<Key> {
    s.map_values(|k: ImageKey| key_of(k))
}

impl ImageRegion {
    pub open(crate) spec fn state(&self) -> RegionState {
        RegionState {
            id: self.id,
            name: self.name@,
            tier: medium_of(self.tier),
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

impl ImageBlock {
    pub open(crate) spec fn state(&self) -> BlockState {
        BlockState {
            class: self.class,
            runs: self.runs@,
            paged: paged_of(self.paged),
            encoding: self.encoding,
            valid: validity_of(self.valid),
            committed: self.committed,
        }
    }
}

impl ImageOwner {
    pub open(crate) spec fn state(&self) -> OwnerState {
        OwnerState {
            group: GroupId(self.group.0),
            slot: self.slot as usize,
            tables: self.tables@.map_values(
                |t: ImageTable| t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1))),
            ),
            moving: self.moving,
        }
    }
}

impl ImageEntry {
    pub open(crate) spec fn state(&self) -> EntryState {
        EntryState {
            class: self.class,
            device: self.device@.map_values(|d: (u32, Option<u64>)| (d.0 as usize, d.1)),
            host: match self.host {
                Some(h) => Some((h.0 as usize, h.1, h.2)),
                None => None,
            },
            tokens: self.tokens,
            remote: self.remote,
        }
    }
}

impl ImageDeferred {
    pub open(crate) spec fn state(&self) -> DeferredState {
        match *self {
            ImageDeferred::Release { blocks } => DeferredState::Release { blocks: ids_of(blocks@) },
            ImageDeferred::Commit { queue, request, owner, class, at, block, key, tokens, rest } =>
                DeferredState::Commit {
                    queue,
                    request: RequestId(request),
                    owner: OwnerId(owner),
                    class,
                    at,
                    block: block as usize,
                    key: key_of(key),
                    tokens,
                    rest: stamps_of(rest@),
                },
            ImageDeferred::Lend { queue, request, owner, lease, rest } => DeferredState::Lend {
                queue,
                request: RequestId(request),
                owner: OwnerId(owner),
                lease,
                rest: stamps_of(rest@),
            },
            ImageDeferred::Finish { queue, request, copy, ok, rest } => DeferredState::Finish {
                queue,
                request: RequestId(request),
                copy: RequestId(copy),
                ok,
                rest: stamps_of(rest@),
            },
            ImageDeferred::Replicate { queue, request, owner, class, at, block, from, to, rest } =>
                DeferredState::Replicate {
                    queue,
                    request: RequestId(request),
                    owner: OwnerId(owner),
                    class,
                    at,
                    block: block as usize,
                    from,
                    to: GroupId(to.0),
                    rest: stamps_of(rest@),
                },
        }
    }
}

impl ImageGroup {
    pub open(crate) spec fn state(&self) -> GroupState {
        GroupState {
            memory: self.memory,
            slots: self.slots,
            regions: self.regions@.map_values(|v: Vec<u8>| v@),
            receives: self.receives@.map_values(|v: Vec<u8>| v@),
            parts: self.parts@.map_values(|m: ImageMemories| Memories(m.0)),
            completed: self.completed,
            deferred: self.deferred@.map_values(|d: (u64, ImageDeferred)| (d.0, d.1.state())),
        }
    }
}

impl ImageCopy {
    pub open(crate) spec fn state(&self) -> CopyState {
        CopyState {
            memory: Memories(self.memory.0),
            reads: ids_of(self.reads@),
            write: self.write as usize,
            to: self.to,
            fill: self.fill,
            deadline: self.deadline,
        }
    }
}

impl ImageImport {
    pub open(crate) spec fn state(&self) -> ImportState {
        ImportState {
            owner: OwnerId(self.owner),
            endpoint: match self.lender.endpoint {
                Some(e) => Some(e@),
                None => None,
            },
            session: self.lender.session,
            lender: OwnerId(self.lender.owner),
            push: self.push,
            transport: TransportCode(self.transport.0),
            live: self.live,
        }
    }
}

/// The tables, sequences and words an image states, each in the terms of [`PoolState`]: a
/// table as its list of pairs in the image's order.
impl PoolImage {
    pub open(crate) spec fn classes_pairs(&self) -> Seq<(ClientId, (Seq<ClassState>, u8))> {
        self.classes@.map_values(
            |c: (ClientId, Vec<ImageClass>, u8)| (c.0, (c.1@.map_values(|k: ImageClass| class_of(k)), c.2)),
        )
    }

    pub open(crate) spec fn cache_pairs(&self) -> Seq<(Key, EntryState)> {
        self.cache@.map_values(|p: (ImageKey, ImageEntry)| (key_of(p.0), p.1.state()))
    }

    pub open(crate) spec fn owners_pairs(&self) -> Seq<((ClientId, OwnerId), OwnerState)> {
        self.owners@.map_values(|p: (ClientId, u64, ImageOwner)| ((p.0, OwnerId(p.1)), p.2.state()))
    }

    pub open(crate) spec fn groups_pairs(&self) -> Seq<((ClientId, GroupId), GroupState)> {
        self.groups@.map_values(
            |p: (ClientId, ImageGroupId, ImageGroup)| ((p.0, GroupId(p.1.0)), p.2.state()),
        )
    }

    pub open(crate) spec fn copies_pairs(&self) -> Seq<((QueueId, RequestId), Seq<CopyState>)> {
        self.copies@.map_values(
            |p: (QueueId, u64, Vec<ImageCopy>)| ((p.0, RequestId(p.1)), image_copy_states(p.2@)),
        )
    }

    pub open(crate) spec fn responses_pairs(&self) -> Seq<((QueueId, RequestId), Seq<Key>)> {
        self.responses@.map_values(
            |p: (QueueId, u64, Vec<ImageKey>)| ((p.0, RequestId(p.1)), keys_of(p.2@)),
        )
    }

    pub open(crate) spec fn holds_pairs(&self) -> Seq<(u64, Seq<usize>)> {
        self.holds@.map_values(|h: (u64, Vec<u32>)| (h.0, ids_of(h.1@)))
    }

    pub open(crate) spec fn lends_pairs(&self) -> Seq<((ClientId, OwnerId), (u64, u16))> {
        self.lends@.map_values(|l: (ClientId, u64, u64, u16)| ((l.0, OwnerId(l.1)), (l.2, l.3)))
    }

    pub open(crate) spec fn imports_pairs(&self) -> Seq<((QueueId, RequestId), ImportState)> {
        self.imports@.map_values(
            |i: (QueueId, u64, ImageImport)| ((i.0, RequestId(i.1)), i.2.state()),
        )
    }

    pub open(crate) spec fn borrows_pairs(&self) -> Seq<((u64, ClientId, OwnerId), Seq<usize>)> {
        self.borrows@.map_values(
            |b: (u64, ClientId, u64, Vec<u32>)| ((b.0, b.1, OwnerId(b.2)), ids_of(b.3@)),
        )
    }

    pub open(crate) spec fn blocks_states(&self) -> Seq<Option<BlockState>> {
        self.blocks@.map_values(|b: ImageBlock| Some(b.state()))
    }

    pub open(crate) spec fn regions_states(&self) -> Seq<RegionState> {
        self.regions@.map_values(|r: ImageRegion| r.state())
    }

    pub open(crate) spec fn quota_states(&self) -> Seq<Seq<(u64, u64)>> {
        self.quota@.map_values(|q: ImageRanges| q.0@)
    }

    pub open(crate) spec fn spaces_states(&self) -> Seq<Seq<char>> {
        self.spaces@.map_values(|s: String| s@)
    }

    pub open(crate) spec fn memories_states(&self) -> Seq<(Seq<char>, Option<u32>)> {
        self.memories@.map_values(|m: (String, Option<u32>)| (m.0@, m.1))
    }

    pub open(crate) spec fn segments_states(&self) -> Seq<Seq<(Segment, u32, u32)>> {
        self.segments@.map_values(|s: Vec<(ImageSegment, u32, u32)>| image_segments(s@))
    }

    pub open(crate) spec fn completions_records(&self) -> Seq<(QueueId, Seq<u8>)> {
        self.completions@.map_values(|c: (QueueId, Vec<u8>)| (c.0, c.1@))
    }

    pub open(crate) spec fn started_tasks(&self) -> Seq<(QueueId, RequestId)> {
        self.started@.map_values(|s: (QueueId, u64)| (s.0, RequestId(s.1)))
    }

    pub open(crate) spec fn stopped_tasks(&self) -> Seq<(QueueId, RequestId)> {
        self.stopped@.map_values(|s: (QueueId, u64)| (s.0, RequestId(s.1)))
    }

    /// The state the image states. An image holds no host copies an in-flight prefetch
    /// evicted, no trace ids of imports, no span events, and no control responses: those parts
    /// of its state are empty.
    pub open(crate) spec fn state(&self) -> PoolState {
        PoolState {
            classes: pairs_map(self.classes_pairs()),
            regions: self.regions_states(),
            spaces: self.spaces_states(),
            memories: self.memories_states(),
            quota: self.quota_states(),
            segments: self.segments_states(),
            blocks: self.blocks_states(),
            cache: pairs_map(self.cache_pairs()),
            owners: pairs_map(self.owners_pairs()),
            groups: pairs_map(self.groups_pairs()),
            copies: pairs_map(self.copies_pairs()),
            responses: pairs_map(self.responses_pairs()),
            sessions: pairs_map(self.sessions@),
            trial: pairs_map(self.trial@),
            numbers: pairs_map(self.numbers@),
            limits: self.limits,
            now: self.now,
            completions: self.completions_records(),
            started: self.started_tasks(),
            stopped: self.stopped_tasks(),
            holds: pairs_map(self.holds_pairs()),
            lends: pairs_map(self.lends_pairs()),
            imports: pairs_map(self.imports_pairs()),
            borrows: pairs_map(self.borrows_pairs()),
            traces: Map::empty(),
            spans: Seq::empty(),
            responses_out: Seq::empty(),
            ledgers: pairs_map(self.ledgers_pairs()),
            placing: pairs_map(self.placing_pairs()),
            places: pairs_map(self.places_pairs()),
            next_set: self.next_set as usize,
            dual_borrowed: self.dual_borrowed@,
        }
    }

    pub open(crate) spec fn ledgers_pairs(&self) -> Seq<(QueueId, LedgerState)> {
        self.ledgers@.map_values(|l: ImageLedger| (l.owner, l.state()))
    }

    pub open(crate) spec fn placing_pairs(&self) -> Seq<(u64, PlacingState)> {
        self.placing@.map_values(|p: (u64, ImagePlacing)| (p.0, p.1.state()))
    }

    pub open(crate) spec fn places_pairs(&self) -> Seq<((u32, u64), u64)> {
        self.places@.map_values(|p: ((u32, u64), u32)| (p.0, p.1 as u64))
    }
}

impl ImageContinuation {
    pub open(crate) spec fn state(&self) -> ContinuationState {
        match self {
            ImageContinuation::Grow { through } => ContinuationState::Grow { through: *through },
            ImageContinuation::Copy { completion } => ContinuationState::Copy { completion: completion@ },
            ImageContinuation::Task => ContinuationState::Task,
        }
    }
}

impl ImagePlacing {
    pub open(crate) spec fn state(&self) -> PlacingState {
        PlacingState {
            queue: self.queue,
            request: RequestId(self.request),
            owner: OwnerId(self.owner),
            blocks: self.blocks@.map_values(|b: (u32, u8, u32, u32)| (b.0 as usize, b.1, b.2, b.3)),
            then: self.then.state(),
        }
    }
}

pub open(crate) spec fn image_copy_states(s: Seq<ImageCopy>) -> Seq<CopyState> {
    s.map_values(|c: ImageCopy| c.state())
}

pub open(crate) spec fn image_segments(s: Seq<(ImageSegment, u32, u32)>) -> Seq<(Segment, u32, u32)> {
    s.map_values(|x: (ImageSegment, u32, u32)| (Segment { epoch: x.0.epoch, ordinal: x.0.ordinal }, x.1, x.2))
}

impl Run {
    pub(crate) open spec fn state(&self) -> ImageRun {
        ImageRun { region: self.region, first: self.first, count: self.count }
    }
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
            free: self.free@.map_values(|r: Run| r.state()),
            outside: self.outside@.map_values(|r: Run| r.state()),
            units: self.units,
            span: self.span,
            returned: self.returned@,
        }
    }
}

pub(crate) open spec fn paged_state(p: Option<PageTable>) -> Option<(QueueId, u8, usize, Seq<Location>)> {
    match p {
        Some(q) => Some((q.ledger, q.arena, q.set, q.pages@)),
        None => None,
    }
}

impl Block {
    pub(crate) open spec fn state(&self) -> BlockState {
        BlockState {
            class: self.class,
            runs: self.runs@.map_values(|r: Run| r.state()),
            paged: paged_state(self.paged),
            encoding: self.encoding,
            valid: self.valid,
            committed: self.committed,
        }
    }
}

pub(crate) open spec fn held_state(h: Held) -> (bool, usize) {
    match h {
        Held::Private(b) => (true, b),
        Held::Shared(b) => (false, b),
    }
}

impl Owner {
    pub(crate) open spec fn state(&self) -> OwnerState {
        OwnerState {
            group: self.group,
            slot: self.slot,
            tables: self.tables@.map_values(
                |t: Vec<(u32, Held)>| t@.map_values(|e: (u32, Held)| (e.0, held_state(e.1))),
            ),
            moving: self.moving,
        }
    }
}

impl Entry {
    pub(crate) open spec fn state(&self) -> EntryState {
        EntryState {
            class: self.class,
            device: self.device@,
            host: self.host,
            tokens: self.tokens,
            remote: self.remote,
        }
    }
}

impl Deferred {
    pub(crate) open spec fn state(&self) -> DeferredState {
        match *self {
            Deferred::Release { blocks } => DeferredState::Release { blocks: blocks@ },
            Deferred::Commit { queue, request, owner, class, at, block, key, tokens, rest } =>
                DeferredState::Commit { queue, request, owner, class, at, block, key, tokens, rest: rest@ },
            Deferred::Lend { queue, request, owner, lease, rest } =>
                DeferredState::Lend { queue, request, owner, lease, rest: rest@ },
            Deferred::Finish { queue, request, copy, ok, rest } =>
                DeferredState::Finish { queue, request, copy, ok, rest: rest@ },
            Deferred::Replicate { queue, request, owner, class, at, block, from, to, rest } =>
                DeferredState::Replicate { queue, request, owner, class, at, block, from, to, rest: rest@ },
        }
    }
}

impl Group {
    pub(crate) open spec fn state(&self) -> GroupState {
        GroupState {
            memory: self.memory,
            slots: self.slots,
            regions: self.regions@.map_values(|v: Vec<u8>| v@),
            receives: self.receives@.map_values(|v: Vec<u8>| v@),
            parts: self.parts@,
            completed: self.completed,
            deferred: self.deferred@.map_values(|d: (u64, Deferred)| (d.0, d.1.state())),
        }
    }
}

pub(crate) open spec fn target_state(t: Target) -> ImageTarget {
    match t {
        Target::Owner { owner, class, at, key } => ImageTarget::Owner {
            owner: owner.0,
            class,
            at,
            key: match key {
                Some(k) => Some(ImageKey(k.0)),
                None => None,
            },
        },
        Target::Entry { key, remote } => ImageTarget::Entry { key: ImageKey(key.0), remote },
        Target::Slot { owner } => ImageTarget::Slot { owner: owner.0 },
        Target::Import { owner, class, at } => ImageTarget::Import { owner: owner.0, class, at },
        Target::Memory { owner, class, at, group, from } => ImageTarget::Memory {
            owner: owner.0,
            class,
            at,
            group: ImageGroupId(group.0),
            from,
        },
    }
}

pub(crate) open spec fn deadline_state(d: Deadline) -> ImageDeadline {
    match d {
        Deadline::At(t) => ImageDeadline::At(t),
        Deadline::Passed => ImageDeadline::Passed,
    }
}

impl Copy {
    pub(crate) open spec fn state(&self) -> CopyState {
        CopyState {
            memory: self.memory,
            reads: self.reads@,
            write: self.write,
            to: target_state(self.to),
            fill: self.fill,
            deadline: match self.deadline {
                Some(d) => Some(deadline_state(d)),
                None => None,
            },
        }
    }
}

impl Import {
    pub(crate) open spec fn state(&self) -> ImportState {
        ImportState {
            owner: self.owner,
            endpoint: match self.lender.endpoint {
                Some(e) => Some(e@),
                None => None,
            },
            session: self.lender.session,
            lender: self.lender.owner,
            push: self.push,
            transport: self.transport,
            live: self.live,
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

/// The regions without their derived counts.
pub(crate) open spec fn regions_state(regions: Seq<Region>) -> Seq<RegionState> {
    regions.map_values(|r: Region| r.state())
}

pub(crate) open spec fn classes_state(m: Map<ClientId, (Vec<Class>, u8)>) -> Map<ClientId, (Seq<ClassState>, u8)> {
    m.map_values(|v: (Vec<Class>, u8)| (v.0@.map_values(|c: Class| class_state(c)), v.1))
}

pub(crate) open spec fn cache_state(m: Map<Key, Entry>) -> Map<Key, EntryState> {
    m.map_values(|e: Entry| e.state())
}

pub(crate) open spec fn owners_state(m: Map<(ClientId, OwnerId), Owner>) -> Map<(ClientId, OwnerId), OwnerState> {
    m.map_values(|o: Owner| o.state())
}

pub(crate) open spec fn groups_state(m: Map<(ClientId, GroupId), Group>) -> Map<(ClientId, GroupId), GroupState> {
    m.map_values(|g: Group| g.state())
}

pub(crate) open spec fn copy_states(s: Seq<Copy>) -> Seq<CopyState> {
    s.map_values(|c: Copy| c.state())
}

pub(crate) open spec fn copies_state(
    m: Map<(QueueId, RequestId), Vec<Copy>>,
) -> Map<(QueueId, RequestId), Seq<CopyState>> {
    m.map_values(|cs: Vec<Copy>| copy_states(cs@))
}

pub(crate) open spec fn keys_table_state<K>(m: Map<K, Vec<Key>>) -> Map<K, Seq<Key>> {
    m.map_values(|ks: Vec<Key>| ks@)
}

pub(crate) open spec fn ids_table_state<K>(m: Map<K, Vec<BlockId>>) -> Map<K, Seq<BlockId>> {
    m.map_values(|b: Vec<BlockId>| b@)
}

pub(crate) open spec fn imports_state(
    m: Map<(QueueId, RequestId), Import>,
) -> Map<(QueueId, RequestId), ImportState> {
    m.map_values(|i: Import| i.state())
}

pub(crate) open spec fn completion_records(
    s: Seq<(QueueId, RequestId, Completion)>,
) -> Seq<(QueueId, Seq<u8>)> {
    s.map_values(|c: (QueueId, RequestId, Completion)| (c.0, spec_encode_completion(c.1, c.2)))
}

pub(crate) open spec fn spaces_state(s: Seq<String>) -> Seq<Seq<char>> {
    s.map_values(|x: String| x@)
}

pub(crate) open spec fn memories_state(s: Seq<(String, Option<u32>)>) -> Seq<(Seq<char>, Option<u32>)> {
    s.map_values(|m: (String, Option<u32>)| (m.0@, m.1))
}

pub(crate) open spec fn quota_state(s: Seq<Vec<(u64, u64)>>) -> Seq<Seq<(u64, u64)>> {
    s.map_values(|q: Vec<(u64, u64)>| q@)
}

pub(crate) open spec fn segments_state(s: Seq<Segments>) -> Seq<Seq<(Segment, u32, u32)>> {
    s.map_values(|x: Segments| x@)
}

pub(crate) open spec fn ledgers_state(m: Map<QueueId, Arenas>) -> Map<QueueId, LedgerState> {
    m.map_values(|a: Arenas| ledger_state(a.view()))
}

pub(crate) open spec fn continuation_state(c: Continuation) -> ContinuationState {
    match c {
        Continuation::Grow { through } => ContinuationState::Grow { through },
        Continuation::Copy { completion } => ContinuationState::Copy {
            completion: spec_encode_completion(RequestId(0), completion),
        },
        Continuation::Task => ContinuationState::Task,
    }
}

pub(crate) open spec fn placing_state(p: Placing) -> PlacingState {
    PlacingState {
        queue: p.queue,
        request: p.request,
        owner: p.owner,
        blocks: p.blocks@,
        then: continuation_state(p.then),
    }
}

pub(crate) open spec fn placing_table_state(m: Map<u64, Placing>) -> Map<u64, PlacingState> {
    m.map_values(|p: Placing| placing_state(p))
}

impl BufferPool {
    /// The pool's [`PoolState`].
    pub open(crate) spec fn state(&self) -> PoolState {
        PoolState {
            classes: classes_state(self.classes.map_view()),
            regions: regions_state(self.regions@),
            spaces: spaces_state(self.spaces@),
            memories: memories_state(self.memories@),
            quota: quota_state(self.quota@),
            segments: segments_state(self.segments@),
            blocks: blocks_state(self.blocks@),
            cache: cache_state(self.cache.map_view()),
            owners: owners_state(self.owners.map_view()),
            groups: groups_state(self.groups.map_view()),
            copies: copies_state(self.copies.map_view()),
            responses: keys_table_state(self.responses.map_view()),
            sessions: self.sessions.map_view(),
            trial: self.trial.map_view(),
            numbers: self.numbers.map_view(),
            limits: self.limits,
            now: self.now,
            completions: completion_records(self.completions.view()),
            started: self.started.view(),
            stopped: self.stopped.view(),
            holds: ids_table_state(self.holds.map_view()),
            lends: self.lends.map_view(),
            imports: imports_state(self.imports.map_view()),
            borrows: ids_table_state(self.borrows.map_view()),
            traces: self.traces.map_view(),
            spans: self.spans.view(),
            responses_out: self.responses_out.view(),
            ledgers: ledgers_state(self.ledgers.map_view()),
            placing: placing_table_state(self.placing.map_view()),
            places: self.places.map_view(),
            next_set: self.next_set,
            dual_borrowed: self.dual_borrowed@,
        }
    }

    /// Two pools that differ at most in the counts derived from their holders have the same
    /// state.
    pub open(crate) spec fn same_state_as(&self, other: &BufferPool) -> bool {
        &&& blocks_state(self.blocks@) == blocks_state(other.blocks@)
        &&& self.same_but_blocks(other)
    }

    /// Two pools that have the same state but for their blocks', of which they hold as many.
    pub open(crate) spec fn same_but_blocks(&self, other: &BufferPool) -> bool {
        &&& self.blocks@.len() == other.blocks@.len()
        &&& regions_state(self.regions@) == regions_state(other.regions@)
        &&& self.classes == other.classes
        &&& self.spaces == other.spaces
        &&& self.memories == other.memories
        &&& self.quota == other.quota
        &&& self.segments == other.segments
        &&& self.cache == other.cache
        &&& self.owners == other.owners
        &&& self.groups == other.groups
        &&& self.copies == other.copies
        &&& self.responses == other.responses
        &&& self.sessions == other.sessions
        &&& self.trial == other.trial
        &&& self.numbers == other.numbers
        &&& self.limits == other.limits
        &&& self.now == other.now
        &&& self.completions == other.completions
        &&& self.started == other.started
        &&& self.stopped == other.stopped
        &&& self.holds == other.holds
        &&& self.lends == other.lends
        &&& self.imports == other.imports
        &&& self.borrows == other.borrows
        &&& self.traces == other.traces
        &&& self.spans == other.spans
        &&& self.responses_out == other.responses_out
        &&& self.ledgers == other.ledgers
        &&& self.placing == other.placing
        &&& self.places == other.places
        &&& self.next_set == other.next_set
        &&& self.dual_borrowed == other.dual_borrowed
    }
}

/// Two pools that differ at most in the counts derived from their holders (a block's `cached`,
/// `owned` and `refs`, a region's `free_units`).
pub open(crate) spec fn same_state(a: BufferPool, b: BufferPool) -> bool {
    a.same_state_as(&b)
}

/// Pools of the same state but for derived counts state the same [`PoolState`].
pub proof fn lemma_same_state(a: BufferPool, b: BufferPool)
    requires
        same_state(a, b),
    ensures
        a.state() == b.state(),
{
}

// -------------------------------------------------------------------------
// Conversions from an image's values
// -------------------------------------------------------------------------

fn key_from_image(k: ImageKey) -> (res: Key)
    ensures
        res == key_of(k),
{
    Key(k.0)
}

fn keys_from_image(v: &Vec<ImageKey>) -> (res: Vec<Key>)
    ensures
        res@ =~= keys_of(v@),
{
    let mut out: Vec<Key> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ =~= keys_of(v@).subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push(key_from_image(v[i]));
        i = i + 1;
    }
    out
}

fn medium_from_image(m: ImageMedium) -> (res: Medium)
    ensures
        res == medium_of(m),
{
    match m {
        ImageMedium::Device => Medium::Device,
        ImageMedium::Host => Medium::Host,
        ImageMedium::Remote => Medium::Remote,
    }
}

fn validity_from_image(v: ImageValidity) -> (res: Validity)
    ensures
        res == validity_of(v),
{
    match v {
        ImageValidity::Everywhere => Validity::Everywhere,
        ImageValidity::In(m) => Validity::In(Memories(m.0)),
    }
}

fn runs_from_image(v: &Vec<ImageRun>) -> (res: Vec<Run>)
    ensures
        res@.map_values(|r: Run| r.state()) =~= v@,
{
    let mut out: Vec<Run> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@.map_values(|r: Run| r.state()) =~= v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        let run = Run::from_raw(v[i].region, v[i].first, v[i].count);
        let ghost before = out@;
        out.push(run);
        proof {
            assert(run.state() == v@[i as int]);
            assert(out@ =~= before.push(run));
            assert(v@.subrange(0, i + 1) =~= v@.subrange(0, i as int).push(v@[i as int]));
        }
        i = i + 1;
    }
    out
}

/// The text of a refusal to restore an image naming block `index`, which it does not hold.
fn no_block(index: u32) -> String {
    let mut message = String::new();
    message.push_str("the image holds no block ");
    push_u64(&mut message, index as u64);
    message
}

/// The block an image names by `index`, among its `blocks` blocks.
fn block_from_image(index: u32, blocks: usize) -> (res: Result<BlockId, String>)
    ensures
        match res {
            Ok(id) => id == index as usize,
            Err(_) => true,
        },
{
    if (index as usize) < blocks {
        Ok(index as usize)
    } else {
        Err(no_block(index))
    }
}

fn blocks_from_image(v: &Vec<u32>, blocks: usize) -> (res: Result<Vec<BlockId>, String>)
    ensures
        match res {
            Ok(ids) => ids@ =~= ids_of(v@),
            Err(_) => true,
        },
{
    let mut out: Vec<BlockId> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ =~= ids_of(v@).subrange(0, i as int),
        decreases v@.len() - i,
    {
        let id = block_from_image(v[i], blocks)?;
        out.push(id);
        i = i + 1;
    }
    Ok(out)
}

fn stamps_from_image(v: &Vec<(ImageGroupId, u64)>) -> (res: Vec<(GroupId, u64)>)
    ensures
        res@ =~= stamps_of(v@),
{
    let mut out: Vec<(GroupId, u64)> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ =~= stamps_of(v@).subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push((GroupId(v[i].0.0), v[i].1));
        i = i + 1;
    }
    out
}

fn target_from_image(t: ImageTarget) -> (res: Target)
    ensures
        target_state(res) == t,
{
    match t {
        ImageTarget::Owner { owner, class, at, key } => Target::Owner {
            owner: OwnerId(owner),
            class,
            at,
            key: match key {
                Some(k) => Some(key_from_image(k)),
                None => None,
            },
        },
        ImageTarget::Entry { key, remote } => Target::Entry { key: key_from_image(key), remote },
        ImageTarget::Slot { owner } => Target::Slot { owner: OwnerId(owner) },
        ImageTarget::Import { owner, class, at } => Target::Import { owner: OwnerId(owner), class, at },
        ImageTarget::Memory { owner, class, at, group, from } => Target::Memory {
            owner: OwnerId(owner),
            class,
            at,
            group: GroupId(group.0),
            from,
        },
    }
}

fn deadline_from_image(d: ImageDeadline) -> (res: Deadline)
    ensures
        deadline_state(res) == d,
{
    match d {
        ImageDeadline::At(t) => Deadline::At(t),
        ImageDeadline::Passed => Deadline::Passed,
    }
}

fn classes_from_image(v: &Vec<ImageClass>) -> (res: Vec<Class>)
    ensures
        res@.map_values(|c: Class| class_state(c)) =~= v@.map_values(|k: ImageClass| class_of(k)),
{
    let mut out: Vec<Class> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@.map_values(|c: Class| class_state(c)) =~= v@.map_values(|k: ImageClass| class_of(k)).subrange(0, i as int),
        decreases v@.len() - i,
    {
        let c = &v[i];
        let class = Class {
            units: c.units,
            host: c.host,
            tensors: c.tensors,
            encoding: c.encoding,
            context: c.context,
            pages: super::util::clone_shapes(&c.pages),
        };
        let ghost before = out@;
        out.push(class);
        proof {
            assert(out@ =~= before.push(class));
            assert(class_state(class) == class_of(v@[i as int]));
            assert(out@.map_values(|c: Class| class_state(c))
                =~= before.map_values(|c: Class| class_state(c)).push(class_state(class)));
            assert(v@.map_values(|k: ImageClass| class_of(k)).subrange(0, i as int + 1)
                =~= v@.map_values(|k: ImageClass| class_of(k)).subrange(0, i as int).push(class_of(v@[i as int])));
        }
        i = i + 1;
    }
    proof {
        assert(v@.map_values(|k: ImageClass| class_of(k)).subrange(0, v@.len() as int)
            =~= v@.map_values(|k: ImageClass| class_of(k)));
    }
    out
}

fn locations_from_image(v: &Vec<Location>) -> (res: Vec<Location>)
    ensures
        res@ == v@,
{
    let mut out: Vec<Location> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ == v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        out.push(v[i]);
        proof {
            assert(out@ =~= v@.subrange(0, i as int + 1));
        }
        i = i + 1;
    }
    proof {
        assert(v@.subrange(0, v@.len() as int) =~= v@);
    }
    out
}

fn paged_from_image(p: &Option<ImagePageTable>) -> (res: Option<PageTable>)
    ensures
        paged_state(res) == paged_of(*p),
{
    match p {
        Some(q) => Some(PageTable {
            ledger: q.ledger,
            arena: q.arena,
            set: q.set as usize,
            pages: locations_from_image(&q.pages),
        }),
        None => None,
    }
}

fn segments_from_image(v: &Vec<(ImageSegment, u32, u32)>) -> (res: Segments)
    ensures
        res@ =~= v@.map_values(
            |x: (ImageSegment, u32, u32)| (Segment { epoch: x.0.epoch, ordinal: x.0.ordinal }, x.1, x.2),
        ),
{
    let mut out: Segments = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            out@ =~= v@.map_values(
                |x: (ImageSegment, u32, u32)| (Segment { epoch: x.0.epoch, ordinal: x.0.ordinal }, x.1, x.2),
            ).subrange(0, i as int),
        decreases v@.len() - i,
    {
        let (s, first, units) = v[i];
        out.push((Segment { epoch: s.epoch, ordinal: s.ordinal }, first, units));
        i = i + 1;
    }
    out
}

/// The text of a refusal to restore an image whose region `index` is not one.
fn no_region(index: usize) -> String {
    let mut message = String::new();
    message.push_str("the image's region ");
    push_u64(&mut message, index as u64);
    message.push_str(" is not a well-formed region");
    message
}

/// The region an image states as number `index`.
fn region_from_image(r: &ImageRegion, index: usize) -> (res: Result<Region, String>)
    requires
        index < 255,
    ensures
        match res {
            Ok(region) => region.wf(index as u8) && region.state() == r.state(),
            Err(_) => true,
        },
{
    if r.id as usize != index {
        return Err(no_region(index));
    }
    let free = runs_from_image(&r.free);
    let outside = runs_from_image(&r.outside);
    let returned = r.returned.clone();
    match Region::from_image(
        r.id,
        r.name.clone(),
        medium_from_image(r.tier),
        r.space,
        r.unit_bytes,
        r.part_bytes,
        r.memory,
        r.closed,
        free,
        outside,
        r.units,
        r.span,
        returned,
    ) {
        Some(region) => {
            proof {
                assert(region.state().free =~= r.state().free);
                assert(region.state().outside =~= r.state().outside);
                assert(region.state() == r.state());
            }
            Ok(region)
        },
        None => Err(no_region(index)),
    }
}

/// The free quota of a memory space an image states: `None` unless its ranges are ascending,
/// disjoint, non-adjacent, non-empty, and inside the byte space.
fn ranges_from_image(q: &ImageRanges) -> (res: Option<Vec<(u64, u64)>>)
    ensures
        match res {
            Some(ranges) => ranges_wf(ranges@) && ranges@ == q.0@,
            None => true,
        },
{
    let s = &q.0;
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
            return None;
        }
        if i > 0 && s[i - 1].0 + s[i - 1].1 >= offset {
            return None;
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
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(s.len());
    let mut j: usize = 0;
    while j < s.len()
        invariant
            0 <= j <= s@.len(),
            ranges@ =~= s@.subrange(0, j as int),
        decreases s@.len() - j,
    {
        ranges.push(s[j]);
        j = j + 1;
    }
    proof {
        assert(s@.subrange(0, s@.len() as int) =~= s@);
    }
    Some(ranges)
}

fn entry_from_image(e: &ImageEntry, blocks: usize) -> (res: Result<Entry, String>)
    ensures
        match res {
            Ok(entry) => entry.state() == e.state(),
            Err(_) => true,
        },
{
    let mut device: Vec<(BlockId, Option<u64>)> = Vec::with_capacity(e.device.len());
    let mut i: usize = 0;
    while i < e.device.len()
        invariant
            0 <= i <= e.device@.len(),
            device@ =~= e.device@.map_values(|d: (u32, Option<u64>)| (d.0 as usize, d.1)).subrange(0, i as int),
        decreases e.device@.len() - i,
    {
        let (index, maker) = e.device[i];
        let id = block_from_image(index, blocks)?;
        device.push((id, maker));
        i = i + 1;
    }
    let host = match e.host {
        Some((index, maker, encoding)) => Some((block_from_image(index, blocks)?, maker, encoding)),
        None => None,
    };
    let entry = Entry { class: e.class, device, host, tokens: e.tokens, remote: e.remote };
    proof {
        assert(entry.state().device =~= e.state().device);
    }
    Ok(entry)
}

fn table_from_image(t: &ImageTable, blocks: usize) -> (res: Result<Vec<(u32, Held)>, String>)
    ensures
        match res {
            Ok(table) => {
                &&& super::table_sorted(table@)
                &&& table@.map_values(|e: (u32, Held)| (e.0, held_state(e.1)))
                    =~= t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1)))
            }
            Err(_) => true,
        },
{
    let mut out: Vec<(u32, Held)> = Vec::with_capacity(t.0.len());
    let mut i: usize = 0;
    while i < t.0.len()
        invariant
            0 <= i <= t.0@.len(),
            out@.len() == i,
            super::table_sorted(out@),
            out@.map_values(|e: (u32, Held)| (e.0, held_state(e.1)))
                =~= t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1))).subrange(0, i as int),
        decreases t.0@.len() - i,
    {
        let (position, held) = t.0[i];
        if i > 0 && position <= out[i - 1].0 {
            return Err("an owner table's positions are not strictly ascending".to_owned());
        }
        let h = match held {
            ImageHeld::Private(index) => Held::Private(block_from_image(index, blocks)?),
            ImageHeld::Shared(index) => Held::Shared(block_from_image(index, blocks)?),
        };
        let ghost before = out@;
        out.push((position, h));
        proof {
            assert(out@ =~= before.push((position, h)));
            assert(super::table_sorted(out@)) by {
                assert forall|a: int, b: int|
                    #![trigger out@[a], out@[b]]
                    0 <= a < b < out@.len() implies out@[a].0 < out@[b].0
                by {
                    if b < before.len() {
                        assert(out@[a] == before[a] && out@[b] == before[b]);
                    } else {
                        assert(b == before.len());
                        assert(out@[b].0 == position);
                        if a < before.len() - 1 {
                            assert(before[a].0 < before[before.len() - 1].0);
                        }
                        assert(before[before.len() - 1].0 < position);
                    }
                };
            };
            let image_entries = t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1)));
            assert(image_entries.subrange(0, i + 1) =~= image_entries.subrange(0, i as int).push(image_entries[i as int]));
        }
        i = i + 1;
    }
    Ok(out)
}

fn owner_from_image(o: &ImageOwner, blocks: usize) -> (res: Result<Owner, String>)
    ensures
        match res {
            Ok(owner) => {
                &&& owner.state() == o.state()
                &&& forall|c: int|
                    0 <= c < owner.tables@.len() ==> super::table_sorted((#[trigger] owner.tables@[c])@)
            }
            Err(_) => true,
        },
{
    let mut tables: Vec<Vec<(u32, Held)>> = Vec::with_capacity(o.tables.len());
    let mut i: usize = 0;
    while i < o.tables.len()
        invariant
            0 <= i <= o.tables@.len(),
            tables@.len() == i,
            forall|c: int|
                0 <= c < tables@.len() ==> super::table_sorted((#[trigger] tables@[c])@),
            tables@.map_values(
                |t: Vec<(u32, Held)>| t@.map_values(|e: (u32, Held)| (e.0, held_state(e.1))),
            ) =~= o.tables@.map_values(
                |t: ImageTable| t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1))),
            ).subrange(0, i as int),
        decreases o.tables@.len() - i,
    {
        let table = table_from_image(&o.tables[i], blocks)?;
        let ghost before = tables@;
        let ghost pushed = table;
        tables.push(table);
        proof {
            assert(tables@ =~= before.push(pushed));
            let image_tables = o.tables@.map_values(
                |t: ImageTable| t.0@.map_values(|e: (u32, ImageHeld)| (e.0, held_of(e.1))),
            );
            assert(image_tables.subrange(0, i + 1) =~= image_tables.subrange(0, i as int).push(image_tables[i as int]));
        }
        i = i + 1;
    }
    let slot = block_from_image(o.slot, blocks)?;
    let owner = Owner { group: GroupId(o.group.0), slot, tables, moving: o.moving };
    proof {
        assert(owner.state().tables =~= o.state().tables);
    }
    Ok(owner)
}

fn deferred_from_image(d: &ImageDeferred, blocks: usize) -> (res: Result<Deferred, String>)
    ensures
        match res {
            Ok(work) => work.state() == d.state(),
            Err(_) => true,
        },
{
    match d {
        ImageDeferred::Release { blocks: ids } => {
            let mapped = blocks_from_image(ids, blocks)?;
            Ok(Deferred::Release { blocks: mapped })
        },
        ImageDeferred::Commit { queue, request, owner, class, at, block, key, tokens, rest } => {
            let block = block_from_image(*block, blocks)?;
            Ok(Deferred::Commit {
                queue: *queue,
                request: RequestId(*request),
                owner: OwnerId(*owner),
                class: *class,
                at: *at,
                block,
                key: key_from_image(*key),
                tokens: *tokens,
                rest: stamps_from_image(rest),
            })
        },
        ImageDeferred::Lend { queue, request, owner, lease, rest } => Ok(Deferred::Lend {
            queue: *queue,
            request: RequestId(*request),
            owner: OwnerId(*owner),
            lease: *lease,
            rest: stamps_from_image(rest),
        }),
        ImageDeferred::Finish { queue, request, copy, ok, rest } => Ok(Deferred::Finish {
            queue: *queue,
            request: RequestId(*request),
            copy: RequestId(*copy),
            ok: *ok,
            rest: stamps_from_image(rest),
        }),
        ImageDeferred::Replicate { queue, request, owner, class, at, block, from, to, rest } => {
            let block = block_from_image(*block, blocks)?;
            Ok(Deferred::Replicate {
                queue: *queue,
                request: RequestId(*request),
                owner: OwnerId(*owner),
                class: *class,
                at: *at,
                block,
                from: *from,
                to: GroupId(to.0),
                rest: stamps_from_image(rest),
            })
        },
    }
}

fn group_from_image(g: &ImageGroup, blocks: usize) -> (res: Result<Group, String>)
    ensures
        match res {
            Ok(group) => group.state() == g.state(),
            Err(_) => true,
        },
{
    let mut parts: Vec<Memories> = Vec::with_capacity(g.parts.len());
    let mut i: usize = 0;
    while i < g.parts.len()
        invariant
            0 <= i <= g.parts@.len(),
            parts@ =~= g.parts@.map_values(|m: ImageMemories| Memories(m.0)).subrange(0, i as int),
        decreases g.parts@.len() - i,
    {
        parts.push(Memories(g.parts[i].0));
        i = i + 1;
    }
    let mut deferred: Vec<(u64, Deferred)> = Vec::with_capacity(g.deferred.len());
    let mut j: usize = 0;
    while j < g.deferred.len()
        invariant
            0 <= j <= g.deferred@.len(),
            deferred@.map_values(|d: (u64, Deferred)| (d.0, d.1.state())) =~= g.deferred@.map_values(
                |d: (u64, ImageDeferred)| (d.0, d.1.state()),
            ).subrange(0, j as int),
        decreases g.deferred@.len() - j,
    {
        let work = deferred_from_image(&g.deferred[j].1, blocks)?;
        let ghost before = deferred@;
        let ghost pushed = (g.deferred[j as int].0, work);
        deferred.push((g.deferred[j].0, work));
        proof {
            assert(deferred@ =~= before.push(pushed));
            let image_deferred = g.deferred@.map_values(|d: (u64, ImageDeferred)| (d.0, d.1.state()));
            assert(image_deferred.subrange(0, j + 1) =~= image_deferred.subrange(0, j as int).push(image_deferred[j as int]));
        }
        j = j + 1;
    }
    let group = Group {
        memory: g.memory,
        slots: g.slots,
        regions: clone_vec_vec_u8(&g.regions),
        receives: clone_vec_vec_u8(&g.receives),
        parts,
        completed: g.completed,
        deferred,
    };
    proof {
        assert(group.state().regions =~= g.state().regions);
        assert(group.state().receives =~= g.state().receives);
        assert(group.state().parts =~= g.state().parts);
        assert(group.state().deferred =~= g.state().deferred);
    }
    Ok(group)
}

fn copy_from_image(c: &ImageCopy, blocks: usize) -> (res: Result<Copy, String>)
    ensures
        match res {
            Ok(copy) => copy.state() == c.state(),
            Err(_) => true,
        },
{
    let reads = blocks_from_image(&c.reads, blocks)?;
    let write = block_from_image(c.write, blocks)?;
    let deadline = match c.deadline {
        Some(d) => Some(deadline_from_image(d)),
        None => None,
    };
    Ok(Copy {
        memory: Memories(c.memory.0),
        reads,
        write,
        to: target_from_image(c.to),
        fill: c.fill,
        deadline,
    })
}

fn copies_from_image(v: &Vec<ImageCopy>, blocks: usize) -> (res: Result<Vec<Copy>, String>)
    ensures
        match res {
            Ok(copies) => copy_states(copies@) =~= image_copy_states(v@),
            Err(_) => true,
        },
{
    let mut out: Vec<Copy> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            0 <= i <= v@.len(),
            copy_states(out@) =~= image_copy_states(v@).subrange(0, i as int),
        decreases v@.len() - i,
    {
        let copy = copy_from_image(&v[i], blocks)?;
        let ghost before = out@;
        let ghost pushed = copy;
        out.push(copy);
        proof {
            assert(out@ =~= before.push(pushed));
            assert(image_copy_states(v@).subrange(0, i + 1)
                =~= image_copy_states(v@).subrange(0, i as int).push(image_copy_states(v@)[i as int]));
        }
        i = i + 1;
    }
    Ok(out)
}

fn import_from_image(i: &ImageImport) -> (res: Import)
    ensures
        res.state() == i.state(),
{
    let endpoint = match &i.lender.endpoint {
        Some(e) => Some(e.clone()),
        None => None,
    };
    Import {
        owner: OwnerId(i.owner),
        lender: Lender { endpoint, session: i.lender.session, owner: OwnerId(i.lender.owner) },
        push: i.push,
        transport: TransportCode(i.transport.0),
        live: i.live,
    }
}

// -------------------------------------------------------------------------
// The blocks of an image fit its regions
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

/// The units of the runs before `(b, k)`, by region.
pub(crate) open spec fn units_before(blocks: Seq<Option<Block>>, b: int, k: int, r: u8, u: u32) -> bool {
    exists|b1: int, k1: int|
        #![trigger run_of(blocks, b1, k1)]
        has_run(blocks, b1, k1) && run_before(b1, k1, b, k) && run_of(blocks, b1, k1).region == r
            && run_of(blocks, b1, k1).first as int <= u as int && (u as int) < run_of(blocks, b1, k1).end_spec()
}

/// Whether every block's runs lie in their regions' spans apart from the regions' free and
/// outside runs, and no two runs of the blocks share a unit; every region is well formed.
fn blocks_fit(blocks: &Vec<Option<Block>>, regions: &Vec<Region>) -> (ok: bool)
    requires
        regions@.len() <= 255,
        forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
        forall|b: int| 0 <= b < blocks@.len() ==> (#[trigger] blocks@[b]).is_some(),
        forall|b: int| 0 <= b < blocks@.len() ==> (#[trigger] blocks@[b]).unwrap().refs > 0,
    ensures
        ok ==> forall|b: int| 0 <= b < blocks@.len() ==> match #[trigger] blocks@[b] {
            None => true,
            Some(block) => block.wf(regions@),
        },
        ok ==> blocks_disjoint(blocks@),
{
    // Every unit of a run checked so far, by region.
    let mut seen: DenseMap<(u8, u32), bool> = DenseMap::new();
    let mut b: usize = 0;
    while b < blocks.len()
        invariant
            regions@.len() <= 255,
            forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
            forall|x: int| 0 <= x < blocks@.len() ==> (#[trigger] blocks@[x]).is_some(),
            0 <= b <= blocks@.len(),
            seen.wf(),
            forall|r: u8, u: u32| seen.dom_spec().contains((r, u)) <==> units_before(blocks@, b as int, 0, r, u),
            forall|b1: int, k1: int|
                #![trigger run_of(blocks@, b1, k1)]
                has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, 0)
                    ==> run_fits(regions@, run_of(blocks@, b1, k1)),
            forall|b1: int, k1: int, b2: int, k2: int|
                #![trigger run_of(blocks@, b1, k1), run_of(blocks@, b2, k2)]
                has_run(blocks@, b1, k1) && has_run(blocks@, b2, k2)
                    && run_before(b1, k1, b as int, 0) && run_before(b2, k2, b as int, 0)
                    && (b1 != b2 || k1 != k2)
                    && run_of(blocks@, b1, k1).region == run_of(blocks@, b2, k2).region
                    ==> run_of(blocks@, b1, k1).unit_set().disjoint(run_of(blocks@, b2, k2).unit_set()),
        decreases blocks@.len() - b,
    {
        let block = match &blocks[b] {
            Some(block) => block,
            None => return false,
        };
        let mut k: usize = 0;
        while k < block.runs.len()
            invariant
                regions@.len() <= 255,
                forall|i: int| 0 <= i < regions@.len() ==> (#[trigger] regions@[i]).wf(i as u8),
                forall|x: int| 0 <= x < blocks@.len() ==> (#[trigger] blocks@[x]).is_some(),
                0 <= b < blocks@.len(),
                blocks@[b as int] == Some(*block),
                0 <= k <= block.runs@.len(),
                seen.wf(),
                forall|r: u8, u: u32| seen.dom_spec().contains((r, u)) <==> units_before(blocks@, b as int, k as int, r, u),
                forall|b1: int, k1: int|
                    #![trigger run_of(blocks@, b1, k1)]
                    has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, k as int)
                        ==> run_fits(regions@, run_of(blocks@, b1, k1)),
                forall|b1: int, k1: int, b2: int, k2: int|
                    #![trigger run_of(blocks@, b1, k1), run_of(blocks@, b2, k2)]
                    has_run(blocks@, b1, k1) && has_run(blocks@, b2, k2)
                        && run_before(b1, k1, b as int, k as int) && run_before(b2, k2, b as int, k as int)
                        && (b1 != b2 || k1 != k2)
                        && run_of(blocks@, b1, k1).region == run_of(blocks@, b2, k2).region
                        ==> run_of(blocks@, b1, k1).unit_set().disjoint(run_of(blocks@, b2, k2).unit_set()),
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
            if run.count == 0 || run.first < region.span.0 || run.first as u64 + run.count as u64 > region.span.1 as u64 {
                return false;
            }
            if runs_overlap(&region.free, run.first, run.count) || runs_overlap(&region.outside, run.first, run.count) {
                return false;
            }
            let end = run.first + run.count;
            let mut u: u32 = run.first;
            while u < end
                invariant
                    run.first <= u <= end,
                    end as int == run.end_spec(),
                    seen.wf(),
                    forall|r: u8, x: u32| seen.dom_spec().contains((r, x)) <==> (
                        units_before(blocks@, b as int, k as int, r, x)
                            || (r == run.region && run.first <= x && x < u)
                    ),
                    forall|x: u32| run.first <= x < u ==> !units_before(blocks@, b as int, k as int, run.region, x),
                decreases end - u,
            {
                if seen.contains_key(&(run.region, u)) {
                    return false;
                }
                let _ = seen.insert((run.region, u), true);
                u = u + 1;
            }
            proof {
                let rk = run_of(blocks@, b as int, k as int);
                // The run shares no unit with an earlier run.
                assert forall|b1: int, k1: int|
                    #![trigger run_of(blocks@, b1, k1)]
                    has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, k as int)
                        && run_of(blocks@, b1, k1).region == rk.region
                    implies run_of(blocks@, b1, k1).unit_set().disjoint(rk.unit_set())
                by {
                    let r1 = run_of(blocks@, b1, k1);
                    assert forall|x: int| !(r1.unit_set().contains(x) && rk.unit_set().contains(x)) by {
                        if r1.unit_set().contains(x) && rk.unit_set().contains(x) {
                            let xu = x as u32;
                            assert(units_before(blocks@, b as int, k as int, rk.region, xu));
                        }
                    };
                };
                assert forall|r: u8, x: u32|
                    seen.dom_spec().contains((r, x)) <==> units_before(blocks@, b as int, (k + 1) as int, r, x)
                by {
                    if units_before(blocks@, b as int, (k + 1) as int, r, x) {
                        let (b1, k1) = choose|b1: int, k1: int|
                            #![trigger run_of(blocks@, b1, k1)]
                            has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, (k + 1) as int)
                                && run_of(blocks@, b1, k1).region == r
                                && run_of(blocks@, b1, k1).first as int <= x as int
                                && (x as int) < run_of(blocks@, b1, k1).end_spec();
                        if !(b1 == b as int && k1 == k as int) {
                            assert(units_before(blocks@, b as int, k as int, r, x));
                        }
                    }
                    if units_before(blocks@, b as int, k as int, r, x) {
                        let (b1, k1) = choose|b1: int, k1: int|
                            #![trigger run_of(blocks@, b1, k1)]
                            has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, k as int)
                                && run_of(blocks@, b1, k1).region == r
                                && run_of(blocks@, b1, k1).first as int <= x as int
                                && (x as int) < run_of(blocks@, b1, k1).end_spec();
                        assert(run_before(b1, k1, b as int, (k + 1) as int));
                    }
                    if r == run.region && run.first <= x && x < end {
                        assert(has_run(blocks@, b as int, k as int));
                        assert(run_before(b as int, k as int, b as int, (k + 1) as int));
                    }
                };
            }
            k = k + 1;
        }
        proof {
            assert forall|r: u8, x: u32|
                seen.dom_spec().contains((r, x)) <==> units_before(blocks@, (b + 1) as int, 0, r, x)
            by {
                if units_before(blocks@, (b + 1) as int, 0, r, x) {
                    let (b1, k1) = choose|b1: int, k1: int|
                        #![trigger run_of(blocks@, b1, k1)]
                        has_run(blocks@, b1, k1) && run_before(b1, k1, (b + 1) as int, 0)
                            && run_of(blocks@, b1, k1).region == r
                            && run_of(blocks@, b1, k1).first as int <= x as int
                            && (x as int) < run_of(blocks@, b1, k1).end_spec();
                    assert(run_before(b1, k1, b as int, block.runs@.len() as int));
                }
                if units_before(blocks@, b as int, block.runs@.len() as int, r, x) {
                    let (b1, k1) = choose|b1: int, k1: int|
                        #![trigger run_of(blocks@, b1, k1)]
                        has_run(blocks@, b1, k1) && run_before(b1, k1, b as int, block.runs@.len() as int)
                            && run_of(blocks@, b1, k1).region == r
                            && run_of(blocks@, b1, k1).first as int <= x as int
                            && (x as int) < run_of(blocks@, b1, k1).end_spec();
                    assert(run_before(b1, k1, (b + 1) as int, 0));
                }
            };
        }
        b = b + 1;
    }
    proof {
        assert forall|x: int| 0 <= x < blocks@.len() implies match #[trigger] blocks@[x] {
            None => true,
            Some(block) => block.wf(regions@),
        } by {
            let block = blocks@[x].unwrap();
            assert forall|k: int| 0 <= k < block.runs@.len() implies run_fits(regions@, #[trigger] block.runs@[k]) by {
                assert(has_run(blocks@, x, k) && run_before(x, k, blocks@.len() as int, 0));
                assert(run_of(blocks@, x, k) == block.runs@[k]);
            };
            assert forall|i: int, j: int|
                #![trigger block.runs@[i], block.runs@[j]]
                0 <= i < j < block.runs@.len() && block.runs@[i].region == block.runs@[j].region
                implies block.runs@[i].unit_set().disjoint(block.runs@[j].unit_set())
            by {
                assert(run_of(blocks@, x, i) == block.runs@[i] && run_of(blocks@, x, j) == block.runs@[j]);
                assert(has_run(blocks@, x, i) && has_run(blocks@, x, j));
            };
        };
        assert forall|b1: int, b2: int, k1: int, k2: int|
            #![trigger blocks@[b1].unwrap().runs@[k1], blocks@[b2].unwrap().runs@[k2]]
            0 <= b1 < blocks@.len() && 0 <= b2 < blocks@.len() && b1 != b2
                && blocks@[b1].is_some() && blocks@[b2].is_some()
                && 0 <= k1 < blocks@[b1].unwrap().runs@.len()
                && 0 <= k2 < blocks@[b2].unwrap().runs@.len()
                && blocks@[b1].unwrap().runs@[k1].region == blocks@[b2].unwrap().runs@[k2].region
            implies blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(blocks@[b2].unwrap().runs@[k2].unit_set())
        by {
            assert(run_of(blocks@, b1, k1) == blocks@[b1].unwrap().runs@[k1]);
            assert(run_of(blocks@, b2, k2) == blocks@[b2].unwrap().runs@[k2]);
            assert(has_run(blocks@, b1, k1) && has_run(blocks@, b2, k2));
        };
    }
    true
}

// -------------------------------------------------------------------------
// Restoring a pool from its image
// -------------------------------------------------------------------------

// -------------------------------------------------------------------------
// The tables of an image
// -------------------------------------------------------------------------

fn classes_table_from_image(image: &PoolImage) -> (res: DenseMap<ClientId, (Vec<Class>, u8)>)
    ensures
        res.wf(),
        classes_state(res.map_view()) == pairs_map(image.classes_pairs()),
{
    let mut map: DenseMap<ClientId, (Vec<Class>, u8)> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.classes.len()
        invariant
            0 <= i <= image.classes@.len(),
            map.wf(),
            classes_state(map.map_view()) =~= pairs_map(image.classes_pairs().subrange(0, i as int)),
        decreases image.classes@.len() - i,
    {
        let classes = classes_from_image(&image.classes[i].1);
        let value = (classes, image.classes[i].2);
        let key = image.classes[i].0;
        let ghost before = map.map_view();
        let ghost projected = (value.0@.map_values(|c: Class| class_state(c)), value.1);
        let _ = map.insert(key, value);
        proof {
            lemma_pairs_map_push(image.classes_pairs(), i as int);
            assert(classes_state(map.map_view()) =~= classes_state(before).insert(key, projected));
            assert(image.classes_pairs()[i as int] == (key, projected));
        }
        i = i + 1;
    }
    proof {
        assert(image.classes_pairs().subrange(0, image.classes@.len() as int) =~= image.classes_pairs());
    }
    map
}

fn cache_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<Key, Entry>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && cache_state(map.map_view()) == pairs_map(image.cache_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<Key, Entry> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.cache.len()
        invariant
            0 <= i <= image.cache@.len(),
            map.wf(),
            cache_state(map.map_view()) =~= pairs_map(image.cache_pairs().subrange(0, i as int)),
        decreases image.cache@.len() - i,
    {
        let entry = entry_from_image(&image.cache[i].1, blocks)?;
        let key = key_from_image(image.cache[i].0);
        let ghost before = map.map_view();
        let ghost value = entry;
        let _ = map.insert(key, entry);
        proof {
            lemma_pairs_map_push(image.cache_pairs(), i as int);
            assert(cache_state(map.map_view()) =~= cache_state(before).insert(key, value.state()));
        }
        i = i + 1;
    }
    proof {
        assert(image.cache_pairs().subrange(0, image.cache@.len() as int) =~= image.cache_pairs());
    }
    Ok(map)
}

fn owners_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<(ClientId, OwnerId), Owner>, String>)
    ensures
        match res {
            Ok(map) => {
                &&& map.wf()
                &&& super::owner_tables_wf(map.map_view())
                &&& owners_state(map.map_view()) == pairs_map(image.owners_pairs())
            }
            Err(_) => true,
        },
{
    let mut map: DenseMap<(ClientId, OwnerId), Owner> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.owners.len()
        invariant
            0 <= i <= image.owners@.len(),
            map.wf(),
            super::owner_tables_wf(map.map_view()),
            owners_state(map.map_view()) =~= pairs_map(image.owners_pairs().subrange(0, i as int)),
        decreases image.owners@.len() - i,
    {
        let owner = owner_from_image(&image.owners[i].2, blocks)?;
        let key = (image.owners[i].0, OwnerId(image.owners[i].1));
        let ghost before = map.map_view();
        let ghost value = owner;
        let _ = map.insert(key, owner);
        proof {
            lemma_pairs_map_push(image.owners_pairs(), i as int);
            assert(owners_state(map.map_view()) =~= owners_state(before).insert(key, value.state()));
        }
        i = i + 1;
    }
    proof {
        assert(image.owners_pairs().subrange(0, image.owners@.len() as int) =~= image.owners_pairs());
    }
    Ok(map)
}

fn groups_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<(ClientId, GroupId), Group>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && groups_state(map.map_view()) == pairs_map(image.groups_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<(ClientId, GroupId), Group> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.groups.len()
        invariant
            0 <= i <= image.groups@.len(),
            map.wf(),
            groups_state(map.map_view()) =~= pairs_map(image.groups_pairs().subrange(0, i as int)),
        decreases image.groups@.len() - i,
    {
        let group = group_from_image(&image.groups[i].2, blocks)?;
        let key = (image.groups[i].0, GroupId(image.groups[i].1.0));
        let ghost before = map.map_view();
        let ghost value = group;
        let _ = map.insert(key, group);
        proof {
            lemma_pairs_map_push(image.groups_pairs(), i as int);
            assert(groups_state(map.map_view()) =~= groups_state(before).insert(key, value.state()));
        }
        i = i + 1;
    }
    proof {
        assert(image.groups_pairs().subrange(0, image.groups@.len() as int) =~= image.groups_pairs());
    }
    Ok(map)
}

fn copies_table_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<(QueueId, RequestId), Vec<Copy>>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && copies_state(map.map_view()) == pairs_map(image.copies_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<(QueueId, RequestId), Vec<Copy>> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.copies.len()
        invariant
            0 <= i <= image.copies@.len(),
            map.wf(),
            copies_state(map.map_view()) =~= pairs_map(image.copies_pairs().subrange(0, i as int)),
        decreases image.copies@.len() - i,
    {
        let copies = copies_from_image(&image.copies[i].2, blocks)?;
        let key = (image.copies[i].0, RequestId(image.copies[i].1));
        let ghost before = map.map_view();
        let ghost value = copies;
        let _ = map.insert(key, copies);
        proof {
            lemma_pairs_map_push(image.copies_pairs(), i as int);
            assert(copies_state(map.map_view()) =~= copies_state(before).insert(key, copy_states(value@)));
        }
        i = i + 1;
    }
    proof {
        assert(image.copies_pairs().subrange(0, image.copies@.len() as int) =~= image.copies_pairs());
    }
    Ok(map)
}

fn responses_from_image(image: &PoolImage) -> (res: DenseMap<(QueueId, RequestId), Vec<Key>>)
    ensures
        res.wf(),
        keys_table_state(res.map_view()) == pairs_map(image.responses_pairs()),
{
    let mut map: DenseMap<(QueueId, RequestId), Vec<Key>> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.responses.len()
        invariant
            0 <= i <= image.responses@.len(),
            map.wf(),
            keys_table_state(map.map_view()) =~= pairs_map(image.responses_pairs().subrange(0, i as int)),
        decreases image.responses@.len() - i,
    {
        let keys = keys_from_image(&image.responses[i].2);
        let key = (image.responses[i].0, RequestId(image.responses[i].1));
        let ghost before = map.map_view();
        let ghost value = keys;
        let _ = map.insert(key, keys);
        proof {
            lemma_pairs_map_push(image.responses_pairs(), i as int);
            assert(keys_table_state(map.map_view()) =~= keys_table_state(before).insert(key, value@));
        }
        i = i + 1;
    }
    proof {
        assert(image.responses_pairs().subrange(0, image.responses@.len() as int) =~= image.responses_pairs());
    }
    map
}

fn sessions_from_image(image: &PoolImage) -> (res: DenseMap<ClientId, u64>)
    ensures
        res.wf(),
        res.map_view() == pairs_map(image.sessions@),
{
    let mut map: DenseMap<ClientId, u64> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.sessions.len()
        invariant
            0 <= i <= image.sessions@.len(),
            map.wf(),
            map.map_view() =~= pairs_map(image.sessions@.subrange(0, i as int)),
        decreases image.sessions@.len() - i,
    {
        let _ = map.insert(image.sessions[i].0, image.sessions[i].1);
        proof {
            lemma_pairs_map_push(image.sessions@, i as int);
        }
        i = i + 1;
    }
    proof {
        assert(image.sessions@.subrange(0, image.sessions@.len() as int) =~= image.sessions@);
    }
    map
}

fn trial_from_image(image: &PoolImage) -> (res: DenseMap<u64, bool>)
    ensures
        res.wf(),
        res.map_view() == pairs_map(image.trial@),
{
    let mut map: DenseMap<u64, bool> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.trial.len()
        invariant
            0 <= i <= image.trial@.len(),
            map.wf(),
            map.map_view() =~= pairs_map(image.trial@.subrange(0, i as int)),
        decreases image.trial@.len() - i,
    {
        let _ = map.insert(image.trial[i].0, image.trial[i].1);
        proof {
            lemma_pairs_map_push(image.trial@, i as int);
        }
        i = i + 1;
    }
    proof {
        assert(image.trial@.subrange(0, image.trial@.len() as int) =~= image.trial@);
    }
    map
}

fn numbers_from_image(image: &PoolImage) -> (res: DenseMap<QueueId, (u64, u64)>)
    ensures
        res.wf(),
        res.map_view() == pairs_map(image.numbers@),
{
    let mut map: DenseMap<QueueId, (u64, u64)> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.numbers.len()
        invariant
            0 <= i <= image.numbers@.len(),
            map.wf(),
            map.map_view() =~= pairs_map(image.numbers@.subrange(0, i as int)),
        decreases image.numbers@.len() - i,
    {
        let _ = map.insert(image.numbers[i].0, image.numbers[i].1);
        proof {
            lemma_pairs_map_push(image.numbers@, i as int);
        }
        i = i + 1;
    }
    proof {
        assert(image.numbers@.subrange(0, image.numbers@.len() as int) =~= image.numbers@);
    }
    map
}

fn holds_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<u64, Vec<BlockId>>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && ids_table_state(map.map_view()) == pairs_map(image.holds_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<u64, Vec<BlockId>> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.holds.len()
        invariant
            0 <= i <= image.holds@.len(),
            map.wf(),
            ids_table_state(map.map_view()) =~= pairs_map(image.holds_pairs().subrange(0, i as int)),
        decreases image.holds@.len() - i,
    {
        let ids = blocks_from_image(&image.holds[i].1, blocks)?;
        let key = image.holds[i].0;
        let ghost before = map.map_view();
        let ghost value = ids;
        let _ = map.insert(key, ids);
        proof {
            lemma_pairs_map_push(image.holds_pairs(), i as int);
            assert(ids_table_state(map.map_view()) =~= ids_table_state(before).insert(key, value@));
        }
        i = i + 1;
    }
    proof {
        assert(image.holds_pairs().subrange(0, image.holds@.len() as int) =~= image.holds_pairs());
    }
    Ok(map)
}

fn lends_from_image(image: &PoolImage) -> (res: DenseMap<(ClientId, OwnerId), (u64, u16)>)
    ensures
        res.wf(),
        res.map_view() == pairs_map(image.lends_pairs()),
{
    let mut map: DenseMap<(ClientId, OwnerId), (u64, u16)> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.lends.len()
        invariant
            0 <= i <= image.lends@.len(),
            map.wf(),
            map.map_view() =~= pairs_map(image.lends_pairs().subrange(0, i as int)),
        decreases image.lends@.len() - i,
    {
        let (client, owner, lease, queue) = image.lends[i];
        let _ = map.insert((client, OwnerId(owner)), (lease, queue));
        proof {
            lemma_pairs_map_push(image.lends_pairs(), i as int);
        }
        i = i + 1;
    }
    proof {
        assert(image.lends_pairs().subrange(0, image.lends@.len() as int) =~= image.lends_pairs());
    }
    map
}

fn imports_from_image(image: &PoolImage) -> (res: DenseMap<(QueueId, RequestId), Import>)
    ensures
        res.wf(),
        imports_state(res.map_view()) == pairs_map(image.imports_pairs()),
{
    let mut map: DenseMap<(QueueId, RequestId), Import> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.imports.len()
        invariant
            0 <= i <= image.imports@.len(),
            map.wf(),
            imports_state(map.map_view()) =~= pairs_map(image.imports_pairs().subrange(0, i as int)),
        decreases image.imports@.len() - i,
    {
        let import = import_from_image(&image.imports[i].2);
        let key = (image.imports[i].0, RequestId(image.imports[i].1));
        let ghost before = map.map_view();
        let ghost value = import;
        let _ = map.insert(key, import);
        proof {
            lemma_pairs_map_push(image.imports_pairs(), i as int);
            assert(imports_state(map.map_view()) =~= imports_state(before).insert(key, value.state()));
        }
        i = i + 1;
    }
    proof {
        assert(image.imports_pairs().subrange(0, image.imports@.len() as int) =~= image.imports_pairs());
    }
    map
}

fn borrows_from_image(image: &PoolImage, blocks: usize) -> (res: Result<DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && ids_table_state(map.map_view()) == pairs_map(image.borrows_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.borrows.len()
        invariant
            0 <= i <= image.borrows@.len(),
            map.wf(),
            ids_table_state(map.map_view()) =~= pairs_map(image.borrows_pairs().subrange(0, i as int)),
        decreases image.borrows@.len() - i,
    {
        let ids = blocks_from_image(&image.borrows[i].3, blocks)?;
        let key = (image.borrows[i].0, image.borrows[i].1, OwnerId(image.borrows[i].2));
        let ghost before = map.map_view();
        let ghost value = ids;
        let _ = map.insert(key, ids);
        proof {
            lemma_pairs_map_push(image.borrows_pairs(), i as int);
            assert(ids_table_state(map.map_view()) =~= ids_table_state(before).insert(key, value@));
        }
        i = i + 1;
    }
    proof {
        assert(image.borrows_pairs().subrange(0, image.borrows@.len() as int) =~= image.borrows_pairs());
    }
    Ok(map)
}

/// The ledgers of an image, each restored only when it holds the ledger's invariant
/// ([`Arenas::restore`]).
fn ledgers_from_image(image: &PoolImage) -> (res: Result<DenseMap<QueueId, Arenas>, String>)
    ensures
        match res {
            Ok(map) => {
                &&& map.wf()
                &&& forall|q: QueueId| #[trigger] map.dom_spec().contains(q) ==> map.map_view()[q].wf()
                &&& ledgers_state(map.map_view()) == pairs_map(image.ledgers_pairs())
            },
            Err(_) => true,
        },
{
    let mut map: DenseMap<QueueId, Arenas> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.ledgers.len()
        invariant
            0 <= i <= image.ledgers@.len(),
            map.wf(),
            forall|q: QueueId| #[trigger] map.dom_spec().contains(q) ==> map.map_view()[q].wf(),
            ledgers_state(map.map_view()) =~= pairs_map(image.ledgers_pairs().subrange(0, i as int)),
        decreases image.ledgers@.len() - i,
    {
        let ledger = match Arenas::restore(&image.ledgers[i]) {
            Some(ledger) => ledger,
            None => {
                return Err("the image's ledger of an allocator's arenas breaks its invariant".to_owned());
            },
        };
        let key = image.ledgers[i].owner;
        let ghost before = map.map_view();
        let ghost value = ledger;
        let _ = map.insert(key, ledger);
        proof {
            lemma_pairs_map_push(image.ledgers_pairs(), i as int);
            assert(ledgers_state(map.map_view()) =~= ledgers_state(before).insert(key, ledger_state(value.view())));
            assert forall|q: QueueId| #[trigger] map.dom_spec().contains(q) implies map.map_view()[q].wf() by {
                if q != key {
                    assert(before.dom().contains(q));
                }
            };
        }
        i = i + 1;
    }
    proof {
        assert(image.ledgers_pairs().subrange(0, image.ledgers@.len() as int) =~= image.ledgers_pairs());
    }
    Ok(map)
}

/// The blocks of a page set of an image, by their numbers in the pool: each must be a block the
/// image holds.
fn placing_blocks_from_image(blocks: &Vec<(u32, u8, u32, u32)>, held: usize) -> (res: Option<Vec<(BlockId, u8, u32, u32)>>)
    ensures
        match res {
            Some(out) => out@ == blocks@.map_values(|b: (u32, u8, u32, u32)| (b.0 as usize, b.1, b.2, b.3)),
            None => true,
        },
{
    let mut out: Vec<(BlockId, u8, u32, u32)> = Vec::with_capacity(blocks.len());
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            0 <= i <= blocks@.len(),
            out@ =~= blocks@.subrange(0, i as int).map_values(|b: (u32, u8, u32, u32)| (b.0 as usize, b.1, b.2, b.3)),
        decreases blocks@.len() - i,
    {
        let (block, class, position, count) = blocks[i];
        if block as usize >= held {
            return None;
        }
        out.push((block as usize, class, position, count));
        i = i + 1;
    }
    proof {
        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
    }
    Some(out)
}

/// What a page set's placement completes, from an image: a `Copy` completion must read back
/// under request number 0.
fn continuation_from_image(then: &ImageContinuation) -> (res: Option<Continuation>)
    ensures
        match res {
            Some(c) => continuation_state(c) == then.state(),
            None => true,
        },
{
    match then {
        ImageContinuation::Grow { through } => Some(Continuation::Grow { through: *through }),
        ImageContinuation::Copy { completion } => match Completion::decode(completion.as_slice()) {
            Ok((request, decoded)) => {
                if request.0 == 0 {
                    proof {
                        assert(request == RequestId(0));
                    }
                    Some(Continuation::Copy { completion: decoded })
                } else {
                    None
                }
            },
            Err(_) => None,
        },
        ImageContinuation::Task => Some(Continuation::Task),
    }
}

fn placing_from_image(image: &PoolImage, held: usize) -> (res: Result<DenseMap<u64, Placing>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && placing_table_state(map.map_view()) == pairs_map(image.placing_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<u64, Placing> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.placing.len()
        invariant
            0 <= i <= image.placing@.len(),
            map.wf(),
            placing_table_state(map.map_view()) =~= pairs_map(image.placing_pairs().subrange(0, i as int)),
        decreases image.placing@.len() - i,
    {
        let stated = &image.placing[i].1;
        let blocks = match placing_blocks_from_image(&stated.blocks, held) {
            Some(blocks) => blocks,
            None => return Err("the image's page set names a block it does not hold".to_owned()),
        };
        let then = match continuation_from_image(&stated.then) {
            Some(then) => then,
            None => return Err("the image's page set completes a record that does not read back".to_owned()),
        };
        let placing = Placing {
            queue: stated.queue,
            request: RequestId(stated.request),
            owner: OwnerId(stated.owner),
            blocks,
            then,
        };
        let key = image.placing[i].0;
        let ghost before = map.map_view();
        let ghost value = placing;
        let _ = map.insert(key, placing);
        proof {
            lemma_pairs_map_push(image.placing_pairs(), i as int);
            assert(placing_state(value) == image.placing@[i as int].1.state());
            assert(placing_table_state(map.map_view()) =~= placing_table_state(before).insert(key, placing_state(value)));
        }
        i = i + 1;
    }
    proof {
        assert(image.placing_pairs().subrange(0, image.placing@.len() as int) =~= image.placing_pairs());
    }
    Ok(map)
}

fn places_from_image(image: &PoolImage, held: usize) -> (res: Result<DenseMap<(u32, u64), u64>, String>)
    ensures
        match res {
            Ok(map) => map.wf() && map.map_view() == pairs_map(image.places_pairs()),
            Err(_) => true,
        },
{
    let mut map: DenseMap<(u32, u64), u64> = DenseMap::new();
    let mut i: usize = 0;
    while i < image.places.len()
        invariant
            0 <= i <= image.places@.len(),
            map.wf(),
            map.map_view() =~= pairs_map(image.places_pairs().subrange(0, i as int)),
        decreases image.places@.len() - i,
    {
        let (place, block) = image.places[i];
        if block as usize >= held {
            return Err("the image's place is held by a block it does not hold".to_owned());
        }
        let _ = map.insert(place, block as u64);
        proof {
            lemma_pairs_map_push(image.places_pairs(), i as int);
        }
        i = i + 1;
    }
    proof {
        assert(image.places_pairs().subrange(0, image.places@.len() as int) =~= image.places_pairs());
    }
    Ok(map)
}

/// Whether copy `i` of task list `x` comes before position `(a, n)` in the order the check
/// below visits the copies: by list, then by position in the list.
spec fn copy_visited(x: int, i: int, a: int, n: int) -> bool {
    x < a || (x == a && i < n)
}

/// Every fill copy visited before `(a, n)` has its memories in `filled`'s union for the block it
/// writes.
spec fn fills_covered(lists: Seq<Vec<Copy>>, filled: Map<BlockId, Memories>, a: int, n: int) -> bool {
    forall|x: int, i: int|
        0 <= x < lists.len() && 0 <= i < lists[x]@.len() && copy_visited(x, i, a, n)
            && (#[trigger] lists[x]@[i]).fill
        ==> filled.dom().contains(lists[x]@[i].write)
            && filled[lists[x]@[i].write].holds_spec(lists[x]@[i].memory)
}

/// Every two distinct copies visited before `(a, n)` are fill-disjoint.
spec fn fills_disjoint_before(lists: Seq<Vec<Copy>>, a: int, n: int) -> bool {
    forall|x: int, i: int, y: int, j: int|
        #![trigger lists[x]@[i], lists[y]@[j]]
        0 <= x < lists.len() && 0 <= i < lists[x]@.len()
            && 0 <= y < lists.len() && 0 <= j < lists[y]@.len()
            && copy_visited(x, i, a, n) && copy_visited(y, j, a, n)
            && (x != y || i != j)
        ==> super::copy_fill_disjoint_pair(lists[x]@[i], lists[y]@[j])
}

/// Whether no two fill copies of the image, in one task or in two, write overlapping memories of
/// one block.
///
/// One pass over the copies keeps, for each block a visited fill writes, the union of the memories
/// those fills write: a fill overlaps an earlier one exactly when its memories meet that union, so
/// the check costs one lookup per copy rather than a comparison with every other copy.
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
                    // A visited fill of the same block has its memories in `prev`, which `c`'s
                    // memories miss, so the two are disjoint in either order.
                    assert forall|y: int, j: int|
                        0 <= y < lists.len() && 0 <= j < lists[y]@.len()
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
                                    (p & m) == 0u64;
                        }
                    };
                    assert(fills_disjoint_before(lists, a as int, (i + 1) as int));
                    assert forall|x: int, k: int|
                        0 <= x < lists.len() && 0 <= k < lists[x]@.len()
                            && copy_visited(x, k, a as int, (i + 1) as int)
                            && (#[trigger] lists[x]@[k]).fill
                        implies filled.map_view().dom().contains(lists[x]@[k].write)
                            && filled.map_view()[lists[x]@[k].write].holds_spec(lists[x]@[k].memory)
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
                                        (p & vm) == vm;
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
            assert forall|x: int, k: int| 0 <= x < lists.len() && 0 <= k < lists[x]@.len()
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
            copies.dom_spec().contains(k) implies super::copy_list_fill_disjoint(copies.map_view()[k]@)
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
            implies super::copy_fill_disjoint_pair(copies.map_view()[k1]@[i1], copies.map_view()[k2]@[i2])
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

impl BufferPool {
    /// Reconstructs a pool from its [`PoolImage`]: the restored pool holds the representation
    /// invariant and its state is the image's ([`PoolImage::state`]); the counts the pool
    /// derives from its holders are counted again.
    ///
    /// # Errors
    ///
    /// Fails if the image names a block it does not hold, holds a block with no holder, a
    /// completion record does not decode, it numbers more regions or memories than a pool does, a
    /// region or a space's quota is not well formed, or the blocks' runs leave their regions or
    /// share units.
    pub fn from_image(image: PoolImage) -> (res: Result<Self, String>)
        ensures
            match res {
                Ok(pool) => pool.safe_inv() && pool.state() == image.state(),
                Err(_) => true,
            },
    {
        if image.regions.len() > 255 {
            return Err("the image numbers more regions than a pool".to_owned());
        }
        if image.memories.len() > Memories::CAPACITY {
            return Err("the image numbers more memories than a pool".to_owned());
        }
        let num_blocks = image.blocks.len();

        let mut blocks: Vec<Option<Block>> = Vec::with_capacity(num_blocks);
        let mut i: usize = 0;
        while i < num_blocks
            invariant
                num_blocks == image.blocks@.len(),
                0 <= i <= num_blocks,
                blocks@.len() == i,
                forall|b: int| 0 <= b < i ==> (#[trigger] blocks@[b]).is_some() && blocks@[b].unwrap().refs > 0,
                blocks_state(blocks@) =~= image.blocks_states().subrange(0, i as int),
            decreases num_blocks - i,
        {
            let ib = &image.blocks[i];
            let mut block = Block::new(
                ib.class,
                runs_from_image(&ib.runs),
                ib.encoding,
                validity_from_image(ib.valid),
                0,
                1,
            );
            block.paged = paged_from_image(&ib.paged);
            block.committed = ib.committed;
            proof {
                assert(block.state().runs =~= ib.state().runs);
            }
            blocks.push(Some(block));
            i = i + 1;
        }

        let mut regions: Vec<Region> = Vec::with_capacity(image.regions.len());
        let mut r: usize = 0;
        while r < image.regions.len()
            invariant
                image.regions@.len() <= 255,
                0 <= r <= image.regions@.len(),
                regions@.len() == r,
                forall|x: int| 0 <= x < r ==> (#[trigger] regions@[x]).wf(x as u8),
                regions_state(regions@) =~= image.regions_states().subrange(0, r as int),
            decreases image.regions@.len() - r,
        {
            let region = region_from_image(&image.regions[r], r)?;
            regions.push(region);
            r = r + 1;
        }
        if !blocks_fit(&blocks, &regions) {
            return Err("the image's blocks leave their regions or share units".to_owned());
        }

        let mut quota: Vec<Vec<(u64, u64)>> = Vec::with_capacity(image.quota.len());
        let mut q: usize = 0;
        while q < image.quota.len()
            invariant
                0 <= q <= image.quota@.len(),
                quota@.len() == q,
                forall|x: int| 0 <= x < q ==> ranges_wf((#[trigger] quota@[x])@),
                quota_state(quota@) =~= image.quota_states().subrange(0, q as int),
            decreases image.quota@.len() - q,
        {
            match ranges_from_image(&image.quota[q]) {
                Some(ranges) => quota.push(ranges),
                None => {
                    return Err("the image's quota of a memory space is not well formed".to_owned());
                },
            }
            q = q + 1;
        }

        let mut spaces: Vec<String> = Vec::with_capacity(image.spaces.len());
        let mut s: usize = 0;
        while s < image.spaces.len()
            invariant
                0 <= s <= image.spaces@.len(),
                spaces_state(spaces@) =~= image.spaces_states().subrange(0, s as int),
            decreases image.spaces@.len() - s,
        {
            let space = image.spaces[s].clone();
            let ghost before = spaces@;
            spaces.push(space);
            proof {
                assert(spaces@ =~= before.push(space));
                assert(image.spaces_states().subrange(0, s + 1)
                    =~= image.spaces_states().subrange(0, s as int).push(image.spaces_states()[s as int]));
            }
            s = s + 1;
        }

        let mut memories: Vec<(String, Option<u32>)> = Vec::with_capacity(image.memories.len());
        let mut m: usize = 0;
        while m < image.memories.len()
            invariant
                0 <= m <= image.memories@.len(),
                memories@.len() == m,
                memories_state(memories@) =~= image.memories_states().subrange(0, m as int),
            decreases image.memories@.len() - m,
        {
            let memory = (image.memories[m].0.clone(), image.memories[m].1);
            let ghost before = memories@;
            memories.push(memory);
            proof {
                assert(memories@ =~= before.push(memory));
                assert(image.memories_states().subrange(0, m + 1)
                    =~= image.memories_states().subrange(0, m as int).push(image.memories_states()[m as int]));
            }
            m = m + 1;
        }

        let mut segments: Vec<Segments> = Vec::with_capacity(image.segments.len());
        let mut g: usize = 0;
        while g < image.segments.len()
            invariant
                0 <= g <= image.segments@.len(),
                segments_state(segments@) =~= image.segments_states().subrange(0, g as int),
            decreases image.segments@.len() - g,
        {
            let segment = segments_from_image(&image.segments[g]);
            let ghost before = segments@;
            let ghost pushed = segment;
            segments.push(segment);
            proof {
                assert(segments@ =~= before.push(pushed));
                assert(image.segments_states().subrange(0, g + 1)
                    =~= image.segments_states().subrange(0, g as int).push(image.segments_states()[g as int]));
            }
            g = g + 1;
        }

        let classes = classes_table_from_image(&image);
        let cache = cache_from_image(&image, num_blocks)?;
        let owners = owners_from_image(&image, num_blocks)?;
        let groups = groups_from_image(&image, num_blocks)?;
        let copies = copies_table_from_image(&image, num_blocks)?;
        if !copies_fill_disjoint_check(&copies) {
            return Err("the image's fill copies overlap on a block and memory".to_owned());
        }
        let responses = responses_from_image(&image);
        let sessions = sessions_from_image(&image);
        let trial = trial_from_image(&image);
        let numbers = numbers_from_image(&image);
        let holds = holds_from_image(&image, num_blocks)?;
        let lends = lends_from_image(&image);
        let imports = imports_from_image(&image);
        let borrows = borrows_from_image(&image, num_blocks)?;
        let ledgers = ledgers_from_image(&image)?;
        let placing = placing_from_image(&image, num_blocks)?;
        let places = places_from_image(&image, num_blocks)?;

        let mut completions: Queue<(QueueId, RequestId, Completion)> = Queue::new();
        let mut c: usize = 0;
        while c < image.completions.len()
            invariant
                completions.wf(),
                0 <= c <= image.completions@.len(),
                completion_records(completions.view()) =~= image.completions_records().subrange(0, c as int),
            decreases image.completions@.len() - c,
        {
            let (request, completion) = match Completion::decode(image.completions[c].1.as_slice()) {
                Ok(decoded) => decoded,
                Err(error) => return Err(error.0),
            };
            let ghost before = completions.view();
            let ghost pushed = (image.completions[c as int].0, request, completion);
            completions.push_back((image.completions[c].0, request, completion));
            proof {
                assert(completions.view() =~= before.push(pushed));
                assert(image.completions_records().subrange(0, c + 1)
                    =~= image.completions_records().subrange(0, c as int).push(image.completions_records()[c as int]));
            }
            c = c + 1;
        }
        let mut started: Queue<(QueueId, RequestId)> = Queue::new();
        let mut t: usize = 0;
        while t < image.started.len()
            invariant
                started.wf(),
                0 <= t <= image.started@.len(),
                started.view() =~= image.started_tasks().subrange(0, t as int),
            decreases image.started@.len() - t,
        {
            started.push_back((image.started[t].0, RequestId(image.started[t].1)));
            t = t + 1;
        }
        let mut stopped: Queue<(QueueId, RequestId)> = Queue::new();
        let mut u: usize = 0;
        while u < image.stopped.len()
            invariant
                stopped.wf(),
                0 <= u <= image.stopped@.len(),
                stopped.view() =~= image.stopped_tasks().subrange(0, u as int),
            decreases image.stopped@.len() - u,
        {
            stopped.push_back((image.stopped[u].0, RequestId(image.stopped[u].1)));
            u = u + 1;
        }

        let mut pool = Self {
            blocks,
            free_blocks: Vec::new(),
            classes,
            regions,
            spaces,
            memories,
            quota,
            segments,
            cache,
            owners,
            groups,
            copies,
            responses,
            sessions,
            trial,
            numbers,
            limits: image.limits,
            now: image.now,
            completions,
            started,
            stopped,
            holds,
            lends,
            imports,
            borrows,
            ledgers,
            placing,
            places,
            next_set: image.next_set as usize,
            dual_borrowed: image.dual_borrowed,
            unpublished: Vec::new(),
            asked: FifoQueue::new(),
            spans: FifoQueue::new(),
            responses_out: FifoQueue::new(),
            traces: DenseMap::new(),
            ghost_held: Ghost(super::held_empty()),
            ghost_priv: Ghost(super::held_empty()),
            ghost_commit: Ghost(super::held_empty()),
            ghost_closing: Ghost(None),
        };
        proof {
            assert(image.blocks_states().subrange(0, num_blocks as int) =~= image.blocks_states());
            assert(image.regions_states().subrange(0, image.regions@.len() as int) =~= image.regions_states());
            assert(image.quota_states().subrange(0, image.quota@.len() as int) =~= image.quota_states());
            assert(image.spaces_states().subrange(0, image.spaces@.len() as int) =~= image.spaces_states());
            assert(image.memories_states().subrange(0, image.memories@.len() as int) =~= image.memories_states());
            assert(image.segments_states().subrange(0, image.segments@.len() as int) =~= image.segments_states());
            assert(image.completions_records().subrange(0, image.completions@.len() as int) =~= image.completions_records());
            assert(image.started_tasks().subrange(0, image.started@.len() as int) =~= image.started_tasks());
            assert(image.stopped_tasks().subrange(0, image.stopped@.len() as int) =~= image.stopped_tasks());
            assert(pool.state() == image.state());
            assert(pool.struct_inv());
            assert(super::ghost_held_empty_map(pool.ghost_held@));
            assert(super::ghost_held_empty_map(pool.ghost_priv@));
            assert(super::ghost_held_empty_map(pool.ghost_commit@));
        }
        let ghost restored = pool;
        pool.recount()?;
        pool.verify_regions_covered()?;
        pool.validate_roles()?;
        proof {
            lemma_same_state(pool, restored);
        }
        Ok(pool)
    }
}

} // verus!

impl From<BTreeMap<u32, ImageHeld>> for ImageTable {
    fn from(map: BTreeMap<u32, ImageHeld>) -> Self {
        Self(map.into_iter().collect())
    }
}

impl From<ImageTable> for BTreeMap<u32, ImageHeld> {
    fn from(table: ImageTable) -> Self {
        table.0.into_iter().collect()
    }
}

impl From<BTreeMap<u64, u64>> for ImageRanges {
    fn from(map: BTreeMap<u64, u64>) -> Self {
        Self(map.into_iter().collect())
    }
}

impl From<ImageRanges> for BTreeMap<u64, u64> {
    fn from(ranges: ImageRanges) -> Self {
        ranges.0.into_iter().collect()
    }
}

fn to_image_key(k: Key) -> ImageKey {
    ImageKey(k.0)
}

fn to_image_medium(m: Medium) -> ImageMedium {
    match m {
        Medium::Device => ImageMedium::Device,
        Medium::Host => ImageMedium::Host,
        Medium::Remote => ImageMedium::Remote,
    }
}

fn to_image_stamps(stamps: &[(GroupId, u64)]) -> Vec<(ImageGroupId, u64)> {
    stamps
        .iter()
        .map(|&(g, s)| (ImageGroupId(g.0), s))
        .collect()
}

fn to_image_validity(v: Validity) -> ImageValidity {
    match v {
        Validity::Everywhere => ImageValidity::Everywhere,
        Validity::In(m) => ImageValidity::In(ImageMemories(m.0)),
    }
}

fn to_image_target(t: Target) -> ImageTarget {
    match t {
        Target::Owner {
            owner,
            class,
            at,
            key,
        } => ImageTarget::Owner {
            owner: owner.0,
            class,
            at,
            key: key.map(to_image_key),
        },
        Target::Entry { key, remote } => ImageTarget::Entry {
            key: to_image_key(key),
            remote,
        },
        Target::Slot { owner } => ImageTarget::Slot { owner: owner.0 },
        Target::Import { owner, class, at } => ImageTarget::Import {
            owner: owner.0,
            class,
            at,
        },
        Target::Memory {
            owner,
            class,
            at,
            group,
            from,
        } => ImageTarget::Memory {
            owner: owner.0,
            class,
            at,
            group: ImageGroupId(group.0),
            from,
        },
    }
}

fn to_image_deadline(d: Deadline) -> ImageDeadline {
    match d {
        Deadline::At(t) => ImageDeadline::At(t),
        Deadline::Passed => ImageDeadline::Passed,
    }
}

fn to_image_region(r: &Region) -> ImageRegion {
    ImageRegion {
        id: r.id,
        name: r.name.clone(),
        tier: to_image_medium(r.tier),
        space: r.space,
        unit_bytes: r.unit_bytes,
        part_bytes: r.part_bytes,
        memory: r.memory(),
        closed: r.is_closed(),
        free: r
            .free_slice()
            .iter()
            .map(|run| ImageRun {
                region: run.region(),
                first: run.first(),
                count: run.count(),
            })
            .collect(),
        outside: r
            .outside_slice()
            .iter()
            .map(|run| ImageRun {
                region: run.region(),
                first: run.first(),
                count: run.count(),
            })
            .collect(),
        units: r.units(),
        span: r.span(),
        returned: r.returned_slice().to_vec(),
    }
}

impl BufferPool {
    /// Captures the pool's whole state as a portable [`PoolImage`].
    ///
    /// # Errors
    ///
    /// Fails if the pool holds more blocks than `u32::MAX` or references an absent arena slot.
    pub fn to_image(&self) -> Result<PoolImage, String> {
        let held = self.blocks_scan();
        if held.len() > u32::MAX as usize {
            return Err("the pool holds too many blocks for an image".to_owned());
        }
        let mut index: HashMap<BlockId, u32> = HashMap::with_capacity(held.len());
        let mut blocks: Vec<ImageBlock> = Vec::with_capacity(held.len());
        for (number, &(bid, _, _)) in held.iter().enumerate() {
            let block = self
                .blocks
                .get(bid)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| "scanned block missing from arena".to_owned())?;
            index.insert(bid, number as u32);
            blocks.push(ImageBlock {
                class: block.class,
                runs: block
                    .runs
                    .iter()
                    .map(|r| ImageRun {
                        region: r.region(),
                        first: r.first(),
                        count: r.count(),
                    })
                    .collect(),
                paged: block.paged.as_ref().map(|paged| ImagePageTable {
                    ledger: paged.ledger,
                    arena: paged.arena,
                    set: paged.set as u64,
                    pages: paged.pages.clone(),
                }),
                encoding: block.encoding,
                valid: to_image_validity(block.valid),
                committed: block.committed,
            });
        }
        let name = |bid: BlockId| -> Result<u32, String> {
            index
                .get(&bid)
                .copied()
                .ok_or_else(|| "a holder holds a block the pool does not list".to_owned())
        };

        let mut cache = Vec::with_capacity(self.cache.len());
        for (key, entry) in self.cache.iter() {
            let mut device = Vec::with_capacity(entry.device.len());
            for &(bid, maker) in &entry.device {
                device.push((name(bid)?, maker));
            }
            let host = match entry.host {
                Some((bid, maker, enc)) => Some((name(bid)?, maker, enc)),
                None => None,
            };
            cache.push((
                to_image_key(*key),
                ImageEntry {
                    class: entry.class,
                    device,
                    host,
                    tokens: entry.tokens,
                    remote: entry.remote,
                },
            ));
        }
        cache.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0));

        let mut owners = Vec::with_capacity(self.owners.len());
        for ((client, owner), found) in self.owners.iter() {
            let mut tables = Vec::with_capacity(found.tables.len());
            for table in &found.tables {
                let mut mapped = BTreeMap::new();
                for &(pos, held) in table {
                    let s_held = match held {
                        Held::Private(bid) => ImageHeld::Private(name(bid)?),
                        Held::Shared(bid) => ImageHeld::Shared(name(bid)?),
                    };
                    mapped.insert(pos, s_held);
                }
                tables.push(ImageTable::from(mapped));
            }
            owners.push((
                *client,
                owner.0,
                ImageOwner {
                    group: ImageGroupId(found.group.0),
                    slot: name(found.slot)?,
                    tables,
                    moving: found.moving,
                },
            ));
        }

        let mut groups = Vec::with_capacity(self.groups.len());
        for ((client, group), found) in self.groups.iter() {
            let mut deferred = Vec::with_capacity(found.deferred.len());
            for (stamp, work) in &found.deferred {
                let sw = match work {
                    Deferred::Release { blocks } => {
                        let mut mapped = Vec::with_capacity(blocks.len());
                        for &bid in blocks {
                            mapped.push(name(bid)?);
                        }
                        ImageDeferred::Release { blocks: mapped }
                    }
                    Deferred::Commit {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        key,
                        tokens,
                        rest,
                    } => ImageDeferred::Commit {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        class: *class,
                        at: *at,
                        block: name(*block)?,
                        key: to_image_key(*key),
                        tokens: *tokens,
                        rest: to_image_stamps(rest),
                    },
                    Deferred::Lend {
                        queue,
                        request,
                        owner,
                        lease,
                        rest,
                    } => ImageDeferred::Lend {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        lease: *lease,
                        rest: to_image_stamps(rest),
                    },
                    Deferred::Finish {
                        queue,
                        request,
                        copy,
                        ok,
                        rest,
                    } => ImageDeferred::Finish {
                        queue: *queue,
                        request: request.0,
                        copy: copy.0,
                        ok: *ok,
                        rest: to_image_stamps(rest),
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
                    } => ImageDeferred::Replicate {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        class: *class,
                        at: *at,
                        block: name(*block)?,
                        from: *from,
                        to: ImageGroupId(to.0),
                        rest: to_image_stamps(rest),
                    },
                };
                deferred.push((*stamp, sw));
            }
            groups.push((
                *client,
                ImageGroupId(group.0),
                ImageGroup {
                    memory: found.memory,
                    slots: found.slots,
                    regions: found.regions.clone(),
                    receives: found.receives.clone(),
                    parts: found.parts.iter().map(|m| ImageMemories(m.0)).collect(),
                    completed: found.completed,
                    deferred,
                },
            ));
        }

        let mut copies = Vec::with_capacity(self.copies.len());
        for ((queue, request), found) in self.copies.iter() {
            let mut mapped = Vec::with_capacity(found.len());
            for cp in found {
                let mut reads = Vec::with_capacity(cp.reads.len());
                for &bid in &cp.reads {
                    reads.push(name(bid)?);
                }
                mapped.push(ImageCopy {
                    memory: ImageMemories(cp.memory.0),
                    reads,
                    write: name(cp.write)?,
                    to: to_image_target(cp.to),
                    fill: cp.fill,
                    deadline: cp.deadline.map(to_image_deadline),
                });
            }
            copies.push((*queue, request.0, mapped));
        }

        let mut holds = Vec::with_capacity(self.holds.len());
        for (holder, blks) in self.holds.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(name(bid)?);
            }
            holds.push((*holder, mapped));
        }

        let mut borrows = Vec::with_capacity(self.borrows.len());
        for ((peer, client, owner), blks) in self.borrows.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(name(bid)?);
            }
            borrows.push((*peer, *client, owner.0, mapped));
        }

        // The allocators' questions and moves are tokens the backend takes as they leave: an image
        // is made once it took them, and states the questions and moves open in the ledgers.
        if self.asked.iter().next().is_some() {
            return Err("outputs for the backend wait to be taken".to_owned());
        }
        let mut ledgers = Vec::with_capacity(self.ledgers.len());
        for (_, ledger) in self.ledgers.iter() {
            ledgers.push(
                ledger
                    .stated()
                    .ok_or_else(|| "a ledger's outputs wait to be taken".to_owned())?,
            );
        }
        let mut placing = Vec::with_capacity(self.placing.len());
        for (set, waiting) in self.placing.iter() {
            let mut blocks = Vec::with_capacity(waiting.blocks.len());
            for &(bid, class, position, count) in &waiting.blocks {
                blocks.push((name(bid)?, class, position, count));
            }
            let then = match &waiting.then {
                Continuation::Grow { through } => ImageContinuation::Grow { through: *through },
                Continuation::Copy { completion } => {
                    let mut record = Vec::new();
                    completion.encode(RequestId(0), &mut record);
                    ImageContinuation::Copy { completion: record }
                }
                Continuation::Task => ImageContinuation::Task,
            };
            placing.push((
                *set,
                ImagePlacing {
                    queue: waiting.queue,
                    request: waiting.request.0,
                    owner: waiting.owner.0,
                    blocks,
                    then,
                },
            ));
        }
        placing.sort_unstable_by_key(|(set, _)| *set);
        let mut places = Vec::with_capacity(self.places.len());
        for (place, bid) in self.places.iter() {
            places.push((*place, name(*bid as BlockId)?));
        }
        places.sort_unstable_by_key(|(place, _)| *place);

        let completions: Vec<(QueueId, Vec<u8>)> = self
            .completions
            .active_slice()
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|(queue, request, completion)| {
                let mut record = Vec::new();
                completion.encode(*request, &mut record);
                (*queue, record)
            })
            .collect();

        let mut lends: Vec<(ClientId, u64, u64, u16)> = self
            .lends
            .iter()
            .map(|((c, o), (d, q))| (*c, o.0, *d, *q))
            .collect();
        lends.sort_unstable_by_key(|&(c, o, ..)| (c, o));

        Ok(PoolImage {
            classes: self
                .classes
                .iter()
                .map(|(client, (classes, traj))| {
                    (
                        *client,
                        classes
                            .iter()
                            .map(|c| ImageClass {
                                units: c.units,
                                host: c.host,
                                tensors: c.tensors,
                                encoding: c.encoding,
                                context: c.context,
                                pages: c.pages.clone(),
                            })
                            .collect(),
                        *traj,
                    )
                })
                .collect(),
            regions: self.regions.iter().map(to_image_region).collect(),
            spaces: self.spaces.clone(),
            memories: self.memories.clone(),
            quota: self
                .quota
                .iter()
                .map(|ranges| ImageRanges::from(ranges.iter().copied().collect::<BTreeMap<_, _>>()))
                .collect(),
            segments: self
                .segments
                .iter()
                .map(|segs| {
                    segs.iter()
                        .map(|&(seg, first, units)| {
                            (
                                ImageSegment {
                                    epoch: seg.epoch,
                                    ordinal: seg.ordinal,
                                },
                                first,
                                units,
                            )
                        })
                        .collect()
                })
                .collect(),
            blocks,
            cache,
            owners,
            groups,
            copies,
            responses: self
                .responses
                .iter()
                .map(|((q, r), ks)| (*q, r.0, ks.iter().copied().map(to_image_key).collect()))
                .collect(),
            sessions: self.sessions.iter().map(|(&c, &e)| (c, e)).collect(),
            trial: self.trial.iter().map(|(&e, &t)| (e, t)).collect(),
            numbers: self.numbers.iter().map(|(&q, &n)| (q, n)).collect(),
            limits: self.limits,
            now: self.now,
            completions,
            started: self
                .started
                .active_slice()
                .iter()
                .filter_map(|slot| slot.as_ref())
                .map(|&(q, id)| (q, id.0))
                .collect(),
            stopped: self
                .stopped
                .active_slice()
                .iter()
                .filter_map(|slot| slot.as_ref())
                .map(|&(q, id)| (q, id.0))
                .collect(),
            holds,
            lends,
            imports: self
                .imports
                .iter()
                .map(|((q, r), imp)| {
                    (
                        *q,
                        r.0,
                        ImageImport {
                            owner: imp.owner.0,
                            lender: ImageLender {
                                endpoint: imp.lender.endpoint.clone(),
                                session: imp.lender.session,
                                owner: imp.lender.owner.0,
                            },
                            push: imp.push,
                            transport: ImageTransportCode(imp.transport.0),
                            live: imp.live,
                        },
                    )
                })
                .collect(),
            borrows,
            ledgers,
            placing,
            places,
            next_set: self.next_set as u64,
            dual_borrowed: self.dual_borrowed.clone(),
        })
    }

    /// Reconstructs a pool from its [`PoolImage`] for a backend that goes on from the one that
    /// made it ([`Self::from_image`]), with the tokens of every question its ledgers have open
    /// and every move they have in flight ([`Arenas::outstanding`]): the backend holds them in
    /// place of those its predecessor held, whose completions were written before the image was
    /// made, and states them to no queue pair again.
    ///
    /// # Errors
    ///
    /// Fails as [`Self::from_image`] does.
    pub fn resume(image: PoolImage) -> Result<(Self, Vec<Output>), String> {
        let pool = Self::from_image(image)?;
        let outstanding = pool.outstanding();
        Ok((pool, outstanding))
    }
}
