//! The buffer pool: the blocks of one deployment on one host, with their
//! holders.
//!
//! The buffer pool is the data plane for every memory a request holds. It
//! holds tables and performs what the schedulers ask on their queue pairs
//! ([`crate::storage`]); it makes no choice a policy could make
//! differently. It is one value changed through `&mut self` on one thread,
//! so a handler is one atomic step, and what is not atomic is three steps:
//! taken, due, finished ([`Deferred`], [`Copy`]).
//!
//! Every live block lives in a Verus-verified arena (`blocks: Vec<Option<Block>>`,
//! addressed by `BlockId = usize` with explicit reference count `refs: u32`).
//! [`BufferPool::reclaim`] is the only code that returns runs to a region: it
//! requires the last reference (`refs == 1`).
//!
//! The rules R1 to R11 of the design are guards of this module; each is
//! marked where it stands. The design model is `tools/verification/buffer-pool`,
//! mirrored 1-to-1 in [`spec`].

mod copies;
mod holds;
pub mod image;
mod lends;
mod machine;
#[cfg(any(test, feature = "verification"))]
pub mod model;
mod region;
mod sessions;
pub mod spec;
mod state;
mod tasks;
mod util;

pub use machine::{Input, Output, SpanEvent};

use std::time::Duration;
use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::key::Key;
use crate::storage::{
    Cause, Completion, GroupId, Groups, Medium, OwnerId, Request, RequestId, Segments, Stamps,
};

pub use image::FORMATS;
pub use lends::{ImportWork, LentBlocks, NamedRun};
/// A kind of block, as a session states it in its layout; the pool keeps
/// its host region by the pool's number of that region.
pub use crate::storage::Class;

use region::{Region, Run};
use util::{
    Queue, clone_stamps, clone_vec_u8, clone_vec_usize, contains_usize, group_bit,
    insert_sorted_unique_key, key_cmp, key_eq, lookup_place_sorted, sat_add_u32, sat_add_u64,
    sort_dedup_keys, sort_listing_entries,
};
#[cfg(verus_keep_ghost)]
use util::{key_lt_spec, lemma_key_cmp_total_order, ranges_wf};

verus! {

/// A session: an engine epoch's.
pub type ClientId = u32;

/// A queue pair: its session and its scheduler's index in the session.
pub type QueueId = (ClientId, u16);

/// Arena index of a live [`Block`] inside [`BufferPool::blocks`].
pub(crate) type BlockId = usize;

/// The encoding a host copy is written in: the digests of the tensors and of
/// the layout of the class that wrote it (`Class::tensors`,
/// `Class::encoding`).
pub type Encoding = ([u8; 32], [u8; 32]);

/// What a handler responds: a completion now, none until deferred work or a
/// task produces it, or the cause of a refusal (R1).
pub(crate) type Taken = Result<Option<Completion>, Cause>;

/// A set of the memories a deployment's sessions state (device memories, the memories of the
/// main processes that hold product buffers, and host parts), each by its number in
/// [`BufferPool::memories`]: what a copy writes, the host parts a group copies with, and where
/// a block's content is valid ([`Validity`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memories(pub(crate) u64);

impl Memories {
    /// The most memories a set holds.
    pub(crate) const CAPACITY: usize = 64;

    /// No memory.
    pub(crate) const NONE: Self = Self(0);

    /// Every memory a set can hold.
    pub(crate) const ALL: Self = Self(u64::MAX);

    /// The memory numbered `memory`, below [`Self::CAPACITY`].
    pub const fn one(memory: u8) -> Self {
        if memory < 64 {
            Self(1u64 << (memory as u64))
        } else {
            Self(0)
        }
    }

    /// No memory.
    pub const fn none() -> Self {
        Self::NONE
    }

    /// Union of two memory sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) fn is_empty(self) -> (res: bool)
        ensures
            res <==> self.0 == 0,
    {
        self.0 == 0
    }

    /// The number of memories in the set.
    pub(crate) fn count(self) -> (res: u32)
        ensures
            res <= 64,
    {
        let mut c: u32 = 0;
        let mut m: u8 = 0;
        while m < 64
            invariant
                0 <= m <= 64,
                c <= m as u32,
            decreases 64 - m,
        {
            if (self.0 & (1u64 << (m as u64))) != 0 {
                c = c + 1;
            }
            m = m + 1;
        }
        c
    }

    /// Whether the two sets share a memory.
    pub(crate) fn meets(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Whether every memory of `other` is in this set.
    pub(crate) fn holds(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The memories of this set that `other` lacks.
    pub(crate) fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Intersection of two memory sets.
    pub(crate) fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The memories in the set, by ascending number.
    pub(crate) fn to_vec(self) -> (res: Vec<u8>)
        ensures
            forall|i: int| 0 <= i < res@.len() ==> res@[i] < 64,
    {
        let mut out: Vec<u8> = Vec::new();
        let mut m: u8 = 0;
        while m < 64
            invariant
                0 <= m <= 64,
                forall|i: int| 0 <= i < out@.len() ==> out@[i] < 64,
            decreases 64 - m,
        {
            if (self.0 & (1u64 << (m as u64))) != 0 {
                out.push(m);
            }
            m = m + 1;
        }
        out
    }

    /// Each memory of the set as a singleton set, by ascending number.
    pub(crate) fn each_vec(self) -> Vec<Self> {
        let mut out: Vec<Self> = Vec::new();
        let mut m: u8 = 0;
        while m < 64
            invariant
                0 <= m <= 64,
            decreases 64 - m,
        {
            if (self.0 & (1u64 << (m as u64))) != 0 {
                out.push(Self::one(m));
            }
            m = m + 1;
        }
        out
    }
}

/// Where a block's content is valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Validity {
    /// In every memory that maps its region: a slot row, which lies in memory of the ranks' own
    /// processes.
    Everywhere,
    /// In these memories: a device block in device memories and the memories of main
    /// processes, a host block in host parts.
    In(Memories),
}

impl Validity {
    /// Valid in no memory: a block before the copy or the batch that writes it.
    pub(crate) const NOWHERE: Self = Self::In(Memories::NONE);

    /// Whether the content is valid in a memory of `memories`.
    pub(crate) fn meets(self, memories: Memories) -> bool {
        match self {
            Self::Everywhere => !memories.is_empty(),
            Self::In(valid) => valid.meets(memories),
        }
    }

    /// Whether the content is valid in every memory of `memories`.
    pub(crate) fn holds(self, memories: Memories) -> bool {
        match self {
            Self::Everywhere => true,
            Self::In(valid) => valid.holds(memories),
        }
    }

    /// The memories of `memories` the content is not valid in.
    pub(crate) fn lacking(self, memories: Memories) -> Memories {
        match self {
            Self::Everywhere => Memories::NONE,
            Self::In(valid) => memories.without(valid),
        }
    }

    /// The validity within `memories`: where the content is valid among them.
    pub(crate) fn within(self, memories: Memories) -> Self {
        match self {
            Self::Everywhere => Self::In(memories),
            Self::In(valid) => Self::In(valid.intersect(memories)),
        }
    }

    /// The validity once the content is also valid in `memories`.
    pub(crate) fn and(self, memories: Memories) -> Self {
        match self {
            Self::Everywhere => Self::Everywhere,
            Self::In(valid) => Self::In(valid.union(memories)),
        }
    }

    /// The memories it is valid in, `None` for a slot row's, valid wherever its region is mapped.
    pub(crate) fn memories(self) -> Option<Memories> {
        match self {
            Self::Everywhere => None,
            Self::In(valid) => Some(valid),
        }
    }
}

/// The capacity word of their regions a block's units count in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Capacity {
    /// Private, held as a shared block by more than its entry, or free.
    Nothing,
    /// Shared under the key and held by nothing but its entry:
    /// `evictable`, and `available` to the queue pairs whose order names
    /// the key.
    Evictable(Key),
    /// Retired: `retiring`.
    Retired,
}

/// Equality check for [`Capacity`].
pub(crate) fn capacity_eq(a: Capacity, b: Capacity) -> bool {
    match (a, b) {
        (Capacity::Nothing, Capacity::Nothing) => true,
        (Capacity::Retired, Capacity::Retired) => true,
        (Capacity::Evictable(ka), Capacity::Evictable(kb)) => key_eq(&ka, &kb),
        _ => false,
    }
}

/// A block's memory: one run for a KV block, an encoder output or a
/// trajectory; one run per backing rank of a product, and one more in each
/// memory a `Replicate` brought it to.
pub struct Block {
    /// The session class it is a block of; `None` for a slot row.
    pub(crate) class: Option<u8>,
    /// The runs, the first the one it was allocated with: a cached block is
    /// found in its entry by the region of its first run.
    pub(crate) runs: Vec<Run>,
    /// The memories that hold the block's content, a bit each.
    pub(crate) valid: Validity,
    /// The key it is cached under, while an entry of the cache holds it.
    pub(crate) cached: Option<Key>,
    /// The references that make it private (§8).
    pub(crate) owned: u32,
    /// What its units are counted as now.
    pub(crate) counted: Capacity,
    /// Total active holder references to this arena block (`>= 1` while live).
    pub(crate) refs: u32,
}

impl Block {
    /// Structural well-formedness of a live block against the pool's regions.
    pub(crate) open spec fn wf(&self, regions: Seq<Region>) -> bool {
        &&& self.refs > 0
        &&& forall|k: int| 0 <= k < self.runs@.len() ==> {
            let run = #[trigger] self.runs@[k];
            &&& (run.region as int) < regions.len()
            &&& run.wf(
                run.region,
                regions[run.region as int].span_spec().0,
                regions[run.region as int].span_spec().1,
            )
            &&& regions[run.region as int].free_set().disjoint(run.unit_set())
            &&& regions[run.region as int].outside_set().disjoint(run.unit_set())
        }
        &&& forall|i: int, j: int|
            #![trigger self.runs@[i], self.runs@[j]]
            0 <= i < j < self.runs@.len() && self.runs@[i].region == self.runs@[j].region ==>
                self.runs@[i].unit_set().disjoint(self.runs@[j].unit_set())
    }

    pub(crate) fn new(
        class: Option<u8>,
        runs: Vec<Run>,
        valid: Validity,
        owned: u32,
        refs: u32,
    ) -> (res: Self)
        ensures
            res.class == class,
            res.runs@ == runs@,
            res.valid == valid,
            res.cached.is_none(),
            res.owned == owned,
            res.counted == Capacity::Nothing,
            res.refs == refs,
    {
        Self {
            class,
            runs,
            valid,
            cached: None,
            owned,
            counted: Capacity::Nothing,
            refs,
        }
    }

    pub(crate) fn region(&self) -> u8 {
        if self.runs.len() > 0 {
            self.runs[0].region()
        } else {
            0
        }
    }

    pub(crate) fn units(&self) -> u32 {
        let mut total: u32 = 0;
        let mut i: usize = 0;
        while i < self.runs.len()
            invariant
                0 <= i <= self.runs@.len(),
            decreases self.runs@.len() - i,
        {
            total = sat_add_u32(total, self.runs[i].count());
            i = i + 1;
        }
        total
    }

    pub(crate) fn stated(&self) -> Vec<crate::storage::Run> {
        let mut out: Vec<crate::storage::Run> = Vec::with_capacity(self.runs.len());
        let mut i: usize = 0;
        while i < self.runs.len()
            invariant
                0 <= i <= self.runs@.len(),
            decreases self.runs@.len() - i,
        {
            out.push(self.runs[i].stated());
            i = i + 1;
        }
        out
    }

    pub(crate) fn regions(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::with_capacity(self.runs.len());
        let mut i: usize = 0;
        while i < self.runs.len()
            invariant
                0 <= i <= self.runs@.len(),
            decreases self.runs@.len() - i,
        {
            out.push(self.runs[i].region());
            i = i + 1;
        }
        out
    }
}

/// One entry of an owner's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    Private(BlockId),
    Shared(BlockId),
}

impl Held {
    pub(crate) fn block_id(&self) -> BlockId {
        match *self {
            Self::Private(id) | Self::Shared(id) => id,
        }
    }

    pub(crate) fn is_private(&self) -> bool {
        matches!(*self, Self::Private(_))
    }
}

/// Looks up `pos` in a position-sorted owner table `Vec<(u32, Held)>`.
pub(crate) fn table_get(table: &[(u32, Held)], pos: u32) -> Option<Held> {
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= table@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 == pos {
            return Some(table[mid].1);
        } else if table[mid].0 < pos {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// Inserts `(pos, val)` into a position-sorted owner table, returning any previous entry at `pos`.
pub(crate) fn table_insert(table: &mut Vec<(u32, Held)>, pos: u32, val: Held) -> Option<Held> {
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= table@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 < pos {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < table.len() && table[lo].0 == pos {
        let prev = table[lo].1;
        table.set(lo, (pos, val));
        Some(prev)
    } else {
        table.insert(lo, (pos, val));
        None
    }
}

/// Removes `pos` from a position-sorted owner table, returning its previous entry if present.
pub(crate) fn table_remove(table: &mut Vec<(u32, Held)>, pos: u32) -> Option<Held> {
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= table@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 < pos {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < table.len() && table[lo].0 == pos {
        Some(table.remove(lo).1)
    } else {
        None
    }
}

/// Whether any position in `[at, end)` is present in `table`.
pub(crate) fn table_has_in_range(table: &[(u32, Held)], at: u32, end: u32) -> bool {
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
        decreases table@.len() - i,
    {
        let p = table[i].0;
        if p >= at && p < end {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Number of entries in `table` whose position lies in `[at, end)`.
pub(crate) fn table_count_in_range(table: &[(u32, Held)], at: u32, end: u32) -> u32 {
    let mut count: u32 = 0;
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
        decreases table@.len() - i,
    {
        let p = table[i].0;
        if p >= at && p < end {
            count = sat_add_u32(count, 1);
        }
        i = i + 1;
    }
    count
}

/// A request's attachment to one worker group.
pub(crate) struct Owner {
    pub(crate) group: GroupId,
    pub(crate) slot: BlockId,
    /// Per class, sorted by ascending position.
    pub(crate) tables: Vec<Vec<(u32, Held)>>,
    /// Whether its lend or its import waits or runs: it then takes only a detach.
    pub(crate) moving: bool,
}

/// A key's content, per tier.
pub(crate) struct Entry {
    pub(crate) class: u8,
    /// One per region that holds a device copy: the block and the epoch on trial that made it.
    pub(crate) device: Vec<(BlockId, Option<u64>)>,
    /// The host copy, with the epoch on trial that made it and the encoding it is written in.
    pub(crate) host: Option<(BlockId, Option<u64>, Encoding)>,
    /// 64, or fewer for a request's last block.
    pub(crate) tokens: u16,
    /// The remote store acknowledged a copy.
    pub(crate) remote: bool,
}

/// Work that waits until a worker group's `completed` reaches a stamp. The
/// stamps of the other groups it still waits for are `rest`.
pub(crate) enum Deferred {
    Release {
        blocks: Vec<BlockId>,
    },
    Commit {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        key: Key,
        tokens: u16,
        rest: Stamps,
    },
    /// A lend waits for the stamps of the batches that may still write the owner's blocks.
    Lend {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        lease: u64,
        rest: Stamps,
    },
    Finish {
        queue: QueueId,
        request: RequestId,
        copy: RequestId,
        ok: bool,
        rest: Stamps,
    },
    /// A crossing waits for the stamps of the batches that may still write
    /// its block, holding the block, and then while something else fills a
    /// memory it is to fill (at stamp 0 of the reading group).
    Replicate {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        from: u8,
        to: GroupId,
        rest: Stamps,
    },
}

/// One worker group of one engine epoch.
pub struct Group {
    /// The device memory its ranks address, as the number of its bit in a
    /// block's validity.
    pub(crate) memory: u8,
    /// The region of its slot rows.
    pub(crate) slots: u8,
    /// Per class, the device regions its owners' blocks are taken from.
    pub(crate) regions: Vec<Vec<u8>>,
    /// Per class, the regions a `Replicate` into its memories takes runs in.
    pub(crate) receives: Vec<Vec<u8>>,
    /// Per class, the host parts its ranks copy with.
    pub(crate) parts: Vec<Memories>,
    /// The last batch whose end its workers have seen, as last read.
    pub(crate) completed: u64,
    /// What waits on it, in non-decreasing order of stamp.
    pub(crate) deferred: Vec<(u64, Deferred)>,
}

impl Group {
    /// A group whose ranks address the memory of bit `memory`, with the
    /// region of its slot rows and per class its device regions, no
    /// receiving region, no host part, and nothing waiting on it.
    pub fn new(memory: u8, slots: u8, regions: Vec<Vec<u8>>) -> Self {
        Self {
            memory,
            slots,
            regions,
            receives: Vec::new(),
            parts: Vec::new(),
            completed: 0,
            deferred: Vec::new(),
        }
    }

    /// Sets the receiving regions for each class.
    pub fn with_receives(mut self, receives: Vec<Vec<u8>>) -> Self {
        self.receives = receives;
        self
    }

    /// Sets the host parts for each class.
    pub fn with_parts(mut self, parts: Vec<Memories>) -> Self {
        self.parts = parts;
        self
    }
}

/// Where the result of a copy goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// An entry of an owner's table: a private clone, or with a key a block
    /// that is cached and pinned for the owner.
    Owner {
        owner: OwnerId,
        class: u8,
        at: u32,
        key: Option<Key>,
    },
    /// A cache entry's copy on the host, or in the remote store.
    Entry { key: Key, remote: bool },
    /// The owner's slot, restored from a stored trajectory.
    Slot { owner: OwnerId },
    /// A private block of an owner, at its position, that an import writes from a lend.
    Import {
        owner: OwnerId,
        class: u8,
        at: u32,
    },
    /// A crossing: the block at an owner's position, read from its run in
    /// region `from`, in one memory the group reads the class in.
    Memory {
        owner: OwnerId,
        class: u8,
        at: u32,
        group: GroupId,
        from: u8,
    },
}

/// A copy in flight, run by a worker, the Transfer Server or the
/// connector. It holds what it reads and what it writes until it has ended.
pub(crate) struct Copy {
    pub(crate) memory: Memories,
    pub(crate) reads: Vec<BlockId>,
    pub(crate) write: BlockId,
    pub(crate) to: Target,
    pub(crate) fill: bool,
    pub(crate) deadline: Option<Deadline>,
}

/// When a task's copies stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Deadline {
    /// At this time, in nanoseconds of the host's monotonic clock.
    At(u64),
    /// The task passed its deadline and was told to stop: it has no further one.
    Passed,
}

impl Deadline {
    /// The time of a deadline not yet passed.
    pub(crate) fn at(self) -> Option<u64> {
        match self {
            Self::At(time) => Some(time),
            Self::Passed => None,
        }
    }
}

/// Strict key ordering invariant of [`BufferPool::cache`].
pub(crate) open spec fn cache_strictly_sorted(cache: Seq<(Key, Entry)>) -> bool {
    forall|i: int, j: int|
        #![trigger cache[i], cache[j]]
        0 <= i < j < cache.len() ==> key_lt_spec(cache[i].0, cache[j].0)
}

/// Pairwise disjointness of runs across distinct live blocks in the arena (P3).
pub(crate) open spec fn blocks_disjoint(blocks: Seq<Option<Block>>) -> bool {
    forall|b1: int, b2: int, k1: int, k2: int|
        #![trigger blocks[b1].unwrap().runs@[k1], blocks[b2].unwrap().runs@[k2]]
        0 <= b1 < blocks.len()
            && 0 <= b2 < blocks.len()
            && b1 != b2
            && blocks[b1].is_some()
            && blocks[b2].is_some()
            && 0 <= k1 < blocks[b1].unwrap().runs@.len()
            && 0 <= k2 < blocks[b2].unwrap().runs@.len()
            && blocks[b1].unwrap().runs@[k1].region == blocks[b2].unwrap().runs@[k2].region
        ==> blocks[b1].unwrap().runs@[k1].unit_set().disjoint(
            blocks[b2].unwrap().runs@[k2].unit_set(),
        )
}

/// Termination weight of one deferred work item.
pub(crate) open spec fn deferred_work_weight(work: Deferred) -> nat {
    match work {
        Deferred::Release { .. } => 1,
        Deferred::Commit { rest, .. } => 1 + rest@.len(),
        Deferred::Lend { rest, .. } => 1 + rest@.len(),
        Deferred::Finish { rest, .. } => 1 + rest@.len(),
        Deferred::Replicate { rest, .. } => 1 + rest@.len(),
    }
}

/// Termination weight of one group's deferred queue.
pub(crate) open spec fn deferred_list_weight(list: Seq<(u64, Deferred)>) -> nat
    decreases list.len(),
{
    if list.len() == 0 {
        0
    } else {
        deferred_list_weight(list.drop_last()) + deferred_work_weight(list.last().1)
    }
}

/// Termination weight of a list of due `(client, work)` items.
pub(crate) open spec fn due_list_weight(due: Seq<(ClientId, Deferred)>) -> nat
    decreases due.len(),
{
    if due.len() == 0 {
        0
    } else {
        due_list_weight(due.drop_last()) + deferred_work_weight(due.last().1)
    }
}

/// Total deferred weight across all groups in `groups`.
pub(crate) open spec fn groups_deferred_weight(groups: Seq<((ClientId, GroupId), Group)>) -> nat
    decreases groups.len(),
{
    if groups.len() == 0 {
        0
    } else {
        groups_deferred_weight(groups.drop_last()) + deferred_list_weight(groups.last().1.deferred@)
    }
}

proof fn lemma_deferred_list_weight_insert(
    s: Seq<(u64, Deferred)>,
    at: int,
    item: (u64, Deferred),
)
    requires
        0 <= at <= s.len(),
    ensures
        deferred_list_weight(s.insert(at, item))
            == deferred_list_weight(s) + deferred_work_weight(item.1),
    decreases s.len(),
{
    let ins = s.insert(at, item);
    if at == s.len() {
        assert(ins.drop_last() =~= s);
        assert(ins.last() == item);
    } else {
        assert(ins.last() == s.last());
        assert(ins.drop_last() =~= s.drop_last().insert(at, item));
        lemma_deferred_list_weight_insert(s.drop_last(), at, item);
    }
}

proof fn lemma_deferred_list_weight_remove(s: Seq<(u64, Deferred)>, at: int)
    requires
        0 <= at < s.len(),
    ensures
        deferred_list_weight(s)
            == deferred_list_weight(s.remove(at)) + deferred_work_weight(s[at].1),
    decreases s.len(),
{
    let rem = s.remove(at);
    if at == s.len() - 1 {
        assert(rem =~= s.drop_last());
    } else {
        assert(rem.last() == s.last());
        assert(rem.drop_last() =~= s.drop_last().remove(at));
        lemma_deferred_list_weight_remove(s.drop_last(), at);
    }
}

proof fn lemma_groups_weight_update(
    groups: Seq<((ClientId, GroupId), Group)>,
    idx: int,
    new_entry: ((ClientId, GroupId), Group),
)
    requires
        0 <= idx < groups.len(),
    ensures
        groups_deferred_weight(groups.update(idx, new_entry)) + deferred_list_weight(groups[idx].1.deferred@)
            == groups_deferred_weight(groups) + deferred_list_weight(new_entry.1.deferred@),
    decreases groups.len(),
{
    let upd = groups.update(idx, new_entry);
    if idx == groups.len() - 1 {
        assert(upd.drop_last() =~= groups.drop_last());
        assert(upd.last() == new_entry);
    } else {
        assert(upd.last() == groups.last());
        assert(upd.drop_last() =~= groups.drop_last().update(idx, new_entry));
        lemma_groups_weight_update(groups.drop_last(), idx, new_entry);
    }
}

/// The buffer pool of one deployment on one host.
pub struct BufferPool {
    /// Arena of live blocks (`None` for freed slots).
    pub(crate) blocks: Vec<Option<Block>>,
    /// Free-list of reusable [`BlockId`] indices in `blocks`.
    pub(crate) free_blocks: Vec<BlockId>,
    /// Per session, its classes and which of them holds stored trajectories.
    pub(crate) classes: Vec<(ClientId, Vec<Class>, u8)>,
    pub(crate) regions: Vec<Region>,
    /// The names of the memory spaces the sessions stated, by number.
    pub(crate) spaces: Vec<String>,
    /// The memories the sessions stated, by their bit in a block's validity; at most 64.
    pub(crate) memories: Vec<(String, Option<u32>)>,
    /// Per memory space, the sorted disjoint byte ranges in no region: the free quota.
    pub(crate) quota: Vec<Vec<(u64, u64)>>,
    /// Per memory space, its segment table.
    pub(crate) segments: Vec<Segments>,
    /// Cached keys, strictly sorted by ascending [`Key`].
    pub(crate) cache: Vec<(Key, Entry)>,
    pub(crate) owners: Vec<((ClientId, OwnerId), Owner)>,
    pub(crate) groups: Vec<((ClientId, GroupId), Group)>,
    /// By the request that started each.
    pub(crate) copies: Vec<((QueueId, RequestId), Vec<Copy>)>,
    /// The tasks whose request is not responded to yet, with the keys done so far.
    pub(crate) responses: Vec<((QueueId, RequestId), Vec<Key>)>,
    /// The host copies each prefetch whose request is not responded to yet evicted.
    pub(crate) evictions: Vec<((QueueId, RequestId), Vec<Key>)>,
    /// The epoch of each open session.
    pub(crate) sessions: Vec<(ClientId, u64)>,
    /// Per epoch, whether it is on trial; an epoch whose update was rolled back is absent.
    pub(crate) trial: Vec<(u64, bool)>,
    /// Per queue pair, the highest owner number and the highest request number taken.
    pub(crate) numbers: Vec<(QueueId, (u64, u64))>,
    /// How long a transfer and a put to the remote store may take, in nanoseconds.
    pub(crate) limits: (u64, u64),
    /// The host's monotonic clock as last told, in nanoseconds.
    pub(crate) now: u64,
    /// The completions produced and not yet written to their queue pairs.
    pub(crate) completions: Queue<(QueueId, RequestId, Completion)>,
    /// The tasks to start and the tasks to stop.
    pub(crate) started: Queue<(QueueId, RequestId)>,
    pub(crate) stopped: Queue<(QueueId, RequestId)>,
    /// The host copies each move of the KV program holds while it reads them.
    pub(crate) holds: Vec<(u64, Vec<BlockId>)>,
    /// The lent owners, sorted by `(ClientId, OwnerId.0)`, each with the end of its lease.
    pub(crate) lends: Vec<((ClientId, OwnerId), u64)>,
    /// What each import keeps until its task starts and ends.
    pub(crate) imports: Vec<((QueueId, RequestId), lends::Import)>,
    /// The blocks of a lend another host's Storage Server borrowed.
    pub(crate) borrows: Vec<((u64, ClientId, OwnerId), Vec<BlockId>)>,
    /// The blocks whose holders the handler running now changed.
    pub(crate) touched: Vec<BlockId>,
    /// Handoff span lifecycle events produced by the machine for the backend to emit.
    pub(crate) spans: FifoQueue<SpanEvent>,
    /// Control responses queued by the [`crate::Machine`] interface.
    pub(crate) responses_out: FifoQueue<Output>,
    /// The trace id of each import's request.
    pub(crate) traces: Vec<((QueueId, RequestId), u64)>,
}

/// Inserts a simulated run `(first, count)` into a sorted disjoint `(u32, u32)` free-run list,
/// joining adjacent runs and updating `holds` (how many blocks of `size` units fit).
fn sim_insert_run(runs: &mut Vec<(u32, u32)>, first_in: u32, count_in: u32, size: u32, holds: &mut u64)
    requires
        size > 0,
{
    if count_in == 0 {
        return;
    }
    let mut first = first_in;
    let mut count = count_in;
    // Find insertion position by ascending `first`.
    let mut pos: usize = 0;
    while pos < runs.len() && runs[pos].0 < first
        invariant
            0 <= pos <= runs@.len(),
        decreases runs@.len() - pos,
    {
        pos = pos + 1;
    }
    // Join with following run if adjacent (`first + count == next.0`).
    if pos < runs.len() && count <= u32::MAX - first && first + count == runs[pos].0 {
        let next = runs.remove(pos).1;
        let sub = (next / size) as u64;
        if *holds >= sub {
            *holds = *holds - sub;
        } else {
            *holds = 0;
        }
        count = sat_add_u32(count, next);
    }
    // Join with preceding run if adjacent (`prev.0 + prev.1 == first`).
    if pos > 0 {
        let (p_first, p_len) = runs[pos - 1];
        if p_len <= u32::MAX - p_first && p_first + p_len == first {
            let _ = runs.remove(pos - 1);
            pos = pos - 1;
            let sub = (p_len / size) as u64;
            if *holds >= sub {
                *holds = *holds - sub;
            } else {
                *holds = 0;
            }
            first = p_first;
            count = sat_add_u32(count, p_len);
        }
    }
    runs.insert(pos, (first, count));
    *holds = sat_add_u64(*holds, (count / size) as u64);
}

/// Exact simulation of calling `Region::take(size)` in descending `size` order over `runs`.
fn sim_fits(runs: &[(u32, u32)], sorted_needs: &[(u32, u32)]) -> bool
    requires
        forall|k: int| 0 <= k < sorted_needs@.len() ==> sorted_needs@[k].1 > 0,
{
    let mut remaining: Vec<u32> = Vec::with_capacity(runs.len());
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            0 <= i <= runs@.len(),
        decreases runs@.len() - i,
    {
        remaining.push(runs[i].1);
        i = i + 1;
    }
    let mut ni: usize = 0;
    while ni < sorted_needs.len()
        invariant
            0 <= ni <= sorted_needs@.len(),
            forall|k: int| 0 <= k < sorted_needs@.len() ==> sorted_needs@[k].1 > 0,
        decreases sorted_needs@.len() - ni,
    {
        let blocks = sorted_needs[ni].0;
        let size = sorted_needs[ni].1;
        let mut need = blocks;
        let mut ri: usize = 0;
        while ri < remaining.len() && need > 0
            invariant
                0 <= ri <= remaining@.len(),
                size > 0,
            decreases remaining@.len() - ri,
        {
            let length = remaining[ri];
            let cap = length / size;
            let take = if cap < need { cap } else { need };
            proof {
                assert((take as int) * (size as int) <= length as int) by (nonlinear_arith)
                    requires
                        size > 0,
                        take <= length / size;
            }
            remaining.set(ri, length - take * size);
            need = need - take;
            ri = ri + 1;
        }
        if need > 0 {
            return false;
        }
        ni = ni + 1;
    }
    true
}

impl BufferPool {
    /// Spec accessor for the host monotonic clock (`self.now`).
    pub open(crate) spec fn now_spec(&self) -> u64 {
        self.now
    }

    /// Spec accessor for the number of regions (`self.regions@.len()`).
    pub open(crate) spec fn num_regions_spec(&self) -> nat {
        self.regions@.len()
    }

    /// Core verified inductive invariant of [`BufferPool`].
    ///
    /// Guarantees P3 (disjointness of all live block runs from each other and from region
    /// `free`/`outside` runs), P7 (region capacity identity `free_units <= units` and
    /// `units + sum(outside) == span.1 - span.0`), quota range disjointness, sorted unique
    /// cache keys, and well-formed FIFO queues.
    pub open(crate) spec fn inv(&self) -> bool {
        &&& self.regions@.len() <= 255
        &&& self.memories@.len() <= Memories::CAPACITY
        &&& forall|i: int| 0 <= i < self.regions@.len() ==>
            (#[trigger] self.regions@[i]).wf(i as u8)
        &&& forall|i: int| 0 <= i < self.quota@.len() ==>
            ranges_wf((#[trigger] self.quota@[i])@)
        &&& forall|bid: int| 0 <= bid < self.blocks@.len() ==>
            match #[trigger] self.blocks@[bid] {
                None => true,
                Some(b) => b.wf(self.regions@),
            }
        &&& blocks_disjoint(self.blocks@)
        &&& cache_strictly_sorted(self.cache@)
        &&& self.completions.wf()
        &&& self.started.wf()
        &&& self.stopped.wf()
        &&& self.spans.wf()
        &&& self.responses_out.wf()
    }

    /// Concrete safety properties (P3 conservation/disjointness + P7 region capacity identity).
    pub open(crate) spec fn concrete_safety(&self) -> bool {
        &&& forall|r: int| 0 <= r < self.regions@.len() ==> {
            let reg = #[trigger] self.regions@[r];
            &&& reg.free_units_spec() <= reg.units_spec()
            &&& reg.free_set().disjoint(reg.outside_set())
        }
        &&& blocks_disjoint(self.blocks@)
        &&& forall|bid: int, k: int|
            0 <= bid < self.blocks@.len()
                && self.blocks@[bid].is_some()
                && 0 <= k < self.blocks@[bid].unwrap().runs@.len()
            ==> {
                let run = #[trigger] self.blocks@[bid].unwrap().runs@[k];
                &&& (run.region as int) < self.regions@.len()
                &&& self.regions@[run.region as int].free_set().disjoint(run.unit_set())
                &&& self.regions@[run.region as int].outside_set().disjoint(run.unit_set())
            }
    }

    /// Concrete safety theorem: `self.inv()` implies `self.concrete_safety()` (P3 + P7).
    pub proof fn lemma_inv_implies_concrete_safety(&self)
        requires
            self.inv(),
        ensures
            self.concrete_safety(),
    {
    }

    /// A buffer pool without regions or sessions. `limits` is how long a
    /// transfer and a put to the remote store may take, in nanoseconds.
    pub fn new(limits: (u64, u64)) -> (res: Self)
        ensures
            res.inv(),
            res.now_spec() == 0,
            res.num_regions_spec() == 0,
    {
        Self {
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            classes: Vec::new(),
            regions: Vec::new(),
            spaces: Vec::new(),
            memories: Vec::new(),
            quota: Vec::new(),
            segments: Vec::new(),
            cache: Vec::new(),
            owners: Vec::new(),
            groups: Vec::new(),
            copies: Vec::new(),
            responses: Vec::new(),
            evictions: Vec::new(),
            sessions: Vec::new(),
            trial: Vec::new(),
            numbers: Vec::new(),
            limits,
            now: 0,
            completions: Queue::new(),
            started: Queue::new(),
            stopped: Queue::new(),
            holds: Vec::new(),
            lends: Vec::new(),
            imports: Vec::new(),
            borrows: Vec::new(),
            touched: Vec::new(),
            spans: FifoQueue::new(),
            responses_out: FifoQueue::new(),
            traces: Vec::new(),
        }
    }

    /// Bounds every task that starts from now on by `transfer_ns` and `put_ns` in nanoseconds.
    pub fn set_deadlines_ns(&mut self, transfer_ns: u64, put_ns: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.limits = (transfer_ns, put_ns);
    }

    /// Whether deferred work waits for a group's `completed` word.
    pub fn deferred(&self) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.groups.len()
            invariant
                0 <= i <= self.groups@.len(),
            decreases self.groups@.len() - i,
        {
            if self.groups[i].1.deferred.len() > 0 {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// The next completion produced for a queue pair, in order.
    pub fn next_completion(&mut self) -> Option<(QueueId, RequestId, Completion)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.completions.pop_front()
    }

    /// The next task to start, in order.
    pub fn next_started(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.started.pop_front()
    }

    /// The next task to stop (past its deadline, or of a closed session), in order.
    pub fn next_stopped(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.stopped.pop_front()
    }

    /// The host's monotonic clock as last told, in nanoseconds.
    pub fn now(&self) -> (res: u64)
        ensures
            res == self.now_spec(),
    {
        self.now
    }

    /// The next handoff span event produced by the pool, in order.
    pub fn next_span(&mut self) -> Option<SpanEvent>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.spans.pop_front()
    }

    // -------------------------------------------------------------------------
    // Arena readers & mutators
    // -------------------------------------------------------------------------

    pub(crate) fn block_refs(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.refs,
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_region(&self, id: BlockId) -> u8 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.region(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_units(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.units(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_valid(&self, id: BlockId) -> Validity {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    pub(crate) fn block_cached(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
        }
    }

    pub(crate) fn block_owned(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.owned,
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_counted(&self, id: BlockId) -> Capacity {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.counted,
                None => Capacity::Nothing,
            }
        } else {
            Capacity::Nothing
        }
    }

    pub(crate) fn block_class(&self, id: BlockId) -> Option<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.class,
                None => None,
            }
        } else {
            None
        }
    }

    pub(crate) fn block_stated(&self, id: BlockId) -> Vec<crate::storage::Run> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.stated(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        }
    }

    pub(crate) fn block_regions(&self, id: BlockId) -> Vec<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.regions(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        }
    }

    pub(crate) fn block_runs_len(&self, id: BlockId) -> usize {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.runs.len(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_single_run(&self, id: BlockId) -> Option<crate::storage::Run> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) if b.runs.len() == 1 => Some(b.runs[0].stated()),
                _ => None,
            }
        } else {
            None
        }
    }

    fn block_lies_past(&self, id: BlockId, region: u8, end: u32) -> bool
        requires
            self.inv(),
    {
        if id >= self.blocks.len() {
            return false;
        }
        let b = match &self.blocks[id] {
            Some(b) => b,
            None => return false,
        };
        let mut i: usize = 0;
        while i < b.runs.len()
            invariant
                self.inv(),
                id < self.blocks@.len(),
                self.blocks@[id as int].is_some(),
                b == self.blocks@[id as int].unwrap(),
                0 <= i <= b.runs@.len(),
            decreases b.runs@.len() - i,
        {
            proof {
                assert(b.wf(self.regions@));
                let run = b.runs@[i as int];
                assert(run.wf(
                    run.region,
                    self.regions@[run.region as int].span_spec().0,
                    self.regions@[run.region as int].span_spec().1,
                ));
            }
            if b.runs[i].region() == region && Region::lies_past(&b.runs[i], end) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Increments the reference count of a live arena block (saturating at `u32::MAX`).
    pub(crate) fn retain_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
            final(self).cache@ == old(self).cache@,
            final(self).owners@ == old(self).owners@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = sat_add_u32(b.refs, 1);
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Increments `owned` of a live arena block.
    pub(crate) fn own_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = sat_add_u32(b.owned, 1);
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Decrements `owned` of a live arena block (saturating at 0).
    pub(crate) fn disown_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
            final(self).owners@ == old(self).owners@,
    {
        if id < self.blocks.len() {
            let mut slot: Option<Block> = None;
            self.blocks.set_and_swap(id, &mut slot);
            if let Some(mut b) = slot {
                if b.owned > 0 {
                    b.owned = b.owned - 1;
                }
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Updates `valid` of a live arena block.
    pub(crate) fn set_block_valid(&mut self, id: BlockId, valid: Validity)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.valid = valid;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Updates `cached` of a live arena block.
    pub(crate) fn set_block_cached(&mut self, id: BlockId, cached: Option<Key>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.cached = cached;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Sets `owned` of a live arena block directly (for `recount`).
    pub(crate) fn set_block_owned(&mut self, id: BlockId, owned: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = owned;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Sets `refs` of a live arena block directly (must be `>= 1`, for `recount`).
    pub(crate) fn set_block_refs(&mut self, id: BlockId, refs: u32)
        requires
            old(self).inv(),
            refs > 0,
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = refs;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Sets `counted` of a live arena block without adjusting region words (for `recount`).
    pub(crate) fn set_block_counted_raw(&mut self, id: BlockId, counted: Capacity)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).groups@ == old(self).groups@,
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.counted = counted;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
        }
    }

    /// Transitions a live arena block's `counted` capacity classification and updates each
    /// region's `evictable`, `retiring`, and `installed` counters accordingly.
    pub(crate) fn set_block_counted(&mut self, id: BlockId, now: Capacity)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).groups@ == old(self).groups@,
    {
        if id >= self.blocks.len() {
            return;
        }
        let was = match &self.blocks[id] {
            Some(b) => b.counted,
            None => return,
        };
        if capacity_eq(was, now) {
            return;
        }
        // Snapshot the `(region, count)` pairs so we can mutate `self.regions` cleanly.
        let mut run_info: Vec<(u8, u32)> = Vec::new();
        if let Some(b) = &self.blocks[id] {
            let mut i: usize = 0;
            while i < b.runs.len()
                invariant
                    0 <= i <= b.runs@.len(),
                decreases b.runs@.len() - i,
            {
                run_info.push((b.runs[i].region(), b.runs[i].count()));
                i = i + 1;
            }
        }
        let mut ri: usize = 0;
        while ri < run_info.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.blocks@.len() == old(self).blocks@.len(),
                self.groups@ == old(self).groups@,
                0 <= ri <= run_info@.len(),
            decreases run_info@.len() - ri,
        {
            let r_idx = run_info[ri].0 as usize;
            let u = run_info[ri].1;
            if r_idx < self.regions.len() {
                match was {
                    Capacity::Evictable(key) => {
                        self.regions[r_idx].count_evictable(&key, u, false);
                    }
                    Capacity::Retired => {
                        self.regions[r_idx].count_retiring(u, false);
                    }
                    Capacity::Nothing => {}
                }
                match now {
                    Capacity::Evictable(key) => {
                        self.regions[r_idx].count_evictable(&key, u, true);
                    }
                    Capacity::Retired => {
                        self.regions[r_idx].count_retiring(u, true);
                    }
                    Capacity::Nothing => {}
                }
            }
            ri = ri + 1;
        }
        self.set_block_counted_raw(id, now);
    }

    /// Allocates a free slot in `self.blocks` (reusing `self.free_blocks` when possible)
    /// and stores `block` into it.
    fn insert_arena_block(&mut self, block: Block) -> (id: BlockId)
        requires
            old(self).inv(),
            block.wf(old(self).regions@),
            forall|b2: int, k1: int, k2: int|
                0 <= b2 < old(self).blocks@.len()
                    && old(self).blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < old(self).blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == old(self).blocks@[b2].unwrap().runs@[k2].region
                ==> block.runs@[k1].unit_set().disjoint(
                    old(self).blocks@[b2].unwrap().runs@[k2].unit_set(),
                ),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int] == Some(block),
    {
        let mut reused: Option<BlockId> = None;
        while self.free_blocks.len() > 0
            invariant_except_break
                reused.is_none(),
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                self.blocks@ == old(self).blocks@,
            ensures
                match reused {
                    Some(slot) => slot < self.blocks@.len() && self.blocks@[slot as int].is_none(),
                    None => true,
                },
            decreases self.free_blocks@.len(),
        {
            if let Some(candidate) = self.free_blocks.pop() {
                if candidate < self.blocks.len() && self.blocks[candidate].is_none() {
                    reused = Some(candidate);
                    break;
                }
            }
        }
        let ghost old_blocks = self.blocks@;
        match reused {
            Some(slot) => {
                self.blocks.set(slot, Some(block));
                proof {
                    assert(blocks_disjoint(self.blocks@)) by {
                        assert forall|b1: int, b2: int, k1: int, k2: int|
                            0 <= b1 < self.blocks@.len()
                                && 0 <= b2 < self.blocks@.len()
                                && b1 != b2
                                && self.blocks@[b1].is_some()
                                && self.blocks@[b2].is_some()
                                && 0 <= k1 < self.blocks@[b1].unwrap().runs@.len()
                                && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                                && self.blocks@[b1].unwrap().runs@[k1].region
                                    == self.blocks@[b2].unwrap().runs@[k2].region
                            implies self.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                                self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                            )
                        by {
                            if b1 == slot as int {
                                assert(self.blocks@[b1].unwrap() == block);
                                assert(self.blocks@[b2] == old_blocks[b2]);
                            } else if b2 == slot as int {
                                assert(self.blocks@[b2].unwrap() == block);
                                assert(self.blocks@[b1] == old_blocks[b1]);
                                assert(block.runs@[k2].unit_set().disjoint(
                                    old_blocks[b1].unwrap().runs@[k1].unit_set(),
                                ));
                            } else {
                                assert(self.blocks@[b1] == old_blocks[b1]);
                                assert(self.blocks@[b2] == old_blocks[b2]);
                            }
                        };
                    };
                }
                slot
            }
            None => {
                let id = self.blocks.len();
                self.blocks.push(Some(block));
                proof {
                    assert(blocks_disjoint(self.blocks@)) by {
                        assert forall|b1: int, b2: int, k1: int, k2: int|
                            0 <= b1 < self.blocks@.len()
                                && 0 <= b2 < self.blocks@.len()
                                && b1 != b2
                                && self.blocks@[b1].is_some()
                                && self.blocks@[b2].is_some()
                                && 0 <= k1 < self.blocks@[b1].unwrap().runs@.len()
                                && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                                && self.blocks@[b1].unwrap().runs@[k1].region
                                    == self.blocks@[b2].unwrap().runs@[k2].region
                            implies self.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                                self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                            )
                        by {
                            if b1 == id as int {
                                assert(self.blocks@[b1].unwrap() == block);
                                assert(self.blocks@[b2] == old_blocks[b2]);
                            } else if b2 == id as int {
                                assert(self.blocks@[b2].unwrap() == block);
                                assert(self.blocks@[b1] == old_blocks[b1]);
                                assert(block.runs@[k2].unit_set().disjoint(
                                    old_blocks[b1].unwrap().runs@[k1].unit_set(),
                                ));
                            } else {
                                assert(self.blocks@[b1] == old_blocks[b1]);
                                assert(self.blocks@[b2] == old_blocks[b2]);
                            }
                        };
                    };
                }
                id
            }
        }
    }

    /// Allocates an arena block with no runs yet (used by multi-region `allocate`).
    pub(crate) fn alloc_empty_block(
        &mut self,
        class: Option<u8>,
        valid: Validity,
        owned: u32,
    ) -> (id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int].is_some(),
    {
        let block = Block::new(class, Vec::new(), valid, owned, 1);
        self.insert_arena_block(block)
    }

    /// Takes `size` contiguous units from `region` and allocates a new block in the arena.
    pub(crate) fn take_and_alloc_block(
        &mut self,
        region: u8,
        class: u8,
        size: u32,
        valid: Validity,
        owned: u32,
    ) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || size == 0 {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take(size) {
            Some(r) => r,
            None => return None,
        };
        proof {
            // Prove every existing block remains well-formed and disjoint from `run`.
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let block = Block::new(Some(class), runs, valid, owned, 1);
        proof {
            assert(block.wf(self.regions@));
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.blocks@.len()
                    && self.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        Some(self.insert_arena_block(block))
    }

    /// Takes a slot row from `slots` and allocates a new slot block in the arena (`owned = 1`).
    fn take_row_and_alloc_block(&mut self, slots: u8) -> (res: Option<(BlockId, u32)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = slots as usize;
        if r_idx >= self.regions.len() {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take_row() {
            Some(r) => r,
            None => return None,
        };
        let slot_unit = run.first();
        proof {
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let block = Block::new(None, runs, Validity::Everywhere, 1, 1);
        proof {
            assert(block.wf(self.regions@));
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.blocks@.len()
                    && self.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        let bid = self.insert_arena_block(block);
        Some((bid, slot_unit))
    }

    /// Takes `size` contiguous units from `region` and appends that run to existing arena block `id`.
    pub(crate) fn take_and_append_run(&mut self, id: BlockId, region: u8, size: u32) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if id >= self.blocks.len() || self.blocks[id].is_none() || r_idx >= self.regions.len() || size == 0 {
            return false;
        }
        let ghost old_regions = self.regions@;
        let ghost old_blocks = self.blocks@;
        let run = match self.regions[r_idx].take(size) {
            Some(r) => r,
            None => return false,
        };
        let mut slot = self.blocks[id].take();
        if let Some(mut b) = slot {
            b.runs.push(run);
            slot = Some(b);
        }
        self.blocks.set(id, slot);
        proof {
            assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if bid == id as int && k == b.runs@.len() - 1 {
                            assert(br == run);
                        } else if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                    assert forall|i: int, j: int|
                        0 <= i < j < b.runs@.len() && b.runs@[i].region == b.runs@[j].region
                        implies b.runs@[i].unit_set().disjoint(b.runs@[j].unit_set())
                    by {
                        if bid == id as int && j == b.runs@.len() - 1 {
                            assert(b.runs@[j] == run);
                            let prev = old_blocks[id as int].unwrap().runs@[i];
                            assert(prev == b.runs@[i]);
                            assert(old_regions[r_idx as int].free_set().disjoint(prev.unit_set()));
                        }
                    };
                }
            };
            assert(blocks_disjoint(self.blocks@)) by {
                assert forall|b1: int, b2: int, k1: int, k2: int|
                    0 <= b1 < self.blocks@.len()
                        && 0 <= b2 < self.blocks@.len()
                        && b1 != b2
                        && self.blocks@[b1].is_some()
                        && self.blocks@[b2].is_some()
                        && 0 <= k1 < self.blocks@[b1].unwrap().runs@.len()
                        && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                        && self.blocks@[b1].unwrap().runs@[k1].region
                            == self.blocks@[b2].unwrap().runs@[k2].region
                    implies self.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                        self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                    )
                by {
                    if b1 == id as int && k1 == self.blocks@[b1].unwrap().runs@.len() - 1 {
                        assert(self.blocks@[b1].unwrap().runs@[k1] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b2].unwrap().runs@[k2].unit_set(),
                        ));
                    } else if b2 == id as int && k2 == self.blocks@[b2].unwrap().runs@.len() - 1 {
                        assert(self.blocks@[b2].unwrap().runs@[k2] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b1].unwrap().runs@[k1].unit_set(),
                        ));
                    }
                };
            };
        }
        true
    }

    /// R2: runs return to a region only here, and only with the last
    /// reference to the block; otherwise the block lives on with its other
    /// holders.
    pub(crate) fn reclaim(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        if id >= self.blocks.len() {
            return;
        }
        let refs = match &self.blocks[id] {
            Some(b) => b.refs,
            None => return,
        };
        if refs > 1 {
            self.set_block_refs(id, refs - 1);
            self.touch(id);
            return;
        }
        // Last reference: drop its capacity counts before freeing its runs.
        self.uncount(id);
        let ghost pre_blocks = self.blocks@;
        let mut taken: Option<Block> = None;
        self.blocks.set_and_swap(id, &mut taken);
        self.free_blocks.push(id);
        let block = match taken {
            Some(b) => b,
            None => return,
        };
        let is_row = block.class.is_none();
        let runs = block.runs;
        let mut i: usize = 0;
        while i < runs.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= i <= runs@.len(),
                forall|k: int| i <= k < runs@.len() ==> {
                    let run = #[trigger] runs@[k];
                    &&& (run.region as int) < self.regions@.len()
                    &&& run.wf(
                        run.region,
                        self.regions@[run.region as int].span_spec().0,
                        self.regions@[run.region as int].span_spec().1,
                    )
                    &&& self.regions@[run.region as int].free_set().disjoint(run.unit_set())
                    &&& self.regions@[run.region as int].outside_set().disjoint(run.unit_set())
                },
                forall|a: int, b: int|
                    #![trigger runs@[a], runs@[b]]
                    i <= a < b < runs@.len() && runs@[a].region == runs@[b].region ==>
                        runs@[a].unit_set().disjoint(runs@[b].unit_set()),
                forall|bid: int, k1: int, k2: int|
                    0 <= bid < self.blocks@.len()
                        && self.blocks@[bid].is_some()
                        && i <= k1 < runs@.len()
                        && 0 <= k2 < self.blocks@[bid].unwrap().runs@.len()
                        && runs@[k1].region == self.blocks@[bid].unwrap().runs@[k2].region
                    ==> runs@[k1].unit_set().disjoint(
                        self.blocks@[bid].unwrap().runs@[k2].unit_set(),
                    ),
            decreases runs@.len() - i,
        {
            let run = runs[i];
            let r_idx = run.region as usize;
            let ghost prev_regions = self.regions@;
            if is_row {
                self.regions[r_idx].give_row(run);
            } else {
                self.regions[r_idx].give(run);
            }
            proof {
                assert(self.regions@[r_idx as int].free_set()
                    =~= prev_regions[r_idx as int].free_set().union(run.unit_set()));
                assert(self.regions@[r_idx as int].outside_set()
                    =~= prev_regions[r_idx as int].outside_set());
                assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                    match #[trigger] self.blocks@[bid] {
                        None => true,
                        Some(b) => b.wf(self.regions@),
                    }
                by {
                    if let Some(b) = self.blocks@[bid] {
                        assert forall|k: int| 0 <= k < b.runs@.len() implies {
                            let br = #[trigger] b.runs@[k];
                            &&& (br.region as int) < self.regions@.len()
                            &&& br.wf(
                                br.region,
                                self.regions@[br.region as int].span_spec().0,
                                self.regions@[br.region as int].span_spec().1,
                            )
                            &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                            &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                        } by {
                            let br = b.runs@[k];
                            if br.region as int == r_idx as int {
                                assert(run.unit_set().disjoint(br.unit_set()));
                                assert(prev_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            }
                        };
                    }
                };
                assert forall|k: int| i + 1 <= k < runs@.len() implies {
                    let rk = #[trigger] runs@[k];
                    &&& (rk.region as int) < self.regions@.len()
                    &&& rk.wf(
                        rk.region,
                        self.regions@[rk.region as int].span_spec().0,
                        self.regions@[rk.region as int].span_spec().1,
                    )
                    &&& self.regions@[rk.region as int].free_set().disjoint(rk.unit_set())
                    &&& self.regions@[rk.region as int].outside_set().disjoint(rk.unit_set())
                } by {
                    let rk = runs@[k];
                    if rk.region as int == r_idx as int {
                        assert(runs@[i as int].unit_set().disjoint(rk.unit_set()));
                    }
                };
            }
            i = i + 1;
        }
    }

    /// Disowns an owner's slot and all private table entries, returning all its block ids
    /// (slot first) for retirement or reclamation.
    pub(crate) fn disown_owner(&mut self, found: Owner) -> Vec<BlockId>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        self.disown_block(found.slot);
        let mut blocks: Vec<BlockId> = Vec::new();
        blocks.push(found.slot);
        let mut ti: usize = 0;
        while ti < found.tables.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= ti <= found.tables@.len(),
            decreases found.tables@.len() - ti,
        {
            let table = &found.tables[ti];
            let mut tj: usize = 0;
            while tj < table.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@ == old(self).groups@,
                    0 <= tj <= table@.len(),
                decreases table@.len() - tj,
            {
                let held = table[tj].1;
                let bid = held.block_id();
                if held.is_private() {
                    self.disown_block(bid);
                }
                blocks.push(bid);
                tj = tj + 1;
            }
            ti = ti + 1;
        }
        blocks
    }

    // -------------------------------------------------------------------------
    // Region lifecycle wrappers preserving `BufferPool::inv`
    // -------------------------------------------------------------------------

    /// Grows `region` by up to `count` units from its space's quota.
    pub(crate) fn grow_region_from_quota(&mut self, region: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || count == 0 {
            return 0;
        }
        let space = self.regions[r_idx].space as usize;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if space >= self.quota.len() || (unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes) {
            return 0;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        self.quota.set_and_swap(space, &mut ranges);
        let grown = self.regions[r_idx].grow_from_quota(count, &mut ranges);
        self.quota.set_and_swap(space, &mut ranges);
        proof {
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        grown
    }

    /// Shrinks `region` to units below `end`, returning freed byte ranges to its space's quota.
    fn shrink_region_to_quota(&mut self, region: u8, end: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return;
        }
        let space = self.regions[r_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let left = self.regions[r_idx].shrink_from(end);
        proof {
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.ensure_quota_space(space);
        let mut i: usize = 0;
        while i < left.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                (space as usize) < self.quota@.len(),
                0 <= i <= left@.len(),
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
            decreases left@.len() - i,
        {
            self.grant_in_space(space as usize, left[i].0, left[i].1);
            i = i + 1;
        }
    }

    /// Closes `region` and returns its freed byte ranges to its space's quota.
    pub(crate) fn close_region_and_return_quota(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return;
        }
        let space = self.regions[r_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let left = self.regions[r_idx].close();
        proof {
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.ensure_quota_space(space);
        let mut i: usize = 0;
        while i < left.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                (space as usize) < self.quota@.len(),
                0 <= i <= left@.len(),
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
            decreases left@.len() - i,
        {
            self.grant_in_space(space as usize, left[i].0, left[i].1);
            i = i + 1;
        }
    }

    pub(crate) fn region_reopen(&mut self, idx: usize)
        requires
            old(self).inv(),
            idx < old(self).regions@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        self.regions[idx].reopen();
    }

    pub(crate) fn region_uninstall_all(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= i <= self.regions@.len(),
            decreases self.regions@.len() - i,
        {
            self.regions[i].uninstall(client);
            i = i + 1;
        }
    }

    pub(crate) fn recount_all_regions(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= i <= self.regions@.len(),
            decreases self.regions@.len() - i,
        {
            self.regions[i].recount();
            i = i + 1;
        }
    }

    // -------------------------------------------------------------------------
    // Verified Vec-backed map helpers
    // -------------------------------------------------------------------------

    /// Binary search in strictly sorted `self.cache`.
    pub(crate) fn cache_find(&self, key: &Key) -> (res: Result<usize, usize>)
        requires
            self.inv(),
        ensures
            match res {
                Ok(idx) => idx < self.cache@.len() && self.cache@[idx as int].0 == *key,
                Err(pos) => pos <= self.cache@.len()
                    && (forall|i: int| 0 <= i < pos ==> key_lt_spec(self.cache@[i].0, *key))
                    && (forall|i: int| pos <= i < self.cache@.len() ==> key_lt_spec(*key, self.cache@[i].0)),
            },
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.cache.len();
        while lo < hi
            invariant
                cache_strictly_sorted(self.cache@),
                0 <= lo <= hi <= self.cache@.len(),
                forall|i: int| 0 <= i < lo ==> key_lt_spec(self.cache@[i].0, *key),
                forall|i: int| hi <= i < self.cache@.len() ==> key_lt_spec(*key, self.cache@[i].0),
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let c = key_cmp(&self.cache[mid].0, key);
            match c {
                core::cmp::Ordering::Equal => {
                    proof {
                        lemma_key_cmp_total_order(self.cache@[mid as int].0, *key, *key);
                    }
                    return Ok(mid);
                }
                core::cmp::Ordering::Less => {
                    proof {
                        lemma_key_cmp_total_order(self.cache@[mid as int].0, *key, *key);
                        assert forall|i: int| 0 <= i < mid + 1 implies key_lt_spec(self.cache@[i].0, *key) by {
                            if i < mid {
                                assert(key_lt_spec(self.cache@[i].0, self.cache@[mid as int].0));
                                lemma_key_cmp_total_order(self.cache@[i].0, self.cache@[mid as int].0, *key);
                            }
                        };
                    }
                    lo = mid + 1;
                }
                core::cmp::Ordering::Greater => {
                    proof {
                        lemma_key_cmp_total_order(*key, self.cache@[mid as int].0, *key);
                        assert forall|i: int| mid <= i < self.cache@.len() implies key_lt_spec(*key, self.cache@[i].0) by {
                            if i > mid {
                                assert(key_lt_spec(self.cache@[mid as int].0, self.cache@[i].0));
                                lemma_key_cmp_total_order(*key, self.cache@[mid as int].0, self.cache@[i].0);
                            }
                        };
                    }
                    hi = mid;
                }
            }
        }
        Err(lo)
    }

    pub(crate) fn cache_get(&self, key: &Key) -> Option<&Entry>
        requires
            self.inv(),
    {
        match self.cache_find(key) {
            Ok(idx) => Some(&self.cache[idx].1),
            Err(_) => None,
        }
    }

    pub(crate) fn cache_ensure(&mut self, key: Key, class: u8, tokens: u16) -> (idx: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
            idx < final(self).cache@.len(),
    {
        match self.cache_find(&key) {
            Ok(idx) => idx,
            Err(pos) => {
                let entry = Entry {
                    class,
                    device: Vec::new(),
                    host: None,
                    tokens,
                    remote: false,
                };
                self.cache.insert(pos, (key, entry));
                proof {
                    assert(cache_strictly_sorted(self.cache@)) by {
                        assert forall|i: int, j: int|
                            0 <= i < j < self.cache@.len()
                            implies key_lt_spec(self.cache@[i].0, self.cache@[j].0)
                        by {
                            if j < pos as int {
                                assert(self.cache@[i] == old(self).cache@[i]);
                                assert(self.cache@[j] == old(self).cache@[j]);
                            } else if i > pos as int {
                                assert(self.cache@[i] == old(self).cache@[i - 1]);
                                assert(self.cache@[j] == old(self).cache@[j - 1]);
                            } else if j == pos as int {
                                assert(self.cache@[i] == old(self).cache@[i]);
                                assert(self.cache@[j].0 == key);
                            } else if i == pos as int {
                                assert(self.cache@[i].0 == key);
                                assert(self.cache@[j] == old(self).cache@[j - 1]);
                            } else {
                                assert(self.cache@[i] == old(self).cache@[i]);
                                assert(self.cache@[j] == old(self).cache@[j - 1]);
                            }
                        };
                    };
                }
                pos
            }
        }
    }

    /// Appends a device copy `(bid, maker)` to `self.cache[cidx]` without changing its key.
    pub(crate) fn cache_push_device(&mut self, cidx: usize, bid: BlockId, maker: Option<u64>)
        requires
            old(self).inv(),
            cidx < old(self).cache@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let ghost old_cache = self.cache@;
        let key = self.cache[cidx].0;
        let mut pair = (
            key,
            Entry {
                class: 0,
                device: Vec::new(),
                host: None,
                tokens: 0,
                remote: false,
            },
        );
        self.cache.set_and_swap(cidx, &mut pair);
        pair.1.device.push((bid, maker));
        self.cache.set_and_swap(cidx, &mut pair);
        proof {
            assert(cache_strictly_sorted(self.cache@)) by {
                assert forall|i: int, j: int|
                    0 <= i < j < self.cache@.len()
                    implies key_lt_spec(self.cache@[i].0, self.cache@[j].0)
                by {
                    assert(self.cache@[i].0 == old_cache[i].0);
                    assert(self.cache@[j].0 == old_cache[j].0);
                };
            };
        }
    }

    /// Sets the host copy of `self.cache[cidx]` without changing its key.
    pub(crate) fn cache_set_host(
        &mut self,
        cidx: usize,
        host: Option<(BlockId, Option<u64>, Encoding)>,
    )
        requires
            old(self).inv(),
            cidx < old(self).cache@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let ghost old_cache = self.cache@;
        let key = self.cache[cidx].0;
        let mut pair = (
            key,
            Entry {
                class: 0,
                device: Vec::new(),
                host: None,
                tokens: 0,
                remote: false,
            },
        );
        self.cache.set_and_swap(cidx, &mut pair);
        pair.1.host = host;
        self.cache.set_and_swap(cidx, &mut pair);
        proof {
            assert(cache_strictly_sorted(self.cache@)) by {
                assert forall|i: int, j: int|
                    0 <= i < j < self.cache@.len()
                    implies key_lt_spec(self.cache@[i].0, self.cache@[j].0)
                by {
                    assert(self.cache@[i].0 == old_cache[i].0);
                    assert(self.cache@[j].0 == old_cache[j].0);
                };
            };
        }
    }

    /// Inserts `(pos, held)` into `self.owners[oidx].1.tables[class]`, returning any previous entry.
    pub(crate) fn owner_table_insert(
        &mut self,
        oidx: usize,
        class: u8,
        pos: u32,
        held: Held,
    ) -> Option<Held>
        requires
            old(self).inv(),
            oidx < old(self).owners@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let key = self.owners[oidx].0;
        let mut pair = (
            key,
            Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            },
        );
        self.owners.set_and_swap(oidx, &mut pair);
        let prev = if (class as usize) < pair.1.tables.len() {
            let mut tbl: Vec<(u32, Held)> = Vec::new();
            pair.1.tables.set_and_swap(class as usize, &mut tbl);
            let p = table_insert(&mut tbl, pos, held);
            pair.1.tables.set_and_swap(class as usize, &mut tbl);
            p
        } else {
            None
        };
        self.owners.set_and_swap(oidx, &mut pair);
        prev
    }

    /// Updates `self.owners[oidx].1.moving`.
    pub(crate) fn owner_set_moving(&mut self, oidx: usize, moving: bool)
        requires
            old(self).inv(),
            oidx < old(self).owners@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let key = self.owners[oidx].0;
        let mut pair = (
            key,
            Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            },
        );
        self.owners.set_and_swap(oidx, &mut pair);
        pair.1.moving = moving;
        self.owners.set_and_swap(oidx, &mut pair);
    }

    /// Appends `key` to `self.responses[ridx].1`.
    pub(crate) fn responses_push(&mut self, ridx: usize, key: Key)
        requires
            old(self).inv(),
            ridx < old(self).responses@.len(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let task = self.responses[ridx].0;
        let mut pair = (task, Vec::new());
        self.responses.set_and_swap(ridx, &mut pair);
        pair.1.push(key);
        self.responses.set_and_swap(ridx, &mut pair);
    }

    /// Returns the copy of `self.cache[cidx]` lying in `region` (device or host), if any.
    pub(crate) fn entry_copy_in_at(&self, cidx: usize, region: u8) -> Option<BlockId>
        requires
            cidx < self.cache@.len(),
    {
        let entry = &self.cache[cidx].1;
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let bid = entry.device[i].0;
            if self.block_region(bid) == region {
                return Some(bid);
            }
            i = i + 1;
        }
        if let Some((hid, _, _)) = entry.host {
            if self.block_region(hid) == region {
                return Some(hid);
            }
        }
        None
    }

    pub(crate) fn owners_find(&self, client: ClientId, owner: OwnerId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.owners@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.owners.len()
            invariant
                0 <= i <= self.owners@.len(),
            decreases self.owners@.len() - i,
        {
            if self.owners[i].0.0 == client && self.owners[i].0.1.0 == owner.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn owners_remove(&mut self, client: ClientId, owner: OwnerId) -> Option<Owner>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.owners_find(client, owner) {
            Some(idx) => Some(self.owners.remove(idx).1),
            None => None,
        }
    }

    pub(crate) fn groups_find(&self, client: ClientId, group: GroupId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.groups@.len()
                    && self.groups@[idx as int].0.0 == client
                    && self.groups@[idx as int].0.1.0 == group.0,
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.groups.len()
            invariant
                0 <= i <= self.groups@.len(),
            decreases self.groups@.len() - i,
        {
            if self.groups[i].0.0 == client && self.groups[i].0.1.0 == group.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn groups_insert(&mut self, client: ClientId, group: GroupId, found: Group)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
    {
        match self.groups_find(client, group) {
            Some(idx) => {
                self.groups.set(idx, ((client, group), found));
            }
            None => {
                self.groups.push(((client, group), found));
            }
        }
    }

    pub(crate) fn groups_remove(&mut self, client: ClientId, group: GroupId) -> Option<Group>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
    {
        match self.groups_find(client, group) {
            Some(idx) => Some(self.groups.remove(idx).1),
            None => None,
        }
    }

    pub(crate) fn classes_find(&self, client: ClientId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.classes@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.classes.len()
            invariant
                0 <= i <= self.classes@.len(),
            decreases self.classes@.len() - i,
        {
            if self.classes[i].0 == client {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn classes_insert(&mut self, client: ClientId, classes: Vec<Class>, trajectory: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.classes_find(client) {
            Some(idx) => self.classes.set(idx, (client, classes, trajectory)),
            None => self.classes.push((client, classes, trajectory)),
        }
    }

    pub(crate) fn classes_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if let Some(idx) = self.classes_find(client) {
            let _ = self.classes.remove(idx);
        }
    }

    pub(crate) fn sessions_find(&self, client: ClientId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.sessions@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.sessions.len()
            invariant
                0 <= i <= self.sessions@.len(),
            decreases self.sessions@.len() - i,
        {
            if self.sessions[i].0 == client {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn sessions_insert(&mut self, client: ClientId, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.sessions_find(client) {
            Some(idx) => self.sessions.set(idx, (client, epoch)),
            None => self.sessions.push((client, epoch)),
        }
    }

    pub(crate) fn sessions_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if let Some(idx) = self.sessions_find(client) {
            let _ = self.sessions.remove(idx);
        }
    }

    pub(crate) fn trial_find(&self, epoch: u64) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.trial@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.trial.len()
            invariant
                0 <= i <= self.trial@.len(),
            decreases self.trial@.len() - i,
        {
            if self.trial[i].0 == epoch {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn numbers_find(&self, queue: QueueId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.numbers@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.numbers.len()
            invariant
                0 <= i <= self.numbers@.len(),
            decreases self.numbers@.len() - i,
        {
            if self.numbers[i].0.0 == queue.0 && self.numbers[i].0.1 == queue.1 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn numbers_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut kept: Vec<(QueueId, (u64, u64))> = Vec::new();
        let mut i: usize = 0;
        while i < self.numbers.len()
            invariant
                0 <= i <= self.numbers@.len(),
            decreases self.numbers@.len() - i,
        {
            if self.numbers[i].0.0 != client {
                kept.push(self.numbers[i]);
            }
            i = i + 1;
        }
        self.numbers = kept;
    }

    pub(crate) fn completions_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut kept: Queue<(QueueId, RequestId, Completion)> = Queue::new();
        while !self.completions.is_empty()
            invariant
                self.completions.wf(),
                kept.wf(),
            decreases self.completions.view().len(),
        {
            if let Some(item) = self.completions.pop_front() {
                if item.0.0 != client {
                    kept.push_back(item);
                }
            }
        }
        self.completions = kept;
    }

    pub(crate) fn copies_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.copies@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.copies.len()
            invariant
                0 <= i <= self.copies@.len(),
            decreases self.copies@.len() - i,
        {
            let k = self.copies[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn copies_insert(&mut self, task: (QueueId, RequestId), copies: Vec<Copy>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.copies_find(task) {
            Some(idx) => self.copies.set(idx, (task, copies)),
            None => self.copies.push((task, copies)),
        }
    }

    pub(crate) fn copies_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Copy>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.copies_find(task) {
            Some(idx) => Some(self.copies.remove(idx).1),
            None => None,
        }
    }

    pub(crate) fn responses_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.responses@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.responses.len()
            invariant
                0 <= i <= self.responses@.len(),
            decreases self.responses@.len() - i,
        {
            let k = self.responses[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn responses_insert(&mut self, task: (QueueId, RequestId), keys: Vec<Key>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.responses_find(task) {
            Some(idx) => self.responses.set(idx, (task, keys)),
            None => self.responses.push((task, keys)),
        }
    }

    pub(crate) fn responses_ensure_empty(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if self.responses_find(task).is_none() {
            self.responses.push((task, Vec::new()));
        }
    }

    pub(crate) fn responses_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Key>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.responses_find(task) {
            Some(idx) => Some(self.responses.remove(idx).1),
            None => None,
        }
    }

    pub(crate) fn evictions_insert(&mut self, task: (QueueId, RequestId), keys: Vec<Key>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.evictions.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.evictions@.len(),
            decreases self.evictions@.len() - i,
        {
            let k = self.evictions[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                self.evictions.set(i, (task, keys));
                return;
            }
            i = i + 1;
        }
        self.evictions.push((task, keys));
    }

    pub(crate) fn evictions_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Key>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.evictions.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.evictions@.len(),
            decreases self.evictions@.len() - i,
        {
            let k = self.evictions[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(self.evictions.remove(i).1);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn imports_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.imports@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.imports.len()
            invariant
                0 <= i <= self.imports@.len(),
            decreases self.imports@.len() - i,
        {
            let k = self.imports[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn imports_insert(&mut self, task: (QueueId, RequestId), imp: lends::Import)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.imports_find(task) {
            Some(idx) => self.imports.set(idx, (task, imp)),
            None => self.imports.push((task, imp)),
        }
    }

    pub(crate) fn imports_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Import>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.imports_find(task) {
            Some(idx) => Some(self.imports.remove(idx).1),
            None => None,
        }
    }

    pub(crate) fn traces_get(&self, task: (QueueId, RequestId)) -> Option<u64> {
        let mut i: usize = 0;
        while i < self.traces.len()
            invariant
                0 <= i <= self.traces@.len(),
            decreases self.traces@.len() - i,
        {
            let k = self.traces[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(self.traces[i].1);
            }
            i = i + 1;
        }
        None
    }

    fn traces_insert(&mut self, task: (QueueId, RequestId), trace: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.traces.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.traces@.len(),
            decreases self.traces@.len() - i,
        {
            let k = self.traces[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                self.traces.set(i, (task, trace));
                return;
            }
            i = i + 1;
        }
        self.traces.push((task, trace));
    }

    pub(crate) fn traces_remove(&mut self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.traces.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.traces@.len(),
            decreases self.traces@.len() - i,
        {
            let k = self.traces[i].0;
            if k.0.0 == task.0.0 && k.0.1 == task.0.1 && k.1.0 == task.1.0 {
                return Some(self.traces.remove(i).1);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn holds_push(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.holds.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.holds@.len(),
            decreases self.holds@.len() - i,
        {
            if self.holds[i].0 == holder {
                let v = Vec::new();
                let mut pair = (holder, v);
                self.holds.set_and_swap(i, &mut pair);
                pair.1.push(bid);
                self.holds.set_and_swap(i, &mut pair);
                return;
            }
            i = i + 1;
        }
        let mut v: Vec<BlockId> = Vec::with_capacity(1);
        v.push(bid);
        self.holds.push((holder, v));
    }

    pub(crate) fn holds_remove(&mut self, holder: u64) -> Option<Vec<BlockId>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.holds.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.holds@.len(),
            decreases self.holds@.len() - i,
        {
            if self.holds[i].0 == holder {
                return Some(self.holds.remove(i).1);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn lends_find(&self, client: ClientId, owner: OwnerId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.lends@.len(),
                None => true,
            },
    {
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                0 <= i <= self.lends@.len(),
            decreases self.lends@.len() - i,
        {
            if self.lends[i].0.0 == client && self.lends[i].0.1.0 == owner.0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    pub(crate) fn lends_insert_sorted(&mut self, client: ClientId, owner: OwnerId, deadline: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut pos: usize = 0;
        while pos < self.lends.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= pos <= self.lends@.len(),
            decreases self.lends@.len() - pos,
        {
            let (c, o) = self.lends[pos].0;
            if c == client && o.0 == owner.0 {
                self.lends.set(pos, ((client, owner), deadline));
                return;
            }
            if c > client || (c == client && o.0 > owner.0) {
                break;
            }
            pos = pos + 1;
        }
        self.lends.insert(pos, ((client, owner), deadline));
    }

    pub(crate) fn lends_remove(&mut self, client: ClientId, owner: OwnerId) -> bool
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        match self.lends_find(client, owner) {
            Some(idx) => {
                let _ = self.lends.remove(idx);
                true
            }
            None => false,
        }
    }

    pub(crate) fn lends_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut kept: Vec<((ClientId, OwnerId), u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                0 <= i <= self.lends@.len(),
            decreases self.lends@.len() - i,
        {
            if self.lends[i].0.0 != client {
                kept.push(self.lends[i]);
            }
            i = i + 1;
        }
        self.lends = kept;
    }

    pub(crate) fn borrows_insert(
        &mut self,
        key: (u64, ClientId, OwnerId),
        held: Vec<BlockId>,
    ) -> Option<Vec<BlockId>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.borrows.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.borrows@.len(),
            decreases self.borrows@.len() - i,
        {
            let k = self.borrows[i].0;
            if k.0 == key.0 && k.1 == key.1 && k.2.0 == key.2.0 {
                let mut pair = (key, held);
                self.borrows.set_and_swap(i, &mut pair);
                return Some(pair.1);
            }
            i = i + 1;
        }
        self.borrows.push((key, held));
        None
    }

    pub(crate) fn borrows_remove(
        &mut self,
        key: (u64, ClientId, OwnerId),
    ) -> Option<Vec<BlockId>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut i: usize = 0;
        while i < self.borrows.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= i <= self.borrows@.len(),
            decreases self.borrows@.len() - i,
        {
            let k = self.borrows[i].0;
            if k.0 == key.0 && k.1 == key.1 && k.2.0 == key.2.0 {
                return Some(self.borrows.remove(i).1);
            }
            i = i + 1;
        }
        None
    }

    // -------------------------------------------------------------------------
    // Core request dispatch & shared query helpers
    // -------------------------------------------------------------------------

    pub(crate) fn complete(&mut self, queue: QueueId, request: RequestId, completion: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        // A transfer refused or failed before its task started has no span to end.
        let _ = self.traces_remove((queue, request));
        self.completions.push_back((queue, request, completion));
    }

    /// Takes one request of a queue pair and produces its completion: now,
    /// when its stamps are reached, or when its task ends.
    pub fn take(&mut self, queue: QueueId, id: RequestId, request: Request)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let result: Taken = match self.numbered(queue, id) {
            Err(cause) => Err(cause),
            Ok(()) => match request {
                Request::Attach { owner, group } => self.attach(queue, owner, group),
                Request::Detach { owner, after } => self.detach(queue, owner, &after),
                Request::Allocate {
                    owner,
                    class,
                    at,
                    count,
                    units,
                } => self.allocate(queue, owner, class, at, count, units),
                Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                } => self.pin(queue, owner, class, at, keys.as_slice()),
                Request::Release {
                    owner,
                    class,
                    at,
                    count,
                    after,
                } => self.release(queue, owner, class, at, count, &after),
                Request::Commit {
                    owner,
                    class,
                    at,
                    key,
                    tokens,
                    after,
                } => match self.committed(queue, owner, class, at, &after) {
                    Err(cause) => Err(cause),
                    Ok(block) => {
                        let commit = Deferred::Commit {
                            queue,
                            request: id,
                            owner,
                            class,
                            at,
                            block,
                            key,
                            tokens,
                            rest: Vec::new(),
                        };
                        self.defer(queue.0, after, commit);
                        Ok(None)
                    }
                },
                Request::Evict { keys } => Ok(Some(self.evict(keys.as_slice()))),
                Request::Victims { region, keys } => self.victims(queue, region, keys),
                Request::List => Ok(Some(self.list(queue.0))),
                Request::Resize { region, units } => self.resize(queue, region, units),
                Request::Tail { region, units } => self.tail(region, units),
                Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                } => self.clone_block(queue, id, owner, class, at, key),
                Request::Load {
                    owner,
                    class,
                    at,
                    keys,
                } => self.load(queue, id, owner, class, at, keys.as_slice()),
                Request::Store {
                    group,
                    keys,
                    tier: Medium::Remote,
                } => {
                    if self.groups_find(queue.0, group).is_none() {
                        Err(Cause::Group)
                    } else {
                        self.put(queue, id, keys.as_slice())
                    }
                }
                Request::Store { group, keys, tier } => {
                    self.store(queue, id, group, keys.as_slice(), tier)
                }
                Request::Save { owner, key, units } => self.save(queue, id, owner, key, units),
                Request::Restore { owner, key } => self.restore(queue, id, owner, key),
                Request::Finish { copy, ok, after } => self.finish(queue, id, copy, ok, after),
                Request::Lend {
                    owner,
                    lease,
                    after,
                } => self.lend(queue, id, owner, lease, after),
                Request::Import {
                    owner,
                    tables,
                    lender,
                    push,
                    transport,
                    trace,
                } => {
                    if trace != 0 {
                        self.traces_insert((queue, id), trace);
                    }
                    self.import(queue, id, owner, tables.as_slice(), (lender, push, transport))
                }
                Request::Prefetch {
                    group,
                    class,
                    units,
                    keys,
                    deadline,
                } => self.prefetch(queue, id, group, class, units, keys.as_slice(), deadline),
                Request::Replicate {
                    owner,
                    class,
                    at,
                    from,
                    group,
                    after,
                } => self.replicate(queue, id, (owner, class, at), from, group, after),
            },
        };
        match result {
            Ok(Some(completion)) => self.complete(queue, id, completion),
            Ok(None) => {}
            Err(cause) => self.complete(queue, id, Completion::Refused { cause }),
        }
        self.settle();
        self.settle_counts();
    }

    /// R1: a request's number is above every number its queue pair's
    /// requests had, and its queue pair is of an open session.
    fn numbered(&mut self, queue: QueueId, id: RequestId) -> Result<(), Cause>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        if self.sessions_find(queue.0).is_none() {
            return Err(Cause::Request);
        }
        match self.numbers_find(queue) {
            Some(idx) => {
                let (own_max, req_max) = self.numbers[idx].1;
                if id.0 <= req_max {
                    return Err(Cause::Request);
                }
                self.numbers.set(idx, (queue, (own_max, id.0)));
                Ok(())
            }
            None => {
                if id.0 == 0 {
                    return Err(Cause::Request);
                }
                self.numbers.push((queue, (0, id.0)));
                Ok(())
            }
        }
    }

    /// The owner a request names, which is its session's (R1).
    #[allow(dead_code)]
    pub(crate) fn owner(&self, client: ClientId, owner: OwnerId) -> Result<&Owner, Cause> {
        match self.owners_find(client, owner) {
            Some(idx) => Ok(&self.owners[idx].1),
            None => Err(Cause::Owner),
        }
    }

    /// As [`Self::owner`], for a request that a lent or importing owner refuses; returns the
    /// owner's index in `self.owners`.
    pub(crate) fn settled(&self, client: ClientId, owner: OwnerId) -> (res: Result<usize, Cause>)
        ensures
            match res {
                Ok(idx) => idx < self.owners@.len(),
                Err(_) => true,
            },
    {
        match self.owners_find(client, owner) {
            Some(idx) => {
                if self.owners[idx].1.moving {
                    Err(Cause::Owner)
                } else {
                    Ok(idx)
                }
            }
            None => Err(Cause::Owner),
        }
    }

    /// A class of a session (R1).
    pub(crate) fn class(&self, client: ClientId, class: u8) -> Result<&Class, Cause> {
        let idx = match self.classes_find(client) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let classes = &self.classes[idx].1;
        if (class as usize) < classes.len() {
            Ok(&classes[class as usize])
        } else {
            Err(Cause::Class)
        }
    }

    /// Whether positions `at .. at + count` of the owner's table of a class
    /// are free: they hold no entry, and no copy writes for them.
    pub(crate) fn free_positions(
        &self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
    ) -> (res: bool)
        ensures
            res ==> count <= u32::MAX - at,
    {
        if count > u32::MAX - at {
            return false;
        }
        let end = at + count;
        let oidx = match self.owners_find(client, owner) {
            Some(i) => i,
            None => return false,
        };
        let tables = &self.owners[oidx].1.tables;
        if (class as usize) >= tables.len() {
            return false;
        }
        if table_has_in_range(tables[class as usize].as_slice(), at, end) {
            return false;
        }
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                0 <= ci <= self.copies@.len(),
            decreases self.copies@.len() - ci,
        {
            if self.copies[ci].0.0.0 == client {
                let list = &self.copies[ci].1;
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    let hits = match list[cj].to {
                        Target::Owner {
                            owner: target,
                            class: of,
                            at: position,
                            ..
                        }
                        | Target::Import {
                            owner: target,
                            class: of,
                            at: position,
                        } => target.0 == owner.0 && of == class && position >= at && position < end,
                        _ => false,
                    };
                    if hits {
                        return false;
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        true
    }

    /// Whether a copy made by `maker`, an epoch on trial or none, may be used
    /// by the session (R8).
    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> bool {
        match maker {
            None => true,
            Some(m) => match self.sessions_find(client) {
                Some(idx) => self.sessions[idx].1 == m,
                None => false,
            },
        }
    }

    /// The visibility of a copy that the session's epoch makes: its own while
    /// it is on trial.
    pub(crate) fn made_by(&self, client: ClientId) -> Option<u64> {
        let sidx = self.sessions_find(client)?;
        let epoch = self.sessions[sidx].1;
        match self.trial_find(epoch) {
            Some(tidx) if !self.trial[tidx].1 => None,
            _ => Some(epoch),
        }
    }

    /// A group's device memory.
    pub(crate) fn memory(&self, client: ClientId, group: GroupId) -> Memories {
        match self.groups_find(client, group) {
            Some(idx) => Memories::one(self.groups[idx].1.memory),
            None => Memories::NONE,
        }
    }

    /// The memory in which a block's run in `region` lies, for a group whose
    /// memory is `own`.
    pub(crate) fn lies_in(&self, region: u8, own: Memories) -> Memories {
        if (region as usize) < self.regions.len() {
            match self.regions[region as usize].memory() {
                Some(m) => Memories::one(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memories in which runs in `regions` lie, for a group whose
    /// memory is `own`.
    pub(crate) fn spread(&self, regions: &[u8], own: Memories) -> Memories {
        let mut all = Memories::NONE;
        let mut i: usize = 0;
        while i < regions.len()
            invariant
                0 <= i <= regions@.len(),
            decreases regions@.len() - i,
        {
            all = all.union(self.lies_in(regions[i], own));
            i = i + 1;
        }
        all
    }

    /// The host parts a group copies a class with.
    pub(crate) fn parts(&self, client: ClientId, group: GroupId, class: u8) -> Memories {
        match self.groups_find(client, group) {
            Some(idx) => {
                let parts = &self.groups[idx].1.parts;
                if (class as usize) < parts.len() {
                    parts[class as usize]
                } else {
                    Memories::NONE
                }
            }
            None => Memories::NONE,
        }
    }

    /// The host parts `written` as a copy's response names them (`Completion::Copy::parts`): a
    /// bit for each host part the group copies the class with, in the order of their hosts'
    /// names and then their part indices, set where `written` holds it.
    pub(crate) fn stated_parts(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        written: Memories,
    ) -> u64 {
        let mut parts = self.parts(client, group, class).to_vec();
        // Insertion-sort `parts` by `self.memories[part]`.
        let n = parts.len();
        let mut i: usize = 1;
        while i < n
            invariant
                parts@.len() == n,
                1 <= i <= n || n == 0,
            decreases if n > i { n - i } else { 0 },
        {
            let mut j = i;
            while j > 0
                invariant
                    parts@.len() == n,
                    0 <= j <= i < n,
                decreases j,
            {
                let a = parts[j] as usize;
                let b = parts[j - 1] as usize;
                let lt = if a < self.memories.len() && b < self.memories.len() {
                    util::memory_desc_lt(&self.memories[a], &self.memories[b])
                } else {
                    a < b
                };
                if lt {
                    let prev = parts[j - 1];
                    let cur = parts[j];
                    parts.set(j - 1, cur);
                    parts.set(j, prev);
                    j = j - 1;
                } else {
                    break;
                }
            }
            i = i + 1;
        }
        let mut mask: u64 = 0;
        let mut k: usize = 0;
        while k < parts.len() && k < 64
            invariant
                0 <= k <= parts@.len(),
            decreases parts@.len() - k,
        {
            if written.meets(Memories::one(parts[k])) {
                mask = mask | (1u64 << (k as u64));
            }
            k = k + 1;
        }
        mask
    }

    /// R11: whether a group's owners may load or restore a host copy: it
    /// holds every host part the group copies the class with.
    pub(crate) fn loadable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        host_id: BlockId,
    ) -> bool {
        self.block_valid(host_id)
            .holds(self.parts(client, group, class))
    }

    /// The one device region of a group for a class whose blocks have one run.
    pub(crate) fn region(&self, client: ClientId, group: GroupId, class: u8) -> Result<u8, Cause> {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        let regs = &self.groups[gidx].1.regions;
        if (class as usize) < regs.len() && regs[class as usize].len() == 1 {
            Ok(regs[class as usize][0])
        } else {
            Err(Cause::Class)
        }
    }

    /// R1: every stamp names a group of the request's session.
    pub(crate) fn stamped(&self, client: ClientId, after: &Stamps) -> Result<(), Cause> {
        let mut i: usize = 0;
        while i < after.len()
            invariant
                0 <= i <= after@.len(),
            decreases after@.len() - i,
        {
            if self.groups_find(client, after[i].0).is_none() {
                return Err(Cause::Group);
            }
            i = i + 1;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Core request handlers
    // -------------------------------------------------------------------------

    fn attach(&mut self, queue: QueueId, owner: OwnerId, group: GroupId) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let client = queue.0;
        // R1: an owner number is taken once on its queue pair, and once in its session.
        let taken = match self.numbers_find(queue) {
            Some(idx) => self.numbers[idx].1.0,
            None => 0,
        };
        if owner.0 <= taken || self.owners_find(client, owner).is_some() {
            return Err(Cause::Owner);
        }
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        let slots = self.groups[gidx].1.slots;
        let (block_id, slot) = match self.take_row_and_alloc_block(slots) {
            Some(pair) => pair,
            None => return Ok(Some(Completion::Full { region: slots })),
        };
        let class_count = match self.classes_find(client) {
            Some(cidx) => self.classes[cidx].1.len(),
            None => 0,
        };
        let mut tables: Vec<Vec<(u32, Held)>> = Vec::with_capacity(class_count);
        let mut ci: usize = 0;
        while ci < class_count
            invariant
                0 <= ci <= class_count,
            decreases class_count - ci,
        {
            tables.push(Vec::new());
            ci = ci + 1;
        }
        self.owners.push((
            (client, owner),
            Owner {
                group,
                slot: block_id,
                tables,
                moving: false,
            },
        ));
        match self.numbers_find(queue) {
            Some(idx) => {
                let req_max = self.numbers[idx].1.1;
                self.numbers.set(idx, (queue, (owner.0, req_max)));
            }
            None => {
                self.numbers.push((queue, (owner.0, 0)));
            }
        }
        Ok(Some(Completion::Attached { slot }))
    }

    /// Holds `blocks` under every stamp of `after` that is not reached, then
    /// lets go of them: a block is reclaimed by the last reference (R3).
    fn retire(&mut self, client: ClientId, blocks: Vec<BlockId>, after: &Stamps)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut si: usize = 0;
        while si < after.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= si <= after@.len(),
            decreases after@.len() - si,
        {
            let group = after[si].0;
            let stamp = after[si].1;
            if let Some(gidx) = self.groups_find(client, group) {
                if self.groups[gidx].1.completed < stamp {
                    let mut bi: usize = 0;
                    while bi < blocks.len()
                        invariant
                            self.inv(),
                            self.now == old(self).now,
                            self.regions@.len() == old(self).regions@.len(),
                            gidx < self.groups@.len(),
                            0 <= bi <= blocks@.len(),
                        decreases blocks@.len() - bi,
                    {
                        self.retain_block(blocks[bi]);
                        bi = bi + 1;
                    }
                    let cloned = clone_vec_usize(&blocks);
                    let mut at: usize = 0;
                    let def_len = self.groups[gidx].1.deferred.len();
                    while at < def_len && self.groups[gidx].1.deferred[at].0 <= stamp
                        invariant
                            gidx < self.groups@.len(),
                            def_len == self.groups@[gidx as int].1.deferred@.len(),
                            0 <= at <= def_len,
                        decreases def_len - at,
                    {
                        at = at + 1;
                    }
                    let mut entry = (
                        (client, group),
                        Group::new(0, 0, Vec::new()),
                    );
                    self.groups.set_and_swap(gidx, &mut entry);
                    entry.1.deferred.insert(at, (stamp, Deferred::Release { blocks: cloned }));
                    self.groups.set_and_swap(gidx, &mut entry);
                }
            }
            si = si + 1;
        }
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            self.reclaim(blocks[bi]);
            bi = bi + 1;
        }
    }

    fn detach(&mut self, queue: QueueId, owner: OwnerId, after: &Stamps) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        if self.owners_find(queue.0, owner).is_none() {
            return Err(Cause::Owner);
        }
        if let Err(c) = self.stamped(queue.0, after) {
            return Err(c);
        }
        self.orphan(queue.0, owner);
        let found = match self.owners_remove(queue.0, owner) {
            Some(f) => f,
            None => return Err(Cause::Owner),
        };
        let blocks = self.disown_owner(found);
        self.retire(queue.0, blocks, after);
        Ok(Some(Completion::Done))
    }

    /// The copies that write for an owner about to go write for a target
    /// that is gone: what they write is no longer private by them.
    pub(crate) fn orphan(&mut self, client: ClientId, owner: OwnerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups@ == old(self).groups@,
    {
        let mut writes: Vec<BlockId> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.inv(),
                0 <= ci <= self.copies@.len(),
            decreases self.copies@.len() - ci,
        {
            if self.copies[ci].0.0.0 == client {
                let list = &self.copies[ci].1;
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        self.inv(),
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    let named = match list[cj].to {
                        Target::Owner { owner: target, .. }
                        | Target::Slot { owner: target }
                        | Target::Import { owner: target, .. } => target.0 == owner.0,
                        _ => false,
                    };
                    if named && self.live(client, &list[cj]) {
                        writes.push(list[cj].write);
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        let mut wi: usize = 0;
        while wi < writes.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= wi <= writes@.len(),
            decreases writes@.len() - wi,
        {
            self.disown_block(writes[wi]);
            self.touch(writes[wi]);
            wi = wi + 1;
        }
    }

    /// The keys whose copies in `region` are to be evicted, in the order the
    /// queue pair installed there, so that `blocks` runs of `size` units are
    /// free; none when the whole order would not make them fit.
    /// Any block in `skip` is treated as held (in addition to `refs != 1`).
    pub(crate) fn room(
        &self,
        queue: QueueId,
        region: u8,
        blocks: u32,
        size: u32,
        skip: &[BlockId],
    ) -> Option<Vec<Key>>
        requires
            self.inv(),
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || size == 0 {
            return None;
        }
        let found = &self.regions[r_idx];
        let free_slice = found.free_slice();
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(free_slice.len());
        let mut holds: u64 = 0;
        let mut fi: usize = 0;
        while fi < free_slice.len()
            invariant
                0 <= fi <= free_slice@.len(),
                size > 0,
            decreases free_slice@.len() - fi,
        {
            let f = free_slice[fi].first();
            let c = free_slice[fi].count();
            runs.push((f, c));
            holds = sat_add_u64(holds, (c / size) as u64);
            fi = fi + 1;
        }
        let mut keys: Vec<Key> = Vec::new();
        let mut seen: Vec<Key> = Vec::new();
        let order = found.order_for(queue);
        let mut oi: usize = 0;
        while oi < order.len() && holds < (blocks as u64)
            invariant
                self.inv(),
                util::keys_strictly_sorted(seen@),
                0 <= oi <= order@.len(),
                size > 0,
            decreases order@.len() - oi,
        {
            let key = order[oi];
            let bid_opt = match self.cache_find(&key) {
                Ok(cidx) => self.entry_copy_in_at(cidx, region),
                Err(_) => None,
            };
            if let Some(bid) = bid_opt {
                if self.block_refs(bid) == 1
                    && !contains_usize(skip, bid)
                    && insert_sorted_unique_key(&mut seen, key)
                {
                    if bid < self.blocks.len() {
                        if let Some(b) = &self.blocks[bid] {
                            let mut ri: usize = 0;
                            while ri < b.runs.len()
                                invariant
                                    0 <= ri <= b.runs@.len(),
                                    size > 0,
                                decreases b.runs@.len() - ri,
                            {
                                if b.runs[ri].region() == region {
                                    sim_insert_run(
                                        &mut runs,
                                        b.runs[ri].first(),
                                        b.runs[ri].count(),
                                        size,
                                        &mut holds,
                                    );
                                }
                                ri = ri + 1;
                            }
                        }
                    }
                    keys.push(key);
                }
            }
            oi = oi + 1;
        }
        if holds >= (blocks as u64) {
            Some(keys)
        } else {
            None
        }
    }

    /// Multi-size version of [`Self::room`], used by `BufferPool::import`.
    pub(crate) fn room_for(
        &self,
        queue: QueueId,
        region: u8,
        needs: &[(u32, u32)],
        skip: &[BlockId],
    ) -> Option<Vec<Key>>
        requires
            self.inv(),
    {
        let mut ni: usize = 0;
        while ni < needs.len()
            invariant
                0 <= ni <= needs@.len(),
            decreases needs@.len() - ni,
        {
            if needs[ni].1 == 0 {
                return None;
            }
            ni = ni + 1;
        }
        if needs.len() == 1 {
            return self.room(queue, region, needs[0].0, needs[0].1, skip);
        }
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return None;
        }
        let mut sorted: Vec<(u32, u32)> = Vec::new();
        let mut i: usize = 0;
        while i < needs.len()
            invariant
                0 <= i <= needs@.len(),
                forall|k: int| 0 <= k < sorted@.len() ==> sorted@[k].1 > 0,
            decreases needs@.len() - i,
        {
            if needs[i].0 > 0 && needs[i].1 > 0 {
                sorted.push(needs[i]);
            }
            i = i + 1;
        }
        // Sort `sorted` by descending `size` (`pair.1`).
        let sn = sorted.len();
        let mut si: usize = 1;
        while si < sn
            invariant
                sorted@.len() == sn,
                1 <= si <= sn || sn == 0,
                forall|k: int| 0 <= k < sorted@.len() ==> sorted@[k].1 > 0,
            decreases if sn > si { sn - si } else { 0 },
        {
            let mut sj = si;
            while sj > 0 && sorted[sj].1 > sorted[sj - 1].1
                invariant
                    sorted@.len() == sn,
                    0 <= sj <= si < sn,
                    forall|k: int| 0 <= k < sorted@.len() ==> sorted@[k].1 > 0,
                decreases sj,
            {
                let prev = sorted[sj - 1];
                let cur = sorted[sj];
                sorted.set(sj - 1, cur);
                sorted.set(sj, prev);
                sj = sj - 1;
            }
            si = si + 1;
        }
        let found = &self.regions[r_idx];
        let free_slice = found.free_slice();
        let mut runs: Vec<(u32, u32)> = Vec::with_capacity(free_slice.len());
        let mut fi: usize = 0;
        while fi < free_slice.len()
            invariant
                0 <= fi <= free_slice@.len(),
            decreases free_slice@.len() - fi,
        {
            runs.push((free_slice[fi].first(), free_slice[fi].count()));
            fi = fi + 1;
        }
        let mut keys: Vec<Key> = Vec::new();
        let mut seen: Vec<Key> = Vec::new();
        if sim_fits(runs.as_slice(), sorted.as_slice()) {
            return Some(keys);
        }
        let order = found.order_for(queue);
        let mut oi: usize = 0;
        let mut dummy_holds: u64 = 0;
        while oi < order.len()
            invariant
                self.inv(),
                util::keys_strictly_sorted(seen@),
                0 <= oi <= order@.len(),
                forall|k: int| 0 <= k < sorted@.len() ==> sorted@[k].1 > 0,
            decreases order@.len() - oi,
        {
            let key = order[oi];
            let bid_opt = match self.cache_find(&key) {
                Ok(cidx) => self.entry_copy_in_at(cidx, region),
                Err(_) => None,
            };
            if let Some(bid) = bid_opt {
                if self.block_refs(bid) == 1
                    && !contains_usize(skip, bid)
                    && insert_sorted_unique_key(&mut seen, key)
                {
                    if bid < self.blocks.len() {
                        if let Some(b) = &self.blocks[bid] {
                            let mut ri: usize = 0;
                            while ri < b.runs.len()
                                invariant
                                    0 <= ri <= b.runs@.len(),
                                decreases b.runs@.len() - ri,
                            {
                                if b.runs[ri].region() == region {
                                    sim_insert_run(
                                        &mut runs,
                                        b.runs[ri].first(),
                                        b.runs[ri].count(),
                                        1,
                                        &mut dummy_holds,
                                    );
                                }
                                ri = ri + 1;
                            }
                        }
                    }
                    keys.push(key);
                    if sim_fits(runs.as_slice(), sorted.as_slice()) {
                        return Some(keys);
                    }
                }
            }
            oi = oi + 1;
        }
        None
    }

    /// Removes a key's copy in a region from the cache when nothing else
    /// holds it, and reclaims it. Returns whether it left.
    pub(crate) fn evict_in(&mut self, key: &Key, region: u8) -> bool
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let cidx = match self.cache_find(key) {
            Ok(i) => i,
            Err(_) => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.cache[cidx].1.device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                cidx < self.cache@.len(),
                dev_len == self.cache@[cidx as int].1.device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache@[cidx as int].1.device@.len(),
                    None => true,
                },
            decreases dev_len - i,
        {
            let bid = self.cache[cidx].1.device[i].0;
            if self.block_region(bid) == region && self.block_refs(bid) == 1 {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_evict = if dev_at.is_none() {
            match self.cache[cidx].1.host {
                Some((hid, _, _)) => self.block_region(hid) == region && self.block_refs(hid) == 1,
                None => false,
            }
        } else {
            false
        };
        if dev_at.is_none() && !host_evict {
            return false;
        }
        // Mutate cache entry via `set_and_swap` to avoid double-borrowing `self.cache`.
        let ghost old_cache = self.cache@;
        let mut pair = (
            *key,
            Entry {
                class: 0,
                device: Vec::new(),
                host: None,
                tokens: 0,
                remote: false,
            },
        );
        self.cache.set_and_swap(cidx, &mut pair);
        let left: BlockId = match dev_at {
            Some(at) => pair.1.device.remove(at).0,
            None => match pair.1.host.take() {
                Some((hid, _, _)) => hid,
                None => {
                    self.cache.set_and_swap(cidx, &mut pair);
                    return false;
                }
            },
        };
        let empty = pair.1.device.len() == 0 && pair.1.host.is_none() && !pair.1.remote;
        self.cache.set_and_swap(cidx, &mut pair);
        if empty {
            let _ = self.cache.remove(cidx);
            proof {
                assert(cache_strictly_sorted(self.cache@)) by {
                    assert forall|a: int, b: int|
                        0 <= a < b < self.cache@.len()
                        implies key_lt_spec(self.cache@[a].0, self.cache@[b].0)
                    by {
                        let oa = if a < cidx as int { a } else { a + 1 };
                        let ob = if b < cidx as int { b } else { b + 1 };
                        assert(self.cache@[a].0 == old_cache[oa].0);
                        assert(self.cache@[b].0 == old_cache[ob].0);
                    };
                };
            }
        } else {
            proof {
                assert(cache_strictly_sorted(self.cache@)) by {
                    assert forall|a: int, b: int|
                        0 <= a < b < self.cache@.len()
                        implies key_lt_spec(self.cache@[a].0, self.cache@[b].0)
                    by {
                        assert(self.cache@[a].0 == old_cache[a].0);
                        assert(self.cache@[b].0 == old_cache[b].0);
                    };
                };
            }
        }
        self.set_block_cached(left, None);
        self.reclaim(left);
        true
    }

    /// Takes `count` blocks of `size` units from a region, evicting `keys`
    /// first: what [`Self::room`] found to make them fit.
    pub(crate) fn obtain(
        &mut self,
        region: u8,
        class: u8,
        count: u32,
        size: u32,
        keys: &[Key],
        valid: Validity,
    ) -> Vec<BlockId>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= ki <= keys@.len(),
            decreases keys@.len() - ki,
        {
            let _ = self.evict_in(&keys[ki], region);
            ki = ki + 1;
        }
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut n: u32 = 0;
        while n < count
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= n <= count,
            decreases count - n,
        {
            match self.take_and_alloc_block(region, class, size, valid, 0) {
                Some(bid) => blocks.push(bid),
                None => break,
            }
            n = n + 1;
        }
        blocks
    }

    fn allocate(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
        units: u32,
    ) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners[idx].1.group,
            Err(c) => return Err(c),
        };
        let class_units = match self.class(client, class) {
            Ok(c) => c.units,
            Err(e) => return Err(e),
        };
        // R1: a sized class states its size, and no other does.
        let size = if class_units == 0 && units > 0 {
            units
        } else if class_units > 0 && units == 0 {
            class_units
        } else {
            return Err(Cause::Size);
        };
        if count == 0 || !self.free_positions(client, owner, class, at, count) {
            return Err(Cause::Position);
        }
        let regions: Vec<u8> = match self.groups_find(client, group) {
            Some(gidx) => {
                let regs = &self.groups[gidx].1.regions;
                if (class as usize) < regs.len() {
                    clone_vec_u8(&regs[class as usize])
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        if regions.len() == 0 {
            return Err(Cause::Class);
        }
        // All or none: every region must have room before any is touched.
        let empty_skip: Vec<BlockId> = Vec::new();
        let mut evictions: Vec<Vec<Key>> = Vec::with_capacity(regions.len());
        let mut ri: usize = 0;
        while ri < regions.len()
            invariant
                self.inv(),
                0 <= ri <= regions@.len(),
                evictions@.len() == ri,
            decreases regions@.len() - ri,
        {
            match self.room(queue, regions[ri], count, size, empty_skip.as_slice()) {
                Some(keys) => evictions.push(keys),
                None => return Ok(Some(Completion::Full { region: regions[ri] })),
            }
            ri = ri + 1;
        }

        let spread = self.spread(regions.as_slice(), self.memory(client, group));
        let valid = Validity::In(if spread.count() == 1 {
            spread
        } else {
            Memories::NONE
        });

        let mut block_ids: Vec<BlockId> = Vec::with_capacity(count as usize);
        let mut bi: u32 = 0;
        while bi < count
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= bi <= count,
                block_ids@.len() == bi as int,
            decreases count - bi,
        {
            let bid = self.alloc_empty_block(Some(class), valid, 1);
            block_ids.push(bid);
            bi = bi + 1;
        }

        let mut evicted: Vec<Key> = Vec::new();
        let mut rj: usize = 0;
        while rj < regions.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                evictions@.len() == regions@.len(),
                0 <= rj <= regions@.len(),
            decreases regions@.len() - rj,
        {
            let region = regions[rj];
            let keys = &evictions[rj];
            let mut ki: usize = 0;
            while ki < keys.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@ == old(self).groups@,
                    0 <= ki <= keys@.len(),
                decreases keys@.len() - ki,
            {
                let _ = self.evict_in(&keys[ki], region);
                evicted.push(keys[ki]);
                ki = ki + 1;
            }
            let mut bk: usize = 0;
            while bk < block_ids.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@ == old(self).groups@,
                    0 <= bk <= block_ids@.len(),
                decreases block_ids@.len() - bk,
            {
                let _ = self.take_and_append_run(block_ids[bk], region, size);
                bk = bk + 1;
            }
            rj = rj + 1;
        }

        let mut runs: Vec<crate::storage::Run> = Vec::new();
        let mut bl: usize = 0;
        while bl < block_ids.len()
            invariant
                0 <= bl <= block_ids@.len(),
            decreases block_ids@.len() - bl,
        {
            let st = self.block_stated(block_ids[bl]);
            let mut si: usize = 0;
            while si < st.len()
                invariant
                    0 <= si <= st@.len(),
                decreases st@.len() - si,
            {
                runs.push(st[si]);
                si = si + 1;
            }
            bl = bl + 1;
        }

        if let Some(oidx) = self.owners_find(client, owner) {
            let mut pair = (
                (client, owner),
                Owner {
                    group,
                    slot: 0,
                    tables: Vec::new(),
                    moving: false,
                },
            );
            self.owners.set_and_swap(oidx, &mut pair);
            if (class as usize) < pair.1.tables.len() {
                let mut pos_off: usize = 0;
                while pos_off < block_ids.len()
                    invariant
                        (class as usize) < pair.1.tables@.len(),
                        0 <= pos_off <= block_ids@.len(),
                        block_ids@.len() == count as int,
                        count <= u32::MAX - at,
                    decreases block_ids@.len() - pos_off,
                {
                    let pos = at + (pos_off as u32);
                    let _ = table_insert(
                        &mut pair.1.tables[class as usize],
                        pos,
                        Held::Private(block_ids[pos_off]),
                    );
                    pos_off = pos_off + 1;
                }
            }
            self.owners.set_and_swap(oidx, &mut pair);
        }

        Ok(Some(Completion::Allocated { runs, evicted }))
    }

    /// The device copy of a key that a group of a session may use.
    pub(crate) fn usable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        key: &Key,
    ) -> Option<BlockId>
        requires
            self.inv(),
    {
        let region = match self.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return None,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        let entry = self.cache_get(key)?;
        if entry.class != class {
            return None;
        }
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (bid, maker) = entry.device[i];
            if self.block_region(bid) == region
                && self.block_valid(bid).meets(memory)
                && self.visible(maker, client)
            {
                return Some(bid);
            }
            i = i + 1;
        }
        None
    }

    fn pin(&mut self, queue: QueueId, owner: OwnerId, class: u8, at: u32, keys: &[Key]) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners[idx].1.group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.class(client, class) {
            return Err(c);
        }
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                0 <= ki <= keys@.len(),
                blocks@.len() == ki,
            decreases keys@.len() - ki,
        {
            match self.usable(client, group, class, &keys[ki]) {
                Some(bid) => {
                    blocks.push(bid);
                    ki = ki + 1;
                }
                None => break,
            }
        }
        if blocks.len() > (u32::MAX as usize)
            || !self.free_positions(client, owner, class, at, blocks.len() as u32)
        {
            return Err(Cause::Position);
        }

        let mut host: u32 = 0;
        let mut hi: usize = blocks.len();
        while hi < keys.len()
            invariant
                self.inv(),
                0 <= hi <= keys@.len(),
            decreases keys@.len() - hi,
        {
            let ok = match self.cache_get(&keys[hi]) {
                Some(entry) => match entry.host {
                    Some((hid, maker, _)) => {
                        self.visible(maker, client) && self.loadable(client, group, class, hid)
                    }
                    None => false,
                },
                None => false,
            };
            if !ok {
                break;
            }
            host = sat_add_u32(host, 1);
            hi = hi + 1;
        }

        let mut stated: Vec<Vec<crate::storage::Run>> = Vec::with_capacity(blocks.len());
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= bi <= blocks@.len(),
            decreases blocks@.len() - bi,
        {
            let bid = blocks[bi];
            stated.push(self.block_stated(bid));
            self.retain_block(bid);
            self.touch(bid);
            bi = bi + 1;
        }

        if let Some(oidx) = self.owners_find(client, owner) {
            let mut pair = (
                (client, owner),
                Owner {
                    group,
                    slot: 0,
                    tables: Vec::new(),
                    moving: false,
                },
            );
            self.owners.set_and_swap(oidx, &mut pair);
            if (class as usize) < pair.1.tables.len() {
                let mut pos_off: usize = 0;
                while pos_off < blocks.len()
                    invariant
                        (class as usize) < pair.1.tables@.len(),
                        0 <= pos_off <= blocks@.len(),
                    decreases blocks@.len() - pos_off,
                {
                    if (pos_off as u64) <= (u32::MAX as u64) - (at as u64) {
                        let pos = at + (pos_off as u32);
                        let _ = table_insert(
                            &mut pair.1.tables[class as usize],
                            pos,
                            Held::Shared(blocks[pos_off]),
                        );
                    }
                    pos_off = pos_off + 1;
                }
            }
            self.owners.set_and_swap(oidx, &mut pair);
        }

        Ok(Some(Completion::Pinned {
            blocks: stated,
            host,
        }))
    }

    fn release(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
        after: &Stamps,
    ) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        if let Err(c) = self.settled(client, owner) {
            return Err(c);
        }
        if let Err(c) = self.class(client, class) {
            return Err(c);
        }
        if let Err(c) = self.stamped(client, after) {
            return Err(c);
        }
        if count == 0 || count > u32::MAX - at {
            return Err(Cause::Position);
        }
        let end = at + count;
        let oidx = match self.owners_find(client, owner) {
            Some(i) => i,
            None => return Err(Cause::Owner),
        };
        if (class as usize) >= self.owners[oidx].1.tables.len() {
            return Err(Cause::Position);
        }
        if table_count_in_range(self.owners[oidx].1.tables[class as usize].as_slice(), at, end)
            != count
        {
            return Err(Cause::Position);
        }

        let mut removed: Vec<Held> = Vec::with_capacity(count as usize);
        let mut pair = (
            (client, owner),
            Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            },
        );
        self.owners.set_and_swap(oidx, &mut pair);
        if (class as usize) < pair.1.tables.len() {
            let mut pos = at;
            while pos < end
                invariant
                    (class as usize) < pair.1.tables@.len(),
                    at <= pos <= end,
                decreases end - pos,
            {
                if let Some(held) = table_remove(&mut pair.1.tables[class as usize], pos) {
                    removed.push(held);
                }
                pos = pos + 1;
            }
        }
        self.owners.set_and_swap(oidx, &mut pair);

        let mut blocks: Vec<BlockId> = Vec::with_capacity(removed.len());
        let mut i: usize = 0;
        while i < removed.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= removed@.len(),
            decreases removed@.len() - i,
        {
            let h = removed[i];
            let bid = h.block_id();
            if h.is_private() {
                self.disown_block(bid);
            }
            blocks.push(bid);
            i = i + 1;
        }
        self.retire(client, blocks, after);
        Ok(Some(Completion::Done))
    }

    /// The private block a `Commit` names (R1): its owner's, at a position
    /// no commit waits for, with one run.
    fn committed(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        after: &Stamps,
    ) -> Result<BlockId, Cause>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        if let Err(c) = self.settled(queue.0, owner) {
            return Err(c);
        }
        if let Err(c) = self.class(queue.0, class) {
            return Err(c);
        }
        if let Err(c) = self.stamped(queue.0, after) {
            return Err(c);
        }
        let oidx = match self.owners_find(queue.0, owner) {
            Some(i) => i,
            None => return Err(Cause::Owner),
        };
        if (class as usize) >= self.owners[oidx].1.tables.len() {
            return Err(Cause::Position);
        }
        let bid = match table_get(self.owners[oidx].1.tables[class as usize].as_slice(), at) {
            Some(Held::Private(id)) => id,
            _ => return Err(Cause::Position),
        };
        // A position whose commit waits is not committed again.
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups@ == old(self).groups@,
                0 <= gi <= self.groups@.len(),
            decreases self.groups@.len() - gi,
        {
            let deferred = &self.groups[gi].1.deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@ == old(self).regions@,
                    self.groups@ == old(self).groups@,
                    0 <= di <= deferred@.len(),
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit {
                    queue: of,
                    owner: other,
                    class: kind,
                    at: position,
                    ..
                } = &deferred[di].1
                {
                    if of.0 == queue.0 && other.0 == owner.0 && *kind == class && *position == at {
                        return Err(Cause::Position);
                    }
                }
                di = di + 1;
            }
            gi = gi + 1;
        }
        if self.block_runs_len(bid) != 1 {
            return Err(Cause::Class);
        }
        // The waiting commit makes the block private too, whatever its owner does meanwhile (R6).
        self.own_block(bid);
        self.retain_block(bid);
        Ok(bid)
    }

    /// R3: queues `work` under the first stamp of `after_in` that is not
    /// reached, with the stamps after it as its `rest`; when every stamp is
    /// reached the work takes effect.
    pub(crate) fn defer(&mut self, client: ClientId, after_in: Stamps, work: Deferred)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups@)
                <= groups_deferred_weight(old(self).groups@) + after_in@.len() + 1,
            after_in@.len() > 0 ==> groups_deferred_weight(final(self).groups@)
                < groups_deferred_weight(old(self).groups@) + after_in@.len() + 1,
    {
        let mut after = after_in;
        while after.len() > 0
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                after@.len() <= after_in@.len(),
            decreases after@.len(),
        {
            if let Some((group, stamp)) = after.pop() {
                if let Some(gidx) = self.groups_find(client, group) {
                    if self.groups[gidx].1.completed < stamp {
                        let mut at: usize = 0;
                        let def_len = self.groups[gidx].1.deferred.len();
                        while at < def_len && self.groups[gidx].1.deferred[at].0 <= stamp
                            invariant
                                self.inv(),
                                self.now == old(self).now,
                                self.regions@ == old(self).regions@,
                                self.groups@ == old(self).groups@,
                                after@.len() < after_in@.len(),
                                gidx < self.groups@.len(),
                                def_len == self.groups@[gidx as int].1.deferred@.len(),
                                0 <= at <= def_len,
                            decreases def_len - at,
                        {
                            at = at + 1;
                        }
                        let work_set = match work {
                            Deferred::Commit {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                key,
                                tokens,
                                ..
                            } => Deferred::Commit {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                key,
                                tokens,
                                rest: after,
                            },
                            Deferred::Lend {
                                queue,
                                request,
                                owner,
                                lease,
                                ..
                            } => Deferred::Lend {
                                queue,
                                request,
                                owner,
                                lease,
                                rest: after,
                            },
                            Deferred::Finish {
                                queue,
                                request,
                                copy,
                                ok,
                                ..
                            } => Deferred::Finish {
                                queue,
                                request,
                                copy,
                                ok,
                                rest: after,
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
                                ..
                            } => Deferred::Replicate {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                from,
                                to,
                                rest: after,
                            },
                            Deferred::Release { blocks } => Deferred::Release { blocks },
                        };
                        let ghost pre_groups = self.groups@;
                        let ghost pre_def = self.groups@[gidx as int].1.deferred@;
                        let mut entry = ((client, group), Group::new(0, 0, Vec::new()));
                        self.groups.set_and_swap(gidx, &mut entry);
                        let ghost w_weight = deferred_work_weight(work_set);
                        entry.1.deferred.insert(at, (stamp, work_set));
                        let ghost new_entry = entry;
                        self.groups.set_and_swap(gidx, &mut entry);
                        proof {
                            assert(self.groups@ =~= pre_groups.update(gidx as int, new_entry));
                            assert(new_entry.1.deferred@ =~= pre_def.insert(at as int, (stamp, work_set)));
                            lemma_deferred_list_weight_insert(pre_def, at as int, (stamp, work_set));
                            assert(deferred_list_weight(new_entry.1.deferred@)
                                == deferred_list_weight(pre_def) + w_weight);
                            lemma_groups_weight_update(pre_groups, gidx as int, new_entry);
                            assert(w_weight <= after_in@.len());
                            assert(groups_deferred_weight(self.groups@)
                                == groups_deferred_weight(old(self).groups@) + w_weight);
                        }
                        return;
                    }
                }
            }
        }
        // Every stamp is reached: clear `rest` on `work` before running `effect`
        // so that if `Replicate` waits again its weight is 1.
        let cleared = match work {
            Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                ..
            } => Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                rest: Vec::new(),
            },
            other => other,
        };
        if let Some(waits) = self.effect(client, cleared) {
            self.wait(client, waits);
        }
    }

    /// Queues a crossing that is due and waits for a copy to end, under stamp 0 of the group
    /// it copies to.
    fn wait(&mut self, client: ClientId, work: Deferred)
        requires
            old(self).inv(),
            deferred_work_weight(work) == 1,
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups@)
                <= groups_deferred_weight(old(self).groups@) + 1,
    {
        let to = match &work {
            Deferred::Replicate { to, .. } => *to,
            _ => return,
        };
        if let Some(gidx) = self.groups_find(client, to) {
            let ghost pre_groups = self.groups@;
            let ghost pre_def = self.groups@[gidx as int].1.deferred@;
            let mut entry = ((client, to), Group::new(0, 0, Vec::new()));
            self.groups.set_and_swap(gidx, &mut entry);
            entry.1.deferred.insert(0, (0, work));
            let ghost new_entry = entry;
            self.groups.set_and_swap(gidx, &mut entry);
            proof {
                assert(self.groups@ =~= pre_groups.update(gidx as int, new_entry));
                assert(new_entry.1.deferred@ =~= pre_def.insert(0, (0u64, work)));
                lemma_deferred_list_weight_insert(pre_def, 0, (0u64, work));
                lemma_groups_weight_update(pre_groups, gidx as int, new_entry);
            }
        }
    }

    /// Records what a group's workers wrote into its `completed` word.
    pub fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(gidx) = self.groups_find(client, group) {
            if completed > self.groups[gidx].1.completed {
                let mut entry = ((client, group), Group::new(0, 0, Vec::new()));
                self.groups.set_and_swap(gidx, &mut entry);
                entry.1.completed = completed;
                self.groups.set_and_swap(gidx, &mut entry);
                self.settle();
                self.settle_counts();
            }
        }
    }

    /// Does the deferred work whose stamps are reached, until none is left
    /// that can go on: work that ends a copy lets a waiting crossing start.
    pub(crate) fn settle(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        self.settle_loop();
    }

    fn settle_loop(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut keep_going = true;
        while keep_going
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases groups_deferred_weight(self.groups@), if keep_going { 1int } else { 0int },
        {
            let ghost start_weight = groups_deferred_weight(self.groups@);
            let ghost n_groups = self.groups@.len();
            let mut due: Vec<(ClientId, Deferred)> = Vec::new();
            let mut gi: usize = 0;
            while gi < self.groups.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@.len() == n_groups,
                    0 <= gi <= n_groups,
                    groups_deferred_weight(self.groups@) + due_list_weight(due@) == start_weight,
                decreases n_groups - gi,
            {
                let client = self.groups[gi].0.0;
                let completed = self.groups[gi].1.completed;
                while self.groups[gi].1.deferred.len() > 0
                    && self.groups[gi].1.deferred[0].0 <= completed
                    invariant
                        self.inv(),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups@.len() == n_groups,
                        gi < n_groups,
                        groups_deferred_weight(self.groups@) + due_list_weight(due@) == start_weight,
                    decreases self.groups@[gi as int].1.deferred@.len(),
                {
                    let ghost pre_groups = self.groups@;
                    let ghost pre_def = self.groups@[gi as int].1.deferred@;
                    let ghost pre_due = due@;
                    let mut entry = ((client, GroupId(0)), Group::new(0, 0, Vec::new()));
                    self.groups.set_and_swap(gi, &mut entry);
                    let popped = entry.1.deferred.remove(0);
                    let ghost new_entry = entry;
                    self.groups.set_and_swap(gi, &mut entry);
                    due.push((client, popped.1));
                    proof {
                        assert(self.groups@ =~= pre_groups.update(gi as int, new_entry));
                        assert(new_entry.1.deferred@ =~= pre_def.remove(0));
                        lemma_deferred_list_weight_remove(pre_def, 0);
                        lemma_groups_weight_update(pre_groups, gi as int, new_entry);
                        assert(due@.drop_last() =~= pre_due);
                        assert(due@.last().1 == popped.1);
                    }
                }
                gi = gi + 1;
            }

            let mut progress = false;
            while due.len() > 0
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    groups_deferred_weight(self.groups@) + due_list_weight(due@) <= start_weight,
                    progress ==> groups_deferred_weight(self.groups@) + due_list_weight(due@) < start_weight,
                decreases due@.len(),
            {
                let ghost pre_due = due@;
                let ghost pre_w = groups_deferred_weight(self.groups@);
                let (client, work) = due.remove(0);
                proof {
                    lemma_due_list_weight_remove_zero(pre_due);
                }
                let rest: Stamps = match &work {
                    Deferred::Commit { rest, .. }
                    | Deferred::Lend { rest, .. }
                    | Deferred::Finish { rest, .. }
                    | Deferred::Replicate { rest, .. } => clone_stamps(rest),
                    Deferred::Release { .. } => Vec::new(),
                };
                if rest.len() > 0 {
                    // The stamp of one group is reached: on to the next.
                    self.defer(client, rest, work);
                    progress = true;
                } else {
                    match self.effect(client, work) {
                        Some(waits) => {
                            self.wait(client, waits);
                        }
                        None => {
                            progress = true;
                        }
                    }
                }
            }
            keep_going = progress;
        }
    }

    /// Deferred work takes effect: every stamp it waited for is reached.
    /// Returns a crossing that cannot start yet (with `rest` empty, weight 1).
    fn effect(&mut self, client: ClientId, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
            match res {
                Some(w) => deferred_work_weight(w) == 1,
                None => true,
            },
    {
        match work {
            Deferred::Release { blocks } => {
                let mut i: usize = 0;
                while i < blocks.len()
                    invariant
                        self.inv(),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups@ == old(self).groups@,
                        0 <= i <= blocks@.len(),
                    decreases blocks@.len() - i,
                {
                    self.reclaim(blocks[i]);
                    i = i + 1;
                }
                None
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
                ..
            } => {
                let completion = self.share(client, owner, class, at, block, key, tokens);
                self.complete(queue, request, completion);
                None
            }
            Deferred::Finish {
                queue,
                request,
                copy,
                ok,
                ..
            } => {
                let completion = self.finished(queue, copy, ok);
                self.complete(queue, request, completion);
                None
            }
            Deferred::Lend {
                queue,
                request,
                owner,
                lease,
                ..
            } => {
                self.lent(queue, request, owner, lease);
                None
            }
            Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                ..
            } => {
                let clean = Deferred::Replicate {
                    queue,
                    request,
                    owner,
                    class,
                    at,
                    block,
                    from,
                    to,
                    rest: Vec::new(),
                };
                self.cross(clean)
            }
        }
    }

    /// A commit takes effect: the private block becomes shared under its key.
    #[allow(clippy::too_many_arguments)]
    fn share(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        key: Key,
        tokens: u16,
    ) -> Completion
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let region = self.block_region(block);
        let cached = match self.cache_find(&key) {
            Ok(cidx) => {
                self.cache[cidx].1.class != class || self.entry_copy_in_at(cidx, region).is_some()
            }
            Err(_) => false,
        };
        // The commit's reference passes to the entry, or is let go.
        self.disown_block(block);
        // R4: a key that is cached keeps its block; this one stays private.
        if cached {
            self.reclaim(block);
            return Completion::Duplicate;
        }
        // R6: the owner keeps a pin only if its table still holds the block at the position.
        if let Some(oidx) = self.owners_find(client, owner) {
            let mut matched = false;
            if (class as usize) < self.owners[oidx].1.tables.len() {
                if let Some(Held::Private(other)) =
                    table_get(self.owners[oidx].1.tables[class as usize].as_slice(), at)
                {
                    if other == block {
                        matched = true;
                    }
                }
            }
            if matched {
                self.disown_block(block);
                let mut pair = (
                    (client, owner),
                    Owner {
                        group: GroupId(0),
                        slot: 0,
                        tables: Vec::new(),
                        moving: false,
                    },
                );
                self.owners.set_and_swap(oidx, &mut pair);
                if (class as usize) < pair.1.tables.len() {
                    let _ = table_insert(
                        &mut pair.1.tables[class as usize],
                        at,
                        Held::Shared(block),
                    );
                }
                self.owners.set_and_swap(oidx, &mut pair);
            }
        }
        self.set_block_cached(block, Some(key));
        self.touch(block);
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        let mut entry = (
            key,
            Entry {
                class,
                device: Vec::new(),
                host: None,
                tokens,
                remote: false,
            },
        );
        self.cache.set_and_swap(cidx, &mut entry);
        entry.1.device.push((block, maker));
        self.cache.set_and_swap(cidx, &mut entry);
        Completion::Committed
    }

    fn evict(&mut self, keys: &[Key]) -> Completion
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let mut evicted: Vec<Key> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups@ == old(self).groups@,
                0 <= ki <= keys@.len(),
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let mut regions: Vec<u8> = Vec::new();
            if let Some(entry) = self.cache_get(&key) {
                let mut di: usize = 0;
                while di < entry.device.len()
                    invariant
                        0 <= di <= entry.device@.len(),
                    decreases entry.device@.len() - di,
                {
                    regions.push(self.block_region(entry.device[di].0));
                    di = di + 1;
                }
            }
            let mut any = false;
            let mut ri: usize = 0;
            while ri < regions.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@ == old(self).groups@,
                    0 <= ri <= regions@.len(),
                decreases regions@.len() - ri,
            {
                if self.evict_in(&key, regions[ri]) {
                    any = true;
                }
                ri = ri + 1;
            }
            if any {
                evicted.push(key);
            }
            ki = ki + 1;
        }
        Completion::Evicted { keys: evicted }
    }

    fn victims(&mut self, queue: QueueId, region: u8, keys: Vec<Key>) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return Err(Cause::Class);
        }
        let distinct = sort_dedup_keys(keys.as_slice());
        let mut units: u32 = 0;
        let mut i: usize = 0;
        while i < distinct.len()
            invariant
                self.inv(),
                0 <= i <= distinct@.len(),
            decreases distinct@.len() - i,
        {
            if let Ok(cidx) = self.cache_find(&distinct[i]) {
                if let Some(bid) = self.entry_copy_in_at(cidx, region) {
                    if matches!(self.block_counted(bid), Capacity::Evictable(_)) {
                        units = sat_add_u32(units, self.block_units(bid));
                    }
                }
            }
            i = i + 1;
        }
        self.regions[r_idx].install(queue, keys, units);
        Ok(Some(Completion::Done))
    }

    fn list(&self, client: ClientId) -> Completion
        requires
            self.inv(),
    {
        let mut groups: Vec<(GroupId, Groups)> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                0 <= gi <= self.groups@.len(),
            decreases self.groups@.len() - gi,
        {
            if self.groups[gi].0.0 == client {
                let g = self.groups[gi].0.1;
                groups.push((g, group_bit(g)));
            }
            gi = gi + 1;
        }

        let mut place: Vec<(Key, usize)> = Vec::new();
        let mut ri: usize = 0;
        while ri < self.regions.len()
            invariant
                self.inv(),
                util::key_pairs_strictly_sorted(place@),
                0 <= ri <= self.regions@.len(),
            decreases self.regions@.len() - ri,
        {
            self.regions[ri].record_eviction_order_sorted(&mut place);
            ri = ri + 1;
        }

        let mut ranked: Vec<(usize, (Key, u8, u16, u8, Groups, Groups))> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.cache.len()
            invariant
                self.inv(),
                util::key_pairs_strictly_sorted(place@),
                0 <= ci <= self.cache@.len(),
            decreases self.cache@.len() - ci,
        {
            let key = self.cache[ci].0;
            let entry = &self.cache[ci].1;
            let mut held: Groups = 0;
            let mut j: usize = 0;
            while j < groups.len()
                invariant
                    self.inv(),
                    0 <= j <= groups@.len(),
                decreases groups@.len() - j,
            {
                if self.usable(client, groups[j].0, entry.class, &key).is_some() {
                    held = held | groups[j].1;
                }
                j = j + 1;
            }
            let host_opt = match entry.host {
                Some((hid, maker, _)) if self.visible(maker, client) => Some(hid),
                _ => None,
            };
            let mut hosts: Groups = 0;
            if let Some(hid) = host_opt {
                let mut k: usize = 0;
                while k < groups.len()
                    invariant
                        self.inv(),
                        0 <= k <= groups@.len(),
                    decreases groups@.len() - k,
                {
                    if self.loadable(client, groups[k].0, entry.class, hid) {
                        hosts = hosts | groups[k].1;
                    }
                    k = k + 1;
                }
            }
            let t0: u8 = if held != 0 { 1 } else { 0 };
            let t1: u8 = if host_opt.is_some() { 2 } else { 0 };
            let t2: u8 = if entry.remote { 4 } else { 0 };
            let tiers: u8 = t0 | t1 | t2;
            if tiers != 0 {
                let at = lookup_place_sorted(place.as_slice(), &key);
                ranked.push((at, (key, entry.class, entry.tokens, tiers, held, hosts)));
            }
            ci = ci + 1;
        }

        sort_listing_entries(&mut ranked);
        let mut keys: Vec<(Key, u8, u16, u8, Groups, Groups)> = Vec::with_capacity(ranked.len());
        let mut r: usize = 0;
        while r < ranked.len()
            invariant
                0 <= r <= ranked@.len(),
            decreases ranked@.len() - r,
        {
            keys.push(ranked[r].1);
            r = r + 1;
        }
        Completion::Listing { keys }
    }

    fn tail(&self, region: u8, units: u32) -> Taken
        requires
            self.inv(),
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return Err(Cause::Class);
        }
        let end = self.regions[r_idx].tail_of(units);
        let mut keys: Vec<Key> = Vec::new();
        let mut i: usize = 0;
        while i < self.cache.len()
            invariant
                self.inv(),
                0 <= i <= self.cache@.len(),
            decreases self.cache@.len() - i,
        {
            let key = self.cache[i].0;
            if self.lies_past(&key, region, end) {
                keys.push(key);
            }
            i = i + 1;
        }
        // `self.cache` is strictly sorted by `Key`, so `keys` is already sorted.
        Ok(Some(Completion::Tail { keys }))
    }

    /// Whether the copy of `key` in region `region` has a unit at or past `end`.
    fn lies_past(&self, key: &Key, region: u8, end: u32) -> bool
        requires
            self.inv(),
    {
        let bid = match self.cache_find(key) {
            Ok(cidx) => match self.entry_copy_in_at(cidx, region) {
                Some(b) => b,
                None => return false,
            },
            Err(_) => return false,
        };
        self.block_lies_past(bid, region, end)
    }

    fn resize(&mut self, queue: QueueId, region: u8, units: u32) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups@ == old(self).groups@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return Err(Cause::Class);
        }
        let now = self.regions[r_idx].units();
        let mut evicted: Vec<Key> = Vec::new();
        if units < now {
            let end = self.regions[r_idx].tail_of(units);
            let mut past: Vec<Key> = Vec::new();
            let order = self.regions[r_idx].order_for(queue);
            let mut i: usize = 0;
            while i < order.len()
                invariant
                    self.inv(),
                    0 <= i <= order@.len(),
                decreases order@.len() - i,
            {
                let key = order[i];
                if self.lies_past(&key, region, end) {
                    past.push(key);
                }
                i = i + 1;
            }
            let mut pi: usize = 0;
            while pi < past.len()
                invariant
                    self.inv(),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups@ == old(self).groups@,
                    0 <= pi <= past@.len(),
                decreases past@.len() - pi,
            {
                if self.evict_in(&past[pi], region) {
                    evicted.push(past[pi]);
                }
                pi = pi + 1;
            }
            self.shrink_region_to_quota(region, end);
        } else if units > now {
            let _ = self.grow_region_from_quota(region, units - now);
        }
        let new_units = self.regions[r_idx].units();
        Ok(Some(Completion::Resized {
            units: new_units,
            evicted,
        }))
    }
}

proof fn lemma_due_list_weight_remove_zero(s: Seq<(ClientId, Deferred)>)
    requires
        s.len() > 0,
    ensures
        due_list_weight(s) == due_list_weight(s.remove(0)) + deferred_work_weight(s[0].1),
    decreases s.len(),
{
    let rem = s.remove(0);
    if s.len() == 1 {
        assert(rem =~= Seq::empty());
        assert(s.drop_last() =~= Seq::empty());
        assert(s.last() == s[0]);
    } else {
        assert(rem.last() == s.last());
        assert(rem.drop_last() =~= s.drop_last().remove(0));
        lemma_due_list_weight_remove_zero(s.drop_last());
    }
}

} // verus!

impl Default for Memories {
    fn default() -> Self {
        Self::NONE
    }
}

impl Memories {
    /// The memories in the set, by ascending number.
    pub(crate) fn iter(self) -> impl Iterator<Item = u8> {
        (0..u64::BITS as u8).filter(move |memory| self.0 & (1 << memory) != 0)
    }

    /// Each memory of the set as a set of its own, by ascending number.
    #[allow(dead_code)]
    pub(crate) fn each(self) -> impl Iterator<Item = Self> {
        self.iter().map(Self::one)
    }
}

impl std::ops::BitOr for Memories {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOrAssign for Memories {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl std::ops::BitAnd for Memories {
    type Output = Self;

    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl FromIterator<Memories> for Memories {
    fn from_iter<I: IntoIterator<Item = Self>>(sets: I) -> Self {
        sets.into_iter().fold(Self::NONE, |all, set| all | set)
    }
}

impl BufferPool {
    /// Bounds every task that starts from now on by the `transfer` and `put` deadlines; a task
    /// that is already running keeps its deadline.
    pub fn set_deadlines(&mut self, transfer: Duration, put: Duration) {
        let transfer_ns = u64::try_from(transfer.as_nanos()).unwrap_or(u64::MAX);
        let put_ns = u64::try_from(put.as_nanos()).unwrap_or(u64::MAX);
        self.set_deadlines_ns(transfer_ns, put_ns);
    }
}

#[cfg(test)]
mod tests;
