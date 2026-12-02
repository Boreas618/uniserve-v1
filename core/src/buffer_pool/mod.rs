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
//! Every live block lives in a Verus-verified table (`blocks: Vec<Option<Block>>`,
//! addressed by `BlockId = usize` with explicit reference count `refs: u32`).
//! [`BufferPool::reclaim`] is the only code that returns a block's memory, on its last
//! reference (`refs == 1`): a block of a class of the model's contexts gives its pages back to
//! the arena ledger that placed them ([`pages`]), any other block its runs to its region.
//!
//! The rules R1 to R11 of the design are guards of this module; each is
//! marked where it stands. The design model is `tools/verification/buffer-pool`,
//! mirrored 1-to-1 in [`spec`].

pub mod arena;
mod bridge;
mod copies;
mod holds;
pub mod image;
mod lends;
mod machine;
#[cfg(any(test, feature = "verification"))]
pub mod model;
mod pages;
mod region;
mod sessions;
pub mod spec;
mod state;
mod tasks;
mod util;

pub use machine::{Input, Output, PoolView, SpanEvent};
pub use pages::{Allocate, Answer, Migrate, Move};

use std::time::Duration;
use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_add, lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext,
    lemma_seq_sum_insert, lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_reverse,
    lemma_seq_sum_swap_remove, lemma_seq_sum_update, lemma_seq_sum_zero, seq_sum,
};
use crate::key::Key;
use crate::storage::{
    Cause, Completion, GroupId, Groups, Medium, OwnerId, Page, Request, RequestId, Segments, Stamps,
};

/// A kind of block, as a session states it in its layout; the pool keeps
/// its host region by the pool's number of that region.
pub use crate::storage::Class;
pub use image::FORMATS;
pub use lends::{ImportWork, LentBlocks, NamedPage, REVOKING, Revoke, Revoked};

use arena::Arenas;
#[cfg(verus_keep_ghost)]
use image::{blocks_state, regions_state, same_state};
use pages::{Paged, Placing};
use region::{Region, Run};
#[cfg(verus_keep_ghost)]
use util::ranges_wf;
use util::{Queue, clone_stamps, clone_vec_usize, group_bit, sat_add_u32};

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

    /// Whether the two sets share a memory (spec).
    pub(crate) open spec fn meets_spec(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Whether every memory of `other` is in this set (spec).
    pub(crate) open spec fn holds_spec(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// The memories of this set that `other` lacks (spec).
    pub(crate) open spec fn without_spec(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Union of two memory sets (spec).
    pub(crate) open spec fn union_spec(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitset membership for memory index `m < 64` (spec).
    pub(crate) open spec fn contains_bit(self, m: u8) -> bool {
        m < 64 && (self.0 & (1u64 << (m as u64))) != 0
    }

    /// Recursive finite set of bits `< n` set in `mask`.
    pub(crate) open spec fn bits_set_below(mask: u64, n: nat) -> Set<u8>
        decreases n,
    {
        if n == 0 {
            Set::empty()
        } else {
            let prev = Self::bits_set_below(mask, (n - 1) as nat);
            let m = (n - 1) as u8;
            if m < 64 && (mask & (1u64 << (m as u64))) != 0 {
                prev.insert(m)
            } else {
                prev
            }
        }
    }

    /// Finite set of memory indices `< 64` present in this bitmask.
    pub(crate) open spec fn to_set_spec(self) -> Set<u8> {
        Self::bits_set_below(self.0, 64)
    }

    /// Whether the two sets share a memory.
    pub(crate) fn meets(self, other: Self) -> (res: bool)
        ensures
            res <==> self.meets_spec(other),
    {
        (self.0 & other.0) != 0
    }

    /// Whether every memory of `other` is in this set.
    pub(crate) fn holds(self, other: Self) -> (res: bool)
        ensures
            res <==> self.holds_spec(other),
    {
        (self.0 & other.0) == other.0
    }

    /// The memories of this set that `other` lacks.
    pub(crate) fn without(self, other: Self) -> (res: Self)
        ensures
            res == self.without_spec(other),
            !res.meets_spec(other),
            self.holds_spec(res),
    {
        let s0 = self.0;
        let o0 = other.0;
        let res = Self(s0 & !o0);
        proof {
            assert(((s0 & !o0) & o0) == 0u64) by (bit_vector);
            assert((s0 & (s0 & !o0)) == (s0 & !o0)) by (bit_vector);
        }
        res
    }

    /// Intersection of two memory sets.
    pub(crate) fn intersect(self, other: Self) -> (res: Self)
        ensures
            res.0 == (self.0 & other.0),
    {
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

    /// Bitmask of the lowest `m` bits (`0..m`).
    pub(crate) open spec fn low_bits(m: u8) -> u64 {
        if m >= 64 {
            u64::MAX
        } else {
            sub(1u64 << (m as u64), 1u64)
        }
    }

    /// Each memory of the set as a singleton set, by ascending number.
    pub(crate) fn each_vec(self) -> (res: Vec<Self>)
        ensures
            forall|i: int| 0 <= i < res@.len() ==> {
                &&& res@[i].0 != 0
                &&& self.holds_spec(res@[i])
            },
            forall|i: int, j: int|
                #![trigger res@[i], res@[j]]
                0 <= i < j < res@.len() ==> !res@[i].meets_spec(res@[j]),
            forall|other: Self|
                #![trigger self.meets_spec(other)]
                (forall|i: int| 0 <= i < res@.len() ==> !(#[trigger] res@[i]).meets_spec(other))
                    ==> !self.meets_spec(other),
    {
        let s0 = self.0;
        let mut out: Vec<Self> = Vec::new();
        let mut seen: u64 = 0;
        let mut m: u8 = 0;
        proof {
            let z: u64 = 0u64;
            assert(Self::low_bits(0) == 0u64) by (bit_vector);
            assert((s0 & z) == 0u64) by (bit_vector) requires z == 0u64;
            assert forall|other: Self|
                #![trigger Self(seen).meets_spec(other)]
                !Self(seen).meets_spec(other)
            by {
                let o0 = other.0;
                assert((0u64 & o0) == 0u64) by (bit_vector);
            };
        }
        while m < 64
            invariant
                0 <= m <= 64,
                s0 == self.0,
                seen == (s0 & Self::low_bits(m)),
                forall|i: int| 0 <= i < out@.len() ==> {
                    &&& out@[i].0 != 0
                    &&& self.holds_spec(out@[i])
                    &&& (seen & out@[i].0) == out@[i].0
                },
                forall|i: int, j: int|
                    #![trigger out@[i], out@[j]]
                    0 <= i < j < out@.len() ==> !out@[i].meets_spec(out@[j]),
                forall|other: Self|
                    #![trigger Self(seen).meets_spec(other)]
                    (forall|i: int| 0 <= i < out@.len() ==> !(#[trigger] out@[i]).meets_spec(other))
                        ==> !Self(seen).meets_spec(other),
            decreases 64 - m,
        {
            let bit: u64 = 1u64 << (m as u64);
            let ghost next_mask = Self::low_bits((m + 1) as u8);
            let ghost cur_mask = Self::low_bits(m);
            proof {
                assert(next_mask == (cur_mask | bit)) by (bit_vector)
                    requires
                        m < 64,
                        bit == (1u64 << (m as u64)),
                        cur_mask == sub(1u64 << (m as u64), 1u64),
                        next_mask == (if m + 1 >= 64 { u64::MAX } else { sub(1u64 << ((m + 1) as u64), 1u64) });
                assert((cur_mask & bit) == 0u64) by (bit_vector)
                    requires m < 64, bit == (1u64 << (m as u64)), cur_mask == sub(1u64 << (m as u64), 1u64);
            }
            if (s0 & bit) != 0 {
                let single = Self(bit);
                let ghost prev_seen = seen;
                let ghost prev_out = out@;
                proof {
                    assert(bit != 0u64) by (bit_vector) requires m < 64, bit == (1u64 << (m as u64));
                    assert((s0 & bit) == bit) by (bit_vector)
                        requires (s0 & bit) != 0, m < 64, bit == (1u64 << (m as u64));
                    assert((prev_seen & bit) == 0u64) by (bit_vector)
                        requires prev_seen == (s0 & cur_mask), (cur_mask & bit) == 0u64;
                    assert forall|i: int| 0 <= i < prev_out.len() implies !prev_out[i].meets_spec(single) by {
                        let oi = prev_out[i].0;
                        assert((oi & bit) == 0u64) by (bit_vector)
                            requires (prev_seen & oi) == oi, (prev_seen & bit) == 0u64;
                    };
                }
                seen = seen | bit;
                out.push(single);
                proof {
                    assert(seen == (s0 & next_mask)) by (bit_vector)
                        requires prev_seen == (s0 & cur_mask), next_mask == (cur_mask | bit),
                            (s0 & bit) == bit, seen == (prev_seen | bit);
                    assert forall|i: int| 0 <= i < out@.len() implies {
                        &&& out@[i].0 != 0
                        &&& self.holds_spec(out@[i])
                        &&& (seen & out@[i].0) == out@[i].0
                    } by {
                        if i < prev_out.len() {
                            let oi = prev_out[i].0;
                            assert(((prev_seen | bit) & oi) == oi) by (bit_vector)
                                requires (prev_seen & oi) == oi;
                        } else {
                            assert(((prev_seen | bit) & bit) == bit) by (bit_vector);
                        }
                    };
                    assert forall|other: Self|
                        #![trigger Self(seen).meets_spec(other)]
                        (forall|i: int| 0 <= i < out@.len() ==> !(#[trigger] out@[i]).meets_spec(other))
                            implies !Self(seen).meets_spec(other)
                    by {
                        assert forall|i: int| 0 <= i < prev_out.len() implies !prev_out[i].meets_spec(other) by {
                            assert(out@[i] == prev_out[i]);
                        };
                        assert(!Self(prev_seen).meets_spec(other));
                        assert(out@[prev_out.len() as int] == single);
                        assert(!single.meets_spec(other));
                        let o0 = other.0;
                        assert(((prev_seen | bit) & o0) == 0u64) by (bit_vector)
                            requires (prev_seen & o0) == 0u64, (bit & o0) == 0u64;
                    };
                }
            } else {
                proof {
                    assert(seen == (s0 & next_mask)) by (bit_vector)
                        requires seen == (s0 & cur_mask), next_mask == (cur_mask | bit),
                            (s0 & bit) == 0u64;
                }
            }
            m = m + 1;
        }
        proof {
            assert(seen == s0) by (bit_vector)
                requires seen == (s0 & u64::MAX);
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

    /// Spec form of [`Self::meets`].
    pub(crate) open spec fn meets_spec(self, memories: Memories) -> bool {
        match self {
            Self::Everywhere => memories.0 != 0,
            Self::In(valid) => valid.meets_spec(memories),
        }
    }

    /// Spec form of [`Self::lacking`].
    pub(crate) open spec fn lacking_spec(self, memories: Memories) -> Memories {
        match self {
            Self::Everywhere => Memories::NONE,
            Self::In(valid) => memories.without_spec(valid),
        }
    }

    /// Spec set of memory indices `< 64` in which this block is valid.
    pub(crate) open spec fn to_set_spec(self) -> Set<u8> {
        match self {
            Self::Everywhere => Memories::bits_set_below(u64::MAX, 64),
            Self::In(valid) => valid.to_set_spec(),
        }
    }

    /// Whether the content is valid in a memory of `memories`.
    pub(crate) fn meets(self, memories: Memories) -> (res: bool)
        ensures
            res <==> self.meets_spec(memories),
    {
        match self {
            Self::Everywhere => !memories.is_empty(),
            Self::In(valid) => valid.meets(memories),
        }
    }

    /// Whether the content is valid in every memory of `memories`.
    pub(crate) fn holds(self, memories: Memories) -> (res: bool)
        ensures
            res <==> match self {
                Self::Everywhere => true,
                Self::In(valid) => valid.holds_spec(memories),
            },
    {
        match self {
            Self::Everywhere => true,
            Self::In(valid) => valid.holds(memories),
        }
    }

    /// The memories of `memories` the content is not valid in.
    pub(crate) fn lacking(self, memories: Memories) -> (res: Memories)
        ensures
            res == self.lacking_spec(memories),
            !self.meets_spec(res),
            memories.holds_spec(res),
    {
        match self {
            Self::Everywhere => {
                proof {
                    let m0 = memories.0;
                    assert((m0 & 0u64) == 0u64) by (bit_vector);
                }
                Memories::NONE
            }
            Self::In(valid) => {
                let res = memories.without(valid);
                proof {
                    let v0 = valid.0;
                    let r0 = res.0;
                    assert((v0 & r0) == (r0 & v0)) by (bit_vector);
                }
                res
            }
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

/// A block's memory: the pages of a block of a class of the model's contexts, in the arena of
/// its group ([`Paged`]); otherwise runs of units: one run for an encoder output, a trajectory or
/// a host copy, one run per backing rank of a product, and one more in each memory a `Replicate`
/// brought it to.
pub struct Block {
    /// The session class it is a block of; `None` for a slot row.
    pub(crate) class: Option<u8>,
    /// The runs, the first the one it was allocated with: a cached block is
    /// found in its entry by the region of its first run. None for a paged block.
    pub(crate) runs: Vec<Run>,
    /// Its pages, for a block of a class of the model's contexts.
    pub(crate) paged: Option<Paged>,
    /// The memories that hold the block's content, a bit each.
    pub(crate) valid: Validity,
    /// The key it is cached under, while an entry of the cache holds it.
    pub(crate) cached: Option<Key>,
    /// The references that make it private (§8).
    pub(crate) owned: u32,
    /// Total active holder references to this block (`>= 1` while live).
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
            res.paged.is_none(),
            res.valid == valid,
            res.cached.is_none(),
            res.owned == owned,
            res.refs == refs,
    {
        Self {
            class,
            runs,
            paged: None,
            valid,
            cached: None,
            owned,
            refs,
        }
    }

    /// The region it lies in: its arena's for a paged block, its first run's otherwise.
    pub(crate) fn region(&self) -> u8 {
        match &self.paged {
            Some(paged) => paged.arena,
            None => {
                if self.runs.len() > 0 {
                    self.runs[0].region()
                } else {
                    0
                }
            }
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


    /// The regions the block holds bytes in: a paged block's arena first, then the region of
    /// each run.
    pub(crate) fn regions(&self) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        if let Some(paged) = &self.paged {
            out.push(paged.arena);
        }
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
    pub(crate) open spec fn block_id_spec(self) -> BlockId {
        match self {
            Self::Private(id) | Self::Shared(id) => id,
        }
    }

    pub(crate) open spec fn is_private_spec(self) -> bool {
        matches!(self, Self::Private(_))
    }

    pub(crate) fn block_id(&self) -> (res: BlockId)
        ensures
            res == self.block_id_spec(),
    {
        match *self {
            Self::Private(id) | Self::Shared(id) => id,
        }
    }

    pub(crate) fn is_private(&self) -> (res: bool)
        ensures
            res == self.is_private_spec(),
    {
        matches!(*self, Self::Private(_))
    }
}

/// Strictly ascending position order on one owner block table.
pub(crate) open spec fn table_sorted(table: Seq<(u32, Held)>) -> bool {
    forall|i: int, j: int|
        #![trigger table[i], table[j]]
        0 <= i < j < table.len() ==> table[i].0 < table[j].0
}

/// Abstract map view of a sorted owner block table (`position -> Held`).
pub(crate) open spec fn table_has_pos(table: Seq<(u32, Held)>, pos: u32) -> bool {
    exists|i: int| 0 <= i < table.len() && (#[trigger] table[i]).0 == pos
}

/// Looks up `pos` in a sorted owner block table (spec).
pub(crate) open spec fn table_lookup_spec(table: Seq<(u32, Held)>, pos: u32) -> Option<Held> {
    if table_has_pos(table, pos) {
        let i = choose|i: int| 0 <= i < table.len() && (#[trigger] table[i]).0 == pos;
        Some(table[i].1)
    } else {
        None
    }
}

/// Looks up `pos` in a position-sorted owner table `Vec<(u32, Held)>`.
pub(crate) fn table_get(table: &[(u32, Held)], pos: u32) -> (res: Option<Held>)
    ensures
        table_sorted(table@) ==> res == table_lookup_spec(table@, pos),
{
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= table@.len(),
            table_sorted(table@) ==> forall|k: int| 0 <= k < lo ==> (#[trigger] table@[k]).0 < pos,
            table_sorted(table@) ==> forall|k: int| hi <= k < table@.len() ==> pos < (#[trigger] table@[k]).0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 == pos {
            proof {
                if table_sorted(table@) {
                    assert(table@[mid as int].0 == pos);
                    assert(table_has_pos(table@, pos));
                    let chosen = choose|i: int| 0 <= i < table@.len() && (#[trigger] table@[i]).0 == pos;
                    if chosen < mid as int {
                        assert(table@[chosen].0 < table@[mid as int].0);
                    } else if chosen > mid as int {
                        assert(table@[mid as int].0 < table@[chosen].0);
                    }
                    assert(chosen == mid as int);
                }
            }
            return Some(table[mid].1);
        } else if table[mid].0 < pos {
            proof {
                if table_sorted(table@) {
                    assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] table@[k]).0 < pos by {
                        if k < mid as int {
                            assert(table@[k].0 < table@[mid as int].0);
                        }
                    };
                }
            }
            lo = mid + 1;
        } else {
            proof {
                if table_sorted(table@) {
                    assert forall|k: int| mid <= k < table@.len() implies pos < (#[trigger] table@[k]).0 by {
                        if k > mid as int {
                            assert(table@[mid as int].0 < table@[k].0);
                        }
                    };
                }
            }
            hi = mid;
        }
    }
    proof {
        if table_sorted(table@) {
            assert(!table_has_pos(table@, pos)) by {
                if table_has_pos(table@, pos) {
                    let i = choose|i: int| 0 <= i < table@.len() && (#[trigger] table@[i]).0 == pos;
                    if i < lo as int {
                        assert(table@[i].0 < pos);
                    } else {
                        assert(pos < table@[i].0);
                    }
                }
            };
        }
    }
    None
}

/// Inserts `(pos, val)` into a position-sorted owner table, returning any previous entry at `pos`.
pub(crate) fn table_insert(table: &mut Vec<(u32, Held)>, pos: u32, val: Held) -> (prev: Option<Held>)
    requires
        table_sorted(old(table)@),
    ensures
        table_sorted(final(table)@),
        prev == table_lookup_spec(old(table)@, pos),
        match prev {
            Some(old_val) => exists|lo: int|
                0 <= lo < old(table)@.len()
                && old(table)@[lo] == (pos, old_val)
                && final(table)@ =~= old(table)@.update(lo, (pos, val)),
            None => exists|lo: int|
                0 <= lo <= old(table)@.len()
                && final(table)@ =~= old(table)@.insert(lo, (pos, val)),
        },
        forall|bid: BlockId|
            owner_table_refs(final(table)@, bid)
                + match prev { Some(h) if h.block_id_spec() == bid => 1nat, _ => 0nat }
                == owner_table_refs(old(table)@, bid)
                    + (if val.block_id_spec() == bid { 1nat } else { 0nat }),
{
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            table_sorted(table@),
            table@ == old(table)@,
            0 <= lo <= hi <= table@.len(),
            forall|k: int| 0 <= k < lo ==> (#[trigger] table@[k]).0 < pos,
            forall|k: int| hi <= k < table@.len() ==> pos <= (#[trigger] table@[k]).0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 < pos {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] table@[k]).0 < pos by {
                    if k < mid as int {
                        assert(table@[k].0 < table@[mid as int].0);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < table@.len() implies pos <= (#[trigger] table@[k]).0 by {
                    if k > mid as int {
                        assert(table@[mid as int].0 < table@[k].0);
                    }
                };
            }
            hi = mid;
        }
    }
    let ghost pre = table@;
    if lo < table.len() && table[lo].0 == pos {
        let prev = table[lo].1;
        table.set(lo, (pos, val));
        proof {
            assert(pre[lo as int].0 == pos);
            assert(table_has_pos(pre, pos));
            let c_old = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
            assert(c_old == lo as int) by {
                if c_old < lo as int {
                    assert(pre[c_old].0 < pre[lo as int].0);
                } else if c_old > lo as int {
                    assert(pre[lo as int].0 < pre[c_old].0);
                }
            };
            assert(table_sorted(table@)) by {
                assert forall|i: int, j: int|
                    #![trigger table@[i], table@[j]]
                    0 <= i < j < table@.len() implies table@[i].0 < table@[j].0
                by {
                    assert(table@[i].0 == pre[i].0);
                    assert(table@[j].0 == pre[j].0);
                };
            };
            assert forall|bid: BlockId|
                owner_table_refs(table@, bid)
                    + (if prev.block_id_spec() == bid { 1nat } else { 0nat })
                    == owner_table_refs(pre, bid)
                        + (if val.block_id_spec() == bid { 1nat } else { 0nat })
            by {
                lemma_seq_sum_update(pre, lo as int, (pos, val), f_held_refs(bid));
            };
        }
        Some(prev)
    } else {
        table.insert(lo, (pos, val));
        proof {
            assert(!table_has_pos(pre, pos)) by {
                if table_has_pos(pre, pos) {
                    let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
                    if i < lo as int {
                        assert(pre[i].0 < pos);
                    } else if i == lo as int {
                        assert(pre[lo as int].0 != pos);
                    } else {
                        assert(pre[lo as int].0 < pre[i].0);
                        assert(pos <= pre[lo as int].0);
                    }
                }
            };
            assert(table_sorted(table@)) by {
                assert forall|i: int, j: int|
                    #![trigger table@[i], table@[j]]
                    0 <= i < j < table@.len() implies table@[i].0 < table@[j].0
                by {
                    if j < lo as int {
                        assert(table@[i] == pre[i] && table@[j] == pre[j]);
                    } else if j == lo as int {
                        assert(table@[i] == pre[i] && table@[j].0 == pos);
                    } else if i == lo as int {
                        assert(table@[i].0 == pos && table@[j] == pre[j - 1]);
                        if j - 1 == lo as int {
                            assert(pos <= pre[lo as int].0 && pre[lo as int].0 != pos);
                        } else {
                            assert(pos <= pre[lo as int].0 && pre[lo as int].0 < pre[j - 1].0);
                        }
                    } else if i < lo as int {
                        assert(table@[i] == pre[i] && table@[j] == pre[j - 1]);
                    } else {
                        assert(table@[i] == pre[i - 1] && table@[j] == pre[j - 1]);
                    }
                };
            };
            assert forall|bid: BlockId|
                owner_table_refs(table@, bid)
                    == owner_table_refs(pre, bid)
                        + (if val.block_id_spec() == bid { 1nat } else { 0nat })
            by {
                lemma_seq_sum_insert(pre, lo as int, (pos, val), f_held_refs(bid));
            };
        }
        None
    }
}

/// Removes `pos` from a position-sorted owner table, returning its previous entry if present.
pub(crate) fn table_remove(table: &mut Vec<(u32, Held)>, pos: u32) -> (prev: Option<Held>)
    requires
        table_sorted(old(table)@),
    ensures
        table_sorted(final(table)@),
        prev == table_lookup_spec(old(table)@, pos),
        table_lookup_spec(final(table)@, pos).is_none(),
        forall|p: u32| p != pos ==> table_lookup_spec(final(table)@, p) == table_lookup_spec(old(table)@, p),
        forall|bid: BlockId|
            owner_table_refs(old(table)@, bid)
                == owner_table_refs(final(table)@, bid)
                    + match prev { Some(h) if h.block_id_spec() == bid => 1nat, _ => 0nat },
{
    let mut lo: usize = 0;
    let mut hi: usize = table.len();
    while lo < hi
        invariant
            table_sorted(table@),
            table@ == old(table)@,
            0 <= lo <= hi <= table@.len(),
            forall|k: int| 0 <= k < lo ==> (#[trigger] table@[k]).0 < pos,
            forall|k: int| hi <= k < table@.len() ==> pos <= (#[trigger] table@[k]).0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 < pos {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] table@[k]).0 < pos by {
                    if k < mid as int {
                        assert(table@[k].0 < table@[mid as int].0);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < table@.len() implies pos <= (#[trigger] table@[k]).0 by {
                    if k > mid as int {
                        assert(table@[mid as int].0 < table@[k].0);
                    }
                };
            }
            hi = mid;
        }
    }
    let ghost pre = table@;
    if lo < table.len() && table[lo].0 == pos {
        let removed = table.remove(lo).1;
        proof {
            assert(pre[lo as int].0 == pos);
            assert(table_has_pos(pre, pos));
            let c_old = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
            assert(c_old == lo as int) by {
                if c_old < lo as int {
                    assert(pre[c_old].0 < pre[lo as int].0);
                } else if c_old > lo as int {
                    assert(pre[lo as int].0 < pre[c_old].0);
                }
            };
            assert(table_sorted(table@)) by {
                assert forall|i: int, j: int|
                    #![trigger table@[i], table@[j]]
                    0 <= i < j < table@.len() implies table@[i].0 < table@[j].0
                by {
                    let oi = if i < lo as int { i } else { i + 1 };
                    let oj = if j < lo as int { j } else { j + 1 };
                    assert(table@[i] == pre[oi] && table@[j] == pre[oj]);
                };
            };
            assert(!table_has_pos(table@, pos)) by {
                if table_has_pos(table@, pos) {
                    let i = choose|i: int| 0 <= i < table@.len() && (#[trigger] table@[i]).0 == pos;
                    let oi = if i < lo as int { i } else { i + 1 };
                    assert(table@[i] == pre[oi]);
                    if oi < lo as int {
                        assert(pre[oi].0 < pre[lo as int].0);
                    } else {
                        assert(pre[lo as int].0 < pre[oi].0);
                    }
                }
            };
            assert forall|p: u32| p != pos implies
                table_lookup_spec(table@, p) == table_lookup_spec(pre, p)
            by {
                assert(table_has_pos(table@, p) == table_has_pos(pre, p)) by {
                    if table_has_pos(table@, p) {
                        let i = choose|i: int| 0 <= i < table@.len() && (#[trigger] table@[i]).0 == p;
                        let oi = if i < lo as int { i } else { i + 1 };
                        assert(pre[oi] == table@[i]);
                    }
                    if table_has_pos(pre, p) {
                        let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                        assert(i != lo as int);
                        if i < lo as int {
                            assert(table@[i] == pre[i]);
                        } else {
                            assert(table@[i - 1] == pre[i]);
                        }
                    }
                };
                if table_has_pos(pre, p) {
                    let i1 = choose|i: int| 0 <= i < table@.len() && (#[trigger] table@[i]).0 == p;
                    let i2 = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                    let oi = if i1 < lo as int { i1 } else { i1 + 1 };
                    assert(pre[oi] == table@[i1]);
                    assert(oi == i2) by {
                        if oi < i2 {
                            assert(pre[oi].0 < pre[i2].0);
                        } else if oi > i2 {
                            assert(pre[i2].0 < pre[oi].0);
                        }
                    };
                }
            };
            assert forall|bid: BlockId|
                owner_table_refs(pre, bid)
                    == owner_table_refs(table@, bid)
                        + (if removed.block_id_spec() == bid { 1nat } else { 0nat })
            by {
                lemma_seq_sum_remove(pre, lo as int, f_held_refs(bid));
            };
        }
        Some(removed)
    } else {
        proof {
            assert(!table_has_pos(pre, pos)) by {
                if table_has_pos(pre, pos) {
                    let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
                    if i < lo as int {
                        assert(pre[i].0 < pos);
                    } else if i == lo as int {
                        assert(pre[lo as int].0 != pos);
                    } else {
                        assert(pre[lo as int].0 < pre[i].0);
                        assert(pos <= pre[lo as int].0);
                    }
                }
            };
        }
        None
    }
}

/// Whether any position in `[at, end)` is present in `table`.
pub(crate) fn table_has_in_range(table: &[(u32, Held)], at: u32, end: u32) -> (res: bool)
    ensures
        !res ==> forall|i: int| 0 <= i < table@.len() ==> !(at <= (#[trigger] table@[i]).0 && table@[i].0 < end),
{
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
            forall|k: int| 0 <= k < i ==> !(at <= (#[trigger] table@[k]).0 && table@[k].0 < end),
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
    /// Spec helper: whether this group carries no deferred work items.
    pub open(crate) spec fn deferred_empty_spec(&self) -> bool {
        self.deferred@.len() == 0
    }

    /// Spec helper: whether two groups have identical deferred work queues.
    pub open(crate) spec fn same_deferred_spec(a: Group, b: Group) -> bool {
        a.deferred@ == b.deferred@
    }

    /// A group whose ranks address the memory of bit `memory`, with the
    /// region of its slot rows and per class its device regions, no
    /// receiving region, no host part, and nothing waiting on it.
    pub fn new(memory: u8, slots: u8, regions: Vec<Vec<u8>>) -> (res: Self)
        ensures
            res.deferred_empty_spec(),
    {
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
    pub fn with_receives(mut self, receives: Vec<Vec<u8>>) -> (res: Self)
        ensures
            Self::same_deferred_spec(self, res),
    {
        self.receives = receives;
        self
    }

    /// Sets the host parts for each class.
    pub fn with_parts(mut self, parts: Vec<Memories>) -> (res: Self)
        ensures
            Self::same_deferred_spec(self, res),
    {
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

/// Every owner's per-class block table has strictly ascending positions (`table_sorted`).
pub(crate) open spec fn owner_tables_wf(owners: Map<(ClientId, OwnerId), Owner>) -> bool {
    forall|o: (ClientId, OwnerId), cls: int|
        #![trigger owners[o].tables@[cls]]
        owners.dom().contains(o) && 0 <= cls < owners[o].tables@.len()
            ==> table_sorted(owners[o].tables@[cls]@)
}

/// P8 pair predicate: two fill copies never target overlapping memories of the same block.
pub(crate) open spec fn copy_fill_disjoint_pair(c1: Copy, c2: Copy) -> bool {
    !(c1.fill && c2.fill && c1.write == c2.write && c1.memory.meets_spec(c2.memory))
}

/// P8 intra-task fill disjointness: no two fill copies in one task overlap on `(write, memory)`.
pub(crate) open spec fn copy_list_fill_disjoint(list: Seq<Copy>) -> bool {
    forall|i: int, j: int|
        #![trigger list[i], list[j]]
        0 <= i < j < list.len() ==> copy_fill_disjoint_pair(list[i], list[j])
}

/// P8 cross-task and intra-task fill disjointness across all in-flight copies.
pub(crate) open spec fn copies_fill_disjoint(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
) -> bool {
    &&& forall|k: (QueueId, RequestId)|
        #![trigger copies[k]]
        copies.dom().contains(k) ==> copy_list_fill_disjoint(copies[k]@)
    &&& forall|k1: (QueueId, RequestId), k2: (QueueId, RequestId), i1: int, i2: int|
        #![trigger copies[k1]@[i1], copies[k2]@[i2]]
        copies.dom().contains(k1)
            && copies.dom().contains(k2)
            && k1 != k2
            && 0 <= i1 < copies[k1]@.len()
            && 0 <= i2 < copies[k2]@.len()
        ==> copy_fill_disjoint_pair(copies[k1]@[i1], copies[k2]@[i2])
}

/// Whether any in-flight copy in `copies` fills a memory overlapping `memory` of `block_id`.
pub(crate) open spec fn copies_has_fill(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    block_id: BlockId,
    memory: Memories,
) -> bool {
    exists|k: (QueueId, RequestId), j: int|
        #![trigger copies[k]@[j]]
        copies.dom().contains(k)
            && 0 <= j < copies[k]@.len()
            && copies[k]@[j].fill
            && copies[k]@[j].write == block_id
            && copies[k]@[j].memory.meets_spec(memory)
}

/// Concrete P5 trial-visibility check for `maker` seen by `client`.
pub(crate) open spec fn spec_visible_client(
    sessions: Map<ClientId, u64>,
    maker: Option<u64>,
    client: ClientId,
) -> bool {
    match maker {
        None => true,
        Some(m) => sessions.dom().contains(client) && sessions[client] == m,
    }
}

/// Concrete P5 visibility stamp of a copy created by `client`.
pub(crate) open spec fn spec_made_by_client(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    client: ClientId,
) -> Option<u64> {
    if !sessions.dom().contains(client) {
        None
    } else {
        let epoch = sessions[client];
        if trial.dom().contains(epoch) && !trial[epoch] {
            None
        } else {
            Some(epoch)
        }
    }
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

/// `pre` is a prefix of `post`: what `pre` holds stays, in order, with anything new after it.
pub open spec fn seq_extends<T>(pre: Seq<T>, post: Seq<T>) -> bool {
    &&& pre.len() <= post.len()
    &&& forall|i: int| 0 <= i < pre.len() ==> #[trigger] post[i] == pre[i]
}

/// Pointwise equality of `ghost_held` between `pre` and `post` (publicly referenceable).
pub open(crate) spec fn keeps_held(pre: BufferPool, post: BufferPool) -> bool {
    held_eq(post.ghost_held@, pre.ghost_held@)
}

/// What every handler does to the pool's outputs: the completions, the tasks to start and to
/// stop, and the span events already queued stay queued in the same order with any new ones
/// after them, and no control response is queued (only [`crate::Machine::take`] queues those,
/// one per control input).
pub open(crate) spec fn keeps_outputs(pre: BufferPool, post: BufferPool) -> bool {
    &&& seq_extends(pre.completions.view(), post.completions.view())
    &&& seq_extends(pre.started.view(), post.started.view())
    &&& seq_extends(pre.stopped.view(), post.stopped.view())
    &&& seq_extends(pre.spans.view(), post.spans.view())
    &&& seq_extends(pre.asked.view(), post.asked.view())
    &&& post.responses_out.view() == pre.responses_out.view()
}

/// The completions in `queue` of every session but `client`, in order.
pub open spec fn completions_of_others(
    queue: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
) -> Seq<(QueueId, RequestId, Completion)>
    decreases queue.len(),
{
    if queue.len() == 0 {
        queue
    } else {
        let others = completions_of_others(queue.drop_last(), client);
        if queue.last().0.0 != client {
            others.push(queue.last())
        } else {
            others
        }
    }
}

/// Dropping a session's completions from two queues one after the other drops them from each.
pub proof fn lemma_others_append(
    a: Seq<(QueueId, RequestId, Completion)>,
    b: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
)
    ensures
        completions_of_others(a + b, client)
            == completions_of_others(a, client) + completions_of_others(b, client),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
        assert(completions_of_others(a, client) + completions_of_others(b, client)
            =~= completions_of_others(a, client));
    } else {
        lemma_others_append(a, b.drop_last(), client);
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        let left = completions_of_others(a, client);
        let right = completions_of_others(b.drop_last(), client);
        if b.last().0.0 != client {
            assert(left + right.push(b.last()) =~= (left + right).push(b.last()));
        }
    }
}

/// What closing session `client` does to the pool's outputs: the completions of every other
/// session already queued stay queued in the same order (the closed session's undelivered
/// completions go with its queue pairs), the tasks to start and to stop and the span events
/// already queued stay queued in order, anything new comes after them, and no control response
/// is queued.
pub open(crate) spec fn keeps_outputs_of_others(
    pre: BufferPool,
    post: BufferPool,
    client: ClientId,
) -> bool {
    &&& seq_extends(
        completions_of_others(pre.completions.view(), client),
        post.completions.view(),
    )
    &&& seq_extends(pre.started.view(), post.started.view())
    &&& seq_extends(pre.stopped.view(), post.stopped.view())
    &&& seq_extends(pre.spans.view(), post.spans.view())
    &&& seq_extends(pre.asked.view(), post.asked.view())
    &&& post.responses_out.view() == pre.responses_out.view()
}

/// Dropping a session's completions from a queue keeps the order of the others: a queue that
/// extends another drops to a queue that extends the other's drop.
pub proof fn lemma_others_extend(
    pre: Seq<(QueueId, RequestId, Completion)>,
    post: Seq<(QueueId, RequestId, Completion)>,
    client: ClientId,
)
    requires
        seq_extends(pre, post),
    ensures
        seq_extends(completions_of_others(pre, client), completions_of_others(post, client)),
{
    let rest = post.subrange(pre.len() as int, post.len() as int);
    assert(post =~= pre + rest);
    lemma_others_append(pre, rest, client);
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
pub(crate) open spec fn groups_deferred_weight(groups: Seq<Group>) -> nat
    decreases groups.len(),
{
    if groups.len() == 0 {
        0
    } else {
        groups_deferred_weight(groups.drop_last()) + deferred_list_weight(groups.last().deferred@)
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
    groups: Seq<Group>,
    idx: int,
    new_group: Group,
)
    requires
        0 <= idx < groups.len(),
    ensures
        groups_deferred_weight(groups.update(idx, new_group))
            + deferred_list_weight(groups[idx].deferred@)
            == groups_deferred_weight(groups) + deferred_list_weight(new_group.deferred@),
    decreases groups.len(),
{
    let upd = groups.update(idx, new_group);
    if idx == groups.len() - 1 {
        assert(upd.drop_last() =~= groups.drop_last());
        assert(upd.last() == new_group);
    } else {
        assert(upd.last() == groups.last());
        assert(upd.drop_last() =~= groups.drop_last().update(idx, new_group));
        lemma_groups_weight_update(groups.drop_last(), idx, new_group);
    }
}

// ============================================================================
// Exact 7-table holder reference counting (`holder_refs`) and `ghost_held`
// ============================================================================

/// Weight function counting occurrences of `bid` in a `Seq<BlockId>`.
pub(crate) open spec fn f_bid_count(bid: BlockId) -> spec_fn(BlockId) -> nat {
    |x: BlockId| if x == bid { 1nat } else { 0nat }
}

/// Number of occurrences of `bid` in `s`.
pub(crate) open spec fn bid_seq_count(s: Seq<BlockId>, bid: BlockId) -> nat {
    seq_sum(s, f_bid_count(bid))
}

/// Weight function counting occurrences of `bid` in device cache tuples.
pub(crate) open spec fn f_device_refs(bid: BlockId) -> spec_fn((BlockId, Option<u64>)) -> nat {
    |p: (BlockId, Option<u64>)| if p.0 == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one cache `Entry` (device copies + optional host copy).
pub(crate) open spec fn entry_refs(e: Entry, bid: BlockId) -> nat {
    seq_sum(e.device@, f_device_refs(bid))
        + match e.host {
            Some((hid, _, _)) if hid == bid => 1nat,
            _ => 0nat,
        }
}

/// Weight function for cache table entries.
pub(crate) open spec fn f_entry_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_refs(e, bid)
}

/// Weight function counting references to `bid` in one sorted owner table.
pub(crate) open spec fn f_held_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |p: (u32, Held)| if p.1.block_id_spec() == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one sorted owner table `Vec<(u32, Held)>`.
pub(crate) open spec fn owner_table_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_refs(bid))
}

/// Weight function summing `owner_table_refs` across an owner's class tables.
pub(crate) open spec fn f_owner_table_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_refs(t@, bid)
}

/// References to `bid` held by one `Owner` (its slot + all its class tables).
pub(crate) open spec fn owner_refs(o: Owner, bid: BlockId) -> nat {
    (if o.slot == bid { 1nat } else { 0nat })
        + seq_sum(o.tables@, f_owner_table_refs(bid))
}

/// Weight function for owners table entries.
pub(crate) open spec fn f_owner_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_refs(o, bid)
}

/// References to `bid` held by one `Deferred` work item.
pub(crate) open spec fn deferred_refs(w: Deferred, bid: BlockId) -> nat {
    match w {
        Deferred::Release { blocks } => bid_seq_count(blocks@, bid),
        Deferred::Commit { block, .. } => if block == bid { 1nat } else { 0nat },
        Deferred::Replicate { block, .. } => if block == bid { 1nat } else { 0nat },
        Deferred::Lend { .. } | Deferred::Finish { .. } => 0nat,
    }
}

/// Weight function for `(stamp, Deferred)` pairs inside a group's deferred queue.
pub(crate) open spec fn f_deferred_pair_refs(bid: BlockId) -> spec_fn((u64, Deferred)) -> nat {
    |p: (u64, Deferred)| deferred_refs(p.1, bid)
}

/// Weight function for `(ClientId, Deferred)` pairs inside `settle_loop`'s `due` queue.
pub(crate) open spec fn f_due_pair_refs(bid: BlockId) -> spec_fn((ClientId, Deferred)) -> nat {
    |p: (ClientId, Deferred)| deferred_refs(p.1, bid)
}

/// References to `bid` held by one `Group`'s deferred queue.
pub(crate) open spec fn group_refs(g: Group, bid: BlockId) -> nat {
    seq_sum(g.deferred@, f_deferred_pair_refs(bid))
}

/// Weight function for groups table entries.
pub(crate) open spec fn f_group_refs(bid: BlockId) -> spec_fn(Group) -> nat {
    |g: Group| group_refs(g, bid)
}

/// Weight function for `holds` / `borrows` block lists.
pub(crate) open spec fn f_vec_bid_refs(bid: BlockId) -> spec_fn(Vec<BlockId>) -> nat {
    |v: Vec<BlockId>| bid_seq_count(v@, bid)
}

/// Weight function for `(BlockId, u8, u32, u32)` entries inside a `Placing` record.
pub(crate) open spec fn f_placing_block_refs(bid: BlockId) -> spec_fn((BlockId, u8, u32, u32)) -> nat {
    |x: (BlockId, u8, u32, u32)| if x.0 == bid { 1nat } else { 0nat }
}

/// References to `bid` held by one `Placing` record.
pub(crate) open spec fn placing_refs(p: Placing, bid: BlockId) -> nat {
    seq_sum(p.blocks@, f_placing_block_refs(bid))
}

/// Weight function for placing table entries.
pub(crate) open spec fn f_placing_refs(bid: BlockId) -> spec_fn(Placing) -> nat {
    |p: Placing| placing_refs(p, bid)
}

/// References to `bid` held by one `Copy` (its `reads` + its `write`).
pub(crate) open spec fn copy_refs(c: Copy, bid: BlockId) -> nat {
    bid_seq_count(c.reads@, bid) + (if c.write == bid { 1nat } else { 0nat })
}

/// Weight function for `Copy` items inside a copy list.
pub(crate) open spec fn f_copy_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_refs(c, bid)
}

/// References to `bid` held by a task's copy list `Seq<Copy>`.
pub(crate) open spec fn copy_list_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_refs(bid))
}

/// Weight function for copies table entries.
pub(crate) open spec fn f_copy_list_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_refs(cs@, bid)
}

/// Total references to `bid` across all 7 holder tables (matching `blocks_scan`).
pub(crate) open spec fn holder_refs_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    bid: BlockId,
) -> nat {
    seq_sum(cache, f_entry_refs(bid))
        + seq_sum(owners, f_owner_refs(bid))
        + seq_sum(groups, f_group_refs(bid))
        + seq_sum(holds, f_vec_bid_refs(bid))
        + seq_sum(borrows, f_vec_bid_refs(bid))
        + seq_sum(placing, f_placing_refs(bid))
        + seq_sum(copies, f_copy_list_refs(bid))
}

/// Empty temporary ghost reference map (0 for every `BlockId`).
pub(crate) open spec fn held_empty() -> spec_fn(BlockId) -> nat {
    |_bid: BlockId| 0nat
}

/// Temporary in-flight ghost reference count for `bid`.
pub(crate) open spec fn held_at(m: spec_fn(BlockId) -> nat, bid: BlockId) -> nat {
    m(bid)
}

/// Pointwise equality of two `ghost_held` maps.
pub(crate) open spec fn held_eq(
    a: spec_fn(BlockId) -> nat,
    b: spec_fn(BlockId) -> nat,
) -> bool {
    forall|bid: BlockId| #[trigger] held_at(a, bid) == held_at(b, bid)
}

/// Whether `ghost_held` holds zero references for every `BlockId` (quiescent public state).
pub(crate) open spec fn ghost_held_empty_map(m: spec_fn(BlockId) -> nat) -> bool {
    forall|bid: BlockId| #[trigger] held_at(m, bid) == 0
}

/// Total ghost map adding `delta(bid)` to every `bid`.
pub(crate) open spec fn held_map_add(
    m: spec_fn(BlockId) -> nat,
    delta: spec_fn(BlockId) -> nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId| held_at(m, bid) + delta(bid)
}

/// Total ghost map subtracting `delta(bid)` from every `bid` (clamped at 0).
pub(crate) open spec fn held_map_sub(
    m: spec_fn(BlockId) -> nat,
    delta: spec_fn(BlockId) -> nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId|
        if held_at(m, bid) >= delta(bid) {
            (held_at(m, bid) - delta(bid)) as nat
        } else {
            0nat
        }
}

/// Ghost map incrementing one `BlockId`'s temporary ref count by `n`.
pub(crate) open spec fn held_inc(
    m: spec_fn(BlockId) -> nat,
    id: BlockId,
    n: nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId| if bid == id { held_at(m, bid) + n } else { held_at(m, bid) }
}

/// Ghost map decrementing one `BlockId`'s temporary ref count by `n`.
pub(crate) open spec fn held_dec(
    m: spec_fn(BlockId) -> nat,
    id: BlockId,
    n: nat,
) -> spec_fn(BlockId) -> nat {
    |bid: BlockId|
        if bid == id {
            if held_at(m, bid) >= n {
                (held_at(m, bid) - n) as nat
            } else {
                0nat
            }
        } else {
            held_at(m, bid)
        }
}

/// Exact refcount conservation for one `bid`: live blocks satisfy `refs > 0` and
/// `refs < u32::MAX ==> holder_refs + ghost_held == refs` (sticky `u32::MAX` saturation),
/// while freed and out-of-bounds blocks satisfy `holder_refs + ghost_held == 0`.
pub(crate) open spec fn block_refs_ok_fields(
    blocks: Seq<Option<Block>>,
    ghost_held: spec_fn(BlockId) -> nat,
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    bid: BlockId,
) -> bool {
    let total = holder_refs_fields(cache, owners, groups, holds, borrows, placing, copies, bid)
        + held_at(ghost_held, bid);
    if (bid as int) < blocks.len() {
        match blocks[bid as int] {
            Some(b) => b.refs > 0 && (b.refs < u32::MAX ==> total == b.refs as nat),
            None => total == 0,
        }
    } else {
        total == 0
    }
}

/// Global 7-table refcount conservation across every `BlockId`.
pub(crate) open spec fn refs_balanced_fields(
    blocks: Seq<Option<Block>>,
    ghost_held: spec_fn(BlockId) -> nat,
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
) -> bool {
    forall|bid: BlockId|
        #[trigger] block_refs_ok_fields(
            blocks, ghost_held, cache, owners, groups, holds, borrows, placing, copies, bid,
        )
}

/// Peels off element `i` from the suffix `s.subrange(i, s.len())` in `bid_seq_count`.
pub(crate) proof fn lemma_bid_seq_count_suffix_step(s: Seq<BlockId>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        bid_seq_count(s.subrange(i, s.len() as int), s[i]) >= 1,
        forall|bid: BlockId|
            bid_seq_count(s.subrange(i, s.len() as int), bid)
                == bid_seq_count(s.subrange(i + 1, s.len() as int), bid)
                    + (if s[i] == bid { 1nat } else { 0nat }),
{
    let suf = s.subrange(i, s.len() as int);
    assert(suf.len() > 0 && suf[0] == s[i]);
    assert(suf.remove(0) =~= s.subrange(i + 1, s.len() as int));
    lemma_seq_sum_at(suf, 0, f_bid_count(s[i]));
    assert forall|bid: BlockId|
        bid_seq_count(suf, bid)
            == bid_seq_count(s.subrange(i + 1, s.len() as int), bid)
                + (if s[i] == bid { 1nat } else { 0nat })
    by {
        lemma_seq_sum_remove(suf, 0, f_bid_count(bid));
    };
}

/// Peels off element `i` from a `Placing.blocks` suffix `s.subrange(i, s.len())`.
pub(crate) proof fn lemma_placing_blocks_suffix_step(
    s: Seq<(BlockId, u8, u32, u32)>,
    i: int,
)
    requires
        0 <= i < s.len(),
    ensures
        seq_sum(s.subrange(i, s.len() as int), f_placing_block_refs(s[i].0)) >= 1,
        forall|bid: BlockId|
            seq_sum(s.subrange(i, s.len() as int), f_placing_block_refs(bid))
                == seq_sum(s.subrange(i + 1, s.len() as int), f_placing_block_refs(bid))
                    + (if s[i].0 == bid { 1nat } else { 0nat }),
{
    let suf = s.subrange(i, s.len() as int);
    assert(suf.len() > 0 && suf[0] == s[i]);
    assert(suf.remove(0) =~= s.subrange(i + 1, s.len() as int));
    lemma_seq_sum_at(suf, 0, f_placing_block_refs(s[i].0));
    assert forall|bid: BlockId|
        seq_sum(suf, f_placing_block_refs(bid))
            == seq_sum(s.subrange(i + 1, s.len() as int), f_placing_block_refs(bid))
                + (if s[i].0 == bid { 1nat } else { 0nat })
    by {
        lemma_seq_sum_remove(suf, 0, f_placing_block_refs(bid));
    };
}

/// Reversing a `Seq<Copy>` preserves `copy_list_refs` for every `bid`.
pub(crate) proof fn lemma_copy_list_refs_reverse(s: Seq<Copy>, r: Seq<Copy>)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId| copy_list_refs(r, bid) == copy_list_refs(s, bid),
{
    assert forall|bid: BlockId| copy_list_refs(r, bid) == copy_list_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_refs(bid));
    };
}

/// Reversing a `Seq<(u64, Deferred)>` preserves `seq_sum(_, f_deferred_pair_refs(bid))`.
pub(crate) proof fn lemma_deferred_refs_reverse(
    s: Seq<(u64, Deferred)>,
    r: Seq<(u64, Deferred)>,
)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId|
            seq_sum(r, f_deferred_pair_refs(bid)) == seq_sum(s, f_deferred_pair_refs(bid)),
{
    assert forall|bid: BlockId|
        seq_sum(r, f_deferred_pair_refs(bid)) == seq_sum(s, f_deferred_pair_refs(bid))
    by {
        lemma_seq_sum_reverse(s, r, f_deferred_pair_refs(bid));
    };
}

/// The buffer pool of one deployment on one host.
pub struct BufferPool {
    /// Arena of live blocks (`None` for freed slots).
    pub(crate) blocks: Vec<Option<Block>>,
    /// Free-list of reusable [`BlockId`] indices in `blocks`.
    pub(crate) free_blocks: Vec<BlockId>,
    /// Per session, its classes and which of them holds stored trajectories.
    pub(crate) classes: DenseMap<ClientId, (Vec<Class>, u8)>,
    pub(crate) regions: Vec<Region>,
    /// The names of the memory spaces the sessions stated, by number.
    pub(crate) spaces: Vec<String>,
    /// The memories the sessions stated, by their bit in a block's validity; at most 64.
    pub(crate) memories: Vec<(String, Option<u32>)>,
    /// Per memory space, the sorted disjoint byte ranges in no region: the free quota.
    pub(crate) quota: Vec<Vec<(u64, u64)>>,
    /// Per memory space, its segment table.
    pub(crate) segments: Vec<Segments>,
    /// Cached keys, O(1) indexed by [`Key`].
    pub(crate) cache: DenseMap<Key, Entry>,
    pub(crate) owners: DenseMap<(ClientId, OwnerId), Owner>,
    pub(crate) groups: DenseMap<(ClientId, GroupId), Group>,
    /// By the request that started each.
    pub(crate) copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    /// The tasks whose request is not responded to yet, with the keys done so far.
    pub(crate) responses: DenseMap<(QueueId, RequestId), Vec<Key>>,
    /// The epoch of each open session.
    pub(crate) sessions: DenseMap<ClientId, u64>,
    /// Per epoch, whether it is on trial; an epoch whose update was rolled back is absent.
    pub(crate) trial: DenseMap<u64, bool>,
    /// Per queue pair, the highest owner number and the highest request number taken.
    pub(crate) numbers: DenseMap<QueueId, (u64, u64)>,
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
    pub(crate) holds: DenseMap<u64, Vec<BlockId>>,
    /// The lent owners, each with the end of its lease and the number, in its session, of the
    /// queue pair whose `Lend` took effect, which the lend's end is told to
    /// ([`Completion::Returned`]).
    pub(crate) lends: DenseMap<(ClientId, OwnerId), (u64, u16)>,
    /// What each import keeps until its task starts and ends.
    pub(crate) imports: DenseMap<(QueueId, RequestId), lends::Import>,
    /// The blocks of a lend another host's Storage Server borrowed.
    pub(crate) borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,

    /// Handoff span lifecycle events produced by the machine for the backend to emit.
    pub(crate) spans: FifoQueue<SpanEvent>,
    /// Per queue pair that owns arenas, the ledger of its arenas and its allocator's questions.
    pub(crate) ledgers: DenseMap<QueueId, Arenas>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub(crate) placing: DenseMap<u64, Placing>,
    /// The paged block that holds each place `(arena, offset)` placed for it.
    pub(crate) places: DenseMap<(u32, u64), u64>,
    /// The number of the next page set.
    pub(crate) next_set: usize,
    /// The allocators' questions, moves, freed places and refusals, for the backend.
    pub(crate) asked: FifoQueue<Output>,
    /// Control responses queued by the [`crate::Machine`] interface.
    pub(crate) responses_out: FifoQueue<Output>,
    /// The trace id of each import's request.
    pub(crate) traces: DenseMap<(QueueId, RequestId), u64>,
    /// Zero-cost ghost ledger of block references temporarily held in local variables during
    /// multi-step transitions (always empty at public boundaries, enforced by [`Self::safe_inv`]).
    #[allow(dead_code)]
    pub(crate) ghost_held: Ghost<spec_fn(BlockId) -> nat>,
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

    /// Spec predicate for concrete P8 fill-copy disjointness across all in-flight copies.
    pub closed spec fn fill_copies_disjoint_spec(&self) -> bool {
        copies_fill_disjoint(self.copies.map_view())
    }

    /// Spec predicate for strictly ascending owner block tables (`table_sorted`).
    pub closed spec fn owner_tables_sorted_spec(&self) -> bool {
        owner_tables_wf(self.owners.map_view())
    }

    /// Spec predicate: `epoch` is not on trial if present in `self.trial`.
    pub closed spec fn trial_cleared_spec(&self, epoch: u64) -> bool {
        self.trial.dom_spec().contains(epoch) ==> !self.trial.map_view()[epoch]
    }

    /// Spec predicate: no device or host cache copy retains `Some(epoch)` as its trial maker (P5).
    pub closed spec fn cache_clears_epoch_spec(&self, epoch: u64) -> bool {
        forall|k: Key|
            #![trigger self.cache.map_view()[k]]
            self.cache.dom_spec().contains(k) ==> {
                let e = self.cache.map_view()[k];
                &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                &&& match e.host {
                    Some((_, m, _)) => m != Some(epoch),
                    None => true,
                }
            }
    }

    /// Structural representation invariant (regions, quota, disjoint live runs, table wf,
    /// sorted owner tables, fill-copy disjointness, ledgers wf) without refcount balance.
    pub open(crate) spec fn struct_inv(&self) -> bool {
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
        &&& self.classes.wf()
        &&& self.cache.wf()
        &&& self.owners.wf()
        &&& owner_tables_wf(self.owners.map_view())
        &&& self.groups.wf()
        &&& self.copies.wf()
        &&& copies_fill_disjoint(self.copies.map_view())
        &&& self.responses.wf()
        &&& self.sessions.wf()
        &&& self.trial.wf()
        &&& self.numbers.wf()
        &&& self.holds.wf()
        &&& self.lends.wf()
        &&& self.imports.wf()
        &&& self.borrows.wf()
        &&& self.traces.wf()
        &&& self.completions.wf()
        &&& self.started.wf()
        &&& self.stopped.wf()
        &&& self.spans.wf()
        &&& self.responses_out.wf()
        &&& self.ledgers.wf()
        &&& forall|q: QueueId| #[trigger] self.ledgers.dom_spec().contains(q) ==> self.ledgers.map_view()[q].wf()
        &&& self.placing.wf()
        &&& self.places.wf()
        &&& self.asked.wf()
    }

    /// Exact 7-table holder reference count for `bid`.
    pub open(crate) spec fn holder_refs(&self, bid: BlockId) -> nat {
        holder_refs_fields(
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            bid,
        )
    }

    /// Exact 7-table reference-count balance across every `BlockId` (including in-flight
    /// temporary references tracked in `ghost_held`).
    pub open(crate) spec fn refs_balanced(&self) -> bool {
        refs_balanced_fields(
            self.blocks@,
            self.ghost_held@,
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
        )
    }

    /// Core verified inductive invariant of [`BufferPool`]: structural well-formedness plus
    /// exact 7-table refcount balance (allowing in-flight `ghost_held` tokens inside multi-step
    /// internal transitions).
    pub open(crate) spec fn inv(&self) -> bool {
        &&& self.struct_inv()
        &&& self.refs_balanced()
    }

    /// Quiescent public safety invariant enforced across every external [`BufferPool`] and
    /// [`crate::Machine`] boundary: `self.inv()` with zero unattached `ghost_held` tokens.
    pub open(crate) spec fn safe_inv(&self) -> bool {
        &&& self.inv()
        &&& ghost_held_empty_map(self.ghost_held@)
    }

    /// Helper lemma: any `bid` with `holder_refs(bid) + held_at(ghost_held, bid) > 0` is a live
    /// arena block.
    pub(crate) proof fn lemma_held_is_live(&self, bid: BlockId)
        requires
            self.refs_balanced(),
            self.holder_refs(bid) + held_at(self.ghost_held@, bid) > 0,
        ensures
            (bid as int) < self.blocks@.len(),
            self.blocks@[bid as int].is_some(),
            self.blocks@[bid as int].unwrap().refs > 0,
    {
        assert(block_refs_ok_fields(
            self.blocks@,
            self.ghost_held@,
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            bid,
        ));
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
            res.safe_inv(),
            res.now_spec() == 0,
            res.num_regions_spec() == 0,
            spec::spec_init(res.spec_view()),
    {
        let res = Self {
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            classes: DenseMap::new(),
            regions: Vec::new(),
            spaces: Vec::new(),
            memories: Vec::new(),
            quota: Vec::new(),
            segments: Vec::new(),
            cache: DenseMap::new(),
            owners: DenseMap::new(),
            groups: DenseMap::new(),
            copies: DenseMap::new(),
            responses: DenseMap::new(),
            sessions: DenseMap::new(),
            trial: DenseMap::new(),
            numbers: DenseMap::new(),
            limits,
            now: 0,
            completions: Queue::new(),
            started: Queue::new(),
            stopped: Queue::new(),
            holds: DenseMap::new(),
            lends: DenseMap::new(),
            imports: DenseMap::new(),
            borrows: DenseMap::new(),
            spans: FifoQueue::new(),
            responses_out: FifoQueue::new(),
            traces: DenseMap::new(),
            ledgers: DenseMap::new(),
            placing: DenseMap::new(),
            places: DenseMap::new(),
            next_set: 0,
            asked: FifoQueue::new(),
            ghost_held: Ghost(held_empty()),
        };
        proof {
            res.lemma_new_refines_spec_safety();
        }
        res
    }

    /// Bounds every task that starts from now on by `transfer_ns` and `put_ns` in nanoseconds.
    pub fn set_deadlines_ns(&mut self, transfer_ns: u64, put_ns: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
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
                self.inv(),
                0 <= i <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - i,
        {
            if self.groups.val_at(i).deferred.len() > 0 {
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
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        self.completions.pop_front()
    }

    /// The next task to start, in order.
    pub fn next_started(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        self.started.pop_front()
    }

    /// The next task to stop (past its deadline, or of a closed session), in order.
    pub fn next_stopped(&mut self) -> Option<(QueueId, RequestId)>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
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
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        self.spans.pop_front()
    }

    /// The next output the arena ledgers send to the backend, in order: a question for an
    /// allocator, a move to carry out, freed pages, or a count of refused answers.
    pub fn next_asked(&mut self) -> Option<Output>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
            spec::spec_next(old(self).spec_view(), final(self).spec_view()),
    {
        self.asked.pop_front()
    }

    // -------------------------------------------------------------------------
    // Arena readers & mutators
    // -------------------------------------------------------------------------

    pub(crate) fn block_refs(&self, id: BlockId) -> (res: u32)
        ensures
            res == if (id as int) < self.blocks@.len() {
                match self.blocks@[id as int] {
                    Some(b) => b.refs,
                    None => 0u32,
                }
            } else {
                0u32
            },
    {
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

    /// Whether a block holds pages of an arena: a block of a context class.
    pub(crate) fn block_paged(&self, id: BlockId) -> bool {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.paged.is_some(),
                None => false,
            }
        } else {
            false
        }
    }

    /// The ledger whose arenas hold a paged block's pages, by its name in the pool, and the
    /// page set the ledger knows the block by.
    pub(crate) fn block_page_set(&self, id: BlockId) -> Option<(QueueId, usize)> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => Some((paged.ledger, paged.set)),
                    None => None,
                },
                None => None,
            }
        } else {
            None
        }
    }

    /// Whether a page of block `id` is in a move another queue pair's workers carry out than
    /// `queue`'s: only the carrier's tables are repointed at its end, so `queue` may neither pin
    /// nor copy the block until the move ended.
    pub(crate) fn moved_elsewhere(&self, queue: QueueId, id: BlockId) -> bool
        requires
            self.inv(),
    {
        match self.block_page_set(id) {
            Some((ledger, set)) => match self.ledger_find(ledger) {
                Some(lidx) => self.ledgers.val_at(lidx).foreign_move(set, queue),
                None => false,
            },
            None => false,
        }
    }

    /// The tables, or a copy, of queue pair `queue` name the pages of block `id` (a pin of its
    /// key, or a clone that reads it): when the block is paged and `queue` does not hold its
    /// ledger's lease, the ledger makes it unmovable ([`arena::Input::Pin`]).
    pub(crate) fn pin_pages(&mut self, queue: QueueId, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).copies.dom_spec().subset_of(old(self).copies.dom_spec()),
    {
        if let Some((ledger, set)) = self.block_page_set(id) {
            let effects = self.ledger_take(ledger, arena::Input::Pin { queue, block: set });
            self.apply(effects);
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

    /// The place of a run of units of its region, as the queue pairs state places: the region's
    /// number as the arena's, in the bytes of one rank's part of its units.
    pub(crate) fn run_page(&self, run: Run) -> Page {
        let part = if (run.region() as usize) < self.regions.len() {
            self.regions[run.region() as usize].part_bytes
        } else {
            0
        };
        Page {
            arena: run.region() as u32,
            offset: util::sat_mul_u64(run.first() as u64, part),
            bytes: util::sat_mul_u64(run.count() as u64, part),
        }
    }

    /// A block's places, as the queue pairs state them: a paged block's pages that lie in its
    /// arena, then its runs, which a crossing into a group of another memory takes in a region
    /// that group receives the class in; a block of a region its runs.
    pub(crate) fn block_stated(&self, id: BlockId) -> Vec<Page> {
        let mut out: Vec<Page> = Vec::new();
        if id >= self.blocks.len() {
            return out;
        }
        if let Some(b) = &self.blocks[id] {
            if let Some(paged) = &b.paged {
                let mut i: usize = 0;
                while i < paged.pages.len()
                    invariant
                        0 <= i <= paged.pages@.len(),
                    decreases paged.pages@.len() - i,
                {
                    if let crate::storage::Location::Page(p) = paged.pages[i] {
                        out.push(p);
                    }
                    i = i + 1;
                }
            }
            let mut i: usize = 0;
            while i < b.runs.len()
                invariant
                    0 <= i <= b.runs@.len(),
                decreases b.runs@.len() - i,
            {
                out.push(self.run_page(b.runs[i]));
                i = i + 1;
            }
        }
        out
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

    /// Whether a block can be committed under a key: a block of a region holds one run, a paged
    /// block its placed pages and no run a crossing added.
    pub(crate) fn block_committable(&self, id: BlockId) -> bool {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => b.runs.len() == 0 && paged.pages.len() > 0,
                    None => b.runs.len() == 1,
                },
                None => false,
            }
        } else {
            false
        }
    }

    pub(crate) fn block_single_run(&self, id: BlockId) -> Option<Page> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) if b.runs.len() == 1 => Some(self.run_page(b.runs[0])),
                _ => None,
            }
        } else {
            None
        }
    }

    /// Increments the reference count of a live arena block (saturating at `u32::MAX`).
    pub(crate) fn retain_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
            ((id as int) < old(self).blocks@.len() && old(self).blocks@[id as int].is_some())
                ==> held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1)),
            !((id as int) < old(self).blocks@.len() && old(self).blocks@[id as int].is_some())
                ==> final(self).ghost_held@ == old(self).ghost_held@,
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let ghost pre_gh = self.ghost_held@;
            let mut slot = self.blocks[id].take();
            let ghost mut retained = false;
            if let Some(mut b) = slot {
                b.refs = sat_add_u32(b.refs, 1);
                slot = Some(b);
                proof {
                    retained = true;
                }
            }
            self.blocks.set(id, slot);
            proof {
                if retained {
                    self.ghost_held = Ghost(held_inc(pre_gh, id, 1));
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        ));
                    };
                } else {
                    assert(self.blocks@ =~= pre_blocks);
                }
            }
        }
    }

    /// Increments `owned` of a live arena block.
    pub(crate) fn own_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = sat_add_u32(b.owned, 1);
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                };
            }
        }
    }

    /// Decrements `owned` of a live arena block (saturating at 0).
    pub(crate) fn disown_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot: Option<Block> = None;
            self.blocks.set_and_swap(id, &mut slot);
            if let Some(mut b) = slot {
                if b.owned > 0 {
                    b.owned = b.owned - 1;
                }
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                };
            }
        }
    }

    /// Updates `valid` of a live arena block.
    pub(crate) fn set_block_valid(&mut self, id: BlockId, valid: Validity)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.valid = valid;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                };
            }
        }
    }

    /// Updates `cached` of a live arena block (requires only `struct_inv` so `recount` may call it).
    pub(crate) fn set_block_cached(&mut self, id: BlockId, cached: Option<Key>)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            final(self).ghost_held@ == old(self).ghost_held@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some()
                    ==> final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs)
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.cached = cached;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        ));
                    };
                }
            }
        }
    }

    /// Sets `owned` of a live arena block directly (for `recount`).
    pub(crate) fn set_block_owned(&mut self, id: BlockId, owned: u32)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            final(self).ghost_held@ == old(self).ghost_held@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some()
                    ==> final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs)
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = owned;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        ));
                    };
                }
            }
        }
    }

    /// Sets `refs` of a live arena block directly (must be `>= 1`, for `recount` and `reclaim`).
    pub(crate) fn set_block_refs(&mut self, id: BlockId, refs: u32)
        requires
            old(self).struct_inv(),
            refs > 0,
        ensures
            final(self).struct_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            (id as int) < old(self).blocks@.len() ==> match old(self).blocks@[id as int] {
                Some(ob) => final(self).blocks@[id as int].is_some()
                    && final(self).blocks@[id as int].unwrap().refs == refs
                    && final(self).blocks@[id as int].unwrap().runs@ == ob.runs@,
                None => final(self).blocks@[id as int].is_none(),
            },
    {
        if id < self.blocks.len() {
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = refs;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
            }
        }
    }

    /// Allocates a free slot in `self.blocks` (reusing `self.free_blocks` when possible)
    /// and stores `block` into it, adding `block.refs` temporary ghost references for the new id.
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
            held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, block.refs as nat)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int] == Some(block),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b].is_some(),
    {
        let mut reused: Option<BlockId> = None;
        while self.free_blocks.len() > 0
            invariant_except_break
                reused.is_none(),
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                self.classes == old(self).classes,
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
        let ghost pre_gh = self.ghost_held@;
        let ghost bref = block.refs;
        match reused {
            Some(slot) => {
                self.blocks.set(slot, Some(block));
                proof {
                    self.ghost_held = Ghost(held_inc(pre_gh, slot, bref as nat));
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
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ) by {
                        assert(block_refs_ok_fields(
                            old_blocks,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        ));
                    };
                }
                slot
            }
            None => {
                let id = self.blocks.len();
                self.blocks.push(Some(block));
                proof {
                    self.ghost_held = Ghost(held_inc(pre_gh, id, bref as nat));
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
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ) by {
                        assert(block_refs_ok_fields(
                            old_blocks,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        ));
                    };
                }
                id
            }
        }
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
            match res {
                Some(id) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1)),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b].is_some(),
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
            match res {
                Some((id, _)) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1)),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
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
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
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
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                bid,
            ) by {
                assert(block_refs_ok_fields(
                    old_blocks,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ));
            };
        }
        true
    }

    /// R2: runs return to a region only here, and only with the last
    /// reference to the block; otherwise the block lives on with its other
    /// holders.
    ///
    /// A closed region drains: no session names it, so no hit may find a copy in it and no block
    /// takes its units again. A cached block of a closed region whose other holders let go of it
    /// leaves the cache with them, and the units a block of a closed region returns leave the
    /// region, their bytes back in its memory space's quota. So a closed region's units count
    /// exactly the units its live blocks hold, and once none does it is retired
    /// ([`Self::retired`]).
    pub(crate) fn reclaim(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        proof {
            self.lemma_held_is_live(id);
        }
        if id >= self.blocks.len() {
            return;
        }
        let refs = match &self.blocks[id] {
            Some(b) => b.refs,
            None => return,
        };
        if refs == u32::MAX {
            // Sticky `u32::MAX` saturation: keep block alive, consume the caller's ghost ref.
            let ghost pre_gh = self.ghost_held@;
            proof {
                self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                };
            }
            return;
        }
        if refs > 1 {
            let ghost pre_blocks = self.blocks@;
            let ghost pre_gh = self.ghost_held@;
            self.set_block_refs(id, refs - 1);
            proof {
                self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                };
            }
            // The holder left was the cache: in a closed region it lets go too.
            if refs != 2 || !self.uncache_closed(id) {
                return;
            }
        }
        // Last reference: its runs go back to their regions, its pages to their ledger.
        self.reclaim_last(id);
    }

    /// Reclaims the final reference to live block `id` (`refs == 1`): clears its slot,
    /// returns its runs to their regions (and closed regions to quota), and releases its pages.
    fn reclaim_last(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
            (id as int) < old(self).blocks@.len(),
            old(self).blocks@[id as int].is_some(),
            old(self).blocks@[id as int].unwrap().refs == 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let ghost pre_blocks = self.blocks@;
        let ghost pre_gh = self.ghost_held@;
        proof {
            assert(block_refs_ok_fields(
                pre_blocks,
                pre_gh,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                id,
            ));
            assert(held_at(pre_gh, id) >= 1);
            assert(pre_blocks[id as int].is_some() && pre_blocks[id as int].unwrap().refs == 1);
            assert(self.holder_refs(id) == 0 && held_at(pre_gh, id) == 1);
        }
        let mut taken: Option<Block> = None;
        self.blocks.set_and_swap(id, &mut taken);
        self.free_blocks.push(id);
        proof {
            self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                bid,
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    pre_gh,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ));
            };
        }
        let block = match taken {
            Some(b) => b,
            None => return,
        };
        let is_row = block.class.is_none();
        let paged = block.paged;
        let runs = block.runs;
        let mut i: usize = 0;
        while i < runs.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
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
        // The units returned to a closed region leave it, their bytes back in its quota.
        let mut j: usize = 0;
        while j < runs.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                0 <= j <= runs@.len(),
            decreases runs@.len() - j,
        {
            let region = runs[j].region;
            if (region as usize) < self.regions.len() && self.regions[region as usize].is_closed() {
                self.close_region_and_return_quota(region);
            }
            j = j + 1;
        }
        self.release_pages(paged);
    }

    /// Takes block `id` out of the cache when it is a copy of a closed region whose only holder
    /// left is the cache (its count of references is 1 and a cache entry names it): the copy
    /// leaves its entry, the entry goes with its last copy, and the block names no key. Returns
    /// whether it did; the caller then drops the block's last reference. Nothing else changes.
    fn uncache_closed(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            res ==> (
                held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                && (id as int) < final(self).blocks@.len()
                && final(self).blocks@[id as int].is_some()
                && final(self).blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
    {
        if self.block_refs(id) != 1 {
            return false;
        }
        let key = match self.block_cached(id) {
            Some(key) => key,
            None => return false,
        };
        let region = self.block_region(id) as usize;
        if region >= self.regions.len() || !self.regions[region].is_closed() {
            return false;
        }
        let cidx = match self.cache_find(&key) {
            Some(i) => i,
            None => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.cache.val_at(cidx).device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                self.cache == old(self).cache,
                cidx < self.cache.keys_spec().len(),
                dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache.vals_spec()[cidx as int].device@.len()
                        && self.cache.vals_spec()[cidx as int].device@[at as int].0 == id,
                    None => true,
                },
            decreases dev_len - i,
        {
            if self.cache.val_at(cidx).device[i].0 == id {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_at = match self.cache.val_at(cidx).host {
            Some((hid, _, _)) => dev_at.is_none() && hid == id,
            None => false,
        };
        if dev_at.is_none() && !host_at {
            return false;
        }
        // Mutate the cache entry via `swap_val` to avoid double-borrowing `self.cache`.
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        match dev_at {
            Some(at) => {
                let _ = entry.device.remove(at);
            }
            None => {
                entry.host = None;
            }
        }
        let empty = entry.device.len() == 0 && entry.host.is_none() && !entry.remote;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        let ghost mid_cache = self.cache.vals_spec();
        if empty {
            let _ = self.cache.remove_at(cidx);
        }
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, id, 1));
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                bid,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ));
                match dev_at {
                    Some(at) => {
                        lemma_seq_sum_remove(pre_entry.device@, at as int, f_device_refs(bid));
                    }
                    None => {}
                }
                assert(entry_refs(pre_entry, bid) == entry_refs(new_entry, bid) + (if bid == id { 1nat } else { 0nat }));
                assert(mid_cache =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(bid));
                if empty {
                    assert(entry_refs(new_entry, bid) == 0);
                    lemma_seq_sum_swap_remove(mid_cache, cidx as int, f_entry_refs(bid));
                }
            };
        }
        self.set_block_cached(id, None);
        true
    }

    /// A paged block of class `class`, valid in `valid`, whose pages `paged` names: held by the
    /// owner's table and by its placement (`refs == 2`), private to the owner.
    pub(crate) fn alloc_paged_block(&mut self, class: u8, valid: Validity, paged: Paged) -> (id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 2)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int].is_some(),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b].is_some(),
    {
        let mut block = Block::new(Some(class), Vec::new(), valid, 1, 2);
        block.paged = Some(paged);
        self.insert_arena_block(block)
    }

    /// Disowns an owner's slot and all private table entries, returning all its block ids
    /// (slot first) for retirement or reclamation.
    pub(crate) fn disown_owner(&mut self, found: Owner) -> (blocks: Vec<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            forall|bid: BlockId| bid_seq_count(blocks@, bid) == owner_refs(found, bid),
    {
        self.disown_block(found.slot);
        let mut blocks: Vec<BlockId> = Vec::new();
        blocks.push(found.slot);
        proof {
            assert forall|bid: BlockId|
                bid_seq_count(blocks@, bid)
                    == (if found.slot == bid { 1nat } else { 0nat })
                        + seq_sum(found.tables@.subrange(0, 0), f_owner_table_refs(bid))
            by {
                lemma_seq_sum_push(Seq::empty(), found.slot, f_bid_count(bid));
            };
        }
        let mut ti: usize = 0;
        while ti < found.tables.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                0 <= ti <= found.tables@.len(),
                forall|bid: BlockId|
                    bid_seq_count(blocks@, bid)
                        == (if found.slot == bid { 1nat } else { 0nat })
                            + seq_sum(found.tables@.subrange(0, ti as int), f_owner_table_refs(bid)),
            decreases found.tables@.len() - ti,
        {
            let ghost pre_blocks = blocks@;
            let table = &found.tables[ti];
            let mut tj: usize = 0;
            while tj < table.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups == old(self).groups,
                    0 <= ti < found.tables@.len(),
                    table@ == found.tables@[ti as int]@,
                    0 <= tj <= table@.len(),
                    forall|bid: BlockId|
                        bid_seq_count(blocks@, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj as int), bid),
                decreases table@.len() - tj,
            {
                let held = table[tj].1;
                let bid_val = held.block_id();
                if held.is_private() {
                    self.disown_block(bid_val);
                }
                let ghost before_push = blocks@;
                blocks.push(bid_val);
                proof {
                    assert(table@.subrange(0, tj as int).push(table@[tj as int])
                        =~= table@.subrange(0, tj + 1));
                    assert forall|bid: BlockId|
                        bid_seq_count(blocks@, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj + 1), bid)
                    by {
                        assert(bid_seq_count(before_push, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj as int), bid));
                        lemma_seq_sum_push(before_push, bid_val, f_bid_count(bid));
                        lemma_seq_sum_push(
                            table@.subrange(0, tj as int),
                            table@[tj as int],
                            f_held_refs(bid),
                        );
                    };
                }
                tj = tj + 1;
            }
            proof {
                assert(table@.subrange(0, table@.len() as int) =~= table@);
                assert(found.tables@.subrange(0, ti + 1).drop_last() =~= found.tables@.subrange(0, ti as int));
                assert(found.tables@.subrange(0, ti + 1).last() == found.tables@[ti as int]);
            }
            ti = ti + 1;
        }
        proof {
            assert(found.tables@.subrange(0, found.tables@.len() as int) =~= found.tables@);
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
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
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
    pub(crate) fn shrink_region_to_quota(&mut self, region: u8, end: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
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
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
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
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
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
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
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
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        self.regions[idx].reopen();
    }

    pub(crate) fn recount_all_regions(&mut self)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            final(self).ghost_held@ == old(self).ghost_held@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                self.struct_inv(),
                old(self).refs_balanced() ==> self.refs_balanced(),
                self.ghost_held@ == old(self).ghost_held@,
                same_state(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.blocks@ == old(self).blocks@,
                self.cache == old(self).cache,
                self.owners == old(self).owners,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                0 <= i <= self.regions@.len(),
            decreases self.regions@.len() - i,
        {
            self.regions[i].recount();
            proof {
                assert(regions_state(self.regions@) =~= regions_state(old(self).regions@));
            }
            i = i + 1;
        }
    }

    // -------------------------------------------------------------------------
    // Verified O(1) DenseMap-backed table helpers
    // -------------------------------------------------------------------------

    /// O(1) hash lookup in `self.cache`.
    pub(crate) fn cache_find(&self, key: &Key) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => idx < self.cache.keys_spec().len()
                    && self.cache.keys_spec()[idx as int] == *key,
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.find(key)
    }

    pub(crate) fn cache_get(&self, key: &Key) -> (res: Option<&Entry>)
        requires
            self.inv(),
        ensures
            match res {
                Some(v) => self.cache.dom_spec().contains(*key) && *v == self.cache.map_view()[*key],
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.get(key)
    }

    pub(crate) fn cache_ensure(&mut self, key: Key, class: u8, tokens: u16) -> (idx: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
            idx < final(self).cache.keys_spec().len(),
            !old(self).cache.dom_spec().contains(key) ==> final(self).cache.vals_spec()[idx as int].host.is_none(),
    {
        let ghost pre_cache = self.cache.vals_spec();
        proof {
            self.cache.lemma_wf_lens();
        }
        let entry = Entry {
            class,
            device: Vec::new(),
            host: None,
            tokens,
            remote: false,
        };
        let ghost new_e = entry;
        let idx = self.cache.insert_or_get_index(key, entry);
        proof {
            if !old(self).cache.dom_spec().contains(key) {
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    bid,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        bid,
                    ));
                    assert(entry_refs(new_e, bid) == 0);
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_refs(bid));
                };
                assert(self.cache.vals_spec()[idx as int] == new_e);
            }
        }
        idx
    }

    /// Marks cache entry `eidx` as acknowledged by the remote store without altering any block refs.
    pub(crate) fn cache_mark_remote(&mut self, eidx: usize)
        requires
            old(self).inv(),
            eidx < old(self).cache.keys_spec().len(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_e = pre_cache[eidx as int];
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(eidx, &mut entry);
        entry.remote = true;
        let ghost new_e = entry;
        self.cache.swap_val(eidx, &mut entry);
        proof {
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert(entry_refs(new_e, b) == entry_refs(pre_e, b));
                assert(self.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_refs(b));
            };
        }
    }

    /// Appends a device copy `(bid, maker)` to `self.cache` at `cidx`, transferring 1 reference
    /// from `ghost_held` into `self.cache`.
    pub(crate) fn cache_push_device(&mut self, cidx: usize, bid: BlockId, maker: Option<u64>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            held_at(old(self).ghost_held@, bid) >= 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        entry.device.push((bid, maker));
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
        }
    }

    /// Sets the host copy of `self.cache` at `cidx` (previously `None`), transferring 1 reference
    /// from `ghost_held` into `self.cache` when `host` is `Some((hid, _, _))`.
    pub(crate) fn cache_set_host(
        &mut self,
        cidx: usize,
        host: Option<(BlockId, Option<u64>, Encoding)>,
    )
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            old(self).cache.vals_spec()[cidx as int].host.is_none(),
            match host {
                Some((hid, _, _)) => held_at(old(self).ghost_held@, hid) >= 1,
                None => true,
            },
        ensures
            final(self).inv(),
            match host {
                Some((hid, _, _)) => held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, hid, 1)),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        entry.host = host;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            match host {
                Some((hid, _, _)) => {
                    self.ghost_held = Ghost(held_dec(pre_gh, hid, 1));
                }
                None => {}
            }
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
        }
    }

    /// Inserts `(pos, held)` into `self.owners.val_at(oidx).tables[class]`, returning any previous
    /// entry. Transfers 1 reference of `held.block_id()` from `ghost_held` into `self.owners` and
    /// moves any displaced `prev.block_id()`'s reference into `ghost_held`.
    pub(crate) fn owner_table_insert(
        &mut self,
        oidx: usize,
        class: u8,
        pos: u32,
        held: Held,
    ) -> (prev: Option<Held>)
        requires
            old(self).inv(),
            oidx < old(self).owners.keys_spec().len(),
            (class as usize) < old(self).owners.vals_spec()[oidx as int].tables@.len(),
            held_at(old(self).ghost_held@, held.block_id_spec()) >= 1,
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                + (if held.block_id_spec() == b { 1nat } else { 0nat })
                == held_at(old(self).ghost_held@, b)
                    + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut owner = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.owners.swap_val(oidx, &mut owner);
        let prev = if (class as usize) < owner.tables.len() {
            let mut tbl: Vec<(u32, Held)> = Vec::new();
            owner.tables.set_and_swap(class as usize, &mut tbl);
            let p = table_insert(&mut tbl, pos, held);
            owner.tables.set_and_swap(class as usize, &mut tbl);
            p
        } else {
            None
        };
        let ghost new_owner = owner;
        self.owners.swap_val(oidx, &mut owner);
        proof {
            let dec_gh = held_dec(pre_gh, held.block_id_spec(), 1);
            self.ghost_held = Ghost(match prev {
                Some(h) => held_inc(dec_gh, h.block_id_spec(), 1),
                None => dec_gh,
            });
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_refs(b),
                );
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
        }
        prev
    }

    /// Updates `self.owners.val_at(oidx).moving`.
    pub(crate) fn owner_set_moving(&mut self, oidx: usize, moving: bool)
        requires
            old(self).inv(),
            oidx < old(self).owners.keys_spec().len(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_owners = self.owners.vals_spec();
        let mut owner = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.owners.swap_val(oidx, &mut owner);
        owner.moving = moving;
        let ghost new_owner = owner;
        self.owners.swap_val(oidx, &mut owner);
        proof {
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
        }
    }

    /// Appends `key` to `self.responses` at `ridx`.
    pub(crate) fn responses_push(&mut self, ridx: usize, key: Key)
        requires
            old(self).inv(),
            ridx < old(self).responses.keys_spec().len(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        let mut keys: Vec<Key> = Vec::new();
        self.responses.swap_val(ridx, &mut keys);
        keys.push(key);
        self.responses.swap_val(ridx, &mut keys);
    }

    /// Returns the copy of `self.cache` at `cidx` lying in `region` (device or host), if any.
    pub(crate) fn entry_copy_in_at(&self, cidx: usize, region: u8) -> Option<BlockId>
        requires
            self.inv(),
            cidx < self.cache.keys_spec().len(),
    {
        let entry = self.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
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
        requires
            self.owners.wf(),
        ensures
            match res {
                Some(idx) => idx < self.owners.keys_spec().len()
                    && self.owners.keys_spec()[idx as int] == (client, owner),
                None => !self.owners.dom_spec().contains((client, owner)),
            },
    {
        self.owners.find(&(client, owner))
    }

    pub(crate) fn owners_remove(&mut self, client: ClientId, owner: OwnerId) -> (res: Option<Owner>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(o) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + owner_refs(o, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.owners.remove(&(client, owner));
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let o = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_owners.len()
                    && old(self).owners.keys_spec()[idx] == (client, owner)
                    && pre_owners[idx] == o
                    && self.owners.vals_spec() =~= if idx == pre_owners.len() - 1 {
                        pre_owners.drop_last()
                    } else {
                        pre_owners.update(idx, pre_owners.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| owner_refs(o, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_refs(b));
                };
            }
        }
        res
    }

    pub(crate) fn groups_find(&self, client: ClientId, group: GroupId) -> (res: Option<usize>)
        requires
            self.groups.wf(),
        ensures
            match res {
                Some(idx) => idx < self.groups.keys_spec().len()
                    && self.groups.keys_spec()[idx as int] == (client, group),
                None => !self.groups.dom_spec().contains((client, group)),
            },
    {
        self.groups.find(&(client, group))
    }

    /// Drops one deferred work item removed from a closed/replaced group, releasing its refs.
    pub(crate) fn drop_deferred(&mut self, work: Deferred)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let ghost pre_gh = self.ghost_held@;
        match work {
            Deferred::Release { blocks } => {
                let mut bi: usize = 0;
                while bi < blocks.len()
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        0 <= bi <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                    decreases blocks@.len() - bi,
                {
                    proof {
                        assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                        lemma_seq_sum_concat(
                            blocks@.subrange(0, bi as int),
                            blocks@.subrange(bi as int, blocks@.len() as int),
                            f_bid_count(blocks@[bi as int]),
                        );
                        lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                        assert(held_at(self.ghost_held@, blocks@[bi as int]) >= 1);
                    }
                    self.reclaim(blocks[bi]);
                    proof {
                        assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                        assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                            == held_at(pre_gh, b)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                        };
                    }
                    bi = bi + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                }
            }
            Deferred::Commit { block, .. } => {
                self.disown_block(block);
                self.reclaim(block);
            }
            Deferred::Replicate {
                queue,
                request,
                block,
                ..
            } => {
                let _ = self.responses_remove((queue, request));
                self.reclaim(block);
            }
            Deferred::Lend { .. } | Deferred::Finish { .. } => {}
        }
    }

    pub(crate) fn groups_insert(&mut self, client: ClientId, group: GroupId, found: Group)
        requires
            old(self).inv(),
            found.deferred@.len() == 0,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost new_g = found;
        let prev = self.groups.insert((client, group), found);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
        }
        match prev {
            None => {
                proof {
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_push(pre_groups, new_g, f_group_refs(b));
                    };
                }
            }
            Some(mut old_g) => {
                proof {
                    let idx = choose|idx: int|
                        0 <= idx < pre_groups.len()
                        && old(self).groups.keys_spec()[idx] == (client, group)
                        && pre_groups[idx] == old_g
                        && self.groups.vals_spec() =~= pre_groups.update(idx, new_g);
                    self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| group_refs(old_g, b)));
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_update(pre_groups, idx, new_g, f_group_refs(b));
                    };
                }
                while old_g.deferred.len() > 0
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(pre_gh, b) + seq_sum(old_g.deferred@, f_deferred_pair_refs(b)),
                    decreases old_g.deferred@.len(),
                {
                    let ghost pre_def = old_g.deferred@;
                    if let Some((_, work)) = old_g.deferred.pop() {
                        proof {
                            assert(pre_def.drop_last() =~= old_g.deferred@);
                            assert(pre_def.last().1 == work);
                        }
                        self.drop_deferred(work);
                    }
                }
            }
        }
    }

    pub(crate) fn groups_remove(&mut self, client: ClientId, group: GroupId) -> (res: Option<Group>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(g) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + group_refs(g, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.groups.remove(&(client, group));
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let g = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_groups.len()
                    && old(self).groups.keys_spec()[idx] == (client, group)
                    && pre_groups[idx] == g
                    && self.groups.vals_spec() =~= if idx == pre_groups.len() - 1 {
                        pre_groups.drop_last()
                    } else {
                        pre_groups.update(idx, pre_groups.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| group_refs(g, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        pre_groups,
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_groups, idx, f_group_refs(b));
                };
            }
        }
        res
    }

    pub(crate) fn classes_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.classes.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.classes.keys_spec().len()
                    &&& self.classes.keys_spec()[idx as int] == client
                },
                None => !self.classes.dom_spec().contains(client),
            },
    {
        self.classes.find(&client)
    }

    pub(crate) fn classes_insert(&mut self, client: ClientId, classes: Vec<Class>, trajectory: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.classes.insert(client, (classes, trajectory));
    }

    pub(crate) fn classes_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.classes.remove(&client);
    }

    pub(crate) fn sessions_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.sessions.wf(),
        ensures
            match res {
                Some(idx) => idx < self.sessions.keys_spec().len(),
                None => true,
            },
    {
        self.sessions.find(&client)
    }

    pub(crate) fn sessions_insert(&mut self, client: ClientId, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.sessions.insert(client, epoch);
    }

    pub(crate) fn sessions_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.sessions.remove(&client);
    }

    pub(crate) fn trial_find(&self, epoch: u64) -> (res: Option<usize>)
        requires
            self.trial.wf(),
        ensures
            match res {
                Some(idx) => idx < self.trial.keys_spec().len(),
                None => true,
            },
    {
        self.trial.find(&epoch)
    }

    fn numbers_find(&self, queue: QueueId) -> (res: Option<usize>)
        requires
            self.numbers.wf(),
        ensures
            match res {
                Some(idx) => idx < self.numbers.keys_spec().len(),
                None => true,
            },
    {
        self.numbers.find(&queue)
    }

    pub(crate) fn numbers_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let mut kept: DenseMap<QueueId, (u64, u64)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.numbers.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                kept.wf(),
                0 <= i <= self.numbers.keys_spec().len(),
            decreases self.numbers.keys_spec().len() - i,
        {
            let q = *self.numbers.key_at(i);
            if q.0 != client {
                let v = *self.numbers.val_at(i);
                let _ = kept.insert(q, v);
            }
            i = i + 1;
        }
        self.numbers = kept;
    }

    /// Drops the completions of session `client` not yet written: its queue pairs are gone.
    pub(crate) fn completions_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).completions.view()
                == completions_of_others(old(self).completions.view(), client),
            final(self).started.view() == old(self).started.view(),
            final(self).stopped.view() == old(self).stopped.view(),
            final(self).spans.view() == old(self).spans.view(),
            final(self).asked.view() == old(self).asked.view(),
            final(self).responses_out.view() == old(self).responses_out.view(),
    {
        let ghost all = self.completions.view();
        let mut kept: Queue<(QueueId, RequestId, Completion)> = Queue::new();
        while !self.completions.is_empty()
            invariant
                self.completions.wf(),
                kept.wf(),
                self.completions.view().len() <= all.len(),
                // `kept` is what the loop dropped down to of the popped prefix of `all`.
                self.completions.view() =~= all.subrange(
                    all.len() - self.completions.view().len(),
                    all.len() as int,
                ),
                kept.view() == completions_of_others(
                    all.subrange(0, all.len() - self.completions.view().len()),
                    client,
                ),
            decreases self.completions.view().len(),
        {
            let ghost done = all.len() - self.completions.view().len();
            if let Some(item) = self.completions.pop_front() {
                let ghost before = all.subrange(0, done);
                let ghost after = all.subrange(0, done + 1);
                proof {
                    assert(item == all[done]);
                    assert(after.drop_last() =~= before);
                    assert(after.last() == item);
                    assert(completions_of_others(after, client) == if item.0.0 != client {
                        completions_of_others(before, client).push(item)
                    } else {
                        completions_of_others(before, client)
                    });
                }
                if item.0.0 != client {
                    kept.push_back(item);
                }
                proof {
                    assert(all.len() - self.completions.view().len() == done + 1);
                }
            }
        }
        proof {
            assert(all.subrange(0, all.len() as int) =~= all);
        }
        self.completions = kept;
    }

    pub(crate) fn copies_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.copies.wf(),
        ensures
            match res {
                Some(idx) => idx < self.copies.keys_spec().len()
                    && self.copies.keys_spec()[idx as int] == task,
                None => !self.copies.dom_spec().contains(task),
            },
    {
        self.copies.find(&task)
    }

    pub(crate) fn copies_insert(&mut self, task: (QueueId, RequestId), copies: Vec<Copy>)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains(task),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= copy_list_refs(copies@, b),
            copy_list_fill_disjoint(copies@),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], old(self).copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && old(self).copies.dom_spec().contains(k)
                    && k != task
                    && 0 <= j < old(self).copies.map_view()[k]@.len()
                ==> copy_fill_disjoint_pair(copies@[i], old(self).copies.map_view()[k]@[j]),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + copy_list_refs(copies@, b)
                == held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies.map_view() =~= old(self).copies.map_view().insert(task, copies),
    {
        let ghost pre = self.copies.map_view();
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost ins_cs = copies;
        let _ = self.copies.insert(task, copies);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| copy_list_refs(ins_cs@, b)));
            let post = self.copies.map_view();
            assert forall|k1: (QueueId, RequestId), k2: (QueueId, RequestId), i1: int, i2: int|
                #![trigger post[k1]@[i1], post[k2]@[i2]]
                post.dom().contains(k1)
                    && post.dom().contains(k2)
                    && k1 != k2
                    && 0 <= i1 < post[k1]@.len()
                    && 0 <= i2 < post[k2]@.len()
                implies copy_fill_disjoint_pair(post[k1]@[i1], post[k2]@[i2])
            by {
                if k1 == task {
                    assert(post[k2] == pre[k2]);
                } else if k2 == task {
                    assert(post[k1] == pre[k1]);
                    assert(copy_fill_disjoint_pair(post[k2]@[i2], pre[k1]@[i1]));
                    let m1 = pre[k1]@[i1].memory.0;
                    let m2 = post[k2]@[i2].memory.0;
                    assert((m1 & m2) == (m2 & m1)) by (bit_vector);
                } else {
                    assert(post[k1] == pre[k1] && post[k2] == pre[k2]);
                }
            };
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_refs(b));
            };
        }
    }

    /// Pops and returns the first copy from `self.copies` at `cidx`, transferring its references
    /// to `ghost_held`, along with whether the remaining list is empty.
    pub(crate) fn copies_pop_first(&mut self, cidx: usize) -> (res: (Copy, bool))
        requires
            old(self).inv(),
            cidx < old(self).copies.keys_spec().len(),
            old(self).copies.vals_spec()[cidx as int]@.len() > 0,
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + copy_refs(res.0, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.dom_spec() == old(self).copies.dom_spec(),
            final(self).copies.keys_spec() == old(self).copies.keys_spec(),
            res.1 ==> final(self).copies.map_view()[old(self).copies.keys_spec()[cidx as int]]@.len() == 0,
    {
        let ghost pre_copies_vals = self.copies.vals_spec();
        let ghost pre_list = pre_copies_vals[cidx as int]@;
        let ghost pre_gh = self.ghost_held@;
        let mut copy_list: Vec<Copy> = Vec::new();
        self.copies.swap_val(cidx, &mut copy_list);
        let copy = copy_list.remove(0);
        let last = copy_list.len() == 0;
        let ghost new_list = copy_list;
        self.copies.swap_val(cidx, &mut copy_list);
        proof {
            self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| copy_refs(copy, b)));
            assert(pre_list[0] == copy);
            assert(new_list@ =~= pre_list.remove(0));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    pre_copies_vals,
                    b,
                ));
                lemma_seq_sum_remove(pre_list, 0, f_copy_refs(b));
                assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
                lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_refs(b));
            };
            self.copies.lemma_map_view_at(cidx as int);
        }
        (copy, last)
    }

    pub(crate) fn copies_remove(&mut self, task: (QueueId, RequestId)) -> (res: Option<Vec<Copy>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).copies.dom_spec().contains(task)
                ==> res == Some(old(self).copies.map_view()[task]),
            match res {
                Some(cs) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(cs@, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies.map_view() =~= old(self).copies.map_view().remove(task),
    {
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.copies.remove(&task);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let cs = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_vals.len()
                    && old(self).copies.keys_spec()[idx] == task
                    && pre_vals[idx] == cs
                    && self.copies.vals_spec() =~= if idx == pre_vals.len() - 1 {
                        pre_vals.drop_last()
                    } else {
                        pre_vals.update(idx, pre_vals.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| copy_list_refs(cs@, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        pre_vals,
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_refs(b));
                };
            }
        }
        res
    }

    pub(crate) fn responses_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.responses.wf(),
        ensures
            match res {
                Some(idx) => idx < self.responses.keys_spec().len(),
                None => true,
            },
    {
        self.responses.find(&task)
    }

    pub(crate) fn responses_insert(&mut self, task: (QueueId, RequestId), keys: Vec<Key>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
    {
        let _ = self.responses.insert(task, keys);
    }

    pub(crate) fn responses_ensure_empty(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.responses.insert_or_get_index(task, Vec::new());
    }

    pub(crate) fn responses_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Key>>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        self.responses.remove(&task)
    }

    pub(crate) fn imports_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.imports.wf(),
        ensures
            match res {
                Some(idx) => idx < self.imports.keys_spec().len(),
                None => true,
            },
    {
        self.imports.find(&task)
    }

    pub(crate) fn imports_insert(&mut self, task: (QueueId, RequestId), imp: lends::Import)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.imports.insert(task, imp);
    }

    pub(crate) fn imports_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Import>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        self.imports.remove(&task)
    }

    pub(crate) fn traces_get(&self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            self.traces.wf(),
    {
        match self.traces.get(&task) {
            Some(v) => Some(*v),
            None => None,
        }
    }

    fn traces_insert(&mut self, task: (QueueId, RequestId), trace: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        let _ = self.traces.insert(task, trace);
    }

    pub(crate) fn traces_remove(&mut self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
    {
        self.traces.remove(&task)
    }

    pub(crate) fn holds_push(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, bid) >= 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_holds = self.holds.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        match self.holds.find(&holder) {
            Some(idx) => {
                let ghost pre_v = pre_holds[idx as int];
                let mut v: Vec<BlockId> = Vec::new();
                self.holds.swap_val(idx, &mut v);
                v.push(bid);
                let ghost new_v = v;
                self.holds.swap_val(idx, &mut v);
                proof {
                    self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            pre_holds,
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        lemma_seq_sum_push(pre_v@, bid, f_bid_count(b));
                        assert(self.holds.vals_spec() =~= pre_holds.update(idx as int, new_v));
                        lemma_seq_sum_update(pre_holds, idx as int, new_v, f_vec_bid_refs(b));
                    };
                }
            }
            None => {
                let mut v: Vec<BlockId> = Vec::with_capacity(1);
                v.push(bid);
                let ghost new_v = v;
                let _ = self.holds.insert(holder, v);
                proof {
                    reveal(crate::collections::dense_insert_vals_spec);
                    self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            pre_holds,
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        lemma_seq_sum_push(Seq::empty(), bid, f_bid_count(b));
                        lemma_seq_sum_push(pre_holds, new_v, f_vec_bid_refs(b));
                    };
                }
            }
        }
    }

    pub(crate) fn holds_remove(&mut self, holder: u64) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(blks) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blks@, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            !final(self).holds.dom_spec().contains(holder),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_holds = self.holds.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.holds.remove(&holder);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let blks = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_holds.len()
                    && old(self).holds.keys_spec()[idx] == holder
                    && pre_holds[idx] == blks
                    && self.holds.vals_spec() =~= if idx == pre_holds.len() - 1 {
                        pre_holds.drop_last()
                    } else {
                        pre_holds.update(idx, pre_holds.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| bid_seq_count(blks@, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        pre_holds,
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_holds, idx, f_vec_bid_refs(b));
                };
            }
        }
        res
    }

    pub(crate) fn lends_find(&self, client: ClientId, owner: OwnerId) -> (res: Option<usize>)
        requires
            self.lends.wf(),
        ensures
            match res {
                Some(idx) => idx < self.lends.keys_spec().len(),
                None => true,
            },
    {
        self.lends.find(&(client, owner))
    }

    pub(crate) fn lends_insert(&mut self, queue: QueueId, owner: OwnerId, deadline: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.lends.insert((queue.0, owner), (deadline, queue.1));
    }

    /// Removes the lend of `client`'s owner `owner`; returns the queue pair that lent it, if
    /// one did.
    pub(crate) fn lends_remove(&mut self, client: ClientId, owner: OwnerId) -> Option<QueueId>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        match self.lends.remove(&(client, owner)) {
            Some((_, queue)) => Some((client, queue)),
            None => None,
        }
    }

    pub(crate) fn lends_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let mut kept: DenseMap<(ClientId, OwnerId), (u64, u16)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                kept.wf(),
                0 <= i <= self.lends.keys_spec().len(),
            decreases self.lends.keys_spec().len() - i,
        {
            let k = *self.lends.key_at(i);
            if k.0 != client {
                let d = *self.lends.val_at(i);
                let _ = kept.insert(k, d);
            }
            i = i + 1;
        }
        self.lends = kept;
    }

    pub(crate) fn borrows_insert(
        &mut self,
        key: (u64, ClientId, OwnerId),
        held: Vec<BlockId>,
    ) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= bid_seq_count(held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(held@, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(prev) => bid_seq_count(prev@, b), None => 0nat },
            !old(self).borrows.dom_spec().contains(key) ==> res.is_none(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_borrows = self.borrows.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost ins_held = held;
        let res = self.borrows.insert(key, held);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            let sub_gh = held_map_sub(pre_gh, |b: BlockId| bid_seq_count(ins_held@, b));
            self.ghost_held = Ghost(if res.is_some() {
                let prev = res.unwrap();
                held_map_add(sub_gh, |b: BlockId| bid_seq_count(prev@, b))
            } else {
                sub_gh
            });
            if !res.is_some() {
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_push(pre_borrows, ins_held, f_vec_bid_refs(b));
                };
            } else {
                let prev = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == prev
                    && self.borrows.vals_spec() =~= pre_borrows.update(idx, ins_held);
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_update(pre_borrows, idx, ins_held, f_vec_bid_refs(b));
                };
            }
        }
        res
    }

    pub(crate) fn borrows_remove(
        &mut self,
        key: (u64, ClientId, OwnerId),
    ) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(blks) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blks@, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            !final(self).borrows.dom_spec().contains(key),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_borrows = self.borrows.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.borrows.remove(&key);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let blks = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == blks
                    && self.borrows.vals_spec() =~= if idx == pre_borrows.len() - 1 {
                        pre_borrows.drop_last()
                    } else {
                        pre_borrows.update(idx, pre_borrows.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| bid_seq_count(blks@, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_borrows, idx, f_vec_bid_refs(b));
                };
            }
        }
        res
    }

    // -------------------------------------------------------------------------
    // Core request dispatch & shared query helpers
    // -------------------------------------------------------------------------

    pub(crate) fn complete(&mut self, queue: QueueId, request: RequestId, completion: Completion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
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
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let result: Taken = match self.numbered(queue, id) {
            Err(cause) => Err(cause),
            Ok(()) => match request {
                Request::Attach { owner, group } => self.attach(queue, owner, group),
                Request::Detach { owner, after } => self.detach(queue, owner, &after),
                Request::Grow { group, stamp, items } => self.grow(queue, id, group, stamp, items.as_slice()),
                // An answer or a move's end reaches the pool only as the token it answers
                // (`Input::Answer`): the Storage Server consumes the token it holds.
                Request::Answer { .. } | Request::Moved { .. } => Err(Cause::Request),
                Request::Instance => self.instance(queue),
                Request::Lease { arena } => self.lease(queue, arena),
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
                Request::Evict { keys } => Ok(Some(self.evict(queue, keys.as_slice()))),
                Request::List => Ok(Some(self.list(queue.0))),
                Request::Resize { arena, bytes } => self.resize(queue, arena, bytes),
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
    }

    /// R1: a request's number is above every number its queue pair's
    /// requests had, its queue pair is of an open session, and no in-flight task already uses
    /// `(queue, id)` (guarding against `ClientId` reuse while a closed session's task runs).
    fn numbered(&mut self, queue: QueueId, id: RequestId) -> (res: Result<(), Cause>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            res.is_ok() ==> !final(self).copies.dom_spec().contains((queue, id)),
    {
        if self.sessions_find(queue.0).is_none() {
            return Err(Cause::Request);
        }
        if self.copies_find((queue, id)).is_some() {
            return Err(Cause::Request);
        }
        match self.numbers_find(queue) {
            Some(idx) => {
                let (own_max, req_max) = *self.numbers.val_at(idx);
                if id.0 <= req_max {
                    return Err(Cause::Request);
                }
                self.numbers.set_val(idx, (own_max, id.0));
                Ok(())
            }
            None => {
                if id.0 == 0 {
                    return Err(Cause::Request);
                }
                let _ = self.numbers.insert(queue, (0, id.0));
                Ok(())
            }
        }
    }

    /// The owner a request names, which is its session's (R1).
    #[allow(dead_code)]
    pub(crate) fn owner(&self, client: ClientId, owner: OwnerId) -> Result<&Owner, Cause>
        requires
            self.owners.wf(),
    {
        match self.owners_find(client, owner) {
            Some(idx) => Ok(self.owners.val_at(idx)),
            None => Err(Cause::Owner),
        }
    }

    /// As [`Self::owner`], for a request that a lent or importing owner refuses; returns the
    /// owner's index in `self.owners`.
    pub(crate) fn settled(&self, client: ClientId, owner: OwnerId) -> (res: Result<usize, Cause>)
        requires
            self.owners.wf(),
        ensures
            match res {
                Ok(idx) => idx < self.owners.keys_spec().len(),
                Err(_) => true,
            },
    {
        match self.owners_find(client, owner) {
            Some(idx) => {
                if self.owners.val_at(idx).moving {
                    Err(Cause::Owner)
                } else {
                    Ok(idx)
                }
            }
            None => Err(Cause::Owner),
        }
    }

    /// A class of a session (R1).
    pub(crate) fn class(&self, client: ClientId, class: u8) -> Result<&Class, Cause>
        requires
            self.classes.wf(),
    {
        let idx = match self.classes_find(client) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let classes = &self.classes.val_at(idx).0;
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
        requires
            self.owners.wf(),
            self.copies.wf(),
        ensures
            res ==> (
                count <= u32::MAX - at
                && self.owners.dom_spec().contains((client, owner))
                && (class as usize) < self.owners.map_view()[(client, owner)].tables@.len()
                && forall|i: int|
                    0 <= i < self.owners.map_view()[(client, owner)].tables@[class as int]@.len()
                    ==> !(at <= (#[trigger] self.owners.map_view()[(client, owner)].tables@[class as int]@[i]).0
                        && self.owners.map_view()[(client, owner)].tables@[class as int]@[i].0 < at + count)
            ),
    {
        if count > u32::MAX - at {
            return false;
        }
        let end = at + count;
        let oidx = match self.owners_find(client, owner) {
            Some(i) => i,
            None => return false,
        };
        proof {
            self.owners.lemma_map_view_at(oidx as int);
        }
        let tables = &self.owners.val_at(oidx).tables;
        if (class as usize) >= tables.len() {
            return false;
        }
        if table_has_in_range(tables[class as usize].as_slice(), at, end) {
            return false;
        }
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.copies.wf(),
                0 <= ci <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - ci,
        {
            if self.copies.key_at(ci).0.0 == client {
                let list = self.copies.val_at(ci);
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
    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> (res: bool)
        requires
            self.sessions.wf(),
        ensures
            res <==> spec_visible_client(self.sessions.map_view(), maker, client),
    {
        match maker {
            None => true,
            Some(m) => match self.sessions.find(&client) {
                Some(idx) => {
                    proof {
                        self.sessions.lemma_map_view_at(idx as int);
                    }
                    *self.sessions.val_at(idx) == m
                }
                None => false,
            },
        }
    }

    /// The visibility of a copy that the session's epoch makes: its own while
    /// it is on trial.
    pub(crate) fn made_by(&self, client: ClientId) -> (res: Option<u64>)
        requires
            self.sessions.wf(),
            self.trial.wf(),
        ensures
            res == spec_made_by_client(self.sessions.map_view(), self.trial.map_view(), client),
    {
        let sidx = self.sessions.find(&client)?;
        proof {
            self.sessions.lemma_map_view_at(sidx as int);
        }
        let epoch = *self.sessions.val_at(sidx);
        match self.trial.find(&epoch) {
            Some(tidx) => {
                proof {
                    self.trial.lemma_map_view_at(tidx as int);
                }
                if !*self.trial.val_at(tidx) {
                    None
                } else {
                    Some(epoch)
                }
            }
            None => Some(epoch),
        }
    }

    /// A group's device memory.
    pub(crate) fn memory(&self, client: ClientId, group: GroupId) -> Memories
        requires
            self.groups.wf(),
    {
        match self.groups_find(client, group) {
            Some(idx) => Memories::one(self.groups.val_at(idx).memory),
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
    pub(crate) fn parts(&self, client: ClientId, group: GroupId, class: u8) -> Memories
        requires
            self.groups.wf(),
    {
        match self.groups_find(client, group) {
            Some(idx) => {
                let parts = &self.groups.val_at(idx).parts;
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
    ) -> u64
        requires
            self.groups.wf(),
    {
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
    ) -> bool
        requires
            self.groups.wf(),
    {
        self.block_valid(host_id)
            .holds(self.parts(client, group, class))
    }

    /// The one device region of a group for a class whose blocks have one run.
    pub(crate) fn region(&self, client: ClientId, group: GroupId, class: u8) -> Result<u8, Cause>
        requires
            self.groups.wf(),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        let regs = &self.groups.val_at(gidx).regions;
        if (class as usize) < regs.len() && regs[class as usize].len() == 1 {
            Ok(regs[class as usize][0])
        } else {
            Err(Cause::Class)
        }
    }

    /// R1: every stamp names a group of the request's session.
    pub(crate) fn stamped(&self, client: ClientId, after: &Stamps) -> Result<(), Cause>
        requires
            self.groups.wf(),
    {
        let mut i: usize = 0;
        while i < after.len()
            invariant
                self.groups.wf(),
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
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let client = queue.0;
        // R1: an owner number is taken once on its queue pair, and once in its session.
        let taken = match self.numbers_find(queue) {
            Some(idx) => self.numbers.val_at(idx).0,
            None => 0,
        };
        if owner.0 <= taken || self.owners_find(client, owner).is_some() {
            return Err(Cause::Owner);
        }
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        let slots = self.groups.val_at(gidx).slots;
        let (block_id, slot) = match self.take_row_and_alloc_block(slots) {
            Some(pair) => pair,
            None => return Ok(Some(Completion::Shortage { owner: Some(owner) })),
        };
        let class_count = match self.classes_find(client) {
            Some(cidx) => self.classes.val_at(cidx).0.len(),
            None => 0,
        };
        let mut tables: Vec<Vec<(u32, Held)>> = Vec::with_capacity(class_count);
        let mut ci: usize = 0;
        while ci < class_count
            invariant
                0 <= ci <= class_count,
                tables@.len() == ci,
                forall|c: int| 0 <= c < tables@.len() ==> {
                    &&& table_sorted((#[trigger] tables@[c])@)
                    &&& tables@[c]@.len() == 0
                },
            decreases class_count - ci,
        {
            tables.push(Vec::new());
            ci = ci + 1;
        }
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let new_owner = Owner {
            group,
            slot: block_id,
            tables,
            moving: false,
        };
        let ghost ins_o = new_owner;
        let _ = self.owners.insert((client, owner), new_owner);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            self.ghost_held = Ghost(held_dec(pre_gh, block_id, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                    f_owner_table_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                by {};
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_refs(b));
                assert(owner_refs(ins_o, b) == if block_id == b { 1nat } else { 0nat });
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_refs(b));
            };
        }
        match self.numbers_find(queue) {
            Some(idx) => {
                let req_max = self.numbers.val_at(idx).1;
                self.numbers.set_val(idx, (owner.0, req_max));
            }
            None => {
                let _ = self.numbers.insert(queue, (owner.0, 0));
            }
        }
        Ok(Some(Completion::Attached { slot }))
    }

    /// Holds `blocks` under every stamp of `after` that is not reached, then
    /// lets go of them: a block is reclaimed by the last reference (R3).
    fn retire(&mut self, client: ClientId, blocks: Vec<BlockId>, after: &Stamps)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= bid_seq_count(blocks@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                == held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost start_gh = self.ghost_held@;
        let mut si: usize = 0;
        while si < after.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, start_gh),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= si <= after@.len(),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
            decreases after@.len() - si,
        {
            let group = after[si].0;
            let stamp = after[si].1;
            if let Some(gidx) = self.groups_find(client, group) {
                if self.groups.val_at(gidx).completed < stamp {
                    let ghost iter_gh = self.ghost_held@;
                    let mut bi: usize = 0;
                    while bi < blocks.len()
                        invariant
                            self.inv(),
                            keeps_outputs(*old(self), *self),
                            self.now == old(self).now,
                            self.regions@.len() == old(self).regions@.len(),
                            gidx < self.groups.keys_spec().len(),
                            0 <= bi <= blocks@.len(),
                            forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@.subrange(0, bi as int), b),
                            forall|b: BlockId| #[trigger] held_at(iter_gh, b) >= bid_seq_count(blocks@, b),
                        decreases blocks@.len() - bi,
                    {
                        proof {
                            lemma_seq_sum_at(blocks@, bi as int, f_bid_count(blocks@[bi as int]));
                            assert(held_at(self.ghost_held@, blocks@[bi as int]) >= 1);
                            self.lemma_held_is_live(blocks@[bi as int]);
                        }
                        self.retain_block(blocks[bi]);
                        proof {
                            assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                            assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                            assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                            by {
                                lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                            };
                        }
                        bi = bi + 1;
                    }
                    proof {
                        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                    }
                    let cloned = clone_vec_usize(&blocks);
                    let mut at: usize = 0;
                    let def_len = self.groups.val_at(gidx).deferred.len();
                    while at < def_len && self.groups.val_at(gidx).deferred[at].0 <= stamp
                        invariant
                            self.inv(),
                            keeps_outputs(*old(self), *self),
                            self.now == old(self).now,
                            self.regions@.len() == old(self).regions@.len(),
                            gidx < self.groups.keys_spec().len(),
                            def_len == self.groups.vals_spec()[gidx as int].deferred@.len(),
                            0 <= at <= def_len,
                            forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@, b),
                        decreases def_len - at,
                    {
                        at = at + 1;
                    }
                    let ghost pre_groups = self.groups.vals_spec();
                    let ghost pre_grp = pre_groups[gidx as int];
                    let ghost pre_gh = self.ghost_held@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.groups.swap_val(gidx, &mut grp);
                    let item = (stamp, Deferred::Release { blocks: cloned });
                    let ghost ins_item = item;
                    grp.deferred.insert(at, item);
                    let ghost new_grp = grp;
                    self.groups.swap_val(gidx, &mut grp);
                    proof {
                        self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks@, b)));
                        assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                            self.blocks@,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ) by {
                            assert(block_refs_ok_fields(
                                self.blocks@,
                                pre_gh,
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.borrows.vals_spec(),
                                self.placing.vals_spec(),
                                self.copies.vals_spec(),
                                b,
                            ));
                            assert(new_grp.deferred@ =~= pre_grp.deferred@.insert(at as int, ins_item));
                            lemma_seq_sum_insert(pre_grp.deferred@, at as int, ins_item, f_deferred_pair_refs(b));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                        };
                    }
                }
            }
            si = si + 1;
        }
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= bi <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
            decreases blocks@.len() - bi,
        {
            proof {
                assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, bi as int),
                    blocks@.subrange(bi as int, blocks@.len() as int),
                    f_bid_count(blocks@[bi as int]),
                );
                lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                assert(held_at(self.ghost_held@, blocks@[bi as int]) >= 1);
            }
            self.reclaim(blocks[bi]);
            proof {
                assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                    == held_at(start_gh, b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                };
            }
            bi = bi + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
    }

    fn detach(&mut self, queue: QueueId, owner: OwnerId, after: &Stamps) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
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
            final(self).ghost_held@ == old(self).ghost_held@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let mut writes: Vec<BlockId> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                0 <= ci <= self.copies.keys_spec().len(),
            decreases self.copies.keys_spec().len() - ci,
        {
            if self.copies.key_at(ci).0.0 == client {
                let list = self.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        self.inv(),
                        self.ghost_held@ == old(self).ghost_held@,
                        keeps_outputs(*old(self), *self),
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
                self.ghost_held@ == old(self).ghost_held@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                0 <= wi <= writes@.len(),
            decreases writes@.len() - wi,
        {
            self.disown_block(writes[wi]);
            wi = wi + 1;
        }
    }

    /// Removes one device or host block from `self.cache` at `cidx`, removing the cache entry if
    /// empty, and transfers its 1 reference into `self.ghost_held`.
    fn cache_evict_at(&mut self, cidx: usize, dev_at: Option<usize>) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            match dev_at {
                Some(at) => at < old(self).cache.vals_spec()[cidx as int].device@.len(),
                None => true,
            },
        ensures
            final(self).inv(),
            match res {
                Some(left) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, left, 1)),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        let left: BlockId = match dev_at {
            Some(at) => entry.device.remove(at).0,
            None => match entry.host.take() {
                Some((hid, _, _)) => hid,
                None => {
                    self.cache.swap_val(cidx, &mut entry);
                    proof {
                        assert(self.cache.vals_spec() =~= pre_cache);
                    }
                    return None;
                }
            },
        };
        let empty = entry.device.len() == 0 && entry.host.is_none() && !entry.remote;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        let ghost mid_cache = self.cache.vals_spec();
        if empty {
            let _ = self.cache.remove_at(cidx);
        }
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, left, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                match dev_at {
                    Some(at) => {
                        lemma_seq_sum_remove(pre_entry.device@, at as int, f_device_refs(b));
                    }
                    None => {}
                }
                assert(entry_refs(pre_entry, b) == entry_refs(new_entry, b) + (if b == left { 1nat } else { 0nat }));
                assert(mid_cache =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
                if empty {
                    assert(entry_refs(new_entry, b) == 0);
                    lemma_seq_sum_swap_remove(mid_cache, cidx as int, f_entry_refs(b));
                }
            };
        }
        Some(left)
    }

    /// Removes a key's copy in a region from the cache when nothing else
    /// holds it, and reclaims it. Returns whether it left.
    pub(crate) fn evict_in(&mut self, key: &Key, region: u8) -> bool
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let cidx = match self.cache_find(key) {
            Some(i) => i,
            None => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.cache.val_at(cidx).device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.cache == old(self).cache,
                keeps_outputs(*old(self), *self),
                cidx < self.cache.keys_spec().len(),
                dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache.vals_spec()[cidx as int].device@.len(),
                    None => true,
                },
            decreases dev_len - i,
        {
            let bid = self.cache.val_at(cidx).device[i].0;
            if self.block_region(bid) == region && self.block_refs(bid) == 1 {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_evict = if dev_at.is_none() {
            match self.cache.val_at(cidx).host {
                Some((hid, _, _)) => self.block_region(hid) == region && self.block_refs(hid) == 1,
                None => false,
            }
        } else {
            false
        };
        if dev_at.is_none() && !host_evict {
            return false;
        }
        let left = match self.cache_evict_at(cidx, dev_at) {
            Some(bid) => bid,
            None => return false,
        };
        self.set_block_cached(left, None);
        self.reclaim(left);
        true
    }

    /// Takes `count` blocks of `size` units from a region, evicting `keys`
    /// first: what [`Self::room`] found to make them fit.
    /// Up to `count` new blocks of `size` units each of `region`, as long as its free runs hold
    /// them: a region's blocks take its free units and evict nothing.
    pub(crate) fn obtain(
        &mut self,
        region: u8,
        class: u8,
        count: u32,
        size: u32,
        valid: Validity,
    ) -> (blocks: Vec<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
            blocks@.len() <= count as nat,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b].is_some(),
    {
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut n: u32 = 0;
        while n < count
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
                blocks@.len() == n as nat,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                self.classes == old(self).classes,
                self.blocks@.len() >= old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                    ==> self.blocks@[b].is_some(),
                0 <= n <= count,
            decreases count - n,
        {
            match self.take_and_alloc_block(region, class, size, valid, 0) {
                Some(bid) => {
                    let ghost pre_b = blocks@;
                    blocks.push(bid);
                    proof {
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                        by {
                            lemma_seq_sum_push(pre_b, bid, f_bid_count(b));
                        };
                    }
                }
                None => break,
            }
            n = n + 1;
        }
        blocks
    }

    /// The device copy of a key that a group of a session may use.
    pub(crate) fn usable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        key: &Key,
    ) -> (res: Option<BlockId>)
        requires
            self.inv(),
        ensures
            match res {
                Some(bid) => (bid as int) < self.blocks@.len() && self.blocks@[bid as int].is_some(),
                None => true,
            },
    {
        let region = match self.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return None,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        // A context class's pages lie in arenas that every arena of their memory's mapping
        // addresses: a copy in another session's arena of the group's memory serves it as well
        // (a prefix hit across epochs pins pages of the arena of the epoch that wrote them).
        let paged = self.paged_class(client, class);
        let cidx = match self.cache_find(key) {
            Some(i) => i,
            None => return None,
        };
        let entry = self.cache.val_at(cidx);
        if entry.class != class {
            return None;
        }
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.cache.keys_spec().len(),
                *entry == self.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (bid, maker) = entry.device[i];
            let placed = if paged {
                self.block_paged(bid)
            } else {
                self.block_region(bid) == region
            };
            if placed
                && self.block_valid(bid).meets(memory)
                && self.visible(maker, client)
            {
                proof {
                    self.cache.lemma_wf_lens();
                    lemma_seq_sum_at(entry.device@, i as int, f_device_refs(bid));
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_refs(bid));
                    self.lemma_held_is_live(bid);
                }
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
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners.val_at(idx).group,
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
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                self.owners == old(self).owners,
                keeps_outputs(*old(self), *self),
                0 <= ki <= keys@.len(),
                blocks@.len() == ki,
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (blocks@[j] as int) < self.blocks@.len() && self.blocks@[blocks@[j] as int].is_some(),
            decreases keys@.len() - ki,
        {
            // A page another queue pair's workers move is repointed in their tables alone: the
            // pin stops short of that block, as at a key no device copy serves.
            match self.usable(client, group, class, &keys[ki]) {
                Some(bid) => {
                    if self.moved_elsewhere(queue, bid) {
                        break;
                    }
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
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                self.owners == old(self).owners,
                keeps_outputs(*old(self), *self),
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

        let ghost start_gh = self.ghost_held@;
        let mut stated: Vec<Vec<Page>> = Vec::with_capacity(blocks.len());
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (blocks@[j] as int) < self.blocks@.len() && self.blocks@[blocks@[j] as int].is_some(),
                0 <= bi <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(start_gh, b) + bid_seq_count(blocks@.subrange(0, bi as int), b),
            decreases blocks@.len() - bi,
        {
            let bid = blocks[bi];
            stated.push(self.block_stated(bid));
            self.retain_block(bid);
            proof {
                assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(start_gh, b) + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, bi as int), bid, f_bid_count(b));
                };
            }
            bi = bi + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }

        if let Some(oidx) = self.owners_find(client, owner) {
            proof {
                self.owners.lemma_map_view_at(oidx as int);
            }
            let ghost pre_owners = self.owners.vals_spec();
            let ghost pre_owner = pre_owners[oidx as int];
            let ghost pre_tbl = pre_owner.tables@[class as int]@;
            let ghost pre_gh = self.ghost_held@;
            let mut found = Owner {
                group,
                slot: 0,
                tables: Vec::new(),
                moving: false,
            };
            self.owners.swap_val(oidx, &mut found);
            if (class as usize) < found.tables.len() {
                let mut pos_off: usize = 0;
                while pos_off < blocks.len()
                    invariant
                        (class as usize) < found.tables@.len(),
                        found.slot == pre_owner.slot,
                        found.tables@.len() == pre_owner.tables@.len(),
                        forall|c: int| 0 <= c < found.tables@.len() && c != class as int ==>
                            found.tables@[c] == pre_owner.tables@[c],
                        0 <= pos_off <= blocks@.len(),
                        blocks@.len() <= u32::MAX as int - at as int,
                        forall|c: int| 0 <= c < found.tables@.len() ==> table_sorted((#[trigger] found.tables@[c])@),
                        forall|k: int|
                            0 <= k < found.tables@[class as int]@.len()
                            ==> !(at + pos_off <= (#[trigger] found.tables@[class as int]@[k]).0
                                && found.tables@[class as int]@[k].0 < at + blocks@.len()),
                        forall|b: BlockId|
                            owner_table_refs(found.tables@[class as int]@, b)
                                == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off as int), b),
                    decreases blocks@.len() - pos_off,
                {
                    if (pos_off as u64) <= (u32::MAX as u64) - (at as u64) {
                        let pos = at + (pos_off as u32);
                        let ghost before_t = found.tables@[class as int]@;
                        let bid_i = blocks[pos_off];
                        let _prev_h = table_insert(
                            &mut found.tables[class as usize],
                            pos,
                            Held::Shared(bid_i),
                        );
                        proof {
                            assert(!table_has_pos(before_t, pos));
                            assert(_prev_h.is_none());
                            let lo = choose|lo: int|
                                0 <= lo <= before_t.len()
                                && found.tables@[class as int]@ =~= before_t.insert(lo, (pos, Held::Shared(bid_i)));
                            assert forall|k: int|
                                0 <= k < found.tables@[class as int]@.len()
                                implies !(at + pos_off + 1 <= (#[trigger] found.tables@[class as int]@[k]).0
                                    && found.tables@[class as int]@[k].0 < at + blocks@.len())
                            by {
                                if k == lo {
                                    assert(found.tables@[class as int]@[k].0 == pos);
                                } else if k < lo {
                                    assert(found.tables@[class as int]@[k] == before_t[k]);
                                } else {
                                    assert(found.tables@[class as int]@[k] == before_t[k - 1]);
                                }
                            };
                            assert(blocks@.subrange(0, pos_off + 1).drop_last() =~= blocks@.subrange(0, pos_off as int));
                            assert(blocks@.subrange(0, pos_off + 1).last() == bid_i);
                            assert forall|b: BlockId|
                                owner_table_refs(found.tables@[class as int]@, b)
                                    == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off + 1), b)
                            by {
                                lemma_seq_sum_push(blocks@.subrange(0, pos_off as int), bid_i, f_bid_count(b));
                            };
                        }
                    }
                    pos_off = pos_off + 1;
                }
            }
            let ghost new_owner = found;
            self.owners.swap_val(oidx, &mut found);
            proof {
                self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks@, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                    lemma_seq_sum_update(
                        pre_owner.tables@,
                        class as int,
                        new_owner.tables@[class as int],
                        f_owner_table_refs(b),
                    );
                    assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                    lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
                };
            }
        }

        // The queue pair's tables name the pinned blocks' pages from now on: a paged block is
        // moved by no allocator but its own lessee's, whose workers alone repoint tables.
        let mut pi: usize = 0;
        while pi < blocks.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= pi <= blocks@.len(),
            decreases blocks@.len() - pi,
        {
            self.pin_pages(queue, blocks[pi]);
            pi = pi + 1;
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
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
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
        if (class as usize) >= self.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        if table_count_in_range(
            self.owners.val_at(oidx).tables[class as usize].as_slice(),
            at,
            end,
        ) != count
        {
            return Err(Cause::Position);
        }

        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost pre_tbl = pre_owner.tables@[class as int]@;
        let ghost pre_gh = self.ghost_held@;
        let mut removed: Vec<Held> = Vec::with_capacity(count as usize);
        let mut found = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.owners.swap_val(oidx, &mut found);
        if (class as usize) < found.tables.len() {
            let mut pos = at;
            while pos < end
                invariant
                    (class as usize) < found.tables@.len(),
                    found.slot == pre_owner.slot,
                    found.tables@.len() == pre_owner.tables@.len(),
                    forall|c: int| 0 <= c < found.tables@.len() && c != class as int ==>
                        found.tables@[c] == pre_owner.tables@[c],
                    at <= pos <= end,
                    forall|c: int| 0 <= c < found.tables@.len() ==> table_sorted((#[trigger] found.tables@[c])@),
                    forall|b: BlockId|
                        owner_table_refs(pre_tbl, b)
                            == owner_table_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
                decreases end - pos,
            {
                if let Some(held) = table_remove(&mut found.tables[class as usize], pos) {
                    let ghost pre_rem = removed@;
                    removed.push(held);
                    proof {
                        assert forall|b: BlockId|
                            owner_table_refs(pre_tbl, b)
                                == owner_table_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat })
                        by {
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat },
                            );
                        };
                    }
                }
                pos = pos + 1;
            }
        }
        let ghost new_owner = found;
        self.owners.swap_val(oidx, &mut found);
        proof {
            self.ghost_held = Ghost(held_map_add(
                pre_gh,
                |b: BlockId| seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            ));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.blocks@,
                self.ghost_held@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.blocks@,
                    pre_gh,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ));
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_refs(b),
                );
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
        }

        let mut blocks: Vec<BlockId> = Vec::with_capacity(removed.len());
        let mut i: usize = 0;
        while i < removed.len()
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(pre_gh, b)
                        + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= removed@.len(),
                forall|b: BlockId|
                    bid_seq_count(blocks@, b)
                        == seq_sum(removed@.subrange(0, i as int), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            decreases removed@.len() - i,
        {
            let h = removed[i];
            let bid = h.block_id();
            if h.is_private() {
                self.disown_block(bid);
            }
            let ghost pre_blks = blocks@;
            blocks.push(bid);
            proof {
                assert(removed@.subrange(0, i as int).push(h) =~= removed@.subrange(0, i + 1));
                assert forall|b: BlockId|
                    bid_seq_count(blocks@, b)
                        == seq_sum(removed@.subrange(0, i + 1), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat })
                by {
                    assert(bid_seq_count(pre_blks, b)
                        == seq_sum(removed@.subrange(0, i as int), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }));
                    lemma_seq_sum_push(pre_blks, bid, f_bid_count(b));
                    lemma_seq_sum_push(
                        removed@.subrange(0, i as int),
                        h,
                        |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat },
                    );
                };
            }
            i = i + 1;
        }
        proof {
            assert(removed@.subrange(0, removed@.len() as int) =~= removed@);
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
    ) -> (res: Result<BlockId, Cause>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(bid) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, bid, 1)),
                Err(_) => final(self).ghost_held@ == old(self).ghost_held@,
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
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
        if (class as usize) >= self.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        let bid = match table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
            Some(Held::Private(id)) => id,
            _ => return Err(Cause::Position),
        };
        proof {
            self.owners.lemma_map_view_at(oidx as int);
            let tbl = self.owners.vals_spec()[oidx as int].tables@[class as int]@;
            assert(table_sorted(tbl));
            assert(table_has_pos(tbl, at));
            let j = choose|j: int| 0 <= j < tbl.len() && (#[trigger] tbl[j]).0 == at;
            assert(tbl[j].1 == Held::Private(bid));
            lemma_seq_sum_at(tbl, j, f_held_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_refs(bid));
            self.lemma_held_is_live(bid);
        }
        // A position whose commit waits is not committed again.
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.blocks@ == old(self).blocks@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@ == old(self).regions@,
                    self.groups == old(self).groups,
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
        if !self.block_committable(bid) {
            return Err(Cause::Class);
        }
        // The waiting commit makes the block private too, whatever its owner does meanwhile (R6).
        self.own_block(bid);
        self.retain_block(bid);
        Ok(bid)
    }

    /// R3: queues `work` under the first stamp of `after_in` that is not
    /// reached, with the stamps after it as its `rest`; when every stamp is
    /// reached the work takes effect. Consumes `deferred_refs(work, _)` from `ghost_held`.
    pub(crate) fn defer(&mut self, client: ClientId, after_in: Stamps, work: Deferred)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups.vals_spec())
                <= groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
            after_in@.len() > 0 ==> groups_deferred_weight(final(self).groups.vals_spec())
                < groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
    {
        let mut after = after_in;
        while after.len() > 0
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                after@.len() <= after_in@.len(),
            decreases after@.len(),
        {
            if let Some((group, stamp)) = after.pop() {
                if let Some(gidx) = self.groups_find(client, group) {
                    if self.groups.val_at(gidx).completed < stamp {
                        let mut at: usize = 0;
                        let def_len = self.groups.val_at(gidx).deferred.len();
                        while at < def_len && self.groups.val_at(gidx).deferred[at].0 <= stamp
                            invariant
                                self.inv(),
                                self.ghost_held@ == old(self).ghost_held@,
                                keeps_outputs(*old(self), *self),
                                self.now == old(self).now,
                                self.regions@ == old(self).regions@,
                                self.groups == old(self).groups,
                                after@.len() < after_in@.len(),
                                gidx < self.groups.keys_spec().len(),
                                self.groups.vals_spec().len() == self.groups.keys_spec().len(),
                                def_len == self.groups.vals_spec()[gidx as int].deferred@.len(),
                                0 <= at <= def_len,
                            decreases def_len - at,
                        {
                            at = at + 1;
                        }
                        let ghost orig_work = work;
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
                        let ghost pre_groups = self.groups.vals_spec();
                        let ghost pre_def = self.groups.vals_spec()[gidx as int].deferred@;
                        let ghost pre_gh = self.ghost_held@;
                        let mut grp = Group::new(0, 0, Vec::new());
                        self.groups.swap_val(gidx, &mut grp);
                        let ghost w_weight = deferred_work_weight(work_set);
                        let ghost ins_work = work_set;
                        grp.deferred.insert(at, (stamp, work_set));
                        let ghost new_grp = grp;
                        self.groups.swap_val(gidx, &mut grp);
                        proof {
                            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(orig_work, b)));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            assert(new_grp.deferred@ =~= pre_def.insert(at as int, (stamp, ins_work)));
                            lemma_deferred_list_weight_insert(pre_def, at as int, (stamp, ins_work));
                            assert(deferred_list_weight(new_grp.deferred@)
                                == deferred_list_weight(pre_def) + w_weight);
                            lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
                            assert(w_weight <= after_in@.len());
                            assert(groups_deferred_weight(self.groups.vals_spec())
                                == groups_deferred_weight(old(self).groups.vals_spec()) + w_weight);
                            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                                self.blocks@,
                                self.ghost_held@,
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.borrows.vals_spec(),
                                self.placing.vals_spec(),
                                self.copies.vals_spec(),
                                b,
                            ) by {
                                assert(block_refs_ok_fields(
                                    self.blocks@,
                                    pre_gh,
                                    self.cache.vals_spec(),
                                    self.owners.vals_spec(),
                                    pre_groups,
                                    self.holds.vals_spec(),
                                    self.borrows.vals_spec(),
                                    self.placing.vals_spec(),
                                    self.copies.vals_spec(),
                                    b,
                                ));
                                assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                assert(held_at(pre_gh, b) >= deferred_refs(orig_work, b));
                                lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_refs(b));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                            };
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
        proof {
            assert forall|b: BlockId| deferred_refs(cleared, b) == deferred_refs(work, b) by {};
        }
        if let Some(waits) = self.effect(client, cleared) {
            self.wait(client, waits);
        }
    }

    /// Queues a crossing that is due and waits for a copy to end, under stamp 0 of the group
    /// it copies to. Consumes `deferred_refs(work, _)` from `ghost_held`.
    fn wait(&mut self, client: ClientId, work: Deferred)
        requires
            old(self).inv(),
            deferred_work_weight(work) == 1,
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups.vals_spec())
                <= groups_deferred_weight(old(self).groups.vals_spec()) + 1,
    {
        let to = match &work {
            Deferred::Replicate { to, .. } => *to,
            _ => {
                self.drop_deferred(work);
                return;
            }
        };
        if let Some(gidx) = self.groups_find(client, to) {
            proof {
                self.groups.lemma_wf_facts();
            }
            let ghost pre_groups = self.groups.vals_spec();
            let ghost pre_def = self.groups.vals_spec()[gidx as int].deferred@;
            let ghost pre_gh = self.ghost_held@;
            let ghost ins_work = work;
            let mut grp = Group::new(0, 0, Vec::new());
            self.groups.swap_val(gidx, &mut grp);
            grp.deferred.insert(0, (0, work));
            let ghost new_grp = grp;
            self.groups.swap_val(gidx, &mut grp);
            proof {
                self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(ins_work, b)));
                assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                assert(new_grp.deferred@ =~= pre_def.insert(0, (0u64, ins_work)));
                lemma_deferred_list_weight_insert(pre_def, 0, (0u64, ins_work));
                lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.blocks@,
                    self.ghost_held@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        pre_groups,
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_refs(b));
                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                };
            }
        } else {
            self.drop_deferred(work);
        }
    }

    /// Records what a group's workers wrote into its `completed` word.
    pub fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(gidx) = self.groups_find(client, group) {
            if completed > self.groups.val_at(gidx).completed {
                let ghost pre_groups = self.groups.vals_spec();
                let mut grp = Group::new(0, 0, Vec::new());
                self.groups.swap_val(gidx, &mut grp);
                grp.completed = completed;
                let ghost new_grp = grp;
                self.groups.swap_val(gidx, &mut grp);
                proof {
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                    };
                }
                self.settle();
            }
            // Every ledger learns the group's word, raised or read again: bytes whose readers it
            // reaches return, among them those of the blocks the work just done gave up.
            self.advance_ledgers(client, group, completed);
        }
    }

    /// Does the deferred work whose stamps are reached, until none is left
    /// that can go on: work that ends a copy lets a waiting crossing start. The pages the input
    /// gave up that no step reads any more then return to their allocators
    /// ([`Self::return_due`]).
    pub(crate) fn settle(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        self.settle_loop();
        self.return_due();
    }

    fn settle_loop(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost orig_gh = self.ghost_held@;
        let mut keep_going = true;
        while keep_going
            invariant
                self.inv(),
                held_eq(self.ghost_held@, orig_gh),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases groups_deferred_weight(self.groups.vals_spec()), if keep_going { 1int } else { 0int },
        {
            let ghost start_weight = groups_deferred_weight(self.groups.vals_spec());
            let ghost n_groups = self.groups.keys_spec().len();
            let mut due: Vec<(ClientId, Deferred)> = Vec::new();
            let mut gi: usize = 0;
            while gi < self.groups.len()
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups.keys_spec().len() == n_groups,
                    0 <= gi <= n_groups,
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due@) == start_weight,
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due@, f_due_pair_refs(b)),
                decreases n_groups - gi,
            {
                let client = self.groups.key_at(gi).0;
                let completed = self.groups.val_at(gi).completed;
                while self.groups.val_at(gi).deferred.len() > 0
                    && self.groups.val_at(gi).deferred[0].0 <= completed
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups.keys_spec().len() == n_groups,
                        self.groups.vals_spec().len() == n_groups,
                        gi < n_groups,
                        groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due@) == start_weight,
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due@, f_due_pair_refs(b)),
                    decreases self.groups.vals_spec()[gi as int].deferred@.len(),
                {
                    let ghost pre_groups = self.groups.vals_spec();
                    let ghost pre_def = self.groups.vals_spec()[gi as int].deferred@;
                    let ghost pre_due = due@;
                    let ghost pre_gh = self.ghost_held@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.groups.swap_val(gi, &mut grp);
                    let popped = grp.deferred.remove(0);
                    let ghost new_grp = grp;
                    self.groups.swap_val(gi, &mut grp);
                    let ghost pop_w = popped.1;
                    due.push((client, popped.1));
                    proof {
                        self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| deferred_refs(pop_w, b)));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gi as int, new_grp));
                        assert(new_grp.deferred@ =~= pre_def.remove(0));
                        lemma_deferred_list_weight_remove(pre_def, 0);
                        lemma_groups_weight_update(pre_groups, gi as int, new_grp);
                        assert(due@.drop_last() =~= pre_due);
                        assert(due@.last().1 == pop_w);
                        assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                            self.blocks@,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ) by {
                            assert(block_refs_ok_fields(
                                self.blocks@,
                                pre_gh,
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.borrows.vals_spec(),
                                self.placing.vals_spec(),
                                self.copies.vals_spec(),
                                b,
                            ));
                            lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_refs(b));
                            lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due@, f_due_pair_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_refs(b));
                        };
                    }
                }
                gi = gi + 1;
            }

            let mut progress = false;
            while due.len() > 0
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due@) <= start_weight,
                    progress ==> groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due@) < start_weight,
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due@, f_due_pair_refs(b)),
                decreases due@.len(),
            {
                let ghost pre_due = due@;
                let ghost pre_w = groups_deferred_weight(self.groups.vals_spec());
                let (client, work) = due.remove(0);
                proof {
                    lemma_due_list_weight_remove_zero(pre_due);
                    assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due@, f_due_pair_refs(b)) + deferred_refs(work, b)
                    by {
                        lemma_seq_sum_remove(pre_due, 0, f_due_pair_refs(b));
                    };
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
    /// Returns a crossing that cannot start yet (with `rest` empty, weight 1, keeping its ref).
    fn effect(&mut self, client: ClientId, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(w) => deferred_refs(w, b), None => 0nat },
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            match res {
                Some(w) => deferred_work_weight(w) == 1,
                None => true,
            },
    {
        let ghost pre_gh = self.ghost_held@;
        match work {
            Deferred::Release { blocks } => {
                let mut i: usize = 0;
                while i < blocks.len()
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        0 <= i <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, i as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                    decreases blocks@.len() - i,
                {
                    proof {
                        assert(blocks@ =~= blocks@.subrange(0, i as int) + blocks@.subrange(i as int, blocks@.len() as int));
                        lemma_seq_sum_concat(
                            blocks@.subrange(0, i as int),
                            blocks@.subrange(i as int, blocks@.len() as int),
                            f_bid_count(blocks@[i as int]),
                        );
                        lemma_bid_seq_count_suffix_step(blocks@, i as int);
                        assert(held_at(self.ghost_held@, blocks@[i as int]) >= 1);
                    }
                    self.reclaim(blocks[i]);
                    proof {
                        assert(blocks@.subrange(0, i + 1).drop_last() =~= blocks@.subrange(0, i as int));
                        assert(blocks@.subrange(0, i + 1).last() == blocks@[i as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, i + 1), b)
                            == held_at(pre_gh, b)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, i as int), blocks@[i as int], f_bid_count(b));
                        };
                    }
                    i = i + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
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
    /// Consumes the commit's 1 reference to `block` from `ghost_held`.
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
            held_at(old(self).ghost_held@, block) >= 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, block, 1)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let region = self.block_region(block);
        let cached = match self.cache_find(&key) {
            Some(cidx) => {
                self.cache.val_at(cidx).class != class
                    || self.entry_copy_in_at(cidx, region).is_some()
            }
            None => false,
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
            proof {
                self.owners.lemma_map_view_at(oidx as int);
            }
            let mut matched = false;
            if (class as usize) < self.owners.val_at(oidx).tables.len() {
                if let Some(Held::Private(other)) =
                    table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at)
                {
                    if other == block {
                        matched = true;
                    }
                }
            }
            if matched {
                self.disown_block(block);
                let ghost pre_owners = self.owners.vals_spec();
                let ghost pre_owner = pre_owners[oidx as int];
                let mut found = Owner {
                    group: GroupId(0),
                    slot: 0,
                    tables: Vec::new(),
                    moving: false,
                };
                self.owners.swap_val(oidx, &mut found);
                if (class as usize) < found.tables.len() {
                    let _prev_h = table_insert(
                        &mut found.tables[class as usize],
                        at,
                        Held::Shared(block),
                    );
                    proof {
                        assert(_prev_h == Some(Held::Private(block)));
                    }
                }
                let ghost new_owner = found;
                self.owners.swap_val(oidx, &mut found);
                proof {
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.blocks@,
                        self.ghost_held@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.blocks@,
                            self.ghost_held@,
                            self.cache.vals_spec(),
                            pre_owners,
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            b,
                        ));
                        assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                        lemma_seq_sum_update(
                            pre_owner.tables@,
                            class as int,
                            new_owner.tables@[class as int],
                            f_owner_table_refs(b),
                        );
                        assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                        lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
                    };
                }
            }
        }
        self.set_block_cached(block, Some(key));
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        self.cache_push_device(cidx, block, maker);
        Completion::Committed
    }

    /// Evicts each of `keys` that nothing holds from the arenas queue pair `queue` places (its
    /// own, or one it holds the lease of), and from every region no allocator answers for. A key
    /// cached in several sessions' or schedulers' arenas is several copies, and the copies of an
    /// arena another queue pair places are that scheduler's: its machine still holds them as
    /// cached, so another scheduler's eviction, which follows a reclaim of its own block, leaves
    /// them.
    fn evict(&mut self, queue: QueueId, keys: &[Key]) -> Completion
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let mut evicted: Vec<Key> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                0 <= ki <= keys@.len(),
            decreases keys@.len() - ki,
        {
            let key = keys[ki];
            let mut regions: Vec<u8> = Vec::new();
            if let Some(entry) = self.cache_get(&key) {
                let mut di: usize = 0;
                while di < entry.device.len()
                    invariant
                        self.inv(),
                        0 <= di <= entry.device@.len(),
                    decreases entry.device@.len() - di,
                {
                    let region = self.block_region(entry.device[di].0);
                    if self.evicts_in(queue, region) {
                        regions.push(region);
                    }
                    di = di + 1;
                }
            }
            let mut any = false;
            let mut ri: usize = 0;
            while ri < regions.len()
                invariant
                    self.inv(),
                    held_eq(self.ghost_held@, old(self).ghost_held@),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups == old(self).groups,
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

    fn list(&self, client: ClientId) -> Completion
        requires
            self.inv(),
    {
        let mut groups: Vec<(GroupId, Groups)> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - gi,
        {
            if self.groups.key_at(gi).0 == client {
                let g = self.groups.key_at(gi).1;
                groups.push((g, group_bit(g)));
            }
            gi = gi + 1;
        }

        // The keys are listed in their cache order.
        let mut keys: Vec<(Key, u8, u16, u8, Groups, Groups)> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.cache.len()
            invariant
                self.inv(),
                0 <= ci <= self.cache.keys_spec().len(),
            decreases self.cache.keys_spec().len() - ci,
        {
            let key = *self.cache.key_at(ci);
            let entry = self.cache.val_at(ci);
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
                keys.push((key, entry.class, entry.tokens, tiers, held, hosts));
            }
            ci = ci + 1;
        }
        Completion::Listing { keys }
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
