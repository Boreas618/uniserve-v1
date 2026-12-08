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
pub mod expand;
mod holds;
pub mod image;
mod lends;
mod machine;
mod maintenance;
#[cfg(any(test, feature = "verification"))]
pub mod model;
mod pages;
mod region;
mod sessions;
pub mod spec;
mod state;
mod take;
mod tasks;
mod util;

pub use machine::{Input, Output, PoolView, SpanEvent};
pub use pages::{Allocate, Migrate, Move, Reply};

use std::time::Duration;
use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey, mix64};
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_add, lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext,
    lemma_seq_sum_insert, lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_reverse,
    lemma_seq_sum_swap_remove, lemma_seq_sum_update, lemma_seq_sum_zero, seq_sum, spec_mix64,
};
use crate::key::Key;
use crate::storage::{
    Cause, Completion, GroupId, Medium, OwnerId, Page, Request, RequestId, Segments, Stamps,
};

/// A kind of block, as a session states it in its layout; the pool keeps
/// its host region by the pool's number of that region.
pub use crate::storage::Class;

pub use arena::ArenaState;
pub use expand::{DualExpandPolicy, DualSide, ExpandInput, ExpandOutput, ExpandRule};
pub use image::{FORMATS, Snapshot};
pub use lends::{ImportWork, LentBlocks, NamedPage, REVOKING, Revoke, Revoked};
pub use state::{
    TailReclaimEntry, TailReclaimPlan, allows_switch_reclaim_bound, reclaimable_tail_order,
    safe_reclaim_bound,
};

use arena::Arenas;
#[cfg(verus_keep_ghost)]
use image::{blocks_state, regions_state, same_state};
use pages::{PageTable, Placing, UnpublishedItem, UnpublishedKey};
use region::{Region, Run};
#[cfg(verus_keep_ghost)]
use util::ranges_wf;
use util::{bytes32_eq, sat_add_u32, sat_add_u64, sat_sub_u32, take_quota_from_high};

verus! {

/// A session: an engine epoch's.
pub type ClientId = u32;

/// A queue pair: its session and its scheduler's index in the session.
pub type QueueId = (ClientId, u16);

/// Key of an arena ledger in [`BufferPool::ledgers`]: the queue pair that created it plus a tag
/// distinguishing shared/default ledgers (`0`) from epoch-private dual-mutable ledgers (`1`).
pub(crate) type LedgerId = (QueueId, u8);
/// Shared or single-arena ledger tag (question/move IDs start at `0`).
pub(crate) const LEDGER_SHARED: u8 = 0;
/// Epoch-private dual-arena mutable (`kv_rw`) ledger tag (question/move IDs start at `1 << 48`).
pub(crate) const LEDGER_MUTABLE: u8 = 1;
/// First question/move ID issued by a [`LEDGER_MUTABLE`] ledger, keeping its IDs disjoint from
/// the [`LEDGER_SHARED`] ledger leased by the same queue pair.
pub(crate) const MUTABLE_LEDGER_FIRST_ID: u64 = 1u64 << 48;

/// Arena index of a live [`Block`] inside [`BufferPool::blocks`].
pub(crate) type BlockId = usize;

/// Tuple wire form of [`ImportSourceKey`] used inside portable [`image::Snapshot`] and in-flight
/// [`lends::Import`] records so no extra `serde` derives are required on new domain structs.
pub(crate) type ImportSourceTuple = (ClientId, GroupId, u8, ClientId, u64);

/// Session-scoped key for cross-layout import deduplication (`BufferPool::imported_sources`):
/// identifies one immutable source block (by `source_client` and monotonic `source_uid`) imported
/// into destination session `client`'s `(group, class)` representation without touching `cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportSourceKey {
    /// Destination session that owns the deduplicated target block (`SessionScopedImportDedup`).
    pub client: ClientId,
    /// Destination worker group whose representation the target block holds.
    pub group: GroupId,
    /// Destination block class.
    pub class: u8,
    /// Source (predecessor) session that held the immutable source block.
    pub source_client: ClientId,
    /// Monotonic unique identity of the source [`Block`] (prevents `BlockId` reuse aliasing and
    /// survives snapshot compaction).
    pub source_uid: u64,
}

impl ImportSourceKey {
    pub(crate) open spec fn from_tuple_spec(t: ImportSourceTuple) -> Self {
        Self {
            client: t.0,
            group: t.1,
            class: t.2,
            source_client: t.3,
            source_uid: t.4,
        }
    }

    pub(crate) fn to_tuple(self) -> (res: ImportSourceTuple)
        ensures
            Self::from_tuple_spec(res) == self,
    {
        (self.client, self.group, self.class, self.source_client, self.source_uid)
    }

    pub(crate) fn from_tuple(t: ImportSourceTuple) -> (res: Self)
        ensures
            res == Self::from_tuple_spec(t),
    {
        Self {
            client: t.0,
            group: t.1,
            class: t.2,
            source_client: t.3,
            source_uid: t.4,
        }
    }
}

impl TableKey for ImportSourceKey {
    open spec fn spec_hash(self) -> u64 {
        let h1 = spec_mix64(((self.client as u64) << 32) | (self.source_client as u64));
        let h2 = spec_mix64(((self.group.0 as u64) << 8) | (self.class as u64));
        spec_mix64(h1 ^ h2 ^ spec_mix64(self.source_uid))
    }

    fn key_hash(&self) -> (res: u64) {
        let h1 = mix64(((self.client as u64) << 32) | (self.source_client as u64));
        let h2 = mix64(((self.group.0 as u64) << 8) | (self.class as u64));
        mix64(h1 ^ h2 ^ mix64(self.source_uid))
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.client == other.client
            && self.group.0 == other.group.0
            && self.class == other.class
            && self.source_client == other.source_client
            && self.source_uid == other.source_uid
    }
}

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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Memories(pub(crate) u64);

impl Memories {
    /// The most memories a set holds.
    pub(crate) const CAPACITY: usize = 64;

    /// No memory.
    pub(crate) const NONE: Self = Self(0);

    /// Every memory a set can hold.
    pub(crate) const ALL: Self = Self(u64::MAX);

    /// Spec form of [`Self::one`].
    pub open(crate) spec fn one_spec(memory: u8) -> Self {
        if memory < 64 {
            Self(1u64 << (memory as u64))
        } else {
            Self(0)
        }
    }

    /// Spec form of the raw bitmask.
    pub open(crate) spec fn bits_spec(self) -> u64 {
        self.0
    }

    /// The memory numbered `memory`, below [`Self::CAPACITY`].
    pub const fn one(memory: u8) -> (res: Self)
        ensures
            res == Self::one_spec(memory),
            memory < 64 ==> res.bits_spec() != 0,
    {
        if memory < 64 {
            let res = Self(1u64 << (memory as u64));
            proof {
                let m = memory as u64;
                assert((1u64 << m) != 0u64) by (bit_vector)
                    requires m < 64;
            }
            res
        } else {
            Self(0)
        }
    }

    /// No memory.
    pub const fn none() -> Self {
        Self::NONE
    }

    /// Union of two memory sets.
    pub const fn union(self, other: Self) -> (res: Self)
        ensures
            res == self.union_spec(other),
            (self.bits_spec() != 0 || other.bits_spec() != 0) ==> res.bits_spec() != 0,
    {
        let res = Self(self.0 | other.0);
        proof {
            let a = self.0;
            let b = other.0;
            assert((a != 0u64 || b != 0u64) ==> (a | b) != 0u64) by (bit_vector);
        }
        res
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
    pub open(crate) spec fn union_spec(self, other: Self) -> Self {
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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

    /// Whether the block is valid in at least one memory (bitmask non-zero or `Everywhere`).
    pub(crate) open spec fn nonempty_spec(self) -> bool {
        match self {
            Self::Everywhere => true,
            Self::In(valid) => valid.0 != 0,
        }
    }

    /// Spec form of [`Self::and`].
    pub(crate) open spec fn and_spec(self, memories: Memories) -> Self {
        match self {
            Self::Everywhere => Self::Everywhere,
            Self::In(valid) => Self::In(valid.union_spec(memories)),
        }
    }

    /// The validity once the content is also valid in `memories`.
    pub(crate) fn and(self, memories: Memories) -> (res: Self)
        ensures
            res == self.and_spec(memories),
            (self.nonempty_spec() || memories.0 != 0) ==> res.nonempty_spec(),
    {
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
/// its group ([`PageTable`]); otherwise runs of units: one run for an encoder output, a trajectory
/// or a host copy, one run per backing rank of a product, and one more in each memory a `Replicate`
/// brought it to.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Block {
    /// The session class it is a block of; `None` for a slot row.
    pub(crate) class: Option<u8>,
    /// The runs, the first the one it was allocated with: a cached block is
    /// found in its entry by the region of its first run. None for a paged block.
    pub(crate) runs: Vec<Run>,
    /// Its pages, for a block of a class of the model's contexts.
    pub(crate) paged: Option<PageTable>,
    /// The representation its bytes hold: the digests of the content and of the layout of the
    /// session class that wrote them (`Class::tensors`, `Class::encoding`). One key's content may
    /// be held in several representations (another element type, block layout or number of
    /// ranks), and a group reads only a copy in its own class's; zero for a slot row.
    pub(crate) encoding: Encoding,
    /// The memories that hold the block's content, a bit each.
    pub(crate) valid: Validity,
    /// The key it is cached under, while an entry of the cache holds it.
    pub(crate) cached: Option<Key>,
    /// The references that make it private (§8).
    pub(crate) owned: u32,
    /// Total active holder references to this block (`>= 1` while live).
    pub(crate) refs: u32,
    /// Whether a commit took its content: the block is full and no write follows. A shared
    /// block is committed by its entry's key; this marks a private block a commit left with its
    /// owner, a duplicate of a key the cache holds already (R4), whose bytes are as final as a
    /// shared block's, so that a running owner's committed blocks are read by their positions
    /// whether or not the cache took them.
    pub(crate) committed: bool,
    /// Monotonic unique identity assigned at block creation (`0` only if saturated) to prevent
    /// `BlockId` reuse aliasing in session-scoped import deduplication.
    pub(crate) uid: u64,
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
        encoding: Encoding,
        valid: Validity,
        owned: u32,
        refs: u32,
        uid: u64,
    ) -> (res: Self)
        ensures
            res.class == class,
            res.runs@ == runs@,
            res.paged.is_none(),
            res.encoding == encoding,
            res.valid == valid,
            res.cached.is_none(),
            res.owned == owned,
            res.refs == refs,
            !res.committed,
            res.uid == uid,
    {
        Self {
            class,
            runs,
            paged: None,
            encoding,
            valid,
            cached: None,
            owned,
            refs,
            committed: false,
            uid,
        }
    }

    /// Spec form of [`Self::region`].
    pub(crate) open spec fn region_spec(&self) -> u8 {
        match self.paged {
            Some(paged) => paged.arena,
            None => if self.runs@.len() > 0 { self.runs@[0].region } else { 0 },
        }
    }

    /// Whether this block has backing storage (either paged or at least one unit run).
    pub(crate) open spec fn has_storage_spec(&self) -> bool {
        self.paged.is_some() || self.runs@.len() > 0
    }

    /// The region it lies in: its arena's for a paged block, its first run's otherwise.
    pub(crate) fn region(&self) -> (res: u8)
        ensures
            res == self.region_spec(),
    {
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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

/// Proof of [`table_insert`] when `pos` is already at index `lo` of the sorted table `pre`:
/// replacing that entry keeps the table sorted and moves one reference from the old entry to `val`.
proof fn lemma_table_replace_at(pre: Seq<(u32, Held)>, post: Seq<(u32, Held)>, lo: int, pos: u32, val: Held)
    requires
        table_sorted(pre),
        0 <= lo < pre.len(),
        pre[lo].0 == pos,
        post == pre.update(lo, (pos, val)),
    ensures
        table_sorted(post),
        table_lookup_spec(post, pos) == Some(val),
        forall|p: u32| p != pos ==> table_lookup_spec(post, p) == table_lookup_spec(pre, p),
        table_lookup_spec(pre, pos) == Some(pre[lo].1),
        forall|bid: BlockId|
            owner_table_refs(post, bid) + (if pre[lo].1.block_id_spec() == bid { 1nat } else { 0nat })
                == owner_table_refs(pre, bid) + (if val.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post, bid) + match pre[lo].1 { Held::Private(b) if b == bid => 1nat, _ => 0nat }
                == owner_table_priv_refs(pre, bid) + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post, bid) + match pre[lo].1 { Held::Shared(b) if b == bid => 1nat, _ => 0nat }
                == owner_table_shared_refs(pre, bid) + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
{
        assert(pre[lo].0 == pos);
        assert(table_has_pos(pre, pos));
        let c_old = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
        assert(c_old == lo) by {
            if c_old < lo {
                assert(pre[c_old].0 < pre[lo].0);
            } else if c_old > lo {
                assert(pre[lo].0 < pre[c_old].0);
            }
        };
        assert(table_sorted(post)) by {
            assert forall|i: int, j: int|
                #![trigger post[i], post[j]]
                0 <= i < j < post.len() implies post[i].0 < post[j].0
            by {
                assert(post[i].0 == pre[i].0);
                assert(post[j].0 == pre[j].0);
            };
        };
        assert forall|bid: BlockId|
            owner_table_refs(post, bid)
                + (if pre[lo].1.block_id_spec() == bid { 1nat } else { 0nat })
                == owner_table_refs(pre, bid)
                    + (if val.block_id_spec() == bid { 1nat } else { 0nat })
        by {
            lemma_seq_sum_update(pre, lo, (pos, val), f_held_refs(bid));
        };
        assert forall|bid: BlockId|
            owner_table_priv_refs(post, bid)
                + match pre[lo].1 { Held::Private(b) if b == bid => 1nat, _ => 0nat }
                == owner_table_priv_refs(pre, bid)
                    + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat }
        by {
            lemma_seq_sum_update(pre, lo, (pos, val), f_held_priv_refs(bid));
        };
        assert forall|bid: BlockId|
            owner_table_shared_refs(post, bid)
                + match pre[lo].1 { Held::Shared(b) if b == bid => 1nat, _ => 0nat }
                == owner_table_shared_refs(pre, bid)
                    + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat }
        by {
            lemma_seq_sum_update(pre, lo, (pos, val), f_held_shared_refs(bid));
        };
        assert(table_has_pos(post, pos)) by {
            assert(post[lo].0 == pos);
        };
        let c_new = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == pos;
        assert(c_new == lo) by {
            if c_new < lo {
                assert(post[c_new].0 < post[lo].0);
            } else if c_new > lo {
                assert(post[lo].0 < post[c_new].0);
            }
        };
        assert forall|p: u32| p != pos implies
            table_lookup_spec(post, p) == table_lookup_spec(pre, p)
        by {
            assert(table_has_pos(post, p) == table_has_pos(pre, p)) by {
                if table_has_pos(post, p) {
                    let i = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == p;
                    assert(i != lo);
                    assert(pre[i] == post[i]);
                }
                if table_has_pos(pre, p) {
                    let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                    assert(i != lo);
                    assert(post[i] == pre[i]);
                }
            };
            if table_has_pos(pre, p) {
                let i1 = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == p;
                let i2 = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                assert(i1 != lo && i2 != lo);
                assert(i1 == i2) by {
                    if i1 < i2 {
                        assert(pre[i1].0 < pre[i2].0);
                    } else if i1 > i2 {
                        assert(pre[i2].0 < pre[i1].0);
                    }
                };
            }
        };
}

/// Sortedness half of [`lemma_table_insert_at`]: `pos` is absent from `pre`, and inserting it at
/// its insertion point `lo` keeps the table strictly ascending.
proof fn lemma_table_insert_sorted(pre: Seq<(u32, Held)>, post: Seq<(u32, Held)>, lo: int, pos: u32, val: Held)
    requires
        table_sorted(pre),
        0 <= lo <= pre.len(),
        forall|k: int| 0 <= k < lo ==> (#[trigger] pre[k]).0 < pos,
        forall|k: int| lo <= k < pre.len() ==> pos <= (#[trigger] pre[k]).0,
        !(lo < pre.len() && pre[lo].0 == pos),
        post == pre.insert(lo, (pos, val)),
    ensures
        table_sorted(post),
        !table_has_pos(pre, pos),
{
        assert(!table_has_pos(pre, pos)) by {
            if table_has_pos(pre, pos) {
                let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == pos;
                if i < lo {
                    assert(pre[i].0 < pos);
                } else if i == lo {
                    assert(pre[lo].0 != pos);
                } else {
                    assert(pre[lo].0 < pre[i].0);
                    assert(pos <= pre[lo].0);
                }
            }
        };
        assert(table_sorted(post)) by {
            assert forall|i: int, j: int|
                #![trigger post[i], post[j]]
                0 <= i < j < post.len() implies post[i].0 < post[j].0
            by {
                if j < lo {
                    assert(post[i] == pre[i] && post[j] == pre[j]);
                } else if j == lo {
                    assert(post[i] == pre[i] && post[j].0 == pos);
                } else if i == lo {
                    assert(post[i].0 == pos && post[j] == pre[j - 1]);
                    if j - 1 == lo {
                        assert(pos <= pre[lo].0 && pre[lo].0 != pos);
                    } else {
                        assert(pos <= pre[lo].0 && pre[lo].0 < pre[j - 1].0);
                    }
                } else if i < lo {
                    assert(post[i] == pre[i] && post[j] == pre[j - 1]);
                } else {
                    assert(post[i] == pre[i - 1] && post[j] == pre[j - 1]);
                }
            };
        };
}

/// Reference-count half of [`lemma_table_insert_at`]: inserting one entry adds exactly that entry's
/// contribution to each per-block table sum.
proof fn lemma_table_insert_sums(pre: Seq<(u32, Held)>, post: Seq<(u32, Held)>, lo: int, pos: u32, val: Held)
    requires
        0 <= lo <= pre.len(),
        post == pre.insert(lo, (pos, val)),
    ensures
        forall|bid: BlockId|
            owner_table_refs(post, bid) == owner_table_refs(pre, bid) + (if val.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post, bid)
                == owner_table_priv_refs(pre, bid) + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post, bid)
                == owner_table_shared_refs(pre, bid) + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
{
        assert forall|bid: BlockId|
            owner_table_refs(post, bid)
                == owner_table_refs(pre, bid)
                    + (if val.block_id_spec() == bid { 1nat } else { 0nat })
        by {
            lemma_seq_sum_insert(pre, lo, (pos, val), f_held_refs(bid));
        };
        assert forall|bid: BlockId|
            owner_table_priv_refs(post, bid)
                == owner_table_priv_refs(pre, bid)
                    + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat }
        by {
            lemma_seq_sum_insert(pre, lo, (pos, val), f_held_priv_refs(bid));
        };
        assert forall|bid: BlockId|
            owner_table_shared_refs(post, bid)
                == owner_table_shared_refs(pre, bid)
                    + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat }
        by {
            lemma_seq_sum_insert(pre, lo, (pos, val), f_held_shared_refs(bid));
        };
}

/// Lookup half of [`lemma_table_insert_at`]: after inserting at `lo` in a sorted table where `pos`
/// was absent, `pos` maps to `val` and every other position keeps its previous lookup.
proof fn lemma_table_insert_lookup(pre: Seq<(u32, Held)>, post: Seq<(u32, Held)>, lo: int, pos: u32, val: Held)
    requires
        table_sorted(pre),
        table_sorted(post),
        !table_has_pos(pre, pos),
        0 <= lo <= pre.len(),
        post == pre.insert(lo, (pos, val)),
    ensures
        table_lookup_spec(post, pos) == Some(val),
        forall|p: u32| p != pos ==> table_lookup_spec(post, p) == table_lookup_spec(pre, p),
{
        assert(table_has_pos(post, pos)) by {
            assert(post[lo].0 == pos);
        };
        let c_new = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == pos;
        assert(c_new == lo) by {
            if c_new < lo {
                assert(post[c_new].0 < post[lo].0);
            } else if c_new > lo {
                assert(post[lo].0 < post[c_new].0);
            }
        };
        assert forall|p: u32| p != pos implies
            table_lookup_spec(post, p) == table_lookup_spec(pre, p)
        by {
            assert(table_has_pos(post, p) == table_has_pos(pre, p)) by {
                if table_has_pos(post, p) {
                    let i = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == p;
                    assert(i != lo);
                    let oi = if i < lo { i } else { i - 1 };
                    assert(pre[oi] == post[i]);
                }
                if table_has_pos(pre, p) {
                    let i = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                    let ni = if i < lo { i } else { i + 1 };
                    assert(post[ni] == pre[i]);
                }
            };
            if table_has_pos(pre, p) {
                let i1 = choose|i: int| 0 <= i < post.len() && (#[trigger] post[i]).0 == p;
                let i2 = choose|i: int| 0 <= i < pre.len() && (#[trigger] pre[i]).0 == p;
                assert(i1 != lo);
                let oi = if i1 < lo { i1 } else { i1 - 1 };
                assert(pre[oi] == post[i1]);
                assert(oi == i2) by {
                    if oi < i2 {
                        assert(pre[oi].0 < pre[i2].0);
                    } else if oi > i2 {
                        assert(pre[i2].0 < pre[oi].0);
                    }
                };
            }
        };
}

/// Inserting `(pos, val)` at the insertion point `lo` of a sorted owner table: the result stays
/// sorted, `pos` maps to `val`, other lookups are unchanged, and each per-block sum gains exactly
/// the new entry's contribution.
proof fn lemma_table_insert_at(pre: Seq<(u32, Held)>, post: Seq<(u32, Held)>, lo: int, pos: u32, val: Held)
    requires
        table_sorted(pre),
        0 <= lo <= pre.len(),
        forall|k: int| 0 <= k < lo ==> (#[trigger] pre[k]).0 < pos,
        forall|k: int| lo <= k < pre.len() ==> pos <= (#[trigger] pre[k]).0,
        !(lo < pre.len() && pre[lo].0 == pos),
        post == pre.insert(lo, (pos, val)),
    ensures
        table_sorted(post),
        table_lookup_spec(post, pos) == Some(val),
        forall|p: u32| p != pos ==> table_lookup_spec(post, p) == table_lookup_spec(pre, p),
        table_lookup_spec(pre, pos) is None,
        forall|bid: BlockId|
            owner_table_refs(post, bid) == owner_table_refs(pre, bid) + (if val.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post, bid)
                == owner_table_priv_refs(pre, bid) + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post, bid)
                == owner_table_shared_refs(pre, bid) + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
{
    lemma_table_insert_sorted(pre, post, lo, pos, val);
    lemma_table_insert_sums(pre, post, lo, pos, val);
    lemma_table_insert_lookup(pre, post, lo, pos, val);
}

/// Inserts `(pos, val)` into a position-sorted owner table, returning any previous entry at `pos`.
#[verifier::spinoff_prover]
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
        forall|bid: BlockId|
            owner_table_priv_refs(final(table)@, bid)
                + match prev { Some(Held::Private(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_priv_refs(old(table)@, bid)
                    + match val { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(final(table)@, bid)
                + match prev { Some(Held::Shared(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_shared_refs(old(table)@, bid)
                    + match val { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
        table_lookup_spec(final(table)@, pos) == Some(val),
        forall|p: u32| p != pos ==> table_lookup_spec(final(table)@, p) == table_lookup_spec(old(table)@, p),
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
            lemma_table_replace_at(pre, table@, lo as int, pos, val);
            assert(pre[lo as int] == (pos, prev));
            assert(table@ =~= pre.update(lo as int, (pos, val)));
        }
        Some(prev)
    } else {
        table.insert(lo, (pos, val));
        proof {
            lemma_table_insert_at(pre, table@, lo as int, pos, val);
            assert(table@ =~= pre.insert(lo as int, (pos, val)));
        }
        None
    }
}

/// Removes `pos` from a position-sorted owner table, returning its previous entry if present.
#[verifier::spinoff_prover]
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
        forall|bid: BlockId|
            owner_table_priv_refs(old(table)@, bid)
                == owner_table_priv_refs(final(table)@, bid)
                    + match prev { Some(Held::Private(b)) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(old(table)@, bid)
                == owner_table_shared_refs(final(table)@, bid)
                    + match prev { Some(Held::Shared(b)) if b == bid => 1nat, _ => 0nat },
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
            assert forall|bid: BlockId|
                owner_table_priv_refs(pre, bid)
                    == owner_table_priv_refs(table@, bid)
                        + match removed { Held::Private(b) if b == bid => 1nat, _ => 0nat }
            by {
                lemma_seq_sum_remove(pre, lo as int, f_held_priv_refs(bid));
            };
            assert forall|bid: BlockId|
                owner_table_shared_refs(pre, bid)
                    == owner_table_shared_refs(table@, bid)
                        + match removed { Held::Shared(b) if b == bid => 1nat, _ => 0nat }
            by {
                lemma_seq_sum_remove(pre, lo as int, f_held_shared_refs(bid));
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
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Owner {
    pub(crate) group: GroupId,
    pub(crate) slot: BlockId,
    /// Per class, sorted by ascending position.
    pub(crate) tables: Vec<Vec<(u32, Held)>>,
    /// Whether its lend or its import waits or runs: it then takes only a detach.
    pub(crate) moving: bool,
}

/// A key's content, per tier.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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

    /// Spec helper: memory bit index addressed by this group's ranks.
    pub open(crate) spec fn memory_spec(&self) -> u8 {
        self.memory
    }

    /// A group whose ranks address the memory of bit `memory`, with the
    /// region of its slot rows and per class its device regions, no
    /// receiving region, no host part, and nothing waiting on it.
    pub fn new(memory: u8, slots: u8, regions: Vec<Vec<u8>>) -> (res: Self)
        ensures
            res.deferred_empty_spec(),
            res.memory_spec() == memory,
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
            res.memory_spec() == self.memory_spec(),
    {
        self.receives = receives;
        self
    }

    /// Sets the host parts for each class.
    pub fn with_parts(mut self, parts: Vec<Memories>) -> (res: Self)
        ensures
            Self::same_deferred_spec(self, res),
            res.memory_spec() == self.memory_spec(),
    {
        self.parts = parts;
        self
    }
}

/// Where the result of a copy goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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

/// Pointwise equality of `ghost_held`, `ghost_priv`, and `ghost_commit` between `pre` and `post`.
pub open(crate) spec fn keeps_held(pre: BufferPool, post: BufferPool) -> bool {
    &&& held_eq(post.ghost_held@, pre.ghost_held@)
    &&& held_eq(post.ghost_priv@, pre.ghost_priv@)
    &&& held_eq(post.ghost_commit@, pre.ghost_commit@)
    &&& post.ghost_closing@ == pre.ghost_closing@
}

/// Preserves block liveness, non-empty validity, backing storage, and private-owner placement
/// for every block carrying an in-flight `ghost_commit` token in `post`.
pub open(crate) spec fn keeps_pending_commits(pre: BufferPool, post: BufferPool) -> bool {
    &&& forall|b: BlockId|
        #[trigger] held_at(post.ghost_commit@, b) >= 1
            && (b as int) < pre.blocks@.len()
            && pre.blocks@[b as int].is_some()
        ==> {
            &&& (b as int) < post.blocks@.len()
            &&& post.blocks@[b as int].is_some()
            &&& (pre.blocks@[b as int].unwrap().valid.nonempty_spec()
                ==> post.blocks@[b as int].unwrap().valid.nonempty_spec())
            &&& (pre.blocks@[b as int].unwrap().has_storage_spec()
                ==> post.blocks@[b as int].unwrap().has_storage_spec())
        }
    &&& forall|client: ClientId, owner: OwnerId, class: u8, at: u32, b: BlockId|
        #![trigger owner_priv_at_ok(post.owners.vals_spec(), post.owners.map_view(), client, owner, class, at, b)]
        held_at(post.ghost_commit@, b) >= 1
            && owner_priv_at_ok(pre.owners.vals_spec(), pre.owners.map_view(), client, owner, class, at, b)
        ==> owner_priv_at_ok(post.owners.vals_spec(), post.owners.map_view(), client, owner, class, at, b)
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
    &&& post.ghost_closing@ == pre.ghost_closing@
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
// Exact 8-table principal reference counting (`principal_refs`) and `ghost_held`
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

/// Waiting commit weight function for `(ClientId, Deferred)` pairs inside `settle_loop`'s `due` queue.
pub(crate) open spec fn f_due_pair_commit_refs(bid: BlockId) -> spec_fn((ClientId, Deferred)) -> nat {
    |p: (ClientId, Deferred)| deferred_commit_refs(p.1, bid)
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

/// Total references to `bid` across all 8 principal tables (matching `blocks_scan`).
pub(crate) open spec fn principal_refs_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    bid: BlockId,
) -> nat {
    seq_sum(cache, f_entry_refs(bid))
        + seq_sum(owners, f_owner_refs(bid))
        + seq_sum(groups, f_group_refs(bid))
        + seq_sum(holds, f_vec_bid_refs(bid))
        + seq_sum(borrows, f_vec_bid_refs(bid))
        + seq_sum(placing, f_placing_refs(bid))
        + seq_sum(copies, f_copy_list_refs(bid))
        + seq_sum(imported, f_bid_count(bid))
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
/// `refs < u32::MAX ==> principal_refs + ghost_held == refs` (sticky `u32::MAX` saturation),
/// while freed and out-of-bounds blocks satisfy `principal_refs + ghost_held == 0`.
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
    imported: Seq<BlockId>,
    bid: BlockId,
) -> bool {
    let total = principal_refs_fields(
        cache, owners, groups, holds, borrows, placing, copies, imported, bid,
    ) + held_at(ghost_held, bid);
    if (bid as int) < blocks.len() {
        match blocks[bid as int] {
            Some(b) => b.refs > 0 && (b.refs < u32::MAX ==> total == b.refs as nat),
            None => total == 0,
        }
    } else {
        total == 0
    }
}

/// Whether `runs` contains unit `(region, u)`.
pub(crate) open spec fn runs_hold_unit(runs: Seq<Run>, region: u8, u: int) -> bool {
    exists|k: int|
        0 <= k < runs.len()
            && (#[trigger] runs[k]).region == region
            && runs[k].unit_set().contains(u)
}

/// P3 full conservation (modulo an in-flight `pending` run slice during alloc/reclaim):
/// every non-free member unit of every region belongs either to a live block or to `pending`.
pub(crate) open spec fn regions_covered_except(
    regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
    pending: Seq<Run>,
) -> bool {
    forall|r: int, u: int|
        0 <= r < regions.len()
            && (#[trigger] regions[r].member_set().contains(u))
            && !regions[r].free_set().contains(u)
        ==> (
            runs_hold_unit(pending, r as u8, u)
            || exists|bid: int|
                0 <= bid < blocks.len()
                    && (#[trigger] blocks[bid]).is_some()
                    && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
        )
}

/// P3 full conservation: every non-free member unit of every region is held by a live block
/// (`free ∪ held == member`, which together with `free ∩ held == ∅` gives exact P7 `free + held == cap`).
pub(crate) open spec fn regions_covered(
    regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
) -> bool {
    regions_covered_except(regions, blocks, Seq::empty())
}

/// Updating non-run fields of live blocks preserves `regions_covered`.
pub(crate) proof fn lemma_regions_covered_same_runs(
    regions: Seq<Region>,
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
)
    requires
        regions_covered(regions, old_blocks),
        new_blocks.len() == old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& new_blocks[bid].unwrap().runs@ == old_blocks[bid].unwrap().runs@
        },
    ensures
        regions_covered(regions, new_blocks),
{
    assert forall|r: int, u: int|
        0 <= r < regions.len()
            && (#[trigger] regions[r].member_set().contains(u))
            && !regions[r].free_set().contains(u)
        implies (
            runs_hold_unit(Seq::empty(), r as u8, u)
            || exists|bid: int|
                0 <= bid < new_blocks.len()
                    && (#[trigger] new_blocks[bid]).is_some()
                    && runs_hold_unit(new_blocks[bid].unwrap().runs@, r as u8, u)
        )
    by {
        assert(!runs_hold_unit(Seq::empty(), r as u8, u));
        let bid = choose|bid: int|
            0 <= bid < old_blocks.len()
                && (#[trigger] old_blocks[bid]).is_some()
                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
        assert(new_blocks[bid].is_some());
        assert(new_blocks[bid].unwrap().runs@ == old_blocks[bid].unwrap().runs@);
    };
}

/// Mutating one region `r_idx` while preserving `span` and `free ∪ outside` preserves `regions_covered`.
pub(crate) proof fn lemma_regions_covered_same_nonfree(
    old_regions: Seq<Region>,
    new_regions: Seq<Region>,
    blocks: Seq<Option<Block>>,
    r_idx: int,
)
    requires
        regions_covered(old_regions, blocks),
        new_regions.len() == old_regions.len(),
        0 <= r_idx < old_regions.len(),
        forall|i: int| 0 <= i < old_regions.len() && i != r_idx ==> new_regions[i] == old_regions[i],
        new_regions[r_idx].span_spec() == old_regions[r_idx].span_spec(),
        new_regions[r_idx].free_set().union(new_regions[r_idx].outside_set())
            =~= old_regions[r_idx].free_set().union(old_regions[r_idx].outside_set()),
    ensures
        regions_covered(new_regions, blocks),
{
    assert forall|r: int, u: int|
        0 <= r < new_regions.len()
            && (#[trigger] new_regions[r].member_set().contains(u))
            && !new_regions[r].free_set().contains(u)
        implies (
            runs_hold_unit(Seq::empty(), r as u8, u)
            || exists|bid: int|
                0 <= bid < blocks.len()
                    && (#[trigger] blocks[bid]).is_some()
                    && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
        )
    by {
        if r == r_idx {
            assert(new_regions[r].span_set().contains(u));
            assert(!new_regions[r].outside_set().contains(u));
            assert(!new_regions[r].free_set().union(new_regions[r].outside_set()).contains(u));
            assert(!old_regions[r].free_set().union(old_regions[r].outside_set()).contains(u));
            assert(old_regions[r].member_set().contains(u));
            assert(!old_regions[r].free_set().contains(u));
        } else {
            assert(old_regions[r] == new_regions[r]);
            assert(old_regions[r].member_set().contains(u));
            assert(!old_regions[r].free_set().contains(u));
        }
    };
}

/// Global 8-table refcount conservation across every `BlockId`.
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
    imported: Seq<BlockId>,
) -> bool {
    forall|bid: BlockId|
        #[trigger] block_refs_ok_fields(
            blocks, ghost_held, cache, owners, groups, holds, borrows, placing, copies, imported, bid,
        )
}

// -----------------------------------------------------------------------------
// P1 (Isolation) and P2 (Integrity) sub-counts and role exclusivity predicates
// -----------------------------------------------------------------------------

/// Device cache references to `bid` in one cache `Entry`.
pub(crate) open spec fn entry_device_refs(e: Entry, bid: BlockId) -> nat {
    seq_sum(e.device@, f_device_refs(bid))
}

/// Weight function for device cache references across `self.cache`.
pub(crate) open spec fn f_entry_device_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_device_refs(e, bid)
}

/// Host cache reference to `bid` in one cache `Entry`.
pub(crate) open spec fn entry_host_refs(e: Entry, bid: BlockId) -> nat {
    match e.host {
        Some((hid, _, _)) => if hid == bid { 1nat } else { 0nat },
        None => 0nat,
    }
}

/// Weight function for host cache references across `self.cache`.
pub(crate) open spec fn f_entry_host_refs(bid: BlockId) -> spec_fn(Entry) -> nat {
    |e: Entry| entry_host_refs(e, bid)
}

/// Weight function for owner slot references across `self.owners`.
pub(crate) open spec fn f_owner_slot_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| if o.slot == bid { 1nat } else { 0nat }
}

/// Weight function for `Held::Private(bid)` entries in one owner table.
pub(crate) open spec fn f_held_priv_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |e: (u32, Held)| match e.1 {
        Held::Private(b) => if b == bid { 1nat } else { 0nat },
        Held::Shared(_) => 0nat,
    }
}

/// Private references to `bid` in one owner table.
pub(crate) open spec fn owner_table_priv_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_priv_refs(bid))
}

/// Weight function for per-class private references inside an `Owner`.
pub(crate) open spec fn f_owner_table_priv_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_priv_refs(t@, bid)
}

/// Private table references to `bid` in one `Owner`.
pub(crate) open spec fn owner_priv_refs(o: Owner, bid: BlockId) -> nat {
    seq_sum(o.tables@, f_owner_table_priv_refs(bid))
}

/// Weight function for private table references across `self.owners`.
pub(crate) open spec fn f_owner_priv_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_priv_refs(o, bid)
}

/// Weight function for `Held::Shared(bid)` entries in one owner table.
pub(crate) open spec fn f_held_shared_refs(bid: BlockId) -> spec_fn((u32, Held)) -> nat {
    |e: (u32, Held)| match e.1 {
        Held::Shared(b) => if b == bid { 1nat } else { 0nat },
        Held::Private(_) => 0nat,
    }
}

/// Shared (pinned) references to `bid` in one owner table.
pub(crate) open spec fn owner_table_shared_refs(t: Seq<(u32, Held)>, bid: BlockId) -> nat {
    seq_sum(t, f_held_shared_refs(bid))
}

/// Weight function for per-class shared references inside an `Owner`.
pub(crate) open spec fn f_owner_table_shared_refs(bid: BlockId) -> spec_fn(Vec<(u32, Held)>) -> nat {
    |t: Vec<(u32, Held)>| owner_table_shared_refs(t@, bid)
}

/// Shared (pinned) table references to `bid` in one `Owner`.
pub(crate) open spec fn owner_shared_refs(o: Owner, bid: BlockId) -> nat {
    seq_sum(o.tables@, f_owner_table_shared_refs(bid))
}

/// Weight function for shared table references across `self.owners`.
pub(crate) open spec fn f_owner_shared_refs(bid: BlockId) -> spec_fn(Owner) -> nat {
    |o: Owner| owner_shared_refs(o, bid)
}

/// Deferred commit reference to `bid` in one `Deferred` work item.
pub(crate) open spec fn deferred_commit_refs(d: Deferred, bid: BlockId) -> nat {
    match d {
        Deferred::Commit { block, .. } => if block == bid { 1nat } else { 0nat },
        _ => 0nat,
    }
}

/// Weight function for `(stamp, Deferred)` pairs counting waiting commits for `bid`.
pub(crate) open spec fn f_deferred_pair_commit_refs(bid: BlockId) -> spec_fn((u64, Deferred)) -> nat {
    |p: (u64, Deferred)| deferred_commit_refs(p.1, bid)
}

/// Waiting commit references to `bid` in one `Group`.
pub(crate) open spec fn group_commit_refs(g: Group, bid: BlockId) -> nat {
    seq_sum(g.deferred@, f_deferred_pair_commit_refs(bid))
}

/// Weight function for waiting commit references across `self.groups`.
pub(crate) open spec fn f_group_commit_refs(bid: BlockId) -> spec_fn(Group) -> nat {
    |g: Group| group_commit_refs(g, bid)
}

/// Whether `c` writes a dedicated private destination block (neither fill, nor Put, nor Restore).
pub(crate) open spec fn copy_is_priv_write(c: Copy) -> bool {
    !c.fill && !(c.to is Slot) && match c.to {
        Target::Entry { remote: true, .. } => false,
        _ => true,
    }
}

/// Private destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_priv_write_refs(c: Copy, bid: BlockId) -> nat {
    if copy_is_priv_write(c) && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for private destination writes inside a copy list.
pub(crate) open spec fn f_copy_priv_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_priv_write_refs(c, bid)
}

/// Private destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_priv_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_priv_write_refs(bid))
}

/// Weight function for private destination writes across `self.copies`.
pub(crate) open spec fn f_copy_list_priv_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_priv_write_refs(cs@, bid)
}

/// Whether `c` is a non-fill `Restore` writing an owner's slot block.
pub(crate) open spec fn copy_is_slot_write(c: Copy) -> bool {
    !c.fill && (c.to is Slot)
}

/// Slot destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_slot_write_refs(c: Copy, bid: BlockId) -> nat {
    if copy_is_slot_write(c) && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for slot destination writes inside a copy list.
pub(crate) open spec fn f_copy_slot_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_slot_write_refs(c, bid)
}

/// Slot destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_slot_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_slot_write_refs(bid))
}

/// Weight function for slot destination writes across `self.copies`.
pub(crate) open spec fn f_copy_list_slot_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_slot_write_refs(cs@, bid)
}

/// Whether `c` is a worker-driven copy (`Clone`, `Load`, `Store`, `Save`, or `Restore`),
/// as opposed to a background task (`Import`, `Put`, `Prefetch`, `Replicate`).
pub(crate) open spec fn is_worker_copy(c: Copy) -> bool {
    c.deadline.is_none() && match c.to {
        Target::Owner { .. } | Target::Entry { remote: false, .. } | Target::Slot { .. } => true,
        _ => false,
    }
}

/// Worker-copy source read references to `bid` in one `Copy`.
pub(crate) open spec fn copy_worker_read_refs(c: Copy, bid: BlockId) -> nat {
    if is_worker_copy(c) { bid_seq_count(c.reads@, bid) } else { 0nat }
}

/// Weight function for worker-copy read references inside a copy list.
pub(crate) open spec fn f_copy_worker_read_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_worker_read_refs(c, bid)
}

/// Worker-copy read references to `bid` across a copy list.
pub(crate) open spec fn copy_list_worker_read_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_worker_read_refs(bid))
}

/// Weight function for worker-copy read references across `self.copies`.
pub(crate) open spec fn f_copy_list_worker_read_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_worker_read_refs(cs@, bid)
}

/// Remote-store (`Put`) target write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_put_write_refs(c: Copy, bid: BlockId) -> nat {
    match c.to {
        Target::Entry { remote: true, .. } if c.write == bid => 1nat,
        _ => 0nat,
    }
}

/// Weight function for `Put` target writes inside a copy list.
pub(crate) open spec fn f_copy_put_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_put_write_refs(c, bid)
}

/// `Put` target write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_put_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_put_write_refs(bid))
}

/// Weight function for `Put` target writes across `self.copies`.
pub(crate) open spec fn f_copy_list_put_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_put_write_refs(cs@, bid)
}

/// Fill destination write reference to `bid` in one `Copy`.
pub(crate) open spec fn copy_fill_write_refs(c: Copy, bid: BlockId) -> nat {
    if c.fill && c.write == bid { 1nat } else { 0nat }
}

/// Weight function for fill destination writes inside a copy list.
pub(crate) open spec fn f_copy_fill_write_refs(bid: BlockId) -> spec_fn(Copy) -> nat {
    |c: Copy| copy_fill_write_refs(c, bid)
}

/// Fill destination write references to `bid` across a copy list.
pub(crate) open spec fn copy_list_fill_write_refs(cs: Seq<Copy>, bid: BlockId) -> nat {
    seq_sum(cs, f_copy_fill_write_refs(bid))
}

/// Weight function for fill destination writes across `self.copies`.
pub(crate) open spec fn f_copy_list_fill_write_refs(bid: BlockId) -> spec_fn(Vec<Copy>) -> nat {
    |cs: Vec<Copy>| copy_list_fill_write_refs(cs@, bid)
}

/// Decomposes total `cache`, `owners`, `groups`, and `copies` principal refcounts into their P1/P2
/// role sub-counts for `bid`.
pub(crate) proof fn lemma_subcounts_from_principal_refs(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    copies: Seq<Vec<Copy>>,
    bid: BlockId,
)
    ensures
        seq_sum(cache, f_entry_device_refs(bid)) + seq_sum(cache, f_entry_host_refs(bid))
            == seq_sum(cache, f_entry_refs(bid)),
        seq_sum(owners, f_owner_slot_refs(bid)) + seq_sum(owners, f_owner_priv_refs(bid))
            + seq_sum(owners, f_owner_shared_refs(bid))
            == seq_sum(owners, f_owner_refs(bid)),
        seq_sum(groups, f_group_commit_refs(bid)) <= seq_sum(groups, f_group_refs(bid)),
        seq_sum(copies, f_copy_list_priv_write_refs(bid))
            + seq_sum(copies, f_copy_list_slot_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_worker_read_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_put_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
        seq_sum(copies, f_copy_list_fill_write_refs(bid))
            <= seq_sum(copies, f_copy_list_refs(bid)),
{
    crate::collections::lemma_seq_sum_add(
        cache,
        f_entry_device_refs(bid),
        f_entry_host_refs(bid),
        f_entry_refs(bid),
    );
    assert forall|i: int| 0 <= i < owners.len() implies
        f_owner_slot_refs(bid)(owners[i]) + f_owner_priv_refs(bid)(owners[i])
            + f_owner_shared_refs(bid)(owners[i])
            == f_owner_refs(bid)(owners[i])
    by {
        let o = owners[i];
        assert forall|c: int| 0 <= c < o.tables@.len() implies
            f_owner_table_priv_refs(bid)(o.tables@[c]) + f_owner_table_shared_refs(bid)(o.tables@[c])
                == f_owner_table_refs(bid)(o.tables@[c])
        by {
            crate::collections::lemma_seq_sum_add(
                o.tables@[c]@,
                f_held_priv_refs(bid),
                f_held_shared_refs(bid),
                f_held_refs(bid),
            );
        };
        crate::collections::lemma_seq_sum_add(
            o.tables@,
            f_owner_table_priv_refs(bid),
            f_owner_table_shared_refs(bid),
            f_owner_table_refs(bid),
        );
    };
    assert forall|i: int| 0 <= i < copies.len() implies {
        &&& f_copy_list_worker_read_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
        &&& f_copy_list_put_write_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
        &&& f_copy_list_fill_write_refs(bid)(copies[i]) <= f_copy_list_refs(bid)(copies[i])
    } by {
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_worker_read_refs(bid), f_copy_refs(bid));
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_put_write_refs(bid), f_copy_refs(bid));
        crate::collections::lemma_seq_sum_le(copies[i]@, f_copy_fill_write_refs(bid), f_copy_refs(bid));
    };
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_worker_read_refs(bid), f_copy_list_refs(bid));
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_put_write_refs(bid), f_copy_list_refs(bid));
    crate::collections::lemma_seq_sum_le(copies, f_copy_list_fill_write_refs(bid), f_copy_list_refs(bid));
    let f_ps = |o: Owner| f_owner_priv_refs(bid)(o) + f_owner_shared_refs(bid)(o);
    crate::collections::lemma_seq_sum_add(owners, f_owner_priv_refs(bid), f_owner_shared_refs(bid), f_ps);
    crate::collections::lemma_seq_sum_add(owners, f_owner_slot_refs(bid), f_ps, f_owner_refs(bid));

    assert forall|i: int| 0 <= i < groups.len() implies
        f_group_commit_refs(bid)(groups[i]) <= f_group_refs(bid)(groups[i])
    by {
        crate::collections::lemma_seq_sum_le(
            groups[i].deferred@,
            f_deferred_pair_commit_refs(bid),
            f_deferred_pair_refs(bid),
        );
    };
    crate::collections::lemma_seq_sum_le(groups, f_group_commit_refs(bid), f_group_refs(bid));

    let f_cw_sw = |c: Copy| f_copy_priv_write_refs(bid)(c) + f_copy_slot_write_refs(bid)(c);
    let f_list_cw_sw = |cs: Vec<Copy>| f_copy_list_priv_write_refs(bid)(cs) + f_copy_list_slot_write_refs(bid)(cs);
    assert forall|i: int| 0 <= i < copies.len() implies
        f_list_cw_sw(copies[i]) <= f_copy_list_refs(bid)(copies[i])
    by {
        crate::collections::lemma_seq_sum_add(
            copies[i]@,
            f_copy_priv_write_refs(bid),
            f_copy_slot_write_refs(bid),
            f_cw_sw,
        );
        crate::collections::lemma_seq_sum_le(copies[i]@, f_cw_sw, f_copy_refs(bid));
    };
    crate::collections::lemma_seq_sum_add(
        copies,
        f_copy_list_priv_write_refs(bid),
        f_copy_list_slot_write_refs(bid),
        f_list_cw_sw,
    );
    crate::collections::lemma_seq_sum_le(copies, f_list_cw_sw, f_copy_list_refs(bid));
}

/// Reversing a `Seq<Copy>` preserves `copy_list_priv_write_refs` and `copy_list_slot_write_refs`.
pub(crate) proof fn lemma_copy_list_write_refs_reverse(s: Seq<Copy>, r: Seq<Copy>)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId| copy_list_priv_write_refs(r, bid) == copy_list_priv_write_refs(s, bid),
        forall|bid: BlockId| copy_list_slot_write_refs(r, bid) == copy_list_slot_write_refs(s, bid),
{
    assert forall|bid: BlockId| copy_list_priv_write_refs(r, bid) == copy_list_priv_write_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_priv_write_refs(bid));
    };
    assert forall|bid: BlockId| copy_list_slot_write_refs(r, bid) == copy_list_slot_write_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_slot_write_refs(bid));
    };
}

/// Reversing a `Seq<(u64, Deferred)>` preserves waiting commit counts.
pub(crate) proof fn lemma_deferred_commit_refs_reverse(
    s: Seq<(u64, Deferred)>,
    r: Seq<(u64, Deferred)>,
)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId|
            seq_sum(r, f_deferred_pair_commit_refs(bid)) == seq_sum(s, f_deferred_pair_commit_refs(bid)),
{
    assert forall|bid: BlockId|
        seq_sum(r, f_deferred_pair_commit_refs(bid)) == seq_sum(s, f_deferred_pair_commit_refs(bid))
    by {
        lemma_seq_sum_reverse(s, r, f_deferred_pair_commit_refs(bid));
    };
}

/// Per-`BlockId` P1 (Isolation) and P2 (Integrity) role exclusivity invariant.
pub(crate) open spec fn block_roles_ok_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    bid: BlockId,
) -> bool {
    let cd = seq_sum(cache, f_entry_device_refs(bid));
    let ch = seq_sum(cache, f_entry_host_refs(bid));
    let cr = cd + ch;
    let imp = seq_sum(imported, f_bid_count(bid));
    let sl = seq_sum(owners, f_owner_slot_refs(bid));
    let pr = seq_sum(owners, f_owner_priv_refs(bid));
    let sh = seq_sum(owners, f_owner_shared_refs(bid));
    let gcm = held_at(ghost_commit, bid);
    let dc = seq_sum(groups, f_group_commit_refs(bid)) + gcm;
    let hld = seq_sum(holds, f_vec_bid_refs(bid));
    let cw = seq_sum(copies, f_copy_list_priv_write_refs(bid));
    let sw = seq_sum(copies, f_copy_list_slot_write_refs(bid));
    let wrd = seq_sum(copies, f_copy_list_worker_read_refs(bid));
    let put = seq_sum(copies, f_copy_list_put_write_refs(bid));
    let cfl = seq_sum(copies, f_copy_list_fill_write_refs(bid));
    let gh = held_at(ghost_held, bid);
    let gp = held_at(ghost_priv, bid);
    let priv_total = sl + pr + cw + gp;
    &&& gp <= gh
    &&& gcm <= gh
    &&& priv_total <= 1
    &&& (priv_total > 0 ==> cr == 0 && sh == 0 && imp == 0)
    &&& sw <= 1
    &&& (sw > 0 ==> cr == 0 && sh == 0 && imp == 0 && pr == 0 && cw == 0 && gp == 0 && dc == 0)
    &&& cr <= 1
    &&& imp <= 1
    &&& (cr > 0 ==> imp == 0)
    &&& (sh > 0 ==> cd == 1 || imp == 1)
    &&& (hld > 0 ==> ch == 1)
    &&& dc <= 1
    &&& (dc > 0 ==> cr == 0 && sh == 0 && imp == 0 && sl == 0 && cw == 0 && gp == 0 && sw == 0)
    &&& (pr > 0 || cw > 0 || gp > 0 || dc > 0) ==> wrd == 0
    &&& (cw > 0 || gp > 0) ==> put == 0 && cfl == 0
}

/// Global P1/P2 role exclusivity across every `BlockId`.
pub(crate) open spec fn roles_ok_fields(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
) -> bool {
    forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        )
}

/// Decreasing `ghost_priv` at `id` by up to `1` preserves `roles_ok_fields`.
pub(crate) proof fn lemma_roles_ok_drop_ghost_priv(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit),
    ensures
        roles_ok_fields(
            cache,
            owners,
            groups,
            holds,
            copies,
            imported,
            ghost_held,
            held_dec(ghost_priv, id, 1),
            ghost_commit,
        ),
{
    let new_gp = held_dec(ghost_priv, id, 1);
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, new_gp, ghost_commit, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// Decreasing `ghost_commit` at `id` by up to `1` preserves `roles_ok_fields`.
pub(crate) proof fn lemma_roles_ok_drop_ghost_commit(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    ghost_held: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit),
    ensures
        roles_ok_fields(
            cache,
            owners,
            groups,
            holds,
            copies,
            imported,
            ghost_held,
            ghost_priv,
            held_dec(ghost_commit, id, 1),
        ),
{
    let new_gc = held_dec(ghost_commit, id, 1);
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, new_gc, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, ghost_held, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// Changing only `ghost_held` preserves `roles_ok_fields` whenever `ghost_priv` and `ghost_commit`
/// remain bounded by the new `ghost_held`.
pub(crate) proof fn lemma_roles_ok_ghost_held_monotone(
    cache: Seq<Entry>,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    old_gh: spec_fn(BlockId) -> nat,
    new_gh: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
)
    requires
        roles_ok_fields(cache, owners, groups, holds, copies, imported, old_gh, ghost_priv, ghost_commit),
        forall|bid: BlockId|
            held_at(ghost_priv, bid) <= held_at(new_gh, bid)
                && held_at(ghost_commit, bid) <= held_at(new_gh, bid),
    ensures
        roles_ok_fields(cache, owners, groups, holds, copies, imported, new_gh, ghost_priv, ghost_commit),
{
    assert forall|bid: BlockId|
        #[trigger] block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, new_gh, ghost_priv, ghost_commit, bid,
        )
    by {
        assert(block_roles_ok_fields(
            cache, owners, groups, holds, copies, imported, old_gh, ghost_priv, ghost_commit, bid,
        ));
    };
}

/// P2 cache entry well-formedness: every device-cached block is valid in at least one memory,
/// has backing storage (`paged` or `runs.len() > 0`), and within each key's device list all
/// blocks lie in distinct regions (`Block::region_spec`).
pub(crate) open spec fn cache_entries_wf(
    cache: Seq<Entry>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|ci: int| 0 <= ci < cache.len() ==> {
        let dev = (#[trigger] cache[ci]).device@;
        &&& forall|d: int| 0 <= d < dev.len() ==> {
            let bid = (#[trigger] dev[d]).0;
            (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().valid.nonempty_spec()
                && blocks[bid as int].unwrap().has_storage_spec()
        }
        &&& forall|d1: int, d2: int|
            #![trigger dev[d1], dev[d2]]
            0 <= d1 < d2 < dev.len() ==> {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                blocks[b1 as int].unwrap().region_spec()
                    != blocks[b2 as int].unwrap().region_spec()
            }
    }
}

/// Whether `block` is either not held privately in any owner table or sits specifically at
/// `(client, owner, class, at)`.
pub(crate) open spec fn owner_priv_at_ok(
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    client: ClientId,
    owner: OwnerId,
    class: u8,
    at: u32,
    block: BlockId,
) -> bool {
    seq_sum(owners_vals, f_owner_priv_refs(block)) > 0 ==> (
        owners_map.dom().contains((client, owner))
            && (class as int) < owners_map[(client, owner)].tables@.len()
            && table_lookup_spec(owners_map[(client, owner)].tables@[class as int]@, at)
                == Some(Held::Private(block))
    )
}

/// P2 waiting-commit well-formedness for one `Deferred` item.
pub(crate) open spec fn deferred_item_wf(
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    blocks: Seq<Option<Block>>,
    d: Deferred,
) -> bool {
    match d {
        Deferred::Commit { queue, owner, class, at, block, .. } => {
            &&& (block as int) < blocks.len()
            &&& blocks[block as int].is_some()
            &&& blocks[block as int].unwrap().valid.nonempty_spec()
            &&& blocks[block as int].unwrap().has_storage_spec()
            &&& owner_priv_at_ok(owners_vals, owners_map, queue.0, owner, class, at, block)
        }
        _ => true,
    }
}

/// P2 waiting-commit well-formedness across every deferred queue in `self.groups`.
pub(crate) open spec fn deferred_commits_wf(
    groups: Seq<Group>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|gi: int, di: int|
        0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len() ==>
            deferred_item_wf(owners_vals, owners_map, blocks, (#[trigger] groups[gi].deferred@[di]).1)
}

/// Whether a copy target writes on behalf of `owner` (an owner table, an owner's slot, or an
/// import into an owner).
pub(crate) open spec fn target_names_owner(to: Target, owner: OwnerId) -> bool {
    match to {
        Target::Owner { owner: o, .. } => o == owner,
        Target::Slot { owner: o } => o == owner,
        Target::Import { owner: o, .. } => o == owner,
        _ => false,
    }
}

/// P1 `Restore` slot-copy well-formedness: every `Target::Slot { owner }` copy is non-fill and
/// writes only `(task.0.0, owner)`'s slot (never any other live owner's slot).
pub(crate) open spec fn slot_copies_wf(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    owners: Map<(ClientId, OwnerId), Owner>,
) -> bool {
    forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task) && 0 <= ci < (#[trigger] copies[task])@.len() ==> {
            let cp = (#[trigger] copies[task]@[ci]);
            match cp.to {
                Target::Slot { owner } => {
                    &&& !cp.fill
                    &&& forall|c2: ClientId, o2: OwnerId|
                        #![trigger owners[(c2, o2)]]
                        owners.dom().contains((c2, o2)) && owners[(c2, o2)].slot == cp.write
                            ==> c2 == task.0.0 && o2 == owner
                }
                _ => true,
            }
        }
}

/// P2/P8 fill-copy cache target invariant: every `Load` fill copy targets a device-cached block,
/// every `Store` fill copy targets a host-cached block in a worker-run task (no deadline),
/// `Replicate` copies may fill, and no other copy target may set `fill`.
pub(crate) open spec fn fill_copies_cache_wf(
    copies: Seq<Vec<Copy>>,
    cache: Seq<Entry>,
) -> bool {
    forall|ti: int, ci: int|
        0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len() ==> {
            let cp = (#[trigger] copies[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies[ti]@.len()
                            ==> (#[trigger] copies[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        }
}

/// Every `Held::Private(bid)` in every owner's block tables has non-empty validity.
pub(crate) open spec fn owners_priv_valid_wf(
    owners: Seq<Owner>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|oi: int, cls: int, j: int|
        0 <= oi < owners.len()
            && 0 <= cls < (#[trigger] owners[oi]).tables@.len()
            && 0 <= j < (#[trigger] owners[oi].tables@[cls])@.len()
        ==> match (#[trigger] owners[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        }
}

/// [`owners_priv_valid_wf`] carries over when one owner's table at `class` is replaced by a sorted
/// table that maps `pos` to `held` (a valid private block, or a shared one) and agrees with the
/// previous table at every other position; all other owners and tables are unchanged.
pub(crate) proof fn lemma_owners_priv_valid_wf_table(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
    oidx: int,
    class: int,
    pos: u32,
    held: Held,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        table_sorted(post[oidx].tables@[class]@),
        table_lookup_spec(post[oidx].tables@[class]@, pos) == Some(held),
        forall|p: u32| p != pos ==> table_lookup_spec(post[oidx].tables@[class]@, p)
            == table_lookup_spec(pre[oidx].tables@[class]@, p),
        match held {
            Held::Private(b) => (b as int) < blocks.len()
                && blocks[b as int].is_some()
                && blocks[b as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        },
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        if oi == oidx && cls == class {
            let tbl_s = post[oidx].tables@[class]@;
            let pre_s = pre[oidx].tables@[class]@;
            let pair = tbl_s[j];
            // Sortedness makes `j` the unique index holding `pair.0`, so the lookup returns `pair.1`.
            assert(table_lookup_spec(tbl_s, pair.0) == Some(pair.1)) by {
                let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == pair.0;
                if idx_j < j {
                    assert(tbl_s[idx_j].0 < tbl_s[j].0);
                } else if j < idx_j {
                    assert(tbl_s[j].0 < tbl_s[idx_j].0);
                }
            };
            if pair.0 != pos {
                assert(table_lookup_spec(pre_s, pair.0) == Some(pair.1));
                let pj = choose|m: int| 0 <= m < pre_s.len() && pre_s[m].0 == pair.0;
                assert(pre_s[pj].1 == pair.1);
                assert(pre[oidx].tables@[class]@[pj] == pre_s[pj]);
            }
        } else if oi == oidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else {
            assert(post[oi] == pre[oi]);
        }
    };
}

/// [`owners_priv_valid_wf`] carries over when one owner's table at `class` is replaced by a sorted
/// table that has no entry at `pos` and agrees with the previous table at every other position;
/// all other owners and tables are unchanged.
pub(crate) proof fn lemma_owners_priv_valid_wf_remove(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
    oidx: int,
    class: int,
    pos: u32,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        table_sorted(post[oidx].tables@[class]@),
        table_lookup_spec(post[oidx].tables@[class]@, pos).is_none(),
        forall|p: u32| p != pos ==> table_lookup_spec(post[oidx].tables@[class]@, p)
            == table_lookup_spec(pre[oidx].tables@[class]@, p),
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        if oi == oidx && cls == class {
            let tbl_s = post[oidx].tables@[class]@;
            let pre_s = pre[oidx].tables@[class]@;
            let pair = tbl_s[j];
            // Sortedness makes `j` the unique index holding `pair.0`, so the lookup returns `pair.1`.
            assert(table_lookup_spec(tbl_s, pair.0) == Some(pair.1)) by {
                let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == pair.0;
                if idx_j < j {
                    assert(tbl_s[idx_j].0 < tbl_s[j].0);
                } else if j < idx_j {
                    assert(tbl_s[j].0 < tbl_s[idx_j].0);
                }
            };
            assert(pair.0 != pos);
            assert(table_lookup_spec(pre_s, pair.0) == Some(pair.1));
            let pj = choose|m: int| 0 <= m < pre_s.len() && pre_s[m].0 == pair.0;
            assert(pre_s[pj].1 == pair.1);
            assert(pre[oidx].tables@[class]@[pj] == pre_s[pj]);
        } else if oi == oidx {
            assert(post[oi].tables@[cls] == pre[oi].tables@[cls]);
            assert(post[oi].tables@[cls]@[j] == pre[oi].tables@[cls]@[j]);
        } else {
            assert(post[oi] == pre[oi]);
        }
    };
}

/// Per-block owner sums after `owner_table_insert` puts `held` into owner `oidx`'s table `class`
/// and displaces `prev`: each sum gains `held`'s contribution and loses `prev`'s, and slot
/// references are unchanged.
proof fn lemma_owner_table_insert_sums(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    oidx: int,
    class: int,
    held: Held,
    prev: Option<Held>,
)
    requires
        0 <= oidx < pre.len(),
        0 <= class < pre[oidx].tables@.len(),
        post =~= pre.update(oidx, post[oidx]),
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        post[oidx].slot == pre[oidx].slot,
        forall|bid: BlockId|
            owner_table_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(h) if h.block_id_spec() == bid => 1nat, _ => 0nat }
                == owner_table_refs(pre[oidx].tables@[class]@, bid)
                    + (if held.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(Held::Private(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_priv_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post[oidx].tables@[class]@, bid)
                + match prev { Some(Held::Shared(b)) if b == bid => 1nat, _ => 0nat }
                == owner_table_shared_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
    ensures
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_refs(b))
                + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_refs(b)) + (if held.block_id_spec() == b { 1nat } else { 0nat }),
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b)),
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_priv_refs(b))
                + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_priv_refs(b))
                    + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat },
        forall|b: BlockId|
            #[trigger] seq_sum(post, f_owner_shared_refs(b))
                + match prev { Some(Held::Shared(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre, f_owner_shared_refs(b))
                    + match held { Held::Shared(hb) if hb == b => 1nat, _ => 0nat },
{
    let pre_o = pre[oidx];
    let post_o = post[oidx];
    let tbl = post_o.tables@[class];
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_refs(b))
            + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_refs(b)) + (if held.block_id_spec() == b { 1nat } else { 0nat })
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b))
    by {
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_slot_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_priv_refs(b))
            + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_priv_refs(b))
                + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat }
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_priv_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_priv_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_shared_refs(b))
            + match prev { Some(Held::Shared(pb)) if pb == b => 1nat, _ => 0nat }
            == seq_sum(pre, f_owner_shared_refs(b))
                + match held { Held::Shared(hb) if hb == b => 1nat, _ => 0nat }
    by {
        lemma_seq_sum_update(pre_o.tables@, class, tbl, f_owner_table_shared_refs(b));
        lemma_seq_sum_update(pre, oidx, post_o, f_owner_shared_refs(b));
    };
}

/// Replacing one owner table entry keeps every pending commit's private placement intact: after
/// `owner_table_insert` puts `held` at `(owner oidx, class, pos)` and displaces `prev`, every
/// deferred commit still names a private placement that exists ([`deferred_commits_wf`]), and
/// every placement a pending commit relies on survives ([`keeps_pending_commits`]).
///
/// A commit-tracked block has no free private token, so `held` never names it; the only placement
/// that changes is `pos`, and a commit-tracked block displaced from there has no private
/// reference left, which makes [`owner_priv_at_ok`] hold vacuously.
proof fn lemma_owner_table_insert_commits(
    pre: BufferPool,
    post: BufferPool,
    oidx: int,
    class: u8,
    pos: u32,
    held: Held,
    prev: Option<Held>,
)
    requires
        pre.inv(),
        0 <= oidx < pre.owners.keys_spec().len(),
        (class as int) < pre.owners.vals_spec()[oidx].tables@.len(),
        match held {
            Held::Private(b) => held_at(pre.ghost_priv@, b) >= 1,
            Held::Shared(_) => true,
        },
        post.owners.vals_spec() =~= pre.owners.vals_spec().update(oidx, post.owners.vals_spec()[oidx]),
        post.owners.map_view() =~= pre.owners.map_view().insert(
            pre.owners.keys_spec()[oidx],
            post.owners.vals_spec()[oidx],
        ),
        pre.owners.map_view()[pre.owners.keys_spec()[oidx]] == pre.owners.vals_spec()[oidx],
        post.owners.vals_spec()[oidx].tables@ =~= pre.owners.vals_spec()[oidx].tables@.update(
            class as int,
            post.owners.vals_spec()[oidx].tables@[class as int],
        ),
        prev == table_lookup_spec(pre.owners.vals_spec()[oidx].tables@[class as int]@, pos),
        forall|p: u32| p != pos ==> table_lookup_spec(post.owners.vals_spec()[oidx].tables@[class as int]@, p)
            == table_lookup_spec(pre.owners.vals_spec()[oidx].tables@[class as int]@, p),
        forall|b: BlockId|
            #[trigger] seq_sum(post.owners.vals_spec(), f_owner_priv_refs(b))
                + match prev { Some(Held::Private(pb)) if pb == b => 1nat, _ => 0nat }
                == seq_sum(pre.owners.vals_spec(), f_owner_priv_refs(b))
                    + match held { Held::Private(hb) if hb == b => 1nat, _ => 0nat },
        post.groups == pre.groups,
        post.cache == pre.cache,
        post.holds == pre.holds,
        post.copies == pre.copies,
        post.blocks@ == pre.blocks@,
        post.ghost_commit@ == pre.ghost_commit@,
    ensures
        deferred_commits_wf(post.groups.vals_spec(), post.owners.vals_spec(), post.owners.map_view(), post.blocks@),
        keeps_pending_commits(pre, post),
{
    let pre_owners = pre.owners.vals_spec();
    let pre_owners_map = pre.owners.map_view();
    let okey = pre.owners.keys_spec()[oidx];
    let pre_tbl = pre_owners[oidx].tables@[class as int]@;

    // A placement of a commit-tracked block `b2` still exists in `post` whenever it existed in
    // `pre` and `post` still holds a private reference to `b2`.
    assert forall|c: ClientId, o: OwnerId, cls: u8, a: u32, b2: BlockId|
        #![trigger owner_priv_at_ok(post.owners.vals_spec(), post.owners.map_view(), c, o, cls, a, b2)]
        held_at(pre.ghost_commit@, b2) >= 1
            && owner_priv_at_ok(pre_owners, pre_owners_map, c, o, cls, a, b2)
    implies owner_priv_at_ok(post.owners.vals_spec(), post.owners.map_view(), c, o, cls, a, b2) by {
        if seq_sum(post.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
            // `b2` is commit-tracked, so it has no free private token: `held` cannot name it.
            assert(block_roles_ok_fields(
                pre.cache.vals_spec(),
                pre_owners,
                pre.groups.vals_spec(),
                pre.holds.vals_spec(),
                pre.copies.vals_spec(),
                pre.imported_sources.vals_spec(),
                pre.ghost_held@,
                pre.ghost_priv@,
                pre.ghost_commit@,
                b2,
            ));
            assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) > 0);
            if (c, o) == okey && cls == class && a == pos {
                assert(table_lookup_spec(pre_tbl, pos) == Some(Held::Private(b2)));
                assert(prev == Some(Held::Private(b2)));
                assert(seq_sum(post.owners.vals_spec(), f_owner_priv_refs(b2)) == 0);
            }
        }
    };

    assert forall|gi: int, di: int|
        0 <= gi < post.groups.vals_spec().len()
            && 0 <= di < (#[trigger] post.groups.vals_spec()[gi]).deferred@.len()
    implies deferred_item_wf(
        post.owners.vals_spec(),
        post.owners.map_view(),
        post.blocks@,
        (#[trigger] post.groups.vals_spec()[gi].deferred@[di]).1,
    ) by {
        let d = post.groups.vals_spec()[gi].deferred@[di].1;
        assert(deferred_item_wf(pre_owners, pre_owners_map, pre.blocks@, d));
        match d {
            Deferred::Commit { queue, owner: oid, class: c2, at: at2, block: b2, .. } => {
                if seq_sum(post.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                    // A deferred commit of `b2` is itself a commit reference to `b2`.
                    assert(block_roles_ok_fields(
                        pre.cache.vals_spec(),
                        pre_owners,
                        pre.groups.vals_spec(),
                        pre.holds.vals_spec(),
                        pre.copies.vals_spec(),
                        pre.imported_sources.vals_spec(),
                        pre.ghost_held@,
                        pre.ghost_priv@,
                        pre.ghost_commit@,
                        b2,
                    ));
                    lemma_seq_sum_at(pre.groups.vals_spec()[gi].deferred@, di, f_deferred_pair_commit_refs(b2));
                    lemma_seq_sum_at(pre.groups.vals_spec(), gi, f_group_commit_refs(b2));
                    assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) > 0);
                    if (queue.0, oid) == okey && c2 == class && at2 == pos {
                        assert(table_lookup_spec(pre_tbl, pos) == Some(Held::Private(b2)));
                        assert(prev == Some(Held::Private(b2)));
                        assert(seq_sum(post.owners.vals_spec(), f_owner_priv_refs(b2)) == 0);
                    }
                }
            }
            _ => {}
        }
    };
}

/// [`sessions_meta_wf`] carries over when the owner at `key` is replaced by one in the same group.
pub(crate) proof fn lemma_sessions_meta_wf_same_group(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    groups: Map<(ClientId, GroupId), Group>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    imports: Set<(QueueId, RequestId)>,
    closing: Option<ClientId>,
    key: (ClientId, OwnerId),
    owner: Owner,
)
    requires
        sessions_meta_wf(sessions, trial, groups, pre, copies, imports, closing),
        pre.dom().contains(key),
        post =~= pre.insert(key, owner),
        owner.group == pre[key].group,
    ensures
        sessions_meta_wf(sessions, trial, groups, post, copies, imports, closing),
{
    assert forall|k: (ClientId, OwnerId)| #[trigger] post.dom().contains(k)
    implies {
        &&& sessions.dom().contains(k.0)
        &&& (closing != Some(k.0) ==> groups.dom().contains((k.0, post[k].group)))
    } by {
        assert(pre.dom().contains(k));
    };
}

/// [`slot_copies_wf`] carries over when the owner at `key` is replaced by one with the same slot.
pub(crate) proof fn lemma_slot_copies_wf_same_slot(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    key: (ClientId, OwnerId),
    owner: Owner,
)
    requires
        slot_copies_wf(copies, pre),
        pre.dom().contains(key),
        post =~= pre.insert(key, owner),
        owner.slot == pre[key].slot,
    ensures
        slot_copies_wf(copies, post),
{
    assert forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task) && 0 <= ci < (#[trigger] copies[task])@.len()
    implies {
        let cp = (#[trigger] copies[task]@[ci]);
        match cp.to {
            Target::Slot { owner: ow } => {
                &&& !cp.fill
                &&& forall|c2: ClientId, o2: OwnerId|
                    #![trigger post[(c2, o2)]]
                    post.dom().contains((c2, o2)) && post[(c2, o2)].slot == cp.write
                        ==> c2 == task.0.0 && o2 == ow
            }
            _ => true,
        }
    } by {
        let cp = copies[task]@[ci];
        match cp.to {
            Target::Slot { owner: ow } => {
                assert forall|c2: ClientId, o2: OwnerId|
                    #![trigger post[(c2, o2)]]
                    post.dom().contains((c2, o2)) && post[(c2, o2)].slot == cp.write
                implies c2 == task.0.0 && o2 == ow by {
                    assert(pre[(c2, o2)].slot == cp.write);
                };
            }
            _ => {}
        }
    };
}

/// [`owners_priv_valid_wf`] carries over to any owner sequence whose every owner is one of
/// `pre`'s (a removal or a swap-removal of an owner).
pub(crate) proof fn lemma_owners_priv_valid_wf_sub(
    pre: Seq<Owner>,
    post: Seq<Owner>,
    blocks: Seq<Option<Block>>,
)
    requires
        owners_priv_valid_wf(pre, blocks),
        forall|i: int| 0 <= i < post.len() ==> exists|k: int| 0 <= k < pre.len() && #[trigger] post[i] == pre[k],
    ensures
        owners_priv_valid_wf(post, blocks),
{
    assert forall|oi: int, cls: int, j: int|
        0 <= oi < post.len()
            && 0 <= cls < (#[trigger] post[oi]).tables@.len()
            && 0 <= j < (#[trigger] post[oi].tables@[cls])@.len()
    implies match (#[trigger] post[oi].tables@[cls]@[j]).1 {
        Held::Private(bid) => (bid as int) < blocks.len()
            && blocks[bid as int].is_some()
            && blocks[bid as int].unwrap().valid.nonempty_spec(),
        Held::Shared(_) => true,
    } by {
        let k = choose|k: int| 0 <= k < pre.len() && post[oi] == pre[k];
        assert(pre[k].tables@[cls]@[j] == post[oi].tables@[cls]@[j]);
    };
}

/// Every `Clone`/`Load` copy carries a non-empty destination memory bitmask, every non-fill `Load`
/// copy target has backing storage, and every `Import` copy target has non-empty validity.
pub(crate) open spec fn copies_valid_mem_wf(
    copies: Seq<Vec<Copy>>,
    blocks: Seq<Option<Block>>,
) -> bool {
    forall|ti: int, ci: int|
        0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len() ==> {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < blocks.len()
                        && blocks[cp.write as int].is_some()
                        && blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < blocks.len()
                    &&& blocks[cp.write as int].is_some()
                    &&& blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        }
}

/// Session, trial, group, owner, and worker-copy structural coherence invariant.
pub(crate) open spec fn sessions_meta_wf(
    sessions: Map<ClientId, u64>,
    trial: Map<u64, bool>,
    groups: Map<(ClientId, GroupId), Group>,
    owners: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    imports: Set<(QueueId, RequestId)>,
    ghost_closing: Option<ClientId>,
) -> bool {
    &&& forall|c: ClientId| #[trigger] sessions.dom().contains(c)
        ==> trial.dom().contains(sessions[c])
    &&& forall|k: (ClientId, GroupId)| #[trigger] groups.dom().contains(k)
        ==> sessions.dom().contains(k.0)
    &&& forall|k: (ClientId, OwnerId)| #[trigger] owners.dom().contains(k)
        ==> {
            &&& sessions.dom().contains(k.0)
            &&& (ghost_closing != Some(k.0) ==> groups.dom().contains((k.0, owners[k].group)))
        }
    &&& forall|task: (QueueId, RequestId), ci: int|
        copies.dom().contains(task)
            && 0 <= ci < (#[trigger] copies[task])@.len()
            && is_worker_copy((#[trigger] copies[task]@[ci]))
        ==> {
            &&& sessions.dom().contains(task.0.0)
            &&& !imports.contains(task)
            &&& forall|k: int| 0 <= k < copies[task]@.len()
                ==> (#[trigger] copies[task]@[k]).deadline.is_none()
        }
}

/// Whether owner `o` pins block `bid`: one of its tables holds `bid` shared.
pub(crate) open spec fn owner_pins(
    owners: Map<(ClientId, OwnerId), Owner>,
    o: (ClientId, OwnerId),
    bid: BlockId,
) -> bool {
    owners.dom().contains(o) && owner_shared_refs(owners[o], bid) > 0
}

/// Whether every owner that pins the block of device copy `copy` (its block and the epoch on
/// trial that made it, if any) belongs to a session that sees the copy.
pub(crate) open spec fn device_pins_visible(
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    copy: (BlockId, Option<u64>),
) -> bool {
    forall|o: (ClientId, OwnerId)|
        #[trigger] owner_pins(owners, o, copy.0) ==> spec_visible_client(sessions, copy.1, o.0)
}

/// Whether `client`'s session sees every device copy of block `bid` in `cache`.
pub(crate) open spec fn block_seen_spec(
    cache: Seq<Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
) -> bool {
    forall|ci: int, d: int|
        0 <= ci < cache.len() && 0 <= d < cache[ci].device@.len()
            && (#[trigger] cache[ci].device@[d]).0 == bid
            ==> spec_visible_client(sessions, cache[ci].device@[d].1, client)
}

/// Per-entry predicate for [`imported_sources_wf`]: `bid` is live with non-empty validity and
/// backing storage, `key.client` is an open session, and every owner pinning `bid` belongs to
/// `key.client`.
pub(crate) open spec fn imported_entry_wf(
    key: ImportSourceKey,
    bid: BlockId,
    blocks: Seq<Option<Block>>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
) -> bool {
    &&& (bid as int) < blocks.len()
    &&& blocks[bid as int].is_some()
    &&& blocks[bid as int].unwrap().valid.nonempty_spec()
    &&& blocks[bid as int].unwrap().has_storage_spec()
    &&& sessions.dom().contains(key.client)
    &&& forall|o: (ClientId, OwnerId)|
        #[trigger] owner_pins(owners, o, bid) ==> o.0 == key.client
}

/// Session-scoped cross-layout import deduplication invariant (`SessionScopedImportDedup`):
/// every entry `(key, bid)` in `imported_sources` points to a live block with non-empty validity
/// and backing storage, belongs to an open destination session (`LeakedImportDedupOnClose`
/// prevented), and is shared-mounted only by owners of `key.client` (`CrossSessionDedupLeak`
/// prevented).
#[verifier::opaque]
pub(crate) open spec fn imported_sources_wf(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
) -> bool {
    &&& imported_keys.len() == imported_vals.len()
    &&& forall|i: int| 0 <= i < imported_keys.len() ==>
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], blocks, owners, sessions)
}

/// Bijection invariant linking [`BufferPool::imported_sources`] (`ImportSourceKey -> BlockId`)
/// and its O(1) reverse index [`BufferPool::imported_by_block`] (`BlockId -> ImportSourceKey`).
#[verifier::opaque]
pub(crate) open spec fn imported_by_block_wf(
    fwd: Map<ImportSourceKey, BlockId>,
    rev: DenseMap<BlockId, ImportSourceKey>,
) -> bool {
    &&& rev.wf()
    &&& forall|k: ImportSourceKey|
        #[trigger] fwd.dom().contains(k) ==> (
            rev.map_view().dom().contains(fwd[k]) && rev.map_view()[fwd[k]] == k
        )
    &&& forall|b: BlockId|
        #[trigger] rev.map_view().dom().contains(b) ==> (
            fwd.dom().contains(rev.map_view()[b]) && fwd[rev.map_view()[b]] == b
        )
}

/// Opaque well-formedness predicate for the internal bounded-step maintenance queue so unrelated
/// `BufferPool` proofs pay zero SMT overhead for [`FifoQueue::wf`].
#[verifier::opaque]
pub(crate) open spec fn pending_maintenance_wf(q: FifoQueue<maintenance::Maintenance>) -> bool {
    q.wf()
}

/// Opaque well-formedness predicate for [`BufferPool::dirty_ledgers`] so unrelated `BufferPool`
/// proofs pay zero SMT overhead for its map well-formedness (`S9-006`).
#[verifier::opaque]
pub(crate) open spec fn dirty_ledgers_wf(m: DenseMap<LedgerId, ()>) -> bool {
    m.wf()
}

/// Whether some open group in `groups` pairs mutable region `rw` with immutable partner `ro`.
pub(crate) open spec fn group_pairs_immutable(groups: Seq<Group>, rw: u8, ro: u8) -> bool {
    exists|g: int, c: int|
        0 <= g < groups.len()
        && 0 <= c < (#[trigger] groups[g]).regions@.len()
        && (#[trigger] groups[g].regions@[c])@.len() == 2
        && groups[g].regions@[c]@[0] == rw
        && groups[g].regions@[c]@[1] == ro
        && ro != rw
}

/// Opaque invariant binding each region's O(1) cached `immutable_partner` to the open groups'
/// `[rw, ro]` dual-arena declarations (`S9-005`).
#[verifier::opaque]
pub(crate) open spec fn immutable_partners_wf(regions: Seq<Region>, groups: Seq<Group>) -> bool {
    forall|r: int| 0 <= r < regions.len() ==> match (#[trigger] regions[r]).immutable_partner {
        Some(ro) => group_pairs_immutable(groups, r as u8, ro),
        None => forall|ro: u8| !(#[trigger] group_pairs_immutable(groups, r as u8, ro)),
    }
}

/// Frame lemma: [`immutable_partners_wf`] is preserved when every region keeps its
/// `immutable_partner` and every group keeps its `regions` layout.
pub(crate) proof fn lemma_immutable_partners_wf_frame(
    pre_r: Seq<Region>,
    post_r: Seq<Region>,
    pre_g: Seq<Group>,
    post_g: Seq<Group>,
)
    requires
        immutable_partners_wf(pre_r, pre_g),
        post_r.len() == pre_r.len(),
        forall|i: int| 0 <= i < pre_r.len() ==> (#[trigger] post_r[i]).immutable_partner == pre_r[i].immutable_partner,
        post_g.len() == pre_g.len(),
        forall|i: int| 0 <= i < pre_g.len() ==> (#[trigger] post_g[i]).regions@ == pre_g[i].regions@,
    ensures
        immutable_partners_wf(post_r, post_g),
{
    reveal(immutable_partners_wf);
    assert forall|r: int| 0 <= r < post_r.len() implies match (#[trigger] post_r[r]).immutable_partner {
        Some(ro) => group_pairs_immutable(post_g, r as u8, ro),
        None => forall|ro: u8| !(#[trigger] group_pairs_immutable(post_g, r as u8, ro)),
    } by {
        assert(post_r[r].immutable_partner == pre_r[r].immutable_partner);
        match pre_r[r].immutable_partner {
            Some(ro) => {
                let (g, c) = choose|g: int, c: int|
                    0 <= g < pre_g.len()
                    && 0 <= c < pre_g[g].regions@.len()
                    && pre_g[g].regions@[c]@.len() == 2
                    && pre_g[g].regions@[c]@[0] == r as u8
                    && pre_g[g].regions@[c]@[1] == ro
                    && ro != r as u8;
                assert(post_g[g].regions@ == pre_g[g].regions@);
                assert(post_g[g].regions@[c]@ == pre_g[g].regions@[c]@);
            }
            None => {
                assert forall|ro: u8| !(#[trigger] group_pairs_immutable(post_g, r as u8, ro)) by {
                    if group_pairs_immutable(post_g, r as u8, ro) {
                        let (g, c) = choose|g: int, c: int|
                            0 <= g < post_g.len()
                            && 0 <= c < post_g[g].regions@.len()
                            && post_g[g].regions@[c]@.len() == 2
                            && post_g[g].regions@[c]@[0] == r as u8
                            && post_g[g].regions@[c]@[1] == ro
                            && ro != r as u8;
                        assert(pre_g[g].regions@ == post_g[g].regions@);
                        assert(pre_g[g].regions@[c]@ == post_g[g].regions@[c]@);
                        assert(group_pairs_immutable(pre_g, r as u8, ro));
                    }
                };
            }
        }
    };
}

/// Updating only `Region::immutable_partner` preserves block well-formedness, region coverage,
/// and memory index bounds.
pub(crate) proof fn lemma_regions_partner_only_preserves(
    pre: Seq<Region>,
    post: Seq<Region>,
    blocks: Seq<Option<Block>>,
    groups: Seq<Group>,
)
    requires
        post.len() == pre.len(),
        forall|i: int| 0 <= i < pre.len() ==> {
            let a = pre[i];
            let b = #[trigger] post[i];
            &&& b.free_set() == a.free_set()
            &&& b.outside_set() == a.outside_set()
            &&& b.span_spec() == a.span_spec()
            &&& b.memory_spec() == a.memory_spec()
        },
    ensures
        (forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(pre),
        }) ==> (forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(post),
        }),
        regions_covered(pre, blocks) ==> regions_covered(post, blocks),
        memories_indices_wf(groups, pre) ==> memories_indices_wf(groups, post),
{
    if forall|bid: int| 0 <= bid < blocks.len() ==> match #[trigger] blocks[bid] {
        None => true,
        Some(b) => b.wf(pre),
    } {
        assert forall|bid: int| 0 <= bid < blocks.len() implies match #[trigger] blocks[bid] {
            None => true,
            Some(b) => b.wf(post),
        } by {
            if let Some(b) = blocks[bid] {
                assert forall|k: int| 0 <= k < b.runs@.len() implies {
                    let run = #[trigger] b.runs@[k];
                    &&& (run.region as int) < post.len()
                    &&& run.wf(
                        run.region,
                        post[run.region as int].span_spec().0,
                        post[run.region as int].span_spec().1,
                    )
                    &&& post[run.region as int].free_set().disjoint(run.unit_set())
                    &&& post[run.region as int].outside_set().disjoint(run.unit_set())
                } by {
                    let run = b.runs@[k];
                    assert(post[run.region as int].span_spec() == pre[run.region as int].span_spec());
                    assert(post[run.region as int].free_set() == pre[run.region as int].free_set());
                    assert(post[run.region as int].outside_set() == pre[run.region as int].outside_set());
                };
            }
        };
    }
    if regions_covered(pre, blocks) {
        assert forall|r: int, u: int|
            0 <= r < post.len()
                && (#[trigger] post[r].member_set().contains(u))
                && !post[r].free_set().contains(u)
            implies (
                runs_hold_unit(Seq::empty(), r as u8, u)
                || exists|bid: int|
                    0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u)
            )
        by {
            assert(post[r].span_set() =~= pre[r].span_set());
            assert(post[r].member_set() =~= pre[r].member_set());
            assert(pre[r].member_set().contains(u));
            assert(!pre[r].free_set().contains(u));
        };
    }
    if memories_indices_wf(groups, pre) {
        assert forall|r: int| 0 <= r < post.len() implies match (#[trigger] post[r]).memory_spec() {
            Some(m) => m < 64,
            None => true,
        } by {
            assert(post[r].memory_spec() == pre[r].memory_spec());
        };
    }
}

/// Recomputes every region's cached O(1) `immutable_partner` from the open groups (`S9-005`).
pub(crate) fn sync_immutable_partners(
    regions: &mut Vec<Region>,
    groups: &DenseMap<(ClientId, GroupId), Group>,
)
    requires
        old(regions)@.len() <= 255,
        forall|i: int| 0 <= i < old(regions)@.len() ==> (#[trigger] old(regions)@[i]).wf(i as u8),
        groups.wf(),
    ensures
        final(regions)@.len() == old(regions)@.len(),
        forall|i: int| 0 <= i < final(regions)@.len() ==> {
            let pre = old(regions)@[i];
            let post = #[trigger] final(regions)@[i];
            &&& post.wf(i as u8)
            &&& post.state() == pre.state()
            &&& post.free_set() == pre.free_set()
            &&& post.outside_set() == pre.outside_set()
            &&& post.span_spec() == pre.span_spec()
            &&& post.units_spec() == pre.units_spec()
            &&& post.free_units_spec() == pre.free_units_spec()
            &&& post.memory_spec() == pre.memory_spec()
            &&& post.closed_spec() == pre.closed_spec()
        },
        immutable_partners_wf(final(regions)@, groups.vals_spec()),
{
    let mut r: usize = 0;
    while r < regions.len()
        invariant
            regions@.len() == old(regions)@.len(),
            regions@.len() <= 255,
            0 <= r <= regions@.len(),
            forall|i: int| 0 <= i < regions@.len() ==> {
                let pre = old(regions)@[i];
                let cur = #[trigger] regions@[i];
                &&& cur.wf(i as u8)
                &&& cur.state() == pre.state()
                &&& cur.free_set() == pre.free_set()
                &&& cur.outside_set() == pre.outside_set()
                &&& cur.span_spec() == pre.span_spec()
                &&& cur.units_spec() == pre.units_spec()
                &&& cur.free_units_spec() == pre.free_units_spec()
                &&& cur.memory_spec() == pre.memory_spec()
                &&& cur.closed_spec() == pre.closed_spec()
            },
            forall|i: int| 0 <= i < r ==> (#[trigger] regions@[i]).immutable_partner is None,
        decreases regions@.len() - r,
    {
        regions[r].set_immutable_partner(None);
        r = r + 1;
    }

    let g_len = groups.len();
    proof {
        groups.lemma_wf_lens();
    }
    let mut g: usize = 0;
    while g < g_len
        invariant
            regions@.len() == old(regions)@.len(),
            regions@.len() <= 255,
            groups.wf(),
            g_len == groups.keys_spec().len(),
            g_len == groups.vals_spec().len(),
            0 <= g <= g_len,
            forall|i: int| 0 <= i < regions@.len() ==> {
                let pre = old(regions)@[i];
                let cur = #[trigger] regions@[i];
                &&& cur.wf(i as u8)
                &&& cur.state() == pre.state()
                &&& cur.free_set() == pre.free_set()
                &&& cur.outside_set() == pre.outside_set()
                &&& cur.span_spec() == pre.span_spec()
                &&& cur.units_spec() == pre.units_spec()
                &&& cur.free_units_spec() == pre.free_units_spec()
                &&& cur.memory_spec() == pre.memory_spec()
                &&& cur.closed_spec() == pre.closed_spec()
            },
            forall|ri: int| 0 <= ri < regions@.len() ==> match (#[trigger] regions@[ri]).immutable_partner {
                Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
                None => forall|gp: int, cp: int|
                    0 <= gp < g
                    && 0 <= cp < (#[trigger] groups.vals_spec()[gp]).regions@.len()
                    ==> !(
                        (#[trigger] groups.vals_spec()[gp].regions@[cp])@.len() == 2
                        && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                        && groups.vals_spec()[gp].regions@[cp]@[1] != ri as u8
                    ),
            },
        decreases groups.vals_spec().len() - g,
    {
        let group = groups.val_at(g);
        let mut c: usize = 0;
        while c < group.regions.len()
            invariant
                regions@.len() == old(regions)@.len(),
                regions@.len() <= 255,
                groups.wf(),
                0 <= g < groups.vals_spec().len(),
                group == groups.vals_spec()[g as int],
                0 <= c <= group.regions@.len(),
                forall|i: int| 0 <= i < regions@.len() ==> {
                    let pre = old(regions)@[i];
                    let cur = #[trigger] regions@[i];
                    &&& cur.wf(i as u8)
                    &&& cur.state() == pre.state()
                    &&& cur.free_set() == pre.free_set()
                    &&& cur.outside_set() == pre.outside_set()
                    &&& cur.span_spec() == pre.span_spec()
                    &&& cur.units_spec() == pre.units_spec()
                    &&& cur.free_units_spec() == pre.free_units_spec()
                    &&& cur.memory_spec() == pre.memory_spec()
                    &&& cur.closed_spec() == pre.closed_spec()
                },
                forall|ri: int| 0 <= ri < regions@.len() ==> match (#[trigger] regions@[ri]).immutable_partner {
                    Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
                    None => (
                        forall|gp: int, cp: int|
                            0 <= gp < g
                            && 0 <= cp < (#[trigger] groups.vals_spec()[gp]).regions@.len()
                            ==> !(
                                (#[trigger] groups.vals_spec()[gp].regions@[cp])@.len() == 2
                                && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                                && groups.vals_spec()[gp].regions@[cp]@[1] != ri as u8
                            )
                    ) && (
                        forall|cp: int|
                            0 <= cp < c
                            ==> !(
                                (#[trigger] groups.vals_spec()[g as int].regions@[cp])@.len() == 2
                                && groups.vals_spec()[g as int].regions@[cp]@[0] == ri as u8
                                && groups.vals_spec()[g as int].regions@[cp]@[1] != ri as u8
                            )
                    ),
                },
            decreases group.regions@.len() - c,
        {
            let regs = &group.regions[c];
            if regs.len() == 2 && regs[0] != regs[1] && (regs[0] as usize) < regions.len() {
                let rw = regs[0] as usize;
                let ro = regs[1];
                if regions[rw].immutable_partner.is_none() {
                    regions[rw].set_immutable_partner(Some(ro));
                    proof {
                        assert(groups.vals_spec()[g as int].regions@[c as int]@.len() == 2);
                        assert(groups.vals_spec()[g as int].regions@[c as int]@[0] == rw as u8);
                        assert(groups.vals_spec()[g as int].regions@[c as int]@[1] == ro);
                        assert(group_pairs_immutable(groups.vals_spec(), rw as u8, ro));
                    }
                }
            }
            c = c + 1;
        }
        g = g + 1;
    }
    proof {
        reveal(immutable_partners_wf);
        assert forall|ri: int| 0 <= ri < regions@.len() implies match (#[trigger] regions@[ri]).immutable_partner {
            Some(ro) => group_pairs_immutable(groups.vals_spec(), ri as u8, ro),
            None => forall|ro: u8| !(#[trigger] group_pairs_immutable(groups.vals_spec(), ri as u8, ro)),
        } by {
            if regions@[ri].immutable_partner is None {
                assert forall|ro: u8| !(#[trigger] group_pairs_immutable(groups.vals_spec(), ri as u8, ro)) by {
                    if group_pairs_immutable(groups.vals_spec(), ri as u8, ro) {
                        assert(g == g_len && g_len == groups.vals_spec().len());
                        let (gp, cp) = choose|gp: int, cp: int|
                            0 <= gp < groups.vals_spec().len()
                            && 0 <= cp < groups.vals_spec()[gp].regions@.len()
                            && groups.vals_spec()[gp].regions@[cp]@.len() == 2
                            && groups.vals_spec()[gp].regions@[cp]@[0] == ri as u8
                            && groups.vals_spec()[gp].regions@[cp]@[1] == ro
                            && ro != ri as u8;
                        assert(0 <= gp < g);
                    }
                };
            }
        };
    }
}

/// [`imported_sources_wf`] carries over an owner-map change when any newly added pin `(o, b)` is
/// either absent from `imported_sources` or belongs to the entry's own destination session.
pub(crate) proof fn lemma_imported_sources_owners(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    client: ClientId,
    added: spec_fn(BlockId) -> bool,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks, pre, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
            ==> owner_pins(pre, o, b) || (o.0 == client && added(b)),
        forall|i: int| 0 <= i < imported_keys.len() && i < imported_vals.len() && added(imported_vals[i])
            ==> (#[trigger] imported_keys[i]).client == client,
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks, post, sessions),
{
    reveal(imported_sources_wf);
    assert forall|i: int| 0 <= i < imported_keys.len() implies
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], blocks, post, sessions)
    by {
        let key = imported_keys[i];
        let bid = imported_vals[i];
        assert(imported_entry_wf(key, bid, blocks, pre, sessions));
        assert forall|o: (ClientId, OwnerId)|
            #[trigger] owner_pins(post, o, bid) implies o.0 == key.client
        by {
            if !owner_pins(pre, o, bid) {
                assert(o.0 == client && added(bid));
                assert(imported_keys[i].client == client);
            }
        };
    };
}

/// Isolated proof helper for `BufferPool::pin`: pinning cached device blocks never adds a pin to
/// any block indexed by `imported_sources` (`block_roles_ok_fields` forbids `cr > 0 && imp > 0`).
pub(crate) proof fn lemma_pin_imported_sources(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks_vec: Seq<Option<Block>>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    post_owners_map: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    cache_vals: Seq<Entry>,
    pre_owners_vals: Seq<Owner>,
    groups_vals: Seq<Group>,
    holds_vals: Seq<Vec<BlockId>>,
    copies_vals: Seq<Vec<Copy>>,
    pre_gh: spec_fn(BlockId) -> nat,
    gp: spec_fn(BlockId) -> nat,
    gc: spec_fn(BlockId) -> nat,
    pinned: Seq<BlockId>,
    client: ClientId,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks_vec, pre_owners_map, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners_map, o, b)
            ==> owner_pins(pre_owners_map, o, b) || (o.0 == client && pinned.contains(b)),
        forall|j: int| 0 <= j < pinned.len() ==>
            seq_sum(cache_vals, f_entry_device_refs(#[trigger] pinned[j])) == 1,
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache_vals,
            pre_owners_vals,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_vals,
            pre_gh,
            gp,
            gc,
            b,
        ),
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks_vec, post_owners_map, sessions),
{
    reveal(imported_sources_wf);
    let added = |b: BlockId| pinned.contains(b);
    assert forall|i: int| 0 <= i < imported_keys.len() && i < imported_vals.len() && added(imported_vals[i])
        implies (#[trigger] imported_keys[i]).client == client
    by {
        let b = imported_vals[i];
        let j = choose|j: int| 0 <= j < pinned.len() && pinned[j] == b;
        lemma_seq_sum_at(imported_vals, i, f_bid_count(b));
        assert(block_roles_ok_fields(
            cache_vals,
            pre_owners_vals,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_vals,
            pre_gh,
            gp,
            gc,
            b,
        ));
        assert(seq_sum(cache_vals, f_entry_device_refs(pinned[j])) == 1);
    };
    lemma_imported_sources_owners(
        imported_keys,
        imported_vals,
        blocks_vec,
        pre_owners_map,
        post_owners_map,
        sessions,
        client,
        added,
    );
}

/// Isolated proof helper for `BufferPool::owner_table_insert`: preserves both P5 pin visibility
/// (`pins_visible_wf`) and session-scoped import deduplication (`imported_sources_wf`) when
/// inserting `held` into `okey`'s table.
pub(crate) proof fn lemma_owner_table_insert_visibility(
    cache: &crate::collections::DenseMap<Key, Entry>,
    imported_sources: &crate::collections::DenseMap<ImportSourceKey, BlockId>,
    blocks: Seq<Option<Block>>,
    pre_owners: Seq<Owner>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    post_owners_map: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    groups_vals: Seq<Group>,
    holds_vals: Seq<Vec<BlockId>>,
    copies_vals: Seq<Vec<Copy>>,
    pre_gh: spec_fn(BlockId) -> nat,
    pre_gp: spec_fn(BlockId) -> nat,
    gc: spec_fn(BlockId) -> nat,
    okey: (ClientId, OwnerId),
    pre_owner: Owner,
    new_owner: Owner,
    class: int,
    held: Held,
)
    requires
        cache.wf(),
        imported_sources.wf(),
        pins_visible_wf(pre_owners_map, cache.map_view(), sessions),
        imported_sources_wf(
            imported_sources.keys_spec(),
            imported_sources.vals_spec(),
            blocks,
            pre_owners_map,
            sessions,
        ),
        post_owners_map =~= pre_owners_map.insert(okey, new_owner),
        pre_owners_map.dom().contains(okey),
        pre_owners_map[okey] == pre_owner,
        0 <= class < pre_owner.tables@.len(),
        class < new_owner.tables@.len(),
        new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
        forall|b: BlockId| #[trigger] owner_table_shared_refs(new_owner.tables@[class]@, b) > 0 ==>
            owner_table_shared_refs(pre_owner.tables@[class]@, b) > 0 || held == Held::Shared(b),
        match held {
            Held::Private(_) => true,
            Held::Shared(b) => (
                seq_sum(cache.vals_spec(), f_entry_device_refs(b)) == 1
                    && block_seen_map(cache.map_view(), sessions, b, okey.0)
            ) || (
                exists|k: ImportSourceKey|
                    imported_sources.dom_spec().contains(k)
                        && (#[trigger] imported_sources.map_view()[k]) == b
                        && k.client == okey.0
            ),
        },
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache.vals_spec(),
            pre_owners,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_sources.vals_spec(),
            pre_gh,
            pre_gp,
            gc,
            b,
        ),
    ensures
        pins_visible_wf(post_owners_map, cache.map_view(), sessions),
        imported_sources_wf(
            imported_sources.keys_spec(),
            imported_sources.vals_spec(),
            blocks,
            post_owners_map,
            sessions,
        ),
{
    cache.lemma_wf_lens();
    imported_sources.lemma_wf_lens();
    let added = |b: BlockId| held == Held::Shared(b);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners_map, o, b)
        implies owner_pins(pre_owners_map, o, b) || (o.0 == okey.0 && added(b))
    by {
        if o == okey {
            lemma_seq_sum_update(
                pre_owner.tables@,
                class,
                new_owner.tables@[class],
                f_owner_table_shared_refs(b),
            );
            if !owner_pins(pre_owners_map, o, b) {
                lemma_seq_sum_at(pre_owner.tables@, class, f_owner_table_shared_refs(b));
                assert(owner_table_shared_refs(pre_owner.tables@[class]@, b) == 0);
                assert(owner_table_shared_refs(new_owner.tables@[class]@, b) > 0);
                assert(held == Held::Shared(b));
            }
        } else {
            assert(post_owners_map[o] == pre_owners_map[o]);
        }
    };
    assert forall|k: Key, d: int|
        cache.map_view().dom().contains(k)
            && 0 <= d < cache.map_view()[k].device@.len()
            && added((#[trigger] cache.map_view()[k].device@[d]).0)
    implies spec_visible_client(sessions, cache.map_view()[k].device@[d].1, okey.0)
    by {
        let b = cache.map_view()[k].device@[d].0;
        let ci = choose|ci: int| 0 <= ci < cache.keys_spec().len() && cache.keys_spec()[ci] == k;
        cache.lemma_map_view_at(ci);
        lemma_seq_sum_at(cache.vals_spec()[ci].device@, d, f_device_refs(b));
        lemma_seq_sum_at(cache.vals_spec(), ci, f_entry_device_refs(b));
        if !block_seen_map(cache.map_view(), sessions, b, okey.0) {
            let ik = choose|ik: ImportSourceKey|
                imported_sources.dom_spec().contains(ik)
                    && (#[trigger] imported_sources.map_view()[ik]) == b
                    && ik.client == okey.0;
            let ii = choose|ii: int| 0 <= ii < imported_sources.keys_spec().len()
                && imported_sources.keys_spec()[ii] == ik;
            imported_sources.lemma_map_view_at(ii);
            lemma_seq_sum_at(imported_sources.vals_spec(), ii, f_bid_count(b));
            assert(block_roles_ok_fields(
                cache.vals_spec(),
                pre_owners,
                groups_vals,
                holds_vals,
                copies_vals,
                imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                gc,
                b,
            ));
        }
        assert(block_seen_map(cache.map_view(), sessions, b, okey.0));
    };
    lemma_pins_visible_owners(
        pre_owners_map,
        post_owners_map,
        cache.map_view(),
        sessions,
        okey.0,
        added,
    );
    assert forall|i: int|
        0 <= i < imported_sources.keys_spec().len()
            && i < imported_sources.vals_spec().len()
            && added(imported_sources.vals_spec()[i])
    implies (#[trigger] imported_sources.keys_spec()[i]).client == okey.0
    by {
        let b = imported_sources.vals_spec()[i];
        lemma_seq_sum_at(imported_sources.vals_spec(), i, f_bid_count(b));
        assert(block_roles_ok_fields(
            cache.vals_spec(),
            pre_owners,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_sources.vals_spec(),
            pre_gh,
            pre_gp,
            gc,
            b,
        ));
        let ik = choose|ik: ImportSourceKey|
            imported_sources.dom_spec().contains(ik)
                && (#[trigger] imported_sources.map_view()[ik]) == b
                && ik.client == okey.0;
        let ii = choose|ii: int| 0 <= ii < imported_sources.keys_spec().len()
            && imported_sources.keys_spec()[ii] == ik;
        imported_sources.lemma_map_view_at(ii);
        if i != ii {
            if i < ii {
                crate::collections::lemma_seq_sum_two_at(
                    imported_sources.vals_spec(),
                    i,
                    ii,
                    f_bid_count(b),
                );
            } else {
                crate::collections::lemma_seq_sum_two_at(
                    imported_sources.vals_spec(),
                    ii,
                    i,
                    f_bid_count(b),
                );
            }
        }
        assert(imported_sources.keys_spec()[i] == ik);
    };
    lemma_imported_sources_owners(
        imported_sources.keys_spec(),
        imported_sources.vals_spec(),
        blocks,
        pre_owners_map,
        post_owners_map,
        sessions,
        okey.0,
        added,
    );
}

/// [`imported_sources_wf`] carries over a change of one owner `key` to `next` whose tables add
/// no shared pins.
pub(crate) proof fn lemma_imported_sources_owner_same(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    key: (ClientId, OwnerId),
    next: Owner,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks, pre, sessions),
        pre.dom().contains(key),
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 ==> owner_shared_refs(pre[key], b) > 0,
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks, pre.insert(key, next), sessions),
{
    let post = pre.insert(key, next);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
        implies owner_pins(pre, o, b)
    by {
        if o == key {
            assert(owner_shared_refs(next, b) > 0);
        }
    };
    lemma_imported_sources_owners(
        imported_keys,
        imported_vals,
        blocks,
        pre,
        post,
        sessions,
        key.0,
        |_b: BlockId| false,
    );
}

/// [`imported_sources_wf`] carries over block-metadata updates that preserve liveness, non-empty
/// validity, and backing storage of every previously live block.
pub(crate) proof fn lemma_blocks_meta_preserves_imported_sources(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, old_blocks, owners, sessions),
        new_blocks.len() >= old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& (old_blocks[bid].unwrap().valid.nonempty_spec()
                ==> new_blocks[bid].unwrap().valid.nonempty_spec())
            &&& (old_blocks[bid].unwrap().has_storage_spec()
                ==> new_blocks[bid].unwrap().has_storage_spec())
        },
    ensures
        imported_sources_wf(imported_keys, imported_vals, new_blocks, owners, sessions),
{
    reveal(imported_sources_wf);
    assert forall|i: int| 0 <= i < imported_keys.len() implies
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], new_blocks, owners, sessions)
    by {
        let key = imported_keys[i];
        let bid = imported_vals[i];
        assert(imported_entry_wf(key, bid, old_blocks, owners, sessions));
        assert(old_blocks[bid as int].is_some());
        assert(old_blocks[bid as int].unwrap().valid.nonempty_spec());
        assert(old_blocks[bid as int].unwrap().has_storage_spec());
    };
}

/// P5 pin visibility: a device copy that an epoch on trial made is pinned only by owners of
/// sessions of that epoch, so no other epoch reads what the trial wrote before it commits.
/// Opaque: a step that changes no owner, cache entry or session keeps it as is, and the lemmas
/// below carry it over the steps that do.
#[verifier::opaque]
pub(crate) open spec fn pins_visible_wf(
    owners: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
) -> bool {
    forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
            ==> device_pins_visible(owners, sessions, #[trigger] cache[k].device@[d])
}

/// [`pins_visible_wf`] carries over a change of the owners in which every pin of the new owners
/// is a pin of the old ones or, for an owner of `client`, a pin of a block in `added` whose every
/// device copy `client`'s session sees.
pub(crate) proof fn lemma_pins_visible_owners(
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    client: ClientId,
    added: spec_fn(BlockId) -> bool,
)
    requires
        pins_visible_wf(pre, cache, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
            ==> owner_pins(pre, o, b) || (o.0 == client && added(b)),
        forall|k: Key, d: int|
            cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
                && added((#[trigger] cache[k].device@[d]).0)
                ==> spec_visible_client(sessions, cache[k].device@[d].1, client),
    ensures
        pins_visible_wf(post, cache, sessions),
{
    reveal(pins_visible_wf);
    assert forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
        implies device_pins_visible(post, sessions, #[trigger] cache[k].device@[d])
    by {
        let copy = cache[k].device@[d];
        assert(device_pins_visible(pre, sessions, copy));
        assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(post, o, copy.0)
            implies spec_visible_client(sessions, copy.1, o.0)
        by {
            if owner_pins(pre, o, copy.0) {
            }
        };
    };
}

/// [`pins_visible_wf`] carries over a change of one owner, `key`, to `next` whose tables pin no
/// block the old owner did not pin.
pub(crate) proof fn lemma_pins_visible_owner_same(
    pre: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: (ClientId, OwnerId),
    next: Owner,
)
    requires
        pins_visible_wf(pre, cache, sessions),
        pre.dom().contains(key),
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0
            ==> owner_shared_refs(pre[key], b) > 0,
    ensures
        pins_visible_wf(pre.insert(key, next), cache, sessions),
{
    let post = pre.insert(key, next);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
        implies owner_pins(pre, o, b) || (o.0 == key.0 && (|_b: BlockId| false)(b))
    by {
        if o == key {
            assert(owner_shared_refs(next, b) > 0);
        }
    };
    lemma_pins_visible_owners(pre, post, cache, sessions, key.0, |_b: BlockId| false);
}

/// [`pins_visible_wf`] carries over a change of the device cache in which every device copy of
/// the new cache is one of the old cache or one whose pinning owners all see it.
pub(crate) proof fn lemma_pins_visible_cache(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                ==> (exists|k2: Key, d2: int|
                    pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                        && #[trigger] pre[k2].device@[d2] == #[trigger] post[k].device@[d])
                    || device_pins_visible(owners, sessions, post[k].device@[d]),
    ensures
        pins_visible_wf(owners, post, sessions),
{
    reveal(pins_visible_wf);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] post[k].device@[d])
    by {
        if !device_pins_visible(owners, sessions, post[k].device@[d]) {
            let (k2, d2) = choose|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d];
            assert(device_pins_visible(owners, sessions, pre[k2].device@[d2]));
        }
    };
}

/// [`pins_visible_wf`] carries over a change of one cache entry at `key` to `next` (or its
/// removal) whose device copies are copies of the old entry or ones whose pinning owners all see
/// them.
pub(crate) proof fn lemma_pins_visible_entry(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        forall|d: int| 0 <= d < next.device@.len()
            ==> (exists|d2: int| 0 <= d2 < pre[key].device@.len()
                    && pre[key].device@[d2] == #[trigger] next.device@[d])
                || device_pins_visible(owners, sessions, next.device@[d]),
        pre.dom().contains(key) || forall|d: int| 0 <= d < next.device@.len()
            ==> device_pins_visible(owners, sessions, #[trigger] next.device@[d]),
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
        pins_visible_wf(owners, pre.remove(key), sessions),
{
    reveal(pins_visible_wf);
    let post = pre.insert(key, next);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] post[k].device@[d])
    by {
        if k == key {
            assert(post[k] == next);
            if !device_pins_visible(owners, sessions, next.device@[d]) {
                let d2 = choose|d2: int| 0 <= d2 < pre[key].device@.len()
                    && pre[key].device@[d2] == #[trigger] next.device@[d];
                assert(device_pins_visible(owners, sessions, pre[key].device@[d2]));
            }
        } else {
            assert(post[k] == pre[k]);
            assert(device_pins_visible(owners, sessions, pre[k].device@[d]));
        }
    };
    let gone = pre.remove(key);
    assert forall|k: Key, d: int|
        gone.dom().contains(k) && 0 <= d < gone[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] gone[k].device@[d])
    by {
        assert(gone[k] == pre[k]);
    };
}

/// A block with at most one device-cache reference is the block of at most one device copy.
pub(crate) proof fn lemma_device_copy_unique(cache: Seq<Entry>, bid: BlockId, c1: int, d1: int, c2: int, d2: int)
    requires
        seq_sum(cache, f_entry_device_refs(bid)) <= 1,
        0 <= c1 < cache.len(),
        0 <= c2 < cache.len(),
        0 <= d1 < cache[c1].device@.len(),
        0 <= d2 < cache[c2].device@.len(),
        cache[c1].device@[d1].0 == bid,
        cache[c2].device@[d2].0 == bid,
    ensures
        c1 == c2 && d1 == d2,
{
    lemma_seq_sum_at(cache[c1].device@, d1, f_device_refs(bid));
    lemma_seq_sum_at(cache[c2].device@, d2, f_device_refs(bid));
    if c1 != c2 {
        if c1 < c2 {
            crate::collections::lemma_seq_sum_two_at(cache, c1, c2, f_entry_device_refs(bid));
        } else {
            crate::collections::lemma_seq_sum_two_at(cache, c2, c1, f_entry_device_refs(bid));
        }
    } else if d1 != d2 {
        if d1 < d2 {
            crate::collections::lemma_seq_sum_two_at(cache[c1].device@, d1, d2, f_device_refs(bid));
        } else {
            crate::collections::lemma_seq_sum_two_at(cache[c1].device@, d2, d1, f_device_refs(bid));
        }
        lemma_seq_sum_at(cache, c1, f_entry_device_refs(bid));
    }
}

/// A block with one device copy, at entry `cidx` position `d`, is seen by every session that
/// sees that copy's maker.
pub(crate) proof fn lemma_seen_unique(
    cache: DenseMap<Key, Entry>,
    sessions: Map<ClientId, u64>,
    cidx: int,
    d: int,
    client: ClientId,
)
    requires
        cache.wf(),
        0 <= cidx < cache.keys_spec().len(),
        0 <= d < cache.vals_spec()[cidx].device@.len(),
        seq_sum(cache.vals_spec(), f_entry_device_refs(cache.vals_spec()[cidx].device@[d].0)) == 1,
        spec_visible_client(sessions, cache.vals_spec()[cidx].device@[d].1, client),
    ensures
        block_seen_map(cache.map_view(), sessions, cache.vals_spec()[cidx].device@[d].0, client),
{
    cache.lemma_wf_lens();
    let bid = cache.vals_spec()[cidx].device@[d].0;
    assert forall|k: Key, e: int|
        cache.map_view().dom().contains(k) && 0 <= e < cache.map_view()[k].device@.len()
            && (#[trigger] cache.map_view()[k].device@[e]).0 == bid
        implies spec_visible_client(sessions, cache.map_view()[k].device@[e].1, client)
    by {
        let c2 = choose|c: int| 0 <= c < cache.keys_spec().len() && cache.keys_spec()[c] == k;
        cache.lemma_map_view_at(c2);
        lemma_device_copy_unique(cache.vals_spec(), bid, cidx, d, c2, e);
    };
}

/// The maker a session's epoch stamps on its copies is one that session sees.
pub(crate) proof fn lemma_made_by_visible(sessions: Map<ClientId, u64>, trial: Map<u64, bool>, client: ClientId)
    ensures
        spec_visible_client(sessions, spec_made_by_client(sessions, trial, client), client),
{
}

/// Whether `client`'s session sees every device copy of block `bid` in `cache` (keyed form).
pub(crate) open spec fn block_seen_map(
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
) -> bool {
    forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
            && (#[trigger] cache[k].device@[d]).0 == bid
            ==> spec_visible_client(sessions, cache[k].device@[d].1, client)
}

/// Whether copy `c` loads into a device block the cache already holds: a load fill, whose
/// finish pins that block for the loading owner.
pub(crate) open spec fn is_load_fill(c: Copy) -> bool {
    c.fill && match c.to {
        Target::Owner { key: Some(_), .. } => true,
        _ => false,
    }
}

/// Every device copy of `bid` in `post` is one `pre` already had, or carries no maker (every
/// session sees it): moving from `pre` to `post` never hid a copy of `bid` from a session.
#[verifier::opaque]
pub(crate) open spec fn device_copies_kept(
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    bid: BlockId,
) -> bool {
    forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
            && (#[trigger] post[k].device@[d]).0 == bid
            ==> post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
}

/// Every in-flight load fill has no deadline and its task's session sees the device block it
/// fills, so the pin its finish creates is visible (P5).
#[verifier::opaque]
pub(crate) open spec fn fills_visible_wf(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
) -> bool {
    forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
            ==> copies[t]@[j].deadline.is_none()
                && block_seen_map(cache, sessions, copies[t]@[j].write, t.0.0)
}

/// A session that saw every copy of `bid` still sees them once the cache only kept them.
pub(crate) proof fn lemma_seen_kept(
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
)
    requires
        block_seen_map(pre, sessions, bid, client),
        device_copies_kept(pre, post, bid),
    ensures
        block_seen_map(post, sessions, bid, client),
{
    reveal(device_copies_kept);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
            && (#[trigger] post[k].device@[d]).0 == bid
        implies spec_visible_client(sessions, post[k].device@[d].1, client)
    by {
        if post[k].device@[d].1 is Some {
            let (k2, d2) = choose|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d];
            assert(pre[k2].device@[d2].0 == bid);
        }
    };
}

/// [`device_copies_kept`] composes along a sequence of cache states.
pub(crate) proof fn lemma_kept_trans(a: Map<Key, Entry>, b: Map<Key, Entry>, c: Map<Key, Entry>, bid: BlockId)
    requires
        device_copies_kept(a, b, bid),
        device_copies_kept(b, c, bid),
    ensures
        device_copies_kept(a, c, bid),
{
    reveal(device_copies_kept);
    assert forall|k: Key, d: int|
        c.dom().contains(k) && 0 <= d < c[k].device@.len()
            && (#[trigger] c[k].device@[d]).0 == bid
        implies c[k].device@[d].1 is None || exists|k2: Key, d2: int|
            a.dom().contains(k2) && 0 <= d2 < a[k2].device@.len()
                && #[trigger] a[k2].device@[d2] == c[k].device@[d]
    by {
        if c[k].device@[d].1 is Some {
            let (k1, d1) = choose|k1: Key, d1: int|
                b.dom().contains(k1) && 0 <= d1 < b[k1].device@.len()
                    && #[trigger] b[k1].device@[d1] == c[k].device@[d];
            assert(b[k1].device@[d1].0 == bid);
            let (k2, d2) = choose|k2: Key, d2: int|
                a.dom().contains(k2) && 0 <= d2 < a[k2].device@.len()
                    && #[trigger] a[k2].device@[d2] == b[k1].device@[d1];
            assert(a[k2].device@[d2] == c[k].device@[d]);
        }
    };
}

/// [`device_copies_kept`] for every block composes along a sequence of cache states.
pub(crate) proof fn lemma_kept_trans_all(a: Map<Key, Entry>, b: Map<Key, Entry>, c: Map<Key, Entry>)
    requires
        forall|bid: BlockId| #[trigger] device_copies_kept(a, b, bid),
        forall|bid: BlockId| #[trigger] device_copies_kept(b, c, bid),
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(a, c, bid),
{
    assert forall|bid: BlockId| #[trigger] device_copies_kept(a, c, bid) by {
        lemma_kept_trans(a, b, c, bid);
    };
}

/// An unchanged cache keeps every copy.
pub(crate) proof fn lemma_kept_refl(m: Map<Key, Entry>)
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(m, m, bid),
{
    reveal(device_copies_kept);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(m, m, bid) by {
        assert forall|k: Key, d: int|
            m.dom().contains(k) && 0 <= d < m[k].device@.len()
                && (#[trigger] m[k].device@[d]).0 == bid
            implies m[k].device@[d].1 is None || exists|k2: Key, d2: int|
                m.dom().contains(k2) && 0 <= d2 < m[k2].device@.len()
                    && #[trigger] m[k2].device@[d2] == m[k].device@[d]
        by {
            assert(m[k].device@[d] == m[k].device@[d]);
        };
    };
}

/// Replacing (or dropping) the entry at `key` by `next`, which drops the device copy at `at`
/// or keeps every position (possibly clearing its maker), keeps every copy of every block. A
/// new key must start with no device copy.
pub(crate) proof fn lemma_cache_entry_kept(pre: Map<Key, Entry>, key: Key, next: Entry, at: Option<int>)
    requires
        pre.dom().contains(key) || next.device@.len() == 0,
        pre.dom().contains(key) ==> match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@.len() == pre[key].device@.len() && forall|q: int|
                0 <= q < next.device@.len() ==> #[trigger] next.device@[q] == pre[key].device@[q]
                    || next.device@[q].1 is None,
        },
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, pre.insert(key, next), bid),
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, pre.remove(key), bid),
{
    reveal(device_copies_kept);
    let post = pre.insert(key, next);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(pre, post, bid) by {
        assert forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                && (#[trigger] post[k].device@[d]).0 == bid
            implies post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
        by {
            if k == key {
                assert(post[k] == next);
                if next.device@[d].1 is Some {
                    match at {
                        Some(a) => {
                            if d < a {
                                assert(pre[key].device@[d] == post[k].device@[d]);
                            } else {
                                assert(pre[key].device@[d + 1] == post[k].device@[d]);
                            }
                        }
                        None => {
                            assert(pre[key].device@[d] == post[k].device@[d]);
                        }
                    }
                }
            } else {
                assert(pre[k].device@[d] == post[k].device@[d]);
            }
        };
    };
    let gone = pre.remove(key);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(pre, gone, bid) by {
        assert forall|k: Key, d: int|
            gone.dom().contains(k) && 0 <= d < gone[k].device@.len()
                && (#[trigger] gone[k].device@[d]).0 == bid
            implies gone[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == gone[k].device@[d]
        by {
            assert(pre[k].device@[d] == gone[k].device@[d]);
        };
    };
}

/// [`pins_visible_wf`] and [`fills_visible_wf`] carry over the swap-out, edit, swap-back pattern
/// on the cache entry at `key` (then dropping the entry when `empty`), where the edit drops the
/// device copy at `at` or keeps the device copies; every copy of every block is kept.
pub(crate) proof fn lemma_cache_drop_visible(
    owners: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    blank: Entry,
    next: Entry,
    at: Option<int>,
    empty: bool,
    post: Map<Key, Entry>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        fills_visible_wf(copies, pre, sessions),
        pre.dom().contains(key),
        match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@ == pre[key].device@,
        },
        post == if empty {
            pre.insert(key, blank).insert(key, next).remove(key)
        } else {
            pre.insert(key, blank).insert(key, next)
        },
    ensures
        pins_visible_wf(owners, post, sessions),
        fills_visible_wf(copies, post, sessions),
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, post, bid),
{
    lemma_map_insert_twice(pre, key, blank, next);
    lemma_pins_visible_device_remove(owners, pre, sessions, key, next, at);
    lemma_cache_entry_kept(pre, key, next, at);
    lemma_fills_visible_cache(copies, pre, post, sessions, None);
}

/// Pushing device copy `(bid, maker)` onto the entry at `key` keeps every copy of every other
/// block.
pub(crate) proof fn lemma_cache_push_kept(pre: Map<Key, Entry>, key: Key, next: Entry, bid: BlockId, maker: Option<u64>)
    requires
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
    ensures
        forall|b: BlockId| b != bid ==> #[trigger] device_copies_kept(pre, pre.insert(key, next), b),
{
    reveal(device_copies_kept);
    let post = pre.insert(key, next);
    assert forall|b: BlockId| b != bid implies #[trigger] device_copies_kept(pre, post, b) by {
        assert forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                && (#[trigger] post[k].device@[d]).0 == b
            implies post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
        by {
            if k == key {
                assert(d < pre[key].device@.len());
                assert(pre[key].device@[d] == post[k].device@[d]);
            } else {
                assert(pre[k].device@[d] == post[k].device@[d]);
            }
        };
    };
}

/// [`fills_visible_wf`] carries over a cache change that keeps every copy of every block,
/// except `except`, which no load fill writes.
pub(crate) proof fn lemma_fills_visible_cache(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    except: Option<BlockId>,
)
    requires
        fills_visible_wf(copies, pre, sessions),
        forall|bid: BlockId| Some(bid) != except ==> #[trigger] device_copies_kept(pre, post, bid),
        forall|t: (QueueId, RequestId), j: int|
            copies.dom().contains(t) && 0 <= j < copies[t]@.len()
                && is_load_fill(#[trigger] copies[t]@[j])
                ==> Some(copies[t]@[j].write) != except,
    ensures
        fills_visible_wf(copies, post, sessions),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
        implies copies[t]@[j].deadline.is_none()
            && block_seen_map(post, sessions, copies[t]@[j].write, t.0.0)
    by {
        lemma_seen_kept(pre, post, sessions, copies[t]@[j].write, t.0.0);
    };
}

/// [`fills_visible_wf`] carries over a sessions change that keeps the session of every task
/// with a load fill.
pub(crate) proof fn lemma_fills_visible_sessions(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    pre: Map<ClientId, u64>,
    post: Map<ClientId, u64>,
)
    requires
        fills_visible_wf(copies, cache, pre),
        forall|t: (QueueId, RequestId), j: int|
            copies.dom().contains(t) && 0 <= j < copies[t]@.len()
                && is_load_fill(#[trigger] copies[t]@[j])
                && pre.dom().contains(t.0.0)
                ==> post.dom().contains(t.0.0) && post[t.0.0] == pre[t.0.0],
    ensures
        fills_visible_wf(copies, cache, post),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
        implies copies[t]@[j].deadline.is_none()
            && block_seen_map(cache, post, copies[t]@[j].write, t.0.0)
    by {
        let bid = copies[t]@[j].write;
        assert forall|k: Key, d: int|
            cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
                && (#[trigger] cache[k].device@[d]).0 == bid
            implies spec_visible_client(post, cache[k].device@[d].1, t.0.0)
        by {
            assert(spec_visible_client(pre, cache[k].device@[d].1, t.0.0));
        };
    };
}

/// [`fills_visible_wf`] carries over a copies change whose every load fill was already in
/// flight for the same task.
pub(crate) proof fn lemma_fills_visible_copies(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    post: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|t: (QueueId, RequestId), j: int|
            post.dom().contains(t) && 0 <= j < post[t]@.len()
                && is_load_fill(#[trigger] post[t]@[j])
                ==> pre.dom().contains(t) && exists|j2: int|
                    0 <= j2 < pre[t]@.len() && #[trigger] pre[t]@[j2] == post[t]@[j],
    ensures
        fills_visible_wf(post, cache, sessions),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        post.dom().contains(t) && 0 <= j < post[t]@.len()
            && is_load_fill(#[trigger] post[t]@[j])
        implies post[t]@[j].deadline.is_none()
            && block_seen_map(cache, sessions, post[t]@[j].write, t.0.0)
    by {
        let j2 = choose|j2: int| 0 <= j2 < pre[t]@.len() && #[trigger] pre[t]@[j2] == post[t]@[j];
        assert(is_load_fill(pre[t]@[j2]));
    };
}

/// [`fills_visible_wf`] carries over starting task `task` with `list`, whose load fills have
/// no deadline and whose session sees the blocks they fill.
pub(crate) proof fn lemma_fills_visible_insert(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|j: int| 0 <= j < list@.len() && is_load_fill(#[trigger] list@[j])
            ==> list@[j].deadline.is_none()
                && block_seen_map(cache, sessions, list@[j].write, task.0.0),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// [`fills_visible_wf`] carries over ending task `task`.
pub(crate) proof fn lemma_fills_visible_remove(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
)
    requires
        fills_visible_wf(pre, cache, sessions),
    ensures
        fills_visible_wf(pre.remove(task), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// [`fills_visible_wf`] carries over taking the first copy off task `task`'s list.
pub(crate) proof fn lemma_fills_visible_pop(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        pre.dom().contains(task),
        pre[task]@.len() > 0,
        list@ == pre[task]@.remove(0),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
    let post = pre.insert(task, list);
    assert forall|t: (QueueId, RequestId), j: int|
        post.dom().contains(t) && 0 <= j < post[t]@.len()
            && is_load_fill(#[trigger] post[t]@[j])
        implies post[t]@[j].deadline.is_none()
            && block_seen_map(cache, sessions, post[t]@[j].write, t.0.0)
    by {
        if t == task {
            assert(post[t]@[j] == pre[task]@[j + 1]);
        } else {
            assert(post[t] == pre[t]);
        }
    };
}

/// [`fills_visible_wf`] carries over replacing task `task`'s list by one without load fills.
pub(crate) proof fn lemma_fills_visible_no_fills(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|j: int| 0 <= j < list@.len() ==> !is_load_fill(#[trigger] list@[j]),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// The load fills of the copies of a well-formed pool write blocks with exactly one device copy.
pub(crate) proof fn lemma_load_fill_refs(
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    cache: Seq<Entry>,
    t: (QueueId, RequestId),
    j: int,
)
    requires
        copies.wf(),
        fill_copies_cache_wf(copies.vals_spec(), cache),
        copies.map_view().dom().contains(t),
        0 <= j < copies.map_view()[t]@.len(),
        is_load_fill(copies.map_view()[t]@[j]),
    ensures
        seq_sum(cache, f_entry_device_refs(copies.map_view()[t]@[j].write)) == 1,
{
    copies.lemma_wf_lens();
    let idx = choose|idx: int| 0 <= idx < copies.keys_spec().len() && copies.keys_spec()[idx] == t;
    copies.lemma_map_view_at(idx);
    assert(copies.vals_spec()[idx]@[j] == copies.map_view()[t]@[j]);
}

/// [`pins_visible_wf`] carries over pushing device copy `(bid, maker)`, which every owner that
/// pins `bid` sees, onto the cache entry at `key`.
pub(crate) proof fn lemma_pins_visible_push(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
    bid: BlockId,
    maker: Option<u64>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
        device_pins_visible(owners, sessions, (bid, maker)),
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
{
    assert forall|d: int| 0 <= d < next.device@.len()
    implies (exists|d2: int| 0 <= d2 < pre[key].device@.len()
            && pre[key].device@[d2] == #[trigger] next.device@[d])
        || device_pins_visible(owners, sessions, next.device@[d])
    by {
        if d < pre[key].device@.len() {
            assert(pre[key].device@[d] == next.device@[d]);
        } else {
            assert(next.device@[d] == (bid, maker));
        }
    };
    lemma_pins_visible_entry(owners, pre, sessions, key, next);
}

/// Writing a map key twice leaves the second value: the swap-out, swap-back
/// pattern on one cache entry equals one insert (or one remove when the
/// entry is dropped afterwards).
pub(crate) proof fn lemma_map_insert_twice<K, V>(m: Map<K, V>, k: K, a: V, b: V)
    ensures
        m.insert(k, a).insert(k, b) == m.insert(k, b),
        m.insert(k, a).insert(k, b).remove(k) == m.remove(k),
{
    assert(m.insert(k, a).insert(k, b) =~= m.insert(k, b));
    assert(m.insert(k, a).insert(k, b).remove(k) =~= m.remove(k));
}

/// [`pins_visible_wf`] carries over removing device copy `at` (or none) of the cache entry at
/// `key`, leaving the entry as `next` or dropping it.
pub(crate) proof fn lemma_pins_visible_device_remove(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
    at: Option<int>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        pre.dom().contains(key),
        match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@ == pre[key].device@,
        },
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
        pins_visible_wf(owners, pre.remove(key), sessions),
{
    assert forall|q: int| 0 <= q < next.device@.len()
    implies (exists|d2: int| 0 <= d2 < pre[key].device@.len()
            && pre[key].device@[d2] == #[trigger] next.device@[q])
        || device_pins_visible(owners, sessions, next.device@[q])
    by {
        match at {
            Some(a) => {
                if q < a {
                    assert(pre[key].device@[q] == next.device@[q]);
                } else {
                    assert(pre[key].device@[q + 1] == next.device@[q]);
                }
            }
            None => {
                assert(pre[key].device@[q] == next.device@[q]);
            }
        }
    };
    lemma_pins_visible_entry(owners, pre, sessions, key, next);
}

/// An owner whose table at `class` loses entries pins no block it did not pin before.
pub(crate) proof fn lemma_owner_table_shrink_pins(pre: Owner, next: Owner, class: int)
    requires
        0 <= class < pre.tables@.len(),
        next.tables@ =~= pre.tables@.update(class, next.tables@[class]),
        forall|b: BlockId|
            owner_table_shared_refs(next.tables@[class]@, b) <= owner_table_shared_refs(pre.tables@[class]@, b),
    ensures
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 ==> owner_shared_refs(pre, b) > 0,
{
    assert forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 implies owner_shared_refs(pre, b) > 0 by {
        lemma_seq_sum_update(pre.tables@, class, next.tables@[class], f_owner_table_shared_refs(b));
    };
}

/// [`pins_visible_wf`] carries over sharing block `bid`, which no owner pinned and no device copy
/// was of: its new device copy `(bid, maker)` is pushed onto the entry at `key`, and only owner
/// `pinner`, whose session sees `maker`, may pin it.
pub(crate) proof fn lemma_pins_visible_share(
    pre_owners: Map<(ClientId, OwnerId), Owner>,
    post_owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    pinner: (ClientId, OwnerId),
    key: Key,
    next: Entry,
    bid: BlockId,
    maker: Option<u64>,
)
    requires
        pins_visible_wf(pre_owners, pre, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners, o, b)
            ==> owner_pins(pre_owners, o, b) || (o == pinner && b == bid),
        forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(pre_owners, o, bid),
        forall|k: Key, d: int|
            pre.dom().contains(k) && 0 <= d < pre[k].device@.len()
                ==> (#[trigger] pre[k].device@[d]).0 != bid,
        spec_visible_client(sessions, maker, pinner.0),
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
    ensures
        pins_visible_wf(post_owners, pre.insert(key, next), sessions),
{
    let added = |b: BlockId| b == bid;
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners, o, b)
        implies owner_pins(pre_owners, o, b) || (o.0 == pinner.0 && added(b))
    by {};
    lemma_pins_visible_owners(pre_owners, post_owners, pre, sessions, pinner.0, added);
    assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(post_owners, o, bid)
        implies spec_visible_client(sessions, maker, o.0)
    by {
        assert(!owner_pins(pre_owners, o, bid));
    };
    assert(device_pins_visible(post_owners, sessions, (bid, maker)));
    lemma_pins_visible_push(post_owners, pre, sessions, key, next, bid, maker);
}

/// An owner pins every block that one of its tables holds shared.
pub(crate) proof fn lemma_owner_pins_at(owner: Owner, cls: int, j: int, bid: BlockId)
    requires
        0 <= cls < owner.tables@.len(),
        0 <= j < owner.tables@[cls]@.len(),
        owner.tables@[cls]@[j].1 == Held::Shared(bid),
    ensures
        owner_shared_refs(owner, bid) > 0,
{
    lemma_seq_sum_at(owner.tables@[cls]@, j, f_held_shared_refs(bid));
    lemma_seq_sum_at(owner.tables@, cls, f_owner_table_shared_refs(bid));
}

/// A pool-wide shared reference count of zero leaves no owner pinning the block.
pub(crate) proof fn lemma_no_owner_pins(
    owners: &DenseMap<(ClientId, OwnerId), Owner>,
    o: (ClientId, OwnerId),
    bid: BlockId,
)
    requires
        owners.wf(),
        seq_sum(owners.vals_spec(), f_owner_shared_refs(bid)) == 0,
    ensures
        !owner_pins(owners.map_view(), o, bid),
{
    if owners.dom_spec().contains(o) {
        owners.lemma_wf_lens();
        let i = choose|i: int| 0 <= i < owners.keys_spec().len() && owners.keys_spec()[i] == o;
        owners.lemma_map_view_at(i);
        lemma_seq_sum_at(owners.vals_spec(), i, f_owner_shared_refs(bid));
    }
}

/// Every group's memory index and every region's dedicated memory index lies below `Memories::CAPACITY` (64).
pub(crate) open spec fn memories_indices_wf(
    groups: Seq<Group>,
    regions: Seq<Region>,
) -> bool {
    &&& forall|gi: int| 0 <= gi < groups.len() ==> (#[trigger] groups[gi]).memory < 64
    &&& forall|ri: int| 0 <= ri < regions.len() ==> match (#[trigger] regions[ri]).memory_spec() {
        Some(m) => m < 64,
        None => true,
    }
}

/// Proves exact refcount balance and role exclusivity after `share_commit_swap`.
#[verifier::spinoff_prover]
proof fn lemma_share_swap_refs_and_roles(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    new_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    maker: Option<u64>,
    pre_owners: Seq<Owner>,
    new_owners: Seq<Owner>,
    new_owner_ghost: Option<(usize, Owner)>,
    class: int,
    block: BlockId,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    new_gh: spec_fn(BlockId) -> nat,
    gp: spec_fn(BlockId) -> nat,
    pre_gc: spec_fn(BlockId) -> nat,
    new_gc: spec_fn(BlockId) -> nat,
)
    requires
        refs_balanced_fields(blocks, pre_gh, pre_cache, pre_owners, groups, holds, borrows, placing, copies, imported),
        roles_ok_fields(pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc),
        held_at(pre_gh, block) >= 1,
        held_at(pre_gc, block) >= 1,
        new_gh == held_dec(pre_gh, block, 1),
        new_gc == held_dec(pre_gc, block, 1),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        new_entry.device@ =~= pre_entry.device@.push((block, maker)),
        new_entry.host == pre_entry.host,
        new_cache =~= pre_cache.update(cidx, new_entry),
        match new_owner_ghost {
            Some((oidx, new_owner)) => {
                &&& 0 <= oidx < pre_owners.len()
                &&& 0 <= class < pre_owners[oidx as int].tables@.len()
                &&& new_owner.slot == pre_owners[oidx as int].slot
                &&& new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(class, new_owner.tables@[class])
                &&& new_owners =~= pre_owners.update(oidx as int, new_owner)
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_refs(b))
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_refs(b))
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_priv_refs(b))
                    + (if b == block { 1nat } else { 0nat })
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_priv_refs(b))
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_shared_refs(b))
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_shared_refs(b))
                        + (if b == block { 1nat } else { 0nat })
            }
            None => new_owners == pre_owners && seq_sum(pre_owners, f_owner_priv_refs(block)) == 0,
        },
    ensures
        refs_balanced_fields(blocks, new_gh, new_cache, new_owners, groups, holds, borrows, placing, copies, imported),
        roles_ok_fields(new_cache, new_owners, groups, holds, copies, imported, new_gh, gp, new_gc),
        forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
            == seq_sum(pre_owners, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
            == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat }),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
            == seq_sum(pre_cache, f_entry_host_refs(b)),
{
    assert(block_roles_ok_fields(pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc, block));
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_refs(b))
        == seq_sum(pre_owners, f_owner_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_slot_refs(b))
        == seq_sum(pre_owners, f_owner_slot_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
        + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
        == seq_sum(pre_owners, f_owner_priv_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_priv_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_shared_refs(b))
        == seq_sum(pre_owners, f_owner_shared_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_shared_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_refs(b))
        == seq_sum(pre_cache, f_entry_refs(b)) + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), f_device_refs(b));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
        == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), f_device_refs(b));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_device_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
        == seq_sum(pre_cache, f_entry_host_refs(b))
    by {
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_host_refs(b));
    };
    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
        blocks, new_gh, new_cache, new_owners, groups, holds, borrows, placing, copies, imported, b,
    ) by {
        assert(block_refs_ok_fields(
            blocks, pre_gh, pre_cache, pre_owners, groups, holds, borrows, placing, copies, imported, b,
        ));
    };
    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
        new_cache, new_owners, groups, holds, copies, imported, new_gh, gp, new_gc, b,
    ) by {
        assert(block_roles_ok_fields(
            pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc, b,
        ));
    };
}

/// Proves cache/copy/deferred/slot/owner-validity well-formedness after `share_commit_swap`.
#[verifier::spinoff_prover]
proof fn lemma_share_swap_wf(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    new_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    maker: Option<u64>,
    pre_owners: Seq<Owner>,
    new_owners: Seq<Owner>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    new_owners_map: Map<(ClientId, OwnerId), Owner>,
    new_owner_ghost: Option<(usize, Owner)>,
    client: ClientId,
    owner: OwnerId,
    class: u8,
    at: u32,
    block: BlockId,
    groups: Seq<Group>,
    copies_vals: Seq<Vec<Copy>>,
    copies_map: Map<(QueueId, RequestId), Vec<Copy>>,
    new_gc: spec_fn(BlockId) -> nat,
)
    requires
        (block as int) < blocks.len(),
        blocks[block as int].is_some(),
        blocks[block as int].unwrap().valid.nonempty_spec(),
        blocks[block as int].unwrap().has_storage_spec(),
        cache_entries_wf(pre_cache, blocks),
        fill_copies_cache_wf(copies_vals, pre_cache),
        deferred_commits_wf(groups, pre_owners, pre_owners_map, blocks),
        slot_copies_wf(copies_map, pre_owners_map),
        owners_priv_valid_wf(pre_owners, blocks),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        new_entry.device@ =~= pre_entry.device@.push((block, maker)),
        new_entry.host == pre_entry.host,
        new_cache =~= pre_cache.update(cidx, new_entry),
        forall|d: int| 0 <= d < pre_entry.device@.len() ==> {
            let ob = (#[trigger] pre_entry.device@[d]).0;
            blocks[ob as int].unwrap().region_spec() != blocks[block as int].unwrap().region_spec()
        },
        seq_sum(pre_cache, f_entry_device_refs(block)) == 0,
        seq_sum(new_owners, f_owner_priv_refs(block)) == 0,
        forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
            == seq_sum(pre_owners, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
            == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat }),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
            == seq_sum(pre_cache, f_entry_host_refs(b)),
        match new_owner_ghost {
            Some((oidx, new_owner)) => {
                &&& 0 <= oidx < pre_owners.len()
                &&& (class as int) < pre_owners[oidx as int].tables@.len()
                &&& new_owner.slot == pre_owners[oidx as int].slot
                &&& new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                    class as int,
                    new_owner.tables@[class as int],
                )
                &&& table_sorted(new_owner.tables@[class as int]@)
                &&& table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                    == Some(Held::Private(block))
                &&& table_lookup_spec(new_owner.tables@[class as int]@, at)
                    == Some(Held::Shared(block))
                &&& forall|p: u32| p != at ==>
                    table_lookup_spec(new_owner.tables@[class as int]@, p)
                        == table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, p)
                &&& new_owners =~= pre_owners.update(oidx as int, new_owner)
                &&& pre_owners_map.dom().contains((client, owner))
                &&& pre_owners_map[(client, owner)] == pre_owners[oidx as int]
                &&& new_owners_map =~= pre_owners_map.insert((client, owner), new_owner)
            }
            None => new_owners == pre_owners && new_owners_map == pre_owners_map,
        },
    ensures
        cache_entries_wf(new_cache, blocks),
        fill_copies_cache_wf(copies_vals, new_cache),
        deferred_commits_wf(groups, new_owners, new_owners_map, blocks),
        slot_copies_wf(copies_map, new_owners_map),
        owners_priv_valid_wf(new_owners, blocks),
        forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
            #![trigger owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2)]
            held_at(new_gc, b2) >= 1
                && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
                ==> owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2),
{
    assert(cache_entries_wf(new_cache, blocks)) by {
        assert forall|ci: int| 0 <= ci < new_cache.len() implies {
            let dev = (#[trigger] new_cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let b2 = (#[trigger] dev[d]).0;
                (b2 as int) < blocks.len()
                    && blocks[b2 as int].is_some()
                    && blocks[b2 as int].unwrap().valid.nonempty_spec()
                    && blocks[b2 as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    blocks[b1 as int].unwrap().region_spec()
                        != blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            if ci == cidx {
                let dev = new_cache[ci].device@;
                assert forall|d: int| 0 <= d < dev.len() implies {
                    let b2 = (#[trigger] dev[d]).0;
                    (b2 as int) < blocks.len()
                        && blocks[b2 as int].is_some()
                        && blocks[b2 as int].unwrap().valid.nonempty_spec()
                        && blocks[b2 as int].unwrap().has_storage_spec()
                } by {
                    if d < pre_entry.device@.len() {
                        assert(dev[d] == pre_entry.device@[d]);
                    }
                };
                assert forall|d1: int, d2: int|
                    #![trigger dev[d1], dev[d2]]
                    0 <= d1 < d2 < dev.len() implies {
                        let b1 = dev[d1].0;
                        let b2 = dev[d2].0;
                        blocks[b1 as int].unwrap().region_spec()
                            != blocks[b2 as int].unwrap().region_spec()
                    }
                by {
                    if d2 < pre_entry.device@.len() {
                        assert(dev[d1] == pre_entry.device@[d1]);
                        assert(dev[d2] == pre_entry.device@[d2]);
                    } else {
                        assert(dev[d1] == pre_entry.device@[d1]);
                        assert(dev[d2].0 == block);
                    }
                };
            } else {
                assert(new_cache[ci] == pre_cache[ci]);
            }
        };
    };
    assert(fill_copies_cache_wf(copies_vals, new_cache)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies_vals.len()
                && 0 <= ci < (#[trigger] copies_vals[ti])@.len()
        implies {
            let cp = (#[trigger] copies_vals[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(new_cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(new_cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies_vals[ti]@.len()
                            ==> (#[trigger] copies_vals[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        } by {
            let cp = copies_vals[ti]@[ci];
            if cp.fill {
                match cp.to {
                    Target::Owner { key: Some(_), .. } => {
                        assert(seq_sum(pre_cache, f_entry_device_refs(cp.write)) == 1);
                        assert(cp.write != block);
                    }
                    _ => {}
                }
            }
        };
    };
    assert(deferred_commits_wf(groups, new_owners, new_owners_map, blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len()
                && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(
            new_owners,
            new_owners_map,
            blocks,
            (#[trigger] groups[gi].deferred@[di]).1,
        ) by {
            let d = groups[gi].deferred@[di].1;
            assert(deferred_item_wf(pre_owners, pre_owners_map, blocks, d));
            match d {
                Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                    if seq_sum(new_owners, f_owner_priv_refs(b2)) > 0 {
                        assert(b2 != block);
                        if let Some((oidx, _)) = new_owner_ghost {
                            if (dq.0, oid) == (client, owner) && c2 == class && at2 == at {
                                assert(table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                                    == Some(Held::Private(block)));
                            }
                        }
                    }
                }
                _ => {}
            }
        };
    };
    assert forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
        #![trigger owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2)]
        held_at(new_gc, b2) >= 1
            && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
    implies owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2) by {
        if seq_sum(new_owners, f_owner_priv_refs(b2)) > 0 {
            assert(b2 != block);
            if let Some((oidx, _)) = new_owner_ghost {
                if (c, ow) == (client, owner) && cls == class && a == at {
                    assert(table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                        == Some(Held::Private(block)));
                }
            }
        }
    };
    assert(slot_copies_wf(copies_map, new_owners_map)) by {
        if new_owner_ghost.is_some() {
            assert forall|task: (QueueId, RequestId), ci: int|
                copies_map.dom().contains(task)
                    && 0 <= ci < (#[trigger] copies_map[task])@.len()
            implies {
                let cp = (#[trigger] copies_map[task]@[ci]);
                match cp.to {
                    Target::Slot { owner: ow } => {
                        &&& !cp.fill
                        &&& forall|c2: ClientId, o2: OwnerId|
                            #![trigger new_owners_map[(c2, o2)]]
                            new_owners_map.dom().contains((c2, o2))
                                && new_owners_map[(c2, o2)].slot == cp.write
                                ==> c2 == task.0.0 && o2 == ow
                    }
                    _ => true,
                }
            } by {
                let cp = copies_map[task]@[ci];
                match cp.to {
                    Target::Slot { owner: ow } => {
                        assert forall|c2: ClientId, o2: OwnerId|
                            #![trigger new_owners_map[(c2, o2)]]
                            new_owners_map.dom().contains((c2, o2))
                                && new_owners_map[(c2, o2)].slot == cp.write
                        implies c2 == task.0.0 && o2 == ow by {
                            assert(pre_owners_map[(c2, o2)].slot == cp.write);
                        };
                    }
                    _ => {}
                }
            };
        }
    };
    assert(owners_priv_valid_wf(new_owners, blocks)) by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            assert forall|oi: int, cls: int, j: int|
                0 <= oi < new_owners.len()
                    && 0 <= cls < (#[trigger] new_owners[oi]).tables@.len()
                    && 0 <= j < (#[trigger] new_owners[oi].tables@[cls])@.len()
            implies match (#[trigger] new_owners[oi].tables@[cls]@[j]).1 {
                Held::Private(bid) => (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().valid.nonempty_spec(),
                Held::Shared(_) => true,
            } by {
                if oi == oidx as int && cls == class as int {
                    let pair = new_owner.tables@[class as int]@[j];
                    assert(table_lookup_spec(new_owner.tables@[class as int]@, pair.0) == Some(pair.1)) by {
                        let tbl_s = new_owner.tables@[class as int]@;
                        let k = pair.0;
                        assert(table_sorted(tbl_s));
                        let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == k;
                        if idx_j < j { assert(tbl_s[idx_j].0 < tbl_s[j].0); }
                        else if j < idx_j { assert(tbl_s[j].0 < tbl_s[idx_j].0); }
                    };
                    if pair.0 == at {
                        assert(pair.1 == Held::Shared(block));
                    } else {
                        assert(table_lookup_spec(pre_owner.tables@[class as int]@, pair.0) == Some(pair.1));
                        let pj = choose|m: int|
                            0 <= m < pre_owner.tables@[class as int]@.len()
                                && pre_owner.tables@[class as int]@[m].0 == pair.0;
                        assert(pre_owner.tables@[class as int]@[pj].1 == pair.1);
                    }
                } else if oi == oidx as int {
                    assert(new_owners[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                } else {
                    assert(new_owners[oi] == pre_owners[oi]);
                }
            };
        }
    };
}

/// Preserves block-dependent role invariants whenever existing live blocks remain live, preserve
/// non-empty validity, and preserve storage and `region_spec`.
pub(crate) proof fn lemma_blocks_meta_preserves_roles_inv(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    groups: Seq<Group>,
    copies: Seq<Vec<Copy>>,
)
    requires
        cache_entries_wf(cache, old_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, old_blocks),
        owners_priv_valid_wf(owners_vals, old_blocks),
        copies_valid_mem_wf(copies, old_blocks),
        new_blocks.len() >= old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& (old_blocks[bid].unwrap().valid.nonempty_spec()
                ==> new_blocks[bid].unwrap().valid.nonempty_spec())
            &&& (old_blocks[bid].unwrap().has_storage_spec()
                ==> new_blocks[bid].unwrap().has_storage_spec()
                    && new_blocks[bid].unwrap().region_spec() == old_blocks[bid].unwrap().region_spec())
        },
    ensures
        cache_entries_wf(cache, new_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, new_blocks),
        owners_priv_valid_wf(owners_vals, new_blocks),
        copies_valid_mem_wf(copies, new_blocks),
{
    assert(cache_entries_wf(cache, new_blocks)) by {
        assert forall|ci: int| 0 <= ci < cache.len() implies {
            let dev = (#[trigger] cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let dev = cache[ci].device@;
            assert forall|d: int| 0 <= d < dev.len() implies {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            } by {
                let bid = dev[d].0;
                assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
            };
            assert forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() implies {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
            by {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                assert((b1 as int) < old_blocks.len() && old_blocks[b1 as int].is_some());
                assert((b2 as int) < old_blocks.len() && old_blocks[b2 as int].is_some());
                assert(old_blocks[b1 as int].unwrap().region_spec()
                    != old_blocks[b2 as int].unwrap().region_spec());
            };
        };
    };
    assert(deferred_commits_wf(groups, owners_vals, owners_map, new_blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(owners_vals, owners_map, new_blocks, (#[trigger] groups[gi].deferred@[di]).1)
        by {
            assert(deferred_item_wf(owners_vals, owners_map, old_blocks, groups[gi].deferred@[di].1));
        };
    };
    assert(owners_priv_valid_wf(owners_vals, new_blocks)) by {
        assert forall|oi: int, cls: int, j: int|
            0 <= oi < owners_vals.len()
                && 0 <= cls < (#[trigger] owners_vals[oi]).tables@.len()
                && 0 <= j < (#[trigger] owners_vals[oi].tables@[cls])@.len()
        implies match (#[trigger] owners_vals[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < new_blocks.len()
                && new_blocks[bid as int].is_some()
                && new_blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        } by {
            match owners_vals[oi].tables@[cls]@[j].1 {
                Held::Private(bid) => {
                    assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
                }
                Held::Shared(_) => {}
            }
        };
    };
    assert(copies_valid_mem_wf(copies, new_blocks)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < new_blocks.len()
                        && new_blocks[cp.write as int].is_some()
                        && new_blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < new_blocks.len()
                    &&& new_blocks[cp.write as int].is_some()
                    &&& new_blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& new_blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        } by {
            let cp = copies[ti]@[ci];
            match cp.to {
                Target::Owner { key, .. } => {
                    if key.is_some() && !cp.fill {
                        assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                    }
                }
                Target::Import { .. } => {
                    assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                }
                _ => {}
            }
        };
    };
}

/// Clearing a block slot `id` whose 8-table `principal_refs` is 0 preserves all block-dependent
/// role invariants.
pub(crate) proof fn lemma_reclaim_last_preserves_roles_inv(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    sessions: Map<ClientId, u64>,
    id: BlockId,
)
    requires
        cache_entries_wf(cache, old_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, old_blocks),
        owners_priv_valid_wf(owners_vals, old_blocks),
        copies_valid_mem_wf(copies, old_blocks),
        imported_sources_wf(imported_keys, imported_vals, old_blocks, owners_map, sessions),
        principal_refs_fields(
            cache, owners_vals, groups, holds, borrows, placing, copies, imported_vals, id,
        ) == 0,
        new_blocks.len() == old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && bid != id as int ==>
            new_blocks[bid] == old_blocks[bid],
    ensures
        cache_entries_wf(cache, new_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, new_blocks),
        owners_priv_valid_wf(owners_vals, new_blocks),
        copies_valid_mem_wf(copies, new_blocks),
        imported_sources_wf(imported_keys, imported_vals, new_blocks, owners_map, sessions),
{
    assert(cache_entries_wf(cache, new_blocks)) by {
        assert forall|ci: int| 0 <= ci < cache.len() implies {
            let dev = (#[trigger] cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let dev = cache[ci].device@;
            assert forall|d: int| 0 <= d < dev.len() implies dev[d].0 != id by {
                if dev[d].0 == id {
                    lemma_seq_sum_at(dev, d, f_device_refs(id));
                    lemma_seq_sum_at(cache, ci, f_entry_refs(id));
                }
            };
        };
    };
    assert(deferred_commits_wf(groups, owners_vals, owners_map, new_blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(owners_vals, owners_map, new_blocks, (#[trigger] groups[gi].deferred@[di]).1)
        by {
            let d = groups[gi].deferred@[di].1;
            assert(deferred_item_wf(owners_vals, owners_map, old_blocks, d));
            match d {
                Deferred::Commit { block, .. } => {
                    if block == id {
                        lemma_seq_sum_at(groups[gi].deferred@, di, f_deferred_pair_refs(id));
                        lemma_seq_sum_at(groups, gi, f_group_refs(id));
                    }
                }
                _ => {}
            }
        };
    };
    assert(owners_priv_valid_wf(owners_vals, new_blocks)) by {
        assert forall|oi: int, cls: int, j: int|
            0 <= oi < owners_vals.len()
                && 0 <= cls < (#[trigger] owners_vals[oi]).tables@.len()
                && 0 <= j < (#[trigger] owners_vals[oi].tables@[cls])@.len()
        implies match (#[trigger] owners_vals[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < new_blocks.len()
                && new_blocks[bid as int].is_some()
                && new_blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        } by {
            match owners_vals[oi].tables@[cls]@[j].1 {
                Held::Private(bid) => {
                    if bid == id {
                        lemma_seq_sum_at(owners_vals[oi].tables@[cls]@, j, f_held_refs(id));
                        lemma_seq_sum_at(owners_vals[oi].tables@, cls, f_owner_table_refs(id));
                        lemma_seq_sum_at(owners_vals, oi, f_owner_refs(id));
                    }
                }
                Held::Shared(_) => {}
            }
        };
    };
    assert(copies_valid_mem_wf(copies, new_blocks)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < new_blocks.len()
                        && new_blocks[cp.write as int].is_some()
                        && new_blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < new_blocks.len()
                    &&& new_blocks[cp.write as int].is_some()
                    &&& new_blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& new_blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        } by {
            let cp = copies[ti]@[ci];
            if cp.write == id {
                lemma_seq_sum_at(copies[ti]@, ci, f_copy_refs(id));
                lemma_seq_sum_at(copies, ti, f_copy_list_refs(id));
            }
        };
    };
    assert(imported_sources_wf(imported_keys, imported_vals, new_blocks, owners_map, sessions)) by {
        reveal(imported_sources_wf);
        assert forall|i: int| 0 <= i < imported_keys.len() implies
            imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], new_blocks, owners_map, sessions)
        by {
            let key = imported_keys[i];
            let bid = imported_vals[i];
            assert(imported_entry_wf(key, bid, old_blocks, owners_map, sessions));
            if bid == id {
                lemma_seq_sum_at(imported_vals, i, f_bid_count(id));
            }
            assert(bid != id);
        };
    };
}

/// Reference-count half of removing one single-reference cache copy of `id` (the device copy at
/// `dev_at`, or the host copy when `dev_at` is `None`), possibly dropping the emptied entry by
/// swap-removal: the cache's reference moves into `post_gh`, so every block's
/// [`block_refs_ok_fields`] balance still holds.
pub(crate) proof fn lemma_cache_remove_single_ref_refs(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    mid_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    dev_at: Option<int>,
    empty: bool,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    post_gh: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, b),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        match dev_at {
            Some(at) => 0 <= at < pre_entry.device@.len()
                && pre_entry.device@[at].0 == id
                && new_entry.device@ =~= pre_entry.device@.remove(at)
                && new_entry.host == pre_entry.host,
            None => (exists|m: Option<u64>, t: Encoding| pre_entry.host == Some((id, m, t)))
                && new_entry.device@ =~= pre_entry.device@
                && new_entry.host.is_none(),
        },
        mid_cache =~= pre_cache.update(cidx, new_entry),
        empty ==> (
            new_entry.device@.len() == 0
                && new_entry.host.is_none()
                && post_cache =~= if cidx == mid_cache.len() - 1 {
                    mid_cache.drop_last()
                } else {
                    mid_cache.update(cidx, mid_cache.last()).drop_last()
                }
        ),
        !empty ==> post_cache =~= mid_cache,
        post_gh == held_inc(pre_gh, id, 1),
    ensures
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks, post_gh, post_cache, owners, groups, holds, borrows, placing, copies, imported, b),
{
    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
        blocks, post_gh, post_cache, owners, groups, holds, borrows, placing, copies, imported, b)
    by {
        assert(block_refs_ok_fields(blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, b));
        match dev_at {
            Some(at) => {
                lemma_seq_sum_remove(pre_entry.device@, at, f_device_refs(b));
            }
            None => {}
        }
        assert(entry_refs(pre_entry, b) == entry_refs(new_entry, b) + (if b == id { 1nat } else { 0nat }));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_refs(b));
        if empty {
            assert(entry_refs(new_entry, b) == 0);
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_refs(b));
        }
    };
}

/// Removing a single cache entry for a block with `refs == 1` preserves `roles_ok_fields`,
/// `cache_entries_wf`, and `fill_copies_cache_wf` (shared by `uncache_closed` and `cache_evict_at`).
pub(crate) proof fn lemma_cache_remove_single_ref_preserves_roles_inv(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    mid_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    dev_at: Option<int>,
    empty: bool,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    post_gh: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        block_refs_ok_fields(blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, id),
        (id as int) < blocks.len(),
        blocks[id as int].is_some(),
        blocks[id as int].unwrap().refs == 1,
        roles_ok_fields(pre_cache, owners, groups, holds, copies, imported, pre_gh, ghost_priv, ghost_commit),
        cache_entries_wf(pre_cache, blocks),
        fill_copies_cache_wf(copies, pre_cache),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        match dev_at {
            Some(at) => 0 <= at < pre_entry.device@.len()
                && pre_entry.device@[at].0 == id
                && new_entry.device@ =~= pre_entry.device@.remove(at)
                && new_entry.host == pre_entry.host,
            None => (exists|m: Option<u64>, t: Encoding| pre_entry.host == Some((id, m, t)))
                && new_entry.device@ =~= pre_entry.device@
                && new_entry.host.is_none(),
        },
        mid_cache =~= pre_cache.update(cidx, new_entry),
        empty ==> (
            new_entry.device@.len() == 0
                && new_entry.host.is_none()
                && post_cache =~= if cidx == mid_cache.len() - 1 {
                    mid_cache.drop_last()
                } else {
                    mid_cache.update(cidx, mid_cache.last()).drop_last()
                }
        ),
        !empty ==> post_cache =~= mid_cache,
        held_eq(post_gh, held_inc(pre_gh, id, 1)),
    ensures
        held_at(pre_gh, id) == 0,
        forall|bid: BlockId|
            seq_sum(post_cache, f_entry_device_refs(bid))
                + (if dev_at.is_some() && bid == id { 1nat } else { 0nat })
                == seq_sum(pre_cache, f_entry_device_refs(bid))
            && seq_sum(post_cache, f_entry_host_refs(bid))
                + (if dev_at.is_none() && bid == id { 1nat } else { 0nat })
                == seq_sum(pre_cache, f_entry_host_refs(bid)),
        roles_ok_fields(post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit),
        cache_entries_wf(post_cache, blocks),
        fill_copies_cache_wf(copies, post_cache),
{
    match dev_at {
        Some(at) => {
            lemma_seq_sum_at(pre_entry.device@, at, f_device_refs(id));
        }
        None => {}
    }
    lemma_seq_sum_at(pre_cache, cidx, f_entry_refs(id));
    lemma_subcounts_from_principal_refs(pre_cache, owners, groups, copies, id);
    assert(seq_sum(owners, f_owner_refs(id)) == 0);
    assert(seq_sum(holds, f_vec_bid_refs(id)) == 0);
    assert(seq_sum(copies, f_copy_list_refs(id)) == 0);
    assert(seq_sum(pre_cache, f_entry_refs(id)) == 1);

    assert forall|bid: BlockId|
        seq_sum(post_cache, f_entry_device_refs(bid))
            + (if dev_at.is_some() && bid == id { 1nat } else { 0nat })
            == seq_sum(pre_cache, f_entry_device_refs(bid))
        && seq_sum(post_cache, f_entry_host_refs(bid))
            + (if dev_at.is_none() && bid == id { 1nat } else { 0nat })
            == seq_sum(pre_cache, f_entry_host_refs(bid))
    by {
        match dev_at {
            Some(at) => {
                lemma_seq_sum_remove(pre_entry.device@, at, f_device_refs(bid));
            }
            None => {}
        }
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_device_refs(bid));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_host_refs(bid));
        if empty {
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_device_refs(bid));
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_host_refs(bid));
        }
    };

    assert(roles_ok_fields(post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit)) by {
        assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
            post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit, bid,
        ) by {
            assert(block_roles_ok_fields(
                pre_cache, owners, groups, holds, copies, imported, pre_gh, ghost_priv, ghost_commit, bid,
            ));
        };
    };

    assert(cache_entries_wf(post_cache, blocks)) by {
        assert forall|ci: int| 0 <= ci < post_cache.len() implies {
            let dev = (#[trigger] post_cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().valid.nonempty_spec()
                    && blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    blocks[b1 as int].unwrap().region_spec()
                        != blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let e = post_cache[ci];
            if !empty && ci == cidx {
                assert(e == new_entry);
                match dev_at {
                    Some(at) => {
                        let old_dev = pre_entry.device@;
                        assert(pre_cache[cidx] == pre_entry);
                        assert forall|d: int| 0 <= d < e.device@.len() implies {
                            let bid = (#[trigger] e.device@[d]).0;
                            (bid as int) < blocks.len()
                                && blocks[bid as int].is_some()
                                && blocks[bid as int].unwrap().valid.nonempty_spec()
                                && blocks[bid as int].unwrap().has_storage_spec()
                        } by {
                            let od = if d < at { d } else { d + 1 };
                            assert(e.device@[d] == old_dev[od]);
                        };
                        assert forall|d1: int, d2: int|
                            #![trigger e.device@[d1], e.device@[d2]]
                            0 <= d1 < d2 < e.device@.len() implies {
                                let b1 = e.device@[d1].0;
                                let b2 = e.device@[d2].0;
                                blocks[b1 as int].unwrap().region_spec()
                                    != blocks[b2 as int].unwrap().region_spec()
                            }
                        by {
                            let od1 = if d1 < at { d1 } else { d1 + 1 };
                            let od2 = if d2 < at { d2 } else { d2 + 1 };
                            assert(0 <= od1 < od2 < old_dev.len());
                            assert(e.device@[d1] == old_dev[od1]);
                            assert(e.device@[d2] == old_dev[od2]);
                        };
                    }
                    None => {
                        assert(pre_cache[cidx] == pre_entry);
                        assert(e.device@ =~= pre_entry.device@);
                    }
                }
            } else if empty && ci == cidx {
                assert(e == pre_cache[pre_cache.len() - 1]);
            } else {
                assert(e == pre_cache[ci]);
            }
        };
    };

    assert(fill_copies_cache_wf(copies, post_cache)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(post_cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(post_cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies[ti]@.len()
                            ==> (#[trigger] copies[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        } by {
            let cp = copies[ti]@[ci];
            if cp.write == id {
                lemma_seq_sum_at(copies[ti]@, ci, f_copy_refs(id));
                lemma_seq_sum_at(copies, ti, f_copy_list_refs(id));
            }
        };
    };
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

/// Non-increasing region units across a transition that does not grow any region.
pub(crate) open spec fn regions_units_le(pre: Seq<Region>, post: Seq<Region>) -> bool {
    &&& post.len() == pre.len()
    &&& forall|r: int| 0 <= r < pre.len() ==> post[r].units_spec() <= pre[r].units_spec()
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
    pub(crate) completions: FifoQueue<(QueueId, RequestId, Completion)>,
    /// The tasks to start and the tasks to stop.
    pub(crate) started: FifoQueue<(QueueId, RequestId)>,
    pub(crate) stopped: FifoQueue<(QueueId, RequestId)>,
    /// The host copies each move of the KV program holds while it reads them.
    pub(crate) holds: DenseMap<u64, Vec<BlockId>>,
    /// The lent owners, each with the end of its lease and the number, in its session, of the
    /// queue pair whose `Lend` took effect, which the lend's end is told to
    /// ([`Completion::Returned`]).
    pub(crate) lends: DenseMap<(ClientId, OwnerId), (u64, u16)>,
    /// What each import keeps until its task starts and ends.
    pub(crate) imports: DenseMap<(QueueId, RequestId), lends::Import>,
    /// Session-scoped cross-layout import deduplication index: maps an immutable source block
    /// imported into `(dst_client, dst_group, dst_class)` to its target [`BlockId`] without
    /// touching `self.cache`.
    pub(crate) imported_sources: DenseMap<ImportSourceKey, BlockId>,
    /// O(1) reverse index of [`Self::imported_sources`], mapping each indexed [`BlockId`] back
    /// to its unique [`ImportSourceKey`] (guaranteed unique by `imp <= 1`).
    pub(crate) imported_by_block: DenseMap<BlockId, ImportSourceKey>,
    /// Monotonic counter assigning each newly created [`Block`] a unique `uid` (`>= 1`).
    pub(crate) next_block_uid: u64,
    /// The blocks of a lend another host's Storage Server borrowed.
    pub(crate) borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,

    /// Handoff span lifecycle events produced by the machine for the backend to emit.
    pub(crate) spans: FifoQueue<SpanEvent>,
    /// Per ledger identity `(owner_queue, tag)`, the ledger of its arenas and allocator questions.
    pub(crate) ledgers: DenseMap<LedgerId, Arenas>,
    /// Ledgers that recorded a retirement since the last [`Self::return_due`] flush (`S9-006`).
    pub(crate) dirty_ledgers: DenseMap<LedgerId, ()>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub(crate) placing: DenseMap<u64, Placing>,
    /// The paged block that holds each place `(arena, offset)` placed for it.
    pub(crate) places: DenseMap<(u32, u64), u64>,
    /// The number of the next page set.
    pub(crate) next_set: usize,
    /// Peer-space quota ranges `(borrower_region, lender_space, offset, bytes)` borrowed by a
    /// dual-arena region so `(arena_rw, arena_ro)` share one physical budget and return
    /// exact original byte intervals on shrink or close.
    pub(crate) dual_borrowed: Vec<(u8, u8, u64, u64)>,
    /// Units past `reserved` mapped by each open session `(client, region)` for device regions.
    pub(crate) mapped: DenseMap<(ClientId, u8), u32>,
    /// Transient retry map for committed blocks whose publish relocation to `arena_ro` found no
    /// room and waits for `arena_ro` to grow or free pages, keyed by `(block, page_index, arena)`
    /// for O(1) lookup, update, deduplication, and removal.
    pub(crate) unpublished: DenseMap<UnpublishedKey, UnpublishedItem>,
    /// The allocators' questions, moves, freed places and refusals, for the backend.
    pub(crate) asked: FifoQueue<Output>,
    /// Control responses queued by the [`crate::Machine`] interface.
    pub(crate) responses_out: FifoQueue<Output>,
    /// The trace id of each import's request.
    pub(crate) traces: DenseMap<(QueueId, RequestId), u64>,
    /// Active bounded-step O(N) maintenance item being advanced across [`Self::step_maintenance`]
    /// slices, if any.
    pub(crate) active_maintenance: Option<maintenance::Maintenance>,
    /// FIFO queue of pending bounded-step O(N) maintenance items (`List`, shrinking `Resize`,
    /// batch `Evict`, `CommitUpdate`, `RollBack`, `EvictRegion`).
    pub(crate) pending_maintenance: FifoQueue<maintenance::Maintenance>,
    /// Zero-cost ghost ledger of block references temporarily held in local variables during
    /// multi-step transitions (always empty at public boundaries, enforced by [`Self::safe_inv`]).
    #[allow(dead_code)]
    pub(crate) ghost_held: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight private destination ownership (freshly allocated blocks
    /// or popped private copy targets; always empty at public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_priv: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight waiting `Deferred::Commit` tokens (always empty at
    /// public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_commit: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost marker naming the session currently being torn down between group removal
    /// and owner removal inside `close` (always `None` at public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_closing: Ghost<Option<ClientId>>,
}

impl BufferPool {
    /// Spec accessor for the host monotonic clock (`self.now`).
    pub open(crate) spec fn now_spec(&self) -> u64 {
        self.now
    }

    /// Spec accessor for the per-client session epochs (`self.sessions`).
    pub open(crate) spec fn sessions_spec(&self) -> DenseMap<ClientId, u64> {
        self.sessions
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
        &&& self.imported_sources.wf()
        &&& imported_by_block_wf(
            self.imported_sources.map_view(),
            self.imported_by_block,
        )
        &&& self.borrows.wf()
        &&& self.traces.wf()
        &&& self.completions.wf()
        &&& self.started.wf()
        &&& self.stopped.wf()
        &&& self.spans.wf()
        &&& self.responses_out.wf()
        &&& self.ledgers.wf()
        &&& forall|q: LedgerId| #[trigger] self.ledgers.dom_spec().contains(q) ==> self.ledgers.map_view()[q].wf()
        &&& dirty_ledgers_wf(self.dirty_ledgers)
        &&& immutable_partners_wf(self.regions@, self.groups.vals_spec())
        &&& self.placing.wf()
        &&& self.places.wf()
        &&& self.mapped.wf()
        &&& self.unpublished.wf()
        &&& self.asked.wf()
        &&& pending_maintenance_wf(self.pending_maintenance)
    }

    /// Exact 8-table principal reference count for `bid`.
    pub open(crate) spec fn principal_refs(&self, bid: BlockId) -> nat {
        principal_refs_fields(
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
            bid,
        )
    }

    /// Exact 8-table reference-count balance across every `BlockId` (including in-flight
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
            self.imported_sources.vals_spec(),
        )
    }

    /// Concrete P1 (Isolation) and P2 (Integrity) role exclusivity, cache entry well-formedness,
    /// deferred commit isolation, slot-copy uniqueness, fill-copy cache targeting, and memory bounds.
    pub open(crate) spec fn roles_inv(&self) -> bool {
        &&& roles_ok_fields(
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
            self.ghost_held@,
            self.ghost_priv@,
            self.ghost_commit@,
        )
        &&& cache_entries_wf(self.cache.vals_spec(), self.blocks@)
        &&& deferred_commits_wf(
            self.groups.vals_spec(),
            self.owners.vals_spec(),
            self.owners.map_view(),
            self.blocks@,
        )
        &&& slot_copies_wf(self.copies.map_view(), self.owners.map_view())
        &&& fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())
        &&& owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)
        &&& copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)
        &&& memories_indices_wf(self.groups.vals_spec(), self.regions@)
        &&& sessions_meta_wf(
            self.sessions.map_view(),
            self.trial.map_view(),
            self.groups.map_view(),
            self.owners.map_view(),
            self.copies.map_view(),
            self.imports.dom_spec(),
            self.ghost_closing@,
        )
        &&& pins_visible_wf(self.owners.map_view(), self.cache.map_view(), self.sessions.map_view())
        &&& fills_visible_wf(self.copies.map_view(), self.cache.map_view(), self.sessions.map_view())
        &&& imported_sources_wf(
            self.imported_sources.keys_spec(),
            self.imported_sources.vals_spec(),
            self.blocks@,
            self.owners.map_view(),
            self.sessions.map_view(),
        )
    }

    /// No session is part-way through `close` (between the removal of its groups and of its
    /// owners); holds at every public boundary, as part of [`Self::safe_inv`].
    pub open(crate) spec fn closing_idle(&self) -> bool {
        self.ghost_closing@ is None
    }

    /// No open session belongs to engine epoch `epoch`.
    pub open(crate) spec fn epoch_unopened(&self, epoch: u64) -> bool {
        forall|c: ClientId|
            #[trigger] self.sessions.dom_spec().contains(c) ==> self.sessions.map_view()[c] != epoch
    }

    /// Core verified inductive invariant of [`BufferPool`]: structural well-formedness, exact
    /// 8-table refcount balance, full region unit coverage (`free ∪ held == member`), and P1/P2
    /// role isolation and integrity.
    pub open(crate) spec fn inv(&self) -> bool {
        &&& self.struct_inv()
        &&& self.refs_balanced()
        &&& regions_covered(self.regions@, self.blocks@)
        &&& self.roles_inv()
    }

    /// Quiescent public safety invariant enforced across every external [`BufferPool`] and
    /// [`crate::Machine`] boundary: `self.inv()` with zero unattached in-flight ghost tokens
    /// and no session mid-teardown (so every live owner belongs to a live group).
    pub open(crate) spec fn safe_inv(&self) -> bool {
        &&& self.inv()
        &&& self.closing_idle()
        &&& ghost_held_empty_map(self.ghost_held@)
        &&& ghost_held_empty_map(self.ghost_priv@)
        &&& ghost_held_empty_map(self.ghost_commit@)
    }

    /// Helper lemma: any `bid` with `principal_refs(bid) + held_at(ghost_held, bid) > 0` is a live
    /// arena block.
    pub(crate) proof fn lemma_held_is_live(&self, bid: BlockId)
        requires
            self.refs_balanced(),
            self.principal_refs(bid) + held_at(self.ghost_held@, bid) > 0,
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
            self.imported_sources.vals_spec(),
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
            completions: FifoQueue::new(),
            started: FifoQueue::new(),
            stopped: FifoQueue::new(),
            holds: DenseMap::new(),
            lends: DenseMap::new(),
            imports: DenseMap::new(),
            imported_sources: DenseMap::new(),
            imported_by_block: DenseMap::new(),
            next_block_uid: 1,
            borrows: DenseMap::new(),
            spans: FifoQueue::new(),
            responses_out: FifoQueue::new(),
            traces: DenseMap::new(),
            ledgers: DenseMap::new(),
            dirty_ledgers: DenseMap::new(),
            placing: DenseMap::new(),
            places: DenseMap::new(),
            next_set: 0,
            dual_borrowed: Vec::new(),
            mapped: DenseMap::new(),
            unpublished: DenseMap::new(),
            asked: FifoQueue::new(),
            active_maintenance: None,
            pending_maintenance: FifoQueue::new(),
            ghost_held: Ghost(held_empty()),
            ghost_priv: Ghost(held_empty()),
            ghost_commit: Ghost(held_empty()),
            ghost_closing: Ghost(None),
        };
        proof {
            // An empty pool has no cache entries, so no device copy to check.
            reveal(pins_visible_wf);
            reveal(fills_visible_wf);
            reveal(imported_sources_wf);
            reveal(imported_by_block_wf);
            reveal(pending_maintenance_wf);
            reveal(dirty_ledgers_wf);
            reveal(immutable_partners_wf);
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

    /// Spec form of [`Self::block_region`].
    pub(crate) open spec fn block_region_spec(&self, id: BlockId) -> u8 {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.region_spec(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_region(&self, id: BlockId) -> (res: u8)
        ensures
            res == self.block_region_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.region(),
                None => 0,
            }
        } else {
            0
        }
    }

    /// The representation a block's bytes hold ([`Block::encoding`]); zero for no live block.
    pub(crate) fn block_encoding(&self, id: BlockId) -> Encoding {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.encoding,
                None => ([0u8; 32], [0u8; 32]),
            }
        } else {
            ([0u8; 32], [0u8; 32])
        }
    }

    /// The key a block is cached under ([`Block::cached`]); `None` for no live block, or one no
    /// cache entry holds.
    pub(crate) fn block_key(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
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
    pub(crate) fn block_page_set(&self, id: BlockId) -> Option<(LedgerId, usize)> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => Some(((paged.ledger, paged.tag), paged.set)),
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
                Some(lidx) => self.ledgers.val_at(lidx).isolated(set, queue),
                None => false,
            },
            None => false,
        }
    }

    /// The tables, or a copy, of queue pair `queue` name the pages of block `id` (a pin of its
    /// key, or a clone that reads it): when the block is paged and `queue` does not hold its
    /// ledger's lease, `queue` names its page set, which fixes it until `queue`'s session closes
    /// ([`arena::Input::Pin`]).
    pub(crate) fn pin_pages(&mut self, queue: QueueId, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions == old(self).sessions,
            final(self).imports.dom_spec().subset_of(old(self).imports.dom_spec()),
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

    /// Spec form of [`Self::block_valid`].
    pub(crate) open spec fn block_valid_spec(&self, id: BlockId) -> Validity {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    pub(crate) fn block_valid(&self, id: BlockId) -> (res: Validity)
        ensures
            res == self.block_valid_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    /// Whether block `id` is live and committed ([`Block::committed`]).
    pub(crate) fn block_committed(&self, id: BlockId) -> (res: bool)
        ensures
            res == ((id as int) < self.blocks@.len() && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().committed),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.committed,
                None => false,
            }
        } else {
            false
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
    pub(crate) fn block_committable(&self, id: BlockId) -> (res: bool)
        ensures
            res ==> (id as int) < self.blocks@.len()
                && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().has_storage_spec(),
    {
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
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
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                        && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ));
                    };
                    lemma_roles_ok_ghost_held_monotone(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                    );
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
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
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.blocks@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.groups.vals_spec(),
                    self.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.blocks@,
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.owners.map_view(),
                    self.sessions.map_view(),
                );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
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
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.blocks@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.groups.vals_spec(),
                    self.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.blocks@,
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.owners.map_view(),
                    self.sessions.map_view(),
                );
            }
        }
    }

    /// Updates `valid` of a live arena block (clearing validity is allowed only when the block
    /// is an uncached private in-flight write or a host-cached block).
    pub(crate) fn set_block_valid(&mut self, id: BlockId, valid: Validity)
        requires
            old(self).inv(),
            ((id as int) < old(self).blocks@.len()
                && old(self).blocks@[id as int].is_some()
                && old(self).blocks@[id as int].unwrap().valid.nonempty_spec()
                && !valid.nonempty_spec())
                ==> (held_at(old(self).ghost_priv@, id) >= 1
                    || seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(id)) == 1),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
            ((id as int) < final(self).blocks@.len() && final(self).blocks@[id as int].is_some())
                ==> final(self).blocks@[id as int].unwrap().valid == valid,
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
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                };
                if valid.nonempty_spec()
                    || pre_blocks[id as int].is_none()
                    || !pre_blocks[id as int].unwrap().valid.nonempty_spec()
                {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                } else {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        id,
                    ));
                    assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                        assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                            let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                            &&& forall|d: int| 0 <= d < dev.len() ==> {
                                let bid = (#[trigger] dev[d]).0;
                                (bid as int) < self.blocks@.len()
                                    && self.blocks@[bid as int].is_some()
                                    && self.blocks@[bid as int].unwrap().valid.nonempty_spec()
                                    && self.blocks@[bid as int].unwrap().has_storage_spec()
                            }
                            &&& forall|d1: int, d2: int|
                                #![trigger dev[d1], dev[d2]]
                                0 <= d1 < d2 < dev.len() ==> {
                                    let b1 = dev[d1].0;
                                    let b2 = dev[d2].0;
                                    self.blocks@[b1 as int].unwrap().region_spec()
                                        != self.blocks@[b2 as int].unwrap().region_spec()
                                }
                        } by {
                            let dev = self.cache.vals_spec()[ci].device@;
                            assert forall|d: int| 0 <= d < dev.len() implies dev[d].0 != id by {
                                if dev[d].0 == id {
                                    lemma_seq_sum_at(dev, d, f_device_refs(id));
                                    lemma_seq_sum_at(self.cache.vals_spec(), ci, f_entry_device_refs(id));
                                }
                            };
                        };
                    };
                    assert(deferred_commits_wf(
                        self.groups.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                    )) by {
                        assert forall|gi: int, di: int|
                            0 <= gi < self.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                        implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                        ) by {
                            let d = self.groups.vals_spec()[gi].deferred@[di].1;
                            assert(deferred_item_wf(self.owners.vals_spec(), self.owners.map_view(), pre_blocks, d));
                            match d {
                                Deferred::Commit { block, .. } => {
                                    if block == id {
                                        lemma_seq_sum_at(
                                            self.groups.vals_spec()[gi].deferred@,
                                            di,
                                            f_deferred_pair_commit_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.groups.vals_spec(),
                                            gi,
                                            f_group_commit_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                        assert forall|oi: int, cls: int, j: int|
                            0 <= oi < self.owners.vals_spec().len()
                                && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                                && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                        implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                            Held::Private(bid) => (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        } by {
                            match self.owners.vals_spec()[oi].tables@[cls]@[j].1 {
                                Held::Private(bid) => {
                                    if bid == id {
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec()[oi].tables@[cls]@,
                                            j,
                                            f_held_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec()[oi].tables@,
                                            cls,
                                            f_owner_table_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec(),
                                            oi,
                                            f_owner_priv_refs(id),
                                        );
                                    }
                                }
                                Held::Shared(_) => {}
                            }
                        };
                    };
                    assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                        assert forall|ti: int, ci: int|
                            0 <= ti < self.copies.vals_spec().len()
                                && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                        implies {
                            let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                            match cp.to {
                                Target::Owner { key, .. } => {
                                    &&& cp.memory.0 != 0
                                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                        && self.blocks@[cp.write as int].is_some()
                                        && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                                }
                                Target::Import { .. } => {
                                    &&& (cp.write as int) < self.blocks@.len()
                                    && self.blocks@[cp.write as int].is_some()
                                    && self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                                    && self.blocks@[cp.write as int].unwrap().has_storage_spec()
                                }
                                _ => true,
                            }
                        } by {
                            let cp = self.copies.vals_spec()[ti]@[ci];
                            match cp.to {
                                Target::Import { .. } => {
                                    if cp.write == id {
                                        assert(!cp.fill);
                                        lemma_seq_sum_at(
                                            self.copies.vals_spec()[ti]@,
                                            ci,
                                            f_copy_priv_write_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.copies.vals_spec(),
                                            ti,
                                            f_copy_list_priv_write_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(imported_sources_wf(
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.blocks@,
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    )) by {
                        reveal(imported_sources_wf);
                        self.imported_sources.lemma_wf_lens();
                        assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                            imported_entry_wf(
                                #[trigger] self.imported_sources.keys_spec()[i],
                                self.imported_sources.vals_spec()[i],
                                self.blocks@,
                                self.owners.map_view(),
                                self.sessions.map_view(),
                            )
                        by {
                            let key = self.imported_sources.keys_spec()[i];
                            let bid = self.imported_sources.vals_spec()[i];
                            assert(imported_entry_wf(
                                key,
                                bid,
                                pre_blocks,
                                self.owners.map_view(),
                                self.sessions.map_view(),
                            ));
                            if bid == id {
                                lemma_seq_sum_at(self.imported_sources.vals_spec(), i, f_bid_count(id));
                            }
                            assert(bid != id);
                        };
                    };
                }
            }
        }
    }

    /// Updates `cached` of a live arena block (requires only `struct_inv` so `recount` may call it).
    pub(crate) fn set_block_cached(&mut self, id: BlockId, cached: Option<Key>)
        requires
            old(self).struct_inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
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
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Marks a live arena block committed ([`Block::committed`]): a commit left it with its owner
    /// as a duplicate of a cached key, its bytes final.
    pub(crate) fn set_block_committed(&mut self, id: BlockId)
        requires
            old(self).struct_inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).same_but_blocks(&*old(self)),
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            (id as int) < final(self).blocks@.len() && final(self).blocks@[id as int].is_some()
                ==> final(self).blocks@[id as int].unwrap().committed,
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                    &&& final(self).blocks@[b].unwrap().encoding == old(self).blocks@[b].unwrap().encoding
                    &&& final(self).blocks@[b].unwrap().cached == old(self).blocks@[b].unwrap().cached
                    &&& final(self).blocks@[b].unwrap().owned == old(self).blocks@[b].unwrap().owned
                    &&& final(self).blocks@[b].unwrap().class == old(self).blocks@[b].unwrap().class
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.committed = true;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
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
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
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
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).struct_inv(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            (id as int) < old(self).blocks@.len() ==> match old(self).blocks@[id as int] {
                Some(ob) => final(self).blocks@[id as int].is_some()
                    && final(self).blocks@[id as int].unwrap().refs == refs
                    && final(self).blocks@[id as int].unwrap().valid == ob.valid
                    && final(self).blocks@[id as int].unwrap().runs@ == ob.runs@
                    && final(self).blocks@[id as int].unwrap().paged == ob.paged,
                None => final(self).blocks@[id as int].is_none(),
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = refs;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Allocates a free slot in `self.blocks` (reusing `self.free_blocks` when possible)
    /// and stores `block` into it, adding `block.refs` temporary ghost references and `1`
    /// in-flight private destination token for the new id.
    fn insert_arena_block(&mut self, block: Block) -> (id: BlockId)
        requires
            old(self).struct_inv(),
            old(self).refs_balanced(),
            regions_covered_except(old(self).regions@, old(self).blocks@, block.runs@),
            old(self).roles_inv(),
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
            held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int] == Some(block),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let mut reused: Option<BlockId> = None;
        while self.free_blocks.len() > 0
            invariant_except_break
                reused.is_none(),
            invariant
                self.struct_inv(),
                self.refs_balanced(),
                regions_covered_except(self.regions@, self.blocks@, block.runs@),
                self.roles_inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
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
        let ghost pre_gp = self.ghost_priv@;
        let ghost bref = block.refs;
        let id = match reused {
            Some(slot) => {
                self.blocks.set(slot, Some(block));
                slot
            }
            None => {
                let id = self.blocks.len();
                self.blocks.push(Some(block));
                id
            }
        };
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, id, bref as nat));
            self.ghost_priv = Ghost(held_inc(pre_gp, id, 1));
            assert(regions_covered(self.regions@, self.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if runs_hold_unit(block.runs@, r as u8, u) {
                        assert(self.blocks@[id as int] == Some(block));
                    } else {
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(bid != id as int);
                        assert(self.blocks@[bid] == old_blocks[bid]);
                    }
                };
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    bid,
                ));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    bid,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        bid,
                    ));
                    if bid == id {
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
                            self.imported_sources.vals_spec(),
                            id,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            id,
                        );
                    }
                };
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.blocks@,
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.owners.map_view(),
                self.sessions.map_view(),
            );
        }
        id
    }

    /// Takes `size` contiguous units from `region` and allocates a new block in the arena.
    pub(crate) fn take_and_alloc_block(
        &mut self,
        region: u8,
        class: u8,
        encoding: Encoding,
        size: u32,
        valid: Validity,
        owned: u32,
    ) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(id) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                    &&& held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1))
                    &&& (id as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[id as int].is_some()
                    &&& final(self).blocks@[id as int].unwrap().valid == valid
                    &&& final(self).blocks@[id as int].unwrap().has_storage_spec()
                }
                None => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_priv@ == old(self).ghost_priv@
                }
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || size == 0 {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take(size) {
            Some(r) => r,
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return None;
            }
        };
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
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
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let block = Block::new(Some(class), runs, encoding, valid, owned, 1, uid);
        proof {
            assert(block.wf(self.regions@));
            assert(regions_covered_except(self.regions@, self.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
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
                Some((id, _)) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                    &&& held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1))
                    &&& (id as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[id as int].is_some()
                }
                None => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_priv@ == old(self).ghost_priv@
                }
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let r_idx = slots as usize;
        if r_idx >= self.regions.len() {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take_row() {
            Some(r) => r,
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return None;
            }
        };
        let slot_unit = run.first();
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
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
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let block = Block::new(None, runs, ([0u8; 32], [0u8; 32]), Validity::Everywhere, 1, 1, uid);
        proof {
            assert(block.wf(self.regions@));
            assert(regions_covered_except(self.regions@, self.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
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
    #[verifier::spinoff_prover]
    pub(crate) fn take_and_append_run(&mut self, id: BlockId, region: u8, size: u32) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return false;
            }
        };
        let mut slot = self.blocks[id].take();
        if let Some(mut b) = slot {
            b.runs.push(run);
            slot = Some(b);
        }
        self.blocks.set(id, slot);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
            assert(regions_covered(self.regions@, self.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        let new_b = self.blocks@[id as int].unwrap();
                        assert(new_b.runs@[new_b.runs@.len() - 1] == run);
                        assert(runs_hold_unit(new_b.runs@, r as u8, u));
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(self.blocks@[bid].is_some());
                        if bid == id as int {
                            let k = choose|k: int|
                                0 <= k < old_blocks[bid].unwrap().runs@.len()
                                    && (#[trigger] old_blocks[bid].unwrap().runs@[k]).region == r as u8
                                    && old_blocks[bid].unwrap().runs@[k].unit_set().contains(u);
                            assert(self.blocks@[bid].unwrap().runs@[k] == old_blocks[bid].unwrap().runs@[k]);
                        }
                    }
                };
            };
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    bid,
                ));
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.blocks@,
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.owners.map_view(),
                self.sessions.map_view(),
            );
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
    #[verifier::spinoff_prover]
    pub(crate) fn reclaim(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
            held_at(old(self).ghost_priv@, id) < held_at(old(self).ghost_held@, id),
            held_at(old(self).ghost_commit@, id) < held_at(old(self).ghost_held@, id),
        ensures
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).blocks@.len()
                &&& final(self).blocks@[b as int].is_some()
                &&& old(self).blocks@[b as int].is_some()
                &&& final(self).blocks@[b as int].unwrap().valid == old(self).blocks@[b as int].unwrap().valid
                &&& final(self).blocks@[b as int].unwrap().runs@ == old(self).blocks@[b as int].unwrap().runs@
                &&& final(self).blocks@[b as int].unwrap().paged == old(self).blocks@[b as int].unwrap().paged
                &&& seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b))
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                    && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                    (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                    && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                    (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
                };
            }
            // The holder left was the cache (in a closed region) or a stale import-dedup entry:
            // let go of that last reference too so the block frees immediately.
            if refs != 2 || (!self.uncache_closed(id) && !self.unimport_stale(id)) {
                return;
            }
        }
        // Last reference: its runs go back to their regions, its pages to their ledger.
        self.reclaim_last(id);
        proof {
            assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
            by {
                self.lemma_held_is_live(b);
            };
        }
    }

    /// Reclaims the final reference to live block `id` (`refs == 1`): clears its slot,
    /// returns its runs to their regions (and closed regions to quota), and releases its pages.
    fn reclaim_last(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
            held_at(old(self).ghost_priv@, id) < held_at(old(self).ghost_held@, id),
            held_at(old(self).ghost_commit@, id) < held_at(old(self).ghost_held@, id),
            (id as int) < old(self).blocks@.len(),
            old(self).blocks@[id as int].is_some(),
            old(self).blocks@[id as int].unwrap().refs == 1,
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            held_at(final(self).ghost_held@, id) == 0,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).cache == old(self).cache,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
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
                self.imported_sources.vals_spec(),
                id,
            ));
            assert(held_at(pre_gh, id) >= 1);
            assert(pre_blocks[id as int].is_some() && pre_blocks[id as int].unwrap().refs == 1);
            assert(self.principal_refs(id) == 0 && held_at(pre_gh, id) == 1);
        }
        let taken = crate::collections::vec_replace(&mut self.blocks, id, None);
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    bid,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
            lemma_roles_ok_ghost_held_monotone(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            );
            lemma_reclaim_last_preserves_roles_inv(
                pre_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.sessions.map_view(),
                id,
            );
        }
        let block = match taken {
            Some(b) => b,
            None => return,
        };
        let is_row = block.class.is_none();
        let paged = block.paged;
        let runs = block.runs;
        proof {
            assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
            assert(regions_covered_except(self.regions@, self.blocks@, runs@.subrange(0, runs@.len() as int))) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(runs@.subrange(0, runs@.len() as int), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    let bid = choose|bid: int|
                        0 <= bid < pre_blocks.len()
                            && (#[trigger] pre_blocks[bid]).is_some()
                            && runs_hold_unit(pre_blocks[bid].unwrap().runs@, r as u8, u);
                    if bid == id as int {
                        assert(pre_blocks[bid].unwrap().runs@ == runs@);
                    } else {
                        assert(self.blocks@[bid] == pre_blocks[bid]);
                    }
                };
            };
        }
        let mut i: usize = 0;
        while i < runs.len()
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.struct_inv(),
                self.refs_balanced(),
                regions_covered_except(self.regions@, self.blocks@, runs@.subrange(i as int, runs@.len() as int)),
                self.roles_inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.cache == old(self).cache,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < self.blocks@.len() && b != id as int ==>
                    self.blocks@[b] == old(self).blocks@[b],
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
                lemma_immutable_partners_wf_frame(prev_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                assert(self.regions@[r_idx as int].free_set()
                    =~= prev_regions[r_idx as int].free_set().union(run.unit_set()));
                assert(self.regions@[r_idx as int].outside_set()
                    =~= prev_regions[r_idx as int].outside_set());
                assert(regions_covered_except(
                    self.regions@,
                    self.blocks@,
                    runs@.subrange(i as int + 1, runs@.len() as int),
                )) by {
                    assert forall|r: int, u: int|
                        0 <= r < self.regions@.len()
                            && (#[trigger] self.regions@[r].member_set().contains(u))
                            && !self.regions@[r].free_set().contains(u)
                        implies (
                            runs_hold_unit(runs@.subrange(i as int + 1, runs@.len() as int), r as u8, u)
                            || exists|bid: int|
                                0 <= bid < self.blocks@.len()
                                    && (#[trigger] self.blocks@[bid]).is_some()
                                    && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                        )
                    by {
                        assert(prev_regions[r].member_set().contains(u));
                        assert(!prev_regions[r].free_set().contains(u));
                        if runs_hold_unit(runs@.subrange(i as int, runs@.len() as int), r as u8, u) {
                            let k = choose|k: int|
                                0 <= k < runs@.subrange(i as int, runs@.len() as int).len()
                                    && (#[trigger] runs@.subrange(i as int, runs@.len() as int)[k]).region == r as u8
                                    && runs@.subrange(i as int, runs@.len() as int)[k].unit_set().contains(u);
                            if k == 0 {
                                assert(runs@.subrange(i as int, runs@.len() as int)[0] == run);
                                assert(r == r_idx as int && run.unit_set().contains(u));
                                assert(self.regions@[r_idx as int].free_set().contains(u));
                            } else {
                                assert(runs@.subrange(i as int + 1, runs@.len() as int)[k - 1]
                                    == runs@.subrange(i as int, runs@.len() as int)[k]);
                            }
                        }
                    };
                };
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
        proof {
            assert(runs@.subrange(runs@.len() as int, runs@.len() as int) =~= Seq::<Run>::empty());
            assert(regions_covered(self.regions@, self.blocks@));
        }
        // The units returned to a closed region leave it, their bytes back in its quota.
        let mut j: usize = 0;
        while j < runs.len()
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.cache == old(self).cache,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < self.blocks@.len() && b != id as int ==>
                    self.blocks@[b] == old(self).blocks@[b],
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
    #[verifier::spinoff_prover]
    fn uncache_closed(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            res ==> forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            res ==> (
                held_at(old(self).ghost_held@, id) == 0
                && held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                && (id as int) < final(self).blocks@.len()
                && final(self).blocks@[id as int].is_some()
                && final(self).blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self).ghost_held@ == old(self).ghost_held@
                && final(self).cache == old(self).cache,
            forall|b: BlockId| b != id ==>
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if self.block_refs(id) != 1 {
            return false;
        }
        let key = match self.block_cached(id) {
            Some(key) => key,
            None => return false,
        };
        if !self.block_in_closed_region(id) {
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
                self.imported_sources == old(self).imported_sources,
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
        // The cache's copy of `id` is the block's only reference: it leaves the cache (the
        // entry has that copy, so the eviction always finds it).
        if self.cache_evict_at(cidx, dev_at).is_none() {
            return false;
        }
        self.set_block_cached(id, None);
        true
    }

    /// A paged block of class `class`, valid in `valid`, whose pages `paged` names: held by the
    /// owner's table and by its placement (`refs == 2`), private to the owner.
    pub(crate) fn alloc_paged_block(
        &mut self,
        class: u8,
        encoding: Encoding,
        valid: Validity,
        paged: PageTable,
    ) -> (id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 2)),
            held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int].is_some(),
            final(self).blocks@[id as int].unwrap().valid == valid,
            final(self).blocks@[id as int].unwrap().has_storage_spec(),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let mut block = Block::new(Some(class), Vec::new(), encoding, valid, 1, 2, uid);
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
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
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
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
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups == old(self).groups,
                    self.owners == old(self).owners,
                    self.copies == old(self).copies,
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
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            grown <= count,
            (region as int) < old(self).regions@.len() ==>
                final(self).regions@[region as int].units_spec() as int
                    == old(self).regions@[region as int].units_spec() as int + grown as int,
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
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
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

    /// Grows dual-arena region `region` by up to `count` units by borrowing whole units from the
    /// high end of its partner `peer`'s space quota (so sequential low-end growth of `peer` never
    /// collides) and recording exact borrowed intervals in `self.dual_borrowed` for LIFO return.
    pub(crate) fn grow_dual_from_peer(&mut self, region: u8, peer: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
            grown <= count,
            (region as int) < old(self).regions@.len() ==>
                final(self).regions@[region as int].units_spec() as int
                    == old(self).regions@[region as int].units_spec() as int + grown as int,
    {
        let r_idx = region as usize;
        let p_idx = peer as usize;
        if r_idx >= self.regions.len() || p_idx >= self.regions.len() || r_idx == p_idx || count == 0 {
            return 0;
        }
        let r_space = self.regions[r_idx].space;
        let p_space = self.regions[p_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let span = self.regions[r_idx].span();
        if r_space == p_space
            || unit_bytes == 0
            || self.regions[p_idx].unit_bytes != unit_bytes
            || (p_space as usize) >= self.quota.len()
            || (span.1 as u64) > u64::MAX / unit_bytes
        {
            return 0;
        }
        let cap_units = sat_sub_u32(sat_sub_u32(span.1, span.0), self.regions[r_idx].units());
        let want = if count < cap_units { count } else { cap_units };
        if want == 0 {
            return 0;
        }
        proof {
            assert((span.1 as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                requires
                    unit_bytes > 0,
                    (span.1 as u64) <= u64::MAX / unit_bytes;
        }
        let mut peer_ranges: Vec<(u64, u64)> = Vec::new();
        self.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        let (borrowed, lent) = take_quota_from_high(&mut peer_ranges, unit_bytes, want);
        self.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        if borrowed == 0 {
            return 0;
        }
        let (_, mut temp_quota) = self.regions[r_idx].outside_byte_ranges(borrowed);
        let ghost old_regions = self.regions@;
        let grown = self.regions[r_idx].grow_from_quota(borrowed, &mut temp_quota);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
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
        let mut keep_bytes = util::sat_mul_u64(grown as u64, unit_bytes);
        let mut i: usize = 0;
        while i < lent.len()
            invariant
                self.sessions == old(self).sessions,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.regions@[r_idx as int].units_spec() as int
                    == old(self).regions@[r_idx as int].units_spec() as int + grown as int,
                self.groups == old(self).groups,
                self.blocks@ == old(self).blocks@,
                (p_space as usize) < self.quota@.len(),
                0 <= i <= lent@.len(),
                forall|k: int| 0 <= k < lent@.len() ==> lent@[k].0 as int + lent@[k].1 as int <= u64::MAX as int,
            decreases lent@.len() - i,
        {
            let (off, len) = lent[i];
            if keep_bytes >= len {
                if len > 0 {
                    self.dual_borrowed.push((region, p_space, off, len));
                }
                keep_bytes = keep_bytes - len;
            } else if keep_bytes > 0 {
                // Keep the high slice borrowed and return the unused low slice to `p_space`.
                let ret = len - keep_bytes;
                let kept_off = off + ret;
                self.grant_in_space(p_space as usize, off, ret);
                self.dual_borrowed.push((region, p_space, kept_off, keep_bytes));
                keep_bytes = 0;
            } else if len > 0 {
                self.grant_in_space(p_space as usize, off, len);
            }
            i = i + 1;
        }
        grown
    }

    /// Returns freed byte ranges `left` from shrinking or closing `region`: borrowed bytes return
    /// LIFO (from each borrowed range's low end, matching the partner's sequential growth frontier)
    /// to their original lender space, and any remaining lowest bytes return to `space`.
    fn return_region_left_to_quota(&mut self, region: u8, space: u8, left: Vec<(u64, u64)>)
        requires
            old(self).inv(),
            forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let mut total_left: u64 = 0;
        let mut li: usize = 0;
        while li < left.len()
            invariant
                0 <= li <= left@.len(),
            decreases left@.len() - li,
        {
            total_left = sat_add_u64(total_left, left[li].1);
            li = li + 1;
        }
        let mut rem_borrow = total_left;
        let mut borrowed_returned: u64 = 0;
        while rem_borrow > 0
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
                borrowed_returned <= total_left,
                rem_borrow == total_left - borrowed_returned,
            decreases rem_borrow, self.dual_borrowed@.len(),
        {
            let mut found: Option<usize> = None;
            let mut idx = self.dual_borrowed.len();
            while idx > 0
                invariant_except_break
                    found.is_none(),
                invariant
                    0 <= idx <= self.dual_borrowed@.len(),
                ensures
                    match found {
                        Some(p) => p < self.dual_borrowed@.len(),
                        None => true,
                    },
                decreases idx,
            {
                idx = idx - 1;
                if self.dual_borrowed[idx].0 == region {
                    found = Some(idx);
                    break;
                }
            }
            let p = match found {
                Some(p) => p,
                None => break,
            };
            let (reg, lender_space, off, len) = self.dual_borrowed[p];
            if len == 0 {
                let _ = self.dual_borrowed.remove(p);
                continue;
            }
            let take = if len <= rem_borrow { len } else { rem_borrow };
            if take == len {
                let _ = self.dual_borrowed.remove(p);
            } else {
                self.dual_borrowed.set(p, (reg, lender_space, sat_add_u64(off, take), len - take));
            }
            if take <= u64::MAX - off {
                self.ensure_quota_space(lender_space);
                self.grant_in_space(lender_space as usize, off, take);
            }
            rem_borrow = rem_borrow - take;
            borrowed_returned = borrowed_returned + take;
        }
        self.ensure_quota_space(space);
        let mut rem_own = total_left - borrowed_returned;
        let mut i: usize = 0;
        while i < left.len() && rem_own > 0
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
                (space as usize) < self.quota@.len(),
                0 <= i <= left@.len(),
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
            decreases left@.len() - i,
        {
            let (off, len) = left[i];
            let give = if len <= rem_own { len } else { rem_own };
            if give > 0 {
                self.grant_in_space(space as usize, off, give);
            }
            rem_own = rem_own - give;
            i = i + 1;
        }
    }

    /// Shrinks `region` to units below `end`, returning freed byte ranges to its space's quota
    /// (and returning any borrowed dual-arena units LIFO to their lender space).
    pub(crate) fn shrink_region_to_quota(&mut self, region: u8, end: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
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
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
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
        self.return_region_left_to_quota(region, space, left);
    }

    /// Closes `region` and returns its freed byte ranges to its space's quota (and borrowed
    /// dual-arena units LIFO to their lender space).
    pub(crate) fn close_region_and_return_quota(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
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
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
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
        self.return_region_left_to_quota(region, space, left);
    }

    pub(crate) fn region_reopen(&mut self, idx: usize)
        requires
            old(self).inv(),
            idx < old(self).regions@.len(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let ghost old_regions = self.regions@;
        self.regions[idx].reopen();
        proof {
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, idx as int);
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
        }
    }

    pub(crate) fn recount_all_regions(&mut self)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
                regions_covered(old(self).regions@, old(self).blocks@)
                    ==> regions_covered(self.regions@, self.blocks@),
                old(self).roles_inv() ==> self.roles_inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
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
            let ghost prev_regions = self.regions@;
            self.regions[i].recount();
            proof {
                lemma_immutable_partners_wf_frame(prev_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                assert(regions_state(self.regions@) =~= regions_state(old(self).regions@));
                if regions_covered(prev_regions, self.blocks@) {
                    lemma_regions_covered_same_nonfree(prev_regions, self.regions@, self.blocks@, i as int);
                }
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
            // Every device copy stays (P5).
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            idx < final(self).cache.keys_spec().len(),
            old(self).cache.dom_spec().contains(key) ==> final(self).cache.keys_spec() == old(self).cache.keys_spec()
                && final(self).cache.vals_spec() == old(self).cache.vals_spec()
                && final(self).cache.keys_spec()[idx as int] == key,
            !old(self).cache.dom_spec().contains(key) ==> final(self).cache.vals_spec()[idx as int].host.is_none()
                && final(self).cache.vals_spec()[idx as int].device@.len() == 0,
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                    assert(entry_refs(new_e, bid) == 0);
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_refs(bid));
                };
                assert forall|bid: BlockId|
                    seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid))
                        == seq_sum(pre_cache, f_entry_device_refs(bid))
                    && seq_sum(self.cache.vals_spec(), f_entry_host_refs(bid))
                        == seq_sum(pre_cache, f_entry_host_refs(bid))
                by {
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_device_refs(bid));
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_host_refs(bid));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        bid,
                    ) by {
                        assert(block_roles_ok_fields(
                            pre_cache,
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            bid,
                        ));
                    };
                };
                assert(self.cache.vals_spec()[idx as int] == new_e);

                // The new entry has no device copies, so pin visibility only
                // concerns the copies already in the map.
                assert(new_e.device@.len() == 0);
                lemma_pins_visible_entry(
                    self.owners.map_view(),
                    old(self).cache.map_view(),
                    self.sessions.map_view(),
                    key,
                    new_e,
                );
                assert(self.cache.map_view() =~= old(self).cache.map_view().insert(key, new_e));
                lemma_cache_entry_kept(old(self).cache.map_view(), key, new_e, None);
                lemma_fills_visible_cache(
                    self.copies.map_view(),
                    old(self).cache.map_view(),
                    self.cache.map_view(),
                    self.sessions.map_view(),
                    None,
                );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_e = pre_cache[eidx as int];
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(eidx, &mut entry);
        entry.remote = true;
        let ghost new_e = entry;
        self.cache.swap_val(eidx, &mut entry);
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            let key = old(self).cache.keys_spec()[eidx as int];
            old(self).cache.lemma_map_view_at(eidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_e,
                None,
                false,
                self.cache.map_view(),
            );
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(entry_refs(new_e, b) == entry_refs(pre_e, b));
                assert(self.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                assert(self.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_host_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let bid = (#[trigger] dev[d]).0;
                        (bid as int) < self.blocks@.len()
                            && self.blocks@[bid as int].is_some()
                            && self.blocks@[bid as int].unwrap().valid.nonempty_spec()
                            && self.blocks@[bid as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.blocks@[b1 as int].unwrap().region_spec()
                                != self.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    assert(self.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
        }
    }

    /// Appends a device copy `(bid, maker)` to `self.cache` at `cidx`, transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.cache`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_push_device(&mut self, cidx: usize, bid: BlockId, maker: Option<u64>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            held_at(old(self).ghost_held@, bid) >= 1,
            held_at(old(self).ghost_priv@, bid) >= 1,
            (bid as int) < old(self).blocks@.len(),
            old(self).blocks@[bid as int].is_some(),
            old(self).blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[bid as int].unwrap().has_storage_spec(),
            forall|d: int|
                0 <= d < old(self).cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).blocks@[ob as int].unwrap().region_spec()
                        != old(self).blocks@[bid as int].unwrap().region_spec()
                },
        ensures
            forall|b: BlockId| b != bid ==> #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            held_eq(final(self).ghost_priv@, held_dec(old(self).ghost_priv@, bid, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(bid)) == 1,
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
            final(self).sessions == old(self).sessions,
            // The pushed copy is the block's one device copy.
            forall|k: Key, d: int|
                final(self).cache.dom_spec().contains(k) && 0 <= d < final(self).cache.map_view()[k].device@.len()
                    && (#[trigger] final(self).cache.map_view()[k].device@[d]).0 == bid
                    ==> final(self).cache.map_view()[k].device@[d].1 == maker,
    {
        let ghost pre_map = self.cache.map_view();
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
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
            self.ghost_priv = Ghost(held_dec(pre_gp, bid, 1));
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            assert(block_roles_ok_fields(
                pre_cache,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                self.ghost_commit@,
                bid,
            ));
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.blocks@.len()
                            && self.blocks@[b2 as int].is_some()
                            && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.blocks@[b2 as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.blocks@[b1 as int].unwrap().region_spec()
                                != self.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    if ci == cidx as int {
                        let dev = self.cache.vals_spec()[ci].device@;
                        assert(dev =~= pre_entry.device@.push((bid, maker)));
                        assert forall|d: int| 0 <= d < dev.len() implies {
                            let b2 = (#[trigger] dev[d]).0;
                            (b2 as int) < self.blocks@.len()
                                && self.blocks@[b2 as int].is_some()
                                && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                                && self.blocks@[b2 as int].unwrap().has_storage_spec()
                        } by {
                            if d < pre_entry.device@.len() {
                                assert(dev[d] == pre_entry.device@[d]);
                            }
                        };
                        assert forall|d1: int, d2: int|
                            #![trigger dev[d1], dev[d2]]
                            0 <= d1 < d2 < dev.len() implies {
                                let b1 = dev[d1].0;
                                let b2 = dev[d2].0;
                                self.blocks@[b1 as int].unwrap().region_spec()
                                    != self.blocks@[b2 as int].unwrap().region_spec()
                            }
                        by {
                            if d2 < pre_entry.device@.len() {
                                assert(dev[d1] == pre_entry.device@[d1]);
                                assert(dev[d2] == pre_entry.device@[d2]);
                            } else {
                                assert(dev[d1] == pre_entry.device@[d1]);
                                assert(dev[d2].0 == bid);
                            }
                        };
                    } else {
                        assert(self.cache.vals_spec()[ci] == pre_cache[ci]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Owner { key: Some(_), .. } => {
                                assert(seq_sum(pre_cache, f_entry_device_refs(cp.write)) == 1);
                                assert(block_roles_ok_fields(
                                    pre_cache,
                                    self.owners.vals_spec(),
                                    self.groups.vals_spec(),
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    pre_gh,
                                    pre_gp,
                                    self.ghost_commit@,
                                    bid,
                                ));
                                assert(cp.write != bid);
                            }
                            _ => {}
                        }
                    }
                };
            };
        }
        proof {
            // A block held privately is pinned by no owner, so its new device copy is visible to
            // every pinning owner (P5).
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            self.cache.lemma_map_view_at(cidx as int);
            assert(self.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(new_entry.device@ == pre_map[key].device@.push((bid, maker)));
            assert(block_roles_ok_fields(
                pre_cache,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                self.ghost_commit@,
                bid,
            ));
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.owners, o, bid);
            };
            assert(device_pins_visible(self.owners.map_view(), self.sessions.map_view(), (bid, maker)));
            lemma_pins_visible_push(
                self.owners.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                new_entry,
                bid,
                maker,
            );

            // No load fill writes `bid`, which had no device copy, so every load fill stays
            // visible (P5).
            lemma_cache_push_kept(pre_map, key, new_entry, bid, maker);
            assert(seq_sum(pre_cache, f_entry_device_refs(bid)) == 0);
            assert forall|t: (QueueId, RequestId), j: int|
                self.copies.map_view().dom().contains(t) && 0 <= j < self.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.copies.map_view()[t]@[j])
            implies Some(self.copies.map_view()[t]@[j].write) != Some(bid)
            by {
                lemma_load_fill_refs(self.copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.copies.map_view(),
                pre_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                Some(bid),
            );
            self.cache.lemma_wf_lens();
            assert(seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid)) == 1);
            let last = pre_map[key].device@.len() as int;
            assert(self.cache.vals_spec()[cidx as int].device@[last] == (bid, maker));
            assert forall|k: Key, d: int|
                self.cache.dom_spec().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
                    && (#[trigger] self.cache.map_view()[k].device@[d]).0 == bid
            implies self.cache.map_view()[k].device@[d].1 == maker
            by {
                let c2 = choose|c: int| 0 <= c < self.cache.keys_spec().len() && self.cache.keys_spec()[c] == k;
                self.cache.lemma_map_view_at(c2);
                lemma_device_copy_unique(self.cache.vals_spec(), bid, cidx as int, last, c2, d);
            };
        }
    }

    /// Sets the host copy of `self.cache` at `cidx` (previously `None`), transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.cache` when `host` is `Some((hid, _, _))`.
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
                Some((hid, _, _)) => held_at(old(self).ghost_held@, hid) >= 1
                    && held_at(old(self).ghost_priv@, hid) >= 1,
                None => true,
            },
        ensures
            final(self).sessions == old(self).sessions,
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            match host {
                Some((hid, _, _)) => held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, hid, 1))
                    && held_eq(final(self).ghost_priv@, held_dec(old(self).ghost_priv@, hid, 1))
                    && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(hid)) == 1,
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_priv@ == old(self).ghost_priv@,
            },
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(cidx, &mut entry);
        entry.host = host;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_entry,
                None,
                false,
                self.cache.map_view(),
            );
            match host {
                Some((hid, _, _)) => {
                    self.ghost_held = Ghost(held_dec(pre_gh, hid, 1));
                    self.ghost_priv = Ghost(held_dec(pre_gp, hid, 1));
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    }
            by {
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            if let Some((hid, _, _)) = host {
                assert(block_roles_ok_fields(
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self.ghost_commit@,
                    hid,
                ));
            }
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.blocks@.len()
                            && self.blocks@[b2 as int].is_some()
                            && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.blocks@[b2 as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.blocks@[b1 as int].unwrap().region_spec()
                                != self.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    assert(self.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Entry { remote: false, .. } => {
                                assert(seq_sum(pre_cache, f_entry_host_refs(cp.write)) == 1);
                                match host {
                                    Some((hid, _, _)) => {
                                        assert(block_roles_ok_fields(
                                            pre_cache,
                                            self.owners.vals_spec(),
                                            self.groups.vals_spec(),
                                            self.holds.vals_spec(),
                                            self.copies.vals_spec(),
                                            self.imported_sources.vals_spec(),
                                            pre_gh,
                                            pre_gp,
                                            self.ghost_commit@,
                                            hid,
                                        ));
                                        assert(cp.write != hid);
                                    }
                                    None => {}
                                }
                            }
                            _ => {}
                        }
                    }
                };
            };
        }
    }

    /// Inserts `(pos, held)` into `self.owners.val_at(oidx).tables[class]`, returning any previous
    /// entry. Transfers 1 reference of `held.block_id()` from `ghost_held` into `self.owners` (and
    /// 1 private token from `ghost_priv` when `held` is `Held::Private`), moving any displaced
    /// `prev.block_id()`'s reference into `ghost_held`.
    #[verifier::spinoff_prover]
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
            match held {
                Held::Private(b) => held_at(old(self).ghost_priv@, b) >= 1
                    && (b as int) < old(self).blocks@.len()
                    && old(self).blocks@[b as int].is_some()
                    && old(self).blocks@[b as int].unwrap().valid.nonempty_spec(),
                Held::Shared(b) => (
                    seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) == 1
                        // The owner's session sees the block's device copy (P5).
                        && block_seen_map(
                            old(self).cache.map_view(),
                            old(self).sessions.map_view(),
                            b,
                            old(self).owners.keys_spec()[oidx as int].0,
                        )
                ) || (
                    exists|k: ImportSourceKey|
                        old(self).imported_sources.dom_spec().contains(k)
                            && (#[trigger] old(self).imported_sources.map_view()[k]) == b
                            && k.client == old(self).owners.keys_spec()[oidx as int].0
                ),
            },
        ensures
            final(self).inv(),
            final(self).sessions == old(self).sessions,
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                + (if held.block_id_spec() == b { 1nat } else { 0nat })
                == held_at(old(self).ghost_held@, b)
                    + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat },
            match held {
                Held::Private(b) => held_eq(final(self).ghost_priv@, held_dec(old(self).ghost_priv@, b, 1)),
                Held::Shared(_) => final(self).ghost_priv@ == old(self).ghost_priv@,
            },
            match prev {
                Some(h) => held_at(final(self).ghost_priv@, h.block_id_spec())
                    < held_at(final(self).ghost_held@, h.block_id_spec())
                    && held_at(final(self).ghost_commit@, h.block_id_spec())
                        < held_at(final(self).ghost_held@, h.block_id_spec()),
                None => true,
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            final(self).owners.dom_spec() =~= old(self).owners.dom_spec(),
    {
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost okey = self.owners.keys_spec()[oidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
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
            match held {
                Held::Private(hb) => {
                    self.ghost_priv = Ghost(held_dec(pre_gp, hb, 1));
                }
                Held::Shared(_) => {}
            }
            assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
            assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
            lemma_owner_table_insert_sums(pre_owners, self.owners.vals_spec(), oidx as int, class as int, held, prev);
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                    if held == Held::Shared(b)
                        && seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) != 1
                    {
                        old(self).imported_sources.lemma_wf_lens();
                        let ik = choose|ik: ImportSourceKey|
                            old(self).imported_sources.dom_spec().contains(ik)
                                && (#[trigger] old(self).imported_sources.map_view()[ik]) == b
                                && ik.client == okey.0;
                        let ii = choose|ii: int| 0 <= ii < old(self).imported_sources.keys_spec().len()
                            && old(self).imported_sources.keys_spec()[ii] == ik;
                        old(self).imported_sources.lemma_map_view_at(ii);
                        lemma_seq_sum_at(old(self).imported_sources.vals_spec(), ii, f_bid_count(b));
                    }
                };
            };
            if let Some(h) = prev {
                let pb = h.block_id_spec();
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self.ghost_commit@,
                    pb,
                ));
                if held == Held::Shared(pb)
                    && seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(pb)) != 1
                {
                    old(self).imported_sources.lemma_wf_lens();
                    let ik = choose|ik: ImportSourceKey|
                        old(self).imported_sources.dom_spec().contains(ik)
                            && (#[trigger] old(self).imported_sources.map_view()[ik]) == pb
                            && ik.client == okey.0;
                    let ii = choose|ii: int| 0 <= ii < old(self).imported_sources.keys_spec().len()
                        && old(self).imported_sources.keys_spec()[ii] == ik;
                    old(self).imported_sources.lemma_map_view_at(ii);
                    lemma_seq_sum_at(old(self).imported_sources.vals_spec(), ii, f_bid_count(pb));
                }
                lemma_seq_sum_at(pre_owners, oidx as int, f_owner_shared_refs(pb));
                lemma_seq_sum_at(pre_owners, oidx as int, f_owner_priv_refs(pb));
                lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_shared_refs(pb));
                lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_priv_refs(pb));
            }
            assert(self.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert(pre_owners_map[okey] == pre_owner) by {
                old(self).owners.lemma_map_view_at(oidx as int);
            };
            assert(owner_tables_wf(self.owners.map_view()));
            lemma_owner_table_insert_commits(*old(self), *self, oidx as int, class, pos, held, prev);
            lemma_slot_copies_wf_same_slot(
                self.copies.map_view(),
                pre_owners_map,
                self.owners.map_view(),
                okey,
                new_owner,
            );
            assert(pre_owners[oidx as int] == pre_owner);
            lemma_owners_priv_valid_wf_table(
                pre_owners,
                self.owners.vals_spec(),
                self.blocks@,
                oidx as int,
                class as int,
                pos,
                held,
            );
            // A pin the insert adds is either a cached device copy the owner's session sees (P5)
            // or a session-scoped imported source block belonging to this session (`okey.0`).
            lemma_owner_table_insert_visibility(
                &self.cache,
                &self.imported_sources,
                self.blocks@,
                pre_owners,
                pre_owners_map,
                self.owners.map_view(),
                self.sessions.map_view(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                pre_gh,
                pre_gp,
                self.ghost_commit@,
                okey,
                pre_owner,
                new_owner,
                class as int,
                held,
            );
        }
        prev
    }

    /// Updates `self.owners.val_at(oidx).moving`.
    pub(crate) fn owner_set_moving(&mut self, oidx: usize, moving: bool)
        requires
            old(self).inv(),
            oidx < old(self).owners.keys_spec().len(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            final(self).owners.dom_spec() =~= old(self).owners.dom_spec(),
    {
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost okey = self.owners.keys_spec()[oidx as int];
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
            // The tables are unchanged: no pin is added (P5).
            assert(pins_visible_wf(self.owners.map_view(), self.cache.map_view(), self.sessions.map_view())) by {
                old(self).owners.lemma_map_view_at(oidx as int);
                assert(self.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
                assert(new_owner.tables == pre_owners_map[okey].tables);
                lemma_pins_visible_owner_same(
                    pre_owners_map,
                    self.cache.map_view(),
                    self.sessions.map_view(),
                    okey,
                    new_owner,
                );
            };
            assert(imported_sources_wf(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                self.owners.map_view(),
                self.sessions.map_view(),
            )) by {
                old(self).owners.lemma_map_view_at(oidx as int);
                assert(self.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
                assert(new_owner.tables == pre_owners_map[okey].tables);
                lemma_imported_sources_owner_same(
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.blocks@,
                    pre_owners_map,
                    self.sessions.map_view(),
                    okey,
                    new_owner,
                );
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
                && seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b))
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(self.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert(pre_owners_map[okey] == pre_owner) by {
                old(self).owners.lemma_map_view_at(oidx as int);
            };
            assert(owner_tables_wf(self.owners.map_view())) by {
                let post = self.owners.map_view();
                assert forall|o: (ClientId, OwnerId), cls: int|
                    post.dom().contains(o) && 0 <= cls < post[o].tables@.len()
                    implies table_sorted(#[trigger] post[o].tables@[cls]@)
                by {
                    if o == okey {
                        assert(post[o].tables == pre_owners_map[okey].tables);
                    } else {
                        assert(post[o] == pre_owners_map[o]);
                    }
                    assert(pre_owners_map.dom().contains(o));
                    assert(table_sorted(pre_owners_map[o].tables@[cls]@));
                };
            };
            assert(deferred_commits_wf(
                self.groups.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
            )) by {
                assert forall|gi: int, di: int|
                    0 <= gi < self.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                    (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.blocks@, d));
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert forall|task: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(task)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[task])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[task]@[ci]);
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == task.0.0 && o2 == ow
                        }
                        _ => true,
                    }
                } by {
                    let cp = self.copies.map_view()[task]@[ci];
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            assert forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                            implies c2 == task.0.0 && o2 == ow by {
                                assert(pre_owners_map[(c2, o2)].slot == cp.write);
                            };
                        }
                        _ => {}
                    }
                };
            };
            assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.blocks@.len()
                        && self.blocks@[bid as int].is_some()
                        && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    assert(self.owners.vals_spec()[oi].tables@ == pre_owners[oi].tables@);
                };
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
    pub(crate) fn entry_copy_in_at(&self, cidx: usize, region: u8) -> (res: Option<BlockId>)
        requires
            self.inv(),
            cidx < self.cache.keys_spec().len(),
        ensures
            res.is_none() ==> forall|d: int|
                0 <= d < self.cache.vals_spec()[cidx as int].device@.len()
                    ==> self.block_region_spec((#[trigger] self.cache.vals_spec()[cidx as int].device@[d]).0) != region,
    {
        let entry = self.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.cache.keys_spec().len(),
                *entry == self.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
                forall|d: int| 0 <= d < i ==>
                    self.block_region_spec((#[trigger] entry.device@[d]).0) != region,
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

    #[verifier::spinoff_prover]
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).owners.dom_spec() =~= old(self).owners.dom_spec().remove((client, owner)),
    {
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_gh = self.ghost_held@;
        let res = self.owners.remove(&(client, owner));
        proof {
            // Removing an owner removes only its pins (P5).
            let none = |_b: BlockId| false;
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o.0 == client && none(b))
            by {
                assert(self.owners.map_view()[o] == pre_owners_map[o]);
            };
            lemma_pins_visible_owners(
                pre_owners_map,
                self.owners.map_view(),
                self.cache.map_view(),
                self.sessions.map_view(),
                client,
                none,
            );
            lemma_imported_sources_owners(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                pre_owners_map,
                self.owners.map_view(),
                self.sessions.map_view(),
                client,
                none,
            );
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_refs(b));
                };
                assert forall|b: BlockId|
                    seq_sum(self.owners.vals_spec(), f_owner_slot_refs(b)) + f_owner_slot_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_slot_refs(b))
                    && seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b)) + f_owner_priv_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_priv_refs(b))
                    && seq_sum(self.owners.vals_spec(), f_owner_shared_refs(b)) + f_owner_shared_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_shared_refs(b))
                by {
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_slot_refs(b));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_priv_refs(b));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_shared_refs(b));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ) by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            pre_owners,
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ));
                    };
                };
                assert(deferred_commits_wf(
                    self.groups.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                )) by {
                    old(self).owners.lemma_wf_lens();
                    assert(self.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert(pre_owners_map[(client, owner)] == o) by {
                        old(self).owners.lemma_map_view_at(idx);
                    };
                    assert forall|gi: int, di: int|
                        0 <= gi < self.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                    implies deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                    ) by {
                        let d = self.groups.vals_spec()[gi].deferred@[di].1;
                        assert(deferred_item_wf(pre_owners, pre_owners_map, self.blocks@, d));
                        match d {
                            Deferred::Commit { queue, owner: oid, class: c2, at: at2, block: b2, .. } => {
                                if seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                                    assert(block_roles_ok_fields(
                                        self.cache.vals_spec(),
                                        pre_owners,
                                        self.groups.vals_spec(),
                                        self.holds.vals_spec(),
                                        self.copies.vals_spec(),
                                        self.imported_sources.vals_spec(),
                                        pre_gh,
                                        self.ghost_priv@,
                                        self.ghost_commit@,
                                        b2,
                                    ));
                                    assert(f_owner_priv_refs(b2)(o) == 0);
                                    if (queue.0, oid) == (client, owner) {
                                        let tbl_s = o.tables@[c2 as int]@;
                                        let mj = choose|m: int|
                                            0 <= m < tbl_s.len() && tbl_s[m].0 == at2;
                                        assert(tbl_s[mj].1 == Held::Private(b2));
                                        lemma_seq_sum_at(tbl_s, mj, f_held_priv_refs(b2));
                                        lemma_seq_sum_at(o.tables@, c2 as int, f_owner_table_priv_refs(b2));
                                        assert(f_owner_priv_refs(b2)(o) >= 1);
                                    }
                                }
                            }
                            _ => {}
                        }
                    };
                };
                assert(keeps_pending_commits(*old(self), *self)) by {
                    old(self).owners.lemma_wf_lens();
                    assert(self.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert(pre_owners_map[(client, owner)] == o) by {
                        old(self).owners.lemma_map_view_at(idx);
                    };
                    assert forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
                        #![trigger owner_priv_at_ok(self.owners.vals_spec(), self.owners.map_view(), c, ow, cls, a, b2)]
                        held_at(self.ghost_commit@, b2) >= 1
                            && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
                    implies owner_priv_at_ok(self.owners.vals_spec(), self.owners.map_view(), c, ow, cls, a, b2) by {
                        if seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                            assert(block_roles_ok_fields(
                                self.cache.vals_spec(),
                                pre_owners,
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                pre_gh,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                b2,
                            ));
                            assert(f_owner_priv_refs(b2)(o) == 0);
                            if (c, ow) == (client, owner) {
                                let tbl_s = o.tables@[cls as int]@;
                                let mj = choose|m: int|
                                    0 <= m < tbl_s.len() && tbl_s[m].0 == a;
                                assert(tbl_s[mj].1 == Held::Private(b2));
                                lemma_seq_sum_at(tbl_s, mj, f_held_priv_refs(b2));
                                lemma_seq_sum_at(o.tables@, cls as int, f_owner_table_priv_refs(b2));
                                assert(f_owner_priv_refs(b2)(o) >= 1);
                            }
                        }
                    };
                };
                assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                    assert(self.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert forall|task: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(task)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[task])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.map_view()[task]@[ci]);
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == ow
                            }
                            _ => true,
                        }
                    } by {
                        let cp = self.copies.map_view()[task]@[ci];
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                assert forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                implies c2 == task.0.0 && o2 == ow by {
                                    assert(pre_owners_map.dom().contains((c2, o2)));
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                };
                            }
                            _ => {}
                        }
                    };
                };
                assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                    let post = self.owners.vals_spec();
                    assert forall|i: int| 0 <= i < post.len()
                        implies exists|k: int| 0 <= k < pre_owners.len() && #[trigger] post[i] == pre_owners[k]
                    by {
                        if i == idx && idx < pre_owners.len() - 1 {
                            assert(post[i] == pre_owners[pre_owners.len() - 1]);
                        } else {
                            assert(post[i] == pre_owners[i]);
                        }
                    };
                    lemma_owners_priv_valid_wf_sub(pre_owners, post, self.blocks@);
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

    /// Drops one deferred work item removed from a closed/replaced group, releasing its refs and
    /// any waiting commit token.
    pub(crate) fn drop_deferred(&mut self, work: Deferred)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        match work {
            Deferred::Release { blocks } => {
                let mut bi: usize = 0;
                while bi < blocks.len()
                    invariant
                        self.inv(),
                        keeps_pending_commits(*old(self), *self),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        self.owners == old(self).owners,
                        self.copies == old(self).copies,
                        self.ghost_priv@ == pre_gp,
                        self.ghost_commit@ == pre_gc,
                        0 <= bi <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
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
                proof {
                    self.ghost_commit = Ghost(held_dec(pre_gc, block, 1));
                    lemma_roles_ok_drop_ghost_commit(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        pre_gc,
                        block,
                    );
                }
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

    #[verifier::spinoff_prover]
    pub(crate) fn groups_insert(&mut self, client: ClientId, group: GroupId, found: Group)
        requires
            old(self).inv(),
            old(self).sessions.dom_spec().contains(client),
            found.deferred@.len() == 0,
            found.memory < 64,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions.dom_spec().contains(client),
            final(self).groups.dom_spec() =~= old(self).groups.dom_spec().insert((client, group)),
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        let ghost new_g = found;
        let prev = self.groups.insert((client, group), found);
        let ghost pre_sync_regions = self.regions@;
        sync_immutable_partners(&mut self.regions, &self.groups);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            lemma_regions_partner_only_preserves(
                pre_sync_regions,
                self.regions@,
                self.blocks@,
                pre_groups,
            );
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            b,
                        ));
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_push(pre_groups, new_g, f_group_refs(b));
                    };
                    assert(roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                    )) by {
                        assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ) by {
                            assert(block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                pre_gh,
                                pre_gp,
                                pre_gc,
                                b,
                            ));
                            assert(group_commit_refs(new_g, b) == 0);
                            lemma_seq_sum_push(pre_groups, new_g, f_group_commit_refs(b));
                        };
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
                    self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| group_commit_refs(old_g, b)));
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            b,
                        ));
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_update(pre_groups, idx, new_g, f_group_refs(b));
                    };
                    assert(roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                    )) by {
                        assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ) by {
                            assert(block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                pre_gh,
                                pre_gp,
                                pre_gc,
                                b,
                            ));
                            assert(group_commit_refs(new_g, b) == 0);
                            lemma_seq_sum_update(pre_groups, idx, new_g, f_group_commit_refs(b));
                            crate::collections::lemma_seq_sum_le(
                                old_g.deferred@,
                                f_deferred_pair_commit_refs(b),
                                f_deferred_pair_refs(b),
                            );
                        };
                    };
                    assert(deferred_commits_wf(
                        self.groups.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                    )) by {
                        assert forall|gi: int, di: int|
                            0 <= gi < self.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                        implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                        ) by {
                            assert(gi != idx);
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        };
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                }
                while old_g.deferred.len() > 0
                    invariant
                        self.inv(),
                        self.groups.dom_spec() =~= old(self).groups.dom_spec().insert((client, group)),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.ghost_priv@ == pre_gp,
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(pre_gh, b) + seq_sum(old_g.deferred@, f_deferred_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(pre_gc, b) + seq_sum(old_g.deferred@, f_deferred_pair_commit_refs(b)),
                    decreases old_g.deferred@.len(),
                {
                    let ghost pre_def = old_g.deferred@;
                    if let Some((_, work)) = old_g.deferred.pop() {
                        proof {
                            assert(pre_def.drop_last() =~= old_g.deferred@);
                            assert(pre_def.last().1 == work);
                            assert forall|b: BlockId|
                                seq_sum(old_g.deferred@, f_deferred_pair_commit_refs(b))
                                    <= seq_sum(old_g.deferred@, f_deferred_pair_refs(b))
                            by {
                                crate::collections::lemma_seq_sum_le(
                                    old_g.deferred@,
                                    f_deferred_pair_commit_refs(b),
                                    f_deferred_pair_refs(b),
                                );
                            };
                        }
                        self.drop_deferred(work);
                    }
                }
            }
        }
        proof {
            // The inserted group names `client`, and [`sessions_meta_wf`] gives every group's
            // client an open session.
            assert(self.groups.map_view().dom() =~= self.groups.dom_spec());
            assert(self.sessions.map_view().dom() =~= self.sessions.dom_spec());
            assert(self.groups.map_view().dom().contains((client, group)));
        }
    }

    pub(crate) fn groups_remove(&mut self, client: ClientId, group: GroupId) -> (res: Option<Group>)
        requires
            old(self).inv(),
            old(self).ghost_closing@ == Some(client),
        ensures
            final(self).inv(),
            match res {
                Some(g) => (forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + group_refs(g, b))
                    && (forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b)
                        == held_at(old(self).ghost_commit@, b) + group_commit_refs(g, b)),
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_commit@ == old(self).ghost_commit@,
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).groups.dom_spec() =~= old(self).groups.dom_spec().remove((client, group)),
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gc = self.ghost_commit@;
        let res = self.groups.remove(&(client, group));
        let ghost pre_sync_regions = self.regions@;
        if res.is_some() {
            sync_immutable_partners(&mut self.regions, &self.groups);
        }
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                lemma_regions_partner_only_preserves(
                    pre_sync_regions,
                    self.regions@,
                    self.blocks@,
                    pre_groups,
                );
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
                self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| group_commit_refs(g, b)));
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_groups, idx, f_group_refs(b));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ) by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            pre_gc,
                            b,
                        ));
                        lemma_seq_sum_swap_remove(pre_groups, idx, f_group_commit_refs(b));
                        crate::collections::lemma_seq_sum_le(
                            g.deferred@,
                            f_deferred_pair_commit_refs(b),
                            f_deferred_pair_refs(b),
                        );
                    };
                };
                assert(deferred_commits_wf(
                    self.groups.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                )) by {
                    assert forall|gi: int, di: int|
                        0 <= gi < self.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                    implies deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                    ) by {
                        if gi == idx && idx < pre_groups.len() - 1 {
                            assert(self.groups.vals_spec()[gi] == pre_groups[pre_groups.len() - 1]);
                        } else {
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        }
                    };
                };
                assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                    assert forall|gi: int| 0 <= gi < self.groups.vals_spec().len() implies
                        (#[trigger] self.groups.vals_spec()[gi]).memory < 64
                    by {
                        if gi == idx && idx < pre_groups.len() - 1 {
                            assert(self.groups.vals_spec()[gi] == pre_groups[pre_groups.len() - 1]);
                        } else {
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        }
                    };
                };
            }
        }
        res
    }

    /// Sets the host-parts bitmask `part` for `class` on `(client, group)`, extending `group.parts`
    /// with empty entries when needed. Leaves `deferred`, `memory`, `slots`, `regions`, and
    /// `receives` untouched so every pool invariant stays intact.
    #[verifier::spinoff_prover]
    pub(crate) fn groups_set_class_part(
        &mut self,
        client: ClientId,
        group: GroupId,
        class: usize,
        part: Memories,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).sessions == old(self).sessions,
            final(self).groups.keys_spec() == old(self).groups.keys_spec(),
            final(self).groups.dom_spec() == old(self).groups.dom_spec(),
    {
        let Some(gidx) = self.groups_find(client, group) else {
            return;
        };
        let ghost pre_groups = self.groups.vals_spec();
        let mut grp = Group::new(0, 0, Vec::new());
        self.groups.swap_val(gidx, &mut grp);
        while grp.parts.len() <= class
            invariant
                grp.deferred@ == pre_groups[gidx as int].deferred@,
                grp.memory == pre_groups[gidx as int].memory,
                grp.regions@ == pre_groups[gidx as int].regions@,
            decreases (class + 1) - grp.parts@.len(),
        {
            grp.parts.push(Memories::NONE);
        }
        grp.parts.set(class, part);
        let ghost new_grp = grp;
        self.groups.swap_val(gidx, &mut grp);
        proof {
            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
            lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        pre_groups,
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                    assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                };
            };
            assert(deferred_commits_wf(
                self.groups.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
            )) by {
                assert forall|gi2: int, di2: int|
                    0 <= gi2 < self.groups.vals_spec().len()
                        && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                implies deferred_item_wf(
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                    (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                ) by {
                    assert(self.groups.vals_spec()[gi2].deferred@ == pre_groups[gi2].deferred@);
                };
            };
            assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                    (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                by {
                    assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                };
            };
        }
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
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
                Some(idx) => idx < self.sessions.keys_spec().len()
                    && self.sessions.keys_spec()[idx as int] == client
                    && self.sessions.dom_spec().contains(client),
                None => !self.sessions.dom_spec().contains(client),
            },
    {
        self.sessions.find(&client)
    }

    pub(crate) fn sessions_insert(&mut self, client: ClientId, epoch: u64)
        requires
            old(self).inv(),
            old(self).trial.dom_spec().contains(epoch),
            !old(self).sessions.dom_spec().contains(client),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).trial == old(self).trial,
            final(self).sessions.map_view() =~= old(self).sessions.map_view().insert(client, epoch),
    {
        let ghost pre_sessions = self.sessions.map_view();
        let _ = self.sessions.insert(client, epoch);
        proof {
            // A client without a session pins no device copy an epoch on trial made (P5), so its
            // new epoch leaves every pin visible.
            reveal(pins_visible_wf);
            let sm = self.sessions.map_view();
            assert(pre_sessions.dom() =~= old(self).sessions.dom_spec());
            assert forall|k: Key, d: int|
                self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.owners.map_view(), sm, #[trigger] self.cache.map_view()[k].device@[d])
            by {
                let copy = self.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.owners.map_view(), pre_sessions, copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    assert(spec_visible_client(pre_sessions, copy.1, o.0));
                };
            };
            // Every existing session keeps its epoch, so every load fill stays visible.
            lemma_fills_visible_sessions(self.copies.map_view(), self.cache.map_view(), pre_sessions, sm);
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    sm,
                )
            by {
                let ik = old(self).imported_sources.keys_spec()[i];
                let bid = old(self).imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.blocks@, self.owners.map_view(), pre_sessions));
                assert(pre_sessions.dom().contains(ik.client));
            };
        }
    }

    pub(crate) fn sessions_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
            forall|g: GroupId| !old(self).groups.dom_spec().contains((client, g)),
            forall|o: OwnerId| !old(self).owners.dom_spec().contains((client, o)),
            forall|k: ImportSourceKey| old(self).imported_sources.dom_spec().contains(k) ==> k.client != client,
            forall|task: (QueueId, RequestId), ci: int|
                old(self).copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= ci < old(self).copies.map_view()[task]@.len()
                ==> !is_worker_copy(#[trigger] old(self).copies.map_view()[task]@[ci]),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).trial == old(self).trial,
            final(self).sessions.map_view() =~= old(self).sessions.map_view().remove(client),
    {
        let ghost pre = *self;
        let _ = self.sessions.remove(&client);
        proof {
            // Only `sessions` changed: every other conjunct of `inv` is about untouched fields,
            // and `sessions_meta_wf` keeps holding because no group, owner or worker copy of
            // `client` remains to need its session.
            let sm = self.sessions.map_view();
            assert(sm =~= pre.sessions.map_view().remove(client));
            assert(pre.groups.map_view().dom() =~= pre.groups.dom_spec());
            assert(pre.owners.map_view().dom() =~= pre.owners.dom_spec());
            assert(pre.copies.map_view().dom() =~= pre.copies.dom_spec());
            assert forall|c: ClientId| #[trigger] sm.dom().contains(c)
                implies self.trial.map_view().dom().contains(sm[c])
            by {
                assert(pre.sessions.map_view().dom().contains(c));
            };
            assert forall|k: (ClientId, GroupId)| #[trigger] self.groups.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.groups.dom_spec().contains((client, k.1)));
                }
            };
            // No owner of `client` remains, so every pin's session is kept (P5).
            reveal(pins_visible_wf);
            assert forall|k: Key, d: int|
                self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.owners.map_view(), sm, #[trigger] self.cache.map_view()[k].device@[d])
            by {
                let copy = self.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.owners.map_view(), pre.sessions.map_view(), copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    if o.0 == client {
                        assert(!pre.owners.dom_spec().contains((client, o.1)));
                    }
                    assert(spec_visible_client(pre.sessions.map_view(), copy.1, o.0));
                };
            };
            // A load fill is a worker copy and `client` has none, so every task with a load fill
            // keeps its session.
            assert forall|t: (QueueId, RequestId), j: int|
                pre.copies.map_view().dom().contains(t) && 0 <= j < pre.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] pre.copies.map_view()[t]@[j])
                    && pre.sessions.map_view().dom().contains(t.0.0)
                implies sm.dom().contains(t.0.0) && sm[t.0.0] == pre.sessions.map_view()[t.0.0]
            by {
                reveal(fills_visible_wf);
                if t.0.0 == client {
                    assert(is_worker_copy(pre.copies.map_view()[t]@[j]));
                }
            };
            lemma_fills_visible_sessions(self.copies.map_view(), self.cache.map_view(), pre.sessions.map_view(), sm);
            // Every `imported_sources` entry for `client` was cleared before `sessions_remove`.
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    sm,
                )
            by {
                self.imported_sources.lemma_map_view_at(i);
                let ik = pre.imported_sources.keys_spec()[i];
                let bid = pre.imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.blocks@, self.owners.map_view(), pre.sessions.map_view()));
                assert(pre.imported_sources.dom_spec().contains(ik));
                assert(ik.client != client);
                assert(pre.sessions.map_view().dom().contains(ik.client));
            };
            assert forall|k: (ClientId, OwnerId)| #[trigger] self.owners.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.owners.dom_spec().contains((client, k.1)));
                }
            };
            assert forall|task: (QueueId, RequestId), ci: int|
                self.copies.map_view().dom().contains(task)
                    && 0 <= ci < (#[trigger] self.copies.map_view()[task])@.len()
                    && is_worker_copy((#[trigger] self.copies.map_view()[task]@[ci]))
            implies sm.dom().contains(task.0.0)
            by {
                assert(pre.sessions.map_view().dom().contains(task.0.0));
                if task.0.0 == client {
                    assert(!is_worker_copy(pre.copies.map_view()[task]@[ci]));
                }
            };
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            ));
        }
    }

    pub(crate) fn trial_find(&self, epoch: u64) -> (res: Option<usize>)
        requires
            self.trial.wf(),
        ensures
            match res {
                Some(idx) => idx < self.trial.keys_spec().len() && self.trial.keys_spec()[idx as int] == epoch,
                None => !self.trial.dom_spec().contains(epoch),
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let mut kept: DenseMap<QueueId, (u64, u64)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.numbers.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).ghost_closing@ == old(self).ghost_closing@,
            final(self).completions.view()
                == completions_of_others(old(self).completions.view(), client),
            final(self).started.view() == old(self).started.view(),
            final(self).stopped.view() == old(self).stopped.view(),
            final(self).spans.view() == old(self).spans.view(),
            final(self).asked.view() == old(self).asked.view(),
            final(self).responses_out.view() == old(self).responses_out.view(),
    {
        let ghost all = self.completions.view();
        let mut kept: FifoQueue<(QueueId, RequestId, Completion)> = FifoQueue::new();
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
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b)
                >= copy_list_priv_write_refs(copies@, b),
            forall|b: BlockId| #[trigger] (held_at(old(self).ghost_priv@, b)
                - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) > 0 ==> (
                copy_list_slot_write_refs(copies@, b) == 1
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_slot_write_refs(b)) == 0
                && seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) == 0
                && seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)) == 0
                && seq_sum(old(self).owners.vals_spec(), f_owner_shared_refs(b)) == 0
                && seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(b)) == 0
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
                && seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(b)) == 0
                && held_at(old(self).ghost_commit@, b) == 0
                && seq_sum(old(self).imported_sources.vals_spec(), f_bid_count(b)) == 0
            ),
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Slot { owner } => !copies@[ci].fill && (
                    forall|c2: ClientId, o2: OwnerId|
                        #![trigger old(self).owners.map_view()[(c2, o2)]]
                        old(self).owners.dom_spec().contains((c2, o2))
                            && old(self).owners.map_view()[(c2, o2)].slot == copies@[ci].write
                            ==> c2 == task.0.0 && o2 == owner
                ),
                _ => true,
            },
            forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill ==> match copies@[ci].to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(copies@[ci].write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(copies@[ci].write)) == 1
                        && forall|k: int| 0 <= k < copies@.len()
                            ==> (#[trigger] copies@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            },
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Owner { key, .. } => copies@[ci].memory.0 != 0
                    && (key.is_some() && !copies@[ci].fill ==> (copies@[ci].write as int) < old(self).blocks@.len()
                        && old(self).blocks@[copies@[ci].write as int].is_some()
                        && old(self).blocks@[copies@[ci].write as int].unwrap().has_storage_spec()),
                Target::Import { .. } => (copies@[ci].write as int) < old(self).blocks@.len()
                    && old(self).blocks@[copies@[ci].write as int].is_some()
                    && old(self).blocks@[copies@[ci].write as int].unwrap().valid.nonempty_spec()
                    && old(self).blocks@[copies@[ci].write as int].unwrap().has_storage_spec(),
                _ => true,
            },
            copy_list_fill_disjoint(copies@),
            // Every load fill has no deadline and the task's session sees the block it fills (P5).
            forall|ci: int| 0 <= ci < copies@.len() && is_load_fill(#[trigger] copies@[ci])
                ==> copies@[ci].deadline.is_none() && block_seen_map(
                    old(self).cache.map_view(),
                    old(self).sessions.map_view(),
                    copies@[ci].write,
                    task.0.0,
                ),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], old(self).copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && old(self).copies.dom_spec().contains(k)
                    && k != task
                    && 0 <= j < old(self).copies.map_view()[k]@.len()
                ==> copy_fill_disjoint_pair(copies@[i], old(self).copies.map_view()[k]@[j]),
            forall|b: BlockId| #[trigger] copy_list_worker_read_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(b)) == 0
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
                && seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(b)) == 0
                && held_at(old(self).ghost_commit@, b) == 0
            ),
            forall|b: BlockId| #[trigger] copy_list_put_write_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
            ),
            forall|b: BlockId| #[trigger] copy_list_fill_write_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
            ),
            forall|ci: int| 0 <= ci < copies@.len() && is_worker_copy(#[trigger] copies@[ci]) ==> {
                &&& old(self).sessions.dom_spec().contains(task.0.0)
                &&& !old(self).imports.dom_spec().contains(task)
                &&& forall|k: int| 0 <= k < copies@.len() ==> (#[trigger] copies@[k]).deadline.is_none()
            },
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + copy_list_refs(copies@, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                + copy_list_priv_write_refs(copies@, b) == held_at(old(self).ghost_priv@, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.map_view() =~= old(self).copies.map_view().insert(task, copies),
    {
        let ghost pre = self.copies.map_view();
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost ins_cs = copies;
        let _ = self.copies.insert(task, copies);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| copy_list_refs(ins_cs@, b)));
            self.ghost_priv = Ghost(held_map_sub(pre_gp, |b: BlockId| copy_list_priv_write_refs(ins_cs@, b)));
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_vals,
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_priv_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_slot_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_worker_read_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_put_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_fill_write_refs(b));
                };
            };
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                        && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                implies {
                    &&& self.sessions.dom_spec().contains(t2.0.0)
                    &&& !self.imports.dom_spec().contains(t2)
                    &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                        ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                } by {
                    if t2 != task {
                        assert(self.copies.map_view()[t2] == pre[t2]);
                    }
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == t2.0.0 && o2 == owner
                        }
                        _ => true,
                    }
                } by {
                    if t2 != task {
                        assert(self.copies.map_view()[t2] == pre[t2]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    if ti < pre_vals.len() {
                        assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == ins_cs);
                    }
                };
            };
            assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    match cp.to {
                        Target::Owner { key, .. } => {
                            &&& cp.memory.0 != 0
                            &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                && self.blocks@[cp.write as int].is_some()
                                && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                        }
                        Target::Import { .. } => {
                            &&& (cp.write as int) < self.blocks@.len()
                            &&& self.blocks@[cp.write as int].is_some()
                            &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        }
                        _ => true,
                    }
                } by {
                    if ti < pre_vals.len() {
                        assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == ins_cs);
                    }
                };
            };
            lemma_fills_visible_insert(pre, self.cache.map_view(), self.sessions.map_view(), task, ins_cs);
            assert(self.copies.map_view() =~= pre.insert(task, ins_cs));
        }
    }

    /// Pops and returns the first copy from `self.copies` at `cidx`, transferring its references
    /// to `ghost_held` (and its private write token, if any, to `ghost_priv`), along with whether
    /// the remaining list is empty.
    #[verifier::spinoff_prover]
    pub(crate) fn copies_pop_first(&mut self, cidx: usize) -> (res: (Copy, bool))
        requires
            old(self).inv(),
            cidx < old(self).copies.keys_spec().len(),
            old(self).copies.vals_spec()[cidx as int]@.len() > 0,
        ensures
            final(self).inv(),
            res.0 == old(self).copies.vals_spec()[cidx as int]@[0],
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + copy_refs(res.0, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                == held_at(old(self).ghost_priv@, b) + copy_priv_write_refs(res.0, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.dom_spec() == old(self).copies.dom_spec(),
            final(self).copies.keys_spec() == old(self).copies.keys_spec(),
            res.1 ==> final(self).copies.map_view()[old(self).copies.keys_spec()[cidx as int]]@.len() == 0,
    {
        let ghost pre_copies_vals = self.copies.vals_spec();
        let ghost pre_copies_map = self.copies.map_view();
        let ghost tkey = self.copies.keys_spec()[cidx as int];
        let ghost pre_list = pre_copies_vals[cidx as int]@;
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let mut copy_list: Vec<Copy> = Vec::new();
        self.copies.swap_val(cidx, &mut copy_list);
        let copy = copy_list.remove(0);
        let last = copy_list.len() == 0;
        let ghost new_list = copy_list;
        self.copies.swap_val(cidx, &mut copy_list);
        proof {
            self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| copy_refs(copy, b)));
            self.ghost_priv = Ghost(held_map_add(pre_gp, |b: BlockId| copy_priv_write_refs(copy, b)));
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_remove(pre_list, 0, f_copy_refs(b));
                assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
                lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_copies_vals,
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_priv_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_slot_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_worker_read_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_put_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_fill_write_refs(b));
                    assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_priv_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_slot_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_worker_read_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_put_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_fill_write_refs(b));
                };
            };
            self.copies.lemma_map_view_at(cidx as int);
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
                assert(pre_copies_map[tkey]@ =~= pre_list) by {
                    old(self).copies.lemma_map_view_at(cidx as int);
                };
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                        && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                implies {
                    &&& self.sessions.dom_spec().contains(t2.0.0)
                    &&& !self.imports.dom_spec().contains(t2)
                    &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                        ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                } by {
                    if t2 == tkey {
                        assert(self.copies.map_view()[t2]@[ci] == pre_copies_map[t2]@[ci + 1]);
                        assert forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len() implies
                            (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                        by {
                            assert(self.copies.map_view()[t2]@[k] == pre_copies_map[t2]@[k + 1]);
                        };
                    } else {
                        assert(self.copies.map_view()[t2] == pre_copies_map[t2]);
                    }
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
                assert(pre_copies_map[tkey]@ =~= pre_list) by {
                    old(self).copies.lemma_map_view_at(cidx as int);
                };
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == t2.0.0 && o2 == owner
                        }
                        _ => true,
                    }
                } by {
                    if t2 == tkey {
                        assert(self.copies.map_view()[t2]@[ci] == pre_copies_map[t2]@[ci + 1]);
                    } else {
                        assert(self.copies.map_view()[t2] == pre_copies_map[t2]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    if ti == cidx as int {
                        assert(self.copies.vals_spec()[ti]@[ci] == pre_copies_vals[ti]@[ci + 1]);
                        assert forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len() implies
                            self.copies.vals_spec()[ti]@[k] == pre_copies_vals[ti]@[k + 1]
                        by {};
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
                    }
                };
            };
            assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    match cp.to {
                        Target::Owner { key, .. } => {
                            &&& cp.memory.0 != 0
                            &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                && self.blocks@[cp.write as int].is_some()
                                && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                        }
                        Target::Import { .. } => {
                            &&& (cp.write as int) < self.blocks@.len()
                            &&& self.blocks@[cp.write as int].is_some()
                            &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        }
                        _ => true,
                    }
                } by {
                    if ti == cidx as int {
                        assert(self.copies.vals_spec()[ti]@[ci] == pre_copies_vals[ti]@[ci + 1]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
                    }
                };
            };
            // The list only lost its first copy: every load fill stays visible (P5).
            old(self).copies.lemma_map_view_at(cidx as int);
            lemma_fills_visible_pop(pre_copies_map, self.cache.map_view(), self.sessions.map_view(), tkey, new_list);
            assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
        }
        (copy, last)
    }

    pub(crate) fn copies_remove(&mut self, task: (QueueId, RequestId)) -> (res: Option<Vec<Copy>>)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).inv(),
            old(self).copies.dom_spec().contains(task)
                ==> res == Some(old(self).copies.map_view()[task]),
            !old(self).copies.dom_spec().contains(task) ==> res.is_none(),
            match res {
                Some(cs) => (forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(cs@, b))
                    && (forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                        == held_at(old(self).ghost_priv@, b) + copy_list_priv_write_refs(cs@, b)),
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_priv@ == old(self).ghost_priv@,
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.map_view() =~= old(self).copies.map_view().remove(task),
    {
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_map = self.copies.map_view();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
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
                self.ghost_priv = Ghost(held_map_add(pre_gp, |b: BlockId| copy_list_priv_write_refs(cs@, b)));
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_refs(b));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ) by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            pre_vals,
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            self.ghost_commit@,
                            b,
                        ));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_priv_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_slot_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_worker_read_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_put_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_fill_write_refs(b));
                        crate::collections::lemma_seq_sum_le(
                            cs@,
                            f_copy_priv_write_refs(b),
                            f_copy_refs(b),
                        );
                    };
                };
                assert(sessions_meta_wf(
                    self.sessions.map_view(),
                    self.trial.map_view(),
                    self.groups.map_view(),
                    self.owners.map_view(),
                    self.copies.map_view(),
                    self.imports.dom_spec(),
                    self.ghost_closing@,
                )) by {
                    assert(self.copies.map_view() =~= pre_map.remove(task));
                    assert forall|t2: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(t2)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                            && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                    implies {
                        &&& self.sessions.dom_spec().contains(t2.0.0)
                        &&& !self.imports.dom_spec().contains(t2)
                        &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                            ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                    } by {
                        assert(self.copies.map_view()[t2] == pre_map[t2]);
                    };
                };
                assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                    assert(self.copies.map_view() =~= pre_map.remove(task));
                    assert forall|t2: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(t2)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                        match cp.to {
                            Target::Slot { owner } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == t2.0.0 && o2 == owner
                            }
                            _ => true,
                        }
                    } by {
                        assert(pre_map.dom().contains(t2));
                        assert(self.copies.map_view()[t2] == pre_map[t2]);
                    };
                };
                assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                    assert forall|ti: int, ci: int|
                        0 <= ti < self.copies.vals_spec().len()
                            && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                        cp.fill ==> match cp.to {
                            Target::Owner { key: Some(_), .. } =>
                                seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                            Target::Entry { remote: false, .. } =>
                                seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                    && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                        ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                            Target::Memory { .. } => true,
                            _ => false,
                        }
                    } by {
                        if ti == idx && idx < pre_vals.len() - 1 {
                            assert(self.copies.vals_spec()[ti] == pre_vals[pre_vals.len() - 1]);
                        } else {
                            assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                        }
                    };
                };
                assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                    assert forall|ti: int, ci: int|
                        0 <= ti < self.copies.vals_spec().len()
                            && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                        match cp.to {
                            Target::Owner { key, .. } => {
                                &&& cp.memory.0 != 0
                                &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                    && self.blocks@[cp.write as int].is_some()
                                    && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                            }
                            Target::Import { .. } => {
                                &&& (cp.write as int) < self.blocks@.len()
                                &&& self.blocks@[cp.write as int].is_some()
                                &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                            }
                            _ => true,
                        }
                    } by {
                        if ti == idx && idx < pre_vals.len() - 1 {
                            assert(self.copies.vals_spec()[ti] == pre_vals[pre_vals.len() - 1]);
                        } else {
                            assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                        }
                    };
                };
            }
            // The task's copies leave: every remaining load fill stays visible (P5).
            lemma_fills_visible_remove(pre_map, self.cache.map_view(), self.sessions.map_view(), task);
            assert(self.copies.map_view() =~= pre_map.remove(task));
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).blocks@ == old(self).blocks@,
    {
        let _ = self.responses.insert_or_get_index(task, Vec::new());
    }

    pub(crate) fn responses_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Key>>
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        self.responses.remove(&task)
    }

    pub(crate) fn imports_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.imports.wf(),
        ensures
            match res {
                Some(idx) => idx < self.imports.keys_spec().len()
                    && self.imports.keys_spec()[idx as int] == task
                    && self.imports.dom_spec().contains(task),
                None => !self.imports.dom_spec().contains(task),
            },
    {
        self.imports.find(&task)
    }

    pub(crate) fn imports_insert(&mut self, task: (QueueId, RequestId), imp: lends::Import)
        requires
            old(self).inv(),
            forall|ci: int|
                old(self).copies.dom_spec().contains(task)
                    && 0 <= ci < (#[trigger] old(self).copies.map_view()[task])@.len()
                ==> !is_worker_copy((#[trigger] old(self).copies.map_view()[task]@[ci])),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let _ = self.imports.insert(task, imp);
    }

    pub(crate) fn imports_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Import>
        requires
            old(self).inv(),
        ensures
            final(self).imports.dom_spec().subset_of(old(self).imports.dom_spec()),
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        self.imports.remove(&task)
    }

    /// Monotonic unique identity of live block `id` (`0` if absent or saturated).
    pub(crate) fn block_uid(&self, id: BlockId) -> u64 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.uid,
                None => 0,
            }
        } else {
            0
        }
    }

    /// Number of active session-scoped cross-layout import deduplication entries across all open
    /// sessions (read-only observability for tests and verification harnesses).
    pub fn imported_source_count(&self) -> usize
        requires
            self.inv(),
    {
        self.imported_sources.len()
    }

    /// Number of active session-scoped cross-layout import deduplication entries owned by
    /// destination session `client`.
    pub fn imported_sources_for(&self, client: ClientId) -> usize
        requires
            self.inv(),
    {
        let mut count: usize = 0;
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.imported_sources.wf(),
                0 <= i <= self.imported_sources.keys_spec().len(),
                count <= i,
            decreases self.imported_sources.keys_spec().len() - i,
        {
            if self.imported_sources.key_at(i).client == client {
                count = count + 1;
            }
            i = i + 1;
        }
        count
    }

    /// Looks up the unique [`ImportSourceKey`] indexing `bid` in `self.imported_sources` in O(1).
    pub(crate) fn imported_source_key(&self, bid: BlockId) -> (res: Option<ImportSourceKey>)
        requires
            self.inv(),
        ensures
            match res {
                Some(k) => {
                    &&& self.imported_sources.dom_spec().contains(k)
                    &&& self.imported_sources.map_view()[k] == bid
                    &&& exists|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            && self.imported_sources.keys_spec()[i] == k
                            && self.imported_sources.vals_spec()[i] == bid
                }
                None => forall|i: int|
                    0 <= i < self.imported_sources.keys_spec().len()
                        ==> self.imported_sources.vals_spec()[i] != bid,
            },
    {
        proof {
            reveal(imported_by_block_wf);
        }
        let res = match self.imported_by_block.get(&bid) {
            Some(k) => Some(*k),
            None => None,
        };
        proof {
            self.imported_sources.lemma_wf_lens();
            match res {
                Some(k) => {
                    assert(self.imported_by_block.dom_spec().contains(bid));
                    assert(self.imported_by_block.map_view()[bid] == k);
                    assert(self.imported_sources.dom_spec().contains(k));
                    let i = choose|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            && self.imported_sources.keys_spec()[i] == k;
                    self.imported_sources.lemma_map_view_at(i);
                    assert(self.imported_sources.vals_spec()[i] == bid);
                }
                None => {
                    assert(!self.imported_by_block.dom_spec().contains(bid));
                    assert forall|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                    implies self.imported_sources.vals_spec()[i] != bid by {
                        if self.imported_sources.vals_spec()[i] == bid {
                            self.imported_sources.lemma_map_view_at(i);
                            let k = self.imported_sources.keys_spec()[i];
                            assert(self.imported_sources.dom_spec().contains(k));
                            assert(self.imported_sources.map_view()[k] == bid);
                            assert(self.imported_by_block.dom_spec().contains(bid));
                        }
                    };
                }
            }
        }
        res
    }

    /// Looks up a session-scoped cross-layout import deduplication entry by `key`.
    pub(crate) fn imported_sources_find(&self, key: &ImportSourceKey) -> (res: Option<usize>)
        requires
            self.imported_sources.wf(),
        ensures
            match res {
                Some(idx) => idx < self.imported_sources.keys_spec().len()
                    && self.imported_sources.keys_spec()[idx as int] == *key
                    && self.imported_sources.dom_spec().contains(*key)
                    && self.imported_sources.map_view()[*key] == self.imported_sources.vals_spec()[idx as int],
                None => !self.imported_sources.dom_spec().contains(*key),
            },
    {
        let res = self.imported_sources.find(key);
        proof {
            if let Some(idx) = res {
                self.imported_sources.lemma_map_view_at(idx as int);
            }
        }
        res
    }

    /// Inserts `(key, bid)` into `self.imported_sources`, consuming one reference from
    /// `ghost_held(bid)`. The block must be freshly finished (neither private nor cached nor
    /// already indexed) and `key.client` must be an open session.
    pub(crate) fn imported_sources_insert(&mut self, key: ImportSourceKey, bid: BlockId)
        requires
            old(self).inv(),
            !old(self).imported_sources.dom_spec().contains(key),
            old(self).sessions.dom_spec().contains(key.client),
            held_at(old(self).ghost_held@, bid) >= 1,
            held_at(old(self).ghost_priv@, bid) == 0,
            held_at(old(self).ghost_commit@, bid) == 0,
            seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(bid)) == 0,
            seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_slot_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_shared_refs(bid)) == 0,
            seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(bid)) == 0,
            seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(bid)) == 0,
            seq_sum(old(self).copies.vals_spec(), f_copy_list_slot_write_refs(bid)) == 0,
            seq_sum(old(self).imported_sources.vals_spec(), f_bid_count(bid)) == 0,
            (bid as int) < old(self).blocks@.len(),
            old(self).blocks@[bid as int].is_some(),
            old(self).blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[bid as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).imported_sources.dom_spec().contains(key),
            final(self).imported_sources.map_view()[key] == bid,
            forall|k: ImportSourceKey| old(self).imported_sources.dom_spec().contains(k) ==>
                final(self).imported_sources.dom_spec().contains(k)
                && final(self).imported_sources.map_view()[k] == old(self).imported_sources.map_view()[k],
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_keys = self.imported_sources.keys_spec();
        let ghost pre_vals = self.imported_sources.vals_spec();
        let ghost pre_fwd = self.imported_sources.map_view();
        let ghost pre_rev = self.imported_by_block.map_view();
        let ghost pre_gh = self.ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.imported_sources.lemma_wf_lens();
            if pre_rev.dom().contains(bid) {
                let k0 = pre_rev[bid];
                assert(pre_fwd.dom().contains(k0));
                assert(pre_fwd[k0] == bid);
                let j = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k0;
                self.imported_sources.lemma_map_view_at(j);
                lemma_seq_sum_at(pre_vals, j, f_bid_count(bid));
                assert(false);
            }
        }
        let _ = self.imported_sources.insert(key, bid);
        let _ = self.imported_by_block.insert(bid, key);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(imported_by_block_wf);
            assert(self.imported_sources.map_view() =~= pre_fwd.insert(key, bid));
            assert(self.imported_by_block.map_view() =~= pre_rev.insert(bid, key));
            assert(imported_by_block_wf(
                self.imported_sources.map_view(),
                self.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.imported_by_block.map_view().dom().contains(self.imported_sources.map_view()[k2])
                    && self.imported_by_block.map_view()[self.imported_sources.map_view()[k2]] == k2
                ) by {
                    if k2 != key {
                        assert(pre_fwd.dom().contains(k2));
                        assert(pre_rev.dom().contains(pre_fwd[k2]));
                        assert(pre_fwd[k2] != bid);
                    }
                };
                assert forall|b2: BlockId|
                    #[trigger] self.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.imported_sources.map_view().dom().contains(self.imported_by_block.map_view()[b2])
                    && self.imported_sources.map_view()[self.imported_by_block.map_view()[b2]] == b2
                ) by {
                    if b2 != bid {
                        assert(pre_rev.dom().contains(b2));
                        assert(pre_fwd.dom().contains(pre_rev[b2]));
                        assert(pre_rev[b2] != key);
                    }
                };
            };
            self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            assert(self.imported_sources.keys_spec() =~= pre_keys.push(key));
            assert(self.imported_sources.vals_spec() =~= pre_vals.push(bid));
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
                self.imported_sources.vals_spec(),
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
                    self.copies.vals_spec(),
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                b,
            ) by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
            reveal(imported_sources_wf);
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.owners, o, bid);
            };
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                )
            by {
                if i < pre_keys.len() {
                    assert(self.imported_sources.keys_spec()[i] == pre_keys[i]);
                    assert(self.imported_sources.vals_spec()[i] == pre_vals[i]);
                    assert(imported_entry_wf(
                        pre_keys[i],
                        pre_vals[i],
                        self.blocks@,
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    ));
                } else {
                    assert(self.imported_sources.keys_spec()[i] == key);
                    assert(self.imported_sources.vals_spec()[i] == bid);
                }
            };
        }
    }

    /// Removes `key` from `self.imported_sources`, transferring its reference into `ghost_held`.
    /// Requires no owner currently mounts the indexed block as `Held::Shared`.
    pub(crate) fn imported_sources_remove(&mut self, key: &ImportSourceKey) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            old(self).imported_sources.dom_spec().contains(*key) ==>
                seq_sum(
                    old(self).owners.vals_spec(),
                    f_owner_shared_refs(old(self).imported_sources.map_view()[*key]),
                ) == 0,
        ensures
            final(self).inv(),
            !final(self).imported_sources.dom_spec().contains(*key),
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            match res {
                Some(bid) => {
                    &&& old(self).imported_sources.dom_spec().contains(*key)
                    &&& old(self).imported_sources.map_view()[*key] == bid
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, bid, 1))
                    &&& held_at(final(self).ghost_priv@, bid) < held_at(final(self).ghost_held@, bid)
                    &&& held_at(final(self).ghost_commit@, bid) < held_at(final(self).ghost_held@, bid)
                }
                None => {
                    &&& !old(self).imported_sources.dom_spec().contains(*key)
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                }
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
    {
        let _idx = match self.imported_sources.find(key) {
            Some(i) => i,
            None => return None,
        };
        let ghost pre_keys = self.imported_sources.keys_spec();
        let ghost pre_vals = self.imported_sources.vals_spec();
        let ghost pre_fwd = self.imported_sources.map_view();
        let ghost pre_rev = self.imported_by_block.map_view();
        let ghost pre_gh = self.ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.imported_sources.lemma_map_view_at(_idx as int);
        }
        let bid = match self.imported_sources.remove(key) {
            Some(b) => b,
            None => return None,
        };
        let _ = self.imported_by_block.remove(&bid);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            assert(self.imported_sources.map_view() =~= pre_fwd.remove(*key));
            assert(self.imported_by_block.map_view() =~= pre_rev.remove(bid));
            assert(imported_by_block_wf(
                self.imported_sources.map_view(),
                self.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.imported_by_block.map_view().dom().contains(self.imported_sources.map_view()[k2])
                    && self.imported_by_block.map_view()[self.imported_sources.map_view()[k2]] == k2
                ) by {
                    assert(k2 != *key);
                    assert(pre_fwd.dom().contains(k2));
                    assert(pre_rev.dom().contains(pre_fwd[k2]));
                    assert(pre_rev[pre_fwd[k2]] == k2);
                    assert(pre_fwd.dom().contains(*key));
                    assert(pre_fwd[*key] == bid);
                    assert(pre_rev[bid] == *key);
                    assert(pre_fwd[k2] != bid);
                };
                assert forall|b2: BlockId|
                    #[trigger] self.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.imported_sources.map_view().dom().contains(self.imported_by_block.map_view()[b2])
                    && self.imported_sources.map_view()[self.imported_by_block.map_view()[b2]] == b2
                ) by {
                    assert(b2 != bid);
                    assert(pre_rev.dom().contains(b2));
                    assert(pre_fwd.dom().contains(pre_rev[b2]));
                    assert(pre_fwd[pre_rev[b2]] == b2);
                    assert(pre_rev[b2] != *key);
                };
            };
            let rm_idx = choose|idx: int|
                0 <= idx < pre_vals.len()
                && pre_keys[idx] == *key
                && pre_vals[idx] == bid
                && self.imported_sources.vals_spec() =~= if idx == pre_vals.len() - 1 {
                    pre_vals.drop_last()
                } else {
                    pre_vals.update(idx, pre_vals.last()).drop_last()
                };
            self.ghost_held = Ghost(held_inc(pre_gh, bid, 1));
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
                self.imported_sources.vals_spec(),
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
                    self.copies.vals_spec(),
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                b,
            ) by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
            assert(block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                pre_vals,
                pre_gh,
                self.ghost_priv@,
                self.ghost_commit@,
                bid,
            ));
            self.imported_sources.lemma_wf_lens();
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                )
            by {
                self.imported_sources.lemma_map_view_at(i);
                let k2 = self.imported_sources.keys_spec()[i];
                assert(old(self).imported_sources.dom_spec().contains(k2));
                let src = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k2;
                old(self).imported_sources.lemma_map_view_at(src);
                assert(imported_entry_wf(
                    pre_keys[src],
                    pre_vals[src],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                ));
                assert(self.imported_sources.vals_spec()[i] == pre_vals[src]);
            };
        }
        Some(bid)
    }

    /// Releases a stale `imported_sources` entry when `id` has only that one reference left
    /// (`refs == 1`) and either its predecessor session closed, its destination session closed, or
    /// its region is closed — transferring its reference to `ghost_held` so `reclaim` frees it.
    fn unimport_stale(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            final(self).inv(),
            res ==> (
                held_at(old(self).ghost_held@, id) == 0
                && held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                && (id as int) < final(self).blocks@.len()
                && final(self).blocks@[id as int].is_some()
                && final(self).blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self).ghost_held@ == old(self).ghost_held@,
            final(self).cache == old(self).cache,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        if self.block_refs(id) != 1 {
            return false;
        }
        let mut found: Option<ImportSourceKey> = None;
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                (id as int) < self.blocks@.len()
                    && self.blocks@[id as int].is_some()
                    && self.blocks@[id as int].unwrap().refs == 1,
                0 <= i <= self.imported_sources.keys_spec().len(),
                match found {
                    Some(k) => self.imported_sources.dom_spec().contains(k)
                        && self.imported_sources.map_view()[k] == id,
                    None => true,
                },
            decreases self.imported_sources.keys_spec().len() - i,
        {
            if *self.imported_sources.val_at(i) == id {
                proof {
                    self.imported_sources.lemma_map_view_at(i as int);
                }
                found = Some(*self.imported_sources.key_at(i));
                break;
            }
            i = i + 1;
        }
        let key = match found {
            Some(k) => k,
            None => return false,
        };
        let region_closed = self.block_in_closed_region(id);
        let src_closed = self.sessions_find(key.source_client).is_none();
        let dst_closed = self.sessions_find(key.client).is_none();
        if !src_closed && !dst_closed && !region_closed {
            return false;
        }
        proof {
            self.imported_sources.lemma_wf_lens();
            let idx = choose|idx: int| 0 <= idx < self.imported_sources.keys_spec().len()
                && self.imported_sources.keys_spec()[idx] == key;
            self.imported_sources.lemma_map_view_at(idx);
            lemma_seq_sum_at(self.imported_sources.vals_spec(), idx, f_bid_count(id));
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
                self.imported_sources.vals_spec(),
                id,
            ));
            lemma_subcounts_from_principal_refs(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
                id,
            );
            assert(held_at(self.ghost_held@, id) == 0);
            assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(id)) == 0);
        }
        let _ = self.imported_sources_remove(&key);
        true
    }

    /// Removes and reclaims every `imported_sources` entry owned by closing session `client`
    /// (`LeakedImportDedupOnClose` prevented), plus any unpinned (`refs == 1`) entry whose
    /// predecessor `source_client == client` is closing.
    pub(crate) fn clear_imported_for_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
            forall|o: OwnerId| !old(self).owners.dom_spec().contains((client, o)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            forall|k: ImportSourceKey|
                final(self).imported_sources.dom_spec().contains(k) ==> k.client != client,
    {
        let mut drop_keys: Vec<ImportSourceKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                self.imported_sources == old(self).imported_sources,
                0 <= i <= self.imported_sources.keys_spec().len(),
                forall|j: int| 0 <= j < i && (#[trigger] self.imported_sources.keys_spec()[j]).client == client
                    ==> drop_keys@.contains(self.imported_sources.keys_spec()[j]),
            decreases self.imported_sources.keys_spec().len() - i,
        {
            let key = *self.imported_sources.key_at(i);
            let bid = *self.imported_sources.val_at(i);
            if key.client == client || (key.source_client == client && self.block_refs(bid) == 1) {
                let ghost pre_drop = drop_keys@;
                drop_keys.push(key);
                proof {
                    assert(drop_keys@[pre_drop.len() as int] == key);
                    assert(drop_keys@.contains(key));
                    assert forall|j: int| 0 <= j < i && (#[trigger] self.imported_sources.keys_spec()[j]).client == client
                        implies drop_keys@.contains(self.imported_sources.keys_spec()[j])
                    by {
                        let m = choose|m: int| 0 <= m < pre_drop.len()
                            && pre_drop[m] == self.imported_sources.keys_spec()[j];
                        assert(drop_keys@[m] == self.imported_sources.keys_spec()[j]);
                    };
                }
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < drop_keys.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
                forall|o: OwnerId| !self.owners.dom_spec().contains((client, o)),
                0 <= k <= drop_keys@.len(),
                forall|m: int| 0 <= m < k && (#[trigger] drop_keys@[m]).client == client
                    ==> !self.imported_sources.dom_spec().contains(drop_keys@[m]),
            decreases drop_keys@.len() - k,
        {
            let key = drop_keys[k];
            if let Some(idx) = self.imported_sources_find(&key) {
                let bid = *self.imported_sources.val_at(idx);
                if key.client == client {
                    proof {
                        self.owners.lemma_wf_lens();
                        reveal(imported_sources_wf);
                        assert forall|oi: int| 0 <= oi < self.owners.vals_spec().len()
                            implies owner_shared_refs(#[trigger] self.owners.vals_spec()[oi], bid) == 0
                        by {
                            self.owners.lemma_map_view_at(oi);
                            let ok = self.owners.keys_spec()[oi];
                            if owner_shared_refs(self.owners.vals_spec()[oi], bid) > 0 {
                                assert(owner_pins(self.owners.map_view(), ok, bid));
                                assert(ok.0 == client);
                                assert(!self.owners.dom_spec().contains((client, ok.1)));
                            }
                        };
                        lemma_seq_sum_zero(self.owners.vals_spec(), f_owner_shared_refs(bid));
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                } else if self.block_refs(bid) == 1 {
                    proof {
                        self.imported_sources.lemma_wf_lens();
                        lemma_seq_sum_at(self.imported_sources.vals_spec(), idx as int, f_bid_count(bid));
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                }
            }
            k = k + 1;
        }
        proof {
            assert forall|key: ImportSourceKey|
                self.imported_sources.dom_spec().contains(key) implies key.client != client
            by {
                if key.client == client {
                    assert(old(self).imported_sources.dom_spec().contains(key));
                    let j = choose|j: int| 0 <= j < old(self).imported_sources.keys_spec().len()
                        && old(self).imported_sources.keys_spec()[j] == key;
                    assert(drop_keys@.contains(old(self).imported_sources.keys_spec()[j]));
                    let m = choose|m: int| 0 <= m < drop_keys@.len() && drop_keys@[m] == key;
                    assert(!self.imported_sources.dom_spec().contains(drop_keys@[m]));
                }
            };
        }
    }

    /// Reclaims unpinned (`refs == 1`) `imported_sources` entries owned by `client` whose blocks
    /// reside in `region` when an allocation in `region` hits `Shortage`.
    ///
    /// Live owners (`refs >= 2`) keep their blocks undisturbed, other sessions' entries are
    /// untouched, and every freed page emits `Completion::Freed` to `client`'s allocator so
    /// shortage-parked imports and grows wake immediately instead of stranding unheld pre-copy
    /// blocks while the lender session is still open.
    pub(crate) fn evict_client_imported_in_region(&mut self, client: ClientId, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
    {
        let mut stale: Vec<ImportSourceKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                0 <= i <= self.imported_sources.keys_spec().len(),
            decreases self.imported_sources.keys_spec().len() - i,
        {
            let key = *self.imported_sources.key_at(i);
            let bid = *self.imported_sources.val_at(i);
            if key.client == client
                && self.block_refs(bid) == 1
                && self.block_region(bid) == region
            {
                stale.push(key);
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < stale.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                0 <= k <= stale@.len(),
            decreases stale@.len() - k,
        {
            let key = stale[k];
            if let Some(idx) = self.imported_sources_find(&key) {
                let bid = *self.imported_sources.val_at(idx);
                if self.block_refs(bid) == 1 {
                    proof {
                        lemma_seq_sum_at(self.imported_sources.vals_spec(), idx as int, f_bid_count(bid));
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
                            self.imported_sources.vals_spec(),
                            bid,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                }
            }
            k = k + 1;
        }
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
            final(self).completions == old(self).completions,
            final(self).asked == old(self).asked,
    {
        self.traces.remove(&task)
    }

    fn holds_push_existing(&mut self, idx: usize, bid: BlockId)
        requires
            old(self).inv(),
            idx < old(self).holds.keys_spec().len(),
            held_at(old(self).ghost_held@, bid) >= 1,
            seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_holds = self.holds.vals_spec();
        let ghost pre_gh = self.ghost_held@;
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_v@, bid, f_bid_count(b));
                assert(self.holds.vals_spec() =~= pre_holds.update(idx as int, new_v));
                lemma_seq_sum_update(pre_holds, idx as int, new_v, f_vec_bid_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        pre_holds,
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(pre_v@, bid, f_bid_count(b));
                    assert(self.holds.vals_spec() =~= pre_holds.update(idx as int, new_v));
                    lemma_seq_sum_update(pre_holds, idx as int, new_v, f_vec_bid_refs(b));
                };
            };
        }
    }

    fn holds_push_new(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
            !old(self).holds.dom_spec().contains(holder),
            held_at(old(self).ghost_held@, bid) >= 1,
            seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_holds = self.holds.vals_spec();
        let ghost pre_gh = self.ghost_held@;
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(Seq::empty(), bid, f_bid_count(b));
                lemma_seq_sum_push(pre_holds, new_v, f_vec_bid_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        pre_holds,
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(Seq::empty(), bid, f_bid_count(b));
                    lemma_seq_sum_push(pre_holds, new_v, f_vec_bid_refs(b));
                };
            };
        }
    }

    pub(crate) fn holds_push(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, bid) >= 1,
            seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        match self.holds.find(&holder) {
            Some(idx) => self.holds_push_existing(idx, bid),
            None => self.holds_push_new(holder, bid),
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_holds, idx, f_vec_bid_refs(b));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ) by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            pre_holds,
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ));
                        lemma_seq_sum_swap_remove(pre_holds, idx, f_vec_bid_refs(b));
                    };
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).blocks@ == old(self).blocks@,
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let mut kept: DenseMap<(ClientId, OwnerId), (u64, u16)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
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
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + bid_seq_count(held@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + bid_seq_count(held@, b)
                <= held_at(old(self).ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(held@, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(prev) => bid_seq_count(prev@, b), None => 0nat },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_update(pre_borrows, idx, ins_held, f_vec_bid_refs(b));
                };
            }
            lemma_roles_ok_ghost_held_monotone(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
            old(self).borrows.lemma_wf_lens();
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_borrows, idx, f_vec_bid_refs(b));
                };
                assert forall|bid: BlockId|
                    held_at(self.ghost_priv@, bid) <= held_at(self.ghost_held@, bid)
                    && held_at(self.ghost_commit@, bid) <= held_at(self.ghost_held@, bid)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        bid,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
            final(self).completions.view() == old(self).completions.view().push((queue, request, completion)),
            final(self).asked.view() == old(self).asked.view(),
    {
        // A transfer refused or failed before its task started has no span to end.
        let _ = self.traces_remove((queue, request));
        self.completions.push_back((queue, request, completion));
    }

    /// Takes one request of a queue pair and produces its completion: now,
    /// when its stamps are reached, or when its task ends.
    /// Takes one queue-pair request synchronously (running any maintenance work to completion).
    ///
    /// Delegates to [`Self::take_budgeted`] with `usize::MAX` so synchronous and bounded-step
    /// execution share one unified path.
    pub fn take(&mut self, queue: QueueId, id: RequestId, request: Request)
        requires
            old(self).safe_inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.take_budgeted(queue, id, request, usize::MAX);
    }

    /// Dispatches one fast-path online request after R1 numbering succeeded.
    pub(crate) fn dispatch_online_request(
        &mut self,
        queue: QueueId,
        id: RequestId,
        request: Request,
    ) -> Taken
        requires
            old(self).safe_inv(),
            old(self).sessions.dom_spec().contains(queue.0),
            !old(self).copies.dom_spec().contains((queue, id)),
            !old(self).imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        match request {
            Request::Attach { owner, group } => self.attach(queue, owner, group),
            Request::Detach { owner, after } => self.detach(queue, owner, &after),
            Request::Grow { group, stamp, items } => self.grow(queue, id, group, stamp, items.as_slice()),
            // An answer or a move's end reaches the pool only as the token it answers
            // (`Input::Reply`): the Storage Server consumes the token it holds.
            Request::Reply { .. } | Request::Moved { .. } => Err(Cause::Request),
            Request::Instance => self.instance(queue),
            Request::Lease { arena } => self.lease(queue, arena),
            Request::Owners => Ok(Some(self.owners_of(queue.0))),
            Request::Take {
                owner,
                session,
                lent,
                class,
                at,
                count,
            } => self.take_lent(queue, owner, session, lent, class, at, count),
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
            } => match self.commit_imported(queue, owner, class, at, key, tokens, &after) {
                Ok(Some(completion)) => Ok(Some(completion)),
                Err(cause) => Err(cause),
                Ok(None) => match self.committed(queue, owner, class, at, &after) {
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
            },
            Request::Evict { .. } | Request::List | Request::Resize { .. } => Err(Cause::Request),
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
        }
    }

    /// R1: a request's number is above every number its queue pair's
    /// requests had, its queue pair is of an open session, and no in-flight task already uses
    /// `(queue, id)` (guarding against `ClientId` reuse while a closed session's task runs).
    pub(crate) fn numbered(&mut self, queue: QueueId, id: RequestId) -> (res: Result<(), Cause>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
            res.is_ok() ==> (
                final(self).sessions.dom_spec().contains(queue.0)
                && !final(self).copies.dom_spec().contains((queue, id))
                && !final(self).imports.dom_spec().contains((queue, id))
            ),
    {
        if self.sessions_find(queue.0).is_none() {
            return Err(Cause::Request);
        }
        if self.copies_find((queue, id)).is_some() || self.imports_find((queue, id)).is_some() {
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

    /// Looks up the owner named by a request (scoped to its session, R1), refusing lent or
    /// importing owners; returns the owner's index in `self.owners`.
    pub(crate) fn settled(&self, client: ClientId, owner: OwnerId) -> (res: Result<usize, Cause>)
        requires
            self.owners.wf(),
        ensures
            match res {
                Ok(idx) => idx < self.owners.keys_spec().len()
                    && self.owners.keys_spec()[idx as int] == (client, owner),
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

    /// The representation the blocks session `client` writes for class `class` hold
    /// ([`Block::encoding`]): the class's content and layout digests, zero for a class the
    /// session does not state.
    pub(crate) fn representation(&self, client: ClientId, class: u8) -> Encoding
        requires
            self.classes.wf(),
    {
        match self.class(client, class) {
            Ok(found) => (found.tensors, found.encoding),
            Err(_) => ([0u8; 32], [0u8; 32]),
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

    /// Spec form of [`Self::memory`].
    pub(crate) open spec fn memory_spec(&self, client: ClientId, group: GroupId) -> Memories {
        if self.groups.dom_spec().contains((client, group)) {
            Memories::one_spec(self.groups.map_view()[(client, group)].memory)
        } else {
            Memories::NONE
        }
    }

    /// A group's device memory.
    pub(crate) fn memory(&self, client: ClientId, group: GroupId) -> (res: Memories)
        requires
            self.groups.wf(),
        ensures
            res == self.memory_spec(client, group),
            self.groups.dom_spec().contains((client, group))
                && memories_indices_wf(self.groups.vals_spec(), self.regions@)
                ==> res.0 != 0,
    {
        match self.groups_find(client, group) {
            Some(idx) => {
                proof {
                    self.groups.lemma_map_view_at(idx as int);
                }
                Memories::one(self.groups.val_at(idx).memory)
            }
            None => Memories::NONE,
        }
    }

    /// Spec form of [`Self::lies_in`].
    pub(crate) open spec fn lies_in_spec(&self, region: u8, own: Memories) -> Memories {
        if (region as int) < self.regions@.len() {
            match self.regions@[region as int].memory_spec() {
                Some(m) => Memories::one_spec(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memory in which a block's run in `region` lies, for a group whose
    /// memory is `own`.
    pub(crate) fn lies_in(&self, region: u8, own: Memories) -> (res: Memories)
        ensures
            res == self.lies_in_spec(region, own),
            own.0 != 0 && memories_indices_wf(self.groups.vals_spec(), self.regions@)
                ==> res.0 != 0,
    {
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

    /// The primary writable device region of a group for a class (the single arena in single-arena
    /// mode, or `arena_rw` at index 0 in dual-arena `[arena_rw, arena_ro]` mode).
    pub(crate) fn region(&self, client: ClientId, group: GroupId, class: u8) -> (res: Result<u8, Cause>)
        requires
            self.groups.wf(),
        ensures
            res.is_ok() ==> self.groups.dom_spec().contains((client, group)),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        proof {
            self.groups.lemma_map_view_at(gidx as int);
        }
        let regs = &self.groups.val_at(gidx).regions;
        if (class as usize) < regs.len()
            && (regs[class as usize].len() == 1 || regs[class as usize].len() == 2)
        {
            Ok(regs[class as usize][0])
        } else {
            Err(Cause::Class)
        }
    }

    /// The immutable read-only device region (`arena_ro`, index 1) of a group for a class when
    /// opened in dual-arena mode (`[arena_rw, arena_ro]`), or `None` in single-arena mode.
    pub fn immutable_region(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
    ) -> (res: Option<u8>)
        requires
            self.inv(),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return None,
        };
        let regs = &self.groups.val_at(gidx).regions;
        if (class as usize) < regs.len() && regs[class as usize].len() == 2 {
            Some(regs[class as usize][1])
        } else {
            None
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

    /// Whether any in-flight copy or pending page placement in `client`'s session still targets
    /// `owner`, preventing cross-queue-pair `OwnerId` reuse after `Detach` while async work runs.
    fn owner_in_flight(&self, client: ClientId, owner: OwnerId) -> (res: bool)
        requires
            self.copies.wf(),
            self.placing.wf(),
        ensures
            !res ==> (
                (forall|task: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(task)
                        && task.0.0 == client
                        && 0 <= ci < self.copies.map_view()[task]@.len()
                    ==> !target_names_owner((#[trigger] self.copies.map_view()[task]@[ci]).to, owner))
                && (forall|pi: int|
                    0 <= pi < self.placing.vals_spec().len()
                    ==> !((#[trigger] self.placing.vals_spec()[pi]).queue.0 == client
                        && self.placing.vals_spec()[pi].owner == owner))
            ),
    {
        proof {
            self.copies.lemma_wf_lens();
            self.placing.lemma_wf_lens();
        }
        let mut ti: usize = 0;
        while ti < self.copies.len()
            invariant
                self.copies.wf(),
                self.copies.vals_spec().len() == self.copies.keys_spec().len(),
                0 <= ti <= self.copies.keys_spec().len(),
                forall|a: int, ci: int|
                    0 <= a < ti
                        && self.copies.keys_spec()[a].0.0 == client
                        && 0 <= ci < self.copies.vals_spec()[a]@.len()
                    ==> !target_names_owner((#[trigger] self.copies.vals_spec()[a]@[ci]).to, owner),
            decreases self.copies.keys_spec().len() - ti,
        {
            if self.copies.key_at(ti).0.0 == client {
                let list = self.copies.val_at(ti);
                let mut ci: usize = 0;
                while ci < list.len()
                    invariant
                        0 <= ti < self.copies.keys_spec().len(),
                        *list == self.copies.vals_spec()[ti as int],
                        0 <= ci <= list@.len(),
                        forall|k: int| 0 <= k < ci ==> !target_names_owner((#[trigger] list@[k]).to, owner),
                    decreases list@.len() - ci,
                {
                    let named = match list[ci].to {
                        Target::Owner { owner: o, .. } => o.0 == owner.0,
                        Target::Slot { owner: o } => o.0 == owner.0,
                        Target::Import { owner: o, .. } => o.0 == owner.0,
                        _ => false,
                    };
                    if named {
                        return true;
                    }
                    ci = ci + 1;
                }
            }
            ti = ti + 1;
        }
        let mut pi: usize = 0;
        while pi < self.placing.len()
            invariant
                self.placing.wf(),
                0 <= pi <= self.placing.keys_spec().len(),
                self.placing.vals_spec().len() == self.placing.keys_spec().len(),
                forall|j: int| 0 <= j < pi ==>
                    !((#[trigger] self.placing.vals_spec()[j]).queue.0 == client
                        && self.placing.vals_spec()[j].owner == owner),
            decreases self.placing.keys_spec().len() - pi,
        {
            let p = self.placing.val_at(pi);
            if p.queue.0 == client && p.owner.0 == owner.0 {
                return true;
            }
            pi = pi + 1;
        }
        proof {
            assert forall|task: (QueueId, RequestId), ci: int|
                self.copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= ci < self.copies.map_view()[task]@.len()
            implies !target_names_owner((#[trigger] self.copies.map_view()[task]@[ci]).to, owner) by {
                let a = choose|a: int|
                    0 <= a < self.copies.keys_spec().len() && self.copies.keys_spec()[a] == task;
                self.copies.lemma_map_view_at(a);
                assert(self.copies.vals_spec()[a]@[ci] == self.copies.map_view()[task]@[ci]);
            };
        }
        false
    }

    fn attach(&mut self, queue: QueueId, owner: OwnerId, group: GroupId) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let client = queue.0;
        // R1: an owner number is taken once on its queue pair, and once in its session, and may
        // not be reused while detached copies or placements still reference it.
        let taken = match self.numbers_find(queue) {
            Some(idx) => self.numbers.val_at(idx).0,
            None => 0,
        };
        if owner.0 <= taken
            || self.owners_find(client, owner).is_some()
            || self.owner_in_flight(client, owner)
        {
            return Err(Cause::Owner);
        }
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        proof {
            self.groups.lemma_map_view_at(gidx as int);
        }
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
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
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
            // The new owner's tables are empty: it pins nothing (P5).
            let none = |_b: BlockId| false;
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o.0 == client && none(b))
            by {
                if o == (client, owner) {
                    assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                        f_owner_table_shared_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                    by {};
                    lemma_seq_sum_zero(ins_o.tables@, f_owner_table_shared_refs(b));
                } else {
                    assert(self.owners.map_view()[o] == pre_owners_map[o]);
                }
            };
            lemma_pins_visible_owners(
                pre_owners_map,
                self.owners.map_view(),
                self.cache.map_view(),
                self.sessions.map_view(),
                client,
                none,
            );
            lemma_imported_sources_owners(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                pre_owners_map,
                self.owners.map_view(),
                self.sessions.map_view(),
                client,
                none,
            );
            self.ghost_held = Ghost(held_dec(pre_gh, block_id, 1));
            self.ghost_priv = Ghost(held_dec(pre_gp, block_id, 1));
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                    f_owner_table_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                by {};
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_refs(b));
                assert(owner_refs(ins_o, b) == if block_id == b { 1nat } else { 0nat });
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b)) + (if block_id == b { 1nat } else { 0nat })
                && seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b))
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                    f_owner_table_priv_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                        && f_owner_table_shared_refs(b)(ins_o.tables@[c]) == 0
                by {};
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_priv_refs(b));
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_shared_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_slot_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_priv_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(self.groups.dom_spec().contains((client, group)));
                assert(self.sessions.dom_spec().contains(client));
                assert forall|k: (ClientId, OwnerId)| #[trigger] self.owners.dom_spec().contains(k) implies {
                    &&& self.sessions.dom_spec().contains(k.0)
                    &&& (self.ghost_closing@ != Some(k.0)
                        ==> self.groups.dom_spec().contains((k.0, self.owners.map_view()[k].group)))
                } by {
                    if k == (client, owner) {
                        assert(self.owners.map_view()[k] == ins_o);
                    } else {
                        assert(pre_owners_map.dom().contains(k));
                        assert(self.owners.map_view()[k] == pre_owners_map[k]);
                    }
                };
            };
            assert(deferred_commits_wf(
                self.groups.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
            )) by {
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(!pre_owners_map.dom().contains((client, owner)));
                assert forall|gi: int, di: int|
                    0 <= gi < self.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                    (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.blocks@, d));
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self.ghost_commit@,
                    block_id,
                ));
                assert forall|task: (QueueId, RequestId), ci2: int|
                    self.copies.dom_spec().contains(task)
                        && 0 <= ci2 < (#[trigger] self.copies.map_view()[task])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[task]@[ci2]);
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == task.0.0 && o2 == ow
                        }
                        _ => true,
                    }
                } by {
                    let cp = self.copies.map_view()[task]@[ci2];
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            assert forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                            implies c2 == task.0.0 && o2 == ow by {
                                if (c2, o2) == (client, owner) {
                                    assert(cp.write == block_id);
                                    let tidx = choose|ti: int|
                                        0 <= ti < self.copies.keys_spec().len()
                                            && self.copies.keys_spec()[ti] == task;
                                    self.copies.lemma_wf_lens();
                                    self.copies.lemma_map_view_at(tidx);
                                    lemma_seq_sum_at(
                                        self.copies.vals_spec()[tidx]@,
                                        ci2,
                                        f_copy_slot_write_refs(block_id),
                                    );
                                    lemma_seq_sum_at(
                                        self.copies.vals_spec(),
                                        tidx,
                                        f_copy_list_slot_write_refs(block_id),
                                    );
                                } else {
                                    assert(pre_owners_map.dom().contains((c2, o2)));
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                }
                            };
                        }
                        _ => {}
                    }
                };
            };
            assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.blocks@.len()
                        && self.blocks@[bid as int].is_some()
                        && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    if oi < pre_owners.len() {
                        assert(self.owners.vals_spec()[oi] == pre_owners[oi]);
                    } else {
                        assert(self.owners.vals_spec()[oi] == ins_o);
                        assert(ins_o.tables@[cls]@.len() == 0);
                    }
                };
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
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + bid_seq_count(blocks@, b)
                <= held_at(old(self).ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                == held_at(old(self).ghost_held@, b),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost start_gh = self.ghost_held@;
        let ghost start_gp = self.ghost_priv@;
        let ghost start_gc = self.ghost_commit@;
        let mut si: usize = 0;
        while si < after.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, start_gh),
                self.ghost_priv@ == start_gp,
                self.ghost_commit@ == start_gc,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= si <= after@.len(),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(start_gp, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gc, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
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
                            self.ghost_priv@ == start_gp,
                            self.ghost_commit@ == start_gc,
                            keeps_outputs(*old(self), *self),
                            self.now == old(self).now,
                            self.regions@.len() == old(self).regions@.len(),
                            gidx < self.groups.keys_spec().len(),
                            0 <= bi <= blocks@.len(),
                            forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@.subrange(0, bi as int), b),
                            forall|b: BlockId| #[trigger] held_at(iter_gh, b) >= bid_seq_count(blocks@, b),
                            forall|b: BlockId| #[trigger] held_at(start_gp, b) <= held_at(iter_gh, b)
                                && held_at(start_gc, b) <= held_at(iter_gh, b),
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
                    let cloned = crate::collections::copy_vec(&blocks);
                    let mut at: usize = 0;
                    let def_len = self.groups.val_at(gidx).deferred.len();
                    while at < def_len && self.groups.val_at(gidx).deferred[at].0 <= stamp
                        invariant
                            self.inv(),
                            self.ghost_priv@ == start_gp,
                            self.ghost_commit@ == start_gc,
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
                        assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                            self.imported_sources.vals_spec(),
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
                                self.imported_sources.vals_spec(),
                                b,
                            ));
                            assert(new_grp.deferred@ =~= pre_grp.deferred@.insert(at as int, ins_item));
                            lemma_seq_sum_insert(pre_grp.deferred@, at as int, ins_item, f_deferred_pair_refs(b));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                        };
                        assert(roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                        )) by {
                            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                b,
                            ) by {
                                assert(block_roles_ok_fields(
                                    self.cache.vals_spec(),
                                    self.owners.vals_spec(),
                                    pre_groups,
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    pre_gh,
                                    self.ghost_priv@,
                                    self.ghost_commit@,
                                    b,
                                ));
                                assert(new_grp.deferred@ =~= pre_grp.deferred@.insert(at as int, ins_item));
                                lemma_seq_sum_insert(pre_grp.deferred@, at as int, ins_item, f_deferred_pair_commit_refs(b));
                                assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                            };
                        };
                        assert(deferred_commits_wf(
                            self.groups.vals_spec(),
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                        )) by {
                            assert forall|gi2: int, di2: int|
                                0 <= gi2 < self.groups.vals_spec().len()
                                    && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                            implies deferred_item_wf(
                                self.owners.vals_spec(),
                                self.owners.map_view(),
                                self.blocks@,
                                (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                            ) by {
                                if gi2 == gidx as int {
                                    if di2 < at as int {
                                        assert(new_grp.deferred@[di2] == pre_grp.deferred@[di2]);
                                    } else if di2 == at as int {
                                        assert(new_grp.deferred@[di2] == ins_item);
                                    } else {
                                        assert(new_grp.deferred@[di2] == pre_grp.deferred@[di2 - 1]);
                                    }
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                            assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                                (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                            by {
                                if gi2 == gidx as int {
                                    assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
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
                self.ghost_priv@ == start_gp,
                self.ghost_commit@ == start_gc,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= bi <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(start_gp, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gc, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
        let ghost pre_rem_gh = self.ghost_held@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(pre_rem_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_rem_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b) <= held_at(pre_rem_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_rem_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
        }
        let caps_before = if self.session_has_lend(queue.0) {
            self.snapshot_region_caps_for_peer(queue.0)
        } else {
            Vec::new()
        };
        let found = match self.owners_remove(queue.0, owner) {
            Some(f) => f,
            None => return Err(Cause::Owner),
        };
        let blocks = self.disown_owner(found);
        self.retire(queue.0, blocks, after);
        if caps_before.len() > 0 {
            self.notify_cap_lifted(&caps_before);
        }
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let mut writes: Vec<BlockId> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.copies.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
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
                        self.ghost_priv@ == old(self).ghost_priv@,
                        self.ghost_commit@ == old(self).ghost_commit@,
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
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                0 <= wi <= writes@.len(),
            decreases writes@.len() - wi,
        {
            self.disown_block(writes[wi]);
            wi = wi + 1;
        }
    }

    /// Removes one device or host block (whose `refs == 1`) from `self.cache` at `cidx`, removing
    /// the cache entry if empty, and transfers its 1 reference into `self.ghost_held`.
    #[verifier::spinoff_prover]
    fn cache_evict_at(&mut self, cidx: usize, dev_at: Option<usize>) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            match dev_at {
                Some(at) => {
                    &&& at < old(self).cache.vals_spec()[cidx as int].device@.len()
                    &&& {
                        let bid = old(self).cache.vals_spec()[cidx as int].device@[at as int].0;
                        (bid as int) < old(self).blocks@.len()
                            && old(self).blocks@[bid as int].is_some()
                            && old(self).blocks@[bid as int].unwrap().refs == 1
                    }
                }
                None => match old(self).cache.vals_spec()[cidx as int].host {
                    Some((hid, _, _)) => (hid as int) < old(self).blocks@.len()
                        && old(self).blocks@[hid as int].is_some()
                        && old(self).blocks@[hid as int].unwrap().refs == 1,
                    None => true,
                },
            },
        ensures
            final(self).inv(),
            match res {
                Some(left) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, left, 1))
                    && held_at(final(self).ghost_priv@, left) < held_at(final(self).ghost_held@, left)
                    && held_at(final(self).ghost_commit@, left) < held_at(final(self).ghost_held@, left),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            // The copy that leaves is the one at `dev_at` (the host copy when `None`); only the
            // cache changes.
            dev_at.is_some() || old(self).cache.vals_spec()[cidx as int].host.is_some() ==> res.is_some(),
            match res {
                Some(left) => {
                    &&& left == match dev_at {
                        Some(at) => old(self).cache.vals_spec()[cidx as int].device@[at as int].0,
                        None => old(self).cache.vals_spec()[cidx as int].host.unwrap().0,
                    }
                    &&& held_at(old(self).ghost_held@, left) == 0
                }
                None => true,
            },
            forall|b: BlockId| res != Some(b) ==>
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).blocks@ == old(self).blocks@,
            final(self).regions@ == old(self).regions@,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(cidx, &mut entry);
        let left: BlockId = match dev_at {
            Some(at) => entry.device.remove(at).0,
            None => match entry.host.take() {
                Some((hid, _, _)) => hid,
                None => {
                    self.cache.swap_val(cidx, &mut entry);
                    proof {
                        assert(self.cache.vals_spec() =~= pre_cache);
                        assert(self.cache.map_view() == old(self).cache.map_view());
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
            // Every device copy the entry keeps is one it had: every pin and every load fill
            // stays visible (P5).
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_entry,
                match dev_at {
                    Some(at) => Some(at as int),
                    None => None,
                },
                empty,
                self.cache.map_view(),
            );
        }
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, left, 1));
            let ghost dev_at_int: Option<int> = match dev_at {
                Some(at) => Some(at as int),
                None => None,
            };
            if dev_at_int.is_none() {
                let (hm, he) = match pre_entry.host {
                    Some((_, m, e)) => (m, e),
                    None => arbitrary(),
                };
                assert(pre_entry.host == Some((left, hm, he)));
            }
            lemma_cache_remove_single_ref_refs(
                self.blocks@,
                pre_cache,
                mid_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                left,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                self.ghost_commit@,
                left,
            ));
            lemma_cache_remove_single_ref_preserves_roles_inv(
                self.blocks@,
                pre_cache,
                mid_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                left,
            );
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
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
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.cache == old(self).cache,
                self.blocks@ == old(self).blocks@,
                keeps_outputs(*old(self), *self),
                cidx < self.cache.keys_spec().len(),
                dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache.vals_spec()[cidx as int].device@.len()
                        && {
                            let bid = self.cache.vals_spec()[cidx as int].device@[at as int].0;
                            (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().refs == 1
                        },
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

    /// Allocates up to `count` new blocks of `size` units each from `region`, as long as its free
    /// runs hold them: a region's blocks take its free units and evict nothing.
    pub(crate) fn obtain(
        &mut self,
        region: u8,
        class: u8,
        encoding: Encoding,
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
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            blocks@.len() <= count as nat,
            forall|j: int| 0 <= j < blocks@.len() ==> {
                let bid = #[trigger] blocks@[j];
                &&& (bid as int) < final(self).blocks@.len()
                &&& final(self).blocks@[bid as int].is_some()
                &&& final(self).blocks@[bid as int].unwrap().valid == valid
                &&& final(self).blocks@[bid as int].unwrap().has_storage_spec()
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
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut n: u32 = 0;
        while n < count
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                    == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b),
                self.ghost_commit@ == old(self).ghost_commit@,
                blocks@.len() == n as nat,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    let bid = #[trigger] blocks@[j];
                    &&& (bid as int) < self.blocks@.len()
                    &&& self.blocks@[bid as int].is_some()
                    &&& self.blocks@[bid as int].unwrap().valid == valid
                    &&& self.blocks@[bid as int].unwrap().has_storage_spec()
                },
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
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.blocks@.len() >= old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                    ==> self.blocks@[b] == old(self).blocks@[b],
                0 <= n <= count,
            decreases count - n,
        {
            match self.take_and_alloc_block(region, class, encoding, size, valid, 0) {
                Some(bid) => {
                    let ghost pre_b = blocks@;
                    blocks.push(bid);
                    proof {
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                        by {
                            lemma_seq_sum_push(pre_b, bid, f_bid_count(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                            == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b)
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

    /// Whether paged block `bid` holds any page still sitting in an epoch-private dual mutable
    /// arena (`kv_rw`, tagged [`LEDGER_MUTABLE`] or where `immutable_region_for(r).is_some()`)
    /// written by a different session (`paged.writer != client`). Each engine epoch maps its own
    /// private `MutableArena`, so another session must never pin or take an unpublished `kv_rw`
    /// block even after the writer session has closed; published blocks whose pages lie in
    /// `ImmutableArena` (`kv_ro`) remain freely shareable across sessions.
    pub(crate) fn block_in_foreign_dual_mutable(&self, client: ClientId, bid: BlockId) -> bool
        requires
            self.inv(),
    {
        if bid >= self.blocks.len() {
            return false;
        }
        let paged = match &self.blocks[bid] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        if paged.writer == client {
            return false;
        }
        if paged.tag == LEDGER_MUTABLE {
            return true;
        }
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                self.inv(),
                0 <= i <= paged.pages@.len(),
            decreases paged.pages@.len() - i,
        {
            if let crate::storage::Location::Page(p) = paged.pages[i] {
                if p.arena <= 255 && self.immutable_region_for(p.arena as u8).is_some() {
                    return true;
                }
            }
            i = i + 1;
        }
        false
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
                Some(bid) => (bid as int) < self.blocks@.len()
                    && self.blocks@[bid as int].is_some()
                    && seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid)) == 1
                    // The block's one device copy is one `client`'s session sees (P5).
                    && block_seen_map(self.cache.map_view(), self.sessions.map_view(), bid, client),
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
        // Only a copy in the group's own representation serves it: another element type, block
        // layout or number of ranks holds the same content in bytes its kernels do not read.
        let wanted = self.representation(client, class);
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
            let held = self.block_encoding(bid);
            if placed
                && bytes32_eq(&held.0, &wanted.0)
                && bytes32_eq(&held.1, &wanted.1)
                && self.block_valid(bid).meets(memory)
                && self.visible(maker, client)
                && !self.block_in_foreign_dual_mutable(client, bid)
            {
                proof {
                    self.cache.lemma_wf_lens();
                    lemma_seq_sum_at(entry.device@, i as int, f_device_refs(bid));
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_refs(bid));
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_device_refs(bid));
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        bid,
                    ));
                    self.lemma_held_is_live(bid);
                    assert forall|k: Key, d: int|
                        self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
                            && (#[trigger] self.cache.map_view()[k].device@[d]).0 == bid
                        implies spec_visible_client(self.sessions.map_view(), self.cache.map_view()[k].device@[d].1, client)
                    by {
                        let c2 = choose|c: int| 0 <= c < self.cache.keys_spec().len() && self.cache.keys_spec()[c] == k;
                        self.cache.lemma_map_view_at(c2);
                        lemma_device_copy_unique(self.cache.vals_spec(), bid, cidx as int, i as int, c2, d);
                    };
                }
                return Some(bid);
            }
            i = i + 1;
        }
        None
    }

    fn pin_collect_blocks(
        &self,
        queue: QueueId,
        client: ClientId,
        group: GroupId,
        class: u8,
        keys: &[Key],
    ) -> (blocks: Vec<BlockId>)
        requires
            self.inv(),
        ensures
            blocks@.len() <= keys@.len(),
            forall|j: int| 0 <= j < blocks@.len() ==> block_seen_map(
                self.cache.map_view(),
                self.sessions.map_view(),
                #[trigger] blocks@[j],
                client,
            ),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < self.blocks@.len()
                &&& self.blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(self.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
            },
    {
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                0 <= ki <= keys@.len(),
                blocks@.len() == ki,
                forall|j: int| 0 <= j < blocks@.len() ==> block_seen_map(
                    self.cache.map_view(),
                    self.sessions.map_view(),
                    #[trigger] blocks@[j],
                    client,
                ),
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    &&& (blocks@[j] as int) < self.blocks@.len()
                    &&& self.blocks@[blocks@[j] as int].is_some()
                    &&& seq_sum(self.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
                },
            decreases keys@.len() - ki,
        {
            // A page another queue pair's workers move is repointed in their tables alone, and a
            // block whose device pages extend past what `client` maps in a segmented device region
            // cannot be addressed by `client`: the pin stops short of that block, as at a key no
            // device copy serves.
            match self.usable(client, group, class, &keys[ki]) {
                Some(bid) => {
                    if self.moved_elsewhere(queue, bid)
                        || !self.block_within_client_mapped(client, bid)
                    {
                        break;
                    }
                    blocks.push(bid);
                    ki = ki + 1;
                }
                None => break,
            }
        }
        blocks
    }

    fn pin_count_host(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        keys: &[Key],
        start: usize,
    ) -> u32
        requires
            self.inv(),
            start <= keys@.len(),
    {
        let mut host: u32 = 0;
        let mut hi: usize = start;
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
        host
    }

    fn pin_retain_blocks(&mut self, blocks: &Vec<BlockId>) -> (stated: Vec<Vec<Page>>)
        requires
            old(self).inv(),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < old(self).blocks@.len()
                &&& old(self).blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
            },
        ensures
            final(self).inv(),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < final(self).blocks@.len()
                &&& final(self).blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
            },
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
    {
        let ghost start_gh = self.ghost_held@;
        let mut stated: Vec<Vec<Page>> = Vec::with_capacity(blocks.len());
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.sessions == old(self).sessions,
                self.imported_sources == old(self).imported_sources,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    &&& (blocks@[j] as int) < self.blocks@.len()
                    &&& self.blocks@[blocks@[j] as int].is_some()
                    &&& seq_sum(self.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
                },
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
        stated
    }

    fn pin_insert_table_entries(
        table: &mut Vec<(u32, Held)>,
        blocks: &Vec<BlockId>,
        at: u32,
        _pool_blocks: Ghost<Seq<Option<Block>>>,
    )
        requires
            table_sorted(old(table)@),
            blocks@.len() <= u32::MAX as int - at as int,
            forall|k: int|
                0 <= k < old(table)@.len()
                ==> !(at <= (#[trigger] old(table)@[k]).0
                    && old(table)@[k].0 < at + blocks@.len()),
            forall|k: int|
                0 <= k < old(table)@.len() ==> match (#[trigger] old(table)@[k]).1 {
                    Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                        && _pool_blocks@[bid as int].is_some()
                        && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                },
        ensures
            table_sorted(final(table)@),
            forall|b: BlockId|
                owner_table_refs(final(table)@, b)
                    == owner_table_refs(old(table)@, b) + bid_seq_count(blocks@, b),
            forall|b: BlockId|
                owner_table_priv_refs(final(table)@, b)
                    == owner_table_priv_refs(old(table)@, b),
            forall|b: BlockId|
                owner_table_shared_refs(final(table)@, b)
                    == owner_table_shared_refs(old(table)@, b) + bid_seq_count(blocks@, b),
            forall|p: u32, bid: BlockId|
                table_lookup_spec(old(table)@, p) == Some(Held::Private(bid))
                    ==> table_lookup_spec(final(table)@, p) == Some(Held::Private(bid)),
            forall|k: int|
                0 <= k < final(table)@.len() ==> match (#[trigger] final(table)@[k]).1 {
                    Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                        && _pool_blocks@[bid as int].is_some()
                        && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                },
    {
        let ghost pre_tbl = table@;
        let mut pos_off: usize = 0;
        while pos_off < blocks.len()
            invariant
                0 <= pos_off <= blocks@.len(),
                blocks@.len() <= u32::MAX as int - at as int,
                table_sorted(table@),
                forall|k: int|
                    0 <= k < table@.len()
                    ==> !(at + pos_off <= (#[trigger] table@[k]).0
                        && table@[k].0 < at + blocks@.len()),
                forall|b: BlockId|
                    owner_table_refs(table@, b)
                        == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off as int), b),
                forall|b: BlockId|
                    owner_table_priv_refs(table@, b)
                        == owner_table_priv_refs(pre_tbl, b),
                forall|b: BlockId|
                    owner_table_shared_refs(table@, b)
                        == owner_table_shared_refs(pre_tbl, b)
                            + bid_seq_count(blocks@.subrange(0, pos_off as int), b),
                forall|p: u32, bid: BlockId|
                    table_lookup_spec(pre_tbl, p) == Some(Held::Private(bid))
                        ==> table_lookup_spec(table@, p) == Some(Held::Private(bid)),
                forall|k: int|
                    0 <= k < table@.len() ==> match (#[trigger] table@[k]).1 {
                        Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                            && _pool_blocks@[bid as int].is_some()
                            && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    },
            decreases blocks@.len() - pos_off,
        {
            if (pos_off as u64) <= (u32::MAX as u64) - (at as u64) {
                let pos = at + (pos_off as u32);
                let ghost before_t = table@;
                let bid_i = blocks[pos_off];
                let _prev_h = table_insert(table, pos, Held::Shared(bid_i));
                proof {
                    assert(!table_has_pos(before_t, pos));
                    assert(_prev_h.is_none());
                    let lo = choose|lo: int|
                        0 <= lo <= before_t.len()
                        && table@ =~= before_t.insert(lo, (pos, Held::Shared(bid_i)));
                    assert forall|k: int|
                        0 <= k < table@.len()
                        implies !(at + pos_off + 1 <= (#[trigger] table@[k]).0
                            && table@[k].0 < at + blocks@.len())
                    by {
                        if k == lo {
                            assert(table@[k].0 == pos);
                        } else if k < lo {
                            assert(table@[k] == before_t[k]);
                        } else {
                            assert(table@[k] == before_t[k - 1]);
                        }
                    };
                    assert forall|k: int|
                        0 <= k < table@.len()
                    implies match (#[trigger] table@[k]).1 {
                        Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                            && _pool_blocks@[bid as int].is_some()
                            && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        if k == lo {
                            assert(table@[k].1 == Held::Shared(bid_i));
                        } else if k < lo {
                            assert(table@[k] == before_t[k]);
                        } else {
                            assert(table@[k] == before_t[k - 1]);
                        }
                    };
                    assert forall|p: u32, bid: BlockId|
                        table_lookup_spec(pre_tbl, p) == Some(Held::Private(bid))
                    implies table_lookup_spec(table@, p) == Some(Held::Private(bid)) by {
                        assert(table_lookup_spec(before_t, p) == Some(Held::Private(bid)));
                        assert(p != pos);
                    };
                    assert(blocks@.subrange(0, pos_off + 1).drop_last() =~= blocks@.subrange(0, pos_off as int));
                    assert(blocks@.subrange(0, pos_off + 1).last() == bid_i);
                    assert forall|b: BlockId|
                        owner_table_refs(table@, b)
                            == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off + 1), b)
                        && owner_table_shared_refs(table@, b)
                            == owner_table_shared_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off + 1), b)
                    by {
                        lemma_seq_sum_push(blocks@.subrange(0, pos_off as int), bid_i, f_bid_count(b));
                    };
                }
            }
            pos_off = pos_off + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
    }

    #[verifier::spinoff_prover]
    proof fn lemma_pin_attach_refs(
        blocks_pool: Seq<Option<Block>>,
        cache_vals: Seq<Entry>,
        pre_owners: Seq<Owner>,
        new_owners: Seq<Owner>,
        groups_vals: Seq<Group>,
        holds_vals: Seq<Vec<BlockId>>,
        borrows_vals: Seq<Vec<BlockId>>,
        placing_vals: Seq<Placing>,
        copies_vals: Seq<Vec<Copy>>,
        imported_vals: Seq<BlockId>,
        pre_gh: spec_fn(BlockId) -> nat,
        new_gh: spec_fn(BlockId) -> nat,
        ghost_priv: spec_fn(BlockId) -> nat,
        ghost_commit: spec_fn(BlockId) -> nat,
        oidx: int,
        class: int,
        pre_owner: Owner,
        new_owner: Owner,
        blocks: Seq<BlockId>,
    )
        requires
            0 <= oidx < pre_owners.len(),
            pre_owners[oidx] == pre_owner,
            new_owners =~= pre_owners.update(oidx, new_owner),
            0 <= class < pre_owner.tables@.len(),
            new_owner.slot == pre_owner.slot,
            new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
            new_gh == held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks, b)),
            forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks, b),
            forall|j: int| 0 <= j < blocks.len() ==>
                seq_sum(cache_vals, f_entry_device_refs(blocks[j])) == 1,
            forall|b: BlockId|
                owner_table_refs(new_owner.tables@[class]@, b)
                    == owner_table_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|b: BlockId|
                owner_table_priv_refs(new_owner.tables@[class]@, b)
                    == owner_table_priv_refs(pre_owner.tables@[class]@, b),
            forall|b: BlockId|
                owner_table_shared_refs(new_owner.tables@[class]@, b)
                    == owner_table_shared_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|b: BlockId| #[trigger] block_refs_ok_fields(
                blocks_pool, pre_gh, cache_vals, pre_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ),
            roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit,
            ),
        ensures
            forall|b: BlockId| #[trigger] block_refs_ok_fields(
                blocks_pool, new_gh, cache_vals, new_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ),
            roles_ok_fields(
                cache_vals, new_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, new_gh, ghost_priv, ghost_commit,
            ),
            forall|b: BlockId|
                seq_sum(new_owners, f_owner_priv_refs(b)) == seq_sum(pre_owners, f_owner_priv_refs(b)),
    {
        assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks_pool, new_gh, cache_vals, new_owners, groups_vals,
            holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
        ) by {
            assert(block_refs_ok_fields(
                blocks_pool, pre_gh, cache_vals, pre_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_refs(b));
        };
        assert forall|b: BlockId|
            seq_sum(new_owners, f_owner_slot_refs(b)) == seq_sum(pre_owners, f_owner_slot_refs(b))
            && seq_sum(new_owners, f_owner_priv_refs(b)) == seq_sum(pre_owners, f_owner_priv_refs(b))
            && seq_sum(new_owners, f_owner_shared_refs(b)) == seq_sum(pre_owners, f_owner_shared_refs(b)) + bid_seq_count(blocks, b)
        by {
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_slot_refs(b));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_priv_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_priv_refs(b));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_shared_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_shared_refs(b));
        };
        assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache_vals, new_owners, groups_vals, holds_vals, copies_vals,
            imported_vals, new_gh, ghost_priv, ghost_commit, b,
        ) by {
            assert(block_roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit, b,
            ));
            if seq_sum(cache_vals, f_entry_device_refs(b)) != 1 {
                assert forall|j: int| 0 <= j < blocks.len() implies
                    f_bid_count(b)(#[trigger] blocks[j]) == 0
                by {};
                lemma_seq_sum_zero(blocks, f_bid_count(b));
            }
        };
    }

    #[verifier::spinoff_prover]
    proof fn lemma_pin_attach_visibility(
        pre_owners_map: Map<(ClientId, OwnerId), Owner>,
        new_owners_map: Map<(ClientId, OwnerId), Owner>,
        cache_map: Map<Key, Entry>,
        sessions_map: Map<ClientId, u64>,
        imported_keys: Seq<ImportSourceKey>,
        imported_vals: Seq<BlockId>,
        blocks_pool: Seq<Option<Block>>,
        cache_vals: Seq<Entry>,
        pre_owners: Seq<Owner>,
        groups_vals: Seq<Group>,
        holds_vals: Seq<Vec<BlockId>>,
        copies_vals: Seq<Vec<Copy>>,
        pre_gh: spec_fn(BlockId) -> nat,
        ghost_priv: spec_fn(BlockId) -> nat,
        ghost_commit: spec_fn(BlockId) -> nat,
        client: ClientId,
        owner: OwnerId,
        class: int,
        pre_owner: Owner,
        new_owner: Owner,
        blocks: Seq<BlockId>,
    )
        requires
            pre_owners_map.dom().contains((client, owner)),
            pre_owners_map[(client, owner)] == pre_owner,
            new_owners_map =~= pre_owners_map.insert((client, owner), new_owner),
            0 <= class < pre_owner.tables@.len(),
            new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
            forall|b: BlockId|
                owner_table_shared_refs(new_owner.tables@[class]@, b)
                    == owner_table_shared_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|j: int| 0 <= j < blocks.len() ==> block_seen_map(
                cache_map, sessions_map, #[trigger] blocks[j], client,
            ),
            pins_visible_wf(pre_owners_map, cache_map, sessions_map),
            imported_sources_wf(imported_keys, imported_vals, blocks_pool, pre_owners_map, sessions_map),
            roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit,
            ),
            forall|j: int| 0 <= j < blocks.len() ==>
                seq_sum(cache_vals, f_entry_device_refs(blocks[j])) == 1,
            forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks, b),
        ensures
            pins_visible_wf(new_owners_map, cache_map, sessions_map),
            imported_sources_wf(imported_keys, imported_vals, blocks_pool, new_owners_map, sessions_map),
    {
        let added = |b: BlockId| blocks.contains(b);
        assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(new_owners_map, o, b)
            implies owner_pins(pre_owners_map, o, b) || (o.0 == client && added(b))
        by {
            if o == (client, owner) {
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class,
                    new_owner.tables@[class],
                    f_owner_table_shared_refs(b),
                );
                if !blocks.contains(b) {
                    assert forall|j: int| 0 <= j < blocks.len() implies
                        f_bid_count(b)(#[trigger] blocks[j]) == 0
                    by {};
                    lemma_seq_sum_zero(blocks, f_bid_count(b));
                }
            } else {
                assert(new_owners_map[o] == pre_owners_map[o]);
            }
        };
        assert forall|k: Key, d: int|
            cache_map.dom().contains(k) && 0 <= d < cache_map[k].device@.len()
                && added((#[trigger] cache_map[k].device@[d]).0)
        implies spec_visible_client(sessions_map, cache_map[k].device@[d].1, client)
        by {
            let j = choose|j: int| 0 <= j < blocks.len() && blocks[j] == cache_map[k].device@[d].0;
            assert(block_seen_map(cache_map, sessions_map, blocks[j], client));
        };
        lemma_pins_visible_owners(pre_owners_map, new_owners_map, cache_map, sessions_map, client, added);
        lemma_pin_imported_sources(
            imported_keys, imported_vals, blocks_pool, pre_owners_map, new_owners_map, sessions_map,
            cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
            pre_gh, ghost_priv, ghost_commit, blocks, client,
        );
    }

    #[verifier::spinoff_prover]
    fn pin(&mut self, queue: QueueId, owner: OwnerId, class: u8, at: u32, keys: &[Key]) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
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
        let blocks = self.pin_collect_blocks(queue, client, group, class, keys);
        if blocks.len() > (u32::MAX as usize)
            || !self.free_positions(client, owner, class, at, blocks.len() as u32)
        {
            return Err(Cause::Position);
        }
        let host = self.pin_count_host(client, group, class, keys, blocks.len());
        let stated = self.pin_retain_blocks(&blocks);

        if let Some(oidx) = self.owners_find(client, owner) {
            proof {
                self.owners.lemma_map_view_at(oidx as int);
            }
            let ghost pre_owners = self.owners.vals_spec();
            let ghost pre_owners_map = self.owners.map_view();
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
                Self::pin_insert_table_entries(
                    &mut found.tables[class as usize],
                    &blocks,
                    at,
                    Ghost(self.blocks@),
                );
            }
            let ghost new_owner = found;
            self.owners.swap_val(oidx, &mut found);
            proof {
                self.owners.lemma_map_view_at(oidx as int);
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner);
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                assert(owner_tables_wf(self.owners.map_view())) by {
                    assert forall|ok: (ClientId, OwnerId), c: int|
                        self.owners.map_view().dom().contains(ok)
                            && 0 <= c < (#[trigger] self.owners.map_view()[ok].tables@).len()
                    implies table_sorted((#[trigger] self.owners.map_view()[ok].tables@[c])@) by {
                        if ok != (client, owner) {
                            assert(self.owners.map_view()[ok] == pre_owners_map[ok]);
                        }
                    };
                };
                self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks@, b)));
                Self::lemma_pin_attach_refs(
                    self.blocks@,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    oidx as int,
                    class as int,
                    pre_owner,
                    new_owner,
                    blocks@,
                );
                assert(deferred_commits_wf(
                    self.groups.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                )) by {
                    assert forall|gi: int, di: int|
                        0 <= gi < self.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                    implies deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                    ) by {
                        let d = self.groups.vals_spec()[gi].deferred@[di].1;
                        assert(deferred_item_wf(pre_owners, pre_owners_map, self.blocks@, d));
                    };
                };
                assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                    assert forall|task: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(task)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[task])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.map_view()[task]@[ci]);
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == ow
                            }
                            _ => true,
                        }
                    } by {
                        let cp = self.copies.map_view()[task]@[ci];
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                assert forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                implies c2 == task.0.0 && o2 == ow by {
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                };
                            }
                            _ => {}
                        }
                    };
                };
                assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                    assert forall|oi: int, cls: int, j: int|
                        0 <= oi < self.owners.vals_spec().len()
                            && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                            && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                    implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                        Held::Private(bid) => (bid as int) < self.blocks@.len()
                            && self.blocks@[bid as int].is_some()
                            && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        if oi != oidx as int {
                            assert(self.owners.vals_spec()[oi] == pre_owners[oi]);
                        } else if cls != class as int {
                            assert(self.owners.vals_spec()[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                        }
                    };
                };
                Self::lemma_pin_attach_visibility(
                    pre_owners_map,
                    self.owners.map_view(),
                    self.cache.map_view(),
                    self.sessions.map_view(),
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.blocks@,
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    client,
                    owner,
                    class as int,
                    pre_owner,
                    new_owner,
                    blocks@,
                );
            }
        }

        // The queue pair's tables name the pinned blocks' pages from now on: a paged block is
        // moved by no allocator but its own lessee's, whose workers alone repoint tables.
        let mut pi: usize = 0;
        while pi < blocks.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                held_eq(self.ghost_priv@, old(self).ghost_priv@),
                self.ghost_commit@ == old(self).ghost_commit@,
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

    /// Removes positions `at..at + count` from `owner`'s table of `class` and transfers their
    /// block references into `ghost_held`, returning the removed entries.
    #[verifier::spinoff_prover]
    fn owner_table_remove_range(
        &mut self,
        oidx: usize,
        class: u8,
        at: u32,
        count: u32,
    ) -> (removed: Vec<Held>)
        requires
            old(self).inv(),
            oidx < old(self).owners.keys_spec().len(),
            (class as usize) < old(self).owners.vals_spec()[oidx as int].tables@.len(),
            count > 0,
            count <= u32::MAX - at,
        ensures
            final(self).inv(),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b)
                    + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let end = at + count;
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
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
                    forall|b: BlockId|
                        owner_table_priv_refs(pre_tbl, b)
                            == owner_table_priv_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat }),
                    forall|b: BlockId|
                        owner_table_shared_refs(pre_tbl, b)
                            == owner_table_shared_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat }),
                    forall|p: u32|
                        table_lookup_spec(found.tables@[class as int]@, p)
                            == if at <= p && p < pos { None } else { table_lookup_spec(pre_tbl, p) },
                    forall|k: int|
                        0 <= k < found.tables@[class as int]@.len() ==> match (#[trigger] found.tables@[class as int]@[k]).1 {
                            Held::Private(bid) => (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        },
                decreases end - pos,
            {
                let ghost before_t = found.tables@[class as int]@;
                if let Some(held) = table_remove(&mut found.tables[class as usize], pos) {
                    let ghost pre_rem = removed@;
                    removed.push(held);
                    proof {
                        assert forall|b: BlockId|
                            owner_table_refs(pre_tbl, b)
                                == owner_table_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat })
                            && owner_table_priv_refs(pre_tbl, b)
                                == owner_table_priv_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat })
                            && owner_table_shared_refs(pre_tbl, b)
                                == owner_table_shared_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat })
                        by {
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat },
                            );
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat },
                            );
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat },
                            );
                        };
                    }
                }
                proof {
                    assert forall|k: int|
                        0 <= k < found.tables@[class as int]@.len()
                    implies match (#[trigger] found.tables@[class as int]@[k]).1 {
                        Held::Private(bid) => (bid as int) < self.blocks@.len()
                            && self.blocks@[bid as int].is_some()
                            && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        let cur_t = found.tables@[class as int]@;
                        let pair = cur_t[k];
                        assert(table_lookup_spec(cur_t, pair.0) == Some(pair.1)) by {
                            assert(table_sorted(cur_t));
                            let k2 = choose|m: int| 0 <= m < cur_t.len() && cur_t[m].0 == pair.0;
                            if k2 < k {
                                assert(cur_t[k2].0 < cur_t[k].0);
                            } else if k < k2 {
                                assert(cur_t[k].0 < cur_t[k2].0);
                            }
                        };
                        assert(pair.0 != pos);
                        assert(table_lookup_spec(before_t, pair.0) == Some(pair.1));
                        let bk = choose|m: int| 0 <= m < before_t.len() && (#[trigger] before_t[m]).0 == pair.0;
                        assert(0 <= bk < before_t.len() && before_t[bk].1 == pair.1);
                    };
                }
                pos = pos + 1;
            }
        }
        let ghost new_owner = found;
        self.owners.swap_val(oidx, &mut found);
        proof {
            // Releasing positions only removes pins (P5).
            let okey = self.owners.keys_spec()[oidx as int];
            let (client, owner) = okey;
            old(self).owners.lemma_map_view_at(oidx as int);
            assert(pre_owners_map[okey] == pre_owner);
            assert(self.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert forall|b: BlockId| #[trigger] owner_shared_refs(new_owner, b) > 0
                implies owner_shared_refs(pre_owners_map[okey], b) > 0
            by {
                if (class as int) < pre_owner.tables@.len() {
                    assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                    lemma_seq_sum_update(
                        pre_owner.tables@,
                        class as int,
                        new_owner.tables@[class as int],
                        f_owner_table_shared_refs(b),
                    );
                } else {
                    assert(new_owner == pre_owner);
                }
            };
            lemma_pins_visible_owner_same(
                pre_owners_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                okey,
                new_owner,
            );
            lemma_imported_sources_owner_same(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                pre_owners_map,
                self.sessions.map_view(),
                okey,
                new_owner,
            );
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
                self.imported_sources.vals_spec(),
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
                    self.imported_sources.vals_spec(),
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
            assert forall|b: BlockId|
                seq_sum(self.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
                && seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b))
                    + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat })
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.owners.vals_spec(), f_owner_shared_refs(b))
                    + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat })
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_priv_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_shared_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        pre_owners,
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(deferred_commits_wf(
                self.groups.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
            )) by {
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner) by {
                    old(self).owners.lemma_map_view_at(oidx as int);
                };
                assert forall|gi: int, di: int|
                    0 <= gi < self.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                    (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.blocks@, d));
                    match d {
                        Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                            if seq_sum(self.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                                assert(block_roles_ok_fields(
                                    self.cache.vals_spec(),
                                    pre_owners,
                                    self.groups.vals_spec(),
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    pre_gh,
                                    self.ghost_priv@,
                                    self.ghost_commit@,
                                    b2,
                                ));
                                assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) == 1);
                                assert(seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b2 => 1nat, _ => 0nat }) == 0);
                                if (dq.0, oid) == (client, owner) && c2 == class && at <= at2 && at2 < end {
                                    assert(table_lookup_spec(pre_tbl, at2) == Some(Held::Private(b2)));
                                    let j = choose|j: int| 0 <= j < pre_tbl.len() && pre_tbl[j].0 == at2;
                                    assert(pre_tbl[j].1 == Held::Private(b2));
                                    lemma_seq_sum_at(pre_tbl, j, f_held_priv_refs(b2));
                                    assert(owner_table_priv_refs(new_owner.tables@[class as int]@, b2) == owner_table_priv_refs(pre_tbl, b2));
                                    assert(table_lookup_spec(new_owner.tables@[class as int]@, at2).is_none());
                                    let nt = new_owner.tables@[class as int]@;
                                    assert(owner_table_priv_refs(nt, b2) >= 1);
                                    if forall|m: int| 0 <= m < nt.len() ==> f_held_priv_refs(b2)(#[trigger] nt[m]) == 0 {
                                        lemma_seq_sum_zero(nt, f_held_priv_refs(b2));
                                    }
                                    let m = choose|m: int| 0 <= m < nt.len() && f_held_priv_refs(b2)(#[trigger] nt[m]) > 0;
                                    let p2 = nt[m].0;
                                    assert(table_lookup_spec(nt, p2) == Some(Held::Private(b2))) by {
                                        let m2 = choose|k: int| 0 <= k < nt.len() && nt[k].0 == p2;
                                        if m2 < m { assert(nt[m2].0 < nt[m].0); }
                                        else if m < m2 { assert(nt[m].0 < nt[m2].0); }
                                    };
                                    assert(p2 != at2);
                                    assert(table_lookup_spec(pre_tbl, p2) == Some(Held::Private(b2)));
                                    let j2 = choose|k: int| 0 <= k < pre_tbl.len() && pre_tbl[k].0 == p2;
                                    assert(j2 != j);
                                    if j < j2 {
                                        crate::collections::lemma_seq_sum_two_at(pre_tbl, j, j2, f_held_priv_refs(b2));
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(pre_tbl, j2, j, f_held_priv_refs(b2));
                                    }
                                    lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_priv_refs(b2));
                                    lemma_seq_sum_at(pre_owners, oidx as int, f_owner_priv_refs(b2));
                                }
                            }
                        }
                        _ => {}
                    }
                };
            };
            lemma_slot_copies_wf_same_slot(
                self.copies.map_view(),
                pre_owners_map,
                self.owners.map_view(),
                okey,
                new_owner,
            );
            assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.blocks@.len()
                        && self.blocks@[bid as int].is_some()
                        && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    if oi != oidx as int {
                        assert(self.owners.vals_spec()[oi] == pre_owners[oi]);
                    } else if cls != class as int {
                        assert(self.owners.vals_spec()[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                    }
                };
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    pre_owners,
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
        }
        removed
    }

    #[verifier::spinoff_prover]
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
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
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

        let ghost pre_gh = self.ghost_held@;
        let removed = self.owner_table_remove_range(oidx, class, at, count);

        let mut blocks: Vec<BlockId> = Vec::with_capacity(removed.len());
        let mut i: usize = 0;
        while i < removed.len()
            invariant
                self.inv(),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(pre_gh, b)
                        + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(pre_gh, b),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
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
            ghost_held_empty_map(old(self).ghost_commit@),
        ensures
            final(self).inv(),
            match res {
                Ok(bid) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, bid, 1))
                    &&& held_eq(final(self).ghost_commit@, held_inc(old(self).ghost_commit@, bid, 1))
                    &&& (bid as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[bid as int].is_some()
                    &&& final(self).blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& final(self).blocks@[bid as int].unwrap().has_storage_spec()
                    &&& owner_priv_at_ok(
                        final(self).owners.vals_spec(),
                        final(self).owners.map_view(),
                        queue.0,
                        owner,
                        class,
                        at,
                        bid,
                    )
                }
                Err(_) => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_commit@ == old(self).ghost_commit@
                }
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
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
            lemma_seq_sum_at(tbl, j, f_held_priv_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
            self.lemma_held_is_live(bid);
            assert(self.blocks@[bid as int].unwrap().valid.nonempty_spec());
        }
        // A position whose commit waits is not committed again.
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.blocks@ == old(self).blocks@,
                self.owners == old(self).owners,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                0 <= gi <= self.groups.keys_spec().len(),
                forall|g2: int, d2: int|
                    0 <= g2 < gi && 0 <= d2 < (#[trigger] self.groups.vals_spec()[g2]).deferred@.len()
                    ==> match (#[trigger] self.groups.vals_spec()[g2].deferred@[d2]).1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. } =>
                            !(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at),
                        _ => true,
                    },
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    self.blocks@ == old(self).blocks@,
                    self.owners == old(self).owners,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@ == old(self).regions@,
                    self.groups == old(self).groups,
                    gi < self.groups.keys_spec().len(),
                    *deferred == self.groups.vals_spec()[gi as int].deferred,
                    0 <= di <= deferred@.len(),
                    forall|d2: int|
                        0 <= d2 < di ==> match (#[trigger] deferred@[d2]).1 {
                            Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. } =>
                                !(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at),
                            _ => true,
                        },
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
        proof {
            // Prove no waiting `Deferred::Commit` in `self.groups` targets `bid`.
            self.groups.lemma_wf_lens();
            self.owners.lemma_wf_lens();
            assert(block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                bid,
            ));
            assert(seq_sum(self.owners.vals_spec(), f_owner_priv_refs(bid)) == 1);
            assert forall|g2: int| 0 <= g2 < self.groups.vals_spec().len() implies
                f_group_commit_refs(bid)(#[trigger] self.groups.vals_spec()[g2]) == 0
            by {
                let def = self.groups.vals_spec()[g2].deferred@;
                assert forall|d2: int| 0 <= d2 < def.len() implies
                    f_deferred_pair_commit_refs(bid)(#[trigger] def[d2]) == 0
                by {
                    match def[d2].1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, block: db, .. } => {
                            if db == bid {
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    def[d2].1,
                                ));
                                assert(self.owners.dom_spec().contains((of.0, other)));
                                let oi2 = choose|m: int|
                                    0 <= m < self.owners.keys_spec().len()
                                        && self.owners.keys_spec()[m] == (of.0, other);
                                self.owners.lemma_map_view_at(oi2);
                                let tbl2 = self.owners.vals_spec()[oi2].tables@[kind as int]@;
                                let j2 = choose|m: int| 0 <= m < tbl2.len() && tbl2[m].0 == position;
                                assert(tbl2[j2].1 == Held::Private(bid));
                                let tbl1 = self.owners.vals_spec()[oidx as int].tables@[class as int]@;
                                let j1 = choose|m: int| 0 <= m < tbl1.len() && tbl1[m].0 == at;
                                assert(tbl1[j1].1 == Held::Private(bid));
                                lemma_seq_sum_at(tbl2, j2, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.owners.vals_spec()[oi2].tables@, kind as int, f_owner_table_priv_refs(bid));
                                lemma_seq_sum_at(tbl1, j1, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                if oi2 != oidx as int {
                                    if oi2 < oidx as int {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec(), oi2, oidx as int, f_owner_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec(), oidx as int, oi2, f_owner_priv_refs(bid),
                                        );
                                    }
                                } else if kind != class {
                                    if (kind as int) < (class as int) {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec()[oidx as int].tables@,
                                            kind as int,
                                            class as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec()[oidx as int].tables@,
                                            class as int,
                                            kind as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    }
                                    lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
                                } else if position != at {
                                    assert(j1 != j2);
                                    if j1 < j2 {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j1, j2, f_held_priv_refs(bid));
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j2, j1, f_held_priv_refs(bid));
                                    }
                                    lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                    lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
                                } else {
                                    assert(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at);
                                }
                            }
                        }
                        _ => {}
                    }
                };
                lemma_seq_sum_zero(def, f_deferred_pair_commit_refs(bid));
            };
            lemma_seq_sum_zero(self.groups.vals_spec(), f_group_commit_refs(bid));
        }
        // The waiting commit makes the block private too, whatever its owner does meanwhile (R6).
        self.own_block(bid);
        self.retain_block(bid);
        proof {
            let ghost pre_gc = self.ghost_commit@;
            self.ghost_commit = Ghost(held_inc(pre_gc, bid, 1));
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        pre_gc,
                        b,
                    ));
                };
            };
        }
        Ok(bid)
    }

    /// R3: queues `work` under the first stamp of `after_in` that is not
    /// reached, with the stamps after it as its `rest`; when every stamp is
    /// reached the work takes effect. Consumes `deferred_refs(work, _)` from `ghost_held` and
    /// `deferred_commit_refs(work, _)` from `ghost_commit`.
    pub(crate) fn defer(&mut self, client: ClientId, after_in: Stamps, work: Deferred)
        requires
            old(self).inv(),
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups.vals_spec())
                <= groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
            after_in@.len() > 0 ==> groups_deferred_weight(final(self).groups.vals_spec())
                < groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
    {
        let ghost orig_work = work;
        let mut after = after_in;
        while after.len() > 0
            invariant
                self.inv(),
                work == orig_work,
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.owners == old(self).owners,
                self.blocks@ == old(self).blocks@,
                deferred_item_wf(
                    old(self).owners.vals_spec(),
                    old(self).owners.map_view(),
                    old(self).blocks@,
                    orig_work,
                ),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                    <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                    <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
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
                                work == orig_work,
                                self.ghost_held@ == old(self).ghost_held@,
                                self.ghost_priv@ == old(self).ghost_priv@,
                                self.ghost_commit@ == old(self).ghost_commit@,
                                self.owners == old(self).owners,
                                self.blocks@ == old(self).blocks@,
                                deferred_item_wf(
                                    old(self).owners.vals_spec(),
                                    old(self).owners.map_view(),
                                    old(self).blocks@,
                                    orig_work,
                                ),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                                    <= held_at(old(self).ghost_held@, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                                    <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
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
                        let ghost pre_gc = self.ghost_commit@;
                        let mut grp = Group::new(0, 0, Vec::new());
                        self.groups.swap_val(gidx, &mut grp);
                        let ghost w_weight = deferred_work_weight(work_set);
                        let ghost ins_work = work_set;
                        grp.deferred.insert(at, (stamp, work_set));
                        let ghost new_grp = grp;
                        self.groups.swap_val(gidx, &mut grp);
                        proof {
                            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(orig_work, b)));
                            self.ghost_commit = Ghost(held_map_sub(pre_gc, |b: BlockId| deferred_commit_refs(orig_work, b)));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                                self.imported_sources.vals_spec(),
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
                                    self.imported_sources.vals_spec(),
                                    b,
                                ));
                                assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                assert(held_at(pre_gh, b) >= deferred_refs(orig_work, b));
                                lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_refs(b));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                            };
                            assert(roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                            )) by {
                                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                                    self.cache.vals_spec(),
                                    self.owners.vals_spec(),
                                    self.groups.vals_spec(),
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    self.ghost_held@,
                                    self.ghost_priv@,
                                    self.ghost_commit@,
                                    b,
                                ) by {
                                    assert(block_roles_ok_fields(
                                        self.cache.vals_spec(),
                                        self.owners.vals_spec(),
                                        pre_groups,
                                        self.holds.vals_spec(),
                                        self.copies.vals_spec(),
                                        self.imported_sources.vals_spec(),
                                        pre_gh,
                                        self.ghost_priv@,
                                        pre_gc,
                                        b,
                                    ));
                                    assert(held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                                        <= held_at(old(self).ghost_held@, b));
                                    assert(held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b));
                                    assert(held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                                        <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b));
                                    assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                    assert(deferred_commit_refs(ins_work, b) == deferred_commit_refs(orig_work, b));
                                    lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_commit_refs(b));
                                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                                };
                            };
                            assert(deferred_commits_wf(
                                self.groups.vals_spec(),
                                self.owners.vals_spec(),
                                self.owners.map_view(),
                                self.blocks@,
                            )) by {
                                assert(orig_work == work);
                                assert(self.owners == old(self).owners && self.blocks@ == old(self).blocks@);
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    orig_work,
                                ));
                                match orig_work {
                                    Deferred::Commit { .. } => {
                                        assert(ins_work is Commit);
                                    }
                                    _ => {}
                                }
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    ins_work,
                                ));
                                assert forall|gi2: int, di2: int|
                                    0 <= gi2 < self.groups.vals_spec().len()
                                        && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                                implies deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                                ) by {
                                    if gi2 == gidx as int {
                                        if di2 < at as int {
                                            assert(new_grp.deferred@[di2] == pre_def[di2]);
                                        } else if di2 == at as int {
                                            assert(new_grp.deferred@[di2].1 == ins_work);
                                        } else {
                                            assert(new_grp.deferred@[di2] == pre_def[di2 - 1]);
                                        }
                                    } else {
                                        assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
                            };
                            assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                                assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                                    (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                                by {
                                    if gi2 == gidx as int {
                                        assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                    } else {
                                        assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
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
            assert forall|b: BlockId|
                deferred_refs(cleared, b) == deferred_refs(work, b)
                    && deferred_commit_refs(cleared, b) == deferred_commit_refs(work, b)
            by {};
            assert(deferred_item_wf(
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
                cleared,
            ));
        }
        let ghost pre_eff = *self;
        if let Some(waits) = self.effect(client, cleared) {
            let ghost mid_eff = *self;
            self.wait(client, waits);
            proof {
                assert(keeps_pending_commits(pre_eff, *self)) by {
                    assert(keeps_pending_commits(pre_eff, mid_eff));
                    assert(keeps_pending_commits(mid_eff, *self));
                };
            }
        }
    }

    /// Queues a crossing that is due and waits for a copy to end, under stamp 0 of the group
    /// it copies to. Consumes `deferred_refs(work, _)` from `ghost_held`.
    fn wait(&mut self, client: ClientId, work: Deferred)
        requires
            old(self).inv(),
            deferred_work_weight(work) == 1,
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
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
            let ghost pre_gc = self.ghost_commit@;
            let ghost ins_work = work;
            let mut grp = Group::new(0, 0, Vec::new());
            self.groups.swap_val(gidx, &mut grp);
            grp.deferred.insert(0, (0, work));
            let ghost new_grp = grp;
            self.groups.swap_val(gidx, &mut grp);
            proof {
                self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(ins_work, b)));
                assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                    self.imported_sources.vals_spec(),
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
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_refs(b));
                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                };
                assert(roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ) by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            pre_gc,
                            b,
                        ));
                        assert(deferred_commit_refs(ins_work, b) == 0);
                        lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_commit_refs(b));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                    };
                };
                assert(deferred_commits_wf(
                    self.groups.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                )) by {
                    assert forall|gi2: int, di2: int|
                        0 <= gi2 < self.groups.vals_spec().len()
                            && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                    implies deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                    ) by {
                        if gi2 == gidx as int {
                            if di2 == 0 {
                                assert(new_grp.deferred@[0].1 == ins_work);
                            } else {
                                assert(new_grp.deferred@[di2] == pre_def[di2 - 1]);
                            }
                        } else {
                            assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
                };
                assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                    assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                        (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                    by {
                        if gi2 == gidx as int {
                            assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                        } else {
                            assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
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
                    assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                    lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                        self.imported_sources.vals_spec(),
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
                            self.imported_sources.vals_spec(),
                            b,
                        ));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                    };
                    assert(roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                    )) by {
                        assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ) by {
                            assert(block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                b,
                            ));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                        };
                    };
                    assert(deferred_commits_wf(
                        self.groups.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                    )) by {
                        assert forall|gi2: int, di2: int|
                            0 <= gi2 < self.groups.vals_spec().len()
                                && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                        implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                        ) by {
                            assert(self.groups.vals_spec()[gi2].deferred@ == pre_groups[gi2].deferred@);
                        };
                    };
                    assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                        assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                            (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                        by {
                            assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                        };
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
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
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
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost orig_gh = self.ghost_held@;
        let ghost orig_gp = self.ghost_priv@;
        let ghost orig_gc = self.ghost_commit@;
        let mut keep_going = true;
        while keep_going
            invariant
                self.inv(),
                held_eq(self.ghost_held@, orig_gh),
                held_eq(self.ghost_priv@, orig_gp),
                held_eq(self.ghost_commit@, orig_gc),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases groups_deferred_weight(self.groups.vals_spec()), if keep_going { 1int } else { 0int },
        {
            let ghost start_weight = groups_deferred_weight(self.groups.vals_spec());
            let ghost n_groups = self.groups.keys_spec().len();
            proof {
                assert forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
            }
            let mut due: FifoQueue<(ClientId, Deferred)> = FifoQueue::new();
            let mut gi: usize = 0;
            while gi < self.groups.len()
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups.keys_spec().len() == n_groups,
                    0 <= gi <= n_groups,
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                    held_eq(self.ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                decreases n_groups - gi,
            {
                let client = self.groups.key_at(gi).0;
                let completed = self.groups.val_at(gi).completed;
                while self.groups.val_at(gi).deferred.len() > 0
                    && self.groups.val_at(gi).deferred[0].0 <= completed
                    invariant
                        self.inv(),
                        due.wf(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups.keys_spec().len() == n_groups,
                        self.groups.vals_spec().len() == n_groups,
                        gi < n_groups,
                        groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                        held_eq(self.ghost_priv@, orig_gp),
                        forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                        forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ),
                    decreases self.groups.vals_spec()[gi as int].deferred@.len(),
                {
                    let ghost pre_groups = self.groups.vals_spec();
                    let ghost pre_def = self.groups.vals_spec()[gi as int].deferred@;
                    let ghost pre_due = due.view();
                    let ghost pre_gh = self.ghost_held@;
                    let ghost pre_gc = self.ghost_commit@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.groups.swap_val(gi, &mut grp);
                    let popped = grp.deferred.remove(0);
                    let ghost new_grp = grp;
                    self.groups.swap_val(gi, &mut grp);
                    let ghost pop_w = popped.1;
                    due.push_back((client, popped.1));
                    proof {
                        self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| deferred_refs(pop_w, b)));
                        self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| deferred_commit_refs(pop_w, b)));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gi as int, new_grp));
                        lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
                        assert(new_grp.deferred@ =~= pre_def.remove(0));
                        lemma_deferred_list_weight_remove(pre_def, 0);
                        lemma_groups_weight_update(pre_groups, gi as int, new_grp);
                        assert(due.view().drop_last() =~= pre_due);
                        assert(due.view().last().1 == pop_w);
                        assert(deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            pop_w,
                        )) by {
                            assert(pre_groups[gi as int].deferred@[0].1 == pop_w);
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
                            self.imported_sources.vals_spec(),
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
                                self.imported_sources.vals_spec(),
                                b,
                            ));
                            lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_refs(b));
                            lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_refs(b));
                        };
                        assert(roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                        )) by {
                            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                self.groups.vals_spec(),
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                b,
                            ) by {
                                assert(block_roles_ok_fields(
                                    self.cache.vals_spec(),
                                    self.owners.vals_spec(),
                                    pre_groups,
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    pre_gh,
                                    self.ghost_priv@,
                                    pre_gc,
                                    b,
                                ));
                                lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_commit_refs(b));
                                lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_commit_refs(b));
                            };
                        };
                        assert(deferred_commits_wf(
                            self.groups.vals_spec(),
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                        )) by {
                            assert forall|gi2: int, di2: int|
                                0 <= gi2 < self.groups.vals_spec().len()
                                    && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                            implies deferred_item_wf(
                                self.owners.vals_spec(),
                                self.owners.map_view(),
                                self.blocks@,
                                (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                            ) by {
                                if gi2 == gi as int {
                                    assert(new_grp.deferred@[di2] == pre_def[di2 + 1]);
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                            assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                                (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                            by {
                                if gi2 == gi as int {
                                    assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_commit_refs(b));
                        };
                    }
                }
                gi = gi + 1;
            }

            let mut progress = false;
            while due.len() > 0
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) <= start_weight,
                    progress ==> groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) < start_weight,
                    held_eq(self.ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                decreases due.view().len(),
            {
                let ghost pre_due = due.view();
                let ghost pre_w = groups_deferred_weight(self.groups.vals_spec());
                if let Some((client, work)) = due.pop_front() {
                    proof {
                        assert(due.view() =~= pre_due.remove(0));
                        lemma_due_list_weight_remove_zero(pre_due);
                        assert(pre_due[0].1 == work);
                        assert(deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            work,
                        ));
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            assert(due.view()[k] == pre_due[k + 1]);
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)) + deferred_refs(work, b)
                        by {
                            lemma_seq_sum_remove(pre_due, 0, f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b))
                                + deferred_commit_refs(work, b)
                        by {
                            lemma_seq_sum_remove(pre_due, 0, f_due_pair_commit_refs(b));
                        };
                        assert forall|b: BlockId|
                            seq_sum(due.view(), f_due_pair_commit_refs(b)) <= seq_sum(due.view(), f_due_pair_refs(b))
                        by {
                            crate::collections::lemma_seq_sum_le(
                                due.view(),
                                f_due_pair_commit_refs(b),
                                f_due_pair_refs(b),
                            );
                        };
                    }
                    let rest: Stamps = match &work {
                        Deferred::Commit { rest, .. }
                        | Deferred::Lend { rest, .. }
                        | Deferred::Finish { rest, .. }
                        | Deferred::Replicate { rest, .. } => crate::collections::copy_vec(rest),
                        Deferred::Release { .. } => Vec::new(),
                    };
                    let ghost before_step = *self;
                    if rest.len() > 0 {
                        // The stamp of one group is reached: on to the next.
                        self.defer(client, rest, work);
                        progress = true;
                    } else {
                        match self.effect(client, work) {
                            Some(waits) => {
                                let ghost mid_step = *self;
                                self.wait(client, waits);
                                proof {
                                    assert(keeps_pending_commits(before_step, *self)) by {
                                        assert(keeps_pending_commits(before_step, mid_step));
                                        assert(keeps_pending_commits(mid_step, *self));
                                    };
                                }
                            }
                            None => {
                                progress = true;
                            }
                        }
                    }
                    proof {
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            let dk = due.view()[k].1;
                            assert(deferred_item_wf(
                                before_step.owners.vals_spec(),
                                before_step.owners.map_view(),
                                before_step.blocks@,
                                dk,
                            ));
                            match dk {
                                Deferred::Commit { block: bk, .. } => {
                                    lemma_seq_sum_at(due.view(), k, f_due_pair_commit_refs(bk));
                                    assert(held_at(self.ghost_commit@, bk) >= 1);
                                }
                                _ => {}
                            }
                        };
                    }
                }
            }
            keep_going = progress;
        }
    }

    /// Deferred work takes effect: every stamp it waited for is reached.
    /// Returns a crossing that cannot start yet (with `rest` empty, weight 1, keeping its ref).
    #[allow(unused_variables)]
    fn effect(&mut self, client: ClientId, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(w) => deferred_refs(w, b), None => 0nat },
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            match res {
                Some(w) => deferred_work_weight(w) == 1
                    && (forall|b: BlockId| deferred_commit_refs(w, b) == 0)
                    && deferred_item_wf(
                        final(self).owners.vals_spec(),
                        final(self).owners.map_view(),
                        final(self).blocks@,
                        w,
                    ),
                None => true,
            },
    {
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        match work {
            Deferred::Release { blocks } => {
                let mut i: usize = 0;
                while i < blocks.len()
                    invariant
                        self.inv(),
                        keeps_pending_commits(*old(self), *self),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        self.ghost_priv@ == pre_gp,
                        self.ghost_commit@ == pre_gc,
                        0 <= i <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, i as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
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
                let completion = self.share(queue.0, owner, class, at, block, key, tokens);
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
    /// Consumes the commit's 1 reference to `block` from `ghost_held` and 1 token from `ghost_commit`.
    #[verifier::spinoff_prover]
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
            held_at(old(self).ghost_commit@, block) >= 1,
            (block as int) < old(self).blocks@.len(),
            old(self).blocks@[block as int].is_some(),
            old(self).blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[block as int].unwrap().has_storage_spec(),
            owner_priv_at_ok(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                client,
                owner,
                class,
                at,
                block,
            ),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, block, 1)),
            held_eq(final(self).ghost_commit@, held_dec(old(self).ghost_commit@, block, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let region = self.block_region(block);
        let found_cache = self.cache_find(&key);
        let cached = match found_cache {
            Some(cidx0) => {
                self.cache.val_at(cidx0).class != class
                    || self.entry_copy_in_at(cidx0, region).is_some()
            }
            None => false,
        };
        proof {
            if !cached {
                if let Some(cidx0) = found_cache {
                    assert(forall|d: int|
                        0 <= d < old(self).cache.vals_spec()[cidx0 as int].device@.len()
                            ==> old(self).block_region_spec((#[trigger] old(self).cache.vals_spec()[cidx0 as int].device@[d]).0) != region);
                }
            }
        }
        // The commit's reference passes to the entry, or is let go.
        self.disown_block(block);
        // R4: a key that is cached keeps its block; this one stays private, its bytes as final
        // as the cached block's: it is marked committed, so that its owner's committed positions
        // are read by position (`Request::Owners`, a running owner's import, `Request::Take`).
        if cached {
            proof {
                let ghost pre_gc = self.ghost_commit@;
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    pre_gc,
                    block,
                ));
                self.ghost_commit = Ghost(held_dec(pre_gc, block, 1));
                lemma_roles_ok_drop_ghost_commit(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    pre_gc,
                    block,
                );
            }
            self.set_block_committed(block);
            self.reclaim(block);
            return Completion::Duplicate;
        }
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        proof {
            assert forall|d: int|
                0 <= d < self.cache.vals_spec()[cidx as int].device@.len()
            implies {
                let ob = (#[trigger] self.cache.vals_spec()[cidx as int].device@[d]).0;
                self.blocks@[ob as int].unwrap().region_spec()
                    != self.blocks@[block as int].unwrap().region_spec()
            } by {
                if old(self).cache.dom_spec().contains(key) {
                    let cidx0 = found_cache.unwrap();
                    self.cache.lemma_wf_facts();
                    old(self).cache.lemma_wf_facts();
                    assert(self.cache.keys_spec() == old(self).cache.keys_spec());
                    assert(self.cache.vals_spec() == old(self).cache.vals_spec());
                    assert(self.cache.keys_spec()[cidx as int] == key);
                    assert(self.cache.keys_spec()[cidx0 as int] == key);
                    assert(cidx == cidx0);
                    assert(self.cache.vals_spec()[cidx as int] == old(self).cache.vals_spec()[cidx0 as int]);
                    let ob = self.cache.vals_spec()[cidx as int].device@[d].0;
                    assert(old(self).cache.vals_spec()[cidx0 as int].device@[d].0 == ob);
                    assert((ob as int) < old(self).blocks@.len() && old(self).blocks@[ob as int].is_some());
                    assert(old(self).block_region_spec(ob) != region);
                    assert(old(self).block_region_spec(ob) == old(self).blocks@[ob as int].unwrap().region_spec());
                    assert(self.blocks@[ob as int].unwrap().runs@ == old(self).blocks@[ob as int].unwrap().runs@);
                    assert(self.blocks@[ob as int].unwrap().paged == old(self).blocks@[ob as int].unwrap().paged);
                    assert(self.blocks@[ob as int].unwrap().region_spec()
                        == old(self).blocks@[ob as int].unwrap().region_spec());
                    assert(self.blocks@[block as int].unwrap().region_spec() == region);
                }
            };
        }
        // R6: the owner keeps a pin only if its table still holds the block at the position.
        let mut match_oidx: Option<usize> = None;
        if let Some(oidx) = self.owners_find(client, owner) {
            proof {
                self.owners.lemma_map_view_at(oidx as int);
            }
            if (class as usize) < self.owners.val_at(oidx).tables.len() {
                if let Some(Held::Private(other)) =
                    table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at)
                {
                    if other == block {
                        match_oidx = Some(oidx);
                    }
                }
            }
        }
        if match_oidx.is_some() {
            self.disown_block(block);
        }
        self.share_commit_swap(client, owner, class, at, block, cidx, maker, match_oidx);
        self.set_block_cached(block, Some(key));
        // Non-trial commits in dual-arena mode (`[rw, ro]`) publish asynchronously into the
        // immutable partner arena via `Move`, leaving trial blocks isolated in `arena_rw`.
        if maker.is_none() {
            self.publish_block_if_dual(owner, class, at, block);
        }
        Completion::Committed
    }

    /// Atomically transitions `block` from waiting-commit private to device-cached shared in
    /// `self.cache[cidx]` and (when `match_oidx` is `Some`) in `(client, owner)`'s `class` table.
    #[verifier::spinoff_prover]
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn share_commit_swap(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        cidx: usize,
        maker: Option<u64>,
        match_oidx: Option<usize>,
    )
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, block) >= 1,
            held_at(old(self).ghost_commit@, block) >= 1,
            (block as int) < old(self).blocks@.len(),
            old(self).blocks@[block as int].is_some(),
            old(self).blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[block as int].unwrap().has_storage_spec(),
            cidx < old(self).cache.keys_spec().len(),
            // The owner's session sees the new device copy (P5).
            spec_visible_client(old(self).sessions.map_view(), maker, client),
            forall|d: int|
                0 <= d < old(self).cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).blocks@[ob as int].unwrap().region_spec()
                        != old(self).blocks@[block as int].unwrap().region_spec()
                },
            owner_priv_at_ok(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                client,
                owner,
                class,
                at,
                block,
            ),
            match match_oidx {
                Some(oidx) => {
                    &&& oidx < old(self).owners.keys_spec().len()
                    &&& old(self).owners.keys_spec()[oidx as int] == (client, owner)
                    &&& (class as usize) < old(self).owners.vals_spec()[oidx as int].tables@.len()
                    &&& table_lookup_spec(
                        old(self).owners.vals_spec()[oidx as int].tables@[class as int]@,
                        at,
                    ) == Some(Held::Private(block))
                }
                None => seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(block)) == 0,
            },
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, block, 1)),
            held_eq(final(self).ghost_commit@, held_dec(old(self).ghost_commit@, block, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
    {
        // Atomically transition `block` from waiting-commit private to device-cached shared
        // (updating both the owner table pin and the cache device entry together).
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gc = self.ghost_commit@;
        proof {
            self.owners.lemma_wf_lens();
            self.cache.lemma_wf_lens();
        }
        let ghost mut new_owner_ghost: Option<(usize, Owner)> = None;
        if let Some(oidx) = match_oidx {
            let mut found = Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            };
            self.owners.swap_val(oidx, &mut found);
            if (class as usize) < found.tables.len() {
                let ghost pre_tbl = found.tables@[class as int]@;
                let _prev_h = table_insert(
                    &mut found.tables[class as usize],
                    at,
                    Held::Shared(block),
                );
                proof {
                    assert(_prev_h == Some(Held::Private(block)));
                    assert(pre_tbl == pre_owners[oidx as int].tables@[class as int]@);
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_refs(b))
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_refs(b))
                    by {
                        assert(owner_table_refs(found.tables@[class as int]@, b)
                            == owner_table_refs(pre_tbl, b));
                    };
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_priv_refs(b))
                        + (if b == block { 1nat } else { 0nat })
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_priv_refs(b))
                    by {
                        assert(owner_table_priv_refs(found.tables@[class as int]@, b)
                            + (if b == block { 1nat } else { 0nat })
                            == owner_table_priv_refs(pre_tbl, b));
                    };
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_shared_refs(b))
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_shared_refs(b))
                            + (if b == block { 1nat } else { 0nat })
                    by {
                        assert(owner_table_shared_refs(found.tables@[class as int]@, b)
                            == owner_table_shared_refs(pre_tbl, b)
                                + (if b == block { 1nat } else { 0nat }));
                    };
                }
            }
            proof {
                new_owner_ghost = Some((oidx, found));
            }
            self.owners.swap_val(oidx, &mut found);
        }
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        entry.device.push((block, maker));
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            // The block was neither pinned nor a device copy; its one new pin is the sharing
            // owner's, whose session sees its new device copy (P5).
            let pre_map = old(self).cache.map_view();
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            self.cache.lemma_map_view_at(cidx as int);
            assert(self.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                pre_gc,
                block,
            ));
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(pre_owners_map, o, block) by {
                lemma_no_owner_pins(&old(self).owners, o, block);
            };
            assert forall|k: Key, d: int|
                pre_map.dom().contains(k) && 0 <= d < pre_map[k].device@.len()
            implies (#[trigger] pre_map[k].device@[d]).0 != block
            by {
                let c2 = choose|c: int| 0 <= c < old(self).cache.keys_spec().len() && old(self).cache.keys_spec()[c] == k;
                old(self).cache.lemma_map_view_at(c2);
                if pre_map[k].device@[d].0 == block {
                    lemma_seq_sum_at(pre_cache[c2].device@, d, f_device_refs(block));
                    lemma_seq_sum_at(pre_cache, c2, f_entry_device_refs(block));
                }
            };
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o == (client, owner) && b == block)
            by {
                if let Some((oidx, new_owner)) = new_owner_ghost {
                    self.owners.lemma_map_view_at(oidx as int);
                    assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                    assert(pre_owners_map[(client, owner)] == pre_owners[oidx as int]);
                    if o == (client, owner) {
                        if (class as int) < pre_owners[oidx as int].tables@.len() {
                            assert(new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                                class as int,
                                new_owner.tables@[class as int],
                            ));
                            lemma_seq_sum_update(
                                pre_owners[oidx as int].tables@,
                                class as int,
                                new_owner.tables@[class as int],
                                f_owner_table_shared_refs(b),
                            );
                        } else {
                            assert(new_owner == pre_owners[oidx as int]);
                        }
                    } else {
                        assert(self.owners.map_view()[o] == pre_owners_map[o]);
                    }
                } else {
                    assert(self.owners.map_view() == pre_owners_map);
                }
            };
            lemma_pins_visible_share(
                pre_owners_map,
                self.owners.map_view(),
                pre_map,
                self.sessions.map_view(),
                (client, owner),
                key,
                new_entry,
                block,
                maker,
            );
            // `block` was just pushed into `cache` (`cd == 1 ==> imp == 0`), so it is absent from
            // `imported_sources`.
            self.imported_sources.lemma_wf_lens();
            assert forall|i: int|
                0 <= i < self.imported_sources.keys_spec().len()
                    && self.imported_sources.vals_spec()[i] == block
            implies (#[trigger] self.imported_sources.keys_spec()[i]).client == client
            by {
                lemma_seq_sum_at(self.imported_sources.vals_spec(), i, f_bid_count(block));
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    block,
                ));
            };
            lemma_imported_sources_owners(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                pre_owners_map,
                self.owners.map_view(),
                self.sessions.map_view(),
                client,
                |b: BlockId| b == block,
            );
            // No load fill writes `block`, which had no device copy, so every load fill stays
            // visible (P5).
            lemma_cache_push_kept(pre_map, key, new_entry, block, maker);
            assert(seq_sum(pre_cache, f_entry_device_refs(block)) == 0);
            assert forall|t: (QueueId, RequestId), j: int|
                self.copies.map_view().dom().contains(t) && 0 <= j < self.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.copies.map_view()[t]@[j])
            implies Some(self.copies.map_view()[t]@[j].write) != Some(block)
            by {
                lemma_load_fill_refs(old(self).copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.copies.map_view(),
                pre_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                Some(block),
            );
            if let Some((oidx, new_owner)) = new_owner_ghost {
                self.owners.lemma_map_view_at(oidx as int);
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owners[oidx as int]);
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                assert(new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                    class as int,
                    new_owner.tables@[class as int],
                ));
                assert(owner_tables_wf(self.owners.map_view())) by {
                    assert forall|ok: (ClientId, OwnerId), c: int|
                        self.owners.map_view().dom().contains(ok)
                            && 0 <= c < (#[trigger] self.owners.map_view()[ok].tables@).len()
                    implies table_sorted((#[trigger] self.owners.map_view()[ok].tables@[c])@) by {
                        if ok != (client, owner) {
                            assert(self.owners.map_view()[ok] == pre_owners_map[ok]);
                        }
                    };
                };
            }
            assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
            assert(new_entry.device@ =~= pre_entry.device@.push((block, maker)));
            self.ghost_held = Ghost(held_dec(pre_gh, block, 1));
            self.ghost_commit = Ghost(held_dec(pre_gc, block, 1));
            lemma_share_swap_refs_and_roles(
                self.blocks@,
                pre_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.owners.vals_spec(),
                new_owner_ghost,
                class as int,
                block,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                pre_gc,
                self.ghost_commit@,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                pre_gc,
                block,
            ));
            assert(block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                block,
            ));
            lemma_share_swap_wf(
                self.blocks@,
                pre_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.owners.vals_spec(),
                pre_owners_map,
                self.owners.map_view(),
                new_owner_ghost,
                client,
                owner,
                class,
                at,
                block,
                self.groups.vals_spec(),
                self.copies.vals_spec(),
                self.copies.map_view(),
                self.ghost_commit@,
            );
        }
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

#[cfg(any(test, feature = "verification"))]
impl Memories {
    /// The memories in the set, by ascending number.
    pub(crate) fn iter(self) -> impl Iterator<Item = u8> {
        (0..u64::BITS as u8).filter(move |memory| self.0 & (1 << memory) != 0)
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
