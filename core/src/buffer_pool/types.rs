//! Core identifiers, block/owner/group/entry/copy records, memory bitsets, and verified owner tables.

use vstd::prelude::*;

use crate::collections::{TableKey, mix64};
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_insert, lemma_seq_sum_push,
    lemma_seq_sum_remove, lemma_seq_sum_update, seq_sum, spec_mix64,
};
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, OwnerId, RequestId, Stamps};

use super::pages::PageTable;
#[cfg(verus_keep_ghost)]
use super::region::Region;
use super::region::Run;
use super::util::sat_add_u32;
#[cfg(verus_keep_ghost)]
use super::{
    f_held_priv_refs, f_held_refs, f_held_shared_refs, owner_table_priv_refs, owner_table_refs,
    owner_table_shared_refs,
};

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

/// Session-scoped key for cross-layout import deduplication (`Handoffs::imported_sources`):
/// identifies one immutable source block (by `source_client` and monotonic `source_uid`) imported
/// into destination session `client`'s `(group, class)` representation without touching `cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ImportSourceKey {
    /// Destination session that owns the deduplicated target block (`SessionScopedImportDedup`).
    pub(crate) client: ClientId,
    /// Destination worker group whose representation the target block holds.
    pub(crate) group: GroupId,
    /// Destination block class.
    pub(crate) class: u8,
    /// Source (predecessor) session that held the immutable source block.
    pub(crate) source_client: ClientId,
    /// Monotonic unique identity of the source [`Block`] (prevents `BlockId` reuse aliasing and
    /// survives snapshot compaction).
    pub(crate) source_uid: u64,
}

impl TableKey for ImportSourceKey {
    closed spec fn spec_hash(self) -> u64 {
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
pub(crate) type Encoding = ([u8; 32], [u8; 32]);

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

    /// Whether this validity covers every memory covered by `other`.
    pub(crate) fn covers(self, other: Self) -> bool {
        match (self, other) {
            (Self::Everywhere, _) => true,
            (Self::In(_), Self::Everywhere) => false,
            (Self::In(a), Self::In(b)) => a.holds(b),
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
pub(crate) struct Block {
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
    /// Private block finalization (`Request::Seal`): waits for the stamps of the batches that
    /// write `block`, then marks `Block::committed = true` while keeping `block` private and out
    /// of the shared prefix cache.
    Seal {
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        rest: Stamps,
    },
}

/// One worker group of one engine epoch.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Group {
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
    pub(crate) fn new(memory: u8, slots: u8, regions: Vec<Vec<u8>>) -> (res: Self)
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
    pub(crate) fn with_receives(mut self, receives: Vec<Vec<u8>>) -> (res: Self)
        ensures
            Self::same_deferred_spec(self, res),
            res.memory_spec() == self.memory_spec(),
    {
        self.receives = receives;
        self
    }

    /// Sets the host parts for each class.
    pub(crate) fn with_parts(mut self, parts: Vec<Memories>) -> (res: Self)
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
    /// A host block that a lent owner's position names once the copy landed
    /// ([`crate::storage::Request::SwapOut`]): with no key, the owner's private block there;
    /// with a key, its session's one host copy of a shared device block, which the session's
    /// import index then holds under that key and the owner pins.
    Swap {
        owner: OwnerId,
        class: u8,
        at: u32,
        key: Option<ImportSourceKey>,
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
