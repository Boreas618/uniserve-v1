//! Daemon-owned request records state machine (`specs/core.md` §2.2, §6.2, §8 C3).
//!
//! Aligned 1:1 with `tools/verification/requests/model/Requests.tla` and verified in place with
//! Verus (zero `assume`, `admit`, `external_body`, or `unsafe`).
//!
//! Holds every request's immutable prompt tokens and RNG seed, its append-only committed
//! generated tokens, its committed context position, its durable block watermark, and named
//! per-request model outputs (such as logprobs or reward values). When an engine process is lost,
//! volatile mount/step state clears while every running request's record stays resumable by a
//! replacement engine from its durable committed position.
//!
//! Safety invariants proved in Verus across every transition (`Machine::take`) and checked at
//! runtime by [`Requests::check`]:
//! - Q1 (`q1_token_from_completed_step`): every committed generated token originates from a step
//!   launched for that request whose ranks all finished.
//! - Q2 (`q2_tokens_append_only`): prompt and seed are immutable once admitted; committed tokens
//!   grow strictly at the tail.
//! - Q3 (`q3_position_committed`): `rec_pos <= durable_pos`, and for a mounted request
//!   `rec_pos <= ctx_committed` (and `rec_pos == ctx_committed` outside a committed pending step).
//! - Q4 (`q4_resumable_after_loss`): after engine loss, every running request retains its prompt,
//!   seed, committed tokens, and durable position (`rec_pos <= durable_pos`), with no stale step.

// Verus models checked subtraction directly via explicit branch guards rather than `saturating_sub`.
#![allow(clippy::implicit_saturating_sub)]

use core::cmp::Ordering;
use std::collections::BTreeMap;
use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::fault::RequestId;
use crate::machine::Machine;

verus! {

/// Token identifier in a request record.
pub type Token = u32;

/// Tensor-parallel rank index in the worker group.
pub type RankId = u32;

/// Lifecycle state of one request record (`Requests.tla` `ReqStates`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordState {
    Running,
    Done,
}

/// Verified sorted, duplicate-free set of tensor-parallel rank IDs backed by `Vec<RankId>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSet {
    items: Vec<RankId>,
}

impl Default for RankSet {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            res.set_view() =~= Set::empty(),
    {
        Self::new()
    }
}

proof fn lemma_sorted_unique_eq_iff_set_eq(a: Seq<RankId>, b: Seq<RankId>)
    requires
        forall|i: int, j: int| 0 <= i < j < a.len() ==> a[i] < a[j],
        forall|i: int, j: int| 0 <= i < j < b.len() ==> b[i] < b[j],
    ensures
        (a =~= b) <==> (a.to_set() =~= b.to_set()),
    decreases a.len() + b.len(),
{
    if a =~= b {
        assert(a.to_set() =~= b.to_set());
    }
    if a.to_set() =~= b.to_set() {
        if a.len() == 0 {
            if b.len() > 0 {
                assert(b.to_set().contains(b[0]));
                assert(a.to_set().contains(b[0]));
                assert(false);
            }
            assert(a =~= b);
        } else if b.len() == 0 {
            assert(a.to_set().contains(a[0]));
            assert(b.to_set().contains(a[0]));
            assert(false);
        } else {
            let la = a.last();
            let lb = b.last();
            assert(a.to_set().contains(la));
            assert(b.to_set().contains(la));
            let kb = choose|k: int| 0 <= k < b.len() && b[k] == la;
            assert(la <= lb) by {
                if kb < b.len() - 1 {
                    assert(b[kb] < b[b.len() - 1]);
                }
            };
            assert(b.to_set().contains(lb));
            assert(a.to_set().contains(lb));
            let ka = choose|k: int| 0 <= k < a.len() && a[k] == lb;
            assert(lb <= la) by {
                if ka < a.len() - 1 {
                    assert(a[ka] < a[a.len() - 1]);
                }
            };
            assert(la == lb);
            let pa = a.drop_last();
            let pb = b.drop_last();
            assert(pa.to_set() =~= pb.to_set()) by {
                assert forall|x: RankId| pa.to_set().contains(x) <==> pb.to_set().contains(x) by {
                    if pa.to_set().contains(x) {
                        let i = choose|i: int| 0 <= i < pa.len() && pa[i] == x;
                        assert(a[i] < a[a.len() - 1]);
                        assert(x < la);
                        assert(a.to_set().contains(x));
                        assert(b.to_set().contains(x));
                        let j = choose|j: int| 0 <= j < b.len() && b[j] == x;
                        assert(j < b.len() - 1);
                        assert(pb[j] == x);
                    }
                    if pb.to_set().contains(x) {
                        let j = choose|j: int| 0 <= j < pb.len() && pb[j] == x;
                        assert(b[j] < b[b.len() - 1]);
                        assert(x < lb);
                        assert(b.to_set().contains(x));
                        assert(a.to_set().contains(x));
                        let i = choose|i: int| 0 <= i < a.len() && a[i] == x;
                        assert(i < a.len() - 1);
                        assert(pa[i] == x);
                    }
                };
            };
            lemma_sorted_unique_eq_iff_set_eq(pa, pb);
            assert(pa =~= pb);
            assert(a =~= pa.push(la));
            assert(b =~= pb.push(lb));
            assert(a =~= b);
        }
    }
}

impl RankSet {
    /// Strictly increasing order (implies pairwise distinctness and canonical representation).
    pub closed spec fn wf(&self) -> bool {
        forall|i: int, j: int|
            0 <= i < j < self.items@.len() ==> self.items@[i] < self.items@[j]
    }

    /// Abstract mathematical set of ranks.
    pub closed spec fn set_view(&self) -> Set<RankId> {
        self.items@.to_set()
    }

    /// Backing sorted sequence.
    pub closed spec fn seq_view(&self) -> Seq<RankId> {
        self.items@
    }

    /// Creates an empty rank set.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.set_view() =~= Set::empty(),
            res.seq_view().len() == 0,
    {
        let res = Self { items: Vec::new() };
        proof {
            assert(res.set_view() =~= Set::empty());
        }
        res
    }

    /// Number of ranks in the set.
    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.seq_view().len(),
    {
        self.items.len()
    }

    /// Whether the rank set is empty.
    pub fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.set_view().is_empty(),
            res <==> self.seq_view().len() == 0,
    {
        let res = self.items.is_empty();
        proof {
            if !res {
                assert(self.items@.len() > 0);
                assert(self.set_view().contains(self.items@[0]));
            } else {
                assert(self.set_view() =~= Set::empty());
            }
        }
        res
    }

    /// Whether `rank` belongs to the set.
    pub fn contains(&self, rank: RankId) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.set_view().contains(rank),
    {
        let n = self.items.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.items@.len(),
                forall|k: int| 0 <= k < i ==> self.items@[k] != rank,
            decreases n - i,
        {
            if self.items[i] == rank {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Inserts `rank` in sorted position if absent. Returns `true` iff newly inserted.
    pub fn insert(&mut self, rank: RankId) -> (res: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            res <==> !old(self).set_view().contains(rank),
            final(self).set_view() =~= old(self).set_view().insert(rank),
            !res ==> final(self).seq_view() =~= old(self).seq_view(),
    {
        let n = self.items.len();
        let mut pos: usize = 0;
        while pos < n && self.items[pos] < rank
            invariant
                self.wf(),
                0 <= pos <= n,
                n == self.items@.len(),
                forall|k: int| 0 <= k < pos ==> self.items@[k] < rank,
            decreases n - pos,
        {
            pos += 1;
        }
        if pos < n && self.items[pos] == rank {
            proof {
                assert(old(self).set_view().contains(rank));
                assert(final(self).set_view() =~= old(self).set_view().insert(rank));
            }
            return false;
        }
        self.items.insert(pos, rank);
        proof {
            assert(!old(self).set_view().contains(rank)) by {
                if old(self).set_view().contains(rank) {
                    let k = choose|k: int| 0 <= k < old(self).items@.len() && old(self).items@[k] == rank;
                    if k < pos as int {
                        assert(old(self).items@[k] < rank);
                    } else if k == pos as int {
                        assert(old(self).items@[k] != rank);
                    } else {
                        assert(old(self).items@[pos as int] < old(self).items@[k]);
                    }
                }
            };
            assert forall|a: int, b: int| 0 <= a < b < self.items@.len() implies
                self.items@[a] < self.items@[b]
            by {
                if a == pos as int {
                    if b == pos as int + 1 {
                        assert(self.items@[b] == old(self).items@[pos as int]);
                    } else {
                        assert(old(self).items@[pos as int] < old(self).items@[b - 1]);
                    }
                } else if b == pos as int {
                    assert(a < pos as int);
                } else if b < pos as int {
                    assert(self.items@[a] == old(self).items@[a]);
                    assert(self.items@[b] == old(self).items@[b]);
                } else if a > pos as int {
                    assert(self.items@[a] == old(self).items@[a - 1]);
                    assert(self.items@[b] == old(self).items@[b - 1]);
                } else {
                    assert(self.items@[a] == old(self).items@[a]);
                    assert(self.items@[b] == old(self).items@[b - 1]);
                }
            };
            assert forall|x: RankId|
                self.set_view().contains(x) <==> old(self).set_view().insert(rank).contains(x)
            by {
                if self.set_view().contains(x) {
                    let k = choose|k: int| 0 <= k < self.items@.len() && self.items@[k] == x;
                    if k == pos as int {
                        assert(x == rank);
                    } else {
                        let ok = if k < pos as int { k } else { k - 1 };
                        assert(old(self).items@[ok] == x);
                    }
                }
                if x == rank {
                    assert(self.items@[pos as int] == rank);
                } else if old(self).set_view().contains(x) {
                    let ok = choose|ok: int| 0 <= ok < old(self).items@.len() && old(self).items@[ok] == x;
                    let nk = if ok < pos as int { ok } else { ok + 1 };
                    assert(self.items@[nk] == x);
                }
            };
        }
        true
    }

    /// Checks set equality against `other`.
    pub fn eq_set(&self, other: &Self) -> (res: bool)
        requires
            self.wf(),
            other.wf(),
        ensures
            res <==> (self.set_view() =~= other.set_view()),
    {
        if self.items.len() != other.items.len() {
            proof {
                lemma_sorted_unique_eq_iff_set_eq(self.items@, other.items@);
            }
            return false;
        }
        let n = self.items.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                other.wf(),
                0 <= i <= n,
                n == self.items@.len() && n == other.items@.len(),
                forall|k: int| 0 <= k < i ==> self.items@[k] == other.items@[k],
            decreases n - i,
        {
            if self.items[i] != other.items[i] {
                proof {
                    lemma_sorted_unique_eq_iff_set_eq(self.items@, other.items@);
                }
                return false;
            }
            i += 1;
        }
        proof {
            assert(self.items@ =~= other.items@);
            lemma_sorted_unique_eq_iff_set_eq(self.items@, other.items@);
        }
        true
    }

    /// Deep copy preserving `wf()` and `set_view()`.
    pub fn clone_set(&self) -> (res: Self)
        requires
            self.wf(),
        ensures
            res.wf(),
            res.seq_view() =~= self.seq_view(),
            res.set_view() =~= self.set_view(),
    {
        let n = self.items.len();
        let mut out: Vec<RankId> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.items@.len(),
                out@.len() == i,
                forall|k: int| 0 <= k < i ==> out@[k] == self.items@[k],
            decreases n - i,
        {
            out.push(self.items[i]);
            i += 1;
        }
        let res = Self { items: out };
        proof {
            assert(res.items@ =~= self.items@);
        }
        res
    }
}

/// Verified `Vec`-backed map of named per-request model outputs (`String -> Vec<u8>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedOutputs {
    entries: Vec<(String, Vec<u8>)>,
}

impl Default for NamedOutputs {
    fn default() -> (res: Self)
        ensures
            res.wf(),
    {
        Self::new()
    }
}

impl NamedOutputs {
    /// Backing sequence of `(name, bytes)` entries.
    pub closed spec fn entries_spec(&self) -> Seq<(String, Vec<u8>)> {
        self.entries@
    }

    /// Pairwise distinct keys.
    pub closed spec fn wf(&self) -> bool {
        forall|i: int, j: int|
            0 <= i < self.entries@.len() && 0 <= j < self.entries@.len() && i != j ==>
                !(self.entries@[i].0@ =~= self.entries@[j].0@)
    }

    /// Creates an empty named-outputs map.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
    {
        Self { entries: Vec::new() }
    }

    /// Looks up a named output by key.
    pub fn get(&self, key: &str) -> (res: Option<&Vec<u8>>)
        requires
            self.wf(),
        ensures
            match res {
                Some(v) => exists|i: int|
                    0 <= i < self.entries_spec().len()
                    && self.entries_spec()[i].0@ =~= key@
                    && *v == self.entries_spec()[i].1,
                None => forall|i: int|
                    0 <= i < self.entries_spec().len() ==> !(self.entries_spec()[i].0@ =~= key@),
            },
    {
        let n = self.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.entries@.len(),
                forall|k: int| 0 <= k < i ==> !(self.entries@[k].0@ =~= key@),
            decreases n - i,
        {
            if self.entries[i].0.as_str() == key {
                proof {
                    assert(self.entries_spec()[i as int].0@ =~= key@);
                }
                return Some(&self.entries[i].1);
            }
            i += 1;
        }
        None
    }

    /// Inserts or replaces `(key, value)`.
    pub fn insert(&mut self, key: String, value: Vec<u8>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let n = self.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.entries@.len(),
                forall|k: int| 0 <= k < i ==> !(self.entries@[k].0@ =~= key@),
            decreases n - i,
        {
            if self.entries[i].0.as_str() == key.as_str() {
                self.entries[i].1 = value;
                return;
            }
            i += 1;
        }
        self.entries.push((key, value));
    }

    /// Extends `self` with every entry of a caller-supplied `BTreeMap<String, Vec<u8>>`.
    pub fn extend_from_btree(&mut self, extra: &BTreeMap<String, Vec<u8>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let limit = extra.len();
        let mut it = extra.iter();
        let mut count: usize = 0;
        while count < limit
            invariant
                self.wf(),
                0 <= count <= limit,
            decreases limit - count,
        {
            match it.next() {
                Some((k, v)) => {
                    self.insert(k.clone(), v.clone());
                    count += 1;
                }
                None => break,
            }
        }
    }
}

/// Provenance recorded for each committed generated token (Q1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenOrigin {
    pub engine_gen: u64,
    pub request: RequestId,
    pub ranks: RankSet,
}

/// Volatile in-flight step state held by the active engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveStep {
    pub engine_gen: u64,
    pub count: usize,
    pub ranks_done: RankSet,
    pub context_committed: bool,
}

/// Durable daemon-owned record of one request plus its volatile engine mount state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRecord {
    pub state: RecordState,
    /// Immutable prompt token sequence.
    pub prompt: Vec<Token>,
    /// Immutable RNG seed for sampling.
    pub seed: u64,
    /// Append-only committed generated tokens.
    pub generated: Vec<Token>,
    /// Position the record states the request reached in its contexts.
    pub rec_pos: usize,
    /// Highest position durably committed in daemon-held context blocks.
    pub durable_pos: usize,
    /// Provenance of each token in `generated`.
    pub origins: Vec<TokenOrigin>,
    /// Named per-request outputs emitted by models (logprobs, values, embeddings).
    pub named_outputs: NamedOutputs,
    /// Volatile: whether the current engine mounted this request.
    pub mounted: bool,
    /// Volatile: committed position in the current engine's context.
    pub ctx_committed: usize,
    /// Volatile: active step in flight on the current engine.
    pub step: Option<ActiveStep>,
}

impl RequestRecord {
    /// Spec total token count (`prompt.len() + generated.len()`).
    pub open spec fn total_len_spec(&self) -> nat {
        self.prompt@.len() + self.generated@.len()
    }

    /// Total tokens in this record (`prompt.len() + generated.len()`), saturating at `usize::MAX`.
    pub fn total_len(&self) -> (res: usize)
        ensures
            self.total_len_spec() <= usize::MAX as nat ==> res as nat == self.total_len_spec(),
            self.total_len_spec() > usize::MAX as nat ==> res == usize::MAX,
    {
        let p = self.prompt.len();
        let g = self.generated.len();
        if p <= usize::MAX - g {
            p + g
        } else {
            usize::MAX
        }
    }

    /// Tokens still waiting to be computed (`total_len - rec_pos`).
    pub fn pending(&self) -> (res: usize)
        ensures
            self.total_len_spec() <= usize::MAX as nat ==> {
                if self.total_len_spec() >= self.rec_pos as nat {
                    res as nat == self.total_len_spec() - self.rec_pos as nat
                } else {
                    res == 0
                }
            },
    {
        let total = self.total_len();
        if total >= self.rec_pos {
            total - self.rec_pos
        } else {
            0
        }
    }
}

/// Verified sorted `Vec`-backed map from `RequestId` to `RequestRecord`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordMap {
    entries: Vec<(RequestId, RequestRecord)>,
}

impl Default for RecordMap {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            res.map_view() =~= Map::empty(),
    {
        Self::new()
    }
}

impl RecordMap {
    /// Strictly increasing `RequestId` keys (implies pairwise distinctness and deterministic order).
    pub closed spec fn wf(&self) -> bool {
        forall|i: int, j: int|
            0 <= i < j < self.entries@.len() ==>
                (#[trigger] self.entries@[i]).0 < (#[trigger] self.entries@[j]).0
    }

    /// Backing entry sequence.
    pub closed spec fn entries_spec(&self) -> Seq<(RequestId, RequestRecord)> {
        self.entries@
    }

    /// Abstract mathematical map view.
    pub closed spec fn map_view(&self) -> Map<RequestId, RequestRecord> {
        let keys = self.entries@.map_values(|p: (RequestId, RequestRecord)| p.0).to_set();
        Map::new(
            keys,
            |id: RequestId| {
                let i = choose|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == id;
                self.entries@[i].1
            },
        )
    }

    proof fn lemma_keys_distinct(&self)
        requires
            self.wf(),
        ensures
            forall|i: int, j: int|
                0 <= i < self.entries@.len() && 0 <= j < self.entries@.len() && i != j ==>
                    self.entries@[i].0 != self.entries@[j].0,
    {
        assert forall|i: int, j: int|
            0 <= i < self.entries@.len() && 0 <= j < self.entries@.len() && i != j
        implies self.entries@[i].0 != self.entries@[j].0 by {
            if i < j {
                assert(self.entries@[i].0 < self.entries@[j].0);
            } else {
                assert(self.entries@[j].0 < self.entries@[i].0);
            }
        };
    }

    proof fn lemma_map_view_spec(&self)
        requires
            self.wf(),
        ensures
            forall|id: RequestId| #[trigger] self.map_view().dom().contains(id) <==>
                exists|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == id,
            forall|i: int| 0 <= i < self.entries@.len() ==> {
                let id = (#[trigger] self.entries@[i]).0;
                &&& self.map_view().dom().contains(id)
                &&& self.map_view()[id] == self.entries@[i].1
            },
    {
        self.lemma_keys_distinct();
        let keys = self.entries@.map_values(|p: (RequestId, RequestRecord)| p.0);
        let m = self.map_view();
        assert forall|id: RequestId| #[trigger] m.dom().contains(id) <==>
            exists|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == id
        by {
            if m.dom().contains(id) {
                let i = choose|i: int| 0 <= i < keys.len() && keys[i] == id;
                assert(self.entries@[i].0 == id);
            }
            if exists|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == id {
                let i = choose|i: int| 0 <= i < self.entries@.len() && self.entries@[i].0 == id;
                assert(keys[i] == id);
                assert(keys.contains(id));
                assert(m.dom().contains(id));
            }
        };
        assert forall|i: int| 0 <= i < self.entries@.len() implies {
            let id = (#[trigger] self.entries@[i]).0;
            &&& m.dom().contains(id)
            &&& m[id] == self.entries@[i].1
        } by {
            let id = self.entries@[i].0;
            assert(keys[i] == id);
            assert(keys.contains(id));
            assert(m.dom().contains(id));
            let k = choose|k: int| 0 <= k < self.entries@.len() && self.entries@[k].0 == id;
            assert(k == i);
        };
    }

    /// Creates an empty record map.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.map_view() =~= Map::empty(),
            res.entries_spec().len() == 0,
    {
        let res = Self { entries: Vec::new() };
        proof {
            res.lemma_map_view_spec();
            assert(res.map_view() =~= Map::empty());
        }
        res
    }

    /// Number of stored request records.
    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.entries_spec().len(),
    {
        self.entries.len()
    }

    /// Whether no request records exist.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.entries_spec().len() == 0,
    {
        self.entries.is_empty()
    }

    fn find_pos(&self, request: RequestId) -> (res: (usize, bool))
        requires
            self.wf(),
        ensures
            res.0 <= self.entries@.len(),
            forall|k: int| 0 <= k < res.0 ==> self.entries@[k].0 < request,
            res.1 ==> (res.0 as int) < self.entries@.len()
                && self.entries@[res.0 as int].0 == request
                && self.map_view().dom().contains(request)
                && self.map_view()[request] == self.entries@[res.0 as int].1,
            !res.1 ==> !self.map_view().dom().contains(request)
                && ((res.0 as int) < self.entries@.len() ==> request < self.entries@[res.0 as int].0),
    {
        proof {
            self.lemma_map_view_spec();
        }
        let n = self.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.entries@.len(),
                forall|k: int| 0 <= k < i ==> self.entries@[k].0 < request,
            decreases n - i,
        {
            if self.entries[i].0 < request {
                i += 1;
            } else if self.entries[i].0 == request {
                proof {
                    self.lemma_map_view_spec();
                }
                return (i, true);
            } else {
                proof {
                    self.lemma_map_view_spec();
                    assert(!self.map_view().dom().contains(request)) by {
                        if self.map_view().dom().contains(request) {
                            let k = choose|k: int| 0 <= k < n && self.entries@[k].0 == request;
                            if k < i as int {
                                assert(self.entries@[k].0 < request);
                            } else if k == i as int {
                                assert(request < self.entries@[k].0);
                            } else {
                                assert(self.entries@[i as int].0 < self.entries@[k].0);
                            }
                        }
                    };
                }
                return (i, false);
            }
        }
        proof {
            self.lemma_map_view_spec();
            assert(!self.map_view().dom().contains(request)) by {
                if self.map_view().dom().contains(request) {
                    let k = choose|k: int| 0 <= k < n && self.entries@[k].0 == request;
                    assert(self.entries@[k].0 < request);
                }
            };
        }
        (i, false)
    }

    /// Whether `request` has a record in this map.
    pub fn contains_key(&self, request: &RequestId) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.map_view().dom().contains(*request),
    {
        let (_, found) = self.find_pos(*request);
        found
    }

    /// Looks up one request record by reference to its ID (compatible with `BTreeMap::get`).
    pub fn get(&self, request: &RequestId) -> (res: Option<&RequestRecord>)
        requires
            self.wf(),
        ensures
            match res {
                Some(r) => self.map_view().dom().contains(*request)
                    && *r == self.map_view()[*request],
                None => !self.map_view().dom().contains(*request),
            },
    {
        let (pos, found) = self.find_pos(*request);
        if found {
            Some(&self.entries[pos].1)
        } else {
            None
        }
    }

    proof fn lemma_insert_at_wf(
        pre: &RecordMap,
        post: &RecordMap,
        pos: int,
        request: RequestId,
        record: RequestRecord,
    )
        requires
            pre.wf(),
            0 <= pos <= pre.entries@.len(),
            forall|k: int| 0 <= k < pos ==> pre.entries@[k].0 < request,
            pos < pre.entries@.len() ==> request < pre.entries@[pos].0,
            post.entries@ =~= pre.entries@.insert(pos, (request, record)),
        ensures
            post.wf(),
    {
        assert forall|a: int, b: int| 0 <= a < b < post.entries@.len() implies
            (#[trigger] post.entries@[a]).0 < (#[trigger] post.entries@[b]).0
        by {
            if a == pos {
                if b == pos + 1 {
                    assert(post.entries@[b] == pre.entries@[pos]);
                } else {
                    assert(pre.entries@[pos].0 < pre.entries@[b - 1].0);
                }
            } else if b == pos {
                assert(a < pos);
            } else if b < pos {
                assert(post.entries@[a] == pre.entries@[a]);
                assert(post.entries@[b] == pre.entries@[b]);
            } else if a > pos {
                assert(post.entries@[a] == pre.entries@[a - 1]);
                assert(post.entries@[b] == pre.entries@[b - 1]);
            } else {
                assert(post.entries@[a] == pre.entries@[a]);
                assert(post.entries@[b] == pre.entries@[b - 1]);
            }
        };
    }

    proof fn lemma_insert_at_map(
        pre: &RecordMap,
        post: &RecordMap,
        pos: int,
        request: RequestId,
        record: RequestRecord,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= pos <= pre.entries@.len(),
            !pre.map_view().dom().contains(request),
            post.entries@ =~= pre.entries@.insert(pos, (request, record)),
        ensures
            post.map_view() =~= pre.map_view().insert(request, record),
    {
        pre.lemma_map_view_spec();
        post.lemma_map_view_spec();
        let old_m = pre.map_view();
        let new_m = post.map_view();
        assert forall|id: RequestId|
            new_m.dom().contains(id) <==> old_m.insert(request, record).dom().contains(id)
        by {
            if new_m.dom().contains(id) {
                let k = choose|k: int| 0 <= k < post.entries@.len() && post.entries@[k].0 == id;
                if k == pos {
                    assert(id == request);
                } else {
                    let ok = if k < pos { k } else { k - 1 };
                    assert(pre.entries@[ok].0 == id);
                    assert(old_m.dom().contains(id));
                }
            }
            if id == request {
                assert(post.entries@[pos].0 == request);
                assert(new_m.dom().contains(id));
            } else if old_m.dom().contains(id) {
                let ok = choose|ok: int| 0 <= ok < pre.entries@.len() && pre.entries@[ok].0 == id;
                let nk = if ok < pos { ok } else { ok + 1 };
                assert(post.entries@[nk] == pre.entries@[ok]);
                assert(new_m.dom().contains(id));
            }
        };
        assert forall|id: RequestId| new_m.dom().contains(id) implies
            new_m[id] == old_m.insert(request, record)[id]
        by {
            let k = choose|k: int| 0 <= k < post.entries@.len() && post.entries@[k].0 == id;
            if k == pos {
                assert(id == request);
                assert(new_m[id] == record);
            } else {
                let ok = if k < pos { k } else { k - 1 };
                assert(post.entries@[k] == pre.entries@[ok]);
                assert(id != request);
                assert(new_m[id] == old_m[id]);
            }
        };
        assert(new_m =~= old_m.insert(request, record));
    }

    /// Inserts a fresh `(request, record)` at sorted position `pos`.
    fn insert_at(&mut self, pos: usize, request: RequestId, record: RequestRecord)
        requires
            old(self).wf(),
            pos <= old(self).entries@.len(),
            !old(self).map_view().dom().contains(request),
            forall|k: int| 0 <= k < pos ==> old(self).entries@[k].0 < request,
            (pos as int) < old(self).entries@.len() ==> request < old(self).entries@[pos as int].0,
        ensures
            final(self).wf(),
            final(self).entries_spec() =~= old(self).entries_spec().insert(pos as int, (request, record)),
            final(self).map_view() =~= old(self).map_view().insert(request, record),
    {
        self.entries.insert(pos, (request, record));
        proof {
            Self::lemma_insert_at_wf(old(self), self, pos as int, request, record);
            Self::lemma_insert_at_map(old(self), self, pos as int, request, record);
        }
    }

    proof fn lemma_update_at_preserves_map(
        pre: &RecordMap,
        post: &RecordMap,
        idx: int,
    )
        requires
            pre.wf(),
            0 <= idx < pre.entries@.len(),
            post.entries@.len() == pre.entries@.len(),
            forall|k: int| 0 <= k < pre.entries@.len() && k != idx ==> post.entries@[k] == pre.entries@[k],
            post.entries@[idx].0 == pre.entries@[idx].0,
        ensures
            post.wf(),
            post.map_view() =~= pre.map_view().insert(pre.entries@[idx].0, post.entries@[idx].1),
    {
        assert forall|a: int, b: int| 0 <= a < b < post.entries@.len() implies
            (#[trigger] post.entries@[a]).0 < (#[trigger] post.entries@[b]).0
        by {
            assert(post.entries@[a].0 == pre.entries@[a].0);
            assert(post.entries@[b].0 == pre.entries@[b].0);
        };
        pre.lemma_map_view_spec();
        post.lemma_map_view_spec();
        let req_id = pre.entries@[idx].0;
        let new_rec = post.entries@[idx].1;
        assert(post.map_view() =~= pre.map_view().insert(req_id, new_rec));
    }
}

/// Every input reaching [`Requests`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// Admit a new request with immutable `prompt` (non-empty) and `seed`.
    Admit {
        request: RequestId,
        prompt: Vec<Token>,
        seed: u64,
    },
    /// Mount running request `request` onto the live engine from its durable record.
    Mount { request: RequestId },
    /// Scheduler launches a step of `count` tokens for mounted request `request`.
    Launch { request: RequestId, count: usize },
    /// Tensor-parallel rank `rank` finishes its work on `request`'s in-flight step.
    RankFinish { request: RequestId, rank: RankId },
    /// Engine commits `request`'s step positions to its context and daemon durable blocks.
    ContextCommit { request: RequestId },
    /// Daemon records committed prefill progress (`target_pos < total_len`, no new token).
    RecordCommitPosOnly { request: RequestId },
    /// Daemon records committed step progress at `total_len` and appends `token` plus any named
    /// model outputs produced by this step.
    RecordCommitToken {
        request: RequestId,
        token: Token,
        named_outputs: BTreeMap<String, Vec<u8>>,
    },
    /// Daemon records completion of `request`'s final committed step.
    RecordFinish {
        request: RequestId,
        named_outputs: BTreeMap<String, Vec<u8>>,
    },
    /// Active engine process was lost: clear volatile mount/step state while preserving durable
    /// request records.
    LoseEngine,
    /// Replacement engine process started; running requests may now be mounted again.
    RestartEngine,
}

/// Every action emitted by [`Requests`].
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    Admitted {
        request: RequestId,
        pending: usize,
    },
    Mounted {
        request: RequestId,
        resume_pos: usize,
        after_loss: bool,
    },
    Launched {
        request: RequestId,
        engine_gen: u64,
        count: usize,
    },
    ContextCommitted {
        request: RequestId,
        pos: usize,
    },
    PosCommitted {
        request: RequestId,
        pos: usize,
    },
    TokenCommitted {
        request: RequestId,
        token: Token,
        pos: usize,
        after_loss: bool,
    },
    Finished {
        request: RequestId,
        pos: usize,
        after_loss: bool,
    },
    EngineLost {
        resumable: Vec<RequestId>,
    },
    EngineRestarted {
        engine_gen: u64,
        resumable: Vec<RequestId>,
    },
    Rejected {
        reason: &'static str,
    },
}

/// Pure, deterministic daemon request-records state machine (`Requests.tla`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requests {
    ranks: RankSet,
    engine_alive: bool,
    engine_gen: u64,
    loss_count: u64,
    records: RecordMap,
    outputs: FifoQueue<Output>,
}

impl Requests {
    /// Spec view of the fixed tensor-parallel rank set (`Requests.tla` `Ranks`).
    pub closed spec fn ranks_spec(&self) -> Set<RankId> {
        self.ranks.set_view()
    }

    /// Spec view of `engineAlive`.
    pub closed spec fn engine_alive_spec(&self) -> bool {
        self.engine_alive
    }

    /// Spec view of `engineGen`.
    pub closed spec fn engine_gen_spec(&self) -> u64 {
        self.engine_gen
    }

    /// Spec view of `lossCount`.
    pub closed spec fn loss_count_spec(&self) -> u64 {
        self.loss_count
    }

    /// Spec view of all admitted request records.
    pub closed spec fn records_spec(&self) -> Map<RequestId, RequestRecord> {
        self.records.map_view()
    }

    /// Structural well-formedness of internal collections (excluding TLA+ safety properties).
    pub closed spec fn wf(&self) -> bool {
        &&& self.ranks.wf()
        &&& self.records.wf()
        &&& self.outputs.wf()
        &&& forall|i: int| 0 <= i < self.records.entries_spec().len() ==> {
            let rec = (#[trigger] self.records.entries_spec()[i]).1;
            &&& rec.named_outputs.wf()
            &&& forall|k: int| 0 <= k < rec.origins@.len() ==> rec.origins@[k].ranks.wf()
            &&& match rec.step {
                Some(s) => s.ranks_done.wf(),
                None => true,
            }
        }
    }
}

// ===========================================================================
// 1-to-1 TLA+ specification of `Requests.tla` and Q1–Q4 proofs
// ===========================================================================

/// Compares all TLA+-modeled fields of two `RequestRecord` values (ignoring `named_outputs`).
pub open spec fn rec_tla_eq(a: RequestRecord, b: RequestRecord) -> bool {
    &&& a.state == b.state
    &&& a.prompt@ == b.prompt@
    &&& a.seed == b.seed
    &&& a.generated@ == b.generated@
    &&& a.rec_pos == b.rec_pos
    &&& a.durable_pos == b.durable_pos
    &&& a.origins@.len() == b.origins@.len()
    &&& (forall|i: int| 0 <= i < a.origins@.len() ==> (
        a.origins@[i].engine_gen == b.origins@[i].engine_gen
        && a.origins@[i].request == b.origins@[i].request
        && a.origins@[i].ranks.set_view() =~= b.origins@[i].ranks.set_view()
    ))
    &&& a.mounted == b.mounted
    &&& a.ctx_committed == b.ctx_committed
    &&& match (a.step, b.step) {
        (None, None) => true,
        (Some(sa), Some(sb)) => (
            sa.engine_gen == sb.engine_gen
            && sa.count == sb.count
            && sa.ranks_done.set_view() =~= sb.ranks_done.set_view()
            && sa.context_committed == sb.context_committed
        ),
        _ => false,
    }
}

/// All durable/volatile fields except `q` are unchanged across a per-request transition.
pub open spec fn other_records_unchanged(pre: Requests, post: Requests, q: RequestId) -> bool {
    forall|r: RequestId| r != q ==> (
        (post.records_spec().dom().contains(r) <==> pre.records_spec().dom().contains(r))
        && (pre.records_spec().dom().contains(r) ==>
            rec_tla_eq(post.records_spec()[r], pre.records_spec()[r]))
    )
}

/// Stuttering on all TLA+ state variables (e.g., when `take` emits `Output::Rejected`).
pub open spec fn spec_stutter(pre: Requests, post: Requests) -> bool {
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// `Requests.tla` `Init`.
pub open spec fn spec_init(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& s.engine_alive_spec()
    &&& s.engine_gen_spec() == 0
    &&& s.loss_count_spec() == 0
    &&& s.records_spec() =~= Map::empty()
}

/// `Requests.tla` `Admit(q, pSeq, s)`.
pub open spec fn spec_admit(
    pre: Requests,
    post: Requests,
    q: RequestId,
    p_seq: Seq<Token>,
    seed: u64,
) -> bool {
    &&& !pre.records_spec().dom().contains(q)
    &&& p_seq.len() >= 1
    &&& p_seq.len() <= usize::MAX as nat
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.records_spec().dom() =~= pre.records_spec().dom().insert(q)
    &&& other_records_unchanged(pre, post, q)
    &&& {
        let r = post.records_spec()[q];
        &&& r.state == RecordState::Running
        &&& r.prompt@ =~= p_seq
        &&& r.seed == seed
        &&& r.generated@.len() == 0
        &&& r.rec_pos == 0
        &&& r.durable_pos == 0
        &&& r.origins@.len() == 0
        &&& !r.mounted
        &&& r.ctx_committed == 0
        &&& r.step.is_none()
    }
}

/// `Requests.tla` `Mount(q)`.
pub open spec fn spec_mount(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& !old_r.mounted
        &&& old_r.step.is_none()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted
        &&& new_r.ctx_committed == old_r.rec_pos
        &&& new_r.step.is_none()
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `Launch(q, k)`.
pub open spec fn spec_launch(pre: Requests, post: Requests, q: RequestId, k: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& k >= 1
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.step.is_none()
        &&& old_r.rec_pos as nat + k as nat <= old_r.total_len_spec()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.step.is_some()
        &&& {
            let s = new_r.step.unwrap();
            &&& s.engine_gen == pre.engine_gen_spec()
            &&& s.count == k
            &&& s.ranks_done.set_view() =~= Set::empty()
            &&& !s.context_committed
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `RankFinish(q, r)`.
pub open spec fn spec_rank_finish(pre: Requests, post: Requests, q: RequestId, r: RankId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.ranks_spec().contains(r)
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.mounted
        &&& old_r.step.is_some()
        &&& {
            let os = old_r.step.unwrap();
            &&& !os.context_committed
            &&& !os.ranks_done.set_view().contains(r)
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos == old_r.rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@ == old_r.origins@
            &&& new_r.mounted == old_r.mounted
            &&& new_r.ctx_committed == old_r.ctx_committed
            &&& new_r.step.is_some()
            &&& {
                let ns = new_r.step.unwrap();
                &&& ns.engine_gen == os.engine_gen
                &&& ns.count == os.count
                &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view().insert(r)
                &&& !ns.context_committed
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `ContextCommit(q)` (`Hazards = {}`).
pub open spec fn spec_context_commit(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.step.is_some()
        &&& {
            let os = old_r.step.unwrap();
            let new_pos = (old_r.ctx_committed as nat + os.count as nat);
            let new_durable = if old_r.durable_pos as nat >= new_pos {
                old_r.durable_pos as nat
            } else {
                new_pos
            };
            &&& !os.context_committed
            &&& os.ranks_done.set_view() =~= pre.ranks_spec()
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos == old_r.rec_pos
            &&& new_r.ctx_committed as nat == new_pos
            &&& new_r.durable_pos as nat == new_durable
            &&& new_r.origins@ == old_r.origins@
            &&& new_r.mounted == old_r.mounted
            &&& new_r.step.is_some()
            &&& {
                let ns = new_r.step.unwrap();
                &&& ns.engine_gen == os.engine_gen
                &&& ns.count == os.count
                &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view()
                &&& ns.context_committed
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `RecordCommitPosOnly(q)` (`Hazards = {}`).
pub open spec fn spec_record_commit_pos_only(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.step.is_some()
        &&& old_r.step.unwrap().context_committed
        &&& (old_r.ctx_committed as nat) < old_r.total_len_spec()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.ctx_committed
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.step.is_none()
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `RecordCommitToken(q, tok)` (`Hazards = {}`).
pub open spec fn spec_record_commit_token(
    pre: Requests,
    post: Requests,
    q: RequestId,
    tok: Token,
) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.step.is_some()
        &&& old_r.step.unwrap().context_committed
        &&& old_r.ctx_committed as nat == old_r.total_len_spec()
        &&& old_r.total_len_spec() < usize::MAX as nat
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ =~= old_r.generated@.push(tok)
        &&& new_r.rec_pos == old_r.ctx_committed
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@.len() == old_r.origins@.len() + 1
        &&& (forall|i: int| 0 <= i < old_r.origins@.len() ==> new_r.origins@[i] == old_r.origins@[i])
        &&& {
            let last_orig = new_r.origins@[old_r.origins@.len() as int];
            let os = old_r.step.unwrap();
            &&& last_orig.engine_gen == os.engine_gen
            &&& last_orig.request == q
            &&& last_orig.ranks.set_view() =~= os.ranks_done.set_view()
        }
        &&& new_r.mounted == old_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.step.is_none()
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `RecordFinish(q)` (`Hazards = {}`).
pub open spec fn spec_record_finish(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.step.is_some()
        &&& old_r.step.unwrap().context_committed
        &&& old_r.generated@.len() >= 1
        &&& old_r.ctx_committed as nat == old_r.total_len_spec()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == RecordState::Done
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.ctx_committed
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.step.is_none()
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Requests.tla` `LoseEngine` (`Hazards = {}`).
pub open spec fn spec_lose_engine(pre: Requests, post: Requests) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.loss_count_spec() < u64::MAX
    &&& !post.engine_alive_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec() + 1
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.records_spec().dom() =~= pre.records_spec().dom()
    &&& forall|q: RequestId| pre.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.step.is_none()
    }
}

/// `Requests.tla` `RestartEngine`.
pub open spec fn spec_restart_engine(pre: Requests, post: Requests) -> bool {
    &&& !pre.engine_alive_spec()
    &&& pre.engine_gen_spec() < u64::MAX
    &&& post.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec() + 1
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// Disjunction of all ten `Requests.tla` design actions (`Hazards = {}`).
pub open spec fn spec_next(pre: Requests, post: Requests) -> bool {
    ||| (exists|q: RequestId, p_seq: Seq<Token>, seed: u64| spec_admit(pre, post, q, p_seq, seed))
    ||| (exists|q: RequestId| spec_mount(pre, post, q))
    ||| (exists|q: RequestId, k: usize| spec_launch(pre, post, q, k))
    ||| (exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r))
    ||| (exists|q: RequestId| spec_context_commit(pre, post, q))
    ||| (exists|q: RequestId| spec_record_commit_pos_only(pre, post, q))
    ||| (exists|q: RequestId, tok: Token| spec_record_commit_token(pre, post, q, tok))
    ||| (exists|q: RequestId| spec_record_finish(pre, post, q))
    ||| spec_lose_engine(pre, post)
    ||| spec_restart_engine(pre, post)
}

/// Q1 (`RequestsSafety.tla` `Q1_TokenFromCompletedStep`): every committed generated token
/// originated from a step launched for that request that completed on every rank.
pub open spec fn q1_token_from_completed_step(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.origins@.len() == rec.generated@.len()
        &&& forall|i: int| 0 <= i < rec.origins@.len() ==> (
            rec.origins@[i].request == q
            && rec.origins@[i].ranks.set_view() =~= s.ranks_spec()
        )
    }
}

/// Q2 (`RequestsSafety.tla` `AppendOnlyAction` / `Q2_TokensAppendOnly`): once admitted, prompt
/// and seed stay immutable and committed generated tokens only grow by appending at the tail.
pub open spec fn q2_tokens_append_only(pre: Requests, post: Requests) -> bool {
    forall|q: RequestId| pre.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& post.records_spec().dom().contains(q)
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& old_r.generated@.len() <= new_r.generated@.len()
        &&& forall|i: int| 0 <= i < old_r.generated@.len() ==>
            new_r.generated@[i] == old_r.generated@[i]
    }
}

/// Q3 (`RequestsSafety.tla` `Q3_PositionCommitted`): the record's position is committed in its
/// durable blocks and active engine context.
pub open spec fn q3_position_committed(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.rec_pos <= rec.durable_pos
        &&& (rec.rec_pos as nat) <= rec.total_len_spec()
        &&& (rec.mounted ==> {
            &&& rec.rec_pos <= rec.ctx_committed
            &&& ((rec.step.is_none() || !rec.step.unwrap().context_committed) ==>
                rec.rec_pos == rec.ctx_committed)
        })
    }
}

/// Q4 (`RequestsSafety.tla` `Q4_ResumableAfterLoss`): every running request holds a complete
/// continuation record and drops all volatile engine mount/step state while the engine is lost.
pub open spec fn q4_resumable_after_loss(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.prompt@.len() >= 1
        &&& (rec.state == RecordState::Running ==> {
            &&& (rec.rec_pos as nat) <= rec.total_len_spec()
            &&& rec.rec_pos <= rec.durable_pos
        })
        &&& (!s.engine_alive_spec() ==> (!rec.mounted && rec.step.is_none() && rec.ctx_committed == 0))
    }
}

/// `RequestsInductive.tla` `StepInv` + `total_len <= usize::MAX` bound.
pub open spec fn spec_step_inv(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.total_len_spec() <= usize::MAX as nat
        &&& (rec.mounted ==> s.engine_alive_spec() && rec.state == RecordState::Running)
        &&& match rec.step {
            None => true,
            Some(st) => {
                &&& s.engine_alive_spec()
                &&& rec.state == RecordState::Running
                &&& rec.mounted
                &&& st.engine_gen == s.engine_gen_spec()
                &&& st.count >= 1
                &&& st.ranks_done.set_view().subset_of(s.ranks_spec())
                &&& if st.context_committed {
                    &&& st.ranks_done.set_view() =~= s.ranks_spec()
                    &&& rec.ctx_committed as nat == rec.rec_pos as nat + st.count as nat
                    &&& rec.ctx_committed <= rec.durable_pos
                    &&& (rec.ctx_committed as nat) <= rec.total_len_spec()
                } else {
                    &&& rec.ctx_committed == rec.rec_pos
                    &&& rec.rec_pos as nat + st.count as nat <= rec.total_len_spec()
                }
            }
        }
    }
}

/// Full TLA+ inductive invariant (`RequestsInductive.tla` `IndInv`).
pub open spec fn spec_inv(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& q1_token_from_completed_step(s)
    &&& q3_position_committed(s)
    &&& q4_resumable_after_loss(s)
    &&& spec_step_inv(s)
}

/// Initiation: `spec_init ==> spec_inv`.
pub proof fn lemma_requests_init_inv(s: Requests)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
}

/// Safety implication: `spec_inv ==> Q1 && Q3 && Q4`.
pub proof fn lemma_requests_inv_implies_q1_q3_q4(s: Requests)
    requires
        spec_inv(s),
    ensures
        q1_token_from_completed_step(s),
        q3_position_committed(s),
        q4_resumable_after_loss(s),
{
}

proof fn lemma_admit_preserves_inv(pre: Requests, post: Requests, q: RequestId, p_seq: Seq<Token>, seed: u64)
    requires
        spec_inv(pre),
        spec_admit(pre, post, q, p_seq, seed),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_mount_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_mount(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_launch_preserves_inv(pre: Requests, post: Requests, q: RequestId, k: usize)
    requires
        spec_inv(pre),
        spec_launch(pre, post, q, k),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_rank_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId, r: RankId)
    requires
        spec_inv(pre),
        spec_rank_finish(pre, post, q, r),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_context_commit_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_context_commit(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_record_commit_pos_only_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_record_commit_pos_only(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_record_commit_token_preserves_inv(pre: Requests, post: Requests, q: RequestId, tok: Token)
    requires
        spec_inv(pre),
        spec_record_commit_token(pre, post, q, tok),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    assert forall|i: int| 0 <= i < new_r.origins@.len() implies (
        new_r.origins@[i].request == q
        && new_r.origins@[i].ranks.set_view() =~= post.ranks_spec()
    ) by {
        if i < old_r.origins@.len() {
            assert(new_r.origins@[i] == old_r.origins@[i]);
        }
    };
}

proof fn lemma_record_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_record_finish(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_lose_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_lose_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

proof fn lemma_restart_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_restart_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
}

/// Inductive step + Q2 action property for `spec_next`.
pub proof fn lemma_requests_next_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
{
    if exists|q: RequestId, p_seq: Seq<Token>, seed: u64| spec_admit(pre, post, q, p_seq, seed) {
        let (q, p_seq, seed) = choose|q: RequestId, p_seq: Seq<Token>, seed: u64|
            spec_admit(pre, post, q, p_seq, seed);
        lemma_admit_preserves_inv(pre, post, q, p_seq, seed);
    } else if exists|q: RequestId| spec_mount(pre, post, q) {
        let q = choose|q: RequestId| spec_mount(pre, post, q);
        lemma_mount_preserves_inv(pre, post, q);
    } else if exists|q: RequestId, k: usize| spec_launch(pre, post, q, k) {
        let (q, k) = choose|q: RequestId, k: usize| spec_launch(pre, post, q, k);
        lemma_launch_preserves_inv(pre, post, q, k);
    } else if exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r) {
        let (q, r) = choose|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r);
        lemma_rank_finish_preserves_inv(pre, post, q, r);
    } else if exists|q: RequestId| spec_context_commit(pre, post, q) {
        let q = choose|q: RequestId| spec_context_commit(pre, post, q);
        lemma_context_commit_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_record_commit_pos_only(pre, post, q) {
        let q = choose|q: RequestId| spec_record_commit_pos_only(pre, post, q);
        lemma_record_commit_pos_only_preserves_inv(pre, post, q);
    } else if exists|q: RequestId, tok: Token| spec_record_commit_token(pre, post, q, tok) {
        let (q, tok) = choose|q: RequestId, tok: Token| spec_record_commit_token(pre, post, q, tok);
        lemma_record_commit_token_preserves_inv(pre, post, q, tok);
    } else if exists|q: RequestId| spec_record_finish(pre, post, q) {
        let q = choose|q: RequestId| spec_record_finish(pre, post, q);
        lemma_record_finish_preserves_inv(pre, post, q);
    } else if spec_lose_engine(pre, post) {
        lemma_lose_engine_preserves_inv(pre, post);
    } else {
        assert(spec_restart_engine(pre, post));
        lemma_restart_engine_preserves_inv(pre, post);
    }
}

impl Requests {
    /// Verified constructor from a non-empty `Vec<RankId>`.
    pub fn from_ranks(ranks_vec: Vec<RankId>) -> (res: Self)
        requires
            ranks_vec@.len() > 0,
        ensures
            res.inv(),
            spec_init(res),
    {
        let mut ranks = RankSet::new();
        let n = ranks_vec.len();
        let mut i: usize = 0;
        while i < n
            invariant
                ranks.wf(),
                0 <= i <= n,
                n == ranks_vec@.len(),
                n > 0,
                i > 0 ==> !ranks.set_view().is_empty(),
            decreases n - i,
        {
            let r = ranks_vec[i];
            let _ = ranks.insert(r);
            proof {
                assert(ranks.set_view().contains(r));
                assert(!ranks.set_view().is_empty());
            }
            i += 1;
        }
        let res = Self {
            ranks,
            engine_alive: true,
            engine_gen: 0,
            loss_count: 0,
            records: RecordMap::new(),
            outputs: FifoQueue::new(),
        };
        proof {
            lemma_requests_init_inv(res);
        }
        res
    }

    /// Whether an engine process is currently alive.
    pub fn engine_alive(&self) -> (res: bool)
        ensures
            res == self.engine_alive_spec(),
    {
        self.engine_alive
    }

    /// Generation number of the active engine (increments on each restart).
    pub fn engine_gen(&self) -> (res: u64)
        ensures
            res == self.engine_gen_spec(),
    {
        self.engine_gen
    }

    /// Number of engine losses survived.
    pub fn loss_count(&self) -> (res: u64)
        ensures
            res == self.loss_count_spec(),
    {
        self.loss_count
    }

    /// Look up one request record by ID.
    pub fn get(&self, request: RequestId) -> (res: Option<&RequestRecord>)
        requires
            self.wf(),
        ensures
            match res {
                Some(r) => self.records_spec().dom().contains(request)
                    && *r == self.records_spec()[request],
                None => !self.records_spec().dom().contains(request),
            },
    {
        self.records.get(&request)
    }

    /// Every request record held by the daemon.
    pub fn records(&self) -> (res: &RecordMap)
        ensures
            res.map_view() =~= self.records_spec(),
            self.wf() ==> res.wf(),
    {
        &self.records
    }

    /// Running requests not yet mounted on the active engine, in ascending `RequestId` order.
    pub fn unmounted_running(&self) -> (res: Vec<RequestId>)
        requires
            self.wf(),
        ensures
            forall|k: int| 0 <= k < res@.len() ==> {
                let id = #[trigger] res@[k];
                &&& self.records_spec().dom().contains(id)
                &&& self.records_spec()[id].state == RecordState::Running
                &&& !self.records_spec()[id].mounted
            },
    {
        proof {
            self.records.lemma_map_view_spec();
        }
        let mut out = Vec::new();
        let n = self.records.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.records.entries@.len(),
                forall|k: int| 0 <= k < out@.len() ==> {
                    let id = #[trigger] out@[k];
                    &&& self.records_spec().dom().contains(id)
                    &&& self.records_spec()[id].state == RecordState::Running
                    &&& !self.records_spec()[id].mounted
                },
            decreases n - i,
        {
            let id = self.records.entries[i].0;
            let rec = &self.records.entries[i].1;
            if matches!(rec.state, RecordState::Running) && !rec.mounted {
                proof {
                    self.records.lemma_map_view_spec();
                }
                out.push(id);
            }
            i += 1;
        }
        out
    }

    fn emit(&mut self, output: Output)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).ranks == old(self).ranks,
            final(self).engine_alive == old(self).engine_alive,
            final(self).engine_gen == old(self).engine_gen,
            final(self).loss_count == old(self).loss_count,
            final(self).records == old(self).records,
    {
        self.outputs.push_back(output);
    }

    fn take_admit(&mut self, request: RequestId, prompt: Vec<Token>, seed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        let (pos, found) = self.records.find_pos(request);
        if prompt.is_empty() || found {
            self.emit(Output::Rejected {
                reason: "empty prompt or duplicate request id",
            });
            return;
        }
        let pending = prompt.len();
        let ghost p_seq = prompt@;
        let rec = RequestRecord {
            state: RecordState::Running,
            prompt,
            seed,
            generated: Vec::new(),
            rec_pos: 0,
            durable_pos: 0,
            origins: Vec::new(),
            named_outputs: NamedOutputs::new(),
            mounted: false,
            ctx_committed: 0,
            step: None,
        };
        self.records.insert_at(pos, request, rec);
        self.emit(Output::Admitted { request, pending });
        proof {
            assert(spec_admit(*old(self), *self, request, p_seq, seed));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
                let r = (#[trigger] self.records.entries_spec()[i]).1;
                &&& r.named_outputs.wf()
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& match r.step {
                    Some(s) => s.ranks_done.wf(),
                    None => true,
                }
            } by {
                if i == pos as int {
                    assert(self.records.entries_spec()[i].1 == rec);
                } else {
                    let oi = if i < pos as int { i } else { i - 1 };
                    assert(self.records.entries_spec()[i] == old(self).records.entries_spec()[oi]);
                }
            };
            assert(self.wf());
        }
    }

    fn take_mount(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine is not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.step.is_some()
        {
            self.emit(Output::Rejected {
                reason: "request is not mountable",
            });
            return;
        }
        let resume_pos = self.records.entries[pos].1.rec_pos;
        self.records.entries[pos].1.mounted = true;
        self.records.entries[pos].1.ctx_committed = resume_pos;
        let after_loss = self.loss_count > 0;
        self.emit(Output::Mounted {
            request,
            resume_pos,
            after_loss,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_mount(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_launch(&mut self, request: RequestId, count: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine is not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        let rec_pos = self.records.entries[pos].1.rec_pos;
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.step.is_some()
            || count == 0
            || rec_pos > total
            || count > total - rec_pos
        {
            self.emit(Output::Rejected {
                reason: "invalid launch parameters or request state",
            });
            return;
        }
        let engine_gen = self.engine_gen;
        self.records.entries[pos].1.step = Some(ActiveStep {
            engine_gen,
            count,
            ranks_done: RankSet::new(),
            context_committed: false,
        });
        self.emit(Output::Launched {
            request,
            engine_gen,
            count,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_launch(*old(self), *self, request, count));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_rank_finish(&mut self, request: RequestId, rank: RankId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive || !self.ranks.contains(rank) {
            self.emit(Output::Rejected {
                reason: "engine not alive or unknown rank",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let (step_committed, already_done) = match &self.records.entries[pos].1.step {
            Some(s) => (s.context_committed, s.ranks_done.contains(rank)),
            None => {
                self.emit(Output::Rejected {
                    reason: "no active step",
                });
                return;
            }
        };
        if !self.records.entries[pos].1.mounted || step_committed || already_done {
            self.emit(Output::Rejected {
                reason: "rank already finished or context already committed",
            });
            return;
        }
        if let Some(step) = &mut self.records.entries[pos].1.step {
            let _ = step.ranks_done.insert(rank);
        }
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_rank_finish(*old(self), *self, request, rank));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_context_commit(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let step_ref = match &self.records.entries[pos].1.step {
            Some(s) => s,
            None => {
                self.emit(Output::Rejected {
                    reason: "no active step",
                });
                return;
            }
        };
        let all_ranks_done = step_ref.ranks_done.eq_set(&self.ranks);
        let step_committed = step_ref.context_committed;
        let step_count = step_ref.count;
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || step_committed
            || !all_ranks_done
        {
            self.emit(Output::Rejected {
                reason: "not all ranks finished before context commit",
            });
            return;
        }
        let new_pos = self.records.entries[pos].1.ctx_committed + step_count;
        self.records.entries[pos].1.ctx_committed = new_pos;
        if new_pos > self.records.entries[pos].1.durable_pos {
            self.records.entries[pos].1.durable_pos = new_pos;
        }
        if let Some(step) = &mut self.records.entries[pos].1.step {
            step.context_committed = true;
        }
        self.emit(Output::ContextCommitted {
            request,
            pos: new_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_context_commit(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_record_commit_pos_only(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let step_committed = match &self.records.entries[pos].1.step {
            Some(s) => s.context_committed,
            None => false,
        };
        let total = self.records.entries[pos].1.total_len();
        let ctx_pos = self.records.entries[pos].1.ctx_committed;
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !step_committed
            || ctx_pos >= total
        {
            self.emit(Output::Rejected {
                reason: "context not committed or already at total_len",
            });
            return;
        }
        self.records.entries[pos].1.rec_pos = ctx_pos;
        self.records.entries[pos].1.step = None;
        self.emit(Output::PosCommitted {
            request,
            pos: ctx_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_record_commit_pos_only(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_record_commit_token(
        &mut self,
        request: RequestId,
        token: Token,
        named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let step_committed = match &self.records.entries[pos].1.step {
            Some(s) => s.context_committed,
            None => false,
        };
        let total = self.records.entries[pos].1.total_len();
        let ctx_pos = self.records.entries[pos].1.ctx_committed;
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !step_committed
            || ctx_pos != total
            || total == usize::MAX
        {
            self.emit(Output::Rejected {
                reason: "context not committed at total_len",
            });
            return;
        }
        let step = match self.records.entries[pos].1.step.take() {
            Some(s) => s,
            None => {
                self.emit(Output::Rejected {
                    reason: "missing active step",
                });
                return;
            }
        };
        self.records.entries[pos].1.rec_pos = ctx_pos;
        self.records.entries[pos].1.generated.push(token);
        self.records.entries[pos].1.origins.push(TokenOrigin {
            engine_gen: step.engine_gen,
            request,
            ranks: step.ranks_done,
        });
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        self.emit(Output::TokenCommitted {
            request,
            token,
            pos: ctx_pos,
            after_loss,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_record_commit_token(*old(self), *self, request, token));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_record_finish(
        &mut self,
        request: RequestId,
        named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.emit(Output::Rejected {
                reason: "engine not alive",
            });
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.emit(Output::Rejected {
                reason: "unknown request",
            });
            return;
        }
        let step_committed = match &self.records.entries[pos].1.step {
            Some(s) => s.context_committed,
            None => false,
        };
        let total = self.records.entries[pos].1.total_len();
        let ctx_pos = self.records.entries[pos].1.ctx_committed;
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !step_committed
            || self.records.entries[pos].1.generated.is_empty()
            || ctx_pos != total
        {
            self.emit(Output::Rejected {
                reason: "cannot finish request before committing final step",
            });
            return;
        }
        self.records.entries[pos].1.rec_pos = ctx_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.step = None;
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        self.emit(Output::Finished {
            request,
            pos: ctx_pos,
            after_loss,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_record_finish(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_lose_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if !self.engine_alive || self.loss_count == u64::MAX {
            self.emit(Output::Rejected {
                reason: "engine already dead",
            });
            return;
        }
        self.engine_alive = false;
        self.loss_count += 1;
        let mut resumable = Vec::new();
        let n = self.records.entries.len();
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == old(self).records.entries@.len(),
                self.records.entries@.len() == n,
                self.ranks == old(self).ranks,
                self.outputs == old(self).outputs,
                !self.engine_alive,
                self.loss_count == old(self).loss_count + 1,
                self.engine_gen == old(self).engine_gen,
                forall|k: int| 0 <= k < n ==>
                    self.records.entries@[k].0 == old(self).records.entries@[k].0,
                forall|k: int| i <= k < n ==>
                    self.records.entries@[k] == old(self).records.entries@[k],
                forall|k: int| 0 <= k < i ==> {
                    let old_r = old(self).records.entries@[k].1;
                    let new_r = (#[trigger] self.records.entries@[k]).1;
                    &&& new_r.state == old_r.state
                    &&& new_r.prompt@ == old_r.prompt@
                    &&& new_r.seed == old_r.seed
                    &&& new_r.generated@ == old_r.generated@
                    &&& new_r.rec_pos == old_r.rec_pos
                    &&& new_r.durable_pos == old_r.durable_pos
                    &&& new_r.origins@ == old_r.origins@
                    &&& new_r.named_outputs == old_r.named_outputs
                    &&& !new_r.mounted
                    &&& new_r.ctx_committed == 0
                    &&& new_r.step.is_none()
                },
            decreases n - i,
        {
            let id = self.records.entries[i].0;
            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.step = None;
            if matches!(self.records.entries[i].1.state, RecordState::Running) {
                resumable.push(id);
            }
            i += 1;
        }
        self.emit(Output::EngineLost { resumable });
        proof {
            assert forall|a: int, b: int| 0 <= a < b < self.records.entries@.len() implies
                (#[trigger] self.records.entries@[a]).0 < (#[trigger] self.records.entries@[b]).0
            by {
                assert(self.records.entries@[a].0 == old(self).records.entries@[a].0);
                assert(self.records.entries@[b].0 == old(self).records.entries@[b].0);
            };
            assert(self.records.wf());
            old(self).records.lemma_map_view_spec();
            self.records.lemma_map_view_spec();
            assert(self.records_spec().dom() =~= old(self).records_spec().dom()) by {
                assert forall|q: RequestId|
                    self.records_spec().dom().contains(q) <==> old(self).records_spec().dom().contains(q)
                by {
                    if self.records_spec().dom().contains(q) {
                        let k = choose|k: int| 0 <= k < n && self.records.entries@[k].0 == q;
                        assert(old(self).records.entries@[k].0 == q);
                    }
                    if old(self).records_spec().dom().contains(q) {
                        let k = choose|k: int| 0 <= k < n && old(self).records.entries@[k].0 == q;
                        assert(self.records.entries@[k].0 == q);
                    }
                };
            };
            assert forall|q: RequestId| old(self).records_spec().dom().contains(q) implies {
                let old_r = old(self).records_spec()[q];
                let new_r = self.records_spec()[q];
                &&& new_r.state == old_r.state
                &&& new_r.prompt@ == old_r.prompt@
                &&& new_r.seed == old_r.seed
                &&& new_r.generated@ == old_r.generated@
                &&& new_r.rec_pos == old_r.rec_pos
                &&& new_r.durable_pos == old_r.durable_pos
                &&& new_r.origins@ == old_r.origins@
                &&& !new_r.mounted
                &&& new_r.ctx_committed == 0
                &&& new_r.step.is_none()
            } by {
                let k = choose|k: int| 0 <= k < n && old(self).records.entries@[k].0 == q;
                assert(self.records.entries@[k].0 == q);
                assert(old(self).records_spec()[q] == old(self).records.entries@[k].1);
                assert(self.records_spec()[q] == self.records.entries@[k].1);
            };
            assert(spec_lose_engine(*old(self), *self));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_restart_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_next(*old(self), *final(self)) || spec_stutter(*old(self), *final(self)),
    {
        if self.engine_alive || self.engine_gen == u64::MAX {
            self.emit(Output::Rejected {
                reason: "engine already alive",
            });
            return;
        }
        self.engine_alive = true;
        self.engine_gen += 1;
        let resumable = self.unmounted_running();
        let engine_gen = self.engine_gen;
        self.emit(Output::EngineRestarted {
            engine_gen,
            resumable,
        });
        proof {
            assert(spec_restart_engine(*old(self), *self));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }
}

impl Machine for Requests {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf() && spec_inv(*self)
    }

    open spec fn spec_step(pre: Self, post: Self, _input: Input) -> bool {
        spec_next(pre, post) || spec_stutter(pre, post)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Admit {
                request,
                prompt,
                seed,
            } => self.take_admit(request, prompt, seed),
            Input::Mount { request } => self.take_mount(request),
            Input::Launch { request, count } => self.take_launch(request, count),
            Input::RankFinish { request, rank } => self.take_rank_finish(request, rank),
            Input::ContextCommit { request } => self.take_context_commit(request),
            Input::RecordCommitPosOnly { request } => self.take_record_commit_pos_only(request),
            Input::RecordCommitToken {
                request,
                token,
                named_outputs,
            } => self.take_record_commit_token(request, token, named_outputs),
            Input::RecordFinish {
                request,
                named_outputs,
            } => self.take_record_finish(request, named_outputs),
            Input::LoseEngine => self.take_lose_engine(),
            Input::RestartEngine => self.take_restart_engine(),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.outputs.pop_front()
    }
}

} // verus!

impl Clone for Input {
    fn clone(&self) -> Self {
        match self {
            Self::Admit {
                request,
                prompt,
                seed,
            } => Self::Admit {
                request: *request,
                prompt: prompt.clone(),
                seed: *seed,
            },
            Self::Mount { request } => Self::Mount { request: *request },
            Self::Launch { request, count } => Self::Launch {
                request: *request,
                count: *count,
            },
            Self::RankFinish { request, rank } => Self::RankFinish {
                request: *request,
                rank: *rank,
            },
            Self::ContextCommit { request } => Self::ContextCommit { request: *request },
            Self::RecordCommitPosOnly { request } => {
                Self::RecordCommitPosOnly { request: *request }
            }
            Self::RecordCommitToken {
                request,
                token,
                named_outputs,
            } => Self::RecordCommitToken {
                request: *request,
                token: *token,
                named_outputs: named_outputs.clone(),
            },
            Self::RecordFinish {
                request,
                named_outputs,
            } => Self::RecordFinish {
                request: *request,
                named_outputs: named_outputs.clone(),
            },
            Self::LoseEngine => Self::LoseEngine,
            Self::RestartEngine => Self::RestartEngine,
        }
    }
}

impl Clone for Output {
    fn clone(&self) -> Self {
        match self {
            Self::Admitted { request, pending } => Self::Admitted {
                request: *request,
                pending: *pending,
            },
            Self::Mounted {
                request,
                resume_pos,
                after_loss,
            } => Self::Mounted {
                request: *request,
                resume_pos: *resume_pos,
                after_loss: *after_loss,
            },
            Self::Launched {
                request,
                engine_gen,
                count,
            } => Self::Launched {
                request: *request,
                engine_gen: *engine_gen,
                count: *count,
            },
            Self::ContextCommitted { request, pos } => Self::ContextCommitted {
                request: *request,
                pos: *pos,
            },
            Self::PosCommitted { request, pos } => Self::PosCommitted {
                request: *request,
                pos: *pos,
            },
            Self::TokenCommitted {
                request,
                token,
                pos,
                after_loss,
            } => Self::TokenCommitted {
                request: *request,
                token: *token,
                pos: *pos,
                after_loss: *after_loss,
            },
            Self::Finished {
                request,
                pos,
                after_loss,
            } => Self::Finished {
                request: *request,
                pos: *pos,
                after_loss: *after_loss,
            },
            Self::EngineLost { resumable } => Self::EngineLost {
                resumable: resumable.clone(),
            },
            Self::EngineRestarted {
                engine_gen,
                resumable,
            } => Self::EngineRestarted {
                engine_gen: *engine_gen,
                resumable: resumable.clone(),
            },
            Self::Rejected { reason } => Self::Rejected { reason },
        }
    }
}

impl PartialOrd for RecordState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RecordState {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Running, Self::Running) | (Self::Done, Self::Done) => Ordering::Equal,
            (Self::Running, Self::Done) => Ordering::Less,
            (Self::Done, Self::Running) => Ordering::Greater,
        }
    }
}

impl RankSet {
    /// Iterates over stored ranks in ascending order.
    pub fn iter(&self) -> core::slice::Iter<'_, RankId> {
        self.items.iter()
    }
}

impl RecordMap {
    /// Iterates over stored `(RequestId, RequestRecord)` entries in ascending ID order.
    pub fn iter(&self) -> core::slice::Iter<'_, (RequestId, RequestRecord)> {
        self.entries.iter()
    }
}

impl core::ops::Index<&RequestId> for RecordMap {
    type Output = RequestRecord;

    fn index(&self, request: &RequestId) -> &Self::Output {
        match self.get(request) {
            Some(rec) => rec,
            None => panic!("unknown request id {request}"),
        }
    }
}

impl Requests {
    /// Creates a request-records machine for a worker group with the given `ranks` (non-empty).
    ///
    /// # Panics
    ///
    /// Panics if `ranks` is empty.
    pub fn new(ranks: impl IntoIterator<Item = RankId>) -> Self {
        let ranks_vec: Vec<RankId> = ranks.into_iter().collect();
        assert!(!ranks_vec.is_empty(), "at least one rank is required");
        Self::from_ranks(ranks_vec)
    }

    /// Verifies invariants Q1–Q4 on the current state.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check(&self) -> Result<(), String> {
        for (id, rec) in &self.records.entries {
            let id = *id;
            if rec.prompt.is_empty() {
                return Err(format!("request {id} has empty prompt (Q2)"));
            }
            if rec.generated.len() != rec.origins.len() {
                return Err(format!("request {id} token/origin count mismatch (Q1)"));
            }
            for (idx, orig) in rec.origins.iter().enumerate() {
                if orig.request != id || orig.ranks != self.ranks {
                    return Err(format!(
                        "request {id} token {idx} invalid provenance {orig:?} (Q1)"
                    ));
                }
            }
            if rec.rec_pos > rec.durable_pos {
                return Err(format!(
                    "request {id} rec_pos {} > durable_pos {} (Q3)",
                    rec.rec_pos, rec.durable_pos
                ));
            }
            if rec.rec_pos > rec.total_len() {
                return Err(format!(
                    "request {id} rec_pos {} > total_len {} (Q3)",
                    rec.rec_pos,
                    rec.total_len()
                ));
            }
            if !self.engine_alive && (rec.mounted || rec.step.is_some() || rec.ctx_committed != 0) {
                return Err(format!(
                    "request {id} retains volatile engine state while engine dead (Q4)"
                ));
            }
            if rec.mounted && rec.rec_pos > rec.ctx_committed {
                return Err(format!(
                    "request {id} rec_pos {} > ctx_committed {} (Q3)",
                    rec.rec_pos, rec.ctx_committed
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness;
    use crate::machine::drain;

    #[test]
    fn engine_loss_preserves_running_record_and_resumes_cleanly() {
        let mut reqs = Requests::new([0, 1]);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![10, 20, 30],
            seed: 42,
        });
        reqs.take(Input::Mount { request: 1 });
        reqs.take(Input::Launch {
            request: 1,
            count: 3,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        // Attempting context commit before rank 1 finishes is refused (Q1/Q3).
        let _ = drain(&mut reqs);
        reqs.take(Input::ContextCommit { request: 1 });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Rejected { .. }]
        ));

        reqs.take(Input::RankFinish {
            request: 1,
            rank: 1,
        });
        reqs.take(Input::ContextCommit { request: 1 });
        reqs.take(Input::RecordCommitToken {
            request: 1,
            token: 99,
            named_outputs: BTreeMap::from([("logprob".to_owned(), vec![1, 2, 3, 4])]),
        });
        let _ = drain(&mut reqs);
        assert!(reqs.check().is_ok());

        // Start a decode step, then lose engine mid-step before commit!
        reqs.take(Input::Launch {
            request: 1,
            count: 1,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        reqs.take(Input::LoseEngine);
        let lost_out = drain(&mut reqs);
        assert!(matches!(
            lost_out.last(),
            Some(Output::EngineLost { resumable }) if resumable == &[1]
        ));
        assert!(reqs.check().is_ok());

        // Restart engine, remount at committed pos 3, finish token 99 and end.
        reqs.take(Input::RestartEngine);
        reqs.take(Input::Mount { request: 1 });
        let out = drain(&mut reqs);
        assert!(matches!(
            out.last(),
            Some(Output::Mounted {
                request: 1,
                resume_pos: 3,
                after_loss: true,
            })
        ));
        reqs.take(Input::Launch {
            request: 1,
            count: 1,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 1,
        });
        reqs.take(Input::ContextCommit { request: 1 });
        reqs.take(Input::RecordFinish {
            request: 1,
            named_outputs: BTreeMap::new(),
        });
        let end_out = drain(&mut reqs);
        assert!(matches!(
            end_out.last(),
            Some(Output::Finished {
                request: 1,
                pos: 4,
                after_loss: true,
            })
        ));
        assert!(reqs.check().is_ok());
    }

    #[test]
    fn shared_harness_enumerates_requests_preserving_q1_to_q4() {
        let mut start = Requests::new([0, 1]);
        start.take(Input::Admit {
            request: 1,
            prompt: vec![7, 8],
            seed: 9,
        });
        let _ = drain(&mut start);

        let alphabet = vec![
            Input::Mount { request: 1 },
            Input::Launch {
                request: 1,
                count: 1,
            },
            Input::Launch {
                request: 1,
                count: 2,
            },
            Input::RankFinish {
                request: 1,
                rank: 0,
            },
            Input::RankFinish {
                request: 1,
                rank: 1,
            },
            Input::ContextCommit { request: 1 },
            Input::RecordCommitPosOnly { request: 1 },
            Input::RecordCommitToken {
                request: 1,
                token: 11,
                named_outputs: BTreeMap::new(),
            },
            Input::RecordFinish {
                request: 1,
                named_outputs: BTreeMap::new(),
            },
            Input::LoseEngine,
            Input::RestartEngine,
        ];

        let report = harness::enumerate(
            start,
            8,
            Clone::clone,
            |s, _| s.clone(),
            |s| {
                let r = &s.records[&1];
                format!(
                    "{:?}|{}|{}|{}|{}|{}|{}|{:?}",
                    r.state,
                    r.generated.len(),
                    r.rec_pos,
                    r.durable_pos,
                    r.mounted,
                    r.ctx_committed,
                    s.engine_alive,
                    r.step
                        .as_ref()
                        .map(|st| (st.count, &st.ranks_done, st.context_committed))
                )
            },
            |_| alphabet.clone(),
            Requests::check,
            |_| {},
        );
        assert!(report.is_ok());
        if let Ok(report) = report {
            assert!(
                report.states > 15 && report.transitions > 150,
                "unexpected report: {report:?}"
            );
        }
    }
}
