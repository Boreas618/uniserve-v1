//! Daemon-owned request records state machine.
//!
//! Aligned 1:1 with `tools/verification/requests/model/Requests.tla` and verified in place with
//! Verus (zero `assume`, `admit`, `external_body`, or `unsafe`).
//!
//! Holds every request's immutable prompt tokens, RNG seed and stop facts, its append-only
//! committed generated tokens, its committed context position, its durable block watermark, and
//! named per-request model outputs (such as logprobs or reward values). When an engine process is
//! lost, volatile mount/step state clears while every running request's record stays resumable by
//! a replacement engine from its durable committed position.
//!
//! The stop facts ([`Stop`]) are values the protocol package stated for the request when it
//! rendered it: the most and fewest tokens it generates, its end-of-sequence tokens, and whether
//! they end it. A record ends at the first committed token that meets one; the base holds no
//! default of its own for any of them. A prefix of the record the context layer found cached is
//! committed as such ([`Input::Mapped`]), with no step, and a record that ended leaves the machine
//! only by [`Input::Forget`].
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
//! - Q5 (`q5_running_meets_no_stop`, `q5_ends_once`): a record ends exactly once, by a stop fact,
//!   by `Discard`, or by its final step (`RecordFinish`): a running record holds no committed
//!   token that meets a stop fact, an ended record never runs again, and only an ended record is
//!   forgotten.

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

/// The stop facts the protocol package stated for a request when it rendered it. The record ends
/// at the first committed token that meets one (`spec_stop_fact`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stop {
    /// The most tokens the request generates: the token that reaches it ends the record.
    pub max_tokens: u32,
    /// The fewest tokens the request generates before an end-of-sequence token ends it.
    pub min_tokens: u32,
    /// The end-of-sequence tokens.
    pub eos: Vec<Token>,
    /// Whether an end-of-sequence token ends nothing.
    pub ignore_eos: bool,
}

/// Whether the `count`-th generated token (1-based), `token`, meets a stop fact of `stop`.
pub open spec fn spec_stop_fact(stop: Stop, count: nat, token: Token) -> bool {
    ||| count >= stop.max_tokens as nat
    ||| (!stop.ignore_eos && stop.eos@.contains(token) && count >= stop.min_tokens as nat)
}

/// Whether generated token `i` (0-based) of `tokens` meets a stop fact of `stop`.
pub open spec fn spec_meets_stop(stop: Stop, tokens: Seq<Token>, i: int) -> bool {
    spec_stop_fact(stop, (i + 1) as nat, tokens[i])
}

/// Whether the `count`-th generated token (1-based), `token`, meets a stop fact of `stop`.
fn stops_at(stop: &Stop, count: usize, token: Token) -> (res: bool)
    ensures
        res == spec_stop_fact(*stop, count as nat, token),
{
    if count >= stop.max_tokens as usize {
        return true;
    }
    if stop.ignore_eos || count < stop.min_tokens as usize {
        return false;
    }
    let n = stop.eos.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == stop.eos@.len(),
            count < stop.max_tokens as usize,
            !stop.ignore_eos,
            count >= stop.min_tokens as usize,
            forall|k: int| 0 <= k < i ==> stop.eos@[k] != token,
        decreases n - i,
    {
        if stop.eos[i] == token {
            proof {
                assert(stop.eos@[i as int] == token);
            }
            return true;
        }
        i += 1;
    }
    false
}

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
    /// Maximum position advance reserved when this step was launched (`>= 1`).
    pub bound: usize,
    pub ranks_done: RankSet,
    pub context_committed: bool,
    /// Actual committed advance once `context_committed == true` (`1..=bound`, else `0`).
    pub committed: usize,
}

/// Sum of reserved `bound` across a sequence of in-flight steps.
pub open spec fn spec_in_flight_sum(steps: Seq<ActiveStep>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        spec_in_flight_sum(steps.drop_last()) + steps.last().bound as nat
    }
}

/// Sum of `committed` across a sequence of in-flight steps.
pub open spec fn spec_committed_sum(steps: Seq<ActiveStep>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        spec_committed_sum(steps.drop_last()) + steps.last().committed as nat
    }
}

/// Helper: `spec_in_flight_sum` over `steps.push(s)`.
pub proof fn lemma_in_flight_sum_push(steps: Seq<ActiveStep>, s: ActiveStep)
    ensures
        spec_in_flight_sum(steps.push(s)) == spec_in_flight_sum(steps) + s.bound as nat,
{
    assert(steps.push(s).drop_last() =~= steps);
}

/// Helper: `spec_committed_sum` over `steps.push(s)`.
pub proof fn lemma_committed_sum_push(steps: Seq<ActiveStep>, s: ActiveStep)
    ensures
        spec_committed_sum(steps.push(s)) == spec_committed_sum(steps) + s.committed as nat,
{
    assert(steps.push(s).drop_last() =~= steps);
}

/// Helper: `spec_in_flight_sum` splits at head.
pub proof fn lemma_in_flight_sum_tail(steps: Seq<ActiveStep>)
    requires
        steps.len() > 0,
    ensures
        spec_in_flight_sum(steps)
            == steps[0].bound as nat + spec_in_flight_sum(steps.subrange(1, steps.len() as int)),
    decreases steps.len(),
{
    let n = steps.len() as int;
    if n == 1 {
        assert(steps.drop_last() =~= Seq::empty());
        assert(steps.subrange(1, 1) =~= Seq::empty());
    } else {
        let p = steps.drop_last();
        lemma_in_flight_sum_tail(p);
        let tail = steps.subrange(1, n);
        assert(tail.drop_last() =~= p.subrange(1, n - 1));
        assert(tail.last() == steps.last());
        assert(p[0] == steps[0]);
    }
}

/// Helper: `spec_committed_sum` splits at head.
pub proof fn lemma_committed_sum_tail(steps: Seq<ActiveStep>)
    requires
        steps.len() > 0,
    ensures
        spec_committed_sum(steps)
            == steps[0].committed as nat + spec_committed_sum(steps.subrange(1, steps.len() as int)),
    decreases steps.len(),
{
    let n = steps.len() as int;
    if n == 1 {
        assert(steps.drop_last() =~= Seq::empty());
        assert(steps.subrange(1, 1) =~= Seq::empty());
    } else {
        let p = steps.drop_last();
        lemma_committed_sum_tail(p);
        let tail = steps.subrange(1, n);
        assert(tail.drop_last() =~= p.subrange(1, n - 1));
        assert(tail.last() == steps.last());
        assert(p[0] == steps[0]);
    }
}

/// Helper: updating one step without changing `bound` preserves `spec_in_flight_sum`.
pub proof fn lemma_in_flight_sum_update(steps: Seq<ActiveStep>, idx: int, s: ActiveStep)
    requires
        0 <= idx < steps.len(),
        s.bound == steps[idx].bound,
    ensures
        spec_in_flight_sum(steps.update(idx, s)) == spec_in_flight_sum(steps),
    decreases steps.len(),
{
    let u = steps.update(idx, s);
    let n = steps.len() as int;
    if idx == n - 1 {
        assert(u.drop_last() =~= steps.drop_last());
        assert(u.last().bound == steps.last().bound);
    } else {
        assert(u.drop_last() =~= steps.drop_last().update(idx, s));
        assert(u.last() == steps.last());
        lemma_in_flight_sum_update(steps.drop_last(), idx, s);
    }
}

/// Helper: updating one step with `steps[idx].committed == 0` increases `spec_committed_sum` by `s.committed`.
pub proof fn lemma_committed_sum_update(steps: Seq<ActiveStep>, idx: int, s: ActiveStep)
    requires
        0 <= idx < steps.len(),
        steps[idx].committed == 0,
    ensures
        spec_committed_sum(steps.update(idx, s)) == spec_committed_sum(steps) + s.committed as nat,
    decreases steps.len(),
{
    let u = steps.update(idx, s);
    let n = steps.len() as int;
    if idx == n - 1 {
        assert(u.drop_last() =~= steps.drop_last());
        assert(u.last().committed == s.committed);
    } else {
        assert(u.drop_last() =~= steps.drop_last().update(idx, s));
        assert(u.last() == steps.last());
        lemma_committed_sum_update(steps.drop_last(), idx, s);
    }
}

/// Helper: `committed <= bound` per step implies `spec_committed_sum <= spec_in_flight_sum`.
pub proof fn lemma_committed_le_in_flight(steps: Seq<ActiveStep>)
    requires
        forall|i: int| 0 <= i < steps.len() ==> steps[i].committed <= steps[i].bound,
    ensures
        spec_committed_sum(steps) <= spec_in_flight_sum(steps),
    decreases steps.len(),
{
    if steps.len() > 0 {
        lemma_committed_le_in_flight(steps.drop_last());
    }
}

/// Helper: when all steps have `committed == 0`, `spec_committed_sum == 0`.
pub proof fn lemma_committed_sum_zero(steps: Seq<ActiveStep>)
    requires
        forall|i: int| 0 <= i < steps.len() ==> steps[i].committed == 0,
    ensures
        spec_committed_sum(steps) == 0,
    decreases steps.len(),
{
    if steps.len() > 0 {
        lemma_committed_sum_zero(steps.drop_last());
    }
}

/// Durable daemon-owned record of one request plus its volatile engine mount state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRecord {
    pub state: RecordState,
    /// Immutable prompt token sequence.
    pub prompt: Vec<Token>,
    /// Immutable RNG seed for sampling.
    pub seed: u64,
    /// Immutable stop facts the protocol package stated.
    pub stop: Stop,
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
    /// Volatile: FIFO queue of in-flight steps on the current engine.
    pub steps: Vec<ActiveStep>,
}

impl RequestRecord {
    /// Spec total token count (`prompt.len() + generated.len()`).
    pub open spec fn total_len_spec(&self) -> nat {
        self.prompt@.len() + self.generated@.len()
    }

    /// Spec sum of `bound` across all in-flight steps.
    pub open spec fn in_flight_spec(&self) -> nat {
        spec_in_flight_sum(self.steps@)
    }

    /// Spec sum of `committed` across all in-flight steps.
    pub open spec fn committed_in_flight_spec(&self) -> nat {
        spec_committed_sum(self.steps@)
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

    /// Number of positions durably reflected in this request's record (`rec_pos`).
    pub fn computed(&self) -> (res: usize)
        ensures
            res == self.rec_pos,
    {
        self.rec_pos
    }

    /// Total reserved position upper bound across all currently in-flight steps, saturating at `usize::MAX`.
    pub fn in_flight(&self) -> (res: usize)
        ensures
            self.in_flight_spec() <= usize::MAX as nat ==> res as nat == self.in_flight_spec(),
            self.in_flight_spec() > usize::MAX as nat ==> res == usize::MAX,
    {
        let n = self.steps.len();
        let mut acc: usize = 0;
        let mut overflow = false;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == self.steps@.len(),
                !overflow ==> acc as nat == spec_in_flight_sum(self.steps@.subrange(0, i as int)),
                overflow ==> spec_in_flight_sum(self.steps@.subrange(0, i as int)) > usize::MAX as nat
                    && acc == usize::MAX,
            decreases n - i,
        {
            let b = self.steps[i].bound;
            proof {
                let next_sub = self.steps@.subrange(0, (i as int) + 1);
                assert(next_sub.drop_last() =~= self.steps@.subrange(0, i as int));
                assert(next_sub.last() == self.steps@[i as int]);
            }
            if !overflow && b <= usize::MAX - acc {
                acc = acc + b;
            } else {
                overflow = true;
                acc = usize::MAX;
            }
            i += 1;
        }
        proof {
            assert(self.steps@.subrange(0, n as int) =~= self.steps@);
        }
        acc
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

    #[verifier::rlimit(25)]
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

    /// Removing the entry at sorted position `pos` keeps the keys strictly increasing.
    proof fn lemma_remove_at_wf(pre: &RecordMap, post: &RecordMap, pos: int)
        requires
            pre.wf(),
            0 <= pos < pre.entries@.len(),
            post.entries@ =~= pre.entries@.remove(pos),
        ensures
            post.wf(),
    {
        assert forall|a: int, b: int| 0 <= a < b < post.entries@.len() implies
            (#[trigger] post.entries@[a]).0 < (#[trigger] post.entries@[b]).0
        by {
            // Entry `k` of `post` is entry `k` of `pre` below `pos` and entry `k + 1` from `pos` on.
            let oa = if a < pos { a } else { a + 1 };
            let ob = if b < pos { b } else { b + 1 };
            assert(post.entries@[a] == pre.entries@[oa]);
            assert(post.entries@[b] == pre.entries@[ob]);
        };
    }

    /// Removing the entry at sorted position `pos` removes exactly its key from the map view.
    ///
    /// Both maps' key order and map view are hidden: the proof uses the per-index facts of
    /// [`Self::lemma_map_view_spec`] and the order of the two indices it compares. Unfolded, the
    /// quadratic order quantifier and the `choose` of each map view instantiate against every
    /// entry term of the query, a search whose cost depends on the queries the solver ran before
    /// it in the module.
    proof fn lemma_remove_at_map(pre: &RecordMap, post: &RecordMap, pos: int)
        requires
            pre.wf(),
            post.wf(),
            0 <= pos < pre.entries@.len(),
            post.entries@ =~= pre.entries@.remove(pos),
        ensures
            post.map_view() =~= pre.map_view().remove(pre.entries@[pos].0),
    {
        hide(RecordMap::wf);
        hide(RecordMap::map_view);
        pre.lemma_map_view_spec();
        post.lemma_map_view_spec();
        let req = pre.entries@[pos].0;
        let old_m = pre.map_view();
        let new_m = post.map_view();
        let target = old_m.remove(req);
        assert forall|id: RequestId| new_m.dom().contains(id) implies target.dom().contains(id)
            && new_m[id] == target[id]
        by {
            let k = choose|k: int| 0 <= k < post.entries@.len() && post.entries@[k].0 == id;
            // Entry `k` of `post` is entry `k` of `pre` below `pos` and entry `k + 1` from it on.
            let ok = if k < pos { k } else { k + 1 };
            assert(post.entries@[k] == pre.entries@[ok]);
            assert(pre.entries@[ok].0 != req) by {
                reveal(RecordMap::wf);
                if ok < pos {
                    assert(pre.entries@[ok].0 < pre.entries@[pos].0);
                } else {
                    assert(pre.entries@[pos].0 < pre.entries@[ok].0);
                }
            };
        };
        assert forall|id: RequestId| target.dom().contains(id) implies new_m.dom().contains(id) by {
            let ok = choose|ok: int| 0 <= ok < pre.entries@.len() && pre.entries@[ok].0 == id;
            let k = if ok < pos { ok } else { ok - 1 };
            assert(post.entries@[k] == pre.entries@[ok]);
        };
        assert(new_m =~= target);
    }

    /// Removes the record at sorted position `pos`.
    fn remove_at(&mut self, pos: usize)
        requires
            old(self).wf(),
            pos < old(self).entries@.len(),
        ensures
            final(self).wf(),
            final(self).entries_spec() =~= old(self).entries_spec().remove(pos as int),
            final(self).map_view() =~= old(self).map_view().remove(old(self).entries@[pos as int].0),
    {
        let _ = self.entries.remove(pos);
        proof {
            Self::lemma_remove_at_wf(old(self), self, pos as int);
            Self::lemma_remove_at_map(old(self), self, pos as int);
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
    /// Admit a new request with immutable `prompt` (non-empty), `seed` and stop facts.
    Admit {
        request: RequestId,
        prompt: Vec<Token>,
        seed: u64,
        stop: Stop,
    },
    /// Mount running request `request` onto the live engine from its durable record.
    Mount { request: RequestId },
    /// The context layer found the record's first `prefix` positions cached: they are committed
    /// with no step (`rec_pos < prefix < total_len`, nothing in flight).
    Mapped { request: RequestId, prefix: usize },
    /// Scheduler launches an in-flight step reserving at most `bound` positions for `request`.
    Launch { request: RequestId, bound: usize },
    /// Tensor-parallel rank `rank` finishes its work on `request`'s earliest unfinished step.
    RankFinish { request: RequestId, rank: RankId },
    /// Engine commits `committed` (`1..=bound`) positions for `request`'s earliest uncommitted step
    /// to its context and daemon durable blocks.
    ContextCommit { request: RequestId, committed: usize },
    /// Daemon consumes the head committed step, advancing `rec_pos` by `s.committed` and appending
    /// `tokens` (empty when `new_rec_pos < total_len`, or `new_rec_pos - total_len + 1` tokens
    /// when `new_rec_pos >= total_len`) plus any named model outputs produced by this step.
    RecordCommitTokens {
        request: RequestId,
        tokens: Vec<Token>,
        named_outputs: BTreeMap<String, Vec<u8>>,
    },
    /// Daemon records completion of `request`'s final committed step.
    RecordFinish {
        request: RequestId,
        named_outputs: BTreeMap<String, Vec<u8>>,
    },
    /// Terminate a running request (clearing any in-flight steps and volatile mount state).
    Discard { request: RequestId },
    /// Preempt mounted running request `request`, which has no step in flight: the engine gave
    /// up the positions its contexts held, so the record reaches none (`rec_pos` and
    /// `durable_pos` return to `0`) and it is unmounted until it is mounted again.
    Preempt { request: RequestId },
    /// The group computing mounted running request `request` lost its steps in flight (a rank
    /// was lost or a function trapped) while the engine lives on: they are dropped and the
    /// record is unmounted, keeping its tokens and the positions it committed (`rec_pos`), at
    /// which it is mounted again.
    Lose { request: RequestId },
    /// An ended request's record leaves the machine, so its id may be admitted again.
    Forget { request: RequestId },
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
    /// A cached prefix of the record was committed: the record reached `pos`.
    Mapped {
        request: RequestId,
        pos: usize,
    },
    Launched {
        request: RequestId,
        engine_gen: u64,
        bound: usize,
    },
    ContextCommitted {
        request: RequestId,
        pos: usize,
    },
    PosCommitted {
        request: RequestId,
        pos: usize,
    },
    TokensCommitted {
        request: RequestId,
        tokens: Vec<Token>,
        pos: usize,
        after_loss: bool,
    },
    Finished {
        request: RequestId,
        pos: usize,
        after_loss: bool,
    },
    Discarded {
        request: RequestId,
        pos: usize,
    },
    /// The record was preempted at `pos`: it reaches no position until it is mounted again.
    Preempted {
        request: RequestId,
        pos: usize,
    },
    /// The record's steps in flight were lost: it still reaches `pos`, at which it is mounted
    /// again.
    Lost {
        request: RequestId,
        pos: usize,
    },
    /// The last committed token met a stop fact: the record ended at `pos`.
    Stopped {
        request: RequestId,
        pos: usize,
        after_loss: bool,
    },
    /// An ended record left the machine.
    Forgotten {
        request: RequestId,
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
    max_in_flight: usize,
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

    /// Spec view of maximum concurrent in-flight steps per request.
    pub closed spec fn max_in_flight_spec(&self) -> nat {
        self.max_in_flight as nat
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

    /// Spec view of the queued outputs, oldest first.
    pub closed spec fn outputs_spec(&self) -> Seq<Output> {
        self.outputs.view()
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
            &&& forall|k: int| 0 <= k < rec.steps@.len() ==> rec.steps@[k].ranks_done.wf()
        }
    }
}

// ===========================================================================
// 1-to-1 TLA+ specification of multi-in-flight `Requests` and Q1–Q4 proofs
// ===========================================================================

/// Compares two `ActiveStep` values on all modeled fields.
pub open spec fn step_tla_eq(a: ActiveStep, b: ActiveStep) -> bool {
    &&& a.engine_gen == b.engine_gen
    &&& a.bound == b.bound
    &&& a.ranks_done.set_view() =~= b.ranks_done.set_view()
    &&& a.context_committed == b.context_committed
    &&& a.committed == b.committed
}

/// Compares all TLA+-modeled fields of two `RequestRecord` values (ignoring `named_outputs`).
pub open spec fn rec_tla_eq(a: RequestRecord, b: RequestRecord) -> bool {
    &&& a.state == b.state
    &&& a.prompt@ == b.prompt@
    &&& a.seed == b.seed
    &&& a.stop == b.stop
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
    &&& a.steps@.len() == b.steps@.len()
    &&& (forall|i: int| 0 <= i < a.steps@.len() ==> step_tla_eq(a.steps@[i], b.steps@[i]))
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
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// `Requests` initial state predicate.
pub open spec fn spec_init(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& s.max_in_flight_spec() >= 1
    &&& s.engine_alive_spec()
    &&& s.engine_gen_spec() == 0
    &&& s.loss_count_spec() == 0
    &&& s.records_spec() =~= Map::empty()
}

/// `Admit(q, pSeq, s)`.
pub open spec fn spec_admit(
    pre: Requests,
    post: Requests,
    q: RequestId,
    p_seq: Seq<Token>,
    seed: u64,
    stop: Stop,
) -> bool {
    &&& !pre.records_spec().dom().contains(q)
    &&& p_seq.len() >= 1
    &&& p_seq.len() <= usize::MAX as nat
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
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
        &&& r.stop == stop
        &&& r.generated@.len() == 0
        &&& r.rec_pos == 0
        &&& r.durable_pos == 0
        &&& r.origins@.len() == 0
        &&& !r.mounted
        &&& r.ctx_committed == 0
        &&& r.steps@.len() == 0
    }
}

/// `Mount(q)`.
pub open spec fn spec_mount(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& !old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted
        &&& new_r.ctx_committed == old_r.rec_pos
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Launch(q, bound)`: enqueues a new in-flight step with upper bound `bound` (`>= 1`).
pub open spec fn spec_launch(pre: Requests, post: Requests, q: RequestId, bound: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& bound >= 1
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() < pre.max_in_flight_spec()
        &&& old_r.rec_pos as nat + spec_in_flight_sum(old_r.steps@) + bound as nat <= usize::MAX as nat
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.ctx_committed == old_r.ctx_committed
        &&& new_r.steps@.len() == old_r.steps@.len() + 1
        &&& (forall|i: int| 0 <= i < old_r.steps@.len() ==> new_r.steps@[i] == old_r.steps@[i])
        &&& {
            let s = new_r.steps@[old_r.steps@.len() as int];
            &&& s.engine_gen == pre.engine_gen_spec()
            &&& s.bound == bound
            &&& s.ranks_done.set_view() =~= Set::empty()
            &&& !s.context_committed
            &&& s.committed == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RankFinish(q, r)`: marks rank `r` complete on the earliest uncommitted step `idx` lacking `r`.
pub open spec fn spec_rank_finish(pre: Requests, post: Requests, q: RequestId, r: RankId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.ranks_spec().contains(r)
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.mounted
        &&& exists|idx: int| {
            &&& 0 <= idx < old_r.steps@.len()
            &&& !old_r.steps@[idx].context_committed
            &&& !old_r.steps@[idx].ranks_done.set_view().contains(r)
            &&& forall|j: int| 0 <= j < idx ==>
                (old_r.steps@[j].context_committed || old_r.steps@[j].ranks_done.set_view().contains(r))
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos == old_r.rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@ == old_r.origins@
            &&& new_r.mounted == old_r.mounted
            &&& new_r.ctx_committed == old_r.ctx_committed
            &&& new_r.steps@.len() == old_r.steps@.len()
            &&& (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
                new_r.steps@[j] == old_r.steps@[j])
            &&& {
                let os = old_r.steps@[idx];
                let ns = new_r.steps@[idx];
                &&& ns.engine_gen == os.engine_gen
                &&& ns.bound == os.bound
                &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view().insert(r)
                &&& !ns.context_committed
                &&& ns.committed == 0
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `ContextCommit(q, committed)`: commits `committed` (`1..=bound`) positions for the earliest
/// uncommitted step of `q` once all ranks finished it.
pub open spec fn spec_context_commit(
    pre: Requests,
    post: Requests,
    q: RequestId,
    committed: usize,
) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& committed >= 1
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& exists|idx: int| {
            &&& 0 <= idx < old_r.steps@.len()
            &&& !old_r.steps@[idx].context_committed
            &&& forall|j: int| 0 <= j < idx ==> old_r.steps@[j].context_committed
            &&& {
                let os = old_r.steps@[idx];
                let new_pos = old_r.ctx_committed as nat + committed as nat;
                let new_durable = if old_r.durable_pos as nat >= new_pos {
                    old_r.durable_pos as nat
                } else {
                    new_pos
                };
                &&& committed <= os.bound
                &&& os.ranks_done.set_view() =~= pre.ranks_spec()
                &&& post.records_spec().dom() =~= pre.records_spec().dom()
                &&& other_records_unchanged(pre, post, q)
                &&& new_r.state == old_r.state
                &&& new_r.prompt@ == old_r.prompt@
                &&& new_r.seed == old_r.seed
                &&& new_r.stop == old_r.stop
                &&& new_r.generated@ == old_r.generated@
                &&& new_r.rec_pos == old_r.rec_pos
                &&& new_r.ctx_committed as nat == new_pos
                &&& new_r.durable_pos as nat == new_durable
                &&& new_r.origins@ == old_r.origins@
                &&& new_r.mounted == old_r.mounted
                &&& new_r.steps@.len() == old_r.steps@.len()
                &&& (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
                    new_r.steps@[j] == old_r.steps@[j])
                &&& {
                    let ns = new_r.steps@[idx];
                    &&& ns.engine_gen == os.engine_gen
                    &&& ns.bound == os.bound
                    &&& ns.ranks_done.set_view() =~= os.ranks_done.set_view()
                    &&& ns.context_committed
                    &&& ns.committed == committed
                }
            }
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RecordCommitTokens(q, toks)`: consumes FIFO head step `steps[0]`, advances `rec_pos` by
/// `steps[0].committed`, and appends 0 tokens (when `new_rec_pos < total_len`) or
/// `new_rec_pos - total_len + 1` tokens with full rank provenance (when `new_rec_pos >= total_len`).
pub open spec fn spec_record_commit_tokens(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& {
            let s0 = old_r.steps@[0];
            let new_rec_pos = old_r.rec_pos as nat + s0.committed as nat;
            let expected_tokens: nat = if new_rec_pos < old_r.total_len_spec() {
                0
            } else {
                (new_rec_pos - old_r.total_len_spec() + 1) as nat
            };
            &&& toks.len() == expected_tokens
            &&& old_r.total_len_spec() + expected_tokens <= usize::MAX as nat
            &&& !spec_tokens_stop(old_r.stop, old_r.generated@, toks)
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == old_r.state
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ =~= old_r.generated@ + toks
            &&& new_r.rec_pos as nat == new_rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@.len() == old_r.origins@.len() + toks.len()
            &&& (forall|i: int| 0 <= i < old_r.origins@.len() ==>
                new_r.origins@[i] == old_r.origins@[i])
            &&& (forall|i: int| old_r.origins@.len() <= i < new_r.origins@.len() ==> {
                let orig = #[trigger] new_r.origins@[i];
                &&& orig.engine_gen == s0.engine_gen
                &&& orig.request == q
                &&& orig.ranks.set_view() =~= s0.ranks_done.set_view()
            })
            &&& new_r.mounted == old_r.mounted
            &&& new_r.ctx_committed == old_r.ctx_committed
            &&& new_r.steps@ =~= old_r.steps@.subrange(1, old_r.steps@.len() as int)
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `RecordFinish(q)`: consumes final committed head step at `total_len` and ends `q`.
pub open spec fn spec_record_finish(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& old_r.generated@.len() >= 1
        &&& {
            let new_rec_pos = old_r.rec_pos as nat + old_r.steps@[0].committed as nat;
            &&& new_rec_pos == old_r.total_len_spec()
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == RecordState::Done
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.generated@ == old_r.generated@
            &&& new_r.rec_pos as nat == new_rec_pos
            &&& new_r.durable_pos == old_r.durable_pos
            &&& new_r.origins@ == old_r.origins@
            &&& !new_r.mounted
            &&& new_r.ctx_committed == 0
            &&& new_r.steps@.len() == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// Whether a token of `toks`, appended to `generated`, meets a stop fact of `stop`.
pub open spec fn spec_tokens_stop(stop: Stop, generated: Seq<Token>, toks: Seq<Token>) -> bool {
    exists|j: int| 0 <= j < toks.len() && #[trigger] spec_appended_stops(stop, generated, toks, j)
}

/// Whether token `j` of `toks`, appended to `generated`, meets a stop fact of `stop`.
pub open spec fn spec_appended_stops(stop: Stop, generated: Seq<Token>, toks: Seq<Token>, j: int) -> bool {
    spec_meets_stop(stop, generated + toks, generated.len() + j)
}

/// `RecordStop(q, toks)`: consumes the context-committed head step as `RecordCommitTokens` does,
/// but a token of `toks` meets a stop fact. The record keeps the tokens up to and including the
/// first such one, with full rank provenance, and ends: it reached the position before that
/// token, and its volatile mount and every step still in flight are dropped.
pub open spec fn spec_record_stop(pre: Requests, post: Requests, q: RequestId, toks: Seq<Token>) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() >= 1
        &&& old_r.steps@[0].context_committed
        &&& {
            let s0 = old_r.steps@[0];
            let new_rec_pos = old_r.rec_pos as nat + s0.committed as nat;
            let expected_tokens: nat = if new_rec_pos < old_r.total_len_spec() {
                0
            } else {
                (new_rec_pos - old_r.total_len_spec() + 1) as nat
            };
            &&& toks.len() == expected_tokens
            &&& old_r.total_len_spec() + expected_tokens <= usize::MAX as nat
            &&& exists|j: int| {
                &&& 0 <= j < toks.len()
                &&& spec_appended_stops(old_r.stop, old_r.generated@, toks, j)
                &&& (forall|k: int| 0 <= k < j ==> !spec_appended_stops(old_r.stop, old_r.generated@, toks, k))
                &&& new_r.generated@ =~= old_r.generated@ + toks.subrange(0, j + 1)
                &&& new_r.rec_pos as int == old_r.total_len_spec() as int + j
                &&& new_r.origins@.len() == old_r.origins@.len() + j + 1
            }
            &&& (forall|i: int| 0 <= i < old_r.origins@.len() ==>
                new_r.origins@[i] == old_r.origins@[i])
            &&& (forall|i: int| old_r.origins@.len() <= i < new_r.origins@.len() ==> {
                let orig = #[trigger] new_r.origins@[i];
                &&& orig.engine_gen == s0.engine_gen
                &&& orig.request == q
                &&& orig.ranks.set_view() =~= s0.ranks_done.set_view()
            })
            &&& post.records_spec().dom() =~= pre.records_spec().dom()
            &&& other_records_unchanged(pre, post, q)
            &&& new_r.state == RecordState::Done
            &&& new_r.prompt@ == old_r.prompt@
            &&& new_r.seed == old_r.seed
            &&& new_r.stop == old_r.stop
            &&& new_r.durable_pos == old_r.durable_pos
            &&& !new_r.mounted
            &&& new_r.ctx_committed == 0
            &&& new_r.steps@.len() == 0
        }
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Mapped(q, prefix)`: the context layer found the record's first `prefix` positions cached; the
/// record reaches them with no step. Nothing is in flight, and a position of the record is left
/// for a step to compute, so the next token is still sampled.
pub open spec fn spec_mapped(pre: Requests, post: Requests, q: RequestId, prefix: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& old_r.rec_pos < prefix
        &&& (prefix as nat) < old_r.total_len_spec()
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == prefix
        &&& new_r.ctx_committed == prefix
        &&& new_r.durable_pos == (if old_r.durable_pos >= prefix { old_r.durable_pos } else { prefix })
        &&& new_r.origins@ == old_r.origins@
        &&& new_r.mounted == old_r.mounted
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Forget(q)`: an ended record leaves the machine, so its id may be admitted again.
pub open spec fn spec_forget(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Done
    &&& post.records_spec() == pre.records_spec().remove(q)
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Discard(q)`: terminates running request `q`, dropping any volatile mount/in-flight steps while
/// preserving its durable prompt, committed generated tokens, provenance, and durable position.
pub open spec fn spec_discard(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == RecordState::Done
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Preempt(q)`: mounted running request `q`, with no step in flight, is unmounted and its
/// record reaches no position: its contexts no longer hold any. Its prompt, seed, stop facts and
/// committed tokens stay.
pub open spec fn spec_preempt(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& old_r.steps@.len() == 0
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == 0
        &&& new_r.durable_pos == 0
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec()
}

/// `Lose(q)`: mounted running request `q` loses its steps in flight with the group computing
/// them: they are dropped and it is unmounted; its record keeps its tokens, the positions it
/// committed and their durable blocks. Counted with the engine's losses (the count saturates at
/// `u64::MAX`, past which `Requests.tla` counts on).
pub open spec fn spec_lose(pre: Requests, post: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& old_r.state == RecordState::Running
        &&& old_r.mounted
        &&& post.records_spec().dom() =~= pre.records_spec().dom()
        &&& other_records_unchanged(pre, post, q)
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.steps@.len() == 0
    }
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.engine_alive_spec() == pre.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.loss_count_spec() == if pre.loss_count_spec() < u64::MAX {
        (pre.loss_count_spec() + 1) as u64
    } else {
        pre.loss_count_spec()
    }
}

/// `LoseEngine`.
pub open spec fn spec_lose_engine(pre: Requests, post: Requests) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.loss_count_spec() < u64::MAX
    &&& !post.engine_alive_spec()
    &&& post.loss_count_spec() == pre.loss_count_spec() + 1
    &&& post.engine_gen_spec() == pre.engine_gen_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.records_spec().dom() =~= pre.records_spec().dom()
    &&& forall|q: RequestId| pre.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& new_r.state == old_r.state
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& new_r.generated@ == old_r.generated@
        &&& new_r.rec_pos == old_r.rec_pos
        &&& new_r.durable_pos == old_r.durable_pos
        &&& new_r.origins@ == old_r.origins@
        &&& !new_r.mounted
        &&& new_r.ctx_committed == 0
        &&& new_r.steps@.len() == 0
    }
}

/// `RestartEngine`.
pub open spec fn spec_restart_engine(pre: Requests, post: Requests) -> bool {
    &&& !pre.engine_alive_spec()
    &&& pre.engine_gen_spec() < u64::MAX
    &&& post.engine_alive_spec()
    &&& post.engine_gen_spec() == pre.engine_gen_spec() + 1
    &&& post.loss_count_spec() == pre.loss_count_spec()
    &&& post.ranks_spec() =~= pre.ranks_spec()
    &&& post.max_in_flight_spec() == pre.max_in_flight_spec()
    &&& post.records_spec() =~= pre.records_spec()
}

/// Disjunction of all thirteen `Requests` design actions.
pub open spec fn spec_next(pre: Requests, post: Requests) -> bool {
    ||| (exists|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop| spec_admit(pre, post, q, p_seq, seed, stop))
    ||| (exists|q: RequestId| spec_mount(pre, post, q))
    ||| (exists|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix))
    ||| (exists|q: RequestId, bound: usize| spec_launch(pre, post, q, bound))
    ||| (exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r))
    ||| (exists|q: RequestId, committed: usize| spec_context_commit(pre, post, q, committed))
    ||| (exists|q: RequestId, toks: Seq<Token>| spec_record_commit_tokens(pre, post, q, toks))
    ||| (exists|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks))
    ||| (exists|q: RequestId| spec_record_finish(pre, post, q))
    ||| (exists|q: RequestId| spec_discard(pre, post, q))
    ||| (exists|q: RequestId| spec_forget(pre, post, q))
    ||| (exists|q: RequestId| spec_preempt(pre, post, q))
    ||| (exists|q: RequestId| spec_lose(pre, post, q))
    ||| spec_lose_engine(pre, post)
    ||| spec_restart_engine(pre, post)
}

/// Q1 (`Q1_TokenFromCompletedStep`): every committed generated token originated from a step
/// launched for that request that completed on every rank.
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

/// Q2 (`Q2_TokensAppendOnly`): while a record exists, its prompt, seed and stop facts stay
/// immutable and its committed generated tokens only grow by appending at the tail (a record
/// leaves only by `Forget`, once it ended: Q5).
pub open spec fn q2_tokens_append_only(pre: Requests, post: Requests) -> bool {
    forall|q: RequestId| pre.records_spec().dom().contains(q) && post.records_spec().dom().contains(q) ==> {
        let old_r = pre.records_spec()[q];
        let new_r = post.records_spec()[q];
        &&& new_r.prompt@ == old_r.prompt@
        &&& new_r.seed == old_r.seed
        &&& new_r.stop == old_r.stop
        &&& old_r.generated@.len() <= new_r.generated@.len()
        &&& forall|i: int| 0 <= i < old_r.generated@.len() ==>
            new_r.generated@[i] == old_r.generated@[i]
    }
}

/// Q3 (`Q3_PositionCommitted`): the record's position is committed in its durable blocks and
/// active engine context.
pub open spec fn q3_position_committed(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.rec_pos <= rec.durable_pos
        &&& (rec.rec_pos as nat) <= rec.total_len_spec()
        &&& (rec.mounted ==> {
            &&& rec.rec_pos <= rec.ctx_committed
            &&& rec.ctx_committed <= rec.durable_pos
            &&& ((rec.steps@.len() == 0 || !rec.steps@[0].context_committed) ==>
                rec.rec_pos == rec.ctx_committed)
        })
    }
}

/// Q4 (`Q4_ResumableAfterLoss`): every running request holds a complete continuation record and
/// drops all volatile engine mount/step state while the engine is lost.
pub open spec fn q4_resumable_after_loss(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.prompt@.len() >= 1
        &&& (rec.state == RecordState::Running ==> {
            &&& (rec.rec_pos as nat) <= rec.total_len_spec()
            &&& rec.rec_pos <= rec.durable_pos
        })
        &&& (!s.engine_alive_spec() ==> (!rec.mounted && rec.steps@.len() == 0 && rec.ctx_committed == 0))
    }
}

/// Inductive step queue invariant (`StepInv`) + overflow bounds.
pub open spec fn spec_step_inv(s: Requests) -> bool {
    forall|q: RequestId| s.records_spec().dom().contains(q) ==> {
        let rec = s.records_spec()[q];
        &&& rec.total_len_spec() <= usize::MAX as nat
        &&& (rec.mounted ==> s.engine_alive_spec() && rec.state == RecordState::Running)
        &&& (!rec.mounted ==> rec.steps@.len() == 0)
        &&& rec.steps@.len() <= s.max_in_flight_spec()
        &&& rec.rec_pos as nat + spec_in_flight_sum(rec.steps@) <= usize::MAX as nat
        &&& (rec.mounted ==>
            rec.ctx_committed as nat == rec.rec_pos as nat + spec_committed_sum(rec.steps@))
        &&& forall|i: int, j: int|
            0 <= i < j < rec.steps@.len() && rec.steps@[j].context_committed ==>
                rec.steps@[i].context_committed
        &&& forall|i: int| 0 <= i < rec.steps@.len() ==> {
            let st = #[trigger] rec.steps@[i];
            &&& s.engine_alive_spec()
            &&& rec.state == RecordState::Running
            &&& rec.mounted
            &&& st.engine_gen == s.engine_gen_spec()
            &&& st.bound >= 1
            &&& st.ranks_done.set_view().subset_of(s.ranks_spec())
            &&& if st.context_committed {
                &&& st.ranks_done.set_view() =~= s.ranks_spec()
                &&& 1 <= st.committed <= st.bound
            } else {
                &&& st.committed == 0
            }
        }
    }
}

/// Q5 (`Q5_RunningMeetsNoStop`): a running record holds no committed token that meets a stop
/// fact; the token that meets one ended it.
pub open spec fn q5_running_meets_no_stop(s: Requests) -> bool {
    forall|q: RequestId| #[trigger] s.records_spec().dom().contains(q)
        && s.records_spec()[q].state == RecordState::Running ==>
        forall|i: int| 0 <= i < s.records_spec()[q].generated@.len() ==>
            !spec_meets_stop(s.records_spec()[q].stop, s.records_spec()[q].generated@, i)
}

/// Q5 (`Q5_EndsOnce`, action property): an ended record never runs again, and only an ended
/// record leaves the machine.
pub open spec fn q5_ends_once(pre: Requests, post: Requests) -> bool {
    forall|q: RequestId| #[trigger] pre.records_spec().dom().contains(q) ==> {
        &&& (pre.records_spec()[q].state == RecordState::Done && post.records_spec().dom().contains(q))
            ==> post.records_spec()[q].state == RecordState::Done
        &&& !post.records_spec().dom().contains(q) ==> pre.records_spec()[q].state == RecordState::Done
    }
}

/// Full inductive invariant (`IndInv`).
pub open spec fn spec_inv(s: Requests) -> bool {
    &&& !s.ranks_spec().is_empty()
    &&& s.max_in_flight_spec() >= 1
    &&& q1_token_from_completed_step(s)
    &&& q3_position_committed(s)
    &&& q4_resumable_after_loss(s)
    &&& q5_running_meets_no_stop(s)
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

proof fn lemma_tla_eq_preserves_sums(a: RequestRecord, b: RequestRecord)
    requires
        rec_tla_eq(a, b),
    ensures
        spec_in_flight_sum(a.steps@) == spec_in_flight_sum(b.steps@),
        spec_committed_sum(a.steps@) == spec_committed_sum(b.steps@),
{
    lemma_steps_tla_eq_sums(a.steps@, b.steps@);
}

proof fn lemma_steps_tla_eq_sums(a: Seq<ActiveStep>, b: Seq<ActiveStep>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> step_tla_eq(a[i], b[i]),
    ensures
        spec_in_flight_sum(a) == spec_in_flight_sum(b),
        spec_committed_sum(a) == spec_committed_sum(b),
    decreases a.len(),
{
    if a.len() > 0 {
        lemma_steps_tla_eq_sums(a.drop_last(), b.drop_last());
    }
}

proof fn lemma_other_records_preserve_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        post.ranks_spec() =~= pre.ranks_spec(),
        post.max_in_flight_spec() == pre.max_in_flight_spec(),
        post.engine_alive_spec() == pre.engine_alive_spec(),
        post.engine_gen_spec() == pre.engine_gen_spec(),
        other_records_unchanged(pre, post, q),
    ensures
        forall|r: RequestId| r != q && post.records_spec().dom().contains(r) ==> {
            let old_r = pre.records_spec()[r];
            let new_r = post.records_spec()[r];
            &&& spec_in_flight_sum(new_r.steps@) == spec_in_flight_sum(old_r.steps@)
            &&& spec_committed_sum(new_r.steps@) == spec_committed_sum(old_r.steps@)
        },
{
    assert forall|r: RequestId| r != q && post.records_spec().dom().contains(r) implies {
        let old_r = pre.records_spec()[r];
        let new_r = post.records_spec()[r];
        &&& spec_in_flight_sum(new_r.steps@) == spec_in_flight_sum(old_r.steps@)
        &&& spec_committed_sum(new_r.steps@) == spec_committed_sum(old_r.steps@)
    } by {
        lemma_tla_eq_preserves_sums(post.records_spec()[r], pre.records_spec()[r]);
    };
}

proof fn lemma_admit_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    p_seq: Seq<Token>,
    seed: u64,
    stop: Stop,
)
    requires
        spec_inv(pre),
        spec_admit(pre, post, q, p_seq, seed, stop),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

proof fn lemma_mount_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_mount(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

proof fn lemma_launch_preserves_inv(pre: Requests, post: Requests, q: RequestId, bound: usize)
    requires
        spec_inv(pre),
        spec_launch(pre, post, q, bound),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s = new_r.steps@[old_r.steps@.len() as int];
    assert(new_r.steps@ =~= old_r.steps@.push(s));
    lemma_in_flight_sum_push(old_r.steps@, s);
    lemma_committed_sum_push(old_r.steps@, s);
}

proof fn lemma_rank_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId, r: RankId)
    requires
        spec_inv(pre),
        spec_rank_finish(pre, post, q, r),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let idx = choose|idx: int|
        0 <= idx < old_r.steps@.len()
        && !old_r.steps@[idx].context_committed
        && !old_r.steps@[idx].ranks_done.set_view().contains(r)
        && (forall|j: int| 0 <= j < idx ==>
            (old_r.steps@[j].context_committed || old_r.steps@[j].ranks_done.set_view().contains(r)))
        && (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
            new_r.steps@[j] == old_r.steps@[j])
        && new_r.steps@[idx].engine_gen == old_r.steps@[idx].engine_gen
        && new_r.steps@[idx].bound == old_r.steps@[idx].bound
        && new_r.steps@[idx].ranks_done.set_view() =~= old_r.steps@[idx].ranks_done.set_view().insert(r)
        && !new_r.steps@[idx].context_committed
        && new_r.steps@[idx].committed == 0;
    assert(new_r.steps@ =~= old_r.steps@.update(idx, new_r.steps@[idx]));
    lemma_in_flight_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    lemma_committed_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
}

proof fn lemma_context_commit_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    committed: usize,
)
    requires
        spec_inv(pre),
        spec_context_commit(pre, post, q, committed),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let idx = choose|idx: int|
        0 <= idx < old_r.steps@.len()
        && !old_r.steps@[idx].context_committed
        && (forall|j: int| 0 <= j < idx ==> old_r.steps@[j].context_committed)
        && committed <= old_r.steps@[idx].bound
        && old_r.steps@[idx].ranks_done.set_view() =~= pre.ranks_spec()
        && new_r.steps@.len() == old_r.steps@.len()
        && (forall|j: int| 0 <= j < old_r.steps@.len() && j != idx ==>
            new_r.steps@[j] == old_r.steps@[j])
        && new_r.steps@[idx].engine_gen == old_r.steps@[idx].engine_gen
        && new_r.steps@[idx].bound == old_r.steps@[idx].bound
        && new_r.steps@[idx].ranks_done.set_view() =~= old_r.steps@[idx].ranks_done.set_view()
        && new_r.steps@[idx].context_committed
        && new_r.steps@[idx].committed == committed;
    assert(new_r.steps@ =~= old_r.steps@.update(idx, new_r.steps@[idx]));
    lemma_in_flight_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    lemma_committed_sum_update(old_r.steps@, idx, new_r.steps@[idx]);
    assert(new_r.steps@[0].context_committed) by {
        if idx == 0 {
            assert(new_r.steps@[0].context_committed);
        } else {
            assert(old_r.steps@[0].context_committed);
        }
    };
}

proof fn lemma_record_commit_tokens_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_record_commit_tokens(pre, post, q, toks),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s0 = old_r.steps@[0];
    lemma_in_flight_sum_tail(old_r.steps@);
    lemma_committed_sum_tail(old_r.steps@);
    assert(new_r.steps@ =~= old_r.steps@.subrange(1, old_r.steps@.len() as int));
    assert(new_r.ctx_committed as nat == new_r.rec_pos as nat + spec_committed_sum(new_r.steps@));
    assert(new_r.rec_pos as nat + spec_in_flight_sum(new_r.steps@) <= usize::MAX as nat);
    if new_r.steps@.len() == 0 || !new_r.steps@[0].context_committed {
        assert forall|i: int| 0 <= i < new_r.steps@.len() implies new_r.steps@[i].committed == 0 by {
            if new_r.steps@[i].context_committed {
                assert(0 < i);
                assert(new_r.steps@[0].context_committed);
            }
        };
        lemma_committed_sum_zero(new_r.steps@);
        assert(new_r.rec_pos == new_r.ctx_committed);
    }
    assert forall|i: int| 0 <= i < new_r.origins@.len() implies (
        new_r.origins@[i].request == q
        && new_r.origins@[i].ranks.set_view() =~= post.ranks_spec()
    ) by {
        if i < old_r.origins@.len() {
            assert(new_r.origins@[i] == old_r.origins@[i]);
        } else {
            assert(s0.ranks_done.set_view() =~= pre.ranks_spec());
        }
    };
    assert forall|i: int| 0 <= i < old_r.generated@.len() implies
        new_r.generated@[i] == old_r.generated@[i]
    by {};
    // No appended token meets a stop fact, and the earlier ones met none before (Q5).
    assert forall|i: int| 0 <= i < new_r.generated@.len() implies
        !spec_meets_stop(new_r.stop, new_r.generated@, i)
    by {
        assert(new_r.generated@ =~= old_r.generated@ + toks);
        if i < old_r.generated@.len() {
            assert(new_r.generated@[i] == old_r.generated@[i]);
            assert(!spec_meets_stop(old_r.stop, old_r.generated@, i));
        } else {
            let j = i - old_r.generated@.len();
            assert(!spec_appended_stops(old_r.stop, old_r.generated@, toks, j));
        }
    };
}

proof fn lemma_record_stop_preserves_inv(
    pre: Requests,
    post: Requests,
    q: RequestId,
    toks: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_record_stop(pre, post, q, toks),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    let new_r = post.records_spec()[q];
    let s0 = old_r.steps@[0];
    let j = choose|j: int| {
        &&& 0 <= j < toks.len()
        &&& spec_appended_stops(old_r.stop, old_r.generated@, toks, j)
        &&& (forall|k: int| 0 <= k < j ==> !spec_appended_stops(old_r.stop, old_r.generated@, toks, k))
        &&& new_r.generated@ =~= old_r.generated@ + toks.subrange(0, j + 1)
        &&& new_r.rec_pos as int == old_r.total_len_spec() as int + j
        &&& new_r.origins@.len() == old_r.origins@.len() + j + 1
    };
    // The head step committed every position up to the stopping token's: the record's position
    // lies in its durable blocks.
    lemma_committed_sum_tail(old_r.steps@);
    assert(old_r.ctx_committed as nat >= old_r.rec_pos as nat + s0.committed as nat);
    assert(new_r.rec_pos <= new_r.durable_pos);
    assert(new_r.generated@.len() == old_r.generated@.len() + j + 1);
    assert forall|i: int| 0 <= i < new_r.origins@.len() implies (
        new_r.origins@[i].request == q
        && new_r.origins@[i].ranks.set_view() =~= post.ranks_spec()
    ) by {
        if i < old_r.origins@.len() {
            assert(new_r.origins@[i] == old_r.origins@[i]);
        } else {
            assert(s0.ranks_done.set_view() =~= pre.ranks_spec());
        }
    };
    assert forall|i: int| 0 <= i < old_r.generated@.len() implies
        new_r.generated@[i] == old_r.generated@[i]
    by {};
}

proof fn lemma_mapped_preserves_inv(pre: Requests, post: Requests, q: RequestId, prefix: usize)
    requires
        spec_inv(pre),
        spec_mapped(pre, post, q, prefix),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let new_r = post.records_spec()[q];
    assert(new_r.steps@ =~= Seq::<ActiveStep>::empty());
}

proof fn lemma_forget_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_forget(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

proof fn lemma_record_finish_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_record_finish(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
    let old_r = pre.records_spec()[q];
    lemma_committed_sum_tail(old_r.steps@);
}

proof fn lemma_discard_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_discard(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

proof fn lemma_preempt_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

proof fn lemma_lose_preserves_inv(pre: Requests, post: Requests, q: RequestId)
    requires
        spec_inv(pre),
        spec_lose(pre, post, q),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    lemma_other_records_preserve_inv(pre, post, q);
}

proof fn lemma_lose_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_lose_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

proof fn lemma_restart_engine_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_restart_engine(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
}

/// Inductive step + Q2 and Q5 action properties for `spec_next`.
pub proof fn lemma_requests_next_preserves_inv(pre: Requests, post: Requests)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
        q2_tokens_append_only(pre, post),
        q5_ends_once(pre, post),
{
    if exists|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop| spec_admit(pre, post, q, p_seq, seed, stop) {
        let (q, p_seq, seed, stop) = choose|q: RequestId, p_seq: Seq<Token>, seed: u64, stop: Stop|
            spec_admit(pre, post, q, p_seq, seed, stop);
        lemma_admit_preserves_inv(pre, post, q, p_seq, seed, stop);
    } else if exists|q: RequestId| spec_mount(pre, post, q) {
        let q = choose|q: RequestId| spec_mount(pre, post, q);
        lemma_mount_preserves_inv(pre, post, q);
    } else if exists|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix) {
        let (q, prefix) = choose|q: RequestId, prefix: usize| spec_mapped(pre, post, q, prefix);
        lemma_mapped_preserves_inv(pre, post, q, prefix);
    } else if exists|q: RequestId, bound: usize| spec_launch(pre, post, q, bound) {
        let (q, bound) = choose|q: RequestId, bound: usize| spec_launch(pre, post, q, bound);
        lemma_launch_preserves_inv(pre, post, q, bound);
    } else if exists|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r) {
        let (q, r) = choose|q: RequestId, r: RankId| spec_rank_finish(pre, post, q, r);
        lemma_rank_finish_preserves_inv(pre, post, q, r);
    } else if exists|q: RequestId, committed: usize| spec_context_commit(pre, post, q, committed) {
        let (q, committed) = choose|q: RequestId, committed: usize|
            spec_context_commit(pre, post, q, committed);
        lemma_context_commit_preserves_inv(pre, post, q, committed);
    } else if exists|q: RequestId, toks: Seq<Token>| spec_record_commit_tokens(pre, post, q, toks) {
        let (q, toks) = choose|q: RequestId, toks: Seq<Token>|
            spec_record_commit_tokens(pre, post, q, toks);
        lemma_record_commit_tokens_preserves_inv(pre, post, q, toks);
    } else if exists|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks) {
        let (q, toks) = choose|q: RequestId, toks: Seq<Token>| spec_record_stop(pre, post, q, toks);
        lemma_record_stop_preserves_inv(pre, post, q, toks);
    } else if exists|q: RequestId| spec_record_finish(pre, post, q) {
        let q = choose|q: RequestId| spec_record_finish(pre, post, q);
        lemma_record_finish_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_discard(pre, post, q) {
        let q = choose|q: RequestId| spec_discard(pre, post, q);
        lemma_discard_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_forget(pre, post, q) {
        let q = choose|q: RequestId| spec_forget(pre, post, q);
        lemma_forget_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_preempt(pre, post, q) {
        let q = choose|q: RequestId| spec_preempt(pre, post, q);
        lemma_preempt_preserves_inv(pre, post, q);
    } else if exists|q: RequestId| spec_lose(pre, post, q) {
        let q = choose|q: RequestId| spec_lose(pre, post, q);
        lemma_lose_preserves_inv(pre, post, q);
    } else if spec_lose_engine(pre, post) {
        lemma_lose_engine_preserves_inv(pre, post);
    } else {
        assert(spec_restart_engine(pre, post));
        lemma_restart_engine_preserves_inv(pre, post);
    }
}

// ===========================================================================
// What `take` does with each input: its action when the guard holds, with the outputs it gives,
// and otherwise a refusal that changes nothing but the `Rejected` output.
// ===========================================================================

/// Whether `o` is a refusal.
pub open spec fn spec_is_rejected(o: Output) -> bool {
    match o {
        Output::Rejected { .. } => true,
        _ => false,
    }
}

/// The input was refused: the state stutters and one `Rejected` is queued.
pub open spec fn spec_refused(pre: Requests, post: Requests) -> bool {
    &&& spec_stutter(pre, post)
    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
    &&& post.outputs_spec().drop_last() == pre.outputs_spec()
    &&& spec_is_rejected(post.outputs_spec().last())
}

/// Exactly `o` is queued.
pub open spec fn spec_emits(pre: Requests, post: Requests, o: Output) -> bool {
    post.outputs_spec() == pre.outputs_spec().push(o)
}

/// Whether `o` reports `toks` committed for `request`, the record reaching `pos`.
pub open spec fn spec_is_tokens_committed(
    o: Output,
    request: RequestId,
    toks: Seq<Token>,
    pos: usize,
    after_loss: bool,
) -> bool {
    match o {
        Output::TokensCommitted { request: r, tokens: t, pos: p, after_loss: a } =>
            r == request && t@ == toks && p == pos && a == after_loss,
        _ => false,
    }
}

/// `Lose(q)` is enabled.
pub open spec fn spec_lose_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
}

/// `Preempt(q)` is enabled.
pub open spec fn spec_preempt_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
}

pub open spec fn spec_mount_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& !pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
}

/// `Mapped(q, prefix)` is enabled.
pub open spec fn spec_mapped_guard(pre: Requests, q: RequestId, prefix: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() == 0
    &&& pre.records_spec()[q].rec_pos < prefix
    &&& (prefix as nat) < pre.records_spec()[q].total_len_spec()
}

/// `Launch(q, bound)` is enabled.
pub open spec fn spec_launch_guard(pre: Requests, q: RequestId, bound: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() < pre.max_in_flight_spec()
    &&& bound >= 1
    &&& pre.records_spec()[q].rec_pos as nat + spec_in_flight_sum(pre.records_spec()[q].steps@) + bound as nat
        <= usize::MAX as nat
}

/// `RankFinish(q, r)` is enabled: a step of `q` not yet committed awaits rank `r`.
pub open spec fn spec_rank_finish_guard(pre: Requests, q: RequestId, r: RankId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.ranks_spec().contains(r)
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].mounted
    &&& exists|idx: int| 0 <= idx < pre.records_spec()[q].steps@.len()
        && !pre.records_spec()[q].steps@[idx].context_committed
        && !pre.records_spec()[q].steps@[idx].ranks_done.set_view().contains(r)
}

/// `ContextCommit(q, committed)` is enabled: every rank ended `q`'s oldest uncommitted step, whose
/// bound covers `committed`.
pub open spec fn spec_context_commit_guard(pre: Requests, q: RequestId, committed: usize) -> bool {
    &&& pre.engine_alive_spec()
    &&& committed >= 1
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& exists|idx: int| {
        &&& 0 <= idx < pre.records_spec()[q].steps@.len()
        &&& !pre.records_spec()[q].steps@[idx].context_committed
        &&& (forall|j: int| 0 <= j < idx ==> pre.records_spec()[q].steps@[j].context_committed)
        &&& pre.records_spec()[q].steps@[idx].ranks_done.set_view() =~= pre.ranks_spec()
        &&& committed <= pre.records_spec()[q].steps@[idx].bound
    }
}

/// `RecordCommitTokens(q, toks)` is enabled: `q`'s head step is committed in its context, and
/// `toks` holds exactly the tokens its committed positions sampled.
pub open spec fn spec_record_guard(pre: Requests, q: RequestId, toks: Seq<Token>) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() >= 1
    &&& pre.records_spec()[q].steps@[0].context_committed
    &&& {
        let old_r = pre.records_spec()[q];
        let new_rec_pos = old_r.rec_pos as nat + old_r.steps@[0].committed as nat;
        if new_rec_pos < old_r.total_len_spec() {
            toks.len() == 0
        } else {
            &&& new_rec_pos < usize::MAX as nat
            &&& toks.len() == new_rec_pos - old_r.total_len_spec() + 1
        }
    }
}

/// `RecordFinish(q)` is enabled: `q`'s committed head step reached the record's end.
pub open spec fn spec_record_finish_guard(pre: Requests, q: RequestId) -> bool {
    &&& pre.engine_alive_spec()
    &&& pre.records_spec().dom().contains(q)
    &&& pre.records_spec()[q].state == RecordState::Running
    &&& pre.records_spec()[q].mounted
    &&& pre.records_spec()[q].steps@.len() >= 1
    &&& pre.records_spec()[q].steps@[0].context_committed
    &&& pre.records_spec()[q].generated@.len() >= 1
    &&& pre.records_spec()[q].rec_pos as nat + pre.records_spec()[q].steps@[0].committed as nat
        == pre.records_spec()[q].total_len_spec()
}

/// What `take` does with `input` (`Machine::spec_step`).
pub open spec fn spec_take(pre: Requests, post: Requests, input: Input) -> bool {
    match input {
        Input::Admit { request, prompt, seed, stop } => {
            if !pre.records_spec().dom().contains(request) && prompt@.len() >= 1 {
                &&& spec_admit(pre, post, request, prompt@, seed, stop)
                &&& spec_emits(pre, post, Output::Admitted { request, pending: prompt@.len() as usize })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Mount { request } => {
            if spec_mount_guard(pre, request) {
                &&& spec_mount(pre, post, request)
                &&& spec_emits(pre, post, Output::Mounted {
                    request,
                    resume_pos: pre.records_spec()[request].rec_pos,
                    after_loss: pre.loss_count_spec() > 0,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Mapped { request, prefix } => {
            if spec_mapped_guard(pre, request, prefix) {
                &&& spec_mapped(pre, post, request, prefix)
                &&& spec_emits(pre, post, Output::Mapped { request, pos: prefix })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Launch { request, bound } => {
            if spec_launch_guard(pre, request, bound) {
                &&& spec_launch(pre, post, request, bound)
                &&& spec_emits(pre, post, Output::Launched { request, engine_gen: pre.engine_gen_spec(), bound })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RankFinish { request, rank } => {
            if spec_rank_finish_guard(pre, request, rank) {
                &&& spec_rank_finish(pre, post, request, rank)
                &&& post.outputs_spec() == pre.outputs_spec()
            } else {
                spec_refused(pre, post)
            }
        }
        Input::ContextCommit { request, committed } => {
            if spec_context_commit_guard(pre, request, committed) {
                &&& spec_context_commit(pre, post, request, committed)
                &&& spec_emits(pre, post, Output::ContextCommitted {
                    request,
                    pos: post.records_spec()[request].ctx_committed,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RecordCommitTokens { request, tokens, named_outputs } => {
            if spec_record_guard(pre, request, tokens@) {
                let old_r = pre.records_spec()[request];
                let new_r = post.records_spec()[request];
                let after_loss = pre.loss_count_spec() > 0;
                if tokens@.len() == 0 {
                    &&& spec_record_commit_tokens(pre, post, request, tokens@)
                    &&& spec_emits(pre, post, Output::PosCommitted { request, pos: new_r.rec_pos })
                } else if !spec_tokens_stop(old_r.stop, old_r.generated@, tokens@) {
                    &&& spec_record_commit_tokens(pre, post, request, tokens@)
                    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                    &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                    &&& spec_is_tokens_committed(post.outputs_spec().last(), request, tokens@, new_r.rec_pos, after_loss)
                } else {
                    let n = pre.outputs_spec().len() as int;
                    &&& spec_record_stop(pre, post, request, tokens@)
                    &&& post.outputs_spec().len() == pre.outputs_spec().len() + 2
                    &&& post.outputs_spec().subrange(0, n) == pre.outputs_spec()
                    &&& spec_is_tokens_committed(
                        post.outputs_spec()[n],
                        request,
                        new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int),
                        new_r.rec_pos,
                        after_loss,
                    )
                    &&& post.outputs_spec()[n + 1] == Output::Stopped { request, pos: new_r.rec_pos, after_loss }
                }
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RecordFinish { request, named_outputs } => {
            if spec_record_finish_guard(pre, request) {
                &&& spec_record_finish(pre, post, request)
                &&& spec_emits(pre, post, Output::Finished {
                    request,
                    pos: post.records_spec()[request].rec_pos,
                    after_loss: pre.loss_count_spec() > 0,
                })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Discard { request } => {
            if pre.records_spec().dom().contains(request)
                && pre.records_spec()[request].state == RecordState::Running
            {
                &&& spec_discard(pre, post, request)
                &&& spec_emits(pre, post, Output::Discarded { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Preempt { request } => {
            if spec_preempt_guard(pre, request) {
                &&& spec_preempt(pre, post, request)
                &&& spec_emits(pre, post, Output::Preempted { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Lose { request } => {
            if spec_lose_guard(pre, request) {
                &&& spec_lose(pre, post, request)
                &&& spec_emits(pre, post, Output::Lost { request, pos: pre.records_spec()[request].rec_pos })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::Forget { request } => {
            if pre.records_spec().dom().contains(request)
                && pre.records_spec()[request].state == RecordState::Done
            {
                &&& spec_forget(pre, post, request)
                &&& spec_emits(pre, post, Output::Forgotten { request })
            } else {
                spec_refused(pre, post)
            }
        }
        Input::LoseEngine => {
            if pre.engine_alive_spec() && pre.loss_count_spec() < u64::MAX {
                &&& spec_lose_engine(pre, post)
                &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                &&& post.outputs_spec().last() is EngineLost
            } else {
                spec_refused(pre, post)
            }
        }
        Input::RestartEngine => {
            if !pre.engine_alive_spec() && pre.engine_gen_spec() < u64::MAX {
                &&& spec_restart_engine(pre, post)
                &&& post.outputs_spec().len() == pre.outputs_spec().len() + 1
                &&& post.outputs_spec().drop_last() == pre.outputs_spec()
                &&& match post.outputs_spec().last() {
                    Output::EngineRestarted { engine_gen, .. } => engine_gen == post.engine_gen_spec(),
                    _ => false,
                }
            } else {
                spec_refused(pre, post)
            }
        }
    }
}

impl Requests {
    /// Verified constructor from a non-empty `Vec<RankId>` and positive `max_in_flight`.
    pub fn from_ranks(ranks_vec: Vec<RankId>, max_in_flight: usize) -> (res: Self)
        requires
            ranks_vec@.len() > 0,
            max_in_flight >= 1,
        ensures
            res.inv(),
            spec_init(res),
            res.max_in_flight_spec() == max_in_flight as nat,
            res.ranks_spec() =~= ranks_vec@.to_set(),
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
                ranks.set_view() =~= ranks_vec@.subrange(0, i as int).to_set(),
            decreases n - i,
        {
            let r = ranks_vec[i];
            let ghost before = ranks.set_view();
            let _ = ranks.insert(r);
            proof {
                assert(ranks.set_view().contains(r));
                assert(!ranks.set_view().is_empty());
                let next = ranks_vec@.subrange(0, i as int + 1);
                assert(next =~= ranks_vec@.subrange(0, i as int).push(r));
                assert forall|x: RankId| next.to_set().contains(x) <==> ranks.set_view().contains(x) by {
                    if next.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < next.len() && next[k] == x;
                        if k < i {
                            assert(ranks_vec@.subrange(0, i as int)[k] == x);
                            assert(ranks_vec@.subrange(0, i as int).to_set().contains(x));
                        }
                    }
                    if ranks.set_view().contains(x) && x != r {
                        assert(before.contains(x));
                        let k = choose|k: int| 0 <= k < i && ranks_vec@.subrange(0, i as int)[k] == x;
                        assert(next[k] == x);
                    }
                    if x == r {
                        assert(next[i as int] == r);
                    }
                };
            }
            i += 1;
        }
        proof {
            assert(ranks_vec@.subrange(0, n as int) =~= ranks_vec@);
        }
        let res = Self {
            ranks,
            max_in_flight,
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

    /// The outputs queued and not yet taken.
    pub(crate) fn queued(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.outputs_spec().len(),
    {
        self.outputs.len()
    }

    /// Maximum concurrent in-flight steps per request.
    pub fn max_in_flight(&self) -> (res: usize)
        ensures
            res as nat == self.max_in_flight_spec(),
    {
        self.max_in_flight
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
            final(self).outputs.view() == old(self).outputs.view().push(output),
            final(self).ranks == old(self).ranks,
            final(self).max_in_flight == old(self).max_in_flight,
            final(self).engine_alive == old(self).engine_alive,
            final(self).engine_gen == old(self).engine_gen,
            final(self).loss_count == old(self).loss_count,
            final(self).records == old(self).records,
    {
        self.outputs.push_back(output);
    }

    /// Refuses the input: nothing changes but the `Rejected` output.
    fn reject(&mut self, reason: &'static str)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_refused(*old(self), *final(self)),
            final(self).records == old(self).records,
    {
        self.emit(Output::Rejected { reason });
        proof {
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }

    fn take_admit(&mut self, request: RequestId, prompt: Vec<Token>, seed: u64, stop: Stop)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Admit { request, prompt, seed, stop }),
    {
        let (pos, found) = self.records.find_pos(request);
        if prompt.is_empty() || found {
            self.reject("empty prompt or duplicate request id");
            return;
        }
        let pending = prompt.len();
        let ghost p_seq = prompt@;
        let ghost stop_g = stop;
        let rec = RequestRecord {
            state: RecordState::Running,
            prompt,
            seed,
            stop,
            generated: Vec::new(),
            rec_pos: 0,
            durable_pos: 0,
            origins: Vec::new(),
            named_outputs: NamedOutputs::new(),
            mounted: false,
            ctx_committed: 0,
            steps: Vec::new(),
        };
        self.records.insert_at(pos, request, rec);
        self.emit(Output::Admitted { request, pending });
        proof {
            assert(spec_admit(*old(self), *self, request, p_seq, seed, stop_g));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
                let r = (#[trigger] self.records.entries_spec()[i]).1;
                &&& r.named_outputs.wf()
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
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
            spec_take(*old(self), *final(self), Input::Mount { request }),
    {
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || self.records.entries[pos].1.mounted
            || !self.records.entries[pos].1.steps.is_empty()
        {
            self.reject("request is not mountable");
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

    fn take_mapped(&mut self, request: RequestId, prefix: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Mapped { request, prefix }),
    {
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || !self.records.entries[pos].1.steps.is_empty()
            || prefix <= self.records.entries[pos].1.rec_pos
            || prefix >= total
        {
            self.reject("the prefix maps no position a step would compute");
            return;
        }
        self.records.entries[pos].1.rec_pos = prefix;
        self.records.entries[pos].1.ctx_committed = prefix;
        if prefix > self.records.entries[pos].1.durable_pos {
            self.records.entries[pos].1.durable_pos = prefix;
        }
        self.emit(Output::Mapped { request, pos: prefix });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_mapped(*old(self), *self, request, prefix));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_launch(&mut self, request: RequestId, bound: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Launch { request, bound }),
    {
        if !self.engine_alive {
            self.reject("engine is not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;
        let cur_in_flight = self.records.entries[pos].1.in_flight();
        let steps_len = self.records.entries[pos].1.steps.len();
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || steps_len >= self.max_in_flight
            || bound == 0
            || cur_in_flight > usize::MAX - rec_pos
            || bound > usize::MAX - (rec_pos + cur_in_flight)
        {
            self.reject("invalid launch parameters or request state");
            return;
        }
        let engine_gen = self.engine_gen;
        self.records.entries[pos].1.steps.push(ActiveStep {
            engine_gen,
            bound,
            ranks_done: RankSet::new(),
            context_committed: false,
            committed: 0,
        });
        self.emit(Output::Launched {
            request,
            engine_gen,
            bound,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_launch(*old(self), *self, request, bound));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_rank_finish(&mut self, request: RequestId, rank: RankId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RankFinish { request, rank }),
    {
        if !self.engine_alive || !self.ranks.contains(rank) {
            self.reject("engine not alive or unknown rank");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !self.records.entries[pos].1.mounted {
            self.reject("request not mounted");
            return;
        }
        let n_steps = self.records.entries[pos].1.steps.len();
        let mut target: usize = n_steps;
        let mut i: usize = 0;
        while i < n_steps
            invariant_except_break
                target == n_steps,
            invariant
                self.inv(),
                0 <= i <= n_steps,
                n_steps == self.records.entries@[pos as int].1.steps@.len(),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@[pos as int].0 == request,
                forall|j: int| 0 <= j < i ==> {
                    let s = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                    s.context_committed || s.ranks_done.set_view().contains(rank)
                },
            ensures
                target <= n_steps,
                target < n_steps ==> {
                    let s = self.records.entries@[pos as int].1.steps@[target as int];
                    &&& !s.context_committed
                    &&& !s.ranks_done.set_view().contains(rank)
                    &&& forall|j: int| 0 <= j < target as int ==> {
                        let sj = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                        sj.context_committed || sj.ranks_done.set_view().contains(rank)
                    }
                },
                target == n_steps ==> forall|j: int| 0 <= j < n_steps ==> {
                    let sj = #[trigger] self.records.entries@[pos as int].1.steps@[j];
                    sj.context_committed || sj.ranks_done.set_view().contains(rank)
                },
            decreases n_steps - i,
        {
            let s = &self.records.entries[pos].1.steps[i];
            if !s.context_committed && !s.ranks_done.contains(rank) {
                target = i;
                break;
            }
            i += 1;
        }
        if target == n_steps {
            self.reject("no uncommitted step awaiting this rank");
            return;
        }
        let _ = self.records.entries[pos].1.steps[target].ranks_done.insert(rank);
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(0 <= target as int && (target as int) < old(self).records_spec()[request].steps@.len());
            assert(spec_rank_finish(*old(self), *self, request, rank));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_context_commit(&mut self, request: RequestId, committed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::ContextCommit { request, committed }),
    {
        if !self.engine_alive || committed == 0 {
            self.reject("engine not alive or zero commit");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
        {
            self.reject("request is not running and mounted");
            return;
        }
        let n_steps = self.records.entries[pos].1.steps.len();
        let mut target: usize = n_steps;
        let mut i: usize = 0;
        while i < n_steps
            invariant_except_break
                target == n_steps,
            invariant
                self.inv(),
                0 <= i <= n_steps,
                n_steps == self.records.entries@[pos as int].1.steps@.len(),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@[pos as int].0 == request,
                forall|j: int| 0 <= j < i ==>
                    self.records.entries@[pos as int].1.steps@[j].context_committed,
            ensures
                target <= n_steps,
                target < n_steps ==> {
                    &&& !self.records.entries@[pos as int].1.steps@[target as int].context_committed
                    &&& forall|j: int| 0 <= j < target as int ==>
                        self.records.entries@[pos as int].1.steps@[j].context_committed
                },
                target == n_steps ==> forall|j: int| 0 <= j < n_steps ==>
                    self.records.entries@[pos as int].1.steps@[j].context_committed,
            decreases n_steps - i,
        {
            if !self.records.entries[pos].1.steps[i].context_committed {
                target = i;
                break;
            }
            i += 1;
        }
        if target == n_steps {
            self.reject("no uncommitted active step");
            return;
        }
        let all_ranks_done = self.records.entries[pos].1.steps[target].ranks_done.eq_set(&self.ranks);
        let step_bound = self.records.entries[pos].1.steps[target].bound;
        if !all_ranks_done || committed > step_bound {
            proof {
                // The guard's step is the oldest uncommitted one, which is `target`.
                let steps = old(self).records_spec()[request].steps@;
                if spec_context_commit_guard(*old(self), request, committed) {
                    let idx = choose|idx: int| {
                        &&& 0 <= idx < steps.len()
                        &&& !steps[idx].context_committed
                        &&& (forall|j: int| 0 <= j < idx ==> steps[j].context_committed)
                        &&& steps[idx].ranks_done.set_view() =~= old(self).ranks_spec()
                        &&& committed <= steps[idx].bound
                    };
                    if idx < target as int {
                        assert(steps[idx].context_committed);
                    } else if idx > target as int {
                        assert(steps[target as int].context_committed);
                    }
                    assert(idx == target as int);
                }
            }
            self.reject("not all ranks finished or commit exceeds bound");
            return;
        }
        proof {
            let old_steps = self.records.entries@[pos as int].1.steps@;
            let updated_step = ActiveStep {
                committed,
                context_committed: true,
                ..old_steps[target as int]
            };
            let upd = old_steps.update(target as int, updated_step);
            lemma_in_flight_sum_update(old_steps, target as int, updated_step);
            lemma_committed_sum_update(old_steps, target as int, updated_step);
            assert forall|k: int| 0 <= k < upd.len() implies upd[k].committed <= upd[k].bound by {};
            lemma_committed_le_in_flight(upd);
            assert(self.records.entries@[pos as int].1.ctx_committed as nat + committed as nat
                <= usize::MAX as nat);
        }
        let new_pos = self.records.entries[pos].1.ctx_committed + committed;
        self.records.entries[pos].1.ctx_committed = new_pos;
        if new_pos > self.records.entries[pos].1.durable_pos {
            self.records.entries[pos].1.durable_pos = new_pos;
        }
        self.records.entries[pos].1.steps[target].context_committed = true;
        self.records.entries[pos].1.steps[target].committed = committed;
        self.emit(Output::ContextCommitted {
            request,
            pos: new_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_context_commit(*old(self), *self, request, committed));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    /// The first of `tokens`, appended to `generated` generated tokens, that meets a stop fact.
    fn first_stop(stop: &Stop, generated: usize, tokens: &Vec<Token>) -> (res: Option<usize>)
        requires
            generated as nat + tokens@.len() <= usize::MAX as nat,
        ensures
            match res {
                Some(j) => {
                    &&& j < tokens@.len()
                    &&& spec_stop_fact(*stop, (generated + j + 1) as nat, tokens@[j as int])
                    &&& forall|k: int| 0 <= k < j ==>
                        !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k])
                }
                None => forall|k: int| 0 <= k < tokens@.len() ==>
                    !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k]),
            },
    {
        let n = tokens.len();
        let mut j: usize = 0;
        while j < n
            invariant
                0 <= j <= n,
                n == tokens@.len(),
                generated as nat + n <= usize::MAX as nat,
                forall|k: int| 0 <= k < j ==>
                    !spec_stop_fact(*stop, (generated + k + 1) as nat, #[trigger] tokens@[k]),
            decreases n - j,
        {
            if stops_at(stop, generated + j + 1, tokens[j]) {
                return Some(j);
            }
            j += 1;
        }
        None
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(120)]
    fn take_record_commit_tokens(
        &mut self,
        request: RequestId,
        tokens: Vec<Token>,
        named_outputs: BTreeMap<String, Vec<u8>>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RecordCommitTokens { request, tokens, named_outputs }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
        {
            self.reject("head step is not context-committed");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        let old_rec_pos = self.records.entries[pos].1.rec_pos;
        let head_committed = self.records.entries[pos].1.steps[0].committed;
        proof {
            lemma_in_flight_sum_tail(self.records.entries@[pos as int].1.steps@);
            assert(old_rec_pos as nat + head_committed as nat <= usize::MAX as nat);
        }
        let new_rec_pos = old_rec_pos + head_committed;
        if new_rec_pos < total {
            if !tokens.is_empty() {
                self.reject("unexpected tokens before reaching total_len");
                return;
            }
            let _ = self.records.entries[pos].1.steps.remove(0);
            self.records.entries[pos].1.rec_pos = new_rec_pos;
            self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
            self.emit(Output::PosCommitted {
                request,
                pos: new_rec_pos,
            });
            proof {
                let ghost toks: Seq<Token> = Seq::empty();
                assert(tokens@ =~= toks);
                RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
                assert(self.records.entries@[pos as int].1.steps@
                    =~= old(self).records.entries@[pos as int].1.steps@.subrange(
                        1,
                        old(self).records.entries@[pos as int].1.steps@.len() as int,
                    ));
                assert(!spec_tokens_stop(
                    old(self).records_spec()[request].stop,
                    old(self).records_spec()[request].generated@,
                    toks,
                ));
                assert(spec_record_commit_tokens(*old(self), *self, request, toks));
                lemma_requests_next_preserves_inv(*old(self), *self);
                assert(self.wf());
            }
            return;
        }
        if new_rec_pos == usize::MAX {
            self.reject("token sequence length overflow");
            return;
        }
        let expected_tokens = (new_rec_pos - total) + 1;
        if tokens.len() != expected_tokens {
            self.reject("committed token count does not match step advance");
            return;
        }

        // The record ends at the first committed token that meets a stop fact.
        let generated_len = self.records.entries[pos].1.generated.len();
        let first = Self::first_stop(&self.records.entries[pos].1.stop, generated_len, &tokens);
        let keep = match first {
            Some(j) => j + 1,
            None => tokens.len(),
        };

        let step = self.records.entries[pos].1.steps.remove(0);
        let ghost toks_seq = tokens@;
        let ghost orig_gen_len = self.records.entries@[pos as int].1.generated@.len();
        let ghost orig_orig_len = self.records.entries@[pos as int].1.origins@.len();
        let mut kept: Vec<Token> = Vec::new();
        let mut idx: usize = 0;
        while idx < keep
            invariant
                0 <= idx <= keep,
                keep <= tokens@.len(),
                tokens@ == toks_seq,
                kept@ =~= toks_seq.subrange(0, idx as int),
                (pos as int) < self.records.entries@.len(),
                self.records.entries@.len() == old(self).records.entries@.len(),
                forall|j: int| 0 <= j < self.records.entries@.len() && j != pos as int ==>
                    self.records.entries@[j] == old(self).records.entries@[j],
                self.records.entries@[pos as int].0 == request,
                self.records.entries@[pos as int].1.state == old(self).records.entries@[pos as int].1.state,
                self.records.entries@[pos as int].1.prompt@ == old(self).records.entries@[pos as int].1.prompt@,
                self.records.entries@[pos as int].1.seed == old(self).records.entries@[pos as int].1.seed,
                self.records.entries@[pos as int].1.stop == old(self).records.entries@[pos as int].1.stop,
                self.records.entries@[pos as int].1.rec_pos == old_rec_pos,
                self.records.entries@[pos as int].1.durable_pos == old(self).records.entries@[pos as int].1.durable_pos,
                self.records.entries@[pos as int].1.mounted == old(self).records.entries@[pos as int].1.mounted,
                self.records.entries@[pos as int].1.ctx_committed == old(self).records.entries@[pos as int].1.ctx_committed,
                self.records.entries@[pos as int].1.named_outputs.wf(),
                self.records.entries@[pos as int].1.steps@
                    =~= old(self).records.entries@[pos as int].1.steps@.subrange(
                        1,
                        old(self).records.entries@[pos as int].1.steps@.len() as int,
                    ),
                step == old(self).records.entries@[pos as int].1.steps@[0],
                step.ranks_done.wf(),
                orig_gen_len == old(self).records.entries@[pos as int].1.generated@.len(),
                orig_orig_len == old(self).records.entries@[pos as int].1.origins@.len(),
                self.records.entries@[pos as int].1.generated@
                    =~= old(self).records.entries@[pos as int].1.generated@ + toks_seq.subrange(0, idx as int),
                self.records.entries@[pos as int].1.origins@.len() == orig_orig_len + idx as int,
                forall|j: int| 0 <= j < orig_orig_len ==>
                    self.records.entries@[pos as int].1.origins@[j]
                        == old(self).records.entries@[pos as int].1.origins@[j],
                forall|j: int| orig_orig_len <= j < self.records.entries@[pos as int].1.origins@.len() ==> {
                    let orig = #[trigger] self.records.entries@[pos as int].1.origins@[j];
                    &&& orig.engine_gen == step.engine_gen
                    &&& orig.request == request
                    &&& orig.ranks.wf()
                    &&& orig.ranks.set_view() =~= step.ranks_done.set_view()
                },
                self.ranks == old(self).ranks,
                self.max_in_flight == old(self).max_in_flight,
                self.engine_alive == old(self).engine_alive,
                self.engine_gen == old(self).engine_gen,
                self.loss_count == old(self).loss_count,
                self.outputs == old(self).outputs,
            decreases keep - idx,
        {
            let tok = tokens[idx];
            self.records.entries[pos].1.generated.push(tok);
            kept.push(tok);
            let ranks_copy = step.ranks_done.clone_set();
            self.records.entries[pos].1.origins.push(TokenOrigin {
                engine_gen: step.engine_gen,
                request,
                ranks: ranks_copy,
            });
            proof {
                assert(toks_seq.subrange(0, (idx as int) + 1)
                    =~= toks_seq.subrange(0, idx as int).push(tok));
            }
            idx += 1;
        }
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        let ghost old_r = old(self).records_spec()[request];
        proof {
            // The positions and the stop facts as the specification states them.
            assert(old_r == old(self).records.entries@[pos as int].1);
            assert(old_r.total_len_spec() == total as nat);
            assert forall|k: int| 0 <= k < toks_seq.len() implies
                spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, k)
                    == spec_stop_fact(old_r.stop, (generated_len + k + 1) as nat, toks_seq[k])
            by {
                assert((old_r.generated@ + toks_seq)[old_r.generated@.len() + k] == toks_seq[k]);
            };
        }
        match first {
            None => {
                self.records.entries[pos].1.rec_pos = new_rec_pos;
                self.emit(Output::TokensCommitted {
                    request,
                    tokens,
                    pos: new_rec_pos,
                    after_loss,
                });
                proof {
                    assert(toks_seq.subrange(0, toks_seq.len() as int) =~= toks_seq);
                    RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
                    assert(!spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
                    assert(spec_record_commit_tokens(*old(self), *self, request, toks_seq));
                    lemma_requests_next_preserves_inv(*old(self), *self);
                    self.lemma_wf_after_append(*old(self), pos as int, orig_orig_len as int);
                    assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
                }
            }
            Some(j) => {
                let stop_pos = total + j;
                self.records.entries[pos].1.rec_pos = stop_pos;
                self.records.entries[pos].1.state = RecordState::Done;
                self.records.entries[pos].1.mounted = false;
                self.records.entries[pos].1.ctx_committed = 0;
                self.records.entries[pos].1.steps = Vec::new();
                self.emit(Output::TokensCommitted {
                    request,
                    tokens: kept,
                    pos: stop_pos,
                    after_loss,
                });
                self.emit(Output::Stopped {
                    request,
                    pos: stop_pos,
                    after_loss,
                });
                proof {
                    RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
                    let new_r = self.records_spec()[request];
                    assert(new_r.generated@ =~= old_r.generated@ + toks_seq.subrange(0, j as int + 1));
                    assert(spec_appended_stops(old_r.stop, old_r.generated@, toks_seq, j as int));
                    assert(spec_tokens_stop(old_r.stop, old_r.generated@, toks_seq));
                    assert(spec_record_stop(*old(self), *self, request, toks_seq));
                    lemma_requests_next_preserves_inv(*old(self), *self);
                    self.lemma_wf_after_append(*old(self), pos as int, orig_orig_len as int);
                    assert(new_r.generated@.subrange(old_r.generated@.len() as int, new_r.generated@.len() as int)
                        =~= kept@);
                    let n = old(self).outputs_spec().len() as int;
                    assert(self.outputs_spec().subrange(0, n) =~= old(self).outputs_spec());
                }
            }
        }
    }

    /// The record at `pos` gained tokens with full provenance and kept no step it did not have:
    /// the collections stay well-formed.
    proof fn lemma_wf_after_append(&self, pre: Requests, pos: int, orig_orig_len: int)
        requires
            pre.wf(),
            self.ranks == pre.ranks,
            self.outputs.wf(),
            self.records.wf(),
            0 <= pos < self.records.entries@.len(),
            self.records.entries@.len() == pre.records.entries@.len(),
            forall|j: int| 0 <= j < self.records.entries@.len() && j != pos ==>
                self.records.entries@[j] == pre.records.entries@[j],
            self.records.entries@[pos].1.named_outputs.wf(),
            orig_orig_len == pre.records.entries@[pos].1.origins@.len(),
            orig_orig_len <= self.records.entries@[pos].1.origins@.len(),
            forall|j: int| 0 <= j < orig_orig_len ==>
                self.records.entries@[pos].1.origins@[j] == pre.records.entries@[pos].1.origins@[j],
            forall|j: int| orig_orig_len <= j < self.records.entries@[pos].1.origins@.len() ==>
                (#[trigger] self.records.entries@[pos].1.origins@[j]).ranks.wf(),
            pre.records.entries@[pos].1.steps@.len() >= 1,
            self.records.entries@[pos].1.steps@.len() == 0
                || self.records.entries@[pos].1.steps@
                    =~= pre.records.entries@[pos].1.steps@.subrange(1, pre.records.entries@[pos].1.steps@.len() as int),
        ensures
            self.wf(),
    {
        assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
            let r = (#[trigger] self.records.entries_spec()[i]).1;
            &&& r.named_outputs.wf()
            &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
            &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
        } by {
            if i == pos {
                let r = self.records.entries@[pos].1;
                let o = pre.records.entries@[pos].1;
                assert forall|k: int| 0 <= k < r.origins@.len() implies r.origins@[k].ranks.wf() by {
                    if k < orig_orig_len {
                        assert(r.origins@[k] == o.origins@[k]);
                    }
                };
                assert forall|k: int| 0 <= k < r.steps@.len() implies r.steps@[k].ranks_done.wf() by {
                    assert(r.steps@.len() > 0);
                    assert(r.steps@ =~= o.steps@.subrange(1, o.steps@.len() as int));
                    assert(r.steps@[k] == o.steps@[k + 1]);
                };
            }
        };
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
            spec_take(*old(self), *final(self), Input::RecordFinish { request, named_outputs }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.is_empty()
            || !self.records.entries[pos].1.steps[0].context_committed
            || self.records.entries[pos].1.generated.is_empty()
        {
            self.reject("cannot finish request before committing final step");
            return;
        }
        let total = self.records.entries[pos].1.total_len();
        let old_rec_pos = self.records.entries[pos].1.rec_pos;
        let head_committed = self.records.entries[pos].1.steps[0].committed;
        proof {
            lemma_in_flight_sum_tail(self.records.entries@[pos as int].1.steps@);
            assert(old_rec_pos as nat + head_committed as nat <= usize::MAX as nat);
        }
        let new_rec_pos = old_rec_pos + head_committed;
        if new_rec_pos != total {
            self.reject("final step committed position does not match total_len");
            return;
        }
        self.records.entries[pos].1.rec_pos = new_rec_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.steps = Vec::new();
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.named_outputs.extend_from_btree(&named_outputs);
        let after_loss = self.loss_count > 0;
        self.emit(Output::Finished {
            request,
            pos: new_rec_pos,
            after_loss,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_record_finish(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_discard(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Discard { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running) {
            self.reject("request is not running");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;
        self.records.entries[pos].1.state = RecordState::Done;
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.steps = Vec::new();
        self.emit(Output::Discarded {
            request,
            pos: rec_pos,
        });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_discard(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_preempt(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Preempt { request }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
            || self.records.entries[pos].1.steps.len() > 0
        {
            self.reject("request is not mounted, running and idle");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;

        // The engine released the positions its contexts held: the record reaches none.
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.rec_pos = 0;
        self.records.entries[pos].1.durable_pos = 0;
        self.emit(Output::Preempted { request, pos: rec_pos });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_preempt(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_lose(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Lose { request }),
    {
        if !self.engine_alive {
            self.reject("engine not alive");
            return;
        }
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Running)
            || !self.records.entries[pos].1.mounted
        {
            self.reject("request is not mounted and running");
            return;
        }
        let rec_pos = self.records.entries[pos].1.rec_pos;

        // The steps in flight are dropped with the group that computed them; the record keeps
        // the positions it committed.
        if self.loss_count < u64::MAX {
            self.loss_count = self.loss_count + 1;
        }
        self.records.entries[pos].1.mounted = false;
        self.records.entries[pos].1.ctx_committed = 0;
        self.records.entries[pos].1.steps = Vec::new();
        self.emit(Output::Lost { request, pos: rec_pos });
        proof {
            RecordMap::lemma_update_at_preserves_map(&old(self).records, &self.records, pos as int);
            assert(spec_lose(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
        }
    }

    fn take_forget(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::Forget { request }),
    {
        let (pos, found) = self.records.find_pos(request);
        if !found {
            self.reject("unknown request");
            return;
        }
        if !matches!(self.records.entries[pos].1.state, RecordState::Done) {
            self.reject("request has not ended");
            return;
        }
        self.records.remove_at(pos);
        self.emit(Output::Forgotten { request });
        proof {
            assert(spec_forget(*old(self), *self, request));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert forall|i: int| 0 <= i < self.records.entries_spec().len() implies {
                let r = (#[trigger] self.records.entries_spec()[i]).1;
                &&& r.named_outputs.wf()
                &&& forall|k: int| 0 <= k < r.origins@.len() ==> r.origins@[k].ranks.wf()
                &&& forall|k: int| 0 <= k < r.steps@.len() ==> r.steps@[k].ranks_done.wf()
            } by {
                let oi = if i < pos as int { i } else { i + 1 };
                assert(self.records.entries_spec()[i] == old(self).records.entries_spec()[oi]);
            };
            assert(self.wf());
        }
    }

    fn take_lose_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::LoseEngine),
    {
        if !self.engine_alive || self.loss_count == u64::MAX {
            self.reject("engine already dead");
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
                self.max_in_flight == old(self).max_in_flight,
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
                    &&& new_r.stop == old_r.stop
                    &&& new_r.generated@ == old_r.generated@
                    &&& new_r.rec_pos == old_r.rec_pos
                    &&& new_r.durable_pos == old_r.durable_pos
                    &&& new_r.origins@ == old_r.origins@
                    &&& new_r.named_outputs == old_r.named_outputs
                    &&& !new_r.mounted
                    &&& new_r.ctx_committed == 0
                    &&& new_r.steps@.len() == 0
                },
            decreases n - i,
        {
            let id = self.records.entries[i].0;
            self.records.entries[i].1.mounted = false;
            self.records.entries[i].1.ctx_committed = 0;
            self.records.entries[i].1.steps = Vec::new();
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
                &&& new_r.stop == old_r.stop
                &&& new_r.generated@ == old_r.generated@
                &&& new_r.rec_pos == old_r.rec_pos
                &&& new_r.durable_pos == old_r.durable_pos
                &&& new_r.origins@ == old_r.origins@
                &&& !new_r.mounted
                &&& new_r.ctx_committed == 0
                &&& new_r.steps@.len() == 0
            } by {
                let k = choose|k: int| 0 <= k < n && old(self).records.entries@[k].0 == q;
                assert(self.records.entries@[k].0 == q);
                assert(old(self).records_spec()[q] == old(self).records.entries@[k].1);
                assert(self.records_spec()[q] == self.records.entries@[k].1);
            };
            assert(spec_lose_engine(*old(self), *self));
            lemma_requests_next_preserves_inv(*old(self), *self);
            assert(self.wf());
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }

    fn take_restart_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_take(*old(self), *final(self), Input::RestartEngine),
    {
        if self.engine_alive || self.engine_gen == u64::MAX {
            self.reject("engine already alive");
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
            assert(self.outputs_spec().drop_last() =~= old(self).outputs_spec());
        }
    }
}

impl Machine for Requests {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.wf() && spec_inv(*self)
    }

    open spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        spec_take(pre, post, input)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Admit {
                request,
                prompt,
                seed,
                stop,
            } => self.take_admit(request, prompt, seed, stop),
            Input::Mount { request } => self.take_mount(request),
            Input::Mapped { request, prefix } => self.take_mapped(request, prefix),
            Input::Launch { request, bound } => self.take_launch(request, bound),
            Input::RankFinish { request, rank } => self.take_rank_finish(request, rank),
            Input::ContextCommit { request, committed } => {
                self.take_context_commit(request, committed)
            }
            Input::RecordCommitTokens {
                request,
                tokens,
                named_outputs,
            } => self.take_record_commit_tokens(request, tokens, named_outputs),
            Input::RecordFinish {
                request,
                named_outputs,
            } => self.take_record_finish(request, named_outputs),
            Input::Discard { request } => self.take_discard(request),
            Input::Preempt { request } => self.take_preempt(request),
            Input::Lose { request } => self.take_lose(request),
            Input::Forget { request } => self.take_forget(request),
            Input::LoseEngine => self.take_lose_engine(),
            Input::RestartEngine => self.take_restart_engine(),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.take_output()
    }
}

impl Requests {
    /// The next output, in the order the machine produced them ([`Machine::next`]): taking it
    /// changes nothing but the output queue.
    pub(crate) fn take_output(&mut self) -> (res: Option<Output>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            spec_stutter(*old(self), *final(self)),
    {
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
                stop,
            } => Self::Admit {
                request: *request,
                prompt: prompt.clone(),
                seed: *seed,
                stop: stop.clone(),
            },
            Self::Mount { request } => Self::Mount { request: *request },
            Self::Mapped { request, prefix } => Self::Mapped {
                request: *request,
                prefix: *prefix,
            },
            Self::Launch { request, bound } => Self::Launch {
                request: *request,
                bound: *bound,
            },
            Self::RankFinish { request, rank } => Self::RankFinish {
                request: *request,
                rank: *rank,
            },
            Self::ContextCommit { request, committed } => Self::ContextCommit {
                request: *request,
                committed: *committed,
            },
            Self::RecordCommitTokens {
                request,
                tokens,
                named_outputs,
            } => Self::RecordCommitTokens {
                request: *request,
                tokens: tokens.clone(),
                named_outputs: named_outputs.clone(),
            },
            Self::RecordFinish {
                request,
                named_outputs,
            } => Self::RecordFinish {
                request: *request,
                named_outputs: named_outputs.clone(),
            },
            Self::Discard { request } => Self::Discard { request: *request },
            Self::Preempt { request } => Self::Preempt { request: *request },
            Self::Lose { request } => Self::Lose { request: *request },
            Self::Forget { request } => Self::Forget { request: *request },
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
                bound,
            } => Self::Launched {
                request: *request,
                engine_gen: *engine_gen,
                bound: *bound,
            },
            Self::ContextCommitted { request, pos } => Self::ContextCommitted {
                request: *request,
                pos: *pos,
            },
            Self::PosCommitted { request, pos } => Self::PosCommitted {
                request: *request,
                pos: *pos,
            },
            Self::TokensCommitted {
                request,
                tokens,
                pos,
                after_loss,
            } => Self::TokensCommitted {
                request: *request,
                tokens: tokens.clone(),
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
            Self::Discarded { request, pos } => Self::Discarded {
                request: *request,
                pos: *pos,
            },
            Self::Preempted { request, pos } => Self::Preempted {
                request: *request,
                pos: *pos,
            },
            Self::Lost { request, pos } => Self::Lost {
                request: *request,
                pos: *pos,
            },
            Self::Mapped { request, pos } => Self::Mapped {
                request: *request,
                pos: *pos,
            },
            Self::Stopped {
                request,
                pos,
                after_loss,
            } => Self::Stopped {
                request: *request,
                pos: *pos,
                after_loss: *after_loss,
            },
            Self::Forgotten { request } => Self::Forgotten { request: *request },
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
    /// Creates a request-records machine for a worker group with the given `ranks` (non-empty) and
    /// `max_in_flight` (`>= 1`).
    ///
    /// # Panics
    ///
    /// Panics if `ranks` is empty or `max_in_flight == 0`.
    pub fn new(ranks: impl IntoIterator<Item = RankId>, max_in_flight: usize) -> Self {
        let ranks_vec: Vec<RankId> = ranks.into_iter().collect();
        assert!(!ranks_vec.is_empty(), "at least one rank is required");
        assert!(max_in_flight >= 1, "max_in_flight must be at least 1");
        Self::from_ranks(ranks_vec, max_in_flight)
    }

    /// Verifies invariants Q1–Q5 and multi-in-flight step queue invariants on the current state.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check(&self) -> Result<(), String> {
        if self.max_in_flight == 0 {
            return Err("max_in_flight must be at least 1".to_owned());
        }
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
            if rec.state == RecordState::Running
                && let Some(i) = (0..rec.generated.len()).find(|&i| {
                    let count = i + 1;
                    count >= rec.stop.max_tokens as usize
                        || (!rec.stop.ignore_eos
                            && rec.stop.eos.contains(&rec.generated[i])
                            && count >= rec.stop.min_tokens as usize)
                })
            {
                return Err(format!(
                    "running request {id} holds token {i} that meets a stop fact (Q5)"
                ));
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
            if !self.engine_alive
                && (rec.mounted || !rec.steps.is_empty() || rec.ctx_committed != 0)
            {
                return Err(format!(
                    "request {id} retains volatile engine state while engine dead (Q4)"
                ));
            }
            if rec.steps.len() > self.max_in_flight {
                return Err(format!(
                    "request {id} steps len {} > max_in_flight {}",
                    rec.steps.len(),
                    self.max_in_flight
                ));
            }
            let mut seen_uncommitted = false;
            let mut committed_sum: usize = 0;
            for (idx, st) in rec.steps.iter().enumerate() {
                if st.bound == 0 {
                    return Err(format!("request {id} step {idx} has bound 0"));
                }
                if st.context_committed {
                    if seen_uncommitted {
                        return Err(format!(
                            "request {id} step {idx} context_committed out of FIFO order"
                        ));
                    }
                    if st.ranks_done != self.ranks || st.committed == 0 || st.committed > st.bound {
                        return Err(format!(
                            "request {id} step {idx} invalid committed state {st:?} (Q1/Q3)"
                        ));
                    }
                    committed_sum = committed_sum.saturating_add(st.committed);
                } else {
                    seen_uncommitted = true;
                    if st.committed != 0 {
                        return Err(format!(
                            "request {id} uncommitted step {idx} has non-zero committed {}",
                            st.committed
                        ));
                    }
                }
            }
            if rec.mounted {
                if rec.rec_pos > rec.ctx_committed || rec.ctx_committed > rec.durable_pos {
                    return Err(format!(
                        "request {id} ctx_committed {} out of [rec_pos={}, durable_pos={}] (Q3)",
                        rec.ctx_committed, rec.rec_pos, rec.durable_pos
                    ));
                }
                if rec.ctx_committed != rec.rec_pos.saturating_add(committed_sum) {
                    return Err(format!(
                        "request {id} ctx_committed {} != rec_pos {} + committed_sum {} (Q3)",
                        rec.ctx_committed, rec.rec_pos, committed_sum
                    ));
                }
            } else if !rec.steps.is_empty() {
                return Err(format!("unmounted request {id} has in-flight steps"));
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

    /// Stop facts that end nothing within a test: no end-of-sequence token, no length bound.
    fn open() -> Stop {
        Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        }
    }

    /// Admits `request` with `prompt` and mounts it, then launches, finishes on both ranks and
    /// commits in its context one step of `bound` positions.
    fn committed_step(reqs: &mut Requests, request: RequestId, bound: usize) {
        reqs.take(Input::Launch { request, bound });
        reqs.take(Input::RankFinish { request, rank: 0 });
        reqs.take(Input::RankFinish { request, rank: 1 });
        reqs.take(Input::ContextCommit {
            request,
            committed: bound,
        });
    }

    /// A preempted record keeps its tokens and reaches no position; mounted again, it reaches
    /// the prefix its contexts map, and a step that ends before the record commits no token.
    #[test]
    fn a_preempted_record_is_mounted_again_at_its_mapped_prefix() {
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![10, 20, 30, 40, 50],
            seed: 7,
            stop: open(),
        });
        reqs.take(Input::Mount { request: 1 });
        committed_step(&mut reqs, 1, 5);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![60],
            named_outputs: BTreeMap::new(),
        });
        let _ = drain(&mut reqs);

        // A step in flight: the record cannot be preempted.
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
        });
        reqs.take(Input::Preempt { request: 1 });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [_, Output::Rejected { .. }]
        ));
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 1,
        });
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 1,
        });
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![70],
            named_outputs: BTreeMap::new(),
        });
        let _ = drain(&mut reqs);

        reqs.take(Input::Preempt { request: 1 });
        assert_eq!(
            drain(&mut reqs),
            vec![Output::Preempted { request: 1, pos: 6 }]
        );
        let record = reqs.get(1).expect("the record stays");
        assert_eq!(
            (record.rec_pos, record.mounted, record.generated.clone()),
            (0, false, vec![60, 70])
        );
        reqs.check().expect("invariant holds");

        // Unmounted: nothing launches until it is mounted again at the mapped prefix.
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Rejected { .. }]
        ));
        reqs.take(Input::Mount { request: 1 });
        reqs.take(Input::Mapped {
            request: 1,
            prefix: 4,
        });
        let _ = drain(&mut reqs);

        // Recomputing [4, 6) commits no token; the step through the last token commits one.
        committed_step(&mut reqs, 1, 2);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: Vec::new(),
            named_outputs: BTreeMap::new(),
        });
        committed_step(&mut reqs, 1, 1);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![80],
            named_outputs: BTreeMap::new(),
        });
        let _ = drain(&mut reqs);
        let record = reqs.get(1).expect("the record stays");
        assert_eq!(
            (record.rec_pos, record.generated.clone()),
            (7, vec![60, 70, 80])
        );
        reqs.check().expect("invariant holds");
    }

    #[test]
    fn engine_loss_preserves_running_record_and_resumes_cleanly() {
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![10, 20, 30],
            seed: 42,
            stop: open(),
        });
        reqs.take(Input::Mount { request: 1 });
        reqs.take(Input::Launch {
            request: 1,
            bound: 3,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        // Attempting context commit before rank 1 finishes is refused (Q1/Q3).
        let _ = drain(&mut reqs);
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 3,
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Rejected { .. }]
        ));

        reqs.take(Input::RankFinish {
            request: 1,
            rank: 1,
        });
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 3,
        });
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![99],
            named_outputs: BTreeMap::from([("logprob".to_owned(), vec![1, 2, 3, 4])]),
        });
        let _ = drain(&mut reqs);
        assert!(reqs.check().is_ok());

        // Start a decode step, then lose engine mid-step before commit!
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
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
            bound: 1,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 0,
        });
        reqs.take(Input::RankFinish {
            request: 1,
            rank: 1,
        });
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 1,
        });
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
    fn multi_in_flight_speculative_and_discard() {
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![1, 2, 3],
            seed: 7,
            stop: open(),
        });
        reqs.take(Input::Mount { request: 1 });
        // Pipeline two steps: prefill chunk (bound 2) + speculative tail/verify (bound 3).
        reqs.take(Input::Launch {
            request: 1,
            bound: 2,
        });
        reqs.take(Input::Launch {
            request: 1,
            bound: 3,
        });
        assert_eq!(reqs.get(1).unwrap().computed(), 0);
        assert_eq!(reqs.get(1).unwrap().in_flight(), 5);
        // Third launch exceeds max_in_flight = 2.
        let _ = drain(&mut reqs);
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Rejected { .. }]
        ));

        // Ranks finish step 0 and rank 0 finishes step 1 before rank 1 finishes step 0.
        reqs.take(Input::RankFinish { request: 1, rank: 0 });
        reqs.take(Input::RankFinish { request: 1, rank: 0 });
        reqs.take(Input::RankFinish { request: 1, rank: 1 });
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 2,
        });
        reqs.take(Input::RankFinish { request: 1, rank: 1 });
        reqs.take(Input::ContextCommit {
            request: 1,
            committed: 3,
        });
        assert_eq!(reqs.get(1).unwrap().ctx_committed, 5);
        assert!(reqs.check().is_ok());

        // Commit step 0 (prefill chunk 0..2 < total_len 3 -> 0 tokens).
        let _ = drain(&mut reqs);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![],
            named_outputs: BTreeMap::new(),
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::PosCommitted { request: 1, pos: 2 }]
        ));
        assert_eq!(reqs.get(1).unwrap().computed(), 2);
        assert_eq!(reqs.get(1).unwrap().in_flight(), 3);

        // Commit step 1 (new_rec_pos = 5 >= total_len 3 -> 3 new tokens!).
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![100, 101, 102],
            named_outputs: BTreeMap::new(),
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::TokensCommitted {
                request: 1,
                tokens,
                pos: 5,
                after_loss: false,
            }] if tokens == &[100, 101, 102]
        ));
        assert_eq!(reqs.get(1).unwrap().computed(), 5);
        assert_eq!(reqs.get(1).unwrap().in_flight(), 0);
        assert_eq!(reqs.get(1).unwrap().generated, vec![100, 101, 102]);
        assert!(reqs.check().is_ok());

        // Launch another step and discard mid-flight.
        reqs.take(Input::Launch {
            request: 1,
            bound: 2,
        });
        let _ = drain(&mut reqs);
        reqs.take(Input::Discard { request: 1 });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Discarded { request: 1, pos: 5 }]
        ));
        assert_eq!(reqs.get(1).unwrap().state, RecordState::Done);
        assert_eq!(reqs.get(1).unwrap().in_flight(), 0);
        assert!(reqs.check().is_ok());
    }

    #[test]
    fn shared_harness_enumerates_requests_preserving_q1_to_q5() {
        let mut start = Requests::new([0, 1], 2);
        start.take(Input::Admit {
            request: 1,
            prompt: vec![7, 8],
            seed: 9,
            stop: Stop {
                max_tokens: 3,
                min_tokens: 1,
                eos: vec![12],
                ignore_eos: false,
            },
        });
        let _ = drain(&mut start);

        let alphabet = vec![
            Input::Mount { request: 1 },
            Input::Launch {
                request: 1,
                bound: 1,
            },
            Input::Launch {
                request: 1,
                bound: 2,
            },
            Input::RankFinish {
                request: 1,
                rank: 0,
            },
            Input::RankFinish {
                request: 1,
                rank: 1,
            },
            Input::ContextCommit {
                request: 1,
                committed: 1,
            },
            Input::ContextCommit {
                request: 1,
                committed: 2,
            },
            Input::RecordCommitTokens {
                request: 1,
                tokens: vec![],
                named_outputs: BTreeMap::new(),
            },
            Input::RecordCommitTokens {
                request: 1,
                tokens: vec![11],
                named_outputs: BTreeMap::new(),
            },
            Input::RecordCommitTokens {
                request: 1,
                tokens: vec![11, 12],
                named_outputs: BTreeMap::new(),
            },
            Input::RecordFinish {
                request: 1,
                named_outputs: BTreeMap::new(),
            },
            Input::RecordCommitTokens {
                request: 1,
                tokens: vec![12],
                named_outputs: BTreeMap::new(),
            },
            Input::Mapped {
                request: 1,
                prefix: 1,
            },
            Input::Discard { request: 1 },
            Input::Forget { request: 1 },
            Input::LoseEngine,
            Input::RestartEngine,
        ];

        let report = harness::enumerate(
            start,
            6,
            Clone::clone,
            |s, _| s.clone(),
            |s| {
                let Some(r) = s.get(1) else {
                    return format!("forgotten|{}", s.engine_alive);
                };
                let steps_sig: Vec<(usize, usize, bool, usize)> = r
                    .steps
                    .iter()
                    .map(|st| (st.bound, st.ranks_done.len(), st.context_committed, st.committed))
                    .collect();
                format!(
                    "{:?}|{:?}|{}|{}|{}|{}|{}|{:?}",
                    r.state,
                    r.generated,
                    r.rec_pos,
                    r.durable_pos,
                    r.mounted,
                    r.ctx_committed,
                    s.engine_alive,
                    steps_sig,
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

    #[test]
    fn a_committed_token_that_meets_a_stop_fact_ends_the_record_there() {
        let stop = Stop {
            max_tokens: 8,
            min_tokens: 2,
            eos: vec![0],
            ignore_eos: false,
        };
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![5, 6],
            seed: 3,
            stop,
        });
        reqs.take(Input::Mount { request: 1 });

        // The prompt and a first token: an end-of-sequence token before `min_tokens` ends nothing.
        committed_step(&mut reqs, 1, 2);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![0],
            named_outputs: BTreeMap::new(),
        });
        assert_eq!(reqs.get(1).unwrap().state, RecordState::Running);

        // A step of four positions commits four tokens; the second is the end-of-sequence token
        // that now ends the record, and the two after it are dropped with the steps in flight.
        committed_step(&mut reqs, 1, 4);
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
        });
        let _ = drain(&mut reqs);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![7, 0, 9, 9],
            named_outputs: BTreeMap::new(),
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [
                Output::TokensCommitted { request: 1, tokens, pos: 4, after_loss: false },
                Output::Stopped { request: 1, pos: 4, after_loss: false },
            ] if tokens == &[7, 0]
        ));
        let record = reqs.get(1).unwrap();
        assert_eq!(record.generated, vec![0, 7, 0]);
        assert_eq!(record.state, RecordState::Done);
        assert_eq!(record.in_flight(), 0);
        assert!(!record.mounted);
        assert!(reqs.check().is_ok());

        // The record ended once: nothing makes it run again.
        reqs.take(Input::Mount { request: 1 });
        reqs.take(Input::Discard { request: 1 });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Rejected { .. }, Output::Rejected { .. }]
        ));
    }

    #[test]
    fn the_length_bound_ends_the_record_and_ignore_eos_lets_eos_pass() {
        let stop = Stop {
            max_tokens: 2,
            min_tokens: 0,
            eos: vec![0],
            ignore_eos: true,
        };
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![5],
            seed: 3,
            stop,
        });
        reqs.take(Input::Mount { request: 1 });
        committed_step(&mut reqs, 1, 1);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![0],
            named_outputs: BTreeMap::new(),
        });
        assert_eq!(reqs.get(1).unwrap().state, RecordState::Running);

        committed_step(&mut reqs, 1, 1);
        let _ = drain(&mut reqs);
        reqs.take(Input::RecordCommitTokens {
            request: 1,
            tokens: vec![4],
            named_outputs: BTreeMap::new(),
        });
        assert!(matches!(
            drain(&mut reqs).last(),
            Some(Output::Stopped {
                request: 1,
                pos: 2,
                after_loss: false
            })
        ));
        assert_eq!(reqs.get(1).unwrap().generated, vec![0, 4]);
        assert!(reqs.check().is_ok());
    }

    #[test]
    fn a_cached_prefix_is_committed_with_no_step() {
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![1, 2, 3, 4],
            seed: 3,
            stop: open(),
        });
        reqs.take(Input::Mount { request: 1 });
        let _ = drain(&mut reqs);

        // The whole prompt is never mapped: its last position is computed to sample a token.
        reqs.take(Input::Mapped {
            request: 1,
            prefix: 4,
        });
        reqs.take(Input::Mapped {
            request: 1,
            prefix: 3,
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [
                Output::Rejected { .. },
                Output::Mapped { request: 1, pos: 3 }
            ]
        ));
        let record = reqs.get(1).unwrap();
        assert_eq!(
            (record.computed(), record.in_flight(), record.durable_pos),
            (3, 0, 3)
        );

        // Nothing is mapped behind a step in flight, nor behind the record's position.
        reqs.take(Input::Launch {
            request: 1,
            bound: 1,
        });
        reqs.take(Input::Mapped {
            request: 1,
            prefix: 3,
        });
        assert!(matches!(
            drain(&mut reqs).last(),
            Some(Output::Rejected { .. })
        ));
        assert!(reqs.check().is_ok());
    }

    #[test]
    fn only_an_ended_record_is_forgotten_and_its_id_admitted_again() {
        let mut reqs = Requests::new([0, 1], 2);
        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![1, 2],
            seed: 3,
            stop: open(),
        });
        reqs.take(Input::Forget { request: 1 });
        assert!(matches!(
            drain(&mut reqs).last(),
            Some(Output::Rejected { .. })
        ));

        reqs.take(Input::Discard { request: 1 });
        reqs.take(Input::Forget { request: 1 });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [
                Output::Discarded { request: 1, pos: 0 },
                Output::Forgotten { request: 1 }
            ]
        ));
        assert!(reqs.get(1).is_none());

        reqs.take(Input::Admit {
            request: 1,
            prompt: vec![9],
            seed: 4,
            stop: open(),
        });
        assert!(matches!(
            drain(&mut reqs).as_slice(),
            [Output::Admitted {
                request: 1,
                pending: 1
            }]
        ));
        assert!(reqs.check().is_ok());
    }
}
