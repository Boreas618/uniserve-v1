//! The request records state machine of one scheduler's serving machine
//! ([`crate::serving::Serving`]), which the engine's scheduler of a data-parallel rank runs. The
//! durable record a request keeps across engines and epochs is the leader daemon's
//! (`RequestEvents`, `backends/daemon/src/leader/migration.rs`), from which a replacement engine
//! admits it again.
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

mod handlers;
mod spec;

// The specification and its theorems, public where they were; erased outside Verus.
#[cfg(verus_keep_ghost)]
pub use spec::*;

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

/// The record of one request: its tokens and committed position, and its mount and steps in
/// flight on the engine that computes it.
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

/// Pure, deterministic request-records state machine (`Requests.tla`).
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
mod tests;
