//! The request records state machine of one scheduler's serving machine
//! ([`crate::serving::Serving`]), which the engine's scheduler of a data-parallel rank runs. The
//! durable record a request keeps across engines and epochs is the leader daemon's
//! (`RequestEvents`, `backends/daemon/src/leader/wal.rs`), from which a replacement engine admits
//! it again.
//!
//! Aligned 1:1 with `tools/verification/requests/model/Requests.tla` and verified in place with
//! Verus (zero `assume`, `admit`, `external_body`, or `unsafe`).
//!
//! Holds every request's immutable prompt tokens, RNG seed and stop facts, its append-only
//! committed generated tokens, its committed context position, and its durable block watermark.
//! The machine lives and ends with the engine process that holds it: a request whose steps were
//! lost with the group computing them ([`Input::Lose`]) or whose contexts were preempted
//! ([`Input::Preempt`]) is mounted again from its record within the same machine.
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
//! - Q5 (`q5_running_meets_no_stop`, `q5_ends_once`): a record ends exactly once, by a stop fact,
//!   by `Discard`, or by its final step (`RecordFinish`): a running record holds no committed
//!   token that meets a stop fact, an ended record never runs again, and only an ended record is
//!   forgotten.

use core::cmp::Ordering;
use std::collections::BTreeMap;
use vstd::prelude::*;

use crate::collections::{FifoQueue, copy_vec};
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

/// Inline capacity of [`RankSet`]: covers typical TP sizes (1..=8) with zero heap allocation.
const INLINE_RANKS: usize = 8;

/// Verified sorted, duplicate-free set of tensor-parallel rank IDs.
///
/// Stores up to [`INLINE_RANKS`] ranks inline so per-token provenance cloning avoids heap
/// allocation in all common TP configurations, spilling to `overflow` when larger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSet {
    inline: [RankId; INLINE_RANKS],
    inline_len: usize,
    overflow: Vec<RankId>,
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

proof fn lemma_sorted_insert_set(old_seq: Seq<RankId>, new_seq: Seq<RankId>, pos: int, rank: RankId)
    requires
        forall|i: int, j: int| 0 <= i < j < old_seq.len() ==> old_seq[i] < old_seq[j],
        0 <= pos <= old_seq.len(),
        forall|k: int| 0 <= k < pos ==> old_seq[k] < rank,
        pos < old_seq.len() ==> rank < old_seq[pos],
        new_seq.len() == old_seq.len() + 1,
        forall|k: int| 0 <= k < pos ==> new_seq[k] == old_seq[k],
        new_seq[pos] == rank,
        forall|k: int| pos < k < new_seq.len() ==> new_seq[k] == old_seq[k - 1],
    ensures
        !old_seq.to_set().contains(rank),
        forall|a: int, b: int| 0 <= a < b < new_seq.len() ==> new_seq[a] < new_seq[b],
        new_seq.to_set() =~= old_seq.to_set().insert(rank),
{
    assert(!old_seq.to_set().contains(rank)) by {
        if old_seq.to_set().contains(rank) {
            let k = choose|k: int| 0 <= k < old_seq.len() && old_seq[k] == rank;
            if k < pos {
                assert(old_seq[k] < rank);
            } else if k == pos {
                assert(rank < old_seq[k]);
            } else {
                assert(old_seq[pos] < old_seq[k]);
            }
        }
    };
    assert forall|a: int, b: int| 0 <= a < b < new_seq.len() implies new_seq[a] < new_seq[b] by {
        if a == pos {
            if b == pos + 1 {
                assert(new_seq[b] == old_seq[pos]);
            } else {
                assert(old_seq[pos] < old_seq[b - 1]);
            }
        } else if b == pos {
            assert(a < pos);
        } else if b < pos {
            assert(new_seq[a] == old_seq[a]);
            assert(new_seq[b] == old_seq[b]);
        } else if a > pos {
            assert(new_seq[a] == old_seq[a - 1]);
            assert(new_seq[b] == old_seq[b - 1]);
        } else {
            assert(new_seq[a] == old_seq[a]);
            assert(new_seq[b] == old_seq[b - 1]);
        }
    };
    assert forall|x: RankId| new_seq.to_set().contains(x) <==> old_seq.to_set().insert(rank).contains(x) by {
        if new_seq.to_set().contains(x) {
            let k = choose|k: int| 0 <= k < new_seq.len() && new_seq[k] == x;
            if k == pos {
                assert(x == rank);
            } else {
                let ok = if k < pos { k } else { k - 1 };
                assert(old_seq[ok] == x);
            }
        }
        if x == rank {
            assert(new_seq[pos] == rank);
        } else if old_seq.to_set().contains(x) {
            let ok = choose|ok: int| 0 <= ok < old_seq.len() && old_seq[ok] == x;
            let nk = if ok < pos { ok } else { ok + 1 };
            assert(new_seq[nk] == x);
        }
    };
}

impl RankSet {
    /// Backing sorted sequence.
    pub closed spec fn seq_view(&self) -> Seq<RankId> {
        if self.overflow@.len() > 0 {
            self.overflow@
        } else {
            self.inline@.subrange(0, self.inline_len as int)
        }
    }

    /// Strictly increasing order and canonical inline/overflow representation.
    pub closed spec fn wf(&self) -> bool {
        &&& self.inline_len <= INLINE_RANKS
        &&& (self.overflow@.len() > 0 ==> self.inline_len == 0 && self.overflow@.len() > INLINE_RANKS)
        &&& (forall|k: int| self.inline_len <= k < INLINE_RANKS ==> self.inline@[k] == 0)
        &&& (forall|i: int, j: int|
            0 <= i < j < self.seq_view().len() ==> self.seq_view()[i] < self.seq_view()[j])
    }

    /// Abstract mathematical set of ranks.
    pub closed spec fn set_view(&self) -> Set<RankId> {
        self.seq_view().to_set()
    }

    /// Creates an empty rank set.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res.set_view() =~= Set::empty(),
            res.seq_view().len() == 0,
    {
        let res = Self {
            inline: [0, 0, 0, 0, 0, 0, 0, 0],
            inline_len: 0,
            overflow: Vec::new(),
        };
        proof {
            assert(res.seq_view() =~= Seq::empty());
            assert(res.set_view() =~= Set::empty());
        }
        res
    }

    /// Number of ranks in the set.
    pub fn len(&self) -> (res: usize)
        requires
            self.wf(),
        ensures
            res as nat == self.seq_view().len(),
    {
        if self.overflow.is_empty() {
            self.inline_len
        } else {
            self.overflow.len()
        }
    }

    /// Element at sorted index `i`.
    fn at(&self, i: usize) -> (res: RankId)
        requires
            self.wf(),
            (i as int) < self.seq_view().len(),
        ensures
            res == self.seq_view()[i as int],
    {
        if self.overflow.is_empty() {
            self.inline[i]
        } else {
            self.overflow[i]
        }
    }

    /// Whether the rank set is empty.
    pub fn is_empty(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.set_view().is_empty(),
            res <==> self.seq_view().len() == 0,
    {
        let res = self.inline_len == 0 && self.overflow.is_empty();
        proof {
            if !res {
                assert(self.seq_view().len() > 0);
                assert(self.set_view().contains(self.seq_view()[0]));
            } else {
                assert(self.seq_view() =~= Seq::empty());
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
        let n = self.len();
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                0 <= i <= n,
                n == self.seq_view().len(),
                forall|k: int| 0 <= k < i ==> self.seq_view()[k] != rank,
            decreases n - i,
        {
            if self.at(i) == rank {
                proof {
                    assert(self.seq_view()[i as int] == rank);
                }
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
        let n = self.len();
        let mut pos: usize = 0;
        while pos < n && self.at(pos) < rank
            invariant
                self.wf(),
                0 <= pos <= n,
                n == self.seq_view().len(),
                forall|k: int| 0 <= k < pos ==> self.seq_view()[k] < rank,
            decreases n - pos,
        {
            pos += 1;
        }
        if pos < n && self.at(pos) == rank {
            proof {
                assert(old(self).set_view().contains(rank));
                assert(final(self).set_view() =~= old(self).set_view().insert(rank));
            }
            return false;
        }
        if !self.overflow.is_empty() {
            self.overflow.insert(pos, rank);
            proof {
                lemma_sorted_insert_set(old(self).seq_view(), self.seq_view(), pos as int, rank);
            }
            return true;
        }
        if self.inline_len < INLINE_RANKS {
            let mut next: [RankId; INLINE_RANKS] = [0, 0, 0, 0, 0, 0, 0, 0];
            let mut i: usize = 0;
            while i < pos
                invariant
                    self.wf(),
                    self.overflow@.len() == 0,
                    self.inline_len < INLINE_RANKS,
                    0 <= i <= pos <= self.inline_len,
                    forall|k: int| 0 <= k < i ==> next@[k] == self.inline@[k],
                    forall|k: int| i <= k < INLINE_RANKS ==> next@[k] == 0,
                decreases pos - i,
            {
                next[i] = self.inline[i];
                i += 1;
            }
            next[pos] = rank;
            let mut j: usize = pos;
            while j < self.inline_len
                invariant
                    self.wf(),
                    self.overflow@.len() == 0,
                    self.inline_len < INLINE_RANKS,
                    pos <= j <= self.inline_len,
                    forall|k: int| 0 <= k < pos ==> next@[k] == self.inline@[k],
                    next@[pos as int] == rank,
                    forall|k: int| pos < k <= j ==> next@[k] == self.inline@[k - 1],
                    forall|k: int| j + 1 <= k < INLINE_RANKS ==> next@[k] == 0,
                decreases self.inline_len - j,
            {
                next[j + 1] = self.inline[j];
                j += 1;
            }
            self.inline = next;
            self.inline_len = self.inline_len + 1;
            proof {
                lemma_sorted_insert_set(old(self).seq_view(), self.seq_view(), pos as int, rank);
            }
            return true;
        }
        let mut out: Vec<RankId> = Vec::with_capacity(INLINE_RANKS + 1);
        let mut i: usize = 0;
        while i < pos
            invariant
                self.wf(),
                self.overflow@.len() == 0,
                self.inline_len == INLINE_RANKS,
                0 <= i <= pos <= INLINE_RANKS,
                out@.len() == i,
                forall|k: int| 0 <= k < i ==> out@[k] == self.inline@[k],
            decreases pos - i,
        {
            out.push(self.inline[i]);
            i += 1;
        }
        out.push(rank);
        let mut j: usize = pos;
        while j < INLINE_RANKS
            invariant
                self.wf(),
                self.overflow@.len() == 0,
                self.inline_len == INLINE_RANKS,
                pos <= j <= INLINE_RANKS,
                out@.len() == j + 1,
                forall|k: int| 0 <= k < pos ==> out@[k] == self.inline@[k],
                out@[pos as int] == rank,
                forall|k: int| pos < k <= j ==> out@[k] == self.inline@[k - 1],
            decreases INLINE_RANKS - j,
        {
            out.push(self.inline[j]);
            j += 1;
        }
        self.inline = [0, 0, 0, 0, 0, 0, 0, 0];
        self.inline_len = 0;
        self.overflow = out;
        proof {
            lemma_sorted_insert_set(old(self).seq_view(), self.seq_view(), pos as int, rank);
            assert(self.wf());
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
        let n = self.len();
        if n != other.len() {
            proof {
                lemma_sorted_unique_eq_iff_set_eq(self.seq_view(), other.seq_view());
            }
            return false;
        }
        let mut i: usize = 0;
        while i < n
            invariant
                self.wf(),
                other.wf(),
                0 <= i <= n,
                n == self.seq_view().len() && n == other.seq_view().len(),
                forall|k: int| 0 <= k < i ==> self.seq_view()[k] == other.seq_view()[k],
            decreases n - i,
        {
            if self.at(i) != other.at(i) {
                proof {
                    lemma_sorted_unique_eq_iff_set_eq(self.seq_view(), other.seq_view());
                }
                return false;
            }
            i += 1;
        }
        proof {
            assert(self.seq_view() =~= other.seq_view());
            lemma_sorted_unique_eq_iff_set_eq(self.seq_view(), other.seq_view());
        }
        true
    }

    /// Copy preserving `wf()` and `set_view()`, zero heap allocation when `len <= INLINE_RANKS`.
    pub fn clone_set(&self) -> (res: Self)
        requires
            self.wf(),
        ensures
            res.wf(),
            res.seq_view() =~= self.seq_view(),
            res.set_view() =~= self.set_view(),
    {
        if self.overflow.is_empty() {
            let res = Self {
                inline: self.inline,
                inline_len: self.inline_len,
                overflow: Vec::new(),
            };
            proof {
                assert(res.seq_view() =~= self.seq_view());
            }
            res
        } else {
            let out = copy_vec(&self.overflow);
            let res = Self {
                inline: [0; INLINE_RANKS],
                inline_len: 0,
                overflow: out,
            };
            proof {
                assert(res.seq_view() =~= self.seq_view());
            }
            res
        }
    }
}

/// Provenance recorded for each committed generated token (Q1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenOrigin {
    pub request: RequestId,
    pub ranks: RankSet,
}

/// Volatile in-flight step state held by the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveStep {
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
    /// Volatile: whether the engine mounted this request.
    pub mounted: bool,
    /// Volatile: committed position in the engine's context.
    pub ctx_committed: usize,
    /// Volatile: FIFO queue of in-flight steps on the engine.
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
                (#[trigger] self.entries@[i]).0.0 < (#[trigger] self.entries@[j]).0.0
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
                assert(self.entries@[i].0.0 < self.entries@[j].0.0);
            } else {
                assert(self.entries@[j].0.0 < self.entries@[i].0.0);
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
            forall|k: int| 0 <= k < res.0 ==> self.entries@[k].0.0 < request.0,
            res.1 ==> (res.0 as int) < self.entries@.len()
                && self.entries@[res.0 as int].0 == request
                && self.map_view().dom().contains(request)
                && self.map_view()[request] == self.entries@[res.0 as int].1,
            !res.1 ==> !self.map_view().dom().contains(request)
                && ((res.0 as int) < self.entries@.len() ==> request.0 < self.entries@[res.0 as int].0.0),
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.entries.len();
        while lo < hi
            invariant
                self.wf(),
                0 <= lo <= hi <= self.entries@.len(),
                forall|k: int| 0 <= k < lo ==> self.entries@[k].0.0 < request.0,
                forall|k: int| hi <= k < self.entries@.len() ==> request.0 < self.entries@[k].0.0,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let key = self.entries[mid].0;
            if key.0 < request.0 {
                lo = mid + 1;
            } else if key.0 == request.0 {
                proof {
                    self.lemma_map_view_spec();
                }
                return (mid, true);
            } else {
                hi = mid;
            }
        }
        proof {
            self.lemma_map_view_spec();
            assert(!self.map_view().dom().contains(request)) by {
                if self.map_view().dom().contains(request) {
                    let k = choose|k: int| 0 <= k < self.entries@.len() && self.entries@[k].0 == request;
                    if k < lo as int {
                        assert(self.entries@[k].0.0 < request.0);
                    } else {
                        assert(request.0 < self.entries@[k].0.0);
                    }
                }
            };
        }
        (lo, false)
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
            forall|k: int| 0 <= k < pos ==> pre.entries@[k].0.0 < request.0,
            pos < pre.entries@.len() ==> request.0 < pre.entries@[pos].0.0,
            post.entries@ =~= pre.entries@.insert(pos, (request, record)),
        ensures
            post.wf(),
    {
        assert forall|a: int, b: int| 0 <= a < b < post.entries@.len() implies
            (#[trigger] post.entries@[a]).0.0 < (#[trigger] post.entries@[b]).0.0
        by {
            if a == pos {
                if b == pos + 1 {
                    assert(post.entries@[b] == pre.entries@[pos]);
                } else {
                    assert(pre.entries@[pos].0.0 < pre.entries@[b - 1].0.0);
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

    /// Inserting a fresh `(request, record)` at sorted position `pos` inserts exactly that entry
    /// into the map view. Hides `wf` and `map_view` to keep the query at default rlimit.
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
        hide(RecordMap::wf);
        hide(RecordMap::map_view);
        pre.lemma_map_view_spec();
        post.lemma_map_view_spec();
        let old_m = pre.map_view();
        let new_m = post.map_view();
        let target = old_m.insert(request, record);
        assert forall|id: RequestId| new_m.dom().contains(id) implies
            target.dom().contains(id) && new_m[id] == target[id]
        by {
            let k = choose|k: int| 0 <= k < post.entries@.len() && post.entries@[k].0 == id;
            if k == pos {
                assert(id == request);
                assert(new_m[id] == record);
            } else {
                let ok = if k < pos { k } else { k - 1 };
                assert(post.entries@[k] == pre.entries@[ok]);
                assert(old_m.dom().contains(id));
                assert(id != request);
                assert(new_m[id] == old_m[id]);
            }
        };
        assert forall|id: RequestId| target.dom().contains(id) implies new_m.dom().contains(id) by {
            if id == request {
                assert(post.entries@[pos].0 == request);
            } else {
                let ok = choose|ok: int| 0 <= ok < pre.entries@.len() && pre.entries@[ok].0 == id;
                let nk = if ok < pos { ok } else { ok + 1 };
                assert(post.entries@[nk] == pre.entries@[ok]);
            }
        };
        assert(new_m =~= target);
    }

    /// Inserts a fresh `(request, record)` at sorted position `pos`.
    fn insert_at(&mut self, pos: usize, request: RequestId, record: RequestRecord)
        requires
            old(self).wf(),
            pos <= old(self).entries@.len(),
            !old(self).map_view().dom().contains(request),
            forall|k: int| 0 <= k < pos ==> old(self).entries@[k].0.0 < request.0,
            (pos as int) < old(self).entries@.len() ==> request.0 < old(self).entries@[pos as int].0.0,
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
            (#[trigger] post.entries@[a]).0.0 < (#[trigger] post.entries@[b]).0.0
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
                    assert(pre.entries@[ok].0.0 < pre.entries@[pos].0.0);
                } else {
                    assert(pre.entries@[pos].0.0 < pre.entries@[ok].0.0);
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
            (#[trigger] post.entries@[a]).0.0 < (#[trigger] post.entries@[b]).0.0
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
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
pub enum Input {
    /// Admit a new request with immutable `prompt` (non-empty), `seed` and stop facts (`max_tokens >= 1`).
    Admit {
        request: RequestId,
        prompt: Vec<Token>,
        seed: u64,
        stop: Stop,
    },
    /// Mount running request `request` onto the engine from its durable record.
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
    /// Serving consumes the head committed step, advancing `rec_pos` by `s.committed` and appending
    /// `tokens` (empty when `new_rec_pos < total_len`, or `new_rec_pos - total_len + 1` tokens
    /// when `new_rec_pos >= total_len`).
    RecordCommitTokens {
        request: RequestId,
        tokens: Vec<Token>,
        named_outputs: BTreeMap<String, Vec<u8>>,
    },
    /// Serving records completion of `request`'s final committed step.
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
}

/// Every action emitted by [`Requests`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    Admitted {
        request: RequestId,
        pending: usize,
    },
    Mounted {
        request: RequestId,
        resume_pos: usize,
    },
    /// A cached prefix of the record was committed: the record reached `pos`.
    Mapped {
        request: RequestId,
        pos: usize,
    },
    Launched {
        request: RequestId,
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
    },
    Finished {
        request: RequestId,
        pos: usize,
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
    },
    /// An ended record left the machine.
    Forgotten {
        request: RequestId,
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
        if self.overflow.is_empty() {
            self.inline[..self.inline_len].iter()
        } else {
            self.overflow.iter()
        }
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

    /// Verifies invariants Q1–Q3 and Q5 and multi-in-flight step queue invariants on the current
    /// state.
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
            if rec.stop.max_tokens == 0 {
                return Err(format!("request {id} has max_tokens == 0 (Q5)"));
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
                && let Some(i) =
                    (0..rec.generated.len()).find(|&i| stops_at(&rec.stop, i + 1, rec.generated[i]))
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
