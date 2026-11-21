//! The scheduler and executor protocol: the bookkeeping of the single step loop.
//!
//! Each step the active schedule package answers who computes how many tokens on which group
//! (`Schedule::pick`). [`Scheduler`] holds the facts that answer is about (which requests run,
//! how many tokens each has waiting, which groups are free, the step's budget) and validates every
//! value before anything changes, with zero `Phase`, `Variant`, or modality names.
//!
//! | Check | Fault | What it protects |
//! | --- | --- | --- |
//! | The group exists and runs no batch | `NoGroup` | A group's ranks take one batch at a time, in one order |
//! | The request runs and has no step in flight | `NoRequest` | A step writes only its own request's private positions |
//! | The work computes a token | `NoTokens` | A launched batch makes progress |
//! | No more tokens than the request has waiting | `BeyondPending` | Positions are added only for tokens the model said wait |
//! | A request appears once in a step | `Twice` | One writer of a private block |
//! | Within the step's budget | `BeyondBudget` | The shapes the runner prepared hold the batch |
//! | A ready request is not passed over beyond the bound | `Stalled` | Every request ends |
//!
//! [`Executor`] implements the group job/stamp/completed-word protocol of `KvExecutor.tla`
//! (guarantees A1–A4 / X1–X4 to the buffer pool).
//!
//! Both [`Scheduler`] and [`Executor`] are verified in place by Verus against 1-to-1 TLA+ action
//! specifications (`KvScheduler.tla` and `KvExecutor.tla`) with zero `assume`, `admit`, or
//! `external_body`.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::fault::{Fault, GroupId, RequestId};
use crate::machine::Machine;

verus! {

// ---------------------------------------------------------------------------
// Fast, zero-allocation (for N <= 256) verified index bitset
// ---------------------------------------------------------------------------

/// O(1) in-place verified element extraction/replacement in a `Vec<T>` without reallocation.
fn vec_replace<T>(v: &mut Vec<T>, idx: usize, val: T) -> (old_val: T)
    requires
        idx < old(v)@.len(),
    ensures
        old_val == old(v)@[idx as int],
        final(v)@ =~= old(v)@.update(idx as int, val),
{
    let mut slot = val;
    v.set_and_swap(idx, &mut slot);
    slot
}

/// Bit predicate for one `u64` word.
spec fn bit_is_set(word: u64, bit: int) -> bool {
    0 <= bit < 64 && ((word >> (bit as u64)) & 1u64) != 0u64
}

proof fn lemma_bit_zero()
    ensures
        forall|b: int| 0 <= b < 64 ==> !bit_is_set(0u64, b),
{
    assert forall|b: int| 0 <= b < 64 implies !bit_is_set(0u64, b) by {
        let bu = b as u64;
        assert(((0u64 >> bu) & 1u64) == 0u64) by (bit_vector)
            requires bu < 64u64;
    };
}

proof fn lemma_bit_test(word: u64, bit: u64)
    requires
        bit < 64u64,
    ensures
        ((word & (1u64 << bit)) != 0u64) <==> bit_is_set(word, bit as int),
{
    assert(((word & (1u64 << bit)) != 0u64) <==> (((word >> bit) & 1u64) != 0u64))
        by (bit_vector)
        requires bit < 64u64;
}

proof fn lemma_bit_set(word: u64, bit: u64)
    requires
        bit < 64u64,
    ensures
        bit_is_set(word | (1u64 << bit), bit as int),
        forall|other: int| 0 <= other < 64 && other != bit as int ==>
            bit_is_set(word | (1u64 << bit), other) == bit_is_set(word, other),
{
    assert((((word | (1u64 << bit)) >> bit) & 1u64) != 0u64) by (bit_vector)
        requires bit < 64u64;
    assert forall|other: int| 0 <= other < 64 && other != bit as int implies
        bit_is_set(word | (1u64 << bit), other) == bit_is_set(word, other)
    by {
        let ou = other as u64;
        assert((((word | (1u64 << bit)) >> ou) & 1u64) == ((word >> ou) & 1u64))
            by (bit_vector)
            requires bit < 64u64, ou < 64u64, ou != bit;
    };
}

/// Compact O(1) index set over `0..len`: stack-only 256-bit mask for `len <= 256` (zero heap
/// allocations on the hot scheduling path), overflowing cleanly to `Vec<bool>` beyond 256.
struct IndexSet {
    w0: u64,
    w1: u64,
    w2: u64,
    w3: u64,
    extra: Vec<bool>,
    _len: Ghost<usize>,
}

impl IndexSet {
    closed spec fn wf(&self) -> bool {
        if self._len@ <= 256 {
            self.extra@.len() == 0
        } else {
            self.extra@.len() == self._len@ - 256
        }
    }

    closed spec fn len_spec(&self) -> int {
        self._len@ as int
    }

    #[verifier::opaque]
    closed spec fn has(&self, idx: int) -> bool {
        if 0 <= idx < 64 {
            bit_is_set(self.w0, idx)
        } else if 64 <= idx < 128 {
            bit_is_set(self.w1, idx - 64)
        } else if 128 <= idx < 192 {
            bit_is_set(self.w2, idx - 128)
        } else if 192 <= idx < 256 {
            bit_is_set(self.w3, idx - 192)
        } else if 256 <= idx < self._len@ as int {
            self.extra@[idx - 256]
        } else {
            false
        }
    }

    fn new(len: usize) -> (res: Self)
        ensures
            res.wf(),
            res.len_spec() == len as int,
            forall|i: int| 0 <= i < len as int ==> !(#[trigger] res.has(i)),
    {
        let mut extra: Vec<bool> = Vec::new();
        if len > 256 {
            let need = len - 256;
            extra.reserve(need);
            let mut k: usize = 0;
            while k < need
                invariant
                    k <= need,
                    need == len - 256,
                    extra@.len() == k,
                    forall|j: int| 0 <= j < k ==> !extra@[j],
                decreases need - k,
            {
                extra.push(false);
                k += 1;
            }
        }
        let res = Self {
            w0: 0,
            w1: 0,
            w2: 0,
            w3: 0,
            extra,
            _len: Ghost(len),
        };
        proof {
            reveal(IndexSet::has);
            lemma_bit_zero();
        }
        res
    }

    fn contains(&self, idx: usize) -> (res: bool)
        requires
            self.wf(),
            idx < self.len_spec(),
        ensures
            res <==> self.has(idx as int),
    {
        proof {
            reveal(IndexSet::has);
        }
        if idx < 64 {
            let b = idx as u64;
            proof { lemma_bit_test(self.w0, b); }
            (self.w0 & (1u64 << b)) != 0u64
        } else if idx < 128 {
            let b = (idx - 64) as u64;
            proof { lemma_bit_test(self.w1, b); }
            (self.w1 & (1u64 << b)) != 0u64
        } else if idx < 192 {
            let b = (idx - 128) as u64;
            proof { lemma_bit_test(self.w2, b); }
            (self.w2 & (1u64 << b)) != 0u64
        } else if idx < 256 {
            let b = (idx - 192) as u64;
            proof { lemma_bit_test(self.w3, b); }
            (self.w3 & (1u64 << b)) != 0u64
        } else {
            self.extra[idx - 256]
        }
    }

    /// Inserts `idx` and returns `true` iff it was not already present.
    fn insert(&mut self, idx: usize) -> (inserted: bool)
        requires
            old(self).wf(),
            idx < old(self).len_spec(),
        ensures
            final(self).wf(),
            final(self).len_spec() == old(self).len_spec(),
            inserted <==> !old(self).has(idx as int),
            final(self).has(idx as int),
            forall|j: int| 0 <= j < old(self).len_spec() && j != idx as int ==>
                (#[trigger] final(self).has(j)) == old(self).has(j),
    {
        proof {
            reveal(IndexSet::has);
        }
        if idx < 64 {
            let b = idx as u64;
            let mask = 1u64 << b;
            proof { lemma_bit_test(self.w0, b); }
            if (self.w0 & mask) != 0u64 {
                return false;
            }
            proof { lemma_bit_set(self.w0, b); }
            self.w0 = self.w0 | mask;
            true
        } else if idx < 128 {
            let b = (idx - 64) as u64;
            let mask = 1u64 << b;
            proof { lemma_bit_test(self.w1, b); }
            if (self.w1 & mask) != 0u64 {
                return false;
            }
            proof { lemma_bit_set(self.w1, b); }
            self.w1 = self.w1 | mask;
            true
        } else if idx < 192 {
            let b = (idx - 128) as u64;
            let mask = 1u64 << b;
            proof { lemma_bit_test(self.w2, b); }
            if (self.w2 & mask) != 0u64 {
                return false;
            }
            proof { lemma_bit_set(self.w2, b); }
            self.w2 = self.w2 | mask;
            true
        } else if idx < 256 {
            let b = (idx - 192) as u64;
            let mask = 1u64 << b;
            proof { lemma_bit_test(self.w3, b); }
            if (self.w3 & mask) != 0u64 {
                return false;
            }
            proof { lemma_bit_set(self.w3, b); }
            self.w3 = self.w3 | mask;
            true
        } else {
            let off = idx - 256;
            if self.extra[off] {
                return false;
            }
            self.extra.set(off, true);
            true
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduler types and 1-to-1 KvScheduler.tla specification
// ---------------------------------------------------------------------------

/// How many tokens one request computes in a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    pub request: RequestId,
    pub tokens: u32,
}

/// One group's work in a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub group: GroupId,
    pub work: Vec<Work>,
}

/// A step's capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub tokens: u32,
    pub requests: u32,
    /// Maximum concurrent in-flight batches per group (and in-flight steps per request).
    /// `1` gives strict single-batch execution; `> 1` enables overlapped pipelining.
    pub queue_depth: u32,
}

/// What reaches [`Scheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// The request records admitted a request; `Model::next` said `pending` tokens wait.
    Arrived { request: RequestId, pending: u32 },
    /// `Model::next` updated the waiting token count for an active request (e.g. after a
    /// step committed newly sampled tokens or draft tokens).
    Demand { request: RequestId, pending: u32 },
    /// What `Schedule::pick` returned for this step, as the package returned it.
    Picked(Vec<Batch>),
    /// The oldest in-flight batch of `group` ended on its ranks.
    Finished { group: GroupId },
    /// Remove a request that was cancelled or ended externally.
    Dropped { request: RequestId },
}

/// What [`Scheduler`] asks to be done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Hand the batch to the group's executor.
    Launch(Batch),
    /// The request computed every token it had waiting and has no steps left in flight.
    Ended(RequestId),
    /// The schedule in effect is at fault; the registry unregisters it.
    Fault(Fault),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Request {
    /// Tokens waiting, as `Model::next` said.
    pending: u32,
    /// The group computing this request's in-flight step(s), while `in_flight > 0`.
    group: Option<GroupId>,
    /// Number of in-flight batches on `group` that currently include this request.
    in_flight: u32,
    /// Steps in a row in which the request was ready, a group was free, and the schedule gave it
    /// no token.
    idle: u32,
}

/// Whether request `id` appears in batch-member slice `v`.
pub open spec fn spec_vec_contains(v: Seq<RequestId>, id: RequestId) -> bool {
    exists|k: int| 0 <= k < v.len() && v[k] == id
}

/// Number of in-flight batches in FIFO queue `q` that include `id`.
pub open spec fn spec_queue_count(q: Seq<Vec<RequestId>>, id: RequestId) -> nat
    decreases q.len(),
{
    if q.len() == 0 {
        0
    } else {
        spec_queue_count(q.drop_last(), id)
            + if spec_vec_contains(q.last()@, id) { 1nat } else { 0nat }
    }
}

proof fn lemma_queue_count_le_len(q: Seq<Vec<RequestId>>, id: RequestId)
    ensures
        spec_queue_count(q, id) <= q.len(),
    decreases q.len(),
{
    if q.len() > 0 {
        lemma_queue_count_le_len(q.drop_last(), id);
    }
}

proof fn lemma_queue_count_zero_iff(q: Seq<Vec<RequestId>>, id: RequestId)
    ensures
        (spec_queue_count(q, id) == 0) <==>
            (forall|bi: int| 0 <= bi < q.len() ==> !spec_vec_contains(q[bi]@, id)),
    decreases q.len(),
{
    if q.len() > 0 {
        let pre = q.drop_last();
        lemma_queue_count_zero_iff(pre, id);
        if spec_queue_count(q, id) == 0 {
            assert(spec_queue_count(pre, id) == 0);
            assert(!spec_vec_contains(q.last()@, id));
            assert forall|bi: int| 0 <= bi < q.len() implies !spec_vec_contains(q[bi]@, id) by {
                if bi < pre.len() {
                    assert(pre[bi] == q[bi]);
                } else {
                    assert(q[bi] == q.last());
                }
            };
        }
        if forall|bi: int| 0 <= bi < q.len() ==> !spec_vec_contains(q[bi]@, id) {
            assert(!spec_vec_contains(q[q.len() - 1]@, id));
            assert forall|bi: int| 0 <= bi < pre.len() implies !spec_vec_contains(pre[bi]@, id) by {
                assert(pre[bi] == q[bi]);
            };
        }
    }
}

proof fn lemma_queue_count_pop(q: Seq<Vec<RequestId>>, id: RequestId)
    requires
        q.len() > 0,
    ensures
        spec_queue_count(q, id)
            == (if spec_vec_contains(q[0]@, id) { 1nat } else { 0nat })
                + spec_queue_count(q.subrange(1, q.len() as int), id),
    decreases q.len(),
{
    let tail = q.subrange(1, q.len() as int);
    if q.len() == 1 {
        assert(q.drop_last() =~= Seq::<Vec<RequestId>>::empty());
        assert(tail =~= Seq::<Vec<RequestId>>::empty());
        assert(q.last() == q[0]);
    } else {
        let pre = q.drop_last();
        lemma_queue_count_pop(pre, id);
        assert(pre[0] == q[0]);
        assert(tail.drop_last() =~= pre.subrange(1, pre.len() as int));
        assert(tail.last() == q.last());
    }
}

fn vec_contains_req(v: &Vec<RequestId>, id: RequestId) -> (res: bool)
    ensures
        res <==> spec_vec_contains(v@, id),
{
    let n = v.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != id,
        decreases n - i,
    {
        if v[i] == id {
            return true;
        }
        i += 1;
    }
    false
}

fn extract_work_ids(work: &Vec<Work>) -> (res: Vec<RequestId>)
    ensures
        res@.len() == work@.len(),
        forall|k: int| 0 <= k < work@.len() ==> res@[k] == work@[k].request,
        forall|id: RequestId|
            spec_vec_contains(res@, id) <==>
                (exists|wi: int| 0 <= wi < work@.len() && work@[wi].request == id),
{
    let n = work.len();
    let mut out: Vec<RequestId> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == work@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == work@[k].request,
        decreases n - i,
    {
        out.push(work[i].request);
        i += 1;
    }
    proof {
        assert forall|id: RequestId|
            spec_vec_contains(out@, id) <==>
                (exists|wi: int| 0 <= wi < work@.len() && work@[wi].request == id)
        by {
            if spec_vec_contains(out@, id) {
                let k = choose|k: int| 0 <= k < out@.len() && out@[k] == id;
                assert(work@[k].request == id);
            }
            if exists|wi: int| 0 <= wi < work@.len() && work@[wi].request == id {
                let wi = choose|wi: int| 0 <= wi < work@.len() && work@[wi].request == id;
                assert(out@[wi] == id);
            }
        };
    }
    out
}

fn filter_out_req_id(src: &Vec<RequestId>, drop_id: RequestId) -> (dst: Vec<RequestId>)
    ensures
        forall|k: int| 0 <= k < dst@.len() ==>
            dst@[k] != drop_id && spec_vec_contains(src@, dst@[k]),
        !spec_vec_contains(dst@, drop_id),
        forall|other: RequestId| other != drop_id ==>
            (spec_vec_contains(dst@, other) <==> spec_vec_contains(src@, other)),
{
    let n = src.len();
    let mut dst: Vec<RequestId> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            forall|k: int| 0 <= k < dst@.len() ==>
                dst@[k] != drop_id && spec_vec_contains(src@, dst@[k]),
            forall|j: int| 0 <= j < i && src@[j] != drop_id ==> spec_vec_contains(dst@, src@[j]),
        decreases n - i,
    {
        let x = src[i];
        if x != drop_id {
            let ghost prev_dst = dst@;
            dst.push(x);
            proof {
                assert(dst@[prev_dst.len() as int] == x);
                assert forall|j: int| 0 <= j < (i + 1) && src@[j] != drop_id implies
                    spec_vec_contains(dst@, src@[j])
                by {
                    if j == i as int {
                        assert(dst@[prev_dst.len() as int] == src@[j]);
                    } else {
                        let pk = choose|pk: int| 0 <= pk < prev_dst.len() && prev_dst[pk] == src@[j];
                        assert(dst@[pk] == src@[j]);
                    }
                };
            }
        }
        i += 1;
    }
    proof {
        assert forall|other: RequestId| other != drop_id implies
            (spec_vec_contains(dst@, other) <==> spec_vec_contains(src@, other))
        by {
            if spec_vec_contains(dst@, other) {
                let k = choose|k: int| 0 <= k < dst@.len() && dst@[k] == other;
                assert(spec_vec_contains(src@, dst@[k]));
            }
            if spec_vec_contains(src@, other) {
                let j = choose|j: int| 0 <= j < n && src@[j] == other;
                assert(spec_vec_contains(dst@, src@[j]));
            }
        };
    }
    dst
}

proof fn lemma_queue_count_same_membership(
    q1: Seq<Vec<RequestId>>,
    q2: Seq<Vec<RequestId>>,
    id: RequestId,
)
    requires
        q1.len() == q2.len(),
        forall|i: int| 0 <= i < q1.len() ==>
            (spec_vec_contains(q1[i]@, id) <==> spec_vec_contains(q2[i]@, id)),
    ensures
        spec_queue_count(q1, id) == spec_queue_count(q2, id),
    decreases q1.len(),
{
    if q1.len() > 0 {
        let p1 = q1.drop_last();
        let p2 = q2.drop_last();
        assert forall|i: int| 0 <= i < p1.len() implies
            (spec_vec_contains(p1[i]@, id) <==> spec_vec_contains(p2[i]@, id))
        by {
            assert(p1[i] == q1[i]);
            assert(p2[i] == q2[i]);
        };
        lemma_queue_count_same_membership(p1, p2, id);
        assert(q1.last() == q1[q1.len() - 1]);
        assert(q2.last() == q2[q2.len() - 1]);
    }
}

fn strip_req_from_queue(q: &mut Vec<Vec<RequestId>>, drop_id: RequestId)
    ensures
        final(q)@.len() == old(q)@.len(),
        spec_queue_count(final(q)@, drop_id) == 0,
        forall|bi: int, wi: int|
            0 <= bi < final(q)@.len() && 0 <= wi < final(q)@[bi]@.len() ==>
                final(q)@[bi]@[wi] != drop_id && spec_vec_contains(old(q)@[bi]@, final(q)@[bi]@[wi]),
        forall|other: RequestId| other != drop_id ==>
            spec_queue_count(final(q)@, other) == spec_queue_count(old(q)@, other),
{
    let n = q.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == old(q)@.len(),
            q@.len() == n,
            forall|bi: int| i <= bi < n ==> q@[bi] == old(q)@[bi],
            forall|bi: int| 0 <= bi < i ==> {
                &&& !spec_vec_contains(q@[bi]@, drop_id)
                &&& (forall|wi: int| 0 <= wi < q@[bi]@.len() ==>
                    q@[bi]@[wi] != drop_id && spec_vec_contains(old(q)@[bi]@, q@[bi]@[wi]))
                &&& (forall|other: RequestId| other != drop_id ==>
                    (spec_vec_contains(q@[bi]@, other) <==> spec_vec_contains(old(q)@[bi]@, other)))
            },
        decreases n - i,
    {
        let filtered = filter_out_req_id(&q[i], drop_id);
        q.set(i, filtered);
        i += 1;
    }
    proof {
        lemma_queue_count_zero_iff(q@, drop_id);
        assert forall|other: RequestId| other != drop_id implies
            spec_queue_count(q@, other) == spec_queue_count(old(q)@, other)
        by {
            lemma_queue_count_same_membership(q@, old(q)@, other);
        };
    }
}

/// Saturating increment of a `u32` counter (watchdog `IncIdle`).
pub open spec fn spec_sat_inc_u32(v: u32) -> u32 {
    if v < u32::MAX {
        (v + 1) as u32
    } else {
        u32::MAX
    }
}

/// Sum of tokens across one batch's `work` sequence.
pub open spec fn spec_batch_tokens(work: Seq<Work>) -> int
    decreases work.len(),
{
    if work.len() == 0 {
        0
    } else {
        spec_batch_tokens(work.drop_last()) + work.last().tokens as int
    }
}

/// Total tokens across all batches in a picked answer.
pub open spec fn spec_total_tokens(batches: Seq<Batch>) -> int
    decreases batches.len(),
{
    if batches.len() == 0 {
        0
    } else {
        spec_total_tokens(batches.drop_last()) + spec_batch_tokens(batches.last().work@)
    }
}

/// Total work entries (requests) across all batches in a picked answer.
pub open spec fn spec_total_requests(batches: Seq<Batch>) -> int
    decreases batches.len(),
{
    if batches.len() == 0 {
        0
    } else {
        spec_total_requests(batches.drop_last()) + batches.last().work@.len()
    }
}

/// Whether `batches` contains any work item naming `req`.
pub open spec fn spec_batches_mention(batches: Seq<Batch>, req: RequestId) -> bool {
    exists|bi: int, wi: int|
        0 <= bi < batches.len()
        && 0 <= wi < batches[bi].work@.len()
        && batches[bi].work@[wi].request == req
}

/// Whether `batches` contains a non-empty batch targeting `group`.
pub open spec fn spec_batches_launch_group(batches: Seq<Batch>, group: GroupId) -> bool {
    exists|bi: int|
        0 <= bi < batches.len()
        && batches[bi].group == group
        && batches[bi].work@.len() > 0
}

/// Sequence of `Output::Launch(b)` emitted for non-empty batches in `batches`.
pub open spec fn spec_launch_outputs(batches: Seq<Batch>) -> Seq<Output>
    decreases batches.len(),
{
    if batches.len() == 0 {
        Seq::empty()
    } else {
        let prefix = spec_launch_outputs(batches.drop_last());
        let last = batches.last();
        if last.work@.len() == 0 {
            prefix
        } else {
            prefix.push(Output::Launch(last))
        }
    }
}

/// Strictly ascending key order invariant for a `Vec<(RequestId, Request)>`.
spec fn reqs_sorted(entries: Seq<(RequestId, Request)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < entries.len() ==> entries[i].0 < entries[j].0
}

/// Abstract map view of sorted `(RequestId, Request)` entries.
spec fn reqs_to_map(entries: Seq<(RequestId, Request)>) -> Map<RequestId, Request> {
    Map::new(
        entries.map_values(|p: (RequestId, Request)| p.0).to_set(),
        |id: RequestId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

proof fn lemma_reqs_map_at(entries: Seq<(RequestId, Request)>, idx: int)
    requires
        reqs_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        reqs_to_map(entries).dom().contains(entries[idx].0),
        reqs_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (RequestId, Request)| p.0)[idx] == id);
    assert(reqs_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_reqs_dom_index(entries: Seq<(RequestId, Request)>, id: RequestId)
    requires
        reqs_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (RequestId, Request)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

proof fn lemma_reqs_map_absent(entries: Seq<(RequestId, Request)>, id: RequestId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !reqs_to_map(entries).dom().contains(id),
{
}

/// The scheduler of one data-parallel rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scheduler {
    budget: Budget,
    /// The steps in a row a ready request may be passed over: the stall bound.
    stall: u32,
    /// Active requests stored strictly ascending by `RequestId` for O(log N) lookup and
    /// deterministic ascending iteration matching `BTreeMap<RequestId, Request>`.
    requests: Vec<(RequestId, Request)>,
    /// Per group, number of batches currently in flight (`0 <= running[g] <= budget.queue_depth`).
    running: Vec<u32>,
    /// Per group, FIFO queue of request IDs in each in-flight batch (`len == running[g]`).
    group_batches: Vec<Vec<Vec<RequestId>>>,
    outputs: FifoQueue<Output>,
}

impl Scheduler {
    /// Abstract map from active `RequestId` to `(pending, group, in_flight, idle)`.
    pub closed spec fn spec_requests_map(&self) -> Map<RequestId, (u32, Option<GroupId>, u32, u32)> {
        Map::new(
            reqs_to_map(self.requests@).dom(),
            |id: RequestId| {
                let r = reqs_to_map(self.requests@)[id];
                (r.pending, r.group, r.in_flight, r.idle)
            },
        )
    }

    closed spec fn spec_req_map(&self) -> Map<RequestId, Request> {
        reqs_to_map(self.requests@)
    }

    /// In-flight batch counts per group.
    pub closed spec fn spec_running(&self) -> Seq<u32> {
        self.running@
    }

    /// FIFO queues of in-flight batch request-ID lists per group.
    pub closed spec fn spec_group_batches(&self) -> Seq<Vec<Vec<RequestId>>> {
        self.group_batches@
    }

    /// Configured budget.
    pub closed spec fn spec_budget(&self) -> Budget {
        self.budget
    }

    /// Configured stall bound.
    pub closed spec fn spec_stall(&self) -> u32 {
        self.stall
    }

    /// Queued outputs in FIFO order.
    pub closed spec fn spec_outputs(&self) -> Seq<Output> {
        self.outputs.view()
    }

    /// Whether `group` exists and has capacity for another batch (`running[group] < queue_depth`).
    pub open spec fn spec_group_free(&self, group: GroupId) -> bool {
        (group as int) < self.spec_running().len()
            && self.spec_running()[group as int] < self.spec_budget().queue_depth
    }

    /// Whether at least one group has capacity for another batch.
    pub open spec fn spec_any_group_free(&self) -> bool {
        exists|g: int| 0 <= g < self.spec_running().len()
            && self.spec_running()[g] < self.spec_budget().queue_depth
    }

    /// Whether `request` is active, idle (`in_flight == 0`), and has `pending > 0`.
    pub open spec fn spec_ready(&self, request: RequestId) -> bool {
        self.spec_requests_map().dom().contains(request)
        && self.spec_requests_map()[request].0 > 0
        && self.spec_requests_map()[request].2 == 0
    }

    /// Exact validity predicate matching `Scheduler::check` and `KvScheduler.tla`'s `Check`:
    /// - every batch targets a valid, distinct group with `running[g] < queue_depth` (`NoGroup`),
    /// - every work item targets an active request with `in_flight < queue_depth`, pinned to no
    ///   other group (`NoRequest`),
    /// - every work item computes `1..=pending` tokens (`NoTokens`, `BeyondPending`),
    /// - every request appears at most once across all batches (`Twice`),
    /// - total tokens and total requests stay within `budget` (`BeyondBudget`).
    pub open spec fn spec_batches_valid(&self, batches: Seq<Batch>) -> bool {
        &&& forall|bi: int| 0 <= bi < batches.len() ==>
            self.spec_group_free(batches[bi].group)
        &&& forall|bi: int, bj: int|
            0 <= bi < batches.len() && 0 <= bj < batches.len() && bi != bj ==>
                batches[bi].group != batches[bj].group
        &&& forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==> {
                let w = #[trigger] batches[bi].work@[wi];
                &&& self.spec_requests_map().dom().contains(w.request)
                &&& self.spec_requests_map()[w.request].2 < self.spec_budget().queue_depth
                &&& match self.spec_requests_map()[w.request].1 {
                    None => true,
                    Some(rg) => rg == batches[bi].group,
                }
                &&& w.tokens >= 1
                &&& w.tokens <= self.spec_requests_map()[w.request].0
            }
        &&& forall|bi: int, wi: int, bj: int, wj: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len()
            && 0 <= bj < batches.len() && 0 <= wj < batches[bj].work@.len()
            && (bi != bj || wi != wj) ==>
                batches[bi].work@[wi].request != batches[bj].work@[wj].request
        &&& spec_total_tokens(batches) <= self.spec_budget().tokens as int
        &&& spec_total_requests(batches) <= self.spec_budget().requests as int
    }

    /// Inductive invariant of [`Scheduler`]:
    /// - sorted unique request table,
    /// - valid FIFO output queue,
    /// - per-group in-flight counts stay within `budget.queue_depth` and match `group_batches`,
    /// - every queued batch member is an active request,
    /// - S1 isolation: every request's `in_flight` equals its exact count of queued batches in its
    ///   single assigned group (`<= running[g] <= queue_depth`), and `0` in every other group.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.running@.len() <= u32::MAX as int
        &&& self.group_batches@.len() == self.running@.len()
        &&& forall|g: int| 0 <= g < self.running@.len() ==> {
            &&& self.running@[g] <= self.budget.queue_depth
            &&& self.group_batches@[g]@.len() == self.running@[g] as nat
        }
        &&& reqs_sorted(self.requests@)
        &&& forall|g: int, bi: int, wi: int|
            0 <= g < self.group_batches@.len()
            && 0 <= bi < self.group_batches@[g]@.len()
            && 0 <= wi < self.group_batches@[g]@[bi]@.len() ==>
                self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
        &&& forall|i: int| 0 <= i < self.requests@.len() ==> {
            let id = (#[trigger] self.requests@[i]).0;
            let r = self.requests@[i].1;
            match r.group {
                Some(g) => {
                    &&& (g as int) < self.running@.len()
                    &&& r.in_flight >= 1
                    &&& r.in_flight <= self.running@[g as int]
                    &&& r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                    &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                        spec_queue_count(self.group_batches@[g2]@, id) == 0
                }
                None => {
                    &&& r.in_flight == 0
                    &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                        spec_queue_count(self.group_batches@[g2]@, id) == 0
                }
            }
        }
    }

    /// Initial state predicate (`Init` of `Scheduler`).
    pub open spec fn spec_init(s: Scheduler, groups: u32, budget: Budget, stall: u32) -> bool {
        &&& s.spec_budget() == budget
        &&& s.spec_stall() == stall
        &&& s.spec_requests_map() == Map::empty()
        &&& s.spec_running().len() == groups as int
        &&& forall|g: int| 0 <= g < groups as int ==> s.spec_running()[g] == 0
        &&& s.spec_outputs() == Seq::empty()
    }

    /// State-unchanged predicate (excluding output queue).
    pub open spec fn spec_state_unchanged(pre: Scheduler, post: Scheduler) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& post.spec_requests_map() == pre.spec_requests_map()
        &&& post.spec_running() == pre.spec_running()
    }

    /// TLA+ action: `Arrived(request, pending)`.
    pub open spec fn spec_arrived(
        pre: Scheduler,
        post: Scheduler,
        request: RequestId,
        pending: u32,
    ) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& post.spec_running() == pre.spec_running()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& if pre.spec_requests_map().dom().contains(request) {
            post.spec_requests_map() == pre.spec_requests_map()
        } else {
            post.spec_requests_map() == pre.spec_requests_map().insert(request, (pending, None, 0u32, 0u32))
        }
    }

    /// TLA+ action: `Demand(request, pending)`.
    pub open spec fn spec_demand(
        pre: Scheduler,
        post: Scheduler,
        request: RequestId,
        pending: u32,
    ) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& post.spec_running() == pre.spec_running()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& if pre.spec_requests_map().dom().contains(request) {
            let old_r = pre.spec_requests_map()[request];
            post.spec_requests_map() == pre.spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3))
        } else {
            post.spec_requests_map() == pre.spec_requests_map()
        }
    }

    /// TLA+ action: `PickRefused` (invalid schedule answer refused whole, zero state mutation,
    /// single `Output::Fault` appended).
    pub open spec fn spec_picked_refused(
        pre: Scheduler,
        post: Scheduler,
        batches: Seq<Batch>,
    ) -> bool {
        &&& !pre.spec_batches_valid(batches)
        &&& Self::spec_state_unchanged(pre, post)
        &&& exists|fault: Fault| post.spec_outputs() == pre.spec_outputs().push(Output::Fault(fault))
    }

    /// Watchdog post-idle count for request `r` during an accepted `Picked(batches)` step
    /// (`JudgeStall` in `KvScheduler.tla`).
    pub open spec fn spec_next_idle(pre: Scheduler, batches: Seq<Batch>, r: RequestId) -> u32 {
        if pre.spec_any_group_free() && pre.spec_ready(r) {
            if spec_batches_mention(batches, r) {
                0u32
            } else {
                spec_sat_inc_u32(pre.spec_requests_map()[r].3)
            }
        } else {
            pre.spec_requests_map()[r].3
        }
    }

    /// Whether any ready request exceeded `pre.stall` during an accepted `Picked(batches)` step.
    pub open spec fn spec_step_stalled(pre: Scheduler, batches: Seq<Batch>) -> bool {
        pre.spec_any_group_free()
        && exists|r: RequestId|
            pre.spec_ready(r)
            && !spec_batches_mention(batches, r)
            && Self::spec_next_idle(pre, batches, r) > pre.spec_stall()
    }

    /// TLA+ action: `Step` / accepted `Picked(batches)` (`JudgeStall` + `StepLaunchS`/`StepLaunchX`).
    pub open spec fn spec_picked_accepted(
        pre: Scheduler,
        post: Scheduler,
        batches: Seq<Batch>,
    ) -> bool {
        &&& pre.spec_batches_valid(batches)
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& post.spec_running().len() == pre.spec_running().len()
        &&& forall|g: int| 0 <= g < pre.spec_running().len() ==>
            post.spec_running()[g] == (
                if spec_batches_launch_group(batches, g as GroupId) {
                    (pre.spec_running()[g] + 1) as u32
                } else {
                    pre.spec_running()[g]
                }
            )
        &&& post.spec_requests_map().dom() == pre.spec_requests_map().dom()
        &&& forall|r: RequestId| pre.spec_requests_map().dom().contains(r) ==> {
            let old_r = pre.spec_requests_map()[r];
            let new_r = post.spec_requests_map()[r];
            &&& new_r.3 == Self::spec_next_idle(pre, batches, r)
            &&& if spec_batches_mention(batches, r) {
                exists|bi: int, wi: int|
                    0 <= bi < batches.len()
                    && 0 <= wi < batches[bi].work@.len()
                    && batches[bi].work@[wi].request == r
                    && new_r.0 == old_r.0 - batches[bi].work@[wi].tokens
                    && new_r.1 == Some(batches[bi].group)
                    && new_r.2 == old_r.2 + 1
            } else {
                new_r.0 == old_r.0 && new_r.1 == old_r.1 && new_r.2 == old_r.2
            }
        }
        &&& if Self::spec_step_stalled(pre, batches) {
            exists|stalled_req: RequestId, steps: u32|
                pre.spec_ready(stalled_req)
                && !spec_batches_mention(batches, stalled_req)
                && steps == Self::spec_next_idle(pre, batches, stalled_req)
                && steps > pre.spec_stall()
                && post.spec_outputs() == pre.spec_outputs()
                    .push(Output::Fault(Fault::Stalled { request: stalled_req, steps }))
                    + spec_launch_outputs(batches)
        } else {
            post.spec_outputs() == pre.spec_outputs() + spec_launch_outputs(batches)
        }
    }

    /// TLA+ `Step` / `Picked` action (accepted step or refused stuttering step).
    pub open spec fn spec_picked(pre: Scheduler, post: Scheduler, batches: Seq<Batch>) -> bool {
        Self::spec_picked_refused(pre, post, batches)
        || Self::spec_picked_accepted(pre, post, batches)
    }

    /// TLA+ action: `Finished(group)` (`ApplyOutputs` in `KvScheduler.tla`), completing the oldest
    /// in-flight batch of `group`.
    pub open spec fn spec_finished(pre: Scheduler, post: Scheduler, group: GroupId) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& if (group as int) >= pre.spec_running().len() || pre.spec_running()[group as int] == 0 {
            Self::spec_state_unchanged(pre, post)
            && post.spec_outputs() == pre.spec_outputs()
        } else {
            let done_batch = pre.spec_group_batches()[group as int]@[0]@;
            &&& post.spec_running() == pre.spec_running().update(group as int, (pre.spec_running()[group as int] - 1) as u32)
            &&& forall|r: RequestId| post.spec_requests_map().dom().contains(r) <==> (
                pre.spec_requests_map().dom().contains(r)
                && !(pre.spec_requests_map()[r].1 == Some(group)
                    && spec_vec_contains(done_batch, r)
                    && pre.spec_requests_map()[r].2 == 1
                    && pre.spec_requests_map()[r].0 == 0)
            )
            &&& forall|r: RequestId| post.spec_requests_map().dom().contains(r) ==> {
                let old_r = pre.spec_requests_map()[r];
                let new_r = post.spec_requests_map()[r];
                if old_r.1 == Some(group) && spec_vec_contains(done_batch, r) {
                    if old_r.2 == 1 {
                        new_r == (old_r.0, None, 0u32, old_r.3)
                    } else {
                        new_r == (old_r.0, Some(group), (old_r.2 - 1) as u32, old_r.3)
                    }
                } else {
                    new_r == old_r
                }
            }
            &&& pre.spec_outputs().len() <= post.spec_outputs().len()
            &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int) == pre.spec_outputs()
            &&& forall|k: int| pre.spec_outputs().len() <= k < post.spec_outputs().len() ==>
                match #[trigger] post.spec_outputs()[k] {
                    Output::Ended(r) =>
                        pre.spec_requests_map().dom().contains(r)
                        && pre.spec_requests_map()[r].1 == Some(group)
                        && spec_vec_contains(done_batch, r)
                        && pre.spec_requests_map()[r].2 == 1
                        && pre.spec_requests_map()[r].0 == 0,
                    _ => false,
                }
        }
    }

    /// TLA+ action: `Dropped(request)`.
    pub open spec fn spec_dropped(pre: Scheduler, post: Scheduler, request: RequestId) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
        &&& post.spec_running() == pre.spec_running()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& post.spec_requests_map() == pre.spec_requests_map().remove(request)
    }

    /// Next-state relation of [`Scheduler`] (`KvScheduler.tla` `Next` projection).
    pub open spec fn spec_sched_next(pre: Scheduler, post: Scheduler, input: Input) -> bool {
        match input {
            Input::Arrived { request, pending } => Self::spec_arrived(pre, post, request, pending),
            Input::Demand { request, pending } => Self::spec_demand(pre, post, request, pending),
            Input::Picked(batches) => Self::spec_picked(pre, post, batches@),
            Input::Finished { group } => Self::spec_finished(pre, post, group),
            Input::Dropped { request } => Self::spec_dropped(pre, post, request),
        }
    }

    /// A scheduler of `groups` free groups.
    pub fn new(groups: u32, budget: Budget, stall: u32) -> (res: Self)
        ensures
            res.inv(),
            Self::spec_init(res, groups, budget, stall),
    {
        let n = groups as usize;
        let mut running: Vec<u32> = Vec::with_capacity(n);
        let mut group_batches: Vec<Vec<Vec<RequestId>>> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == groups as usize,
                running@.len() == i,
                group_batches@.len() == i,
                forall|g: int| 0 <= g < i ==> running@[g] == 0 && group_batches@[g]@.len() == 0,
            decreases n - i,
        {
            running.push(0);
            group_batches.push(Vec::new());
            i += 1;
        }
        let res = Self {
            budget,
            stall,
            requests: Vec::new(),
            running,
            group_batches,
            outputs: FifoQueue::new(),
        };
        proof {
            assert(res.spec_requests_map() =~= Map::empty());
            assert forall|g: int| 0 <= g < res.running@.len() implies {
                &&& res.running@[g] <= res.budget.queue_depth
                &&& res.group_batches@[g]@.len() == res.running@[g] as nat
            } by {
                assert(res.running@[g] == 0);
                assert(res.group_batches@[g]@.len() == 0);
            };
            assert forall|g: int, bi: int, wi: int|
                0 <= g < res.group_batches@.len()
                && 0 <= bi < res.group_batches@[g]@.len()
                && 0 <= wi < res.group_batches@[g]@[bi]@.len()
                implies res.spec_req_map().dom().contains(#[trigger] res.group_batches@[g]@[bi]@[wi])
            by {
                assert(res.running@[g] == 0);
                assert(res.group_batches@[g]@.len() == 0);
            };
        }
        res
    }

    /// Configured per-step capacity budget.
    pub fn budget(&self) -> (res: Budget)
        ensures
            res == self.spec_budget(),
    {
        self.budget
    }

    /// Number of groups managed by this scheduler.
    pub fn groups(&self) -> (res: u32)
        requires
            self.inv(),
        ensures
            res as int == self.spec_running().len(),
    {
        self.running.len() as u32
    }

    /// Whether `group` has capacity to accept another batch (`running[group] < queue_depth`).
    pub fn is_group_free(&self, group: GroupId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_group_free(group),
    {
        let idx = group as usize;
        idx < self.running.len() && self.running[idx] < self.budget.queue_depth
    }

    /// Number of batches currently in flight on `group` (`0` if `group` is out of range).
    pub fn group_in_flight(&self, group: GroupId) -> (res: u32)
        requires
            self.inv(),
        ensures
            (group as int) < self.spec_running().len() ==> res == self.spec_running()[group as int],
            (group as int) >= self.spec_running().len() ==> res == 0,
    {
        let idx = group as usize;
        if idx < self.running.len() {
            self.running[idx]
        } else {
            0
        }
    }

    /// Number of steps currently in flight for `request` (`0` if absent or idle).
    pub fn request_in_flight(&self, request: RequestId) -> (res: u32)
        requires
            self.inv(),
        ensures
            self.spec_requests_map().dom().contains(request) ==> res == self.spec_requests_map()[request].2,
            !self.spec_requests_map().dom().contains(request) ==> res == 0,
    {
        match self.search_request(request) {
            Ok(idx) => self.requests[idx].1.in_flight,
            Err(_) => 0,
        }
    }

    /// Binary search over sorted `self.requests` returning either `Ok(idx)` where
    /// `requests[idx].0 == id` or `Err(pos)` where `id` should be inserted to preserve sortedness.
    fn search_request(&self, id: RequestId) -> (res: Result<usize, usize>)
        requires
            reqs_sorted(self.requests@),
        ensures
            match res {
                Ok(idx) => {
                    &&& idx < self.requests@.len()
                    &&& self.requests@[idx as int].0 == id
                    &&& self.spec_requests_map().dom().contains(id)
                    &&& self.spec_req_map()[id] == self.requests@[idx as int].1
                }
                Err(pos) => {
                    &&& pos <= self.requests@.len()
                    &&& forall|i: int| 0 <= i < pos ==> self.requests@[i].0 < id
                    &&& forall|i: int| pos <= i < self.requests@.len() ==> id < self.requests@[i].0
                    &&& !self.spec_requests_map().dom().contains(id)
                }
            }
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.requests.len();
        while lo < hi
            invariant
                lo <= hi <= self.requests@.len(),
                reqs_sorted(self.requests@),
                forall|i: int| 0 <= i < lo ==> self.requests@[i].0 < id,
                forall|i: int| hi <= i < self.requests@.len() ==> id < self.requests@[i].0,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let key = self.requests[mid].0;
            if key < id {
                lo = mid + 1;
            } else if key > id {
                hi = mid;
            } else {
                proof {
                    lemma_reqs_map_at(self.requests@, mid as int);
                }
                return Ok(mid);
            }
        }
        proof {
            assert forall|i: int| 0 <= i < self.requests@.len() implies self.requests@[i].0 != id by {
                if i < lo {
                    assert(self.requests@[i].0 < id);
                } else {
                    assert(id < self.requests@[i].0);
                }
            };
            lemma_reqs_map_absent(self.requests@, id);
        }
        Err(lo)
    }

    /// O(1) hinted lookup with O(log N) binary-search fallback.
    fn find_request_hint(&self, id: RequestId, hint: usize) -> (res: Option<usize>)
        requires
            reqs_sorted(self.requests@),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.requests@.len()
                    &&& self.requests@[idx as int].0 == id
                    &&& self.spec_requests_map().dom().contains(id)
                    &&& self.spec_req_map()[id] == self.requests@[idx as int].1
                }
                None => !self.spec_requests_map().dom().contains(id),
            }
    {
        if hint < self.requests.len() && self.requests[hint].0 == id {
            proof {
                lemma_reqs_map_at(self.requests@, hint as int);
            }
            return Some(hint);
        }
        match self.search_request(id) {
            Ok(idx) => Some(idx),
            Err(_) => None,
        }
    }

    /// Remaining pending tokens for `request`, if present.
    pub fn pending(&self, request: RequestId) -> (res: Option<u32>)
        requires
            self.inv(),
        ensures
            match res {
                Some(p) => self.spec_requests_map().dom().contains(request)
                    && self.spec_requests_map()[request].0 == p,
                None => !self.spec_requests_map().dom().contains(request),
            }
    {
        match self.search_request(request) {
            Ok(idx) => Some(self.requests[idx].1.pending),
            Err(_) => None,
        }
    }

    /// Whether a request is ready for a step: what a schedule's view states as its demand.
    pub fn is_ready(&self, request: RequestId) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_ready(request),
    {
        match self.search_request(request) {
            Ok(idx) => {
                let r = &self.requests[idx].1;
                r.pending > 0 && r.in_flight == 0
            }
            Err(_) => false,
        }
    }

    /// Single-pass validation returning the bitset of marked request indices on success.
    /// Zero heap allocations when `groups <= 256` and `requests <= 256`.
    fn check_and_mark(&self, batches: &[Batch]) -> (res: Result<IndexSet, Fault>)
        requires
            self.inv(),
        ensures
            res.is_ok() <==> self.spec_batches_valid(batches@),
            match res {
                Ok(seen) => {
                    &&& seen.wf()
                    &&& seen.len_spec() == self.requests@.len()
                    &&& forall|idx: int| 0 <= idx < self.requests@.len() ==>
                        ((#[trigger] seen.has(idx)) <==> spec_batches_mention(batches@, self.requests@[idx].0))
                }
                Err(_) => true,
            }
    {
        let mut seen_groups = IndexSet::new(self.running.len());
        let mut seen_requests = IndexSet::new(self.requests.len());
        let mut tokens: u64 = 0;
        let mut tokens_overflow: bool = false;
        let mut req_count: usize = 0;
        let mut hint: usize = 0;

        proof {
            assert(batches@.subrange(0, 0).len() == 0);
        }

        let mut bi: usize = 0;
        while bi < batches.len()
            invariant
                self.inv(),
                bi <= batches@.len(),
                seen_groups.wf(),
                seen_groups.len_spec() == self.running@.len(),
                seen_requests.wf(),
                seen_requests.len_spec() == self.requests@.len(),
                forall|g: int| 0 <= g < self.running@.len() ==>
                    ((#[trigger] seen_groups.has(g)) <==> exists|pb: int| 0 <= pb < bi && batches@[pb].group as int == g),
                forall|pb: int| 0 <= pb < bi ==> self.spec_group_free(batches@[pb].group),
                forall|pb1: int, pb2: int| 0 <= pb1 < bi && 0 <= pb2 < bi && pb1 != pb2 ==>
                    batches@[pb1].group != batches@[pb2].group,
                forall|idx: int| 0 <= idx < self.requests@.len() ==>
                    ((#[trigger] seen_requests.has(idx)) <==> spec_batches_mention(batches@.subrange(0, bi as int), self.requests@[idx].0)),
                forall|pb: int, pw: int|
                    0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                        let w = #[trigger] batches@[pb].work@[pw];
                        &&& self.spec_requests_map().dom().contains(w.request)
                        &&& self.spec_requests_map()[w.request].2 < self.spec_budget().queue_depth
                        &&& match self.spec_requests_map()[w.request].1 {
                            None => true,
                            Some(rg) => rg == batches@[pb].group,
                        }
                        &&& w.tokens >= 1
                        &&& w.tokens <= self.spec_requests_map()[w.request].0
                    },
                forall|pb1: int, pw1: int, pb2: int, pw2: int|
                    0 <= pb1 < bi && 0 <= pw1 < batches@[pb1].work@.len()
                    && 0 <= pb2 < bi && 0 <= pw2 < batches@[pb2].work@.len()
                    && (pb1 != pb2 || pw1 != pw2) ==>
                        batches@[pb1].work@[pw1].request != batches@[pb2].work@[pw2].request,
                req_count as int == spec_total_requests(batches@.subrange(0, bi as int)),
                !tokens_overflow ==> tokens as int == spec_total_tokens(batches@.subrange(0, bi as int)),
                tokens_overflow ==> spec_total_tokens(batches@.subrange(0, bi as int)) > u64::MAX as int,
            decreases batches@.len() - bi,
        {
            let batch = &batches[bi];
            let g_idx = batch.group as usize;
            let ghost pre_seen_groups = seen_groups;
            if g_idx >= self.running.len()
                || self.running[g_idx] >= self.budget.queue_depth
                || !seen_groups.insert(g_idx)
            {
                proof {
                    if g_idx < self.running@.len() && self.running@[g_idx as int] < self.budget.queue_depth {
                        assert(pre_seen_groups.has(g_idx as int));
                        let pb = choose|pb: int| 0 <= pb < bi && batches@[pb].group as int == g_idx as int;
                        assert(batches@[pb].group == batches@[bi as int].group);
                        assert(pb != bi as int);
                    }
                    assert(!self.spec_batches_valid(batches@));
                }
                return Err(Fault::NoGroup(batch.group));
            }

            let ghost prev_batches = batches@.subrange(0, bi as int);
            let ghost prev_tokens = spec_total_tokens(prev_batches);
            let ghost prev_reqs = spec_total_requests(prev_batches);
            proof {
                assert forall|g: int| 0 <= g < self.running@.len() implies
                    ((#[trigger] seen_groups.has(g)) <==> exists|pb: int| 0 <= pb <= bi && batches@[pb].group as int == g)
                by {
                    if g == g_idx as int {
                        assert(0 <= (bi as int) && (bi as int) <= (bi as int) && batches@[bi as int].group as int == g);
                    } else {
                        assert(seen_groups.has(g) == pre_seen_groups.has(g));
                        if exists|pb: int| 0 <= pb <= bi && batches@[pb].group as int == g {
                            let pb = choose|pb: int| 0 <= pb <= bi && batches@[pb].group as int == g;
                            assert(pb < bi as int);
                        }
                    }
                };
            }

            let mut wi: usize = 0;
            while wi < batch.work.len()
                invariant
                    self.inv(),
                    bi < batches@.len(),
                    batch == &batches@[bi as int],
                    wi <= batch.work@.len(),
                    prev_batches =~= batches@.subrange(0, bi as int),
                    prev_tokens == spec_total_tokens(prev_batches),
                    prev_reqs == spec_total_requests(prev_batches),
                    seen_groups.wf(),
                    seen_groups.len_spec() == self.running@.len(),
                    seen_requests.wf(),
                    seen_requests.len_spec() == self.requests@.len(),
                    forall|g: int| 0 <= g < self.running@.len() ==>
                        ((#[trigger] seen_groups.has(g)) <==> exists|pb: int| 0 <= pb <= bi && batches@[pb].group as int == g),
                    forall|pb: int| 0 <= pb <= bi ==> self.spec_group_free(batches@[pb].group),
                    forall|pb1: int, pb2: int| 0 <= pb1 <= bi && 0 <= pb2 <= bi && pb1 != pb2 ==>
                        batches@[pb1].group != batches@[pb2].group,
                    forall|idx: int| 0 <= idx < self.requests@.len() ==>
                        ((#[trigger] seen_requests.has(idx)) <==> (
                            spec_batches_mention(prev_batches, self.requests@[idx].0)
                            || exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == self.requests@[idx].0
                        )),
                    forall|pb: int, pw: int|
                        0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                            let w = #[trigger] batches@[pb].work@[pw];
                            &&& self.spec_requests_map().dom().contains(w.request)
                            &&& self.spec_requests_map()[w.request].2 < self.spec_budget().queue_depth
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batches@[pb].group,
                            }
                            &&& w.tokens >= 1
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    forall|pw: int|
                        0 <= pw < wi ==> {
                            let w = #[trigger] batch.work@[pw];
                            &&& self.spec_requests_map().dom().contains(w.request)
                            &&& self.spec_requests_map()[w.request].2 < self.spec_budget().queue_depth
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batch.group,
                            }
                            &&& w.tokens >= 1
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    forall|pb1: int, pw1: int, pb2: int, pw2: int|
                        0 <= pb1 < bi && 0 <= pw1 < batches@[pb1].work@.len()
                        && 0 <= pb2 < bi && 0 <= pw2 < batches@[pb2].work@.len()
                        && (pb1 != pb2 || pw1 != pw2) ==>
                            batches@[pb1].work@[pw1].request != batches@[pb2].work@[pw2].request,
                    forall|pb: int, pw1: int, pw2: int|
                        0 <= pb < bi && 0 <= pw1 < batches@[pb].work@.len()
                        && 0 <= pw2 < wi ==>
                            batches@[pb].work@[pw1].request != batch.work@[pw2].request,
                    forall|pw1: int, pw2: int|
                        0 <= pw1 < wi && 0 <= pw2 < wi && pw1 != pw2 ==>
                            batch.work@[pw1].request != batch.work@[pw2].request,
                    req_count as int == prev_reqs + wi as int,
                    !tokens_overflow ==> tokens as int == prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)),
                    tokens_overflow ==> prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)) > u64::MAX as int,
                decreases batch.work@.len() - wi,
            {
                let work = &batch.work[wi];
                let idx_opt = self.find_request_hint(work.request, hint);
                let idx = match idx_opt {
                    Some(idx) => {
                        let r_in_flight = self.requests[idx].1.in_flight;
                        let wrong_group = match self.requests[idx].1.group {
                            Some(rg) => rg != batch.group,
                            None => false,
                        };
                        if r_in_flight >= self.budget.queue_depth || wrong_group {
                            proof {
                                assert(!self.spec_batches_valid(batches@));
                            }
                            return Err(Fault::NoRequest(work.request));
                        }
                        idx
                    }
                    None => {
                        proof {
                            assert(!self.spec_batches_valid(batches@));
                        }
                        return Err(Fault::NoRequest(work.request));
                    }
                };
                hint = if idx < self.requests.len() { idx + 1 } else { 0 };
                let req_pending = self.requests[idx].1.pending;
                if work.tokens == 0 {
                    proof {
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::NoTokens(work.request));
                }
                if work.tokens > req_pending {
                    proof {
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::BeyondPending {
                        request: work.request,
                        tokens: work.tokens,
                        pending: req_pending,
                    });
                }
                let ghost pre_seen_reqs = seen_requests;
                if !seen_requests.insert(idx) {
                    proof {
                        assert(pre_seen_reqs.has(idx as int));
                        if spec_batches_mention(prev_batches, self.requests@[idx as int].0) {
                            let (pb, pw) = choose|pb: int, pw: int|
                                0 <= pb < prev_batches.len()
                                && 0 <= pw < prev_batches[pb].work@.len()
                                && prev_batches[pb].work@[pw].request == work.request;
                            assert(batches@[pb].work@[pw].request == batches@[bi as int].work@[wi as int].request);
                            assert(pb != bi as int);
                        } else {
                            let pw = choose|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request;
                            assert(batches@[bi as int].work@[pw].request == batches@[bi as int].work@[wi as int].request);
                            assert(pw != wi as int);
                        }
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::Twice(work.request));
                }

                // Every accepted work item maps injectively into `0..self.requests.len()`, so
                // `req_count < self.requests.len() <= usize::MAX` before incrementing.
                proof {
                    assert(!pre_seen_reqs.has(idx as int));
                    assert(!spec_batches_mention(prev_batches, work.request));
                    assert(!(exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request));
                    assert forall|pb: int, pw1: int, pw2: int|
                        0 <= pb < bi && 0 <= pw1 < batches@[pb].work@.len()
                        && 0 <= pw2 <= wi implies
                            batches@[pb].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        if pw2 == wi as int {
                            assert(prev_batches[pb] == batches@[pb]);
                        }
                    };
                    assert forall|pw1: int, pw2: int|
                        0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 implies
                            batches@[bi as int].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        if pw2 == wi as int {
                            assert(batch.work@[pw1].request != work.request);
                        } else if pw1 == wi as int {
                            assert(batch.work@[pw2].request != work.request);
                        }
                    };
                    lemma_distinct_req_count_bound(
                        self.requests@,
                        batches@,
                        bi as int,
                        wi as int,
                        &seen_requests,
                        req_count as int,
                    );
                    assert forall|k: int| 0 <= k < self.requests@.len() implies
                        ((#[trigger] seen_requests.has(k)) <==> (
                            spec_batches_mention(prev_batches, self.requests@[k].0)
                            || exists|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests@[k].0
                        ))
                    by {
                        if k == idx as int {
                            assert(0 <= (wi as int) && (wi as int) < (wi + 1) && batch.work@[wi as int].request == self.requests@[k].0);
                        } else {
                            assert(seen_requests.has(k) == pre_seen_reqs.has(k));
                            assert(self.requests@[k].0 != work.request) by {
                                if k < idx as int {
                                    assert(self.requests@[k].0 < self.requests@[idx as int].0);
                                } else {
                                    assert(self.requests@[idx as int].0 < self.requests@[k].0);
                                }
                            };
                            if exists|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests@[k].0 {
                                let pw = choose|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == self.requests@[k].0;
                                assert(pw < wi as int);
                            }
                        }
                    };
                }
                req_count += 1;

                let ghost w_prefix_next = batch.work@.subrange(0, (wi + 1) as int);
                proof {
                    assert(w_prefix_next.drop_last() =~= batch.work@.subrange(0, wi as int));
                    assert(w_prefix_next.last() == batch.work@[wi as int]);
                    assert(spec_batch_tokens(w_prefix_next)
                        == spec_batch_tokens(batch.work@.subrange(0, wi as int)) + work.tokens as int);
                }

                match tokens.checked_add(work.tokens as u64) {
                    Some(next_tokens) => {
                        tokens = next_tokens;
                    }
                    None => {
                        tokens_overflow = true;
                    }
                }

                wi += 1;
            }

            proof {
                let next_batches = batches@.subrange(0, (bi + 1) as int);
                assert(next_batches.drop_last() =~= prev_batches);
                assert(next_batches.last() == batches@[bi as int]);
                assert(batch.work@.subrange(0, batch.work@.len() as int) =~= batch.work@);
                assert(spec_total_tokens(next_batches)
                    == prev_tokens + spec_batch_tokens(batch.work@));
                assert(spec_total_requests(next_batches)
                    == prev_reqs + batch.work@.len());
                assert forall|idx: int| 0 <= idx < self.requests@.len() implies
                    ((#[trigger] seen_requests.has(idx)) <==> spec_batches_mention(next_batches, self.requests@[idx].0))
                by {
                    if seen_requests.has(idx) {
                        if spec_batches_mention(prev_batches, self.requests@[idx].0) {
                            let (pb, pw) = choose|pb: int, pw: int|
                                0 <= pb < prev_batches.len()
                                && 0 <= pw < prev_batches[pb].work@.len()
                                && prev_batches[pb].work@[pw].request == self.requests@[idx].0;
                            assert(next_batches[pb].work@[pw].request == self.requests@[idx].0);
                        } else {
                            let pw = choose|pw: int| 0 <= pw < batch.work@.len()
                                && batch.work@[pw].request == self.requests@[idx].0;
                            assert(next_batches[bi as int].work@[pw].request == self.requests@[idx].0);
                        }
                    } else {
                        assert forall|pb: int, pw: int|
                            0 <= pb < next_batches.len() && 0 <= pw < next_batches[pb].work@.len()
                            implies next_batches[pb].work@[pw].request != self.requests@[idx].0
                        by {
                            if pb < bi as int {
                                assert(prev_batches[pb] == next_batches[pb]);
                            } else {
                                assert(pb == bi as int);
                            }
                        };
                    }
                };
            }

            bi += 1;
        }

        proof {
            assert(batches@.subrange(0, batches@.len() as int) =~= batches@);
        }

        if tokens_overflow
            || tokens > self.budget.tokens as u64
            || req_count > self.budget.requests as usize
        {
            proof {
                assert(!self.spec_batches_valid(batches@));
            }
            return Err(Fault::BeyondBudget);
        }

        Ok(seen_requests)
    }

    /// Whether `batches` is a step's work the scheduler can carry out. It borrows the scheduler
    /// shared, so a refused answer cannot have changed anything.
    ///
    /// # Errors
    ///
    /// The first fault found, in the order the answer lists its work.
    pub fn check(&self, batches: &[Batch]) -> (res: Result<(), Fault>)
        requires
            self.inv(),
        ensures
            res.is_ok() <==> self.spec_batches_valid(batches@),
    {
        match self.check_and_mark(batches) {
            Ok(_) => Ok(()),
            Err(fault) => Err(fault),
        }
    }

    /// Checks whether at least one group currently has capacity for another batch.
    fn has_free_group(&self) -> (res: bool)
        ensures
            res <==> self.spec_any_group_free(),
    {
        let mut g: usize = 0;
        while g < self.running.len()
            invariant
                g <= self.running@.len(),
                forall|k: int| 0 <= k < g ==> self.running@[k] >= self.budget.queue_depth,
            decreases self.running@.len() - g,
        {
            if self.running[g] < self.budget.queue_depth {
                proof {
                    assert(0 <= (g as int)
                        && (g as int) < self.spec_running().len()
                        && self.spec_running()[g as int] < self.spec_budget().queue_depth);
                }
                return true;
            }
            g += 1;
        }
        false
    }

    /// Counts the step against every request that was ready while a group was free: one the
    /// answer gave tokens starts over, one it passed over is one step closer to the bound.
    fn judge_stall_marked(
        &mut self,
        given: &IndexSet,
        Ghost(batches): Ghost<Seq<Batch>>,
    )
        requires
            old(self).inv(),
            given.wf(),
            given.len_spec() == old(self).requests@.len(),
            forall|idx: int| 0 <= idx < old(self).requests@.len() ==>
                ((#[trigger] given.has(idx)) <==> spec_batches_mention(batches, old(self).requests@[idx].0)),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running@ =~= old(self).running@,
            final(self).group_batches@ =~= old(self).group_batches@,
            final(self).requests@.len() == old(self).requests@.len(),
            forall|i: int| 0 <= i < old(self).requests@.len() ==> {
                let id = (#[trigger] old(self).requests@[i]).0;
                let old_r = old(self).requests@[i].1;
                let new_r = final(self).requests@[i].1;
                &&& final(self).requests@[i].0 == id
                &&& new_r.pending == old_r.pending
                &&& new_r.group == old_r.group
                &&& new_r.in_flight == old_r.in_flight
                &&& new_r.idle == Self::spec_next_idle(*old(self), batches, id)
            },
            if Self::spec_step_stalled(*old(self), batches) {
                exists|stalled_req: RequestId, steps: u32|
                    old(self).spec_ready(stalled_req)
                    && !spec_batches_mention(batches, stalled_req)
                    && steps == Self::spec_next_idle(*old(self), batches, stalled_req)
                    && steps > old(self).stall
                    && final(self).outputs.view() =~= old(self).outputs.view()
                        .push(Output::Fault(Fault::Stalled { request: stalled_req, steps }))
            } else {
                final(self).outputs.view() =~= old(self).outputs.view()
            },
    {
        if !self.has_free_group() {
            proof {
                assert forall|i: int| 0 <= i < self.requests@.len() implies
                    self.requests@[i].1.idle == Self::spec_next_idle(*old(self), batches, self.requests@[i].0)
                by {
                    lemma_reqs_map_at(old(self).requests@, i);
                };
            }
            return;
        }

        let mut stalled: Option<Fault> = None;
        let ghost mut stalled_req_id: RequestId = 0;
        let ghost mut stalled_steps: u32 = 0;
        let n = self.requests.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == old(self).requests@.len(),
                self.requests@.len() == n,
                self.budget == old(self).budget,
                self.stall == old(self).stall,
                self.running@ =~= old(self).running@,
                self.group_batches@ =~= old(self).group_batches@,
                self.outputs == old(self).outputs,
                old(self).inv(),
                old(self).spec_any_group_free(),
                given.wf(),
                given.len_spec() == n,
                forall|idx: int| 0 <= idx < n ==>
                    ((#[trigger] given.has(idx)) <==> spec_batches_mention(batches, old(self).requests@[idx].0)),
                forall|k: int| 0 <= k < n ==> self.requests@[k].0 == old(self).requests@[k].0,
                forall|k: int| 0 <= k < n ==> self.requests@[k].1.pending == old(self).requests@[k].1.pending,
                forall|k: int| 0 <= k < n ==> self.requests@[k].1.group == old(self).requests@[k].1.group,
                forall|k: int| 0 <= k < n ==> self.requests@[k].1.in_flight == old(self).requests@[k].1.in_flight,
                forall|k: int| 0 <= k < i ==>
                    self.requests@[k].1.idle == Self::spec_next_idle(*old(self), batches, old(self).requests@[k].0),
                forall|k: int| i <= k < n ==>
                    self.requests@[k].1.idle == old(self).requests@[k].1.idle,
                match stalled {
                    Some(f) => {
                        &&& f == Fault::Stalled { request: stalled_req_id, steps: stalled_steps }
                        &&& old(self).spec_ready(stalled_req_id)
                        &&& !spec_batches_mention(batches, stalled_req_id)
                        &&& stalled_steps == Self::spec_next_idle(*old(self), batches, stalled_req_id)
                        &&& stalled_steps > old(self).stall
                    }
                    None => forall|k: int| 0 <= k < i ==> !(
                        old(self).spec_ready(old(self).requests@[k].0)
                        && !spec_batches_mention(batches, old(self).requests@[k].0)
                        && Self::spec_next_idle(*old(self), batches, old(self).requests@[k].0) > old(self).stall
                    ),
                },
            decreases n - i,
        {
            proof {
                lemma_reqs_map_at(old(self).requests@, i as int);
            }
            let id = self.requests[i].0;
            let pending = self.requests[i].1.pending;
            let group = self.requests[i].1.group;
            let in_flight = self.requests[i].1.in_flight;
            let cur_idle = self.requests[i].1.idle;

            if pending > 0 && in_flight == 0 {
                if given.contains(i) {
                    self.requests.set(i, (id, Request { pending, group, in_flight, idle: 0 }));
                } else {
                    let next_idle = cur_idle.saturating_add(1);
                    self.requests.set(i, (id, Request { pending, group, in_flight, idle: next_idle }));
                    if next_idle > self.stall && stalled.is_none() {
                        stalled = Some(Fault::Stalled {
                            request: id,
                            steps: next_idle,
                        });
                        proof {
                            stalled_req_id = id;
                            stalled_steps = next_idle;
                        }
                    }
                }
            }
            i += 1;
        }

        if let Some(fault) = stalled {
            self.outputs.push_back(Output::Fault(fault));
            proof {
                assert(Self::spec_step_stalled(*old(self), batches));
            }
        } else {
            proof {
                assert(!Self::spec_step_stalled(*old(self), batches)) by {
                    if Self::spec_step_stalled(*old(self), batches) {
                        let r = choose|r: RequestId|
                            old(self).spec_ready(r)
                            && !spec_batches_mention(batches, r)
                            && Self::spec_next_idle(*old(self), batches, r) > old(self).stall;
                        let k = choose|k: int| 0 <= k < n && old(self).requests@[k].0 == r;
                        lemma_reqs_map_at(old(self).requests@, k);
                        assert(false);
                    }
                };
            }
        }
        proof {
            assert(self.spec_req_map().dom() =~= old(self).spec_req_map().dom()) by {
                assert forall|k: RequestId|
                    self.spec_req_map().dom().contains(k) <==> old(self).spec_req_map().dom().contains(k)
                by {
                    if old(self).spec_req_map().dom().contains(k) {
                        lemma_reqs_dom_index(old(self).requests@, k);
                        let j = choose|j: int| 0 <= j < n && old(self).requests@[j].0 == k;
                        lemma_reqs_map_at(self.requests@, j);
                    }
                    if self.spec_req_map().dom().contains(k) {
                        lemma_reqs_dom_index(self.requests@, k);
                        let j = choose|j: int| 0 <= j < n && self.requests@[j].0 == k;
                        lemma_reqs_map_at(old(self).requests@, j);
                    }
                };
            };
        }
    }

    /// Launches every non-empty batch in a pre-validated answer.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(500)]
    fn launch_valid(&mut self, mut batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_valid(batches@),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running@.len() == old(self).running@.len(),
            forall|g: int| 0 <= g < old(self).running@.len() ==>
                final(self).running@[g] == (
                    if spec_batches_launch_group(batches@, g as GroupId) {
                        (old(self).running@[g] + 1) as u32
                    } else {
                        old(self).running@[g]
                    }
                ),
            final(self).requests@.len() == old(self).requests@.len(),
            forall|i: int| 0 <= i < old(self).requests@.len() ==> {
                let id = (#[trigger] old(self).requests@[i]).0;
                let old_r = old(self).requests@[i].1;
                let new_r = final(self).requests@[i].1;
                &&& final(self).requests@[i].0 == id
                &&& new_r.idle == old_r.idle
                &&& if spec_batches_mention(batches@, id) {
                    exists|bi: int, wi: int|
                        0 <= bi < batches@.len()
                        && 0 <= wi < batches@[bi].work@.len()
                        && batches@[bi].work@[wi].request == id
                        && new_r.pending == old_r.pending - batches@[bi].work@[wi].tokens
                        && new_r.group == Some(batches@[bi].group)
                        && new_r.in_flight == old_r.in_flight + 1
                } else {
                    new_r.pending == old_r.pending
                        && new_r.group == old_r.group
                        && new_r.in_flight == old_r.in_flight
                }
            },
            final(self).outputs.view() =~= old(self).outputs.view() + spec_launch_outputs(batches@),
    {
        let ghost orig_batches = batches@;
        let ghost n_reqs = old(self).requests@.len();
        let mut hint: usize = 0;

        let n_batches = batches.len();
        let mut bi: usize = 0;
        while bi < n_batches
            invariant
                bi <= n_batches,
                n_batches == orig_batches.len(),
                batches@.len() == n_batches,
                forall|k: int| bi <= k < n_batches ==> batches@[k] == orig_batches[k],
                old(self).inv(),
                old(self).spec_batches_valid(orig_batches),
                self.inv(),
                self.budget == old(self).budget,
                self.stall == old(self).stall,
                self.running@.len() == old(self).running@.len(),
                self.group_batches@.len() == self.running@.len(),
                self.requests@.len() == n_reqs,
                n_reqs == old(self).requests@.len(),
                forall|g: int| 0 <= g < old(self).running@.len() ==>
                    self.running@[g] == (
                        if spec_batches_launch_group(orig_batches.subrange(0, bi as int), g as GroupId) {
                            (old(self).running@[g] + 1) as u32
                        } else {
                            old(self).running@[g]
                        }
                    ),
                forall|i: int| 0 <= i < n_reqs ==> {
                    let id = (#[trigger] old(self).requests@[i]).0;
                    let old_r = old(self).requests@[i].1;
                    let cur_r = self.requests@[i].1;
                    &&& self.requests@[i].0 == id
                    &&& cur_r.idle == old_r.idle
                    &&& if spec_batches_mention(orig_batches.subrange(0, bi as int), id) {
                        exists|pb: int, pw: int|
                            0 <= pb < bi
                            && 0 <= pw < orig_batches[pb].work@.len()
                            && orig_batches[pb].work@[pw].request == id
                            && cur_r.pending == old_r.pending - orig_batches[pb].work@[pw].tokens
                            && cur_r.group == Some(orig_batches[pb].group)
                            && cur_r.in_flight == old_r.in_flight + 1
                    } else {
                        cur_r.pending == old_r.pending
                            && cur_r.group == old_r.group
                            && cur_r.in_flight == old_r.in_flight
                    }
                },
                self.outputs.view() =~= old(self).outputs.view()
                    + spec_launch_outputs(orig_batches.subrange(0, bi as int)),
            decreases n_batches - bi,
        {
            let batch = vec_replace(
                &mut batches,
                bi,
                Batch {
                    group: 0,
                    work: Vec::new(),
                },
            );
            let ghost prev_batches = orig_batches.subrange(0, bi as int);
            let ghost next_batches = orig_batches.subrange(0, (bi + 1) as int);
            proof {
                assert(batch == orig_batches[bi as int]);
                assert(next_batches.drop_last() =~= prev_batches);
                assert(next_batches.last() == batch);
            }

            if batch.work.is_empty() {
                proof {
                    assert(spec_launch_outputs(next_batches) =~= spec_launch_outputs(prev_batches));
                    assert forall|g: int| 0 <= g < old(self).running@.len() implies
                        #[trigger] spec_batches_launch_group(next_batches, g as GroupId)
                            == spec_batches_launch_group(prev_batches, g as GroupId)
                    by {};
                    assert forall|i: int| 0 <= i < n_reqs implies
                        #[trigger] spec_batches_mention(next_batches, old(self).requests@[i].0)
                            == spec_batches_mention(prev_batches, old(self).requests@[i].0)
                    by {};
                }
                bi += 1;
                continue;
            }

            let g_idx = batch.group as usize;
            let ghost pre_batch_running = self.running@;
            let ghost pre_batch_queues = self.group_batches@;
            let ghost pre_batch_reqs = self.requests@;
            proof {
                assert(!spec_batches_launch_group(prev_batches, batch.group)) by {
                    if spec_batches_launch_group(prev_batches, batch.group) {
                        let pb = choose|pb: int|
                            0 <= pb < prev_batches.len()
                            && prev_batches[pb].group == batch.group
                            && prev_batches[pb].work@.len() > 0;
                        assert(orig_batches[pb].group == orig_batches[bi as int].group);
                        assert(pb != bi as int);
                    }
                };
                assert(self.running@[g_idx as int] == old(self).running@[g_idx as int]);
                assert(self.running@[g_idx as int] < self.budget.queue_depth);
            }
            let next_g_running = self.running[g_idx] + 1;
            self.running.set(g_idx, next_g_running);

            let work_ids = extract_work_ids(&batch.work);
            let ghost work_ids_ghost = work_ids@;
            let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
            g_q.push(work_ids);
            let _ = vec_replace(&mut self.group_batches, g_idx, g_q);

            proof {
                assert forall|i: int| 0 <= i < n_reqs implies {
                    let id = (#[trigger] self.requests@[i]).0;
                    let cur_r = self.requests@[i].1;
                    let in_remaining = exists|pw: int| 0 <= pw < batch.work@.len() && batch.work@[pw].request == id;
                    if in_remaining {
                        &&& (match cur_r.group {
                            None => cur_r.in_flight == 0,
                            Some(rg) => rg == batch.group && cur_r.in_flight >= 1,
                        })
                        &&& (cur_r.in_flight as nat + 1 == spec_queue_count(self.group_batches@[g_idx as int]@, id))
                        &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g_idx as int ==>
                            spec_queue_count(self.group_batches@[g2]@, id) == 0
                    } else {
                        match cur_r.group {
                            Some(g) => {
                                &&& (g as int) < self.running@.len()
                                &&& cur_r.in_flight >= 1
                                &&& cur_r.in_flight <= self.running@[g as int]
                                &&& cur_r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                                &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                                    spec_queue_count(self.group_batches@[g2]@, id) == 0
                            }
                            None => {
                                &&& cur_r.in_flight == 0
                                &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                                    spec_queue_count(self.group_batches@[g2]@, id) == 0
                            }
                        }
                    }
                } by {
                    let id = self.requests@[i].0;
                    assert(self.group_batches@[g_idx as int]@.drop_last() =~= pre_batch_queues[g_idx as int]@);
                    assert(self.group_batches@[g_idx as int]@.last()@ =~= work_ids_ghost);
                    let in_rem = exists|pw: int| 0 <= pw < batch.work@.len() && batch.work@[pw].request == id;
                    assert(spec_vec_contains(work_ids_ghost, id) <==> in_rem);
                    if in_rem {
                        let pw = choose|pw: int| 0 <= pw < batch.work@.len() && batch.work@[pw].request == id;
                        assert(!spec_batches_mention(prev_batches, id)) by {
                            if spec_batches_mention(prev_batches, id) {
                                let (pb, ppw) = choose|pb: int, ppw: int|
                                    0 <= pb < prev_batches.len()
                                    && 0 <= ppw < prev_batches[pb].work@.len()
                                    && prev_batches[pb].work@[ppw].request == id;
                                assert(orig_batches[pb].work@[ppw].request == orig_batches[bi as int].work@[pw].request);
                                assert(pb != bi as int);
                            }
                        };
                        lemma_reqs_map_at(old(self).requests@, i);
                        assert(self.requests@[i].1 == old(self).requests@[i].1);
                    }
                };
                assert forall|g: int, qbi: int, qwi: int|
                    0 <= g < self.group_batches@.len()
                    && 0 <= qbi < self.group_batches@[g]@.len()
                    && 0 <= qwi < self.group_batches@[g]@[qbi]@.len()
                    implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[qbi]@[qwi])
                by {
                    if g == g_idx as int && qbi == pre_batch_queues[g]@.len() {
                        let req_id = self.group_batches@[g]@[qbi]@[qwi];
                        assert(req_id == batch.work@[qwi].request);
                        assert(old(self).spec_requests_map().dom().contains(req_id));
                        lemma_reqs_dom_index(old(self).requests@, req_id);
                        let rk = choose|rk: int| 0 <= rk < n_reqs && old(self).requests@[rk].0 == req_id;
                        lemma_reqs_map_at(self.requests@, rk);
                    }
                };
            }

            let mut wi: usize = 0;
            while wi < batch.work.len()
                invariant
                    bi < orig_batches.len(),
                    batch == orig_batches[bi as int],
                    batch.work@.len() > 0,
                    wi <= batch.work@.len(),
                    prev_batches =~= orig_batches.subrange(0, bi as int),
                    next_batches =~= orig_batches.subrange(0, (bi + 1) as int),
                    old(self).inv(),
                    old(self).spec_batches_valid(orig_batches),
                    self.outputs.wf(),
                    self.budget == old(self).budget,
                    self.stall == old(self).stall,
                    self.running@.len() == old(self).running@.len(),
                    self.group_batches@.len() == self.running@.len(),
                    pre_batch_queues.len() == self.running@.len(),
                    0 <= g_idx as int && (g_idx as int) < self.running@.len(),
                    self.requests@.len() == n_reqs,
                    n_reqs == old(self).requests@.len(),
                    reqs_sorted(self.requests@),
                    forall|g: int| 0 <= g < self.running@.len() ==> {
                        &&& self.running@[g] <= self.budget.queue_depth
                        &&& self.group_batches@[g]@.len() == self.running@[g] as nat
                    },
                    forall|g: int| 0 <= g < old(self).running@.len() ==>
                        self.running@[g] == (
                            if spec_batches_launch_group(next_batches, g as GroupId) {
                                (old(self).running@[g] + 1) as u32
                            } else {
                                old(self).running@[g]
                            }
                        ),
                    forall|g: int| 0 <= g < self.running@.len() && g != g_idx as int ==>
                        self.group_batches@[g] == pre_batch_queues[g],
                    self.group_batches@[g_idx as int]@.len() == pre_batch_queues[g_idx as int]@.len() + 1,
                    self.group_batches@[g_idx as int]@.drop_last() =~= pre_batch_queues[g_idx as int]@,
                    self.group_batches@[g_idx as int]@.last()@ =~= work_ids_ghost,
                    forall|id: RequestId|
                        spec_vec_contains(work_ids_ghost, id) <==>
                            (exists|pw: int| 0 <= pw < batch.work@.len() && batch.work@[pw].request == id),
                    forall|g: int, qbi: int, qwi: int|
                        0 <= g < self.group_batches@.len()
                        && 0 <= qbi < self.group_batches@[g]@.len()
                        && 0 <= qwi < self.group_batches@[g]@[qbi]@.len() ==>
                            self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[qbi]@[qwi]),
                    forall|i: int| 0 <= i < n_reqs ==> {
                        let id = (#[trigger] old(self).requests@[i]).0;
                        let old_r = old(self).requests@[i].1;
                        let cur_r = self.requests@[i].1;
                        let pre_b_r = pre_batch_reqs[i].1;
                        &&& self.requests@[i].0 == id
                        &&& cur_r.idle == old_r.idle
                        &&& if spec_batches_mention(prev_batches, id) {
                            exists|pb: int, pw: int|
                                0 <= pb < bi
                                && 0 <= pw < orig_batches[pb].work@.len()
                                && orig_batches[pb].work@[pw].request == id
                                && cur_r.pending == old_r.pending - orig_batches[pb].work@[pw].tokens
                                && cur_r.group == Some(orig_batches[pb].group)
                                && cur_r.in_flight == old_r.in_flight + 1
                                && cur_r == pre_b_r
                        } else if exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == id {
                            exists|pw: int|
                                0 <= pw < wi
                                && batch.work@[pw].request == id
                                && cur_r.pending == old_r.pending - batch.work@[pw].tokens
                                && cur_r.group == Some(batch.group)
                                && cur_r.in_flight == old_r.in_flight + 1
                        } else {
                            cur_r.pending == old_r.pending
                                && cur_r.group == old_r.group
                                && cur_r.in_flight == old_r.in_flight
                                && cur_r == pre_b_r
                        }
                    },
                    forall|i: int| 0 <= i < n_reqs ==> {
                        let id = (#[trigger] self.requests@[i]).0;
                        let cur_r = self.requests@[i].1;
                        let in_done_prefix = exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == id;
                        let in_remaining = exists|pw: int| wi <= pw < batch.work@.len() && batch.work@[pw].request == id;
                        if in_done_prefix {
                            &&& cur_r.group == Some(batch.group)
                            &&& cur_r.in_flight >= 1
                            &&& cur_r.in_flight <= self.running@[g_idx as int]
                            &&& cur_r.in_flight as nat == spec_queue_count(self.group_batches@[g_idx as int]@, id)
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g_idx as int ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        } else if in_remaining {
                            &&& (match cur_r.group {
                                None => cur_r.in_flight == 0,
                                Some(rg) => rg == batch.group && cur_r.in_flight >= 1,
                            })
                            &&& (cur_r.in_flight as nat + 1 == spec_queue_count(self.group_batches@[g_idx as int]@, id))
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g_idx as int ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        } else {
                            match cur_r.group {
                                Some(g) => {
                                    &&& (g as int) < self.running@.len()
                                    &&& cur_r.in_flight >= 1
                                    &&& cur_r.in_flight <= self.running@[g as int]
                                    &&& cur_r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                                    &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                                        spec_queue_count(self.group_batches@[g2]@, id) == 0
                                }
                                None => {
                                    &&& cur_r.in_flight == 0
                                    &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                                        spec_queue_count(self.group_batches@[g2]@, id) == 0
                                }
                            }
                        }
                    },
                    self.outputs.view() =~= old(self).outputs.view()
                        + spec_launch_outputs(prev_batches),
                decreases batch.work@.len() - wi,
            {
                let work = &batch.work[wi];
                let idx_opt = self.find_request_hint(work.request, hint);
                if let Some(idx) = idx_opt {
                    proof {
                        lemma_reqs_map_at(old(self).requests@, idx as int);
                        assert(!spec_batches_mention(prev_batches, work.request)) by {
                            if spec_batches_mention(prev_batches, work.request) {
                                let (pb, pw) = choose|pb: int, pw: int|
                                    0 <= pb < prev_batches.len()
                                    && 0 <= pw < prev_batches[pb].work@.len()
                                    && prev_batches[pb].work@[pw].request == work.request;
                                assert(orig_batches[pb].work@[pw].request == orig_batches[bi as int].work@[wi as int].request);
                                assert(pb != bi as int);
                            }
                        };
                        assert(!(exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request)) by {
                            if exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request {
                                let pw = choose|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request;
                                assert(orig_batches[bi as int].work@[pw].request == orig_batches[bi as int].work@[wi as int].request);
                                assert(pw != wi as int);
                            }
                        };
                        assert(self.requests@[idx as int].1.pending == old(self).requests@[idx as int].1.pending);
                        assert(self.requests@[idx as int].1.in_flight == old(self).requests@[idx as int].1.in_flight);
                        assert(work.tokens <= self.requests@[idx as int].1.pending);
                        assert(self.requests@[idx as int].1.in_flight < self.budget.queue_depth);
                    }
                    let id = self.requests[idx].0;
                    let new_pending = self.requests[idx].1.pending - work.tokens;
                    let new_in_flight = self.requests[idx].1.in_flight + 1;
                    let idle = self.requests[idx].1.idle;
                    let ghost prev_reqs = self.requests@;
                    self.requests.set(
                        idx,
                        (
                            id,
                            Request {
                                pending: new_pending,
                                group: Some(batch.group),
                                in_flight: new_in_flight,
                                idle,
                            },
                        ),
                    );
                    proof {
                        assert(reqs_sorted(self.requests@));
                        lemma_queue_count_le_len(self.group_batches@[g_idx as int]@, id);
                        assert(self.spec_req_map().dom() =~= reqs_to_map(prev_reqs).dom()) by {
                            assert forall|k: RequestId|
                                self.spec_req_map().dom().contains(k) <==> reqs_to_map(prev_reqs).dom().contains(k)
                            by {
                                if reqs_to_map(prev_reqs).dom().contains(k) {
                                    lemma_reqs_dom_index(prev_reqs, k);
                                    let j = choose|j: int| 0 <= j < n_reqs && prev_reqs[j].0 == k;
                                    lemma_reqs_map_at(self.requests@, j);
                                }
                                if self.spec_req_map().dom().contains(k) {
                                    lemma_reqs_dom_index(self.requests@, k);
                                    let j = choose|j: int| 0 <= j < n_reqs && self.requests@[j].0 == k;
                                    lemma_reqs_map_at(prev_reqs, j);
                                }
                            };
                        };
                        assert(!(exists|pw: int| (wi + 1) <= pw < batch.work@.len() && batch.work@[pw].request == id)) by {
                            if exists|pw: int| (wi + 1) <= pw < batch.work@.len() && batch.work@[pw].request == id {
                                let pw = choose|pw: int| (wi + 1) <= pw < batch.work@.len() && batch.work@[pw].request == id;
                                assert(orig_batches[bi as int].work@[pw].request == orig_batches[bi as int].work@[wi as int].request);
                                assert(pw != wi as int);
                            }
                        };
                        assert forall|k: int| 0 <= k < n_reqs implies {
                            let kid = (#[trigger] self.requests@[k]).0;
                            let cur_r = self.requests@[k].1;
                            let in_done_prefix = exists|pw: int| 0 <= pw < (wi + 1) && batch.work@[pw].request == kid;
                            let in_remaining = exists|pw: int| (wi + 1) <= pw < batch.work@.len() && batch.work@[pw].request == kid;
                            if in_done_prefix {
                                &&& cur_r.group == Some(batch.group)
                                &&& cur_r.in_flight >= 1
                                &&& cur_r.in_flight <= self.running@[g_idx as int]
                                &&& cur_r.in_flight as nat == spec_queue_count(self.group_batches@[g_idx as int]@, kid)
                                &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g_idx as int ==>
                                    spec_queue_count(self.group_batches@[g2]@, kid) == 0
                            } else if in_remaining {
                                &&& (match cur_r.group {
                                    None => cur_r.in_flight == 0,
                                    Some(rg) => rg == batch.group && cur_r.in_flight >= 1,
                                })
                                &&& (cur_r.in_flight as nat + 1 == spec_queue_count(self.group_batches@[g_idx as int]@, kid))
                                &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g_idx as int ==>
                                    spec_queue_count(self.group_batches@[g2]@, kid) == 0
                            } else {
                                match cur_r.group {
                                    Some(g) => {
                                        &&& (g as int) < self.running@.len()
                                        &&& cur_r.in_flight >= 1
                                        &&& cur_r.in_flight <= self.running@[g as int]
                                        &&& cur_r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, kid)
                                        &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                                            spec_queue_count(self.group_batches@[g2]@, kid) == 0
                                    }
                                    None => {
                                        &&& cur_r.in_flight == 0
                                        &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                                            spec_queue_count(self.group_batches@[g2]@, kid) == 0
                                    }
                                }
                            }
                        } by {
                            if k == idx as int {
                                assert(batch.work@[wi as int].request == id);
                                assert(0 <= (g_idx as int) && (g_idx as int) < self.running@.len());
                                assert(self.group_batches@[g_idx as int]@.len() == self.running@[g_idx as int] as nat);
                                assert(new_in_flight as nat == spec_queue_count(self.group_batches@[g_idx as int]@, id));
                                assert(new_in_flight <= self.running@[g_idx as int]);
                            } else {
                                assert(self.requests@[k] == prev_reqs[k]);
                                let kid = self.requests@[k].0;
                                assert(kid != id) by {
                                    if k < idx as int {
                                        assert(prev_reqs[k].0 < prev_reqs[idx as int].0);
                                    } else {
                                        assert(prev_reqs[idx as int].0 < prev_reqs[k].0);
                                    }
                                };
                                assert(batch.work@[wi as int].request != kid);
                            }
                        };
                    }
                    hint = if idx < self.requests.len() { idx + 1 } else { 0 };
                } else {
                    proof {
                        assert(old(self).spec_requests_map().dom().contains(work.request));
                        let k = choose|k: int| 0 <= k < n_reqs && old(self).requests@[k].0 == work.request;
                        assert(self.requests@[k].0 == work.request);
                        lemma_reqs_map_at(self.requests@, k);
                        assert(false);
                    }
                }
                wi += 1;
            }

            self.outputs.push_back(Output::Launch(batch));
            proof {
                assert(self.outputs.view() =~= old(self).outputs.view() + spec_launch_outputs(next_batches));
                assert forall|i: int| 0 <= i < n_reqs implies {
                    let id = (#[trigger] old(self).requests@[i]).0;
                    let old_r = old(self).requests@[i].1;
                    let cur_r = self.requests@[i].1;
                    &&& self.requests@[i].0 == id
                    &&& cur_r.idle == old_r.idle
                    &&& if spec_batches_mention(next_batches, id) {
                        exists|pb: int, pw: int|
                            0 <= pb <= bi
                            && 0 <= pw < orig_batches[pb].work@.len()
                            && orig_batches[pb].work@[pw].request == id
                            && cur_r.pending == old_r.pending - orig_batches[pb].work@[pw].tokens
                            && cur_r.group == Some(orig_batches[pb].group)
                            && cur_r.in_flight == old_r.in_flight + 1
                    } else {
                        cur_r.pending == old_r.pending
                            && cur_r.group == old_r.group
                            && cur_r.in_flight == old_r.in_flight
                    }
                } by {
                    let id = old(self).requests@[i].0;
                    if spec_batches_mention(prev_batches, id) {
                        let (pb, pw) = choose|pb: int, pw: int|
                            0 <= pb < bi
                            && 0 <= pw < orig_batches[pb].work@.len()
                            && orig_batches[pb].work@[pw].request == id;
                        assert(next_batches[pb].work@[pw].request == id);
                    } else if exists|pw: int| 0 <= pw < orig_batches[bi as int].work@.len()
                        && orig_batches[bi as int].work@[pw].request == id
                    {
                        let pw = choose|pw: int| 0 <= pw < orig_batches[bi as int].work@.len()
                            && orig_batches[bi as int].work@[pw].request == id;
                        assert(next_batches[bi as int].work@[pw].request == id);
                    } else {
                        assert(!spec_batches_mention(next_batches, id));
                    }
                };
            }
            bi += 1;
        }
        proof {
            assert(orig_batches.subrange(0, n_batches as int) =~= orig_batches);
        }
    }

    /// Finishes the oldest in-flight batch of `group`: decrements `running[group]` and pops its
    /// FIFO batch entry, decrements `in_flight` on member requests, clears `group` when
    /// `in_flight == 0`, compacts out requests with `in_flight == 0 && pending == 0`, and emits
    /// `Output::Ended(id)` in ascending `RequestId` order.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    fn finish(&mut self, group: GroupId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_finished(*old(self), *final(self), group),
    {
        let g_idx = group as usize;
        if g_idx >= self.running.len() || self.running[g_idx] == 0 {
            return;
        }
        let next_running = self.running[g_idx] - 1;
        self.running.set(g_idx, next_running);

        let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
        let done_batch = g_q.remove(0);
        let _ = vec_replace(&mut self.group_batches, g_idx, g_q);

        let n = self.requests.len();
        let mut read: usize = 0;
        let mut write: usize = 0;
        while read < n
            invariant
                read <= n,
                write <= read,
                n == old(self).requests@.len(),
                self.requests@.len() == n,
                self.budget == old(self).budget,
                self.stall == old(self).stall,
                (group as int) < old(self).running@.len(),
                old(self).running@[group as int] >= 1,
                self.running@ =~= old(self).running@.update(group as int, (old(self).running@[group as int] - 1) as u32),
                self.group_batches@.len() == old(self).group_batches@.len(),
                forall|g2: int| 0 <= g2 < self.group_batches@.len() && g2 != group as int ==>
                    self.group_batches@[g2] == old(self).group_batches@[g2],
                done_batch == old(self).group_batches@[group as int]@[0],
                self.group_batches@[group as int]@
                    =~= old(self).group_batches@[group as int]@.subrange(1, old(self).group_batches@[group as int]@.len() as int),
                self.outputs.wf(),
                old(self).inv(),
                forall|k: int| read <= k < n ==> self.requests@[k] == old(self).requests@[k],
                self.requests@.subrange(0, write as int)
                    =~= spec_filter_finish(old(self).requests@.subrange(0, read as int), group, done_batch@),
                old(self).outputs.view().len() <= self.outputs.view().len(),
                self.outputs.view().subrange(0, old(self).outputs.view().len() as int)
                    =~= old(self).outputs.view(),
                forall|k: int| old(self).outputs.view().len() <= k < self.outputs.view().len() ==>
                    match #[trigger] self.outputs.view()[k] {
                        Output::Ended(r) =>
                            old(self).spec_requests_map().dom().contains(r)
                            && old(self).spec_requests_map()[r].1 == Some(group)
                            && spec_vec_contains(done_batch@, r)
                            && old(self).spec_requests_map()[r].2 == 1
                            && old(self).spec_requests_map()[r].0 == 0,
                        _ => false,
                    },
            decreases n - read,
        {
            let ghost prev_in = old(self).requests@.subrange(0, read as int);
            let ghost next_in = old(self).requests@.subrange(0, (read + 1) as int);
            proof {
                lemma_reqs_map_at(old(self).requests@, read as int);
                assert(next_in.drop_last() =~= prev_in);
                assert(next_in.last() == old(self).requests@[read as int]);
            }
            let id = self.requests[read].0;
            let pending = self.requests[read].1.pending;
            let rgroup = self.requests[read].1.group;
            let in_flight = self.requests[read].1.in_flight;
            let idle = self.requests[read].1.idle;
            let matches_group = match rgroup {
                Some(g) => g == group,
                None => false,
            };

            if matches_group && vec_contains_req(&done_batch, id) {
                if in_flight == 1 && pending == 0 {
                    let ghost prev_outs = self.outputs.view();
                    self.outputs.push_back(Output::Ended(id));
                    proof {
                        assert(self.outputs.view().subrange(0, old(self).outputs.view().len() as int)
                            =~= old(self).outputs.view());
                        assert forall|k: int| old(self).outputs.view().len() <= k < self.outputs.view().len() implies
                            match #[trigger] self.outputs.view()[k] {
                                Output::Ended(r) =>
                                    old(self).spec_requests_map().dom().contains(r)
                                    && old(self).spec_requests_map()[r].1 == Some(group)
                                    && spec_vec_contains(done_batch@, r)
                                    && old(self).spec_requests_map()[r].2 == 1
                                    && old(self).spec_requests_map()[r].0 == 0,
                                _ => false,
                            }
                        by {
                            if k < prev_outs.len() {
                                assert(self.outputs.view()[k] == prev_outs[k]);
                            }
                        };
                        assert(spec_filter_finish(next_in, group, done_batch@)
                            =~= spec_filter_finish(prev_in, group, done_batch@));
                    }
                    read += 1;
                    continue;
                }
                let updated = if in_flight == 1 {
                    Request {
                        pending,
                        group: None,
                        in_flight: 0,
                        idle,
                    }
                } else {
                    Request {
                        pending,
                        group: Some(group),
                        in_flight: in_flight - 1,
                        idle,
                    }
                };
                let ghost prev_prefix = self.requests@.subrange(0, write as int);
                self.requests.set(write, (id, updated));
                proof {
                    assert(self.requests@.subrange(0, (write + 1) as int)
                        =~= prev_prefix.push((id, updated)));
                    assert(spec_filter_finish(next_in, group, done_batch@)
                        =~= spec_filter_finish(prev_in, group, done_batch@).push((id, updated)));
                }
                write += 1;
                read += 1;
            } else {
                let ghost prev_prefix = self.requests@.subrange(0, write as int);
                if write != read {
                    let kept = Request {
                        pending,
                        group: rgroup,
                        in_flight,
                        idle,
                    };
                    self.requests.set(write, (id, kept));
                }
                proof {
                    let orig_entry = old(self).requests@[read as int];
                    assert(self.requests@[write as int] == orig_entry);
                    assert(self.requests@.subrange(0, (write + 1) as int)
                        =~= prev_prefix.push(orig_entry));
                    assert(spec_filter_finish(next_in, group, done_batch@)
                        =~= spec_filter_finish(prev_in, group, done_batch@).push(orig_entry));
                }
                write += 1;
                read += 1;
            }
        }

        self.requests.truncate(write);
        proof {
            assert(old(self).requests@.subrange(0, n as int) =~= old(self).requests@);
            assert(self.requests@ =~= spec_filter_finish(old(self).requests@, group, done_batch@));
            lemma_filter_finish_props(
                old(self).requests@,
                old(self).running@,
                self.running@,
                old(self).group_batches@,
                self.group_batches@,
                group,
                done_batch@,
            );
            assert forall|r: RequestId| self.spec_requests_map().dom().contains(r) <==> (
                old(self).spec_requests_map().dom().contains(r)
                && !(old(self).spec_requests_map()[r].1 == Some(group)
                    && spec_vec_contains(done_batch@, r)
                    && old(self).spec_requests_map()[r].2 == 1
                    && old(self).spec_requests_map()[r].0 == 0)
            ) by {
                assert(self.spec_requests_map().dom().contains(r)
                    == reqs_to_map(self.requests@).dom().contains(r));
                assert(old(self).spec_requests_map().dom().contains(r)
                    == reqs_to_map(old(self).requests@).dom().contains(r));
                if old(self).spec_requests_map().dom().contains(r) {
                    let old_r = reqs_to_map(old(self).requests@)[r];
                    assert(old(self).spec_requests_map()[r]
                        == (old_r.pending, old_r.group, old_r.in_flight, old_r.idle));
                }
            };
            assert forall|r: RequestId| self.spec_requests_map().dom().contains(r) implies {
                let old_r = old(self).spec_requests_map()[r];
                let new_r = self.spec_requests_map()[r];
                if old_r.1 == Some(group) && spec_vec_contains(done_batch@, r) {
                    if old_r.2 == 1 {
                        new_r == (old_r.0, None, 0u32, old_r.3)
                    } else {
                        new_r == (old_r.0, Some(group), (old_r.2 - 1) as u32, old_r.3)
                    }
                } else {
                    new_r == old_r
                }
            } by {
                assert(reqs_to_map(self.requests@).dom().contains(r));
                let old_r = reqs_to_map(old(self).requests@)[r];
                let new_r = reqs_to_map(self.requests@)[r];
                assert(old(self).spec_requests_map()[r]
                    == (old_r.pending, old_r.group, old_r.in_flight, old_r.idle));
                assert(self.spec_requests_map()[r]
                    == (new_r.pending, new_r.group, new_r.in_flight, new_r.idle));
            };
            assert(self.spec_outputs().subrange(0, old(self).spec_outputs().len() as int)
                =~= old(self).spec_outputs());
        }
    }
}

spec fn spec_filter_finish(
    entries: Seq<(RequestId, Request)>,
    group: GroupId,
    done_batch: Seq<RequestId>,
) -> Seq<(RequestId, Request)>
    decreases entries.len(),
{
    if entries.len() == 0 {
        Seq::empty()
    } else {
        let prev = spec_filter_finish(entries.drop_last(), group, done_batch);
        let (id, r) = entries.last();
        if r.group == Some(group) && spec_vec_contains(done_batch, id) {
            if r.in_flight == 1 && r.pending == 0 {
                prev
            } else if r.in_flight == 1 {
                prev.push((
                    id,
                    Request {
                        pending: r.pending,
                        group: None,
                        in_flight: 0,
                        idle: r.idle,
                    },
                ))
            } else {
                prev.push((
                    id,
                    Request {
                        pending: r.pending,
                        group: Some(group),
                        in_flight: (r.in_flight - 1) as u32,
                        idle: r.idle,
                    },
                ))
            }
        } else {
            prev.push((id, r))
        }
    }
}

proof fn lemma_filter_finish_max(
    entries: Seq<(RequestId, Request)>,
    group: GroupId,
    done_batch: Seq<RequestId>,
    bound: RequestId,
)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 < bound,
    ensures
        forall|w: int| 0 <= w < spec_filter_finish(entries, group, done_batch).len() ==>
            spec_filter_finish(entries, group, done_batch)[w].0 < bound,
    decreases entries.len(),
{
    if entries.len() > 0 {
        let pre = entries.drop_last();
        assert forall|i: int| 0 <= i < pre.len() implies pre[i].0 < bound by {
            assert(pre[i] == entries[i]);
        };
        lemma_filter_finish_max(pre, group, done_batch, bound);
        assert(entries[entries.len() - 1].0 < bound);
        let prev = spec_filter_finish(pre, group, done_batch);
        let out = spec_filter_finish(entries, group, done_batch);
        assert forall|w: int| 0 <= w < out.len() implies out[w].0 < bound by {
            if w < prev.len() {
                assert(out[w] == prev[w]);
            } else {
                assert(out[w].0 == entries.last().0);
            }
        };
    }
}

proof fn lemma_filter_finish_sorted(
    entries: Seq<(RequestId, Request)>,
    group: GroupId,
    done_batch: Seq<RequestId>,
)
    requires
        reqs_sorted(entries),
    ensures
        reqs_sorted(spec_filter_finish(entries, group, done_batch)),
    decreases entries.len(),
{
    if entries.len() > 0 {
        let pre = entries.drop_last();
        let last = entries.last();
        lemma_filter_finish_sorted(pre, group, done_batch);
        lemma_filter_finish_max(pre, group, done_batch, last.0);
    }
}

#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
proof fn lemma_filter_finish_props(
    entries: Seq<(RequestId, Request)>,
    old_running: Seq<u32>,
    new_running: Seq<u32>,
    old_queues: Seq<Vec<Vec<RequestId>>>,
    new_queues: Seq<Vec<Vec<RequestId>>>,
    group: GroupId,
    done_batch: Seq<RequestId>,
)
    requires
        reqs_sorted(entries),
        (group as int) < old_running.len(),
        old_running[group as int] >= 1,
        new_running =~= old_running.update(group as int, (old_running[group as int] - 1) as u32),
        old_queues.len() == old_running.len(),
        new_queues.len() == old_running.len(),
        forall|g: int| 0 <= g < old_running.len() ==> old_queues[g]@.len() == old_running[g] as nat,
        forall|g: int| 0 <= g < old_running.len() && g != group as int ==> new_queues[g] == old_queues[g],
        done_batch == old_queues[group as int]@[0]@,
        new_queues[group as int]@ =~= old_queues[group as int]@.subrange(1, old_queues[group as int]@.len() as int),
        forall|g: int, bi: int, wi: int|
            0 <= g < old_queues.len()
            && 0 <= bi < old_queues[g]@.len()
            && 0 <= wi < old_queues[g]@[bi]@.len() ==>
                reqs_to_map(entries).dom().contains(#[trigger] old_queues[g]@[bi]@[wi]),
        forall|i: int| 0 <= i < entries.len() ==> {
            let id = (#[trigger] entries[i]).0;
            let r = entries[i].1;
            match r.group {
                Some(g) => {
                    &&& (g as int) < old_running.len()
                    &&& r.in_flight >= 1
                    &&& r.in_flight <= old_running[g as int]
                    &&& r.in_flight as nat == spec_queue_count(old_queues[g as int]@, id)
                    &&& forall|g2: int| 0 <= g2 < old_running.len() && g2 != g as int ==>
                        spec_queue_count(old_queues[g2]@, id) == 0
                }
                None => {
                    &&& r.in_flight == 0
                    &&& forall|g2: int| 0 <= g2 < old_running.len() ==>
                        spec_queue_count(old_queues[g2]@, id) == 0
                }
            }
        },
    ensures
        reqs_sorted(spec_filter_finish(entries, group, done_batch)),
        forall|g: int, bi: int, wi: int|
            0 <= g < new_queues.len()
            && 0 <= bi < new_queues[g]@.len()
            && 0 <= wi < new_queues[g]@[bi]@.len() ==>
                reqs_to_map(spec_filter_finish(entries, group, done_batch)).dom()
                    .contains(#[trigger] new_queues[g]@[bi]@[wi]),
        forall|i: int| 0 <= i < spec_filter_finish(entries, group, done_batch).len() ==> {
            let id = (#[trigger] spec_filter_finish(entries, group, done_batch)[i]).0;
            let r = spec_filter_finish(entries, group, done_batch)[i].1;
            match r.group {
                Some(g) => {
                    &&& (g as int) < new_running.len()
                    &&& r.in_flight >= 1
                    &&& r.in_flight <= new_running[g as int]
                    &&& r.in_flight as nat == spec_queue_count(new_queues[g as int]@, id)
                    &&& forall|g2: int| 0 <= g2 < new_running.len() && g2 != g as int ==>
                        spec_queue_count(new_queues[g2]@, id) == 0
                }
                None => {
                    &&& r.in_flight == 0
                    &&& forall|g2: int| 0 <= g2 < new_running.len() ==>
                        spec_queue_count(new_queues[g2]@, id) == 0
                }
            }
        },
        forall|r: RequestId| (#[trigger] reqs_to_map(spec_filter_finish(entries, group, done_batch)).dom().contains(r)) <==> (
            reqs_to_map(entries).dom().contains(r)
            && !(reqs_to_map(entries)[r].group == Some(group)
                && spec_vec_contains(done_batch, r)
                && reqs_to_map(entries)[r].in_flight == 1
                && reqs_to_map(entries)[r].pending == 0)
        ),
        forall|r: RequestId| (#[trigger] reqs_to_map(spec_filter_finish(entries, group, done_batch)).dom().contains(r)) ==> {
            let old_r = reqs_to_map(entries)[r];
            let new_r = reqs_to_map(spec_filter_finish(entries, group, done_batch))[r];
            if old_r.group == Some(group) && spec_vec_contains(done_batch, r) {
                if old_r.in_flight == 1 {
                    new_r == Request { pending: old_r.pending, group: None, in_flight: 0, idle: old_r.idle }
                } else {
                    new_r == Request {
                        pending: old_r.pending,
                        group: Some(group),
                        in_flight: (old_r.in_flight - 1) as u32,
                        idle: old_r.idle,
                    }
                }
            } else {
                new_r == old_r
            }
        },
{
    lemma_filter_finish_map(entries, group, done_batch);
    let out = spec_filter_finish(entries, group, done_batch);
    assert forall|i: int| 0 <= i < out.len() implies {
        let id = (#[trigger] out[i]).0;
        let r = out[i].1;
        match r.group {
            Some(g) => {
                &&& (g as int) < new_running.len()
                &&& r.in_flight >= 1
                &&& r.in_flight <= new_running[g as int]
                &&& r.in_flight as nat == spec_queue_count(new_queues[g as int]@, id)
                &&& forall|g2: int| 0 <= g2 < new_running.len() && g2 != g as int ==>
                    spec_queue_count(new_queues[g2]@, id) == 0
            }
            None => {
                &&& r.in_flight == 0
                &&& forall|g2: int| 0 <= g2 < new_running.len() ==>
                    spec_queue_count(new_queues[g2]@, id) == 0
            }
        }
    } by {
        lemma_reqs_map_at(out, i);
        let id = out[i].0;
        let r = out[i].1;
        assert(reqs_to_map(entries).dom().contains(id));
        lemma_reqs_dom_index(entries, id);
        let oi = choose|oi: int| 0 <= oi < entries.len() && entries[oi].0 == id;
        lemma_reqs_map_at(entries, oi);
        let old_r = entries[oi].1;
        lemma_queue_count_pop(old_queues[group as int]@, id);
        if old_r.group == Some(group) && spec_vec_contains(done_batch, id) {
            assert(old_r.in_flight as nat == 1 + spec_queue_count(new_queues[group as int]@, id));
            if old_r.in_flight == 1 {
                assert(r.group.is_none() && r.in_flight == 0);
                assert(spec_queue_count(new_queues[group as int]@, id) == 0);
                assert forall|g2: int| 0 <= g2 < new_running.len() implies
                    spec_queue_count(new_queues[g2]@, id) == 0
                by {
                    if g2 != group as int {
                        assert(new_queues[g2] == old_queues[g2]);
                    }
                };
            } else {
                assert(r.group == Some(group) && r.in_flight == (old_r.in_flight - 1) as u32);
                lemma_queue_count_le_len(new_queues[group as int]@, id);
                assert(r.in_flight as nat == spec_queue_count(new_queues[group as int]@, id));
                assert(r.in_flight <= new_running[group as int]);
                assert forall|g2: int| 0 <= g2 < new_running.len() && g2 != group as int implies
                    spec_queue_count(new_queues[g2]@, id) == 0
                by {
                    assert(new_queues[g2] == old_queues[g2]);
                };
            }
        } else {
            assert(r == old_r);
            match old_r.group {
                Some(g) => {
                    if g == group {
                        assert(!spec_vec_contains(done_batch, id));
                        assert(spec_queue_count(new_queues[group as int]@, id) == old_r.in_flight as nat);
                        lemma_queue_count_le_len(new_queues[group as int]@, id);
                        assert(old_r.in_flight <= new_running[group as int]);
                    } else {
                        assert(new_queues[g as int] == old_queues[g as int]);
                        assert(new_running[g as int] == old_running[g as int]);
                        assert(spec_queue_count(old_queues[group as int]@, id) == 0);
                        assert(spec_queue_count(new_queues[group as int]@, id) == 0);
                    }
                    assert forall|g2: int| 0 <= g2 < new_running.len() && g2 != g as int implies
                        spec_queue_count(new_queues[g2]@, id) == 0
                    by {
                        if g2 != group as int {
                            assert(new_queues[g2] == old_queues[g2]);
                        }
                    };
                }
                None => {
                    assert(spec_queue_count(old_queues[group as int]@, id) == 0);
                    assert(spec_queue_count(new_queues[group as int]@, id) == 0);
                    assert forall|g2: int| 0 <= g2 < new_running.len() implies
                        spec_queue_count(new_queues[g2]@, id) == 0
                    by {
                        if g2 != group as int {
                            assert(new_queues[g2] == old_queues[g2]);
                        }
                    };
                }
            }
        }
    };

    assert forall|g: int, bi: int, wi: int|
        0 <= g < new_queues.len()
        && 0 <= bi < new_queues[g]@.len()
        && 0 <= wi < new_queues[g]@[bi]@.len()
        implies reqs_to_map(out).dom().contains(#[trigger] new_queues[g]@[bi]@[wi])
    by {
        let id = new_queues[g]@[bi]@[wi];
        if g == group as int {
            assert(new_queues[g]@[bi] == old_queues[g]@[bi + 1]);
            assert(old_queues[g]@[bi + 1]@[wi] == id);
            assert(reqs_to_map(entries).dom().contains(id));
        } else {
            assert(new_queues[g] == old_queues[g]);
            assert(old_queues[g]@[bi]@[wi] == id);
            assert(reqs_to_map(entries).dom().contains(id));
        }
        if !reqs_to_map(out).dom().contains(id) {
            lemma_reqs_dom_index(entries, id);
            let oi = choose|oi: int| 0 <= oi < entries.len() && entries[oi].0 == id;
            lemma_reqs_map_at(entries, oi);
            let old_r = entries[oi].1;
            assert(old_r.group == Some(group));
            assert(spec_vec_contains(done_batch, id));
            assert(old_r.in_flight == 1);
            lemma_queue_count_pop(old_queues[group as int]@, id);
            assert(spec_queue_count(new_queues[group as int]@, id) == 0);
            lemma_queue_count_zero_iff(new_queues[g]@, id);
            if g != group as int {
                assert(new_queues[g] == old_queues[g]);
                assert(spec_queue_count(new_queues[g]@, id) == 0);
            }
            assert(!spec_vec_contains(new_queues[g]@[bi]@, id));
            assert(new_queues[g]@[bi]@[wi] == id);
            assert(false);
        }
    };
}

proof fn lemma_filter_finish_map(
    entries: Seq<(RequestId, Request)>,
    group: GroupId,
    done_batch: Seq<RequestId>,
)
    requires
        reqs_sorted(entries),
    ensures
        reqs_sorted(spec_filter_finish(entries, group, done_batch)),
        forall|r: RequestId| (#[trigger] reqs_to_map(spec_filter_finish(entries, group, done_batch)).dom().contains(r)) <==> (
            reqs_to_map(entries).dom().contains(r)
            && !(reqs_to_map(entries)[r].group == Some(group)
                && spec_vec_contains(done_batch, r)
                && reqs_to_map(entries)[r].in_flight == 1
                && reqs_to_map(entries)[r].pending == 0)
        ),
        forall|r: RequestId| (#[trigger] reqs_to_map(spec_filter_finish(entries, group, done_batch)).dom().contains(r)) ==> {
            let old_r = reqs_to_map(entries)[r];
            let new_r = reqs_to_map(spec_filter_finish(entries, group, done_batch))[r];
            if old_r.group == Some(group) && spec_vec_contains(done_batch, r) {
                if old_r.in_flight == 1 {
                    new_r == Request { pending: old_r.pending, group: None, in_flight: 0, idle: old_r.idle }
                } else {
                    new_r == Request {
                        pending: old_r.pending,
                        group: Some(group),
                        in_flight: (old_r.in_flight - 1) as u32,
                        idle: old_r.idle,
                    }
                }
            } else {
                new_r == old_r
            }
        },
    decreases entries.len(),
{
    lemma_filter_finish_sorted(entries, group, done_batch);
    let out = spec_filter_finish(entries, group, done_batch);
    if entries.len() == 0 {
        assert(out =~= Seq::empty());
        assert forall|r: RequestId| !reqs_to_map(entries).dom().contains(r) && !reqs_to_map(out).dom().contains(r) by {
            lemma_reqs_map_absent(entries, r);
            lemma_reqs_map_absent(out, r);
        };
    } else {
        let pre = entries.drop_last();
        let (lid, lr) = entries.last();
        let prev_out = spec_filter_finish(pre, group, done_batch);
        lemma_filter_finish_map(pre, group, done_batch);
        lemma_filter_finish_max(pre, group, done_batch, lid);
        assert forall|i: int| 0 <= i < pre.len() implies pre[i].0 < lid by {
            assert(pre[i].0 == entries[i].0);
            assert(entries[i].0 < entries[entries.len() - 1].0);
        };
        lemma_reqs_map_absent(pre, lid);
        lemma_reqs_map_absent(prev_out, lid);
        lemma_reqs_map_at(entries, entries.len() - 1);

        assert(reqs_to_map(entries) =~= reqs_to_map(pre).insert(lid, lr)) by {
            assert forall|k: RequestId|
                reqs_to_map(entries).dom().contains(k) <==>
                    reqs_to_map(pre).insert(lid, lr).dom().contains(k)
            by {
                if k == lid {
                    lemma_reqs_map_at(entries, entries.len() - 1);
                } else {
                    if reqs_to_map(entries).dom().contains(k) {
                        lemma_reqs_dom_index(entries, k);
                        let j = choose|j: int| 0 <= j < entries.len() && entries[j].0 == k;
                        assert(j < pre.len());
                        lemma_reqs_map_at(pre, j);
                    }
                    if reqs_to_map(pre).dom().contains(k) {
                        lemma_reqs_dom_index(pre, k);
                        let j = choose|j: int| 0 <= j < pre.len() && pre[j].0 == k;
                        lemma_reqs_map_at(entries, j);
                    }
                }
            };
            assert forall|k: RequestId| reqs_to_map(entries).dom().contains(k) implies
                reqs_to_map(entries)[k] == reqs_to_map(pre).insert(lid, lr)[k]
            by {
                if k == lid {
                    lemma_reqs_map_at(entries, entries.len() - 1);
                } else {
                    lemma_reqs_dom_index(pre, k);
                    let j = choose|j: int| 0 <= j < pre.len() && pre[j].0 == k;
                    lemma_reqs_map_at(pre, j);
                    lemma_reqs_map_at(entries, j);
                }
            };
        };

        if lr.group == Some(group) && spec_vec_contains(done_batch, lid) && lr.in_flight == 1 && lr.pending == 0 {
            assert(out =~= prev_out);
            assert forall|r: RequestId| reqs_to_map(out).dom().contains(r) <==> (
                reqs_to_map(entries).dom().contains(r)
                && !(reqs_to_map(entries)[r].group == Some(group)
                    && spec_vec_contains(done_batch, r)
                    && reqs_to_map(entries)[r].in_flight == 1
                    && reqs_to_map(entries)[r].pending == 0)
            ) by {
                if r == lid {
                    assert(!reqs_to_map(prev_out).dom().contains(lid));
                    assert(reqs_to_map(entries)[lid] == lr);
                } else {
                    assert(reqs_to_map(prev_out).dom().contains(r) <==> (
                        reqs_to_map(pre).dom().contains(r)
                        && !(reqs_to_map(pre)[r].group == Some(group)
                            && spec_vec_contains(done_batch, r)
                            && reqs_to_map(pre)[r].in_flight == 1
                            && reqs_to_map(pre)[r].pending == 0)
                    ));
                    assert(reqs_to_map(entries).dom().contains(r) == reqs_to_map(pre).dom().contains(r));
                    if reqs_to_map(pre).dom().contains(r) {
                        assert(reqs_to_map(entries)[r] == reqs_to_map(pre)[r]);
                    }
                }
            };
        } else {
            let kept_r = if lr.group == Some(group) && spec_vec_contains(done_batch, lid) {
                if lr.in_flight == 1 {
                    Request { pending: lr.pending, group: None, in_flight: 0, idle: lr.idle }
                } else {
                    Request {
                        pending: lr.pending,
                        group: Some(group),
                        in_flight: (lr.in_flight - 1) as u32,
                        idle: lr.idle,
                    }
                }
            } else {
                lr
            };
            assert(out =~= prev_out.push((lid, kept_r)));
            assert(reqs_to_map(out) =~= reqs_to_map(prev_out).insert(lid, kept_r)) by {
                assert forall|k: RequestId|
                    reqs_to_map(out).dom().contains(k) <==>
                        reqs_to_map(prev_out).insert(lid, kept_r).dom().contains(k)
                by {
                    if k == lid {
                        lemma_reqs_map_at(out, out.len() - 1);
                    } else {
                        if reqs_to_map(out).dom().contains(k) {
                            lemma_reqs_dom_index(out, k);
                            let j = choose|j: int| 0 <= j < out.len() && out[j].0 == k;
                            assert(j < prev_out.len());
                            lemma_reqs_map_at(prev_out, j);
                        }
                        if reqs_to_map(prev_out).dom().contains(k) {
                            lemma_reqs_dom_index(prev_out, k);
                            let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j].0 == k;
                            lemma_reqs_map_at(out, j);
                        }
                    }
                };
                assert forall|k: RequestId| reqs_to_map(out).dom().contains(k) implies
                    reqs_to_map(out)[k] == reqs_to_map(prev_out).insert(lid, kept_r)[k]
                by {
                    if k == lid {
                        lemma_reqs_map_at(out, out.len() - 1);
                    } else {
                        lemma_reqs_dom_index(prev_out, k);
                        let j = choose|j: int| 0 <= j < prev_out.len() && prev_out[j].0 == k;
                        lemma_reqs_map_at(prev_out, j);
                        lemma_reqs_map_at(out, j);
                    }
                };
            };
            assert forall|r: RequestId| reqs_to_map(out).dom().contains(r) <==> (
                reqs_to_map(entries).dom().contains(r)
                && !(reqs_to_map(entries)[r].group == Some(group)
                    && spec_vec_contains(done_batch, r)
                    && reqs_to_map(entries)[r].in_flight == 1
                    && reqs_to_map(entries)[r].pending == 0)
            ) by {
                if r == lid {
                    assert(reqs_to_map(out).dom().contains(lid));
                    assert(reqs_to_map(entries)[lid] == lr);
                } else {
                    assert(reqs_to_map(prev_out).dom().contains(r) <==> (
                        reqs_to_map(pre).dom().contains(r)
                        && !(reqs_to_map(pre)[r].group == Some(group)
                            && spec_vec_contains(done_batch, r)
                            && reqs_to_map(pre)[r].in_flight == 1
                            && reqs_to_map(pre)[r].pending == 0)
                    ));
                    assert(reqs_to_map(out).dom().contains(r) == reqs_to_map(prev_out).dom().contains(r));
                    assert(reqs_to_map(entries).dom().contains(r) == reqs_to_map(pre).dom().contains(r));
                    if reqs_to_map(pre).dom().contains(r) {
                        assert(reqs_to_map(entries)[r] == reqs_to_map(pre)[r]);
                    }
                }
            };
        }
    }
}

/// Injectivity bound: every distinct accepted work item before `(bi, wi)` maps to a distinct
/// index in `0..requests.len()` already marked in `seen`, while the current index `idx` was
/// just newly inserted into `seen`, so `req_count < requests.len()`.
proof fn lemma_distinct_req_count_bound(
    requests: Seq<(RequestId, Request)>,
    batches: Seq<Batch>,
    bi: int,
    wi: int,
    seen: &IndexSet,
    req_count: int,
)
    requires
        reqs_sorted(requests),
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
        seen.wf(),
        seen.len_spec() == requests.len(),
        forall|pb: int, pw: int|
            0 <= pb < bi && 0 <= pw < batches[pb].work@.len() ==>
                reqs_to_map(requests).dom().contains(batches[pb].work@[pw].request),
        forall|pw: int|
            0 <= pw <= wi ==>
                reqs_to_map(requests).dom().contains(batches[bi].work@[pw].request),
        forall|pb1: int, pw1: int, pb2: int, pw2: int|
            0 <= pb1 < bi && 0 <= pw1 < batches[pb1].work@.len()
            && 0 <= pb2 < bi && 0 <= pw2 < batches[pb2].work@.len()
            && (pb1 != pb2 || pw1 != pw2) ==>
                batches[pb1].work@[pw1].request != batches[pb2].work@[pw2].request,
        forall|pb: int, pw1: int, pw2: int|
            0 <= pb < bi && 0 <= pw1 < batches[pb].work@.len()
            && 0 <= pw2 <= wi ==>
                batches[pb].work@[pw1].request != batches[bi].work@[pw2].request,
        forall|pw1: int, pw2: int|
            0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 ==>
                batches[bi].work@[pw1].request != batches[bi].work@[pw2].request,
        req_count == spec_total_requests(batches.subrange(0, bi)) + wi,
    ensures
        req_count < requests.len(),
{
    let ids_seq = requests.map_values(|e: (RequestId, Request)| e.0);
    let req_ids: Set<RequestId> = ids_seq.to_set();
    let seen_ids = spec_prefix_work_set(batches, bi, wi);
    lemma_prefix_work_set_card(batches, bi, wi);
    assert(seen_ids.len() == req_count + 1);
    assert(seen_ids.subset_of(req_ids)) by {
        assert forall|r: RequestId| seen_ids.contains(r) implies req_ids.contains(r) by {
            lemma_prefix_work_set_mem(batches, bi, wi, r);
            assert(reqs_to_map(requests).dom().contains(r));
            let k = choose|k: int| 0 <= k < requests.len() && requests[k].0 == r;
            assert(ids_seq[k] == r);
        };
    };
    lemma_seq_to_set_len_le(ids_seq);
    vstd::set_lib::lemma_len_subset(seen_ids, req_ids);
}

proof fn lemma_seq_to_set_len_le<T>(s: Seq<T>)
    ensures
        s.to_set().len() <= s.len(),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(s.to_set() =~= Set::empty());
    } else {
        let pre = s.drop_last();
        lemma_seq_to_set_len_le(pre);
        assert(s.to_set() =~= pre.to_set().insert(s.last())) by {
            assert forall|x: T| s.to_set().contains(x) <==> pre.to_set().insert(s.last()).contains(x) by {
                if s.to_set().contains(x) {
                    let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
                    if i < s.len() - 1 {
                        assert(pre[i] == x);
                    }
                }
                if pre.to_set().contains(x) {
                    let i = choose|i: int| 0 <= i < pre.len() && pre[i] == x;
                    assert(s[i] == x);
                }
                if x == s.last() {
                    assert(s[s.len() - 1] == x);
                }
            };
        };
    }
}

spec fn spec_work_set(work: Seq<Work>) -> Set<RequestId>
    decreases work.len(),
{
    if work.len() == 0 {
        Set::empty()
    } else {
        spec_work_set(work.drop_last()).insert(work.last().request)
    }
}

spec fn spec_batches_work_set(batches: Seq<Batch>) -> Set<RequestId>
    decreases batches.len(),
{
    if batches.len() == 0 {
        Set::empty()
    } else {
        spec_batches_work_set(batches.drop_last()).union(spec_work_set(batches.last().work@))
    }
}

spec fn spec_prefix_work_set(batches: Seq<Batch>, bi: int, wi: int) -> Set<RequestId> {
    spec_batches_work_set(batches.subrange(0, bi))
.union(spec_work_set(batches[bi].work@.subrange(0, wi + 1)))
}

proof fn lemma_work_set_mem(work: Seq<Work>, r: RequestId)
    ensures
        spec_work_set(work).contains(r) <==> exists|i: int| 0 <= i < work.len() && work[i].request == r,
    decreases work.len(),
{
    if work.len() > 0 {
        lemma_work_set_mem(work.drop_last(), r);
        if exists|i: int| 0 <= i < work.len() && work[i].request == r {
            let i = choose|i: int| 0 <= i < work.len() && work[i].request == r;
            if i < work.len() - 1 {
                assert(work.drop_last()[i].request == r);
            }
        }
    }
}

proof fn lemma_batches_work_set_mem(batches: Seq<Batch>, r: RequestId)
    ensures
        spec_batches_work_set(batches).contains(r) <==> spec_batches_mention(batches, r),
    decreases batches.len(),
{
    if batches.len() > 0 {
        lemma_batches_work_set_mem(batches.drop_last(), r);
        lemma_work_set_mem(batches.last().work@, r);
        if spec_batches_mention(batches, r) {
            let (bi, wi) = choose|bi: int, wi: int|
                0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len()
                && batches[bi].work@[wi].request == r;
            if bi < batches.len() - 1 {
                assert(batches.drop_last()[bi].work@[wi].request == r);
            }
        }
    }
}

proof fn lemma_prefix_work_set_mem(batches: Seq<Batch>, bi: int, wi: int, r: RequestId)
    requires
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
    ensures
        spec_prefix_work_set(batches, bi, wi).contains(r) <==> (
            spec_batches_mention(batches.subrange(0, bi), r)
            || exists|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r
        ),
{
    let cur_w = batches[bi].work@.subrange(0, wi + 1);
    lemma_batches_work_set_mem(batches.subrange(0, bi), r);
    lemma_work_set_mem(cur_w, r);
    if exists|pw: int| 0 <= pw < cur_w.len() && cur_w[pw].request == r {
        let pw = choose|pw: int| 0 <= pw < cur_w.len() && cur_w[pw].request == r;
        assert(0 <= pw <= wi && batches[bi].work@[pw].request == r);
    }
    if exists|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r {
        let pw = choose|pw: int| 0 <= pw <= wi && batches[bi].work@[pw].request == r;
        assert(0 <= pw < cur_w.len() && cur_w[pw].request == r);
    }
}

proof fn lemma_work_set_card(work: Seq<Work>)
    requires
        forall|i: int, j: int| 0 <= i < work.len() && 0 <= j < work.len() && i != j ==>
            work[i].request != work[j].request,
    ensures
        spec_work_set(work).len() == work.len(),
    decreases work.len(),
{
    if work.len() > 0 {
        let pre = work.drop_last();
        lemma_work_set_card(pre);
        lemma_work_set_mem(pre, work.last().request);
        assert(!spec_work_set(pre).contains(work.last().request)) by {
            if exists|i: int| 0 <= i < pre.len() && pre[i].request == work.last().request {
                let i = choose|i: int| 0 <= i < pre.len() && pre[i].request == work.last().request;
                assert(work[i].request == work[work.len() - 1].request);
                assert(i != work.len() - 1);
            }
        };
    }
}

proof fn lemma_batches_work_set_card(batches: Seq<Batch>)
    requires
        forall|b1: int, w1: int, b2: int, w2: int|
            0 <= b1 < batches.len() && 0 <= w1 < batches[b1].work@.len()
            && 0 <= b2 < batches.len() && 0 <= w2 < batches[b2].work@.len()
            && (b1 != b2 || w1 != w2) ==>
                batches[b1].work@[w1].request != batches[b2].work@[w2].request,
    ensures
        spec_batches_work_set(batches).len() == spec_total_requests(batches),
    decreases batches.len(),
{
    if batches.len() > 0 {
        let pre = batches.drop_last();
        let last_w = batches.last().work@;
        lemma_batches_work_set_card(pre);
        lemma_work_set_card(last_w);
        let s1 = spec_batches_work_set(pre);
        let s2 = spec_work_set(last_w);
        assert(s1.disjoint(s2)) by {
            assert forall|r: RequestId| !(s1.contains(r) && s2.contains(r)) by {
                lemma_batches_work_set_mem(pre, r);
                lemma_work_set_mem(last_w, r);
                if s1.contains(r) && s2.contains(r) {
                    let (pb, pw) = choose|pb: int, pw: int|
                        0 <= pb < pre.len() && 0 <= pw < pre[pb].work@.len()
                        && pre[pb].work@[pw].request == r;
                    let lw = choose|lw: int| 0 <= lw < last_w.len() && last_w[lw].request == r;
                    assert(batches[pb].work@[pw].request == batches[batches.len() - 1].work@[lw].request);
                    assert(pb != batches.len() - 1);
                }
            };
        };
        vstd::set_lib::lemma_set_disjoint_lens(s1, s2);
    }
}

proof fn lemma_prefix_work_set_card(batches: Seq<Batch>, bi: int, wi: int)
    requires
        0 <= bi < batches.len(),
        0 <= wi < batches[bi].work@.len(),
        forall|pb1: int, pw1: int, pb2: int, pw2: int|
            0 <= pb1 < bi && 0 <= pw1 < batches[pb1].work@.len()
            && 0 <= pb2 < bi && 0 <= pw2 < batches[pb2].work@.len()
            && (pb1 != pb2 || pw1 != pw2) ==>
                batches[pb1].work@[pw1].request != batches[pb2].work@[pw2].request,
        forall|pb: int, pw1: int, pw2: int|
            0 <= pb < bi && 0 <= pw1 < batches[pb].work@.len()
            && 0 <= pw2 <= wi ==>
                batches[pb].work@[pw1].request != batches[bi].work@[pw2].request,
        forall|pw1: int, pw2: int|
            0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 ==>
                batches[bi].work@[pw1].request != batches[bi].work@[pw2].request,
    ensures
        spec_prefix_work_set(batches, bi, wi).len()
            == spec_total_requests(batches.subrange(0, bi)) + wi + 1,
{
    let pre_b = batches.subrange(0, bi);
    let cur_w = batches[bi].work@.subrange(0, wi + 1);
    lemma_batches_work_set_card(pre_b);
    lemma_work_set_card(cur_w);
    let s1 = spec_batches_work_set(pre_b);
    let s2 = spec_work_set(cur_w);
    assert(s1.disjoint(s2)) by {
        assert forall|r: RequestId| !(s1.contains(r) && s2.contains(r)) by {
            lemma_batches_work_set_mem(pre_b, r);
            lemma_work_set_mem(cur_w, r);
            if s1.contains(r) && s2.contains(r) {
                let (pb, pw1) = choose|pb: int, pw1: int|
                    0 <= pb < pre_b.len() && 0 <= pw1 < pre_b[pb].work@.len()
                    && pre_b[pb].work@[pw1].request == r;
                let pw2 = choose|pw2: int| 0 <= pw2 < cur_w.len() && cur_w[pw2].request == r;
                assert(batches[pb].work@[pw1].request == batches[bi].work@[pw2].request);
            }
        };
    };
    vstd::set_lib::lemma_set_disjoint_lens(s1, s2);
}

proof fn lemma_reqs_insert_map(
    old_e: Seq<(RequestId, Request)>,
    new_e: Seq<(RequestId, Request)>,
    ins: int,
    id: RequestId,
    req: Request,
)
    requires
        reqs_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, req)),
    ensures
        reqs_sorted(new_e),
        reqs_to_map(new_e) =~= reqs_to_map(old_e).insert(id, req),
{
    let n = old_e.len();
    assert(reqs_sorted(new_e)) by {
        assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
            if b < ins {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b]);
            } else if a > ins {
                assert(new_e[a] == old_e[a - 1]);
                assert(new_e[b] == old_e[b - 1]);
            } else if b == ins {
                assert(new_e[a] == old_e[a]);
            } else if a == ins {
                assert(new_e[b] == old_e[b - 1]);
            } else {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b - 1]);
                assert(old_e[a].0 < id);
                assert(id < old_e[b - 1].0);
            }
        };
    };
    let target = reqs_to_map(old_e).insert(id, req);
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_reqs_map_at(new_e, ins);
        } else {
            if reqs_to_map(old_e).dom().contains(k) {
                lemma_reqs_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_reqs_map_at(new_e, j);
                } else {
                    lemma_reqs_map_at(new_e, j + 1);
                }
            }
            if reqs_to_map(new_e).dom().contains(k) {
                lemma_reqs_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_reqs_map_at(old_e, j);
                } else {
                    lemma_reqs_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) implies
        reqs_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_reqs_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(reqs_to_map(old_e).dom().contains(k));
            lemma_reqs_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_reqs_map_at(old_e, j);
            if j < ins {
                lemma_reqs_map_at(new_e, j);
            } else {
                lemma_reqs_map_at(new_e, j + 1);
            }
        }
    };
}

impl Scheduler {
    fn handle_arrived(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_arrived(*old(self), *final(self), request, pending),
    {
        let n = self.requests.len();
        // O(1) fast path when request IDs arrive in strictly increasing order.
        if n == 0 || self.requests[n - 1].0 < request {
            let req = Request {
                pending,
                group: None,
                in_flight: 0,
                idle: 0,
            };
            self.requests.push((request, req));
            proof {
                assert forall|i: int| 0 <= i < old(self).requests@.len() implies
                    old(self).requests@[i].0 < request
                by {
                    if i < n - 1 {
                        assert(old(self).requests@[i].0 < old(self).requests@[n - 1].0);
                    }
                };
                lemma_reqs_map_absent(old(self).requests@, request);
                assert(self.requests@ =~= old(self).requests@.insert(n as int, (request, req)));
                lemma_reqs_insert_map(old(self).requests@, self.requests@, n as int, request, req);
                assert forall|g: int| 0 <= g < self.running@.len() implies
                    spec_queue_count(self.group_batches@[g]@, request) == 0
                by {
                    lemma_queue_count_zero_iff(self.group_batches@[g]@, request);
                    assert forall|bi: int| 0 <= bi < self.group_batches@[g]@.len() implies
                        !spec_vec_contains(self.group_batches@[g]@[bi]@, request)
                    by {
                        if spec_vec_contains(self.group_batches@[g]@[bi]@, request) {
                            let wi = choose|wi: int| 0 <= wi < self.group_batches@[g]@[bi]@.len()
                                && self.group_batches@[g]@[bi]@[wi] == request;
                            assert(old(self).spec_req_map().dom().contains(self.group_batches@[g]@[bi]@[wi]));
                        }
                    };
                };
                assert(self.spec_requests_map()
                    =~= old(self).spec_requests_map().insert(request, (pending, None, 0u32, 0u32)));
            }
        } else {
            match self.search_request(request) {
                Ok(_) => {}
                Err(pos) => {
                    let req = Request {
                        pending,
                        group: None,
                        in_flight: 0,
                        idle: 0,
                    };
                    self.requests.insert(pos, (request, req));
                    proof {
                        lemma_reqs_insert_map(old(self).requests@, self.requests@, pos as int, request, req);
                        assert forall|g: int| 0 <= g < self.running@.len() implies
                            spec_queue_count(self.group_batches@[g]@, request) == 0
                        by {
                            lemma_queue_count_zero_iff(self.group_batches@[g]@, request);
                            assert forall|bi: int| 0 <= bi < self.group_batches@[g]@.len() implies
                                !spec_vec_contains(self.group_batches@[g]@[bi]@, request)
                            by {
                                if spec_vec_contains(self.group_batches@[g]@[bi]@, request) {
                                    let wi = choose|wi: int| 0 <= wi < self.group_batches@[g]@[bi]@.len()
                                        && self.group_batches@[g]@[bi]@[wi] == request;
                                    assert(old(self).spec_req_map().dom().contains(self.group_batches@[g]@[bi]@[wi]));
                                }
                            };
                        };
                        assert(self.spec_requests_map()
                            =~= old(self).spec_requests_map().insert(request, (pending, None, 0u32, 0u32)));
                    }
                }
            }
        }
    }

    fn handle_demand(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_demand(*old(self), *final(self), request, pending),
    {
        if let Ok(idx) = self.search_request(request) {
            let group = self.requests[idx].1.group;
            let in_flight = self.requests[idx].1.in_flight;
            let idle = self.requests[idx].1.idle;
            self.requests.set(
                idx,
                (
                    request,
                    Request {
                        pending,
                        group,
                        in_flight,
                        idle,
                    },
                ),
            );
            proof {
                assert(reqs_sorted(self.requests@));
                let old_r = old(self).spec_requests_map()[request];
                assert(self.spec_req_map().dom() =~= old(self).spec_req_map().dom()) by {
                    assert forall|k: RequestId|
                        self.spec_req_map().dom().contains(k) <==> old(self).spec_req_map().dom().contains(k)
                    by {
                        if old(self).spec_req_map().dom().contains(k) {
                            lemma_reqs_dom_index(old(self).requests@, k);
                            let j = choose|j: int| 0 <= j < old(self).requests@.len()
                                && old(self).requests@[j].0 == k;
                            lemma_reqs_map_at(self.requests@, j);
                        }
                        if self.spec_req_map().dom().contains(k) {
                            lemma_reqs_dom_index(self.requests@, k);
                            let j = choose|j: int| 0 <= j < self.requests@.len()
                                && self.requests@[j].0 == k;
                            lemma_reqs_map_at(old(self).requests@, j);
                        }
                    };
                };
                assert(self.spec_requests_map()
                    =~= old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3)))
                by {
                    assert forall|k: RequestId| self.spec_requests_map().dom().contains(k) implies
                        self.spec_requests_map()[k]
                            == old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3))[k]
                    by {
                        lemma_reqs_dom_index(self.requests@, k);
                        let j = choose|j: int| 0 <= j < self.requests@.len()
                            && self.requests@[j].0 == k;
                        lemma_reqs_map_at(old(self).requests@, j);
                        lemma_reqs_map_at(self.requests@, j);
                    };
                };
            }
        }
    }

    #[verifier::rlimit(30)]
    fn handle_picked(&mut self, batches: Vec<Batch>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_picked(*old(self), *final(self), batches@),
    {
        match self.check_and_mark(&batches) {
            // A refused answer changes nothing: its fault is the step's only output.
            Err(fault) => {
                let ghost f = fault;
                self.outputs.push_back(Output::Fault(fault));
                proof {
                    assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Fault(f)));
                    assert(Self::spec_picked_refused(*old(self), *self, batches@));
                }
            }
            Ok(seen) => {
                let ghost orig_batches = batches@;
                self.judge_stall_marked(&seen, Ghost(orig_batches));
                let ghost mid = *self;
                proof {
                    assert(mid.spec_batches_valid(orig_batches)) by {
                        assert forall|r: RequestId| mid.spec_requests_map().dom().contains(r) <==>
                            old(self).spec_requests_map().dom().contains(r)
                        by {
                            if old(self).spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(old(self).requests@, r);
                                let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                    && old(self).requests@[k].0 == r;
                                lemma_reqs_map_at(mid.requests@, k);
                            }
                            if mid.spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(mid.requests@, r);
                                let k = choose|k: int| 0 <= k < mid.requests@.len()
                                    && mid.requests@[k].0 == r;
                                lemma_reqs_map_at(old(self).requests@, k);
                            }
                        };
                        assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies
                            mid.spec_requests_map()[r].0 == old(self).spec_requests_map()[r].0
                            && mid.spec_requests_map()[r].1 == old(self).spec_requests_map()[r].1
                            && mid.spec_requests_map()[r].2 == old(self).spec_requests_map()[r].2
                        by {
                            lemma_reqs_dom_index(old(self).requests@, r);
                            let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                && old(self).requests@[k].0 == r;
                            lemma_reqs_map_at(old(self).requests@, k);
                            lemma_reqs_map_at(mid.requests@, k);
                        };
                    };
                }
                self.launch_valid(batches);
                proof {
                    assert(Self::spec_picked_accepted(*old(self), *self, orig_batches)) by {
                        assert forall|r: RequestId|
                            self.spec_requests_map().dom().contains(r) <==>
                                old(self).spec_requests_map().dom().contains(r)
                        by {
                            if old(self).spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(old(self).requests@, r);
                                let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                    && old(self).requests@[k].0 == r;
                                lemma_reqs_map_at(self.requests@, k);
                            }
                            if self.spec_requests_map().dom().contains(r) {
                                lemma_reqs_dom_index(self.requests@, r);
                                let k = choose|k: int| 0 <= k < self.requests@.len()
                                    && self.requests@[k].0 == r;
                                lemma_reqs_map_at(old(self).requests@, k);
                            }
                        };
                        assert(self.spec_requests_map().dom() =~= old(self).spec_requests_map().dom());
                        assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies {
                            let old_r = old(self).spec_requests_map()[r];
                            let new_r = self.spec_requests_map()[r];
                            &&& new_r.3 == Self::spec_next_idle(*old(self), orig_batches, r)
                            &&& if spec_batches_mention(orig_batches, r) {
                                exists|bi: int, wi: int|
                                    0 <= bi < orig_batches.len()
                                    && 0 <= wi < orig_batches[bi].work@.len()
                                    && orig_batches[bi].work@[wi].request == r
                                    && new_r.0 == old_r.0 - orig_batches[bi].work@[wi].tokens
                                    && new_r.1 == Some(orig_batches[bi].group)
                                    && new_r.2 == old_r.2 + 1
                            } else {
                                new_r.0 == old_r.0 && new_r.1 == old_r.1 && new_r.2 == old_r.2
                            }
                        } by {
                            lemma_reqs_dom_index(old(self).requests@, r);
                            let k = choose|k: int| 0 <= k < old(self).requests@.len()
                                && old(self).requests@[k].0 == r;
                            lemma_reqs_map_at(old(self).requests@, k);
                            lemma_reqs_map_at(mid.requests@, k);
                            lemma_reqs_map_at(self.requests@, k);
                        };
                        if Self::spec_step_stalled(*old(self), orig_batches) {
                            let (sr, st) = choose|stalled_req: RequestId, steps: u32|
                                old(self).spec_ready(stalled_req)
                                && !spec_batches_mention(orig_batches, stalled_req)
                                && steps == Self::spec_next_idle(*old(self), orig_batches, stalled_req)
                                && steps > old(self).stall
                                && mid.outputs.view() =~= old(self).outputs.view()
                                    .push(Output::Fault(Fault::Stalled { request: stalled_req, steps }));
                            assert(self.spec_outputs() =~= old(self).spec_outputs()
                                .push(Output::Fault(Fault::Stalled { request: sr, steps: st }))
                                + spec_launch_outputs(orig_batches));
                        } else {
                            assert(self.spec_outputs() =~= old(self).spec_outputs() + spec_launch_outputs(orig_batches));
                        }
                    };
                }
            }
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
    fn handle_dropped(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_dropped(*old(self), *final(self), request),
    {
        if let Ok(idx) = self.search_request(request) {
            let rgroup = self.requests[idx].1.group;
            if let Some(g) = rgroup {
                let g_idx = g as usize;
                let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
                strip_req_from_queue(&mut g_q, request);
                let _ = vec_replace(&mut self.group_batches, g_idx, g_q);
            }
            let _ = self.requests.remove(idx);
            proof {
                let n = old(self).requests@.len();
                assert(reqs_sorted(self.requests@)) by {
                    assert forall|a: int, b: int| 0 <= a < b < self.requests@.len() implies
                        self.requests@[a].0 < self.requests@[b].0
                    by {
                        let oa = if a < idx as int { a } else { a + 1 };
                        let ob = if b < idx as int { b } else { b + 1 };
                        assert(self.requests@[a] == old(self).requests@[oa]);
                        assert(self.requests@[b] == old(self).requests@[ob]);
                        assert(oa < ob);
                    };
                };
                assert(self.spec_requests_map()
                    =~= old(self).spec_requests_map().remove(request))
                by {
                    assert forall|k: RequestId|
                        self.spec_requests_map().dom().contains(k) <==>
                            old(self).spec_requests_map().remove(request).dom().contains(k)
                    by {
                        if self.spec_requests_map().dom().contains(k) {
                            lemma_reqs_dom_index(self.requests@, k);
                            let j = choose|j: int| 0 <= j < self.requests@.len()
                                && self.requests@[j].0 == k;
                            let oj = if j < idx as int { j } else { j + 1 };
                            assert(old(self).requests@[oj].0 == k);
                            assert(oj != idx as int);
                            if oj < idx as int {
                                assert(old(self).requests@[oj].0 < old(self).requests@[idx as int].0);
                            } else {
                                assert(old(self).requests@[idx as int].0 < old(self).requests@[oj].0);
                            }
                            lemma_reqs_map_at(old(self).requests@, oj);
                        }
                        if old(self).spec_requests_map().remove(request).dom().contains(k) {
                            lemma_reqs_dom_index(old(self).requests@, k);
                            let oj = choose|oj: int| 0 <= oj < n && old(self).requests@[oj].0 == k;
                            assert(oj != idx as int);
                            let j = if oj < idx as int { oj } else { oj - 1 };
                            assert(self.requests@[j].0 == k);
                            lemma_reqs_map_at(self.requests@, j);
                        }
                    };
                    assert forall|k: RequestId| self.spec_requests_map().dom().contains(k) implies
                        self.spec_requests_map()[k]
                            == old(self).spec_requests_map().remove(request)[k]
                    by {
                        lemma_reqs_dom_index(self.requests@, k);
                        let j = choose|j: int| 0 <= j < self.requests@.len()
                            && self.requests@[j].0 == k;
                        let oj = if j < idx as int { j } else { j + 1 };
                        lemma_reqs_map_at(self.requests@, j);
                        lemma_reqs_map_at(old(self).requests@, oj);
                    };
                };
                assert(self.spec_req_map().dom() =~= old(self).spec_req_map().dom().remove(request));
                assert forall|g: int, bi: int, wi: int|
                    0 <= g < self.group_batches@.len()
                    && 0 <= bi < self.group_batches@[g]@.len()
                    && 0 <= wi < self.group_batches@[g]@[bi]@.len()
                    implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
                by {
                    let id = self.group_batches@[g]@[bi]@[wi];
                    if rgroup == Some(g as GroupId) {
                        assert(id != request);
                        assert(spec_vec_contains(old(self).group_batches@[g]@[bi]@, id));
                        let owi = choose|owi: int| 0 <= owi < old(self).group_batches@[g]@[bi]@.len()
                            && old(self).group_batches@[g]@[bi]@[owi] == id;
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[owi]));
                    } else {
                        assert(self.group_batches@[g] == old(self).group_batches@[g]);
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[wi]));
                        lemma_queue_count_zero_iff(old(self).group_batches@[g]@, request);
                        assert(!spec_vec_contains(old(self).group_batches@[g]@[bi]@, request));
                        assert(id != request);
                    }
                };
                assert forall|j: int| 0 <= j < self.requests@.len() implies {
                    let id = (#[trigger] self.requests@[j]).0;
                    let r = self.requests@[j].1;
                    match r.group {
                        Some(g) => {
                            &&& (g as int) < self.running@.len()
                            &&& r.in_flight >= 1
                            &&& r.in_flight <= self.running@[g as int]
                            &&& r.in_flight as nat == spec_queue_count(self.group_batches@[g as int]@, id)
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() && g2 != g as int ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        }
                        None => {
                            &&& r.in_flight == 0
                            &&& forall|g2: int| 0 <= g2 < self.running@.len() ==>
                                spec_queue_count(self.group_batches@[g2]@, id) == 0
                        }
                    }
                } by {
                    let oj = if j < idx as int { j } else { j + 1 };
                    assert(self.requests@[j] == old(self).requests@[oj]);
                    let id = self.requests@[j].0;
                    assert(id != request) by {
                        if oj < idx as int {
                            assert(old(self).requests@[oj].0 < old(self).requests@[idx as int].0);
                        } else {
                            assert(old(self).requests@[idx as int].0 < old(self).requests@[oj].0);
                        }
                    };
                    assert forall|g2: int| 0 <= g2 < self.running@.len() implies
                        spec_queue_count(self.group_batches@[g2]@, id)
                            == spec_queue_count(old(self).group_batches@[g2]@, id)
                    by {
                        if rgroup != Some(g2 as GroupId) {
                            assert(self.group_batches@[g2] == old(self).group_batches@[g2]);
                        }
                    };
                };
            }
        } else {
            proof {
                assert(self.spec_requests_map() =~= old(self).spec_requests_map().remove(request));
            }
        }
    }
}

impl Machine for Scheduler {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_sched_next(pre, post, input)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Arrived { request, pending } => self.handle_arrived(request, pending),
            Input::Demand { request, pending } => self.handle_demand(request, pending),
            Input::Picked(batches) => self.handle_picked(batches),
            Input::Finished { group } => self.finish(group),
            Input::Dropped { request } => self.handle_dropped(request),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.outputs.pop_front()
    }
}

// ---------------------------------------------------------------------------
// Scheduler formal safety theorems (S1–S5 from tools/verification/scheduler/README.md)
// ---------------------------------------------------------------------------

/// S1 (step validity & single-writer isolation): every request with an active group in a valid
/// `Scheduler` state names a group with `1 <= in_flight <= running[g] <= queue_depth`, and every
/// accepted `Picked(batches)` schedules distinct requests within pending demand, queue depth,
/// single-group isolation, and budget on distinct groups with capacity.
pub open spec fn spec_sched_s1_safety(s: Scheduler) -> bool {
    &&& forall|g: int| 0 <= g < s.spec_running().len() ==>
        s.spec_running()[g] <= s.spec_budget().queue_depth
    &&& forall|r: RequestId| s.spec_requests_map().dom().contains(r) ==> {
        let entry = s.spec_requests_map()[r];
        match entry.1 {
            Some(g) => (g as int) < s.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= s.spec_running()[g as int],
            None => entry.2 == 0,
        }
    }
}

/// Initiation: `Scheduler::new` satisfies `spec_inv` and S1 safety.
pub proof fn lemma_sched_init_inv(s: Scheduler, groups: u32, budget: Budget, stall: u32)
    requires
        s.spec_inv(),
        Scheduler::spec_init(s, groups, budget, stall),
    ensures
        spec_sched_s1_safety(s),
{
}

/// Refused picks leave all scheduler state untouched and emit only a single `Output::Fault`.
pub proof fn lemma_sched_refused_stutters(
    pre: Scheduler,
    post: Scheduler,
    batches: Seq<Batch>,
)
    requires
        pre.spec_inv(),
        post.spec_inv(),
        Scheduler::spec_picked_refused(pre, post, batches),
    ensures
        Scheduler::spec_state_unchanged(pre, post),
        !pre.spec_batches_valid(batches),
        post.spec_outputs().len() == pre.spec_outputs().len() + 1,
        exists|f: Fault| post.spec_outputs().last() == Output::Fault(f),
{
    let f = choose|f: Fault| post.spec_outputs() =~= pre.spec_outputs().push(Output::Fault(f));
    assert(post.spec_outputs().last() == Output::Fault(f));
}

/// S1 & S2 preservation across any `spec_sched_next` transition:
/// - S1: every active request's group stays within `1 <= in_flight <= running[g] <= queue_depth`,
///   and no accepted step exceeds pending tokens, budget, queue depth, or double-schedules any
///   request or group.
/// - S2 (watchdog progress guard): on an accepted `Picked` step while a group is free, every
///   ready request either receives tokens (resetting `idle = 0`) or increments `idle`, emitting
///   `Fault::Stalled` as soon as `idle > stall`.
pub proof fn lemma_sched_next_safety(
    pre: Scheduler,
    post: Scheduler,
    input: Input,
)
    requires
        pre.spec_inv(),
        post.spec_inv(),
        Scheduler::spec_sched_next(pre, post, input),
    ensures
        spec_sched_s1_safety(post),
        match input {
            Input::Picked(batches) =>
                if pre.spec_batches_valid(batches@) {
                    &&& Scheduler::spec_picked_accepted(pre, post, batches@)
                    &&& forall|r: RequestId| pre.spec_any_group_free() && pre.spec_ready(r) ==> (
                        if spec_batches_mention(batches@, r) {
                            post.spec_requests_map()[r].3 == 0
                            && post.spec_requests_map()[r].0 < pre.spec_requests_map()[r].0
                            && post.spec_requests_map()[r].1.is_some()
                            && post.spec_requests_map()[r].2 == 1
                        } else {
                            post.spec_requests_map()[r].3 == spec_sat_inc_u32(pre.spec_requests_map()[r].3)
                            && (post.spec_requests_map()[r].3 > pre.spec_stall()
                                ==> Scheduler::spec_step_stalled(pre, batches@))
                        }
                    )
                } else {
                    Scheduler::spec_state_unchanged(pre, post)
                },
            _ => true,
        },
{
    assert forall|r: RequestId| post.spec_requests_map().dom().contains(r) implies {
        let entry = post.spec_requests_map()[r];
        match entry.1 {
            Some(g) => (g as int) < post.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= post.spec_running()[g as int],
            None => entry.2 == 0,
        }
    } by {
        let i = choose|i: int| 0 <= i < post.requests@.len() && post.requests@[i].0 == r;
        lemma_reqs_map_at(post.requests@, i);
    };
}

// ---------------------------------------------------------------------------
// Ghost KvScheduler.tla buffer-pool / host-tier laws (S3, S4, S5)
// ---------------------------------------------------------------------------

/// Abstract `KvScheduler.tla` region capacity view & host-tier state proving S3 (stale view
/// agreement & no `Full` loop), S4 (A2 stamp bound), and S5 (host re-offer monotonicity).
pub ghost struct KvViewModel {
    /// Pool's `available` word (`wA`) and host free units (`wH`).
    pub word_avail: nat,
    pub word_host_free: nat,
    /// Scheduler's computed `available` (`avail`), `stale` flag, and installed head / order.
    pub avail: nat,
    pub stale: bool,
    pub beyond_head: nat,
    pub fulls_this_step: nat,
    /// Stamped requests `(stamp, min_launched)` in flight (`StampedReqs`).
    pub stamped: Set<(nat, nat)>,
    /// Host store counter (`stores`) and refused host offers `key -> (refused_stores, refused_wH)`.
    pub host_stores: nat,
    pub refused: Map<nat, (nat, nat)>,
}

/// S3 (`ObsFullStale` & `ObsAgrees`): a `Full` leaves `stale == true`, and a stale view never
/// counts units beyond the buffer pool's `available` word (`avail <= word_avail`).
pub open spec fn spec_s3_view_agrees(v: KvViewModel) -> bool {
    &&& (v.fulls_this_step > 0 ==> v.stale)
    &&& (v.stale ==> v.avail <= v.word_avail)
}

/// S4 (`Stamps`, A2): every stamped request carries `stamp >= min_launched`.
pub open spec fn spec_s4_stamps(v: KvViewModel) -> bool {
    forall|q: (nat, nat)| v.stamped.contains(q) ==> q.0 >= q.1
}

/// S5 (`NoStoreLoop` guard): a refused key is re-offered to the host tier only after a host
/// store succeeded (`host_stores > refused_stores`) or host free units rose (`word_host_free > refused_wH`).
pub open spec fn spec_s5_can_reoffer(v: KvViewModel, key: nat) -> bool {
    v.refused.dom().contains(key)
    && (v.host_stores > v.refused[key].0 || v.word_host_free > v.refused[key].1)
}

/// `ReadCap` + `ApplyFull` transition of `KvScheduler.tla` (`Kv::read_capacity` / `Kv::judge_view`).
pub open spec fn spec_kv_read_cap_step(
    pre: KvViewModel,
    post: KvViewModel,
    got_full: bool,
    new_w_a: nat,
    new_beyond: nat,
    left_head: nat,
    taking: nat,
) -> bool {
    let stale1 = pre.stale || got_full;
    let raw: int = new_w_a as int
        + (if stale1 { 0int } else { new_beyond as int })
        - left_head as int
        - taking as int;
    let avail1: nat = if raw > 0 { raw as nat } else { 0nat };
    &&& post.stale == stale1
    &&& post.word_avail == new_w_a
    &&& post.avail == avail1
    &&& post.fulls_this_step == if got_full { pre.fulls_this_step + 1 } else { 0nat }
    &&& post.stamped == pre.stamped
    &&& post.host_stores == pre.host_stores
    &&& post.word_host_free == pre.word_host_free
    &&& post.refused == pre.refused
}

/// Proves S3 (`FullStale` & `ObsAgrees`) is preserved across `ReadCap` / `ApplyFull`.
pub proof fn lemma_kv_s3_preserved(
    pre: KvViewModel,
    post: KvViewModel,
    got_full: bool,
    new_w_a: nat,
    new_beyond: nat,
    left_head: nat,
    taking: nat,
)
    requires
        spec_s3_view_agrees(pre),
        spec_kv_read_cap_step(pre, post, got_full, new_w_a, new_beyond, left_head, taking),
    ensures
        spec_s3_view_agrees(post),
{
}

/// Proves S4 (`Stamps`) is preserved when submitting a request stamped with `stamp >= min_launched`.
pub proof fn lemma_kv_s4_preserved(pre: KvViewModel, post: KvViewModel, stamp: nat, min_launched: nat)
    requires
        spec_s4_stamps(pre),
        stamp >= min_launched,
        post.stamped =~= pre.stamped.insert((stamp, min_launched)),
    ensures
        spec_s4_stamps(post),
{
}

/// Proves S5 (`NoStoreLoop`): immediately after a store refusal at `(host_stores, word_host_free)`,
/// re-offering that key is forbidden until either `host_stores` or `word_host_free` strictly rises.
pub proof fn lemma_kv_s5_no_immediate_reoffer(pre: KvViewModel, post: KvViewModel, key: nat)
    requires
        post.host_stores == pre.host_stores,
        post.word_host_free == pre.word_host_free,
        post.refused =~= pre.refused.insert(key, (pre.host_stores, pre.word_host_free)),
    ensures
        !spec_s5_can_reoffer(post, key),
{
}

// ---------------------------------------------------------------------------
// Executor protocol (`KvExecutor.tla`, guarantees A1–A4 / X1–X4)
// ---------------------------------------------------------------------------

/// Position index in a worker group's device block table.
pub type Position = u32;

/// Unit index in the group's buffer pool region.
pub type Unit = u32;

/// Monotonic batch sequence number handed to a worker group (starts at 1).
pub type BatchSeq = u64;

/// Unique identifier for one stamp job handed through the worker ranks.
pub type StampId = u64;

/// One ordered job handed by the scheduler to every rank of a worker group (`KvExecutor.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorJob {
    /// Map `unit` into every rank's device table at `position` (A1).
    Map { position: Position, unit: Unit },
    /// Remove `position` from every rank's device table and stamp it with the rank's last launched
    /// batch (A2).
    Stamp {
        id: StampId,
        position: Position,
        unit: Unit,
    },
    /// Launch batch `seq` reading the entries currently in each rank's table (A4).
    Batch { seq: BatchSeq },
}

/// Inputs reaching [`Executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorInput {
    /// Hand a map job for a newly allocated/pinned `(position, unit)`.
    Map { position: Position, unit: Unit },
    /// Hand a stamp job to unmap and release `position` (holding `unit`).
    Release { position: Position, unit: Unit },
    /// Hand the next batch job to every rank.
    HandBatch,
    /// Rank `rank` applies its next ordered job.
    RankStep { rank: u32 },
    /// Rank `rank`'s device stream finishes its earliest running batch.
    DeviceEnd { rank: u32 },
    /// Rank `rank` reports its awaited batch number, advancing the group's `completed` word (A3).
    ReportEnded { rank: u32 },
}

/// Outputs emitted by [`Executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutorOutput {
    /// Submit a stamped release to the buffer pool with the maximum stamp across all ranks.
    SubmitStamped {
        id: StampId,
        position: Position,
        unit: Unit,
        stamp: BatchSeq,
    },
    /// The group's monotonic `completed` word rose to `word`.
    WordAdvanced { word: BatchSeq },
}

/// Sorted unique-key device block table (`Position -> Unit`).
spec fn table_sorted(entries: Seq<(Position, Unit)>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < entries.len() ==> entries[i].0 < entries[j].0
}

/// Abstract map view of a rank's device block table.
pub open spec fn spec_table_map(entries: Seq<(Position, Unit)>) -> Map<Position, Unit> {
    Map::new(
        entries.map_values(|p: (Position, Unit)| p.0).to_set(),
        |p: Position| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
            entries[i].1
        },
    )
}

proof fn lemma_table_map_at(entries: Seq<(Position, Unit)>, idx: int)
    requires
        table_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        spec_table_map(entries).dom().contains(entries[idx].0),
        spec_table_map(entries)[entries[idx].0] == entries[idx].1,
{
    let p = entries[idx].0;
    assert(entries.map_values(|e: (Position, Unit)| e.0)[idx] == p);
    assert(spec_table_map(entries).dom().contains(p));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == p;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_table_dom_index(entries: Seq<(Position, Unit)>, pos: Position)
    requires
        spec_table_map(entries).dom().contains(pos),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == pos,
{
    let ks = entries.map_values(|e: (Position, Unit)| e.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == pos;
    assert(entries[i].0 == pos);
}

proof fn lemma_table_set_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    idx: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == pos,
        new_e =~= old_e.update(idx, (pos, unit)),
    ensures
        table_sorted(new_e),
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    let target = spec_table_map(old_e).insert(pos, unit);
    assert(table_sorted(new_e));
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == pos {
                lemma_table_map_at(new_e, idx);
            } else {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_table_map_at(new_e, j);
            }
        }
        if spec_table_map(new_e).dom().contains(k) {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_table_map_at(old_e, j);
        }
    };
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) implies
        spec_table_map(new_e)[k] == target[k]
    by {
        lemma_table_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_table_map_at(new_e, j);
        lemma_table_map_at(old_e, j);
    };
}

proof fn lemma_table_insert_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < pos,
        forall|i: int| ins <= i < old_e.len() ==> pos < old_e[i].0,
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        table_sorted(new_e),
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    let n = old_e.len();
    assert(table_sorted(new_e)) by {
        assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
            if b < ins {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b]);
            } else if a > ins {
                assert(new_e[a] == old_e[a - 1]);
                assert(new_e[b] == old_e[b - 1]);
            } else if b == ins {
                assert(new_e[a] == old_e[a]);
            } else if a == ins {
                assert(new_e[b] == old_e[b - 1]);
            } else {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b - 1]);
                assert(old_e[a].0 < pos);
                assert(pos < old_e[b - 1].0);
            }
        };
    };
    let target = spec_table_map(old_e).insert(pos, unit);
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == pos {
            lemma_table_map_at(new_e, ins);
        } else {
            if spec_table_map(old_e).dom().contains(k) {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_table_map_at(new_e, j);
                } else {
                    lemma_table_map_at(new_e, j + 1);
                }
            }
            if spec_table_map(new_e).dom().contains(k) {
                lemma_table_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_table_map_at(old_e, j);
                } else {
                    lemma_table_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: Position| spec_table_map(new_e).dom().contains(k) implies
        spec_table_map(new_e)[k] == target[k]
    by {
        if k == pos {
            lemma_table_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(spec_table_map(old_e).dom().contains(k));
            lemma_table_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_table_map_at(old_e, j);
            if j < ins {
                lemma_table_map_at(new_e, j);
            } else {
                lemma_table_map_at(new_e, j + 1);
            }
        }
    };
}

fn table_search(entries: &Vec<(Position, Unit)>, pos: Position) -> (res: Result<usize, usize>)
    requires
        table_sorted(entries@),
    ensures
        match res {
            Ok(idx) => idx < entries@.len() && entries@[idx as int].0 == pos,
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < pos
                &&& forall|i: int| ins <= i < entries@.len() ==> pos < entries@[i].0
                &&& !spec_table_map(entries@).dom().contains(pos)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            table_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < pos,
            forall|i: int| hi <= i < entries@.len() ==> pos < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < pos {
            lo = mid + 1;
        } else if k > pos {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != pos by {
            if i < lo {
                assert(entries@[i].0 < pos);
            } else {
                assert(pos < entries@[i].0);
            }
        };
    }
    Err(lo)
}

fn clone_table(src: &Vec<(Position, Unit)>) -> (res: Vec<(Position, Unit)>)
    ensures
        res@ =~= src@,
{
    let n = src.len();
    let mut out: Vec<(Position, Unit)> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    out
}

fn table_insert(entries: &mut Vec<(Position, Unit)>, pos: Position, unit: Unit)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).insert(pos, unit),
{
    match table_search(entries, pos) {
        Ok(idx) => {
            entries.set(idx, (pos, unit));
            proof {
                lemma_table_set_map(old(entries)@, entries@, idx as int, pos, unit);
            }
        }
        Err(ins) => {
            entries.insert(ins, (pos, unit));
            proof {
                lemma_table_insert_map(old(entries)@, entries@, ins as int, pos, unit);
            }
        }
    }
}

fn table_remove(entries: &mut Vec<(Position, Unit)>, pos: Position)
    requires
        table_sorted(old(entries)@),
    ensures
        table_sorted(final(entries)@),
        spec_table_map(final(entries)@) =~= spec_table_map(old(entries)@).remove(pos),
{
    if let Ok(idx) = table_search(entries, pos) {
        let _ = entries.remove(idx);
        proof {
            let n = old(entries)@.len();
            assert(table_sorted(entries@)) by {
                assert forall|a: int, b: int| 0 <= a < b < entries@.len() implies
                    entries@[a].0 < entries@[b].0
                by {
                    let oa = if a < idx as int { a } else { a + 1 };
                    let ob = if b < idx as int { b } else { b + 1 };
                    assert(entries@[a] == old(entries)@[oa]);
                    assert(entries@[b] == old(entries)@[ob]);
                };
            };
            assert forall|k: Position|
                spec_table_map(entries@).dom().contains(k) <==>
                    spec_table_map(old(entries)@).remove(pos).dom().contains(k)
            by {
                if spec_table_map(entries@).dom().contains(k) {
                    let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                    let oj = if j < idx as int { j } else { j + 1 };
                    assert(old(entries)@[oj].0 == k);
                    if oj < idx as int {
                        assert(old(entries)@[oj].0 < old(entries)@[idx as int].0);
                    } else {
                        assert(old(entries)@[idx as int].0 < old(entries)@[oj].0);
                    }
                    lemma_table_map_at(old(entries)@, oj);
                }
                if spec_table_map(old(entries)@).remove(pos).dom().contains(k) {
                    let oj = choose|oj: int| 0 <= oj < n && old(entries)@[oj].0 == k;
                    assert(oj != idx as int);
                    let j = if oj < idx as int { oj } else { oj - 1 };
                    lemma_table_map_at(entries@, j);
                }
            };
            assert forall|k: Position| spec_table_map(entries@).dom().contains(k) implies
                spec_table_map(entries@)[k] == spec_table_map(old(entries)@).remove(pos)[k]
            by {
                let j = choose|j: int| 0 <= j < entries@.len() && entries@[j].0 == k;
                let oj = if j < idx as int { j } else { j + 1 };
                lemma_table_map_at(entries@, j);
                lemma_table_map_at(old(entries)@, oj);
            };
        }
    } else {
        proof {
            assert(spec_table_map(old(entries)@).remove(pos) =~= spec_table_map(old(entries)@));
        }
    }
}

/// Verified FIFO queue of in-flight batches on one rank's device stream with indexed inspection
/// for [`Executor::check`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct RunningQueue {
    slots: Vec<Option<(BatchSeq, Vec<(Position, Unit)>)>>,
    head: usize,
}

impl RunningQueue {
    closed spec fn wf(&self) -> bool {
        &&& self.head <= self.slots@.len()
        &&& forall|i: int| 0 <= i < self.head ==> self.slots@[i].is_none()
        &&& forall|i: int| self.head <= i < self.slots@.len() ==> self.slots@[i].is_some()
    }

    closed spec fn view(&self) -> Seq<(BatchSeq, Vec<(Position, Unit)>)> {
        if self.head <= self.slots@.len() {
            Seq::new(
                (self.slots@.len() - self.head) as nat,
                |i: int| self.slots@[self.head as int + i].unwrap(),
            )
        } else {
            Seq::empty()
        }
    }

    fn new() -> (res: Self)
        ensures
            res.wf(),
            res.view() =~= Seq::empty(),
    {
        Self {
            slots: Vec::new(),
            head: 0,
        }
    }

    fn push_back(&mut self, value: (BatchSeq, Vec<(Position, Unit)>))
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() =~= old(self).view().push(value),
    {
        self.slots.push(Some(value));
        proof {
            let old_v = old(self).view();
            let new_v = final(self).view();
            assert(new_v.len() == old_v.len() + 1);
            assert forall|i: int| 0 <= i < new_v.len() implies new_v[i] == old_v.push(value)[i] by {
                if i < old_v.len() {
                    assert(final(self).slots@[final(self).head as int + i]
                        == old(self).slots@[old(self).head as int + i]);
                } else {
                    assert(final(self).slots@[final(self).head as int + i] == Some(value));
                }
            };
        }
    }

    fn pop_front(&mut self) -> (res: Option<(BatchSeq, Vec<(Position, Unit)>)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self).view().len() == 0 ==> res.is_none() && final(self).view() =~= Seq::empty(),
            old(self).view().len() > 0 ==> res == Some(old(self).view()[0])
                && final(self).view() =~= old(self).view().subrange(1, old(self).view().len() as int),
    {
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            return None;
        }
        let idx = self.head;
        let taken = self.slots[idx].take();
        self.head = idx + 1;
        let ghost post_seq = old(self).view().subrange(1, old(self).view().len() as int);
        proof {
            assert(taken == Some(old(self).view()[0]));
            assert(self.view() =~= post_seq);
        }
        if self.head == self.slots.len() {
            self.slots.clear();
            self.head = 0;
            proof {
                assert(self.view() =~= post_seq);
            }
        }
        taken
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RankState {
    at: usize,
    table: Vec<(Position, Unit)>,
    launched: BatchSeq,
    running: RunningQueue,
    done: BatchSeq,
    ended: BatchSeq,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StampEntry {
    id: StampId,
    position: Position,
    unit: Unit,
    /// Per-rank recorded stamp (`len == ranks.len()`).
    rank_stamps: Vec<Option<BatchSeq>>,
    /// Number of ranks that have applied this stamp job so far.
    collected: usize,
}

/// Number of `Batch` jobs strictly before index `k` in `jobs` (equals the `seq` of the last
/// `Batch` job in `jobs[..k]`, or `0` if none).
pub open spec fn spec_batches_before(jobs: Seq<ExecutorJob>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        let prev = spec_batches_before(jobs, k - 1);
        match jobs[k - 1] {
            ExecutorJob::Batch {.. } => prev + 1,
            _ => prev,
        }
    }
}

/// Exact table state obtained by replaying `jobs[..k]` from an empty table.
pub open spec fn spec_replay_table(jobs: Seq<ExecutorJob>, k: int) -> Map<Position, Unit>
    decreases k,
{
    if k <= 0 {
        Map::empty()
    } else {
        let prev = spec_replay_table(jobs, k - 1);
        match jobs[k - 1] {
            ExecutorJob::Map { position, unit } => prev.insert(position, unit),
            ExecutorJob::Stamp { position,.. } => prev.remove(position),
            ExecutorJob::Batch {.. } => prev,
        }
    }
}

proof fn lemma_batches_before_mono(jobs: Seq<ExecutorJob>, a: int, b: int)
    requires
        0 <= a <= b <= jobs.len(),
    ensures
        spec_batches_before(jobs, a) <= spec_batches_before(jobs, b),
    decreases b - a,
{
    if a < b {
        lemma_batches_before_mono(jobs, a, b - 1);
    }
}

proof fn lemma_batches_before_push(jobs: Seq<ExecutorJob>, job: ExecutorJob, k: int)
    requires
        0 <= k <= jobs.len(),
    ensures
        spec_batches_before(jobs.push(job), k) == spec_batches_before(jobs, k),
    decreases k,
{
    if k > 0 {
        lemma_batches_before_push(jobs, job, k - 1);
        assert(jobs.push(job)[k - 1] == jobs[k - 1]);
    }
}

proof fn lemma_replay_table_push(jobs: Seq<ExecutorJob>, job: ExecutorJob, k: int)
    requires
        0 <= k <= jobs.len(),
    ensures
        spec_replay_table(jobs.push(job), k) =~= spec_replay_table(jobs, k),
    decreases k,
{
    if k > 0 {
        lemma_replay_table_push(jobs, job, k - 1);
        assert(jobs.push(job)[k - 1] == jobs[k - 1]);
    }
}

/// Count of `Some(_)` entries in `s[..k]`.
spec fn count_some(s: Seq<Option<BatchSeq>>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        count_some(s, k - 1) + if s[k - 1].is_some() { 1int } else { 0int }
    }
}

proof fn lemma_count_some_all_none(s: Seq<Option<BatchSeq>>, k: int)
    requires
        0 <= k <= s.len(),
        forall|i: int| 0 <= i < k ==> s[i].is_none(),
    ensures
        count_some(s, k) == 0,
    decreases k,
{
    if k > 0 {
        lemma_count_some_all_none(s, k - 1);
    }
}

proof fn lemma_count_some_bound(s: Seq<Option<BatchSeq>>, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        0 <= count_some(s, k) <= k,
        count_some(s, k) == k <==> (forall|i: int| 0 <= i < k ==> s[i].is_some()),
    decreases k,
{
    if k > 0 {
        lemma_count_some_bound(s, k - 1);
    }
}

proof fn lemma_count_some_set(s: Seq<Option<BatchSeq>>, idx: int, val: BatchSeq, k: int)
    requires
        0 <= idx < s.len(),
        0 <= k <= s.len(),
        s[idx].is_none(),
    ensures
        count_some(s.update(idx, Some(val)), k)
            == count_some(s, k) + if idx < k { 1int } else { 0int },
    decreases k,
{
    if k > 0 {
        lemma_count_some_set(s, idx, val, k - 1);
    }
}

/// Minimum `ended` across `ranks[..k]`.
spec fn min_ended(ranks: Seq<RankState>, k: int) -> BatchSeq
    recommends
        1 <= k <= ranks.len(),
    decreases k,
{
    if k <= 1 {
        ranks[0].ended
    } else {
        let prev = min_ended(ranks, k - 1);
        if ranks[k - 1].ended < prev {
            ranks[k - 1].ended
        } else {
            prev
        }
    }
}

proof fn lemma_min_ended_props(ranks: Seq<RankState>, k: int)
    requires
        1 <= k <= ranks.len(),
    ensures
        forall|r: int| 0 <= r < k ==> min_ended(ranks, k) <= ranks[r].ended,
        exists|r: int| 0 <= r < k && min_ended(ranks, k) == ranks[r].ended,
    decreases k,
{
    if k == 1 {
        assert(0 <= 0 < k && min_ended(ranks, k) == ranks[0].ended);
    } else {
        lemma_min_ended_props(ranks, k - 1);
        if ranks[k - 1].ended < min_ended(ranks, k - 1) {
            assert(0 <= k - 1 < k && min_ended(ranks, k) == ranks[k - 1].ended);
        } else {
            let r = choose|r: int| 0 <= r < k - 1 && min_ended(ranks, k - 1) == ranks[r].ended;
            assert(0 <= r < k && min_ended(ranks, k) == ranks[r].ended);
        }
    }
}

/// Maximum stamp across `stamps[..k]` (when all slots are `Some`).
spec fn max_rank_stamp(stamps: Seq<Option<BatchSeq>>, k: int) -> BatchSeq
    decreases k,
{
    if k <= 0 {
        0
    } else {
        let prev = max_rank_stamp(stamps, k - 1);
        let cur = match stamps[k - 1] {
            Some(v) => v,
            None => 0,
        };
        if cur > prev { cur } else { prev }
    }
}

proof fn lemma_max_rank_stamp_const(stamps: Seq<Option<BatchSeq>>, k: int, val: BatchSeq)
    requires
        1 <= k <= stamps.len(),
        forall|r: int| 0 <= r < k ==> stamps[r] == Some(val),
    ensures
        max_rank_stamp(stamps, k) == val,
    decreases k,
{
    assert(stamps[k - 1] == Some(val));
    if k == 1 {
        assert(max_rank_stamp(stamps, 0) == 0);
    } else {
        lemma_max_rank_stamp_const(stamps, k - 1, val);
    }
}

/// Pure, deterministic executor ordering & stamping machine (`KvExecutor.tla`, A1–A4 / X1–X4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Executor {
    jobs: Vec<ExecutorJob>,
    nbatch: BatchSeq,
    next_stamp_id: StampId,
    ranks: Vec<RankState>,
    /// Per-stamp-job collected rank stamps.
    stamps: Vec<StampEntry>,
    word: BatchSeq,
    outputs: FifoQueue<ExecutorOutput>,
}

impl Executor {
    pub closed spec fn spec_jobs(&self) -> Seq<ExecutorJob> {
        self.jobs@
    }

    pub closed spec fn spec_nbatch(&self) -> BatchSeq {
        self.nbatch
    }

    pub closed spec fn spec_next_stamp_id(&self) -> StampId {
        self.next_stamp_id
    }

    pub closed spec fn spec_rank_count(&self) -> int {
        self.ranks@.len() as int
    }

    pub closed spec fn spec_word(&self) -> BatchSeq {
        self.word
    }

    pub closed spec fn spec_outputs(&self) -> Seq<ExecutorOutput> {
        self.outputs.view()
    }

    pub closed spec fn spec_rank_at(&self, r: int) -> int {
        self.ranks@[r].at as int
    }

    pub closed spec fn spec_rank_table(&self, r: int) -> Map<Position, Unit> {
        spec_table_map(self.ranks@[r].table@)
    }

    pub closed spec fn spec_rank_launched(&self, r: int) -> BatchSeq {
        self.ranks@[r].launched
    }

    pub closed spec fn spec_rank_done(&self, r: int) -> BatchSeq {
        self.ranks@[r].done
    }

    pub closed spec fn spec_rank_ended(&self, r: int) -> BatchSeq {
        self.ranks@[r].ended
    }

    pub closed spec fn spec_rank_running(&self, r: int) -> Seq<(BatchSeq, Map<Position, Unit>)> {
        self.ranks@[r].running.view().map_values(|b: (BatchSeq, Vec<(Position, Unit)>)| (b.0, spec_table_map(b.1@)))
    }

    /// Job-log well-formedness:
    /// - `nbatch == spec_batches_before(jobs, jobs.len())`,
    /// - every `Batch { seq }` job at index `ji` has `seq == spec_batches_before(jobs, ji) + 1`,
    /// - every `Stamp { id,.. }` job has `1 <= id < next_stamp_id` and pairwise distinct `id`.
    closed spec fn spec_jobs_wf(&self) -> bool {
        &&& self.nbatch as int == spec_batches_before(self.jobs@, self.jobs@.len() as int)
        &&& self.next_stamp_id >= 1
        &&& forall|ji: int| 0 <= ji < self.jobs@.len() ==>
            match #[trigger] self.jobs@[ji] {
                ExecutorJob::Batch { seq } => seq as int == spec_batches_before(self.jobs@, ji) + 1,
                ExecutorJob::Stamp { id,.. } => 1 <= id < self.next_stamp_id,
                ExecutorJob::Map {.. } => true,
            }
        &&& forall|j1: int, j2: int|
            0 <= j1 < self.jobs@.len() && 0 <= j2 < self.jobs@.len() && j1 != j2 ==>
                match (#[trigger] self.jobs@[j1], #[trigger] self.jobs@[j2]) {
                    (ExecutorJob::Stamp { id: id1,.. }, ExecutorJob::Stamp { id: id2,.. }) => id1 != id2,
                    _ => true,
                }
    }

    /// Per-rank well-formedness:
    /// - `at <= jobs.len()`, `ended <= done <= launched <= nbatch`,
    /// - `launched == spec_batches_before(jobs, at)` and `table == spec_replay_table(jobs, at)`,
    /// - `running` stream is strictly ascending in `(done, launched]`, and each running batch
    ///   `(seq, snap)` originated from the exact `Batch { seq }` job at some index `ji < at`
    ///   with `snap == spec_replay_table(jobs, ji)`.
    closed spec fn spec_rank_wf(&self, r: int) -> bool {
        let rk = self.ranks@[r];
        let rv = rk.running.view();
        &&& rk.at <= self.jobs@.len()
        &&& table_sorted(rk.table@)
        &&& spec_table_map(rk.table@) == spec_replay_table(self.jobs@, rk.at as int)
        &&& rk.launched as int == spec_batches_before(self.jobs@, rk.at as int)
        &&& rk.ended <= rk.done <= rk.launched <= self.nbatch
        &&& rk.running.wf()
        &&& forall|k: int| 0 <= k < rv.len() ==> {
            &&& table_sorted((#[trigger] rv[k]).1@)
            &&& rk.done < rv[k].0 <= rk.launched
            &&& exists|ji: int|
                0 <= ji < rk.at as int
                && self.jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
        }
        &&& forall|k1: int, k2: int| 0 <= k1 < k2 < rv.len() ==> rv[k1].0 < rv[k2].0
    }

    /// Pending stamp-collection table well-formedness:
    /// every entry matches a `Stamp` job at index `ji`, with `rank_stamps[r]` holding
    /// `Some(spec_batches_before(jobs, ji))` iff rank `r` has already passed `ji`.
    closed spec fn spec_stamps_wf(&self) -> bool {
        &&& forall|si: int, sj: int|
            0 <= si < self.stamps@.len() && 0 <= sj < self.stamps@.len() && si != sj ==>
                self.stamps@[si].id != self.stamps@[sj].id
        &&& forall|si: int| 0 <= si < self.stamps@.len() ==> {
            let e = #[trigger] self.stamps@[si];
            &&& e.rank_stamps@.len() == self.ranks@.len()
            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
            &&& e.collected < self.ranks@.len()
            &&& exists|ji: int|
                0 <= ji < self.jobs@.len()
                && self.jobs@[ji] == (ExecutorJob::Stamp {
                    id: e.id,
                    position: e.position,
                    unit: e.unit,
                })
                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                    if self.ranks@[r].at > ji {
                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                    } else {
                        e.rank_stamps@[r].is_none()
                    })
        }
        // Every `Stamp` job not yet passed by all ranks is present in `self.stamps`.
        &&& forall|ji: int| 0 <= ji < self.jobs@.len() ==>
            match #[trigger] self.jobs@[ji] {
                ExecutorJob::Stamp { id, position, unit } =>
                    (exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji) ==>
                        exists|si: int|
                            0 <= si < self.stamps@.len()
                            && self.stamps@[si].id == id
                            && self.stamps@[si].position == position
                            && self.stamps@[si].unit == unit,
                _ => true,
            }
    }

    /// Inductive invariant of [`Executor`], unconditionally implying X3 (`Completed`).
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.ranks@.len() >= 1
        &&& self.ranks@.len() <= u32::MAX as int
        &&& self.outputs.wf()
        &&& self.spec_jobs_wf()
        &&& forall|r: int| 0 <= r < self.ranks@.len() ==> self.spec_rank_wf(r)
        &&& self.spec_stamps_wf()
        &&& forall|r: int| 0 <= r < self.ranks@.len() ==> self.word <= self.ranks@[r].ended
    }

    /// Minimum `ended` batch sequence across all ranks.
    pub closed spec fn spec_min_ended(&self) -> BatchSeq {
        min_ended(self.ranks@, self.ranks@.len() as int)
    }

    /// Whether rank `r`'s full observable state is identical between `pre` and `post`.
    pub open spec fn spec_rank_unchanged(pre: Executor, post: Executor, r: int) -> bool {
        &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
        &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
        &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
        &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
        &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
        &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
    }

    /// Whether all ranks' observable states are identical between `pre` and `post`.
    pub open spec fn spec_all_ranks_unchanged(pre: Executor, post: Executor) -> bool {
        &&& post.spec_rank_count() == pre.spec_rank_count()
        &&& forall|r: int| 0 <= r < pre.spec_rank_count() ==> Self::spec_rank_unchanged(pre, post, r)
    }

    /// X3 (`Completed` in `ExecutorSafety.tla`): `word` is strictly below every batch still
    /// running on every rank's stream.
    pub open spec fn spec_x3_completed(&self) -> bool {
        forall|r: int, k: int|
            0 <= r < self.spec_rank_count()
            && 0 <= k < self.spec_rank_running(r).len() ==>
                self.spec_rank_running(r)[k].0 > self.spec_word()
    }

    /// Initial state predicate (`Init` of `KvExecutor.tla`).
    pub open spec fn spec_init(e: Executor, num_ranks: u32) -> bool {
        &&& e.spec_rank_count() == num_ranks as int
        &&& e.spec_jobs() == Seq::empty()
        &&& e.spec_nbatch() == 0
        &&& e.spec_next_stamp_id() == 1
        &&& e.spec_word() == 0
        &&& e.spec_outputs() == Seq::empty()
        &&& forall|r: int| 0 <= r < num_ranks as int ==> {
            &&& e.spec_rank_at(r) == 0
            &&& e.spec_rank_table(r) == Map::empty()
            &&& e.spec_rank_launched(r) == 0
            &&& e.spec_rank_running(r) == Seq::empty()
            &&& e.spec_rank_done(r) == 0
            &&& e.spec_rank_ended(r) == 0
        }
    }

    /// TLA+ action: `Map` (`Allocate` job handoff in `KvExecutor.tla`).
    pub open spec fn spec_map(
        pre: Executor,
        post: Executor,
        position: Position,
        unit: Unit,
    ) -> bool {
        &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Map { position, unit })
        &&& post.spec_nbatch() == pre.spec_nbatch()
        &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
        &&& post.spec_word() == pre.spec_word()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& Self::spec_all_ranks_unchanged(pre, post)
    }

    /// TLA+ action: `Release` (stamp job handoff in `KvExecutor.tla`; stutters if `next_stamp_id == u64::MAX`).
    pub open spec fn spec_release(
        pre: Executor,
        post: Executor,
        position: Position,
        unit: Unit,
    ) -> bool {
        if pre.spec_next_stamp_id() == u64::MAX {
            post == pre
        } else {
            let id = pre.spec_next_stamp_id();
            &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Stamp { id, position, unit })
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == id + 1
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        }
    }

    /// TLA+ action: `HandBatch` (`Batch` in `KvExecutor.tla`; stutters if `nbatch == u64::MAX`).
    pub open spec fn spec_hand_batch(pre: Executor, post: Executor) -> bool {
        if pre.spec_nbatch() == u64::MAX {
            post == pre
        } else {
            let seq = (pre.spec_nbatch() + 1) as BatchSeq;
            &&& post.spec_nbatch() == seq
            &&& post.spec_jobs() == pre.spec_jobs().push(ExecutorJob::Batch { seq })
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        }
    }

    /// TLA+ action: `RankStep(rank)` (`Step(r)` + atomic `Submit(i)` when final rank stamps).
    pub open spec fn spec_rank_step(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() || pre.spec_rank_at(r) >= pre.spec_jobs().len() {
            post == pre
        } else {
            let ji = pre.spec_rank_at(r);
            let job = pre.spec_jobs()[ji];
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == ji + 1
            &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
            &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
            &&& match job {
                ExecutorJob::Map { position, unit } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r).insert(position, unit)
                    &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
                ExecutorJob::Batch { seq } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
                    &&& post.spec_rank_launched(r) == seq
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r).push((seq, pre.spec_rank_table(r)))
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
                ExecutorJob::Stamp { id, position, unit } => {
                    &&& post.spec_rank_table(r) == pre.spec_rank_table(r).remove(position)
                    &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
                    &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
                    &&& (post.spec_outputs() == pre.spec_outputs()
                        || post.spec_outputs() == pre.spec_outputs().push(ExecutorOutput::SubmitStamped {
                            id,
                            position,
                            unit,
                            stamp: spec_batches_before(pre.spec_jobs(), ji) as BatchSeq,
                        }))
                }
            }
        }
    }

    /// TLA+ action: `DeviceEnd(rank)` (`DeviceEnd(r)` in `KvExecutor.tla`).
    pub open spec fn spec_device_end(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() || pre.spec_rank_running(r).len() == 0 {
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& Self::spec_all_ranks_unchanged(pre, post)
        } else {
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_word() == pre.spec_word()
            &&& post.spec_outputs() == pre.spec_outputs()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
            &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
            &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
            &&& post.spec_rank_ended(r) == pre.spec_rank_ended(r)
            &&& post.spec_rank_done(r) == pre.spec_rank_running(r)[0].0
            &&& post.spec_rank_running(r) == pre.spec_rank_running(r).subrange(1, pre.spec_rank_running(r).len() as int)
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
        }
    }

    /// TLA+ action: `ReportEnded(rank)` (`Report(r)` in `KvExecutor.tla`, advancing `word` monotonically).
    pub open spec fn spec_report_ended(pre: Executor, post: Executor, rank: u32) -> bool {
        let r = rank as int;
        if r >= pre.spec_rank_count() {
            post == pre
        } else {
            let new_ended = if pre.spec_rank_done(r) > pre.spec_rank_ended(r) {
                pre.spec_rank_done(r)
            } else {
                pre.spec_rank_ended(r)
            };
            &&& post.spec_jobs() == pre.spec_jobs()
            &&& post.spec_nbatch() == pre.spec_nbatch()
            &&& post.spec_next_stamp_id() == pre.spec_next_stamp_id()
            &&& post.spec_rank_count() == pre.spec_rank_count()
            &&& post.spec_rank_at(r) == pre.spec_rank_at(r)
            &&& post.spec_rank_table(r) == pre.spec_rank_table(r)
            &&& post.spec_rank_launched(r) == pre.spec_rank_launched(r)
            &&& post.spec_rank_running(r) == pre.spec_rank_running(r)
            &&& post.spec_rank_done(r) == pre.spec_rank_done(r)
            &&& post.spec_rank_ended(r) == new_ended
            &&& forall|other: int| 0 <= other < pre.spec_rank_count() && other != r ==>
                Self::spec_rank_unchanged(pre, post, other)
            &&& {
                let level = post.spec_min_ended();
                if level > pre.spec_word() {
                    post.spec_word() == level
                    && post.spec_outputs() == pre.spec_outputs().push(ExecutorOutput::WordAdvanced { word: level })
                } else {
                    post.spec_word() == pre.spec_word()
                    && post.spec_outputs() == pre.spec_outputs()
                }
            }
        }
    }

    /// Next-state relation of [`Executor`] matching `KvExecutor.tla`.
    pub open spec fn spec_exec_next(pre: Executor, post: Executor, input: ExecutorInput) -> bool {
        match input {
            ExecutorInput::Map { position, unit } => Self::spec_map(pre, post, position, unit),
            ExecutorInput::Release { position, unit } => Self::spec_release(pre, post, position, unit),
            ExecutorInput::HandBatch => Self::spec_hand_batch(pre, post),
            ExecutorInput::RankStep { rank } => Self::spec_rank_step(pre, post, rank),
            ExecutorInput::DeviceEnd { rank } => Self::spec_device_end(pre, post, rank),
            ExecutorInput::ReportEnded { rank } => Self::spec_report_ended(pre, post, rank),
        }
    }

    /// Creates an executor protocol machine for `num_ranks >= 1` ranks.
    ///
    /// # Panics
    ///
    /// Panics if `num_ranks == 0`.
    pub fn new(num_ranks: u32) -> (res: Self)
        requires
            num_ranks >= 1,
        ensures
            res.inv(),
            Self::spec_init(res, num_ranks),
    {
        if num_ranks == 0 {
            vstd::pervasive::unreached()
        }
        let n = num_ranks as usize;
        let mut ranks: Vec<RankState> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == num_ranks as usize,
                ranks@.len() == i,
                forall|r: int| 0 <= r < i ==> {
                    &&& ranks@[r].at == 0
                    &&& ranks@[r].table@.len() == 0
                    &&& table_sorted(ranks@[r].table@)
                    &&& spec_table_map(ranks@[r].table@) =~= Map::empty()
                    &&& ranks@[r].launched == 0
                    &&& ranks@[r].running.wf()
                    &&& ranks@[r].running.view() =~= Seq::empty()
                    &&& ranks@[r].done == 0
                    &&& ranks@[r].ended == 0
                },
            decreases n - i,
        {
            ranks.push(RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            });
            i += 1;
        }
        let res = Self {
            jobs: Vec::new(),
            nbatch: 0,
            next_stamp_id: 1,
            ranks,
            stamps: Vec::new(),
            word: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            assert forall|r: int| 0 <= r < n implies res.spec_rank_running(r) =~= Seq::empty() by {};
        }
        res
    }

    /// Number of ranks managed by this executor group.
    pub fn rank_count(&self) -> (res: u32)
        requires
            self.inv(),
        ensures
            res as int == self.spec_rank_count(),
    {
        self.ranks.len() as u32
    }

    /// Current monotonic `completed` word of the group.
    pub fn completed_word(&self) -> (res: BatchSeq)
        ensures
            res == self.spec_word(),
    {
        self.word
    }

    /// Last batch number handed to the group.
    pub fn last_batch(&self) -> (res: BatchSeq)
        ensures
            res == self.spec_nbatch(),
    {
        self.nbatch
    }
}

impl Executor {
    fn handle_map(&mut self, position: Position, unit: Unit)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_map(*old(self), *final(self), position, unit),
    {
        let job = ExecutorJob::Map { position, unit };
        self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == old(self).nbatch as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id,
                                    position: e.position,
                                    unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            let e = self.stamps@[si];
                            let ji = choose|ji: int|
                                0 <= ji < old_len
                                && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id,
                                    position: e.position,
                                    unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    });
                            lemma_batches_before_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                }
    }

    fn handle_release(&mut self, position: Position, unit: Unit)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_release(*old(self), *final(self), position, unit),
    {
        if self.next_stamp_id == u64::MAX {
            return;
        }
                let id = self.next_stamp_id;
                self.next_stamp_id = id + 1;

                let n_ranks = self.ranks.len();
                let mut rank_stamps: Vec<Option<BatchSeq>> = Vec::with_capacity(n_ranks);
                let mut i: usize = 0;
                while i < n_ranks
                    invariant
                        i <= n_ranks,
                        n_ranks == self.ranks@.len(),
                        rank_stamps@.len() == i,
                        forall|k: int| 0 <= k < i ==> rank_stamps@[k].is_none(),
                    decreases n_ranks - i,
                {
                    rank_stamps.push(None);
                    i += 1;
                }

                self.stamps.push(StampEntry {
                    id,
                    position,
                    unit,
                    rank_stamps,
                    collected: 0,
                });
                let job = ExecutorJob::Stamp { id, position, unit };
                self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == old(self).nbatch as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    let new_si = old(self).stamps@.len() as int;
                    lemma_count_some_all_none(self.stamps@[new_si].rank_stamps@, n_ranks as int);
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int, sj: int|
                            0 <= si < self.stamps@.len() && 0 <= sj < self.stamps@.len() && si != sj
                            implies self.stamps@[si].id != self.stamps@[sj].id
                        by {
                            if si == new_si {
                                let ej = old(self).stamps@[sj];
                                let ji = choose|ji: int| 0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: ej.id, position: ej.position, unit: ej.unit,
                                    });
                                assert(ej.id < id);
                            } else if sj == new_si {
                                let ei = old(self).stamps@[si];
                                let ji = choose|ji: int| 0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: ei.id, position: ei.position, unit: ei.unit,
                                    });
                                assert(ei.id < id);
                            }
                        };
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            &&& e.rank_stamps@.len() == self.ranks@.len()
                            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
                            &&& e.collected < self.ranks@.len()
                            &&& exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            if si == new_si {
                                assert(self.jobs@[old_len] == job);
                                assert forall|r: int| 0 <= r < self.ranks@.len() implies self.ranks@[r].at <= old_len by {
                                    assert(old(self).spec_rank_wf(r));
                                };
                            } else {
                                let e = old(self).stamps@[si];
                                let ji = choose|ji: int|
                                    0 <= ji < old_len
                                    && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                        id: e.id, position: e.position, unit: e.unit,
                                    })
                                    && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                        if self.ranks@[r].at > ji {
                                            e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                        } else {
                                            e.rank_stamps@[r].is_none()
                                        });
                                lemma_batches_before_push(old(self).jobs@, job, ji);
                                assert(self.jobs@[ji] == old(self).jobs@[ji]);
                            }
                        };
                        assert forall|ji: int| 0 <= ji < self.jobs@.len() implies
                            match #[trigger] self.jobs@[ji] {
                                ExecutorJob::Stamp { id: sid, position: sp, unit: su } =>
                                    (exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji) ==>
                                        exists|si: int|
                                            0 <= si < self.stamps@.len()
                                            && self.stamps@[si].id == sid
                                            && self.stamps@[si].position == sp
                                            && self.stamps@[si].unit == su,
                                _ => true,
                            }
                        by {
                            if ji == old_len {
                                assert(self.stamps@[new_si].id == id
                                    && self.stamps@[new_si].position == position
                                    && self.stamps@[new_si].unit == unit);
                            } else {
                                assert(self.jobs@[ji] == old(self).jobs@[ji]);
                                if let ExecutorJob::Stamp { id: sid, position: sp, unit: su } = old(self).jobs@[ji] {
                                    if exists|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji {
                                        let r = choose|r: int| 0 <= r < self.ranks@.len() && self.ranks@[r].at <= ji;
                                        assert(old(self).ranks@[r].at <= ji);
                                        let old_si = choose|old_si: int|
                                            0 <= old_si < old(self).stamps@.len()
                                            && old(self).stamps@[old_si].id == sid
                                            && old(self).stamps@[old_si].position == sp
                                            && old(self).stamps@[old_si].unit == su;
                                        assert(0 <= old_si < self.stamps@.len()
                                            && self.stamps@[old_si] == old(self).stamps@[old_si]);
                                    }
                                }
                            }
                        };
                    };
                }
    }

    fn handle_hand_batch(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_hand_batch(*old(self), *final(self)),
    {
        if self.nbatch == u64::MAX {
            return;
        }
                let seq = self.nbatch + 1;
                self.nbatch = seq;
                let job = ExecutorJob::Batch { seq };
                self.jobs.push(job);
                proof {
                    let old_len = old(self).jobs@.len() as int;
                    lemma_batches_before_push(old(self).jobs@, job, old_len);
                    assert(spec_batches_before(self.jobs@, old_len) == old(self).nbatch as int);
                    assert(spec_batches_before(self.jobs@, old_len + 1) == seq as int);
                    assert forall|ji: int| 0 <= ji < old_len implies
                        spec_batches_before(self.jobs@, ji) == spec_batches_before(old(self).jobs@, ji)
                    by {
                        lemma_batches_before_push(old(self).jobs@, job, ji);
                    };
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        let rk = self.ranks@[r];
                        lemma_batches_before_push(old(self).jobs@, job, rk.at as int);
                        lemma_replay_table_push(old(self).jobs@, job, rk.at as int);
                        let rv = rk.running.view();
                        assert forall|k: int| 0 <= k < rv.len() implies
                            exists|ji: int|
                                0 <= ji < rk.at as int
                                && self.jobs@[ji] == (ExecutorJob::Batch { seq: (#[trigger] rv[k]).0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(self.jobs@, ji)
                        by {
                            let ji = choose|ji: int|
                                0 <= ji < rk.at as int
                                && old(self).jobs@[ji] == (ExecutorJob::Batch { seq: rv[k].0 })
                                && spec_table_map(rv[k].1@) == spec_replay_table(old(self).jobs@, ji);
                            lemma_replay_table_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                    assert(self.spec_stamps_wf()) by {
                        assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                            let e = #[trigger] self.stamps@[si];
                            exists|ji: int|
                                0 <= ji < self.jobs@.len()
                                && self.jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    })
                        } by {
                            let e = self.stamps@[si];
                            let ji = choose|ji: int|
                                0 <= ji < old_len
                                && old(self).jobs@[ji] == (ExecutorJob::Stamp {
                                    id: e.id, position: e.position, unit: e.unit,
                                })
                                && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                                    if self.ranks@[r].at > ji {
                                        e.rank_stamps@[r] == Some(spec_batches_before(old(self).jobs@, ji) as BatchSeq)
                                    } else {
                                        e.rank_stamps@[r].is_none()
                                    });
                            lemma_batches_before_push(old(self).jobs@, job, ji);
                            assert(self.jobs@[ji] == old(self).jobs@[ji]);
                        };
                    };
                }
    }

    fn handle_rank_step_map(&mut self, Ghost(rank): Ghost<u32>, r_idx: usize, at: usize, position: Position, unit: Unit)
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Map { position, unit }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        table_insert(&mut rk.table, position, unit);
        self.ranks.set(r_idx, rk);
        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            assert(self.spec_stamps_wf()) by {
                assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                    let e = #[trigger] self.stamps@[si];
                    exists|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                            if self.ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            })
                } by {
                    let e = self.stamps@[si];
                    let ji = choose|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                            if old(self).ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            });
                    assert(ji != at as int);
                };
            };
        }
    }

    fn handle_rank_step_batch(&mut self, Ghost(rank): Ghost<u32>, r_idx: usize, at: usize, seq: BatchSeq)
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Batch { seq }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        let snap = clone_table(&rk.table);
        proof {
            assert(seq as int == spec_batches_before(self.jobs@, at as int) + 1);
            assert(seq as int == spec_batches_before(self.jobs@, (at + 1) as int));
            assert(rk.launched < seq);
            lemma_batches_before_mono(self.jobs@, (at + 1) as int, self.jobs@.len() as int);
            assert(seq <= self.nbatch);
            assert(snap@ =~= rk.table@);
        }
        rk.launched = seq;
        rk.running.push_back((seq, snap));
        self.ranks.set(r_idx, rk);
        proof {
            assert(self.spec_rank_running(r_idx as int)
                =~= old(self).spec_rank_running(r_idx as int).push((seq, old(self).spec_rank_table(r_idx as int))));
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            assert(self.spec_stamps_wf()) by {
                assert forall|si: int| 0 <= si < self.stamps@.len() implies {
                    let e = #[trigger] self.stamps@[si];
                    exists|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < self.ranks@.len() ==>
                            if self.ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            })
                } by {
                    let e = self.stamps@[si];
                    let ji = choose|ji: int|
                        0 <= ji < self.jobs@.len()
                        && self.jobs@[ji] == (ExecutorJob::Stamp {
                            id: e.id, position: e.position, unit: e.unit,
                        })
                        && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                            if old(self).ranks@[r].at > ji {
                                e.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                            } else {
                                e.rank_stamps@[r].is_none()
                            });
                    assert(ji != at as int);
                };
            };
        }
    }

    fn find_stamp_idx(&self, id: StampId) -> (res: Option<usize>)
        ensures
            match res {
                Some(idx) => idx < self.stamps@.len() && self.stamps@[idx as int].id == id,
                None => forall|k: int| 0 <= k < self.stamps@.len() ==> self.stamps@[k].id != id,
            },
    {
        let mut si: usize = 0;
        while si < self.stamps.len()
            invariant
                si <= self.stamps@.len(),
                forall|k: int| 0 <= k < si ==> self.stamps@[k].id != id,
            decreases self.stamps@.len() - si,
        {
            if self.stamps[si].id == id {
                return Some(si);
            }
            si += 1;
        }
        None
    }

    fn compute_max_stamp(rank_stamps: &Vec<Option<BatchSeq>>) -> (res: BatchSeq)
        ensures
            res == max_rank_stamp(rank_stamps@, rank_stamps@.len() as int),
    {
        let n_rs = rank_stamps.len();
        let mut max_s: BatchSeq = 0;
        let mut ri: usize = 0;
        while ri < n_rs
            invariant
                ri <= n_rs,
                n_rs == rank_stamps@.len(),
                max_s == max_rank_stamp(rank_stamps@, ri as int),
            decreases n_rs - ri,
        {
            if let Some(s) = rank_stamps[ri] {
                if s > max_s {
                    max_s = s;
                }
            }
            ri += 1;
        }
        max_s
    }

    #[verifier::rlimit(30)]
    proof fn lemma_stamp_step_preserves_stamps_wf(
        pre: Self,
        post: Self,
        r_idx: int,
        at: int,
        id: StampId,
        position: Position,
        unit: Unit,
        idx: int,
        removed: bool,
    )
        requires
            pre.inv(),
            0 <= r_idx < pre.ranks@.len(),
            at == pre.ranks@[r_idx].at,
            0 <= at < pre.jobs@.len(),
            pre.jobs@[at] == (ExecutorJob::Stamp { id, position, unit }),
            post.jobs@ == pre.jobs@,
            post.ranks@.len() == pre.ranks@.len(),
            post.ranks@[r_idx].at == at + 1,
            forall|r: int| 0 <= r < pre.ranks@.len() && r != r_idx ==> post.ranks@[r] == pre.ranks@[r],
            0 <= idx < pre.stamps@.len(),
            pre.stamps@[idx].id == id,
            if removed {
                &&& post.stamps@ =~= pre.stamps@.remove(idx)
                &&& forall|r: int| 0 <= r < post.ranks@.len() ==> post.ranks@[r].at > at
            } else {
                &&& post.stamps@.len() == pre.stamps@.len()
                &&& forall|k: int| 0 <= k < post.stamps@.len() && k != idx ==> post.stamps@[k] == pre.stamps@[k]
                &&& post.stamps@[idx].id == id
                &&& post.stamps@[idx].position == position
                &&& post.stamps@[idx].unit == unit
                &&& post.stamps@[idx].rank_stamps@ =~= pre.stamps@[idx].rank_stamps@.update(
                    r_idx,
                    Some(spec_batches_before(pre.jobs@, at) as BatchSeq),
                )
                &&& post.stamps@[idx].collected as int == count_some(
                    post.stamps@[idx].rank_stamps@,
                    post.stamps@[idx].rank_stamps@.len() as int,
                )
                &&& post.stamps@[idx].collected < post.ranks@.len()
            },
        ensures
            post.spec_stamps_wf(),
    {
        assert forall|si: int, sj: int|
            0 <= si < post.stamps@.len() && 0 <= sj < post.stamps@.len() && si != sj
            implies post.stamps@[si].id != post.stamps@[sj].id
        by {
            if removed {
                let osi = if si < idx { si } else { si + 1 };
                let osj = if sj < idx { sj } else { sj + 1 };
                assert(post.stamps@[si] == pre.stamps@[osi]);
                assert(post.stamps@[sj] == pre.stamps@[osj]);
                assert(osi != osj);
            } else {
                assert(post.stamps@[si].id == pre.stamps@[si].id);
                assert(post.stamps@[sj].id == pre.stamps@[sj].id);
            }
        };
        assert forall|k: int| 0 <= k < post.stamps@.len() implies {
            let e = #[trigger] post.stamps@[k];
            &&& e.rank_stamps@.len() == post.ranks@.len()
            &&& e.collected as int == count_some(e.rank_stamps@, e.rank_stamps@.len() as int)
            &&& e.collected < post.ranks@.len()
            &&& exists|ji: int|
                0 <= ji < post.jobs@.len()
                && post.jobs@[ji] == (ExecutorJob::Stamp {
                    id: e.id, position: e.position, unit: e.unit,
                })
                && (forall|r: int| 0 <= r < post.ranks@.len() ==>
                    if post.ranks@[r].at > ji {
                        e.rank_stamps@[r] == Some(spec_batches_before(post.jobs@, ji) as BatchSeq)
                    } else {
                        e.rank_stamps@[r].is_none()
                    })
        } by {
            let e = post.stamps@[k];
            if !removed && k == idx {
                let pre_e = pre.stamps@[idx];
                assert(pre.jobs@[at] == (ExecutorJob::Stamp { id: pre_e.id, position: pre_e.position, unit: pre_e.unit }));
                let ji = choose|ji: int|
                    0 <= ji < pre.jobs@.len()
                    && pre.jobs@[ji] == (ExecutorJob::Stamp {
                        id: pre_e.id, position: pre_e.position, unit: pre_e.unit,
                    })
                    && (forall|r: int| 0 <= r < pre.ranks@.len() ==>
                        if pre.ranks@[r].at > ji {
                            pre_e.rank_stamps@[r] == Some(spec_batches_before(pre.jobs@, ji) as BatchSeq)
                        } else {
                            pre_e.rank_stamps@[r].is_none()
                        });
                assert(ji == at);
                assert(post.jobs@[at] == (ExecutorJob::Stamp {
                    id: e.id, position: e.position, unit: e.unit,
                }));
            } else {
                let old_k = if removed {
                    if k < idx { k } else { k + 1 }
                } else {
                    k
                };
                assert(pre.stamps@[old_k] == e);
                assert(old_k != idx);
                assert(e.id != id);
                let ji = choose|ji: int|
                    0 <= ji < pre.jobs@.len()
                    && pre.jobs@[ji] == (ExecutorJob::Stamp {
                        id: e.id, position: e.position, unit: e.unit,
                    })
                    && (forall|r: int| 0 <= r < pre.ranks@.len() ==>
                        if pre.ranks@[r].at > ji {
                            e.rank_stamps@[r] == Some(spec_batches_before(pre.jobs@, ji) as BatchSeq)
                        } else {
                            e.rank_stamps@[r].is_none()
                        });
                assert(ji != at);
            }
        };
        assert forall|ji: int| 0 <= ji < post.jobs@.len() implies
            match #[trigger] post.jobs@[ji] {
                ExecutorJob::Stamp { id: sid, position: sp, unit: su } =>
                    (exists|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji) ==>
                        exists|k: int|
                            0 <= k < post.stamps@.len()
                            && post.stamps@[k].id == sid
                            && post.stamps@[k].position == sp
                            && post.stamps@[k].unit == su,
                _ => true,
            }
        by {
            if let ExecutorJob::Stamp { id: sid, position: sp, unit: su } = post.jobs@[ji] {
                if exists|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji {
                    let r = choose|r: int| 0 <= r < post.ranks@.len() && post.ranks@[r].at <= ji;
                    assert(pre.ranks@[r].at <= ji);
                    let old_k = choose|old_k: int|
                        0 <= old_k < pre.stamps@.len()
                        && pre.stamps@[old_k].id == sid
                        && pre.stamps@[old_k].position == sp
                        && pre.stamps@[old_k].unit == su;
                    if sid == id {
                        assert(ji == at);
                        assert(!removed);
                        assert(old_k == idx);
                        assert(post.stamps@[idx].id == sid
                            && post.stamps@[idx].position == sp
                            && post.stamps@[idx].unit == su);
                    } else {
                        assert(old_k != idx);
                        if !removed {
                            assert(post.stamps@[old_k] == pre.stamps@[old_k]);
                        } else {
                            let new_k = if old_k < idx { old_k } else { old_k - 1 };
                            assert(post.stamps@[new_k] == pre.stamps@[old_k]);
                        }
                    }
                }
            }
        };
    }

    fn handle_rank_step_stamp(
        &mut self,
        Ghost(rank): Ghost<u32>,
        r_idx: usize,
        at: usize,
        id: StampId,
        position: Position,
        Ghost(unit): Ghost<Unit>,
    )
        requires
            old(self).inv(),
            r_idx == rank as usize,
            r_idx < old(self).ranks@.len(),
            at == old(self).ranks@[r_idx as int].at,
            at < old(self).jobs@.len(),
            at < usize::MAX,
            old(self).jobs@[at as int] == (ExecutorJob::Stamp { id, position, unit }),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        proof {
            assert(old(self).spec_rank_wf(r_idx as int));
        }
        let mut rk = vec_replace(
            &mut self.ranks,
            r_idx,
            RankState {
                at: 0,
                table: Vec::new(),
                launched: 0,
                running: RunningQueue::new(),
                done: 0,
                ended: 0,
            },
        );
        rk.at = at + 1;
        table_remove(&mut rk.table, position);
        let launched = rk.launched;
        self.ranks.set(r_idx, rk);

        let found = self.find_stamp_idx(id);
        let Some(idx) = found else {
            proof {
                assert(0 <= (r_idx as int) && (r_idx as int) < old(self).ranks@.len()
                    && old(self).ranks@[r_idx as int].at <= at);
                assert(old(self).jobs@[at as int] == (ExecutorJob::Stamp { id, position, unit }));
                let k = choose|k: int|
                    0 <= k < old(self).stamps@.len()
                    && old(self).stamps@[k].id == id
                    && old(self).stamps@[k].position == position
                    && old(self).stamps@[k].unit == unit;
                assert(self.stamps@[k].id == id);
                assert(self.stamps@[k].id != id);
                assert(false);
            }
            return;
        };

        let mut entry = vec_replace(
            &mut self.stamps,
            idx,
            StampEntry {
                id: 0,
                position: 0,
                unit: 0,
                rank_stamps: Vec::new(),
                collected: 0,
            },
        );
        proof {
            let ji = choose|ji: int|
                0 <= ji < self.jobs@.len()
                && self.jobs@[ji] == (ExecutorJob::Stamp {
                    id: entry.id,
                    position: entry.position,
                    unit: entry.unit,
                })
                && (forall|r: int| 0 <= r < old(self).ranks@.len() ==>
                    if old(self).ranks@[r].at > ji {
                        entry.rank_stamps@[r] == Some(spec_batches_before(self.jobs@, ji) as BatchSeq)
                    } else {
                        entry.rank_stamps@[r].is_none()
                    });
            assert(ji == at as int);
            assert(entry.position == position && entry.unit == unit);
            assert(entry.rank_stamps@[r_idx as int].is_none());
            assert(launched as int == spec_batches_before(self.jobs@, at as int));
            lemma_count_some_set(
                entry.rank_stamps@,
                r_idx as int,
                launched,
                entry.rank_stamps@.len() as int,
            );
        }
        entry.rank_stamps.set(r_idx, Some(launched));
        entry.collected += 1;

        let ghost removed: bool;
        if entry.collected == self.ranks.len() {
            let max_s = Self::compute_max_stamp(&entry.rank_stamps);
            proof {
                let n_rs = entry.rank_stamps@.len() as int;
                lemma_count_some_bound(entry.rank_stamps@, n_rs);
                assert forall|r: int| 0 <= r < n_rs implies
                    entry.rank_stamps@[r] == Some(launched)
                by {
                    assert(entry.rank_stamps@[r].is_some());
                };
                lemma_max_rank_stamp_const(entry.rank_stamps@, n_rs, launched);
                assert(max_s == launched);
                assert(max_s as int == spec_batches_before(self.jobs@, at as int));
                assert forall|r: int| 0 <= r < self.ranks@.len() implies
                    self.ranks@[r].at > at
                by {
                    if r != r_idx as int {
                        assert(entry.rank_stamps@[r].is_some());
                        assert(old(self).ranks@[r].at > at);
                    }
                };
            }
            let _ = self.stamps.remove(idx);
            self.outputs.push_back(ExecutorOutput::SubmitStamped {
                id,
                position: entry.position,
                unit: entry.unit,
                stamp: max_s,
            });
            proof { removed = true; }
        } else {
            self.stamps.set(idx, entry);
            proof { removed = false; }
        }

        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                if r != r_idx as int {
                    assert(old(self).spec_rank_wf(r));
                }
            };
            Self::lemma_stamp_step_preserves_stamps_wf(
                *old(self),
                *self,
                r_idx as int,
                at as int,
                id,
                position,
                unit,
                idx as int,
                removed,
            );
        }
    }

    fn handle_rank_step(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_rank_step(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
        let at = self.ranks[r_idx].at;
        if at >= self.jobs.len() {
            return;
        }
        match self.jobs[at] {
            ExecutorJob::Map { position, unit } =>
                self.handle_rank_step_map(Ghost(rank), r_idx, at, position, unit),
            ExecutorJob::Batch { seq } =>
                self.handle_rank_step_batch(Ghost(rank), r_idx, at, seq),
            ExecutorJob::Stamp { id, position, unit: _unit } =>
                self.handle_rank_step_stamp(Ghost(rank), r_idx, at, id, position, Ghost(_unit)),
        }
    }

    fn handle_device_end(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_device_end(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
                proof {
                    assert(old(self).spec_rank_wf(r_idx as int));
                }
                let mut rk = vec_replace(
                    &mut self.ranks,
                    r_idx,
                    RankState {
                        at: 0,
                        table: Vec::new(),
                        launched: 0,
                        running: RunningQueue::new(),
                        done: 0,
                        ended: 0,
                    },
                );
                if let Some((seq, _)) = rk.running.pop_front() {
                    rk.done = seq;
                }
                self.ranks.set(r_idx, rk);
                proof {
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        if r != r_idx as int {
                            assert(old(self).spec_rank_wf(r));
                        }
                    };
                    if old(self).spec_rank_running(r_idx as int).len() > 0 {
                        assert(self.spec_rank_running(r_idx as int)
                            =~= old(self).spec_rank_running(r_idx as int)
.subrange(1, old(self).spec_rank_running(r_idx as int).len() as int));
                    } else {
                        assert(self.spec_rank_running(r_idx as int)
                            =~= old(self).spec_rank_running(r_idx as int));
                    }
                }
    }

    fn handle_report_ended(&mut self, rank: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_report_ended(*old(self), *final(self), rank),
    {
        let r_idx = rank as usize;
        if r_idx >= self.ranks.len() {
            return;
        }
                proof {
                    assert(old(self).spec_rank_wf(r_idx as int));
                }
                let done_val = self.ranks[r_idx].done;
                let ended_val = self.ranks[r_idx].ended;
                if done_val > ended_val {
                    let mut rk = vec_replace(
                        &mut self.ranks,
                        r_idx,
                        RankState {
                            at: 0,
                            table: Vec::new(),
                            launched: 0,
                            running: RunningQueue::new(),
                            done: 0,
                            ended: 0,
                        },
                    );
                    rk.ended = done_val;
                    self.ranks.set(r_idx, rk);
                }

                let n = self.ranks.len();
                let mut level = self.ranks[0].ended;
                let mut i: usize = 1;
                while i < n
                    invariant
                        1 <= i <= n,
                        n == self.ranks@.len(),
                        level == min_ended(self.ranks@, i as int),
                    decreases n - i,
                {
                    let e = self.ranks[i].ended;
                    if e < level {
                        level = e;
                    }
                    i += 1;
                }

                proof {
                    lemma_min_ended_props(self.ranks@, n as int);
                }

                if level > self.word {
                    self.word = level;
                    self.outputs
.push_back(ExecutorOutput::WordAdvanced { word: self.word });
                }
                proof {
                    assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                        assert(old(self).spec_rank_wf(r));
                        assert(self.ranks@[r].at == old(self).ranks@[r].at);
                        assert(self.ranks@[r].table == old(self).ranks@[r].table);
                        assert(self.ranks@[r].launched == old(self).ranks@[r].launched);
                        assert(self.ranks@[r].running == old(self).ranks@[r].running);
                        assert(self.ranks@[r].done == old(self).ranks@[r].done);
                        assert(self.ranks@[r].ended <= self.ranks@[r].done);
                    };
                }
    }
}

impl Machine for Executor {
    type Input = ExecutorInput;
    type Output = ExecutorOutput;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_exec_next(pre, post, input)
    }

    fn take(&mut self, input: ExecutorInput) {
        match input {
            ExecutorInput::Map { position, unit } => self.handle_map(position, unit),
            ExecutorInput::Release { position, unit } => self.handle_release(position, unit),
            ExecutorInput::HandBatch => self.handle_hand_batch(),
            ExecutorInput::RankStep { rank } => self.handle_rank_step(rank),
            ExecutorInput::DeviceEnd { rank } => self.handle_device_end(rank),
            ExecutorInput::ReportEnded { rank } => self.handle_report_ended(rank),
        }
    }

    fn next(&mut self) -> Option<ExecutorOutput> {
        let out = self.outputs.pop_front();
        proof {
            assert forall|r: int| 0 <= r < self.ranks@.len() implies self.spec_rank_wf(r) by {
                assert(old(self).spec_rank_wf(r));
            };
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Executor safety theorems: X1 (Mapped), X2 (Stamped), X3 (Completed & Rising), X4 (Isolated)
// ---------------------------------------------------------------------------

/// Unconditional X3 (`Completed`): `Executor::inv` implies every running batch on every rank
/// has sequence number strictly greater than `word`.
pub proof fn lemma_exec_inv_implies_x3_completed(e: Executor)
    requires
        e.inv(),
    ensures
        e.spec_x3_completed(),
{
    assert forall|r: int, k: int|
        0 <= r < e.spec_rank_count()
        && 0 <= k < e.spec_rank_running(r).len()
        implies e.spec_rank_running(r)[k].0 > e.spec_word()
    by {
        assert(e.spec_rank_wf(r));
        let rk = e.ranks@[r];
        assert(e.word <= rk.ended);
        assert(rk.ended <= rk.done);
        assert(rk.done < rk.running.view()[k].0);
    };
}

/// Unconditional X3 (`Rising`): every step of `Executor` leaves `word` monotonically non-decreasing.
pub proof fn lemma_exec_step_implies_x3_rising(pre: Executor, post: Executor, input: ExecutorInput)
    requires
        pre.inv(),
        Executor::spec_exec_next(pre, post, input),
    ensures
        post.spec_word() >= pre.spec_word(),
{
}

/// Full `KvExecutor.tla` pool-coupled ghost state proving X1 (`Mapped`), X2 (`Stamped`),
/// X3 (`Completed` & `Rising`), and X4 (`Isolated`) across all executor + buffer-pool steps.
pub ghost struct PoolExecState {
    pub exec: Executor,
    /// Pool's currently free units (`free`).
    pub free: Set<Unit>,
    /// Pool's current position ownership (`owner`).
    pub owner: Map<Position, Unit>,
    /// Positions whose release was handed to the executor and not yet taken by the pool.
    pub releasing: Set<Position>,
    /// Pending stamped releases submitted to the pool `(position, unit, stamp, job_index)`.
    pub pending: Set<(Position, Unit, BatchSeq, int)>,
    /// Stamp job indices already submitted to `pending`.
    pub sent_jobs: Set<int>,
}

/// X1 (`Mapped` in `ExecutorSafety.tla`, A1): every rank's table maps a position only to the
/// unit the pool currently owns for that position.
pub open spec fn spec_x1_mapped(s: PoolExecState) -> bool {
    forall|r: int, p: Position|
        0 <= r < s.exec.spec_rank_count()
        && #[trigger] s.exec.spec_rank_table(r).dom().contains(p) ==>
            s.owner.dom().contains(p) && s.owner[p] == s.exec.spec_rank_table(r)[p]
}

/// X2 (`Stamped` in `ExecutorSafety.tla`, A2): every submitted stamped release's stamp is
/// `>=` every running batch on any rank that addresses `(q.p, q.u)`.
pub open spec fn spec_x2_stamped(s: PoolExecState) -> bool {
    forall|q: (Position, Unit, BatchSeq, int), r: int, k: int|
        s.pending.contains(q)
        && 0 <= r < s.exec.spec_rank_count()
        && 0 <= k < s.exec.spec_rank_running(r).len()
        && s.exec.spec_rank_running(r)[k].1.dom().contains(q.0)
        && s.exec.spec_rank_running(r)[k].1[q.0] == q.1 ==>
            s.exec.spec_rank_running(r)[k].0 <= q.2
}

/// X4 (`Isolated` in `ExecutorSafety.tla`, A4): every running batch on every rank reads/writes
/// only units that are NOT free and that the pool currently owns for those exact positions.
pub open spec fn spec_x4_isolated(s: PoolExecState) -> bool {
    forall|r: int, k: int, p: Position|
        0 <= r < s.exec.spec_rank_count()
        && 0 <= k < s.exec.spec_rank_running(r).len()
        && s.exec.spec_rank_running(r)[k].1.dom().contains(p) ==> {
            let u = s.exec.spec_rank_running(r)[k].1[p];
            !s.free.contains(u) && s.owner.dom().contains(p) && s.owner[p] == u
        }
}

/// Combined inductive invariant for the pool-coupled `KvExecutor.tla` protocol.
pub open spec fn spec_pool_exec_inv(s: PoolExecState) -> bool {
    let jobs = s.exec.spec_jobs();
    &&& s.exec.inv()
    // Disjointness of pool free units and owned units.
    &&& forall|p: Position| s.owner.dom().contains(p) ==> !s.free.contains(s.owner[p])
    &&& forall|p1: Position, p2: Position|
        s.owner.dom().contains(p1) && s.owner.dom().contains(p2) && p1 != p2 ==>
            s.owner[p1] != s.owner[p2]
    // Releasing positions are owned.
    &&& forall|p: Position| s.releasing.contains(p) ==> s.owner.dom().contains(p)
    // Replaying the full job log matches `owner` minus positions currently `releasing`.
    &&& forall|p: Position| spec_replay_table(jobs, jobs.len() as int).dom().contains(p) <==>
        (s.owner.dom().contains(p) && !s.releasing.contains(p))
    &&& forall|p: Position| spec_replay_table(jobs, jobs.len() as int).dom().contains(p) ==>
        spec_replay_table(jobs, jobs.len() as int)[p] == s.owner[p]
    // Every `pending` release came from a `Stamp` job `ji` already passed by every rank,
    // with `p in releasing`, `owner[p] == u`, `stamp == spec_batches_before(jobs, ji)`,
    // and NO `Map` job for `p` appears after `ji` in `jobs`.
    &&& forall|q: (Position, Unit, BatchSeq, int)| s.pending.contains(q) ==> {
        let (p, u, st, ji) = q;
        &&& 0 <= ji < jobs.len()
        &&& s.releasing.contains(p)
        &&& s.owner.dom().contains(p) && s.owner[p] == u
        &&& st as int == spec_batches_before(jobs, ji)
        &&& (exists|id: StampId| jobs[ji] == (ExecutorJob::Stamp { id, position: p, unit: u }))
        &&& forall|r: int| 0 <= r < s.exec.spec_rank_count() ==> s.exec.spec_rank_at(r) > ji
        &&& forall|j: int| ji < j < jobs.len() ==>
            match #[trigger] jobs[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            }
    }
    // Safety properties carried inductively.
    &&& spec_x1_mapped(s)
    &&& spec_x2_stamped(s)
    &&& s.exec.spec_x3_completed()
    &&& spec_x4_isolated(s)
}

/// Replay helper: if `jobs[ji]` stamps `p` and no `Map { position: p,.. }` occurs in `(ji, k)`,
/// then `p` is absent from `spec_replay_table(jobs, k)`.
proof fn lemma_replay_absent_after_stamp(
    jobs: Seq<ExecutorJob>,
    ji: int,
    k: int,
    p: Position,
)
    requires
        0 <= ji < k <= jobs.len(),
        match jobs[ji] {
            ExecutorJob::Stamp { position,.. } => position == p,
            _ => false,
        },
        forall|j: int| ji < j < k ==>
            match #[trigger] jobs[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            },
    ensures
        !spec_replay_table(jobs, k).dom().contains(p),
    decreases k - ji,
{
    if k == ji + 1 {
        assert(!spec_replay_table(jobs, ji + 1).dom().contains(p));
    } else {
        lemma_replay_table_push_step(jobs, ji, k - 1, p);
        lemma_replay_absent_after_stamp(jobs, ji, k - 1, p);
    }
}

proof fn lemma_replay_table_push_step(jobs: Seq<ExecutorJob>, ji: int, k: int, p: Position)
    requires
        0 <= ji < k < jobs.len(),
        match jobs[k] {
            ExecutorJob::Map { position,.. } => position != p,
            _ => true,
        },
    ensures
        !spec_replay_table(jobs, k).dom().contains(p) ==>
            !spec_replay_table(jobs, k + 1).dom().contains(p),
{
}

/// Key safety theorem of `KvExecutor.tla`: when the pool executes `Take(q)` after `word >= q.s`,
/// X1 (`Mapped`), X2 (`Stamped`), X3 (`Completed`), and X4 (`Isolated`) are ALL preserved!
pub proof fn lemma_exec_pool_take_preserves_safety(
    pre: PoolExecState,
    post: PoolExecState,
    q: (Position, Unit, BatchSeq, int),
)
    requires
        spec_pool_exec_inv(pre),
        pre.pending.contains(q),
        pre.exec.spec_word() >= q.2,
        post.exec == pre.exec,
        post.pending =~= pre.pending.remove(q),
        post.owner =~= pre.owner.remove(q.0),
        post.free =~= pre.free.insert(q.1),
        post.releasing =~= pre.releasing.remove(q.0),
        post.sent_jobs =~= pre.sent_jobs,
    ensures
        spec_x1_mapped(post),
        spec_x2_stamped(post),
        post.exec.spec_x3_completed(),
        spec_x4_isolated(post),
{
    let (p, u, st, ji) = q;
    let jobs = pre.exec.spec_jobs();
    // 1. Prove X1 (`Mapped`): no rank currently maps `p`, because every rank passed `ji`
    //    (where `p` was removed) and no `Map` for `p` appeared after `ji`.
    assert(spec_x1_mapped(post)) by {
        assert forall|r: int, pos: Position|
            0 <= r < post.exec.spec_rank_count()
            && post.exec.spec_rank_table(r).dom().contains(pos)
            implies post.owner.dom().contains(pos) && post.owner[pos] == post.exec.spec_rank_table(r)[pos]
        by {
            if pos == p {
                assert(pre.exec.spec_rank_wf(r));
                assert(pre.pending.contains(q));
                let at_r = pre.exec.spec_rank_at(r);
                assert(ji < at_r <= jobs.len());
                lemma_replay_absent_after_stamp(jobs, ji, at_r, p);
                assert(pre.exec.spec_rank_table(r) =~= spec_replay_table(jobs, at_r));
                assert(false);
            } else {
                assert(pre.exec.spec_rank_table(r).dom().contains(pos));
                assert(pre.owner.dom().contains(pos) && pre.owner[pos] == pre.exec.spec_rank_table(r)[pos]);
            }
        };
    };
    // 2. Prove X2 (`Stamped`): `post.pending` is a subset of `pre.pending` and `exec` is unchanged.
    assert(spec_x2_stamped(post));
    // 3. Prove X3 (`Completed`): `exec` is unchanged.
    assert(post.exec.spec_x3_completed());
    // 4. Prove X4 (`Isolated`): NO running batch on ANY rank reads `(p, u)` or uses `u`, because
    //    by X2 any batch reading `(p, u)` has `seq <= st`, while by X3 every running batch has
    //    `seq > word >= st`, contradiction! And by owner injectivity no other position maps to `u`.
    assert(spec_x4_isolated(post)) by {
        assert forall|r: int, k: int, pos: Position|
            0 <= r < post.exec.spec_rank_count()
            && 0 <= k < post.exec.spec_rank_running(r).len()
            && post.exec.spec_rank_running(r)[k].1.dom().contains(pos)
            implies {
                let unit = post.exec.spec_rank_running(r)[k].1[pos];
                !post.free.contains(unit) && post.owner.dom().contains(pos) && post.owner[pos] == unit
            }
        by {
            let b = pre.exec.spec_rank_running(r)[k];
            let unit = b.1[pos];
            // By `pre` X4, `pre.owner[pos] == unit` and `!pre.free.contains(unit)`.
            assert(pre.owner.dom().contains(pos) && pre.owner[pos] == unit);
            assert(!pre.free.contains(unit));
            if pos == p {
                // Then `unit == pre.owner[p] == u`, so `b` reads `(p, u)`.
                // By X2: `b.0 <= st`. By X3: `b.0 > word >= st`. Contradiction!
                assert(unit == u);
                assert(b.0 <= st);
                assert(b.0 > pre.exec.spec_word());
                assert(false);
            } else {
                // `pos != p`, so by owner injectivity `unit == pre.owner[pos] != pre.owner[p] == u`.
                assert(unit != u);
                assert(!post.free.contains(unit));
                assert(post.owner.dom().contains(pos) && post.owner[pos] == unit);
            }
        };
    };
}

/// Proves that `RankStep` stamping a release job at `ji` produces a stamp `s == spec_batches_before(jobs, ji)`
/// that satisfies X2 (`Stamped`) against every currently running batch on every rank!
pub proof fn lemma_exec_stamp_satisfies_x2(
    e: Executor,
    ji: int,
    p: Position,
    u: Unit,
)
    requires
        e.inv(),
        0 <= ji < e.spec_jobs().len(),
        exists|id: StampId| e.spec_jobs()[ji] == (ExecutorJob::Stamp { id, position: p, unit: u }),
        forall|j: int| ji < j < e.spec_jobs().len() ==>
            match #[trigger] e.spec_jobs()[j] {
                ExecutorJob::Map { position,.. } => position != p,
                _ => true,
            },
    ensures
        forall|r: int, k: int|
            0 <= r < e.spec_rank_count()
            && 0 <= k < e.spec_rank_running(r).len()
            && e.spec_rank_running(r)[k].1.dom().contains(p)
            && e.spec_rank_running(r)[k].1[p] == u ==>
                e.spec_rank_running(r)[k].0 <= spec_batches_before(e.spec_jobs(), ji),
{
    let jobs = e.spec_jobs();
    assert forall|r: int, k: int|
        0 <= r < e.spec_rank_count()
        && 0 <= k < e.spec_rank_running(r).len()
        && e.spec_rank_running(r)[k].1.dom().contains(p)
        && e.spec_rank_running(r)[k].1[p] == u
        implies e.spec_rank_running(r)[k].0 <= spec_batches_before(jobs, ji)
    by {
        assert(e.spec_rank_wf(r));
        let rk = e.ranks@[r];
        let rv = rk.running.view();
        let b = rv[k];
        assert(rv[k] == b);
        let bj = choose|bj: int|
            0 <= bj < rk.at as int
            && jobs[bj] == (ExecutorJob::Batch { seq: b.0 })
            && spec_table_map(b.1@) == spec_replay_table(jobs, bj);
        if bj > ji {
            lemma_replay_absent_after_stamp(jobs, ji, bj, p);
            assert(!spec_table_map(b.1@).dom().contains(p));
            assert(false);
        } else {
            // `bj < ji` (cannot equal `ji` since `jobs[ji]` is `Stamp` and `jobs[bj]` is `Batch`).
            assert(bj < ji);
            assert(b.0 as int == spec_batches_before(jobs, bj) + 1);
            assert(spec_batches_before(jobs, bj + 1) == spec_batches_before(jobs, bj) + 1);
            lemma_batches_before_mono(jobs, bj + 1, ji);
            assert(b.0 as int <= spec_batches_before(jobs, ji));
        }
    };
}

} // verus!

// Plain-Rust diagnostic checks formatting human-readable messages (outside `verus!`, zero `external_body`).
impl Scheduler {
    /// Structural invariant check verified after every transition.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.running.len() != self.group_batches.len() {
            return Err(format!(
                "running len {} != group_batches len {}",
                self.running.len(),
                self.group_batches.len()
            ));
        }
        for (g, (&cnt, queue)) in self.running.iter().zip(&self.group_batches).enumerate() {
            if cnt > self.budget.queue_depth {
                return Err(format!(
                    "group {g} in-flight {cnt} exceeds queue_depth {}",
                    self.budget.queue_depth
                ));
            }
            if queue.len() != cnt as usize {
                return Err(format!(
                    "group {g} queue len {} != running count {cnt}",
                    queue.len()
                ));
            }
        }
        for (id, req) in &self.requests {
            match req.group {
                Some(g) => {
                    let Some(&g_cnt) = self.running.get(g as usize) else {
                        return Err(format!("request {id} assigned to unknown group {g}"));
                    };
                    if req.in_flight == 0 || req.in_flight > g_cnt {
                        return Err(format!(
                            "request {id} in_flight {} invalid for group {g} running {g_cnt}",
                            req.in_flight
                        ));
                    }
                }
                None => {
                    if req.in_flight != 0 {
                        return Err(format!(
                            "idle request {id} has non-zero in_flight {}",
                            req.in_flight
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Executor {
    /// Verifies `KvExecutor.tla` guarantees: monotonic `completed` word never exceeds any rank's
    /// awaited batch `done`, and running batches are strictly ascending per rank.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check(&self) -> Result<(), String> {
        for (idx, r) in self.ranks.iter().enumerate() {
            if self.word > r.done {
                return Err(format!(
                    "completed word {} exceeds rank {idx} done {} (A3)",
                    self.word, r.done
                ));
            }
            if r.ended > r.done || r.done > r.launched {
                return Err(format!(
                    "rank {idx} ordering violated: ended={} done={} launched={}",
                    r.ended, r.done, r.launched
                ));
            }
            let mut prev = r.done;
            for slot in &r.running.slots[r.running.head..] {
                if let Some((seq, _)) = slot {
                    if *seq <= prev {
                        return Err(format!("rank {idx} stream batches out of order"));
                    }
                    prev = *seq;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::harness;
    use crate::machine::{drain, replay};
    use crate::registry::Registry;

    fn two_requests() -> Scheduler {
        let budget = Budget {
            tokens: 2,
            requests: 2,
            queue_depth: 1,
        };
        let mut scheduler = Scheduler::new(1, budget, 2);

        scheduler.take(Input::Arrived {
            request: 1,
            pending: 2,
        });
        scheduler.take(Input::Arrived {
            request: 2,
            pending: 1,
        });

        scheduler
    }

    fn every_answer() -> Vec<Vec<Batch>> {
        let mut pieces = Vec::new();
        for request in 1..=3 {
            for tokens in 0..=3 {
                pieces.push(Work { request, tokens });
            }
        }

        let mut works = vec![Vec::new()];
        for first in &pieces {
            works.push(vec![first.clone()]);
            for second in &pieces {
                works.push(vec![first.clone(), second.clone()]);
            }
        }

        let mut batches = Vec::new();
        for group in 0..=1 {
            for work in &works {
                batches.push(Batch {
                    group,
                    work: work.clone(),
                });
            }
        }

        let mut answers = vec![Vec::new()];
        for first in &batches {
            answers.push(vec![first.clone()]);
            for second in &batches {
                answers.push(vec![first.clone(), second.clone()]);
            }
        }

        answers
    }

    #[test]
    fn whatever_a_schedule_answers_the_step_is_legal_or_refused_whole() {
        let start = two_requests();
        let (mut accepted, mut refused) = (0, 0);

        for answer in every_answer() {
            let mut scheduler = start.clone();
            scheduler.take(Input::Picked(answer.clone()));
            let outputs = drain(&mut scheduler);

            if start.check(&answer).is_err() {
                assert!(matches!(outputs.as_slice(), [Output::Fault(_)]));
                assert_eq!(scheduler.check(&[]), start.check(&[]));
                assert!(scheduler.is_ready(1) && scheduler.is_ready(2));
                refused += 1;
                continue;
            }

            let mut tokens = 0;
            let mut requests = BTreeSet::new();
            for output in &outputs {
                let Output::Launch(batch) = output else {
                    continue;
                };

                assert_eq!(batch.group, 0);
                for work in &batch.work {
                    let pending = if work.request == 1 { 2 } else { 1 };

                    assert!((1..=pending).contains(&work.tokens));
                    assert!(requests.insert(work.request));
                    tokens += work.tokens;
                }
            }

            assert!(tokens <= 2);
            accepted += 1;
        }

        assert!(accepted > 0 && refused > 0);
    }

    #[test]
    fn a_schedule_that_passes_a_ready_request_over_is_at_fault_and_unregistered() {
        let mut schedules = Registry::new();
        schedules.register("schedule", "", "arrival").unwrap();
        schedules.register("schedule", "", "idle").unwrap();

        let mut scheduler = two_requests();
        let mut faults = Vec::new();

        for _ in 0..3 {
            scheduler.take(Input::Picked(Vec::new()));

            for output in drain(&mut scheduler) {
                if let Output::Fault(fault) = output {
                    schedules.unregister("schedule", "");
                    faults.push(fault);
                }
            }
        }

        assert_eq!(
            faults,
            [Fault::Stalled {
                request: 1,
                steps: 3
            }]
        );
        assert_eq!(schedules.resolve("schedule", ""), Some(&"arrival"));

        scheduler.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![
                Work {
                    request: 1,
                    tokens: 1,
                },
                Work {
                    request: 2,
                    tokens: 1,
                },
            ],
        }]));

        assert!(matches!(
            drain(&mut scheduler).as_slice(),
            [Output::Launch(_)]
        ));
    }

    #[test]
    fn a_recorded_run_replays_to_the_same_outputs() {
        let inputs = [
            Input::Arrived {
                request: 1,
                pending: 2,
            },
            Input::Picked(vec![Batch {
                group: 0,
                work: vec![Work {
                    request: 1,
                    tokens: 3,
                }],
            }]),
            Input::Picked(vec![Batch {
                group: 0,
                work: vec![Work {
                    request: 1,
                    tokens: 2,
                }],
            }]),
            Input::Finished { group: 0 },
        ];
        let budget = Budget {
            tokens: 2,
            requests: 2,
            queue_depth: 1,
        };

        let mut scheduler = Scheduler::new(1, budget, 2);
        let mut trace = Vec::new();
        for input in inputs {
            scheduler.take(input.clone());
            trace.push((input, drain(&mut scheduler)));
        }

        assert_eq!(
            trace[1].1,
            [Output::Fault(Fault::BeyondPending {
                request: 1,
                tokens: 3,
                pending: 2
            })]
        );
        assert_eq!(trace[3].1, [Output::Ended(1)]);
        assert_eq!(
            replay(&mut Scheduler::new(1, budget, 2), trace.clone()),
            Ok(())
        );

        trace[3].1.clear();
        assert_eq!(replay(&mut Scheduler::new(1, budget, 2), trace), Err(3));
    }

    #[test]
    fn executor_stamps_max_across_ranks_and_advances_completed_word_by_min() {
        let mut exec = Executor::new(2);
        exec.take(ExecutorInput::Map {
            position: 0,
            unit: 7,
        });
        exec.take(ExecutorInput::HandBatch);
        exec.take(ExecutorInput::Release {
            position: 0,
            unit: 7,
        });
        // Rank 0 applies map, batch 1, stamp (stamp=1).
        for _ in 0..3 {
            exec.take(ExecutorInput::RankStep { rank: 0 });
        }
        assert!(drain(&mut exec).is_empty());
        // Rank 1 applies map, batch 1, stamp (stamp=1) -> submits stamped release with stamp 1.
        for _ in 0..3 {
            exec.take(ExecutorInput::RankStep { rank: 1 });
        }
        assert_eq!(
            drain(&mut exec),
            vec![ExecutorOutput::SubmitStamped {
                id: 1,
                position: 0,
                unit: 7,
                stamp: 1,
            }]
        );
        // Only rank 0 finishes -> completed word stays 0.
        exec.take(ExecutorInput::DeviceEnd { rank: 0 });
        exec.take(ExecutorInput::ReportEnded { rank: 0 });
        assert!(drain(&mut exec).is_empty());
        assert_eq!(exec.completed_word(), 0);
        // Rank 1 finishes -> completed word rises to 1.
        exec.take(ExecutorInput::DeviceEnd { rank: 1 });
        exec.take(ExecutorInput::ReportEnded { rank: 1 });
        assert_eq!(drain(&mut exec), vec![ExecutorOutput::WordAdvanced { word: 1 }]);
        assert_eq!(exec.completed_word(), 1);
        assert!(exec.check().is_ok());

        // Exhaustive small enumeration via shared harness.
        let mut start = Executor::new(2);
        start.take(ExecutorInput::Map {
            position: 0,
            unit: 1,
        });
        start.take(ExecutorInput::HandBatch);
        start.take(ExecutorInput::Release {
            position: 0,
            unit: 1,
        });
        let alphabet = vec![
            ExecutorInput::RankStep { rank: 0 },
            ExecutorInput::RankStep { rank: 1 },
            ExecutorInput::DeviceEnd { rank: 0 },
            ExecutorInput::DeviceEnd { rank: 1 },
            ExecutorInput::ReportEnded { rank: 0 },
            ExecutorInput::ReportEnded { rank: 1 },
        ];
        let report = harness::enumerate(
            start,
            6,
            Clone::clone,
            |s, _| s.clone(),
            |s| {
                format!(
                    "{}|{:?}|{:?}|{:?}",
                    s.word,
                    s.ranks.iter().map(|r| r.at).collect::<Vec<_>>(),
                    s.ranks.iter().map(|r| r.done).collect::<Vec<_>>(),
                    s.ranks.iter().map(|r| r.ended).collect::<Vec<_>>()
                )
            },
            |_| alphabet.clone(),
            Executor::check,
            |_| {},
        )
.unwrap();
        assert!(report.states > 10 && report.transitions > 60);
    }

    #[test]
    fn scheduler_queue_depth_two_pipelining_and_isolation() {
        let mut sched = Scheduler::new(
            2,
            Budget {
                tokens: 8,
                requests: 4,
                queue_depth: 2,
            },
            4,
        );
        sched.take(Input::Arrived {
            request: 1,
            pending: 4,
        });
        sched.take(Input::Arrived {
            request: 2,
            pending: 2,
        });
        let _ = drain(&mut sched);

        // Batch 1 on group 0: req 1 (2 tokens).
        sched.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![Work {
                request: 1,
                tokens: 2,
            }],
        }]));
        assert_eq!(sched.group_in_flight(0), 1);
        assert_eq!(sched.request_in_flight(1), 1);
        assert!(sched.check_invariants().is_ok());

        // Single-writer isolation rejects placing req 1 on group 1 while in flight on group 0.
        let _ = drain(&mut sched);
        sched.take(Input::Picked(vec![Batch {
            group: 1,
            work: vec![Work {
                request: 1,
                tokens: 1,
            }],
        }]));
        assert!(matches!(
            drain(&mut sched).as_slice(),
            [Output::Fault(Fault::NoRequest(_))]
        ));

        // Batch 2 pipelined on group 0: req 1 (2 tokens) + req 2 (2 tokens).
        sched.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![
                Work {
                    request: 1,
                    tokens: 2,
                },
                Work {
                    request: 2,
                    tokens: 2,
                },
            ],
        }]));
        assert_eq!(sched.group_in_flight(0), 2);
        assert_eq!(sched.request_in_flight(1), 2);
        assert_eq!(sched.request_in_flight(2), 1);
        assert!(sched.check_invariants().is_ok());

        // Exceeding queue_depth = 2 on group 0 is refused.
        let _ = drain(&mut sched);
        sched.take(Input::Demand {
            request: 2,
            pending: 1,
        });
        sched.take(Input::Picked(vec![Batch {
            group: 0,
            work: vec![Work {
                request: 2,
                tokens: 1,
            }],
        }]));
        assert!(matches!(
            drain(&mut sched).as_slice(),
            [Output::Fault(Fault::NoGroup(_))]
        ));

        // First Finished { group: 0 } completes Batch 1 only: req 1 drops from 2 -> 1, req 2 untouched!
        let _ = drain(&mut sched);
        sched.take(Input::Finished { group: 0 });
        assert!(drain(&mut sched).is_empty());
        assert_eq!(sched.group_in_flight(0), 1);
        assert_eq!(sched.request_in_flight(1), 1);
        assert_eq!(sched.request_in_flight(2), 1);
        assert!(sched.check_invariants().is_ok());

        // Second Finished { group: 0 } completes Batch 2: req 1 (pending 0) ends, req 2 (pending 1) becomes idle.
        sched.take(Input::Finished { group: 0 });
        assert_eq!(drain(&mut sched), vec![Output::Ended(1)]);
        assert_eq!(sched.group_in_flight(0), 0);
        assert_eq!(sched.request_in_flight(1), 0);
        assert_eq!(sched.request_in_flight(2), 0);
        assert!(sched.check_invariants().is_ok());

        // Drop while in-flight cleans group_batches safely so ID re-admission works.
        sched.take(Input::Picked(vec![Batch {
            group: 1,
            work: vec![Work {
                request: 2,
                tokens: 1,
            }],
        }]));
        sched.take(Input::Dropped { request: 2 });
        sched.take(Input::Arrived {
            request: 2,
            pending: 3,
        });
        sched.take(Input::Finished { group: 1 });
        assert_eq!(sched.group_in_flight(1), 0);
        assert_eq!(sched.request_in_flight(2), 0);
        assert!(sched.check_invariants().is_ok());
    }
}
