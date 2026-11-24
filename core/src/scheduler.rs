//! The scheduler and the executor: the bookkeeping of the step loop.
//!
//! Each step the scheduler lends the schedule package in effect the step's decision
//! ([`Scheduler::decide`], answered by `Schedule::pick`): the requests that are ready and the
//! groups with room for a batch, as the candidates of one decision ([`crate::decision`]). The
//! package answers which of them compute how many tokens, as picks of those candidates.
//! [`Scheduler`] holds the facts that answer is about (which requests run, the positions the model
//! stated for each one's next step, the steps each request and each group has in flight, the
//! step's budget).
//!
//! What the candidates and the picks' types guarantee of an answer, the scheduler does not check:
//!
//! | Property | Why no answer breaks it | What it protects |
//! | --- | --- | --- |
//! | The group exists, is named once, and has fewer than `queue_depth` batches in flight | the decision lends only such groups; a pick is not `Copy` | A group's ranks take its batches one at a time, in one order |
//! | The request runs and has fewer than `call_window` steps in flight | the decision lends only ready requests | A request's steps land in the order they launched |
//! | The work computes a token | its count is a `NonZeroU32` | A launched batch makes progress |
//! | A request appears once in a step | a pick is not `Copy` | One writer of a private block |
//!
//! What no type states, it checks before anything changes, and the check and the property it
//! protects are listed together, so the model assumes of a schedule only what this code refuses:
//!
//! | Check | Fault | What it protects |
//! | --- | --- | --- |
//! | A request with steps in flight computes on the group they run on | `Pinned` | A request's steps run on the device that holds its positions |
//! | No more tokens than the model stated for the request's next step | `BeyondPending` | Positions are added only for tokens the model said wait |
//! | Within the step's budget | `BeyondBudget` | The shapes the runner prepared hold the batch |
//! | A ready request is not passed over beyond the bound | `Stalled` | Every request ends |
//!
//! The last row is the one liveness assumption: the scheduler computes it from its own state, so a
//! schedule that stalls is at fault as one that answers an illegal batch is. It holds a schedule
//! at fault only for a request it could have scheduled: a step counts toward the bound only while
//! the request is ready, and a request the base states no positions for, or does not state at all,
//! is not. The base states a request from its first call on, once it runs: a request that waits
//! for its admission computes nothing a step could name, and its wait is the base's to judge by
//! the same rule, counting only the time the base had room to admit it and the schedule left it
//! out.
//!
//! A request's `pending` is the bound the model stated for its next step (`Forward::positions`,
//! given as [`Input::Demand`]). A launch consumes it whole, and the request is ready again only
//! once the model states the step after it, which pipelines a request's steps up to
//! `call_window` deep. A request leaves the scheduler only by [`Input::Dropped`].
//!
//! # Only the scheduler decides what launches, and only a package decides what it is
//!
//! The scheduler is the only holder of the step loop's facts, and the only source of its effects.
//! Three things make that a property of the code rather than of its authors:
//!
//! - A batch reaches a group's ranks only as a [`Launch`], and only the scheduler constructs a
//!   `Launch`: its fields are private and it has no public constructor. A backend therefore
//!   launches what the scheduler accepted and nothing else, whatever state it keeps of its own.
//! - A `Launch` is not `Clone`: carrying it out consumes it, so a batch launches once, and the end
//!   of a batch is made only by consuming its launch ([`Launch::finished`]). The scheduler still
//!   checks each end against what it launched (a recorded trace replayed out of order, the end of
//!   a batch reported before the end of the one launched before it on the same group), refuses
//!   and counts the ones that report nothing ([`Scheduler::refusals`]), and changes nothing for
//!   them.
//! - A step's work is an answer of the step's decision, made of picks the scheduler's candidates
//!   lent and of nothing else: a pick of another decision does not type-check, and a backend
//!   that holds no candidate of the decision has no pick to answer with.
//!
//! A backend that launches a batch the scheduler did not accept does not compile:
//!
//! ```compile_fail,E0451
//! use evoserve_core::scheduler::{Batch, Launch};
//! let forged = Launch { step: 0, batch: Batch { group: 0, work: Vec::new() } };
//! ```
//!
//! Nor does one that answers the step's decision with a pick of a decision of its own (rustc
//! reports that the pick's lifetime may not live long enough, an error without a code):
//!
//! ```compile_fail
//! use evoserve_core::Machine;
//! use evoserve_core::decision::Brand;
//! use evoserve_core::scheduler::{Budget, Input, Scheduler};
//!
//! let budget = Budget { tokens: 1, requests: 1, queue_depth: 1, call_window: 1 };
//! let mut scheduler = Scheduler::new(1, budget, 2);
//! scheduler.take(Input::Demand { request: 1, pending: 1 });
//! Brand::new(|own| {
//!     let (group, _) = own.lend(vec![0_u32]).split().remove(0);
//!     scheduler.decide(|_requests, _groups| vec![(group, Vec::new())]);
//! });
//! ```
//!
//! Nor does one that launches an accepted batch twice:
//!
//! ```compile_fail,E0382
//! use std::num::NonZeroU32;
//! use evoserve_core::Machine;
//! use evoserve_core::scheduler::{Budget, Input, Output, Scheduler};
//!
//! fn submit(_: evoserve_core::scheduler::Launch) {}
//!
//! let budget = Budget { tokens: 1, requests: 1, queue_depth: 1, call_window: 1 };
//! let mut scheduler = Scheduler::new(1, budget, 2);
//! scheduler.take(Input::Demand { request: 1, pending: 1 });
//! scheduler.decide(|requests, groups| {
//!     let (group, _) = groups.split().remove(0);
//!     let (request, _) = requests.split().remove(0);
//!     vec![(group, vec![(request, NonZeroU32::MIN)])]
//! });
//! if let Some(Output::Launch(launch)) = scheduler.next() {
//!     submit(launch);
//!     submit(launch);
//! }
//! ```
//!
//! What the types allow, the same calls in their right order: the decision lent to a parametric
//! chooser (as a package is), and its launch carried out by the one loop that joins a machine and
//! its backend ([`crate::machine::run`]):
//!
//! ```
//! use std::collections::VecDeque;
//! use std::num::NonZeroU32;
//! use evoserve_core::decision::{Candidates, Pick};
//! use evoserve_core::Machine;
//! use evoserve_core::machine::{Backend, run};
//! use evoserve_core::scheduler::{Batch, Budget, Input, Output, Scheduler};
//!
//! /// A schedule: every lent request, all its stated tokens, on the first lent group.
//! fn all<'s>(
//!     requests: Candidates<'s, u64>,
//!     groups: Candidates<'s, u32>,
//! ) -> Vec<(Pick<'s, u32>, Vec<(Pick<'s, u64>, NonZeroU32)>)> {
//!     let Some((group, _)) = groups.split().into_iter().next() else {
//!         return Vec::new();
//!     };
//!     let work = requests.split().into_iter().map(|(request, _)| (request, NonZeroU32::MIN));
//!     vec![(group, work.collect())]
//! }
//!
//! /// A backend over one group: it launches what it is handed and reports each launched batch as
//! /// ended.
//! struct Ranks {
//!     events: VecDeque<Input>,
//!     launched: Vec<Batch>,
//! }
//!
//! impl Backend<Scheduler> for Ranks {
//!     fn perform(&mut self, output: Output) {
//!         match output {
//!             // The batch runs on the group's ranks; once they end it, its end is reported.
//!             Output::Launch(launch) => {
//!                 self.launched.push(launch.batch().clone());
//!                 self.events.push_back(launch.finished());
//!             }
//!             Output::Fault(fault) => panic!("{fault:?}"),
//!         }
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.events.pop_front()
//!     }
//! }
//!
//! let budget = Budget { tokens: 2, requests: 1, queue_depth: 1, call_window: 1 };
//! let mut scheduler = Scheduler::new(1, budget, 2);
//! scheduler.take(Input::Demand { request: 1, pending: 1 });
//! scheduler.decide(all);
//!
//! let mut ranks = Ranks { events: VecDeque::new(), launched: Vec::new() };
//! run(&mut scheduler, &mut ranks);
//!
//! // The launch consumed the stated step; nothing is lent until the model states the next one.
//! assert_eq!(ranks.launched.len(), 1);
//! assert_eq!(scheduler.request_in_flight(1), 0);
//! assert_eq!(scheduler.candidates(), (vec![], vec![0]));
//! assert_eq!(scheduler.refusals(), 0);
//! ```
//!
//! A base that forms a step call by call, and must refuse a call before it changes anything of its
//! own, asks [`Scheduler::accepts`] of each call beside the calls it accepted so far, held in a
//! [`Proposal`] with their totals and the requests they name. The answer is the step's decision of
//! the step with the call added, relative to the calls before it (verified as
//! `Scheduler::spec_accepted`), in time independent of the step's size and logarithmic in the
//! requests the scheduler holds; the step itself still reaches the scheduler only through
//! [`Scheduler::decide`].
//!
//! [`Executor`] implements the group job/stamp/completed-word protocol of `KvExecutor.tla`
//! (guarantees A1–A4 / X1–X4 to the buffer pool).
//!
//! Both [`Scheduler`] and [`Executor`] are verified in place by Verus against 1-to-1 TLA+ action
//! specifications (`Scheduler.tla` and `KvExecutor.tla` in `tools/verification/scheduler/model/`)
//! with zero `assume`, `admit`, or `external_body`. A decision's answer reaches the verified step
//! only through [`Scheduler::decide`], and its form (`spec_batches_formed`) is the precondition of
//! the step it applies: the decision's brand establishes it, which Verus, erasing lifetimes, does
//! not see.

use core::num::NonZeroU32;

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::decision::{Brand, Candidates, Pick};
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
// Scheduler types and the 1-to-1 `Scheduler.tla` specification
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

/// A step's capacity and the depth of the step pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The most tokens one step computes, over every group of the answer.
    pub tokens: u32,
    /// The most pieces of work one step holds, over every group of the answer.
    pub requests: u32,
    /// The most batches one group has in flight at once (`1`: one batch at a time).
    pub queue_depth: u32,
    /// The most steps one request has in flight at once.
    pub call_window: u32,
}

/// The end of a launched batch on every rank of its group. Only [`Launch::finished`] constructs
/// one outside the core.
#[derive(Debug, PartialEq, Eq)]
pub struct Finished {
    pub(crate) step: u64,
    pub(crate) group: GroupId,
}

impl Finished {
    /// The step whose answer launched the batch that ended.
    pub closed spec fn step_view(&self) -> u64 {
        self.step
    }

    /// The group whose ranks ended it.
    pub closed spec fn group_view(&self) -> GroupId {
        self.group
    }
}

/// What reaches [`Scheduler`].
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// `Model::next` stated `pending` positions for the request's next step (`Forward::positions`),
    /// replacing what it stated before. The first `Demand` of a request registers it.
    Demand { request: RequestId, pending: u32 },
    /// The request ended or was cancelled: the scheduler forgets it, and its steps still in flight
    /// end without it.
    Dropped { request: RequestId },
    /// A batch the scheduler launched ended on every rank of its group ([`Launch::finished`]).
    Finished(Finished),
    /// The time.
    Tick { now: u64 },
}

/// What [`Scheduler`] asks to be done.
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// Hand a batch the scheduler accepted to its group's ranks.
    Launch(Launch),
    /// The schedule in effect is at fault; the registry unregisters it.
    Fault(Fault),
}

/// A batch the scheduler accepted, as it leaves the core. Only the scheduler constructs one, and
/// reporting its end consumes it.
#[derive(Debug, PartialEq, Eq)]
pub struct Launch {
    pub(crate) step: u64,
    pub(crate) batch: Batch,
}

impl Launch {
    /// The step whose answer launched the batch.
    pub closed spec fn step_view(&self) -> u64 {
        self.step
    }

    /// The batch, as the package answered it.
    pub closed spec fn batch_view(&self) -> Batch {
        self.batch
    }

    /// The step whose answer launched the batch.
    pub fn step(&self) -> (res: u64)
        ensures
            res == self.step_view(),
    {
        self.step
    }

    /// The group whose ranks run the batch.
    pub fn group(&self) -> (res: GroupId)
        ensures
            res == self.batch_view().group,
    {
        self.batch.group
    }

    /// The batch, as the package answered it.
    pub fn batch(&self) -> (res: &Batch)
        ensures
            *res == self.batch_view(),
    {
        &self.batch
    }

    /// The batch ended on every rank of its group, as an input of the scheduler.
    pub fn finished(self) -> (res: Input)
        ensures
            match res {
                Input::Finished(finished) => finished.step_view() == self.step_view()
                    && finished.group_view() == self.batch_view().group,
                _ => false,
            },
    {
        Input::Finished(Finished {
            step: self.step,
            group: self.batch.group,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Request {
    /// The positions the model stated for the request's next step: 0 from the launch of a step
    /// until the model states the step after it.
    pending: u32,
    /// The group computing this request's steps in flight, while `in_flight > 0`.
    group: Option<GroupId>,
    /// Number of in-flight batches on `group` that include this request (`<= call_window`).
    in_flight: u32,
    /// Steps in a row in which the request was ready and the schedule gave it no token.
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
        forall|bi: int, other: RequestId| 0 <= bi < final(q)@.len() ==>
            (spec_vec_contains(final(q)@[bi]@, other)
                <==> (other != drop_id && spec_vec_contains(old(q)@[bi]@, other))),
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
        assert forall|bi: int, other: RequestId| 0 <= bi < q@.len() implies
            (spec_vec_contains(q@[bi]@, other)
                <==> (other != drop_id && spec_vec_contains(old(q)@[bi]@, other)))
        by {
            if other == drop_id {
                assert(!spec_vec_contains(q@[bi]@, drop_id));
            }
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

/// Saturating increment of a `u64` counter (the refusal count).
pub open spec fn spec_sat_inc_u64(v: u64) -> u64 {
    if v < u64::MAX {
        (v + 1) as u64
    } else {
        u64::MAX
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

/// The requests a batch's work names, in the order it names them.
pub open spec fn spec_work_ids(work: Seq<Work>) -> Seq<RequestId> {
    work.map_values(|w: Work| w.request)
}

/// Sequence of `Output::Launch` the answer of question `step` gives: one per non-empty batch.
pub(crate) open spec fn spec_launch_outputs(step: u64, batches: Seq<Batch>) -> Seq<Output>
    decreases batches.len(),
{
    if batches.len() == 0 {
        Seq::empty()
    } else {
        let prefix = spec_launch_outputs(step, batches.drop_last());
        let last = batches.last();
        if last.work@.len() == 0 {
            prefix
        } else {
            prefix.push(Output::Launch(Launch { step, batch: last }))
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
#[derive(Debug, PartialEq, Eq)]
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
    /// Per group, the step of each in-flight batch, oldest first (`len == running[g]`, strictly
    /// ascending): the step a [`Finished`] must name to end the group's oldest batch.
    group_steps: Vec<Vec<u64>>,
    /// The step the next question names.
    step: u64,
    /// Inputs that answered or reported nothing the scheduler asked for. Each changed nothing.
    refused: u64,
    /// The time of the last [`Input::Tick`].
    now: u64,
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

    /// FIFO queues of the steps of the in-flight batches per group.
    pub closed spec fn spec_group_steps(&self) -> Seq<Vec<u64>> {
        self.group_steps@
    }

    /// Configured budget.
    pub closed spec fn spec_budget(&self) -> Budget {
        self.budget
    }

    /// Configured stall bound.
    pub closed spec fn spec_stall(&self) -> u32 {
        self.stall
    }

    /// The step the next question names.
    pub closed spec fn spec_question(&self) -> u64 {
        self.step
    }

    /// The step whose question is open, if one is.

    /// Inputs refused because they answered or reported nothing asked for.
    pub closed spec fn spec_refused(&self) -> u64 {
        self.refused
    }

    /// The time of the last tick.
    pub closed spec fn spec_now(&self) -> u64 {
        self.now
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

    /// Whether `request` is ready for a step: it runs, the model stated positions for its next
    /// step, it has fewer than `call_window` steps in flight, and a group where its next step may
    /// run has room (the group of its steps in flight, else any group).
    pub open spec fn spec_ready(&self, request: RequestId) -> bool {
        &&& self.spec_requests_map().dom().contains(request)
        &&& self.spec_requests_map()[request].0 > 0
        &&& self.spec_requests_map()[request].2 < self.spec_budget().call_window
        &&& match self.spec_requests_map()[request].1 {
            None => self.spec_any_group_free(),
            Some(g) => self.spec_group_free(g),
        }
    }

    /// Whether some request is ready for a step: a question is worth asking.
    pub open spec fn spec_any_ready(&self) -> bool {
        exists|r: RequestId| self.spec_ready(r)
    }

    /// The form of every answer made of picks of the step's decision ([`Scheduler::candidates`]),
    /// which the scheduler therefore never checks (`Scheduler.tla`'s `Formed`):
    /// - every batch names a group with room for a batch (`running[g] < queue_depth`), each group
    ///   once: the decision lends only such groups, and a group's pick is not `Copy`;
    /// - every work item names an active request with a step to spare in its window
    ///   (`in_flight < call_window`): the decision lends only ready requests;
    /// - every work item computes at least one token: its count is a `NonZeroU32`;
    /// - every request appears at most once across all batches: a request's pick is not `Copy`.
    pub open spec fn spec_batches_formed(&self, batches: Seq<Batch>) -> bool {
        &&& forall|bi: int| 0 <= bi < batches.len() ==>
            self.spec_group_free(batches[bi].group)
        &&& forall|bi: int, bj: int|
            0 <= bi < batches.len() && 0 <= bj < batches.len() && bi != bj ==>
                batches[bi].group != batches[bj].group
        &&& forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==> {
                let w = #[trigger] batches[bi].work@[wi];
                &&& self.spec_requests_map().dom().contains(w.request)
                &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
                &&& w.tokens >= 1
            }
        &&& forall|bi: int, wi: int, bj: int, wj: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len()
            && 0 <= bj < batches.len() && 0 <= wj < batches[bj].work@.len()
            && (bi != bj || wi != wj) ==>
                batches[bi].work@[wi].request != batches[bj].work@[wj].request
    }

    /// Exact validity predicate matching `Scheduler::check` and `Scheduler.tla`'s `Check`: the
    /// answer's form ([`Self::spec_batches_formed`]), and
    /// - every request with steps in flight computes on the group computing them (`Pinned`),
    /// - every work item computes no more than the request's `pending` tokens (`BeyondPending`),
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
                &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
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

    /// The steps of every group's in-flight batches lie below `bound`.
    closed spec fn steps_below(&self, bound: u64) -> bool {
        forall|g: int, i: int| 0 <= g < self.group_steps@.len() && 0 <= i < self.group_steps@[g]@.len()
            ==> #[trigger] self.group_steps@[g]@[i] < bound
    }

    /// Inductive invariant of [`Scheduler`]:
    /// - sorted unique request table,
    /// - valid FIFO output queue,
    /// - per-group in-flight counts stay within `budget.queue_depth` and match `group_batches` and
    ///   `group_steps`, whose steps ascend and lie below the next question's step (below the open
    ///   question's step while one is open, which is the step asked last),
    /// - every queued batch member is an active request,
    /// - C3 isolation: every request's `in_flight` equals its exact count of queued batches in its
    ///   single assigned group (`<= running[g] <= queue_depth`, `<= call_window`), and `0` in
    ///   every other group.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.running@.len() <= u32::MAX as int
        &&& self.group_batches@.len() == self.running@.len()
        &&& self.group_steps@.len() == self.running@.len()
        &&& forall|g: int| 0 <= g < self.running@.len() ==> {
            &&& self.running@[g] <= self.budget.queue_depth
            &&& self.group_batches@[g]@.len() == self.running@[g] as nat
            &&& self.group_steps@[g]@.len() == self.running@[g] as nat
        }
        &&& forall|g: int, i: int, j: int|
            0 <= g < self.group_steps@.len() && 0 <= i < j < self.group_steps@[g]@.len() ==>
                self.group_steps@[g]@[i] < self.group_steps@[g]@[j]
        &&& self.steps_below(self.step)
        &&& reqs_sorted(self.requests@)
        &&& forall|g: int, bi: int, wi: int|
            0 <= g < self.group_batches@.len()
            && 0 <= bi < self.group_batches@[g]@.len()
            && 0 <= wi < self.group_batches@[g]@[bi]@.len() ==>
                self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
        &&& forall|i: int| 0 <= i < self.requests@.len() ==> {
            let id = (#[trigger] self.requests@[i]).0;
            let r = self.requests@[i].1;
            &&& r.in_flight <= self.budget.call_window
            &&& match r.group {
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

    /// Initial state predicate (`Init` of `Scheduler.tla`).
    pub open spec fn spec_init(s: Scheduler, groups: u32, budget: Budget, stall: u32) -> bool {
        &&& s.spec_budget() == budget
        &&& s.spec_stall() == stall
        &&& s.spec_requests_map() == Map::<RequestId, (u32, Option<GroupId>, u32, u32)>::empty()
        &&& s.spec_running().len() == groups as int
        &&& forall|g: int| 0 <= g < groups as int ==> s.spec_running()[g] == 0
        &&& s.spec_question() == 0
        &&& s.spec_refused() == 0
        &&& s.spec_now() == 0
        &&& s.spec_outputs() == Seq::<Output>::empty()
    }

    /// The budget and the stall bound, which no input changes.
    pub open spec fn spec_same_config(pre: Scheduler, post: Scheduler) -> bool {
        &&& post.spec_budget() == pre.spec_budget()
        &&& post.spec_stall() == pre.spec_stall()
    }

    /// Every group's batches in flight are as they were.
    pub open spec fn spec_same_groups(pre: Scheduler, post: Scheduler) -> bool {
        &&& post.spec_running() == pre.spec_running()
        &&& post.spec_group_batches() == pre.spec_group_batches()
        &&& post.spec_group_steps() == pre.spec_group_steps()
    }

    /// TLA+ actions `PickStale` and `FinishStale`: an input that answers a question no one put or
    /// reports a batch that is not the oldest in flight on its group changes nothing but the
    /// count of refusals.
    pub open spec fn spec_refused_input(pre: Scheduler, post: Scheduler) -> bool {
        &&& Self::spec_same_config(pre, post)
        &&& Self::spec_same_groups(pre, post)
        &&& post.spec_requests_map() == pre.spec_requests_map()
        &&& post.spec_question() == pre.spec_question()
        &&& post.spec_now() == pre.spec_now()
        &&& post.spec_outputs() == pre.spec_outputs()
        &&& post.spec_refused() == spec_sat_inc_u64(pre.spec_refused())
    }

    /// TLA+ action: `Demand(request, pending)`.
    pub(crate) open spec fn spec_demand(
        pre: Scheduler,
        post: Scheduler,
        request: RequestId,
        pending: u32,
    ) -> bool {
        &&& Self::spec_same_config(pre, post)
        &&& Self::spec_same_groups(pre, post)
        &&& post.spec_refused() == pre.spec_refused()
        &&& post.spec_now() == pre.spec_now()
        &&& post.spec_requests_map() == if pre.spec_requests_map().dom().contains(request) {
            let old_r = pre.spec_requests_map()[request];
            pre.spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3))
        } else {
            pre.spec_requests_map().insert(request, (pending, None, 0u32, 0u32))
        }
        &&& post.spec_question() == pre.spec_question()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// TLA+ action: `Dropped(request)`. The request leaves the table and every batch in flight.
    pub(crate) open spec fn spec_dropped(pre: Scheduler, post: Scheduler, request: RequestId) -> bool {
        &&& Self::spec_same_config(pre, post)
        &&& post.spec_running() == pre.spec_running()
        &&& post.spec_group_steps() == pre.spec_group_steps()
        &&& post.spec_group_batches().len() == pre.spec_group_batches().len()
        &&& forall|g: int| 0 <= g < pre.spec_group_batches().len() ==>
            #[trigger] post.spec_group_batches()[g]@.len() == pre.spec_group_batches()[g]@.len()
        &&& forall|g: int, bi: int, r: RequestId|
            0 <= g < pre.spec_group_batches().len() && 0 <= bi < pre.spec_group_batches()[g]@.len() ==>
                (spec_vec_contains(post.spec_group_batches()[g]@[bi]@, r)
                    <==> (r != request && spec_vec_contains(pre.spec_group_batches()[g]@[bi]@, r)))
        &&& post.spec_requests_map() == pre.spec_requests_map().remove(request)
        &&& post.spec_refused() == pre.spec_refused()
        &&& post.spec_now() == pre.spec_now()
        &&& post.spec_question() == pre.spec_question()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// TLA+ action: `PickRefused`, an illegal answer to the open question: refused whole, the
    /// question closed, a single `Output::Fault` appended.
    pub open spec fn spec_picked_refused(
        pre: Scheduler,
        post: Scheduler,
        batches: Seq<Batch>,
    ) -> bool {
        &&& !pre.spec_batches_valid(batches)
        &&& Self::spec_same_config(pre, post)
        &&& Self::spec_same_groups(pre, post)
        &&& post.spec_requests_map() == pre.spec_requests_map()
        &&& post.spec_question() == pre.spec_question()
        &&& post.spec_refused() == pre.spec_refused()
        &&& post.spec_now() == pre.spec_now()
        &&& exists|fault: Fault| post.spec_outputs() == pre.spec_outputs().push(Output::Fault(fault))
    }

    /// Watchdog post-idle count for request `r` during an accepted answer (`JudgeStall`).
    pub open spec fn spec_next_idle(pre: Scheduler, batches: Seq<Batch>, r: RequestId) -> u32 {
        if pre.spec_ready(r) {
            if spec_batches_mention(batches, r) {
                0u32
            } else {
                spec_sat_inc_u32(pre.spec_requests_map()[r].3)
            }
        } else {
            pre.spec_requests_map()[r].3
        }
    }

    /// Whether a ready request passed over by an accepted answer exceeded the stall bound.
    pub open spec fn spec_step_stalled(pre: Scheduler, batches: Seq<Batch>) -> bool {
        exists|r: RequestId|
            pre.spec_ready(r)
            && !spec_batches_mention(batches, r)
            && Self::spec_next_idle(pre, batches, r) > pre.spec_stall()
    }

    /// TLA+ action: `Answer`, a legal answer to the open question `step` (`JudgeStall` and the
    /// launch): every request it names consumes its stated step and gains a step in flight on the
    /// batch's group, every non-empty batch joins its group's queue, and the question closes.
    pub(crate) open spec fn spec_picked_accepted(
        pre: Scheduler,
        post: Scheduler,
        step: u64,
        batches: Seq<Batch>,
    ) -> bool {
        &&& pre.spec_batches_valid(batches)
        &&& Self::spec_same_config(pre, post)
        &&& step == pre.spec_question()
        &&& step < u64::MAX
        &&& post.spec_question() == (step + 1) as u64
        &&& post.spec_refused() == pre.spec_refused()
        &&& post.spec_now() == pre.spec_now()
        &&& post.spec_running().len() == pre.spec_running().len()
        &&& forall|g: int| 0 <= g < pre.spec_running().len() ==>
            post.spec_running()[g] == (
                if spec_batches_launch_group(batches, g as GroupId) {
                    (pre.spec_running()[g] + 1) as u32
                } else {
                    pre.spec_running()[g]
                }
            )
        &&& post.spec_group_batches().len() == pre.spec_group_batches().len()
        &&& post.spec_group_steps().len() == pre.spec_group_steps().len()
        &&& forall|g: int| 0 <= g < pre.spec_running().len() && !spec_batches_launch_group(batches, g as GroupId) ==> {
            &&& post.spec_group_batches()[g] == pre.spec_group_batches()[g]
            &&& post.spec_group_steps()[g] == pre.spec_group_steps()[g]
        }
        &&& forall|bi: int| 0 <= bi < batches.len() && batches[bi].work@.len() > 0 ==> {
            let g = batches[bi].group as int;
            &&& post.spec_group_batches()[g]@.len() == pre.spec_group_batches()[g]@.len() + 1
            &&& post.spec_group_batches()[g]@.drop_last() == pre.spec_group_batches()[g]@
            &&& post.spec_group_batches()[g]@.last()@ == spec_work_ids(batches[bi].work@)
            &&& post.spec_group_steps()[g]@ == pre.spec_group_steps()[g]@.push(step)
        }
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
                    && new_r.0 == 0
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
                    + spec_launch_outputs(step, batches)
        } else {
            post.spec_outputs() == pre.spec_outputs() + spec_launch_outputs(step, batches)
        }
    }

    /// TLA+ actions on a decision answered with `batches` ([`Scheduler::decide`]): `PickRefused`
    /// or `Answer`, under the decision's step, the next free step number; `DecideSpent` when no
    /// step number is left (`2^64` decisions are never made).
    pub(crate) open spec fn spec_decided(pre: Scheduler, post: Scheduler, batches: Seq<Batch>) -> bool {
        if pre.spec_question() == u64::MAX {
            Self::spec_refused_input(pre, post)
        } else if !pre.spec_batches_valid(batches) {
            Self::spec_picked_refused(pre, post, batches)
        } else {
            Self::spec_picked_accepted(pre, post, pre.spec_question(), batches)
        }
    }

    /// Whether `Finished(step, group)` reports the oldest batch in flight on `group`.
    pub open spec fn spec_finishes_oldest(&self, step: u64, group: GroupId) -> bool {
        &&& (group as int) < self.spec_group_steps().len()
        &&& self.spec_group_steps()[group as int]@.len() > 0
        &&& self.spec_group_steps()[group as int]@[0] == step
    }

    /// TLA+ actions on `Finished(step, group)`: `FinishStale` unless it reports the oldest batch
    /// in flight on `group`, else `Finish`: the batch leaves its group's queue and every request
    /// it names that is still running has one step fewer in flight.
    pub(crate) open spec fn spec_finished(pre: Scheduler, post: Scheduler, step: u64, group: GroupId) -> bool {
        if !pre.spec_finishes_oldest(step, group) {
            Self::spec_refused_input(pre, post)
        } else {
            let g = group as int;
            let done_batch = pre.spec_group_batches()[g]@[0]@;
            &&& Self::spec_same_config(pre, post)
            &&& post.spec_running() == pre.spec_running().update(g, (pre.spec_running()[g] - 1) as u32)
            &&& post.spec_group_batches().len() == pre.spec_group_batches().len()
            &&& post.spec_group_steps().len() == pre.spec_group_steps().len()
            &&& forall|g2: int| 0 <= g2 < pre.spec_group_batches().len() && g2 != g ==> {
                &&& post.spec_group_batches()[g2] == pre.spec_group_batches()[g2]
                &&& post.spec_group_steps()[g2] == pre.spec_group_steps()[g2]
            }
            &&& post.spec_group_batches()[g]@ == pre.spec_group_batches()[g]@.subrange(1, pre.spec_group_batches()[g]@.len() as int)
            &&& post.spec_group_steps()[g]@ == pre.spec_group_steps()[g]@.subrange(1, pre.spec_group_steps()[g]@.len() as int)
            &&& post.spec_requests_map().dom() == pre.spec_requests_map().dom()
            &&& forall|r: RequestId| pre.spec_requests_map().dom().contains(r) ==> {
                let old_r = pre.spec_requests_map()[r];
                let new_r = post.spec_requests_map()[r];
                if old_r.1 == Some(group) && spec_vec_contains(done_batch, r) {
                    if old_r.2 == 1 {
                        new_r == (old_r.0, None::<GroupId>, 0u32, old_r.3)
                    } else {
                        new_r == (old_r.0, Some(group), (old_r.2 - 1) as u32, old_r.3)
                    }
                } else {
                    new_r == old_r
                }
            }
            &&& post.spec_refused() == pre.spec_refused()
            &&& post.spec_now() == pre.spec_now()
            &&& post.spec_question() == pre.spec_question()
            &&& post.spec_outputs() == pre.spec_outputs()
        }
    }

    /// TLA+ action: `Tick(now)`.
    pub(crate) open spec fn spec_tick(pre: Scheduler, post: Scheduler, now: u64) -> bool {
        &&& Self::spec_same_config(pre, post)
        &&& Self::spec_same_groups(pre, post)
        &&& post.spec_requests_map() == pre.spec_requests_map()
        &&& post.spec_refused() == pre.spec_refused()
        &&& post.spec_now() == now
        &&& post.spec_question() == pre.spec_question()
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// Next-state relation of [`Scheduler`] (`Scheduler.tla` `Next`, one action per input).
    pub(crate) open spec fn spec_sched_next(pre: Scheduler, post: Scheduler, input: Input) -> bool {
        match input {
            Input::Demand { request, pending } => Self::spec_demand(pre, post, request, pending),
            Input::Dropped { request } => Self::spec_dropped(pre, post, request),
            Input::Finished(finished) => Self::spec_finished(pre, post, finished.step, finished.group),
            Input::Tick { now } => Self::spec_tick(pre, post, now),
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
        let mut group_steps: Vec<Vec<u64>> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == groups as usize,
                running@.len() == i,
                group_batches@.len() == i,
                group_steps@.len() == i,
                forall|g: int| 0 <= g < i ==> {
                    &&& running@[g] == 0
                    &&& group_batches@[g]@.len() == 0
                    &&& group_steps@[g]@.len() == 0
                },
            decreases n - i,
        {
            running.push(0);
            group_batches.push(Vec::new());
            group_steps.push(Vec::new());
            i += 1;
        }
        let res = Self {
            budget,
            stall,
            requests: Vec::new(),
            running,
            group_batches,
            group_steps,
            step: 0,
            refused: 0,
            now: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            assert(res.spec_requests_map() =~= Map::empty());
            assert forall|g: int| 0 <= g < res.running@.len() implies {
                &&& res.running@[g] <= res.budget.queue_depth
                &&& res.group_batches@[g]@.len() == res.running@[g] as nat
                &&& res.group_steps@[g]@.len() == res.running@[g] as nat
            } by {
                assert(res.running@[g] == 0);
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
            assert(res.steps_below(0)) by {
                assert forall|g: int, k: int| 0 <= g < res.group_steps@.len() && 0 <= k < res.group_steps@[g]@.len()
                    implies #[trigger] res.group_steps@[g]@[k] < 0u64
                by {
                    assert(res.running@[g] == 0);
                    assert(res.group_steps@[g]@.len() == 0);
                };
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

    /// How many inputs answered a question the scheduler did not put, or reported the end of a
    /// batch that was not the oldest in flight on its group. Each changed nothing.
    pub fn refusals(&self) -> (res: u64)
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    /// The time of the last tick.
    pub fn now(&self) -> (res: u64)
        ensures
            res == self.spec_now(),
    {
        self.now
    }

    /// The outputs queued and not yet taken.
    pub(crate) fn queued(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res as nat == self.spec_outputs().len(),
    {
        self.outputs.len()
    }

    /// The step the next question names: `u64::MAX` once every step number is spent.
    pub(crate) fn question(&self) -> (res: u64)
        ensures
            res == self.spec_question(),
    {
        self.step
    }

    /// Whether the end of the batch launched at `step` on `group` is the end of the oldest batch
    /// in flight there, the only end [`Input::Finished`] takes.
    pub(crate) fn finishes_oldest(&self, step: u64, group: GroupId) -> (res: bool)
        ensures
            res == self.spec_finishes_oldest(step, group),
    {
        let g = group as usize;
        g < self.group_steps.len() && self.group_steps[g].len() > 0 && self.group_steps[g][0] == step
    }

    /// The step of the oldest batch in flight on `group`, the one [`Input::Finished`] takes next;
    /// `None` when nothing runs there.
    pub(crate) fn oldest_step(&self, group: GroupId) -> (res: Option<u64>)
        ensures
            match res {
                Some(step) => self.spec_finishes_oldest(step, group),
                None => !((group as int) < self.spec_group_steps().len()
                    && self.spec_group_steps()[group as int]@.len() > 0),
            },
    {
        let g = group as usize;
        if g < self.group_steps.len() && self.group_steps[g].len() > 0 {
            Some(self.group_steps[g][0])
        } else {
            None
        }
    }

    /// The requests of the oldest batch in flight on `group` that still run (`Input::Dropped`
    /// takes a request out of every batch in flight); empty when nothing runs there.
    pub(crate) fn oldest_batch(&self, group: GroupId) -> (res: Vec<RequestId>)
        requires
            self.inv(),
        ensures
            (group as int) < self.spec_group_steps().len()
                && self.spec_group_steps()[group as int]@.len() > 0
                ==> (group as int) < self.spec_group_batches().len()
                    && self.spec_group_batches()[group as int]@.len() > 0,
            (group as int) < self.spec_group_batches().len()
                && self.spec_group_batches()[group as int]@.len() > 0
                ==> res@ == self.spec_group_batches()[group as int]@[0]@,
    {
        proof {
            // A group's batches and their steps are counted alike (`running`).
            if (group as int) < self.group_steps@.len() {
                assert(self.group_batches@[group as int]@.len() == self.running@[group as int] as nat);
                assert(self.group_steps@[group as int]@.len() == self.running@[group as int] as nat);
            }
        }
        let g = group as usize;
        if g < self.group_batches.len() && self.group_batches[g].len() > 0 {
            let batch = &self.group_batches[g][0];
            let mut out: Vec<RequestId> = Vec::with_capacity(batch.len());
            let mut i: usize = 0;
            while i < batch.len()
                invariant
                    i <= batch@.len(),
                    out@ == batch@.subrange(0, i as int),
                decreases batch@.len() - i,
            {
                out.push(batch[i]);
                i += 1;
                proof {
                    assert(out@ =~= batch@.subrange(0, i as int));
                }
            }
            proof {
                assert(out@ =~= batch@);
            }
            out
        } else {
            Vec::new()
        }
    }

    /// The group the steps in flight of `request` run on, if the scheduler holds it; a request
    /// with steps in flight on a group has at least one.
    pub(crate) fn scheduled_group(&self, request: RequestId) -> (res: Option<Option<GroupId>>)
        requires
            self.inv(),
        ensures
            match res {
                Some(g) => {
                    &&& self.spec_requests_map().dom().contains(request)
                    &&& self.spec_requests_map()[request].1 == g
                    &&& g is Some ==> self.spec_requests_map()[request].2 >= 1
                },
                None => !self.spec_requests_map().dom().contains(request),
            },
    {
        match self.search_request(request) {
            Ok(idx) => {
                proof {
                    // The invariant at the request's row: a group of steps in flight has one.
                    assert(self.requests@[idx as int].0 == request);
                }
                Some(self.requests[idx].1.group)
            },
            Err(_) => None,
        }
    }

    /// Whether `batches` has the form an answer of the step's decision has
    /// ([`Self::spec_batches_formed`]): what the decision's brand gives a schedule's answer, checked
    /// for an answer held across inputs, whose candidates may since have changed.
    pub(crate) fn formed(&self, batches: &Vec<Batch>) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> self.spec_batches_formed(batches@),
    {
        let n = batches.len();
        let mut bi: usize = 0;
        while bi < n
            invariant
                self.inv(),
                bi <= n,
                n == batches@.len(),
                forall|i: int| 0 <= i < bi ==> self.spec_group_free(#[trigger] batches@[i].group),
                forall|i: int, j: int| 0 <= i < bi && 0 <= j < n && i != j ==>
                    #[trigger] batches@[i].group != #[trigger] batches@[j].group,
                forall|i: int, wi: int| 0 <= i < bi && 0 <= wi < batches@[i].work@.len() ==> {
                    let w = #[trigger] batches@[i].work@[wi];
                    &&& self.spec_requests_map().dom().contains(w.request)
                    &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
                    &&& w.tokens >= 1
                },
                forall|i: int, wi: int, j: int, wj: int|
                    0 <= i < bi && 0 <= wi < batches@[i].work@.len()
                    && 0 <= j < n && 0 <= wj < batches@[j].work@.len() && (i != j || wi != wj) ==>
                        #[trigger] batches@[i].work@[wi].request != #[trigger] batches@[j].work@[wj].request,
            decreases n - bi,
        {
            let group = batches[bi].group;
            if !self.is_group_free(group) {
                return false;
            }
            let mut bj: usize = 0;
            while bj < n
                invariant
                    bj <= n,
                    n == batches@.len(),
                    group == batches@[bi as int].group,
                    forall|j: int| 0 <= j < bj && j != bi ==> batches@[j].group != group,
                decreases n - bj,
            {
                if bj != bi && batches[bj].group == group {
                    return false;
                }
                bj += 1;
            }

            let work = &batches[bi].work;
            let m = work.len();
            let mut wi: usize = 0;
            while wi < m
                invariant
                    self.inv(),
                    wi <= m,
                    bi < n,
                    n == batches@.len(),
                    *work == batches@[bi as int].work,
                    m == work@.len(),
                    forall|k: int| 0 <= k < wi ==> {
                        let w = #[trigger] work@[k];
                        &&& self.spec_requests_map().dom().contains(w.request)
                        &&& self.spec_requests_map()[w.request].2 < self.spec_budget().call_window
                        &&& w.tokens >= 1
                    },
                    forall|k: int, j: int, wj: int|
                        0 <= k < wi && 0 <= j < n && 0 <= wj < batches@[j].work@.len()
                        && (bi as int != j || k != wj) ==>
                            #[trigger] work@[k].request != #[trigger] batches@[j].work@[wj].request,
                decreases m - wi,
            {
                let request = work[wi].request;
                if work[wi].tokens == 0 || self.pending(request).is_none()
                    || self.request_in_flight(request) >= self.budget.call_window
                {
                    return false;
                }

                // No other piece of work of the answer names the request.
                let mut bj: usize = 0;
                while bj < n
                    invariant
                        bj <= n,
                        bi < n,
                        wi < m,
                        n == batches@.len(),
                        *work == batches@[bi as int].work,
                        m == work@.len(),
                        request == work@[wi as int].request,
                        forall|j: int, wj: int| 0 <= j < bj && 0 <= wj < batches@[j].work@.len()
                            && (bi as int != j || wi as int != wj) ==>
                                #[trigger] batches@[j].work@[wj].request != request,
                    decreases n - bj,
                {
                    let other = &batches[bj].work;
                    let mut wj: usize = 0;
                    while wj < other.len()
                        invariant
                            bj < n,
                            wi < m,
                            n == batches@.len(),
                            *other == batches@[bj as int].work,
                            *work == batches@[bi as int].work,
                            m == work@.len(),
                            request == work@[wi as int].request,
                            forall|j: int, wj2: int| 0 <= j < bj && 0 <= wj2 < batches@[j].work@.len()
                                && (bi as int != j || wi as int != wj2) ==>
                                    #[trigger] batches@[j].work@[wj2].request != request,
                            forall|wj2: int| 0 <= wj2 < wj && (bi != bj || wi as int != wj2) ==>
                                #[trigger] other@[wj2].request != request,
                        decreases other@.len() - wj,
                    {
                        if (bj != bi || wj != wi) && other[wj].request == request {
                            return false;
                        }
                        wj += 1;
                    }
                    bj += 1;
                }
                wi += 1;
            }
            bi += 1;
        }
        true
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

    /// Whether a step of a request whose steps in flight run on `group` (`None`: no step in
    /// flight) has a group with room.
    fn has_room(&self, group: Option<GroupId>) -> (res: bool)
        ensures
            res <==> match group {
                None => self.spec_any_group_free(),
                Some(g) => self.spec_group_free(g),
            },
    {
        match group {
            None => self.has_free_group(),
            Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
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
                r.pending > 0 && r.in_flight < self.budget.call_window && self.has_room(r.group)
            }
            Err(_) => false,
        }
    }

    // NAME-PENDING: `Scheduler::candidates`.
    /// The candidates of the step's decision, each ascending: the ready requests (stated positions
    /// waiting, a step to spare in their window, room on the group their next step may run on)
    /// and the groups with room for a batch. Which of them compute, and how much, is the
    /// schedule's answer ([`Scheduler::decide`]).
    pub fn candidates(&self) -> (res: (Vec<RequestId>, Vec<GroupId>))
        requires
            self.inv(),
        ensures
            forall|i: int| 0 <= i < res.0@.len() ==> self.spec_ready(#[trigger] res.0@[i]),
            forall|i: int, j: int| 0 <= i < j < res.0@.len() ==> res.0@[i] < res.0@[j],
            forall|i: int| 0 <= i < res.1@.len() ==> self.spec_group_free(#[trigger] res.1@[i]),
            forall|i: int, j: int| 0 <= i < j < res.1@.len() ==> res.1@[i] < res.1@[j],
    {
        let free = self.has_free_group();
        let n = self.requests.len();
        let mut requests: Vec<RequestId> = Vec::new();
        let mut i: usize = 0;
        while i < n
            invariant
                self.inv(),
                i <= n,
                n == self.requests@.len(),
                free <==> self.spec_any_group_free(),
                forall|k: int| 0 <= k < requests@.len() ==> self.spec_ready(#[trigger] requests@[k]),
                forall|k: int, l: int| 0 <= k < l < requests@.len() ==> requests@[k] < requests@[l],
                forall|k: int| 0 <= k < requests@.len() ==>
                    exists|m: int| 0 <= m < i && self.requests@[m].0 == #[trigger] requests@[k],
            decreases n - i,
        {
            proof {
                lemma_reqs_map_at(self.requests@, i as int);
            }
            let id = self.requests[i].0;
            let r = &self.requests[i].1;
            let room = match r.group {
                None => free,
                Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
            };
            if r.pending > 0 && r.in_flight < self.budget.call_window && room {
                proof {
                    assert(self.spec_ready(id));
                    assert forall|k: int| 0 <= k < requests@.len() implies requests@[k] < id by {
                        let m = choose|m: int| 0 <= m < i && self.requests@[m].0 == requests@[k];
                        assert(self.requests@[m].0 < self.requests@[i as int].0);
                    };
                }
                requests.push(id);
                proof {
                    assert forall|k: int| 0 <= k < requests@.len() implies
                        exists|m: int| 0 <= m < i + 1 && self.requests@[m].0 == #[trigger] requests@[k]
                    by {
                        if k == requests@.len() - 1 {
                            assert(self.requests@[i as int].0 == requests@[k]);
                        } else {
                            let m = choose|m: int| 0 <= m < i && self.requests@[m].0 == requests@[k];
                            assert(self.requests@[m].0 == requests@[k]);
                        }
                    };
                }
            }
            i += 1;
        }

        let mut groups: Vec<GroupId> = Vec::new();
        let mut g: usize = 0;
        while g < self.running.len()
            invariant
                self.inv(),
                g <= self.running@.len(),
                self.running@.len() <= u32::MAX as int,
                forall|k: int| 0 <= k < groups@.len() ==> self.spec_group_free(#[trigger] groups@[k]),
                forall|k: int, l: int| 0 <= k < l < groups@.len() ==> groups@[k] < groups@[l],
                forall|k: int| 0 <= k < groups@.len() ==> (#[trigger] groups@[k] as int) < g,
            decreases self.running@.len() - g,
        {
            if self.running[g] < self.budget.queue_depth {
                groups.push(g as GroupId);
            }
            g += 1;
        }

        (requests, groups)
    }

    /// Counts an accepted answer against every request that was ready: one the answer gave tokens
    /// starts over, one it passed over is one step closer to the bound.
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
            final(self).group_steps@ =~= old(self).group_steps@,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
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
            // No group has room, so no request is ready and the answer is judged against none.
            proof {
                assert forall|i: int| 0 <= i < self.requests@.len() implies
                    self.requests@[i].1.idle == Self::spec_next_idle(*old(self), batches, self.requests@[i].0)
                by {
                    lemma_reqs_map_at(old(self).requests@, i);
                    if old(self).spec_ready(self.requests@[i].0) {
                        lemma_ready_has_free_group(*old(self), self.requests@[i].0);
                    }
                };
                assert(!Self::spec_step_stalled(*old(self), batches)) by {
                    if Self::spec_step_stalled(*old(self), batches) {
                        let r = choose|r: RequestId|
                            old(self).spec_ready(r)
                            && !spec_batches_mention(batches, r)
                            && Self::spec_next_idle(*old(self), batches, r) > old(self).stall;
                        lemma_ready_has_free_group(*old(self), r);
                    }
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
                self.group_steps@ =~= old(self).group_steps@,
                self.step == old(self).step,
                self.refused == old(self).refused,
                self.now == old(self).now,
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
            let room = match group {
                None => true,
                Some(g) => (g as usize) < self.running.len() && self.running[g as usize] < self.budget.queue_depth,
            };
            proof {
                assert((pending > 0 && in_flight < self.budget.call_window && room) <==> old(self).spec_ready(id));
            }

            if pending > 0 && in_flight < self.budget.call_window && room {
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

    /// The index of `id` in the request table, which holds it.
    fn index_of(&self, id: RequestId, hint: usize) -> (idx: usize)
        requires
            reqs_sorted(self.requests@),
            self.spec_requests_map().dom().contains(id),
        ensures
            idx < self.requests@.len(),
            self.requests@[idx as int].0 == id,
            self.spec_req_map()[id] == self.requests@[idx as int].1,
    {
        match self.find_request_hint(id, hint) {
            Some(idx) => idx,
            None => {
                // `find_request_hint` finds every request the table holds.
                proof {
                    assert(false);
                }
                0
            }
        }
    }

    /// Holds a step's answer to the facts no type states: a request with steps in flight
    /// computes on the group computing them (`Pinned`), no request computes more tokens than it
    /// has waiting (`BeyondPending`), and the step stays within its budget (`BeyondBudget`). The
    /// answer's form is a decision's ([`Self::spec_batches_formed`]). On success, the set of
    /// requests the answer gives tokens. Zero heap allocations when `requests <= 256`.
    fn check_and_mark(&self, batches: &[Batch]) -> (res: Result<IndexSet, Fault>)
        requires
            self.inv(),
            self.spec_batches_formed(batches@),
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
                self.spec_batches_formed(batches@),
                bi <= batches@.len(),
                seen_requests.wf(),
                seen_requests.len_spec() == self.requests@.len(),
                forall|idx: int| 0 <= idx < self.requests@.len() ==>
                    ((#[trigger] seen_requests.has(idx)) <==> spec_batches_mention(batches@.subrange(0, bi as int), self.requests@[idx].0)),
                forall|pb: int, pw: int|
                    0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                        let w = #[trigger] batches@[pb].work@[pw];
                        &&& match self.spec_requests_map()[w.request].1 {
                            None => true,
                            Some(rg) => rg == batches@[pb].group,
                        }
                        &&& w.tokens <= self.spec_requests_map()[w.request].0
                    },
                req_count as int == spec_total_requests(batches@.subrange(0, bi as int)),
                !tokens_overflow ==> tokens as int == spec_total_tokens(batches@.subrange(0, bi as int)),
                tokens_overflow ==> spec_total_tokens(batches@.subrange(0, bi as int)) > u64::MAX as int,
            decreases batches@.len() - bi,
        {
            let batch = &batches[bi];
            let ghost prev_batches = batches@.subrange(0, bi as int);
            let ghost prev_tokens = spec_total_tokens(prev_batches);
            let ghost prev_reqs = spec_total_requests(prev_batches);

            let mut wi: usize = 0;
            while wi < batch.work.len()
                invariant
                    self.inv(),
                    self.spec_batches_formed(batches@),
                    bi < batches@.len(),
                    batch == &batches@[bi as int],
                    wi <= batch.work@.len(),
                    prev_batches =~= batches@.subrange(0, bi as int),
                    prev_tokens == spec_total_tokens(prev_batches),
                    prev_reqs == spec_total_requests(prev_batches),
                    seen_requests.wf(),
                    seen_requests.len_spec() == self.requests@.len(),
                    forall|idx: int| 0 <= idx < self.requests@.len() ==>
                        ((#[trigger] seen_requests.has(idx)) <==> (
                            spec_batches_mention(prev_batches, self.requests@[idx].0)
                            || exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == self.requests@[idx].0
                        )),
                    forall|pb: int, pw: int|
                        0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() ==> {
                            let w = #[trigger] batches@[pb].work@[pw];
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batches@[pb].group,
                            }
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    forall|pw: int|
                        0 <= pw < wi ==> {
                            let w = #[trigger] batch.work@[pw];
                            &&& match self.spec_requests_map()[w.request].1 {
                                None => true,
                                Some(rg) => rg == batch.group,
                            }
                            &&& w.tokens <= self.spec_requests_map()[w.request].0
                        },
                    req_count as int == prev_reqs + wi as int,
                    !tokens_overflow ==> tokens as int == prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)),
                    tokens_overflow ==> prev_tokens + spec_batch_tokens(batch.work@.subrange(0, wi as int)) > u64::MAX as int,
                decreases batch.work@.len() - wi,
            {
                let work = &batch.work[wi];
                proof {
                    // The decision lent the request: the table holds it.
                    assert(self.spec_requests_map().dom().contains(batches@[bi as int].work@[wi as int].request));
                }
                let idx = self.index_of(work.request, hint);
                hint = if idx < self.requests.len() { idx + 1 } else { 0 };

                let pinned = match self.requests[idx].1.group {
                    Some(rg) => rg != batch.group,
                    None => false,
                };
                if pinned {
                    proof {
                        assert(!self.spec_batches_valid(batches@));
                    }
                    return Err(Fault::Pinned {
                        request: work.request,
                        group: batch.group,
                    });
                }

                let req_pending = self.requests[idx].1.pending;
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

                // The answer names each request once, so this one is not marked yet.
                let ghost pre_seen_reqs = seen_requests;
                proof {
                    if pre_seen_reqs.has(idx as int) {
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
                        assert(false);
                    }
                }
                seen_requests.insert(idx);

                // Every work item maps injectively into `0..self.requests.len()`, so
                // `req_count < self.requests.len() <= usize::MAX` before incrementing.
                proof {
                    assert(!pre_seen_reqs.has(idx as int));
                    assert(!spec_batches_mention(prev_batches, work.request));
                    assert(!(exists|pw: int| 0 <= pw < wi && batch.work@[pw].request == work.request));
                    assert forall|pb: int, pw: int|
                        0 <= pb < bi && 0 <= pw < batches@[pb].work@.len() implies
                            self.spec_requests_map().dom().contains(batches@[pb].work@[pw].request)
                    by {
                        assert(batches@[pb].work@[pw] == batches@[pb].work@[pw]);
                    };
                    assert forall|pw: int| 0 <= pw <= wi implies
                        self.spec_requests_map().dom().contains(batches@[bi as int].work@[pw].request)
                    by {
                        assert(batches@[bi as int].work@[pw] == batches@[bi as int].work@[pw]);
                    };
                    assert forall|pb: int, pw1: int, pw2: int|
                        0 <= pb < bi && 0 <= pw1 < batches@[pb].work@.len()
                        && 0 <= pw2 <= wi implies
                            batches@[pb].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        assert(pb != bi as int);
                    };
                    assert forall|pw1: int, pw2: int|
                        0 <= pw1 <= wi && 0 <= pw2 <= wi && pw1 != pw2 implies
                            batches@[bi as int].work@[pw1].request != batches@[bi as int].work@[pw2].request
                    by {
                        assert(pw1 != pw2);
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

    /// Whether `batches`, an answer of the step's decision, is a step's work the scheduler can
    /// carry out. It borrows the scheduler shared, so a refused answer cannot have changed
    /// anything.
    ///
    /// # Errors
    ///
    /// The first fault found, in the order the answer lists its work.
    pub(crate) fn check(&self, batches: &[Batch]) -> (res: Result<(), Fault>)
        requires
            self.inv(),
            self.spec_batches_formed(batches@),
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
    /// Launches one non-empty batch of an accepted answer to the question of `step` on its group,
    /// which has room for it: the batch joins the group's queue under `step`, every request it
    /// names consumes the positions the model stated and gains a step in flight pinned to the
    /// group, and its `Launch` is queued. `hint` and the returned index only speed up the search
    /// of the request table.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
    fn launch_batch(&mut self, step: u64, batch: Batch, hint: usize) -> (next_hint: usize)
        requires
            old(self).inv(),
            step < old(self).step,
            batch.work@.len() > 0,
            (batch.group as int) < old(self).running@.len(),
            old(self).running@[batch.group as int] < old(self).budget.queue_depth,
            forall|k: int| 0 <= k < old(self).group_steps@[batch.group as int]@.len() ==>
                #[trigger] old(self).group_steps@[batch.group as int]@[k] < step,
            forall|wi: int| 0 <= wi < batch.work@.len() ==> {
                let id = (#[trigger] batch.work@[wi]).request;
                &&& old(self).spec_req_map().dom().contains(id)
                &&& old(self).spec_req_map()[id].in_flight < old(self).budget.call_window
                &&& match old(self).spec_req_map()[id].group {
                    None => true,
                    Some(rg) => rg == batch.group,
                }
            },
            forall|wi: int, wj: int|
                0 <= wi < batch.work@.len() && 0 <= wj < batch.work@.len() && wi != wj ==>
                    batch.work@[wi].request != batch.work@[wj].request,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            spec_batch_launched(*old(self), *final(self), step, batch),
    {
        let ghost pre = *old(self);
        let ghost work = batch.work@;
        let ghost group = batch.group;
        let ghost n_reqs = old(self).requests@.len();
        let g_idx = batch.group as usize;

        // The group gains the batch: one more in flight, its members' ids and its step queued.
        let next_g_running = self.running[g_idx] + 1;
        self.running.set(g_idx, next_g_running);
        let work_ids = extract_work_ids(&batch.work);
        proof {
            assert(work_ids@ =~= spec_work_ids(work));
        }
        let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
        g_q.push(work_ids);
        let _ = vec_replace(&mut self.group_batches, g_idx, g_q);
        let mut g_s = vec_replace(&mut self.group_steps, g_idx, Vec::new());
        g_s.push(step);
        let _ = vec_replace(&mut self.group_steps, g_idx, g_s);
        let ghost queued = *self;
        proof {
            assert(self.group_batches@[g_idx as int]@.drop_last() =~= old(self).group_batches@[g_idx as int]@);
            assert(self.group_steps@[g_idx as int]@ =~= old(self).group_steps@[g_idx as int]@.push(step));
        }

        // Each request the batch names consumes its statement and gains the step in flight;
        // `done` holds the requests updated so far.
        let mut hint = hint;
        let ghost mut done: Set<RequestId> = Set::empty();
        let mut wi: usize = 0;
        while wi < batch.work.len()
            invariant
                wi <= work.len(),
                work == batch.work@,
                group == batch.group,
                pre == *old(self),
                pre.inv(),
                n_reqs == pre.requests@.len(),
                forall|k: int| 0 <= k < work.len() ==> {
                    let id = (#[trigger] work[k]).request;
                    &&& pre.spec_req_map().dom().contains(id)
                    &&& pre.spec_req_map()[id].in_flight < pre.budget.call_window
                },
                forall|k: int, l: int|
                    0 <= k < work.len() && 0 <= l < work.len() && k != l ==>
                        work[k].request != work[l].request,
                self.requests@.len() == n_reqs,
                reqs_sorted(self.requests@),
                self.budget == queued.budget,
                self.stall == queued.stall,
                self.running == queued.running,
                self.group_batches == queued.group_batches,
                self.group_steps == queued.group_steps,
                self.step == queued.step,
                self.refused == queued.refused,
                self.now == queued.now,
                self.outputs == queued.outputs,
                forall|x: RequestId| #[trigger] done.contains(x) <==>
                    exists|pw: int| 0 <= pw < wi && work[pw].request == x,
                forall|i: int| 0 <= i < n_reqs ==> {
                    let id = (#[trigger] pre.requests@[i]).0;
                    &&& self.requests@[i].0 == id
                    &&& self.requests@[i].1 == if done.contains(id) {
                        spec_launched_entry(pre.requests@[i].1, group)
                    } else {
                        pre.requests@[i].1
                    }
                },
            decreases work.len() - wi,
        {
            let id = batch.work[wi].request;
            let idx_opt = self.find_request_hint(id, hint);
            proof {
                // Work names each request once, so this one is not updated yet.
                assert(!done.contains(id)) by {
                    if done.contains(id) {
                        let pw = choose|pw: int| 0 <= pw < wi && work[pw].request == id;
                        assert(work[pw].request == work[wi as int].request);
                    }
                };
            }
            if let Some(idx) = idx_opt {
                proof {
                    assert(self.requests@[idx as int].0 == id);
                    assert(self.requests@[idx as int].1 == pre.requests@[idx as int].1);
                    lemma_reqs_map_at(pre.requests@, idx as int);
                    assert(work[wi as int].request == id);
                }
                let new_in_flight = self.requests[idx].1.in_flight + 1;
                let idle = self.requests[idx].1.idle;
                let ghost prev_reqs = self.requests@;
                self.requests.set(
                    idx,
                    (
                        id,
                        Request {
                            pending: 0,
                            group: Some(batch.group),
                            in_flight: new_in_flight,
                            idle,
                        },
                    ),
                );
                proof {
                    assert(self.requests@[idx as int].1 == spec_launched_entry(pre.requests@[idx as int].1, group));
                    assert forall|i: int, j: int| 0 <= i < j < self.requests@.len() implies
                        self.requests@[i].0 < self.requests@[j].0
                    by {
                        assert(self.requests@[i].0 == prev_reqs[i].0);
                        assert(self.requests@[j].0 == prev_reqs[j].0);
                    };
                    let ghost next_done = done.insert(id);
                    assert forall|i: int| 0 <= i < n_reqs implies {
                        let rid = (#[trigger] pre.requests@[i]).0;
                        &&& self.requests@[i].0 == rid
                        &&& self.requests@[i].1 == if next_done.contains(rid) {
                            spec_launched_entry(pre.requests@[i].1, group)
                        } else {
                            pre.requests@[i].1
                        }
                    } by {
                        if i != idx as int {
                            assert(self.requests@[i] == prev_reqs[i]);
                            assert(pre.requests@[i].0 != id) by {
                                if i < idx as int {
                                    assert(prev_reqs[i].0 < prev_reqs[idx as int].0);
                                } else {
                                    assert(prev_reqs[idx as int].0 < prev_reqs[i].0);
                                }
                            };
                        }
                    };
                    assert forall|x: RequestId| #[trigger] next_done.contains(x) <==>
                        exists|pw: int| 0 <= pw < wi + 1 && work[pw].request == x
                    by {
                        if x == id {
                            assert(work[wi as int].request == x);
                        } else if exists|pw: int| 0 <= pw < wi + 1 && work[pw].request == x {
                            let pw = choose|pw: int| 0 <= pw < wi + 1 && work[pw].request == x;
                            assert(pw != wi as int);
                            assert(done.contains(x));
                        }
                    };
                    done = next_done;
                }
                hint = if idx < self.requests.len() { idx + 1 } else { 0 };
            } else {
                proof {
                    assert(work[wi as int].request == id);
                    lemma_reqs_dom_index(pre.requests@, id);
                    let k = choose|k: int| 0 <= k < n_reqs && pre.requests@[k].0 == id;
                    assert(self.requests@[k].0 == id);
                    lemma_reqs_map_at(self.requests@, k);
                    assert(false);
                }
            }
            wi += 1;
        }

        proof {
            // Every request the batch names is updated, and only those.
            assert forall|i: int| 0 <= i < n_reqs implies {
                let id = (#[trigger] pre.requests@[i]).0;
                &&& self.requests@[i].0 == id
                &&& self.requests@[i].1 == if spec_work_mentions(work, id) {
                    spec_launched_entry(pre.requests@[i].1, group)
                } else {
                    pre.requests@[i].1
                }
            } by {
                let id = pre.requests@[i].0;
                if spec_work_mentions(work, id) {
                    let pw = choose|pw: int| 0 <= pw < work.len() && work[pw].request == id;
                    assert(done.contains(id));
                } else {
                    assert(!done.contains(id));
                }
            };
        }
        self.outputs.push_back(Output::Launch(Launch { step, batch }));
        proof {
            lemma_launch_batch_inv(pre, *self, step, group, work);
            reveal(spec_batch_launched);
        }
        hint
    }

    /// Launches every non-empty batch of a pre-validated answer to the question of `step`: each
    /// joins its group's queue under `step`, and each request it names consumes its stated step.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(300)]
    fn launch_valid(&mut self, step: u64, mut batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_valid(batches@),
            old(self).steps_below(step),
            step < old(self).step,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            final(self).group_steps@.len() == old(self).group_steps@.len(),
            forall|g: int| 0 <= g < old(self).running@.len() && !spec_batches_launch_group(batches@, g as GroupId) ==> {
                &&& final(self).group_batches@[g] == old(self).group_batches@[g]
                &&& final(self).group_steps@[g] == old(self).group_steps@[g]
            },
            forall|bi: int| 0 <= bi < batches@.len() && batches@[bi].work@.len() > 0 ==> {
                let g = batches@[bi].group as int;
                &&& final(self).group_batches@[g]@.len() == old(self).group_batches@[g]@.len() + 1
                &&& final(self).group_batches@[g]@.drop_last() == old(self).group_batches@[g]@
                &&& final(self).group_batches@[g]@.last()@ == spec_work_ids(batches@[bi].work@)
                &&& final(self).group_steps@[g]@ == old(self).group_steps@[g]@.push(step)
            },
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
                        && new_r.pending == 0
                        && new_r.group == Some(batches@[bi].group)
                        && new_r.in_flight == old_r.in_flight + 1
                } else {
                    new_r.pending == old_r.pending
                        && new_r.group == old_r.group
                        && new_r.in_flight == old_r.in_flight
                }
            },
            final(self).outputs.view() =~= old(self).outputs.view() + spec_launch_outputs(step, batches@),
    {
        let ghost orig = *old(self);
        let ghost orig_batches = batches@;
        let mut hint: usize = 0;

        let n_batches = batches.len();
        let mut bi: usize = 0;
        proof {
            lemma_answer_prefix_start(orig, orig_batches, step);
        }
        // The batches launch in the answer's order; `spec_answer_prefix` states what the first
        // `bi` of them have done.
        while bi < n_batches
            invariant
                bi <= n_batches,
                n_batches == orig_batches.len(),
                batches@.len() == n_batches,
                forall|k: int| bi <= k < n_batches ==> batches@[k] == orig_batches[k],
                orig == *old(self),
                self.inv(),
                self.budget == orig.budget,
                self.stall == orig.stall,
                self.step == orig.step,
                self.refused == orig.refused,
                self.now == orig.now,
                spec_answer_prefix(orig, *self, orig_batches, bi as int, step),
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
            proof {
                assert(batch == orig_batches[bi as int]);
            }
            if batch.work.is_empty() {
                proof {
                    lemma_answer_prefix_skip(orig, *self, orig_batches, bi as int, step);
                }
                bi += 1;
                continue;
            }

            let ghost before = *self;
            proof {
                lemma_answer_batch_fits(orig, before, orig_batches, bi as int, step);
            }
            hint = self.launch_batch(step, batch, hint);
            proof {
                lemma_answer_batch_launched(orig, before, *self, orig_batches, bi as int, step);
            }
            bi += 1;
        }
        proof {
            lemma_answer_prefix_done(orig, *self, orig_batches, step);
        }
    }

    /// Ends the oldest in-flight batch of `group`: pops its queue entry and its step, and gives
    /// every request it names one step fewer in flight, clearing the request's group once none is
    /// left. A request keeps its record: only [`Input::Dropped`] removes it.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(100)]
    fn finish_head(&mut self, group: GroupId)
        requires
            old(self).inv(),
            (group as int) < old(self).running@.len(),
            old(self).running@[group as int] > 0,
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).running@ == old(self).running@.update(group as int, (old(self).running@[group as int] - 1) as u32),
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            final(self).group_steps@.len() == old(self).group_steps@.len(),
            forall|g2: int| 0 <= g2 < old(self).group_batches@.len() && g2 != group as int ==> {
                &&& final(self).group_batches@[g2] == old(self).group_batches@[g2]
                &&& final(self).group_steps@[g2] == old(self).group_steps@[g2]
            },
            final(self).group_batches@[group as int]@
                == old(self).group_batches@[group as int]@.subrange(1, old(self).group_batches@[group as int]@.len() as int),
            final(self).group_steps@[group as int]@
                == old(self).group_steps@[group as int]@.subrange(1, old(self).group_steps@[group as int]@.len() as int),
            final(self).requests@.len() == old(self).requests@.len(),
            forall|i: int| 0 <= i < old(self).requests@.len() ==> {
                &&& (#[trigger] final(self).requests@[i]).0 == old(self).requests@[i].0
                &&& final(self).requests@[i].1
                    == spec_finish_entry(old(self).requests@[i], group, old(self).group_batches@[group as int]@[0]@)
            },
    {
        let g_idx = group as usize;
        let next_running = self.running[g_idx] - 1;
        self.running.set(g_idx, next_running);

        let mut g_q = vec_replace(&mut self.group_batches, g_idx, Vec::new());
        let done_batch = g_q.remove(0);
        let _ = vec_replace(&mut self.group_batches, g_idx, g_q);

        let mut g_s = vec_replace(&mut self.group_steps, g_idx, Vec::new());
        let _ = g_s.remove(0);
        let _ = vec_replace(&mut self.group_steps, g_idx, g_s);

        let ghost mid = *self;
        let n = self.requests.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == old(self).requests@.len(),
                self.requests@.len() == n,
                old(self).inv(),
                (group as int) < old(self).running@.len(),
                old(self).running@[group as int] > 0,
                done_batch == old(self).group_batches@[group as int]@[0],
                self.budget == mid.budget,
                self.stall == mid.stall,
                self.running == mid.running,
                self.group_batches == mid.group_batches,
                self.group_steps == mid.group_steps,
                self.step == mid.step,
                self.refused == mid.refused,
                self.now == mid.now,
                self.outputs == mid.outputs,
                mid.requests@ == old(self).requests@,
                forall|k: int| 0 <= k < n ==> (#[trigger] self.requests@[k]).0 == old(self).requests@[k].0,
                forall|k: int| 0 <= k < i ==>
                    (#[trigger] self.requests@[k]).1 == spec_finish_entry(old(self).requests@[k], group, done_batch@),
                forall|k: int| i <= k < n ==> (#[trigger] self.requests@[k]) == old(self).requests@[k],
            decreases n - i,
        {
            let id = self.requests[i].0;
            let pending = self.requests[i].1.pending;
            let rgroup = self.requests[i].1.group;
            let in_flight = self.requests[i].1.in_flight;
            let idle = self.requests[i].1.idle;
            let matches_group = match rgroup {
                Some(g) => g == group,
                None => false,
            };

            if matches_group && vec_contains_req(&done_batch, id) {
                let updated = if in_flight <= 1 {
                    Request { pending, group: None, in_flight: 0, idle }
                } else {
                    Request { pending, group: Some(group), in_flight: in_flight - 1, idle }
                };
                proof {
                    lemma_reqs_map_at(old(self).requests@, i as int);
                    assert(in_flight >= 1);
                }
                self.requests.set(i, (id, updated));
            }
            i += 1;
        }

        proof {
            let old_q = old(self).group_batches@[group as int]@;
            let new_q = self.group_batches@[group as int]@;
            assert(new_q =~= old_q.subrange(1, old_q.len() as int));
            assert(self.group_steps@[group as int]@
                =~= old(self).group_steps@[group as int]@.subrange(1, old(self).group_steps@[group as int]@.len() as int));
            assert forall|g2: int| 0 <= g2 < old(self).group_batches@.len() && g2 != group as int implies {
                &&& self.group_batches@[g2] == old(self).group_batches@[g2]
                &&& self.group_steps@[g2] == old(self).group_steps@[g2]
            } by {};

            // The table keeps its keys, so it stays sorted and names the same requests.
            assert(reqs_sorted(self.requests@)) by {
                assert forall|a: int, b: int| 0 <= a < b < self.requests@.len() implies
                    self.requests@[a].0 < self.requests@[b].0
                by {
                    assert(self.requests@[a].0 == old(self).requests@[a].0);
                    assert(self.requests@[b].0 == old(self).requests@[b].0);
                };
            };
            lemma_same_keys_same_dom(old(self).requests@, self.requests@);

            // Every member of a queue still in flight is a request of the table.
            assert forall|g: int, bi: int, wi: int|
                0 <= g < self.group_batches@.len()
                && 0 <= bi < self.group_batches@[g]@.len()
                && 0 <= wi < self.group_batches@[g]@[bi]@.len()
                implies self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
            by {
                if g == group as int {
                    assert(self.group_batches@[g]@[bi] == old(self).group_batches@[g]@[bi + 1]);
                    assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi + 1]@[wi]));
                } else {
                    assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[wi]));
                }
            };

            // Every request's steps in flight still match its count of queued batches.
            assert forall|i: int| 0 <= i < self.requests@.len() implies {
                let id = (#[trigger] self.requests@[i]).0;
                let r = self.requests@[i].1;
                &&& r.in_flight <= self.budget.call_window
                &&& match r.group {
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
                lemma_finish_entry_inv(
                    old(self).requests@[i],
                    old(self).running@,
                    self.running@,
                    old(self).group_batches@,
                    self.group_batches@,
                    group,
                    self.budget.call_window,
                );
            };

            // The group's steps still ascend and lie below the next question.
            assert forall|g: int, k: int| 0 <= g < self.group_steps@.len() && 0 <= k < self.group_steps@[g]@.len()
                implies #[trigger] self.group_steps@[g]@[k] < self.step
            by {
                if g == group as int {
                    assert(self.group_steps@[g]@[k] == old(self).group_steps@[g]@[k + 1]);
                }
            };
            assert forall|g: int, a: int, b: int|
                0 <= g < self.group_steps@.len() && 0 <= a < b < self.group_steps@[g]@.len() implies
                    self.group_steps@[g]@[a] < self.group_steps@[g]@[b]
            by {
                if g == group as int {
                    assert(self.group_steps@[g]@[a] == old(self).group_steps@[g]@[a + 1]);
                    assert(self.group_steps@[g]@[b] == old(self).group_steps@[g]@[b + 1]);
                }
            };
        }
    }
}

/// A request's record once the oldest batch of `group`, naming `done_batch`, ended.
spec fn spec_finish_entry(entry: (RequestId, Request), group: GroupId, done_batch: Seq<RequestId>) -> Request {
    let (id, r) = entry;
    if r.group == Some(group) && spec_vec_contains(done_batch, id) {
        if r.in_flight <= 1 {
            Request { pending: r.pending, group: None, in_flight: 0, idle: r.idle }
        } else {
            Request { pending: r.pending, group: Some(group), in_flight: (r.in_flight - 1) as u32, idle: r.idle }
        }
    } else {
        r
    }
}

/// Two tables with the same keys at every index name the same requests.
/// Whether a batch's work names request `id`.
pub open spec fn spec_work_mentions(work: Seq<Work>, id: RequestId) -> bool {
    exists|wi: int| 0 <= wi < work.len() && work[wi].request == id
}

/// A request's entry once a batch naming it launches on `group`: the launch consumes the
/// positions the model stated, and the request gains a step in flight pinned to the group.
spec fn spec_launched_entry(r: Request, group: GroupId) -> Request {
    Request { pending: 0, group: Some(group), in_flight: (r.in_flight + 1) as u32, idle: r.idle }
}

/// A batch's queue entry names exactly the requests its work names.
proof fn lemma_work_ids_contains(work: Seq<Work>, id: RequestId)
    ensures
        spec_vec_contains(spec_work_ids(work), id) <==> spec_work_mentions(work, id),
{
    let ids = spec_work_ids(work);
    if spec_vec_contains(ids, id) {
        let k = choose|k: int| 0 <= k < ids.len() && ids[k] == id;
        assert(work[k].request == id);
    }
    if spec_work_mentions(work, id) {
        let wi = choose|wi: int| 0 <= wi < work.len() && work[wi].request == id;
        assert(ids[wi] == id);
    }
}

/// A queue that gained one batch names a request once more exactly when that batch names it.
proof fn lemma_queue_count_push(pre: Seq<Vec<RequestId>>, post: Seq<Vec<RequestId>>, id: RequestId)
    requires
        post.len() == pre.len() + 1,
        post.drop_last() == pre,
    ensures
        spec_queue_count(post, id)
            == spec_queue_count(pre, id) + if spec_vec_contains(post.last()@, id) { 1nat } else { 0nat },
{
    assert(post.len() > 0);
}

/// A batch launched on `group` under `step` keeps the scheduler's invariant: the group gains one
/// batch below its depth and the step joins its queue above every step there and below the next
/// question's; every request the batch names gains one step in flight on the group, whose queue
/// names it once more, and every other request keeps its entry and its counts.
#[verifier::spinoff_prover]
#[verifier::rlimit(100)]
proof fn lemma_launch_batch_inv(pre: Scheduler, post: Scheduler, step: u64, group: GroupId, work: Seq<Work>)
    requires
        pre.inv(),
        step < pre.step,
        work.len() > 0,
        (group as int) < pre.running@.len(),
        pre.running@[group as int] < pre.budget.queue_depth,
        forall|k: int| 0 <= k < pre.group_steps@[group as int]@.len() ==>
            #[trigger] pre.group_steps@[group as int]@[k] < step,
        forall|wi: int| 0 <= wi < work.len() ==> {
            let id = (#[trigger] work[wi]).request;
            &&& pre.spec_req_map().dom().contains(id)
            &&& pre.spec_req_map()[id].in_flight < pre.budget.call_window
            &&& match pre.spec_req_map()[id].group {
                None => true,
                Some(rg) => rg == group,
            }
        },
        post.outputs.wf(),
        post.budget == pre.budget,
        post.step == pre.step,
        post.running@ == pre.running@.update(group as int, (pre.running@[group as int] + 1) as u32),
        post.group_batches@.len() == pre.group_batches@.len(),
        post.group_steps@.len() == pre.group_steps@.len(),
        forall|g: int| 0 <= g < pre.group_batches@.len() && g != group as int ==> {
            &&& post.group_batches@[g] == pre.group_batches@[g]
            &&& post.group_steps@[g] == pre.group_steps@[g]
        },
        post.group_batches@[group as int]@.len() == pre.group_batches@[group as int]@.len() + 1,
        post.group_batches@[group as int]@.drop_last() == pre.group_batches@[group as int]@,
        post.group_batches@[group as int]@.last()@ == spec_work_ids(work),
        post.group_steps@[group as int]@ == pre.group_steps@[group as int]@.push(step),
        post.requests@.len() == pre.requests@.len(),
        forall|i: int| 0 <= i < pre.requests@.len() ==> {
            let id = (#[trigger] pre.requests@[i]).0;
            &&& post.requests@[i].0 == id
            &&& post.requests@[i].1 == if spec_work_mentions(work, id) {
                spec_launched_entry(pre.requests@[i].1, group)
            } else {
                pre.requests@[i].1
            }
        },
    ensures
        post.inv(),
{
    let gi = group as int;
    let pq = pre.group_batches@[gi]@;
    let nq = post.group_batches@[gi]@;

    // The table keeps its ids, hence its order and the domain of its map.
    assert forall|k: int| 0 <= k < pre.requests@.len() implies pre.requests@[k].0 == post.requests@[k].0 by {
        assert(post.requests@[k].0 == pre.requests@[k].0);
    };
    assert forall|i: int, j: int| 0 <= i < j < post.requests@.len() implies
        post.requests@[i].0 < post.requests@[j].0
    by {
        assert(pre.requests@[i].0 == post.requests@[i].0);
        assert(pre.requests@[j].0 == post.requests@[j].0);
    };
    assert(reqs_sorted(post.requests@));
    lemma_same_keys_same_dom(pre.requests@, post.requests@);
    assert(post.spec_req_map().dom() =~= pre.spec_req_map().dom());

    // Each group's depth, queue and steps.
    assert forall|g: int| 0 <= g < post.running@.len() implies {
        &&& post.running@[g] <= post.budget.queue_depth
        &&& post.group_batches@[g]@.len() == post.running@[g] as nat
        &&& post.group_steps@[g]@.len() == post.running@[g] as nat
    } by {
        if g != gi {
            assert(post.group_batches@[g] == pre.group_batches@[g]);
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert forall|g: int, a: int, b: int|
        0 <= g < post.group_steps@.len() && 0 <= a < b < post.group_steps@[g]@.len() implies
            post.group_steps@[g]@[a] < post.group_steps@[g]@[b]
    by {
        if g == gi {
            assert(post.group_steps@[g]@[a] == pre.group_steps@[g]@[a]);
            if b < pre.group_steps@[g]@.len() {
                assert(post.group_steps@[g]@[b] == pre.group_steps@[g]@[b]);
            } else {
                assert(post.group_steps@[g]@[b] == step);
            }
        } else {
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert forall|g: int, k: int| 0 <= g < post.group_steps@.len() && 0 <= k < post.group_steps@[g]@.len()
        implies #[trigger] post.group_steps@[g]@[k] < post.step
    by {
        if g == gi {
            if k < pre.group_steps@[g]@.len() {
                assert(post.group_steps@[g]@[k] == pre.group_steps@[g]@[k]);
            }
        } else {
            assert(post.group_steps@[g] == pre.group_steps@[g]);
        }
    };
    assert(post.steps_below(post.step));

    // Every queued request is in the table.
    assert forall|g: int, qbi: int, qwi: int|
        0 <= g < post.group_batches@.len()
        && 0 <= qbi < post.group_batches@[g]@.len()
        && 0 <= qwi < post.group_batches@[g]@[qbi]@.len()
        implies post.spec_req_map().dom().contains(#[trigger] post.group_batches@[g]@[qbi]@[qwi])
    by {
        if g == gi {
            if qbi == pq.len() {
                assert(nq[qbi] == nq.last());
                assert(nq[qbi]@[qwi] == work[qwi].request);
            } else {
                assert(nq[qbi] == nq.drop_last()[qbi]);
                assert(pre.group_batches@[g]@[qbi]@[qwi] == post.group_batches@[g]@[qbi]@[qwi]);
            }
        } else {
            assert(post.group_batches@[g] == pre.group_batches@[g]);
            assert(pre.group_batches@[g]@[qbi]@[qwi] == post.group_batches@[g]@[qbi]@[qwi]);
        }
    };

    // Every request's steps in flight are its count of queued batches on its one group.
    assert forall|i: int| 0 <= i < post.requests@.len() implies {
        let id = (#[trigger] post.requests@[i]).0;
        let r = post.requests@[i].1;
        &&& r.in_flight <= post.budget.call_window
        &&& match r.group {
            Some(g) => {
                &&& (g as int) < post.running@.len()
                &&& r.in_flight >= 1
                &&& r.in_flight <= post.running@[g as int]
                &&& r.in_flight as nat == spec_queue_count(post.group_batches@[g as int]@, id)
                &&& forall|g2: int| 0 <= g2 < post.running@.len() && g2 != g as int ==>
                    spec_queue_count(post.group_batches@[g2]@, id) == 0
            }
            None => {
                &&& r.in_flight == 0
                &&& forall|g2: int| 0 <= g2 < post.running@.len() ==>
                    spec_queue_count(post.group_batches@[g2]@, id) == 0
            }
        }
    } by {
        let id = pre.requests@[i].0;
        let pr = pre.requests@[i].1;
        assert(post.requests@[i].0 == id);
        lemma_work_ids_contains(work, id);
        lemma_queue_count_push(pq, nq, id);
        assert forall|g2: int| 0 <= g2 < post.running@.len() && g2 != gi implies
            spec_queue_count(post.group_batches@[g2]@, id) == spec_queue_count(pre.group_batches@[g2]@, id)
        by {
            assert(post.group_batches@[g2] == pre.group_batches@[g2]);
        };
        if spec_work_mentions(work, id) {
            let wi = choose|wi: int| 0 <= wi < work.len() && work[wi].request == id;
            assert(work[wi].request == id);
            lemma_reqs_map_at(pre.requests@, i);
            assert(post.requests@[i].1 == spec_launched_entry(pr, group));
            lemma_queue_count_le_len(nq, id);
        } else {
            assert(post.requests@[i].1 == pr);
        }
    };
    assert(post.spec_inv());
}

/// What launching one batch did: `post` is `pre` with `batch` launched under `step` on its group.
/// Opaque, so that a caller carries it whole; `lemma_answer_batch_launched` opens it.
#[verifier::opaque]
spec fn spec_batch_launched(pre: Scheduler, post: Scheduler, step: u64, batch: Batch) -> bool {
    let g = batch.group as int;
    &&& post.running@ == pre.running@.update(g, (pre.running@[g] + 1) as u32)
    &&& post.group_batches@.len() == pre.group_batches@.len()
    &&& post.group_steps@.len() == pre.group_steps@.len()
    &&& forall|g2: int| 0 <= g2 < pre.group_batches@.len() && g2 != g ==> {
        &&& post.group_batches@[g2] == pre.group_batches@[g2]
        &&& post.group_steps@[g2] == pre.group_steps@[g2]
    }
    &&& post.group_batches@[g]@.len() == pre.group_batches@[g]@.len() + 1
    &&& post.group_batches@[g]@.drop_last() == pre.group_batches@[g]@
    &&& post.group_batches@[g]@.last()@ == spec_work_ids(batch.work@)
    &&& post.group_steps@[g]@ == pre.group_steps@[g]@.push(step)
    &&& post.requests@.len() == pre.requests@.len()
    &&& forall|i: int| 0 <= i < pre.requests@.len() ==> {
        let id = (#[trigger] pre.requests@[i]).0;
        &&& post.requests@[i].0 == id
        &&& post.requests@[i].1 == if spec_work_mentions(batch.work@, id) {
            spec_launched_entry(pre.requests@[i].1, batch.group)
        } else {
            pre.requests@[i].1
        }
    }
    &&& post.outputs.view() =~= pre.outputs.view().push(Output::Launch(Launch { step, batch }))
}

/// The state `cur` that the accepted answer `batches` to the question of `step` leaves once its
/// first `n` batches launched from `orig`: every group those batches name gained its batch under
/// `step` and every other group is as it was; every request they name consumed its statement and
/// runs one more step, on its batch's group; their `Launch`es are queued in order. Opaque, so
/// that the answer loop carries it whole; the `lemma_answer_*` lemmas open it.
#[verifier::opaque]
spec fn spec_answer_prefix(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64) -> bool {
    let prefix = batches.subrange(0, n);
    &&& 0 <= n <= batches.len()
    &&& orig.inv()
    &&& orig.spec_batches_valid(batches)
    &&& orig.steps_below(step)
    &&& step < orig.step
    &&& cur.running@.len() == orig.running@.len()
    &&& cur.group_batches@.len() == orig.running@.len()
    &&& cur.group_steps@.len() == orig.running@.len()
    &&& cur.requests@.len() == orig.requests@.len()
    &&& forall|g: int| 0 <= g < orig.running@.len() ==>
        cur.running@[g] == (
            if spec_batches_launch_group(prefix, g as GroupId) {
                (orig.running@[g] + 1) as u32
            } else {
                orig.running@[g]
            }
        )
    &&& forall|i: int| 0 <= i < orig.requests@.len() ==> {
        let id = (#[trigger] orig.requests@[i]).0;
        let old_r = orig.requests@[i].1;
        let cur_r = cur.requests@[i].1;
        &&& cur.requests@[i].0 == id
        &&& cur_r.idle == old_r.idle
        &&& if spec_batches_mention(prefix, id) {
            exists|pb: int, pw: int|
                0 <= pb < n
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && cur_r.pending == 0
                && cur_r.group == Some(batches[pb].group)
                && cur_r.in_flight == old_r.in_flight + 1
        } else {
            cur_r.pending == old_r.pending
                && cur_r.group == old_r.group
                && cur_r.in_flight == old_r.in_flight
        }
    }
    &&& cur.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, prefix)
    &&& forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(prefix, g as GroupId) ==> {
        &&& cur.group_batches@[g] == orig.group_batches@[g]
        &&& cur.group_steps@[g] == orig.group_steps@[g]
    }
    &&& forall|pb: int| 0 <= pb < n && batches[pb].work@.len() > 0 ==> {
        let g = batches[pb].group as int;
        &&& cur.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
        &&& cur.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
        &&& cur.group_batches@[g]@.last()@ == spec_work_ids(batches[pb].work@)
        &&& cur.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
    }
}

/// No batch of an accepted answer has launched yet.
proof fn lemma_answer_prefix_start(orig: Scheduler, batches: Seq<Batch>, step: u64)
    requires
        orig.inv(),
        orig.spec_batches_valid(batches),
        orig.steps_below(step),
        step < orig.step,
    ensures
        spec_answer_prefix(orig, orig, batches, 0, step),
{
    reveal(spec_answer_prefix);
    let prefix = batches.subrange(0, 0);
    assert(prefix =~= Seq::<Batch>::empty());
    assert(spec_launch_outputs(step, prefix) =~= Seq::<Output>::empty());
    assert(orig.outputs.view() + spec_launch_outputs(step, prefix) =~= orig.outputs.view());
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        !#[trigger] spec_batches_launch_group(prefix, g as GroupId)
    by {};
    assert forall|i: int| 0 <= i < orig.requests@.len() implies
        !spec_batches_mention(prefix, (#[trigger] orig.requests@[i]).0)
    by {};
}

/// An empty batch of an accepted answer launches nothing.
#[verifier::spinoff_prover]
#[verifier::rlimit(50)]
proof fn lemma_answer_prefix_skip(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, n, step),
        0 <= n < batches.len(),
        batches[n].work@.len() == 0,
    ensures
        spec_answer_prefix(orig, cur, batches, n + 1, step),
{
    reveal(spec_answer_prefix);
    let prev = batches.subrange(0, n);
    let next = batches.subrange(0, n + 1);
    assert(next.drop_last() =~= prev);
    assert(next.last() == batches[n]);
    assert(spec_launch_outputs(step, next) =~= spec_launch_outputs(step, prev));
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        #[trigger] spec_batches_launch_group(next, g as GroupId)
            == spec_batches_launch_group(prev, g as GroupId)
    by {
        if spec_batches_launch_group(next, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < next.len() && next[pb].group == g as GroupId && next[pb].work@.len() > 0;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_launch_group(prev, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == g as GroupId && prev[pb].work@.len() > 0;
            assert(next[pb] == prev[pb]);
        }
    };
    assert forall|i: int| 0 <= i < orig.requests@.len() implies
        #[trigger] spec_batches_mention(next, orig.requests@[i].0)
            == spec_batches_mention(prev, orig.requests@[i].0)
    by {
        let id = orig.requests@[i].0;
        if spec_batches_mention(next, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < next.len() && 0 <= pw < next[pb].work@.len() && next[pb].work@[pw].request == id;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_mention(prev, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < prev.len() && 0 <= pw < prev[pb].work@.len() && prev[pb].work@[pw].request == id;
            assert(next[pb] == prev[pb]);
        }
    };
}

/// Before the `n`-th batch of an accepted answer launches, the state its earlier batches left
/// still admits it: its group launched none of them and has room, the group's steps lie below
/// `step`, and every request it names is as the answer found it (an answer names each group and
/// each request once).
#[verifier::spinoff_prover]
#[verifier::rlimit(100)]
proof fn lemma_answer_batch_fits(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, n: int, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, n, step),
        cur.inv(),
        0 <= n < batches.len(),
        batches[n].work@.len() > 0,
        cur.budget == orig.budget,
        cur.step == orig.step,
    ensures
        step < cur.step,
        (batches[n].group as int) < cur.running@.len(),
        cur.running@[batches[n].group as int] < cur.budget.queue_depth,
        forall|k: int| 0 <= k < cur.group_steps@[batches[n].group as int]@.len() ==>
            #[trigger] cur.group_steps@[batches[n].group as int]@[k] < step,
        forall|wi: int| 0 <= wi < batches[n].work@.len() ==> {
            let id = (#[trigger] batches[n].work@[wi]).request;
            &&& cur.spec_req_map().dom().contains(id)
            &&& cur.spec_req_map()[id].in_flight < cur.budget.call_window
            &&& match cur.spec_req_map()[id].group {
                None => true,
                Some(rg) => rg == batches[n].group,
            }
        },
        forall|wi: int, wj: int|
            0 <= wi < batches[n].work@.len() && 0 <= wj < batches[n].work@.len() && wi != wj ==>
                batches[n].work@[wi].request != batches[n].work@[wj].request,
{
    reveal(spec_answer_prefix);
    let prefix = batches.subrange(0, n);
    let b = batches[n];
    let gi = b.group as int;
    assert(!spec_batches_launch_group(prefix, b.group)) by {
        if spec_batches_launch_group(prefix, b.group) {
            let pb = choose|pb: int|
                0 <= pb < prefix.len() && prefix[pb].group == b.group && prefix[pb].work@.len() > 0;
            assert(batches[pb].group == batches[n].group);
            assert(pb != n);
        }
    };
    assert(orig.spec_group_free(batches[n].group));
    assert(cur.running@[gi] == orig.running@[gi]);
    assert(cur.group_steps@[gi] == orig.group_steps@[gi]);
    assert forall|k: int| 0 <= k < cur.group_steps@[gi]@.len() implies
        #[trigger] cur.group_steps@[gi]@[k] < step
    by {
        assert(cur.group_steps@[gi]@[k] == orig.group_steps@[gi]@[k]);
    };
    assert forall|wi: int| 0 <= wi < b.work@.len() implies {
        let id = (#[trigger] b.work@[wi]).request;
        &&& cur.spec_req_map().dom().contains(id)
        &&& cur.spec_req_map()[id].in_flight < cur.budget.call_window
        &&& match cur.spec_req_map()[id].group {
            None => true,
            Some(rg) => rg == b.group,
        }
    } by {
        let id = b.work@[wi].request;
        assert(batches[n].work@[wi].request == id);
        assert(!spec_batches_mention(prefix, id)) by {
            if spec_batches_mention(prefix, id) {
                let (pb, pw) = choose|pb: int, pw: int|
                    0 <= pb < prefix.len() && 0 <= pw < prefix[pb].work@.len() && prefix[pb].work@[pw].request == id;
                assert(batches[pb].work@[pw].request == batches[n].work@[wi].request);
                assert(pb != n);
            }
        };
        lemma_reqs_dom_index(orig.requests@, id);
        let k = choose|k: int| 0 <= k < orig.requests@.len() && orig.requests@[k].0 == id;
        lemma_reqs_map_at(orig.requests@, k);
        assert(cur.requests@[k].0 == id);
        assert(cur.requests@[k].1 == orig.requests@[k].1);
        lemma_reqs_map_at(cur.requests@, k);
    };
    assert forall|wi: int, wj: int|
        0 <= wi < b.work@.len() && 0 <= wj < b.work@.len() && wi != wj implies
            b.work@[wi].request != b.work@[wj].request
    by {
        assert(batches[n].work@[wi] == b.work@[wi]);
        assert(batches[n].work@[wj] == b.work@[wj]);
    };
}

/// Launching the `n`-th batch of an accepted answer extends what its earlier batches did by the
/// batch: its group, its requests and its `Launch`.
#[verifier::spinoff_prover]
#[verifier::rlimit(200)]
proof fn lemma_answer_batch_launched(
    orig: Scheduler,
    before: Scheduler,
    after: Scheduler,
    batches: Seq<Batch>,
    n: int,
    step: u64,
)
    requires
        spec_answer_prefix(orig, before, batches, n, step),
        0 <= n < batches.len(),
        batches[n].work@.len() > 0,
        spec_batch_launched(before, after, step, batches[n]),
    ensures
        spec_answer_prefix(orig, after, batches, n + 1, step),
{
    reveal(spec_answer_prefix);
    reveal(spec_batch_launched);
    let prev = batches.subrange(0, n);
    let next = batches.subrange(0, n + 1);
    let b = batches[n];
    let gi = b.group as int;
    assert(next.drop_last() =~= prev);
    assert(next.last() == b);
    assert(next[n] == b);

    // The batch's group launched no earlier batch: an answer names each group once.
    assert(!spec_batches_launch_group(prev, b.group)) by {
        if spec_batches_launch_group(prev, b.group) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == b.group && prev[pb].work@.len() > 0;
            assert(batches[pb].group == batches[n].group);
            assert(pb != n);
        }
    };

    assert(spec_launch_outputs(step, next)
        =~= spec_launch_outputs(step, prev).push(Output::Launch(Launch { step, batch: b })));
    assert(after.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, next));

    // The requests the batch names are the ones it adds to the answer's mentions.
    assert forall|i: int| 0 <= i < orig.requests@.len() implies {
        let id = (#[trigger] orig.requests@[i]).0;
        let old_r = orig.requests@[i].1;
        let cur_r = after.requests@[i].1;
        &&& after.requests@[i].0 == id
        &&& cur_r.idle == old_r.idle
        &&& if spec_batches_mention(next, id) {
            exists|pb: int, pw: int|
                0 <= pb < n + 1
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && cur_r.pending == 0
                && cur_r.group == Some(batches[pb].group)
                && cur_r.in_flight == old_r.in_flight + 1
        } else {
            cur_r.pending == old_r.pending
                && cur_r.group == old_r.group
                && cur_r.in_flight == old_r.in_flight
        }
    } by {
        let id = orig.requests@[i].0;
        assert(before.requests@[i].0 == id);
        if spec_batches_mention(prev, id) {
            let (pb, pw) = choose|pb: int, pw: int|
                0 <= pb < n
                && 0 <= pw < batches[pb].work@.len()
                && batches[pb].work@[pw].request == id
                && before.requests@[i].1.pending == 0
                && before.requests@[i].1.group == Some(batches[pb].group)
                && before.requests@[i].1.in_flight == orig.requests@[i].1.in_flight + 1;
            assert(!spec_work_mentions(b.work@, id)) by {
                if spec_work_mentions(b.work@, id) {
                    let wi = choose|wi: int| 0 <= wi < b.work@.len() && b.work@[wi].request == id;
                    assert(batches[pb].work@[pw].request == batches[n].work@[wi].request);
                    assert(pb != n);
                }
            };
            assert(after.requests@[i].1 == before.requests@[i].1);
            assert(next[pb].work@[pw].request == id);
        } else if spec_work_mentions(b.work@, id) {
            let wi = choose|wi: int| 0 <= wi < b.work@.len() && b.work@[wi].request == id;
            assert(next[n].work@[wi].request == id);
            assert(batches[n].work@[wi].request == id);
            assert(after.requests@[i].1 == spec_launched_entry(before.requests@[i].1, b.group));
        } else {
            assert(!spec_batches_mention(next, id)) by {
                if spec_batches_mention(next, id) {
                    let (pb, pw) = choose|pb: int, pw: int|
                        0 <= pb < next.len() && 0 <= pw < next[pb].work@.len() && next[pb].work@[pw].request == id;
                    if pb < n {
                        assert(prev[pb] == next[pb]);
                    } else {
                        assert(b.work@[pw].request == id);
                    }
                }
            };
            assert(after.requests@[i].1 == before.requests@[i].1);
        }
    };

    // The batch's group is the one it adds to the answer's launched groups.
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        #[trigger] spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId))
    by {
        if spec_batches_launch_group(next, g as GroupId) && g != gi {
            let pb = choose|pb: int|
                0 <= pb < next.len() && next[pb].group == g as GroupId && next[pb].work@.len() > 0;
            assert(pb != n);
            assert(prev[pb] == next[pb]);
        }
        if spec_batches_launch_group(prev, g as GroupId) {
            let pb = choose|pb: int|
                0 <= pb < prev.len() && prev[pb].group == g as GroupId && prev[pb].work@.len() > 0;
            assert(next[pb] == prev[pb]);
        }
    };
    assert forall|g: int| 0 <= g < orig.running@.len() implies
        after.running@[g] == (
            if spec_batches_launch_group(next, g as GroupId) {
                (orig.running@[g] + 1) as u32
            } else {
                orig.running@[g]
            }
        )
    by {
        assert(spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId)));
    };
    assert forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(next, g as GroupId) implies {
        &&& after.group_batches@[g] == orig.group_batches@[g]
        &&& after.group_steps@[g] == orig.group_steps@[g]
    } by {
        assert(spec_batches_launch_group(next, g as GroupId)
            == (g == gi || spec_batches_launch_group(prev, g as GroupId)));
    };
    assert forall|pb: int| 0 <= pb < n + 1 && batches[pb].work@.len() > 0 implies {
        let g = batches[pb].group as int;
        &&& after.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
        &&& after.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
        &&& after.group_batches@[g]@.last()@ == spec_work_ids(batches[pb].work@)
        &&& after.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
    } by {
        if pb < n {
            assert(batches[pb].group != batches[n].group);
        }
    };
}

/// Once every batch of an accepted answer launched, the scheduler is the answer's launch.
#[verifier::spinoff_prover]
#[verifier::rlimit(50)]
proof fn lemma_answer_prefix_done(orig: Scheduler, cur: Scheduler, batches: Seq<Batch>, step: u64)
    requires
        spec_answer_prefix(orig, cur, batches, batches.len() as int, step),
    ensures
        cur.group_batches@.len() == orig.group_batches@.len(),
        cur.group_steps@.len() == orig.group_steps@.len(),
        forall|g: int| 0 <= g < orig.running@.len() && !spec_batches_launch_group(batches, g as GroupId) ==> {
            &&& cur.group_batches@[g] == orig.group_batches@[g]
            &&& cur.group_steps@[g] == orig.group_steps@[g]
        },
        forall|bi: int| 0 <= bi < batches.len() && batches[bi].work@.len() > 0 ==> {
            let g = batches[bi].group as int;
            &&& cur.group_batches@[g]@.len() == orig.group_batches@[g]@.len() + 1
            &&& cur.group_batches@[g]@.drop_last() == orig.group_batches@[g]@
            &&& cur.group_batches@[g]@.last()@ == spec_work_ids(batches[bi].work@)
            &&& cur.group_steps@[g]@ == orig.group_steps@[g]@.push(step)
        },
        cur.running@.len() == orig.running@.len(),
        forall|g: int| 0 <= g < orig.running@.len() ==>
            cur.running@[g] == (
                if spec_batches_launch_group(batches, g as GroupId) {
                    (orig.running@[g] + 1) as u32
                } else {
                    orig.running@[g]
                }
            ),
        cur.requests@.len() == orig.requests@.len(),
        forall|i: int| 0 <= i < orig.requests@.len() ==> {
            let id = (#[trigger] orig.requests@[i]).0;
            let old_r = orig.requests@[i].1;
            let new_r = cur.requests@[i].1;
            &&& cur.requests@[i].0 == id
            &&& new_r.idle == old_r.idle
            &&& if spec_batches_mention(batches, id) {
                exists|bi: int, wi: int|
                    0 <= bi < batches.len()
                    && 0 <= wi < batches[bi].work@.len()
                    && batches[bi].work@[wi].request == id
                    && new_r.pending == 0
                    && new_r.group == Some(batches[bi].group)
                    && new_r.in_flight == old_r.in_flight + 1
            } else {
                new_r.pending == old_r.pending
                    && new_r.group == old_r.group
                    && new_r.in_flight == old_r.in_flight
            }
        },
        cur.outputs.view() =~= orig.outputs.view() + spec_launch_outputs(step, batches),
{
    reveal(spec_answer_prefix);
    assert(batches.subrange(0, batches.len() as int) =~= batches);
}

proof fn lemma_same_keys_same_dom(a: Seq<(RequestId, Request)>, b: Seq<(RequestId, Request)>)
    requires
        a.len() == b.len(),
        forall|k: int| 0 <= k < a.len() ==> a[k].0 == b[k].0,
    ensures
        reqs_to_map(a).dom() =~= reqs_to_map(b).dom(),
{
    assert forall|r: RequestId| reqs_to_map(a).dom().contains(r) <==> reqs_to_map(b).dom().contains(r) by {
        if reqs_to_map(a).dom().contains(r) {
            lemma_reqs_dom_index(a, r);
            let k = choose|k: int| 0 <= k < a.len() && a[k].0 == r;
            assert(b.map_values(|p: (RequestId, Request)| p.0)[k] == r);
        }
        if reqs_to_map(b).dom().contains(r) {
            lemma_reqs_dom_index(b, r);
            let k = choose|k: int| 0 <= k < b.len() && b[k].0 == r;
            assert(a.map_values(|p: (RequestId, Request)| p.0)[k] == r);
        }
    };
}

/// After the oldest batch of `group` ends, a request's steps in flight match its count of
/// queued batches again.
proof fn lemma_finish_entry_inv(
    entry: (RequestId, Request),
    old_running: Seq<u32>,
    new_running: Seq<u32>,
    old_queues: Seq<Vec<Vec<RequestId>>>,
    new_queues: Seq<Vec<Vec<RequestId>>>,
    group: GroupId,
    call_window: u32,
)
    requires
        (group as int) < old_running.len(),
        old_running[group as int] >= 1,
        new_running =~= old_running.update(group as int, (old_running[group as int] - 1) as u32),
        old_queues.len() == old_running.len(),
        new_queues.len() == old_running.len(),
        forall|g: int| 0 <= g < old_running.len() ==> old_queues[g]@.len() == old_running[g] as nat,
        forall|g: int| 0 <= g < old_running.len() && g != group as int ==> new_queues[g] == old_queues[g],
        new_queues[group as int]@ =~= old_queues[group as int]@.subrange(1, old_queues[group as int]@.len() as int),
        entry.1.in_flight <= call_window,
        match entry.1.group {
            Some(g) => {
                &&& (g as int) < old_running.len()
                &&& entry.1.in_flight >= 1
                &&& entry.1.in_flight <= old_running[g as int]
                &&& entry.1.in_flight as nat == spec_queue_count(old_queues[g as int]@, entry.0)
                &&& forall|g2: int| 0 <= g2 < old_running.len() && g2 != g as int ==>
                    spec_queue_count(old_queues[g2]@, entry.0) == 0
            }
            None => {
                &&& entry.1.in_flight == 0
                &&& forall|g2: int| 0 <= g2 < old_running.len() ==>
                    spec_queue_count(old_queues[g2]@, entry.0) == 0
            }
        },
    ensures
        ({
            let id = entry.0;
            let r = spec_finish_entry(entry, group, old_queues[group as int]@[0]@);
            &&& r.in_flight <= call_window
            &&& match r.group {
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
        }),
{
    let id = entry.0;
    let old_r = entry.1;
    let done_batch = old_queues[group as int]@[0]@;
    let r = spec_finish_entry(entry, group, done_batch);
    lemma_queue_count_pop(old_queues[group as int]@, id);
    assert(new_queues[group as int]@ =~= old_queues[group as int]@.subrange(1, old_queues[group as int]@.len() as int));
    if old_r.group == Some(group) && spec_vec_contains(done_batch, id) {
        assert(old_r.in_flight as nat == 1 + spec_queue_count(new_queues[group as int]@, id));
        if old_r.in_flight <= 1 {
            assert(spec_queue_count(new_queues[group as int]@, id) == 0);
            assert forall|g2: int| 0 <= g2 < new_running.len() implies
                spec_queue_count(new_queues[g2]@, id) == 0
            by {
                if g2 != group as int {
                    assert(new_queues[g2] == old_queues[g2]);
                }
            };
        } else {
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
}

/// Readiness is a function of the request table, the groups' counts and the budget alone.
proof fn lemma_ready_same(a: Scheduler, b: Scheduler)
    requires
        a.spec_requests_map() == b.spec_requests_map(),
        a.spec_running() == b.spec_running(),
        a.spec_budget() == b.spec_budget(),
    ensures
        a.spec_any_group_free() == b.spec_any_group_free(),
        forall|r: RequestId| a.spec_ready(r) == b.spec_ready(r),
        a.spec_any_ready() == b.spec_any_ready(),
{
    if a.spec_any_group_free() {
        let g = choose|g: int| 0 <= g < a.spec_running().len() && a.spec_running()[g] < a.spec_budget().queue_depth;
        assert(0 <= g < b.spec_running().len() && b.spec_running()[g] < b.spec_budget().queue_depth);
    }
    if b.spec_any_group_free() {
        let g = choose|g: int| 0 <= g < b.spec_running().len() && b.spec_running()[g] < b.spec_budget().queue_depth;
        assert(0 <= g < a.spec_running().len() && a.spec_running()[g] < a.spec_budget().queue_depth);
    }
    assert forall|r: RequestId| a.spec_ready(r) == b.spec_ready(r) by {};
    if a.spec_any_ready() {
        let r = choose|r: RequestId| a.spec_ready(r);
        assert(b.spec_ready(r));
    }
    if b.spec_any_ready() {
        let r = choose|r: RequestId| b.spec_ready(r);
        assert(a.spec_ready(r));
    }
}

/// A ready request has a group with room: the group of its steps in flight, else any.
proof fn lemma_ready_has_free_group(s: Scheduler, r: RequestId)
    requires
        s.spec_ready(r),
    ensures
        s.spec_any_group_free(),
{
    match s.spec_requests_map()[r].1 {
        Some(g) => {
            assert(0 <= g as int && (g as int) < s.spec_running().len()
                && s.spec_running()[g as int] < s.spec_budget().queue_depth);
        }
        None => {}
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

/// Replacing the request at index `idx` under its own key keeps the table sorted and replaces
/// that key's entry in the map view.
proof fn lemma_reqs_set_map(
    old_e: Seq<(RequestId, Request)>,
    new_e: Seq<(RequestId, Request)>,
    idx: int,
    id: RequestId,
    req: Request,
)
    requires
        reqs_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, req)),
    ensures
        reqs_sorted(new_e),
        reqs_to_map(new_e) =~= reqs_to_map(old_e).insert(id, req),
{
    assert(reqs_sorted(new_e));
    let target = reqs_to_map(old_e).insert(id, req);
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_reqs_map_at(new_e, idx);
            } else {
                lemma_reqs_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_reqs_map_at(new_e, j);
            }
        }
        if reqs_to_map(new_e).dom().contains(k) {
            lemma_reqs_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_reqs_map_at(old_e, j);
        }
    };
    assert forall|k: RequestId| reqs_to_map(new_e).dom().contains(k) implies
        reqs_to_map(new_e)[k] == target[k]
    by {
        lemma_reqs_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_reqs_map_at(new_e, j);
        lemma_reqs_map_at(old_e, j);
    };
}

/// Inserting `(id, req)` at its sorted index `ins` keeps the request table sorted.
proof fn lemma_reqs_insert_sorted(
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
{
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
}

/// Inserting `(id, req)` at its sorted index `ins` keeps the request table sorted and inserts
/// `id -> req` into its map view.
///
/// The order comes from [`lemma_reqs_insert_sorted`]; the map view is proved with the order and
/// the map view hidden, every fact about them coming from [`lemma_reqs_map_at`] and
/// [`lemma_reqs_dom_index`] at the indices named below. Unfolded, the quadratic order
/// quantifier of both tables and the `choose` of each map view instantiate against every index
/// term of the query.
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
    hide(reqs_sorted);
    hide(reqs_to_map);
    lemma_reqs_insert_sorted(old_e, new_e, ins, id, req);
    let n = old_e.len();
    let old_m = reqs_to_map(old_e);
    let new_m = reqs_to_map(new_e);
    let target = old_m.insert(id, req);
    lemma_reqs_map_at(new_e, ins);
    assert forall|k: RequestId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if k != id {
            if old_m.dom().contains(k) {
                lemma_reqs_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                // Entry `j` of `old_e` is entry `j` of `new_e` below `ins` and `j + 1` from it on.
                let nj = if j < ins { j } else { j + 1 };
                assert(new_e[nj] == old_e[j]);
                lemma_reqs_map_at(new_e, nj);
            }
            if new_m.dom().contains(k) {
                lemma_reqs_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                // `new_e[ins]` holds `id`, so `j` maps back to `j` or `j - 1` of `old_e`.
                let oj = if j < ins { j } else { j - 1 };
                assert(new_e[j] == old_e[oj]);
                lemma_reqs_map_at(old_e, oj);
            }
        }
    };
    assert forall|k: RequestId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        if k != id {
            lemma_reqs_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
            let oj = if j < ins { j } else { j - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_reqs_map_at(new_e, j);
            lemma_reqs_map_at(old_e, oj);
        }
    };
    assert(new_m =~= target);
}

impl Scheduler {
    /// Counts an input that answered or reported nothing the scheduler asked for.
    fn refuse(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_refused_input(*old(self), *final(self)),
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    /// Records the positions the model stated for `request`'s next step, registering the request
    /// when it is new.
    fn set_pending(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_batches == old(self).group_batches,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).spec_requests_map() == if old(self).spec_requests_map().dom().contains(request) {
                let old_r = old(self).spec_requests_map()[request];
                old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3))
            } else {
                old(self).spec_requests_map().insert(request, (pending, None, 0u32, 0u32))
            },
    {
        // The table's order and map view change only through `lemma_reqs_set_map` and
        // `lemma_reqs_insert_map`, so both pass through as facts. Unfolded, the quadratic order
        // quantifier and the `choose` of the map view instantiate against every table term of
        // the query.
        hide(reqs_sorted);
        hide(reqs_to_map);
        match self.search_request(request) {
            Ok(idx) => {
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
                    lemma_reqs_map_at(old(self).requests@, idx as int);
                    lemma_reqs_set_map(
                        old(self).requests@,
                        self.requests@,
                        idx as int,
                        request,
                        Request { pending, group, in_flight, idle },
                    );
                    let old_r = old(self).spec_requests_map()[request];
                    assert(self.spec_requests_map()
                        =~= old(self).spec_requests_map().insert(request, (pending, old_r.1, old_r.2, old_r.3)));
                }
            }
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

    fn handle_demand(&mut self, request: RequestId, pending: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_demand(*old(self), *final(self), request, pending),
    {
        self.set_pending(request, pending);
    }

    /// Removes `request` from the table and from every batch in flight.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
    fn remove_request(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
            final(self).group_batches@.len() == old(self).group_batches@.len(),
            forall|g: int| 0 <= g < old(self).group_batches@.len() ==>
                #[trigger] final(self).group_batches@[g]@.len() == old(self).group_batches@[g]@.len(),
            forall|g: int, bi: int, r: RequestId|
                0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() ==>
                    (spec_vec_contains(final(self).group_batches@[g]@[bi]@, r)
                        <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r))),
            final(self).spec_requests_map() == old(self).spec_requests_map().remove(request),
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
                lemma_reqs_map_at(old(self).requests@, idx as int);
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
                // The request's batches are its group's; every other group's batches never named it.
                assert forall|g: int, bi: int, r: RequestId|
                    0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() implies
                        (spec_vec_contains(self.group_batches@[g]@[bi]@, r)
                            <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r)))
                by {
                    if rgroup != Some(g as GroupId) {
                        assert(self.group_batches@[g] == old(self).group_batches@[g]);
                        lemma_queue_count_zero_iff(old(self).group_batches@[g]@, request);
                        assert(!spec_vec_contains(old(self).group_batches@[g]@[bi]@, request));
                    }
                };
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
                    &&& r.in_flight <= self.budget.call_window
                    &&& match r.group {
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
                assert forall|g: int, bi: int, r: RequestId|
                    0 <= g < old(self).group_batches@.len() && 0 <= bi < old(self).group_batches@[g]@.len() implies
                        (spec_vec_contains(self.group_batches@[g]@[bi]@, r)
                            <==> (r != request && spec_vec_contains(old(self).group_batches@[g]@[bi]@, r)))
                by {
                    if spec_vec_contains(old(self).group_batches@[g]@[bi]@, request) {
                        let wi = choose|wi: int| 0 <= wi < old(self).group_batches@[g]@[bi]@.len()
                            && old(self).group_batches@[g]@[bi]@[wi] == request;
                        assert(old(self).spec_req_map().dom().contains(old(self).group_batches@[g]@[bi]@[wi]));
                    }
                };
            }
        }
    }

    fn handle_dropped(&mut self, request: RequestId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_dropped(*old(self), *final(self), request),
    {
        self.remove_request(request);
    }

    /// Applies `batches`, the answer of the step's decision ([`Scheduler::decide`]), whose form
    /// the decision's candidates give it: the numeric checks refuse it whole, or the watchdog
    /// judges the step and its batches launch under the decision's step.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(200)]
    pub(crate) fn apply(&mut self, batches: Vec<Batch>)
        requires
            old(self).inv(),
            old(self).spec_batches_formed(batches@),
        ensures
            final(self).inv(),
            Self::spec_decided(*old(self), *final(self), batches@),
    {
        // The request table's order and map view are read only through `lemma_reqs_map_at` and
        // `lemma_reqs_dom_index` at the indices named below, so both pass through as facts.
        // Unfolded, the quadratic order quantifier and the `choose` of the map view instantiate
        // against every table term of the query.
        hide(reqs_sorted);
        hide(reqs_to_map);
        // 2^64 decisions are never made; the guard keeps the step counter from wrapping.
        if self.step == u64::MAX {
            self.refuse();
            return;
        }
        let step = self.step;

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

                // The decision's step is spent: the batches launch under it, every later
                // decision's step lies above it.
                self.step = step + 1;
                let ghost bumped = *self;
                proof {
                    assert(bumped.spec_batches_valid(orig_batches) == old(self).spec_batches_valid(orig_batches));
                    assert forall|r: RequestId| bumped.spec_ready(r) == old(self).spec_ready(r) by {};
                    assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies
                        Self::spec_next_idle(bumped, orig_batches, r) == Self::spec_next_idle(*old(self), orig_batches, r)
                    by {};
                    assert(Self::spec_step_stalled(bumped, orig_batches) == Self::spec_step_stalled(*old(self), orig_batches));
                    assert(bumped.steps_below(bumped.step)) by {
                        assert forall|g: int, k: int| 0 <= g < bumped.group_steps@.len() && 0 <= k < bumped.group_steps@[g]@.len()
                            implies #[trigger] bumped.group_steps@[g]@[k] < bumped.step
                        by {
                            assert(old(self).group_steps@[g]@[k] < step);
                        };
                    };
                }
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
                    assert(mid.steps_below(step)) by {
                        assert forall|g: int, k: int| 0 <= g < mid.group_steps@.len() && 0 <= k < mid.group_steps@[g]@.len()
                            implies #[trigger] mid.group_steps@[g]@[k] < step
                        by {
                            assert(old(self).group_steps@[g]@[k] < step);
                        };
                    };
                }
                self.launch_valid(step, batches);
                proof {
                    assert(Self::spec_picked_accepted(*old(self), *self, step, orig_batches)) by {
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
                                    && new_r.0 == 0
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
                                + spec_launch_outputs(step, orig_batches));
                        } else {
                            assert(self.spec_outputs() =~= old(self).spec_outputs() + spec_launch_outputs(step, orig_batches));
                        }
                    };
                }
            }
        }
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(100)]
    fn handle_finished(&mut self, step: u64, group: GroupId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_finished(*old(self), *final(self), step, group),
    {
        let g_idx = group as usize;
        if g_idx >= self.group_steps.len()
            || self.group_steps[g_idx].len() == 0
            || self.group_steps[g_idx][0] != step
        {
            // Not the oldest batch in flight on the group: never launched, already ended, or
            // reported before the batch launched ahead of it. Refused, counted.
            self.refuse();
            return;
        }

        let ghost done_batch = self.group_batches@[g_idx as int]@[0]@;
        self.finish_head(group);
        proof {
            lemma_same_keys_same_dom(old(self).requests@, self.requests@);
            assert(self.spec_requests_map().dom() =~= old(self).spec_requests_map().dom());
            assert forall|r: RequestId| old(self).spec_requests_map().dom().contains(r) implies {
                let old_r = old(self).spec_requests_map()[r];
                let new_r = self.spec_requests_map()[r];
                if old_r.1 == Some(group) && spec_vec_contains(done_batch, r) {
                    if old_r.2 == 1 {
                        new_r == (old_r.0, None::<GroupId>, 0u32, old_r.3)
                    } else {
                        new_r == (old_r.0, Some(group), (old_r.2 - 1) as u32, old_r.3)
                    }
                } else {
                    new_r == old_r
                }
            } by {
                lemma_reqs_dom_index(old(self).requests@, r);
                let k = choose|k: int| 0 <= k < old(self).requests@.len() && old(self).requests@[k].0 == r;
                lemma_reqs_map_at(old(self).requests@, k);
                lemma_reqs_map_at(self.requests@, k);
            };
            assert(self.spec_group_batches()[group as int]@
                == old(self).spec_group_batches()[group as int]@.subrange(1, old(self).spec_group_batches()[group as int]@.len() as int));
        }
    }

    fn handle_tick(&mut self, now: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_tick(*old(self), *final(self), now),
    {
        self.now = now;
    }
}

impl Machine for Scheduler {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_sched_next(pre, post, input)
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Demand { request, pending } => self.handle_demand(request, pending),
            Input::Dropped { request } => self.handle_dropped(request),
            Input::Finished(finished) => self.handle_finished(finished.step, finished.group),
            Input::Tick { now } => self.handle_tick(now),
        }
    }

    fn next(&mut self) -> Option<Output> {
        self.take_output()
    }
}

/// A step of the machine is a step of `Scheduler.tla` (`Machine::spec_step` is closed outside
/// this module).
pub(crate) proof fn lemma_sched_step(pre: Scheduler, post: Scheduler, input: Input)
    requires
        <Scheduler as Machine>::spec_step(pre, post, input),
    ensures
        Scheduler::spec_sched_next(pre, post, input),
{
}

impl Scheduler {
    /// The next output, in the order the machine produced them ([`Machine::next`]): taking it
    /// changes nothing but the output queue.
    pub(crate) fn take_output(&mut self) -> (res: Option<Output>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_same_config(*old(self), *final(self)),
            Self::spec_same_groups(*old(self), *final(self)),
            final(self).spec_requests_map() == old(self).spec_requests_map(),
            final(self).spec_question() == old(self).spec_question(),
            final(self).spec_now() == old(self).spec_now(),
            final(self).spec_refused() == old(self).spec_refused(),
    {
        self.outputs.pop_front()
    }
}

// ---------------------------------------------------------------------------
// Scheduler safety theorems (C1 to C3, S2 and the response rules R1, R2 of
// tools/verification/scheduler/README.md, `properties/SchedulerCore.tla`)
// ---------------------------------------------------------------------------

/// C1 to C3 (depth, window and isolation): every group runs at most `queue_depth`
/// batches, every request has at most `call_window` steps in flight, all on one group whose count
/// of batches covers them, and none without a group.
pub open spec fn spec_sched_s1_safety(s: Scheduler) -> bool {
    &&& forall|g: int| 0 <= g < s.spec_running().len() ==>
        s.spec_running()[g] <= s.spec_budget().queue_depth
    &&& forall|r: RequestId| s.spec_requests_map().dom().contains(r) ==> {
        let entry = s.spec_requests_map()[r];
        &&& entry.2 <= s.spec_budget().call_window
        &&& match entry.1 {
            Some(g) => (g as int) < s.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= s.spec_running()[g as int],
            None => entry.2 == 0,
        }
    }
}

/// C1 to C3 hold in every state the invariant holds in, the initial one among them.
pub proof fn lemma_sched_inv_safety(s: Scheduler)
    requires
        s.inv(),
    ensures
        spec_sched_s1_safety(s),
{
    assert forall|r: RequestId| s.spec_requests_map().dom().contains(r) implies {
        let entry = s.spec_requests_map()[r];
        &&& entry.2 <= s.spec_budget().call_window
        &&& match entry.1 {
            Some(g) => (g as int) < s.spec_running().len()
                && entry.2 >= 1
                && entry.2 <= s.spec_running()[g as int],
            None => entry.2 == 0,
        }
    } by {
        lemma_reqs_dom_index(s.requests@, r);
        let i = choose|i: int| 0 <= i < s.requests@.len() && s.requests@[i].0 == r;
        lemma_reqs_map_at(s.requests@, i);
    };
}

/// Initiation: `Scheduler::new` satisfies C1 to C3.
pub proof fn lemma_sched_init_inv(s: Scheduler, groups: u32, budget: Budget, stall: u32)
    requires
        s.inv(),
        Scheduler::spec_init(s, groups, budget, stall),
    ensures
        spec_sched_s1_safety(s),
{
    lemma_sched_inv_safety(s);
}

/// S2 (the watchdog): an accepted answer resets the count of every ready request it gives a step
/// to, consuming the step the model stated, and moves every ready request it passes over one step
/// closer to `stall`, faulting the schedule once one exceeds it.
pub(crate) proof fn lemma_sched_watchdog(pre: Scheduler, post: Scheduler, step: u64, batches: Seq<Batch>)
    requires
        pre.inv(),
        post.inv(),
        Scheduler::spec_picked_accepted(pre, post, step, batches),
    ensures
        forall|r: RequestId| pre.spec_ready(r) ==> (
            if spec_batches_mention(batches, r) {
                post.spec_requests_map()[r].3 == 0
                && post.spec_requests_map()[r].0 == 0
                && post.spec_requests_map()[r].1.is_some()
                && post.spec_requests_map()[r].2 == pre.spec_requests_map()[r].2 + 1
            } else {
                post.spec_requests_map()[r].3 == spec_sat_inc_u32(pre.spec_requests_map()[r].3)
                && (post.spec_requests_map()[r].3 > pre.spec_stall()
                    ==> Scheduler::spec_step_stalled(pre, batches))
            }
        ),
{
}

/// R2 (a batch ends once): once the end of a group's oldest batch is accepted, the next oldest
/// batch of the group (if any) was launched under a later step, so the same end reported again is
/// refused.
pub(crate) proof fn lemma_sched_finish_once(pre: Scheduler, post: Scheduler, step: u64, group: GroupId)
    requires
        pre.inv(),
        post.inv(),
        pre.spec_finishes_oldest(step, group),
        Scheduler::spec_finished(pre, post, step, group),
    ensures
        !post.spec_finishes_oldest(step, group),
{
    let g = group as int;
    if post.spec_group_steps()[g]@.len() > 0 {
        assert(post.spec_group_steps()[g]@[0] == pre.spec_group_steps()[g]@[1]);
        assert(pre.group_steps@[g]@[0] < pre.group_steps@[g]@[1]);
    }
}

/// R1 (a decision launches once, under its own step): an accepted decision launches under the
/// step it was numbered and numbers every later decision above it, so no two decisions launch
/// under one step; a refused one launches nothing and spends no step. That an answer is of the
/// decision it answers is its picks' brand's (`crate::decision`), so it is not a case here.
pub(crate) proof fn lemma_sched_decision_once(pre: Scheduler, post: Scheduler, batches: Seq<Batch>)
    requires
        pre.inv(),
        Scheduler::spec_decided(pre, post, batches),
    ensures
        post.spec_question() >= pre.spec_question(),
        pre.spec_question() < u64::MAX && pre.spec_batches_valid(batches) ==>
            post.spec_question() == pre.spec_question() + 1,
        !(pre.spec_question() < u64::MAX && pre.spec_batches_valid(batches)) ==>
            post.spec_question() == pre.spec_question(),
{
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

/// Inserting `(pos, unit)` at its sorted index `ins` keeps the table sorted.
proof fn lemma_table_insert_sorted(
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
{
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
}

/// Inserting `(pos, unit)` at index `ins` of a table that stays sorted inserts `pos -> unit`
/// into its map view.
///
/// Both tables' order and map view are hidden: every fact the proof uses about them comes from
/// [`lemma_table_map_at`] and [`lemma_table_dom_index`] at the indices named below. Unfolded,
/// the quadratic order quantifier of both tables and the `choose` of each map view instantiate
/// against every index term of the query, a search whose cost depends on the queries the solver
/// ran before it in the module.
proof fn lemma_table_insert_map(
    old_e: Seq<(Position, Unit)>,
    new_e: Seq<(Position, Unit)>,
    ins: int,
    pos: Position,
    unit: Unit,
)
    requires
        table_sorted(old_e),
        table_sorted(new_e),
        0 <= ins <= old_e.len(),
        new_e =~= old_e.insert(ins, (pos, unit)),
    ensures
        spec_table_map(new_e) =~= spec_table_map(old_e).insert(pos, unit),
{
    hide(table_sorted);
    hide(spec_table_map);
    let n = old_e.len();
    let old_m = spec_table_map(old_e);
    let new_m = spec_table_map(new_e);
    let target = old_m.insert(pos, unit);
    lemma_table_map_at(new_e, ins);
    assert forall|k: Position| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if k != pos {
            if old_m.dom().contains(k) {
                lemma_table_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                // Entry `j` of `old_e` is entry `j` of `new_e` below `ins` and `j + 1` from it on.
                let nj = if j < ins { j } else { j + 1 };
                assert(new_e[nj] == old_e[j]);
                lemma_table_map_at(new_e, nj);
            }
            if new_m.dom().contains(k) {
                lemma_table_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                // `new_e[ins]` holds `pos`, so `j` maps back to `j` or `j - 1` of `old_e`.
                let oj = if j < ins { j } else { j - 1 };
                assert(new_e[j] == old_e[oj]);
                lemma_table_map_at(old_e, oj);
            }
        }
    };
    assert forall|k: Position| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        if k != pos {
            lemma_table_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
            let oj = if j < ins { j } else { j - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_table_map_at(new_e, j);
            lemma_table_map_at(old_e, oj);
        }
    };
    assert(new_m =~= target);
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
                lemma_table_insert_sorted(old(entries)@, entries@, ins as int, pos, unit);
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

    /// The `Stamp` job at `at` is the only job of the log that carries stamp `id`, because
    /// `spec_jobs_wf` keeps stamp ids pairwise distinct across the job log.
    proof fn lemma_stamp_job_unique(pre: Self, at: int, id: StampId, position: Position, unit: Unit)
        requires
            pre.spec_jobs_wf(),
            0 <= at < pre.jobs@.len(),
            pre.jobs@[at] == (ExecutorJob::Stamp { id, position, unit }),
        ensures
            forall|ji: int| 0 <= ji < pre.jobs@.len() ==>
                match #[trigger] pre.jobs@[ji] {
                    ExecutorJob::Stamp { id: other,.. } => other == id ==> ji == at,
                    _ => true,
                },
    {
        assert forall|ji: int| 0 <= ji < pre.jobs@.len() implies
            match #[trigger] pre.jobs@[ji] {
                ExecutorJob::Stamp { id: other,.. } => other == id ==> ji == at,
                _ => true,
            }
        by {
            if ji != at {
                assert(match (pre.jobs@[ji], pre.jobs@[at]) {
                    (ExecutorJob::Stamp { id: id1,.. }, ExecutorJob::Stamp { id: id2,.. }) => id1 != id2,
                    _ => true,
                });
            }
        };
    }

    /// Applying the `Stamp` job at `at` on rank `r_idx` (recording its stamp in the pending entry
    /// `idx`, which is `removed` once every rank has applied the job) preserves `spec_stamps_wf`.
    ///
    /// The proof uses one fact of `spec_jobs_wf`: no other job carries stamp `id`. Its definition
    /// is hidden and that fact is supplied by [`Self::lemma_stamp_job_unique`] instead, because the
    /// pairwise stamp-id quantifier of `spec_jobs_wf` is instantiated for every pair of job terms
    /// and the three nested-quantifier conjuncts proved here create many such terms.
    #[verifier::spinoff_prover]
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
        hide(Executor::spec_jobs_wf);
        Self::lemma_stamp_job_unique(pre, at, id, position, unit);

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


// ---------------------------------------------------------------------------
// A step's answer judged one piece of work at a time
// ---------------------------------------------------------------------------

/// The answers the step's decision accepts ([`Scheduler::judge`]): the answer is valid
/// (`Scheduler::spec_batches_valid`), and every request it names is one the decision lends
/// (`Scheduler::spec_ready`). The decision lends every group with room, which validity already
/// states of each batch.
impl Scheduler {
    pub open spec fn spec_accepted(&self, batches: Seq<Batch>) -> bool {
        &&& self.spec_batches_valid(batches)
        &&& forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==>
                self.spec_ready((#[trigger] batches[bi].work@[wi]).request)
    }
}

/// `trial` is `batches` with `work` appended to the batch of `group` at `bi`: every other batch
/// as it was.
pub open spec fn spec_proposed_at(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
    bi: int,
) -> bool {
    &&& 0 <= bi < batches.len()
    &&& batches[bi].group == group
    &&& trial.len() == batches.len()
    &&& trial[bi].group == group
    &&& trial[bi].work@ == batches[bi].work@.push(work)
    &&& forall|j: int| 0 <= j < batches.len() && j != bi ==> #[trigger] trial[j] == batches[j]
}

/// `trial` is `batches`, none of which is of `group`, followed by a batch of `group` computing
/// `work` alone.
pub open spec fn spec_proposed_new(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> bool {
    &&& forall|j: int| 0 <= j < batches.len() ==> (#[trigger] batches[j]).group != group
    &&& trial.len() == batches.len() + 1
    &&& forall|j: int| 0 <= j < batches.len() ==> #[trigger] trial[j] == batches[j]
    &&& trial[batches.len() as int].group == group
    &&& trial[batches.len() as int].work@ == seq![work]
}

/// `trial` is the step `batches` with `work` added on `group`: appended to the group's batch if
/// the step holds one, else as a batch of its own after the others.
pub open spec fn spec_proposed(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> bool {
    ||| exists|bi: int| spec_proposed_at(batches, trial, group, work, bi)
    ||| spec_proposed_new(batches, trial, group, work)
}

/// One token count more in a batch.
proof fn lemma_batch_tokens_push(work: Seq<Work>, added: Work)
    ensures
        spec_batch_tokens(work.push(added)) == spec_batch_tokens(work) + added.tokens as int,
{
    assert(work.push(added).drop_last() =~= work);
}

/// The step's totals with one piece of work appended to batch `bi`.
proof fn lemma_totals_update(before: Seq<Batch>, after: Seq<Batch>, bi: int, added: Work)
    requires
        before.len() == after.len(),
        0 <= bi < before.len(),
        after[bi].work@ == before[bi].work@.push(added),
        forall|j: int| 0 <= j < before.len() && j != bi ==> #[trigger] after[j] == before[j],
    ensures
        spec_total_tokens(after) == spec_total_tokens(before) + added.tokens as int,
        spec_total_requests(after) == spec_total_requests(before) + 1,
    decreases before.len(),
{
    lemma_batch_tokens_push(before[bi].work@, added);
    if bi == before.len() - 1 {
        assert(after.drop_last() =~= before.drop_last()) by {
            assert forall|j: int| 0 <= j < after.drop_last().len()
                implies after.drop_last()[j] == before.drop_last()[j]
            by {
                assert(after[j] == before[j]);
            };
        };
    } else {
        assert forall|j: int| 0 <= j < before.drop_last().len() && j != bi
            implies #[trigger] after.drop_last()[j] == before.drop_last()[j]
        by {
            assert(after[j] == before[j]);
        };
        lemma_totals_update(before.drop_last(), after.drop_last(), bi, added);
        assert(after.last() == before.last()) by {
            assert(after[before.len() - 1] == before[before.len() - 1]);
        };
    }
}

/// The shape of a step with one piece of work added (`spec_proposed`): where the work stands,
/// that every piece of work of the step keeps its place, group and value, that every other place
/// is one of them, and the step's totals.
proof fn lemma_proposed(
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
) -> (at: (int, int))
    requires
        spec_proposed(batches, trial, group, work),
    ensures
        0 <= at.0 < trial.len(),
        trial[at.0].group == group,
        0 <= at.1 < trial[at.0].work@.len(),
        trial[at.0].work@[at.1] == work,
        at.0 < batches.len() ==> at.1 == batches[at.0].work@.len(),
        at.0 < batches.len() ==> batches[at.0].group == group,
        at.0 >= batches.len() ==> at.0 == batches.len() && at.1 == 0,
        at.0 >= batches.len() ==> forall|j: int| 0 <= j < batches.len() ==>
            (#[trigger] batches[j]).group != group,
        batches.len() <= trial.len() <= batches.len() + 1,
        forall|bi: int| 0 <= bi < batches.len() ==> (#[trigger] trial[bi]).group == batches[bi].group,
        forall|bi: int, wi: int|
            0 <= bi < batches.len() && 0 <= wi < batches[bi].work@.len() ==> {
                &&& wi < trial[bi].work@.len()
                &&& #[trigger] trial[bi].work@[wi] == batches[bi].work@[wi]
            },
        forall|bi: int, wi: int|
            #![trigger trial[bi].work@[wi]]
            0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() ==>
                (bi == at.0 && wi == at.1) || (bi < batches.len() && wi < batches[bi].work@.len()),
        spec_total_tokens(trial) == spec_total_tokens(batches) + work.tokens as int,
        spec_total_requests(trial) == spec_total_requests(batches) + 1,
{
    if exists|bi: int| spec_proposed_at(batches, trial, group, work, bi) {
        let bi = choose|bi: int| spec_proposed_at(batches, trial, group, work, bi);
        lemma_totals_update(batches, trial, bi, work);
        assert forall|j: int| 0 <= j < batches.len() implies (#[trigger] trial[j]).group == batches[j].group by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int, wi: int|
            0 <= j < batches.len() && 0 <= wi < batches[j].work@.len() implies {
                &&& wi < trial[j].work@.len()
                &&& #[trigger] trial[j].work@[wi] == batches[j].work@[wi]
            }
        by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int, wi: int|
            #![trigger trial[j].work@[wi]]
            0 <= j < trial.len() && 0 <= wi < trial[j].work@.len() implies
                (j == bi && wi == batches[bi].work@.len()) || (j < batches.len() && wi < batches[j].work@.len())
        by {
            if j != bi {
                assert(trial[j] == batches[j]);
            }
        };
        (bi, batches[bi].work@.len() as int)
    } else {
        let n = batches.len() as int;
        assert(trial.drop_last() =~= batches) by {
            assert forall|j: int| 0 <= j < batches.len() implies trial.drop_last()[j] == batches[j] by {
                assert(trial[j] == batches[j]);
            };
        };
        assert(trial.last() == trial[n]);
        // A batch of `work` alone computes its tokens.
        lemma_batch_tokens_push(Seq::<Work>::empty(), work);
        assert(Seq::<Work>::empty().push(work) =~= seq![work]);
        assert(spec_batch_tokens(Seq::<Work>::empty()) == 0);
        assert forall|j: int, wi: int|
            #![trigger trial[j].work@[wi]]
            0 <= j < trial.len() && 0 <= wi < trial[j].work@.len() implies
                (j == n && wi == 0) || (j < batches.len() && wi < batches[j].work@.len())
        by {
            if j < n {
                assert(trial[j] == batches[j]);
            }
        };
        assert forall|j: int| 0 <= j < batches.len() implies (#[trigger] trial[j]).group == batches[j].group by {
            assert(trial[j] == batches[j]);
        };
        assert forall|j: int, wi: int|
            0 <= j < batches.len() && 0 <= wi < batches[j].work@.len() implies {
                &&& wi < trial[j].work@.len()
                &&& #[trigger] trial[j].work@[wi] == batches[j].work@[wi]
            }
        by {
            assert(trial[j] == batches[j]);
        };
        (n, 0)
    }
}

// NAME-PENDING: `Refusal` — the refusals of CSP's failures model (Hoare, *Communicating
// Sequential Processes*, 1985): what a process offered a piece of work does not accept.
/// Why the scheduler does not accept one more piece of work of a [`Proposal`]
/// ([`Scheduler::accepts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The step holds no batch of the group, and the group has no room for one: the decision
    /// does not lend it.
    Group(GroupId),
    /// The request is not ready (no tokens waiting, its steps in flight fill its window, or no
    /// room on a group its next step may run on), or the step already names it: the decision
    /// lends no step of it the answer could name.
    Request(RequestId),
    /// The work computes no token.
    Empty(RequestId),
    /// What the step's decision refuses of an answer naming the work: `Pinned`, `BeyondPending`
    /// or `BeyondBudget`.
    Fault(Fault),
}

// NAME-PENDING: `Proposal` — Paxos's proposal (Lamport, "Paxos Made Simple", 2001): a value put
// to the acceptor, which accepts or refuses it.
/// A step's answer formed one piece of work at a time, with the totals and the set of requests
/// it names kept beside its batches, so that [`Scheduler::accepts`] judges one more piece of work
/// in time independent of the step's size and of the number of requests the scheduler holds.
///
/// Its batches are an answer of the step's decision only once the decision accepts them
/// ([`Scheduler::judge`], [`Scheduler::decide`]): a proposal holds what was proposed, whatever the
/// scheduler accepted of it.
#[derive(Debug)]
pub struct Proposal {
    /// One batch per group, in the order the groups were first proposed; a group's work in the
    /// order it was proposed.
    batches: Vec<Batch>,
    /// The requests the batches name.
    named: DenseMap<RequestId, ()>,
    /// The tokens the batches compute (`spec_total_tokens`).
    tokens: u64,
    /// The pieces of work the batches hold (`spec_total_requests`).
    calls: u64,
}

impl Proposal {
    /// The step's batches.
    pub closed spec fn view(&self) -> Seq<Batch> {
        self.batches@
    }

    /// The set of named requests is the set the batches mention, and the totals are the batches'.
    pub closed spec fn wf(&self) -> bool {
        &&& self.named.wf()
        &&& forall|r: RequestId|
            #[trigger] self.named.dom_spec().contains(r) <==> spec_batches_mention(self.batches@, r)
        &&& self.tokens as int == spec_total_tokens(self.batches@)
        &&& self.calls as int == spec_total_requests(self.batches@)
    }

    /// The empty step.
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
            res@ == Seq::<Batch>::empty(),
    {
        let res = Proposal { batches: Vec::new(), named: DenseMap::new(), tokens: 0, calls: 0 };
        proof {
            assert(res.named.dom_spec() =~= Set::<RequestId>::empty()) by {
                assert(res.named.map_view() =~= Map::<RequestId, ()>::empty());
            };
        }
        res
    }

    /// The step's batches.
    pub fn batches(&self) -> (res: &Vec<Batch>)
        ensures
            res@ == self@,
    {
        &self.batches
    }

    /// The index of the step's batch of `group`, if it holds one.
    fn position(&self, group: GroupId) -> (res: Option<usize>)
        ensures
            match res {
                Some(bi) => bi < self@.len() && self@[bi as int].group == group,
                None => forall|j: int| 0 <= j < self@.len() ==> (#[trigger] self@[j]).group != group,
            },
    {
        let mut bi: usize = 0;
        while bi < self.batches.len()
            invariant
                bi <= self.batches@.len(),
                forall|j: int| 0 <= j < bi ==> (#[trigger] self.batches@[j]).group != group,
            decreases self.batches@.len() - bi,
        {
            if self.batches[bi].group == group {
                return Some(bi);
            }
            bi += 1;
        }
        None
    }

    /// Adds `work` on `group` (`spec_proposed`), unless the step already names its request or
    /// its totals would overflow; whether it was added. The scheduler's acceptance is
    /// [`Scheduler::accepts`], asked before.
    pub fn push(&mut self, group: GroupId, work: Work) -> (res: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            res ==> spec_proposed(old(self)@, final(self)@, group, work),
            !res ==> final(self)@ == old(self)@,
            !res ==> spec_batches_mention(old(self)@, work.request)
                || spec_total_tokens(old(self)@) + work.tokens as int > u64::MAX as int
                || spec_total_requests(old(self)@) + 1 > u64::MAX as int,
    {
        if self.named.contains_key(&work.request) {
            return false;
        }
        let tokens = match self.tokens.checked_add(work.tokens as u64) {
            Some(tokens) => tokens,
            None => return false,
        };
        let calls = match self.calls.checked_add(1) {
            Some(calls) => calls,
            None => return false,
        };

        let ghost before = self.batches@;
        let ghost added_work = work;
        let request = work.request;
        match self.position(group) {
            Some(bi) => {
                // Taken out, extended and put back: `Vec` lends no element mutably here.
                let mut batch = vec_replace(&mut self.batches, bi, Batch { group, work: Vec::new() });
                batch.work.push(work);
                let _ = vec_replace(&mut self.batches, bi, batch);
                proof {
                    assert(self.batches@ =~= before.update(bi as int, batch));
                    assert(spec_proposed_at(before, self.batches@, group, added_work, bi as int));
                }
            },
            None => {
                let mut added = Vec::new();
                added.push(work);
                self.batches.push(Batch { group, work: added });
                proof {
                    assert(added@ =~= seq![added_work]);
                    assert(spec_proposed_new(before, self.batches@, group, added_work));
                }
            },
        }
        let ghost named = self.named.dom_spec();
        proof {
            assert(named =~= self.named.map_view().dom());
        }
        self.named.insert(request, ());
        self.tokens = tokens;
        self.calls = calls;

        proof {
            let at = lemma_proposed(before, self.batches@, group, added_work);
            assert forall|r: RequestId|
                #[trigger] self.named.dom_spec().contains(r) <==> spec_batches_mention(self.batches@, r)
            by {
                assert(self.named.dom_spec() =~= self.named.map_view().dom());
                if spec_batches_mention(self.batches@, r) {
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < self.batches@.len()
                        && 0 <= wi < self.batches@[bi].work@.len()
                        && self.batches@[bi].work@[wi].request == r;
                    let _ = self.batches@[bi].work@[wi];
                    if !(bi == at.0 && wi == at.1) {
                        assert(before[bi].work@[wi] == self.batches@[bi].work@[wi]);
                        assert(spec_batches_mention(before, r));
                    }
                }
                if r != request && named.contains(r) {
                    let (bi, wi) = choose|bi: int, wi: int|
                        0 <= bi < before.len()
                        && 0 <= wi < before[bi].work@.len()
                        && before[bi].work@[wi].request == r;
                    assert(self.batches@[bi].work@[wi] == before[bi].work@[wi]);
                }
                if r == request {
                    assert(self.batches@[at.0].work@[at.1].request == r);
                }
            };
        }
        true
    }
}

impl Scheduler {
    // NAME-PENDING: `Scheduler::accepts` — the acceptor's accept of Paxos (Lamport 2001).
    /// Whether the step's decision accepts the answer `proposal` holds with `work` added on
    /// `group` (`spec_proposed`), changing nothing, in time logarithmic in the requests the
    /// scheduler holds and linear only in the groups the proposal names.
    ///
    /// Relative to the proposal: when the decision accepts the proposal as it stands, the answer
    /// is exactly whether it accepts the proposal with the work added ([`Scheduler::judge`] of
    /// that answer); a refusal is a refusal whatever the proposal holds. The refusals are judged
    /// in the order `judge` meets them: the group, the request, the token count, then `Pinned`,
    /// `BeyondPending` and `BeyondBudget`.
    ///
    /// # Errors
    ///
    /// Why the work is not accepted ([`Refusal`]).
    pub fn accepts(&self, proposal: &Proposal, group: GroupId, work: &Work) -> (res: Result<(), Refusal>)
        requires
            self.inv(),
            proposal.wf(),
        ensures
            forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work) ==> {
                &&& res.is_err() ==> !self.spec_accepted(trial)
                &&& (res.is_ok() && self.spec_accepted(proposal@)) ==> self.spec_accepted(trial)
            },
    {
        let held = proposal.position(group);
        if held.is_none() && !self.has_room(Some(group)) {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    assert(!self.spec_group_free(trial[at.0].group));
                };
            }
            return Err(Refusal::Group(group));
        }

        let request = work.request;
        let named = proposal.named.contains_key(&request);
        if !self.is_ready(request) || named {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                    if named {
                        // The request stands at its place in the proposal and at the new one.
                        let (bi, wi) = choose|bi: int, wi: int|
                            0 <= bi < proposal@.len()
                            && 0 <= wi < proposal@[bi].work@.len()
                            && proposal@[bi].work@[wi].request == request;
                        assert(trial[bi].work@[wi] == proposal@[bi].work@[wi]);
                        assert(bi != at.0 || wi != at.1);
                    }
                };
            }
            return Err(Refusal::Request(request));
        }
        if work.tokens == 0 {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Empty(request));
        }

        let idx = self.index_of(request, 0);
        let record = &self.requests[idx].1;
        let pinned = match record.group {
            Some(on) => on != group,
            None => false,
        };
        if pinned {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Fault(Fault::Pinned { request, group }));
        }
        if work.tokens > record.pending {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let at = lemma_proposed(proposal@, trial, group, *work);
                    let _ = trial[at.0].work@[at.1];
                };
            }
            return Err(Refusal::Fault(Fault::BeyondPending {
                request,
                tokens: work.tokens,
                pending: record.pending,
            }));
        }
        let within = match proposal.tokens.checked_add(work.tokens as u64) {
            Some(tokens) => tokens <= self.budget.tokens as u64
                && proposal.calls < self.budget.requests as u64,
            None => false,
        };
        if !within {
            proof {
                assert forall|trial: Seq<Batch>| #[trigger] spec_proposed(proposal@, trial, group, *work)
                    implies !self.spec_accepted(trial)
                by {
                    let _ = lemma_proposed(proposal@, trial, group, *work);
                };
            }
            return Err(Refusal::Fault(Fault::BeyondBudget));
        }

        proof {
            assert forall|trial: Seq<Batch>|
                #[trigger] spec_proposed(proposal@, trial, group, *work) && self.spec_accepted(proposal@)
                implies self.spec_accepted(trial)
            by {
                lemma_accepted_added(self, proposal@, trial, group, *work, held);
            };
        }
        Ok(())
    }
}

/// The step `batches` the scheduler accepts, with `work` added on `group` as
/// [`Scheduler::accepts`] found it may be: the step it accepts.
proof fn lemma_accepted_added(
    s: &Scheduler,
    batches: Seq<Batch>,
    trial: Seq<Batch>,
    group: GroupId,
    work: Work,
    held: Option<usize>,
)
    requires
        s.inv(),
        spec_proposed(batches, trial, group, work),
        s.spec_accepted(batches),
        match held {
            Some(bi) => bi < batches.len() && batches[bi as int].group == group,
            None => forall|j: int| 0 <= j < batches.len() ==> (#[trigger] batches[j]).group != group,
        },
        held.is_none() ==> s.spec_group_free(group),
        s.spec_ready(work.request),
        !spec_batches_mention(batches, work.request),
        work.tokens >= 1,
        match s.spec_requests_map()[work.request].1 {
            None => true,
            Some(on) => on == group,
        },
        work.tokens <= s.spec_requests_map()[work.request].0,
        spec_total_tokens(batches) + work.tokens as int <= s.spec_budget().tokens as int,
        spec_total_requests(batches) + 1 <= s.spec_budget().requests as int,
    ensures
        s.spec_accepted(trial),
{
    let at = lemma_proposed(batches, trial, group, work);
    // The batch of `group` the proposal held is free: the decision accepted it.
    if at.0 < batches.len() {
        assert(s.spec_group_free(batches[at.0].group));
    }
    assert forall|bi: int| 0 <= bi < trial.len() implies s.spec_group_free(trial[bi].group) by {
        if bi < batches.len() {
            assert(trial[bi].group == batches[bi].group);
        }
    };
    assert forall|bi: int, bj: int|
        0 <= bi < trial.len() && 0 <= bj < trial.len() && bi != bj implies
            trial[bi].group != trial[bj].group
    by {
        if bi < batches.len() {
            assert(trial[bi].group == batches[bi].group);
        }
        if bj < batches.len() {
            assert(trial[bj].group == batches[bj].group);
        }
        if bi >= batches.len() {
            assert(batches[bj].group != group);
        }
        if bj >= batches.len() {
            assert(batches[bi].group != group);
        }
    };
    assert forall|bi: int, wi: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() implies {
            let w = #[trigger] trial[bi].work@[wi];
            &&& s.spec_requests_map().dom().contains(w.request)
            &&& s.spec_requests_map()[w.request].2 < s.spec_budget().call_window
            &&& match s.spec_requests_map()[w.request].1 {
                None => true,
                Some(rg) => rg == trial[bi].group,
            }
            &&& w.tokens >= 1
            &&& w.tokens <= s.spec_requests_map()[w.request].0
            &&& s.spec_ready(w.request)
        }
    by {
        if !(bi == at.0 && wi == at.1) {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
            assert(trial[bi].group == batches[bi].group);
            let _ = batches[bi].work@[wi];
        }
    };
    assert forall|bi: int, wi: int, bj: int, wj: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len()
        && 0 <= bj < trial.len() && 0 <= wj < trial[bj].work@.len()
        && (bi != bj || wi != wj) implies
            trial[bi].work@[wi].request != trial[bj].work@[wj].request
    by {
        let _ = trial[bi].work@[wi];
        let _ = trial[bj].work@[wj];
        let a_new = bi == at.0 && wi == at.1;
        let b_new = bj == at.0 && wj == at.1;
        if !a_new {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
        }
        if !b_new {
            assert(trial[bj].work@[wj] == batches[bj].work@[wj]);
        }
        if a_new && !b_new {
            let _ = batches[bj].work@[wj];
        }
        if b_new && !a_new {
            let _ = batches[bi].work@[wi];
        }
        if !a_new && !b_new {
            let _ = batches[bi].work@[wi];
            let _ = batches[bj].work@[wj];
        }
    };
    assert forall|bi: int, wi: int|
        0 <= bi < trial.len() && 0 <= wi < trial[bi].work@.len() implies
            s.spec_ready((#[trigger] trial[bi].work@[wi]).request)
    by {
        if !(bi == at.0 && wi == at.1) {
            assert(trial[bi].work@[wi] == batches[bi].work@[wi]);
            let _ = batches[bi].work@[wi];
        }
    };
}


} // verus!

impl Default for Proposal {
    /// The empty step ([`Proposal::new`]).
    fn default() -> Self {
        Self::new()
    }
}

/// An answer of the step's decision: each batch's group, and the requests it computes with their
/// tokens, every one a pick of the decision.
type Answer<'s> = Vec<(Pick<'s, GroupId>, Vec<(Pick<'s, RequestId>, NonZeroU32)>)>;

// The step's decision. It is outside `verus!` because what makes the precondition of `apply` and
// `check` hold is the decision's brand, and Verus erases lifetimes: `answered` turns an answer
// made of picks of `self.candidates()` back into the requests and groups they name (`Brand::index`
// gives each pick's index, its `spec_index`), and the compiler admits no other answer.
//
// - Every group of the answer is one `candidates` lent, so it has room for a batch; its pick is
//   not `Copy` and splitting the candidates gave one pick per group, so no group is named twice.
// - Every request of the answer is one `candidates` lent, so it is ready: active, with a step to
//   spare in its window; for the same reason no request is named twice.
// - Every count of tokens is a `NonZeroU32`.
// - Nothing changes the scheduler between `candidates` and `apply`: `decide` holds it exclusively,
//   `answered` borrows it shared, and the answer's function cannot reach it.
//
// That is `spec_batches_formed`, so `apply` and `check` judge only what no type states.
impl Scheduler {
    // NAME-PENDING: `Scheduler::decide`.
    /// Lends the step's decision to `decide`, the schedule mounted at the scheduler's decision
    /// point: the ready requests and the groups with room ([`Scheduler::candidates`]), as the
    /// candidates of one decision. Its answer, made of picks of them, is applied under the next
    /// step: the scheduler refuses it whole with a fault (`Pinned`, `BeyondPending`,
    /// `BeyondBudget`), or judges the step with the watchdog and gives one [`Launch`] per
    /// non-empty batch.
    pub fn decide<F>(&mut self, decide: F)
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let batches = self.answered(decide);
        self.apply(batches);
    }

    // NAME-PENDING: `Scheduler::judge`.
    /// Whether the scheduler accepts the answer `decide` gives to the step's decision, changing
    /// nothing: what [`Scheduler::decide`] would refuse, it returns as the fault.
    ///
    /// # Errors
    ///
    /// The first fault of the answer, in the order it lists its work.
    pub fn judge<F>(&self, decide: F) -> Result<(), Fault>
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let batches = self.answered(decide);
        self.check(&batches)
    }

    /// The batches `decide` answers the step's decision with, each pick read back as the request
    /// or group it names.
    pub(crate) fn answered<F>(&self, decide: F) -> Vec<Batch>
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let (requests, groups) = self.candidates();

        Brand::new(|brand| {
            let answer = decide(brand.lend(requests.clone()), brand.lend(groups.clone()));
            answer
                .into_iter()
                .map(|(group, work)| Batch {
                    group: groups[brand.index(group)],
                    work: work
                        .into_iter()
                        .map(|(request, tokens)| Work {
                            request: requests[brand.index(request)],
                            tokens: tokens.get(),
                        })
                        .collect(),
                })
                .collect()
        })
    }
}

// Plain-Rust diagnostic checks formatting human-readable messages (outside `verus!`, zero `external_body`).
impl Scheduler {
    /// Structural invariant check verified after every transition.
    ///
    /// # Errors
    ///
    /// Describes the first invariant violation detected.
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.running.len() != self.group_batches.len()
            || self.running.len() != self.group_steps.len()
        {
            return Err(format!(
                "running len {} != group_batches len {} or group_steps len {}",
                self.running.len(),
                self.group_batches.len(),
                self.group_steps.len()
            ));
        }
        for (g, ((&cnt, queue), steps)) in self
            .running
            .iter()
            .zip(&self.group_batches)
            .zip(&self.group_steps)
            .enumerate()
        {
            if cnt > self.budget.queue_depth {
                return Err(format!(
                    "group {g} in-flight {cnt} exceeds queue_depth {}",
                    self.budget.queue_depth
                ));
            }
            if queue.len() != cnt as usize || steps.len() != cnt as usize {
                return Err(format!(
                    "group {g} queue len {} or steps len {} != running count {cnt}",
                    queue.len(),
                    steps.len()
                ));
            }
            if steps.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(format!("group {g} steps {steps:?} do not ascend"));
            }
            if steps.iter().any(|&step| step >= self.step) {
                return Err(format!(
                    "group {g} steps {steps:?} reach the next decision's step {}",
                    self.step
                ));
            }
        }
        for (id, req) in &self.requests {
            if req.in_flight > self.budget.call_window {
                return Err(format!(
                    "request {id} in_flight {} exceeds call_window {}",
                    req.in_flight, self.budget.call_window
                ));
            }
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

/// The scheduler's state as `Scheduler.tla` names it, and the reports a recorded trace states, for
/// replaying traces and checking them against the model. Verification builds only: a serving
/// backend reports the end of a batch only by consuming the [`Launch`] it answers, and reads the
/// scheduler only through its public queries.
#[cfg(any(test, feature = "verification"))]
pub mod recorded {
    use super::*;

    /// A report of the end of the batch step `step` launched on `group`, whether or not that
    /// batch launched or is the group's oldest in flight (`Finish`, `FinishStale`).
    pub fn finished(step: u64, group: GroupId) -> Input {
        Input::Finished(Finished { step, group })
    }

    /// Every request the scheduler holds, ascending by id: the positions stated for its next step
    /// (`pending`), the group its steps in flight run on (`group`), their number (`inflight`),
    /// and the steps in a row it was ready and passed over (`idle`, not capped).
    pub fn requests(scheduler: &Scheduler) -> Vec<(RequestId, u32, Option<GroupId>, u32, u32)> {
        scheduler
            .requests
            .iter()
            .map(|(id, r)| (*id, r.pending, r.group, r.in_flight, r.idle))
            .collect()
    }

    /// Each group's batches in flight, oldest first: the step that launched each and the
    /// requests it names that the scheduler has not dropped (`queue`).
    pub fn queues(scheduler: &Scheduler) -> Vec<Vec<(u64, Vec<RequestId>)>> {
        scheduler
            .group_steps
            .iter()
            .zip(&scheduler.group_batches)
            .map(|(steps, batches)| steps.iter().copied().zip(batches.iter().cloned()).collect())
            .collect()
    }

    /// The step the next decision launches under (`step`).
    pub fn step(scheduler: &Scheduler) -> u64 {
        scheduler.step
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::recorded::finished;
    use super::*;
    use crate::harness;
    use crate::machine::{drain, replay};
    use crate::registry::Registry;

    /// The answer that computes, on each group `plan` names, the requests it lists with their
    /// tokens. Every group and request it names is one the decision lends.
    fn named<'s>(
        requests: Candidates<'s, RequestId>,
        groups: Candidates<'s, GroupId>,
        plan: &[(GroupId, &[(RequestId, u32)])],
    ) -> Answer<'s> {
        let mut requests: BTreeMap<RequestId, Pick<'s, RequestId>> = requests
            .split()
            .into_iter()
            .map(|(pick, id)| (id, pick))
            .collect();
        let mut groups: BTreeMap<GroupId, Pick<'s, GroupId>> = groups
            .split()
            .into_iter()
            .map(|(pick, id)| (id, pick))
            .collect();

        plan.iter()
            .map(|(group, work)| {
                let group = groups.remove(group).expect("the decision lends the group");
                let work = work
                    .iter()
                    .map(|&(request, tokens)| {
                        let pick = requests.remove(&request).expect("the decision lends it");
                        (pick, NonZeroU32::new(tokens).expect("a token"))
                    })
                    .collect();
                (group, work)
            })
            .collect()
    }

    /// The answer that computes on the first group the decision lends, if `group`, the lent
    /// requests at the distinct positions `work` lists, each with its tokens.
    fn positional<'s>(
        requests: Candidates<'s, RequestId>,
        groups: Candidates<'s, GroupId>,
        group: bool,
        work: &[(usize, NonZeroU32)],
    ) -> Answer<'s> {
        let Some((first, _)) = groups.split().into_iter().next().filter(|_| group) else {
            return Vec::new();
        };
        let mut picks: Vec<Option<Pick<'s, RequestId>>> = requests
            .split()
            .into_iter()
            .map(|(pick, _)| Some(pick))
            .collect();
        let work = work
            .iter()
            .map(|&(position, tokens)| (picks[position].take().expect("distinct"), tokens))
            .collect();
        vec![(first, work)]
    }

    /// Two requests on one group, the model stating two tokens for request 1's next step and one
    /// for request 2's.
    fn two_requests() -> Scheduler {
        let budget = Budget {
            tokens: 2,
            requests: 2,
            queue_depth: 1,
            call_window: 1,
        };
        let mut scheduler = Scheduler::new(1, budget, 2);

        scheduler.take(Input::Demand {
            request: 1,
            pending: 2,
        });
        scheduler.take(Input::Demand {
            request: 2,
            pending: 1,
        });
        assert!(drain(&mut scheduler).is_empty());

        scheduler
    }

    /// Every answer a schedule can give the decision of [`two_requests`] (requests 1 and 2 lent
    /// at positions 0 and 1, group 0 lent): no batch, or a batch of group 0 computing up to two
    /// distinct requests of one to three tokens each.
    fn every_answer() -> Vec<(bool, Vec<(usize, NonZeroU32)>)> {
        let counts: Vec<NonZeroU32> = (1..=3).filter_map(NonZeroU32::new).collect();
        let mut works = vec![Vec::new()];
        for first in 0..2 {
            for &tokens in &counts {
                works.push(vec![(first, tokens)]);
                for &others in &counts {
                    works.push(vec![(first, tokens), (1 - first, others)]);
                }
            }
        }

        let mut answers = vec![(false, Vec::new())];
        answers.extend(works.into_iter().map(|work| (true, work)));
        answers
    }

    /// The step's decision of `batches` as a schedule answering it with picks would meet it: `Ok`
    /// when it accepts them, `Err(None)` when the decision lends no group, request or token count
    /// it names, else the fault it refuses them with.
    fn decided(scheduler: &Scheduler, batches: &[Batch]) -> Result<(), Option<Fault>> {
        let mut unlent = false;
        let judged = scheduler.judge(|requests, groups| {
            let mut requests: BTreeMap<RequestId, Pick<'_, RequestId>> = requests
                .split()
                .into_iter()
                .map(|(pick, id)| (id, pick))
                .collect();
            let mut groups: BTreeMap<GroupId, Pick<'_, GroupId>> = groups
                .split()
                .into_iter()
                .map(|(pick, id)| (id, pick))
                .collect();

            let mut answer = Vec::new();
            for batch in batches {
                let Some(group) = groups.remove(&batch.group) else {
                    unlent = true;
                    return Vec::new();
                };
                let mut work = Vec::new();
                for entry in &batch.work {
                    let (Some(request), Some(tokens)) = (
                        requests.remove(&entry.request),
                        NonZeroU32::new(entry.tokens),
                    ) else {
                        unlent = true;
                        return Vec::new();
                    };
                    work.push((request, tokens));
                }
                answer.push((group, work));
            }
            answer
        });
        if unlent {
            Err(None)
        } else {
            judged.map_err(Some)
        }
    }

    /// `batches` with `work` added on `group`: appended to the group's batch, or a batch of its
    /// own after the others.
    fn added(batches: &[Batch], group: GroupId, work: Work) -> Vec<Batch> {
        let mut trial = batches.to_vec();
        match trial.iter_mut().find(|batch| batch.group == group) {
            Some(batch) => batch.work.push(work),
            None => trial.push(Batch {
                group,
                work: vec![work],
            }),
        }
        trial
    }

    /// From `proposal`, every piece of work over `groups`, `requests` and token counts up to 3:
    /// `accepts` answers what the step's decision answers of the proposal with it added, and each
    /// accepted one is followed further.
    fn follow(
        scheduler: &Scheduler,
        proposal: &Proposal,
        groups: &[GroupId],
        requests: &[RequestId],
    ) -> usize {
        let mut judged = 0;
        for &group in groups {
            for &request in requests {
                for tokens in 0..=3 {
                    let work = Work { request, tokens };
                    let trial = added(proposal.batches(), group, work.clone());
                    let accepted = scheduler.accepts(proposal, group, &work);

                    match (&accepted, decided(scheduler, &trial)) {
                        (Ok(()), Ok(()))
                        | (
                            Err(Refusal::Group(_) | Refusal::Request(_) | Refusal::Empty(_)),
                            Err(None),
                        ) => {}
                        (Err(Refusal::Fault(fault)), Err(Some(decided))) => {
                            assert_eq!(*fault, decided)
                        }
                        (accepted, decided) => panic!(
                            "work {work:?} on group {group} beside {:?}: accepts {accepted:?}, the decision {decided:?}",
                            proposal.batches()
                        ),
                    }
                    judged += 1;

                    if accepted.is_ok() {
                        let mut next = Proposal::new();
                        for batch in proposal.batches() {
                            for work in &batch.work {
                                assert!(next.push(batch.group, work.clone()));
                            }
                        }
                        assert!(next.push(group, work));
                        assert_eq!(next.batches(), &trial);
                        judged += follow(scheduler, &next, groups, requests);
                    }
                }
            }
        }
        judged
    }

    /// A step formed one piece of work at a time is judged as the step's decision judges the
    /// whole step: over two groups, a request pinned to group 1 by a step in flight, a request
    /// with no tokens waiting and one the scheduler does not hold, every piece of work `accepts`
    /// accepts or refuses beside every proposal it accepted is what the decision accepts or
    /// refuses of the step with it added, with the same fault.
    #[test]
    fn a_step_formed_call_by_call_is_judged_as_the_whole_step() {
        let budget = Budget {
            tokens: 5,
            requests: 3,
            queue_depth: 2,
            call_window: 2,
        };
        let mut scheduler = Scheduler::new(2, budget, u32::MAX);
        for (request, pending) in [(1, 2), (2, 1), (3, 1), (4, 0)] {
            scheduler.take(Input::Demand { request, pending });
        }
        scheduler.decide(|requests, groups| named(requests, groups, &[(1, &[(3, 1)])]));
        assert!(matches!(
            drain(&mut scheduler).as_slice(),
            [Output::Launch(_)]
        ));
        scheduler.take(Input::Demand {
            request: 3,
            pending: 2,
        });
        assert!(drain(&mut scheduler).is_empty());

        let judged = follow(&scheduler, &Proposal::new(), &[0, 1, 2], &[1, 2, 3, 4, 5]);
        assert!(judged > 1000, "the walk judged {judged} pieces of work");
    }

    #[test]
    fn whatever_a_schedule_answers_the_step_is_legal_or_refused_whole() {
        let start = two_requests();
        assert_eq!(start.candidates(), (vec![1, 2], vec![0]));
        let (mut accepted, mut refused) = (0, 0);

        for (group, work) in every_answer() {
            let judged = start.judge(|requests, groups| positional(requests, groups, group, &work));
            let mut scheduler = two_requests();
            scheduler.decide(|requests, groups| positional(requests, groups, group, &work));
            let outputs = drain(&mut scheduler);
            assert!(scheduler.check_invariants().is_ok());

            if judged.is_err() {
                // The refusal is the only output, and the next decision sees the state the
                // refused one saw.
                assert!(matches!(outputs.as_slice(), [Output::Fault(_)]));
                assert_eq!(scheduler, start);
                refused += 1;
                continue;
            }

            let mut tokens = 0;
            let mut requests = BTreeSet::new();
            for output in &outputs {
                let Output::Launch(launch) = output else {
                    panic!("an accepted first answer launches and faults nothing: {output:?}");
                };

                assert_eq!(launch.step(), 0);
                assert_eq!(launch.group(), 0);
                for work in &launch.batch().work {
                    let pending = if work.request == 1 { 2 } else { 1 };

                    assert!((1..=pending).contains(&work.tokens));
                    assert!(requests.insert(work.request));
                    assert_eq!(scheduler.pending(work.request), Some(0));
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

        // The schedule in effect answers no work, decision after decision, while both requests
        // are ready and the group is free.
        for now in 1..=3 {
            scheduler.decide(|requests, groups| named(requests, groups, &[]));
            scheduler.take(Input::Tick { now });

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
        assert_eq!(scheduler.now(), 3);

        // The requests lost nothing: the schedule it covered answers the next decision.
        scheduler.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 1), (2, 1)])]));

        assert!(matches!(
            drain(&mut scheduler).as_slice(),
            [Output::Launch(_)]
        ));
    }

    #[test]
    fn a_report_the_scheduler_did_not_ask_for_changes_nothing() {
        let mut scheduler = two_requests();

        // The end of a batch that never launched: a backend that took a timeout for an end.
        scheduler.take(finished(0, 0));
        assert_eq!(scheduler.refusals(), 1);
        assert!(drain(&mut scheduler).is_empty());
        assert!(scheduler.is_ready(1) && scheduler.is_ready(2));

        // A decision launches under its own step, and its launch ends only by that step's report.
        scheduler.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 1)])]));
        assert!(matches!(
            drain(&mut scheduler).as_slice(),
            [Output::Launch(launch)] if launch.step() == 0
        ));

        scheduler.take(finished(1, 0));
        assert_eq!(scheduler.refusals(), 2);
        assert!(!scheduler.is_ready(1));

        // The end of the launched batch frees the group: request 2 is ready. Request 1 consumed
        // its stated step and waits for the model's next.
        scheduler.take(finished(0, 0));
        assert_eq!(scheduler.refusals(), 2);
        assert!(!scheduler.is_ready(1));
        assert!(scheduler.is_ready(2));
        assert_eq!(scheduler.candidates(), (vec![2], vec![0]));

        scheduler.take(Input::Demand {
            request: 1,
            pending: 1,
        });
        assert!(scheduler.is_ready(1));
        assert!(drain(&mut scheduler).is_empty());

        // An end already accepted is refused when reported again.
        scheduler.take(finished(0, 0));
        assert_eq!(scheduler.refusals(), 3);
        assert!(scheduler.check_invariants().is_ok());
    }

    #[test]
    fn a_recorded_run_replays_to_the_same_outputs() {
        let budget = Budget {
            tokens: 2,
            requests: 2,
            queue_depth: 1,
            call_window: 1,
        };
        // Request 1 has two tokens stated; a decision asking three is refused whole and spends
        // no step, and one asking two launches under step 0.
        let started = || {
            let mut scheduler = Scheduler::new(1, budget, 2);
            scheduler.take(Input::Demand {
                request: 1,
                pending: 2,
            });
            scheduler
        };
        let mut scheduler = started();
        scheduler.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 3)])]));
        assert_eq!(
            drain(&mut scheduler),
            [Output::Fault(Fault::BeyondPending {
                request: 1,
                tokens: 3,
                pending: 2
            })]
        );
        let launched = |scheduler: &mut Scheduler| {
            scheduler.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
            drain(scheduler)
        };
        assert_eq!(
            launched(&mut scheduler),
            [Output::Launch(Launch {
                step: 0,
                batch: Batch {
                    group: 0,
                    work: vec![Work {
                        request: 1,
                        tokens: 2
                    }]
                }
            })]
        );

        // The inputs after the decision replay to the outputs they gave.
        let inputs = || {
            vec![
                Input::Tick { now: 1 },
                finished(0, 0),
                Input::Demand {
                    request: 1,
                    pending: 1,
                },
            ]
        };
        let replaying = || {
            let mut scheduler = started();
            launched(&mut scheduler);
            scheduler
        };
        let recorded = || -> Vec<Vec<Output>> {
            let mut scheduler = replaying();
            inputs()
                .into_iter()
                .map(|input| {
                    scheduler.take(input);
                    drain(&mut scheduler)
                })
                .collect()
        };
        let trace = inputs().into_iter().zip(recorded());
        assert_eq!(replay(&mut replaying(), trace), Ok(()));

        // A trace whose recorded output the machine does not give is reported at its input.
        let mut outputs = recorded();
        outputs[1].push(Output::Fault(Fault::BeyondBudget));
        let trace = inputs().into_iter().zip(outputs);
        assert_eq!(replay(&mut replaying(), trace), Err(1));
    }

    #[test]
    fn a_request_waits_for_its_window_and_for_the_model_to_state_its_next_step() {
        let budget = Budget {
            tokens: 4,
            requests: 2,
            queue_depth: 2,
            call_window: 1,
        };
        let mut scheduler = Scheduler::new(1, budget, 4);

        scheduler.take(Input::Demand {
            request: 1,
            pending: 3,
        });
        assert_eq!(scheduler.candidates(), (vec![1], vec![0]));

        // A chunk of the stated step launches; the launch consumes the statement whole.
        scheduler.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
        assert!(matches!(
            drain(&mut scheduler).as_slice(),
            [Output::Launch(_)]
        ));
        assert_eq!(scheduler.pending(1), Some(0));
        assert!(!scheduler.is_ready(1));

        // The model states the next step while the first is in flight, but the request's window
        // holds one step: the decision does not lend it until the first lands.
        scheduler.take(Input::Demand {
            request: 1,
            pending: 1,
        });
        scheduler.take(Input::Tick { now: 1 });
        assert!(!scheduler.is_ready(1));
        assert_eq!(scheduler.candidates(), (vec![], vec![0]));

        scheduler.take(finished(0, 0));
        assert!(scheduler.is_ready(1));
        assert_eq!(scheduler.candidates(), (vec![1], vec![0]));
        assert!(scheduler.check_invariants().is_ok());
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
                call_window: 2,
            },
            4,
        );
        sched.take(Input::Demand {
            request: 1,
            pending: 4,
        });
        sched.take(Input::Demand {
            request: 2,
            pending: 2,
        });
        assert!(drain(&mut sched).is_empty());

        // Batch of step 0 on group 0: request 1 (2 tokens).
        sched.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 2)])]));
        assert!(matches!(drain(&mut sched).as_slice(), [Output::Launch(_)]));
        assert_eq!(sched.group_in_flight(0), 1);
        assert_eq!(sched.request_in_flight(1), 1);
        assert!(sched.check_invariants().is_ok());

        // The model states request 1's next step while its first is in flight: it is lent again.
        sched.take(Input::Demand {
            request: 1,
            pending: 2,
        });
        assert_eq!(sched.candidates(), (vec![1, 2], vec![0, 1]));

        // Single-writer isolation refuses request 1 on group 1 while in flight on group 0.
        sched.decide(|requests, groups| named(requests, groups, &[(1, &[(1, 1)])]));
        assert_eq!(
            drain(&mut sched),
            [Output::Fault(Fault::Pinned {
                request: 1,
                group: 1
            })]
        );

        // Batch of step 1 pipelined on group 0: request 1 (2 tokens) and request 2 (2 tokens).
        sched.decide(|requests, groups| named(requests, groups, &[(0, &[(1, 2), (2, 2)])]));
        assert!(matches!(
            drain(&mut sched).as_slice(),
            [Output::Launch(launch)] if launch.step() == 1
        ));
        assert_eq!(sched.group_in_flight(0), 2);
        assert_eq!(sched.request_in_flight(1), 2);
        assert_eq!(sched.request_in_flight(2), 1);
        assert!(sched.check_invariants().is_ok());

        // A third request is ready on group 1. Group 0 is full and is not lent; request 2, whose
        // step runs on the full group 0, is not lent either.
        sched.take(Input::Demand {
            request: 3,
            pending: 1,
        });
        sched.take(Input::Demand {
            request: 2,
            pending: 1,
        });
        assert_eq!(sched.candidates(), (vec![3], vec![1]));

        // The end of step 1's batch is refused while step 0's runs ahead of it on group 0.
        sched.take(finished(1, 0));
        assert_eq!(sched.refusals(), 1);
        assert_eq!(sched.group_in_flight(0), 2);

        // Step 0's end leaves step 1's batch: request 1 has one step in flight, request 2 one.
        sched.take(finished(0, 0));
        assert!(drain(&mut sched).is_empty());
        assert_eq!(sched.group_in_flight(0), 1);
        assert_eq!(sched.request_in_flight(1), 1);
        assert_eq!(sched.request_in_flight(2), 1);
        assert!(sched.check_invariants().is_ok());

        // Step 1's end leaves nothing in flight; the requests keep their records.
        sched.take(finished(1, 0));
        assert_eq!(sched.group_in_flight(0), 0);
        assert_eq!(sched.request_in_flight(1), 0);
        assert_eq!(sched.request_in_flight(2), 0);
        assert_eq!(sched.pending(1), Some(0));
        assert!(sched.check_invariants().is_ok());

        // A drop while in flight strips the request from its batch, so a re-registration under
        // the same id starts clean and the batch's end touches it not.
        sched.decide(|requests, groups| named(requests, groups, &[(1, &[(3, 1)])]));
        assert!(matches!(
            drain(&mut sched).as_slice(),
            [Output::Launch(launch)] if launch.step() == 2
        ));
        sched.take(Input::Dropped { request: 3 });
        assert_eq!(sched.pending(3), None);
        sched.take(Input::Demand {
            request: 3,
            pending: 3,
        });
        sched.take(finished(2, 1));
        assert_eq!(sched.group_in_flight(1), 0);
        assert_eq!(sched.request_in_flight(3), 0);
        assert_eq!(sched.pending(3), Some(3));
        assert_eq!(sched.refusals(), 1);
        assert!(sched.check_invariants().is_ok());
    }
}
