//! The scheduler and the executor: the bookkeeping of the step loop.
//!
//! Each step the scheduler lends the schedule package in effect the step's decision
//! ([`Scheduler::dispatch`], answered by `Schedule::pick`): the requests that are ready and the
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
//! use hlse_core::scheduler::{Batch, Launch};
//! let forged = Launch { step: 0, batch: Batch { group: 0, work: Vec::new() } };
//! ```
//!
//! Nor does one that answers the step's decision with a pick of a decision of its own (rustc
//! reports that the pick's lifetime may not live long enough, an error without a code):
//!
//! ```compile_fail
//! use hlse_core::Machine;
//! use hlse_core::decision::Brand;
//! use hlse_core::scheduler::{Budget, Input, Scheduler};
//!
//! let budget = Budget { tokens: 1, requests: 1, queue_depth: 1, call_window: 1 };
//! let mut scheduler = Scheduler::new(1, budget, 2);
//! scheduler.take(Input::Demand { request: 1, pending: 1 });
//! Brand::new(|own| {
//!     let (group, _) = own.lend(vec![0_u32]).split().remove(0);
//!     scheduler.dispatch(|_requests, _groups| vec![(group, Vec::new())]);
//! });
//! ```
//!
//! Nor does one that launches an accepted batch twice:
//!
//! ```compile_fail,E0382
//! use std::num::NonZeroU32;
//! use hlse_core::Machine;
//! use hlse_core::scheduler::{Budget, Input, Output, Scheduler};
//!
//! fn submit(_: hlse_core::scheduler::Launch) {}
//!
//! let budget = Budget { tokens: 1, requests: 1, queue_depth: 1, call_window: 1 };
//! let mut scheduler = Scheduler::new(1, budget, 2);
//! scheduler.take(Input::Demand { request: 1, pending: 1 });
//! scheduler.dispatch(|requests, groups| {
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
//! use hlse_core::decision::{Candidates, Pick};
//! use hlse_core::Machine;
//! use hlse_core::machine::{Backend, run};
//! use hlse_core::scheduler::{Batch, Budget, Input, Output, Scheduler};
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
//! scheduler.dispatch(all);
//!
//! let mut ranks = Ranks { events: VecDeque::new(), launched: Vec::new() };
//! run(&mut scheduler, &mut ranks);
//!
//! // The launch consumed the stated step; nothing is lent until the model states the next one.
//! assert_eq!(ranks.launched.len(), 1);
//! assert_eq!(scheduler.request_in_flight(1), 0);
//! assert_eq!(scheduler.runnable(), (vec![], vec![0]));
//! assert_eq!(scheduler.refusals(), 0);
//! ```
//!
//! A base that forms a step call by call, and must refuse a call before it changes anything of its
//! own, asks [`Scheduler::accepts`] of each call beside the calls it accepted so far, held in a
//! [`Proposal`] with their totals and the requests they name. The answer is the step's decision of
//! the step with the call added, relative to the calls before it (verified as
//! `Scheduler::spec_accepted`), in time independent of the step's size and logarithmic in the
//! requests the scheduler holds; the step itself still reaches the scheduler only through
//! [`Scheduler::dispatch`].
//!
//! The executor (`scheduler/executor.rs`) runs the group job/stamp/completed-word protocol of
//! `KvExecutor.tla` (guarantees A1–A4 / X1–X4 to the buffer pool) as its parties: [`Sequencer`],
//! one [`Rank`] per rank, [`merge`] and the [`Word`], each where it runs on the serving path, and
//! their ghost composition [`Group`].
//!
//! [`Scheduler`] and the executor are verified in place by Verus against 1-to-1 TLA+ action
//! specifications (`Scheduler.tla` and `KvExecutor.tla` in `tools/verification/scheduler/model/`)
//! with zero `assume`, `admit`, or `external_body`. A decision's answer reaches the verified step
//! only through [`Scheduler::dispatch`], and its form (`spec_batches_formed`) is the precondition
//! of the step it applies: the decision's brand establishes it, which Verus, erasing lifetimes,
//! does not see.

use core::num::NonZeroU32;

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, copy_vec, vec_replace};
use crate::decision::{Brand, Candidates, Pick};
use crate::fault::{Fault, GroupId, RequestId};
use crate::machine::Machine;

mod check;
mod executor;
mod handlers;
mod launch;
mod observers;
mod proposal;
mod safety;

pub use executor::*;
pub use proposal::{Proposal, Refusal};
// Globs: the specification items are erased outside Verus.
pub use safety::*;
#[cfg(verus_keep_ghost)]
use {check::*, handlers::*, launch::*};

verus! {

// ---------------------------------------------------------------------------
// Fast, zero-allocation (for N <= 256) verified index bitset
// ---------------------------------------------------------------------------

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// The position of request `id` in batch-member list `v`, if it is a member.
fn find_member(v: &Vec<RequestId>, id: RequestId) -> (res: Option<usize>)
    ensures
        match res {
            Some(k) => k < v@.len() && v@[k as int] == id,
            None => !spec_vec_contains(v@, id),
        },
{
    let n = v.len();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != id,
        decreases n - i,
    {
        if v[i] == id {
            return Some(i);
        }
        i += 1;
    }
    None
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

/// Every request of batch-member list `v` appears in it once: a batch's work names each request
/// once, and dropping a request takes out its one member.
spec fn spec_members_distinct(v: Seq<RequestId>) -> bool {
    forall|i: int, j: int| 0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i] != v[j]
}

/// Removing the member at `pos` of a list whose members are distinct removes exactly that
/// request: every other member stays, once.
proof fn lemma_remove_member(v: Seq<RequestId>, pos: int)
    requires
        spec_members_distinct(v),
        0 <= pos < v.len(),
    ensures
        spec_members_distinct(v.remove(pos)),
        forall|other: RequestId|
            spec_vec_contains(v.remove(pos), other) <==> (other != v[pos] && spec_vec_contains(v, other)),
{
    let w = v.remove(pos);
    // Index `k` of `w` is index `k` of `v` below `pos` and index `k + 1` from it on.
    assert forall|i: int, j: int| 0 <= i < w.len() && 0 <= j < w.len() && i != j implies w[i] != w[j] by {
        let oi = if i < pos { i } else { i + 1 };
        let oj = if j < pos { j } else { j + 1 };
        assert(w[i] == v[oi]);
        assert(w[j] == v[oj]);
    };
    assert forall|other: RequestId|
        spec_vec_contains(w, other) <==> (other != v[pos] && spec_vec_contains(v, other))
    by {
        if spec_vec_contains(w, other) {
            let k = choose|k: int| 0 <= k < w.len() && w[k] == other;
            let ok = if k < pos { k } else { k + 1 };
            assert(v[ok] == other);
            assert(ok != pos);
        }
        if other != v[pos] && spec_vec_contains(v, other) {
            let k = choose|k: int| 0 <= k < v.len() && v[k] == other;
            assert(k != pos);
            let wk = if k < pos { k } else { k - 1 };
            assert(w[wk] == other);
        }
    };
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

/// Takes request `drop_id` out of every batch of FIFO queue `q`, keeping FIFO order: a batch
/// that does not name it is moved untouched with zero heap allocation, and one that does loses
/// its single member naming it in place.
fn strip_req_from_queue(q: &mut FifoQueue<Vec<RequestId>>, drop_id: RequestId)
    requires
        old(q).wf(),
        forall|bi: int| 0 <= bi < old(q).view().len() ==> spec_members_distinct(#[trigger] old(q).view()[bi]@),
    ensures
        final(q).wf(),
        final(q).view().len() == old(q).view().len(),
        forall|bi: int| 0 <= bi < final(q).view().len() ==> spec_members_distinct(#[trigger] final(q).view()[bi]@),
        spec_queue_count(final(q).view(), drop_id) == 0,
        forall|other: RequestId| other != drop_id ==>
            spec_queue_count(final(q).view(), other) == spec_queue_count(old(q).view(), other),
        forall|bi: int, other: RequestId| 0 <= bi < final(q).view().len() ==>
            (spec_vec_contains(final(q).view()[bi]@, other)
                <==> (other != drop_id && spec_vec_contains(old(q).view()[bi]@, other))),
{
    let n = q.len();
    let ghost orig = old(q).view();
    let mut i: usize = 0;
    // Rotate the queue once: the first `n - i` entries are the untouched suffix `orig[i..n]`,
    // followed by the `i` stripped entries corresponding to `orig[0..i]`.
    while i < n
        invariant
            q.wf(),
            i <= n,
            n == orig.len(),
            q.view().len() == n,
            forall|bi: int| 0 <= bi < n ==> spec_members_distinct(#[trigger] orig[bi]@),
            forall|k: int| 0 <= k < n - i ==> q.view()[k] == orig[i + k],
            forall|k: int| 0 <= k < i ==> spec_members_distinct(#[trigger] q.view()[(n - i) + k]@),
            forall|k: int, other: RequestId| 0 <= k < i ==>
                (#[trigger] spec_vec_contains(q.view()[(n - i) + k]@, other)
                    <==> (other != drop_id && spec_vec_contains(orig[k]@, other))),
        decreases n - i,
    {
        let ghost pre_v = q.view();
        let mut batch = match q.pop_front() {
            Some(b) => b,
            None => {
                proof {
                    assert(false);
                }
                Vec::new()
            },
        };
        let ghost mid_v = q.view();
        proof {
            assert(batch == orig[i as int]);
            assert(mid_v =~= pre_v.subrange(1, pre_v.len() as int));
        }
        match find_member(&batch, drop_id) {
            Some(pos) => {
                proof {
                    lemma_remove_member(batch@, pos as int);
                }
                let _ = batch.remove(pos);
            },
            None => {},
        }
        proof {
            assert(spec_members_distinct(batch@));
            assert forall|other: RequestId|
                spec_vec_contains(batch@, other)
                    <==> (other != drop_id && spec_vec_contains(orig[i as int]@, other))
            by {
                if other == drop_id {
                    assert(!spec_vec_contains(batch@, drop_id));
                }
            };
        }
        q.push_back(batch);
        proof {
            let post_v = q.view();
            assert(post_v =~= mid_v.push(batch));
            assert forall|k: int| 0 <= k < n - (i + 1) implies post_v[k] == orig[(i + 1) + k] by {
                assert(post_v[k] == mid_v[k]);
                assert(mid_v[k] == pre_v[k + 1]);
            };
            assert forall|k: int| 0 <= k < i + 1 implies
                spec_members_distinct(#[trigger] post_v[(n - (i + 1)) + k]@)
            by {
                if k < i as int {
                    assert(post_v[(n - (i + 1)) + k] == mid_v[(n - (i + 1)) + k]);
                    assert(mid_v[(n - (i + 1)) + k] == pre_v[(n - i) + k]);
                } else {
                    assert(post_v[(n - (i + 1)) + k] == batch);
                }
            };
            assert forall|k: int, other: RequestId| 0 <= k < i + 1 implies
                (#[trigger] spec_vec_contains(post_v[(n - (i + 1)) + k]@, other)
                    <==> (other != drop_id && spec_vec_contains(orig[k]@, other)))
            by {
                if k < i as int {
                    assert(post_v[(n - (i + 1)) + k] == mid_v[(n - (i + 1)) + k]);
                    assert(mid_v[(n - (i + 1)) + k] == pre_v[(n - i) + k]);
                    assert(spec_vec_contains(pre_v[(n - i) + k]@, other)
                        <==> (other != drop_id && spec_vec_contains(orig[k]@, other)));
                } else {
                    assert(k == i as int);
                    assert(post_v[(n - (i + 1)) + k] == batch);
                }
            };
        }
        i += 1;
    }
    proof {
        assert forall|bi: int| 0 <= bi < n implies spec_members_distinct(#[trigger] q.view()[bi]@) by {
            assert(q.view()[(n - n) + bi] == q.view()[bi]);
        };
        assert forall|bi: int, other: RequestId| 0 <= bi < n implies
            (#[trigger] spec_vec_contains(q.view()[bi]@, other)
                <==> (other != drop_id && spec_vec_contains(orig[bi]@, other)))
        by {
            assert(q.view()[(n - n) + bi] == q.view()[bi]);
            assert(spec_vec_contains(q.view()[(n - n) + bi]@, other)
                <==> (other != drop_id && spec_vec_contains(orig[bi]@, other)));
        };
        assert forall|bi: int| 0 <= bi < n implies !spec_vec_contains(q.view()[bi]@, drop_id) by {
            assert(q.view()[(n - n) + bi] == q.view()[bi]);
            assert(spec_vec_contains(q.view()[(n - n) + bi]@, drop_id)
                <==> (drop_id != drop_id && spec_vec_contains(orig[bi]@, drop_id)));
        };
        lemma_queue_count_zero_iff(q.view(), drop_id);
        assert forall|other: RequestId| other != drop_id implies
            spec_queue_count(q.view(), other) == spec_queue_count(orig, other)
        by {
            lemma_queue_count_same_membership(q.view(), orig, other);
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

/// Opaque map view of the request table. Depends only on `reqs`, so mutating unrelated fields of
/// [`Scheduler`] preserves `reqs_map(self.requests)` by congruence while keeping `DenseMap`'s
/// `choose`-based `seqs_to_map` hidden from SMT matching.
#[verifier::opaque]
spec fn reqs_map(reqs: DenseMap<RequestId, Request>) -> Map<RequestId, Request> {
    reqs.map_view()
}

/// The scheduler of one data-parallel rank.
#[derive(Debug, PartialEq, Eq)]
pub struct Scheduler {
    budget: Budget,
    /// The steps in a row a ready request may be passed over: the stall bound.
    stall: u32,
    /// Active requests by id: O(1) lookup, registration and removal. The table's dense order
    /// carries no meaning; what the scheduler lends or reports in id order it sorts or selects.
    requests: DenseMap<RequestId, Request>,
    /// Per group, number of batches currently in flight (`0 <= running[g] <= budget.queue_depth`).
    running: Vec<u32>,
    /// Per group, FIFO queue of request IDs in each in-flight batch (`len == running[g]`).
    group_batches: Vec<FifoQueue<Vec<RequestId>>>,
    /// Per group, the step of each in-flight batch, oldest first (`len == running[g]`, strictly
    /// ascending): the step a [`Finished`] must name to end the group's oldest batch.
    group_steps: Vec<FifoQueue<u64>>,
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
            self.spec_req_map().dom(),
            |id: RequestId| {
                let r = self.spec_req_map()[id];
                (r.pending, r.group, r.in_flight, r.idle)
            },
        )
    }

    /// The request table as a map. Delegates to opaque [`reqs_map`] on `self.requests` alone, so
    /// mutating unrelated scheduler fields leaves the map unchanged by congruence.
    closed spec fn spec_req_map(&self) -> Map<RequestId, Request> {
        reqs_map(self.requests)
    }

    /// In-flight batch counts per group.
    pub closed spec fn spec_running(&self) -> Seq<u32> {
        self.running@
    }

    /// FIFO queues of in-flight batch request-ID lists per group.
    pub closed spec fn spec_group_batches(&self) -> Seq<FifoQueue<Vec<RequestId>>> {
        self.group_batches@
    }

    /// FIFO queues of the steps of the in-flight batches per group.
    pub closed spec fn spec_group_steps(&self) -> Seq<FifoQueue<u64>> {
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

    /// The form of every answer made of picks of the step's decision ([`Scheduler::runnable`]),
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
    /// - well-formed request table,
    /// - valid FIFO output queue,
    /// - per-group in-flight counts stay within `budget.queue_depth` and match `group_batches` and
    ///   `group_steps`, whose steps ascend and lie below the next question's step (below the open
    ///   question's step while one is open, which is the step asked last),
    /// - every queued batch member is an active request, named once in its batch,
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
            &&& self.group_batches@[g].wf()
            &&& self.group_steps@[g].wf()
            &&& self.group_batches@[g]@.len() == self.running@[g] as nat
            &&& self.group_steps@[g]@.len() == self.running@[g] as nat
        }
        &&& forall|g: int, i: int, j: int|
            0 <= g < self.group_steps@.len() && 0 <= i < j < self.group_steps@[g]@.len() ==>
                self.group_steps@[g]@[i] < self.group_steps@[g]@[j]
        &&& self.steps_below(self.step)
        &&& self.requests.wf()
        &&& forall|g: int, bi: int, wi: int|
            0 <= g < self.group_batches@.len()
            && 0 <= bi < self.group_batches@[g]@.len()
            && 0 <= wi < self.group_batches@[g]@[bi]@.len() ==>
                self.spec_req_map().dom().contains(#[trigger] self.group_batches@[g]@[bi]@[wi])
        &&& forall|g: int, bi: int|
            0 <= g < self.group_batches@.len() && 0 <= bi < self.group_batches@[g]@.len() ==>
                spec_members_distinct(#[trigger] self.group_batches@[g]@[bi]@)
        &&& forall|id: RequestId| #[trigger] self.spec_req_map().dom().contains(id) ==> {
            let r = self.spec_req_map()[id];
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

    /// TLA+ actions on a decision answered with `batches` ([`Scheduler::dispatch`]): `PickRefused`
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
        let mut group_batches: Vec<FifoQueue<Vec<RequestId>>> = Vec::with_capacity(n);
        let mut group_steps: Vec<FifoQueue<u64>> = Vec::with_capacity(n);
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
                    &&& group_batches@[g].wf()
                    &&& group_steps@[g].wf()
                    &&& group_batches@[g]@.len() == 0
                    &&& group_steps@[g]@.len() == 0
                },
            decreases n - i,
        {
            let ghost (r0, b0, s0) = (running@, group_batches@, group_steps@);
            running.push(0);
            group_batches.push(FifoQueue::new());
            group_steps.push(FifoQueue::new());
            proof {
                // Each push keeps the groups before `i` and adds an empty group at `i`.
                assert forall|g: int| 0 <= g < i + 1 implies {
                    &&& running@[g] == 0
                    &&& group_batches@[g].wf()
                    &&& group_steps@[g].wf()
                    &&& group_batches@[g]@.len() == 0
                    &&& group_steps@[g]@.len() == 0
                } by {
                    if g < i {
                        assert(running@[g] == r0[g]);
                        assert(group_batches@[g] == b0[g]);
                        assert(group_steps@[g] == s0[g]);
                    }
                };
            }
            i += 1;
        }
        let res = Self {
            budget,
            stall,
            requests: DenseMap::new(),
            running,
            group_batches,
            group_steps,
            step: 0,
            refused: 0,
            now: 0,
            outputs: FifoQueue::new(),
        };
        proof {
            reveal(reqs_map);
            assert(res.spec_req_map() =~= Map::empty());
            assert(res.spec_requests_map() =~= Map::empty());
            assert forall|g: int| 0 <= g < res.running@.len() implies {
                &&& res.running@[g] <= res.budget.queue_depth
                &&& res.group_batches@[g].wf()
                &&& res.group_steps@[g].wf()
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
            assert forall|g: int, bi: int|
                0 <= g < res.group_batches@.len() && 0 <= bi < res.group_batches@[g]@.len()
                implies spec_members_distinct(#[trigger] res.group_batches@[g]@[bi]@)
            by {
                assert(res.running@[g] == 0);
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

    /// The dense index of `id` in the request table, if the scheduler holds it, in O(1).
    fn index_of(&self, id: RequestId) -> (res: Option<usize>)
        requires
            self.requests.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.requests.keys_spec().len()
                    &&& self.requests.keys_spec()[idx as int] == id
                    &&& self.spec_req_map().dom().contains(id)
                    &&& self.spec_req_map()[id] == self.requests.vals_spec()[idx as int]
                }
                None => !self.spec_req_map().dom().contains(id),
            },
    {
        proof {
            reveal(reqs_map);
        }
        let res = self.requests.find(&id);
        proof {
            match res {
                Some(idx) => self.requests.lemma_map_view_at(idx as int),
                None => {},
            }
        }
        res
    }

    /// The record of `id`, if the scheduler holds it, in O(1).
    fn record(&self, id: RequestId) -> (res: Option<Request>)
        requires
            self.requests.wf(),
        ensures
            match res {
                Some(r) => self.spec_req_map().dom().contains(id) && r == self.spec_req_map()[id],
                None => !self.spec_req_map().dom().contains(id),
            },
    {
        proof {
            reveal(reqs_map);
        }
        match self.requests.get(&id) {
            Some(r) => Some(*r),
            None => None,
        }
    }

    /// Replaces the record at dense index `idx` with `r`, changing nothing else.
    fn set_record(&mut self, idx: usize, r: Request)
        requires
            old(self).requests.wf(),
            idx < old(self).requests.keys_spec().len(),
        ensures
            final(self).requests.wf(),
            final(self).requests.keys_spec() == old(self).requests.keys_spec(),
            final(self).requests.vals_spec() == old(self).requests.vals_spec().update(idx as int, r),
            final(self).spec_req_map()
                == old(self).spec_req_map().insert(old(self).requests.keys_spec()[idx as int], r),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_batches == old(self).group_batches,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
    {
        self.requests.set_val(idx, r);
        proof {
            reveal(reqs_map);
        }
    }

    /// Inserts or replaces `(id, r)` in the request table in O(1), changing nothing else.
    fn insert_record(&mut self, id: RequestId, r: Request)
        requires
            old(self).requests.wf(),
        ensures
            final(self).requests.wf(),
            final(self).spec_req_map() == old(self).spec_req_map().insert(id, r),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_batches == old(self).group_batches,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
    {
        let _ = self.requests.insert(id, r);
        proof {
            reveal(reqs_map);
        }
    }

    /// Removes `id` from the request table in O(1), changing nothing else.
    fn remove_record(&mut self, id: RequestId)
        requires
            old(self).requests.wf(),
        ensures
            final(self).requests.wf(),
            final(self).spec_req_map() == old(self).spec_req_map().remove(id),
            final(self).budget == old(self).budget,
            final(self).stall == old(self).stall,
            final(self).running == old(self).running,
            final(self).group_batches == old(self).group_batches,
            final(self).group_steps == old(self).group_steps,
            final(self).step == old(self).step,
            final(self).refused == old(self).refused,
            final(self).now == old(self).now,
            final(self).outputs == old(self).outputs,
    {
        let _ = self.requests.remove(&id);
        proof {
            reveal(reqs_map);
        }
    }

    /// The record at dense index `idx` is the map's record of the key there.
    proof fn lemma_record_at(&self, idx: int)
        requires
            self.requests.wf(),
            0 <= idx < self.requests.keys_spec().len(),
        ensures
            self.requests.vals_spec().len() == self.requests.keys_spec().len(),
            self.spec_req_map().dom().contains(self.requests.keys_spec()[idx]),
            self.spec_req_map()[self.requests.keys_spec()[idx]] == self.requests.vals_spec()[idx],
    {
        reveal(reqs_map);
        self.requests.lemma_wf_lens();
        self.requests.lemma_map_view_at(idx);
    }

    /// Every request the map holds stands at a dense index of the table, and only there.
    proof fn lemma_index_exists(&self, id: RequestId) -> (idx: int)
        requires
            self.requests.wf(),
            self.spec_req_map().dom().contains(id),
        ensures
            0 <= idx < self.requests.keys_spec().len(),
            self.requests.keys_spec()[idx] == id,
            forall|k: int| 0 <= k < self.requests.keys_spec().len() && k != idx ==>
                self.requests.keys_spec()[k] != id,
    {
        reveal(reqs_map);
        self.requests.lemma_wf_facts();
        assert(self.requests.keys_spec().contains(id));
        choose|i: int| 0 <= i < self.requests.keys_spec().len() && self.requests.keys_spec()[i] == id
    }
}

} // verus!

/// An answer of the step's decision: each batch's group, and the requests it computes with their
/// tokens, every one a pick of the decision.
type Answer<'s> = Vec<(Pick<'s, GroupId>, Vec<(Pick<'s, RequestId>, NonZeroU32)>)>;

// The step's decision. It is outside `verus!` because what makes the precondition of `apply` and
// `check` hold is the decision's brand, and Verus erases lifetimes: `answered` turns an answer
// made of picks of `self.runnable()` back into the requests and groups they name (`Brand::integer`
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
    /// Lends the step's decision to `decide`, the schedule mounted at the scheduler's decision
    /// point: the ready requests and the groups with room ([`Scheduler::runnable`]), as the
    /// candidates of one decision. Its answer, made of picks of them, is applied under the next
    /// step: the scheduler refuses it whole with a fault (`Pinned`, `BeyondPending`,
    /// `BeyondBudget`), or judges the step with the watchdog and gives one [`Launch`] per
    /// non-empty batch.
    pub fn dispatch<F>(&mut self, decide: F)
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let batches = self.answered(decide);
        self.apply(batches);
    }

    /// Whether the scheduler accepts the answer `decide` gives to the step's decision, changing
    /// nothing: what [`Scheduler::dispatch`] would refuse, it returns as the fault.
    ///
    /// # Errors
    ///
    /// The first fault of the answer, in the order it lists its work.
    pub fn dry_run<F>(&self, decide: F) -> Result<(), Fault>
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let batches = self.answered(decide);
        self.check(&batches)
    }

    /// The candidates of the step's decision, each ascending: the ready requests (stated positions
    /// waiting, a step to spare in their window, room on the group their next step may run on)
    /// and the groups with room for a batch. Which of them compute, and how much, is the
    /// schedule's answer ([`Scheduler::dispatch`]).
    pub fn runnable(&self) -> (Vec<RequestId>, Vec<GroupId>) {
        // Verified: every request is ready and lent once, every group has room, groups ascend.
        let (mut requests, groups) = self.candidates();
        // The request table's dense order carries no meaning; a schedule is lent the ready
        // requests in id order.
        requests.sort_unstable();
        (requests, groups)
    }

    /// The batches `decide` answers the step's decision with, each pick read back as the request
    /// or group it names.
    pub(crate) fn answered<F>(&self, decide: F) -> Vec<Batch>
    where
        F: for<'s> FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s>,
    {
        let (requests, groups) = self.runnable();
        // When every group has room, group pick index `i` is `i as GroupId` directly; otherwise
        // map pick indices back through `self.running` without cloning `groups`.
        let all_groups_free = groups.len() == self.running.len();

        Brand::new(|brand| {
            let answer = decide(brand.lease(requests.clone()), brand.lease(groups));
            answer
                .into_iter()
                .map(|(group, work)| {
                    let g_idx = brand.integer(group);
                    let group = if all_groups_free {
                        g_idx as GroupId
                    } else {
                        let mut free_seen = 0usize;
                        let mut found = 0 as GroupId;
                        for (g, &cnt) in self.running.iter().enumerate() {
                            if cnt < self.budget.queue_depth {
                                if free_seen == g_idx {
                                    found = g as GroupId;
                                    break;
                                }
                                free_seen += 1;
                            }
                        }
                        found
                    };
                    Batch {
                        group,
                        work: work
                            .into_iter()
                            .map(|(request, tokens)| Work {
                                request: requests[brand.integer(request)],
                                tokens: tokens.get(),
                            })
                            .collect(),
                    }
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
            let mut prev_step: Option<u64> = None;
            for &step in steps.iter() {
                if let Some(prev) = prev_step
                    && prev >= step
                {
                    return Err(format!("group {g} steps {steps:?} do not ascend"));
                }
                if step >= self.step {
                    return Err(format!(
                        "group {g} steps {steps:?} reach the next decision's step {}",
                        self.step
                    ));
                }
                prev_step = Some(step);
            }
        }
        for (id, req) in self.requests.iter() {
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

/// The scheduler's state as `Scheduler.tla` names it, and the reports a recorded trace states, for
/// replaying traces and checking them against the model. Verification builds only: a serving
/// backend reports the end of a batch only by consuming the [`Launch`] it answers, and reads the
/// scheduler only through its public queries.
#[cfg(any(test, feature = "verification"))]
pub mod recorded;

#[cfg(test)]
mod tests;
