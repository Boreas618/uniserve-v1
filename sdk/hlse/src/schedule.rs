//! The schedule interface: who computes, on which group, how much.
//!
//! Each of a schedule's functions is a decision of the base lent to the package: the base lends
//! the candidates of the decision ([`Candidates`]), the package returns its choice among them as
//! picks ([`Pick`]), and the base applies it. What the candidates do not allow cannot be
//! answered: a group or a request the base did not lend, a request that already computes all
//! the steps it may, one candidate named twice, or a work of no token. What is a number is
//! checked when the base applies it: no request computes more tokens than it has waiting, and
//! the step stays within its budget.
//!
//! The ways an answer cannot be written:
//!
//! ```compile_fail,E0308
//! use std::num::NonZeroU32;
//! use hlse::decision::Candidates;
//! use hlse::request::Request;
//! use hlse::schedule::Work;
//!
//! /// Zero tokens is not a token count.
//! fn none<'s>(requests: Candidates<'s, Request>) -> Vec<Work<'s>> {
//!     requests.split().into_iter().map(|(request, _)| Work { request, tokens: 0 }).collect()
//! }
//! ```
//!
//! ```compile_fail,E0382
//! use std::num::NonZeroU32;
//! use hlse::decision::{Candidates, Pick};
//! use hlse::schedule::{Batch, Group};
//! use hlse::request::Request;
//!
//! /// One request in two groups' batches of a step.
//! fn twice<'s>(requests: Candidates<'s, Request>, groups: Candidates<'s, Group>) -> Vec<Batch<'s>> {
//!     let mut groups = groups.split().into_iter().map(|(group, _)| Batch::new(group));
//!     let (Some(mut first), Some(mut second)) = (groups.next(), groups.next()) else {
//!         return Vec::new();
//!     };
//!     for (request, _) in requests.split() {
//!         first.push(request, NonZeroU32::MIN);
//!         second.push(request, NonZeroU32::MIN);
//!     }
//!     vec![first, second]
//! }
//! ```

use std::borrow::Cow;
use std::cmp::Reverse;
use std::num::NonZeroU32;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::base;
use crate::decision::{Brand, Candidates, Pick};
use crate::interface;
use crate::interface::Answer;
use crate::options::Options;
pub use crate::request::GroupId;
use crate::request::{Forward, Request};
use crate::time::Instant;

/// A schedule. A step's work is a set of (request, group, tokens): once those are decided,
/// nothing else about the step is open. Which waiting requests end without running is decided
/// before it (`reject`), and what gives way in a shortage when it arises (`preempt`).
#[interface]
pub trait Schedule: crate::Checkpointable {
    /// Every step: the batch of each group, of the `requests` that may compute in the step (the
    /// running ones, each on the group that holds it, then the waiting ones, each in arrival
    /// order) on the `groups` that may take a batch, within `budget`.
    ///
    /// A running request ([`Request::group`] names its group) computes on that group; a waiting
    /// one goes to the group of the batch that names it, which starts its admission. The base
    /// admits the waiting requests in the order the answer names them until the first whose
    /// memory it cannot place. Group by group, the routing of a new request over the replicas of
    /// a deployment is the same decision: its one request waits, and the replicas are the
    /// groups.
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>>;

    /// When a group is short of memory: what gives way, of the running `requests` and of the
    /// shared `blocks` the shortage may take, in the order the base takes them.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>>;

    /// Every step, before `pick` on the same requests: of the waiting `requests` whose admission
    /// has not started, those that end now without running, each answered with an error (an
    /// overload, a quota, a deadline it can no longer meet). A waiting request neither rejected
    /// nor placed in a batch waits; `pick` is then lent the requests without the rejected ones.
    /// A schedule that rejects nothing keeps every waiting request waiting.
    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

/// The work of one group in one step, as a schedule chose it.
#[derive(Debug)]
pub struct Batch<'s> {
    pub group: Pick<'s, Group>,
    pub work: Vec<Work<'s>>,
}

impl<'s> Batch<'s> {
    /// An empty batch for `group`.
    pub fn new(group: Pick<'s, Group>) -> Self {
        Self {
            group,
            work: Vec::new(),
        }
    }

    /// Computes `tokens` tokens of `request` in this batch.
    pub fn push(&mut self, request: Pick<'s, Request>, tokens: NonZeroU32) {
        self.work.push(Work { request, tokens });
    }
}

/// The tokens one request computes in one step.
#[derive(Debug)]
pub struct Work<'s> {
    pub request: Pick<'s, Request>,
    pub tokens: NonZeroU32,
}

/// What gives way in a shortage, in the order a schedule returns them.
#[derive(Debug)]
pub enum Victim<'s> {
    /// A request gives up its private contexts; it continues from the shared blocks later.
    Request(Pick<'s, Request>),
    /// A shared block is dropped; a request that reads it later computes it again.
    Block(Pick<'s, Block>),
}

/// The accounting of one step's `pick` as a schedule fills it: the batch of each lent group, the
/// tokens and requests the step's [`Budget`] has left, and each group's free positions and load
/// after the work given so far.
///
/// It applies the base's resource rules, the same for every schedule: a running request computes
/// on the group that holds it, and its tokens take positions there; an admission reserves the
/// positions its prompt still needs on the group it goes to and adds one request to that group's
/// load; neither takes more tokens or requests than the step has left. Which requests go first,
/// to which group, and how many tokens each asks for stay the schedule's.
///
/// Groups are named by their index in the order they were lent, the order of [`Packing::groups`]
/// and of the batches [`Packing::finish`] returns.
pub struct Packing<'s> {
    batches: Vec<Batch<'s>>,
    groups: Vec<Group>,
    /// Positions each group still holds: its free positions less the work given to it.
    free: Vec<u32>,
    /// Requests each group computes, admissions and handoffs of the step counted.
    load: Vec<usize>,
    /// Tokens and requests the step has left.
    tokens: u32,
    requests: u32,
}

impl<'s> Packing<'s> {
    /// An empty step over the lent `groups`, within `budget`.
    pub fn new(groups: Candidates<'s, Group>, budget: &Budget) -> Self {
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        let free = groups.iter().map(Group::free).collect();
        let load = groups.iter().map(Group::load).collect();

        Self {
            batches: picks.into_iter().map(Batch::new).collect(),
            groups,
            free,
            load,
            tokens: budget.tokens,
            requests: budget.requests,
        }
    }

    /// The lent groups' views, by index.
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The positions group `index` still holds after the work given so far.
    pub fn free(&self, index: usize) -> u32 {
        self.free[index]
    }

    /// The requests group `index` computes, the step's admissions and handoffs counted.
    pub fn load(&self, index: usize) -> usize {
        self.load[index]
    }

    /// The tokens the step has left.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The requests the step has left.
    pub fn requests(&self) -> u32 {
        self.requests
    }

    /// The most tokens one more request may compute in the step: `None` once the step's tokens
    /// or requests are spent.
    pub fn room(&self) -> Option<NonZeroU32> {
        NonZeroU32::new(self.tokens).filter(|_| self.requests > 0)
    }

    /// The index of the group that holds `request`; `None` for a waiting request or one whose
    /// group is not lent.
    pub fn holding(&self, request: &Request) -> Option<usize> {
        let group = request.group()?;
        self.groups
            .iter()
            .position(|candidate| candidate.id() == group)
    }

    /// The group of `range` with the most free positions, breaking equal-free ties round-robin
    /// starting at `turn`, when its free positions hold `positions` (worst fit); `None` when it
    /// does not, or for an empty range. Since it is the roomiest, no other group of the range
    /// holds them either.
    pub fn worst_fit_from(
        &self,
        range: Range<usize>,
        positions: u32,
        turn: usize,
    ) -> Option<usize> {
        let count = self.groups.len();
        let start = if count == 0 { 0 } else { turn % count };
        let index = range.max_by_key(|&index| {
            let tie = (index + count - start) % count;
            (self.free[index], Reverse(tie))
        })?;
        (positions <= self.free[index]).then_some(index)
    }

    /// The group of `range` with the most free positions, the lowest index among equals, when its
    /// free positions hold `positions` (worst fit); `None` when it does not, or for an empty
    /// range. Since it is the roomiest, no other group of the range holds them either.
    pub fn worst_fit(&self, range: Range<usize>, positions: u32) -> Option<usize> {
        self.worst_fit_from(range, positions, 0)
    }

    /// Computes up to `wanted` tokens of the running request `pick` on group `index`, the one
    /// that holds it or the one a transfer moves it to ([`Packing::transfer`]), within what the
    /// step has left; its tokens take as many of the group's positions. Returns the tokens
    /// given, `None` (and nothing given) when none are wanted or the step has none left.
    pub fn place(
        &mut self,
        index: usize,
        pick: Pick<'s, Request>,
        wanted: u32,
    ) -> Option<NonZeroU32> {
        let tokens = self.charge(wanted)?;

        self.batches[index].push(pick, tokens);
        self.free[index] = self.free[index].saturating_sub(tokens.get());
        Some(tokens)
    }

    /// Computes up to `wanted` tokens of the running `request` on the group that holds it
    /// ([`Packing::place`]); `None` also when its group is not lent.
    pub fn run(
        &mut self,
        pick: Pick<'s, Request>,
        request: &Request,
        wanted: u32,
    ) -> Option<NonZeroU32> {
        let index = self.holding(request)?;
        self.place(index, pick, request.pending().min(wanted))
    }

    /// Admits the waiting request `pick` to group `index`, computing up to `wanted` tokens of it
    /// in the step: it reserves `reserved` of the group's positions (what the request will
    /// still add there, so its later chunks fit) and adds one request to the group's load.
    /// Returns the tokens given, `None` (and nothing admitted) when none are wanted or the step
    /// has none left.
    pub fn admit(
        &mut self,
        index: usize,
        pick: Pick<'s, Request>,
        wanted: u32,
        reserved: u32,
    ) -> Option<NonZeroU32> {
        let tokens = self.charge(wanted)?;

        self.reserve(index, pick, tokens, reserved);
        Some(tokens)
    }

    /// Starts the admission of the waiting request `pick` on group `index` with `tokens` tokens
    /// out of the step's budget: for a schedule whose admissions compute nothing in the step that
    /// starts them, so the budget bounds the running requests alone. It reserves `reserved` of
    /// the group's positions and adds one request to the group's load, as [`Packing::admit`].
    pub fn reserve(
        &mut self,
        index: usize,
        pick: Pick<'s, Request>,
        tokens: NonZeroU32,
        reserved: u32,
    ) {
        self.batches[index].push(pick, tokens);
        self.free[index] = self.free[index].saturating_sub(reserved);
        self.load[index] += 1;
    }

    /// Admits the `waiting` requests in their order, each to the group of `range` with the most
    /// free positions ([`Packing::worst_fit_from`]), breaking equal-free ties round-robin from
    /// `*turn` and advancing `*turn` on each admission, reserving its whole pending prompt there
    /// so its later chunks fit and computing up to `chunk` of its tokens in the step
    /// ([`Packing::admit`]). A request with nothing pending is passed over. Admission stops at
    /// the first request the roomiest group cannot hold, which holds the order's fairness, or
    /// once the step's tokens or requests are spent. Returns each admitted request with the tokens
    /// it computes in the step.
    pub fn admit_waiting_from(
        &mut self,
        waiting: impl IntoIterator<Item = (Pick<'s, Request>, Request)>,
        range: Range<usize>,
        chunk: NonZeroU32,
        turn: &mut usize,
    ) -> Vec<(Request, NonZeroU32)> {
        let mut admitted = Vec::new();
        for (pick, request) in waiting {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            if self.room().is_none() {
                break;
            }
            let Some(index) = self.worst_fit_from(range.clone(), pending.get(), *turn) else {
                break;
            };
            let Some(tokens) = self.admit(index, pick, pending.min(chunk).get(), pending.get())
            else {
                break;
            };
            *turn = index + 1;
            admitted.push((request, tokens));
        }
        admitted
    }

    /// Admits the `waiting` requests in their order, each to the group of `range` with the most
    /// free positions ([`Packing::worst_fit_from`], rotating equal-free ties across admissions
    /// starting at group 0).
    pub fn admit_waiting(
        &mut self,
        waiting: impl IntoIterator<Item = (Pick<'s, Request>, Request)>,
        range: Range<usize>,
        chunk: NonZeroU32,
    ) -> Vec<(Request, NonZeroU32)> {
        let mut turn = 0;
        self.admit_waiting_from(waiting, range, chunk, &mut turn)
    }

    /// Counts a running request moving from group `from` to group `to` (a transfer): one request
    /// less on the first, one more on the second. Its work is then given to `to`
    /// ([`Packing::place`]).
    pub fn transfer(&mut self, from: usize, to: usize) {
        self.load[from] = self.load[from].saturating_sub(1);
        self.load[to] += 1;
    }

    /// The batches of the step, one per lent group in the order they were lent.
    pub fn finish(self) -> Vec<Batch<'s>> {
        self.batches
    }

    /// Takes up to `wanted` tokens and one request out of what the step has left.
    fn charge(&mut self, wanted: u32) -> Option<NonZeroU32> {
        let tokens = NonZeroU32::new(wanted.min(self.tokens)).filter(|_| self.requests > 0)?;

        self.tokens -= tokens.get();
        self.requests -= 1;
        Some(tokens)
    }
}

/// The victims of a `shortage`, the shared blocks before the requests, built from the schedule's
/// eviction policy: `block` orders the blocks it gives up (`None` keeps a block), `request` orders
/// the short group's running requests. Both are taken smallest key first; a request of another
/// group is never a victim of this shortage.
pub fn reclaim<'s, B: Ord, R: Ord>(
    requests: Candidates<'s, Request>,
    blocks: Candidates<'s, Block>,
    shortage: Shortage,
    mut block: impl FnMut(&Block) -> Option<B>,
    mut request: impl FnMut(&Request) -> R,
) -> Vec<Victim<'s>> {
    let mut blocks: Vec<(Pick<'s, Block>, B)> = blocks
        .split()
        .into_iter()
        .filter_map(|(pick, view)| Some((pick, block(&view)?)))
        .collect();
    blocks.sort_by(|one, other| one.1.cmp(&other.1));

    let mut requests: Vec<(Pick<'s, Request>, R)> = requests
        .split()
        .into_iter()
        .filter(|(_, view)| view.group() == Some(shortage.group()))
        .map(|(pick, view)| (pick, request(&view)))
        .collect();
    requests.sort_by(|one, other| one.1.cmp(&other.1));

    let blocks = blocks.into_iter().map(|(pick, _)| Victim::Block(pick));
    let requests = requests.into_iter().map(|(pick, _)| Victim::Request(pick));
    blocks.chain(requests).collect()
}

/// The picks of one decision's candidates of one kind, by their position in the order the
/// candidates crossed the module boundary: what a stub turns an answer's positions back into.
type CandidatePool<'s, T> = Vec<Option<Pick<'s, T>>>;

/// A step's batches cross the boundary as each batch's group and each work's request by their
/// candidates' positions.
impl<'s> Answer<'s> for Vec<Batch<'s>> {
    type Candidates = (CandidatePool<'s, Request>, CandidatePool<'s, Group>);
    type Wire = Vec<(u32, Vec<(u32, NonZeroU32)>)>;

    fn encode(self, brand: &Brand<'s>) -> Self::Wire {
        self.into_iter()
            .map(|batch| {
                let work = batch
                    .work
                    .into_iter()
                    .map(|work| (interface::position(brand, work.request), work.tokens))
                    .collect();
                (interface::position(brand, batch.group), work)
            })
            .collect()
    }

    fn decode(wire: Self::Wire, (requests, groups): &mut Self::Candidates) -> Result<Self> {
        wire.into_iter()
            .map(|(group, work)| {
                let group = interface::picked(groups, group)?;
                let work = work
                    .into_iter()
                    .map(|(request, tokens)| {
                        Ok(Work {
                            request: interface::picked(requests, request)?,
                            tokens,
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(Batch { group, work })
            })
            .collect()
    }
}

/// Victims cross the boundary by their candidates' positions: `Ok` a request's, `Err` a
/// block's.
impl<'s> Answer<'s> for Vec<Victim<'s>> {
    type Candidates = (CandidatePool<'s, Request>, CandidatePool<'s, Block>);
    type Wire = Vec<std::result::Result<u32, u32>>;

    fn encode(self, brand: &Brand<'s>) -> Self::Wire {
        self.into_iter()
            .map(|victim| match victim {
                Victim::Request(request) => Ok(interface::position(brand, request)),
                Victim::Block(block) => Err(interface::position(brand, block)),
            })
            .collect()
    }

    fn decode(wire: Self::Wire, (requests, blocks): &mut Self::Candidates) -> Result<Self> {
        wire.into_iter()
            .map(|victim| match victim {
                Ok(request) => interface::picked(requests, request).map(Victim::Request),
                Err(block) => interface::picked(blocks, block).map(Victim::Block),
            })
            .collect()
    }
}

/// Rejected requests cross the boundary by their candidates' positions.
impl<'s> Answer<'s> for Vec<Pick<'s, Request>> {
    type Candidates = (CandidatePool<'s, Request>,);
    type Wire = Vec<u32>;

    fn encode(self, brand: &Brand<'s>) -> Self::Wire {
        self.into_iter()
            .map(|request| interface::position(brand, request))
            .collect()
    }

    fn decode(wire: Self::Wire, (requests,): &mut Self::Candidates) -> Result<Self> {
        wire.into_iter()
            .map(|request| interface::picked(requests, request))
            .collect()
    }
}

/// The options that serve, as a schedule reads them.
pub fn options() -> Options {
    match crate::abi::decode(&base::queue_options()) {
        Ok(options) => options,
        Err(error) => panic!("the base's options: {error}"),
    }
}

/// The most tokens of its prompt a request computes in one step, `chunked_prefill_size`; at
/// least one.
pub fn chunk() -> NonZeroU32 {
    NonZeroU32::new(options().chunked_prefill_size).unwrap_or(NonZeroU32::MIN)
}

/// The cache-aware load-imbalance bounds `(balance_abs_threshold, balance_rel_threshold)` from
/// `scheduler_config`.
pub fn balance_thresholds() -> (usize, f64) {
    let opts = options();
    (
        opts.balance_abs_threshold as usize,
        opts.balance_rel_threshold,
    )
}

/// The capacity of a step: the most tokens and the most requests of one batch, and the shapes
/// the runner prepared.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Budget {
    /// `max_num_batched_tokens`.
    pub tokens: u32,
    /// `max_running_requests`.
    pub requests: u32,
    /// Each prepared shape with the step time the base measured for it.
    pub buckets: Vec<Bucket>,
}

impl Budget {
    /// Splits the budget in two, as `Vec::split_off` splits a vector: this one keeps at most
    /// `tokens` tokens and `requests` requests, and the rest is returned. Both keep the prepared
    /// shapes, which are facts of the runner rather than amounts.
    ///
    /// A schedule that composes others divides its budget this way, as it divides its
    /// candidates with [`Candidates::partition`]: the two parts never add up to more than the
    /// whole.
    pub fn split_off(&mut self, tokens: u32, requests: u32) -> Self {
        let kept_tokens = tokens.min(self.tokens);
        let kept_requests = requests.min(self.requests);
        let rest = Self {
            tokens: self.tokens - kept_tokens,
            requests: self.requests - kept_requests,
            buckets: self.buckets.clone(),
        };
        self.tokens = kept_tokens;
        self.requests = kept_requests;
        rest
    }
}

/// A shape a runner prepared: a function at a number of tokens and requests.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bucket {
    pub function: Cow<'static, str>,
    pub tokens: u32,
    pub requests: u32,
    /// The step time the base measured at this shape, in microseconds.
    pub micros: u64,
    /// Step token capacity class for an expert-parallel union (`0` outside an expert union).
    #[serde(default)]
    pub capacity: u32,
    /// Capability flags describing the function's execution role without naming it:
    /// [`Self::PROGRESS`], [`Self::JOIN`], [`Self::HOST`]. `0` denotes a packed step of staged
    /// rows (a prompt chunk). A step that verifies proposals is a `PROGRESS` step of a stride
    /// above one: the base reads the flags and the stride, never the function's name.
    #[serde(default)]
    pub flags: u8,
    /// How many parts the base cuts a step of this shape into and runs interleaved, so that one
    /// part's computation overlaps another's exchange between devices; `1` runs it whole.
    ///
    /// It is part of the shape: a graph captured at two parts is another graph than the one
    /// captured whole. The base cuts only a shape whose rows continue from device progress
    /// ([`Self::PROGRESS`]), into parts of consecutive rows, each of at least one row; the
    /// members of an expert union cut a step only when every member with rows of its own asks
    /// for the same count, and otherwise run it whole.
    #[serde(default = "whole")]
    pub microbatches: u32,
}

/// The parts of a step that is not cut ([`Bucket::microbatches`]).
const fn whole() -> u32 {
    1
}

impl Bucket {
    /// Rows continue from their slots' progress on the device: their ids, parents, positions,
    /// cache slots and draws come from `prepare_inputs` ([`crate::progress`]), and each takes
    /// [`Self::stride`] tokens of the step.
    pub const PROGRESS: u8 = 1 << 0;
    /// Auxiliary expert-parallel union join bucket.
    pub const JOIN: u8 = 1 << 2;
    /// Host-side execution bucket outside device graph sizing.
    pub const HOST: u8 = 1 << 3;

    /// The tokens each row of a [`Self::PROGRESS`] bucket takes, its stride: row `r` of a step
    /// at this shape begins at token `r · stride`, its tokens past its own count padding. 0 for a
    /// packed bucket, whose rows lie back to back at any number of tokens each.
    pub fn stride(&self) -> u32 {
        if self.flags & Self::PROGRESS != 0 {
            self.tokens / self.requests.max(1)
        } else {
            0
        }
    }

    /// The forward that fills the bucket.
    pub fn forward(&self) -> Forward {
        match &self.function {
            Cow::Borrowed(function) => Forward::new(function, self.tokens),
            Cow::Owned(function) => Forward::named(function.clone(), self.tokens),
        }
    }

    /// The smallest of `buckets` that holds `forward` over `requests` requests: of its function,
    /// with at least its positions and its requests; `None` when none is that large.
    pub fn fit(buckets: &[Self], forward: &Forward, requests: u32) -> Option<Self> {
        buckets
            .iter()
            .filter(|bucket| {
                bucket.function == forward.function()
                    && bucket.tokens >= forward.positions()
                    && bucket.requests >= requests
            })
            .min_by_key(|bucket| (bucket.tokens, bucket.requests))
            .cloned()
    }
}

/// The step's queue as a probe of `Schedule::pick` reads it: the requests that run and those
/// that wait, each in arrival order, and the groups, at the instant of the step.
#[derive(Debug, Serialize, Deserialize)]
pub struct Queue {
    pub(crate) running: Vec<Request>,
    pub(crate) waiting: Vec<Request>,
    pub(crate) groups: Vec<Group>,
    pub(crate) now: Instant,
}

impl Queue {
    /// The view the base hands a probe at `now`.
    pub fn new(
        running: Vec<Request>,
        waiting: Vec<Request>,
        groups: Vec<Group>,
        now: Instant,
    ) -> Self {
        Self {
            running,
            waiting,
            groups,
            now,
        }
    }

    /// The requests that hold contexts on a group, in arrival order.
    pub fn running(&self) -> impl Iterator<Item = &Request> + Clone {
        self.running.iter()
    }

    /// The requests that wait for their first step, in arrival order.
    pub fn waiting(&self) -> impl Iterator<Item = &Request> + Clone {
        self.waiting.iter()
    }

    /// The deployment's groups, indexed by [`GroupId`].
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The instant of this step.
    pub fn now(&self) -> Instant {
        self.now
    }
}

/// One group's resources.
#[derive(Debug, Serialize, Deserialize)]
pub struct Group {
    pub(crate) id: GroupId,
    pub(crate) free: u32,
    pub(crate) load: u32,
    pub(crate) running: Vec<Request>,
    /// The functions the group's runner prepared shapes of ([`Group::serves`]).
    #[serde(default)]
    pub(crate) functions: Vec<String>,
}

impl Group {
    /// Group `id`, with room for `free` more positions, computing `running`.
    pub fn new(id: GroupId, free: u32, running: Vec<Request>) -> Self {
        let load = u32::try_from(running.len()).unwrap_or(u32::MAX);
        Self {
            id,
            free,
            load,
            running,
            functions: Vec::new(),
        }
    }

    /// Group `id`, with room for `free` more positions, an explicit active-request `load`, and the
    /// materialized `running` request views (used by routing snapshots that report load without
    /// enumerating unrelated requests).
    pub fn with_load(id: GroupId, free: u32, load: u32, running: Vec<Request>) -> Self {
        Self {
            id,
            free,
            load,
            running,
            functions: Vec::new(),
        }
    }

    /// The group, whose runner prepared shapes of the functions `functions` (the functions of
    /// the buckets its warm-up returned). A group the base states no function of serves none.
    #[must_use]
    pub fn serving<F: Into<String>>(mut self, functions: impl IntoIterator<Item = F>) -> Self {
        self.functions = functions.into_iter().map(Into::into).collect();
        self
    }

    /// The group's index.
    pub fn id(&self) -> GroupId {
        self.id
    }

    /// The positions the group's device memory still holds: the bytes of its arena no request
    /// holds, over the fewest bytes a position of one of the group's appended contexts takes. An
    /// estimate a schedule reads, not a promise: a step's reservation is placed when it
    /// launches.
    pub fn free(&self) -> u32 {
        self.free
    }

    /// Active requests currently assigned to this group.
    pub fn load(&self) -> usize {
        self.load as usize
    }

    /// The requests whose private contexts the group holds.
    pub fn running(&self) -> impl Iterator<Item = &Request> + Clone {
        self.running.iter()
    }

    /// How many of the positions `request` reads next the group already holds: what a routing
    /// decision gains by choosing it.
    pub fn hit(&self, request: &Request) -> u32 {
        base::group_hit(self.id as u32, request.id().0)
    }

    /// Whether the group's runner prepared a shape of `function`: a step of a request whose
    /// `Forward` names `function` runs on the group only then.
    pub fn serves(&self, function: &str) -> bool {
        self.functions.iter().any(|served| served == function)
    }
}

/// A group's shortage of device memory.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Shortage {
    pub(crate) group: GroupId,
    pub(crate) positions: u32,
}

impl Shortage {
    /// Group `group`'s shortage of `positions`.
    pub fn new(group: GroupId, positions: u32) -> Self {
        Self { group, positions }
    }

    /// The group that is short.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// How many positions it is short of.
    pub fn positions(&self) -> u32 {
        self.positions
    }
}

/// The identifier of a shared block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u64);

/// A shared block of contexts, as a schedule sees it.
#[derive(Debug, Serialize, Deserialize)]
pub struct Block {
    pub(crate) id: BlockId,
    pub(crate) holders: u32,
    pub(crate) used_at: Instant,
    pub(crate) positions: u32,
}

impl Block {
    /// Block `id`, referred to by `holders` records, last read at `used_at`, of `positions`.
    pub fn new(id: BlockId, holders: u32, used_at: Instant, positions: u32) -> Self {
        Self {
            id,
            holders,
            used_at,
            positions,
        }
    }

    /// The block's identifier.
    pub fn id(&self) -> BlockId {
        self.id
    }

    /// The records that still refer to the block: requests that run, and requests a handler
    /// keeps open after their last step because the client will continue them.
    pub fn holders(&self) -> u32 {
        self.holders
    }

    /// When a step last read the block.
    pub fn used_at(&self) -> Instant {
        self.used_at
    }

    /// The least-recently-used eviction key of the block (Linux's LRU lists): when a step last
    /// read it, while no request holds it; `None` for a held block, which a shortage keeps. The
    /// block order of [`reclaim`] for a schedule that gives up the least recently read first.
    pub fn lru(&self) -> Option<Instant> {
        (self.holders == 0).then_some(self.used_at)
    }

    /// The positions the block holds.
    pub fn positions(&self) -> u32 {
        self.positions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::RequestId;

    fn requests() -> Vec<Request> {
        (1..=3)
            .map(|id| Request::new(RequestId(id), None))
            .collect()
    }

    fn groups() -> Vec<Group> {
        (0..2).map(|id| Group::new(id, 0, Vec::new())).collect()
    }

    #[test]
    fn a_budget_split_off_keeps_at_most_what_it_was_asked_and_returns_the_rest() {
        let mut budget = Budget {
            tokens: 100,
            requests: 4,
            buckets: vec![bucket("decode", 8, 8)],
        };

        let rest = budget.split_off(30, 8);

        assert_eq!((budget.tokens, budget.requests), (30, 4));
        assert_eq!((rest.tokens, rest.requests), (70, 0));
        assert_eq!(rest.buckets, budget.buckets);
    }

    #[test]
    fn an_answer_crosses_the_boundary_as_positions_and_comes_back_as_the_picks_lent() {
        // The host lends three requests and two groups, the requests in the order 3, 1, 2.
        let decoded: Vec<(usize, Vec<(usize, u32)>)> = Brand::new(|host| {
            let (first, rest) = host
                .candidates(requests())
                .partition(|request| request.id().0 == 3);
            let mut lent_requests: Vec<Option<Pick<'_, Request>>> = Vec::new();
            for (pick, _) in first.split().into_iter().chain(rest.split()) {
                lent_requests.push(Some(pick));
            }
            let lent_groups: Vec<Option<Pick<'_, Group>>> = host
                .candidates(groups())
                .split()
                .into_iter()
                .map(|(pick, _)| Some(pick))
                .collect();

            // The instance lends the views again, in the order they crossed, and its schedule
            // computes request 1 on group 1.
            let crossed = [3, 1, 2]
                .map(|id| Request::new(RequestId(id), None))
                .to_vec();
            let wire = Brand::new(|guest| {
                let request = guest
                    .candidates(crossed)
                    .split()
                    .into_iter()
                    .find(|(_, view)| view.id() == RequestId(1))
                    .map(|(pick, _)| pick)
                    .unwrap();
                let group = guest.candidates(groups()).split().remove(1).0;
                let mut batch = Batch::new(group);
                batch.push(request, NonZeroU32::MIN);
                vec![batch].encode(&guest)
            });
            assert_eq!(wire, [(1, vec![(1, NonZeroU32::MIN)])]);

            let mut lent = (lent_requests, lent_groups);
            let answer = <Vec<Batch<'_>> as Answer<'_>>::decode(wire, &mut lent).unwrap();
            answer
                .into_iter()
                .map(|batch| {
                    let work = batch
                        .work
                        .into_iter()
                        .map(|work| (host.integer(work.request), work.tokens.get()))
                        .collect();
                    (host.integer(batch.group), work)
                })
                .collect()
        });

        // Position 1 crossed for request 1, lent at index 0.
        assert_eq!(decoded, [(1, vec![(0, 1)])]);
    }

    #[test]
    fn a_position_of_no_candidate_or_named_twice_is_refused() {
        Brand::new(|host| {
            let mut lent: Vec<Option<Pick<'_, Request>>> = host
                .candidates(requests())
                .split()
                .into_iter()
                .map(|(pick, _)| Some(pick))
                .collect();

            assert!(interface::picked(&mut lent, 3).is_err());
            assert!(interface::picked(&mut lent, 2).is_ok());
            assert!(interface::picked(&mut lent, 2).is_err());
        });
    }

    fn bucket(function: &'static str, tokens: u32, requests: u32) -> Bucket {
        Bucket {
            function: function.into(),
            tokens,
            requests,
            micros: 0,
            capacity: 0,
            flags: 0,
            microbatches: 1,
        }
    }

    #[test]
    fn a_call_fits_the_smallest_bucket_of_its_function_that_holds_its_tokens_and_requests() {
        let buckets = [
            bucket("decode", 1, 1),
            bucket("decode", 8, 8),
            bucket("decode", 32, 32),
            bucket("prefill", 512, 4),
            bucket("prefill", 2048, 4),
        ];

        // Five decoding requests take the decode bucket of eight rows.
        let fit = Bucket::fit(&buckets, &Forward::new("decode", 5), 5);
        assert_eq!(fit, Some(bucket("decode", 8, 8)));

        // A prompt of five tokens is a prefill, which no decode bucket holds.
        let fit = Bucket::fit(&buckets, &Forward::new("prefill", 5), 1);
        assert_eq!(fit, Some(bucket("prefill", 512, 4)));

        // More requests than any bucket of the function holds fit none.
        assert_eq!(
            Bucket::fit(&buckets, &Forward::new("prefill", 600), 5),
            None
        );
        assert_eq!(Bucket::fit(&buckets, &Forward::new("decode", 33), 33), None);
    }

    #[test]
    fn a_progress_bucket_strides_its_rows_and_a_packed_bucket_does_not() {
        let progress = |tokens, requests| Bucket {
            flags: Bucket::PROGRESS,
            ..bucket("verify", tokens, requests)
        };

        // Eight rows of a verification of three drafts each take four tokens.
        assert_eq!(progress(32, 8).stride(), 4);
        // A decode takes one token a row.
        assert_eq!(progress(8, 8).stride(), 1);
        // A shape of no rows is read as one row.
        assert_eq!(progress(4, 0).stride(), 4);

        // A prompt chunk's rows lie back to back at any count: no stride.
        assert_eq!(bucket("prefill", 2048, 4).stride(), 0);
    }

    #[test]
    fn a_group_serves_the_functions_its_runner_prepared_as_the_base_sent_them() {
        let group = Group::new(1, 4096, Vec::new()).serving(["decode", "verify"]);

        // The view crosses to the schedule's instance as the base encodes it.
        let group: Group = crate::abi::decode(&crate::abi::encode(&group).unwrap()).unwrap();
        assert!(group.serves("decode"));
        assert!(group.serves("verify"));
        assert!(!group.serves("prefill"));

        // A group the base states no function of serves none.
        assert!(!Group::new(0, 4096, Vec::new()).serves("decode"));
    }
}
