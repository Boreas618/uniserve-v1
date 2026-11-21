//! The schedule interface: who computes, on which group, how much.

use std::borrow::Cow;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::base;
use crate::interface;
use crate::options::Options;
pub use crate::request::GroupId;
use crate::request::{Forward, Request, RequestId};
use crate::stats::Series;
use crate::time::Instant;

/// A schedule. A step's work is a set of (request, group, tokens): once those are decided,
/// nothing else about the step is open. Which waiting requests end without running is decided
/// before it (`reject`), and what gives way in a shortage when it arises (`preempt`).
#[interface]
pub trait Schedule {
    /// Every step: the batch of each group.
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch>;

    /// When a group is short of memory: what gives way, private contexts of requests and
    /// shared blocks alike, in the order the base takes them.
    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim>;

    /// Every step, before `pick` on the same queue: the waiting requests that end now without
    /// running, each answered with an error (an overload, a quota, a deadline it can no longer
    /// meet). A waiting request neither rejected nor placed in a batch waits.
    ///
    /// Each id must be one of `queue.waiting()` whose admission has not started
    /// ([`Request::admitting`]), named once. An answer that names any other is refused whole:
    /// the base rejects none of it and forms nothing of the step, as for a refused `pick`. The
    /// base rejects exactly the requests the answer names, and `pick` is then handed the queue
    /// without them.
    fn reject(&mut self, queue: &Queue) -> Vec<RequestId>;
}

/// The work of one group in one step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Batch {
    pub group: GroupId,
    pub work: Vec<Work>,
    /// The tokens of the batch that belong to requests still in prefill.
    prefill: u32,
}

impl Batch {
    /// An empty batch for `group`.
    pub fn new(group: &Group) -> Self {
        Self {
            group: group.id,
            work: Vec::new(),
            prefill: 0,
        }
    }

    /// The batch the base computed for `group`: `work`, of which `prefill` tokens belong to
    /// requests that had generated nothing. What the base hands a probe as a span's batch.
    pub fn computed(group: GroupId, work: Vec<Work>, prefill: u32) -> Self {
        Self {
            group,
            work,
            prefill,
        }
    }

    /// Computes `tokens` tokens of `request` in this batch.
    pub fn push(&mut self, request: &Request, tokens: u32) {
        if request.generated() == 0 {
            self.prefill += tokens;
        }

        self.work.push(Work {
            request: request.id(),
            tokens,
        });
    }

    /// The tokens the batch computes for requests that have generated nothing yet.
    pub fn prefill_tokens(&self) -> u32 {
        self.prefill
    }

    /// The tokens the batch computes.
    pub fn tokens(&self) -> u32 {
        self.work.iter().map(|work| work.tokens).sum()
    }
}

/// The tokens one request computes in one step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Work {
    pub request: RequestId,
    pub tokens: u32,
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
    /// [`Self::PROGRESS`], [`Self::VERIFY`], [`Self::JOIN`], [`Self::HOST`]. `0` denotes an
    /// ingest step.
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
    /// Token-generating step (single-token decode or speculative verification).
    pub const PROGRESS: u8 = 1 << 0;
    /// Speculative verification step (verifies committed token plus drafts).
    pub const VERIFY: u8 = 1 << 1;
    /// Auxiliary expert-parallel union join bucket.
    pub const JOIN: u8 = 1 << 2;
    /// Host-side execution bucket outside device graph sizing.
    pub const HOST: u8 = 1 << 3;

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

/// What a schedule reads: read-only views of state the base holds.
#[derive(Debug, Serialize, Deserialize)]
pub struct Queue {
    pub(crate) running: Vec<Request>,
    pub(crate) waiting: Vec<Request>,
    pub(crate) groups: Vec<Group>,
    pub(crate) now: Instant,
    /// Lazily cached serving options for this queue snapshot, skipped on the wire so repeated
    /// `queue.options()` calls within one scheduling step cross the boundary at most once.
    #[serde(skip)]
    options: OnceLock<Options>,
}

impl Queue {
    /// The view the base hands a schedule at `now`.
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
            options: OnceLock::new(),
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

    /// The options that serve.
    pub fn options(&self) -> Options {
        self.options
            .get_or_init(|| match crate::abi::decode(&base::queue_options()) {
                Ok(options) => options,
                Err(error) => panic!("the base's options: {error}"),
            })
            .clone()
    }

    /// The time series named `name`.
    pub fn stats(&self, name: &str) -> Series {
        Series {
            id: base::series(name),
        }
    }
}

/// One group's resources.
#[derive(Debug, Serialize, Deserialize)]
pub struct Group {
    pub(crate) id: GroupId,
    pub(crate) free: u32,
    pub(crate) load: u32,
    pub(crate) running: Vec<Request>,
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
        }
    }

    /// The group's index.
    pub fn id(&self) -> GroupId {
        self.id
    }

    /// The positions the group's free device memory still holds.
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
}

/// A group's shortage of device memory.
#[derive(Debug, Serialize, Deserialize)]
pub struct Shortage {
    pub(crate) group: GroupId,
    pub(crate) positions: u32,
    pub(crate) blocks: Vec<Block>,
}

impl Shortage {
    /// Group `group`'s shortage of `positions`, over the shared blocks it holds.
    pub fn new(group: GroupId, positions: u32, blocks: Vec<Block>) -> Self {
        Self {
            group,
            positions,
            blocks,
        }
    }

    /// The group that is short.
    pub fn group(&self) -> GroupId {
        self.group
    }

    /// How many positions it is short of.
    pub fn positions(&self) -> u32 {
        self.positions
    }

    /// The shared blocks the group holds, on its devices and in its host's memory.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
}

/// What gives way in a shortage, in the order a schedule returns them.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Victim {
    /// A request gives up its private contexts; it continues from the shared blocks later.
    Request(RequestId),
    /// A shared block is dropped; a request that reads it later computes it again.
    Block(BlockId),
}

impl From<&Request> for Victim {
    fn from(request: &Request) -> Self {
        Self::Request(request.id())
    }
}

impl From<&Block> for Victim {
    fn from(block: &Block) -> Self {
        Self::Block(block.id)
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

    /// The block's identifier, which a [`Victim::Block`] names.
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

    /// The positions the block holds.
    pub fn positions(&self) -> u32 {
        self.positions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(Bucket::fit(&buckets, &Forward::new("prefill", 600), 5), None);
        assert_eq!(Bucket::fit(&buckets, &Forward::new("decode", 33), 33), None);
    }
}
