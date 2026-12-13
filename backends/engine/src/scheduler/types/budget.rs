//! Scheduler clock abstraction, step budget, and worker-group bucket ceilings.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use proto::config::{SchedulerConfig, Tuning};

use crate::batch::Capacity;

/// The time the scheduler's own bounds are read on: the bound of a placement the pool withholds
/// (`Scheduler::defer_withheld`). A serving scheduler reads the wall clock; a scheduler driven
/// step by step, as a test harness drives it, reads a time its driver advances
/// ([`Clock::driven`]), so its decisions do not depend on how fast the host runs it.
#[derive(Clone, Debug, Default)]
pub struct Clock {
    /// The driven time: its start and the nanoseconds advanced since; `None` for the wall clock.
    driven: Option<(Instant, Arc<std::sync::atomic::AtomicU64>)>,
}

impl Clock {
    /// A clock its holder advances ([`Clock::advance`]), starting now.
    pub fn driven() -> Self {
        Self {
            driven: Some((Instant::now(), Arc::default())),
        }
    }

    /// Advances a driven clock by `by`; the wall clock advances by itself.
    pub fn advance(&self, by: Duration) {
        if let Some((_, nanos)) = &self.driven {
            let by = u64::try_from(by.as_nanos()).unwrap_or(u64::MAX);
            nanos.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The time now.
    pub fn now(&self) -> Instant {
        match &self.driven {
            Some((start, nanos)) => {
                *start + Duration::from_nanos(nanos.load(std::sync::atomic::Ordering::Relaxed))
            }
            None => Instant::now(),
        }
    }
}

/// The base's clock, in seconds since the Unix epoch, at the instant `at`.
pub(in crate::scheduler) fn unix_secs(at: Instant) -> f64 {
    registry::clock::at(at) as f64 / 1e9
}

/// What one step may assemble: the step values of the
/// snapshot the step began with, lowered to what the groups' workers captured.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Budget {
    /// The configuration revision the values are of, which the step's batches name.
    pub(crate) revision: u64,
    /// Tokens of the step.
    pub(crate) tokens: u32,
    /// Calls of the step.
    pub(crate) calls: usize,
    /// Prompt tokens one request prefills in the step, at most `tokens`.
    pub(crate) chunk: u32,
    /// Waiting requests before a submission is refused; unbounded when `None`.
    pub(crate) queued: Option<usize>,
    /// Whether the step reads and writes cached prefixes, where the group's cache does.
    pub(crate) prefix_caching: bool,
    /// Whether the step offloads pages to the host tier, where the group's cache does.
    pub(crate) host_tier: bool,
    /// The bytes the copies started with each of the step's batches move together over the
    /// batch's group, which the batch carries to every rank.
    pub(crate) copy_budget: u64,
    /// The state blocks a running request of a model that keeps a recurrent state holds: its
    /// live block, and in a deployment that speculates a block per token a verification
    /// evaluates (`crate::batch::cache::state_blocks`).
    pub(crate) state_blocks: u32,
}

impl Budget {
    /// The budget of a step under `tuning` within `ceilings`, for a scheduler resolved to
    /// `config`: a value the snapshot leaves unstated is the scheduler's own (the step's tokens:
    /// the widest captured prefill bucket's, else the longest sequence) or the step's tokens (the
    /// prefill chunk); the calls are at most the running requests; every value is at least one
    /// and at most what the workers captured.
    pub(crate) fn of(tuning: &Tuning, ceilings: &Ceilings, config: &SchedulerConfig) -> Self {
        let count = |value: NonZeroUsize| u32::try_from(value.get()).unwrap_or(u32::MAX);
        let resolved = u32::try_from(config.max_num_batched_tokens).unwrap_or(u32::MAX);
        let tokens = tuning
            .max_num_batched_tokens
            .map_or(resolved, count)
            .clamp(1, ceilings.tokens.max(1));
        let chunk = tuning
            .chunked_prefill_size
            .map_or(tokens, count)
            .clamp(1, tokens);
        let calls = tuning
            .max_batch
            .get()
            .min(ceilings.rows)
            .min(config.max_running_requests)
            .max(1);
        Self {
            revision: tuning.revision,
            tokens,
            calls,
            chunk,
            queued: tuning.max_queued_requests.map(NonZeroUsize::get),
            prefix_caching: tuning.prefix_caching,
            host_tier: tuning.host_tier,
            copy_budget: tuning.copy_budget.unwrap_or(0),
            state_blocks: crate::batch::cache::state_blocks(
                u32::try_from(config.draft_tokens).unwrap_or(u32::MAX),
            ),
        }
    }
}

/// What a scheduler's groups bound its steps to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceilings {
    /// Tokens of one step, and of one prefill chunk: the widest prefill bucket the workers
    /// captured; `u32::MAX` when they captured none, and nothing binds.
    pub tokens: u32,
    /// Calls of one step: the largest bucket's rows; `usize::MAX` when none binds.
    pub rows: usize,
}

/// The ceilings of a scheduler whose workers captured the buckets of `capacities`: the step's
/// tokens and a prefill chunk at most the widest prefill bucket's tokens, its calls at most the
/// largest bucket's rows. A bound no captured bucket states (no group captured a prefill, or any,
/// bucket: no such batch is formed) does not bind.
pub fn ceilings<'a>(capacities: impl IntoIterator<Item = &'a Capacity>) -> Ceilings {
    let buckets: Vec<&crate::batch::Shape> = capacities
        .into_iter()
        .flat_map(|capacity| &capacity.buckets)
        .collect();

    let tokens = buckets
        .iter()
        .filter(|shape| shape.is_prefill())
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX);
    let rows = buckets
        .iter()
        .map(|shape| shape.rows as usize)
        .max()
        .unwrap_or(usize::MAX);

    Ceilings { tokens, rows }
}
