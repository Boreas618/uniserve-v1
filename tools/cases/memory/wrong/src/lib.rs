//! Wrong policies on purpose (case 5, point 2): a [`Schedule`] that wraps another one and, with
//! probability [`Wrong::probability`] per call of the kinds it corrupts, returns instead a value
//! drawn from the ones the interface does not allow. Every illegal value it returns is counted in
//! the counter [`ILLEGAL`], labelled by its kind, so that a run holds the base's refusals
//! (`evoserve_schedule_refusals_total`) to it.
//!
//! The kinds, each a value the architecture documentation states the base refuses:
//!
//! | Kind | Calls | The value |
//! | --- | --- | --- |
//! | [`Kind::Schedule`] | `pick` | a batch beyond the step's token budget; a request twice in one batch; more tokens than a request has pending |
//! | [`Kind::Route`] | `pick` | a stale route: a batch of a group that is not one of the queue's, or a running request in a group other than the one that holds it |
//! | [`Kind::Reclaim`] | `preempt` | a victim request that does not run; a victim block the shortage did not state |
//!
//! The draws come from a generator of the package's own (xorshift64*, seeded by the deployment), so
//! a run's sequence of illegal values is the seed's and nothing else's.

use std::collections::HashSet;

use evoserve::request::RequestId;
use evoserve::schedule::{Batch, BlockId, Budget, Queue, Schedule, Shortage, Victim, Work};

/// The counter of the illegal values the wrapper returned, labelled `kind` and `value`.
pub const ILLEGAL: &str = "wrong_values_total";

/// Which calls the wrapper corrupts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The batches of `pick`: the budget, a duplicate, the pending tokens.
    Schedule,
    /// The groups of `pick`: a group that left, a request moved off the group that holds it.
    Route,
    /// The victims of `preempt`.
    Reclaim,
}

/// The wrapper of `inner`.
pub struct Wrong<S> {
    pub inner: S,
    /// The kinds of calls it corrupts.
    pub kinds: Vec<Kind>,
    /// The probability, per call of a kind it corrupts, of an illegal value in place of the
    /// inner schedule's.
    pub probability: f64,
    state: u64,
}

impl<S> Wrong<S> {
    /// `inner`, corrupting the calls of `kinds` with `probability`, its draws seeded by `seed`.
    pub fn new(inner: S, kinds: Vec<Kind>, probability: f64, seed: u64) -> Self {
        Self {
            inner,
            kinds,
            probability,
            // xorshift's state is never zero.
            state: seed.max(1),
        }
    }

    /// The next draw of the generator, uniform in [0, 2^64).
    fn next(&mut self) -> u64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        self.state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Whether this call of `kind` returns an illegal value.
    fn corrupts(&mut self, kind: Kind) -> bool {
        self.kinds.contains(&kind)
            && (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= self.probability
    }

    /// A choice among `n`.
    fn pick_of(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn count(kind: &str, value: &str) {
    evoserve::counter!(ILLEGAL, "kind" => kind, "value" => value).increment(1);
}

impl<S: Schedule> Schedule for Wrong<S> {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let mut batches = self.inner.pick(queue, budget);

        if self.corrupts(Kind::Schedule) {
            let running: Vec<_> = queue.running().collect();
            match self.pick_of(3) {
                // More tokens than the step's budget: one running request's work grown past it.
                0 if !running.is_empty() => {
                    let request = running[self.pick_of(running.len())];
                    let group = request.group().unwrap_or(0);
                    batches.retain(|batch| batch.group != group);
                    batches.push(Batch::computed(
                        group,
                        vec![Work {
                            request: request.id(),
                            tokens: budget.tokens.saturating_add(1),
                        }],
                        0,
                    ));
                    count("schedule", "beyond_budget");
                }
                // A request twice in one batch.
                1 if batches.iter().any(|batch| !batch.work.is_empty()) => {
                    let batch = batches
                        .iter_mut()
                        .find(|batch| !batch.work.is_empty())
                        .expect("a batch with work");
                    let first = batch.work[0].clone();
                    batch.work.push(first);
                    count("schedule", "twice");
                }
                // More tokens than the request has pending.
                _ if !running.is_empty() => {
                    let request = running[self.pick_of(running.len())];
                    let group = request.group().unwrap_or(0);
                    batches.retain(|batch| batch.group != group);
                    batches.push(Batch::computed(
                        group,
                        vec![Work {
                            request: request.id(),
                            tokens: request.pending().saturating_add(1),
                        }],
                        0,
                    ));
                    count("schedule", "beyond_pending");
                }
                _ => {}
            }
        } else if self.corrupts(Kind::Route) {
            let groups = queue.groups().len();
            let running: Vec<_> = queue.running().collect();
            if groups > 1 && !running.is_empty() && self.pick_of(2) == 0 {
                // A running request in a group other than the one that holds it.
                let request = running[self.pick_of(running.len())];
                let held = request.group().unwrap_or(0);
                let other = (held + 1 + self.pick_of(groups - 1)) % groups;
                for batch in &mut batches {
                    batch.work.retain(|work| work.request != request.id());
                }
                batches.push(Batch::computed(
                    other,
                    vec![Work {
                        request: request.id(),
                        tokens: 1,
                    }],
                    0,
                ));
                count("route", "other_group");
            } else if let Some(batch) = batches.iter_mut().find(|batch| !batch.work.is_empty()) {
                // A stale route: the work of a group the queue does not list.
                batch.group = groups + self.pick_of(4);
                count("route", "stale_group");
            }
        }
        batches
    }

    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim> {
        let mut victims = self.inner.preempt(queue, shortage);
        if self.corrupts(Kind::Reclaim) {
            if self.pick_of(2) == 0 {
                // A victim request that does not run: an identifier no request of the queue has.
                let known: HashSet<u64> = queue
                    .running()
                    .chain(queue.waiting())
                    .map(|r| r.id().0)
                    .collect();
                let mut id = self.next();
                while known.contains(&id) {
                    id = self.next();
                }
                victims.insert(0, Victim::Request(RequestId(id)));
                count("reclaim", "no_request");
            } else {
                // A victim block the shortage did not state.
                let stated: HashSet<u64> =
                    shortage.blocks().iter().map(|block| block.id().0).collect();
                let mut id = self.next();
                while stated.contains(&id) {
                    id = self.next();
                }
                victims.insert(0, Victim::Block(BlockId(id)));
                count("reclaim", "no_block");
            }
        }
        victims
    }
}
