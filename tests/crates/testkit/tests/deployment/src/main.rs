//! A deployment of the scheduler's suite: one schedule, `Ranked`, which covers the built-in one.
//!
//! `Ranked` serves requests by their priority, the lowest first, then by arrival: each its pending
//! tokens up to the chunk, running requests and waiting ones alike, admitting a waiting request
//! to group 0. A request of priority [`TRAP`] makes it panic, which traps its instance; one of
//! priority [`EXCESS`] makes it ask one token more than the request has pending, a value the
//! interface refuses.
//!
//! Its `reject` names every waiting request of priority [`REJECTED`], and `pick` panics on being
//! handed one, so a rejected request that reached `pick` would trap the instance. A waiting
//! request of priority [`TWICE`] makes `reject` name it twice, an answer the interface refuses.

use uniserve::register;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Budget, Queue, Schedule, Shortage, Victim};

/// The priority of a request whose presence makes `pick` panic.
const TRAP: i32 = -1;

/// The priority of a request `pick` asks one token too many of.
const EXCESS: i32 = -2;

/// The priority of a request `reject` names while it waits.
const REJECTED: i32 = -3;

/// The priority of a request `reject` names twice while it waits.
const TWICE: i32 = -4;

struct Ranked;

impl Schedule for Ranked {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        let chunk = queue.options().chunked_prefill_size.max(1);
        let mut batches: Vec<Batch> = queue.groups().iter().map(Batch::new).collect();
        let mut ordered: Vec<&Request> = queue
            .running()
            .chain(queue.waiting())
            .filter(|request| request.pending() > 0)
            .collect();
        ordered.sort_by_key(|request| (request.priority(), request.arrived_at()));

        let (mut tokens, mut requests) = (budget.tokens, budget.requests);
        for request in ordered {
            match request.priority() {
                TRAP => panic!("a request of priority {TRAP}"),
                REJECTED => panic!("a request `reject` named reached `pick`"),
                _ => {}
            }
            let take = match request.priority() {
                EXCESS => request.pending() + 1,
                _ => request.pending().min(chunk).min(tokens),
            };
            if take == 0 || requests == 0 || take > tokens {
                break;
            }
            let group = request.group().unwrap_or(0);
            batches[group].push(request, take);
            tokens -= take;
            requests -= 1;
        }
        batches
    }

    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim> {
        let blocks = shortage.blocks().iter().map(Victim::from);
        let mut running: Vec<&Request> = queue.running().collect();
        running.sort_by_key(|request| std::cmp::Reverse(request.priority()));
        blocks
            .chain(running.into_iter().map(Victim::from))
            .collect()
    }

    fn reject(&mut self, queue: &Queue) -> Vec<RequestId> {
        let mut rejected = Vec::new();
        for request in queue.waiting().filter(|request| !request.admitting()) {
            match request.priority() {
                REJECTED => rejected.push(request.id()),
                TWICE => rejected.extend([request.id(), request.id()]),
                _ => {}
            }
        }
        rejected
    }
}

fn main() {
    register::schedule(Ranked);
}
