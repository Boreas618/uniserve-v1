//! A deployment of the scheduler's suite: one schedule, `Ranked`, which covers the built-in one.
//!
//! `Ranked` serves requests by their priority, the lowest first, then by arrival: each its pending
//! tokens up to the chunk, running requests and waiting ones alike, admitting a waiting request
//! to group 0. A request of priority [`TRAP`] makes it panic, which traps its instance; one of
//! priority [`EXCESS`] makes it ask one token more than the request has pending, a value the
//! interface refuses.

use uniserve::register;
use uniserve::request::Request;
use uniserve::schedule::{Batch, Budget, Queue, Schedule, Shortage, Victim};

/// The priority of a request whose presence makes `pick` panic.
const TRAP: i32 = -1;

/// The priority of a request `pick` asks one token too many of.
const EXCESS: i32 = -2;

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
            if request.priority() == TRAP {
                panic!("a request of priority {TRAP}");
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
}

fn main() {
    register::schedule(Ranked);
}
