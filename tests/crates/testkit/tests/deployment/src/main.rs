//! A deployment of the scheduler's suite: one schedule, `Ranked`, which covers the built-in one.
//!
//! `Ranked` serves requests by their priority, the lowest first, then by arrival: each its pending
//! tokens up to the chunk, running requests and waiting ones alike, admitting a waiting request
//! to group 0 while the group's free positions hold its pending tokens, as the schedule packages
//! do. A request of priority [`TRAP`] makes it panic, which traps its instance; one of
//! priority [`EXCESS`] makes it ask one token more than the request has pending, a value the
//! interface refuses.
//!
//! Its `reject` picks every waiting request of priority [`REJECTED`], and `pick` panics on being
//! lent one, so a rejected request that reached `pick` would trap the instance. A running request
//! of priority [`MOVED`] whose prompt is computed (it has one token pending) is computed on group
//! 1, whatever its own group.

use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};

/// The priority of a request whose presence makes `pick` panic.
const TRAP: i32 = -1;

/// The priority of a request `pick` asks one token too many of.
const EXCESS: i32 = -2;

/// The priority of a request `reject` picks while it waits.
const REJECTED: i32 = -3;

/// The priority of a running request `pick` places on group 1 once its prompt is computed.
const MOVED: i32 = -4;

struct Ranked;

impl Schedule for Ranked {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let chunk = schedule::options().chunked_prefill_size.max(1);
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        let mut batches: Vec<Batch<'s>> = picks.into_iter().map(Batch::new).collect();
        let mut ordered: Vec<(Pick<'s, Request>, Request)> = requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.pending() > 0)
            .collect();
        ordered.sort_by_key(|(_, request)| (request.priority(), request.arrived_at()));

        let (mut tokens, mut left) = (budget.tokens, budget.requests);
        for (pick, request) in ordered {
            match request.priority() {
                TRAP => panic!("a request of priority {TRAP}"),
                REJECTED => panic!("a request `reject` picked reached `pick`"),
                _ => {}
            }
            let take = match request.priority() {
                EXCESS => request.pending() + 1,
                _ => request.pending().min(chunk).min(tokens),
            };
            let Some(take) = NonZeroU32::new(take) else {
                break;
            };
            if left == 0 || take.get() > tokens {
                break;
            }
            // A running request computes on its group; a waiting one is admitted to group 0
            // while the group's free positions hold its pending tokens.
            let group = match (request.priority(), request.group()) {
                (MOVED, Some(_)) if request.pending() == 1 => 1,
                (_, group) => group.unwrap_or(0),
            };
            let Some(index) = groups.iter().position(|lent| lent.id() == group) else {
                continue;
            };
            if request.group().is_none() && request.pending() > groups[index].free() {
                continue;
            }
            batches[index].push(pick, take);
            tokens -= take.get();
            left -= 1;
        }
        batches
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        _shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        let blocks = blocks
            .split()
            .into_iter()
            .map(|(block, _)| Victim::Block(block));
        let mut running: Vec<(Pick<'s, Request>, Request)> = requests.split();
        running.sort_by_key(|(_, request)| std::cmp::Reverse(request.priority()));
        blocks
            .chain(
                running
                    .into_iter()
                    .map(|(request, _)| Victim::Request(request)),
            )
            .collect()
    }

    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.priority() == REJECTED)
            .map(|(request, _)| request)
            .collect()
    }
}

fn main() {
    register::schedule(Ranked);
}
