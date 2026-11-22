//! Prefill and decode disaggregation and its ratio: a schedule whose first groups compute
//! prompts and whose other groups compute decodes, as many of each as the demand asks.
//!
//! Requests that have produced no token (`generated() == 0`) are admitted to the prefill
//! groups; requests that have are computed on the decode groups. A request that produced its
//! first token on a prefill group appears in a decode group's batch, the one computing the
//! fewest requests, and the base moves its contexts there (a handoff). A prompt continues on the
//! group it began on, so a change of the ratio moves no prompt half computed.
//!
//! How many groups prefill follows the demand the queue shows: the tokens waiting in prefill
//! (every pending token of the requests with no token yet) against the tokens waiting in decode
//! (the pending tokens of the others), each smoothed over about a second of the base's clock
//! (an exponentially weighted moving average) so that one step's burst does not move the ratio.
//! The groups are divided in proportion, at least one of each when there are two or more; with
//! one group, that group computes both. Called by the leader over the replicas as groups, the
//! same rule sends a new request to a prefill replica and, asked again once it has a token, to a
//! decode replica.
//!
//! In a shortage, the shared blocks no record holds are given up first, the least recently read
//! first; then the short group's running requests, the latest arrival first.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};
use evoserve::time::Instant;

/// The time constant of the demand's moving average, in seconds.
const SMOOTHING: f64 = 1.0;

/// Prompts on the first groups, decodes on the others.
#[derive(Default)]
pub struct Disaggregation {
    /// The smoothed tokens waiting in prefill and in decode. Soft state: a replaced package
    /// starts again from the next queue it reads.
    prefill: f64,
    decode: f64,
    /// When the averages last took a queue in; `None` before the first.
    at: Option<Instant>,
}

impl Disaggregation {
    /// Takes the demand the step's `requests` show into the averages, at the step's instant.
    fn observe(&mut self, requests: &Candidates<'_, Request>) {
        let (mut prefill, mut decode) = (0.0, 0.0);
        for request in requests.iter() {
            let pending = f64::from(request.pending());
            if request.generated() == 0 {
                prefill += pending;
            } else {
                decode += pending;
            }
        }

        // The weight of the new reading grows with the time since the last one.
        let now = Instant::now();
        let weight = match self.at {
            None => 1.0,
            Some(at) => 1.0 - (-(now - at).as_secs_f64() / SMOOTHING).exp(),
        };
        self.prefill += weight * (prefill - self.prefill);
        self.decode += weight * (decode - self.decode);
        self.at = Some(now);
    }

    /// How many of `groups` groups prefill: in proportion to the demand, at least one of each
    /// when there are two or more, every group when there is one.
    fn prefill_groups(&self, groups: usize) -> usize {
        if groups < 2 {
            return groups;
        }

        let total = self.prefill + self.decode;
        let share = if total > 0.0 {
            self.prefill / total
        } else {
            0.5
        };

        ((groups as f64 * share).round() as usize).clamp(1, groups - 1)
    }
}

/// The index among the lent `groups` of the group that holds `request`; `None` for a waiting
/// request or one whose group is not lent.
fn holding(groups: &[Group], request: &Request) -> Option<usize> {
    let group = request.group()?;
    groups.iter().position(|candidate| candidate.id() == group)
}

impl Schedule for Disaggregation {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        self.observe(&requests);

        let chunk =
            NonZeroU32::new(schedule::options().chunked_prefill_size).unwrap_or(NonZeroU32::MIN);
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        // The first `split` groups, in the order they are lent, prefill.
        let split = self.prefill_groups(groups.len());
        // With one group, it computes both phases.
        let decoders = if split == groups.len() {
            0..groups.len()
        } else {
            split..groups.len()
        };
        let mut batches: Vec<Batch<'s>> = picks.into_iter().map(Batch::new).collect();

        // What the step may still compute: tokens, and requests.
        let mut tokens = budget.tokens;
        let mut requests_left = budget.requests;
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let (decodes, prompts) = running.partition(|request| request.generated() > 0);

        // Decodes first: on a decode group they stay; on a prefill group they move to the
        // decode group computing the fewest requests.
        for (pick, request) in decodes.split() {
            let Some(held) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(tokens);
            let Some(take) = NonZeroU32::new(take).filter(|_| requests_left > 0) else {
                continue;
            };

            let index = if decoders.contains(&held) {
                held
            } else {
                let Some(index) = decoders
                    .clone()
                    .min_by_key(|&index| (load[index], Reverse(free[index]), index))
                else {
                    continue;
                };
                load[held] -= 1;
                load[index] += 1;
                index
            };

            batches[index].push(pick, take);
            free[index] = free[index].saturating_sub(take.get());
            tokens -= take.get();
            requests_left -= 1;
        }

        // Prompts in progress continue where they began.
        for (pick, request) in prompts.split() {
            let Some(index) = holding(&groups, &request) else {
                continue;
            };
            let take = request.pending().min(chunk.get()).min(tokens);
            let Some(take) = NonZeroU32::new(take).filter(|_| requests_left > 0) else {
                continue;
            };

            batches[index].push(pick, take);
            free[index] = free[index].saturating_sub(take.get());
            tokens -= take.get();
            requests_left -= 1;
        }

        // New prompts go to the prefill group with the most room, first come, first served.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            // Once the step's tokens or requests are spent, every later request waits too.
            let Some(room) = NonZeroU32::new(tokens).filter(|_| requests_left > 0) else {
                break;
            };

            let Some(index) = (0..split).max_by_key(|&index| (free[index], Reverse(index))) else {
                break;
            };
            if pending.get() > free[index] {
                break;
            }

            let take = pending.min(chunk).min(room);
            batches[index].push(pick, take);
            free[index] -= pending.get();
            load[index] += 1;
            tokens -= take.get();
            requests_left -= 1;
        }

        batches
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        let mut blocks: Vec<(Pick<'s, Block>, Block)> = blocks
            .split()
            .into_iter()
            .filter(|(_, block)| block.holders() == 0)
            .collect();
        blocks.sort_by_key(|(_, block)| block.used_at());

        let mut requests: Vec<(Pick<'s, Request>, Request)> = requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.group() == Some(shortage.group()))
            .collect();
        requests.sort_by_key(|(_, request)| Reverse(request.arrived_at()));

        blocks
            .into_iter()
            .map(|(block, _)| Victim::Block(block))
            .chain(
                requests
                    .into_iter()
                    .map(|(request, _)| Victim::Request(request)),
            )
            .collect()
    }

    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

/// Registers the schedule.
pub fn register() {
    register::schedule(Disaggregation::default());
}

#[cfg(test)]
mod tests {
    use evoserve::schedule::BlockId;
    use evoserve_testing::{Base, Record, budget};

    use super::*;

    fn waiting(arrived_at: u64, pending: u32) -> Record {
        Record {
            arrived_at,
            pending,
            ..Record::default()
        }
    }

    fn decoding(arrived_at: u64, group: usize) -> Record {
        Record {
            arrived_at,
            pending: 1,
            generated: 1,
            group: Some(group),
            ..Record::default()
        }
    }

    #[test]
    fn prompts_go_to_the_prefill_group_and_decodes_to_the_decode_group() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, decoding(2, 1));
        base.record(3, waiting(3, 200));
        let work = base.pick(
            &mut Disaggregation::default(),
            &[4096, 4096],
            budget(8192, 256),
        );

        // Request 1 produced its first token on group 0 and moves to group 1.
        assert_eq!(work, [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_replica_then_transferred_to_a_decode_replica() {
        let mut base = Base::default();
        let mut schedule = Disaggregation::default();
        base.record(1, waiting(1, 64));

        let first = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(first, [(0, 1, 64)]);

        // Asked again once the request has a token, on the replica that computed its prompt.
        *base.record_mut(1) = decoding(1, 0);
        let second = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));
        assert_eq!(second, [(1, 1, 1)]);
    }

    #[test]
    fn one_group_computes_both_phases() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, waiting(2, 300));
        let work = base.pick(&mut Disaggregation::default(), &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_ratio_follows_the_demand_the_queue_shows() {
        // Four groups and prompts that outweigh the decodes three to one: three prefill.
        let mut base = Base::default();
        base.record(1, decoding(1, 3));
        for id in 2..=4 {
            base.record(id, waiting(id, 1));
        }
        let work = base.pick(
            &mut Disaggregation::default(),
            &[100, 201, 200, 100],
            budget(8192, 256),
        );
        // Each prompt goes to the prefill group with the most room (the lower index among
        // equals): 1, then 1 again, then 2; the decode stays on group 3.
        assert_eq!(work, [(1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 1, 1)]);

        // Decodes that outweigh the prompts: one group prefills, three decode.
        let mut base = Base::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 0));
        }
        base.record(7, waiting(7, 2));
        let work = base.pick(
            &mut Disaggregation::default(),
            &[4096; 4],
            budget(8192, 256),
        );
        let groups: Vec<usize> = work.iter().map(|(group, ..)| *group).collect();
        assert_eq!(groups, [0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn one_step_s_burst_does_not_move_the_ratio_but_a_lasting_change_does() {
        let mut base = Base::default();
        let mut schedule = Disaggregation::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 3));
        }
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // A burst of prompts 10 ms later: the average barely moves.
        base.record(7, waiting(7, 60));
        base.at(10_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 1);

        // The prompts still wait five seconds later: three groups prefill.
        base.at(5_000_000_000);
        base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(schedule.prefill_groups(4), 3);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 1));
        base.record(2, decoding(2, 1));
        let blocks = vec![
            Block::new(BlockId(1), 0, Instant::from_nanos(8), 16),
            Block::new(BlockId(2), 0, Instant::from_nanos(3), 16),
        ];

        let given = base.preempt(&mut Disaggregation::default(), Shortage::new(1, 16), blocks);

        assert_eq!(given, ["block 2", "block 1", "request 2", "request 1"]);
    }
}
