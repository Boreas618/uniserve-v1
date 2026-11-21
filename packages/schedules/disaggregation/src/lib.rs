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

use evoserve::register;
use evoserve::request::{Request, RequestId};
use evoserve::schedule::{Batch, Block, Budget, Group, Queue, Schedule, Shortage, Victim};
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
    /// Takes the demand `queue` shows into the averages.
    fn observe(&mut self, queue: &Queue) {
        let requests = queue.running().chain(queue.waiting());
        let (mut prefill, mut decode) = (0.0, 0.0);
        for request in requests {
            let pending = f64::from(request.pending());
            if request.generated() == 0 {
                prefill += pending;
            } else {
                decode += pending;
            }
        }

        // The weight of the new reading grows with the time since the last one.
        let weight = match self.at {
            None => 1.0,
            Some(at) => 1.0 - (-(queue.now() - at).as_secs_f64() / SMOOTHING).exp(),
        };
        self.prefill += weight * (prefill - self.prefill);
        self.decode += weight * (decode - self.decode);
        self.at = Some(queue.now());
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

impl Schedule for Disaggregation {
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch> {
        self.observe(queue);

        let chunk = queue.options().chunked_prefill_size.max(1);
        let groups = queue.groups();
        let split = self.prefill_groups(groups.len());
        // With one group, it computes both phases.
        let decoders = if split == groups.len() {
            0..groups.len()
        } else {
            split..groups.len()
        };
        let mut batches: Vec<Batch> = groups.iter().map(Batch::new).collect();

        let mut tokens = budget.tokens;
        let mut requests = budget.requests;
        let mut free: Vec<u32> = groups.iter().map(Group::free).collect();
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();

        // Decodes first: on a decode group they stay; on a prefill group they move to the
        // decode group computing the fewest requests.
        for request in queue.running().filter(|request| request.generated() > 0) {
            let Some(held) = request.group().filter(|&group| group < batches.len()) else {
                continue;
            };
            let take = request.pending().min(tokens);
            if take == 0 || requests == 0 {
                continue;
            }

            let group = if decoders.contains(&held) {
                held
            } else {
                let Some(group) = decoders
                    .clone()
                    .min_by_key(|&group| (load[group], Reverse(free[group]), group))
                else {
                    continue;
                };
                load[held] -= 1;
                load[group] += 1;
                group
            };

            batches[group].push(request, take);
            free[group] = free[group].saturating_sub(take);
            tokens -= take;
            requests -= 1;
        }

        // Prompts in progress continue where they began.
        for request in queue.running().filter(|request| request.generated() == 0) {
            let Some(group) = request.group().filter(|&group| group < batches.len()) else {
                continue;
            };
            let take = request.pending().min(chunk).min(tokens);
            if take == 0 || requests == 0 {
                continue;
            }

            batches[group].push(request, take);
            free[group] = free[group].saturating_sub(take);
            tokens -= take;
            requests -= 1;
        }

        // New prompts go to the prefill group with the most room, first come, first served.
        for request in queue.waiting().filter(|request| request.pending() > 0) {
            if tokens == 0 || requests == 0 {
                break;
            }

            let Some(group) = (0..split).max_by_key(|&group| (free[group], Reverse(group))) else {
                break;
            };
            if request.pending() > free[group] {
                break;
            }

            let take = request.pending().min(chunk).min(tokens);
            batches[group].push(request, take);
            free[group] -= request.pending();
            load[group] += 1;
            tokens -= take;
            requests -= 1;
        }

        batches
    }

    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim> {
        let mut blocks: Vec<&Block> = shortage
            .blocks()
            .iter()
            .filter(|block| block.holders() == 0)
            .collect();
        blocks.sort_by_key(|block| block.used_at());

        let mut requests: Vec<&Request> = queue
            .groups()
            .get(shortage.group())
            .map(|group| group.running().collect())
            .unwrap_or_default();
        requests.sort_by_key(|request| Reverse(request.arrived_at()));

        blocks
            .into_iter()
            .map(Victim::from)
            .chain(requests.into_iter().map(Victim::from))
            .collect()
    }

    fn reject(&mut self, _queue: &Queue) -> Vec<RequestId> {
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
    use evoserve_testing::{Base, Record, budget, victims, work};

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
        let queue = base.queue(&[4096, 4096]);

        let batches = base.run(|| Disaggregation::default().pick(&queue, &budget(8192, 256)));

        // Request 1 produced its first token on group 0 and moves to group 1.
        assert_eq!(work(&batches), [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_replica_then_transferred_to_a_decode_replica() {
        let mut base = Base::default();
        let mut schedule = Disaggregation::default();
        base.record(1, waiting(1, 64));
        let queue = base.queue(&[4096, 4096]);

        let first = base.run(|| schedule.pick(&queue, &budget(8192, 256)));
        assert_eq!(work(&first), [(0, 1, 64)]);

        // Asked again once the request has a token, on the replica that computed its prompt.
        *base.record_mut(1) = decoding(1, 0);
        let queue = base.queue(&[4096, 4096]);
        let second = base.run(|| schedule.pick(&queue, &budget(8192, 256)));
        assert_eq!(work(&second), [(1, 1, 1)]);
    }

    #[test]
    fn one_group_computes_both_phases() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, waiting(2, 300));
        let queue = base.queue(&[4096]);

        let batches = base.run(|| Disaggregation::default().pick(&queue, &budget(8192, 256)));

        assert_eq!(work(&batches), [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_ratio_follows_the_demand_the_queue_shows() {
        // Four groups and prompts that outweigh the decodes three to one: three prefill.
        let mut base = Base::default();
        base.record(1, decoding(1, 3));
        for id in 2..=4 {
            base.record(id, waiting(id, 1));
        }
        let queue = base.queue(&[100, 201, 200, 100]);
        let batches = base.run(|| Disaggregation::default().pick(&queue, &budget(8192, 256)));
        // Each prompt goes to the prefill group with the most room (the lower index among
        // equals): 1, then 1 again, then 2; the decode stays on group 3.
        assert_eq!(work(&batches), [(1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 1, 1)]);

        // Decodes that outweigh the prompts: one group prefills, three decode.
        let mut base = Base::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 0));
        }
        base.record(7, waiting(7, 2));
        let queue = base.queue(&[4096; 4]);
        let batches = base.run(|| Disaggregation::default().pick(&queue, &budget(8192, 256)));
        let groups: Vec<usize> = work(&batches).iter().map(|(group, ..)| *group).collect();
        assert_eq!(groups, [0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn one_step_s_burst_does_not_move_the_ratio_but_a_lasting_change_does() {
        let mut base = Base::default();
        let mut schedule = Disaggregation::default();
        for id in 1..=6 {
            base.record(id, decoding(id, 3));
        }
        let queue = base.queue(&[4096; 4]);
        base.run(|| schedule.pick(&queue, &budget(8192, 256)));
        assert_eq!(schedule.prefill_groups(4), 1);

        // A burst of prompts 10 ms later: the average barely moves.
        base.record(7, waiting(7, 60));
        base.at(10_000_000);
        let queue = base.queue(&[4096; 4]);
        base.run(|| schedule.pick(&queue, &budget(8192, 256)));
        assert_eq!(schedule.prefill_groups(4), 1);

        // The prompts still wait five seconds later: three groups prefill.
        base.at(5_000_000_000);
        let queue = base.queue(&[4096; 4]);
        base.run(|| schedule.pick(&queue, &budget(8192, 256)));
        assert_eq!(schedule.prefill_groups(4), 3);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 1));
        base.record(2, decoding(2, 1));
        let queue = base.queue(&[4096, 0]);
        let shortage = Shortage::new(
            1,
            16,
            vec![
                Block::new(BlockId(1), 0, Instant::from_nanos(8), 16),
                Block::new(BlockId(2), 0, Instant::from_nanos(3), 16),
            ],
        );

        let given = base.run(|| Disaggregation::default().preempt(&queue, &shortage));

        assert_eq!(
            victims(&given),
            ["block 2", "block 1", "request 2", "request 1"]
        );
    }
}
