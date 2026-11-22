//! Prefill and decode disaggregation whose ratio follows the latencies the deployment measures.
//!
//! Requests that have produced no token (`generated() == 0`) compute on the prefill groups, the
//! first `prefill` groups of the queue; the others compute on the decode groups, the rest. A
//! request that produced its first token on a prefill group appears in the batch of the decode
//! group computing the fewest requests, and the base moves its contexts there (a handoff). A
//! prompt continues on the group it began on, so a change of the ratio moves no prompt half
//! computed. With one group, that group computes both phases. Running requests are served in
//! the order they were last served, the one that waited longest for a token first, so that a
//! group holding more requests than one step computes serves them in turn.
//!
//! How many groups prefill is the schedule's soft state, with no update of the deployment: every
//! [`PERIOD`] it reads the p99 time to first token and the p99 time per output token over the
//! last [`WINDOW`] (`time_to_first_token_seconds`, `inter_token_latency_seconds`, which the
//! base's request probes write) and takes one group from decode to prefill while the first
//! misses its target and the second meets its own, one back in the opposite case, and keeps the
//! count otherwise (both met, both missed, or nothing observed: the p99 of no observation is not
//! a number, which misses no target). The count stays within one and the groups less one. It
//! starts at half the groups, and again whenever the package is replaced. A deployment that pins
//! the count (`register(targets, Some(k))`, a static split) keeps `k` prefill groups whatever it
//! measures. The count is published as the gauge [`PREFILL_GROUPS`] at every reading.
//!
//! A new prompt goes to the prefill group that holds most of what it reads (`group.hit`), the one
//! computing the fewest requests among equals, unless the prefill groups' loads are out of
//! balance, as SGLang's cache-aware router judges it: then to the least loaded one. A waiting
//! continuation, which arrives with the tokens it generated, takes one token of the step's
//! budget: its admission brings its contexts and computes nothing in that step.
//!
//! A decoding request verifies its certain token and the drafts whose survival the drafter rated
//! at least `keep` (`request.output("survival")`, the probability that the first `i + 1` drafts
//! are all accepted); a request whose last step stated no survival verifies what it has pending.
//!
//! In a shortage, shared blocks go first, the ones no record holds before the ones a client may
//! still continue from, the least recently read first among each; then the short group's running
//! requests give up their private contexts, the latest arrival first. The base takes victims in
//! this order until the group has room.
//!
//! It rejects no request: a waiting request waits until a step admits it.

use std::cmp::Reverse;
use std::num::NonZeroU32;
use std::ops::Range;

use evoserve::decision::{Candidates, Pick};
use evoserve::register;
use evoserve::request::Request;
use evoserve::schedule::{self, Batch, Block, Budget, Group, Schedule, Shortage, Victim};
use evoserve::stats::stats;
use evoserve::time::{Duration, Instant, secs};

/// The series of each request's time to first token, in seconds.
pub const TTFT: &str = "time_to_first_token_seconds";

/// The series of each write of a request's tokens after its first since the write before it,
/// in seconds.
pub const TPOT: &str = "inter_token_latency_seconds";

/// The gauge of how many groups prefill, set at every reading of the latencies.
pub const PREFILL_GROUPS: &str = "prefill_groups";

/// How often the count of prefill groups is reconsidered.
pub const PERIOD: Duration = secs(5);

/// The span of the latencies each reading takes the p99 over.
pub const WINDOW: Duration = secs(10);

/// The loads of the prefill groups are out of balance when the most loaded computes more than
/// this many requests beyond the least loaded and more than [`BALANCE_FACTOR`] times as many
/// (SGLang's cache-aware router: `balance_abs_threshold`, `balance_rel_threshold`).
const BALANCE_REQUESTS: usize = 32;
const BALANCE_FACTOR: f64 = 1.5;

/// What the deployment asks of the schedule: the two latency targets, and the least survival
/// probability of a draft worth verifying.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Targets {
    /// The p99 time to first token target.
    pub ttft: Duration,
    /// The p99 time per output token target.
    pub tpot: Duration,
    /// The least survival probability of a verified draft.
    pub keep: f32,
}

/// Prompts on the first groups, decodes on the others.
pub struct Disaggregated {
    targets: Targets,
    /// The count of prefill groups the deployment pinned, if any.
    pinned: Option<usize>,
    /// How many groups prefill. Soft state: `None` until the first queue of two groups or more,
    /// which starts it at half of them.
    prefill: Option<usize>,
    /// When the latencies were last read.
    tuned: Option<Instant>,
}

impl Disaggregated {
    /// The schedule of `targets`, with `pinned` prefill groups when stated and as many as the
    /// latencies ask otherwise.
    pub fn new(targets: Targets, pinned: Option<usize>) -> Self {
        Self {
            targets,
            pinned,
            prefill: None,
            tuned: None,
        }
    }

    /// How many of `groups` groups prefill now: every group when there is one, otherwise
    /// between one and the groups less one.
    pub fn prefill_groups(&self, groups: usize) -> usize {
        if groups < 2 {
            return groups;
        }
        let count = self.pinned.or(self.prefill).unwrap_or(groups / 2);
        count.clamp(1, groups - 1)
    }

    /// Reads the latencies once a period, at the step's instant, and moves one of the step's
    /// `groups` between the roles when one of them misses its target and the other does not.
    fn tune(&mut self, groups: usize) {
        if groups < 2 {
            return;
        }
        let now = Instant::now();
        if self.tuned.is_some_and(|tuned| now - tuned < PERIOD) {
            return;
        }
        self.tuned = Some(now);

        let mut count = self.prefill_groups(groups);
        if self.pinned.is_none() && self.prefill.is_some() {
            let ttft = stats(TTFT).window(WINDOW).p99();
            let tpot = stats(TPOT).window(WINDOW).p99();

            // A comparison with not a number is false: a latency nobody observed misses nothing.
            let ttft_missed = ttft > self.targets.ttft.as_secs_f64();
            let tpot_missed = tpot > self.targets.tpot.as_secs_f64();

            if ttft_missed && !tpot_missed {
                count = (count + 1).min(groups - 1);
            } else if tpot_missed && !ttft_missed {
                count = count.saturating_sub(1).max(1);
            }
        }
        self.prefill = Some(count);

        evoserve::gauge!(PREFILL_GROUPS).set(count);
    }

    /// The tokens a decoding request verifies this step: its certain token and the drafts worth
    /// verifying, at most `available` in all.
    fn verified(&self, request: &Request, available: NonZeroU32) -> NonZeroU32 {
        let survival = request.output("survival");
        if survival.is_empty() {
            return available;
        }

        let worth = survival
            .iter()
            .take_while(|&&probability| probability >= self.targets.keep)
            .count();
        let drafts = u32::try_from(worth).unwrap_or(u32::MAX);

        NonZeroU32::MIN.saturating_add(drafts).min(available)
    }
}

/// The index among the lent `groups` of the group that holds `request`; `None` for a waiting
/// request or one whose group is not lent.
fn holding(groups: &[Group], request: &Request) -> Option<usize> {
    let group = request.group()?;
    groups.iter().position(|candidate| candidate.id() == group)
}

/// The group of `range`, by index among the lent `groups`, a new prompt goes to: the least
/// loaded while the loads are out of balance, otherwise the one holding most of what `request`
/// reads, the least loaded among equals; `None` for an empty range.
fn prefill_group(
    groups: &[Group],
    range: Range<usize>,
    load: &[usize],
    request: &Request,
) -> Option<usize> {
    let least = range.clone().min_by_key(|&group| (load[group], group))?;
    let most = range.clone().map(|group| load[group]).max().unwrap_or(0);

    let imbalanced =
        most - load[least] > BALANCE_REQUESTS && most as f64 > BALANCE_FACTOR * load[least] as f64;
    if imbalanced {
        return Some(least);
    }

    range.min_by_key(|&group| (Reverse(groups[group].hit(request)), load[group], group))
}

impl Schedule for Disaggregated {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        self.tune(groups.len());

        let chunk =
            NonZeroU32::new(schedule::options().chunked_prefill_size).unwrap_or(NonZeroU32::MIN);
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        // The first `split` groups, in the order they are lent, prefill.
        let split = self.prefill_groups(groups.len());
        // With one group, it computes both phases.
        let prefills = 0..split;
        let decoders = if split == groups.len() {
            0..groups.len()
        } else {
            split..groups.len()
        };
        let mut batches: Vec<Batch<'s>> = picks.into_iter().map(Batch::new).collect();

        // What the step may still compute: tokens, and requests.
        let mut tokens = budget.tokens;
        let mut requests_left = budget.requests;
        let mut load: Vec<usize> = groups.iter().map(Group::load).collect();

        // Running requests in the order they were last served, the one that waited longest for
        // its last token (or, still in its prompt, since it arrived) first, so that no running
        // request waits beyond the steps the budget makes others take. A decode stays on a
        // decode group and moves from a prefill group to the decode group computing the fewest
        // requests; a prompt in progress continues where it began, a chunk a step.
        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let mut running: Vec<(Pick<'s, Request>, Request)> = running.split();
        running.sort_by_key(|(_, request)| {
            (request.emitted_at(), request.arrived_at(), request.id().0)
        });
        for (pick, request) in running {
            let Some(held) = holding(&groups, &request) else {
                continue;
            };
            let available = request.pending().min(chunk.get()).min(tokens);
            let Some(available) = NonZeroU32::new(available).filter(|_| requests_left > 0) else {
                continue;
            };

            if request.generated() == 0 {
                batches[held].push(pick, available);
                tokens -= available.get();
                requests_left -= 1;
                continue;
            }

            let index = if decoders.contains(&held) {
                held
            } else {
                let Some(index) = decoders.clone().min_by_key(|&index| (load[index], index)) else {
                    continue;
                };
                load[held] = load[held].saturating_sub(1);
                load[index] += 1;
                index
            };

            let take = self.verified(&request, available);
            batches[index].push(pick, take);
            tokens -= take.get();
            requests_left -= 1;
        }

        // New prompts go to a prefill group, first come, first served. The base admits them in
        // this order until the first whose memory it cannot place.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            // Once the step's tokens or requests are spent, every later request waits too.
            let Some(room) = NonZeroU32::new(tokens).filter(|_| requests_left > 0) else {
                break;
            };
            let Some(index) = prefill_group(&groups, prefills.clone(), &load, &request) else {
                break;
            };

            // A continuation (a handoff's, or another migration's) arrives with tokens it
            // generated: its admission brings its prompt's contexts and computes nothing in the
            // step that admits it, so it takes one token of the budget, not its prompt's.
            let take = match request.generated() {
                0 => pending.min(chunk).min(room),
                _ => NonZeroU32::MIN,
            };
            batches[index].push(pick, take);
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
        // Shared blocks go first: the ones no record refers to before the ones a client may
        // still continue from, and among each the one read longest ago.
        let mut blocks: Vec<(Pick<'s, Block>, Block)> = blocks.split();
        blocks.sort_by_key(|(_, block)| (block.holders() > 0, block.used_at()));

        // Then the requests that arrived last on the short group give up their private
        // contexts.
        let mut requests: Vec<(Pick<'s, Request>, Request)> = requests
            .split()
            .into_iter()
            .filter(|(_, request)| request.group() == Some(shortage.group()))
            .collect();
        requests.sort_by_key(|(_, request)| Reverse(request.arrived_at()));

        let blocks = blocks.into_iter().map(|(block, _)| Victim::Block(block));
        let requests = requests
            .into_iter()
            .map(|(request, _)| Victim::Request(request));

        blocks.chain(requests).collect()
    }

    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

/// Registers the schedule with the deployment's targets: `pinned` prefill groups when stated
/// (a static split), as many as the latencies ask otherwise.
pub fn register(targets: Targets, pinned: Option<usize>) {
    register::schedule(Disaggregated::new(targets, pinned));
}

#[cfg(test)]
mod tests {
    use evoserve::schedule::BlockId;
    use evoserve_testing::{Base, Record, budget};

    use super::*;

    const TARGETS: Targets = Targets {
        ttft: secs(2),
        tpot: Duration::from_millis(50),
        keep: 0.6,
    };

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

    /// The prefill groups the schedule holds after a reading at `at` seconds with p99 latencies
    /// `ttft` and `tpot`, in seconds, over six groups.
    fn read(base: &mut Base, schedule: &mut Disaggregated, at: u64, ttft: f64, tpot: f64) -> usize {
        base.series(TTFT, ttft);
        base.series(TPOT, tpot);
        base.at(at * 1_000_000_000);
        base.pick(schedule, &[4096; 6], budget(8192, 256));
        schedule.prefill_groups(6)
    }

    #[test]
    fn prompts_go_to_the_prefill_groups_and_decodes_to_the_decode_groups() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, decoding(2, 1));
        base.record(3, waiting(3, 200));
        let mut schedule = Disaggregated::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));

        // Two groups: one prefills, one decodes. Request 1 produced its first token on group 0
        // and moves to group 1.
        assert_eq!(work, [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_group_then_handed_to_the_least_loaded_decode_group() {
        let mut base = Base::default();
        let mut schedule = Disaggregated::new(TARGETS, None);
        base.record(1, decoding(1, 2));
        base.record(2, waiting(2, 64));

        // Four groups start with two prefilling.
        let first = base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(first, [(0, 2, 64), (2, 1, 1)]);

        // Asked again once the request has a token, on the group that computed its prompt: it
        // goes to group 3, which computes nothing, rather than group 2.
        *base.record_mut(2) = decoding(2, 0);
        let second = base.pick(&mut schedule, &[4096; 4], budget(8192, 256));
        assert_eq!(second, [(2, 1, 1), (3, 2, 1)]);
    }

    #[test]
    fn one_group_computes_both_phases() {
        let mut base = Base::default();
        base.record(1, decoding(1, 0));
        base.record(2, waiting(2, 300));
        let mut schedule = Disaggregated::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_prefill_groups_follow_the_latencies_once_a_period() {
        let mut base = Base::default();
        let mut schedule = Disaggregated::new(TARGETS, None);

        // The first queue starts at half the groups.
        assert_eq!(read(&mut base, &mut schedule, 0, f64::NAN, f64::NAN), 3);

        // The time to first token misses and the time per output token meets: one more group
        // prefills each period, up to five of six, and not again within a period.
        assert_eq!(read(&mut base, &mut schedule, 5, 3.0, 0.02), 4);
        assert_eq!(read(&mut base, &mut schedule, 7, 3.0, 0.02), 4);
        assert_eq!(read(&mut base, &mut schedule, 10, 3.0, 0.02), 5);
        assert_eq!(read(&mut base, &mut schedule, 15, 3.0, 0.02), 5);

        // Both missed, both met, or nothing observed: the count stays.
        assert_eq!(read(&mut base, &mut schedule, 20, 3.0, 0.08), 5);
        assert_eq!(read(&mut base, &mut schedule, 25, 0.5, 0.02), 5);
        assert_eq!(read(&mut base, &mut schedule, 30, f64::NAN, f64::NAN), 5);

        // The time per output token misses and the time to first token meets: one fewer each
        // period, down to one.
        for at in [35, 40, 45, 50] {
            read(&mut base, &mut schedule, at, 0.5, 0.08);
        }
        assert_eq!(schedule.prefill_groups(6), 1);
        assert_eq!(read(&mut base, &mut schedule, 55, 0.5, 0.08), 1);

        // A decode that nobody observed yet misses nothing: prompts that wait add a group.
        assert_eq!(read(&mut base, &mut schedule, 60, 3.0, f64::NAN), 2);
    }

    #[test]
    fn a_pinned_split_keeps_its_prefill_groups_whatever_the_latencies() {
        let mut base = Base::default();
        let mut schedule = Disaggregated::new(TARGETS, Some(4));

        assert_eq!(read(&mut base, &mut schedule, 0, 3.0, 0.02), 4);
        assert_eq!(read(&mut base, &mut schedule, 5, 3.0, 0.02), 4);
        assert_eq!(read(&mut base, &mut schedule, 10, 0.5, 0.08), 4);

        // Within the groups there are: at most the groups less one.
        assert_eq!(schedule.prefill_groups(3), 2);
    }

    #[test]
    fn a_prompt_goes_where_its_prefix_is_held_unless_the_loads_are_out_of_balance() {
        let mut base = Base::default();
        base.record(1, waiting(1, 8192));
        base.hit(1, 1, 8000);
        let schedule = || Disaggregated::new(TARGETS, Some(3));

        // Group 1 holds the prompt: it computes there.
        let work = base.pick(&mut schedule(), &[1 << 20; 6], budget(16384, 512));
        assert_eq!(work, [(1, 1, 8192)]);

        // Group 1 computes 40 requests and group 0 none: the least loaded takes it.
        for id in 100..140 {
            base.record(id, decoding(0, 1));
            base.record_mut(id).generated = 0;
            base.record_mut(id).pending = 0;
        }
        let work = base.pick(&mut schedule(), &[1 << 20; 6], budget(16384, 512));
        assert_eq!(work, [(0, 1, 8192)]);
    }

    #[test]
    fn a_waiting_continuation_takes_one_token_of_the_budget() {
        let mut base = Base::default();
        // Two continuations of 8,000-token prompts that generated a token elsewhere.
        for id in 1..=2 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    pending: 8001,
                    generated: 1,
                    ..Record::default()
                },
            );
        }
        let mut schedule = Disaggregated::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[1 << 20], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 1)]);
    }

    #[test]
    fn running_requests_are_served_in_turn_the_longest_waiting_first() {
        let mut base = Base::default();
        // Request 1 emitted its last token at 30, request 2 at 10, request 3 arrived at 20 and
        // is still in its prompt.
        base.record(
            1,
            Record {
                emitted_at: 30,
                ..decoding(1, 0)
            },
        );
        base.record(
            2,
            Record {
                emitted_at: 10,
                ..decoding(2, 0)
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 20,
                pending: 64,
                group: Some(0),
                ..Record::default()
            },
        );
        let mut schedule = Disaggregated::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096], budget(8192, 2));

        // Two requests a step: request 2, then request 3; request 1 waits for the next step.
        assert_eq!(work, [(0, 2, 1), (0, 3, 64)]);
    }

    #[test]
    fn a_decode_verifies_the_drafts_whose_survival_reaches_the_bound() {
        let mut base = Base::default();
        base.record(
            1,
            Record {
                pending: 5,
                outputs: vec![("survival".to_owned(), vec![0.9, 0.7, 0.5, 0.4])],
                ..decoding(1, 0)
            },
        );
        base.record(
            2,
            Record {
                pending: 3,
                ..decoding(2, 0)
            },
        );
        let mut schedule = Disaggregated::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));

        // Request 1: its certain token and the two drafts rated at least 0.6. Request 2 stated
        // no survival: it verifies what it has pending.
        assert_eq!(work, [(0, 1, 3), (0, 2, 3)]);
    }

    #[test]
    fn a_shortage_gives_up_unheld_blocks_then_held_ones_then_the_latest_running_request() {
        let mut base = Base::default();
        base.record(1, decoding(1, 1));
        base.record(2, decoding(2, 1));
        let blocks = vec![
            Block::new(BlockId(1), 0, Instant::from_nanos(8), 16),
            Block::new(BlockId(2), 1, Instant::from_nanos(1), 16),
            Block::new(BlockId(3), 0, Instant::from_nanos(3), 16),
        ];
        let mut schedule = Disaggregated::new(TARGETS, None);

        let given = base.preempt(&mut schedule, Shortage::new(1, 16), blocks);

        assert_eq!(
            given,
            ["block 3", "block 1", "block 2", "request 2", "request 1"]
        );
    }
}
