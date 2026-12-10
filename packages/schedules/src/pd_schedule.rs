//! Prefill and decode disaggregation whose ratio follows the latencies the deployment measures.
//!
//! Requests that have produced no token (`generated() == 0`) compute on the prefill groups, the
//! first `prefill` groups of the queue; the others compute on the decode groups, the rest. A
//! request that produced its first token on a prefill group appears in the batch of the decode
//! group computing the fewest requests, and the base migrates its contexts there. A prompt
//! continues on the group it began on, so a change of the ratio moves no prompt half computed.
//! With one group, that group computes both phases, alternating homogeneous decode and
//! single-chunk prompt turns whenever both are running so chunked prefills never starve decodes
//! or split prompt chunks across partial remainders. Running decodes are served in the order they
//! were last served, the one that waited longest for a token first, so that a group holding more
//! requests than one step computes serves them in turn.
//!
//! How many groups prefill is the schedule's soft state, with no update of the deployment: every
//! `targets.period` it reads the p99 time to first token and the p99 time per output token over
//! the last `targets.window` (`time_to_first_token_seconds`, `inter_token_latency_seconds`, which
//! the base's request probes write) and takes one group from decode to prefill while the first
//! misses its target and the second meets its own, one back in the opposite case, and keeps the
//! count otherwise (both met, both missed, or nothing observed: the p99 of no observation is not
//! a number, which misses no target). The count stays within one and the groups less one. It
//! starts at `targets.initial_prefill_share` of the groups, and again whenever the package is
//! replaced. A deployment that pins the count (`register(targets, Some(k))`, a static split) keeps
//! `k` prefill groups whatever it measures. The count is published as the gauge [`PREFILL_GROUPS`]
//! at every reading.
//!
//! A new prompt goes to the prefill group that holds most of what it reads (`group.hit`), the one
//! computing the fewest requests among equals, unless the prefill groups' loads are out of
//! balance, as SGLang's cache-aware router judges it: then to the least loaded one. A waiting
//! continuation, which arrives with tokens it already generated (`generated() > 0`), is admitted
//! directly to the least-loaded decode group and takes one token of the step's budget: its
//! admission brings its contexts and computes nothing in that step.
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

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::stats::stats;
use hlse::time::{Duration, Instant};

/// The series of each request's time to first token, in seconds.
pub const TTFT: &str = "time_to_first_token_seconds";

/// The series of each write of a request's tokens after its first since the write before it,
/// in seconds.
pub const TPOT: &str = "inter_token_latency_seconds";

/// The gauge of how many groups prefill, set at every reading of the latencies.
pub const PREFILL_GROUPS: &str = "prefill_groups";

/// Explicit configuration for [`LatencySplit`]: latency targets, speculative survival bound,
/// tuning cadence, cache-aware imbalance thresholds, and initial prefill group share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Targets {
    /// The p99 time to first token target.
    pub ttft: Duration,
    /// The p99 time per output token target.
    pub tpot: Duration,
    /// The least survival probability of a verified draft.
    pub keep: f32,
    /// How often the count of prefill groups is reconsidered.
    pub period: Duration,
    /// The span of the latencies each reading takes the p99 over.
    pub window: Duration,
    /// Absolute request-count spread between busiest and quietest prefill group required to
    /// override prefix affinity with least-loaded routing.
    pub balance_requests: usize,
    /// Relative load ratio (`most > balance_factor * least`) required alongside
    /// `balance_requests` to override prefix affinity with least-loaded routing.
    pub balance_factor: f64,
    /// Initial fraction of groups assigned to prefill before the first tuning reading, clamped to
    /// `[1, groups - 1]` when `groups >= 2`.
    pub initial_prefill_share: f64,
}

/// Prompts on the first groups, decodes on the others, tuned by TTFT/TPOT latencies.
pub struct LatencySplit {
    targets: Targets,
    /// The count of prefill groups the deployment pinned, if any.
    pinned: Option<usize>,
    /// How many groups prefill. Soft state: `None` until the first queue of two groups or more,
    /// which starts it at half of them.
    prefill: Option<usize>,
    /// When the latencies were last read.
    tuned: Option<Instant>,
    /// Alternation bit for groups that hold both running decodes and running prompts (such as a
    /// single-group DP replica draining decodes after `Unified -> 2P2D` or a split flip): `false`
    /// serves decodes first, `true` serves one `chunk`-bounded prompt turn next.
    prompts_next: bool,
}

impl LatencySplit {
    /// The schedule of `targets`, with `pinned` prefill groups when stated and as many as the
    /// latencies ask otherwise.
    ///
    /// # Panics
    ///
    /// Panics if `targets.keep` or `targets.initial_prefill_share` is non-finite or outside
    /// `[0.0, 1.0]`, or if `targets.balance_factor` is non-finite or negative.
    pub fn new(targets: Targets, pinned: Option<usize>) -> Self {
        assert!(
            targets.keep.is_finite() && (0.0..=1.0).contains(&targets.keep),
            "LatencySplit targets.keep must be finite and within [0.0, 1.0], got {}",
            targets.keep
        );
        assert!(
            targets.balance_factor.is_finite() && targets.balance_factor >= 0.0,
            "LatencySplit targets.balance_factor must be finite and >= 0.0, got {}",
            targets.balance_factor
        );
        assert!(
            targets.initial_prefill_share.is_finite()
                && (0.0..=1.0).contains(&targets.initial_prefill_share),
            "LatencySplit targets.initial_prefill_share must be finite and within [0.0, 1.0], got {}",
            targets.initial_prefill_share
        );
        Self {
            targets,
            pinned,
            prefill: None,
            tuned: None,
            prompts_next: false,
        }
    }

    /// How many of `groups` groups prefill now: zero for zero groups, every group when there is
    /// one, otherwise between one and the groups less one.
    pub fn prefill_groups(&self, groups: usize) -> usize {
        if groups < 2 {
            return groups;
        }
        let initial = (groups as f64 * self.targets.initial_prefill_share).round() as usize;
        let count = self.pinned.or(self.prefill).unwrap_or(initial);
        count.clamp(1, groups - 1)
    }

    /// Reads the latencies once per `targets.period`, at the step's instant, and moves one of the
    /// step's `groups` between the roles when one of them misses its target and the other does
    /// not.
    fn tune(&mut self, groups: usize) {
        if groups < 2 {
            return;
        }
        let now = Instant::now();
        if self
            .tuned
            .is_some_and(|tuned| now - tuned < self.targets.period)
        {
            return;
        }
        self.tuned = Some(now);

        let mut count = self.prefill_groups(groups);
        if self.pinned.is_none() && self.prefill.is_some() {
            let ttft = stats(TTFT).window(self.targets.window).p99();
            let tpot = stats(TPOT).window(self.targets.window).p99();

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

        hlse::gauge!(PREFILL_GROUPS).set(count);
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

/// The group of `range`, by index among the groups of `step`, a new prompt goes to: the least
/// loaded while the loads exceed `targets.balance_requests` and `targets.balance_factor`,
/// otherwise the one holding most of what `request` reads, the least loaded among equals; `None`
/// for an empty range.
fn prefill_group(
    step: &Packing<'_>,
    range: Range<usize>,
    targets: &Targets,
    request: &Request,
) -> Option<usize> {
    let least = range
        .clone()
        .min_by_key(|&group| (step.load(group), group))?;
    let most = range
        .clone()
        .map(|group| step.load(group))
        .max()
        .unwrap_or(0);
    let least_load = step.load(least);

    let imbalanced = most - least_load > targets.balance_requests
        && most as f64 > targets.balance_factor * least_load as f64;
    if imbalanced {
        return Some(least);
    }

    let groups = step.groups();
    range.min_by_key(|&group| (Reverse(groups[group].hit(request)), step.load(group), group))
}

/// Magic header and version tag for [`LatencySplit`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"PDSP";
const CHECKPOINT_VERSION: u8 = 1;

impl hlse::Checkpointable for LatencySplit {
    fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 1 + 1 + 8 + 1 + 8 + 1);
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.push(CHECKPOINT_VERSION);
        match self.prefill {
            Some(count) => {
                out.push(1);
                out.extend_from_slice(&(count as u64).to_le_bytes());
            }
            None => out.push(0),
        }
        match self.tuned {
            Some(at) => {
                out.push(1);
                out.extend_from_slice(&at.as_nanos().to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(u8::from(self.prompts_next));
        out
    }

    fn restore(&mut self, state: Vec<u8>) {
        if state.len() < 8 || state[0..4] != CHECKPOINT_MAGIC || state[4] != CHECKPOINT_VERSION {
            return;
        }
        fn take<'a>(buf: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            let (head, rest) = buf.split_at_checked(n)?;
            *buf = rest;
            Some(head)
        }
        let mut cursor = &state[5..];
        let Some(&[has_prefill]) = take(&mut cursor, 1) else {
            return;
        };
        let prefill = match has_prefill {
            1 => {
                let Some(bytes) = take(&mut cursor, 8) else {
                    return;
                };
                let Ok(raw) = bytes.try_into().map(u64::from_le_bytes) else {
                    return;
                };
                let Ok(count) = usize::try_from(raw) else {
                    return;
                };
                Some(count)
            }
            0 => None,
            _ => return,
        };
        let Some(&[has_tuned]) = take(&mut cursor, 1) else {
            return;
        };
        let tuned = match has_tuned {
            1 => {
                let Some(bytes) = take(&mut cursor, 8) else {
                    return;
                };
                let Ok(nanos) = bytes.try_into().map(u64::from_le_bytes) else {
                    return;
                };
                Some(Instant::from_nanos(nanos))
            }
            0 => None,
            _ => return,
        };
        let prompts_next = match take(&mut cursor, 1) {
            Some(&[0]) => false,
            Some(&[1]) => true,
            _ => return,
        };
        if !cursor.is_empty() {
            return;
        }
        self.prefill = prefill;
        // When a static split (`pinned`) replaces another split, reset `tuned` so the very next
        // step publishes the updated `PREFILL_GROUPS` gauge immediately instead of waiting up to
        // `targets.period`.
        self.tuned = if self.pinned.is_some() && self.pinned != prefill {
            None
        } else {
            tuned
        };
        self.prompts_next = prompts_next;
    }
}

/// A runnable running request snapshot cached once per step to avoid repeated host crossings.
struct Running<'s> {
    pick: Pick<'s, Request>,
    request: Request,
    held: usize,
    pending: u32,
    decodes: bool,
    emitted_at: Instant,
    arrived_at: Instant,
    id: u64,
}

impl Schedule for LatencySplit {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        self.tune(groups.len());

        let chunk = schedule::chunk();
        let mut step = Packing::new(groups, &budget);
        let count = step.groups().len();
        // The first `split` groups, in the order they are lent, prefill.
        let split = self.prefill_groups(count);
        // With one group, it computes both phases.
        let prefills = 0..split;
        let decoders = if split == count {
            0..count
        } else {
            split..count
        };

        // Separate running decodes from running prompts. Pure decode groups run decodes every
        // step and pure prefill groups run prompts every step; any group holding both phases
        // (such as a single-group DP replica draining decodes after `Unified -> 2P2D` or a ratio
        // flip) alternates homogeneous decode and single-chunk prompt turns. This prevents
        // prompts—whose `emitted_at` stays frozen at `arrived_at` throughout chunked prefill—from
        // starving running decodes across consecutive chunks, and avoids splitting prompt chunks
        // across partial post-decode remainders that trigger cold prefill bucket captures.
        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let running: Vec<Running<'s>> = running
            .split()
            .into_iter()
            .filter_map(|(pick, request)| {
                let held = step.holding(&request)?;
                let pending = request.pending();
                if pending == 0 {
                    return None;
                }
                Some(Running {
                    pick,
                    held,
                    pending,
                    decodes: request.generated() > 0,
                    emitted_at: request.emitted_at(),
                    arrived_at: request.arrived_at(),
                    id: request.id().0,
                    request,
                })
            })
            .collect();

        let mut group_has_prompts = vec![false; count];
        let mut group_has_decodes = vec![false; count];
        let mut decodes: Vec<Running<'s>> = Vec::new();
        let mut prompts: Vec<Running<'s>> = Vec::new();
        for item in running {
            if item.decodes {
                if decoders.contains(&item.held) {
                    group_has_decodes[item.held] = true;
                }
                decodes.push(item);
            } else {
                group_has_prompts[item.held] = true;
                prompts.push(item);
            }
        }

        let any_mixed = (0..count).any(|g| group_has_prompts[g] && group_has_decodes[g]);
        let run_prompts_on_mixed = if any_mixed && step.room().is_some() {
            let take_prompts = self.prompts_next;
            self.prompts_next = !self.prompts_next;
            take_prompts
        } else {
            false
        };

        // Decodes first, ordered by longest wait since last emitted token so that no running
        // decode starves when concurrency exceeds the step budget. A decode stays on its decode
        // group or transfers from a prefill group to the least-loaded decode group.
        decodes.sort_by_key(|item| (item.emitted_at, item.arrived_at, item.id));
        let mut placed_decode = vec![false; count];
        for item in decodes {
            let available = item.pending.min(chunk.get()).min(step.tokens());
            let Some(available) = NonZeroU32::new(available).filter(|_| step.requests() > 0) else {
                continue;
            };

            let index = if decoders.contains(&item.held) {
                if group_has_prompts[item.held] && run_prompts_on_mixed {
                    continue;
                }
                item.held
            } else {
                let Some(index) = decoders
                    .clone()
                    .filter(|&g| !(group_has_prompts[g] && run_prompts_on_mixed))
                    .min_by_key(|&g| (step.load(g), g))
                else {
                    continue;
                };
                step.transfer(item.held, index);
                index
            };

            if step
                .place(
                    index,
                    item.pick,
                    self.verified(&item.request, available).get(),
                )
                .is_some()
                && item.held == index
            {
                placed_decode[index] = true;
            }
        }

        // Running prompts continue where they began, in arrival order: pure prefill groups pack up
        // to the step budget, while mixed groups on their prompt turn bound total prefill tokens
        // to one configured `chunk` so active decodes experience bounded ITL.
        prompts.sort_by_key(|item| (item.arrived_at, item.id));
        let mut mixed_prompt_cap = vec![chunk.get(); count];
        for item in prompts {
            if placed_decode[item.held] {
                continue;
            }
            let is_mixed = group_has_decodes[item.held];
            if is_mixed && !run_prompts_on_mixed {
                continue;
            }
            let group_limit = if is_mixed {
                mixed_prompt_cap[item.held]
            } else {
                u32::MAX
            };
            let available = item
                .pending
                .min(chunk.get())
                .min(group_limit)
                .min(step.tokens());
            let Some(available) = NonZeroU32::new(available).filter(|_| step.requests() > 0) else {
                continue;
            };

            if let Some(placed) = step.place(item.held, item.pick, available.get())
                && is_mixed
            {
                mixed_prompt_cap[item.held] =
                    mixed_prompt_cap[item.held].saturating_sub(placed.get());
            }
        }

        // New prompts go to a prefill group and waiting continuations (already-generated
        // migrations) go directly to the least-loaded decode group, first come, first served.
        // The base admits them in this order until the first whose memory it cannot place.
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            // Once the step's tokens or requests are spent, every later request waits too.
            if step.room().is_none() {
                break;
            }
            let Some(index) = (if request.generated() > 0 {
                decoders
                    .clone()
                    .min_by_key(|&index| (step.load(index), index))
            } else {
                prefill_group(&step, prefills.clone(), &self.targets, &request)
            }) else {
                break;
            };

            // A continuation (a migration's) arrives with tokens it generated: its admission
            // brings its prompt's contexts and computes nothing in the step that admits it, so it
            // takes one token of the budget, not its prompt's.
            let wanted = match request.generated() {
                0 => pending.min(chunk).get(),
                _ => 1,
            };
            step.admit(index, pick, wanted, pending.get());
        }

        step.finish()
    }

    /// Shared blocks first: the ones no record refers to before the ones a client may still
    /// continue from, and among each the one read longest ago. Then the requests that arrived
    /// last on the short group give up their private contexts.
    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        schedule::reclaim(
            requests,
            blocks,
            shortage,
            |block| Some((block.holders() > 0, block.used_at())),
            |request| Reverse(request.arrived_at()),
        )
    }
}

/// Registers the schedule with the deployment's targets: `pinned` prefill groups when stated
/// (a static split), as many as the latencies ask otherwise.
pub fn register(targets: Targets, pinned: Option<usize>) {
    register::policy::schedule(LatencySplit::new(targets, pinned));
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse::time::secs;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    const TARGETS: Targets = Targets {
        ttft: secs(2),
        tpot: Duration::from_millis(50),
        keep: 0.6,
        period: secs(5),
        window: secs(10),
        balance_requests: 32,
        balance_factor: 1.5,
        initial_prefill_share: 0.5,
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
    fn read(base: &mut Base, schedule: &mut LatencySplit, at: u64, ttft: f64, tpot: f64) -> usize {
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
        let mut schedule = LatencySplit::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096, 4096], budget(8192, 256));

        // Two groups: one prefills, one decodes. Request 1 produced its first token on group 0
        // and moves to group 1.
        assert_eq!(work, [(0, 3, 200), (1, 1, 1), (1, 2, 1)]);
    }

    #[test]
    fn a_new_request_is_routed_to_a_prefill_group_then_handed_to_the_least_loaded_decode_group() {
        let mut base = Base::default();
        let mut schedule = LatencySplit::new(TARGETS, None);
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
        let mut schedule = LatencySplit::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[4096], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 300)]);
    }

    #[test]
    fn the_prefill_groups_follow_the_latencies_once_a_period() {
        let mut base = Base::default();
        let mut schedule = LatencySplit::new(TARGETS, None);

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
        let mut schedule = LatencySplit::new(TARGETS, Some(4));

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
        let schedule = || LatencySplit::new(TARGETS, Some(3));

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
        let mut schedule = LatencySplit::new(TARGETS, None);

        let work = base.pick(&mut schedule, &[1 << 20], budget(8192, 256));

        assert_eq!(work, [(0, 1, 1), (0, 2, 1)]);
    }

    #[test]
    fn waiting_continuations_admit_directly_to_least_loaded_decode_groups_under_2p2d() {
        let mut base = Base::default();
        // Group 2 already decodes request 1; group 3 is idle; prefill groups 0..2 are idle.
        base.record(1, decoding(1, 2));

        // Three waiting continuations (`generated > 0`, as arrived from epoch migration), plus a
        // huge prefix hit for request 2 on prefill group 0 to prove continuations never route
        // back to prefill groups.
        for (id, generated) in [(2, 12), (3, 4), (4, 1)] {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    pending: 4096,
                    generated,
                    ..Record::default()
                },
            );
        }
        base.hit(0, 2, 4096);

        // One waiting new prompt (`generated == 0`) with a prefix hit on prefill group 1.
        base.record(5, waiting(5, 2048));
        base.hit(1, 5, 1024);

        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let work = base.pick(&mut schedule, &[1 << 20; 4], budget(8192, 256));

        // Continuations 2..=4 admit directly onto decode groups 2..4 (balancing around group 2's
        // existing load: 3 -> 2 -> 3) with 1 budget token each; new prompt 5 goes to prefill
        // group 1 following its prefix hit.
        assert_eq!(
            work,
            [(1, 5, 2048), (2, 1, 1), (2, 3, 1), (3, 2, 1), (3, 4, 1)]
        );
    }

    #[test]
    fn running_requests_are_served_in_turn_the_longest_waiting_first() {
        let mut base = Base::default();
        // Three running decodes emitted their last tokens at 30, 10, and 20; request 4 is still
        // computing its prompt on the same group.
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
                emitted_at: 20,
                ..decoding(3, 0)
            },
        );
        base.record(
            4,
            Record {
                arrived_at: 5,
                pending: 64,
                group: Some(0),
                ..Record::default()
            },
        );
        let mut schedule = LatencySplit::new(TARGETS, None);

        // Step 1 (decode turn, two requests a step): longest-waiting decodes 2 and 3 run first
        // while decode 1 waits, without mixing prompt 4 into the decode batch.
        let first = base.pick(&mut schedule, &[4096], budget(8192, 2));
        assert_eq!(first, [(0, 2, 1), (0, 3, 1)]);

        // Step 2 (prompt turn): prompt 4 runs in a homogeneous prefill batch.
        let second = base.pick(&mut schedule, &[4096], budget(8192, 2));
        assert_eq!(second, [(0, 4, 64)]);
    }

    /// Reproduces `S6 (Unified DP4 -> 2P2D)` on a single-group DP replica still holding leftover
    /// decodes while receiving new `chunk=512` prefills under a `budget.tokens == 512` ceiling:
    /// prompts (whose `emitted_at` stays frozen at `arrived_at`) must never starve running decodes
    /// across consecutive chunks, and each turn stays homogeneous (all decodes on decode turns,
    /// one exact `chunk`-sized prefill batch on prompt turns with zero remainder fragmentation).
    #[test]
    fn unified_to_2p2d_mixed_replica_alternates_homogeneous_decode_and_chunk_prefill_turns() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // 15 leftover decodes from Unified DP4 that emitted recently at t=1000 (4 pending tokens
        // each under speculative verification: 60 tokens total).
        for id in 1..=15 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    emitted_at: 1000,
                    pending: 4,
                    generated: 50,
                    group: Some(0),
                    ..Record::default()
                },
            );
        }
        // Two incoming 4096-token prompts whose `emitted_at` stays frozen at `arrived_at` (900,
        // 950 < 1000) throughout chunked prefill.
        for (id, arrived_at) in [(100, 900), (101, 950)] {
            base.record(
                id,
                Record {
                    arrived_at,
                    emitted_at: arrived_at,
                    pending: 4096,
                    generated: 0,
                    group: Some(0),
                    ..Record::default()
                },
            );
        }

        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let step_budget = budget(512, 128);

        // Step 1 (decode turn): all 15 decodes run together (60 tokens); zero prompts mixed in.
        let step1 = base.pick(&mut schedule, &[1 << 20], step_budget.clone());
        let expected_decodes: Vec<(usize, u64, u32)> = (1..=15).map(|id| (0, id, 4)).collect();
        assert_eq!(step1, expected_decodes);

        // Step 2 (prompt turn): prompt 100 takes one exact 512-token chunk; zero decodes mixed in
        // and prompt 101 waits behind the single-chunk mixed cap.
        let step2 = base.pick(&mut schedule, &[1 << 20], step_budget.clone());
        assert_eq!(step2, [(0, 100, 512)]);

        // Advance decodes' `emitted_at` past the prompts' frozen `emitted_at` (simulating live
        // execution) and reduce prompt 100's pending tokens by 512.
        for id in 1..=15 {
            base.record_mut(id).emitted_at = 1030;
        }
        base.record_mut(100).pending = 3584;

        // Step 3 (decode turn): even though prompt 100's `emitted_at` (900) is strictly less than
        // every decode's `emitted_at` (1030), all 15 decodes run immediately without starvation.
        let step3 = base.pick(&mut schedule, &[1 << 20], step_budget.clone());
        assert_eq!(step3, expected_decodes);

        // Step 4 (prompt turn): prompt 100 takes its next exact 512-token chunk (never 452).
        let step4 = base.pick(&mut schedule, &[1 << 20], step_budget);
        assert_eq!(step4, [(0, 100, 512)]);
    }

    /// Under a multi-group `2P2D` schedule where prefill groups hold only prompts and decode
    /// groups hold only decodes, both phases execute concurrently in the same step and decodes
    /// are never starved by prefills even when `budget.tokens == chunk` and `prefill.emitted_at <
    /// decode.emitted_at`.
    #[test]
    fn disjoint_2p2d_groups_execute_decodes_and_prefills_in_parallel_without_decode_starvation() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // Prefill group 0 holds an older prompt (`emitted_at = 100`); decode groups 2 and 3 hold
        // recently-emitted decodes (`emitted_at = 500`).
        base.record(
            1,
            Record {
                arrived_at: 100,
                emitted_at: 100,
                pending: 4096,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 10,
                emitted_at: 500,
                pending: 4,
                generated: 20,
                group: Some(2),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 11,
                emitted_at: 500,
                pending: 4,
                generated: 20,
                group: Some(3),
                ..Record::default()
            },
        );

        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let work = base.pick(&mut schedule, &[1 << 20; 4], budget(512, 128));

        // Decodes on groups 2 and 3 run first (4 tokens each), and prefill group 0 uses the
        // remaining 504 tokens in the same step.
        assert_eq!(work, [(0, 1, 504), (2, 2, 4), (3, 3, 4)]);
    }

    /// When a multi-group `2P2D` step has one mixed decode group (e.g. group 2 still finishing a
    /// leftover prompt after a ratio flip alongside its running decode), pure prefill group 0 and
    /// pure decode group 3 run every step while mixed group 2 alternates homogeneous decode and
    /// prompt turns without mixing both phases in group 2's batch.
    #[test]
    fn mixed_group_alternates_independently_while_pure_groups_run_every_step() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // Pure prefill group 0: running prompt 1.
        base.record(
            1,
            Record {
                arrived_at: 10,
                emitted_at: 10,
                pending: 2048,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        // Mixed decode group 2: running decode 2 + leftover running prompt 3.
        base.record(
            2,
            Record {
                arrived_at: 2,
                emitted_at: 500,
                pending: 4,
                generated: 10,
                group: Some(2),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 5,
                emitted_at: 5,
                pending: 2048,
                generated: 0,
                group: Some(2),
                ..Record::default()
            },
        );
        // Pure decode group 3: running decode 4.
        base.record(
            4,
            Record {
                arrived_at: 3,
                emitted_at: 500,
                pending: 4,
                generated: 10,
                group: Some(3),
                ..Record::default()
            },
        );

        let mut schedule = LatencySplit::new(TARGETS, Some(2));

        // Step 1 (decode turn on mixed group 2): group 0 runs prompt 1, group 2 runs only decode
        // 2, group 3 runs decode 4.
        let step1 = base.pick(&mut schedule, &[1 << 20; 4], budget(8192, 128));
        assert_eq!(step1, [(0, 1, 512), (2, 2, 4), (3, 4, 4)]);

        // Step 2 (prompt turn on mixed group 2): group 0 still runs prompt 1, group 2 runs only
        // leftover prompt 3 (512 tokens), group 3 still runs decode 4.
        let step2 = base.pick(&mut schedule, &[1 << 20; 4], budget(8192, 128));
        assert_eq!(step2, [(0, 1, 512), (2, 3, 512), (3, 4, 4)]);
    }

    /// Under a multi-group ratio flip (e.g. `3P1D -> 2P2D` where decode group 2 still holds a
    /// leftover running prompt and no local decode yet), transferring a decode from prefill group
    /// 0 onto group 2 emits a group move rather than executing a decode step on group 2, so it
    /// must not create a bubble on group 2's running prompt in that step.
    #[test]
    fn cross_group_decode_transfer_does_not_block_target_groups_running_prompt() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // Decode 1 finished its prompt on prefill group 0 and transfers to decode group 2 (which
        // is less loaded than group 3).
        base.record(1, decoding(1, 0));
        // Decode group 2 still holds leftover running prompt 2 (no local decode yet).
        base.record(
            2,
            Record {
                arrived_at: 2,
                emitted_at: 2,
                pending: 2048,
                generated: 0,
                group: Some(2),
                ..Record::default()
            },
        );
        // Decode group 3 already holds 2 decodes so decode 1 selects group 2 as least-loaded.
        base.record(3, decoding(3, 3));
        base.record(4, decoding(4, 3));

        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let work = base.pick(&mut schedule, &[1 << 20; 4], budget(8192, 128));

        // Decode 1 transfers to group 2 (stripped to `MoveGroup` by the engine), while group 2's
        // leftover prompt 2 still advances its 512-token chunk in the same step without bubbling.
        assert_eq!(work, [(2, 1, 1), (2, 2, 512), (3, 3, 1), (3, 4, 1)]);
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
        let mut schedule = LatencySplit::new(TARGETS, None);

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
        let mut schedule = LatencySplit::new(TARGETS, None);

        let given = base.preempt(&mut schedule, Shortage::new(1, 16), blocks);

        assert_eq!(
            given,
            ["block 3", "block 1", "block 2", "request 2", "request 1"]
        );
    }

    #[test]
    fn latency_split_checkpoint_roundtrip_preserves_split_and_clock() {
        use hlse::Checkpointable;

        let mut sched = LatencySplit::new(TARGETS, None);
        sched.prefill = Some(3);
        sched.tuned = Some(Instant::from_nanos(9_876_543));
        sched.prompts_next = true;
        let snap = sched.save();

        let mut restored = LatencySplit::new(TARGETS, None);
        restored.restore(snap);
        assert_eq!(restored.prefill, Some(3));
        assert_eq!(restored.tuned, Some(Instant::from_nanos(9_876_543)));
        assert!(restored.prompts_next);

        // Switching to a different pinned split resets `tuned` so the new `PREFILL_GROUPS` value
        // is published on the very first step rather than waiting up to `PERIOD`.
        let mut repinned = LatencySplit::new(TARGETS, Some(2));
        repinned.restore(restored.save());
        assert_eq!(repinned.tuned, None);
        assert!(repinned.prompts_next);
    }

    #[test]
    fn decode_to_prefill_flip_transfers_all_existing_decodes_and_routes_by_prefix_hit() {
        let mut base = Base::default();
        // 4 groups switched from 1P3D to 2P2D: group 1 flipped from decode to prefill while
        // holding 4 already-decoding requests (`generated > 1`).
        for id in 1..=4 {
            base.record(
                id,
                Record {
                    arrived_at: id,
                    emitted_at: id,
                    pending: 1,
                    generated: 10,
                    group: Some(1),
                    ..Record::default()
                },
            );
        }
        // New prompt with a prefix hit on group 1 goes to group 1 now that decodes transfer out.
        base.record(5, waiting(5, 4096));
        base.hit(1, 5, 2048);

        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let work = base.pick(&mut schedule, &[1 << 20; 4], budget(16384, 256));

        // All 4 existing decodes migrate off flipped prefill group 1 across decode groups 2 and 3
        // without an artificial per-step transfer cap, and new prompt 5 exploits its prefix hit on
        // group 1.
        let migrated: Vec<u64> = work
            .iter()
            .filter(|&&(group, id, _)| id <= 4 && (group == 2 || group == 3))
            .map(|&(_, id, _)| id)
            .collect();
        assert_eq!(migrated.len(), 4);
        assert!(
            work.contains(&(1, 5, 4096)),
            "new prompt should follow its prefix hit on prefill group 1: {work:?}"
        );
    }

    #[test]
    fn zero_groups_and_extreme_valid_shares_are_handled_cleanly() {
        let mut base = Base::default();
        let mut zero_share = LatencySplit::new(
            Targets {
                keep: 0.0,
                balance_factor: 0.0,
                initial_prefill_share: 0.0,
                ..TARGETS
            },
            None,
        );
        assert_eq!(zero_share.prefill_groups(0), 0);
        assert_eq!(zero_share.prefill_groups(1), 1);
        assert_eq!(zero_share.prefill_groups(4), 1);
        base.record(1, waiting(1, 64));
        assert!(base.pick(&mut zero_share, &[], budget(1024, 16)).is_empty());

        let full_share = LatencySplit::new(
            Targets {
                keep: 1.0,
                initial_prefill_share: 1.0,
                ..TARGETS
            },
            None,
        );
        assert_eq!(full_share.prefill_groups(4), 3);
    }

    #[test]
    #[should_panic(expected = "targets.keep")]
    fn rejects_nan_keep() {
        let _ = LatencySplit::new(
            Targets {
                keep: f32::NAN,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.keep")]
    fn rejects_out_of_range_keep() {
        let _ = LatencySplit::new(
            Targets {
                keep: 1.1,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.balance_factor")]
    fn rejects_infinite_balance_factor() {
        let _ = LatencySplit::new(
            Targets {
                balance_factor: f64::INFINITY,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.balance_factor")]
    fn rejects_negative_balance_factor() {
        let _ = LatencySplit::new(
            Targets {
                balance_factor: -1.0,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.initial_prefill_share")]
    fn rejects_nan_initial_prefill_share() {
        let _ = LatencySplit::new(
            Targets {
                initial_prefill_share: f64::NAN,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.initial_prefill_share")]
    fn rejects_out_of_range_initial_prefill_share() {
        let _ = LatencySplit::new(
            Targets {
                initial_prefill_share: -0.01,
                ..TARGETS
            },
            None,
        );
    }
}
