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

use hlse::decision::Candidates;
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{self, Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
use hlse::stats::stats;
use hlse::time::{Duration, Instant};

use crate::checkpoint::{self, checkpoint_state};
use crate::phase::{self, Cadence, PhasePolicy, PhaseTurn};
use crate::placement;
use crate::roles::{self, ContinuationFit, RoleOrder, RoleSplit};
use crate::survival;

/// The series of each request's time to first token, in seconds.
pub const TTFT: &str = "time_to_first_token_seconds";

/// The series of each write of a request's tokens after its first since the write before it,
/// in seconds.
pub const TPOT: &str = "inter_token_latency_seconds";

/// The gauge of how many groups prefill, set at every reading of the latencies.
pub const PREFILL_GROUPS: &str = "prefill_groups";

/// Explicit configuration for [`LatencySplit`]: latency targets, speculative survival bound,
/// tuning cadence, and initial prefill group share. Load-imbalance thresholds are read from
/// `scheduler_config` (`hlse::schedule::balance_thresholds`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slo {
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
    /// Initial fraction of groups assigned to prefill before the first tuning reading, clamped to
    /// `[1, groups - 1]` when `groups >= 2`.
    pub initial_prefill_share: f64,
}

/// Prompts on one end of the group list and decodes on the other, tuned by TTFT/TPOT latencies.
pub struct LatencySplit {
    targets: Slo,
    /// The count of prefill groups the deployment pinned, if any.
    pinned: Option<usize>,
    /// Static placement order of prefill vs. decode groups (`PrefillFirst` by default).
    order: RoleOrder,
    /// How many groups prefill. Soft state: `None` until the first queue of two groups or more,
    /// which starts it at half of them.
    prefill: Option<usize>,
    /// When the latencies were last read.
    tuned: Option<Instant>,
    /// Smooth deficit turn tracker for groups holding both running decodes and running prompts.
    phase_turn: PhaseTurn,
    /// Round-robin tie-breaking cursor across equally hit/loaded prefill groups.
    prefill_turn: usize,
    /// Round-robin tie-breaking cursor across equally loaded decode groups.
    decode_turn: usize,
}

impl LatencySplit {
    /// The schedule of `targets`, with `pinned` prefill groups when stated and as many as the
    /// latencies ask otherwise.
    ///
    /// # Panics
    ///
    /// Panics if `targets.keep` or `targets.initial_prefill_share` is non-finite or outside
    /// `[0.0, 1.0]`.
    pub fn new(targets: Slo, pinned: Option<usize>) -> Self {
        assert!(
            targets.keep.is_finite() && (0.0..=1.0).contains(&targets.keep),
            "LatencySplit targets.keep must be finite and within [0.0, 1.0], got {}",
            targets.keep
        );
        roles::assert_share(
            "LatencySplit targets.initial_prefill_share",
            targets.initial_prefill_share,
        );
        Self {
            targets,
            pinned,
            order: RoleOrder::PrefillFirst,
            prefill: None,
            tuned: None,
            phase_turn: PhaseTurn::decode_first(),
            prefill_turn: 0,
            decode_turn: 0,
        }
    }

    /// Configures whether prefill groups occupy the leading or trailing slice of the group list.
    pub fn with_order(mut self, order: RoleOrder) -> Self {
        self.order = order;
        self
    }

    /// Current prefill/decode role partition over `groups`.
    fn roles(&self, groups: usize) -> RoleSplit {
        let split = match self.pinned.or(self.prefill) {
            Some(count) => RoleSplit::from_count(groups, count),
            None => RoleSplit::from_share(groups, self.targets.initial_prefill_share),
        };
        split.with_order(self.order)
    }

    /// How many of `groups` groups prefill now: zero for zero groups, every group when there is
    /// one, otherwise between one and the groups less one.
    pub fn prefill_groups(&self, groups: usize) -> usize {
        self.roles(groups).prefill_count()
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
    fn verified(keep: f32, request: &Request, available: NonZeroU32) -> NonZeroU32 {
        let max_drafts = available.get() - 1;
        let Some(kept) = survival::prefix(request, f64::from(keep), max_drafts) else {
            return available;
        };
        let drafts = u32::try_from(kept.len()).unwrap_or(u32::MAX);

        NonZeroU32::MIN.saturating_add(drafts).min(available)
    }
}

struct LatencyPhasePolicy<'a> {
    targets: Slo,
    budget: &'a Budget,
    chunk: NonZeroU32,
    fallback_share: f64,
    decode_turn: &'a mut usize,
}

impl PhasePolicy for LatencyPhasePolicy<'_> {
    fn cadence(&self, active_decodes: u32) -> Cadence {
        Cadence::from_latency_targets(
            self.budget,
            self.chunk.get(),
            active_decodes,
            self.targets.ttft,
            self.targets.tpot,
            self.fallback_share,
        )
    }

    fn decode_tokens(&self, request: &Request, pending: u32, available: u32) -> u32 {
        let cap = pending.min(self.chunk.get()).min(available);
        NonZeroU32::new(cap).map_or(0, |avail| {
            LatencySplit::verified(self.targets.keep, request, avail).get()
        })
    }

    fn transfer_target(
        &mut self,
        step: &Packing<'_>,
        roles: RoleSplit,
        prompt_busy: &[bool],
    ) -> Option<usize> {
        let index = roles.transfer_target_from(step, prompt_busy, *self.decode_turn)?;
        *self.decode_turn = index + 1;
        Some(index)
    }
}

/// The group of `range`, by index among the groups of `step`, a new prompt goes to via the shared
/// cache-aware placement rule ([`placement::pick_group`]), breaking equal-hit/equal-load ties
/// round-robin starting at `turn`: `None` for an empty range.
fn prefill_group(
    step: &Packing<'_>,
    range: Range<usize>,
    request: &Request,
    turn: usize,
) -> Option<usize> {
    let count = step.groups().len();
    let candidates: Vec<usize> = range.collect();
    placement::pick_group(step, request, &candidates, |group| {
        roles::tie_order(count, turn, group)
    })
    .map(|(group, _)| group)
}

/// Magic tag for [`LatencySplit`] checkpoint snapshots; wire version is derived automatically
/// from [`LatencySplitCheckpoint`]'s structural [`checkpoint::Schema::FINGERPRINT`].
const CHECKPOINT_MAGIC: [u8; 4] = *b"PDSP";

checkpoint_state! {
    struct LatencySplitCheckpoint {
        prefill: Option<u64>,
        tuned_nanos: Option<u64>,
        phase_turn: PhaseTurn,
        prefill_turn: u64,
        decode_turn: u64,
    }
}

impl hlse::Checkpointable for LatencySplit {
    fn save(&mut self) -> Vec<u8> {
        let payload = LatencySplitCheckpoint {
            prefill: self.prefill.map(|count| count as u64),
            tuned_nanos: self.tuned.map(Instant::as_nanos),
            phase_turn: self.phase_turn,
            prefill_turn: self.prefill_turn as u64,
            decode_turn: self.decode_turn as u64,
        };
        checkpoint::encode(CHECKPOINT_MAGIC, &payload)
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some(saved) = checkpoint::decode::<LatencySplitCheckpoint>(CHECKPOINT_MAGIC, &state)
        else {
            return;
        };
        let prefill = match saved.prefill {
            Some(raw) => {
                let Ok(count) = usize::try_from(raw) else {
                    return;
                };
                Some(count)
            }
            None => None,
        };
        let (Ok(prefill_turn), Ok(decode_turn)) = (
            usize::try_from(saved.prefill_turn),
            usize::try_from(saved.decode_turn),
        ) else {
            return;
        };
        let tuned = saved.tuned_nanos.map(Instant::from_nanos);
        self.prefill = prefill;
        // When a static split (`pinned`) replaces another split, reset `tuned` so the very next
        // step publishes the updated `PREFILL_GROUPS` gauge immediately instead of waiting up to
        // `targets.period`.
        self.tuned = if self.pinned.is_some() && self.pinned != prefill {
            None
        } else {
            tuned
        };
        self.phase_turn = saved.phase_turn;
        self.prefill_turn = prefill_turn;
        self.decode_turn = decode_turn;
    }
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
        let roles = self.roles(step.groups().len());

        let (running, waiting) = requests.partition(|request| request.group().is_some());
        let mut policy = LatencyPhasePolicy {
            targets: self.targets,
            budget: &budget,
            chunk,
            fallback_share: roles.fallback_share(self.targets.initial_prefill_share),
            decode_turn: &mut self.decode_turn,
        };
        phase::schedule_running(
            running,
            &mut step,
            roles,
            chunk,
            &mut self.phase_turn,
            &mut policy,
        );

        // New prompts go to a prefill group via cache-aware placement (breaking equal-hit/equal-
        // load ties round-robin) and waiting continuations (already-generated migrations) go
        // directly to the least-loaded decode group, first come, first served. The base admits
        // them in this order until the first whose memory it cannot place.
        roles.admit_waiting(
            waiting,
            &mut step,
            chunk,
            ContinuationFit::AllowEviction,
            (&mut self.prefill_turn, &mut self.decode_turn),
            |step, prefills, request, _, turn| prefill_group(step, prefills, request, turn),
        );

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
pub fn register(targets: Slo, pinned: Option<usize>) {
    register_with_order(targets, pinned, RoleOrder::PrefillFirst);
}

/// Registers the schedule with the deployment's targets, optional pinned prefill count, and group
/// [`RoleOrder`].
pub fn register_with_order(targets: Slo, pinned: Option<usize>, order: RoleOrder) {
    register::policy::schedule(LatencySplit::new(targets, pinned).with_order(order));
}

#[cfg(test)]
mod tests {
    use hlse::schedule::BlockId;
    use hlse::time::secs;
    use hlse_testing::{Base, Record, budget};

    use super::*;

    const TARGETS: Slo = Slo {
        ttft: secs(2),
        tpot: Duration::from_millis(50),
        keep: 0.6,
        period: secs(5),
        window: secs(10),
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

        // Two groups: one prefills (group 0), one decodes (group 1). Waiting prompt 3 lands on the
        // prefill group and both decodes (including request 1 migrating off group 0) run on the
        // decode group without mixing phases on either group.
        assert_eq!(work.len(), 3);
        assert!(work.contains(&(0, 3, 200)), "{work:?}");
        assert!(work.contains(&(1, 1, 1)), "{work:?}");
        assert!(work.contains(&(1, 2, 1)), "{work:?}");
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
    fn equal_load_decode_migrations_and_continuations_prefer_roomier_decode_group() {
        let mut base = Base::default();
        // Running decode 1 transfers off prefill group 0; waiting continuation 2 admits directly.
        // Decode groups 2 and 3 both start at load 0, with group 3 holding more free KV room.
        base.record(1, decoding(1, 0));
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 512,
                generated: 3,
                ..Record::default()
            },
        );
        let mut schedule = LatencySplit::new(TARGETS, Some(2));
        let work = base.pick(&mut schedule, &[4096, 4096, 1024, 8192], budget(8192, 256));

        // Transfer 1 takes roomier equal-load decode group 3 (load becomes 1); continuation 2 then
        // takes less-loaded decode group 2 (load 0 < 1).
        assert_eq!(work, [(2, 2, 1), (3, 1, 1)]);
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

    /// On a single group holding both running decodes and incoming chunked prefills under a step
    /// budget equal to one chunk, prompts (whose `emitted_at` stays frozen at `arrived_at`) must
    /// never starve running decodes across consecutive chunks, and each turn stays homogeneous
    /// (decodes only on decode turns; one exact `chunk`-sized prefill batch on prompt turns with
    /// zero remainder fragmentation).
    #[test]
    fn mixed_group_alternates_homogeneous_decode_and_chunk_prefill_turns() {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;

        // 15 running decodes that emitted recently at t=1000 (4 pending tokens each under
        // speculative verification: 60 tokens total).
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

        let mut decode_turns = 0usize;
        let mut prompt_turns = 0usize;
        let mut max_consecutive_prompt_turns = 0usize;
        let mut consecutive_prompt_turns = 0usize;

        for step in 0..4 {
            let work = base.pick(&mut schedule, &[1 << 20], step_budget.clone());
            assert!(!work.is_empty(), "step {step} must make progress");

            let has_decode = work.iter().any(|&(_, id, _)| (1..=15).contains(&id));
            let has_prompt = work.iter().any(|&(_, id, _)| id == 100 || id == 101);
            assert_ne!(
                has_decode, has_prompt,
                "step {step} mixed decode and prefill on a single group: {work:?}"
            );

            if has_decode {
                decode_turns += 1;
                consecutive_prompt_turns = 0;
                assert_eq!(
                    work.len(),
                    15,
                    "decode turn must serve all 15 running decodes without starvation: {work:?}"
                );
                assert!(
                    work.iter()
                        .all(|&(group, _, tokens)| group == 0 && tokens == 4),
                    "each decode gets its 4 pending tokens: {work:?}"
                );
                for id in 1..=15 {
                    base.record_mut(id).emitted_at += 30;
                }
            } else {
                prompt_turns += 1;
                consecutive_prompt_turns += 1;
                max_consecutive_prompt_turns =
                    max_consecutive_prompt_turns.max(consecutive_prompt_turns);
                let total_prompt_tokens: u32 = work.iter().map(|&(_, _, tokens)| tokens).sum();
                assert_eq!(
                    total_prompt_tokens, 512,
                    "prompt turn must take one unfragmented 512-token chunk: {work:?}"
                );
                for &(_, id, tokens) in &work {
                    base.record_mut(id).pending -= tokens;
                }
            }
        }

        assert!(
            decode_turns >= 2,
            "decodes must not be starved over 4 steps (got {decode_turns} decode turns)"
        );
        assert!(
            prompt_turns >= 2,
            "prompts must make progress over 4 steps (got {prompt_turns} prompt turns)"
        );
        assert!(
            max_consecutive_prompt_turns <= 1,
            "prompts must not run back-to-back ahead of waiting decodes"
        );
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
        sched.phase_turn = PhaseTurn {
            scaled_deficit: 360_360_000,
            start_prefill: false,
        };
        let snap = sched.save();

        let mut restored = LatencySplit::new(TARGETS, None);
        restored.restore(snap);
        assert_eq!(restored.prefill, Some(3));
        assert_eq!(restored.tuned, Some(Instant::from_nanos(9_876_543)));
        assert_eq!(restored.phase_turn.scaled_deficit, 360_360_000);

        // Switching to a different pinned split resets `tuned` so the new `PREFILL_GROUPS` value
        // is published on the very first step rather than waiting up to `PERIOD`.
        let mut repinned = LatencySplit::new(TARGETS, Some(2));
        repinned.restore(restored.save());
        assert_eq!(repinned.tuned, None);
        assert_eq!(repinned.phase_turn.scaled_deficit, 360_360_000);

        // Legacy v1 layout (`[magic][1u8][...]`) is rejected by the shape-derived fingerprint.
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&CHECKPOINT_MAGIC);
        legacy.push(1);
        legacy.push(1);
        legacy.extend_from_slice(&9_u64.to_le_bytes());
        legacy.push(0);
        legacy.push(1);
        let mut fresh = LatencySplit::new(TARGETS, None);
        fresh.restore(legacy);
        assert_eq!(fresh.prefill, None);
        assert_eq!(fresh.phase_turn, PhaseTurn::decode_first());
    }

    #[test]
    fn mixed_group_derives_cadence_from_latency_targets_and_never_starves_running_prompt_at_zero_free()
     {
        use hlse::schedule::Bucket;
        use std::borrow::Cow;

        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = 512;
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 500,
                pending: 2,
                generated: 10,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                emitted_at: 2,
                pending: 2048,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );

        let profiled_budget = Budget {
            tokens: 512,
            requests: 64,
            buckets: vec![
                Bucket {
                    function: Cow::Borrowed("decode"),
                    tokens: 8,
                    requests: 8,
                    micros: 10_000,
                    capacity: 0,
                    flags: Bucket::PROGRESS,
                    microbatches: 1,
                },
                Bucket {
                    function: Cow::Borrowed("prefill"),
                    tokens: 512,
                    requests: 1,
                    micros: 120_000,
                    capacity: 0,
                    flags: 0,
                    microbatches: 1,
                },
            ],
        };

        // t_d = 10ms, t_p = 120ms, TPOT = 50ms -> 3 decode turns per 1 prefill turn (not 1:1).
        let mut schedule = LatencySplit::new(TARGETS, None);
        for _ in 0..3 {
            assert_eq!(
                base.pick(&mut schedule, &[1 << 20], profiled_budget.clone()),
                [(0, 1, 2)]
            );
        }

        // On step 4 prefill is due: even when `free == [0]` (high watermark / full overwrite state
        // ring), the already-running prompt MUST still place its full chunk so the engine triggers
        // preemption instead of starving into `Fault::Stalled`, and step 5 resumes decodes.
        assert_eq!(
            base.pick(&mut schedule, &[0], profiled_budget.clone()),
            [(0, 2, 512)]
        );
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20], profiled_budget),
            [(0, 1, 2)]
        );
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
            Slo {
                keep: 0.0,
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
            Slo {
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
            Slo {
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
            Slo {
                keep: 1.1,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    #[should_panic(expected = "targets.initial_prefill_share")]
    fn rejects_nan_initial_prefill_share() {
        let _ = LatencySplit::new(
            Slo {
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
            Slo {
                initial_prefill_share: -0.01,
                ..TARGETS
            },
            None,
        );
    }

    #[test]
    fn dep4_plus_dep4_latency_split_balances_both_units_and_swaps_p0d1_to_d0p1() {
        use hlse::Checkpointable;

        // 1. P0+D1 (`pinned = Some(4)`, `PrefillFirst`): 4 consecutive single-request routes on
        //    idle 8-group `DEP4+DEP4` hit all 4 GPUs of Unit 0 (`0..4`) for prefill AND all 4 GPUs
        //    of Unit 1 (`4..8`) for decode.
        let mut p0_d1 = LatencySplit::new(TARGETS, Some(4)).with_order(RoleOrder::PrefillFirst);
        let mut prefills = Vec::new();
        let mut decodes = Vec::new();
        for id in 1..=4u64 {
            let mut base = Base::default();
            base.record(id, waiting(id, 64));
            let first = base.pick(&mut p0_d1, &[1 << 20; 8], budget(8192, 256));
            assert_eq!(first.len(), 1);
            let p = first[0].0;
            prefills.push(p);

            *base.record_mut(id) = decoding(id, p);
            let second = base.pick(&mut p0_d1, &[1 << 20; 8], budget(8192, 256));
            assert_eq!(second.len(), 1);
            decodes.push(second[0].0);
        }
        assert_eq!(prefills, [0, 1, 2, 3]);
        assert_eq!(decodes, [4, 5, 6, 7]);

        // 2. Program hot-swap to D0+P1 (`pinned = Some(4)`, `DecodeFirst`) preserving soft state:
        //    active decodes on Unit 1 (`4..8`) migrate evenly across Unit 0 (`0..4`), in-flight
        //    prompts on Unit 0 stay resident on Unit 0, and new prompts route evenly across Unit 1.
        let snap = p0_d1.save();
        let mut d0_p1 = LatencySplit::new(TARGETS, Some(4)).with_order(RoleOrder::DecodeFirst);
        d0_p1.restore(snap);

        let mut base = Base::default();
        for i in 0..4u64 {
            base.record(10 + i, decoding(10 + i, (4 + i) as usize));
        }
        base.record(
            30,
            Record {
                arrived_at: 1,
                emitted_at: 1,
                pending: 512,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        let work = base.pick(&mut d0_p1, &[1 << 20; 8], budget(8192, 256));
        let mut migrated: Vec<usize> = work
            .iter()
            .filter(|&&(_, id, _)| (10..14).contains(&id))
            .map(|&(g, _, _)| g)
            .collect();
        migrated.sort_unstable();
        assert_eq!(
            migrated,
            [0, 1, 2, 3],
            "D0+P1 swap must migrate Unit 1 decodes evenly across Unit 0 (0..4), got {work:?}"
        );
        assert!(
            work.contains(&(0, 30, 512)),
            "in-flight prompt on Unit 0 must stay resident on group 0"
        );

        // Fresh prompts under D0+P1 rotate evenly across Unit 1 (`4..8`) and hand off to Unit 0
        // (`0..4`).
        let mut p1_slots = Vec::new();
        let mut d0_slots = Vec::new();
        for id in 40..44u64 {
            let mut single = Base::default();
            single.record(id, waiting(id, 64));
            let first = single.pick(&mut d0_p1, &[1 << 20; 8], budget(8192, 256));
            let p = first[0].0;
            p1_slots.push(p);
            *single.record_mut(id) = decoding(id, p);
            let second = single.pick(&mut d0_p1, &[1 << 20; 8], budget(8192, 256));
            d0_slots.push(second[0].0);
        }
        p1_slots.sort_unstable();
        d0_slots.sort_unstable();
        assert_eq!(p1_slots, [4, 5, 6, 7]);
        assert_eq!(d0_slots, [0, 1, 2, 3]);
    }
}
