//! Shared running-request partitioning, latency/budget-derived phase cadence, and work-aware
//! mixed-group turn scheduling for `Fcfs`, `LatencySplit`, and `DemandSplit`.
//!
//! Pure decode groups execute decodes every step and pure prefill groups execute prompts every
//! step. Any group holding both running decodes and running prompts alternates homogeneous decode
//! and chunk-bounded prompt turns according to a [`Cadence`] derived from declared latency targets
//! or measured step budgets, tracked in a scale-invariant fixed-point deficit space so bucket
//! changes never cause starvation storms, and only consumes a turn when placeable work actually
//! fits in the step budget.

use std::num::NonZeroU32;

use hlse::decision::Candidates;
use hlse::request::Request;
use hlse::schedule::{Bucket, Budget, Packing};
use hlse::time::Duration;

use crate::checkpoint::checkpoint_state;
use crate::class::Running;
use crate::roles::{Role, RoleSplit};

/// Execution phase for a group holding both running decodes and running prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Decode,
    Prefill,
}

/// Fixed denominator for [`PhaseTurn`]'s scale-invariant normalized deficit.
///
/// Chosen as `720_720 * 1_000` (a multiple of `1..=16`, `18`, `20`, `24`, `25`, `30`, `50`, `100`,
/// and `1000`) so declared percentage shares and small integer ratios convert without rounding
/// drift while arbitrary coprime microsecond buckets share the same `[0, DEFICIT_SCALE]` unit
/// coordinate space across step transitions.
const DEFICIT_SCALE: i64 = 720_720_000;

/// Reduced positive decode-to-prefill turn ratio (`decode : prefill`) for mixed groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cadence {
    pub(crate) decode: u32,
    pub(crate) prefill: u32,
}

impl Cadence {
    /// Constructs a reduced positive cadence (`>= 1` on both axes).
    pub(crate) fn new(decode: u32, prefill: u32) -> Self {
        let decode = decode.max(1);
        let prefill = prefill.max(1);
        let divisor = gcd(u64::from(decode), u64::from(prefill)) as u32;
        Self {
            decode: decode / divisor,
            prefill: prefill / divisor,
        }
    }

    /// Constructs a reduced cadence from arbitrary positive `u64` weights, scaling down into `u32`
    /// while preserving their ratio.
    fn from_weights(decode: u64, prefill: u64) -> Self {
        let decode = decode.max(1);
        let prefill = prefill.max(1);
        let divisor = gcd(decode, prefill);
        let mut d = decode / divisor;
        let mut p = prefill / divisor;
        let peak = d.max(p);
        if peak > u64::from(u32::MAX) {
            let shift = (64 - peak.leading_zeros()).saturating_sub(32);
            d = (d >> shift).max(1);
            p = (p >> shift).max(1);
        }
        Self::new(d as u32, p as u32)
    }

    /// Converts a declared prefill share in `[0.0, 1.0]` into a reduced `(decode, prefill)` step
    /// cadence. Both sides remain `>= 1` so neither phase starves on a mixed group.
    pub(crate) fn from_prefill_share(prefill_share: f64) -> Self {
        let share = if prefill_share.is_finite() {
            prefill_share.clamp(0.0, 1.0)
        } else {
            0.5
        };
        const BASIS: u32 = 100;
        let prefill = ((share * f64::from(BASIS)).round() as u32).clamp(1, BASIS - 1);
        let decode = BASIS - prefill;
        Self::new(decode, prefill)
    }

    /// Reads measured `(decode_micros, prefill_micros)` from `budget.buckets` when both a
    /// `PROGRESS` decode bucket and a packed prefill bucket carry positive step timings.
    pub(crate) fn measured_step_micros(
        budget: &Budget,
        chunk: u32,
        active_decodes: u32,
    ) -> Option<(u64, u64)> {
        let wanted_rows = active_decodes.max(1);
        let decode_micros = budget
            .buckets
            .iter()
            .filter(|bucket| bucket.flags & Bucket::PROGRESS != 0 && bucket.micros > 0)
            .filter(|bucket| bucket.requests >= wanted_rows)
            .min_by_key(|bucket| (bucket.requests, bucket.tokens))
            .or_else(|| {
                budget
                    .buckets
                    .iter()
                    .filter(|bucket| bucket.flags & Bucket::PROGRESS != 0 && bucket.micros > 0)
                    .max_by_key(|bucket| (bucket.requests, bucket.tokens))
            })
            .map(|bucket| bucket.micros)?;

        let wanted_tokens = chunk.min(budget.tokens).max(1);
        let prefill_micros = budget
            .buckets
            .iter()
            .filter(|bucket| bucket.flags == 0 && bucket.micros > 0)
            .filter(|bucket| bucket.tokens >= wanted_tokens)
            .min_by_key(|bucket| (bucket.tokens, bucket.requests))
            .or_else(|| {
                budget
                    .buckets
                    .iter()
                    .filter(|bucket| bucket.flags == 0 && bucket.micros > 0)
                    .max_by_key(|bucket| (bucket.tokens, bucket.requests))
            })
            .map(|bucket| bucket.micros)?;

        Some((decode_micros, prefill_micros))
    }

    /// Derives a mixed-group cadence from declared `(ttft, tpot)` latency targets and measured
    /// step timings in `budget.buckets`.
    ///
    /// With measured decode step time `t_d` and prefill chunk time `t_p`, inserting one prefill
    /// step after `k` decode steps yields average inter-token latency `t_d + t_p / k`. Choosing
    /// `k = ceil(t_p / (tpot - t_d))` meets `tpot` while bounding `k <= floor(ttft / tpot)` keeps
    /// prompts progressing within the TTFT budget. When `budget.buckets` carries no measured
    /// timings yet, falls back to the declared `fallback_share`.
    pub(crate) fn from_latency_targets(
        budget: &Budget,
        chunk: u32,
        active_decodes: u32,
        ttft: Duration,
        tpot: Duration,
        fallback_share: f64,
    ) -> Self {
        let tpot_us = tpot.as_micros();
        if tpot_us > 0
            && let Some((decode_us, prefill_us)) =
                Self::measured_step_micros(budget, chunk, active_decodes)
        {
            let tpot_us = u64::try_from(tpot_us).unwrap_or(u64::MAX);
            let ttft_us = u64::try_from(ttft.as_micros()).unwrap_or(u64::MAX);
            let max_decode = (ttft_us / tpot_us).max(1);
            let decode_steps = if tpot_us > decode_us {
                prefill_us
                    .div_ceil(tpot_us - decode_us)
                    .clamp(1, max_decode)
            } else {
                max_decode
            };
            return Self::from_weights(decode_steps, 1);
        }
        Self::from_prefill_share(fallback_share)
    }

    /// Derives a time-fair mixed-group cadence matching `prefill_share` of GPU step time using
    /// measured bucket durations `(decode_us, prefill_us)` when available, or `prefill_share`
    /// directly when buckets have not yet reported timings.
    pub(crate) fn from_time_share(
        budget: &Budget,
        chunk: u32,
        active_decodes: u32,
        prefill_share: f64,
    ) -> Self {
        let base = Self::from_prefill_share(prefill_share);
        if let Some((decode_us, prefill_us)) =
            Self::measured_step_micros(budget, chunk, active_decodes)
        {
            let decode_weight = u64::from(base.decode).saturating_mul(prefill_us);
            let prefill_weight = u64::from(base.prefill).saturating_mul(decode_us);
            return Self::from_weights(decode_weight, prefill_weight);
        }
        base
    }

    /// Projects this ratio onto the fixed `[1, DEFICIT_SCALE - 1]` step-share coordinate space,
    /// returning `(decode_threshold, prefill_increment)` with
    /// `decode_threshold + prefill_increment == DEFICIT_SCALE`.
    ///
    /// One decode step accrues `prefill_increment` toward the `decode_threshold` trigger; one
    /// prefill step pays `decode_threshold`. Because every cadence shares the same `DEFICIT_SCALE`
    /// denominator, switching from a coprime microsecond ratio such as `(30_007, 10_003)` to a
    /// reduced ratio such as `(3, 1)` preserves the exact fraction of a cycle already elapsed.
    fn normalized_steps(self) -> (i64, i64) {
        let decode = u128::from(self.decode.max(1));
        let prefill = u128::from(self.prefill.max(1));
        let total = decode + prefill;
        let scale = DEFICIT_SCALE as u128;
        let prefill_inc = ((prefill * scale + total / 2) / total).clamp(1, scale - 1) as i64;
        let decode_threshold = DEFICIT_SCALE - prefill_inc;
        (decode_threshold, prefill_inc)
    }
}

checkpoint_state! {
    /// Scale-invariant Bresenham deficit tracker governing mixed-group decode/prefill turns.
    ///
    /// `scaled_deficit` records net prefill credit owed in fixed-point units of [`DEFICIT_SCALE`]
    /// (independent of any bucket's `gcd` scale): once `scaled_deficit >= decode_threshold`, the
    /// next mixed step prefers prefill. Only actually placed mixed-group work updates
    /// `scaled_deficit`, and bidirectional clamping keeps recovery bounded to a single cycle even
    /// across abrupt cadence changes or forced fallbacks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct PhaseTurn {
        /// Accumulated prefill deficit in fixed-point units of [`DEFICIT_SCALE`].
        pub(crate) scaled_deficit: i64,
        /// Whether the very first mixed step opens with prefill (`true` for `Fcfs`, `false`
        /// for `LatencySplit` and `DemandSplit`).
        pub(crate) start_prefill: bool,
    }
}

impl PhaseTurn {
    /// Starts with a decode turn on the first mixed step.
    pub(crate) const fn decode_first() -> Self {
        Self {
            scaled_deficit: 0,
            start_prefill: false,
        }
    }

    /// Starts with a prefill turn on the first mixed step.
    pub(crate) const fn prefill_first() -> Self {
        Self {
            scaled_deficit: 0,
            start_prefill: true,
        }
    }

    /// Returns the preferred phase for mixed groups under `cadence` without mutating state.
    pub(crate) fn preferred(&self, cadence: Cadence) -> Phase {
        let (decode_threshold, _) = cadence.normalized_steps();
        if self.start_prefill || self.scaled_deficit >= decode_threshold {
            Phase::Prefill
        } else {
            Phase::Decode
        }
    }

    /// Advances turn state after a mixed group actually placed work in phase `ran`.
    pub(crate) fn record(&mut self, ran: Phase, cadence: Cadence) {
        let (decode_threshold, prefill_inc) = cadence.normalized_steps();
        if self.start_prefill {
            self.start_prefill = false;
            self.scaled_deficit = match ran {
                Phase::Prefill => 0,
                Phase::Decode => decode_threshold,
            };
            return;
        }
        match ran {
            Phase::Decode => {
                self.scaled_deficit = self
                    .scaled_deficit
                    .saturating_add(prefill_inc)
                    .clamp(-decode_threshold, DEFICIT_SCALE);
            }
            Phase::Prefill => {
                self.scaled_deficit = self
                    .scaled_deficit
                    .saturating_sub(decode_threshold)
                    .clamp(-decode_threshold, DEFICIT_SCALE);
            }
        }
    }
}

/// Policy hooks specializing [`schedule_running`] for each schedule without duplicating the
/// running-snapshot partition, budget reservation, or mixed-group turn state machine.
pub(crate) trait PhasePolicy {
    /// Derives the decode-to-prefill turn ratio for mixed groups given `active_decodes`.
    fn cadence(&self, active_decodes: u32) -> Cadence;

    /// Tokens requested by running decode `request` with `pending` tokens under `available` step
    /// tokens (defaults to `pending.min(available)`).
    fn decode_tokens(&self, _request: &Request, pending: u32, available: u32) -> u32 {
        pending.min(available)
    }

    /// Selects the decode group in `roles` receiving a decode transferring off a prefill group,
    /// avoiding groups marked `true` in `prompt_busy` (defaults to [`RoleSplit::transfer_target`]).
    fn transfer_target(
        &mut self,
        step: &Packing<'_>,
        roles: RoleSplit,
        prompt_busy: &[bool],
    ) -> Option<usize> {
        roles.transfer_target(step, prompt_busy)
    }
}

/// Schedules all running requests across pure decode groups, pure prefill groups, cross-group
/// decode transfers, and mixed groups holding both running phases.
///
/// - Pure decode groups and cross-group decode transfers always run in [`Running::decode_order`]
///   without being starved by mixed-group prefill turns.
/// - Pure prefill groups continue in arrival order up to the remaining step budget.
/// - Mixed groups (groups in `decoders` holding both local decodes and local prompts) run
///   homogeneous steps governed by `turn` and `policy.cadence(...)`: the preferred phase is tried
///   first, and any mixed group where the preferred phase places zero work immediately falls back
///   to the other phase in the same step so no step is wasted when a prompt cannot fit.
/// - `turn` advances only for a phase that actually placed work on at least one mixed group.
pub(crate) fn schedule_running<'s, P: PhasePolicy>(
    running: Candidates<'s, Request>,
    step: &mut Packing<'s>,
    roles: RoleSplit,
    chunk: NonZeroU32,
    turn: &mut PhaseTurn,
    policy: &mut P,
) {
    let count = step.groups().len();
    if count == 0 {
        return;
    }

    let running = Running::collect(running, step);
    let mut group_has_prompts = vec![false; count];
    let mut group_has_decodes = vec![false; count];
    let mut decodes: Vec<Running<'s>> = Vec::new();
    let mut prompts: Vec<Running<'s>> = Vec::new();
    for item in running {
        match item.role {
            Role::Decode => {
                if roles.is_decoder(item.held) {
                    group_has_decodes[item.held] = true;
                }
                decodes.push(item);
            }
            Role::Prefill => {
                group_has_prompts[item.held] = true;
                prompts.push(item);
            }
        }
    }

    decodes.sort_by_key(Running::decode_order);
    prompts.sort_by_key(|item| (item.arrived_at, item.id));

    let any_mixed = (0..count).any(|g| group_has_prompts[g] && group_has_decodes[g]);
    let mixed_decode_count = (0..count)
        .filter(|&g| group_has_prompts[g] && group_has_decodes[g])
        .map(|g| decodes.iter().filter(|item| item.held == g).count() as u32)
        .max()
        .unwrap_or(1);
    let cadence = policy.cadence(mixed_decode_count);
    let preferred = turn.preferred(cadence);

    let mut mixed_placed_prompt = vec![false; count];
    let mut mixed_placed_decode = vec![false; count];
    let mut mixed_prompt_cap = vec![chunk.get(); count];

    // On a preferred prefill turn for mixed groups, reserve enough step budget for pure decode
    // groups and cross-group decode transfers first, then place mixed-group prompts up to the
    // remaining step budget. Already-running prompts are never truncated or skipped by
    // `step.free(g)` (which measures room for *new* requests and deducts overwrite state pages):
    // placing them lets the engine reclaim blocks via `Schedule::preempt` instead of starving
    // running prompts into `Fault::Stalled`. Any mixed group whose prompt could not fit in the
    // step budget (`prompt_tokens == 0`, `prompt_requests == 0`, or `step.place == None`) leaves
    // `mixed_placed_prompt[g] == false` and immediately falls back to running decodes below.
    let mut remaining_prompts: Vec<Running<'s>> = Vec::new();
    if any_mixed && preferred == Phase::Prefill {
        let mut reserved_tokens = 0_u32;
        let mut reserved_requests = 0_u32;
        let step_tokens = step.tokens();
        for item in &decodes {
            let on_mixed = roles.is_decoder(item.held) && group_has_prompts[item.held];
            if on_mixed {
                continue;
            }
            let needed = policy.decode_tokens(&item.request, item.pending, step_tokens);
            if needed > 0 {
                reserved_tokens = reserved_tokens.saturating_add(needed);
                reserved_requests = reserved_requests.saturating_add(1);
            }
        }
        let mut prompt_tokens = step.tokens().saturating_sub(reserved_tokens);
        let mut prompt_requests = step.requests().saturating_sub(reserved_requests);

        for item in prompts {
            let is_mixed = group_has_decodes[item.held];
            if !is_mixed {
                remaining_prompts.push(item);
                continue;
            }
            if prompt_requests == 0 || prompt_tokens == 0 {
                remaining_prompts.push(item);
                continue;
            }
            let wanted = item
                .pending
                .min(chunk.get())
                .min(mixed_prompt_cap[item.held])
                .min(prompt_tokens);
            if wanted == 0 {
                continue;
            }
            if let Some(placed) = step.place(item.held, item.pick, wanted) {
                mixed_placed_prompt[item.held] = true;
                mixed_prompt_cap[item.held] =
                    mixed_prompt_cap[item.held].saturating_sub(placed.get());
                prompt_tokens = prompt_tokens.saturating_sub(placed.get());
                prompt_requests = prompt_requests.saturating_sub(1);
            }
        }
    } else {
        remaining_prompts = prompts;
    }

    // Decodes pass: pure decode groups, cross-group decode transfers, and any mixed group that
    // did not place a prompt turn (either because decode is preferred or because no prompt could
    // fit on that group).
    for item in decodes {
        let Some(room) = step.room() else {
            break;
        };
        let wanted = policy.decode_tokens(&item.request, item.pending, room.get());
        if wanted == 0 {
            continue;
        }
        let index = if roles.migrates(item.held, Role::Decode) {
            let Some(index) = policy.transfer_target(step, roles, &mixed_placed_prompt) else {
                continue;
            };
            step.transfer(item.held, index);
            index
        } else {
            if mixed_placed_prompt[item.held] {
                continue;
            }
            item.held
        };

        if step.place(index, item.pick, wanted).is_some()
            && item.held == index
            && group_has_prompts[index]
        {
            mixed_placed_decode[index] = true;
        }
    }

    // Prompts pass: pure prefill groups always advance, and mixed groups whose preferred decode
    // turn placed zero decodes can still fall back to running a prompt chunk.
    for item in remaining_prompts {
        let Some(room) = step.room() else {
            break;
        };
        let is_mixed = group_has_decodes[item.held];
        if is_mixed && mixed_placed_decode[item.held] {
            continue;
        }
        let wanted = if is_mixed {
            item.pending
                .min(chunk.get())
                .min(mixed_prompt_cap[item.held])
                .min(room.get())
        } else {
            item.pending.min(chunk.get()).min(room.get())
        };
        if wanted == 0 {
            continue;
        }
        if let Some(placed) = step.place(item.held, item.pick, wanted)
            && is_mixed
        {
            mixed_placed_prompt[item.held] = true;
            mixed_prompt_cap[item.held] = mixed_prompt_cap[item.held].saturating_sub(placed.get());
        }
    }

    // Advance turn state strictly according to what actually placed work on mixed groups.
    if any_mixed {
        let ran_prompt = mixed_placed_prompt.iter().any(|&placed| placed);
        let ran_decode = mixed_placed_decode.iter().any(|&placed| placed);
        match (preferred, ran_prompt, ran_decode) {
            (Phase::Prefill, true, _) | (Phase::Decode, true, false) => {
                turn.record(Phase::Prefill, cadence);
            }
            (Phase::Decode, _, true) | (Phase::Prefill, false, true) => {
                turn.record(Phase::Decode, cadence);
            }
            (_, false, false) => {}
        }
    }
}

const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use hlse::schedule::{Bucket, Budget};
    use hlse::time::Duration;

    use super::*;

    fn bucket(
        function: &'static str,
        tokens: u32,
        requests: u32,
        micros: u64,
        flags: u8,
    ) -> Bucket {
        Bucket {
            function: Cow::Borrowed(function),
            tokens,
            requests,
            micros,
            capacity: 0,
            flags,
            microbatches: 1,
        }
    }

    #[test]
    fn latency_targets_derive_exact_decode_to_prefill_cadence_from_measured_buckets() {
        let budget = Budget {
            tokens: 4096,
            requests: 128,
            buckets: vec![
                bucket("decode", 16, 16, 10_000, Bucket::PROGRESS),
                bucket("prefill", 512, 1, 120_000, 0),
            ],
        };
        // t_d = 10ms, t_p = 120ms, TPOT = 50ms -> k = ceil(120 / (50 - 10)) = 3 decodes/prefill.
        assert_eq!(
            Cadence::from_latency_targets(
                &budget,
                512,
                16,
                Duration::from_secs(2),
                Duration::from_millis(50),
                0.5,
            ),
            Cadence::new(3, 1)
        );

        // Tight TTFT bounds the maximum decode streak to floor(ttft / tpot) = 2.
        assert_eq!(
            Cadence::from_latency_targets(
                &budget,
                512,
                16,
                Duration::from_millis(100),
                Duration::from_millis(50),
                0.5,
            ),
            Cadence::new(2, 1)
        );

        // Without measured bucket timings, falls back to declared prefill share.
        let unprofiled = Budget {
            tokens: 4096,
            requests: 128,
            buckets: Vec::new(),
        };
        assert_eq!(
            Cadence::from_latency_targets(
                &unprofiled,
                512,
                16,
                Duration::from_secs(2),
                Duration::from_millis(50),
                0.25,
            ),
            Cadence::new(3, 1)
        );
    }

    #[test]
    fn time_share_derives_proportional_step_cadence_from_bucket_timings() {
        let budget = Budget {
            tokens: 4096,
            requests: 128,
            buckets: vec![
                bucket("decode", 16, 16, 10_000, Bucket::PROGRESS),
                bucket("prefill", 512, 1, 30_000, 0),
            ],
        };
        // Equal GPU time (0.5 share) when prefill takes 3x decode -> 3 decode steps per prefill.
        assert_eq!(
            Cadence::from_time_share(&budget, 512, 16, 0.5),
            Cadence::new(3, 1)
        );
        // 40% prefill share with equal-cost unprofiled steps -> 3 decode : 2 prefill.
        let unprofiled = Budget {
            tokens: 4096,
            requests: 128,
            buckets: Vec::new(),
        };
        assert_eq!(
            Cadence::from_time_share(&unprofiled, 512, 16, 0.4),
            Cadence::new(3, 2)
        );
    }

    #[test]
    fn phase_turn_produces_smooth_weighted_sequences_and_preserves_prefill_credit_on_fallback() {
        let cadence = Cadence::new(3, 1);
        let mut turn = PhaseTurn::decode_first();
        let seq: Vec<Phase> = (0..8)
            .map(|_| {
                let phase = turn.preferred(cadence);
                turn.record(phase, cadence);
                phase
            })
            .collect();
        assert_eq!(
            seq,
            [
                Phase::Decode,
                Phase::Decode,
                Phase::Decode,
                Phase::Prefill,
                Phase::Decode,
                Phase::Decode,
                Phase::Decode,
                Phase::Prefill,
            ]
        );

        // If prefill is preferred on step 4 but cannot fit (so decode runs instead), prefill stays
        // preferred on the very next step rather than waiting another 3 decode turns.
        let mut fallback = PhaseTurn::decode_first();
        for _ in 0..3 {
            assert_eq!(fallback.preferred(cadence), Phase::Decode);
            fallback.record(Phase::Decode, cadence);
        }
        assert_eq!(fallback.preferred(cadence), Phase::Prefill);
        fallback.record(Phase::Decode, cadence);
        assert_eq!(fallback.preferred(cadence), Phase::Prefill);
    }

    #[test]
    fn phase_turn_is_scale_invariant_across_coprime_bucket_switches_in_both_directions() {
        // Reproduce a realistic bucket switch: step 1..2 hit coprime measured timings
        // `(decode_us = 10_003, prefill_us = 30_007)` (`gcd = 1`, cadence 30_007 : 10_003), then
        // step 3 switches to a reduced bucket `(12_000, 36_000)` (`gcd = 12_000`, cadence 3 : 1).
        let coprime = Cadence::new(30_007, 10_003);
        let reduced = Cadence::new(3, 1);

        // Forward direction: 2 decode steps under coprime cadence, then switch to (3, 1).
        // Must take 1 more decode step and then 1 prefill — never a multi-thousand prefill storm.
        let mut forward = PhaseTurn::decode_first();
        assert_eq!(forward.preferred(coprime), Phase::Decode);
        forward.record(Phase::Decode, coprime);
        assert_eq!(forward.preferred(coprime), Phase::Decode);
        forward.record(Phase::Decode, coprime);

        let after_forward: Vec<Phase> = (0..6)
            .map(|_| {
                let phase = forward.preferred(reduced);
                forward.record(phase, reduced);
                phase
            })
            .collect();
        assert_eq!(
            after_forward,
            [
                Phase::Decode,
                Phase::Prefill,
                Phase::Decode,
                Phase::Decode,
                Phase::Decode,
                Phase::Prefill,
            ]
        );

        // Positive saturation under coprime cadence, then switch to (3, 1): at most 1 prefill
        // before decodes resume.
        let mut positive_sat = PhaseTurn::decode_first();
        for _ in 0..5 {
            positive_sat.record(Phase::Decode, coprime);
        }
        assert_eq!(positive_sat.preferred(reduced), Phase::Prefill);
        positive_sat.record(Phase::Prefill, reduced);
        assert_eq!(positive_sat.preferred(reduced), Phase::Decode);

        // Reverse direction: forced prefill when deficit == 0 under coprime cadence drives
        // `scaled_deficit` negative (`-decode_threshold`), then cadence switches to (3, 1).
        // Recovery must be bounded to at most 1 payback cycle + 1 normal 3:1 cycle (6 decodes),
        // never 30,000+ consecutive decode steps.
        let mut reverse = PhaseTurn::decode_first();
        reverse.record(Phase::Prefill, coprime);
        let mut decodes_until_prefill = 0;
        while reverse.preferred(reduced) == Phase::Decode {
            reverse.record(Phase::Decode, reduced);
            decodes_until_prefill += 1;
            assert!(
                decodes_until_prefill <= 8,
                "decode streak exceeded bounded single-cycle recovery after coprime switch"
            );
        }
        assert_eq!(decodes_until_prefill, 6);
        assert_eq!(reverse.preferred(reduced), Phase::Prefill);
    }

    #[test]
    fn mixed_group_running_prompt_places_full_chunk_when_free_is_zero_or_small() {
        use hlse::Checkpointable;
        use hlse::decision::Candidates;
        use hlse::request::Request;
        use hlse::schedule::{Batch, Block, Group, Packing, Schedule, Shortage, Victim};
        use hlse_testing::{Base, Record, budget};

        struct FixedMixedSchedule {
            cadence: Cadence,
            turn: PhaseTurn,
        }

        impl Checkpointable for FixedMixedSchedule {}

        impl PhasePolicy for FixedMixedSchedule {
            fn cadence(&self, _active_decodes: u32) -> Cadence {
                self.cadence
            }
        }

        impl Schedule for FixedMixedSchedule {
            fn pick<'s>(
                &mut self,
                requests: Candidates<'s, Request>,
                groups: Candidates<'s, Group>,
                budget: Budget,
            ) -> Vec<Batch<'s>> {
                let mut step = Packing::new(groups, &budget);
                let count = step.groups().len();
                let (running, _waiting) = requests.partition(|request| request.group().is_some());
                let mut turn = self.turn;
                schedule_running(
                    running,
                    &mut step,
                    RoleSplit::shared(count),
                    NonZeroU32::new(512).unwrap(),
                    &mut turn,
                    self,
                );
                self.turn = turn;
                step.finish()
            }

            fn preempt<'s>(
                &mut self,
                _requests: Candidates<'s, Request>,
                _blocks: Candidates<'s, Block>,
                _shortage: Shortage,
            ) -> Vec<Victim<'s>> {
                Vec::new()
            }
        }

        let mut base = Base::default();
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 1,
                pending: 2048,
                generated: 0,
                group: Some(0),
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                emitted_at: 2,
                pending: 1,
                generated: 5,
                group: Some(0),
                ..Record::default()
            },
        );

        // Even with 0 free positions (e.g. high KV watermark or full SSM overwrite ring) or a
        // small free count (`7 < 512`), an already-running prompt MUST place its full chunk so the
        // engine triggers `Schedule::preempt` rather than starving into `Fault::Stalled` or
        // micro-chunking off-bucket.
        for free in [0_u32, 7] {
            let mut schedule = FixedMixedSchedule {
                cadence: Cadence::new(1, 1),
                turn: PhaseTurn::prefill_first(),
            };
            assert_eq!(
                base.pick(&mut schedule, &[free], budget(4096, 16)),
                [(0, 1, 512)],
                "running prompt must place full chunk when free={free}"
            );
        }
    }

    #[test]
    fn exhausted_prompt_budget_on_preferred_prefill_falls_back_to_decode_and_keeps_credit() {
        use hlse::Checkpointable;
        use hlse::decision::Candidates;
        use hlse::request::Request;
        use hlse::schedule::{Batch, Block, Group, Packing, Schedule, Shortage, Victim};
        use hlse_testing::{Base, Record, budget};

        struct UnplaceableTransferSchedule {
            turn: PhaseTurn,
        }

        impl Checkpointable for UnplaceableTransferSchedule {}

        impl PhasePolicy for UnplaceableTransferSchedule {
            fn cadence(&self, _active_decodes: u32) -> Cadence {
                Cadence::new(3, 1)
            }

            fn transfer_target(
                &mut self,
                _step: &Packing<'_>,
                _roles: RoleSplit,
                _prompt_busy: &[bool],
            ) -> Option<usize> {
                // Simulates all decode groups unable to accept a transfer in this step.
                None
            }
        }

        impl Schedule for UnplaceableTransferSchedule {
            fn pick<'s>(
                &mut self,
                requests: Candidates<'s, Request>,
                groups: Candidates<'s, Group>,
                budget: Budget,
            ) -> Vec<Batch<'s>> {
                let mut step = Packing::new(groups, &budget);
                let count = step.groups().len();
                let (running, _waiting) = requests.partition(|request| request.group().is_some());
                let mut turn = self.turn;
                schedule_running(
                    running,
                    &mut step,
                    RoleSplit::from_count(count, 1),
                    NonZeroU32::new(512).unwrap(),
                    &mut turn,
                    self,
                );
                self.turn = turn;
                step.finish()
            }

            fn preempt<'s>(
                &mut self,
                _requests: Candidates<'s, Request>,
                _blocks: Candidates<'s, Block>,
                _shortage: Shortage,
            ) -> Vec<Victim<'s>> {
                Vec::new()
            }
        }

        // Group 0 is a pure prefill group holding an already-decoding request awaiting transfer;
        // Group 1 is a mixed group holding both a running prompt and a running decode.
        let mut base = Base::default();
        base.record(
            1,
            Record {
                arrived_at: 1,
                emitted_at: 1,
                pending: 2,
                generated: 4,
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
                group: Some(1),
                ..Record::default()
            },
        );
        base.record(
            3,
            Record {
                arrived_at: 3,
                emitted_at: 3,
                pending: 1,
                generated: 6,
                group: Some(1),
                ..Record::default()
            },
        );

        let mut schedule = UnplaceableTransferSchedule {
            turn: PhaseTurn::prefill_first(),
        };

        // Step 1: preferred prefill turn, but `budget.tokens == 2` is fully reserved by the
        // non-mixed decode on group 0 (`prompt_tokens == 0`). When that transfer cannot place,
        // mixed group 1 falls back to its local decode without wasting a step, and preserves
        // prefill credit for step 2.
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20, 1 << 20], budget(2, 16)),
            [(1, 3, 1)]
        );
        assert_eq!(schedule.turn.preferred(Cadence::new(3, 1)), Phase::Prefill);

        // Step 2: once step budget has room for prefill, mixed group 1 immediately takes its
        // preserved prefill turn.
        assert_eq!(
            base.pick(&mut schedule, &[1 << 20, 1 << 20], budget(4096, 16)),
            [(1, 2, 512)]
        );
    }
}
