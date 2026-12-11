//! Shared running-request partitioning, latency/budget-derived phase cadence, and work-aware
//! mixed-group turn scheduling for `Arrival`, `LatencySplit`, and `DemandSplit`.
//!
//! Pure decode groups execute decodes every step and pure prefill groups execute prompts every
//! step. Any group holding both running decodes and running prompts alternates homogeneous decode
//! and chunk-bounded prompt turns according to a [`Cadence`] derived from declared latency targets
//! or measured step budgets, and only consumes a turn when placeable work actually fits in that
//! step—so an unplaceable prompt never forces running decodes to yield an idle step.

use std::num::NonZeroU32;
use std::ops::Range;

use hlse::decision::Candidates;
use hlse::request::Request;
use hlse::schedule::{Bucket, Budget, Packing};
use hlse::time::Duration;

use crate::checkpoint::checkpoint_state;
use crate::class::Running;

/// Execution phase for a group holding both running decodes and running prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Decode,
    Prefill,
}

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
}

checkpoint_state! {
    /// Smooth Bresenham deficit tracker governing mixed-group decode/prefill turns across steps.
    ///
    /// Positive `deficit` tracks decode steps run since the last prefill turn; once
    /// `deficit >= cadence.decode`, the next mixed step prefers prefill. Only actually placed
    /// mixed-group work updates `deficit`, so an unplaceable step never burns a turn.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct PhaseTurn {
        /// Accumulated prefill deficit in cadence units.
        pub(crate) deficit: i64,
        /// Whether the very first mixed step opens with prefill (`true` for `Arrival`, `false`
        /// for `LatencySplit` and `DemandSplit`).
        pub(crate) start_prefill: bool,
    }
}

impl PhaseTurn {
    /// Starts with a decode turn on the first mixed step.
    pub(crate) const fn decode_first() -> Self {
        Self {
            deficit: 0,
            start_prefill: false,
        }
    }

    /// Starts with a prefill turn on the first mixed step.
    pub(crate) const fn prefill_first() -> Self {
        Self {
            deficit: 0,
            start_prefill: true,
        }
    }

    /// Returns the preferred phase for mixed groups under `cadence` without mutating state.
    pub(crate) fn preferred(&self, cadence: Cadence) -> Phase {
        if self.start_prefill || self.deficit >= i64::from(cadence.decode) {
            Phase::Prefill
        } else {
            Phase::Decode
        }
    }

    /// Advances turn state after a mixed group actually placed work in phase `ran`.
    pub(crate) fn record(&mut self, ran: Phase, cadence: Cadence) {
        let dw = i64::from(cadence.decode);
        let pw = i64::from(cadence.prefill);
        if self.start_prefill {
            self.start_prefill = false;
            self.deficit = match ran {
                Phase::Prefill => 0,
                Phase::Decode => dw,
            };
            return;
        }
        match ran {
            Phase::Decode => {
                self.deficit = self.deficit.saturating_add(pw).min(dw.saturating_add(pw));
            }
            Phase::Prefill => {
                self.deficit = self.deficit.saturating_sub(dw).max(-dw);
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

    /// Selects the decode group in `decoders` receiving a decode transferring off a prefill group,
    /// avoiding groups marked `true` in `prompt_busy` (defaults to `None` when all groups decode).
    fn transfer_target(
        &self,
        _step: &Packing<'_>,
        _decoders: Range<usize>,
        _prompt_busy: &[bool],
    ) -> Option<usize> {
        None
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
    decoders: Range<usize>,
    chunk: NonZeroU32,
    turn: &mut PhaseTurn,
    policy: &P,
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

    decodes.sort_by_key(Running::decode_order);
    prompts.sort_by_key(|item| (item.arrived_at, item.id));

    let any_mixed = (0..count).any(|g| group_has_prompts[g] && group_has_decodes[g]);
    let mixed_decode_count = decodes
        .iter()
        .filter(|item| decoders.contains(&item.held) && group_has_prompts[item.held])
        .count() as u32;
    let cadence = policy.cadence(mixed_decode_count.max(decodes.len() as u32));
    let preferred = turn.preferred(cadence);

    let mut mixed_placed_prompt = vec![false; count];
    let mut mixed_placed_decode = vec![false; count];
    let mut mixed_prompt_cap = vec![chunk.get(); count];

    // On a preferred prefill turn for mixed groups, reserve enough step budget for pure decode
    // groups and cross-group decode transfers first, then attempt to place mixed-group prompts
    // before running decodes. Any mixed group where no prompt fits (`step.free(g) == 0` or zero
    // remaining token/request budget) leaves `mixed_placed_prompt[g] == false` and is immediately
    // served by the decode pass below without wasting a step.
    let mut remaining_prompts: Vec<Running<'s>> = Vec::new();
    if any_mixed && preferred == Phase::Prefill {
        let mut reserved_tokens = 0_u32;
        let mut reserved_requests = 0_u32;
        let step_tokens = step.tokens();
        for item in &decodes {
            let on_mixed = decoders.contains(&item.held) && group_has_prompts[item.held];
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
                continue;
            }
            let free = step.free(item.held);
            let wanted = item
                .pending
                .min(chunk.get())
                .min(mixed_prompt_cap[item.held])
                .min(free)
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
        let index = if decoders.contains(&item.held) {
            if mixed_placed_prompt[item.held] {
                continue;
            }
            item.held
        } else {
            let Some(index) = policy.transfer_target(step, decoders.clone(), &mixed_placed_prompt)
            else {
                continue;
            };
            step.transfer(item.held, index);
            index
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
                .min(step.free(item.held))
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
}
