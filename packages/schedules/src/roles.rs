//! Shared prefill/decode role grouping, migration target selection, and role-aware waiting
//! admission for disaggregated and mixed-role schedules (`Arrival`, `DemandSplit`,
//! `LatencySplit`, `Hierarchical`, and `SchedClass`).
//!
//! Together with [`crate::phase`] (stage rotation on mixed groups), this module isolates the
//! common group-partition and decode-migration mechanics so each concrete schedule specifies only
//! how it decides the prefill/decode split and how new prompts pick among prefill groups.

use std::cmp::Reverse;
use std::num::NonZeroU32;
use std::ops::Range;

use hlse::decision::Candidates;
use hlse::request::Request;
use hlse::schedule::Packing;

/// Computation role of a request or group under prefill/decode separation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Prompt prefill (`generated() == 0`).
    Prefill,
    /// Post-prefill token generation or speculative verification (`generated() > 0`).
    Decode,
}

impl Role {
    /// Classifies `request` as prefill before its first generated token and decode once it has
    /// produced at least one token.
    pub(crate) fn of(request: &Request) -> Self {
        if request.generated() > 0 {
            Self::Decode
        } else {
            Self::Prefill
        }
    }

    /// Child partition index used by two-part role dividers (`0` for prefill, `1` for decode).
    pub(crate) const fn part(self) -> usize {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
        }
    }
}

/// Validates that a configured prefill share is finite and within `[0.0, 1.0]`.
///
/// # Panics
///
/// Panics with `label` in the message if `share` is NaN, infinite, negative, or above `1.0`.
pub(crate) fn assert_share(label: &str, share: f64) {
    assert!(
        share.is_finite() && (0.0..=1.0).contains(&share),
        "{label} must be finite and within [0.0, 1.0], got {share}"
    );
}

/// Whether waiting decode continuations (`generated() > 0`) must fit within a decoder's currently
/// free positions or may admit onto the least-loaded decoder so the base can reclaim shared
/// blocks on demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContinuationFit {
    /// Admit only onto a decode group with `step.free(group) >= pending`, stopping on the first
    /// continuation that fits nowhere (matching worst-fit prompt admission in `DemandSplit`).
    RequireFree,
    /// Admit onto the least-loaded decode group regardless of current free positions so the base
    /// can evict shared blocks before stalling (matching `LatencySplit`).
    AllowEviction,
}

/// Partition of `0..groups` into prefill groups (`0..prefill`) and decode groups.
///
/// - When `groups < 2` or constructed via [`RoleSplit::shared`], `prefill == groups` so every
///   group computes both phases (`prefills() == 0..groups`, `decoders() == 0..groups`) and no
///   request migrates across groups.
/// - When `groups >= 2` and disaggregated (`1 <= prefill < groups`), `0..prefill` prefill and
///   `prefill..groups` decode; decoding requests still held on `0..prefill` migrate to a decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoleSplit {
    groups: usize,
    prefill: usize,
}

impl RoleSplit {
    /// Assigns every group in `0..groups` to serve both prefill and decode phases (no cross-group
    /// migration).
    pub(crate) const fn shared(groups: usize) -> Self {
        Self {
            groups,
            prefill: groups,
        }
    }

    /// Disaggregates `groups` with `prefill` prefill groups, clamped to `[1, groups - 1]` when
    /// `groups >= 2` and keeping all `groups` shared when `groups < 2`.
    pub(crate) fn from_count(groups: usize, prefill: usize) -> Self {
        let prefill = if groups < 2 {
            groups
        } else {
            prefill.clamp(1, groups - 1)
        };
        Self { groups, prefill }
    }

    /// Disaggregates `groups` by rounding `groups * prefill_share` into `[1, groups - 1]` when
    /// `groups >= 2`, or keeping all `groups` shared when `groups < 2`.
    pub(crate) fn from_share(groups: usize, prefill_share: f64) -> Self {
        if groups < 2 {
            return Self::shared(groups);
        }
        let prefill = (groups as f64 * prefill_share).round() as usize;
        Self::from_count(groups, prefill)
    }

    /// Number of groups assigned to prefill (`0` for zero groups, `1` for one group, otherwise
    /// within `[1, groups - 1]` when disaggregated or `groups` when shared).
    pub(crate) const fn prefill_count(self) -> usize {
        self.prefill
    }

    /// Index range of groups accepting new prompts.
    pub(crate) const fn prefills(self) -> Range<usize> {
        0..self.prefill
    }

    /// Index range of groups executing decodes (all groups when shared or single-group).
    pub(crate) const fn decoders(self) -> Range<usize> {
        if self.prefill == self.groups {
            0..self.groups
        } else {
            self.prefill..self.groups
        }
    }

    /// Whether `group` belongs to the decode set.
    pub(crate) fn is_decoder(self, group: usize) -> bool {
        self.decoders().contains(&group)
    }

    /// Owning role of `group` under this split (`Role::Prefill` for prefill groups or when
    /// `groups < 2`, `Role::Decode` for dedicated decode groups).
    pub(crate) const fn owner(self, group: usize) -> Role {
        if self.groups < 2 || group < self.prefill {
            Role::Prefill
        } else {
            Role::Decode
        }
    }

    /// Whether a running request with `role` currently held on `held_group` must migrate to a
    /// decode group (a decoding request sitting on a non-decoder prefill group). Running prompts
    /// never migrate mid-prefill.
    pub(crate) fn migrates(self, held_group: usize, role: Role) -> bool {
        role == Role::Decode && held_group < self.groups && !self.is_decoder(held_group)
    }

    /// Prefill share fallback for mixed-group cadence when no measured bucket timings are present:
    /// the active split fraction when `groups >= 2`, or `idle_share` for a single/empty group.
    pub(crate) fn fallback_share(self, idle_share: f64) -> f64 {
        if self.groups >= 2 {
            self.prefill as f64 / self.groups as f64
        } else {
            idle_share
        }
    }

    /// Selects the decode group receiving a running decode migrating off a prefill group, skipping
    /// groups marked `true` in `prompt_busy` (mixed groups executing a prompt turn in the current
    /// step). Prefers least request load, then most free KV positions, then lowest group index.
    pub(crate) fn transfer_target(self, step: &Packing<'_>, prompt_busy: &[bool]) -> Option<usize> {
        self.decoders()
            .filter(|&group| !prompt_busy[group])
            .min_by_key(|&group| (step.load(group), Reverse(step.free(group)), group))
    }

    /// Selects the least-loaded decode group with at least `min_free` free KV positions, breaking
    /// equal-load ties by most free positions and then lowest group index.
    pub(crate) fn decode_target(self, step: &Packing<'_>, min_free: u32) -> Option<usize> {
        self.decoders()
            .filter(|&group| step.free(group) >= min_free)
            .min_by_key(|&group| (step.load(group), Reverse(step.free(group)), group))
    }

    /// Admits waiting requests in arrival order according to their [`Role`]:
    ///
    /// - Waiting continuations (`Role::Decode`, e.g. epoch migrations) admit directly onto the
    ///   least-loaded decode group selected under `fit` and charge `1` token of the step budget
    ///   (admission transfers context without computing a full prompt step).
    /// - New prompts (`Role::Prefill`) select a group from `self.prefills()` via `pick_prefill`
    ///   and charge up to `chunk` tokens of the step budget.
    ///
    /// Admission stops at the first request whose role target returns `None` or once the step's
    /// token or request budget is exhausted, preserving FIFO head-of-line fairness.
    pub(crate) fn admit_waiting<'s, F>(
        self,
        waiting: Candidates<'s, Request>,
        step: &mut Packing<'s>,
        chunk: NonZeroU32,
        fit: ContinuationFit,
        mut pick_prefill: F,
    ) where
        F: FnMut(&Packing<'s>, Range<usize>, &Request, NonZeroU32) -> Option<usize>,
    {
        let prefills = self.prefills();
        for (pick, request) in waiting.split() {
            let Some(pending) = NonZeroU32::new(request.pending()) else {
                continue;
            };
            if step.room().is_none() {
                break;
            }
            let (index, wanted) = match Role::of(&request) {
                Role::Decode => {
                    let min_free = match fit {
                        ContinuationFit::RequireFree => pending.get(),
                        ContinuationFit::AllowEviction => 0,
                    };
                    let Some(index) = self.decode_target(step, min_free) else {
                        break;
                    };
                    (index, 1)
                }
                Role::Prefill => {
                    let Some(index) = pick_prefill(step, prefills.clone(), &request, pending)
                    else {
                        break;
                    };
                    (index, pending.min(chunk).get())
                }
            };
            if step.admit(index, pick, wanted, pending.get()).is_none() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hlse::Checkpointable;
    use hlse::decision::Candidates;
    use hlse::request::Request;
    use hlse::schedule::{Batch, Block, Budget, Group, Packing, Schedule, Shortage, Victim};
    use hlse_testing::{Base, Record, budget};

    use super::*;

    #[test]
    fn role_split_handles_zero_single_shared_and_clamped_counts() {
        let zero = RoleSplit::from_share(0, 0.5);
        assert_eq!(zero.prefill_count(), 0);
        assert_eq!(zero.prefills(), 0..0);
        assert_eq!(zero.decoders(), 0..0);
        assert_eq!(zero.owner(0), Role::Prefill);
        assert!(!zero.migrates(0, Role::Decode));
        assert_eq!(zero.fallback_share(0.25), 0.25);

        let one = RoleSplit::from_share(1, 0.5);
        assert_eq!(one.prefill_count(), 1);
        assert_eq!(one.prefills(), 0..1);
        assert_eq!(one.decoders(), 0..1);
        assert!(one.is_decoder(0));
        assert_eq!(one.owner(0), Role::Prefill);
        assert!(!one.migrates(0, Role::Decode));
        assert_eq!(one.fallback_share(0.3), 0.3);

        let shared = RoleSplit::shared(4);
        assert_eq!(shared.prefill_count(), 4);
        assert_eq!(shared.prefills(), 0..4);
        assert_eq!(shared.decoders(), 0..4);
        for g in 0..4 {
            assert!(shared.is_decoder(g));
            assert!(!shared.migrates(g, Role::Decode));
        }

        let clamped_low = RoleSplit::from_share(4, 0.0);
        assert_eq!(clamped_low.prefill_count(), 1);
        assert_eq!(clamped_low.prefills(), 0..1);
        assert_eq!(clamped_low.decoders(), 1..4);
        assert_eq!(clamped_low.owner(0), Role::Prefill);
        assert_eq!(clamped_low.owner(1), Role::Decode);
        assert!(clamped_low.migrates(0, Role::Decode));
        assert!(!clamped_low.migrates(0, Role::Prefill));
        assert!(!clamped_low.migrates(1, Role::Decode));
        assert_eq!(clamped_low.fallback_share(0.5), 0.25);

        let clamped_high = RoleSplit::from_count(4, 99);
        assert_eq!(clamped_high.prefill_count(), 3);
        assert_eq!(clamped_high.prefills(), 0..3);
        assert_eq!(clamped_high.decoders(), 3..4);
        assert!(clamped_high.migrates(2, Role::Decode));
        assert!(!clamped_high.migrates(3, Role::Decode));
        assert!(!clamped_high.migrates(4, Role::Decode));
    }

    #[test]
    fn transfer_target_skips_prompt_busy_decoders_and_prefers_least_load_then_most_free() {
        struct Probe {
            roles: RoleSplit,
            prompt_busy: Vec<bool>,
            chosen: Option<usize>,
        }
        impl Checkpointable for Probe {}
        impl Schedule for Probe {
            fn pick<'s>(
                &mut self,
                _requests: Candidates<'s, Request>,
                groups: Candidates<'s, Group>,
                budget: Budget,
            ) -> Vec<Batch<'s>> {
                let step = Packing::new(groups, &budget);
                self.chosen = self.roles.transfer_target(&step, &self.prompt_busy);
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
        // Group 1 has load 1; groups 2 and 3 both have load 0, with group 3 holding more free KV.
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 1,
                generated: 1,
                group: Some(1),
                ..Record::default()
            },
        );
        let roles = RoleSplit::from_count(4, 1);

        // Among equal-load idle decoders 2 and 3, group 3 wins for having more free positions.
        let mut prefer_roomier = Probe {
            roles,
            prompt_busy: vec![false, false, false, false],
            chosen: None,
        };
        base.pick(
            &mut prefer_roomier,
            &[4096, 4096, 1024, 2048],
            budget(512, 8),
        );
        assert_eq!(prefer_roomier.chosen, Some(3));

        // When group 3 is running a mixed prompt turn this step, group 2 is chosen instead.
        let mut skip_busy = Probe {
            roles,
            prompt_busy: vec![false, false, false, true],
            chosen: None,
        };
        base.pick(&mut skip_busy, &[4096, 4096, 1024, 2048], budget(512, 8));
        assert_eq!(skip_busy.chosen, Some(2));

        // When every decode group is prompt-busy, no transfer target is available.
        let mut all_busy = Probe {
            roles,
            prompt_busy: vec![false, true, true, true],
            chosen: None,
        };
        base.pick(&mut all_busy, &[4096, 4096, 1024, 2048], budget(512, 8));
        assert_eq!(all_busy.chosen, None);
    }

    #[test]
    fn admit_waiting_separates_continuations_and_prompts_and_honors_fit_policy() {
        struct AdmitProbe {
            fit: ContinuationFit,
        }
        impl Checkpointable for AdmitProbe {}
        impl Schedule for AdmitProbe {
            fn pick<'s>(
                &mut self,
                requests: Candidates<'s, Request>,
                groups: Candidates<'s, Group>,
                budget: Budget,
            ) -> Vec<Batch<'s>> {
                let mut step = Packing::new(groups, &budget);
                let roles = RoleSplit::from_count(step.groups().len(), 1);
                roles.admit_waiting(
                    requests,
                    &mut step,
                    NonZeroU32::new(256).unwrap(),
                    self.fit,
                    |_, prefills, _, _| (!prefills.is_empty()).then_some(prefills.start),
                );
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
        // Continuation 1 wants 2048 KV positions; new prompt 2 wants 500 tokens.
        base.record(
            1,
            Record {
                arrived_at: 1,
                pending: 2048,
                generated: 3,
                ..Record::default()
            },
        );
        base.record(
            2,
            Record {
                arrived_at: 2,
                pending: 500,
                generated: 0,
                ..Record::default()
            },
        );

        // Under RequireFree, decode groups [100, 1000] cannot hold 2048 -> head-of-line stop.
        let blocked = base.pick(
            &mut AdmitProbe {
                fit: ContinuationFit::RequireFree,
            },
            &[4096, 100, 1000],
            budget(4096, 16),
        );
        assert!(blocked.is_empty());

        // Under AllowEviction, continuation 1 admits to roomier equal-load decoder 2 with 1 token,
        // and new prompt 2 admits to prefill group 0 with 1 chunk (256 tokens).
        let allowed = base.pick(
            &mut AdmitProbe {
                fit: ContinuationFit::AllowEviction,
            },
            &[4096, 100, 1000],
            budget(4096, 16),
        );
        assert_eq!(allowed, [(0, 2, 256), (2, 1, 1)]);
    }

    #[test]
    #[should_panic(expected = "test share")]
    fn assert_share_rejects_invalid_values() {
        assert_share("test share", 1.5);
    }
}
