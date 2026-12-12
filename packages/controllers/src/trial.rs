//! Built-in update trial controller.
//!
//! Judges an update's trial against the [`Thresholds`] it was registered with. A kernel
//! generation's preparation is judged before it by the engine's colocated sanitizer under
//! the deployment's `sanitizer_config`; this controller decides nothing while an
//! update prepares ([`TrialPhase::Preparing`]).
//!
//! - During [`TrialPhase::Trial`], uses the trial's request counts to compute the failure rate.
//!   The deployment's series provide the sum of each bounded metric and, once a whole
//!   [`Thresholds::window`] of the trial passed, the target's average step and throughput over
//!   that window against the kept side's before the switch. Any breach returns
//!   `Some(trial.kept)`, telling the base to switch directly back to the kept side without
//!   starting a new update.
//! - States what a target engine lost once an epoch update's switch began makes of the update
//!   ([`Controller::target_lost`]): [`Thresholds::target_lost`]. The base reads it from the
//!   serving engine's registration as it applies the update, and acts on it at the loss, where no
//!   package code can run: [`TargetLost::Rollback`] rolls the update back at once, and
//!   [`TargetLost::Relaunch`] starts the engine again in its place while the trial goes on.
//!
//! The built-in packages register the trial controller with [`Thresholds::default`]: no
//! threshold but a lost target. A deployment states its own by
//! registering it again in its root package's `main`, which covers the built-in registration;
//! a deployment's `main` that rolls a trial back once 5% of its requests failed calls:
//!
//! ```no_run
//! controllers::trial::register(controllers::trial::Thresholds {
//!     failure_rate: Some(0.05),
//!     ..controllers::trial::Thresholds::default()
//! });
//! ```

use std::collections::BTreeMap;

pub use hlse::controller::TargetLost;
use hlse::controller::{
    self, Controller, TRIAL_KEPT_STEP_SECONDS, TRIAL_KEPT_TOKENS_PER_SECOND, TRIAL_STEP_SECONDS,
    TRIAL_TOKENS_PER_SECOND, Trial, TrialPhase,
};
use hlse::options::Options;
use hlse::register;
use hlse::stats::stats;
use hlse::time::{Duration, Instant, secs};

/// The thresholds past which the trial controller keeps the kept side of an update. None has a
/// default: each is measured on the deployment's own workload before it is set.
#[derive(Clone, Debug, PartialEq)]
pub struct Thresholds {
    /// The share of the requests that end during the trial, in `(0, 1]`, past which it rolls
    /// back when they failed.
    pub failure_rate: Option<f64>,
    /// How much longer than the kept side's before the switch the target's average step may
    /// take, as a fraction (`0.2` for 20%); positive, and read over [`Self::window`].
    pub step_time_regression: Option<f64>,
    /// How much lower than the kept side's before the switch the target's token throughput may
    /// fall, as a fraction; positive, and read over [`Self::window`].
    pub throughput_regression: Option<f64>,
    /// The span of the trial the target's step time and throughput are averaged over; a
    /// regression decides nothing before a whole span of the trial passed. Required, and not
    /// zero, with either regression. The base keeps the trial's series for as long as the
    /// deployment's series store retains them.
    pub window: Option<Duration>,
    /// Bounds on any series of the deployment, by its name: the most it may add up over the
    /// trial (a counter's increase, a histogram's sum of observations, a gauge's sum of
    /// readings), a number zero or more, past which the trial rolls back.
    pub metrics: BTreeMap<String, f64>,
    /// What a target engine lost once an epoch update's switch began makes of the update: the
    /// base rolls the update back at once ([`TargetLost::Rollback`]) or starts the engine again
    /// in its place and lets the trial go on ([`TargetLost::Relaunch`]).
    pub target_lost: TargetLost,
    /// Evaluation period of [`TrialJudge`].
    pub period: Duration,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            failure_rate: None,
            step_time_regression: None,
            throughput_regression: None,
            window: None,
            metrics: BTreeMap::new(),
            target_lost: TargetLost::Rollback,
            period: secs(1),
        }
    }
}

impl Thresholds {
    /// Checks that every threshold states a bound the controller can read.
    ///
    /// # Errors
    ///
    /// The first threshold that does not, named with why: a failure rate outside `(0, 1]`, a
    /// regression that is not positive or has no [`Self::window`] (or a zero one), or a metric's
    /// bound that is negative or not finite.
    pub fn check(&self) -> Result<(), String> {
        if let Some(rate) = self.failure_rate
            && !(rate.is_finite() && rate > 0.0 && rate <= 1.0)
        {
            return Err(format!("`failure_rate` of {rate}: it must be in (0, 1]"));
        }

        for (name, ratio) in [
            ("step_time_regression", self.step_time_regression),
            ("throughput_regression", self.throughput_regression),
        ] {
            let Some(ratio) = ratio else {
                continue;
            };
            if !(ratio.is_finite() && ratio > 0.0) {
                return Err(format!("`{name}` of {ratio}: it must be positive"));
            }
            if self.window.is_none_or(|window| window.is_zero()) {
                return Err(format!(
                    "`{name}` is averaged over `window`: state a window longer than zero"
                ));
            }
        }

        for (name, bound) in &self.metrics {
            if !(bound.is_finite() && *bound >= 0.0) {
                return Err(format!(
                    "the bound of metric `{name}` of {bound}: it must be a number, zero or more"
                ));
            }
        }
        Ok(())
    }
}

/// The update trial controller: judges active update trials against its [`Thresholds`].
#[derive(Clone, Debug, Default)]
pub struct TrialJudge {
    thresholds: Thresholds,
}

impl TrialJudge {
    /// The controller judging by `thresholds`, which [`Thresholds::check`] accepted.
    pub fn new(thresholds: Thresholds) -> Self {
        Self { thresholds }
    }

    /// The mean of the observations series `name` holds over the last `window`; `None` when it
    /// holds none.
    fn mean(name: &str, window: Duration) -> Option<f64> {
        let read = stats(name).window(window);
        let count = read.count();
        (count > 0).then(|| read.sum() / count as f64)
    }

    fn judge_trial(&self, trial: &Trial, elapsed: Duration) -> Option<Options> {
        let thresholds = &self.thresholds;
        let kept = || Some(trial.kept.clone());

        // A trial may begin partway through a statistics bucket. Deltas from the initial
        // counts include exactly the requests that ended after the trial began.
        if let Some(limit) = thresholds.failure_rate
            && trial.requests_ended > 0
            && trial.requests_failed as f64 / trial.requests_ended as f64 > limit
        {
            return kept();
        }

        for (metric, bound) in &thresholds.metrics {
            let added = stats(metric).window(elapsed);
            if added.count() > 0 && added.sum() > *bound {
                return kept();
            }
        }

        // A regression compares the target's last window of the trial with the kept side's
        // baselines of the same replicas, which the base observes beside each of the target's
        // reports; it decides nothing before a whole window of the trial passed.
        let window = thresholds.window?;
        if elapsed < window {
            return None;
        }

        if let Some(regression) = thresholds.step_time_regression
            && let (Some(step), Some(baseline)) = (
                Self::mean(TRIAL_STEP_SECONDS, window),
                Self::mean(TRIAL_KEPT_STEP_SECONDS, window),
            )
            && baseline > 0.0
            && step > baseline * (1.0 + regression)
        {
            return kept();
        }

        if let Some(regression) = thresholds.throughput_regression
            && let (Some(throughput), Some(baseline)) = (
                Self::mean(TRIAL_TOKENS_PER_SECOND, window),
                Self::mean(TRIAL_KEPT_TOKENS_PER_SECOND, window),
            )
            && baseline > 0.0
            && throughput < baseline * (1.0 - regression)
        {
            return kept();
        }

        None
    }
}

impl hlse::Checkpointable for TrialJudge {}

impl Controller for TrialJudge {
    fn period(&self) -> Duration {
        self.thresholds.period.max(Duration::from_millis(1))
    }

    fn tune(&mut self, _options: &Options) -> Option<Options> {
        let trial = controller::trial()?;
        let elapsed = Instant::now() - trial.since;
        match trial.phase {
            // The sanitizer judged the preparation before the controllers are asked.
            TrialPhase::Preparing => None,
            TrialPhase::Trial => self.judge_trial(&trial, elapsed),
        }
    }

    fn target_lost(&self) -> Option<TargetLost> {
        Some(self.thresholds.target_lost)
    }
}

/// Registers the update trial controller under `trial`, judging by `thresholds`. The built-in
/// packages register it with [`Thresholds::default`]; a deployment's root package that calls
/// this in its `main` covers that registration with its own thresholds.
///
/// # Panics
///
/// When [`Thresholds::check`] refuses `thresholds`: the module's `main` then fails, and the
/// deployment does not load, the failure naming the threshold.
pub fn register(thresholds: Thresholds) {
    if let Err(refusal) = thresholds.check() {
        panic!("the trial controller's thresholds: {refusal}");
    }
    register::policy::controller("trial", TrialJudge::new(thresholds));
}

#[cfg(test)]
mod tests {
    use hlse::controller::{Controller, Trial, TrialPhase};
    use hlse::options::Options;
    use hlse::time::Instant;
    use hlse_testing::Base;

    use super::*;

    fn options(extra: &[(&str, &str)]) -> Options {
        Options {
            model: "test-model".to_owned(),
            max_model_len: 131_072,
            max_num_batched_tokens: 8192,
            max_running_requests: 128,
            chunked_prefill_size: 4096,
            tensor_parallel_size: 4,
            data_parallel_size: 1,
            balance_abs_threshold: hlse::options::DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: hlse::options::DEFAULT_BALANCE_REL_THRESHOLD,
            extra: extra
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect::<BTreeMap<_, _>>(),
        }
    }

    /// A base at `now_ns` judging an update in `phase` since instant 0, whose kept side is
    /// `kept`.
    fn judging(kept: &Options, phase: TrialPhase, now_ns: u64) -> Base {
        let mut base = Base::default();
        base.at(now_ns);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase,
            requests_ended: 0,
            requests_failed: 0,
        }));
        base
    }

    /// The default thresholds decide nothing on a trial whatever its series read: a failed
    /// request, a regression, a metric's growth.
    #[test]
    fn the_default_thresholds_decide_nothing_on_a_trial() {
        let kept = options(&[]);
        let mut base = Base::default();
        base.at(120_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
            requests_ended: 4,
            requests_failed: 4,
        }));
        base.series(TRIAL_KEPT_STEP_SECONDS, 0.001);
        base.series(TRIAL_STEP_SECONDS, 1.0);
        base.series("departed_tokens_total", 10.0);

        let mut judge = TrialJudge::new(Thresholds::default());
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);
    }

    /// A preparation is the sanitizer's to judge: the controller keeps no side while an
    /// update prepares, whatever the comparison's readings.
    #[test]
    fn a_preparation_is_not_judged_by_the_trial_thresholds() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Preparing, 2_000_000_000);
        let mut judge = TrialJudge::new(Thresholds {
            failure_rate: Some(0.01),
            ..Thresholds::default()
        });

        base.series("comparison.max_relative_diff", f64::NAN);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);
    }

    /// A failure rate rolls back once the failed share of the trial's ended requests passes it,
    /// without waiting for a regression's window.
    #[test]
    fn a_failure_rate_rolls_back_past_its_share() {
        let kept = options(&[]);
        let mut base = Base::default();
        let mut judge = TrialJudge::new(Thresholds {
            failure_rate: Some(0.25),
            step_time_regression: Some(0.1),
            window: Some(Duration::from_secs(60)),
            ..Thresholds::default()
        });

        // All requests end within the first partial second, before a complete bucket exists.
        let trial = Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(100_000_000),
            phase: TrialPhase::Trial,
            requests_ended: 4,
            requests_failed: 1,
        };
        base.at(200_000_000);
        base.set_trial(Some(trial.clone()));
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        base.at(300_000_000);
        base.set_trial(Some(Trial {
            requests_ended: 5,
            requests_failed: 2,
            ..trial
        }));
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept));
    }

    /// A metric's bound rolls back once the metric added up more than it over the trial, and
    /// not at the bound itself.
    #[test]
    fn a_metric_bound_rolls_back_past_its_bound() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Trial, 1_000_000_000);
        let mut judge = TrialJudge::new(Thresholds {
            metrics: [("departed_tokens_total".to_owned(), 2.0)].into(),
            ..Thresholds::default()
        });

        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);
        base.series("departed_tokens_total", 2.0);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);
        base.series("departed_tokens_total", 3.0);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept));
    }

    /// The controller states the thresholds' `target_lost` of a lost target, which the base reads
    /// as it applies an epoch update: by default the update rolls back.
    #[test]
    fn the_controller_states_what_a_lost_target_makes_of_the_update() {
        assert_eq!(
            TrialJudge::default().target_lost(),
            Some(TargetLost::Rollback)
        );

        let relaunching = TrialJudge::new(Thresholds {
            target_lost: TargetLost::Relaunch,
            ..Thresholds::default()
        });
        assert_eq!(relaunching.target_lost(), Some(TargetLost::Relaunch));
    }

    /// The regressions decide once a whole window of the trial passed: a step longer than the
    /// kept side's by more than its fraction rolls back, as does a throughput lower by more than
    /// its fraction.
    #[test]
    fn regressions_decide_after_a_whole_window() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Trial, 2_000_000_000);
        let mut judge = TrialJudge::new(Thresholds {
            step_time_regression: Some(0.1),
            throughput_regression: Some(0.2),
            window: Some(Duration::from_secs(5)),
            ..Thresholds::default()
        });
        base.series(TRIAL_KEPT_STEP_SECONDS, 0.010);
        base.series(TRIAL_STEP_SECONDS, 0.015);
        base.series(TRIAL_KEPT_TOKENS_PER_SECOND, 1000.0);
        base.series(TRIAL_TOKENS_PER_SECOND, 1000.0);

        // Before the window elapses, regressions do not decide.
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        // Once it elapsed, the step's regression rolls back.
        base.at(5_000_000_000);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept.clone()));

        // A step within its fraction and a throughput within its fraction go on.
        base.series(TRIAL_STEP_SECONDS, 0.0105);
        base.series(TRIAL_TOKENS_PER_SECOND, 850.0);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        // A throughput lower by more than its fraction rolls back.
        base.series(TRIAL_TOKENS_PER_SECOND, 700.0);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept));
    }

    /// The check refuses each threshold that states no readable bound, naming it, and accepts
    /// the defaults and stated bounds.
    #[test]
    fn the_check_names_the_threshold_it_refuses() {
        assert_eq!(Thresholds::default().check(), Ok(()));
        let stated = Thresholds {
            failure_rate: Some(1.0),
            step_time_regression: Some(0.2),
            throughput_regression: Some(0.2),
            window: Some(Duration::from_secs(30)),
            metrics: [("departed_tokens_total".to_owned(), 0.0)].into(),
            target_lost: TargetLost::Relaunch,
            period: Duration::from_secs(5),
        };
        assert_eq!(stated.check(), Ok(()));

        let refused = |thresholds: Thresholds, named: &str| {
            let refusal = thresholds.check().unwrap_err();
            assert!(refusal.contains(named), "{refusal}");
        };
        for rate in [0.0, 1.5, f64::NAN] {
            refused(
                Thresholds {
                    failure_rate: Some(rate),
                    ..Thresholds::default()
                },
                "failure_rate",
            );
        }
        refused(
            Thresholds {
                step_time_regression: Some(-0.1),
                window: Some(Duration::from_secs(30)),
                ..Thresholds::default()
            },
            "step_time_regression",
        );
        refused(
            Thresholds {
                throughput_regression: Some(0.2),
                ..Thresholds::default()
            },
            "throughput_regression",
        );
        refused(
            Thresholds {
                step_time_regression: Some(0.2),
                window: Some(Duration::ZERO),
                ..Thresholds::default()
            },
            "step_time_regression",
        );
        refused(
            Thresholds {
                metrics: [("departed_tokens_total".to_owned(), -1.0)].into(),
                ..Thresholds::default()
            },
            "departed_tokens_total",
        );
    }
}
