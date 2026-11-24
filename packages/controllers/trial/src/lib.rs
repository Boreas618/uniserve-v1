//! Built-in update trial controller.
//!
//! Judges both phases of an update against the [`Thresholds`] it was registered with:
//!
//! - During [`TrialPhase::Preparing`], compares `comparison.max_relative_diff`, the largest
//!   relative difference of the paired forwards, against [`Thresholds::compare_tolerance`]. A
//!   non-finite difference or a difference beyond the tolerance returns `Some(trial.kept)`,
//!   telling the base to abandon the update before switching.
//! - During [`TrialPhase::Trial`], reads the series the base publishes of the trial
//!   (`evoserve::controller::TRIAL_*`) and the deployment's own series: the share of the trial's
//!   requests that failed, what each bounded metric added up over the trial, and, once a whole
//!   [`Thresholds::window`] of the trial passed, the target's average step and throughput over
//!   that window against the kept side's before the switch. Any breach returns
//!   `Some(trial.kept)`, telling the base to switch directly back to the kept side without
//!   starting a new update.
//! - A target engine lost on trial (an `update` event of kind `lost`) is started again in its
//!   place by the base; unless [`Thresholds::target_lost`] is [`TargetLost::Relaunch`], the trial
//!   rolls back. A target of the update (`trial.update`) lost while it switched counts as one
//!   lost on trial.
//!
//! The built-in packages register the trial controller with [`Thresholds::default`]: no
//! threshold but a lost target and the comparison tolerance. A deployment states its own by
//! registering it again in its root package's `main`, which covers the built-in registration;
//! a deployment's `main` that rolls a trial back once 5% of its requests failed calls:
//!
//! ```no_run
//! trial::register(trial::Thresholds {
//!     failure_rate: Some(0.05),
//!     ..trial::Thresholds::default()
//! });
//! ```

use std::collections::BTreeMap;

use evoserve::controller::{
    self, Controller, Event, TRIAL_KEPT_STEP_SECONDS, TRIAL_KEPT_TOKENS_PER_SECOND,
    TRIAL_REQUESTS_ENDED, TRIAL_REQUESTS_FAILED, TRIAL_STEP_SECONDS, TRIAL_TOKENS_PER_SECOND,
    Trial, TrialPhase,
};
use evoserve::options::Options;
use evoserve::register;
use evoserve::stats::stats;
use evoserve::time::{Duration, Instant, secs};

/// Largest relative output difference recorded by paired forwards during preparation.
pub const COMPARISON_MAX_RELATIVE_DIFF: &str = "comparison.max_relative_diff";

/// Option key naming the update on trial by its number, which its `update` events carry.
pub const OPT_UPDATE: &str = "trial.update";

/// The default [`Thresholds::compare_tolerance`]: 1.6e-2, the relative tolerance
/// `torch.testing.assert_close` holds BF16 results to.
pub const DEFAULT_COMPARE_TOLERANCE: f64 = 1.6e-2;

/// Evaluation period of [`TrialJudge`].
const PERIOD: Duration = secs(1);

/// What a target engine lost on trial makes of the trial. The base starts the lost engine again
/// in its place in either case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetLost {
    /// The trial rolls back.
    #[default]
    Rollback,
    /// The trial goes on with the engine started again in its place.
    Relaunch,
}

/// The thresholds past which the trial controller keeps the kept side of an update. None but
/// [`Self::compare_tolerance`] has a default: each is measured on the deployment's own workload
/// before it is set.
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
    /// readings), a number zero or more, past which the trial rolls back. A probe's metric
    /// judges an update this way: `departed_tokens_total = 0` rolls back at the first chosen
    /// token the `agreement` probe finds the update departing from the code it replaces.
    pub metrics: BTreeMap<String, f64>,
    /// What a target engine lost on trial makes of the trial.
    pub target_lost: TargetLost,
    /// The largest relative difference, positive, a function a generation changes may show on
    /// the paired forwards of its preparation against the function it replaces; beyond it, or
    /// on a difference that is not finite, the preparation is abandoned.
    pub compare_tolerance: f64,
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
            compare_tolerance: DEFAULT_COMPARE_TOLERANCE,
        }
    }
}

impl Thresholds {
    /// Checks that every threshold states a bound the controller can read.
    ///
    /// # Errors
    ///
    /// The first threshold that does not, named with why: a failure rate outside `(0, 1]`, a
    /// regression that is not positive or has no [`Self::window`] (or a zero one), a metric's
    /// bound that is negative or not finite, or a comparison tolerance that is not positive.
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

        let tolerance = self.compare_tolerance;
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(format!(
                "`compare_tolerance` of {tolerance}: it must be positive"
            ));
        }
        Ok(())
    }
}

/// The update trial controller: judges preparing comparisons and active update trials against
/// its [`Thresholds`].
#[derive(Clone, Debug, Default)]
pub struct TrialJudge {
    thresholds: Thresholds,
}

impl TrialJudge {
    /// The controller judging by `thresholds`, which [`Thresholds::check`] accepted.
    pub fn new(thresholds: Thresholds) -> Self {
        Self { thresholds }
    }

    fn judge_preparing(&self, trial: &Trial, elapsed: Duration) -> Option<Options> {
        let span = elapsed.max(PERIOD);
        let window = stats(COMPARISON_MAX_RELATIVE_DIFF).window(span);
        if window.count() == 0 {
            return None;
        }

        let max_diff = window.max();
        if max_diff.is_nan() || max_diff > self.thresholds.compare_tolerance {
            return Some(trial.kept.clone());
        }
        None
    }

    /// Whether `event` states the loss of a target engine of the update on trial: one lost on
    /// its way to the trial (while it switched) or on it, the update named by its number
    /// ([`OPT_UPDATE`]); with no number stated, one lost since the trial began.
    fn target_lost(event: &Event, options: &Options, trial: &Trial) -> bool {
        let of_update = match options.extra(OPT_UPDATE) {
            Some(update) => event.label("update") == Some(update),
            None => event.at >= trial.since,
        };
        event.source == "update"
            && event.kind == "lost"
            && event.label("side") == Some("target")
            && of_update
    }

    /// The mean of the observations series `name` holds over the last `window`; `None` when it
    /// holds none.
    fn mean(name: &str, window: Duration) -> Option<f64> {
        let read = stats(name).window(window);
        let count = read.count();
        (count > 0).then(|| read.sum() / count as f64)
    }

    fn judge_trial(&self, options: &Options, trial: &Trial, elapsed: Duration) -> Option<Options> {
        let thresholds = &self.thresholds;
        let kept = || Some(trial.kept.clone());

        if thresholds.target_lost == TargetLost::Rollback
            && controller::events()
                .iter()
                .any(|event| Self::target_lost(event, options, trial))
        {
            return kept();
        }

        // The trial's requests and the deployment's metrics are read over the whole trial: the
        // base publishes the requests' counters from the trial's beginning on.
        if let Some(limit) = thresholds.failure_rate {
            let ended = stats(TRIAL_REQUESTS_ENDED).window(elapsed).sum();
            let failed = stats(TRIAL_REQUESTS_FAILED).window(elapsed).sum();
            if ended > 0.0 && (failed / ended) > limit {
                return kept();
            }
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

impl Controller for TrialJudge {
    fn period(&self) -> Duration {
        PERIOD
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        let trial = controller::trial()?;
        let elapsed = Instant::now() - trial.since;
        match trial.phase {
            TrialPhase::Preparing => self.judge_preparing(&trial, elapsed),
            TrialPhase::Trial => self.judge_trial(options, &trial, elapsed),
        }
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
    register::controller("trial", TrialJudge::new(thresholds));
}

#[cfg(test)]
mod tests {
    use evoserve::controller::{Controller, Trial, TrialPhase};
    use evoserve::options::Options;
    use evoserve::time::Instant;
    use evoserve_testing::Base;

    use super::*;

    fn options(extra: &[(&str, &str)]) -> Options {
        Options {
            model: "qwen36".to_owned(),
            max_model_len: 131_072,
            max_num_batched_tokens: 8192,
            max_running_requests: 128,
            chunked_prefill_size: 4096,
            tensor_parallel_size: 4,
            data_parallel_size: 1,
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
        }));
        base
    }

    /// The default thresholds decide nothing on a trial whatever its series read: a failed
    /// request, a regression, a metric's growth.
    #[test]
    fn the_default_thresholds_decide_nothing_but_a_lost_target() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Trial, 120_000_000_000);
        base.series(TRIAL_REQUESTS_ENDED, 4.0);
        base.series(TRIAL_REQUESTS_FAILED, 4.0);
        base.series(TRIAL_KEPT_STEP_SECONDS, 0.001);
        base.series(TRIAL_STEP_SECONDS, 1.0);
        base.series("departed_tokens_total", 10.0);

        let mut judge = TrialJudge::new(Thresholds::default());
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);
    }

    /// The tolerance the deployment states decides a preparation's comparison: a difference
    /// within it goes on, one beyond it or one that is not finite abandons.
    #[test]
    fn preparing_abandons_beyond_the_stated_tolerance() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Preparing, 2_000_000_000);
        let mut judge = TrialJudge::new(Thresholds {
            compare_tolerance: 0.01,
            ..Thresholds::default()
        });

        base.series(COMPARISON_MAX_RELATIVE_DIFF, 0.005);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        base.series(COMPARISON_MAX_RELATIVE_DIFF, 0.012);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept.clone()));

        base.series(COMPARISON_MAX_RELATIVE_DIFF, f64::NAN);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept.clone()));

        // The default tolerance lets a difference of 0.012 go on.
        base.series(COMPARISON_MAX_RELATIVE_DIFF, 0.012);
        let mut default = TrialJudge::default();
        assert_eq!(base.run(|| default.tune(&options(&[]))), None);
    }

    /// A failure rate rolls back once the failed share of the trial's ended requests passes it,
    /// without waiting for a regression's window.
    #[test]
    fn a_failure_rate_rolls_back_past_its_share() {
        let kept = options(&[]);
        let mut base = judging(&kept, TrialPhase::Trial, 1_000_000_000);
        let mut judge = TrialJudge::new(Thresholds {
            failure_rate: Some(0.25),
            step_time_regression: Some(0.1),
            window: Some(Duration::from_secs(60)),
            ..Thresholds::default()
        });

        base.series(TRIAL_REQUESTS_ENDED, 4.0);
        base.series(TRIAL_REQUESTS_FAILED, 1.0);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        base.series(TRIAL_REQUESTS_FAILED, 2.0);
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

    /// A lost target rolls the trial back unless the thresholds let it relaunch.
    #[test]
    fn a_lost_target_rolls_back_unless_it_relaunches() {
        let kept = options(&[]);
        let lost = evoserve::controller::Event {
            at: Instant::from_nanos(500_000_000),
            source: "update".to_owned(),
            kind: "lost".to_owned(),
            labels: [("side".to_owned(), "target".to_owned())].into(),
        };
        let mut base = judging(&kept, TrialPhase::Trial, 1_000_000_000);
        let mut judge = TrialJudge::default();
        assert_eq!(base.run(|| judge.tune(&options(&[]))), None);

        base.set_events(vec![lost.clone()]);
        assert_eq!(base.run(|| judge.tune(&options(&[]))), Some(kept));

        base.set_events(vec![lost]);
        let mut relaunching = TrialJudge::new(Thresholds {
            target_lost: TargetLost::Relaunch,
            ..Thresholds::default()
        });
        assert_eq!(base.run(|| relaunching.tune(&options(&[]))), None);
    }

    /// A target of the update on trial lost while it switched, before the trial began, rolls the
    /// trial back as one lost on it does; a loss of another update's target does not.
    #[test]
    fn trial_rolls_back_on_its_own_target_lost_before_it_began() {
        let kept = options(&[(OPT_UPDATE, "7")]);
        let target = options(&[(OPT_UPDATE, "7")]);
        let lost = |update: &str| evoserve::controller::Event {
            at: Instant::from_nanos(500_000_000),
            source: "update".to_owned(),
            kind: "lost".to_owned(),
            labels: [
                ("side".to_owned(), "target".to_owned()),
                ("update".to_owned(), update.to_owned()),
            ]
            .into(),
        };
        let mut base = Base::default();
        base.at(2_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(1_000_000_000),
            phase: TrialPhase::Trial,
        }));
        let mut judge = TrialJudge::default();

        base.set_events(vec![lost("6")]);
        assert_eq!(base.run(|| judge.tune(&target)), None);

        base.set_events(vec![lost("7")]);
        assert_eq!(base.run(|| judge.tune(&target)), Some(kept));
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
            compare_tolerance: 1e-3,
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
        refused(
            Thresholds {
                compare_tolerance: 0.0,
                ..Thresholds::default()
            },
            "compare_tolerance",
        );
    }
}
