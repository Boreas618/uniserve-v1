//! Built-in update trial controller.
//!
//! Judges both phases of an update from the deployment's options and time series:
//!
//! - During [`TrialPhase::Preparing`], compares `comparison.max_relative_diff` against
//!   `worker_config.compare_tolerance`. A non-finite difference or a difference beyond the
//!   tolerance returns `Some(trial.kept)`, telling the base to abandon the update before switching.
//! - During [`TrialPhase::Trial`], evaluates the deployment's rollback thresholds
//!   (`rollback.failure_rate`, `rollback.step_time_regression`, `rollback.throughput_regression`,
//!   `rollback.window_ns`, and `rollback.metric.<name>`) against the trial and kept-side series.
//!   Any breach returns `Some(trial.kept)`, telling the base to switch directly back to the kept
//!   side without starting a new update.
//! - A target engine lost on trial (an `update` event of kind `lost`) is started again in its
//!   place by the base; unless `rollback.target_lost` is `relaunch`, the trial rolls back. A
//!   target of the update (`trial.update`) lost while it switched counts as one lost on trial.

use evoserve::controller::{self, Controller, Event, Trial, TrialPhase};
use evoserve::options::Options;
use evoserve::register;
use evoserve::stats::stats;
use evoserve::time::{Duration, Instant, secs};

/// Largest relative output difference recorded by paired forwards during preparation.
pub const COMPARISON_MAX_RELATIVE_DIFF: &str = "comparison.max_relative_diff";

/// Requests that ended during the active trial.
pub const TRIAL_REQUESTS_ENDED: &str = "trial.requests_ended";

/// Requests that failed during the active trial.
pub const TRIAL_REQUESTS_FAILED: &str = "trial.requests_failed";

/// Average step duration (microseconds) of the target epoch on trial.
pub const TRIAL_STEP_US: &str = "trial.step_us";

/// Baseline average step duration (microseconds) of the kept epoch before the switch.
pub const TRIAL_STEP_US_KEPT: &str = "trial.step_us.kept";

/// Token throughput (tokens/s) of the target epoch on trial.
pub const TRIAL_TOKENS_PER_SECOND: &str = "trial.tokens_per_second";

/// Baseline token throughput (tokens/s) of the kept epoch before the switch.
pub const TRIAL_TOKENS_PER_SECOND_KEPT: &str = "trial.tokens_per_second.kept";

/// Option key carrying the paired-forward comparison tolerance.
pub const OPT_COMPARE_TOLERANCE: &str = "worker_config.compare_tolerance";

/// Option key carrying the failure-rate rollback threshold.
pub const OPT_FAILURE_RATE: &str = "rollback.failure_rate";

/// Option key carrying the step-time regression fraction threshold.
pub const OPT_STEP_TIME_REGRESSION: &str = "rollback.step_time_regression";

/// Option key carrying the throughput regression fraction threshold.
pub const OPT_THROUGHPUT_REGRESSION: &str = "rollback.throughput_regression";

/// Option key carrying the regression evaluation window in nanoseconds.
pub const OPT_WINDOW_NS: &str = "rollback.window_ns";

/// Option key stating what a target engine lost on trial makes of the trial: `rollback` (the
/// default) rolls it back, `relaunch` lets it go on with the target started again in its place.
pub const OPT_TARGET_LOST: &str = "rollback.target_lost";

/// Option key naming the update on trial by its number, which its `update` events carry.
pub const OPT_UPDATE: &str = "trial.update";

/// Option key prefix for per-metric trial sum bounds (`rollback.metric.<name>`).
pub const OPT_METRIC_PREFIX: &str = "rollback.metric.";

/// Default paired-forward relative tolerance when no explicit option is supplied.
const DEFAULT_COMPARE_TOLERANCE: f64 = 1.6e-2;

/// Evaluation period of [`TrialJudge`].
const PERIOD: Duration = secs(1);

/// Built-in controller judging preparing comparisons and active update trials.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrialJudge;

impl TrialJudge {
    fn parse_f64(options: &Options, key: &str) -> Option<f64> {
        options.extra(key)?.parse::<f64>().ok()
    }

    fn parse_u64(options: &Options, key: &str) -> Option<u64> {
        options.extra(key)?.parse::<u64>().ok()
    }

    fn judge_preparing(&self, options: &Options, trial: &Trial, elapsed: Duration) -> Option<Options> {
        let tolerance = Self::parse_f64(options, OPT_COMPARE_TOLERANCE)
            .unwrap_or(DEFAULT_COMPARE_TOLERANCE);
        let span = elapsed.max(PERIOD);
        let window = stats(COMPARISON_MAX_RELATIVE_DIFF).window(span);
        if window.count() == 0 {
            return None;
        }
        let max_diff = window.max();
        if max_diff.is_nan() || max_diff > tolerance {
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

    fn judge_trial(&self, options: &Options, trial: &Trial, elapsed: Duration) -> Option<Options> {
        let relaunches = options.extra(OPT_TARGET_LOST) == Some("relaunch");
        if !relaunches
            && controller::events()
                .iter()
                .any(|event| Self::target_lost(event, options, trial))
        {
            return Some(trial.kept.clone());
        }

        if let Some(limit) = Self::parse_f64(options, OPT_FAILURE_RATE) {
            let ended = stats(TRIAL_REQUESTS_ENDED).window(elapsed).sum();
            let failed = stats(TRIAL_REQUESTS_FAILED).window(elapsed).sum();
            if ended > 0.0 && (failed / ended) > limit {
                return Some(trial.kept.clone());
            }
        }

        for (key, value) in &options.extra {
            let Some(metric) = key.strip_prefix(OPT_METRIC_PREFIX) else {
                continue;
            };
            let Ok(bound) = value.parse::<f64>() else {
                continue;
            };
            let window = stats(metric).window(elapsed);
            if window.count() > 0 && window.sum() > bound {
                return Some(trial.kept.clone());
            }
        }

        let window_ns = Self::parse_u64(options, OPT_WINDOW_NS)?;
        let window = Duration::from_nanos(window_ns);
        if elapsed < window {
            return None;
        }

        if let Some(regression) = Self::parse_f64(options, OPT_STEP_TIME_REGRESSION) {
            let step = stats(TRIAL_STEP_US).window(window);
            let kept = stats(TRIAL_STEP_US_KEPT).window(window);
            if step.count() > 0 && kept.count() > 0 {
                let current = step.p50();
                let baseline = kept.p50();
                if baseline > 0.0 && current > baseline * (1.0 + regression) {
                    return Some(trial.kept.clone());
                }
            }
        }

        if let Some(regression) = Self::parse_f64(options, OPT_THROUGHPUT_REGRESSION) {
            let tps = stats(TRIAL_TOKENS_PER_SECOND).window(window);
            let kept = stats(TRIAL_TOKENS_PER_SECOND_KEPT).window(window);
            if tps.count() > 0 && kept.count() > 0 {
                let current = tps.p50();
                let baseline = kept.p50();
                if baseline > 0.0 && current < baseline * (1.0 - regression) {
                    return Some(trial.kept.clone());
                }
            }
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
            TrialPhase::Preparing => self.judge_preparing(options, &trial, elapsed),
            TrialPhase::Trial => self.judge_trial(options, &trial, elapsed),
        }
    }
}

/// Registers the built-in update trial controller.
pub fn register() {
    register::controller("trial", TrialJudge);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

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

    #[test]
    fn preparing_abandons_when_diff_exceeds_tolerance_and_passes_within_tolerance() {
        let kept = options(&[]);
        let target = options(&[(OPT_COMPARE_TOLERANCE, "0.01")]);
        let mut base = Base::default();
        base.at(2_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Preparing,
        }));

        base.series(COMPARISON_MAX_RELATIVE_DIFF, 0.005);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), None);

        base.series(COMPARISON_MAX_RELATIVE_DIFF, 0.02);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), Some(kept));
    }

    #[test]
    fn trial_rolls_back_on_failure_rate_and_custom_metric_without_waiting_for_window() {
        let kept = options(&[]);
        let target = options(&[
            (OPT_FAILURE_RATE, "0.25"),
            (OPT_WINDOW_NS, "60000000000"),
        ]);
        let mut base = Base::default();
        base.at(1_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
        }));

        base.series(TRIAL_REQUESTS_ENDED, 4.0);
        base.series(TRIAL_REQUESTS_FAILED, 1.0);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), None);

        base.series(TRIAL_REQUESTS_FAILED, 2.0);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), Some(kept.clone()));

        let metric_target = options(&[("rollback.metric.departed_tokens_total", "0")]);
        let mut base = Base::default();
        base.at(1_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
        }));
        base.series("departed_tokens_total", 1.0);
        assert_eq!(base.run(|| TrialJudge.tune(&metric_target)), Some(kept));
    }

    #[test]
    fn trial_rolls_back_on_a_lost_target_unless_it_relaunches() {
        let kept = options(&[]);
        let lost = evoserve::controller::Event {
            at: Instant::from_nanos(500_000_000),
            source: "update".to_owned(),
            kind: "lost".to_owned(),
            labels: [("side".to_owned(), "target".to_owned())].into(),
        };
        let mut base = Base::default();
        base.at(1_000_000_000);
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
        }));
        assert_eq!(base.run(|| TrialJudge.tune(&options(&[]))), None);

        base.set_events(vec![lost.clone()]);
        assert_eq!(base.run(|| TrialJudge.tune(&options(&[]))), Some(kept));

        base.set_events(vec![lost]);
        let relaunching = options(&[(OPT_TARGET_LOST, "relaunch")]);
        assert_eq!(base.run(|| TrialJudge.tune(&relaunching)), None);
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

        base.set_events(vec![lost("6")]);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), None);

        base.set_events(vec![lost("7")]);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), Some(kept));
    }

    #[test]
    fn trial_checks_step_time_and_throughput_regressions_after_window() {
        let kept = options(&[]);
        let target = options(&[
            (OPT_STEP_TIME_REGRESSION, "0.1"),
            (OPT_THROUGHPUT_REGRESSION, "0.2"),
            (OPT_WINDOW_NS, "5000000000"),
        ]);
        let mut base = Base::default();
        base.set_trial(Some(Trial {
            kept: kept.clone(),
            since: Instant::from_nanos(0),
            phase: TrialPhase::Trial,
        }));
        base.series(TRIAL_STEP_US_KEPT, 1000.0);
        base.series(TRIAL_STEP_US, 1500.0);
        base.series(TRIAL_TOKENS_PER_SECOND_KEPT, 1000.0);
        base.series(TRIAL_TOKENS_PER_SECOND, 1000.0);

        // Before the window elapses, regressions do not trigger.
        base.at(2_000_000_000);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), None);

        // Once the window elapses, step regression triggers rollback.
        base.at(5_000_000_000);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), Some(kept.clone()));

        // Step time within bound, throughput regressed past 20%.
        base.series(TRIAL_STEP_US, 1050.0);
        base.series(TRIAL_TOKENS_PER_SECOND, 700.0);
        assert_eq!(base.run(|| TrialJudge.tune(&target)), Some(kept));
    }
}
